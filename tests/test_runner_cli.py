from datetime import UTC, datetime

import pytest

from humanplay.cli import main
from humanplay.config import resolve_experiment
from humanplay.runner import (
    ChatClient,
    EngineNotImplementedError,
    OpenRouterClient,
    OpenRouterRunner,
    OpenRouterSettings,
    PreflightError,
    build_plan,
)
from humanplay.schemas import SCHEMAS

MAIN = "experiments/manifests/main.yaml"
NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


@pytest.fixture
def experiment(repo):
    return resolve_experiment(repo / MAIN)


def test_plan_is_deterministic_and_pairs_seeds(experiment):
    plan = build_plan(experiment, now=NOW)
    assert plan == build_plan(experiment, now=NOW)
    assert plan.run_id == f"20260102T030405Z-{experiment.manifest_sha256[:8]}"
    assert len({tuple(c.evaluation_seeds) for c in plan.conditions}) == 1
    assert plan.requires_human
    by = {c.condition.value: c for c in plan.conditions}
    assert by["baseline"].optimization_games == 0
    assert by["S"].optimization_games == by["H"].optimization_games == 10 * 780
    assert by["E"].explorer_branch_games == 2 * by["E"].optimization_games and by["S"].explorer_branch_games == 0
    assert len(by["S"].evaluation_seeds) == 2400
    assert plan.total_games == sum(
        c.optimization_games + c.explorer_branch_games + len(c.evaluation_seeds) for c in plan.conditions
    )


def test_runner_refuses_placeholder_manifest_and_missing_key(experiment, tmp_path):
    runner = OpenRouterRunner(OpenRouterSettings(api_key=None))
    with pytest.raises(PreflightError) as info:
        runner.run(experiment, build_plan(experiment, now=NOW), root=tmp_path)
    text = str(info.value)
    assert "placeholder" in text and "OPENROUTER_API_KEY" in text and "HumanSeatAdapter" in text
    assert not (tmp_path / "data").exists()


def test_client_is_an_interface_stub():
    client = OpenRouterClient(OpenRouterSettings(api_key="k"))
    assert isinstance(client, ChatClient)
    assert "k" not in repr(client.settings)
    with pytest.raises(EngineNotImplementedError):
        client.complete(None)


def test_cli_smoke(repo, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HUMANPLAY_REPO_ROOT", str(repo))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert main(["conditions"]) == 0
    assert capsys.readouterr().out.split()[0] == "H"
    assert main(["validate", "manifest", str(repo / MAIN)]) == 0
    assert main(["run", "plan", "--manifest", str(repo / MAIN)]) == 0
    assert '"run_id"' in capsys.readouterr().out
    with pytest.raises(SystemExit) as usage:                     # manifests are not executable
        main(["run", "fresh", "--manifest", str(repo / MAIN)])
    assert usage.value.code == 2
    capsys.readouterr()
    assert main(["schemas", "export", "--out", str(tmp_path / "s")]) == 0
    assert len(list((tmp_path / "s").iterdir())) == len(SCHEMAS)
    assert main(["validate", "manifest", str(tmp_path / "missing.yaml")]) == 1
    with pytest.raises(SystemExit) as info:
        main(["nonsense"])
    assert info.value.code == 2


SMOKE = "experiments/runner/smoke.yaml"
FULL = "experiments/runner/full.yaml"


def test_run_plan_shows_budgets_without_calls(repo, capsys, monkeypatch):
    import json

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert main(["run", "plan", "--config", str(repo / SMOKE)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["total_games"] == plan["budget"]["total_games"] > 0
    assert plan["budget"]["max_llm_calls"] == 3000
    assert set(plan["budget"]["models"]) == {"player", "opponent", "heldout_opponent", "optimizer"}
    assert plan["total_games"] == 14 and plan["test_pools"] == ["unseen_ai"]       # the smoke run stays small
    assert plan["preflight"]["human_adapter_missing"] is False
    assert plan["preflight"]["openrouter_api_key_set"] is False
    assert plan["preflight"]["would_be_refused"] is True

    assert main(["run", "plan", "--config", str(repo / FULL)]) == 0
    full = json.loads(capsys.readouterr().out)
    assert full["games_per_round"] == 780 and full["budget"]["max_llm_calls"] is None
    assert full["conditions"] == ["H", "S", "E"] and full["total_games"] == 106200
    assert full["evaluation_games"] == 28800 and full["optimization_games_per_condition_run"] == 7800
    assert full["preflight"]["placeholder_model_roles"] == ["heldout_opponent"]
    assert full["test_pools"] == ["human_present", "unseen_ai"]
    assert full["evaluation_games_per_trained_run_per_pool"] == 800
    assert full["preflight"]["human_adapter"] == "live_human"
    assert full["preflight"]["live_human_adapter_not_available_from_cli"] is True
    assert full["preflight"]["would_be_refused"] is True


def test_run_fresh_delegates_to_the_experiment_runner(repo, tmp_path, capsys, monkeypatch):
    import json

    # live path: the real runner's preflight refuses without a key (no stub involved)
    monkeypatch.setenv("HUMANPLAY_REPO_ROOT", str(repo))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert main(["run", "fresh", "--config", str(repo / SMOKE)]) == 1
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err

    # offline path: the same runner end to end on the scripted backend, outside the repository
    assert main(["run", "fresh", "--config", str(repo / SMOKE), "--offline", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out                                # progress lines, then the summary
    summary = json.loads(out[out.index("{\n"):])
    assert summary["status"] == "complete" and summary["backend"] != "openrouter"
    run_dir = tmp_path / "data" / "fresh" / summary["run_id"]
    assert (run_dir / "summary.json").is_file()
    assert json.loads((run_dir / "config.resolved.json").read_text())["backend"] == "offline_scripted"
    # it is the real runner: 14 games, each logged at its start, one focal seat each
    started = [json.loads(line) for line in (run_dir / "games_started.jsonl").read_text().splitlines()]
    assert len(started) == summary["counts"]["started_games"] == 14
    assert all(isinstance(row["focal_seat"], int) for row in started)

    # scripted output is refused inside the repository
    assert main(["run", "fresh", "--config", str(repo / SMOKE), "--offline"]) == 1
    assert "refused" in capsys.readouterr().err


DOCS = ("README.md", "docs/REPRODUCTION.md", "experiments/README.md", "docs/FRESH_RUNNER.md")
DOCUMENTED_EVAL_FILE = "eval-unseen-ai-S-run00.jsonl"


def test_se_only_unseen_ai_plan_is_61200_games(repo, tmp_path, capsys, monkeypatch):
    """The documented no-people variant of full.yaml: conditions S and E, unseen_ai pool only."""
    import json

    import yaml

    monkeypatch.setenv("HUMANPLAY_REPO_ROOT", str(repo))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    config = yaml.safe_load((repo / FULL).read_text())
    config["conditions"] = ["S", "E"]
    config["evaluation"]["test_pools"] = ["unseen_ai"]
    variant = tmp_path / "full-se-unseen-ai.yaml"
    variant.write_text(yaml.safe_dump(config))

    assert main(["run", "plan", "--config", str(variant)]) == 0
    plan = json.loads(capsys.readouterr().out)
    runs = len(plan["conditions"]) * plan["n_runs"]
    selection = plan["optimization_games_per_condition_run"]
    probe = plan["probe_games_per_condition_run"]
    trained = plan["evaluation_games_per_trained_run_per_pool"]
    baseline = plan["matched_baseline_games_per_trained_run_per_pool"]
    assert (runs, selection, probe, trained, baseline) == (6, 7800, 800, 800, 800)
    assert plan["test_pools"] == ["unseen_ai"] and plan["evaluation_games"] == 6 * (800 + 800) == 9600
    assert plan["total_games"] == runs * (selection + probe + trained + baseline) == 61200
    # no human seats are needed, but the held-out opponent is still the shipped placeholder
    assert plan["preflight"]["human_adapter"] is None
    assert plan["preflight"]["live_human_adapter_not_available_from_cli"] is False
    assert plan["preflight"]["placeholder_model_roles"] == ["heldout_opponent"]

    # the smoke breakdown the documents state: 6 selection + 4 probe + 2 trained + 2 baseline = 14
    assert main(["run", "plan", "--config", str(repo / SMOKE)]) == 0
    smoke = json.loads(capsys.readouterr().out)
    cells = len(smoke["conditions"]) * smoke["n_runs"]
    assert cells * smoke["optimization_games_per_condition_run"] == 6
    assert cells * smoke["probe_games_per_condition_run"] == 4
    assert smoke["evaluation_games"] == 4 and smoke["total_games"] == 14

    for doc in DOCS:                                             # the documents state these totals
        text = (repo / doc).read_text().replace(",", "")
        assert "61200" in text and "106200" in text, doc
        assert "44400" not in text, doc


def test_documented_evaluation_filename_exists_and_validates(repo, tmp_path, capsys, monkeypatch):
    """Every document names eval-unseen-ai-S-run00.jsonl; a smoke run must write it and it must validate."""
    import re

    monkeypatch.setenv("HUMANPLAY_REPO_ROOT", str(repo))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert main(["run", "fresh", "--config", str(repo / SMOKE), "--offline", "--out", str(tmp_path)]) == 0
    capsys.readouterr()
    (run_dir,) = (tmp_path / "data" / "fresh").iterdir()
    written = {p.name for p in (run_dir / "outcomes").iterdir()}
    assert {DOCUMENTED_EVAL_FILE, "eval-unseen-ai-E-run00.jsonl"} == {n for n in written if n.startswith("eval-")}
    assert (tmp_path / "traces" / "fresh" / run_dir.name / DOCUMENTED_EVAL_FILE).is_file()
    assert main(["validate", "records", "game_outcome", str(run_dir / "outcomes" / DOCUMENTED_EVAL_FILE)]) == 0
    assert capsys.readouterr().out.startswith("ok")

    for doc in DOCS:
        text = (repo / doc).read_text()
        assert DOCUMENTED_EVAL_FILE in text, doc
        # any concrete eval file a document names is one the smoke run really writes
        for name in re.findall(r"eval-[a-z-]+-[HSE]-run\d\d\.jsonl", text):
            assert name in written, (doc, name)
        # the runtime requirements and the scope of the two model flags are stated
        assert "placeholder" in text and "heldout_opponent" in text, doc
        assert "live human adapter" in text.lower() or "live_human" in text, doc
        assert "--heldout-model" in text and "training roles" in text, doc
