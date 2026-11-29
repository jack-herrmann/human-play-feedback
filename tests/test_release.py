"""Data-release manifest, import plan and privacy checker. All record values are synthetic."""

import gzip
import json

import pytest
import yaml

from conftest import outcome_dict
from humanplay.cli import main
from humanplay.release import privacy
from humanplay.release.examples import list_archived_examples, relabel_violations
from humanplay.release.importer import load_manifest, plan_import
from humanplay.schemas import GameOutcome, HumanAggregate, ReleaseManifest

MANIFEST = "release/data_release_manifest.yaml"
ROOT = "/Volumes/Project Archive/Migration-2026-12-04/Home"
KB = f"{ROOT}/.aside/u/0/research/amog-research-kb/97_explorer_agents/build"
GAME = f"{KB}/accept/games/luna-CC-s401"
SMOKE = f"{ROOT}/amonggpt-experiments/si-lab/runs/N2-smoke/n2-terra-smoke8k-opp-s5299"


@pytest.fixture
def manifest(repo):
    return load_manifest(repo / MANIFEST)


def test_manifest_records_exact_paths_and_labels(manifest):
    assert manifest.archive_root == ROOT
    by_id = {e.entry_id: e for e in manifest.entries}
    paths = {e.entry_id: [s.path for s in e.source_paths] for e in manifest.entries}
    assert paths["explorer-acceptance-completed-games"] == [f"{KB}/{d}/games" for d in ("accept", "accept2", "accept3")]
    assert by_id["explorer-acceptance-completed-games"].expected_count == 276
    assert paths["explorer-acceptance-luna-CC-s401"] == [
        f"{GAME}/live-mind-401-mvz9r05v.jsonl.gz",
        f"{GAME}/live-mind-401-mvz9r05v.summary.json",
        f"{GAME}/measure.json",
    ]
    assert paths["live-runner-smoke-n2-terra-smoke8k-opp-s5299"] == [SMOKE]
    for entry in manifest.entries:
        assert entry.phase == "archived_example" and entry.pool == "AI_only"
        assert entry.paper_condition is None and entry.is_paper_result is False
        assert entry.source_collection in {"explorer_acceptance", "live_runner_smoke"}
        assert entry.source_condition == f"ai_only_{entry.source_collection.value}"
        # Nothing was read from disk, so nothing may claim to be verified, hashed or released.
        assert entry.provenance_basis == "attested_in_task_brief"
        assert entry.eligibility == "eligible_pending_checks" and entry.release_status == "import_pending"
        assert all(s.sha256 is None for s in entry.source_paths)
    assert by_id["explorer-acceptance-completed-games"].release_form == "compressed_summary"
    assert by_id["explorer-acceptance-luna-CC-s401"].release_form == "full_trace"
    human = manifest.human_release
    assert human.redacted_human_transcripts_found is False
    assert (human.transcript_release, human.release_form) == ("forbidden", "aggregate_only")


@pytest.mark.parametrize(
    "path, value",
    [
        (("entries", 0, "source_condition"), "S"),
        (("entries", 0, "source_condition"), "ai_only_live_runner_smoke"),
        (("entries", 0, "source_collection"), "E"),
        (("entries", 0, "paper_condition"), "E"),
        (("entries", 0, "is_paper_result"), True),
        (("entries", 0, "phase"), "evaluation"),
        (("entries", 0, "pool"), "human_present"),
        (("entries", 0, "release_status"), "released"),
        (("entries", 0, "eligibility"), "eligible"),
        (("entries", 0, "source_paths", 0, "path"), "/tmp/elsewhere/games"),
        (("entries", 0, "source_paths", 0, "path"), "relative/games"),
        (("human_release", "release_form"), "redacted_transcripts"),
        (("human_release", "redacted_human_transcripts_found"), True),
        (("human_release", "min_cell_size"), 1),
    ],
)
def test_manifest_refuses_relabelling_and_unsupported_claims(repo, path, value):
    data = yaml.safe_load((repo / MANIFEST).read_text())
    node = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError):
        ReleaseManifest.model_validate(data)


def test_unmounted_archive_reports_unavailable_and_writes_nothing(manifest, tmp_path):
    plan = plan_import(manifest, archive_root=tmp_path / "not-mounted")
    assert plan.archive_status == "archive_unavailable"
    assert plan.writes_to_archive is False and plan.records_written == 0
    assert {e.status for e in plan.entries} == {"archive_unavailable"}
    assert all(e.observed_count is None for e in plan.entries)
    assert all(p.status == "archive_unavailable" and p.sha256 is None for e in plan.entries for p in e.paths)
    assert not (tmp_path / "not-mounted").exists() and list(tmp_path.iterdir()) == []
    listing = list_archived_examples(manifest, archive_root=tmp_path / "not-mounted")
    assert listing.archive_status == "archive_unavailable"
    assert listing.evidence_scope == "archived_example" and listing.is_paper_result is False
    assert listing.paper_conditions_covered == []


def _fake_archive(manifest, root, n_games):
    """Synthetic stand-in tree, built in tmp_path only, to exercise the read-only probe."""
    for entry in manifest.entries:
        for source in entry.source_paths:
            target = root / manifest.relative(source.path)
            if source.role in {"games_dir", "run_dir"}:
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                if source.role == "transcript":
                    with gzip.open(target, "wt") as handle:
                        handle.write("{}\n")
                else:
                    target.write_text("{}")
    games = root / manifest.relative(manifest.entries[0].source_paths[1].path)
    for i in range(n_games - 1):  # one transcript already exists under accept/games
        (games / f"g{i}").mkdir()
        with gzip.open(games / f"g{i}" / "t.jsonl.gz", "wt") as handle:
            handle.write("{}\n")


def test_probe_counts_transcripts_and_never_modifies_the_archive(manifest, tmp_path):
    root = tmp_path / "Home"
    _fake_archive(manifest, root, n_games=276)
    before = sorted((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*"))
    plan = plan_import(manifest, archive_root=root, do_hash=True)
    assert plan.archive_status == "available"
    assert [e.status for e in plan.entries] == ["ready", "ready", "ready"]
    assert plan.entries[0].observed_count == 276
    assert all(len(p.sha256) == 64 for p in plan.entries[1].paths)
    assert sorted((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*")) == before

    (root / manifest.relative(manifest.entries[1].source_paths[2].path)).unlink()
    (root / manifest.relative(manifest.entries[0].source_paths[1].path) / "g0" / "t.jsonl.gz").unlink()
    plan = plan_import(manifest, archive_root=root)
    assert [e.status for e in plan.entries] == ["count_mismatch", "missing_files", "ready"]
    assert plan.entries[0].observed_count == 275


def ai_trace():
    return {
        "export_kind": "ai_trace",
        "entry_id": "explorer-acceptance-luna-CC-s401",
        "source_collection": "explorer_acceptance",
        "source_condition": "ai_only_explorer_acceptance",
        "phase": "archived_example",
        "pool": "AI_only",
        "paper_condition": None,
        "archive_ref": {"archive_id": "arch", "relative_path": "build/accept/games/x/t.jsonl.gz", "sha256": None},
        "seats": [{"seat": 0, "role": "crewmate", "controller": "llm", "model_label": "synthetic"}],
        "events": [{"index": 0, "round": 1, "phase": "discussion", "kind": "action", "seat": 0, "content": "I was in the lab."}],
    }


def codes(violations):
    return {v.code for v in violations}


def test_ai_trace_export_allowlist():
    assert privacy.check_export(ai_trace(), "ai_trace") == []

    def broken(**changes):
        record = ai_trace()
        record.update(changes)
        return codes(privacy.check_export(record, "ai_trace"))

    assert "pool_not_ai_only" in broken(pool="human_present")
    assert "relabelled_as_paper_condition" in broken(paper_condition="S")
    assert "relabelled_as_paper_condition" in broken(source_condition="E")
    assert "relabelled_source_condition" in broken(source_collection="live_runner_smoke")
    assert "unknown_source_collection" in broken(source_collection="S")
    assert "key_not_allowlisted" in broken(operator_notes="x")
    assert "human_trace_export_forbidden" in broken(condition="H")
    assert "archive_ref_not_relative" in broken(archive_ref={"archive_id": "a", "relative_path": "/Volumes/x"})
    assert "missing_field" in codes(privacy.check_export({"export_kind": "ai_trace"}, "ai_trace"))

    def with_event(**changes):
        record = ai_trace()
        record["events"][0].update(changes)
        return codes(privacy.check_export(record, "ai_trace"))

    assert "human_trace_export_forbidden" in with_event(kind="human_action")
    assert "identifier_pattern_email" in with_event(content="write to someone@example.org")
    assert "identifier_pattern_ipv4" in with_event(payload={"peer": "192.0.2.7"})
    assert "identifier_key" in with_event(payload={"user_id": 4})
    assert "key_not_allowlisted" in with_event(annotator_id="anon-1")
    record = ai_trace()
    record["seats"][0]["controller"] = "human"
    assert {"pool_not_ai_only", "human_trace_export_forbidden"} <= codes(privacy.check_export(record, "ai_trace"))


def aggregate(**changes):
    record = {
        "record_type": "human_aggregate", "origin": "fresh", "run_id": "20260101T000000Z-aaaaaaaa",
        "condition": "H", "phase": "evaluation", "metric": "team_win_rate",
        "value": 0.5, "ci_low": 0.3, "ci_high": 0.7, "n_units": 40, "n_games": 40, "n_participants": 12,
    }
    record.update(changes)
    return record


def test_human_aggregate_has_no_free_text_or_identifiers():
    assert privacy.check_export(aggregate(), "human_aggregate") == []
    HumanAggregate.model_validate(aggregate())
    check = lambda **changes: codes(privacy.check_export(aggregate(**changes), "human_aggregate"))
    assert check(annotator_id="anon-1") == {"key_not_allowlisted", "identifier_key", "free_text"}
    assert "key_not_allowlisted" in check(game_id="g1")
    assert "key_not_allowlisted" in check(note="played late at night")
    assert "key_not_allowlisted" in check(content="I was doing tasks.")
    assert "free_text" in check(metric="what the player said")
    assert "free_text" in check(run_id="jack-laptop-run")
    assert "free_text" in check(value="about half")
    assert "nested_value" in check(value={"by_player": {"p1": 1.0}})
    assert "small_cell" in check(n_participants=3)
    assert "small_cell" in check(n_games=1, n_units=1)
    assert "schema" in check(condition="H", origin="archived")  # run_id not allowed for archived
    # A human-present trace is refused whichever kind it is submitted as.
    human_trace = {**ai_trace(), "condition": "H"}
    assert privacy.check_export(human_trace, "human_aggregate") != []
    assert "human_trace_export_forbidden" in codes(privacy.check_export(human_trace, "ai_trace"))
    for name, field in HumanAggregate.model_fields.items():
        assert field.annotation is not str, f"{name} would accept free text"


def test_archived_examples_cannot_enter_hse_examples(manifest, repo, tmp_path, capsys, monkeypatch):
    def archived(path):
        lineage = {"origin": "archived", "archive_ref": {"archive_id": "arch", "relative_path": path}}
        return GameOutcome.model_validate(outcome_dict("g-" + str(abs(hash(path)) % 9999), "S", True, lineage))

    inside = [
        ".aside/u/0/research/amog-research-kb/97_explorer_agents/build/accept2/games/x/t.jsonl.gz",
        ".aside/u/0/research/amog-research-kb/97_explorer_agents/build/accept/games/luna-CC-s401/measure.json",
        "amonggpt-experiments/si-lab/runs/N2-smoke/n2-terra-smoke8k-opp-s5299/game.json",
        "Migration-2026-12-04/Home/amonggpt-experiments/si-lab/runs/N2-smoke/n2-terra-smoke8k-opp-s5299/game.json",
    ]
    assert len(relabel_violations([archived(p) for p in inside], manifest)) == len(inside)
    assert relabel_violations([archived("other-collection/games/x.jsonl")], manifest) == []
    assert relabel_violations([GameOutcome.model_validate(outcome_dict())], manifest) == []

    monkeypatch.setenv("HUMANPLAY_REPO_ROOT", str(repo))
    source = tmp_path / "outcomes.jsonl"
    source.write_text(json.dumps(archived(inside[0]).model_dump(mode="json")) + "\n")
    out = tmp_path / "ex.json"
    assert main(["offline", "examples", "--outcomes", str(source), "--per-cell", "1", "--out", str(out), "--allow-shortfall"]) == 1
    assert "not H/S/E lineages" in capsys.readouterr().err and not out.exists()


def test_release_cli(repo, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HUMANPLAY_REPO_ROOT", str(repo))
    gone = str(tmp_path / "unmounted")
    assert main(["release", "manifest"]) == 0
    capsys.readouterr()
    assert main(["release", "plan", "--archive-root", gone]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["archive_status"] == "archive_unavailable"
    assert "archive_unavailable" in captured.err
    assert main(["release", "plan", "--archive-root", gone, "--require-archive"]) == 4
    capsys.readouterr()
    assert main(["offline", "archived-examples", "--archive-root", gone]) == 0
    captured = capsys.readouterr()
    listing = json.loads(captured.out)
    assert listing["evidence_scope"] == "archived_example" and listing["is_paper_result"] is False
    assert {e["paper_condition"] for e in listing["examples"]} == {None}
    assert "NOT H/S/E PAPER RESULTS" in captured.err
    assert main(["validate", "records", "data_release_manifest", str(repo / MANIFEST)]) == 0

    good, bad = tmp_path / "good.jsonl", tmp_path / "bad.jsonl"
    good.write_text(json.dumps(aggregate()) + "\n")
    bad.write_text(json.dumps(aggregate(annotator_id="anon-1")) + "\n")
    assert main(["release", "check-export", "--kind", "human_aggregate", str(good)]) == 0
    assert main(["release", "check-export", "--kind", "human_aggregate", str(bad)]) == 1
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps(ai_trace()))
    assert main(["release", "check-export", "--kind", "ai_trace", str(trace)]) == 0
    assert main(["release", "check-export", "--kind", "human_aggregate", str(trace)]) == 1
