"""End-to-end runner tests on the offline scripted backend (no network, not model results)."""

import json
from pathlib import Path

import pytest

from humanplay import experiment as ex
from humanplay.io import read_jsonl
from humanplay.models import (
    HumanReplayData,
    HumanReplayError,
    MissingAPIKeyError,
    ModelCallError,
    OpenRouterChatClient,
    RarityTable,
    parse_choice,
)
from humanplay.runner.openrouter import OpenRouterSettings
from humanplay.schemas import GameOutcome, LLMConfig, Preference, ReplayPoint, Trace

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "human_replay_synthetic.jsonl"


def tiny(conditions, pools=("unseen_ai",), games_per_pool=3, **overrides):
    data = ex.load_config(REPO / "experiments" / "runner" / "smoke.yaml").model_dump(mode="json")
    data.update(conditions=conditions, **overrides)
    data["optimization"].update(stages=[{"candidates": 3, "games": 2}, {"candidates": 2, "games": 2}],
                                probes_per_round=2, n_rounds=2)
    data["evaluation"].update(games_per_pool=games_per_pool, test_pools=list(pools), period_size=2)
    data["execution"]["max_llm_calls"] = None
    if "H" in conditions or "human_present" in pools:
        data["human_replay"] = {"adapter": "archived_replay", "path": str(FIXTURE), "n_seats": 1,
                                "allow_synthetic": True}
    return ex.RunConfig.model_validate(data)


def run(cfg, out, **kwargs):
    experiment = ex.prepare(cfg, offline=True, out=out, root=REPO, **kwargs)
    experiment.log = lambda line: None
    return experiment, experiment.run()


def load(experiment):
    data, traces = experiment.data_dir, experiment.trace_dir
    outcomes = [o for d in ("outcomes", "probe_outcomes") for p in sorted((data / d).glob("*.jsonl"))
                for o in read_jsonl(p, GameOutcome)]
    all_traces = [t for p in sorted(traces.glob("*.jsonl")) for t in read_jsonl(p, Trace)]
    started = [json.loads(line) for line in (data / "games_started.jsonl").read_text().splitlines()]
    return outcomes, all_traces, started


def test_paper_design_is_780_games_per_round_10_rounds_and_800_games_per_pool():
    cfg = ex.load_config(REPO / "experiments" / "runner" / "full.yaml")
    assert [(s.candidates, s.games) for s in cfg.optimization.stages] == ex.PAPER_STAGES
    assert cfg.optimization.games_per_round == 780 and cfg.optimization.n_rounds == 10
    assert cfg.conditions == ["H", "S", "E"] and cfg.n_runs == 3
    assert cfg.evaluation.games_per_pool == ex.PAPER_EVAL_GAMES_PER_POOL == 800
    assert tuple(cfg.evaluation.test_pools) == ex.TEST_POOLS == ("human_present", "unseen_ai")
    # H is in the design; human seats are an explicit runtime requirement, never dropped silently
    assert cfg.human_replay.adapter == "live_human" and cfg.needs_human
    with pytest.raises(ex.Refused, match="no live HumanSeatAdapter"):
        ex.prepare(cfg, offline=False, out=None, root=REPO)
    unset = cfg.model_copy(update={"human_replay": ex.HumanConfig()})
    with pytest.raises(ex.Refused, match="human_replay.adapter is not set"):
        ex.prepare(unset, offline=False, out=None, root=REPO)
    # opponent and optimizer have defaults; the held-out opponent stays a separate, unset role
    assert cfg.models["opponent"].slug == cfg.models["optimizer"].slug == cfg.models["player"].slug
    assert cfg.models["heldout_opponent"].slug.startswith("placeholder/")
    ai_only = cfg.model_copy(update={"conditions": ["S", "E"], "evaluation": cfg.evaluation.model_copy(
        update={"test_pools": ["unseen_ai"]})})
    with pytest.raises(ex.Refused, match="slug not set for: heldout_opponent"):
        ex.prepare(ai_only, offline=False, out=None, root=REPO)


def test_design_check_agrees_with_the_runner_config():
    import subprocess
    import sys

    done = subprocess.run([sys.executable, str(REPO / "experiments" / "paper_spec" / "build_figure_specs.py"),
                           "--check"], capture_output=True, text=True, cwd=REPO)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("consistent:")


def test_smoke_config_stays_small(capsys):
    smoke = REPO / "experiments" / "runner" / "smoke.yaml"
    assert ex.main(["plan", "--config", str(smoke)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["total_games"] == 14 and plan["evaluation_games"] == 4 and plan["max_llm_calls"] == 3000
    assert plan["focal_seats_per_game"] == 1
    assert ex.main(["plan", "--config", str(REPO / "experiments" / "runner" / "full.yaml")]) == 0
    full = json.loads(capsys.readouterr().out)
    assert full["evaluation_games_per_trained_run_per_pool"] == 800
    assert full["matched_baseline_games_per_trained_run_per_pool"] == 800
    assert full["evaluation_games"] == 9 * 2 * 2 * 800 == 28800
    assert full["optimization_games_per_condition_run"] == 7800
    assert full["total_games"] == 9 * (7800 + 800) + 28800 == 106200


def test_slots_balance_focal_seat_and_role():
    cfg = tiny(["S"])
    gc = ex.GameConfig.from_dict(cfg.game)
    slots = ex.plan_slots(gc, ["crew", "saboteur"], 40, 7, "x")
    assert slots == ex.plan_slots(gc, ["crew", "saboteur"], 40, 7, "x")
    assert slots != ex.plan_slots(gc, ["crew", "saboteur"], 40, 8, "x")
    assert len({s.seed for s in slots}) == 40
    by_seat_role = {}
    for slot in slots:
        assert ex.Game(gc, slot.seed).team(slot.focal_seat) == ex.TEAM_OF_ROLE[slot.focal_role]
        by_seat_role[slot.focal_seat, slot.focal_role] = by_seat_role.get((slot.focal_seat, slot.focal_role), 0) + 1
    assert len(by_seat_role) == gc.n_players * 2 and set(by_seat_role.values()) == {4}    # 40 = 4 x (5 seats x 2 roles)
    assert sum(s.focal_role == "saboteur" for s in slots) == 20                           # not the 1-in-5 deal rate
    uneven = ex.plan_slots(gc, ["crew", "saboteur"], 13, 7, "y")
    counts = [sum((s.focal_seat, s.focal_role) == key for s in uneven) for key in by_seat_role]
    assert max(counts) - min(counts) <= 1


def test_end_to_end_all_conditions(tmp_path):
    cfg = tiny(["H", "S", "E"], pools=("human_present", "unseen_ai"))
    experiment, summary = run(cfg, tmp_path)
    assert summary["status"] == "complete" and summary["backend"] == "offline_scripted"
    assert summary["run_id"].startswith("offline-") and "not model results" in summary["note"]
    assert summary["human_adapter"] == "archived_replay" and summary["test_pools"] == ["human_present", "unseen_ai"]
    per_round = cfg.optimization.games_per_round
    assert per_round == 10
    assert summary["counts"]["optimization_games"] == 3 * 2 * per_round
    # per trained run and pool: 3 trained games + 3 matched baseline games
    assert summary["counts"]["evaluation_games"] == 3 * 2 * (3 + 3)
    assert {(e["training_condition"], e["run"], e["test_population"]) for e in summary["evaluation"]} == {
        (c, 0, p) for c in "HSE" for p in ("human_present", "unseen_ai")}
    assert all(e["trained"]["n_games"] == e["matched_baseline"]["n_games"] == 3 for e in summary["evaluation"])

    data = experiment.data_dir
    # the backend label is in the resolved config too, not only in the summary
    resolved = json.loads((data / "config.resolved.json").read_text())
    assert resolved["backend"] == "offline_scripted" == json.loads((data / "summary.json").read_text())["backend"]
    assert {k: v for k, v in resolved.items() if k != "backend"} == cfg.model_dump(mode="json")
    outcomes, all_traces, started = load(experiment)
    assert len(outcomes) == len(all_traces) == len(started) == summary["counts"]["started_games"]
    assert len(outcomes) == 3 * 2 * per_round + summary["counts"]["probe_games"] + 36
    trace_of = {t.game_id: t for t in all_traces}
    n_players = ex.GameConfig.from_dict(cfg.game).n_players

    # (1) one focal seat per game, in every trace and outcome; only that seat has the prompt under test
    for o in outcomes:
        t = trace_of[o.game_id]
        assert o.focal_seat is not None and (o.focal_seat, o.focal_role) == (t.focal_seat, t.focal_role)
        assert [s.seat for s in o.seats if s.is_focal] == [o.focal_seat]
        focal = o.seats[o.focal_seat]
        assert (focal.controller, focal.llm_config_id, focal.role) == ("llm", "player", o.focal_role)
        assert focal.prompt_version_id == t.prompt_version_id
        others = [s for s in o.seats if not s.is_focal]
        assert all(s.prompt_version_id in (None, "p-opponent") for s in others)
        assert all(s.llm_config_id in (None, "opponent", "heldout-opponent") for s in others)
        setup = t.events[0].payload
        assert (setup["focal_seat"], setup["focal_role"]) == (o.focal_seat, o.focal_role)
        assert (o.status, o.test_population, o.opponent_family) == (t.status, t.test_population, t.opponent_family)
        assert o.score == float(o.focal_won)
    opt = [o for o in outcomes if o.phase.value == "optimization"]
    assert {o.focal_role for o in opt} == {"crew", "saboteur"} and len({o.focal_seat for o in opt}) > 1

    # (2) E: exactly one explorer seat, never the focal seat; no explorer anywhere else
    for o in outcomes:
        explorers = [s.seat for s in o.seats if s.is_explorer]
        if o.training_condition.value == "E" and o.phase.value == "optimization":
            assert explorers == [o.explorer_seat] and o.explorer_seat != o.focal_seat
            assert trace_of[o.game_id].explorer_seat == o.explorer_seat
            assert {e.seat for e in trace_of[o.game_id].events
                    if e.kind == "explorer_branch" and "legal_signatures" in e.payload} <= {o.explorer_seat}
        else:
            assert explorers == [] and o.explorer_seat is None
            assert not any(e.kind == "explorer_branch" for e in trace_of[o.game_id].events)
    assert any(e.kind == "explorer_branch" for t in all_traces for e in t.events)

    # (3) training condition and test population are separate; humans only where the environment has them
    for o in outcomes:
        humans = [s for s in o.seats if s.controller == "human"]
        if o.phase.value == "optimization":
            assert o.test_population is None and o.opponent_family == "gpt-4o-mini"
            assert len(humans) == (1 if o.training_condition.value == "H" else 0)
        else:
            assert o.test_population in ("human_present", "unseen_ai")
            assert len(humans) == (1 if o.test_population == "human_present" else 0)
        assert all(s.human_source == "archived_replay" and not s.is_focal for s in humans)
        assert o.human_adapter == ("archived_replay" if humans else None)
        for e in trace_of[o.game_id].events:
            assert (e.kind == "human_action") == (e.seat in {s.seat for s in humans} and e.kind in ("human_action",))
            if e.kind == "human_action":
                assert e.payload["human_adapter"] == "archived_replay" and e.payload["replay"]["live"] is False
            if e.kind == "llm_call":
                assert e.payload["provider"] == "offline-scripted" and e.llm_call.prompt_sha256

    # (3, 6) evaluation: matched, interleaved baseline; unseen_ai uses the held-out opponent only
    evals = [o for o in outcomes if o.phase.value == "evaluation"]
    pairs = {}
    for o in evals:
        pairs.setdefault(o.match_id, []).append(o)
    assert len(pairs) == 18
    for trained, baseline in pairs.values():
        assert baseline.training_condition.value == "baseline" and trained.training_condition.value in "HSE"
        assert baseline.game_id == trained.game_id + "-baseline"
        key = lambda o: (o.test_population, o.period, o.seed, o.focal_seat, o.focal_role, o.opponent_family,
                         o.human_adapter, [(s.seat, s.role, s.controller, s.llm_config_id) for s in o.seats])
        assert key(trained) == key(baseline)
    for path in (data / "outcomes").glob("eval-*.jsonl"):     # interleaved in the job order, period by period
        rows = read_jsonl(path, GameOutcome)
        assert [r.training_condition.value == "baseline" for r in rows] == [False, True] * 3
        assert [r.period for r in rows] == [0, 0, 0, 0, 1, 1]
    for o in evals:
        models = {s.llm_config_id for s in o.seats if not s.is_focal and s.controller == "llm"}
        if o.test_population == "unseen_ai":
            assert models == {"heldout-opponent"} and o.opponent_family == "llama-3.1-8b"
            assert trace_of[o.game_id].events[0].payload["opponent_model"] == "meta-llama/llama-3.1-8b-instruct"
            assert {e.payload["model_requested"] for e in trace_of[o.game_id].events
                    if e.kind == "llm_call" and e.seat != o.focal_seat} <= {"meta-llama/llama-3.1-8b-instruct"}
        else:
            assert models == {"opponent"} and o.opponent_family == "gpt-4o-mini"
    assert all("heldout-opponent" not in {s.llm_config_id for s in o.seats} for o in opt)
    by_pool = {}
    for o in evals:   # every trained prompt plays the same slots within a pool
        by_pool.setdefault((o.test_population, o.training_condition.value), []).append((o.seed, o.focal_seat))
    for pool in ("human_present", "unseen_ai"):
        assert len({tuple(sorted(by_pool[pool, c])) for c in "HSE"}) == 1
    frozen = json.loads((data / "frozen_prompts.json").read_text())
    assert len(frozen["entries"]) == 4 and all(len(e["sha256"]) == 64 for e in frozen["entries"])
    assert frozen["test_pools"]["unseen_ai"]["opponent_model_role"] == "heldout_opponent"

    points = [r for p in (data / "replay_points").glob("*.jsonl") for r in read_jsonl(p, ReplayPoint)]
    prefs = [r for p in (data / "preferences").glob("*.jsonl") for r in read_jsonl(p, Preference)]
    assert points and len(points) == len(prefs) == summary["counts"]["preferences"]
    assert {p.source for p in prefs if p.condition.value == "E"} <= {"explorer"}
    assert all(p.option_a.text != p.option_b.text for p in prefs)
    branches = [t for t in all_traces if t.parent_replay_point_id]
    assert len(branches) == 2 * len(points) == summary["counts"]["probe_games"]
    assert {t.parent_replay_point_id for t in branches} == {p.replay_point_id for p in points}
    parent_of = {p.replay_point_id: p for p in points}
    for t in branches:     # a branch keeps its parent's focal seat and explorer seat
        parent = trace_of[parent_of[t.parent_replay_point_id].game_id]
        assert (t.focal_seat, t.focal_role, t.explorer_seat) == (parent.focal_seat, parent.focal_role, parent.explorer_seat)
        assert parent_of[t.parent_replay_point_id].seat == t.focal_seat
    tournament = [json.loads(line) for line in (data / "tournament.jsonl").read_text().splitlines()]
    assert len(tournament) == 3 * 2 * 2 and [len(t["ranking"]) for t in tournament[:2]] == [3, 2]


def test_candidates_of_a_stage_share_seed_focal_seat_and_role(tmp_path):
    experiment, _ = run(tiny(["S"]), tmp_path)
    stage = read_jsonl(experiment.data_dir / "outcomes" / "opt-S-run00-round00-stage0.jsonl", GameOutcome)
    per_candidate = {}
    for o in stage:
        per_candidate.setdefault(o.seats[o.focal_seat].prompt_version_id, []).append((o.seed, o.focal_seat, o.focal_role))
    assert len(per_candidate) == 3 and len({tuple(v) for v in per_candidate.values()}) == 1


def test_unresolved_games_have_no_winner_and_score_zero_for_both_roles(tmp_path):
    # nobody can finish in 2 ticks: every game hits the tick limit
    cfg = tiny(["S"], game={"n_players": 5, "n_hidden": 1, "tasks_per_player": 2, "max_ticks": 2,
                            "discussion_rounds": 1, "kill_cooldown": 50, "sabotage_cooldown": 50,
                            "emergency_meetings_per_player": 0})
    experiment, summary = run(cfg, tmp_path)
    outcomes, traces, started = load(experiment)
    assert summary["status"] == "complete" and summary["counts"]["unresolved_games"] == len(outcomes) > 0
    assert {o.focal_role for o in outcomes} == {"crew", "saboteur"}       # the hidden role gets no timeout win
    for o in outcomes:
        assert (o.status, o.end_reason, o.winning_team, o.score, o.focal_won) == (
            "unresolved", "max_ticks", None, 0.0, False)
        assert not any(s.won for s in o.seats)
    assert all(t.status == "unresolved" for t in traces)
    assert all(e["trained"]["focal_wins"] == 0 and e["trained"]["unresolved"] == 3 for e in summary["evaluation"])
    with pytest.raises(ValueError, match="timeout_winner"):
        tiny(["S"], game={"n_players": 5, "n_hidden": 1, "timeout_winner": "hidden"})


class WaitThenSabotage:
    """Scripted client: saboteurs start a sabotage when they can, everybody else waits."""

    backend = "test_scripted"

    def __init__(self):
        from humanplay.models import ModelReply, Usage
        self.usage, self.reply = Usage(), ModelReply

    def call(self, llm, messages, seed=None, tags=None):
        self.usage.reserve()
        if (tags or {}).get("kind") == "optimizer":
            return self.reply(text="<guidance>wait</guidance>")
        options = messages[-1]["content"].split("Legal options:\n")[1].split("\n\n")[0].splitlines()
        wanted = next((o for o in options if "sabotage reactor" in o), None) or next(
            (o for o in options if o.endswith(": wait") or o.endswith(": vote_skip") or o.endswith(": pass")), options[0])
        return self.reply(text=json.dumps({"choice": int(wanted.split(":")[0])}))


def test_lethal_sabotage_is_a_real_hidden_win(tmp_path):
    cfg = tiny(["S"], game={"n_players": 5, "n_hidden": 1, "tasks_per_player": 2, "max_ticks": 12,
                            "sabotage_timer": 3, "sabotage_cooldown": 2, "kill_cooldown": 50})
    experiment = ex.Experiment(cfg, WaitThenSabotage(), root=tmp_path, run_id="test-sabotage")
    experiment.log = lambda line: None
    experiment.run()
    outcomes, _, _ = load(experiment)
    assert outcomes and {o.end_reason for o in outcomes} == {"sabotage_timeout"}
    for o in outcomes:
        assert (o.status, o.winning_team) == ("resolved", "hidden")
        assert o.score == (1.0 if o.focal_role == "saboteur" else 0.0)
    assert {o.score for o in outcomes} == {0.0, 1.0}


def test_started_games_are_recorded_before_play_and_survive_interruption(tmp_path):
    seen = []

    class Checking(ex.GamePlayer):
        def play(self, job, table=None):
            result = super().play(job, table)
            seen.append(job.game_id)
            return result

    cfg = tiny(["S"])
    cfg = cfg.model_copy(update={"execution": cfg.execution.model_copy(update={"max_llm_calls": 50, "max_workers": 1})})
    experiment = ex.prepare(cfg, offline=True, out=tmp_path, root=REPO)
    experiment.log = lambda line: None
    started_path = experiment.data_dir / "games_started.jsonl"
    inner = experiment.player.on_start

    def on_start(record):          # the start line is on disk before the game makes its first model call
        calls_before = experiment.client.usage.calls
        inner(record)
        assert json.loads(started_path.read_text().splitlines()[-1])["game_id"] == record["game_id"]
        assert record["game_id"] not in seen and experiment.client.usage.calls == calls_before
        assert record["focal_seat"] is not None and record["focal_role"] in ("crew", "saboteur")

    experiment.player.on_start = on_start
    summary = experiment.run()
    assert summary["status"] == "aborted" and "BudgetExceeded" in summary["error"]
    assert summary["llm_usage"]["calls"] == 50
    outcomes, traces, started = load(experiment)
    # every started game has a start line, a trace and an outcome, including the interrupted one
    assert [r["game_id"] for r in started] == [o.game_id for o in outcomes] == [t.game_id for t in traces]
    assert summary["counts"]["started_games"] == len(started) == summary["counts"]["optimization_games"]
    interrupted = [o for o in outcomes if o.end_reason == "interrupted"]
    assert len(interrupted) == summary["counts"]["interrupted_games"] == 1 and interrupted[0] is outcomes[-1]
    assert (interrupted[0].status, interrupted[0].winning_team, interrupted[0].score) == ("unresolved", None, 0.0)
    last = {t.game_id: t for t in traces}[interrupted[0].game_id]
    assert last.status == "unresolved" and last.events[-1].content == "interrupted"
    assert last.events[-1].payload["error"] == "BudgetExceeded"


class TerminalPerson:
    def __init__(self):
        self.asked = []

    def act(self, game_id, seat, observation):
        self.asked.append((game_id, seat))
        return "0"


def test_human_adapter_is_explicit_and_replay_is_never_live(tmp_path):
    cfg = tiny(["H"], pools=("human_present",), games_per_pool=1)
    data = cfg.model_dump(mode="json")
    # no adapter: refused, for the training condition and for the test pool alike
    for conditions, pools in ((["H"], ["unseen_ai"]), (["S"], ["human_present"])):
        blank = {**data, "conditions": conditions, "human_replay": {"adapter": None, "path": None},
                 "evaluation": {**data["evaluation"], "test_pools": pools}}
        with pytest.raises(ex.Refused, match="human_replay.adapter is not set"):
            ex.prepare(ex.RunConfig.model_validate(blank), offline=True, out=tmp_path, root=REPO)
    with pytest.raises(ValueError, match="needs human_replay.path"):
        ex.HumanConfig(adapter="archived_replay")
    with pytest.raises(ValueError, match="only valid with adapter: archived_replay"):
        ex.HumanConfig(adapter="live_human", path=str(FIXTURE))     # a replay file cannot pose as live people
    live = ex.RunConfig.model_validate({**data, "human_replay": {"adapter": "live_human", "n_seats": 1}})
    with pytest.raises(ex.Refused, match="no live HumanSeatAdapter"):
        ex.prepare(live, offline=True, out=tmp_path, root=REPO)

    person = TerminalPerson()
    experiment, summary = run(live, tmp_path / "live", live_human=person)
    outcomes, traces, _ = load(experiment)
    assert summary["status"] == "complete" and summary["human_adapter"] == "live_human" and person.asked
    assert summary["human_replay"] is None
    assert all(o.human_adapter == "live_human" for o in outcomes)
    assert {s.human_source for o in outcomes for s in o.seats if s.controller == "human"} == {"live_human"}
    assert {(t.game_id, e.seat) for t in traces for e in t.events if e.kind == "human_action"} == set(person.asked)
    assert all(e.payload["live"]["live"] is True and "replay" not in e.payload
               for t in traces for e in t.events if e.kind == "human_action")

    replay, summary = run(cfg, tmp_path / "replay")
    outcomes, traces, started = load(replay)
    assert summary["human_adapter"] == "archived_replay" and summary["human_replay"]["source"] == "synthetic_fixture"
    assert {o.human_adapter for o in outcomes} == {"archived_replay"}
    assert {r["human_adapter"] for r in started} == {"archived_replay"}
    assert all(t.events[0].payload["human_adapter"] == "archived_replay" for t in traces)


def test_unseen_ai_needs_a_held_out_opponent_model(tmp_path):
    data = tiny(["S"]).model_dump(mode="json")
    same = {**data, "models": {**data["models"], "heldout_opponent": {**data["models"]["heldout_opponent"],
                                                                      "slug": data["models"]["opponent"]["slug"]}}}
    with pytest.raises(ValueError, match="held-out opponent model"):
        ex.RunConfig.model_validate(same)
    with pytest.raises(ValueError, match="must differ"):
        ex.RunConfig.model_validate({**data, "opponent_families": {"training": "a", "unseen_ai": "a"}})
    with pytest.raises(ValueError, match="heldout_opponent"):
        ex.RunConfig.model_validate({**data, "models": {k: v for k, v in data["models"].items()
                                                        if k != "heldout_opponent"}})
    # --model replaces the training roles only, and may not collide with the held-out model
    experiment = ex.prepare(tiny(["S"]), offline=True, out=tmp_path, root=REPO, model="vendor/x")
    assert {k: v.slug for k, v in experiment.cfg.models.items()} == {
        "player": "vendor/x", "opponent": "vendor/x", "optimizer": "vendor/x",
        "heldout_opponent": "meta-llama/llama-3.1-8b-instruct"}
    with pytest.raises(ex.Refused, match="held-out opponent model"):
        ex.prepare(tiny(["S"]), offline=True, out=tmp_path, root=REPO, model="meta-llama/llama-3.1-8b-instruct")


def test_seed_control(tmp_path):
    def fingerprint(cfg, out):
        experiment, summary = run(cfg, out)
        rows = [json.loads(line) for p in sorted((experiment.data_dir / "outcomes").glob("*.jsonl"))
                for line in p.read_text().splitlines()]
        return [(r["game_id"], r["seed"], r["focal_seat"], r["focal_role"], r["winning_team"], r["n_rounds"])
                for r in rows], summary["evaluation"]

    a = fingerprint(tiny(["S", "E"]), tmp_path / "a")
    b = fingerprint(tiny(["S", "E"]), tmp_path / "b")
    c = fingerprint(tiny(["S", "E"], base_seed=8), tmp_path / "c")
    assert a == b
    assert [x[1] for x in a[0]] != [x[1] for x in c[0]]
    two = tiny(["S"], n_runs=2)
    rows, _ = fingerprint(two, tmp_path / "d")
    run0 = {seed for gid, seed, *_ in rows if gid.startswith("S-r0-")}
    run1 = {seed for gid, seed, *_ in rows if gid.startswith("S-r1-")}
    assert run0 and run1 and not run0 & run1


def test_refusals(tmp_path, monkeypatch):
    with pytest.raises(ex.Refused, match="human_replay.adapter is not set"):
        ex.prepare(tiny(["S"]).model_copy(update={"conditions": ["H"]}), offline=True, out=tmp_path, root=REPO)
    synthetic = tiny(["H"]).model_copy(update={"human_replay": ex.HumanConfig(adapter="archived_replay",
                                                                              path=str(FIXTURE))})
    with pytest.raises(ex.Refused, match="synthetic"):
        ex.prepare(synthetic, offline=True, out=tmp_path, root=REPO)
    with pytest.raises(ex.Refused, match="outside the repository"):
        ex.prepare(tiny(["S"]), offline=True, out=REPO / "data" / "fresh", root=REPO)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ex.Refused, match="OPENROUTER_API_KEY"):
        ex.prepare(tiny(["S"]), offline=False, out=tmp_path, root=REPO)
    with pytest.raises(MissingAPIKeyError):
        OpenRouterChatClient(OpenRouterSettings(api_key=None))


def test_call_budget_aborts_cleanly(tmp_path):
    cfg = tiny(["S"])
    cfg = cfg.model_copy(update={"execution": cfg.execution.model_copy(update={"max_llm_calls": 50})})
    experiment, summary = run(cfg, tmp_path)
    assert summary["status"] == "aborted" and "BudgetExceeded" in summary["error"]
    assert summary["llm_usage"]["calls"] == 50
    outcomes, traces, started = load(experiment)
    assert len(outcomes) == len(traces) == len(started) == summary["counts"]["started_games"] > 0
    assert summary["counts"]["interrupted_games"] == sum(o.end_reason == "interrupted" for o in outcomes) >= 1


def test_openrouter_client_request_and_metadata():
    seen, replies = [], [
        (429, b"{}"),
        (200, json.dumps({"id": "gen-1", "model": "vendor/model-x", "provider": "SomeProvider",
                          "choices": [{"message": {"content": '{"choice": 1}'}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 11, "completion_tokens": 3}}).encode()),
    ]

    def transport(url, headers, body, timeout):
        seen.append((url, headers, json.loads(body)))
        return replies[len(seen) - 1]

    client = OpenRouterChatClient(OpenRouterSettings(api_key="test-key-not-real"), transport=transport,
                                  sleep=lambda s: None)
    llm = LLMConfig(config_id="player", slug="vendor/model-x", temperature=0.3, max_output_tokens=50)
    reply = client.call(llm, [{"role": "user", "content": "hi"}], seed=5)
    assert (reply.provider, reply.served_model, reply.response_id) == ("SomeProvider", "vendor/model-x", "gen-1")
    url, headers, body = seen[-1]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert headers["Authorization"] == "Bearer test-key-not-real"
    assert body["model"] == "vendor/model-x" and body["seed"] == 5 and body["temperature"] == 0.3
    assert client.usage.as_dict() == {"calls": 2, "prompt_tokens": 11, "completion_tokens": 3}
    bad = OpenRouterChatClient(OpenRouterSettings(api_key="test-key-not-real"),
                               transport=lambda *a: (401, b'{"error": "no"}'), sleep=lambda s: None)
    with pytest.raises(ModelCallError, match="401"):
        bad.call(llm, [{"role": "user", "content": "hi"}])


def test_parse_choice_and_rarity_table():
    assert parse_choice('Sure: {"choice": 2, "message": "hi"}', 3) == (2, "hi")
    assert parse_choice('{"choice": 3}', 3) is None and parse_choice("no json", 3) is None
    import random
    table = RarityTable()
    for _ in range(9):
        table.update("vote|hidden", ["vote", "vote_skip"], "vote")
    table.update("vote|hidden", ["vote", "vote_skip"], "vote_skip")
    assert table.rarest("vote|hidden", ["vote", "vote_skip"], random.Random(0)) == "vote_skip"
    assert table.rarest("vote|hidden", ["vote", "vote_skip", "never_seen"], random.Random(0)) == "vote_skip"


def test_human_replay_rejects_identifying_fields(tmp_path):
    assert HumanReplayData.load(FIXTURE).source == "synthetic_fixture"
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"record": "header", "format": "humanplay.human_replay.v1", "source": "archived_human"}\n'
                   '{"record": "trajectory", "trajectory_id": "t1", "annotator_id": "a1", "email": "x@y.z", '
                   '"decisions": []}\n')
    with pytest.raises(HumanReplayError):
        HumanReplayData.load(bad)
