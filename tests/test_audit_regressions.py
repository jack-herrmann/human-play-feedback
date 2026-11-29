"""Regressions for the final audit. All records are synthetic fixtures or offline scripted runs."""

import importlib.util
import json
import sys

import pytest
from pydantic import ValidationError

from conftest import REPO, archived_lineage, fresh_lineage, outcome_dict, trace_dict
from humanplay import experiment as ex
from humanplay.cli import main
from humanplay.io import dump_json
from humanplay.offline import analysis as an
from humanplay.offline import paper_spec
from humanplay.schemas import (
    CurrentContractError,
    ExperienceObservation,
    GameOutcome,
    GameStart,
    PaperResultSpec,
    Trace,
    current_problems,
    validate_current,
)
from humanplay.schemas.common import evaluation_slot_key
from test_fresh_experiment import load, run, tiny

TEAMS = ["majority", "majority", "hidden"]
ROLES = {"majority": "crew", "hidden": "saboteur"}
RUN_ID = fresh_lineage()["run_id"]


def eval_outcome(game_id, condition, focal_seat, won, seed, *, period=0, match_id=None, slot=True, **overrides):
    """A current evaluation outcome in the unseen_ai pool with one focal seat."""
    focal_team = TEAMS[focal_seat]
    winning = focal_team if won else next(t for t in TEAMS if t != focal_team)
    seats = [{"seat": i, "role": ROLES[team], "team": team, "controller": "llm",
              "llm_config_id": "player" if i == focal_seat else "opponent", "is_focal": i == focal_seat,
              "survived": True, "won": team == winning} for i, team in enumerate(TEAMS)]
    role = ROLES[focal_team]
    data = outcome_dict(
        game_id, condition, won, seats=seats, winning_team=winning, seed=seed, focal_seat=focal_seat,
        focal_role=role, score=float(won), test_population="unseen_ai", opponent_family="held-out", period=period,
        match_id=match_id,
        evaluation_slot_key=evaluation_slot_key("unseen_ai", seed, focal_seat, role, period) if slot else None)
    data.update(overrides)
    return GameOutcome.model_validate(data)


# ---- (1) evaluation_slot_key ------------------------------------------------------------


def slot_pool(win_of):
    """H and S, two runs each, the same 12 slots (6 per focal role). ``win_of(arm, run, slot)``."""
    outcomes = []
    for arm in "HS":
        for r in range(2):
            for g in range(12):
                seat = 0 if g < 6 else 2
                tag = f"eval-unseen-ai-{arm}-run{r:02d}"
                # like the runner: match_id is unique to the trained game and its baseline game
                outcomes.append(eval_outcome(f"{tag}-g{g}", arm, seat, win_of(arm, r, g), seed=500 + g,
                                             period=g // 4, match_id=f"m-{tag}-g{g}"))
    return outcomes


def h_minus_s(report):
    (found,) = [r for r in report.results if r.metric == "win_rate_difference" and (r.arm, r.contrast_arm) == ("H", "S")
                and r.matching_stratum.startswith("test_pool=unseen_ai")]
    return found


def test_identical_outcomes_per_slot_give_zero_difference_and_zero_interval():
    pattern = [1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0]
    units = an.build_units(slot_pool(lambda arm, r, g: bool(pattern[g])))
    by_slot = {}
    for u in units:
        by_slot.setdefault(u.evaluation_slot_key, []).append(u)
    assert len(by_slot) == 12 and all(len(games) == 4 for games in by_slot.values())
    assert all({u.arm for u in games} == {"H", "S"} for games in by_slot.values())
    # the bootstrap key is the shared slot; match_id stays the (unshared) baseline-pair id
    assert all(u.match_key == u.evaluation_slot_key != u.match_id for u in units)
    assert len({u.match_id for u in units}) == len(units)

    report = an.analyze(units, n_replicates=400)
    assert report.bootstrap.matched_game_key == "evaluation_slot_key"
    diff = h_minus_s(report)
    assert diff.estimate == 0.0 and (diff.ci.low, diff.ci.high) == (0.0, 0.0)
    assert diff.ci.n_valid_replicates == 400 and diff.ci.method == "two_stage_bootstrap_percentile"

    # resampling by match_id (unshared across arms) is what the slot key replaces: it breaks the pairing
    unpaired = [u.model_copy(update={"match_key": u.match_id}) for u in units]
    loose = h_minus_s(an.analyze(unpaired, n_replicates=400))
    assert loose.estimate == 0.0 and loose.ci.low < 0.0 < loose.ci.high


def test_slot_key_is_rebuilt_for_records_without_it_and_differs_between_slots():
    with_key = eval_outcome("eval-unseen-ai-H-run00-g0", "H", 0, True, 7, period=1, match_id="m-a")
    without = eval_outcome("eval-unseen-ai-S-run00-g0", "S", 0, False, 7, period=1, match_id="m-b", slot=False)
    other_block = eval_outcome("eval-unseen-ai-S-run00-g1", "S", 0, False, 7, period=2, slot=False)
    other_seat = eval_outcome("eval-unseen-ai-S-run00-g2", "S", 2, False, 7, period=1, slot=False)
    a, b, c, d = an.build_units([with_key, without, other_block, other_seat])
    assert a.match_key == b.match_key == "slot-unseen_ai-s7-seat0-crew-b1"
    assert len({a.match_key, c.match_key, d.match_key}) == 3
    assert (a.match_id, b.match_id) == ("m-a", "m-b")


def test_slot_key_schema_rules():
    good = eval_outcome("g", "H", 0, True, 7).model_dump(mode="json")
    for bad in ({"evaluation_slot_key": "slot-unseen_ai-s8-seat0-crew-b0"},        # another seed
                {"evaluation_slot_key": "slot-unseen_ai-s7-seat0-crew-b3"},        # another block
                {"evaluation_slot_key": "slot-unseen_ai-s7-seat2-crew-b0"}):       # another seat
        with pytest.raises(ValidationError, match="evaluation_slot_key must be"):
            GameOutcome.model_validate({**good, **bad})
    with pytest.raises(ValidationError, match="only valid for evaluation"):
        GameOutcome.model_validate({**good, "phase": "optimization", "iteration": 0, "test_population": None,
                                    "opponent_family": None})
    with pytest.raises(ValidationError, match="only valid for evaluation"):
        Trace.model_validate(trace_dict(phase="optimization", iteration=0, focal_seat=0, focal_role="crew",
                                        evaluation_slot_key="slot-unseen_ai-s1-seat0-crew-b0"))
    with pytest.raises(ValidationError, match="must name this trace"):
        Trace.model_validate(trace_dict(focal_seat=0, focal_role="crew", test_population="unseen_ai",
                                        evaluation_slot_key="slot-unseen_ai-s1-seat1-crew-b0"))


@pytest.fixture(scope="module")
def offline_run(tmp_path_factory):
    experiment, summary = run(tiny(["S", "E"]), tmp_path_factory.mktemp("audit-run"))
    assert summary["status"] == "complete"
    return experiment, *load(experiment)


def test_runner_shares_the_slot_key_across_arms_and_keeps_match_id_for_the_baseline_pair(offline_run):
    _, outcomes, traces, started = offline_run
    evals = [o for o in outcomes if o.phase.value == "evaluation"]
    trace_of = {t.game_id: t for t in traces}
    start_of = {row["game_id"]: row for row in started}
    slots, pairs = {}, {}
    for o in evals:
        assert o.evaluation_slot_key == evaluation_slot_key(o.test_population, o.seed, o.focal_seat, o.focal_role,
                                                            o.period)
        assert trace_of[o.game_id].evaluation_slot_key == start_of[o.game_id]["evaluation_slot_key"] == (
            o.evaluation_slot_key)
        slots.setdefault(o.evaluation_slot_key, []).append(o)
        pairs.setdefault(o.match_id, []).append(o)
    assert len(slots) == 3 and len(pairs) == 6
    for games in slots.values():        # every arm plays the slot: S, E and their two baseline games
        assert sorted(o.training_condition.value for o in games) == ["E", "S", "baseline", "baseline"]
    for games in pairs.values():        # match_id: one trained game and its own baseline game
        assert sorted(o.training_condition.value for o in games)[1] == "baseline" and len(games) == 2
    assert all(o.evaluation_slot_key is None for o in outcomes if o.phase.value == "optimization")
    units = [u for u in an.build_units(outcomes, traces) if u.phase.value == "evaluation"]
    assert {u.match_key for u in units} == set(slots)


# ---- (2) explicit focal seat; start ledger ----------------------------------------------


def say(seat, text):
    return {"round": 1, "phase": "discussion", "kind": "system", "seat": seat, "content": "statement",
            "payload": {"seat": seat, "type": "speak", "intent": "inform", "message": text}}


def team_trace(game_id, *, focal_seat=None, focal_role=None, **overrides):
    """Seats 0 and 1 are model seats on the same team; both speak."""
    setup = {"round": 0, "phase": "setup", "kind": "system", "content": "game start",
             "payload": {"teams": TEAMS, "focal_team": "majority", "controllers": {"0": "llm", "1": "llm", "2": "llm"},
                         "game_config": {"max_ticks": 40}}}
    events = [{**e, "index": i} for i, e in enumerate([setup, say(0, "one two"), say(1, "three"), say(0, "four")])]
    return Trace.model_validate(trace_dict("S", events, game_id=game_id, trace_id=f"t-{game_id}",
                                           focal_seat=focal_seat, focal_role=focal_role, **overrides))


def test_trace_only_game_uses_the_named_focal_seat_not_every_model_teammate():
    (unit,) = an.build_units([], [team_trace("eval-S-run00-g0", focal_seat=1, focal_role="crew")])
    assert unit.focal_seats == (1,) and (unit.focal_team, unit.focal_role) == ("majority", "crew")
    assert unit.stratum == "role=crew|seats=1|humans=0" and unit.role_class == "majority"
    assert unit.counts["msg.n"] == 1 and unit.counts["msg.words"] == 1          # seat 0's messages are not focal
    assert (unit.counts["started"], unit.counts.get("win"), unit.completed) == (1, None, False)
    (other,) = an.build_units([], [team_trace("eval-S-run00-g0", focal_seat=0, focal_role="crew")])
    assert other.focal_seats == (0,) and other.counts["msg.n"] == 2

    # a trace that names no focal seat is still a started game, with no invented focal seats
    (blind,) = an.build_units([], [team_trace("eval-S-run00-g0")])
    assert blind.focal_seats == () and blind.stratum == "role=unknown|seats=unknown|humans=0"
    assert blind.counts == {"started": 1.0}


def start_row(game_id, condition, focal_seat, seed, **overrides):
    role = ROLES[TEAMS[focal_seat]]
    row = {"run_id": RUN_ID, "game_id": game_id, "trace_id": f"t-{game_id}", "experiment_id": "exp",
           "training_condition": condition, "test_population": "unseen_ai", "phase": "evaluation",
           "iteration": None, "seed": seed, "prompt_version_id": "p0", "focal_seat": focal_seat,
           "focal_role": role, "focal_team": TEAMS[focal_seat], "explorer_seat": None, "human_adapter": None,
           "human_seats": [], "n_human_seats": 0, "opponent_family": "held-out", "period": 0,
           "match_id": f"m-{game_id}", "evaluation_slot_key": evaluation_slot_key("unseen_ai", seed, focal_seat,
                                                                                  role, 0),
           "parent_replay_point_id": None, "started_utc": "2026-01-01T00:00:00+00:00"}
    row.update(overrides)
    return GameStart.model_validate(row)


def test_ledger_only_start_is_counted_once_with_zero_wins_in_its_focal_stratum():
    outcomes = [eval_outcome("eval-unseen-ai-S-run00-g0", "S", 0, True, 1),
                eval_outcome("eval-unseen-ai-S-run00-g1", "S", 2, True, 2)]
    ledger = [start_row("eval-unseen-ai-S-run00-g0", "S", 0, 1), start_row("eval-unseen-ai-S-run00-g1", "S", 2, 2),
              start_row("eval-unseen-ai-S-run00-g2", "S", 2, 3),                     # no trace, no outcome
              start_row("eval-unseen-ai-S-run00-g2", "S", 2, 3, started_utc="2026-01-01T00:00:09+00:00"),
              start_row("S-r0-o0-s0-c0-g0-probe-a0", "S", 0, 4, phase="optimization", iteration=0,
                        test_population=None, evaluation_slot_key=None, parent_replay_point_id="rp-1")]
    units = an.build_units(outcomes, starts=ledger)
    assert [u.game_id for u in units] == [f"eval-unseen-ai-S-run00-g{g}" for g in range(3)]
    done, lost = units[1], units[2]
    assert all(u.in_start_ledger for u in units)
    assert (lost.completed, lost.has_trace, lost.counts) == (False, False, {"started": 1.0})
    assert lost.focal_seats == (2,) and (lost.focal_role, lost.focal_team, lost.role_class) == (
        "saboteur", "hidden", "hidden")
    assert lost.stratum == done.stratum == "role=saboteur|seats=2|humans=0"
    assert (lost.arm, lost.run_key, lost.test_pool) == (done.arm, done.run_key, done.test_pool)
    assert lost.match_key == "slot-unseen_ai-s3-seat2-saboteur-b0" and lost.match_id == "m-eval-unseen-ai-S-run00-g2"

    report = an.analyze(units, n_replicates=50)
    (win,) = [r for r in report.results if r.metric == "diagnostic_team_win_rate" and r.arm == "S"]
    assert (win.numerator, win.denominator) == (2, 3)                                # 2 wins of 3 started
    (summary,) = report.arms
    assert (summary.n_started, summary.n_completed) == (3, 2)
    assert summary.strata == {"role=crew|seats=0|humans=0": 1, "role=saboteur|seats=2|humans=0": 2}
    # hidden-role cell of the paper win rate: 1 win of 2 started games
    (paper,) = [r for r in report.results if r.metric == "win_rate" and r.matching_stratum == "test_pool=unseen_ai"]
    assert paper.estimate == pytest.approx(0.412 * 1.0 + 0.588 * 0.5)

    with pytest.raises(ValueError, match="conflicting lines"):
        an.build_units(outcomes, starts=[*ledger, start_row("eval-unseen-ai-S-run00-g2", "S", 0, 3)])
    with pytest.raises(ValueError, match="belongs to run"):
        an.build_units(outcomes, starts=[start_row("eval-unseen-ai-S-run00-g0", "S", 0, 1, run_id="another-run")])
    archived = GameOutcome.model_validate(outcome_dict("a1", lineage=archived_lineage()))
    with pytest.raises(an.MixedOriginError):
        an.build_units([archived], starts=ledger)


def test_removed_trace_and_outcome_stay_in_the_denominator_through_the_ledger_file(offline_run, tmp_path):
    experiment, outcomes, traces, _ = offline_run
    ledger = experiment.data_dir / "games_started.jsonl"
    main_outcomes = [o for o in outcomes if "-probe-" not in o.game_id]
    main_traces = [t for t in traces if "-probe-" not in t.game_id]
    full = {u.game_id: u for u in an.build_units(main_outcomes, main_traces, starts=an._read([ledger], GameStart))}
    assert len(full) == len(main_outcomes) and all(u.in_start_ledger for u in full.values())
    assert full == {u.game_id: u.model_copy(update={"in_start_ledger": True})
                    for u in an.build_units(main_outcomes, main_traces)}      # the ledger changes nothing when complete

    gone = next(o for o in main_outcomes if o.phase.value == "evaluation" and o.training_condition.value == "S"
                and o.focal_won)
    kept_outcomes = [o for o in main_outcomes if o.game_id != gone.game_id]
    kept_traces = [t for t in main_traces if t.game_id != gone.game_id]
    without_ledger = an.build_units(kept_outcomes, kept_traces)
    assert gone.game_id not in {u.game_id for u in without_ledger}                 # silently dropped before
    units = an.build_units(kept_outcomes, kept_traces, starts=an._read([ledger], GameStart))
    assert len(units) == len(full)
    (lost,) = [u for u in units if u.game_id == gone.game_id]
    before = full[gone.game_id]
    assert lost.counts == {"started": 1.0} and not lost.focal_won and not lost.completed
    assert (lost.stratum, lost.focal_seats, lost.focal_role, lost.focal_team, lost.role_class) == (
        before.stratum, before.focal_seats, before.focal_role, before.focal_team, before.role_class)
    assert (lost.arm, lost.run_key, lost.test_pool, lost.match_key, lost.match_id) == (
        before.arm, before.run_key, before.test_pool, before.match_key, before.match_id)

    # file entry point: --starts takes games_started.jsonl
    out_files = []
    for name, rows in (("outcomes.jsonl", kept_outcomes), ("traces.jsonl", kept_traces)):
        path = tmp_path / name
        path.write_text("".join(json.dumps(r.model_dump(mode="json")) + "\n" for r in rows))
        out_files.append(path)
    report = an.run([out_files[0]], tmp_path / "data" / "derived" / "fresh" / "report.json",
                    trace_files=[out_files[1]], start_files=[ledger], n_replicates=20, root=tmp_path)
    (s_eval,) = [a for a in report.arms if a.arm == "S" and a.phase == "evaluation"]
    assert (s_eval.n_started, s_eval.n_completed) == (3, 2)
    assert str(ledger) in report.source_refs


# ---- (3) current-record validators: nothing can be omitted ------------------------------


def opt_outcome(condition="E", explorer=2, **overrides):
    data = eval_outcome("E-r0-o0-s0-c0-g0", condition, 0, True, 3, slot=False).model_dump(mode="json")
    data.update(phase="optimization", iteration=0, test_population=None, opponent_family=None, period=None,
                explorer_seat=explorer)
    if explorer is not None:
        data["seats"][explorer]["is_explorer"] = True
    data.update(overrides)
    return data


def test_current_outcome_contract_and_omissions():
    assert current_problems(eval_outcome("g", "H", 0, True, 1)) == []
    assert current_problems(GameOutcome.model_validate(opt_outcome())) == []
    assert current_problems(GameOutcome.model_validate(opt_outcome("S", None))) == []

    def problems(data):
        return " | ".join(current_problems(GameOutcome.model_validate(data)))

    good = eval_outcome("g", "H", 0, True, 1, slot=False).model_dump(mode="json")
    # omitting focal_seat used to switch the one-focal-seat rule off
    legacy_two_focal = outcome_dict()
    assert "focal_seat is required" in problems(legacy_two_focal)
    assert "exactly one seat must be focal, found 2" in problems(legacy_two_focal)
    assert "focal_seat is required" in problems({**good, "focal_seat": None, "focal_role": None})
    assert "focal_role is required" in problems({**good, "focal_role": None})
    human_focal = {**good, "focal_seat": None, "focal_role": None, "test_population": "human_present",
                   "human_adapter": "live_human", "opponent_family": None,
                   "seats": [{**s, "controller": "human", "llm_config_id": None, "human_source": "live_human"}
                             if s["is_focal"] else s for s in good["seats"]]}
    assert "the focal seat must be model-controlled" in problems(human_focal)
    # omitting test_population on an evaluation record
    assert "test_population is required on evaluation records" in problems(
        {**good, "test_population": None, "opponent_family": None})
    # E optimization: the explorer cannot be left out, on the record or on the seats
    no_explorer = problems(opt_outcome("E", None))
    assert "explorer_seat is required" in no_explorer and "exactly one seat must be the explorer" in no_explorer
    # no explorer anywhere else (the base schema already refuses these)
    for elsewhere in (opt_outcome("S"), {**good, "training_condition": "E", "explorer_seat": 2,
                                         "seats": [{**s, "is_explorer": s["seat"] == 2} for s in good["seats"]]}):
        with pytest.raises(ValidationError, match="only valid in condition E optimization"):
            GameOutcome.model_validate(elsewhere)
    two = opt_outcome()
    two["seats"][1]["is_explorer"] = True
    with pytest.raises(ValidationError, match="one and only is_explorer"):
        GameOutcome.model_validate(two)
    with pytest.raises(CurrentContractError, match="focal_seat is required"):
        validate_current(GameOutcome.model_validate(legacy_two_focal))


def test_current_trace_contract_and_omissions():
    def problems(**fields):
        return " | ".join(current_problems(Trace.model_validate(trace_dict(**fields))))

    assert problems(focal_seat=0, focal_role="crew", test_population="unseen_ai") == ""
    assert problems(condition="E", phase="optimization", iteration=0, focal_seat=0, focal_role="crew",
                    explorer_seat=1) == ""
    assert "focal_seat is required" in problems(test_population="unseen_ai")
    assert "focal_role is required" in problems(focal_seat=0, test_population="unseen_ai")
    assert "test_population is required" in problems(focal_seat=0, focal_role="crew")
    assert "explorer_seat is required" in problems(condition="E", phase="optimization", iteration=0, focal_seat=0,
                                                   focal_role="crew")
    with pytest.raises(ValidationError, match="only valid in condition E optimization"):
        Trace.model_validate(trace_dict(condition="S", phase="optimization", iteration=0, focal_seat=0,
                                        focal_role="crew", explorer_seat=1))
    with pytest.raises(ValidationError, match="only valid in condition E optimization"):
        Trace.model_validate(trace_dict(condition="E", focal_seat=0, focal_role="crew", explorer_seat=1,
                                        test_population="unseen_ai"))


def test_public_record_validator_and_runner_refuse_records_with_omissions(tmp_path, capsys, offline_run):
    def write(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return str(path)

    good = eval_outcome("g", "H", 0, True, 1).model_dump(mode="json")
    assert main(["validate", "records", "game_outcome", write("good.jsonl", [good])]) == 0
    cases = {"focal_seat is required": outcome_dict(),
             "test_population is required": {**good, "test_population": None, "opponent_family": None,
                                             "evaluation_slot_key": None},
             "explorer_seat is required": opt_outcome("E", None)}
    for i, (message, row) in enumerate(cases.items()):
        path = write(f"bad{i}.jsonl", [good, row])
        assert main(["validate", "records", "game_outcome", path]) == 1
        assert message in capsys.readouterr().err
        assert main(["validate", "records", "game_outcome", path, "--legacy"]) == 0
    trace = trace_dict(test_population="unseen_ai")
    assert main(["validate", "records", "trace", write("trace.jsonl", [trace])]) == 1
    assert "focal_seat is required" in capsys.readouterr().err
    # archived records keep the legacy rules
    archived = outcome_dict(lineage=archived_lineage())
    assert main(["validate", "records", "game_outcome", write("archived.jsonl", [archived])]) == 0

    experiment, outcomes, traces, _ = offline_run
    assert all(current_problems(r) == [] for r in (*outcomes, *traces))          # everything the runner wrote
    legacy = {**outcome_dict("legacy-g0"), "lineage": experiment.lineage}
    target = experiment.data_dir / "outcomes" / "legacy.jsonl"
    with pytest.raises(CurrentContractError):
        experiment._records(target, GameOutcome, [legacy])
    assert not target.exists()


# ---- (4) enjoyment, quit, return ---------------------------------------------------------


def observation(i, condition, kind, value, participant=None, lineage=None):
    return ExperienceObservation.model_validate({
        "lineage": lineage or fresh_lineage(), "observation_id": f"obs-{condition}-{kind}-{i}",
        "experiment_id": "exp", "participant_id": participant or f"p-{condition}-{i}",
        "training_condition": condition, "kind": kind, "value": value})


def experience_row(rows, metric, arm, contrast_arm=None):
    (found,) = [r for r in rows if (r.metric, r.arm, r.contrast_arm) == (metric, arm, contrast_arm)]
    return found


def test_experience_observation_schema():
    assert observation(0, "H", "enjoyment", 3.5).value == 3.5
    for kind, value in (("quit", 0.5), ("return", 2), ("enjoyment", float("nan"))):
        with pytest.raises(ValidationError):
            observation(0, "H", kind, value)
    with pytest.raises(ValidationError, match="trained arm"):
        observation(0, "baseline", "quit", 1)
    with pytest.raises(ValidationError):
        ExperienceObservation.model_validate({**observation(0, "H", "quit", 1).model_dump(mode="json"), "kind": "fun"})


def test_experience_levels_and_contrasts():
    data = ([observation(i, "H", "enjoyment", v) for i, v in enumerate([4, 3, 5, 4])]
            + [observation(i, "S", "enjoyment", v) for i, v in enumerate([3, 3, 4, 2])]
            + [observation(i, "H", "quit", v) for i, v in enumerate([1, 0, 0, 0])]
            + [observation(i, "S", "quit", v) for i, v in enumerate([1, 1, 0, 0])]
            + [observation(i, "H", "return", v) for i, v in enumerate([1, 1, 0, 0, 0])])     # none for S
    report = an.analyze([], experience=data, n_replicates=300)
    rows = report.experience
    assert [(r.metric, r.arm, r.contrast_arm) for r in rows] == [
        (f"{name}{suffix}", "H" if suffix else arm, "S" if suffix else None)
        for name in ("enjoyment_mean", "quit_rate", "return_rate")
        for arm, suffix in (("H", ""), ("S", ""), ("H", "_difference"))]
    enjoy = experience_row(rows, "enjoyment_mean", "H")
    assert (enjoy.estimate, enjoy.numerator, enjoy.denominator, enjoy.success_events) == (4.0, 16, 4, None)
    assert enjoy.analysis_unit == "experience_observation" and enjoy.notes == ["participants: 4"]
    assert enjoy.ci.method == "participant_bootstrap_percentile" and enjoy.ci.low <= 4.0 <= enjoy.ci.high
    assert experience_row(rows, "enjoyment_mean", "S").estimate == 3.0
    diff = experience_row(rows, "enjoyment_mean_difference", "H", "S")
    assert diff.estimate == 1.0 and diff.ci.low <= 1.0 <= diff.ci.high and diff.ci.low < diff.ci.high
    assert diff.component_counts == {"H": {"eligible": 4, "sum": 16}, "S": {"eligible": 4, "sum": 12}}
    quit_h = experience_row(rows, "quit_rate", "H")
    assert (quit_h.estimate, quit_h.success_events, quit_h.eligible_events) == (0.25, 1, 4)
    assert experience_row(rows, "quit_rate_difference", "H", "S").estimate == pytest.approx(-0.25)
    assert experience_row(rows, "return_rate", "H").estimate == pytest.approx(0.4)
    # return was not observed in S: its level and the contrast say so and carry no number
    missing = experience_row(rows, "return_rate", "S")
    assert missing.not_estimable and missing.ci is None and missing.reason == "no return observations supplied for arm S"
    contrast = experience_row(rows, "return_rate_difference", "H", "S")
    assert contrast.not_estimable and contrast.reason == "no return observations supplied for arm(s): S"
    assert an.analyze([], experience=data, n_replicates=300).experience == rows          # seeded
    # a participant's observations are resampled together
    clustered = [observation(i, "H", "enjoyment", 5, participant="p-one") for i in range(6)]
    assert experience_row(an.experience_results(clustered, n_replicates=50), "enjoyment_mean", "H").notes == [
        "participants: 1"]
    with pytest.raises(ValueError, match="duplicate observation_id"):
        an.experience_results([data[0], data[0]])


def test_experience_is_marked_not_estimable_when_nothing_was_supplied_or_archived():
    report = an.analyze(an.build_units([eval_outcome("eval-unseen-ai-H-run00-g0", "H", 0, True, 1)]), n_replicates=20)
    assert len(report.experience) == 9 and all(r.not_estimable and r.ci is None for r in report.experience)
    assert {r.reason for r in report.experience if r.contrast_arm} == {
        f"no {kind} observations supplied for arm(s): H, S" for kind in ("enjoyment", "quit", "return")}
    assert {r.metric for r in report.experience} == {
        "enjoyment_mean", "quit_rate", "return_rate",
        "enjoyment_mean_difference", "quit_rate_difference", "return_rate_difference"}
    old = [observation(i, "H", "quit", 1, lineage=archived_lineage()) for i in range(3)]
    rows = an.analyze([], experience=old, n_replicates=20).experience
    assert [r.arm for r in rows] == ["archived:arch"] * 3 and all(r.not_estimable and not r.contrast_arm for r in rows)
    assert "not training lineages" in rows[0].reason
    with pytest.raises(an.MixedOriginError):
        an.analyze([], experience=[*old, observation(9, "H", "quit", 1)])


# ---- (5) shipped figure specs -----------------------------------------------------------

FIGURE_DIR = REPO / "paper" / "figure_specs"
SPEC_DIR = REPO / "experiments" / "paper_spec"


def test_all_ten_shipped_figure_specs_match_the_generated_specs_and_are_nonempty():
    """Read-only: regenerates the specs in memory and compares them with the shipped files."""
    before = {p: p.stat().st_mtime_ns for d in (FIGURE_DIR, SPEC_DIR) for p in sorted(d.iterdir())}
    module_spec = importlib.util.spec_from_file_location("build_figure_specs", SPEC_DIR / "build_figure_specs.py")
    build = importlib.util.module_from_spec(module_spec)
    no_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # importing the script writes nothing
    try:
        module_spec.loader.exec_module(build)
    finally:
        sys.dont_write_bytecode = no_bytecode

    design, doc = build.load("design.json"), build.load("manuscript_values.json")
    values = {v["value_id"]: v for v in doc["values"]}
    assert build.check(design, values) == []
    spec, rows = build.build_spec(values)
    shipped_spec = SPEC_DIR / f"{build.SPEC_ID}.json"
    assert json.loads(shipped_spec.read_text(encoding="utf-8")) == spec

    generated = paper_spec.to_figure_specs(PaperResultSpec.model_validate(spec), shipped_spec.name)
    shipped = sorted(p.name for p in FIGURE_DIR.glob("*.figure.json"))
    assert len(generated) == len(shipped) == len(build.FIGURES) == 10
    assert shipped == sorted(f"{figure.figure_id}.figure.json" for figure in generated)
    for figure in generated:
        text = (FIGURE_DIR / f"{figure.figure_id}.figure.json").read_text(encoding="utf-8")
        assert text == dump_json(figure), f"{figure.figure_id} is stale: run build_figure_specs.py"
        data = json.loads(text)
        assert data["series"] and data["title"] and data["caption"] and data["x"]["categories"]
        for series in data["series"]:
            assert series["points"], f"{figure.figure_id}/{series['series_id']} has no points"
            assert all(isinstance(point["y"], (int, float)) for point in series["points"])
            assert {point["x"] for point in series["points"]} <= set(data["x"]["categories"])
        assert build.STATUS_NOTE in data["notes"] and data["evidence_scope"] == "paper_result_spec"
    plotted = [r for r in rows if r.get("plotted", True)]
    assert len(plotted) == sum(len(s.points) for f in generated for s in f.series) > 0
    listing = json.loads((FIGURE_DIR / f"{build.SPEC_ID}.values.json").read_text(encoding="utf-8"))
    assert listing["values"] == json.loads(json.dumps(rows))
    report = json.loads((FIGURE_DIR / f"{build.SPEC_ID}.report.json").read_text(encoding="utf-8"))
    assert report["ok"] and report["n_figures"] == 10 and sorted(report["figure_files"]) == shipped
    assert {p: p.stat().st_mtime_ns for d in (FIGURE_DIR, SPEC_DIR) for p in sorted(d.iterdir())} == before
