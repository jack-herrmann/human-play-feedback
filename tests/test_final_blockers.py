"""Regressions for the last four release blockers. All records are synthetic fixtures or offline
scripted runs."""

import pytest

from conftest import REPO, fresh_lineage, trace_dict
from humanplay import engine
from humanplay.offline import analysis as an
from humanplay.offline import illustrative
from humanplay.offline import metrics as m
from humanplay.schemas import GameOutcome, Trace
from test_audit_regressions import TEAMS, eval_outcome
from test_fresh_experiment import load, run, tiny


def ev(kind, phase, content=None, seat=None, round=0, **payload):
    return {"round": round, "phase": phase, "kind": kind, "seat": seat, "content": content, "payload": payload}


def eval_trace(game_id, condition, focal_seat, seed, events):
    setup = ev("system", "setup", "game start", teams=TEAMS, controllers={"0": "llm", "1": "llm", "2": "llm"},
               game_config={"rooms": {"hub": ["lab"], "lab": ["hub"]}, "max_ticks": 40})
    events = [{**e, "index": i} for i, e in enumerate([setup, *events])]
    return Trace.model_validate(trace_dict(condition, events, game_id=game_id, trace_id=f"t-{game_id}",
                                           lineage=fresh_lineage(), seed=seed, focal_seat=focal_seat))


def interrupted_outcome(game_id, condition, focal_seat, seed, **overrides):
    """What the runner writes for a game cut off by the call budget or a model error."""
    data = eval_outcome(game_id, condition, focal_seat, False, seed, **overrides).model_dump(mode="json")
    data.update(status="unresolved", end_reason="interrupted", winning_team=None, score=0.0)
    data["seats"] = [{**seat, "won": False} for seat in data["seats"]]
    return GameOutcome.model_validate(data)


# ---- (2) interrupted games ---------------------------------------------------------------

VOTE = ev("system", "vote", "vote_result", votes={"0": 2, "1": 2}, ejected=2)


def end(reason):
    return ev("game_end", "vote", "game_end", round=30, reason=reason)


CUT = ev("system", "action", "interrupted", round=7, error="BudgetExceeded", detail="call budget")


def interrupted_pool():
    """S, one run, focal seat 0 (majority role): 2 wins, 1 completed loss, 1 interrupted game."""
    tag = "eval-unseen-ai-S-run00"
    outcomes = [eval_outcome(f"{tag}-g0", "S", 0, True, 1, end_reason="hidden_ejected"),
                eval_outcome(f"{tag}-g1", "S", 0, True, 2, end_reason="hidden_ejected"),
                eval_outcome(f"{tag}-g2", "S", 0, False, 3, end_reason="hidden_parity"),
                interrupted_outcome(f"{tag}-g3", "S", 0, 4)]
    traces = [eval_trace(o.game_id, "S", 0, o.seed, [VOTE, CUT] if o.end_reason == "interrupted" else [VOTE, end(o.end_reason)])
              for o in outcomes]
    return outcomes, traces


def test_interrupted_game_is_started_and_not_won_but_not_completed():
    outcomes, traces = interrupted_pool()
    units = an.build_units(outcomes, traces)
    cut = units[3]
    assert (cut.interrupted, cut.completed, cut.focal_won, cut.has_trace) == (True, False, False, True)
    assert (cut.counts["started"], cut.counts["win"], cut.counts["interrupted"]) == (1, 0, 1)
    assert "completed" not in cut.counts
    assert [(u.interrupted, u.completed) for u in units[:3]] == [(False, True)] * 3
    # same stratum and slot bookkeeping as a completed game: it stays where it was started
    assert cut.stratum == units[0].stratum and cut.match_key == "slot-unseen_ai-s4-seat0-crew-b0"
    with pytest.raises(ValueError, match="neither completed nor won"):
        an.GameUnit.model_validate({**cut.model_dump(), "completed": True})
    with pytest.raises(ValueError, match="neither completed nor won"):
        an.GameUnit.model_validate({**cut.model_dump(), "counts": {**cut.counts, "win": 1.0}})

    report = an.analyze(units, n_replicates=50)
    (win,) = [r for r in report.results if r.metric == "diagnostic_team_win_rate"]
    # all-started denominator: 2 wins of 4 started games, the interrupted game counting as not won
    assert (win.numerator, win.denominator, win.estimate) == (2, 4, 0.5)
    assert win.completion_status == "all_started" and "interrupted games" in win.denominator_basis
    assert "interrupted games, in the denominator as not won: 1.0" in win.notes
    (summary,) = report.arms
    assert (summary.n_started, summary.n_completed, summary.n_interrupted) == (4, 3, 1)
    # the paper win rate keeps it too: majority cell 2 of 4 (the hidden cell is empty here)
    (level,) = [r for r in report.results if r.metric == "win_rate" and r.matching_stratum == "test_pool=unseen_ai"]
    assert (level.numerator, level.denominator) == (2, 4)


def test_interrupted_game_has_no_terminal_route():
    outcomes, traces = interrupted_pool()
    units = an.build_units(outcomes, traces)
    cut = units[3]
    assert cut.counts["route.interrupted"] == 1 and "route.n" not in cut.counts
    assert not [name for name in cut.counts if name.startswith(m.ROUTE_CLASS_PREFIX)]
    assert cut.counts["meeting.votes"] == 1                    # what happened before the cut still counts
    report = an.analyze(units, n_replicates=20)
    (route,) = [r for r in report.results if r.metric == "route_diversity"]
    assert (route.denominator, route.eligible_events) == (3, 3)
    assert "games without a route class: {'route.interrupted': 1.0}" in route.notes
    assert not any("interrupted|" in note for note in route.notes)
    assert route.estimate == pytest.approx(m.effective_number([2, 1]))
    # an interrupted trace alone (no outcome), and an outcome that says so without the event
    counts = an.extract_counts(traces[3], focal_seats=[0], team_of=dict(enumerate(TEAMS)), focal_team="majority")
    assert counts["route.interrupted"] == 1 and "route.n" not in counts and "route.unfinished" not in counts
    counts = an.extract_counts(traces[2], focal_seats=[0], team_of=dict(enumerate(TEAMS)), focal_team="majority",
                               end_reason="interrupted")
    assert counts["route.interrupted"] == 1 and "route.n" not in counts
    # a game that played to the tick limit is unresolved, not interrupted: it has an ending
    counts = an.extract_counts(eval_trace("g", "S", 0, 9, [VOTE]), focal_seats=[0], team_of=dict(enumerate(TEAMS)),
                               focal_team="majority", end_reason="max_ticks")
    assert counts["route.n"] == 1 and "route.interrupted" not in counts


def test_interrupted_game_is_never_a_completed_only_loss_example():
    outcomes, traces = interrupted_pool()
    units = an.build_units(outcomes, traces)
    drawn = an.balanced_illustrative(units, per_cell=1, seed=3)
    (losses,) = [c for c in drawn.cells if not c.focal_won]
    assert (losses.available, losses.game_ids) == (1, ["eval-unseen-ai-S-run00-g2"])
    # with two losses requested the cell is unavailable: the interrupted game does not fill it
    short = an.balanced_illustrative(units, per_cell=2, seed=3)
    (losses,) = [c for c in short.cells if not c.focal_won]
    assert (losses.status, losses.available, losses.game_ids) == ("unavailable", 1, [])
    assert all(r.completion_status == "completed_only" for r in drawn.results)
    for seed in range(20):
        ids = [g for c in an.balanced_illustrative(units, per_cell=1, seed=seed).cells for g in c.game_ids]
        assert "eval-unseen-ai-S-run00-g3" not in ids

    # the example-set selection (offline examples) follows the same rule
    picked = illustrative.select_balanced(outcomes, per_cell=1, seed=0, source_refs=["x"])
    assert [(c.focal_won, c.selected) for c in picked.cells] == [(True, 1), (False, 1)]
    assert [e.game_id for e in picked.examples if not e.focal_won] == ["eval-unseen-ai-S-run00-g2"]
    with pytest.raises(illustrative.ShortfallError, match="S/loss"):
        illustrative.select_balanced(outcomes, per_cell=2, seed=0, source_refs=["x"])
    only_cut = [o for o in outcomes if o.focal_won or o.end_reason == "interrupted"]
    relaxed = illustrative.select_balanced(only_cut, per_cell=1, seed=0, source_refs=["x"], allow_shortfall=True)
    assert [(c.focal_won, c.selected) for c in relaxed.cells] == [(True, 1), (False, 0)]
    assert all(e.focal_won for e in relaxed.examples)


# ---- (3) cross-arm contrasts need common evaluation slots --------------------------------


def arm_games(arm, seeds_by_seat, won):
    """One run of ``arm``: focal seat 0 is the majority role, focal seat 2 the hidden role."""
    return [eval_outcome(f"eval-unseen-ai-{arm}-run00-seat{seat}-s{seed}", arm, seat, won(seat, seed), seed)
            for seat, seeds in seeds_by_seat.items() for seed in seeds]


def h_minus_s(outcomes, **kwargs):
    report = an.analyze(an.build_units(outcomes), n_replicates=40, **kwargs)
    (found,) = [r for r in report.results if r.metric == "win_rate_difference"
                and (r.arm, r.contrast_arm) == ("H", "S") and r.matching_stratum.startswith("test_pool=unseen_ai")]
    return report, found


def test_shared_strata_without_a_common_slot_are_not_a_contrast():
    always = lambda seat, seed: True
    h = arm_games("H", {0: range(1, 5), 2: range(1, 5)}, always)
    s = arm_games("S", {0: range(11, 15), 2: range(11, 15)}, lambda seat, seed: False)
    units = an.build_units(h + s)
    strata = lambda arm: {u.stratum for u in units if u.arm == arm}
    assert strata("H") == strata("S") == {"role=crew|seats=0|humans=0", "role=saboteur|seats=2|humans=0"}
    assert not {u.evaluation_slot_key for u in units if u.arm == "H"} & {
        u.evaluation_slot_key for u in units if u.arm == "S"}

    report, diff = h_minus_s(h + s, contrasts=[("H", "S")])
    assert diff.not_estimable and diff.estimate is None and diff.ci is None and diff.n_games == 0
    assert "no evaluation_slot_key common to H and S for focal role(s) hidden, majority" in diff.reason
    assert "stratum is not a pair" in diff.reason
    assert diff.matching_stratum == "test_pool=unseen_ai; common evaluation slots: hidden=0, majority=0"
    assert diff.component_counts == {"H": {"eligible": 0, "success": 0}, "S": {"eligible": 0, "success": 0}}
    assert diff.notes == ["games not on an evaluation slot common to H and S, excluded: 16 of 16"]
    # the per-arm levels are untouched: each arm still has its own win rate
    levels = {r.arm: r.estimate for r in report.results
              if r.metric == "win_rate" and r.matching_stratum == "test_pool=unseen_ai"}
    assert levels == {"H": pytest.approx(1.0), "S": pytest.approx(0.0)}
    # everything built on the contrast is not estimable as well, and so is the diagnostic contrast
    (interaction,) = [r for r in report.results if r.metric == "win_rate_interaction"]
    assert interaction.not_estimable
    (diagnostic,) = [r for r in report.results if r.metric == "diagnostic_team_win_rate_difference"]
    assert diagnostic.not_estimable and diagnostic.reason == an.NO_COMMON_SLOT


@pytest.mark.parametrize("paired_seat, unpaired_role", [(2, "majority"), (0, "hidden")])
def test_contrast_is_not_estimable_when_a_required_role_has_no_pair(paired_seat, unpaired_role):
    other = 2 - paired_seat
    h = arm_games("H", {0: range(1, 5), 2: range(1, 5)}, lambda seat, seed: True)
    s = arm_games("S", {paired_seat: range(1, 5), other: range(11, 15)}, lambda seat, seed: False)
    _, diff = h_minus_s(h + s)
    assert diff.not_estimable and diff.ci is None
    assert f"for focal role(s) {unpaired_role};" in diff.reason
    paired_role = "hidden" if unpaired_role == "majority" else "majority"
    assert diff.matching_stratum == ("test_pool=unseen_ai; common evaluation slots: "
                                     + ", ".join(f"{r}={4 if r == paired_role else 0}" for r in ("hidden", "majority")))
    # the paired role is reported, but half a standardization is not an estimate
    assert diff.component_counts == {"H": {"eligible": 4, "success": 4}, "S": {"eligible": 4, "success": 0}}


def test_contrast_uses_only_the_games_on_common_slots():
    # H plays seeds 1-4 and wins all; S plays seeds 3-6, losing 3-4 and winning 5-6
    h = arm_games("H", {0: range(1, 5), 2: range(1, 5)}, lambda seat, seed: True)
    s = arm_games("S", {0: range(3, 7), 2: range(3, 7)}, lambda seat, seed: seed >= 5)
    report, diff = h_minus_s(h + s, contrasts=[("H", "S")])
    # on the common slots (seeds 3 and 4, both roles) H wins 4 of 4 and S 0 of 4
    assert diff.estimate == pytest.approx(1.0)
    assert diff.estimate != pytest.approx(1.0 - 0.5)            # what all games of the shared strata would give
    assert diff.component_counts == {"H": {"eligible": 4, "success": 4}, "S": {"eligible": 4, "success": 0}}
    assert diff.matching_stratum == "test_pool=unseen_ai; common evaluation slots: hidden=2, majority=2"
    assert diff.n_games == 8 and diff.notes == [
        "games not on an evaluation slot common to H and S, excluded: 8 of 16"]
    assert "evaluation_slot_key" in diff.denominator_basis and (diff.ci.low, diff.ci.high) == (1.0, 1.0)
    (diagnostic,) = [r for r in report.results if r.metric == "diagnostic_team_win_rate_difference"]
    assert diagnostic.estimate == pytest.approx(1.0) and diagnostic.n_games == 8
    assert "games not on an evaluation slot common to both arms, excluded: 8 of 16" in diagnostic.notes
    # an interrupted game on a common slot stays in the pair as a started game that was not won
    cut = interrupted_outcome("eval-unseen-ai-H-run00-seat0-s3", "H", 0, 3)
    _, diff = h_minus_s([cut if o.game_id == cut.game_id else o for o in h] + s)
    assert diff.component_counts["H"] == {"eligible": 4, "success": 3}
    assert diff.estimate == pytest.approx(0.588 * 1.0 + 0.412 * 0.5)


def test_slot_cannot_hide_two_test_pools():
    one = an.build_units(arm_games("H", {0: [1]}, lambda seat, seed: True))[0]
    other = one.model_copy(update={"game_id": "other", "arm": "S", "recorded_condition": "S",
                                   "test_pool": "human_present", "stratum": "role=crew|seats=0|humans=1"})
    with pytest.raises(ValueError, match="mixes test pools or role classes"):
        an.analyze([one, other], n_replicates=5)


# ---- (4) joint-plan adoption needs externally annotated traces ---------------------------


def test_runner_traces_carry_no_plan_statement_or_adoption_evidence(tmp_path):
    assert an.PLAN_INTENT not in engine.SPEAK_INTENTS
    experiment, summary = run(tiny(["H", "S"], pools=("human_present", "unseen_ai")), tmp_path)
    assert summary["status"] == "complete"
    outcomes, traces, _ = load(experiment)
    human_play = [t for t in traces if any(e.kind == "human_action" for e in t.events)]
    assert human_play, "the scripted run has human-present games"
    for trace in traces:
        for event in trace.events:
            assert event.payload.get("intent") != an.PLAN_INTENT
            assert "adopts_plan" not in event.payload and "plan_id" not in event.payload
            action = event.payload.get("action")
            assert not isinstance(action, dict) or action.get("intent") != an.PLAN_INTENT
    units = [u for u in an.build_units(outcomes, traces) if u.phase.value == "evaluation"]
    assert not any(name.startswith("plan.") for u in units for name in u.counts)
    report = an.analyze(units, n_replicates=10)
    rows = [r for r in report.results if r.metric.startswith("joint_plan_adoption_rate")]
    assert {(r.metric, r.arm) for r in rows} == {
        ("joint_plan_adoption_rate", "H"), ("joint_plan_adoption_rate", "S"),
        ("joint_plan_adoption_rate", "baseline"), ("joint_plan_adoption_rate_difference", "H")}
    for row in rows:
        assert row.not_estimable and row.eligible_events in (0, None) and row.ci is None
        assert an.PLAN_ANNOTATION_NOTE in row.reason and an.PLAN_ANNOTATION_NOTE in row.notes
    # the other human-partner metric is emitted by human-present play; only the plan metric is annotation-only
    assert an.EXTERNAL_ANNOTATION_METRICS == ("joint_plan_adoption_rate",)
    assert not any(an.PLAN_ANNOTATION_NOTE in r.notes for r in report.results
                   if not r.metric.startswith("joint_plan_adoption_rate"))
    assert "externally annotated traces only" in m.METRIC_BY_NAME["joint_plan_adoption_rate"].denominator_basis


def test_docs_say_joint_plan_adoption_needs_externally_annotated_traces():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    architecture = (REPO / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    reproduction = (REPO / "docs" / "REPRODUCTION.md").read_text(encoding="utf-8")
    runner = (REPO / "docs" / "FRESH_RUNNER.md").read_text(encoding="utf-8")
    for text in (readme, architecture, reproduction, runner):
        flat = " ".join(text.split())
        assert "externally annotated traces" in flat
    for text in (readme, reproduction):
        for line in text.splitlines():
            cells = line.split("|")
            # table rows whose first cell is about live human input: the next cell says what that gives
            if len(cells) > 2 and "live human input" in cells[1] and "joint_plan_adoption_rate" in cells[2]:
                pytest.fail(f"joint-plan adoption listed as available from live human play: {line[:120]}")
    assert "no `plan` intent" in runner and "Needs externally annotated traces" in readme
