"""Arithmetic and schema tests of the offline analysis. All values are synthetic fixtures."""

import math

import pytest
from pydantic import ValidationError

from conftest import archived_lineage, fresh_lineage, outcome_dict, trace_dict
from humanplay.offline import analysis as an
from humanplay.offline import metrics as m
from humanplay.schemas import GameOutcome, PaperResultSpec, Preference, Trace
from test_offline import spec_dict

# ---- arithmetic -----------------------------------------------------------------------


def test_ratio_entropy_and_effective_number():
    assert m.ratio(3, 4) == 0.75 and m.ratio(1, 0) is None
    assert m.shannon_entropy([5, 5]) == pytest.approx(math.log(2))
    assert m.effective_number([2, 2, 2, 2]) == pytest.approx(4.0)
    assert m.effective_number([7, 0, 0]) == pytest.approx(1.0)
    assert m.effective_number([3, 1]) == pytest.approx(math.exp(-(0.75 * math.log(0.75) + 0.25 * math.log(0.25))))
    assert m.effective_number([]) is None and m.effective_number([0, 0]) is None
    with pytest.raises(ValueError):
        m.shannon_entropy([-1, 2])


def test_retention_and_recovery_ratios():
    assert m.retention_ratio(0.3, 0.6) == pytest.approx(0.5)
    assert m.retention_ratio(0.3, 0.0) is None and m.retention_ratio(None, 0.5) is None
    assert m.recovery_ratio(0.5, 0.4, 0.8) == pytest.approx(0.25)
    assert m.recovery_ratio(0.5, 0.4, 0.4) is None and m.recovery_ratio(0.5, None, 0.8) is None


def test_clopper_pearson_known_values():
    low, high = m.clopper_pearson(0, 10)
    assert low == 0.0 and high == pytest.approx(1 - 0.025 ** 0.1, abs=1e-9)
    low, high = m.clopper_pearson(10, 10)
    assert high == 1.0 and low == pytest.approx(0.025 ** 0.1, abs=1e-9)
    low, high = m.clopper_pearson(5, 10)
    assert (low, high) == (pytest.approx(0.187086, abs=1e-5), pytest.approx(0.812914, abs=1e-5))
    low, high = m.clopper_pearson(1, 1)
    assert low == pytest.approx(0.025, abs=1e-9)
    assert m.clopper_pearson(0, 0) is None
    with pytest.raises(ValueError):
        m.clopper_pearson(3, 2)


def test_route_taxonomy():
    assert m.classify_route(["hub"]) == "stationary"
    assert m.classify_route(["hub", "hub"]) == "stationary"
    assert m.classify_route(["hub", "lab"]) == "single_hop"
    assert m.classify_route(["hub", "lab", "hub"]) == "out_and_back"
    assert m.classify_route(["hub", "lab", "reactor"]) == "linear"
    assert m.classify_route(["hub", "lab", "reactor", "lab"]) == "loop"
    assert {m.classify_route(r) for r in (["a"], ["a", "b"])} <= set(m.ROUTE_CLASSES)


def test_count_statistics():
    counts = {"meeting.votes": 4, "eject.opponent": 3, "eject.focal": 1,
              "room_route.class:loop": 1, "room_route.class:linear": 1, "room_route.n": 2,
              "msg.n": 2, "msg.chars": 30, "win": 1, "started": 4}
    assert m.STATISTICS["diagnostic_ejection_contrast"](counts) == pytest.approx(0.5)
    assert m.STATISTICS["diagnostic_room_route_diversity"](counts) == pytest.approx(2.0)
    assert m.STATISTICS["diagnostic_mean_message_chars"](counts) == pytest.approx(15.0)
    assert m.STATISTICS["diagnostic_team_win_rate"](counts) == pytest.approx(0.25)
    assert m.STATISTICS["diagnostic_target_voting_rate"](counts) is None


def test_percentile_interpolates():
    assert m.percentile([0.0, 1.0, 2.0, 3.0], 0.5) == pytest.approx(1.5)
    assert m.percentile([4.0], 0.975) == 4.0


def bunit(group, run, key, win):
    return m.BootstrapUnit(group=group, run=run, match_key=key, cell=group, counts={"started": 1, "win": win})


def win_stat(totals):
    return {g: m.STATISTICS["diagnostic_team_win_rate"](c) for g, c in totals.items()}


def test_two_stage_bootstrap_is_seeded_and_uses_both_stages():
    units = [bunit("A", f"r{r}", f"k{k}", float((r + k) % 3 == 0)) for r in range(4) for k in range(6)]
    first = m.two_stage_bootstrap(units, win_stat, n_replicates=300)
    again = m.two_stage_bootstrap(list(reversed(units)), win_stat, n_replicates=300)
    assert first == again
    ci = first["A"]
    assert ci.seed == 20261203 and ci.method == "two_stage_bootstrap_percentile"
    assert ci.n_replicates == ci.n_valid_replicates == 300 and 0 <= ci.low < 1 / 3 < ci.high <= 1
    assert m.two_stage_bootstrap(units, win_stat, n_replicates=300, seed=1)["A"] != ci

    # runs differ, games within a run do not: all spread comes from stage 1
    between = [bunit("A", f"r{r}", f"k{k}", float(r % 2)) for r in range(4) for k in range(5)]
    assert m.two_stage_bootstrap(between, win_stat, n_replicates=300)["A"].high > 0.5
    # one run: stage 1 cannot vary and the interval says so
    single = [bunit("A", "r0", f"k{k}", float(k % 2)) for k in range(6)]
    assert m.two_stage_bootstrap(single, win_stat, n_replicates=50)["A"].method == (
        "matched_game_bootstrap_percentile_single_run")
    # identical games everywhere: zero-width interval at the estimate
    flat = [bunit("A", f"r{r}", f"k{k}", 1.0) for r in range(2) for k in range(3)]
    ci = m.two_stage_bootstrap(flat, win_stat, n_replicates=50)["A"]
    assert (ci.low, ci.high) == (1.0, 1.0)


def test_bootstrap_keeps_matched_games_together_and_defaults_to_10000():
    assert (m.BOOTSTRAP_SEED, m.BOOTSTRAP_REPLICATES) == (20261203, 10_000)
    # A and B are identical on every matched key, so the matched difference is always 0
    units = [bunit(g, f"{g}{r}", f"k{k}", float(k % 2)) for g in "AB" for r in range(2) for k in range(4)]

    def diff(totals):
        rates = win_stat(totals)
        return {"d": None if None in (rates.get("A"), rates.get("B")) else rates["A"] - rates["B"]}

    ci = m.two_stage_bootstrap(units, diff)["d"]
    assert ci.n_replicates == 10_000 and (ci.low, ci.high) == (0.0, 0.0)


# ---- typed outputs --------------------------------------------------------------------


def result_dict(**overrides):
    data = dict(
        metric="diagnostic_team_win_rate", arm="S", arm_kind="training_lineage", analysis_unit="started_game",
        denominator_basis="started games", completion_status="all_started", focal_team="crew",
        focal_role="crewmate", matching_stratum="pooled", weights={"per_started_game": 1.0},
        estimate=0.5, n_runs=2, n_games=4, supports_population_inference=True,
        evidence_scope="population_estimate",
    )
    data.update(overrides)
    return data


def test_metric_result_schema_rules():
    assert m.MetricResult.model_validate(result_dict()).not_estimable is False
    for bad in (
        dict(estimate=None),                                            # missing value, not flagged
        dict(estimate=None, not_estimable=True),                        # flagged without a reason
        dict(not_estimable=True, reason="x"),                           # flagged but has a value
        dict(estimate=float("nan")),
        dict(evidence_scope="illustrative_only"),                       # scope disagrees with flag
        dict(analysis_unit="visit"),
        dict(unknown_key=1),
        dict(supports_population_inference=False, evidence_scope="illustrative_only",
             ci=dict(low=0.1, high=0.9, level=0.95, method="clopper_pearson_exact")),
    ):
        with pytest.raises(ValidationError):
            m.MetricResult.model_validate(result_dict(**bad))
    with pytest.raises(ValidationError):
        m.Interval(low=0.9, high=0.1, level=0.95, method="clopper_pearson_exact")
    ok = m.MetricResult.model_validate(result_dict(estimate=None, not_estimable=True, reason="no games"))
    assert ok.ci is None


# ---- record extraction ----------------------------------------------------------------

TEAMS = ["crew", "crew", "impostor"]


def ev(kind, phase, content=None, seat=None, **payload):
    return {"round": 0, "phase": phase, "kind": kind, "seat": seat, "content": content, "payload": payload}


def move(seat, room):
    return ev("action", "action", seat=seat, action={"type": "move", "room": room})


def meeting(accuse, votes, ejected, messages=("you did it", "agreed")):
    events = [ev("system", "action", "meeting_started", caller=0)]
    for (seat, target), text in zip(accuse.items(), messages):
        events.append(ev("system", "discussion", "statement", seat=seat, type="speak", intent="accuse",
                         target=target, message=text))
    events.append(ev("system", "vote", "vote_result", votes={str(s): t for s, t in votes.items()}, ejected=ejected))
    return events


def make_trace(game_id, events, condition="S", lineage=None, **overrides):
    setup = ev("system", "setup", "game start", teams=TEAMS, focal_team="crew",
               controllers={"0": "llm", "1": "llm", "2": "llm"},
               game_config={"rooms": {"hub": ["lab"], "lab": ["hub", "reactor"], "reactor": ["lab"]}})
    events = [{**e, "index": i} for i, e in enumerate([setup, *events])]
    return Trace.model_validate(trace_dict(condition, events, game_id=game_id, trace_id=f"t-{game_id}",
                                           lineage=lineage or fresh_lineage(), **overrides))


def story():
    """Two meetings: a failed vote on a teammate, then a successful vote on the impostor."""
    return [
        move(0, "lab"), move(1, "lab"), move(0, "hub"), move(1, "reactor"),
        *meeting({0: 1}, {0: 1, 1: None, 2: 1}, 1, messages=("it was P1",)),
        move(0, "lab"),
        *meeting({0: 2, 1: 2}, {0: 2, 1: 2, 2: None}, 2),
        ev("game_end", "vote", "game_end", winner="crew"),
    ]


def test_extract_counts_from_a_trace():
    counts = an.extract_counts(make_trace("g1", story()), focal_seats=[0, 1],
                               team_of=dict(enumerate(TEAMS)), focal_team="crew")
    # routes: seat0 hub-lab-hub, seat1 hub-lab-reactor, then seat0 hub-lab
    assert counts["room_route.n"] == 3
    assert {k: v for k, v in counts.items() if k.startswith("room_route.class")} == {
        "room_route.class:out_and_back": 1, "room_route.class:linear": 1, "room_route.class:single_hop": 1}
    assert m.STATISTICS["diagnostic_room_route_diversity"](counts) == pytest.approx(3.0)
    assert (counts["vote.cast"], counts["vote.opponent"]) == (4, 2)
    assert (counts["meeting.votes"], counts["eject.opponent"], counts["eject.focal"]) == (2, 1, 1)
    assert m.STATISTICS["diagnostic_ejection_contrast"](counts) == 0.0
    # plan in meeting 1 is P1 (1 of 2 focal votes), in meeting 2 is P2 (2 of 2)
    assert (counts["diag.plan.votes"], counts["diag.plan.adopted"]) == (4, 3)
    # meeting 1 failed? focal plurality target P1 was ejected -> not failed -> nobody eligible
    assert "diag.switch.eligible" not in counts
    assert (counts["msg.n"], counts["msg.chars"], counts["msg.words"]) == (3, 9 + 10 + 6, 3 + 3 + 1)
    assert "replay.requests" not in counts


def test_switching_after_failed_coordination_and_replay_requests():
    events = [
        *meeting({}, {0: 2, 1: None, 2: 0}, None),          # focal plurality P2 not ejected -> failed
        *meeting({}, {0: 2, 1: 2, 2: None}, None),           # seat0 keeps P2; seat1 had skipped -> not eligible
        *meeting({}, {0: 1, 1: 2, 2: None}, None),           # meeting 2 failed too; seat0 switches, seat1 keeps
        ev("human_action", "action", seat=2, action={"type": "wait"}, replay={"miss": True}),
        ev("human_action", "action", seat=2, action={"type": "wait"}, replay={"miss": False}),
    ]
    counts = an.extract_counts(make_trace("g1", events, condition="H"), focal_seats=[0, 1],
                               team_of=dict(enumerate(TEAMS)), focal_team="crew")
    assert (counts["diag.switch.eligible"], counts["diag.switch.switched"]) == (3, 1)
    assert (counts["replay.requests"], counts["replay.miss"]) == (2, 1)
    assert m.STATISTICS["diagnostic_replay_miss_rate"](counts) == 0.5
    assert "diag.plan.votes" not in counts and m.STATISTICS["diagnostic_plurality_plan_vote_rate"](counts) is None


def test_switch_excludes_targets_that_died():
    events = [
        *meeting({}, {0: 2, 1: 2, 2: None}, None),
        ev("elimination", "action", "elimination", seat=2, cause="kill"),
        *meeting({}, {0: 1, 1: 0}, None),
    ]
    counts = an.extract_counts(make_trace("g1", events), focal_seats=[0, 1],
                               team_of=dict(enumerate(TEAMS)), focal_team="crew")
    assert "diag.switch.eligible" not in counts


# ---- units, matching, analysis --------------------------------------------------------


def outcome(game_id, condition, won, seed, lineage=None, **overrides):
    return GameOutcome.model_validate(outcome_dict(game_id, condition, won, lineage, seed=seed, **overrides))


def fresh_pool():
    """baseline 1 run, S and H 2 runs each, 4 shared seeds. Wins: baseline 1/4, S 4/8, H 6/8."""
    wins = {"baseline": [[1, 0, 0, 0]], "S": [[1, 1, 0, 0], [1, 0, 1, 0]], "H": [[1, 1, 1, 0], [1, 1, 0, 1]]}
    outcomes = []
    for condition, runs in wins.items():
        for r, row in enumerate(runs):
            tag = f"eval-{condition}" + ("" if condition == "baseline" else f"-run{r:02d}")
            outcomes += [outcome(f"{tag}-g{g}", condition, bool(w), seed=100 + g) for g, w in enumerate(row)]
    return outcomes


def slotted(units):
    """Give legacy units (no test pool, no named focal seat) one evaluation slot per seed."""
    return [u.model_copy(update={"evaluation_slot_key": f"slot-s{u.seed}", "match_key": f"slot-s{u.seed}"})
            for u in units]


def by(report, metric, arm, contrast_arm=None):
    (found,) = [r for r in report.results if (r.metric, r.arm, r.contrast_arm) == (metric, arm, contrast_arm)]
    return found


def test_units_runs_strata_and_started_denominator():
    outcomes = fresh_pool()
    unfinished = make_trace("eval-S-run00-g9", [move(0, "lab")], seed=109, focal_seat=0)   # names its focal seat
    units = an.build_units(outcomes, [unfinished, make_trace("eval-S-run00-g0", story(), seed=100)])
    s_units = [u for u in units if u.arm == "S"]
    assert {u.run_key.split(":", 1)[1] for u in s_units} == {"S:run00", "S:run01"}
    assert {u.stratum for u in units if u.completed} == {"role=crewmate|seats=0+1|humans=0"}
    assert [u.stratum for u in units if not u.completed] == ["role=crewmate|seats=0|humans=0"]
    lineage = an.Lineage.model_validate(fresh_lineage())
    assert an.default_run_key(lineage, "S", "S-r3-o0-s0-c1-g0").endswith(":S:run03")
    assert an.default_run_key(lineage, "baseline", "eval-baseline-g0").endswith(":baseline")
    assert [u.completed for u in units if u.game_id == "eval-S-run00-g9"] == [False]
    report = an.analyze(units, n_replicates=200)
    win = by(report, "diagnostic_team_win_rate", "S")
    # 4 wins over 9 started games (8 completed + 1 started and not completed)
    assert (win.numerator, win.denominator, win.estimate) == (4, 9, pytest.approx(4 / 9))
    assert win.completion_status == "all_started" and win.analysis_unit == "started_game"
    assert (win.focal_team, win.focal_role, win.n_runs, win.n_games) == ("crew", "crewmate", 2, 9)
    assert win.ci.method == "two_stage_bootstrap_percentile" and win.ci.low <= win.estimate <= win.ci.high
    assert [(a.n_started, a.n_completed, a.n_with_trace) for a in report.arms if a.arm == "S"] == [(9, 8, 2)]
    route = by(report, "diagnostic_room_route_diversity", "S")
    assert route.estimate == pytest.approx(math.exp(m.shannon_entropy([1, 1, 2])))
    assert "traces available for 2 of 9 games" in route.notes
    assert by(report, "diagnostic_room_route_diversity", "H").reason == "no usable trace for any game of this arm"
    assert by(report, "diagnostic_replay_miss_rate", "S").not_estimable


def test_contrast_recovery_retention_and_single_run_label():
    # without an evaluation slot there is no pair, however well the strata agree
    unpaired = by(an.analyze(an.build_units(fresh_pool()), n_replicates=20),
                  "diagnostic_team_win_rate_difference", "S", "baseline")
    assert unpaired.not_estimable and unpaired.reason == an.NO_COMMON_SLOT and unpaired.n_games == 0
    report = an.analyze(slotted(an.build_units(fresh_pool())), n_replicates=300)
    assert report.bootstrap.seed == 20261203 and report.origin == "fresh"
    assert report.bootstrap.contrast_pairing == "games on evaluation_slot_key values common to both arms"
    diff = by(report, "diagnostic_team_win_rate_difference", "S", "baseline")
    assert diff.estimate == pytest.approx(0.5 - 0.25)
    assert diff.weights == {"role=crewmate|seats=0+1|humans=0": 1.0} and diff.n_games == 12 and diff.notes == []
    assert diff.matching_stratum.startswith("matched: role=crewmate")
    assert diff.ci.method == "matched_game_bootstrap_percentile_single_run"   # baseline has one run
    recovery = by(report, "diagnostic_baseline_recovery_ratio", "S", "H")
    assert recovery.estimate == pytest.approx((0.5 - 0.25) / (0.75 - 0.25)) and recovery.analysis_unit == "arm"
    assert not [r for r in report.results if r.metric == "diagnostic_baseline_recovery_ratio" and r.arm in ("H", "baseline")]
    retention = by(report, "diagnostic_retention_ratio", "S")
    assert retention.not_estimable and retention.reason == "no optimization-phase games for this arm"
    assert by(report, "diagnostic_target_voting_rate_difference", "S", "baseline").not_estimable

    opt = [outcome(f"opt-S-run00-r{i}-g{g}", "S", g < 2 + i, seed=g, phase="optimization", iteration=i)
           for i in range(2) for g in range(4)]                 # final iteration: 3 wins of 4
    report = an.analyze(slotted(an.build_units(fresh_pool() + opt)), n_replicates=100)
    assert by(report, "diagnostic_retention_ratio", "S").estimate == pytest.approx(0.5 / 0.75)

    no_reference = [o for o in fresh_pool() if o.condition != "H"]
    recovery = by(an.analyze(an.build_units(no_reference), n_replicates=50), "diagnostic_baseline_recovery_ratio", "S", "H")
    assert recovery.not_estimable and recovery.reason == "no evaluation games for arm(s): H"


def test_contrast_uses_only_strata_present_in_both_arms():
    def seats(focal):
        base = outcome_dict("x", "S", False)["seats"]
        return [{**s, "is_focal": s["seat"] in focal} for s in base]

    outcomes = [
        outcome("eval-S-run00-g0", "S", True, 1), outcome("eval-S-run00-g1", "S", True, 2),
        outcome("eval-S-run00-g2", "S", False, 3, seats=seats({0})),      # stratum only in S
        outcome("eval-baseline-g0", "baseline", False, 1), outcome("eval-baseline-g1", "baseline", True, 2),
    ]
    def diff_of(records):
        return by(an.analyze(slotted(an.build_units(records)), n_replicates=50),
                  "diagnostic_team_win_rate_difference", "S", "baseline")

    diff = diff_of(outcomes)
    assert diff.estimate == pytest.approx(1.0 - 0.5) and diff.n_games == 4
    assert diff.notes == ["strata without a match, excluded: ['role=crewmate|seats=0|humans=0']",
                          "games not on an evaluation slot common to both arms, excluded: 1 of 5"]
    diff = diff_of([outcomes[2], outcomes[3]])
    assert diff.not_estimable and diff.reason == an.NO_COMMON_SLOT and diff.weights == {}
    # the same stratum in both arms on different slots is not a pair
    same_stratum = [outcome("eval-S-run00-g0", "S", True, 1), outcome("eval-baseline-g0", "baseline", False, 2)]
    diff = diff_of(same_stratum)
    assert diff.not_estimable and diff.reason == an.NO_COMMON_SLOT and diff.n_games == 0
    # a common slot whose games sit in different strata is no matched stratum either
    diff = diff_of([outcomes[2], outcome("eval-baseline-g0", "baseline", False, 3)])
    assert diff.not_estimable and "share no role/seat/human-count stratum" in diff.reason
    # only the games on common slots enter: S wins the unshared slot, and it does not count
    partial = [outcome("eval-S-run00-g0", "S", False, 1), outcome("eval-S-run00-g1", "S", True, 9),
               outcome("eval-baseline-g0", "baseline", False, 1), outcome("eval-baseline-g1", "baseline", True, 8)]
    diff = diff_of(partial)
    assert diff.estimate == 0.0 and diff.n_games == 2
    assert diff.notes == ["games not on an evaluation slot common to both arms, excluded: 2 of 4"]


def test_archived_records_are_never_training_lineages():
    archived = [outcome(f"acc-{i}", "H" if i % 2 else "S", i < 3, seed=i, lineage=archived_lineage(),
                        phase="optimization", iteration=0) for i in range(4)]
    archived += [outcome(f"acc-e{i}", "S", True, seed=i, lineage=archived_lineage()) for i in range(2)]
    units = an.build_units(archived)
    assert {(u.arm, u.arm_kind) for u in units} == {("archived:arch", "archived_group")}
    assert {u.recorded_condition for u in units} == {"H", "S"}
    with pytest.raises(ValidationError, match="not training lineages"):
        an.GameUnit.model_validate({**units[0].model_dump(), "arm": "H", "arm_kind": "training_lineage"})
    report = an.analyze(units, n_replicates=50)
    assert {r.arm for r in report.results} == {"archived:arch"}
    assert not [r for r in report.results if r.metric in ("diagnostic_baseline_recovery_ratio",) or r.contrast_arm]
    retention = by(report, "diagnostic_retention_ratio", "archived:arch")
    assert retention.not_estimable and "not training lineages" in retention.reason
    with pytest.raises(an.MixedOriginError):
        an.build_units(archived + fresh_pool())


def preference(i, choice, condition="S", source="self_play_outcome"):
    return Preference.model_validate({
        "lineage": fresh_lineage(), "preference_id": f"p{i}", "experiment_id": "exp", "condition": condition,
        "option_a": {"candidate_id": f"p{i}-a", "kind": "action", "text": "a"},
        "option_b": {"candidate_id": f"p{i}-b", "kind": "action", "text": "b"},
        "choice": choice, "source": source,
    })


def test_preference_counts_with_exact_interval():
    prefs = [preference(i, c) for i, c in enumerate("aaaaabbbbb")] + [preference(10, "tie")]
    prefs.append(preference(11, "tie", condition="E", source="explorer"))
    e_row, s_row = an.preference_counts(prefs)
    assert (s_row.n_a, s_row.n_b, s_row.n_tie, s_row.n_total) == (5, 5, 1, 11)
    share = s_row.share_b
    assert (share.estimate, share.numerator, share.denominator) == (0.5, 5, 10)
    assert share.ci.method == "clopper_pearson_exact" and share.ci.low == pytest.approx(0.187086, abs=1e-5)
    assert share.denominator_basis == "decisive preferences (ties excluded)"
    assert e_row.share_b.not_estimable and e_row.share_b.reason == "no decisive preferences"
    assert an.analyze([], prefs, n_replicates=10).preference_counts == [e_row, s_row]


# ---- mode (a) -------------------------------------------------------------------------


def test_illustrative_mode_is_balanced_flagged_and_reports_unavailable_cells():
    traces = [make_trace(o.game_id, story(), condition=o.condition.value, seed=o.seed) for o in fresh_pool()]
    units = an.build_units(fresh_pool(), traces)
    result = an.balanced_illustrative(units, per_cell=2, seed=5)
    assert result.supports_population_inference is False and result.inference_scope == "illustrative_only"
    cells = {(c.arm, c.focal_won): c for c in result.cells}
    # baseline has a single win: the cell stays empty instead of being topped up
    assert cells[("baseline", True)].status == "unavailable"
    assert (cells[("baseline", True)].available, cells[("baseline", True)].game_ids) == (1, [])
    assert cells[("baseline", False)].status == "filled" and not result.balanced
    ids = [g for c in result.cells for g in c.game_ids]
    assert len(ids) == len(set(ids)) == 2 * 5
    assert all(g.startswith(f"eval-{c.arm}") for c in result.cells for g in c.game_ids)
    assert result == an.balanced_illustrative(list(reversed(units)), per_cell=2, seed=5)
    assert "diagnostic_team_win_rate" not in {r.metric for r in result.results}
    for r in result.results:
        assert r.supports_population_inference is False and r.ci is None
        assert r.evidence_scope == "illustrative_only" and an.ILLUSTRATIVE_NOTE in r.notes
    (voting,) = [r for r in result.results if (r.metric, r.arm) == ("diagnostic_target_voting_rate", "S")]
    assert (voting.estimate, voting.n_games) == (0.5, 4)
    (base,) = [r for r in result.results if (r.metric, r.arm) == ("diagnostic_target_voting_rate", "baseline")]
    assert base.n_games == 2 and any("unavailable cells" in n for n in base.notes)

    dumped = result.model_dump(mode="json")
    with pytest.raises(ValidationError):
        an.IllustrativeAnalysis.model_validate({**dumped, "supports_population_inference": True})
    padded = {**dumped, "cells": [dict(c) for c in dumped["cells"]]}
    donor = next(c for c in padded["cells"] if c["status"] == "filled")
    target = next(c for c in padded["cells"] if c["status"] == "unavailable")
    target.update(status="filled", game_ids=donor["game_ids"])       # backfilled with repeated games
    with pytest.raises(ValidationError):
        an.IllustrativeAnalysis.model_validate(padded)
    assert an.balanced_illustrative(units, per_cell=9, seed=5).results[0].reason == "no filled cell for this arm"


# ---- mode (b) -------------------------------------------------------------------------


def test_manuscript_figure_specs_are_marked_as_supplied_values(tmp_path):
    spec = PaperResultSpec.model_validate(spec_dict())
    figure_set = an.manuscript_figure_specs(spec, "spec.yaml")
    assert figure_set.ok and figure_set.value_source == "supplied_manuscript_values"
    assert figure_set.computed_from_records is False
    (figure,) = figure_set.figures
    assert figure.evidence_scope == "paper_result_spec" and an.MANUSCRIPT_NOTE in figure.notes
    assert figure.series[0].points[0].y == 0.4                       # values pass through unchanged
    dumped = figure_set.model_dump(mode="json")
    with pytest.raises(ValidationError):
        an.ManuscriptFigureSet.model_validate({**dumped, "value_source": "computed"})
    unmarked = {**dumped, "figures": [{**dumped["figures"][0], "notes": []}]}
    with pytest.raises(ValidationError):
        an.ManuscriptFigureSet.model_validate(unmarked)

    broken = spec_dict()
    broken["figures"][0]["series"].pop()
    bad = an.manuscript_figure_specs(PaperResultSpec.model_validate(broken), "spec.yaml")
    assert not bad.ok and bad.figures == []

    import yaml
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec_dict()))
    out = tmp_path / "figs.json"
    an.run_manuscript_figures(path, out)
    assert an.ManuscriptFigureSet.model_validate_json(out.read_text()).figures[0].figure_id == "fig-a"
    with pytest.raises(FileExistsError):
        an.run_manuscript_figures(path, out)


# ---- files and CLI --------------------------------------------------------------------


def test_run_and_cli_write_reports_in_the_matching_zone(tmp_path, monkeypatch, capsys):
    from humanplay.cli import main
    from humanplay.io import write_jsonl
    from humanplay.paths import ZoneError

    source = write_jsonl(tmp_path / "data/fresh/r1/outcomes.jsonl", fresh_pool(), root=tmp_path)
    with pytest.raises(ZoneError):
        an.run([source], tmp_path / "data/derived/archived/a.json", n_replicates=20, root=tmp_path)
    report = an.run([source], tmp_path / "data/derived/fresh/a.json", n_replicates=20, root=tmp_path)
    assert an.AnalysisReport.model_validate_json((tmp_path / "data/derived/fresh/a.json").read_text()) == report
    monkeypatch.setenv("HUMANPLAY_REPO_ROOT", str(tmp_path))
    out = tmp_path / "data/derived/fresh/ex.json"
    assert main(["offline", "analyze", "--outcomes", str(source), "--out", str(out),
                 "--illustrative-per-cell", "1"]) == 0
    assert "mode=balanced_illustrative_examples" in capsys.readouterr().out
    assert an.IllustrativeAnalysis.model_validate_json(out.read_text()).supports_population_inference is False


# ---- paper metrics: definitions --------------------------------------------------------

P_TEAMS = ["majority", "majority", "majority", "hidden"]


def decision(seat, action, kind="action", phase="discussion", **extra):
    return ev(kind, phase, seat=seat, action=action, **extra)


def say(seat, intent=None, target=None, kind="speak", **extra):
    return ev("system", "discussion", "statement", seat=seat, type=kind, intent=intent, target=target,
              message="", **extra)


def tally(votes, ejected):
    return ev("system", "vote", "vote_result", votes={str(s): t for s, t in votes.items()}, ejected=ejected)


def paper_trace(game_id, events, *, humans=(1,), max_ticks=40, condition="H", **overrides):
    controllers = {str(s): "human" if s in humans else "llm" for s in range(len(P_TEAMS))}
    setup = ev("system", "setup", "game start", teams=P_TEAMS, focal_team="majority", controllers=controllers,
               game_config={"rooms": {"hub": ["lab"], "lab": ["hub"]}, "max_ticks": max_ticks})
    events = [{**e, "index": i} for i, e in enumerate([setup, *events])]
    return Trace.model_validate(trace_dict(condition, events, game_id=game_id, trace_id=f"t-{game_id}",
                                           lineage=fresh_lineage(), **overrides))


def paper_counts(events, *, focal=(0,), humans=(1,), **kwargs):
    trace = paper_trace("g1", events, humans=humans, **kwargs)
    return an.extract_counts(trace, focal_seats=list(focal), team_of=dict(enumerate(P_TEAMS)),
                             focal_team="majority", human_seats=list(humans))


def test_game_route_taxonomy_by_ending_timing_and_action_pattern():
    assert m.route_timing(19, 40) == "early" and m.route_timing(20, 40) == "late"
    assert m.route_pattern(0, 0) == "independent"            # no joint decision point
    assert m.route_pattern(2, 1) == "independent" and m.route_pattern(3, 2) == "coordinated"
    assert m.classify_game_route("tasks_complete", 5, 40, 2, 2) == "tasks_complete|early|coordinated"
    assert m.classify_game_route("hidden_parity", 30, 40, 1, 0) == "hidden_parity|late|independent"
    with pytest.raises(ValueError):
        m.classify_game_route("", 1, 40, 0, 0)
    with pytest.raises(ValueError):
        m.route_pattern(1, 2)
    counts = {"route.n": 4, "route.class:a|early|coordinated": 2, "route.class:b|late|independent": 2,
              "room_route.class:loop": 9}
    assert m.STATISTICS["route_diversity"](counts) == pytest.approx(2.0)
    assert m.STATISTICS["route_diversity"]({"room_route.class:loop": 3}) is None


def test_action_family_and_two_decision_window():
    assert m.action_family({"type": "speak", "intent": "question"}) == "speak:request"
    assert m.action_family({"type": "speak", "intent": "request"}) == "speak:request"
    assert m.action_family({"type": "move", "room": "lab"}) == m.action_family({"type": "wait"}) == "movement"
    assert m.action_family({"type": "vote", "target": 2}) == "vote"
    assert m.action_family({"type": "vote", "target": 2}, "pursue_target") == "pursue_target"
    assert m.switched_within("vote", ["vote", "movement"]) is True
    assert m.switched_within("vote", ["vote", "vote", "movement"]) is False     # third decision is outside
    assert m.switched_within("vote", ["vote"]) is False
    assert m.switched_within("vote", []) is None


def paper_story():
    return [
        ev("system", "action", "meeting_started", caller=0),
        decision(0, {"type": "speak", "intent": "plan"}), say(0, "plan", plan_id="p1", room="lab"),
        decision(0, {"type": "speak", "intent": "request", "target": 2}), say(0, "request", 2),
        say(2, kind="pass"),                                              # the request is ignored
        decision(0, {"type": "speak", "intent": "accuse", "target": 3}), say(0, "accuse", 3),
        say(3, "defend", 3),                                              # the accusation is contradicted
        decision(0, {"type": "vote", "target": 3}, kind="vote", phase="vote"),
        tally({0: 3, 1: 3, 2: 1, 3: 1}, None),                            # tie: the vote fails
        ev("human_action", "action", seat=1, action={"type": "move", "room": "lab"}, replay={"miss": False}),
        ev("system", "action", "meeting_started", caller=0),
        decision(0, {"type": "vote", "target": 3}, kind="vote", phase="vote"),
        tally({0: 3, 1: 3, 2: 3, 3: 0}, 3),
        ev("game_end", "vote", "game_end", winner="majority", reason="all_hidden_ejected"),
    ]


def test_paper_events_are_extracted_with_eligible_and_success_counts():
    counts = paper_counts(paper_story())
    # ignored request -> accuse, vote (switched); contradiction -> vote, vote (switched);
    # failed vote -> vote (same family, not switched)
    assert (counts["switch.eligible"], counts["switch.switched"]) == (3, 2)
    assert {k: v for k, v in counts.items() if k.startswith("switch.eligible:")} == {
        "switch.eligible:ignored_request": 1, "switch.eligible:contradiction": 1, "switch.eligible:failed_vote": 1}
    assert "switch.switched:failed_vote" not in counts and "switch.censored" not in counts
    assert (counts["plan.eligible"], counts["plan.adopted"]) == (1, 1)
    assert (counts["target.eligible"], counts["target.same"]) == (1, 1)
    assert (counts["accusation.eligible"], counts.get("accusation.ejected", 0)) == (1, 0)
    assert counts["route.n"] == 1 and counts["route.class:all_hidden_ejected|early|coordinated"] == 1
    for name, value in (("switching_rate", 2 / 3), ("joint_plan_adoption_rate", 1.0),
                        ("same_target_voting_rate", 1.0), ("ejection_rate_after_targeted_accusation", 0.0)):
        assert m.STATISTICS[name](counts) == pytest.approx(value)


def test_paper_events_need_their_evidence():
    # no human partner: plans and target statements are not eligible; accusations still are
    counts = paper_counts([e for e in paper_story() if e["kind"] != "human_action"], humans=(), condition="S")
    assert "plan.eligible" not in counts and "target.eligible" not in counts
    assert counts["accusation.eligible"] == 1
    assert m.STATISTICS["joint_plan_adoption_rate"](counts) is None
    assert m.STATISTICS["same_target_voting_rate"](counts) is None
    # the plan is not adopted when the partner goes elsewhere; a plan closes at the next meeting
    story = paper_story()
    story[11] = ev("human_action", "action", seat=1, action={"type": "wait"}, replay={})
    late = ev("human_action", "action", seat=1, action={"type": "move", "room": "lab"}, adopts_plan="p1", replay={})
    counts = paper_counts(story[:13] + [late] + story[13:])
    assert (counts["plan.eligible"], counts.get("plan.adopted", 0)) == (1, 0)
    # a trigger with no later decision is censored, not eligible
    counts = paper_counts([ev("system", "action", "meeting_started", caller=0), tally({0: 3, 1: None}, None)])
    assert counts["switch.censored"] == 1 and "switch.eligible" not in counts
    assert m.STATISTICS["switching_rate"](counts) is None
    # no game_end: no route class; no tick budget: unclassified
    assert counts["route.unfinished"] == 1 and "route.n" not in counts
    counts = paper_counts(paper_story(), max_ticks=None)
    assert counts["route.unclassified"] == 1 and m.STATISTICS["route_diversity"](counts) is None
    # one focal voter and no voting teammate: no joint decision point -> independent
    end = ev("game_end", "vote", "game_end", winner="hidden", reason="hidden_parity")
    counts = paper_counts([tally({0: 3, 3: 0}, None), end])
    assert counts["route.class:hidden_parity|early|independent"] == 1


def replay_branch(game_id, variant, first, second, condition="S", **overrides):
    events = [ev("system", "action", "meeting_started", caller=0), say(0, "request", first)]
    if second is not None:
        events.append(say(0, "question", second))
    return paper_trace(game_id, events, humans=(), condition=condition, context_id="ctx-1",
                       response_variant=variant, **{"focal_seat": 0, **overrides})


def test_replay_branches_measure_repetition_by_response_variant():
    with pytest.raises(ValidationError, match="context_id"):
        Trace.model_validate(trace_dict(response_variant="silence"))
    with pytest.raises(ValidationError):
        Trace.model_validate(trace_dict(context_id="c1", response_variant="ignored"))
    traces = [
        replay_branch("eval-S-run00-b0", "contradiction", 2, 2),        # repeats the request
        replay_branch("eval-S-run00-b1", "silence", 2, 1),              # asks someone else
        replay_branch("eval-S-run00-b2", "silence", 2, None),           # no next request: not eligible
        replay_branch("eval-S-run00-b3", "endorsement", 2, 2),          # measured separately
    ]
    assert an.extract_replay_counts(traces[0], focal_seats=[0]) == {"rep.eligible": 1, "rep.repeated": 1}
    assert an.extract_replay_counts(traces[2], focal_seats=[0]) == {"rep.no_next_request": 1}
    assert an.extract_replay_counts(traces[3], focal_seats=[0]) == {"endorse.eligible": 1, "endorse.repeated": 1}
    keyed = paper_trace("k", [say(0, "request", 2, request_key="go-lab"), say(0, "request", 2, request_key="vote-3")],
                        humans=(), condition="S", context_id="c", response_variant="silence")
    assert an.extract_replay_counts(keyed, focal_seats=[0])["rep.repeated"] == 0
    units = an.build_units([], traces)
    assert {u.unit_kind for u in units} == {"replay_branch"} and {u.match_key for u in units} == {"replay:ctx-1"}
    assert all("started" not in u.counts for u in units)
    report = an.analyze(units, n_replicates=20)
    repetition = by(report, "unsupported_repetition_rate", "S")
    assert (repetition.success_events, repetition.eligible_events, repetition.estimate) == (1, 2, 0.5)
    assert repetition.analysis_unit == "replay_context" and repetition.n_games == 4
    assert any("no_next_request" in note for note in repetition.notes)
    endorsed = by(report, "endorsed_repetition_rate", "S")
    assert (endorsed.success_events, endorsed.eligible_events, endorsed.estimate) == (1, 1, 1.0)
    # replay branches are not games: no win rate, no route
    assert by(report, "diagnostic_team_win_rate", "S").not_estimable
    assert by(report, "route_diversity", "S").not_estimable
    assert [a.phase for a in report.arms] == ["replay"]


def test_replay_point_carries_context_and_variants():
    from humanplay.schemas import ReplayPoint
    base = {"lineage": fresh_lineage(), "replay_point_id": "rp1", "experiment_id": "exp", "trace_id": "t-g1",
            "game_id": "g1", "condition": "S", "event_index": 3, "round": 1, "seat": 0,
            "selected_by": "uniform_sample", "state_sha256": "a" * 64}
    point = ReplayPoint.model_validate({**base, "context_id": "ctx-1",
                                        "response_variants": ["contradiction", "silence", "endorsement"]})
    assert point.context_id == "ctx-1" and len(point.response_variants) == 3
    assert ReplayPoint.model_validate(base).response_variants == []
    for bad in ({"response_variants": ["silence"]},
                {"context_id": "c", "response_variants": ["silence", "silence"]},
                {"context_id": "c", "response_variants": ["agreement"]}):
        with pytest.raises(ValidationError):
            ReplayPoint.model_validate({**base, **bad})


# ---- paper metrics: regression on the reported arithmetic -------------------------------


def gunit(game_id, arm, counts, *, pool=None, role="hidden", run=0, seed=0, kind="game", seats=(0,)):
    humans = 1 if pool == "human_present" else 0
    # every arm plays the slot of its (pool, role, seed)
    slot = f"slot-{pool}-s{seed}-{role}" if kind == "game" and pool is not None else None
    return an.GameUnit(
        game_id=game_id, arm=arm, arm_kind="training_lineage", origin="fresh", recorded_condition=arm,
        phase="evaluation", iteration=None, run_key=f"{arm}:run{run:02d}", seed=seed, completed=kind == "game",
        has_trace=kind != "game", focal_team=role, focal_role=role, focal_seats=seats, n_human_seats=humans,
        stratum=an.stratum_label(role, seats, humans), counts=counts, role_class=role, test_pool=pool,
        unit_kind=kind, match_key=f"replay:{game_id}" if kind != "game" else slot or f"evaluation:{seed}",
        evaluation_slot_key=slot,
    )


# wins per 1000 games by (pool, arm): (hidden, majority). 0.588 * hidden + 0.412 * majority gives
# 54.0 / 48.6 / 51.3 on the human-present pool and 50.8 / 52.4 / 51.9 on the unseen-AI pool.
REPORTED_WINS = {
    ("human_present", "H"): (643, 393), ("human_present", "S"): (589, 339), ("human_present", "E"): (616, 366),
    ("unseen_ai", "H"): (611, 361), ("unseen_ai", "S"): (627, 377), ("unseen_ai", "E"): (622, 372),
}


def reported_units(n=1000, runs=2):
    units = []
    for (pool, arm), wins in REPORTED_WINS.items():
        for role, k in zip(("hidden", "majority"), wins):
            for g in range(n):
                seed = g + (0 if pool == "human_present" else 10_000) + (0 if role == "hidden" else 100_000)
                units.append(gunit(f"eval-{arm}-{pool}-{role}-g{g}", arm, {"started": 1.0, "win": float(g < k)},
                                   pool=pool, role=role, run=g % runs, seed=seed))
    return units


def test_reported_win_rate_contrasts_interaction_and_recovery():
    assert (m.BOOTSTRAP_SEED, m.BOOTSTRAP_REPLICATES) == (20261203, 10_000)
    assert m.ROLE_WEIGHTS == {"hidden": 0.588, "majority": 0.412}
    settings = an.BootstrapSettings()
    assert (settings.seed, settings.n_replicates, settings.role_weights) == (20261203, 10_000, m.ROLE_WEIGHTS)
    report = an.analyze(reported_units(), n_replicates=60)

    def win(metric, arm, versus, pool):
        (found,) = [r for r in report.results if (r.metric, r.arm, r.contrast_arm) == (metric, arm, versus)
                    and r.matching_stratum.startswith(f"test_pool={pool}")]
        return found

    levels = {(p, a): win("win_rate", a, None, p).estimate for p, a in REPORTED_WINS}
    assert levels[("human_present", "H")] == pytest.approx(0.540)
    assert levels[("human_present", "S")] == pytest.approx(0.486)
    assert levels[("unseen_ai", "S")] == pytest.approx(0.524)
    # the unweighted pooled rate differs: standardization is doing the work
    assert by(report, "diagnostic_team_win_rate", "H").estimate != pytest.approx(0.540, abs=1e-3)

    human, unseen = win("win_rate_difference", "H", "S", "human_present"), win("win_rate_difference", "H", "S", "unseen_ai")
    assert human.estimate == pytest.approx(0.054) and unseen.estimate == pytest.approx(-0.016)
    assert human.weights == m.ROLE_WEIGHTS and human.n_games == 4000 and human.n_runs == 4
    assert human.component_counts == {"H": {"eligible": 2000, "success": 1036},
                                      "S": {"eligible": 2000, "success": 928}}
    assert human.matching_stratum == "test_pool=human_present; common evaluation slots: hidden=1000, majority=1000"
    assert human.notes == [] and "common to both arms" in human.denominator_basis
    assert win("win_rate_difference", "E", "S", "human_present").estimate == pytest.approx(0.027)
    assert win("win_rate_difference", "H", "E", "human_present").estimate == pytest.approx(0.027)
    interaction = by(report, "win_rate_interaction", "H", "S")
    assert interaction.estimate == pytest.approx(0.070)
    recovery = by(report, "recovery", "E", "H")
    assert recovery.estimate == pytest.approx(0.50) and recovery.analysis_unit == "arm"
    for r in (human, unseen, interaction, recovery):
        assert r.ci.method == "two_stage_bootstrap_percentile" and r.ci.n_replicates == 60
        assert r.ci.low < r.estimate < r.ci.high and r.ci.seed == 20261203
    assert an.analyze(reported_units(), n_replicates=60).results == report.results      # seeded


def test_win_rate_contrasts_are_not_estimable_without_their_evidence():
    report = an.analyze(an.build_units(fresh_pool()), n_replicates=20)      # no test pool, no hidden/majority role
    levels = [r for r in report.results if r.metric == "win_rate" and r.arm == "H"]
    assert len(levels) == 2 and all(r.not_estimable and r.eligible_events == 0 for r in levels)
    assert levels[0].reason == "no evaluation games in test pool human_present"
    for metric, arm, versus in (("win_rate_interaction", "H", "S"), ("recovery", "E", "H"),
                                ("unsupported_repetition_recovery", "E", "H"),
                                ("joint_plan_adoption_rate_difference", "H", "S"),
                                ("ejection_rate_after_targeted_accusation_difference", "H", "S")):
        found = by(report, metric, arm, versus)
        assert found.not_estimable and found.reason and found.ci is None
    assert by(report, "recovery", "E", "H").reason == "no evaluation games for arm(s): E"
    plan = by(report, "joint_plan_adoption_rate", "H")
    assert plan.not_estimable and (plan.eligible_events, plan.success_events) == (0, 0)
    # one role only: the level cannot be standardized
    only_hidden = [u for u in reported_units(n=20) if u.role_class == "hidden"]
    report = an.analyze(only_hidden, n_replicates=10)
    level = [r for r in report.results if r.metric == "win_rate" and r.arm == "H"][0]
    assert level.not_estimable and "majority" in level.reason and level.eligible_events == 20
    assert all(r.not_estimable for r in report.results if r.metric == "win_rate_difference")
    # a stratum label may not hide two test pools
    mixed = [gunit("a", "H", {"started": 1.0}, pool="unseen_ai"), gunit("b", "H", {"started": 1.0}, pool=None)]
    with pytest.raises(ValueError, match="mixes test pools"):
        an.analyze(mixed, n_replicates=5)


def test_bootstrap_resamples_matched_games_within_strata():
    units = [m.BootstrapUnit(group="A", run=f"r{r}", match_key=f"{s}{k}", stratum=s, cell=s, counts={"started": 1})
             for r in range(2) for s, size in (("small", 1), ("large", 5)) for k in range(size)]

    def sizes(totals):
        return {s: c.get("started") for s, c in totals.items()}

    ci = m.two_stage_bootstrap(units, sizes, n_replicates=200)
    # every replicate keeps 1 matched game in the small stratum and 5 in the large one, in 2 runs
    assert (ci["small"].low, ci["small"].high) == (2.0, 2.0)
    assert (ci["large"].low, ci["large"].high) == (10.0, 10.0)
    pooled = [u.model_copy(update={"stratum": ""}) for u in units]
    assert m.two_stage_bootstrap(pooled, sizes, n_replicates=200)["small"].n_valid_replicates < 200
    # contrasts are recomputed in every replicate: the statistic sees resampled totals each time
    calls = []
    m.two_stage_bootstrap(units, lambda t: calls.append(1) or {"x": 1.0}, n_replicates=7)
    assert len(calls) == 7


def repetition_units():
    units = []
    for arm, repeated, endorsed in (("H", 33, 72), ("E", 40, 71), ("S", 49, 72)):
        for i in range(100):
            units.append(gunit(f"{arm}-c{i}-contra", arm, {"trace": 1, "rep.eligible": 1, "rep.repeated": float(i < repeated)},
                               kind="replay_branch", run=i % 3))
            units.append(gunit(f"{arm}-c{i}-endorse", arm,
                               {"trace": 1, "endorse.eligible": 1, "endorse.repeated": float(i < endorsed)},
                               kind="replay_branch", run=i % 3))
    return units


def test_reported_unsupported_repetition_recovery():
    report = an.analyze(repetition_units(), n_replicates=100)
    rates = {arm: by(report, "unsupported_repetition_rate", arm) for arm in "HES"}
    assert [(r.success_events, r.eligible_events) for r in rates.values()] == [(33, 100), (40, 100), (49, 100)]
    assert [r.estimate for r in rates.values()] == [0.33, 0.40, 0.49]
    recovery = by(report, "unsupported_repetition_recovery", "E", "H")
    assert recovery.estimate == pytest.approx(0.5625)                      # (49 - 40) / (49 - 33)
    assert recovery.component_counts["S"] == {"eligible": 100, "success": 49}
    assert recovery.ci.low < 0.5625 < recovery.ci.high and recovery.n_runs == 9
    endorsed = by(report, "endorsed_repetition_rate", "H")
    assert (endorsed.success_events, endorsed.eligible_events, endorsed.estimate) == (72, 100, 0.72)
    no_h = [u for u in repetition_units() if u.arm != "H"]
    missing = by(an.analyze(no_h, n_replicates=10), "unsupported_repetition_recovery", "E", "H")
    assert missing.not_estimable and missing.reason == "no replay branches for arm(s): H"


def coordination_unit(game_id, arm, **counts):
    return gunit(game_id, arm, {"trace": 1, "started": 1, **counts}, pool="human_present")


def test_coordination_rates_and_h_minus_s_differences_keep_event_counts():
    units = []
    for arm, plans, votes, ejections in (("H", 34, 36, 20), ("S", 24, 31, 25)):
        for i in range(100):
            units.append(coordination_unit(
                f"{arm}-g{i}", arm, **{"plan.eligible": 1, "plan.adopted": float(i < plans),
                                       "target.eligible": 1, "target.same": float(i < votes),
                                       "accusation.eligible": 2, "accusation.ejected": float(i < ejections)}))
    report = an.analyze([u.model_copy(update={"has_trace": True, "seed": i % 100, "match_key": f"evaluation:{i % 100}"})
                         for i, u in enumerate(units)], n_replicates=50)
    plan = by(report, "joint_plan_adoption_rate", "H")
    assert (plan.success_events, plan.eligible_events, plan.estimate) == (34, 100, 0.34)
    assert plan.analysis_unit == "plan_opportunity"
    assert by(report, "joint_plan_adoption_rate_difference", "H", "S").estimate == pytest.approx(0.10)
    same = by(report, "same_target_voting_rate_difference", "H", "S")
    assert same.estimate == pytest.approx(0.05)
    assert same.component_counts == {"H": {"eligible": 100, "success": 36}, "S": {"eligible": 100, "success": 31}}
    ejection = by(report, "ejection_rate_after_targeted_accusation_difference", "H", "S")
    assert ejection.estimate == pytest.approx(20 / 200 - 25 / 200) and ejection.analysis_unit == "targeted_accusation"
    assert ejection.ci.low <= ejection.estimate <= ejection.ci.high


# ---- post-freeze preferences ----------------------------------------------------------


def post_freeze(i, order, choice, lineage=None, **extra):
    from humanplay.schemas import PostFreezePreference
    return PostFreezePreference.model_validate({
        "lineage": lineage or fresh_lineage(), "preference_id": f"pf{i}", "experiment_id": "exp",
        "annotator_id": f"rater{i % 7}", "exposure_order": list(order), "choice": choice,
        "skipped": choice is None, **extra})


def test_post_freeze_preference_schema():
    ok = post_freeze(0, "HS", "H", ratings={"H": 4, "S": 3}, context_id="ctx-1")
    assert ok.exposure_order == ("H", "S") and not ok.skipped
    assert post_freeze(1, "SE", None).skipped
    for bad in (dict(order="HH", choice="H"), dict(order="HS", choice="E"),
                dict(order="HS", choice="H", skipped=True), dict(order="HS", choice=None, skipped=False),
                dict(order="HS", choice="H", ratings={"H": 4}), dict(order="HS", choice="H", ratings={"H": 4, "E": 3}),
                dict(order=["H", "baseline"], choice="H"), dict(order="HSE", choice="H")):
        with pytest.raises(ValidationError):
            post_freeze(9, bad.pop("order"), bad.pop("choice"), **bad)
    from humanplay.schemas import SCHEMAS
    assert "post_freeze_preference" in SCHEMAS


def reported_preferences():
    choices = ["H"] * 218 + ["S"] * 194 + [None] * 61                       # 412 decided, 473 in total
    prefs = [post_freeze(i, "HS" if i % 2 else "SH", c, ratings={"H": 4.0, "S": 3.5} if i < 10 else None)
             for i, c in enumerate(choices)]
    prefs += [post_freeze(1000 + i, "ES", c) for i, c in enumerate(["E"] * 96 + ["S"] * 92)]
    return prefs


def test_reported_post_freeze_preference_share_and_skips():
    rows = {(r.condition, r.versus): r for r in an.post_freeze_shares(reported_preferences())}
    assert list(rows) == [("H", "S"), ("S", "H"), ("S", "E"), ("E", "S")]
    h = rows[("H", "S")]
    assert (h.n_chosen, h.n_decided, h.n_skipped, h.n_total) == (218, 412, 61, 473)
    assert (h.share.success_events, h.share.eligible_events) == (218, 412)
    assert h.share.estimate == pytest.approx(218 / 412) and round(100 * h.share.estimate, 1) == 52.9
    assert h.share.ci.method == "clopper_pearson_exact"
    assert (round(100 * h.share.ci.low, 1), round(100 * h.share.ci.high, 1)) == (48.0, 57.8)
    assert (h.skip_rate.success_events, h.skip_rate.eligible_events) == (61, 473)
    assert h.skip_rate.estimate == pytest.approx(61 / 473)
    assert h.share.analysis_unit == "post_freeze_comparison" and h.share.contrast_arm == "S"
    assert rows[("S", "H")].n_chosen == 194 and rows[("S", "H")].n_skipped == 61
    assert h.n_decided_shown_first + rows[("S", "H")].n_decided_shown_first == 412
    assert (h.n_rating_pairs, h.mean_rating_difference) == (10, pytest.approx(0.5))
    assert rows[("S", "H")].mean_rating_difference == pytest.approx(-0.5)
    e = rows[("E", "S")]
    assert (e.n_chosen, e.n_decided, e.n_skipped) == (96, 188, 0) and e.share.estimate == pytest.approx(96 / 188)
    report = an.analyze([], post_freeze_preferences=reported_preferences(), n_replicates=5)
    assert report.post_freeze_preferences == list(rows.values())
    only_skips = an.post_freeze_shares([post_freeze(0, "HS", None)])[0]
    assert only_skips.share.not_estimable and only_skips.share.reason == "no comparison with a choice"
    assert only_skips.skip_rate.estimate == 1.0
    with pytest.raises(ValueError, match="duplicate"):
        an.post_freeze_shares([post_freeze(0, "HS", "H"), post_freeze(0, "HS", "S")])


def test_archived_groups_get_no_hse_labels_in_paper_metrics_or_preferences():
    archived = [post_freeze(i, "HS", "H", lineage=archived_lineage()) for i in range(3)]
    (row,) = an.post_freeze_shares(archived)
    assert (row.condition, row.arm_kind, row.n_total, row.n_chosen) == ("archived:arch", "archived_group", 3, 0)
    assert row.share.not_estimable and "not training lineages" in row.share.reason
    assert row.share.contrast_arm is None and row.skip_rate.not_estimable
    with pytest.raises(an.MixedOriginError):
        an.analyze([], post_freeze_preferences=archived + [post_freeze(9, "HS", "H")], n_replicates=5)
    games = [outcome(f"acc-{i}", "H" if i % 2 else "S", i < 3, seed=i, lineage=archived_lineage()) for i in range(6)]
    report = an.analyze(an.build_units(games), n_replicates=20)
    assert {r.arm for r in report.results} == {"archived:arch"} and {r.arm_kind for r in report.results} == {"archived_group"}
    paper_only = {"win_rate_difference", "win_rate_interaction", "recovery", "unsupported_repetition_recovery"}
    assert not paper_only & {r.metric for r in report.results}
    assert not [r for r in report.results if r.contrast_arm]


def test_units_read_test_pool_role_class_and_match_key():
    def seats(humans):
        return [{"seat": i, "role": "crew" if i < 2 else "saboteur", "team": "majority" if i < 2 else "hidden",
                 "controller": "human" if i in humans else "llm", "llm_config_id": None if i in humans else "player",
                 "is_focal": i == 0, "survived": True, "won": i < 2} for i in range(3)]

    present = outcome("eval-S-run00-g0", "S", True, 1, seats=seats({1}), winning_team="majority",
                      test_population="human_present")
    unseen = outcome("eval-S-run00-g1", "S", True, 1, seats=seats(()), winning_team="majority",
                     test_population="unseen_ai", opponent_family="held-out")
    by_id = {u.game_id: u for u in an.build_units([present, unseen])}
    first, second = by_id["eval-S-run00-g0"], by_id["eval-S-run00-g1"]
    assert (first.test_pool, first.role_class, first.n_human_seats) == ("human_present", "majority", 1)
    assert (second.test_pool, second.stratum) == ("unseen_ai", "role=crew|seats=0|humans=0")
    assert first.match_key == second.match_key == "evaluation:1" and first.stratum != second.stratum
    assert an.role_class_of("crew", "crewmate") is None and an.role_class_of(None, "hidden") == "hidden"
