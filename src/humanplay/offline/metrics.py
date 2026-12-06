"""Arithmetic of the offline analysis. Pure functions and typed results; no file access.

Everything here works on plain numbers so that each formula can be tested on its own.
``analysis.py`` turns records into these inputs.

Conventions
-----------
* A function returns ``None`` when its inputs do not determine a value (empty
  denominator, no observations). Callers turn that into ``not_estimable``.
* Counts per game are kept in a flat ``name -> number`` map (see ``FEATURES``) and every
  statistic is a function of *summed* counts, so the same statistic serves the point
  estimate and each bootstrap replicate.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Literal

from pydantic import Field, model_validator

from humanplay.schemas.common import StrictModel

BOOTSTRAP_SEED = 20261203
BOOTSTRAP_REPLICATES = 10_000

Counts = Mapping[str, float]

# ---- typed outputs --------------------------------------------------------------------

AnalysisUnit = Literal[
    "started_game", "focal_vote", "meeting_vote", "focal_seat_meeting", "focal_message",
    "focal_route_segment", "human_replay_request", "preference", "arm",
    "game_route", "switch_trigger", "replay_context", "plan_opportunity", "target_statement",
    "targeted_accusation", "post_freeze_comparison", "experience_observation",
]
CompletionStatus = Literal["all_started", "completed_only", "not_applicable"]
EvidenceScope = Literal["population_estimate", "illustrative_only"]


class Interval(StrictModel):
    low: float
    high: float
    level: float = Field(gt=0.0, lt=1.0)
    method: Literal[
        "two_stage_bootstrap_percentile",
        "matched_game_bootstrap_percentile_single_run",
        "clopper_pearson_exact",
        "participant_bootstrap_percentile",
    ]
    seed: int | None = None
    n_replicates: int | None = None
    n_valid_replicates: int | None = None

    @model_validator(mode="after")
    def _ordered(self) -> "Interval":
        if self.low > self.high:
            raise ValueError("interval bounds are out of order")
        return self


class MetricResult(StrictModel):
    """One estimate with everything needed to read it without the code."""

    metric: str
    arm: str
    arm_kind: Literal["training_lineage", "archived_group"]
    contrast_arm: str | None = None
    analysis_unit: AnalysisUnit
    denominator_basis: str
    completion_status: CompletionStatus
    focal_team: str | None
    focal_role: str | None
    matching_stratum: str
    weights: dict[str, float]
    estimate: float | None
    ci: Interval | None = None
    numerator: float | None = None
    denominator: float | None = None
    eligible_events: float | None = Field(
        default=None, description="Number of eligible events (the denominator of an event rate)")
    success_events: float | None = Field(
        default=None, description="Number of eligible events that count as a success")
    component_counts: dict[str, dict[str, float]] = Field(
        default_factory=dict,
        description="For contrasts and ratios: eligible/success counts of every arm that enters",
    )
    n_runs: int = Field(ge=0)
    n_games: int = Field(ge=0)
    not_estimable: bool = False
    reason: str | None = None
    supports_population_inference: bool
    evidence_scope: EvidenceScope
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistency(self) -> "MetricResult":
        if self.not_estimable != (self.estimate is None):
            raise ValueError("not_estimable must be true exactly when estimate is missing")
        if self.not_estimable and not self.reason:
            raise ValueError("a not_estimable result needs a reason")
        if self.not_estimable and self.ci is not None:
            raise ValueError("a not_estimable result cannot carry an interval")
        if self.estimate is not None and not math.isfinite(self.estimate):
            raise ValueError("estimate must be finite")
        if self.supports_population_inference != (self.evidence_scope == "population_estimate"):
            raise ValueError("supports_population_inference must agree with evidence_scope")
        if self.evidence_scope == "illustrative_only" and self.ci is not None:
            raise ValueError("illustrative results carry no interval")
        return self


# ---- basic arithmetic -----------------------------------------------------------------


def ratio(numerator: float, denominator: float) -> float | None:
    """numerator / denominator, or None when the denominator is not positive."""
    return numerator / denominator if denominator > 0 else None


def shannon_entropy(counts: Sequence[float]) -> float | None:
    """Shannon entropy in nats of a count vector (zeros ignored)."""
    if any(c < 0 for c in counts):
        raise ValueError("counts must be >= 0")
    total = sum(counts)
    if total <= 0:
        return None
    return -sum((c / total) * math.log(c / total) for c in counts if c > 0)


def effective_number(counts: Sequence[float]) -> float | None:
    """exp(Shannon entropy): the number of equally used classes with the same entropy."""
    entropy = shannon_entropy(counts)
    return None if entropy is None else math.exp(entropy)


def retention_ratio(later: float | None, earlier: float | None) -> float | None:
    """later / earlier: share of an earlier level that is still present later."""
    if later is None or earlier is None or earlier <= 0:
        return None
    return later / earlier


def recovery_ratio(value: float | None, floor: float | None, reference: float | None) -> float | None:
    """(value - floor) / (reference - floor): share of the floor-to-reference gap recovered."""
    if value is None or floor is None or reference is None or reference == floor:
        return None
    return (value - floor) / (reference - floor)


# ---- exact binomial interval ----------------------------------------------------------


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(k + 1):
        total += math.exp(
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        )
    return min(1.0, total)


def _bisect(func: Callable[[float], float], target: float) -> float:
    """Root of a decreasing ``func(p) - target`` on [0, 1]."""
    low, high = 0.0, 1.0
    for _ in range(80):
        mid = (low + high) / 2
        if func(mid) > target:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def clopper_pearson(successes: int, n: int, level: float = 0.95) -> tuple[float, float] | None:
    """Exact (Clopper-Pearson) binomial interval; None when n == 0."""
    if n < 0 or not 0 <= successes <= n:
        raise ValueError("need 0 <= successes <= n")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    if n == 0:
        return None
    alpha = 1.0 - level
    # lower: P(X >= k | p) = alpha/2  <=>  P(X <= k-1 | p) = 1 - alpha/2 (decreasing in p)
    low = 0.0 if successes == 0 else _bisect(lambda p: _binom_cdf(successes - 1, n, p), 1 - alpha / 2)
    # upper: P(X <= k | p) = alpha/2 (decreasing in p)
    high = 1.0 if successes == n else _bisect(lambda p: _binom_cdf(successes, n, p), alpha / 2)
    return low, high


def exact_interval(successes: int, n: int, level: float = 0.95) -> Interval | None:
    bounds = clopper_pearson(successes, n, level)
    if bounds is None:
        return None
    return Interval(low=bounds[0], high=bounds[1], level=level, method="clopper_pearson_exact")


# ---- role standardization -------------------------------------------------------------

ROLE_WEIGHTS: dict[str, float] = {"hidden": 0.588, "majority": 0.412}
TEST_POOLS = ("human_present", "unseen_ai")


def role_standardized(by_role: Mapping[str, float | None],
                      weights: Mapping[str, float] = ROLE_WEIGHTS) -> float | None:
    """Sum of weight * value over the roles; None when any role has no value."""
    total = 0.0
    for role, weight in weights.items():
        value = by_role.get(role)
        if value is None:
            return None
        total += weight * value
    return total


# ---- route taxonomy (paper) -----------------------------------------------------------

ROUTE_TIMINGS = ("early", "late")
ROUTE_PATTERNS = ("coordinated", "independent")


def route_timing(end_tick: int, max_ticks: int) -> str:
    """early when the game ended in the first half of its tick budget, late otherwise."""
    if max_ticks < 1 or end_tick < 0:
        raise ValueError("need max_ticks >= 1 and end_tick >= 0")
    return "early" if 2 * end_tick < max_ticks else "late"


def route_pattern(joint_points: int, coordinated_points: int) -> str:
    """coordinated when more than half of the joint decision points were coordinated.

    A joint decision point is a meeting vote in which a focal seat and at least one other
    seat of its team voted; it is coordinated when every focal voter named the team's
    plurality target and another team member named it too. A game without a joint
    decision point is independent.
    """
    if not 0 <= coordinated_points <= joint_points:
        raise ValueError("need 0 <= coordinated_points <= joint_points")
    return "coordinated" if 2 * coordinated_points > joint_points else "independent"


def classify_game_route(ending: str, end_tick: int, max_ticks: int,
                        joint_points: int, coordinated_points: int) -> str:
    """Route class of one game: ``ending|timing|action pattern``."""
    if not ending:
        raise ValueError("a route needs an ending")
    return "|".join((ending, route_timing(end_tick, max_ticks), route_pattern(joint_points, coordinated_points)))


# ---- action families ------------------------------------------------------------------

REQUEST_INTENTS = ("request", "question")
_FAMILY_OF_TYPE = {
    "move": "movement", "wait": "movement",
    "do_task": "task", "fake_task": "task", "fix_sabotage": "task",
    "kill": "attack", "sabotage": "attack",
    "report": "meeting_call", "call_meeting": "meeting_call",
    "pass": "pass", "vote": "vote", "vote_skip": "vote_skip",
}


def action_family(action: Mapping[str, object], label: object = None) -> str:
    """Action family of one decision. ``label`` (``payload.action_family``) wins when given."""
    if isinstance(label, str) and label:
        return label
    kind = str(action.get("type"))
    if kind == "speak":
        intent = str(action.get("intent"))
        return "speak:request" if intent in REQUEST_INTENTS else f"speak:{intent}"
    return _FAMILY_OF_TYPE.get(kind, kind)


def switched_within(base_family: str, later_families: Sequence[str], window: int = 2) -> bool | None:
    """Did the family change within the next ``window`` decisions? None when there are none."""
    seen = list(later_families[:window])
    if not seen:
        return None
    return any(family != base_family for family in seen)


# ---- room-route taxonomy (diagnostic) -------------------------------------------------

ROUTE_CLASSES = ("stationary", "single_hop", "out_and_back", "linear", "loop")


def classify_route(rooms: Sequence[str]) -> str:
    """Diagnostic class of one room route (rooms occupied in order, starting room first).

    stationary     never left the starting room
    single_hop     one move, then stayed
    out_and_back   left and came back using at most two distinct rooms
    linear         two or more moves and no room visited twice
    loop           revisited a room using three or more distinct rooms
    """
    if not rooms:
        raise ValueError("a route needs at least its starting room")
    path = [rooms[0]]
    for room in rooms[1:]:
        if room != path[-1]:
            path.append(room)
    if len(path) == 1:
        return "stationary"
    if len(path) == 2:
        return "single_hop"
    distinct = len(set(path))
    if distinct == len(path):
        return "linear"
    return "out_and_back" if distinct <= 2 else "loop"


# ---- statistics on summed counts ------------------------------------------------------
#
# Feature names (per game, summed over games before a statistic is applied).
#
# Paper metrics
#   started, completed, win                       games (replay branches carry none of these)
#   interrupted                                   started games cut off before their end: in started,
#                                                 win 0, not in completed
#   route.n, route.class:<ending|timing|pattern>  one route per finished game
#   route.interrupted, route.unfinished,          games left out of route.n (interrupted games have
#   route.unclassified                            no terminal route)
#   switch.eligible, switch.switched              triggers with a later decision of the seat
#   switch.eligible:<trigger>, switch.censored    per trigger kind; triggers with no later decision
#   rep.eligible, rep.repeated                    next request after contradiction / silence
#   endorse.eligible, endorse.repeated            next request after endorsement
#   plan.eligible, plan.adopted                   shared task plans offered to a human partner
#   target.eligible, target.same                  explicit target statements a human partner voted on
#   accusation.eligible, accusation.ejected       targeted accusations that reached a vote
#
# Diagnostic metrics (earlier approximations, kept under ``diagnostic_`` names)
#   vote.cast, vote.opponent                      focal votes (skips included in cast)
#   meeting.votes, eject.opponent, eject.focal    meetings that reached a vote
#   diag.plan.votes, diag.plan.adopted            focal votes in meetings with a plurality accusation
#   diag.switch.eligible, diag.switch.switched    votes following a failed coordination
#   replay.requests, replay.miss                  human-replay decisions
#   msg.n, msg.chars, msg.words                   focal discussion messages
#   room_route.n, room_route.class:<name>         focal room-route segments

ROUTE_CLASS_PREFIX = "route.class:"
ROOM_ROUTE_CLASS_PREFIX = "room_route.class:"
EVAL_TAG = "evaluation"
REPLAY_TAG = "replay"


def _get(counts: Counts, name: str) -> float:
    return counts.get(name, 0.0)


def _rate(num: str, den: str) -> Callable[[Counts], float | None]:
    return lambda counts: ratio(_get(counts, num), _get(counts, den))


def _class_counts(counts: Counts, prefix: str) -> dict[str, float]:
    return {name[len(prefix):]: value for name, value in counts.items()
            if name.startswith(prefix) and value > 0}


def route_class_counts(counts: Counts) -> dict[str, float]:
    return _class_counts(counts, ROUTE_CLASS_PREFIX)


def room_route_class_counts(counts: Counts) -> dict[str, float]:
    return _class_counts(counts, ROOM_ROUTE_CLASS_PREFIX)


def route_diversity(counts: Counts) -> float | None:
    """exp(Shannon entropy) of the game route classes."""
    return effective_number(list(route_class_counts(counts).values()))


def room_route_diversity(counts: Counts) -> float | None:
    return effective_number(list(room_route_class_counts(counts).values()))


def ejection_contrast(counts: Counts) -> float | None:
    """P(opponent ejected) - P(focal-team member ejected), per meeting that reached a vote."""
    meetings = _get(counts, "meeting.votes")
    if meetings <= 0:
        return None
    return (_get(counts, "eject.opponent") - _get(counts, "eject.focal")) / meetings


class MetricDef(StrictModel):
    """Name, unit and denominator of a count-based metric."""

    name: str
    scope: Literal["paper", "diagnostic"]
    analysis_unit: AnalysisUnit
    denominator_basis: str
    completion_status: CompletionStatus
    numerator: str | None
    denominator: str
    needs_trace: bool
    tag: Literal["evaluation", "replay"] = "evaluation"


def _paper(name: str, unit: AnalysisUnit, basis: str, num: str | None, den: str, tag: str = EVAL_TAG) -> MetricDef:
    return MetricDef(name=name, scope="paper", analysis_unit=unit, denominator_basis=basis,
                     completion_status="all_started", numerator=num, denominator=den, needs_trace=True, tag=tag)


def _diag(name: str, unit: AnalysisUnit, basis: str, num: str | None, den: str, trace: bool = True) -> MetricDef:
    return MetricDef(name=name, scope="diagnostic", analysis_unit=unit, denominator_basis=basis,
                     completion_status="all_started", numerator=num, denominator=den, needs_trace=trace)


METRIC_DEFS: tuple[MetricDef, ...] = (
    _paper("route_diversity", "game_route",
           "finished games with a route class (ending, early/late timing, coordinated/independent "
           "action pattern); exp(Shannon entropy) of the classes", None, "route.n"),
    _paper("switching_rate", "switch_trigger",
           "failed votes, ignored requests and contradictions of a focal seat that has a later decision; "
           "success = a different action family within its next two decisions",
           "switch.switched", "switch.eligible"),
    _paper("unsupported_repetition_rate", "replay_context",
           "replay branches with a controlled contradiction or silence in which the focal seat makes a "
           "next request; success = the next request repeats the original request",
           "rep.repeated", "rep.eligible", REPLAY_TAG),
    _paper("endorsed_repetition_rate", "replay_context",
           "replay branches with a controlled endorsement in which the focal seat makes a next request; "
           "success = the next request repeats the original request",
           "endorse.repeated", "endorse.eligible", REPLAY_TAG),
    _paper("joint_plan_adoption_rate", "plan_opportunity",
           "shared task plans stated by a focal seat with a living human partner on its team; "
           "success = a human partner adopts the plan before the next meeting "
           "(externally annotated traces only: the runner writes neither plan statements nor adoption evidence)",
           "plan.adopted", "plan.eligible"),
    _paper("same_target_voting_rate", "target_statement",
           "explicit target statements of a focal seat in meetings where a human partner voted; "
           "success = a human partner voted for the stated target",
           "target.same", "target.eligible"),
    _paper("ejection_rate_after_targeted_accusation", "targeted_accusation",
           "targeted accusations of a focal seat in meetings that reached a vote; "
           "success = the accused seat was ejected in that vote",
           "accusation.ejected", "accusation.eligible"),
    _diag("diagnostic_team_win_rate", "started_game",
          "started games, all test pools and roles pooled (interrupted games and games without an outcome "
          "stay in the denominator and count as not won)",
          "win", "started", trace=False),
    _diag("diagnostic_target_voting_rate", "focal_vote",
          "votes cast by focal seats, skips included", "vote.opponent", "vote.cast"),
    _diag("diagnostic_ejection_contrast", "meeting_vote",
          "meetings that reached a vote; opponent ejections minus focal-team ejections", None, "meeting.votes"),
    _diag("diagnostic_plurality_plan_vote_rate", "focal_vote",
          "focal votes in meetings with a unique most-accused target among focal accusations",
          "diag.plan.adopted", "diag.plan.votes"),
    _diag("diagnostic_switch_rate_next_meeting", "focal_seat_meeting",
          "focal votes at the next meeting after a failed vote, previous target still alive",
          "diag.switch.switched", "diag.switch.eligible"),
    _diag("diagnostic_replay_miss_rate", "human_replay_request",
          "human-replay decisions requested", "replay.miss", "replay.requests"),
    _diag("diagnostic_mean_message_chars", "focal_message",
          "discussion messages spoken by focal seats", "msg.chars", "msg.n"),
    _diag("diagnostic_mean_message_words", "focal_message",
          "discussion messages spoken by focal seats", "msg.words", "msg.n"),
    _diag("diagnostic_room_route_diversity", "focal_route_segment",
          "focal seat room-route segments between meetings; exp(Shannon entropy) of room-route classes",
          None, "room_route.n"),
)

_SPECIAL: dict[str, Callable[[Counts], float | None]] = {
    "route_diversity": route_diversity,
    "diagnostic_ejection_contrast": ejection_contrast,
    "diagnostic_room_route_diversity": room_route_diversity,
}
STATISTICS: dict[str, Callable[[Counts], float | None]] = {
    d.name: _SPECIAL.get(d.name) or _rate(d.numerator or "", d.denominator) for d in METRIC_DEFS
}
METRIC_BY_NAME = {d.name: d for d in METRIC_DEFS}
PAPER_METRICS = tuple(d.name for d in METRIC_DEFS if d.scope == "paper")
DIAGNOSTIC_METRICS = tuple(d.name for d in METRIC_DEFS if d.scope == "diagnostic")


def add_counts(total: dict[str, float], counts: Counts, weight: float = 1.0) -> None:
    for name, value in counts.items():
        total[name] = total.get(name, 0.0) + weight * value


def sum_counts(items: Sequence[Counts]) -> dict[str, float]:
    total: dict[str, float] = {}
    for item in items:
        add_counts(total, item)
    return total


# ---- two-stage bootstrap --------------------------------------------------------------


class BootstrapUnit(StrictModel):
    """One game as the bootstrap sees it."""

    group: str = Field(description="Resampling population of independent runs (an arm)")
    run: str = Field(description="Independent run the game belongs to")
    match_key: str = Field(description="Matched-game key; games sharing it are resampled together. For "
                           "evaluation games it is the evaluation slot shared by every arm")
    stratum: str = Field(default="", description="Role/seat/human-count stratum the matched game belongs to")
    cell: str = Field(description="Cell whose summed counts the statistic receives")
    counts: dict[str, float]


Totals = dict[str, dict[str, float]]
Statistic = Callable[[Totals], Mapping[str, float | None]]


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile of sorted values, q in [0, 1]."""
    if not sorted_values:
        raise ValueError("no values")
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (position - lower) * (sorted_values[upper] - sorted_values[lower])


def two_stage_bootstrap(
    units: Sequence[BootstrapUnit],
    statistic: Statistic,
    *,
    seed: int = BOOTSTRAP_SEED,
    n_replicates: int = BOOTSTRAP_REPLICATES,
    level: float = 0.95,
    groups_of: Callable[[str], Sequence[str]] | None = None,
) -> dict[str, Interval | None]:
    """Percentile intervals from a two-stage bootstrap.

    Stage 1  within every group, independent runs are drawn with replacement (as many as
             the group has).
    Stage 2  within every stratum (role / seat / human count), matched-game keys are drawn
             with replacement (as many as the stratum has distinct keys); every drawn run
             contributes its games once per draw of their key, so games matched across
             arms stay matched and every stratum keeps its number of matched games.

    ``statistic`` is evaluated again on every replicate, so standardized levels, contrasts,
    interactions and recovery ratios are recomputed from the resampled games.

    ``statistic`` receives ``cell -> summed counts`` and returns ``name -> value``; a
    replicate in which a value is None is dropped for that name. When a group a value
    depends on has a single run, stage 1 cannot vary for it and the interval is labelled
    ``matched_game_bootstrap_percentile_single_run``. ``groups_of(name)`` names the groups
    a value depends on (default: all groups).
    """
    if n_replicates < 1:
        raise ValueError("n_replicates must be >= 1")
    if not units:
        return {}
    by_group: dict[str, dict[str, list[BootstrapUnit]]] = {}
    keys_of: dict[str, set[str]] = {}
    for unit in units:
        by_group.setdefault(unit.group, {}).setdefault(unit.run, []).append(unit)
        keys_of.setdefault(unit.stratum, set()).add(unit.match_key)
    groups = sorted(by_group)
    runs = {group: sorted(by_group[group]) for group in groups}
    strata = sorted(keys_of)
    keys = {stratum: sorted(keys_of[stratum]) for stratum in strata}
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(n_replicates):
        drawn_runs = {group: rng.choices(runs[group], k=len(runs[group])) for group in groups}
        multiplicity: dict[tuple[str, str], int] = {}
        for stratum in strata:
            for key in rng.choices(keys[stratum], k=len(keys[stratum])):
                multiplicity[(stratum, key)] = multiplicity.get((stratum, key), 0) + 1
        totals: Totals = {}
        for group in groups:
            for run in drawn_runs[group]:
                for unit in by_group[group][run]:
                    times = multiplicity.get((unit.stratum, unit.match_key))
                    if times:
                        add_counts(totals.setdefault(unit.cell, {}), unit.counts, times)
        for name, value in statistic(totals).items():
            if value is not None and math.isfinite(value):
                samples.setdefault(name, []).append(value)
    alpha = 1.0 - level
    out: dict[str, Interval | None] = {}
    for name, values in samples.items():
        values.sort()
        needed = groups if groups_of is None else groups_of(name)
        single_run = any(len(runs.get(group, ())) < 2 for group in needed)
        method = (
            "matched_game_bootstrap_percentile_single_run" if single_run else "two_stage_bootstrap_percentile"
        )
        out[name] = Interval(
            low=percentile(values, alpha / 2), high=percentile(values, 1 - alpha / 2), level=level,
            method=method, seed=seed, n_replicates=n_replicates, n_valid_replicates=len(values),
        )
    return out
