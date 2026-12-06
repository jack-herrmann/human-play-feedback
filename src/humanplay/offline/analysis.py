"""Offline analysis: records -> typed estimates. Three independent entry points.

``analyze``                 estimates with a two-stage bootstrap from the records supplied
``balanced_illustrative``   mode (a): balanced example cells, descriptive only,
                            ``supports_population_inference = False``
``manuscript_figure_specs`` mode (b): supplied manuscript values -> figure specifications,
                            marked ``value_source = "supplied_manuscript_values"``

The modes share arithmetic (``metrics.py``) and nothing else: no mode reads another
mode's output.

Arms
----
Fresh records are grouped by their recorded condition (``arm_kind = training_lineage``).
Archived records are grouped by their archive reference (``arm_kind = archived_group``)
and are never given an H / S / E lineage label; metrics that are defined between
training lineages (retention, recovery) are ``not_estimable`` for them.

Paper metrics (all for focal seats; names and denominators in ``metrics.METRIC_DEFS``)
------------------------------------------------------------------------------------
experience            enjoyment (mean rating), quit rate and return rate per arm and as H - S,
                      from typed ``experience_observation`` records; ``not_estimable`` with the
                      reason when no observation of that kind was supplied
win rate              per test pool, standardized over the focal role with weights
                      58.8% hidden / 41.2% majority; contrasts use only the games on
                      ``evaluation_slot_key`` values that both arms played, and are
                      ``not_estimable`` when a required role has no such pair (a shared
                      role/seat/human-count stratum is not a pair)
interaction           (H - S | human_present) - (H - S | unseen_ai)
recovery              (E - S) / (H - S) on the human-present pool
route                 one class per finished game: ending | early/late | coordinated/independent
                      (``metrics.classify_game_route``); diversity = exp(Shannon entropy)
switching             after a failed vote, an ignored request or a contradiction, a different
                      action family within the seat's next two decisions
unsupported           in a replay branch whose controlled response is a contradiction or
repetition            silence, the next request repeats the original one; branches with an
                      endorsement are measured separately (``endorsed_repetition_rate``)
repetition recovery   (S - E) / (S - H) on the unsupported repetition rate
joint-plan adoption   a human partner adopts a shared task plan / eligible plan opportunities.
                      Needs externally annotated traces: the runner in this repository has no
                      ``plan`` statement and writes no adoption evidence, so its traces (fresh
                      human play included) never make this metric estimable
same-target voting    a human partner votes for the target a focal seat stated explicitly /
                      eligible target statements
ejection after        the accused seat is ejected / targeted accusations that reached a vote;
accusation            reported per arm and as H - S

Every event rate keeps ``eligible_events`` and ``success_events``; a rate without eligible
events is ``not_estimable``.

Interrupted games (``end_reason = "interrupted"``, or a trace cut off by an ``interrupted``
event) were started: they stay in every per-started-game denominator and count as not won.
They are not completed games: they are left out of ``n_completed``, get no route class
(``route.interrupted``) and are never drawn as completed-only examples.

Diagnostic metrics (earlier approximations; ``diagnostic_`` names)
-----------------------------------------------------------------
room route            rooms a seat occupies between two meetings (``metrics.classify_route``)
plurality plan        the unique most-accused target among focal accusations in a meeting;
                      share of focal votes cast for it
next-meeting switch   a focal seat voting for a different target at the meeting after a
                      failed vote
replay miss           a human-replay decision for which no archived decision was legal
retention             evaluation team-win rate / team-win rate of the final optimization
                      iteration of the same arm
baseline recovery     (arm - baseline) / (reference - baseline) on the pooled team-win rate
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from humanplay.io import dump_json, load_model, load_structured, read_jsonl
from humanplay.offline import metrics as m
from humanplay.offline import paper_spec
from humanplay.offline.metrics import BootstrapUnit, Interval, MetricResult
from humanplay.paths import check_write, repo_root
from humanplay.schemas.common import SCHEMA_VERSION, DataOrigin, Lineage, Phase, StrictModel
from humanplay.schemas.common import evaluation_slot_key as slot_key_of
from humanplay.schemas.experience import EXPERIENCE_KINDS, ExperienceObservation
from humanplay.schemas.figure import FigureSpec, PaperResultSpec
from humanplay.schemas.outcome import GameOutcome
from humanplay.schemas.post_freeze import PostFreezePreference
from humanplay.schemas.preference import Preference
from humanplay.schemas.start import GameStart
from humanplay.schemas.trace import Trace

ArmKind = Literal["training_lineage", "archived_group"]
SEP = "\x1f"
POOLED = "pooled"
LAST_OPT = "optimization_last"
EVAL = m.EVAL_TAG
REPLAY = m.REPLAY_TAG
SLOT = "slot"                                   # cells of one arm on one evaluation slot (started, win)
INTERRUPTED = "interrupted"
PLAN_INTENT = "plan"
EXTERNAL_ANNOTATION_METRICS = ("joint_plan_adoption_rate",)
PLAN_ANNOTATION_NOTE = (
    "requires externally annotated traces: plan statements (intent 'plan', plan_id / room) and human "
    "adoption evidence (adopts_plan) are not written by the runner in this repository, so fresh play, "
    "human-present play included, cannot make this metric estimable"
)
NO_COMMON_SLOT = ("no evaluation_slot_key is common to both arms; a shared role/seat/human-count "
                  "stratum is not a pair")
PAPER_CONTRASTS = (("H", "S"), ("E", "S"), ("H", "E"))
COORDINATION_METRICS = ("joint_plan_adoption_rate", "same_target_voting_rate",
                        "ejection_rate_after_targeted_accusation")
ILLUSTRATIVE_NOTE = (
    "Balanced illustrative examples: cells are equalized by design. Values describe the "
    "selected games only and do not estimate any effect in the full study."
)
MANUSCRIPT_NOTE = "Values are supplied manuscript values; they were not computed by this repository."


class MixedOriginError(Exception):
    """Inputs mix fresh and archived records."""


# ---- arms and units -------------------------------------------------------------------


def arm_of(lineage: Lineage, recorded_condition: str) -> tuple[str, ArmKind]:
    """Arm label of a record. Archived records are grouped by archive, never by lineage."""
    if lineage.origin is DataOrigin.FRESH:
        return recorded_condition, "training_lineage"
    assert lineage.archive_ref is not None
    return f"archived:{lineage.archive_ref.archive_id}", "archived_group"


def default_run_key(lineage: Lineage, arm: str, game_id: str) -> str:
    """Independent-run key: ``runNN`` / ``rN`` in a fresh game id, the archive file for archived records."""
    if lineage.origin is DataOrigin.FRESH:
        assert lineage.run_id is not None
        return _fresh_run_key(lineage.run_id, arm, game_id)
    assert lineage.archive_ref is not None
    return f"{lineage.archive_ref.archive_id}:{lineage.archive_ref.relative_path}"


def _fresh_run_key(run_id: str, arm: str, game_id: str) -> str:
    found = re.search(r"(?:^|-)(?:run|r)(\d+)(?:-|$)", game_id)
    return f"{run_id}:{arm}" + (f":run{int(found.group(1)):02d}" if found else "")


def role_class_of(focal_team: str | None, focal_role: str | None) -> str | None:
    """hidden / majority, read from the focal team or role name; None when neither names it."""
    for value in (focal_team, focal_role):
        if value in m.ROLE_WEIGHTS:
            return value
    return None


def stratum_label(role: str | None, focal_seats: Sequence[int], n_human_seats: int | None) -> str:
    seats = "+".join(str(s) for s in sorted(focal_seats)) or "unknown"
    humans = "unknown" if n_human_seats is None else str(n_human_seats)
    return f"role={role or 'unknown'}|seats={seats}|humans={humans}"


class GameUnit(StrictModel):
    """One started game, reduced to what the analysis needs."""

    game_id: str
    arm: str
    arm_kind: ArmKind
    origin: DataOrigin
    recorded_condition: str
    phase: Phase
    iteration: int | None
    run_key: str
    seed: int
    completed: bool = Field(description="Reached the outcome writer without being interrupted")
    interrupted: bool = Field(
        default=False, description="Cut off before its end (end_reason 'interrupted'): started, not won, "
        "not completed")
    has_trace: bool
    focal_team: str | None
    focal_role: str | None
    focal_seats: tuple[int, ...]
    n_human_seats: int | None
    stratum: str
    counts: dict[str, float]
    role_class: str | None = None
    test_pool: str | None = None
    unit_kind: Literal["game", "replay_branch"] = "game"
    context_id: str | None = None
    response_variant: str | None = None
    match_key: str | None = Field(
        default=None, description="Bootstrap resampling key: the evaluation slot shared across arms "
        "(replay context for replay branches; phase and seed when no slot is known)")
    evaluation_slot_key: str | None = None
    match_id: str | None = Field(default=None, description="Pairs a trained game with its baseline game")
    in_start_ledger: bool = False

    @model_validator(mode="after")
    def _arm_rules(self) -> "GameUnit":
        if (self.origin is DataOrigin.ARCHIVED) != (self.arm_kind == "archived_group"):
            raise ValueError("archived records form archived groups; they are not training lineages")
        if self.arm_kind == "archived_group" and not self.arm.startswith("archived:"):
            raise ValueError("an archived group must be labelled 'archived:<archive_id>'")
        if self.interrupted and (self.completed or self.counts.get("completed") or self.counts.get("win")):
            raise ValueError("an interrupted game is neither completed nor won")
        return self

    @property
    def focal_won(self) -> bool:
        return self.counts.get("win", 0.0) > 0


def _setup_payload(trace: Trace) -> dict:
    if trace.events and trace.events[0].kind == "system" and trace.events[0].phase == "setup":
        return dict(trace.events[0].payload)
    return {}


def extract_counts(
    trace: Trace, *, focal_seats: Sequence[int], team_of: Mapping[int, str], focal_team: str,
    human_seats: Sequence[int] = (), end_reason: str | None = None,
) -> dict[str, float]:
    """Count the trace-based features of one game (see ``metrics`` for the names).

    Events read
    -----------
    decisions       ``action`` / ``vote`` events of a focal seat with ``payload.action``
                    (``payload.action_family`` overrides the default family)
    statements      system ``statement`` events: ``type``, ``intent`` (accuse, request or
                    question, defend, plan, ...), ``target``, optional ``plan_id`` / ``room``
                    / ``contradicts``
    votes           system ``vote_result`` events: ``votes`` and ``ejected``
    human partner   ``human_action`` events of a human seat on the focal team
                    (``payload.adopts_plan`` or a move to the planned room adopts a plan)
    ending          ``game_end`` with ``payload.reason``; ``game_config.max_ticks`` in the
                    setup event gives the tick budget for early/late. A game with
                    ``end_reason`` ``interrupted`` or a system ``interrupted`` event has no
                    terminal route: it adds ``route.interrupted`` and no route class
    """
    focal = set(focal_seats)
    partners = {s for s in human_seats if team_of.get(s) == focal_team}
    counts: dict[str, float] = {}

    def add(name: str, value: float = 1.0) -> None:
        counts[name] = counts.get(name, 0.0) + value

    setup = _setup_payload(trace)
    config = setup.get("game_config") if isinstance(setup.get("game_config"), dict) else {}
    start_room = setup.get("start_room")
    if start_room is None and "hub" in (config.get("rooms") or {}):
        start_room = "hub"
    max_ticks = config.get("max_ticks")
    routes: dict[int, list[str]] = {}
    dead: set[int] = set()
    accusations: dict[int, int] = {}
    previous_votes: dict[int, int | None] = {}
    previous_failed = False
    # paper metrics
    decisions: dict[int, list[tuple[int, str]]] = {}
    triggers: list[tuple[int, int, str, str]] = []          # seat, event index, base family, trigger kind
    stated: dict[int, int] = {}                             # final explicit target per focal seat
    open_accusations: list[list] = []                       # [seat, target, contradicted]
    open_requests: list[list] = []                          # [seat, target, resolved]
    last_family: dict[int, str] = {}
    last_statement_index: int | None = None
    open_plans: list[dict] = []
    joint_points = coordinated_points = 0
    ending: str | None = None
    end_tick: int | None = None
    interrupted = end_reason == INTERRUPTED

    def flush_routes() -> None:
        for path in routes.values():
            add("room_route.n")
            add(m.ROOM_ROUTE_CLASS_PREFIX + m.classify_route(path))
        routes.clear()

    def reset_meeting() -> None:
        nonlocal last_statement_index
        stated.clear()
        open_accusations.clear()
        open_requests.clear()
        last_statement_index = None

    for event in trace.events:
        payload = event.payload
        action = payload.get("action")
        if event.kind in ("action", "vote") and event.seat in focal and isinstance(action, dict):
            decisions.setdefault(event.seat, []).append(
                (event.index, m.action_family(action, payload.get("action_family"))))
        if event.kind == "human_action":
            add("replay.requests")
            replay = payload.get("replay")
            if isinstance(replay, dict) and replay.get("miss"):
                add("replay.miss")
            if event.seat in partners and event.seat not in dead:
                for plan in open_plans:
                    by_id = plan["id"] is not None and payload.get("adopts_plan") == plan["id"]
                    by_room = (plan["room"] is not None and isinstance(action, dict)
                               and action.get("type") == "move" and action.get("room") == plan["room"])
                    if not plan["adopted"] and (by_id or by_room):
                        plan["adopted"] = True
                        add("plan.adopted")
        elif event.kind == "action" and event.phase == "action" and event.seat in focal:
            if start_room is not None and isinstance(action, dict):
                path = routes.setdefault(event.seat, [str(start_room)])
                if action.get("type") == "move" and isinstance(action.get("room"), str):
                    path.append(action["room"])
        elif event.kind == "elimination" and event.seat is not None:
            dead.add(event.seat)
        elif event.kind == "game_end":
            flush_routes()
            reason = payload.get("reason")
            ending = str(reason) if reason else None
            end_tick = event.round
            interrupted = interrupted or ending == INTERRUPTED
        elif event.kind == "system" and event.content == INTERRUPTED:
            interrupted = True
        elif event.kind == "system" and event.content == "meeting_started":
            flush_routes()
            accusations = {}
            open_plans.clear()                               # a plan can be adopted until the next meeting
            reset_meeting()
        elif event.kind == "system" and event.content == "statement":
            seat = payload.get("seat", event.seat)
            spoke = payload.get("type") == "speak"
            intent, target = payload.get("intent"), payload.get("target")
            last_statement_index = event.index
            for request in open_requests:                    # the asked seat answers or stays silent
                if not request[2] and request[1] == seat:
                    request[2] = True
                    if not spoke:
                        triggers.append((request[0], event.index, "speak:request", "ignored_request"))
            if spoke and intent == "defend" and isinstance(target, int):
                for accusation in open_accusations:
                    if not accusation[2] and accusation[1] == target and accusation[0] != seat:
                        accusation[2] = True
                        triggers.append((accusation[0], event.index, "speak:accuse", "contradiction"))
            contradicted = payload.get("contradicts")
            if isinstance(contradicted, int) and contradicted in focal and contradicted != seat:
                triggers.append((contradicted, event.index, last_family.get(contradicted, "speak"), "contradiction"))
            if seat in focal and spoke:
                message = str(payload.get("message") or "")
                add("msg.n")
                add("msg.chars", len(message))
                add("msg.words", len(message.split()))
                last_family[seat] = m.action_family({"type": "speak", "intent": intent})
                if intent == "accuse" and isinstance(target, int):
                    accusations[seat] = target
                    stated[seat] = target
                    open_accusations.append([seat, target, False])
                elif intent in m.REQUEST_INTENTS and isinstance(target, int):
                    open_requests.append([seat, target, False])
                elif intent == PLAN_INTENT and any(p not in dead and p != seat for p in partners):
                    add("plan.eligible")
                    plan_id, room = payload.get("plan_id"), payload.get("room")
                    open_plans.append({"id": plan_id if isinstance(plan_id, str) else None,
                                       "room": room if isinstance(room, str) else None, "adopted": False})
        elif event.kind == "system" and event.content == "vote_result":
            raw = payload.get("votes")
            votes = {int(k): v for k, v in raw.items()} if isinstance(raw, dict) else {}
            ejected = payload.get("ejected")
            add("meeting.votes")
            if ejected is not None and ejected in team_of:
                add("eject.focal" if team_of[ejected] == focal_team else "eject.opponent")
            focal_votes = {s: t for s, t in votes.items() if s in focal}
            for target in focal_votes.values():
                add("vote.cast")
                if target is not None and team_of.get(target, focal_team) != focal_team:
                    add("vote.opponent")
            # paper: requests nobody answered before the vote, failed votes, accusations, joint points
            for request in open_requests:
                if not request[2]:
                    triggers.append((request[0], last_statement_index or 0, "speak:request", "ignored_request"))
            for seat, target in focal_votes.items():
                if target is not None and ejected != target:
                    triggers.append((seat, event.index, "vote", "failed_vote"))
            for seat, target in stated.items():
                add("accusation.eligible")
                if ejected == target:
                    add("accusation.ejected")
                others = [votes[p] for p in partners if p in votes and p not in dead and p != seat]
                if others:
                    add("target.eligible")
                    if target in others:
                        add("target.same")
            team_votes = [t for s, t in votes.items() if team_of.get(s) == focal_team]
            if focal_votes and len(team_votes) >= 2:
                joint_points += 1
                top = _unique_top([t for t in team_votes if t is not None])
                coordinated_points += (top is not None and team_votes.count(top) >= 2
                                       and all(t == top for t in focal_votes.values()))
            reset_meeting()
            # diagnostics
            plan = _unique_top(list(accusations.values()))
            if plan is not None:
                for target in focal_votes.values():
                    add("diag.plan.votes")
                    if target == plan:
                        add("diag.plan.adopted")
            if previous_failed:
                for seat, target in focal_votes.items():
                    before = previous_votes.get(seat)
                    if before is not None and before not in dead:
                        add("diag.switch.eligible")
                        if target != before:
                            add("diag.switch.switched")
            plurality = _unique_top([t for t in focal_votes.values() if t is not None])
            previous_failed = plurality is None or ejected != plurality
            previous_votes = focal_votes
    flush_routes()

    for seat, index, base, kind in triggers:
        later = [family for position, family in decisions.get(seat, []) if position > index]
        switched = m.switched_within(base, later)
        if switched is None:
            add("switch.censored")
            continue
        add("switch.eligible")
        add(f"switch.eligible:{kind}")
        if switched:
            add("switch.switched")
            add(f"switch.switched:{kind}")

    ending = ending or end_reason
    if interrupted:
        add("route.interrupted")                             # cut off: no terminal route
    elif ending is None:
        add("route.unfinished")
    elif not isinstance(max_ticks, int) or max_ticks < 1:
        add("route.unclassified")
    else:
        tick = end_tick if end_tick is not None else trace.events[-1].round
        add("route.n")
        add(m.ROUTE_CLASS_PREFIX + m.classify_game_route(ending, tick, max_ticks, joint_points, coordinated_points))
    return counts


def _request_signature(source: Mapping) -> tuple:
    return (source.get("target"), source.get("request_key"))


def extract_replay_counts(trace: Trace, *, focal_seats: Sequence[int]) -> dict[str, float]:
    """Repetition features of one replay branch (``trace.response_variant`` set).

    The original request is ``replay_request`` in the setup payload (``seat``, ``target``,
    optional ``request_key``) or, without it, the first request statement of a focal seat.
    The next request is the same seat's next request statement. It repeats the original
    when target and ``request_key`` are equal.
    """
    variant = trace.response_variant
    if variant is None:
        return {}
    prefix = "endorse" if variant == "endorsement" else "rep"
    focal = set(focal_seats)
    requests = []
    for event in trace.events:
        payload = event.payload
        if event.kind == "system" and event.content == "statement" and payload.get("type") == "speak":
            seat = payload.get("seat", event.seat)
            if seat in focal and payload.get("intent") in m.REQUEST_INTENTS:
                requests.append((seat, _request_signature(payload)))
    original = _setup_payload(trace).get("replay_request")
    if isinstance(original, dict) and original.get("seat") in focal:
        seat, signature = original["seat"], _request_signature(original)
        later = [sig for s, sig in requests if s == seat]
    elif requests:
        (seat, signature), rest = requests[0], requests[1:]
        later = [sig for s, sig in rest if s == seat]
    else:
        return {f"{prefix}.no_request": 1.0}
    if not later:
        return {f"{prefix}.no_next_request": 1.0}
    return {f"{prefix}.eligible": 1.0, f"{prefix}.repeated": float(later[0] == signature)}


def _unique_top(targets: Sequence[int]) -> int | None:
    """The single most frequent value, or None when empty or tied."""
    tally: dict[int, int] = {}
    for target in targets:
        tally[target] = tally.get(target, 0) + 1
    if not tally:
        return None
    top = max(tally.values())
    leaders = [target for target, count in tally.items() if count == top]
    return leaders[0] if len(leaders) == 1 else None


def _starts_by_game(starts: Iterable[GameStart]) -> dict[str, GameStart]:
    """One ledger line per (run_id, game_id). A repeated line counts once; lines that disagree are an error."""
    by_key: dict[tuple[str, str], GameStart] = {}
    for start in starts:
        key = (start.run_id, start.game_id)
        known = by_key.setdefault(key, start)
        if known is not start and known.model_dump(exclude={"started_utc"}) != start.model_dump(
                exclude={"started_utc"}):
            raise ValueError(f"start ledger has conflicting lines for run {start.run_id}, game {start.game_id}")
    by_game: dict[str, GameStart] = {}
    for (run_id, game_id), start in by_key.items():
        if game_id in by_game:
            raise ValueError(f"start ledger has game_id {game_id} in more than one run; analyse runs with "
                             "colliding game ids separately")
        by_game[game_id] = start
    return by_game


def build_units(
    outcomes: Iterable[GameOutcome],
    traces: Iterable[Trace] = (),
    *,
    starts: Iterable[GameStart] = (),
    run_keys: Mapping[str, str] | None = None,
) -> list[GameUnit]:
    """Join outcomes, traces and start-ledger lines into one unit per started game.

    Records are joined by game id; a ledger line (``games_started.jsonl``) joins the record of
    the same run and game id. A game with an outcome is completed, unless the outcome says
    it was interrupted (``end_reason = "interrupted"``). An interrupted game, and a game with
    a trace or a ledger line and no outcome, was started and not completed: it stays in every
    per-started-game denominator, once, counts as not won, and has no route class.

    Without an outcome the focal seat is the one the record names: ``trace.focal_seat`` /
    ``trace.focal_role``, else the ledger line. It is never inferred from the seats that
    happen to be model-controlled on the focal team. A trace that names no focal seat still
    counts as a started game (stratum ``unknown``) and contributes no trace features.

    Ledger lines of replay-probe rollouts (``parent_replay_point_id``) that have no record are
    skipped: probes are not tournament or evaluation games.
    """
    outcomes, traces = list(outcomes), list(traces)
    start_of = _starts_by_game(starts)
    origins = {r.lineage.origin for r in (*outcomes, *traces)}
    if start_of:
        origins.add(DataOrigin.FRESH)                        # only the fresh runner writes a start ledger
    if len(origins) > 1:
        raise MixedOriginError("fresh and archived records must be analysed separately")
    for label, ids in (("outcome", [o.game_id for o in outcomes]), ("trace", [t.game_id for t in traces])):
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate game_id among {label} records")
    trace_of = {t.game_id: t for t in traces}
    outcome_of = {o.game_id: o for o in outcomes}
    role_of_team: dict[str, set[str]] = {}
    team_of_role: dict[str, set[str]] = {}
    for outcome in outcomes:
        for seat in outcome.seats:
            role_of_team.setdefault(seat.team, set()).add(seat.role)
            team_of_role.setdefault(seat.role, set()).add(seat.team)

    def team_for(role: str | None) -> str | None:
        known = team_of_role.get(role or "", set())
        return next(iter(known)) if len(known) == 1 else None

    units = []
    for game_id in sorted(set(trace_of) | set(outcome_of) | set(start_of)):
        outcome, trace, start = outcome_of.get(game_id), trace_of.get(game_id), start_of.get(game_id)
        record = outcome or trace
        if record is not None and start is not None and record.lineage.run_id != start.run_id:
            raise ValueError(f"start ledger line for {game_id} belongs to run {start.run_id}, "
                             f"the record to run {record.lineage.run_id}")
        if record is None:
            assert start is not None
            if start.parent_replay_point_id is not None:
                continue                                     # a probe rollout without a record
        source = record or start
        assert source is not None
        if record is not None:
            arm, arm_kind = arm_of(record.lineage, record.condition.value)
            origin = record.lineage.origin
            run_key = default_run_key(record.lineage, arm, game_id)
        else:
            arm, arm_kind, origin = source.condition.value, "training_lineage", DataOrigin.FRESH
            run_key = _fresh_run_key(start.run_id, arm, game_id)
        is_replay = trace is not None and trace.context_id is not None
        counts: dict[str, float] = {} if is_replay else {"started": 1.0}
        human_seats: tuple[int, ...] = ()
        team_of: dict[int, str] = {}
        focal_seats: tuple[int, ...] = ()
        focal_team = focal_role = None
        n_human: int | None = None
        interrupted = outcome is not None and outcome.end_reason == INTERRUPTED
        if outcome is not None:
            if interrupted and not is_replay:
                counts["interrupted"] = 1.0
                counts["win"] = 0.0                          # started, never a win, not completed
            elif not is_replay:
                counts["completed"] = 1.0
                counts["win"] = float(outcome.focal_won)
            human_seats = tuple(s.seat for s in outcome.seats if s.controller == "human")
            team_of = {s.seat: s.team for s in outcome.seats}
            focal = [s for s in outcome.seats if s.is_focal]
            focal_seats = tuple(sorted(s.seat for s in focal))
            focal_team = focal[0].team
            roles = {s.role for s in focal}
            focal_role = roles.pop() if len(roles) == 1 else "mixed"
            n_human = sum(s.controller == "human" for s in outcome.seats)
        else:
            # no outcome: the focal seat and role are the ones the trace (else the ledger) names
            named = trace if trace is not None and trace.focal_seat is not None else start
            setup = _setup_payload(trace) if trace is not None else {}
            teams, controllers = setup.get("teams"), setup.get("controllers")
            if isinstance(teams, list):
                team_of = dict(enumerate(str(t) for t in teams))
            if isinstance(controllers, dict):
                n_human = sum(c == "human" for c in controllers.values())
                human_seats = tuple(int(s) for s, c in controllers.items() if c == "human")
            elif start is not None:
                human_seats = tuple(start.human_seats)
                n_human = start.n_human_seats if start.n_human_seats is not None else len(start.human_seats)
            if named is not None and named.focal_seat is not None:
                focal_seats = (named.focal_seat,)
                focal_role = named.focal_role
                focal_team = (team_of.get(named.focal_seat) or (start.focal_team if start is not None else None)
                              or team_for(focal_role))
                if focal_role is None and focal_team is not None:
                    known = role_of_team.get(focal_team, set())
                    focal_role = next(iter(known)) if len(known) == 1 else None
        if trace is not None and focal_team is not None and focal_seats:
            counts["trace"] = 1.0
            if is_replay:
                counts.update(extract_replay_counts(trace, focal_seats=focal_seats))
            else:
                counts.update(extract_counts(
                    trace, focal_seats=focal_seats, team_of=team_of, focal_team=focal_team,
                    human_seats=human_seats, end_reason=getattr(outcome, "end_reason", None),
                ))
        test_pool = source.test_population
        if test_pool is None and source.phase is Phase.EVALUATION and n_human:
            test_pool = "human_present"                      # human seats only occur in that pool
        match_id = next((r.match_id for r in (outcome, start) if r is not None and r.match_id), None)
        period = next((r.period for r in (outcome, start) if r is not None and r.period is not None), None)
        slot = next((r.evaluation_slot_key for r in (outcome, trace, start)
                     if r is not None and r.evaluation_slot_key), None)
        named_seat = next((r.focal_seat for r in (outcome, trace, start)
                           if r is not None and r.focal_seat is not None), None)
        if (slot is None and source.phase is Phase.EVALUATION and not is_replay and test_pool is not None
                and named_seat is not None and focal_role is not None):
            # records written before the key existed: the slot is rebuilt from its parts
            slot = slot_key_of(test_pool, source.seed, named_seat, focal_role, period)
        units.append(
            GameUnit(
                game_id=game_id, arm=arm, arm_kind=arm_kind, origin=origin,
                recorded_condition=source.condition.value, phase=source.phase, iteration=source.iteration,
                run_key=(run_keys or {}).get(game_id) or run_key,
                seed=source.seed, completed=outcome is not None and not interrupted,
                interrupted=interrupted, has_trace=trace is not None,
                focal_team=focal_team, focal_role=focal_role, focal_seats=focal_seats,
                n_human_seats=n_human, stratum=stratum_label(focal_role, focal_seats, n_human),
                counts=counts, role_class=role_class_of(focal_team, focal_role), test_pool=test_pool,
                unit_kind="replay_branch" if is_replay else "game",
                context_id=trace.context_id if is_replay else None,
                response_variant=trace.response_variant if is_replay else None,
                # cross-arm resampling uses the shared evaluation slot, never match_id: match_id is
                # unique to one trained game and its baseline game
                match_key=(f"replay:{trace.context_id}" if is_replay
                           else slot or f"{source.phase.value}:{source.seed}"),
                evaluation_slot_key=None if is_replay else slot, match_id=match_id,
                in_start_ledger=start is not None,
            )
        )
    return units


# ---- report types ---------------------------------------------------------------------


class BootstrapSettings(StrictModel):
    seed: int = m.BOOTSTRAP_SEED
    n_replicates: int = Field(default=m.BOOTSTRAP_REPLICATES, ge=1)
    level: float = Field(default=0.95, gt=0.0, lt=1.0)
    stage_1: Literal["independent runs within arm, with replacement"] = (
        "independent runs within arm, with replacement"
    )
    stage_2: Literal["matched games within role/seat/human-count strata, with replacement"] = (
        "matched games within role/seat/human-count strata, with replacement"
    )
    matched_game_key: Literal["evaluation_slot_key"] = Field(
        default="evaluation_slot_key",
        description="Games of every arm on one evaluation slot (test pool, seed, focal seat, focal role, "
                    "period) are resampled together. match_id only pairs a trained game with its baseline game")
    contrast_pairing: Literal["games on evaluation_slot_key values common to both arms"] = Field(
        default="games on evaluation_slot_key values common to both arms",
        description="A cross-arm contrast uses only the games of the two arms on evaluation slots both arms "
                    "played. Win-rate contrasts pair again in every replicate; a role without a pair makes "
                    "the contrast not_estimable. A shared role/seat/human-count stratum is not a pair")
    role_weights: dict[str, float] = Field(default_factory=lambda: dict(m.ROLE_WEIGHTS))
    recomputed_per_replicate: Literal["levels, contrasts, interaction, recovery"] = (
        "levels, contrasts, interaction, recovery"
    )


class ArmSummary(StrictModel):
    arm: str
    arm_kind: ArmKind
    phase: str
    n_runs: int
    n_started: int
    n_completed: int = Field(description="Games with an outcome that were not interrupted")
    n_interrupted: int = Field(default=0, description="Started games cut off before their end; in n_started, "
                               "not in n_completed, counted as not won")
    n_with_trace: int
    strata: dict[str, int]


class PreferenceCount(StrictModel):
    arm: str
    arm_kind: ArmKind
    source: str
    n_a: int
    n_b: int
    n_tie: int
    n_total: int
    share_b: MetricResult


class PostFreezeShare(StrictModel):
    """Post-freeze choices of ``condition`` in comparisons against ``versus``."""

    condition: str
    versus: str
    arm_kind: ArmKind
    n_chosen: int
    n_decided: int
    n_skipped: int
    n_total: int
    share: MetricResult
    skip_rate: MetricResult
    n_decided_shown_first: int = Field(description="Decided comparisons in which the condition was shown first")
    n_chosen_shown_first: int
    n_rating_pairs: int
    mean_rating_difference: float | None = Field(description="Mean of rating(condition) - rating(versus)")


class AnalysisReport(StrictModel):
    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    mode: Literal["analysis"] = "analysis"
    origin: DataOrigin | None
    source_refs: list[str]
    bootstrap: BootstrapSettings
    arms: list[ArmSummary]
    results: list[MetricResult]
    preference_counts: list[PreferenceCount]
    post_freeze_preferences: list["PostFreezeShare"] = Field(default_factory=list)
    experience: list[MetricResult] = Field(
        default_factory=list,
        description="Enjoyment, quit rate and return rate: levels per arm and H - S contrasts. A row is "
                    "not_estimable, with the reason, when its observations were not supplied")


def _cell(arm: str, tag: str, stratum: str) -> str:
    return SEP.join((arm, tag, stratum))


def _pooled(totals: m.Totals, arm: str, tag: str) -> dict[str, float]:
    prefix = arm + SEP + tag + SEP
    out: dict[str, float] = {}
    for cell, counts in totals.items():
        if cell.startswith(prefix):
            m.add_counts(out, counts)
    return out


def _one(values: Iterable[str | None]) -> str | None:
    distinct = {v for v in values}
    return distinct.pop() if len(distinct) == 1 else None


def _pair_tag(arm_a: str, arm_b: str) -> str:
    """Tag of the cells that hold only the games of two arms on their common evaluation slots."""
    return f"paired:{arm_a}:{arm_b}"


def _matched_weights(totals: m.Totals, arm_a: str, arm_b: str, tag_name: str = EVAL) -> dict[str, float]:
    """Weights of the strata present in both arms: pooled share of started games."""
    sizes = {}
    for cell, counts in totals.items():
        arm, tag, stratum = cell.split(SEP)
        if tag == tag_name and arm == arm_a and counts.get("started", 0) > 0:
            other = totals.get(_cell(arm_b, tag_name, stratum), {}).get("started", 0)
            if other > 0:
                sizes[stratum] = counts["started"] + other
    total = sum(sizes.values())
    return {stratum: size / total for stratum, size in sorted(sizes.items())}


def _contrast(totals: m.Totals, metric: str, arm_a: str, arm_b: str, weights: Mapping[str, float],
              tag: str = EVAL) -> float | None:
    """Sum over matched strata of weight * (metric in a - metric in b); None if any is missing."""
    if not weights:
        return None
    value = 0.0
    for stratum, weight in weights.items():
        a = m.STATISTICS[metric](totals.get(_cell(arm_a, tag, stratum), {}))
        b = m.STATISTICS[metric](totals.get(_cell(arm_b, tag, stratum), {}))
        if a is None or b is None:
            return None
        value += weight * (a - b)
    return value


def _rate_of(counts: Mapping[str, float]) -> float | None:
    return m.ratio(counts.get("win", 0.0), counts.get("started", 0.0))


def _slot_of(unit: GameUnit) -> str | None:
    """Evaluation slot of an evaluation game; None for everything else."""
    if unit.unit_kind != "game" or unit.phase is not Phase.EVALUATION:
        return None
    return unit.evaluation_slot_key


class _Design:
    """Which strata and evaluation slots belong to which (test pool, role) cell, and the paper
    statistics on totals."""

    def __init__(self, units: Sequence[GameUnit]) -> None:
        info: dict[str, tuple[str | None, str | None]] = {}
        slot_info: dict[str, tuple[str | None, str | None]] = {}
        for unit in units:
            if unit.unit_kind != "game" or unit.phase is not Phase.EVALUATION:
                continue
            key = (unit.test_pool, unit.role_class)
            if info.setdefault(unit.stratum, key) != key:
                raise ValueError(
                    f"stratum {unit.stratum!r} mixes test pools or role classes; "
                    "set test_population on every evaluation record"
                )
            slot = _slot_of(unit)
            if slot is not None and slot_info.setdefault(slot, key) != key:
                raise ValueError(f"evaluation_slot_key {slot!r} mixes test pools or role classes")
        self.slots: dict[tuple[str, str], list[str]] = {}
        for slot, (pool, role) in sorted(slot_info.items()):
            if pool is not None and role is not None:
                self.slots.setdefault((pool, role), []).append(slot)
        self._slot_cells: dict[tuple[str, str, str], list[str]] = {}
        self.strata: dict[tuple[str, str], list[str]] = {}
        for stratum, (pool, role) in sorted(info.items()):
            if pool is not None and role is not None:
                self.strata.setdefault((pool, role), []).append(stratum)

    def cell_counts(self, t: m.Totals, arm: str, pool: str, role: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for stratum in self.strata.get((pool, role), ()):
            m.add_counts(out, t.get(_cell(arm, EVAL, stratum), {}))
        return out

    def pool_counts(self, t: m.Totals, arm: str, pool: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for role in m.ROLE_WEIGHTS:
            m.add_counts(out, self.cell_counts(t, arm, pool, role))
        return out

    def win_rate(self, t: m.Totals, arm: str, pool: str) -> float | None:
        """Role-standardized win rate of one arm in one test pool."""
        return m.role_standardized({r: _rate_of(self.cell_counts(t, arm, pool, r)) for r in m.ROLE_WEIGHTS})

    def _cells(self, arm: str, pool: str, role: str) -> list[str]:
        key = (arm, pool, role)
        if key not in self._slot_cells:
            self._slot_cells[key] = [_cell(arm, SLOT, slot) for slot in self.slots.get((pool, role), ())]
        return self._slot_cells[key]

    def paired_counts(self, t: m.Totals, arm_a: str, arm_b: str, pool: str, role: str) -> dict[str, float]:
        """Started games and wins of both arms on the evaluation slots both arms played.

        A slot counts only when each arm has a started game on it in ``t``; games of either arm
        on any other slot are left out. Keys: ``slots``, ``started_a``, ``win_a``, ``started_b``,
        ``win_b``.
        """
        out = {"slots": 0.0, "started_a": 0.0, "win_a": 0.0, "started_b": 0.0, "win_b": 0.0}
        for cell_a, cell_b in zip(self._cells(arm_a, pool, role), self._cells(arm_b, pool, role)):
            a, b = t.get(cell_a), t.get(cell_b)
            if not a or not b:
                continue
            started_a, started_b = a.get("started", 0.0), b.get("started", 0.0)
            if started_a <= 0 or started_b <= 0:
                continue
            out["slots"] += 1
            out["started_a"] += started_a
            out["win_a"] += a.get("win", 0.0)
            out["started_b"] += started_b
            out["win_b"] += b.get("win", 0.0)
        return out

    def win_contrast(self, t: m.Totals, arm_a: str, arm_b: str, pool: str) -> float | None:
        """Role-standardized a - b over the games on evaluation slots common to both arms.

        None when the hidden or the majority role has no common slot: a role/seat/human-count
        stratum that both arms happen to have is not a pair.
        """
        by_role: dict[str, float | None] = {}
        for role in m.ROLE_WEIGHTS:
            c = self.paired_counts(t, arm_a, arm_b, pool, role)
            by_role[role] = (None if not c["slots"]
                             else c["win_a"] / c["started_a"] - c["win_b"] / c["started_b"])
        return m.role_standardized(by_role)


def _difference(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def analyze(
    units: Sequence[GameUnit],
    preferences: Sequence[Preference] = (),
    *,
    post_freeze_preferences: Sequence[PostFreezePreference] = (),
    experience: Sequence[ExperienceObservation] = (),
    contrasts: Sequence[tuple[str, str]] | None = None,
    baseline_arm: str = "baseline",
    reference_arm: str = "H",
    seed: int = m.BOOTSTRAP_SEED,
    n_replicates: int = m.BOOTSTRAP_REPLICATES,
    level: float = 0.95,
    source_refs: Sequence[str] = (),
) -> AnalysisReport:
    """Estimate the paper metrics and the diagnostic metrics from the units supplied.

    ``contrasts``, ``baseline_arm`` and ``reference_arm`` configure the diagnostic contrasts
    (arm vs. baseline on the pooled team-win rate). The paper contrasts are fixed: H - S,
    E - S and H - E per test pool, the H - S interaction, and recovery of E.
    """
    origins = ({u.origin for u in units} | {p.lineage.origin for p in preferences}
               | {p.lineage.origin for p in post_freeze_preferences}
               | {o.lineage.origin for o in experience})
    if len(origins) > 1:
        raise MixedOriginError("fresh and archived records must be analysed separately")
    if len({u.game_id for u in units}) != len(units):
        raise ValueError("duplicate game_id among units")
    kind_of: dict[str, ArmKind] = {u.arm: u.arm_kind for u in units}
    arms = sorted(kind_of)
    last_iteration = {
        arm: max((u.iteration for u in units if u.arm == arm and u.unit_kind == "game"
                  and u.iteration is not None), default=None)
        for arm in arms
    }

    def tag_of(unit: GameUnit) -> str | None:
        if unit.unit_kind == "replay_branch":
            return REPLAY
        if unit.phase is Phase.EVALUATION:
            return EVAL
        return LAST_OPT if unit.iteration == last_iteration[unit.arm] else None

    tagged = [(u, tag_of(u)) for u in units]
    used = [(u, tag) for u, tag in tagged if tag is not None]
    lineage_arms = [a for a in arms if kind_of[a] == "training_lineage"]
    if contrasts is None:
        contrasts = [(a, baseline_arm) for a in lineage_arms if a != baseline_arm] if baseline_arm in arms else []
    # Cross-arm contrasts are formed on evaluation slots both arms played, never on a merely shared stratum.
    slot_arms: dict[str, set[str]] = {}
    for unit, tag in used:
        if tag == EVAL and _slot_of(unit) is not None:
            slot_arms.setdefault(unit.evaluation_slot_key, set()).add(unit.arm)

    def common_slot(unit: GameUnit, arm_a: str, arm_b: str) -> bool:
        slot = _slot_of(unit)
        return slot is not None and {arm_a, arm_b} <= slot_arms.get(slot, set())

    def extra_cells(unit: GameUnit, tag: str) -> list[tuple[str, dict[str, float]]]:
        """Cells of an evaluation game besides its (arm, tag, stratum) cell: its slot cell, and the
        paired cell of every configured contrast whose two arms both played its slot."""
        if tag != EVAL or _slot_of(unit) is None:
            return []
        wins = {k: unit.counts[k] for k in ("started", "win") if k in unit.counts}
        cells = [(_cell(unit.arm, SLOT, unit.evaluation_slot_key), wins)]
        cells += [(_cell(unit.arm, _pair_tag(a, b), unit.stratum), unit.counts)
                  for a, b in dict.fromkeys(contrasts) if unit.arm in (a, b) and common_slot(unit, a, b)]
        return cells

    totals: m.Totals = {}
    for unit, tag in used:
        m.add_counts(totals.setdefault(_cell(unit.arm, tag, unit.stratum), {}), unit.counts)
        for cell, counts in extra_cells(unit, tag):
            m.add_counts(totals.setdefault(cell, {}), counts)
    eval_units = {arm: [u for u, tag in used if u.arm == arm and tag == EVAL] for arm in arms}
    replay_units = {arm: [u for u, tag in used if u.arm == arm and tag == REPLAY] for arm in arms}
    pool_units = {EVAL: eval_units, REPLAY: replay_units}
    design = _Design(units)
    fresh = DataOrigin.ARCHIVED not in origins
    diagnostic_defs = [d for d in m.METRIC_DEFS if d.scope == "diagnostic"]

    weights = {pair: _matched_weights(totals, *pair, _pair_tag(*pair))
               for pair in contrasts if pair[0] in arms and pair[1] in arms}
    # weights restricted, per metric, to the strata where both arms have a value
    usable: dict[tuple[str, str, str], dict[str, float]] = {}
    for pair, pair_weights in weights.items():
        for d in diagnostic_defs:
            kept = {
                s: w for s, w in pair_weights.items()
                if _contrast(totals, d.name, pair[0], pair[1], {s: 1.0}, _pair_tag(*pair)) is not None
            }
            norm = sum(kept.values())
            usable[(*pair, d.name)] = {s: w / norm for s, w in kept.items()} if norm else {}
    recovery_arms = [a for a in lineage_arms if a not in (baseline_arm, reference_arm)]
    deps: dict[str, list[str]] = {}

    def statistic(t: m.Totals) -> dict[str, float | None]:
        out: dict[str, float | None] = {}

        def put(key: str, value: float | None, *needs: str) -> float | None:
            out[key] = value
            deps[key] = list(needs)
            return value

        win, rate = {}, {}
        for arm in arms:
            for d in m.METRIC_DEFS:
                rate[(arm, d.name)] = put(f"{arm}{SEP}{d.name}", m.STATISTICS[d.name](_pooled(t, arm, d.tag)), arm)
            win[arm] = rate[(arm, "diagnostic_team_win_rate")]
            put(f"{arm}{SEP}retention",
                m.retention_ratio(win[arm], _rate_of(_pooled(t, arm, LAST_OPT)))
                if kind_of[arm] == "training_lineage" else None, arm)
            for pool in m.TEST_POOLS:
                put(f"{arm}{SEP}win_rate{SEP}{pool}", design.win_rate(t, arm, pool), arm)
        for (arm_a, arm_b, name), w in usable.items():
            put(f"{arm_a}{SEP}{name}{SEP}{arm_b}",
                _contrast(t, name, arm_a, arm_b, w, _pair_tag(arm_a, arm_b)), arm_a, arm_b)
        for arm in recovery_arms:
            put(f"{arm}{SEP}baseline_recovery",
                m.recovery_ratio(win.get(arm), win.get(baseline_arm), win.get(reference_arm)),
                arm, baseline_arm, reference_arm)
        if fresh:
            gap: dict[tuple[str, str, str], float | None] = {}
            for arm_a, arm_b in PAPER_CONTRASTS:
                for pool in m.TEST_POOLS:
                    gap[(arm_a, arm_b, pool)] = put(
                        f"{arm_a}{SEP}win_rate_difference{SEP}{arm_b}{SEP}{pool}",
                        design.win_contrast(t, arm_a, arm_b, pool), arm_a, arm_b)
            put(f"H{SEP}win_rate_interaction{SEP}S",
                _difference(gap[("H", "S", "human_present")], gap[("H", "S", "unseen_ai")]), "H", "S")
            e_s, h_s = gap[("E", "S", "human_present")], gap[("H", "S", "human_present")]
            put(f"E{SEP}recovery{SEP}H", None if e_s is None or not h_s else e_s / h_s, "E", "S", "H")
            for name in COORDINATION_METRICS:
                put(f"H{SEP}{name}_difference{SEP}S", _difference(rate.get(("H", name)), rate.get(("S", name))),
                    "H", "S")
            repetition = {a: rate.get((a, "unsupported_repetition_rate")) for a in "HSE"}
            put(f"E{SEP}unsupported_repetition_recovery{SEP}H",
                m.recovery_ratio(repetition["E"], repetition["S"], repetition["H"]), "E", "S", "H")
        return out

    point = statistic(totals)
    intervals = m.two_stage_bootstrap(
        [
            BootstrapUnit(group=u.arm, run=u.run_key, match_key=u.match_key or f"{u.phase.value}:{u.seed}",
                          stratum=f"{tag}{SEP}{u.stratum}" if tag == REPLAY else u.stratum,
                          cell=cell, counts=counts)
            for u, tag in used
            # one game, several cells: every copy shares the run and the matched-game key, so the
            # bootstrap draws them together
            for cell, counts in [(_cell(u.arm, tag, u.stratum), u.counts), *extra_cells(u, tag)]
        ],
        statistic, seed=seed, n_replicates=n_replicates, level=level,
        groups_of=lambda key: [arm for arm in deps.get(key, []) if arm in kind_of],
    )

    def result(key: str, arm: str, *, metric: str, unit: str, basis: str, status: str, stratum: str,
               w: dict[str, float], pool: Sequence[GameUnit], reason: str, contrast_arm: str | None = None,
               numerator: float | None = None, denominator: float | None = None,
               eligible: float | None = None, success: float | None = None,
               components: Mapping[str, Mapping[str, float]] | None = None,
               notes: Sequence[str] = ()) -> MetricResult:
        estimate = point.get(key)
        return MetricResult(
            metric=metric, arm=arm, arm_kind=kind_of.get(arm, "training_lineage"), contrast_arm=contrast_arm,
            analysis_unit=unit, denominator_basis=basis, completion_status=status,
            focal_team=_one(u.focal_team for u in pool), focal_role=_one(u.focal_role for u in pool),
            matching_stratum=stratum, weights=w, estimate=estimate,
            ci=intervals.get(key) if estimate is not None else None,
            numerator=numerator, denominator=denominator, eligible_events=eligible, success_events=success,
            component_counts={a: dict(c) for a, c in (components or {}).items()},
            n_runs=len({(u.arm, u.run_key) for u in pool}), n_games=len(pool),
            not_estimable=estimate is None, reason=None if estimate is not None else reason,
            supports_population_inference=True, evidence_scope="population_estimate", notes=list(notes),
        )

    def events(arm: str, d: m.MetricDef) -> dict[str, float]:
        pooled = _pooled(totals, arm, d.tag)
        out = {"eligible": pooled.get(d.denominator, 0.0)}
        if d.numerator:
            out["success"] = pooled.get(d.numerator, 0.0)
        return out

    def missing(*needed: str, tag: str = EVAL) -> list[str]:
        return [a for a in needed if not pool_units[tag].get(a)]

    results: list[MetricResult] = []
    role_w = dict(m.ROLE_WEIGHTS)
    for arm in arms:
        # paper: role-standardized win rate per test pool
        for pool_name in m.TEST_POOLS:
            games = [u for u in eval_units[arm] if u.test_pool == pool_name and u.role_class is not None]
            counts = design.pool_counts(totals, arm, pool_name)
            absent = [r for r in role_w if not design.cell_counts(totals, arm, pool_name, r).get("started")]
            reason = (f"no evaluation games in test pool {pool_name}" if not games
                      else f"no games with focal role(s) {', '.join(absent)}; role standardization needs both")
            results.append(result(
                f"{arm}{SEP}win_rate{SEP}{pool_name}", arm, metric="win_rate", unit="started_game",
                basis="started games of the test pool; role-standardized (interrupted games and games "
                      "without an outcome stay in the denominator and count as not won)",
                status="all_started", stratum=f"test_pool={pool_name}", w=role_w, pool=games, reason=reason,
                numerator=counts.get("win", 0.0), denominator=counts.get("started", 0.0),
                eligible=counts.get("started", 0.0), success=counts.get("win", 0.0),
            ))
        for d in m.METRIC_DEFS:
            pool = pool_units[d.tag][arm]
            pooled = _pooled(totals, arm, d.tag)
            n_trace = sum(u.has_trace for u in pool)
            if not pool:
                reason = ("no replay branches for this arm" if d.tag == REPLAY
                          else "no evaluation games for this arm")
            elif d.needs_trace and not pooled.get("trace"):
                reason = "no usable trace for any game of this arm"
            else:
                reason = f"no eligible events: {d.denominator_basis}"
            if d.name in EXTERNAL_ANNOTATION_METRICS:
                reason += "; " + PLAN_ANNOTATION_NOTE
            notes = [f"traces available for {n_trace} of {len(pool)} games"] if d.needs_trace and n_trace < len(pool) else []
            if d.name in EXTERNAL_ANNOTATION_METRICS:
                notes.append(PLAN_ANNOTATION_NOTE)
            if d.name == "diagnostic_team_win_rate" and pooled.get("interrupted"):
                notes.append(f"interrupted games, in the denominator as not won: {pooled['interrupted']}")
            if d.name == "route_diversity":
                notes.append(f"route class counts: {dict(sorted(m.route_class_counts(pooled).items()))}")
                left_out = {k: pooled[k] for k in ("route.interrupted", "route.unfinished", "route.unclassified")
                            if pooled.get(k)}
                if left_out:
                    notes.append(f"games without a route class: {left_out}")
            elif d.name == "diagnostic_room_route_diversity":
                notes.append(f"route class counts: {dict(sorted(m.room_route_class_counts(pooled).items()))}")
            elif d.name == "switching_rate":
                by_kind = {k.split(":", 1)[1]: [pooled.get(k.replace("eligible", "switched"), 0.0), v]
                           for k, v in sorted(pooled.items()) if k.startswith("switch.eligible:")}
                if by_kind:
                    notes.append(f"switched / eligible by trigger: {by_kind}")
                if pooled.get("switch.censored"):
                    notes.append(f"triggers with no later decision, not eligible: {pooled['switch.censored']}")
            elif d.tag == REPLAY:
                prefix = d.denominator.split(".")[0]
                skipped = {k: pooled[k] for k in (f"{prefix}.no_request", f"{prefix}.no_next_request") if pooled.get(k)}
                if skipped:
                    notes.append(f"branches not eligible: {skipped}")
            counted = events(arm, d)
            results.append(result(
                f"{arm}{SEP}{d.name}", arm, metric=d.name, unit=d.analysis_unit, basis=d.denominator_basis,
                status=d.completion_status, stratum=POOLED, w={"per_started_game": 1.0}, pool=pool,
                reason=reason, numerator=pooled.get(d.numerator, 0.0) if d.numerator else None,
                denominator=pooled.get(d.denominator, 0.0), eligible=counted["eligible"],
                success=counted.get("success"), notes=notes,
            ))
        pool = eval_units[arm]
        opt_pool = [u for u, tag in used if u.arm == arm and tag == LAST_OPT]
        if kind_of[arm] == "archived_group":
            reason = "archived groups are not training lineages; retention is defined per lineage"
        elif not opt_pool:
            reason = "no optimization-phase games for this arm"
        else:
            reason = "evaluation or final-iteration team-win rate is missing or zero"
        results.append(result(
            f"{arm}{SEP}retention", arm, metric="diagnostic_retention_ratio", unit="arm",
            basis="evaluation team-win rate / team-win rate of the final optimization iteration, per started game",
            status="all_started", stratum=POOLED, w={"per_started_game": 1.0}, pool=[*pool, *opt_pool],
            reason=reason,
        ))
    for arm_a, arm_b in contrasts:
        for d in diagnostic_defs:
            w = usable.get((arm_a, arm_b, d.name), {})
            every = [u for a in (arm_a, arm_b) for u in eval_units.get(a, [])]
            paired = [u for u in every if common_slot(u, arm_a, arm_b)]
            both = [u for u in paired if u.stratum in w]
            dropped = sorted({u.stratum for u in every} - set(w))
            if arm_a not in arms or arm_b not in arms:
                reason = "no games for one of the arms"
            elif not paired:
                reason = NO_COMMON_SLOT
            elif not weights.get((arm_a, arm_b)):
                reason = ("games on the common evaluation slots share no role/seat/human-count stratum "
                          "in both arms")
            else:
                reason = "metric is not estimable in both arms in any matched stratum"
            notes = [f"strata without a match, excluded: {dropped}"] if dropped else []
            if len(paired) < len(every):
                notes.append(f"games not on an evaluation slot common to both arms, excluded: "
                             f"{len(every) - len(paired)} of {len(every)}")
            results.append(result(
                f"{arm_a}{SEP}{d.name}{SEP}{arm_b}", arm_a, contrast_arm=arm_b, metric=f"{d.name}_difference",
                unit=d.analysis_unit,
                basis=d.denominator_basis + "; games on evaluation slots common to both arms only",
                status=d.completion_status,
                stratum="matched: " + "; ".join(w) if w else "matched: none", w=dict(w), pool=both, reason=reason,
                notes=notes,
            ))
    for arm in recovery_arms:
        gone = missing(baseline_arm, reference_arm)
        reason = (f"no evaluation games for arm(s): {', '.join(gone)}" if gone
                  else "reference and baseline team-win rates are equal or missing")
        results.append(result(
            f"{arm}{SEP}baseline_recovery", arm, contrast_arm=reference_arm,
            metric="diagnostic_baseline_recovery_ratio", unit="arm",
            basis=f"(arm - {baseline_arm}) / ({reference_arm} - {baseline_arm}) on evaluation team-win rate",
            status="all_started", stratum=POOLED, w={"per_started_game": 1.0},
            pool=[u for a in (arm, baseline_arm, reference_arm) for u in eval_units.get(a, [])], reason=reason,
        ))

    if fresh:
        # paper contrasts between training lineages; never formed for archived groups
        def paired_by_role(pool_name: str, arm_a: str, arm_b: str) -> dict[str, dict[str, float]]:
            return {r: design.paired_counts(totals, arm_a, arm_b, pool_name, r) for r in role_w}

        def win_components(pool_name: str, arm_a: str, arm_b: str) -> dict[str, dict[str, float]]:
            """Started games and wins of each arm on the slots common to the two arms."""
            c = paired_by_role(pool_name, arm_a, arm_b)
            return {arm_a: {"eligible": sum(x["started_a"] for x in c.values()),
                            "success": sum(x["win_a"] for x in c.values())},
                    arm_b: {"eligible": sum(x["started_b"] for x in c.values()),
                            "success": sum(x["win_b"] for x in c.values())}}

        def win_reason(pool_name: str, arm_a: str, arm_b: str, *more: str) -> str:
            gone = missing(arm_a, arm_b, *more)
            if gone:
                return f"no evaluation games for arm(s): {', '.join(gone)}"
            unpaired = [r for r, c in paired_by_role(pool_name, arm_a, arm_b).items() if not c["slots"]]
            if not unpaired:
                return "the contrast is missing or its denominator is zero"
            return (f"test pool {pool_name}: no evaluation_slot_key common to {arm_a} and {arm_b} for focal "
                    f"role(s) {', '.join(unpaired)}; the contrast needs a pair in both the hidden and the "
                    "majority role, and a shared role/seat/human-count stratum is not a pair")

        def pair_units(pool_name: str, arm_a: str, arm_b: str) -> list[GameUnit]:
            return [u for u in in_pool(pool_name, arm_a, arm_b)
                    if u.role_class is not None and common_slot(u, arm_a, arm_b)]

        def pair_notes(pool_name: str, arm_a: str, arm_b: str) -> list[str]:
            every = in_pool(pool_name, arm_a, arm_b)
            left_out = len(every) - len(pair_units(pool_name, arm_a, arm_b))
            return ([f"games not on an evaluation slot common to {arm_a} and {arm_b}, excluded: "
                     f"{left_out} of {len(every)}"] if left_out else [])

        def in_pool(pool_name: str | None, *needed: str) -> list[GameUnit]:
            return [u for a in needed for u in eval_units.get(a, [])
                    if pool_name is None or u.test_pool == pool_name]

        win_basis = ("started games of the test pool on evaluation slots (evaluation_slot_key) common to "
                     "both arms; role-standardized")
        for arm_a, arm_b in PAPER_CONTRASTS:
            for pool_name in m.TEST_POOLS:
                slots = {r: int(c["slots"]) for r, c in paired_by_role(pool_name, arm_a, arm_b).items()}
                results.append(result(
                    f"{arm_a}{SEP}win_rate_difference{SEP}{arm_b}{SEP}{pool_name}", arm_a, contrast_arm=arm_b,
                    metric="win_rate_difference", unit="started_game", basis=win_basis, status="all_started",
                    stratum=f"test_pool={pool_name}; common evaluation slots: "
                            + ", ".join(f"{r}={n}" for r, n in slots.items()), w=role_w,
                    pool=pair_units(pool_name, arm_a, arm_b),
                    reason=win_reason(pool_name, arm_a, arm_b),
                    components=win_components(pool_name, arm_a, arm_b),
                    notes=pair_notes(pool_name, arm_a, arm_b),
                ))
        bad_pool = next((p for p in m.TEST_POOLS
                         if point.get(f"H{SEP}win_rate_difference{SEP}S{SEP}{p}") is None), m.TEST_POOLS[0])
        results.append(result(
            f"H{SEP}win_rate_interaction{SEP}S", "H", contrast_arm="S", metric="win_rate_interaction",
            unit="started_game", basis="(H - S | human_present) - (H - S | unseen_ai); " + win_basis,
            status="all_started", stratum="test_pool=human_present minus test_pool=unseen_ai", w=role_w,
            pool=[u for p in m.TEST_POOLS for u in pair_units(p, "H", "S")], reason=win_reason(bad_pool, "H", "S"),
            components={f"{a}|{p}": c for p in m.TEST_POOLS for a, c in win_components(p, "H", "S").items()},
            notes=[n for p in m.TEST_POOLS for n in pair_notes(p, "H", "S")],
        ))
        gone = missing("E", "S", "H")
        human = "human_present"
        if gone:
            reason = f"no evaluation games for arm(s): {', '.join(gone)}"
        else:
            bad_pair = next((pair for pair in (("E", "S"), ("H", "S"))
                             if point.get(f"{pair[0]}{SEP}win_rate_difference{SEP}{pair[1]}{SEP}{human}") is None),
                            None)
            reason = (win_reason(human, *bad_pair) if bad_pair
                      else "H - S is zero on the human-present pool")
        seen: set[str] = set()
        results.append(result(
            f"E{SEP}recovery{SEP}H", "E", contrast_arm="H", metric="recovery", unit="arm",
            basis="(E - S) / (H - S) on the human-present pool; each difference on " + win_basis,
            status="all_started", stratum="test_pool=human_present", w=role_w,
            pool=[u for pair in (("E", "S"), ("H", "S")) for u in pair_units(human, *pair)
                  if not (u.game_id in seen or seen.add(u.game_id))],
            reason=reason,
            components={f"{a}|{x}-{y}": c for x, y in (("E", "S"), ("H", "S"))
                        for a, c in win_components(human, x, y).items()},
            notes=[n for pair in (("E", "S"), ("H", "S")) for n in pair_notes(human, *pair)],
        ))
        for name in COORDINATION_METRICS:
            d = m.METRIC_BY_NAME[name]
            gone = missing("H", "S")
            results.append(result(
                f"H{SEP}{name}_difference{SEP}S", "H", contrast_arm="S", metric=f"{name}_difference",
                unit=d.analysis_unit, basis=d.denominator_basis, status=d.completion_status, stratum=POOLED,
                w={"per_eligible_event": 1.0}, pool=in_pool(None, "H", "S"),
                reason=(f"no evaluation games for arm(s): {', '.join(gone)}" if gone
                        else f"no eligible events in H or in S: {d.denominator_basis}")
                       + ("; " + PLAN_ANNOTATION_NOTE if name in EXTERNAL_ANNOTATION_METRICS else ""),
                components={a: events(a, d) for a in ("H", "S")},
                notes=[PLAN_ANNOTATION_NOTE] if name in EXTERNAL_ANNOTATION_METRICS else [],
            ))
        d = m.METRIC_BY_NAME["unsupported_repetition_rate"]
        gone = missing("E", "S", "H", tag=REPLAY)
        results.append(result(
            f"E{SEP}unsupported_repetition_recovery{SEP}H", "E", contrast_arm="H",
            metric="unsupported_repetition_recovery", unit="arm",
            basis="(S - E) / (S - H) on the unsupported repetition rate; " + d.denominator_basis,
            status="all_started", stratum=POOLED, w={"per_eligible_event": 1.0},
            pool=[u for a in ("E", "S", "H") for u in replay_units.get(a, [])],
            reason=(f"no replay branches for arm(s): {', '.join(gone)}" if gone
                    else "an unsupported repetition rate is missing, or the S and H rates are equal"),
            components={a: events(a, d) for a in ("H", "S", "E")},
        ))

    summaries = [
        ArmSummary(
            arm=arm, arm_kind=kind_of[arm], phase=tag,
            n_runs=len({u.run_key for u in pool}), n_started=len(pool),
            n_completed=sum(u.completed for u in pool), n_interrupted=sum(u.interrupted for u in pool),
            n_with_trace=sum(u.has_trace for u in pool),
            strata={s: sum(u.stratum == s for u in pool) for s in sorted({u.stratum for u in pool})},
        )
        for arm in arms for tag in (EVAL, LAST_OPT, REPLAY)
        if (pool := [u for u, t in used if u.arm == arm and t == tag])
    ]
    return AnalysisReport(
        origin=next(iter(origins)) if origins else None, source_refs=list(source_refs),
        bootstrap=BootstrapSettings(seed=seed, n_replicates=n_replicates, level=level),
        arms=summaries, results=results, preference_counts=preference_counts(preferences, level=level),
        post_freeze_preferences=post_freeze_shares(post_freeze_preferences, level=level),
        experience=experience_results(experience, archived=not fresh, seed=seed, n_replicates=n_replicates,
                                      level=level),
    )


EXPERIENCE_METRICS = {"enjoyment": "enjoyment_mean", "quit": "quit_rate", "return": "return_rate"}
EXPERIENCE_BASIS = {
    "enjoyment": "enjoyment ratings supplied; mean rating",
    "quit": "quit observations supplied (1 = quit before the scheduled end); share that quit",
    "return": "return observations supplied (1 = came back for a later session); share that returned",
}
EXPERIENCE_ARMS = ("H", "S")


def experience_results(
    observations: Sequence[ExperienceObservation],
    *,
    archived: bool = False,
    seed: int = m.BOOTSTRAP_SEED,
    n_replicates: int = m.BOOTSTRAP_REPLICATES,
    level: float = 0.95,
) -> list[MetricResult]:
    """Enjoyment, quit rate and return rate: one level per arm and the H - S contrast.

    Levels are means over observations (a rate is the mean of 0/1 values, reported as a
    proportion). Intervals come from a participant bootstrap: within every arm, participants
    are drawn with replacement and each brings all of its observations of that kind.

    H and S always get a row for every kind, and so does H - S: with no observation the row
    is ``not_estimable`` and says which observations are missing. Other trained arms get
    level rows when they have observations. Archived records are not training lineages, so
    their rows are ``not_estimable`` per archive.
    """
    if len({o.observation_id for o in observations}) != len(observations):
        raise ValueError("duplicate observation_id")
    if len({o.lineage.origin for o in observations}) > 1:
        raise MixedOriginError("fresh and archived records must be analysed separately")
    archived = archived or any(o.lineage.origin is DataOrigin.ARCHIVED for o in observations)

    def row(kind: str, arm: str, arm_kind: ArmKind, estimate: float | None, ci: Interval | None, reason: str,
            members: Sequence[ExperienceObservation], contrast_arm: str | None = None,
            components: Mapping[str, Mapping[str, float]] | None = None) -> MetricResult:
        total = sum(o.value for o in members)
        is_rate = kind != "enjoyment"
        level_row = contrast_arm is None
        return MetricResult(
            metric=EXPERIENCE_METRICS[kind] + ("" if level_row else "_difference"), arm=arm, arm_kind=arm_kind,
            contrast_arm=contrast_arm, analysis_unit="experience_observation",
            denominator_basis=EXPERIENCE_BASIS[kind], completion_status="not_applicable",
            focal_team=None, focal_role=None, matching_stratum=POOLED, weights={"per_observation": 1.0},
            estimate=estimate, ci=ci if estimate is not None else None,
            numerator=total if level_row else None, denominator=float(len(members)) if level_row else None,
            eligible_events=float(len(members)) if level_row else None,
            success_events=total if level_row and is_rate else None,
            component_counts={a: dict(c) for a, c in (components or {}).items()},
            n_runs=0, n_games=0, not_estimable=estimate is None,
            reason=None if estimate is not None else reason,
            supports_population_inference=True, evidence_scope="population_estimate",
            notes=[f"participants: {len({o.participant_id for o in members})}"] if members else [],
        )

    out: list[MetricResult] = []
    if archived:
        groups: dict[str, list[ExperienceObservation]] = {}
        for o in observations:
            assert o.lineage.archive_ref is not None
            groups.setdefault(f"archived:{o.lineage.archive_ref.archive_id}", []).append(o)
        for group, members in sorted(groups.items()):
            for kind in EXPERIENCE_KINDS:
                out.append(row(kind, group, "archived_group", None, None,
                               "archived groups are not training lineages; H / S / E experience levels and "
                               "contrasts are not formed", [o for o in members if o.kind == kind]))
        return out

    by_cell: dict[tuple[str, str], dict[str, list[float]]] = {}
    for o in observations:
        by_cell.setdefault((o.kind, o.condition.value), {}).setdefault(o.participant_id, []).append(o.value)
    members_of = {cell: [o for o in observations if (o.kind, o.condition.value) == cell] for cell in by_cell}

    def mean_of(cell: tuple[str, str], participants: Sequence[str] | None = None) -> float | None:
        data = by_cell.get(cell, {})
        values = [v for p in (data if participants is None else participants) for v in data[p]]
        return sum(values) / len(values) if values else None

    rng = random.Random(seed)
    alpha = 1.0 - level

    def interval(samples: list[float]) -> Interval | None:
        if not samples:
            return None
        samples.sort()
        return Interval(low=m.percentile(samples, alpha / 2), high=m.percentile(samples, 1 - alpha / 2),
                        level=level, method="participant_bootstrap_percentile", seed=seed,
                        n_replicates=n_replicates, n_valid_replicates=len(samples))

    arms = [*EXPERIENCE_ARMS, *sorted({arm for _, arm in by_cell} - set(EXPERIENCE_ARMS))]
    for kind in EXPERIENCE_KINDS:
        people = {arm: sorted(by_cell.get((kind, arm), {})) for arm in arms}
        draws: dict[str, list[float]] = {arm: [] for arm in arms}
        for _ in range(n_replicates):
            for arm in arms:
                if people[arm]:
                    drawn = rng.choices(people[arm], k=len(people[arm]))
                    draws[arm].append(mean_of((kind, arm), drawn))
        for arm in arms:
            members = members_of.get((kind, arm), [])
            out.append(row(kind, arm, "training_lineage", mean_of((kind, arm)), interval(list(draws[arm])),
                           f"no {kind} observations supplied for arm {arm}", members))
        a, b = EXPERIENCE_ARMS
        gone = [arm for arm in (a, b) if not people[arm]]
        levels = (mean_of((kind, a)), mean_of((kind, b)))
        both = [o for arm in (a, b) for o in members_of.get((kind, arm), [])]
        out.append(row(
            kind, a, "training_lineage", None if gone else levels[0] - levels[1],
            None if gone else interval([x - y for x, y in zip(draws[a], draws[b])]),
            f"no {kind} observations supplied for arm(s): {', '.join(gone)}", both, contrast_arm=b,
            components={arm: {"eligible": float(len(members_of.get((kind, arm), []))),
                              "sum": sum(o.value for o in members_of.get((kind, arm), []))} for arm in (a, b)},
        ))
    return out


def post_freeze_shares(preferences: Sequence[PostFreezePreference], *, level: float = 0.95) -> list[PostFreezeShare]:
    """Share of post-freeze choices per condition and comparison, with exact intervals.

    For each pair of compared conditions and each of the two: chosen / decided comparisons
    (skips excluded) and skipped / all comparisons. Archived records are not H / S / E
    lineages, so they are counted per archive and their shares are ``not_estimable``.
    """
    if len({p.preference_id for p in preferences}) != len(preferences):
        raise ValueError("duplicate preference_id")
    order = {"H": 0, "S": 1, "E": 2}

    def row(condition: str, versus: str, kind: ArmKind, members: Sequence[PostFreezePreference],
            refusal: str | None) -> PostFreezeShare:
        decided = [p for p in members if not p.skipped]
        chosen = [p for p in decided if p.choice == condition]
        rated = [p.ratings[condition] - p.ratings[versus] for p in members
                 if p.ratings is not None and refusal is None]
        n_chosen = 0 if refusal else len(chosen)

        def metric(name: str, basis: str, successes: int, n: int, empty: str) -> MetricResult:
            estimate = None if refusal else m.ratio(successes, n)
            return MetricResult(
                metric=name, arm=condition, arm_kind=kind, contrast_arm=None if refusal else versus,
                analysis_unit="post_freeze_comparison", denominator_basis=basis,
                completion_status="not_applicable", focal_team=None, focal_role=None,
                matching_stratum=POOLED if refusal else f"{condition} vs {versus}",
                weights={"per_comparison": 1.0}, estimate=estimate,
                ci=m.exact_interval(successes, n, level) if estimate is not None else None,
                numerator=float(successes), denominator=float(n), eligible_events=float(n),
                success_events=float(successes), n_runs=0, n_games=0, not_estimable=estimate is None,
                reason=None if estimate is not None else (refusal or empty),
                supports_population_inference=True, evidence_scope="population_estimate",
            )

        return PostFreezeShare(
            condition=condition, versus=versus, arm_kind=kind, n_chosen=n_chosen, n_decided=len(decided),
            n_skipped=len(members) - len(decided), n_total=len(members),
            share=metric("post_freeze_preference_share", "comparisons with a choice (skips excluded)",
                         n_chosen, len(decided), "no comparison with a choice"),
            skip_rate=metric("post_freeze_skip_rate", "all comparisons, skips included",
                             len(members) - len(decided), len(members), "no comparisons"),
            n_decided_shown_first=0 if refusal else sum(p.exposure_order[0] == condition for p in decided),
            n_chosen_shown_first=0 if refusal else sum(p.exposure_order[0] == condition for p in chosen),
            n_rating_pairs=len(rated), mean_rating_difference=sum(rated) / len(rated) if rated else None,
        )

    fresh_pairs: dict[tuple[str, str], list[PostFreezePreference]] = {}
    archived: dict[str, list[PostFreezePreference]] = {}
    for preference in preferences:
        if preference.lineage.origin is DataOrigin.ARCHIVED:
            assert preference.lineage.archive_ref is not None
            archived.setdefault(f"archived:{preference.lineage.archive_ref.archive_id}", []).append(preference)
        else:
            pair = tuple(sorted(preference.exposure_order, key=order.__getitem__))
            fresh_pairs.setdefault(pair, []).append(preference)
    out = []
    for (first, second), members in sorted(fresh_pairs.items(), key=lambda item: [order[c] for c in item[0]]):
        out += [row(first, second, "training_lineage", members, None),
                row(second, first, "training_lineage", members, None)]
    for group, members in sorted(archived.items()):
        out.append(row(group, group, "archived_group", members,
                       "archived groups are not training lineages; H / S / E preference shares are not formed"))
    return out


def preference_counts(preferences: Sequence[Preference], *, level: float = 0.95) -> list[PreferenceCount]:
    """Counts of a / b / tie per (arm, source) with an exact binomial interval for b's share."""
    if len({p.preference_id for p in preferences}) != len(preferences):
        raise ValueError("duplicate preference_id")
    groups: dict[tuple[str, ArmKind, str], list[Preference]] = {}
    for preference in preferences:
        arm, kind = arm_of(preference.lineage, preference.condition.value)
        groups.setdefault((arm, kind, preference.source), []).append(preference)
    out = []
    for (arm, kind, source), members in sorted(groups.items()):
        n_a, n_b, n_tie = (sum(p.choice == c for p in members) for c in ("a", "b", "tie"))
        decisive = n_a + n_b
        share = m.ratio(n_b, decisive)
        out.append(PreferenceCount(
            arm=arm, arm_kind=kind, source=source, n_a=n_a, n_b=n_b, n_tie=n_tie, n_total=len(members),
            share_b=MetricResult(
                metric="preference_share_b", arm=arm, arm_kind=kind, analysis_unit="preference",
                denominator_basis="decisive preferences (ties excluded)", completion_status="not_applicable",
                focal_team=None, focal_role=None, matching_stratum=f"source={source}",
                weights={"per_preference": 1.0}, estimate=share,
                ci=m.exact_interval(n_b, decisive, level) if decisive else None,
                numerator=float(n_b), denominator=float(decisive), n_runs=0, n_games=0,
                not_estimable=share is None, reason=None if share is not None else "no decisive preferences",
                supports_population_inference=True, evidence_scope="population_estimate",
            ),
        ))
    return out


# ---- mode (a): balanced illustrative examples -----------------------------------------


class IllustrativeCell(StrictModel):
    arm: str
    arm_kind: ArmKind
    matching_stratum: str
    focal_won: bool
    requested: int = Field(ge=1)
    available: int = Field(ge=0)
    status: Literal["filled", "unavailable"]
    game_ids: list[str]

    @model_validator(mode="after")
    def _all_or_nothing(self) -> "IllustrativeCell":
        if self.status == "filled" and len(self.game_ids) != self.requested:
            raise ValueError("a filled cell holds exactly the requested number of games")
        if self.status == "unavailable" and (self.game_ids or self.available >= self.requested):
            raise ValueError("an unavailable cell holds no games and has too few available")
        if len(set(self.game_ids)) != len(self.game_ids):
            raise ValueError("a game may appear once")
        return self


class IllustrativeAnalysis(StrictModel):
    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    mode: Literal["balanced_illustrative_examples"] = "balanced_illustrative_examples"
    supports_population_inference: Literal[False] = False
    inference_scope: Literal["illustrative_only"] = "illustrative_only"
    disclaimer: str = ILLUSTRATIVE_NOTE
    origin: DataOrigin | None
    per_cell: int = Field(ge=1)
    seed: int
    source_refs: list[str]
    balanced: bool = Field(description="True when every cell was filled")
    cells: list[IllustrativeCell]
    results: list[MetricResult]

    @model_validator(mode="after")
    def _rules(self) -> "IllustrativeAnalysis":
        ids = [g for cell in self.cells for g in cell.game_ids]
        if len(set(ids)) != len(ids):
            raise ValueError("a game may appear in one cell only")
        if self.balanced != all(cell.status == "filled" for cell in self.cells):
            raise ValueError("balanced must be true exactly when every cell is filled")
        if any(r.supports_population_inference or r.ci is not None for r in self.results):
            raise ValueError("illustrative results cannot support population inference")
        return self


def balanced_illustrative(
    units: Sequence[GameUnit],
    *,
    per_cell: int,
    seed: int,
    phase: Phase = Phase.EVALUATION,
    source_refs: Sequence[str] = (),
) -> IllustrativeAnalysis:
    """Draw ``per_cell`` completed games per (arm, matching stratum, win/loss) cell.

    Interrupted games are not completed games: they are never drawn, in particular not as
    loss examples, although they count as not won in the per-started-game rates.

    A cell with fewer than ``per_cell`` games is reported ``unavailable`` and left empty:
    it is never topped up with repeated games or with games from another cell. Metrics
    are descriptive of the selected games, carry no interval, and the team-win rate is
    omitted because the win/loss balance fixes it.
    """
    if per_cell < 1:
        raise ValueError("per_cell must be >= 1")
    pool = [u for u in units if u.phase is phase and u.completed and not u.interrupted and u.unit_kind == "game"]
    if len({u.origin for u in pool}) > 1:
        raise MixedOriginError("fresh and archived records must be analysed separately")
    if len({u.game_id for u in pool}) != len(pool):
        raise ValueError("duplicate game_id among units")
    kind_of = {u.arm: u.arm_kind for u in pool}
    strata = sorted({u.stratum for u in pool})
    cells, chosen = [], []
    for arm in sorted(kind_of):
        for stratum in strata:
            for won in (True, False):
                members = sorted(
                    (u for u in pool if u.arm == arm and u.stratum == stratum and u.focal_won is won),
                    key=lambda u: u.game_id,
                )
                filled = len(members) >= per_cell
                picked = (
                    sorted(random.Random(f"{seed}:{arm}:{stratum}:{int(won)}").sample(members, per_cell),
                           key=lambda u: u.game_id)
                    if filled else []
                )
                chosen += picked
                cells.append(IllustrativeCell(
                    arm=arm, arm_kind=kind_of[arm], matching_stratum=stratum, focal_won=won,
                    requested=per_cell, available=len(members),
                    status="filled" if filled else "unavailable", game_ids=[u.game_id for u in picked],
                ))
    results = []
    for arm in sorted(kind_of):
        mine = [u for u in chosen if u.arm == arm]
        counts = m.sum_counts([u.counts for u in mine])
        empty = [f"{c.matching_stratum}/{'win' if c.focal_won else 'loss'}"
                 for c in cells if c.arm == arm and c.status == "unavailable"]
        for d in m.METRIC_DEFS:
            if d.name == "diagnostic_team_win_rate" or d.tag == REPLAY:
                continue
            estimate = m.STATISTICS[d.name](counts) if mine else None
            results.append(MetricResult(
                metric=d.name, arm=arm, arm_kind=kind_of[arm], analysis_unit=d.analysis_unit,
                denominator_basis=d.denominator_basis + " (selected example games only)",
                completion_status="completed_only", focal_team=_one(u.focal_team for u in mine),
                focal_role=_one(u.focal_role for u in mine), matching_stratum="balanced cells",
                weights={"per_selected_game": 1.0}, estimate=estimate,
                numerator=counts.get(d.numerator, 0.0) if d.numerator else None,
                denominator=counts.get(d.denominator, 0.0), eligible_events=counts.get(d.denominator, 0.0),
                success_events=counts.get(d.numerator, 0.0) if d.numerator else None,
                n_runs=len({u.run_key for u in mine}), n_games=len(mine), not_estimable=estimate is None,
                reason=None if estimate is not None else (
                    "no filled cell for this arm" if not mine else
                    "no usable trace among the selected games" if d.needs_trace and not counts.get("trace")
                    else f"empty denominator: {d.denominator_basis}"),
                supports_population_inference=False, evidence_scope="illustrative_only",
                notes=[ILLUSTRATIVE_NOTE] + ([f"unavailable cells: {empty}"] if empty else []),
            ))
    return IllustrativeAnalysis(
        origin=pool[0].origin if pool else None, per_cell=per_cell, seed=seed,
        source_refs=list(source_refs), balanced=all(c.status == "filled" for c in cells),
        cells=cells, results=results,
    )


# ---- mode (b): paper result-spec validation -------------------------------------------


class ManuscriptFigureSet(StrictModel):
    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    mode: Literal["paper_result_spec_validation"] = "paper_result_spec_validation"
    value_source: Literal["supplied_manuscript_values"] = "supplied_manuscript_values"
    computed_from_records: Literal[False] = False
    spec_id: str | None
    source_ref: str
    ok: bool
    issues: list[paper_spec.Issue]
    figures: list[FigureSpec]

    @model_validator(mode="after")
    def _rules(self) -> "ManuscriptFigureSet":
        if not self.ok and self.figures:
            raise ValueError("an invalid spec yields no figure specifications")
        for figure in self.figures:
            if figure.evidence_scope != "paper_result_spec" or MANUSCRIPT_NOTE not in figure.notes:
                raise ValueError("every figure must be marked as supplied manuscript values")
        return self


def manuscript_figure_specs(spec: PaperResultSpec, source_ref: str) -> ManuscriptFigureSet:
    """Validate supplied manuscript values and wrap them as marked figure specifications."""
    issues = paper_spec.check_spec(spec)
    ok = not any(issue.level == "error" for issue in issues)
    figures = [
        figure if MANUSCRIPT_NOTE in figure.notes
        else figure.model_copy(update={"notes": [*figure.notes, MANUSCRIPT_NOTE]})
        for figure in (paper_spec.to_figure_specs(spec, source_ref) if ok else [])
    ]
    return ManuscriptFigureSet(spec_id=spec.spec_id, source_ref=source_ref, ok=ok, issues=issues, figures=figures)


def run_manuscript_figures(spec_path: Path, out_path: Path) -> ManuscriptFigureSet:
    """File form of mode (b). Reads only the spec file; writes only when the spec is valid."""
    spec_path, out_path = Path(spec_path), Path(out_path)
    spec = PaperResultSpec.model_validate(load_structured(spec_path))
    figure_set = manuscript_figure_specs(spec, spec_path.name)
    if figure_set.ok:
        _write_once(out_path, dump_json(figure_set))
    return figure_set


# ---- file entry points ----------------------------------------------------------------


def _write_once(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; derived files are write-once")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _read(paths: Sequence[Path], model: type) -> list:
    records = []
    for path in paths:
        path = Path(path)
        records += read_jsonl(path, model) if path.suffix == ".jsonl" else [load_model(path, model)]
    return records


def load_units(outcome_files: Sequence[Path], trace_files: Sequence[Path] = (),
               start_files: Sequence[Path] = ()) -> list[GameUnit]:
    """``start_files`` are ``games_started.jsonl`` start ledgers of the fresh runner."""
    return build_units(_read(outcome_files, GameOutcome), _read(trace_files, Trace),
                       starts=_read(start_files, GameStart))


def run(
    outcome_files: Sequence[Path],
    out_path: Path,
    *,
    trace_files: Sequence[Path] = (),
    preference_files: Sequence[Path] = (),
    post_freeze_preference_files: Sequence[Path] = (),
    start_files: Sequence[Path] = (),
    experience_files: Sequence[Path] = (),
    illustrative_per_cell: int | None = None,
    seed: int = m.BOOTSTRAP_SEED,
    n_replicates: int = m.BOOTSTRAP_REPLICATES,
    root: Path | None = None,
) -> AnalysisReport | IllustrativeAnalysis:
    """Read record files and write one report. ``illustrative_per_cell`` selects mode (a)."""
    units = load_units(outcome_files, trace_files, start_files)
    origins = {u.origin for u in units}
    refs = [str(p) for p in (*outcome_files, *trace_files, *start_files, *preference_files,
                             *post_freeze_preference_files, *experience_files)]
    report: AnalysisReport | IllustrativeAnalysis
    if illustrative_per_cell is not None:
        report = balanced_illustrative(units, per_cell=illustrative_per_cell, seed=seed, source_refs=refs)
    else:
        post_freeze = _read(post_freeze_preference_files, PostFreezePreference)
        observed = _read(experience_files, ExperienceObservation)
        report = analyze(units, _read(preference_files, Preference), post_freeze_preferences=post_freeze,
                         experience=observed, seed=seed, n_replicates=n_replicates, source_refs=refs)
        origins |= {p.lineage.origin for p in post_freeze} | {o.lineage.origin for o in observed}
    out_path = Path(out_path)
    check_write(out_path, origins, root or repo_root())
    _write_once(out_path, dump_json(report))
    return report
