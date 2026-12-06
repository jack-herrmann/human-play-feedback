"""End-to-end fresh-experiment runner: optimization tournaments, replay probes, frozen evaluation.

One *run* of one condition is ``n_rounds`` rounds. Each round:

1. candidate generation: the optimizer model rewrites the champion prompt using the
   previous round's feedback (the champion itself stays in the pool);
2. a staged tournament (paper design: 8x40, 4x60, 2x110 = 780 games) in the condition's
   environment, all candidates of a stage playing the same seeds;
3. replay probes on the winner's final-stage games: a decision state is restored, two
   alternative focal actions are rolled out to the end, and the comparison is stored as
   a preference record that feeds the next round.

Every game has exactly one *focal seat*: the only seat that plays the prompt under test
(with the player model). Focal seat and focal role are balanced over the games of a stage
and are written to every trace and outcome. All other model seats use the opponent model
and the opponent prompt.

Training environments (``training_condition``): S = every nonfocal seat is a model;
E = S, with exactly one nonfocal seat wrapped by the explorer, which pushes it to rare
legal responses; H = S, with ``human.n_seats`` nonfocal seats driven by the configured
human adapter (``live_human`` or ``archived_replay``; a replay is always labelled as one).

After optimization the final prompts are frozen (hashed and written to disk). Each trained
prompt then plays ``evaluation.games_per_pool`` games in each test pool
(``test_population``): ``human_present`` (human seats through the human adapter) and
``unseen_ai`` (nonfocal seats use the held-out opponent model, never seen in training).
Each trained game is interleaved with a matched baseline game: same period, seed, focal
role, focal seat, human seats and opponent family (``match_id``). Every arm plays the same
slots of a pool; ``evaluation_slot_key`` (pool, seed, focal seat, focal role, period) is the
same for all of them and is what the offline bootstrap resamples across arms.

A game is logged in ``games_started.jsonl`` before its first move. A game that reaches the
tick limit, or is interrupted, is ``unresolved``: no winner, score 0 whatever the role.

    python -m humanplay run fresh --config experiments/runner/smoke.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from humanplay.engine import ROLE_OF_TEAM, Action, Game, GameConfig, action_signature, canonical
from humanplay.io import write_jsonl
from humanplay.models import (
    BudgetExceeded,
    ExplorerSeat,
    HumanReplayData,
    HumanReplaySeat,
    LiveHumanSeat,
    LLMSeat,
    MissingAPIKeyError,
    ModelCallError,
    OpenRouterChatClient,
    RarityTable,
    ScriptedChatClient,
    Usage,
    sha256_text,
)
from humanplay.paths import inside_repo, repo_root
from humanplay.runner.interface import HumanSeatAdapter
from humanplay.schemas import Condition, GameOutcome, LLMConfig, Preference, ReplayPoint, StrictModel, Trace
from humanplay.schemas.common import evaluation_slot_key
from humanplay.schemas.current import validate_current

PAPER_STAGES = [(8, 40), (4, 60), (2, 110)]
PAPER_EVAL_GAMES_PER_POOL = 800
TEST_POOLS = ("human_present", "unseen_ai")
TEAM_OF_ROLE = {role: team for team, role in ROLE_OF_TEAM.items()}
MUTATION_DIRECTIVES = [
    "Fix the most damaging mistake shown in the evidence.",
    "Make the guidance more concrete about what to do in meetings and votes.",
    "Improve task and movement efficiency without ignoring threats.",
    "Improve how the team reacts to sabotage timers.",
    "Improve how evidence about other players is gathered and used.",
    "Shorten the guidance and keep only rules that the evidence supports.",
    "Add guidance for the rare situations in the evidence that went badly.",
    "Rewrite the guidance from scratch around the single strongest lesson.",
]


def derive_seed(*parts: Any) -> int:
    """Stable 31-bit seed from arbitrary labels (independent of PYTHONHASHSEED)."""
    blob = json.dumps([str(p) for p in parts]).encode()
    return int.from_bytes(hashlib.sha256(blob).digest()[:4], "big") & 0x7FFFFFFF


# ---- configuration --------------------------------------------------------------------


class StageSpec(StrictModel):
    candidates: int = Field(ge=1)
    games: int = Field(ge=1)


class OptimizationConfig(StrictModel):
    n_rounds: int = Field(ge=1)
    stages: list[StageSpec] = Field(min_length=1)
    expected_games_per_round: int | None = None
    probes_per_round: int = Field(default=0, ge=0)
    rollouts_per_branch: int = Field(default=1, ge=1)
    max_prompt_chars: int = Field(default=2000, ge=100)

    @model_validator(mode="after")
    def _stages(self) -> "OptimizationConfig":
        sizes = [s.candidates for s in self.stages]
        if sizes != sorted(sizes, reverse=True) or len(set(sizes)) != len(sizes):
            raise ValueError("stage candidate counts must strictly decrease")
        if self.expected_games_per_round not in (None, self.games_per_round):
            raise ValueError(f"stages give {self.games_per_round} games per round, "
                             f"expected {self.expected_games_per_round}")
        if self.probes_per_round > self.stages[-1].games:
            raise ValueError("probes_per_round cannot exceed the final stage's games")
        return self

    @property
    def games_per_round(self) -> int:
        return sum(s.candidates * s.games for s in self.stages)


class ExplorerConfig(StrictModel):
    override_rate: float = Field(default=0.25, gt=0.0, le=1.0)


class HumanConfig(StrictModel):
    """Where human-controlled seats come from. There is no default adapter.

    live_human       people play live through a ``HumanSeatAdapter`` handed to ``prepare``
    archived_replay  archived, de-identified human decisions are replayed from ``path``;
                     every record says ``archived_replay``, never live play
    """

    adapter: Literal["live_human", "archived_replay"] | None = None
    path: str | None = None
    n_seats: int = Field(default=1, ge=1)
    allow_synthetic: bool = False

    @model_validator(mode="after")
    def _adapter(self) -> "HumanConfig":
        if self.adapter == "archived_replay" and not self.path:
            raise ValueError("human_replay.adapter archived_replay needs human_replay.path")
        if self.adapter != "archived_replay" and self.path:
            raise ValueError("human_replay.path is only valid with adapter: archived_replay")
        return self


HumanReplayConfig = HumanConfig


class FamilyConfig(StrictModel):
    """Opponent-family labels written to every record."""

    training: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    unseen_ai: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class EvalConfig(StrictModel):
    games_per_pool: int = Field(ge=1, description="games per trained run in each test pool")
    base_seed: int = Field(ge=0)
    test_pools: list[Literal["human_present", "unseen_ai"]] = Field(min_length=1)
    period_size: int = Field(default=40, ge=1, description="matched pairs per evaluation period")

    @model_validator(mode="after")
    def _pools(self) -> "EvalConfig":
        if len(set(self.test_pools)) != len(self.test_pools):
            raise ValueError("test_pools must be unique")
        return self


class ExecutionConfig(StrictModel):
    max_workers: int = Field(default=4, ge=1)
    max_llm_calls: int | None = Field(default=None, ge=1)
    store_observations: bool = False


class RunConfig(StrictModel):
    experiment_id: str
    base_seed: int = Field(ge=0)
    n_runs: int = Field(ge=1)
    conditions: list[Literal["H", "S", "E"]] = Field(min_length=1)
    focal_roles: list[Literal["crew", "saboteur"]] = Field(default=["crew", "saboteur"], min_length=1)
    game: dict[str, Any] = Field(default_factory=dict)
    models: dict[Literal["player", "opponent", "heldout_opponent", "optimizer"], LLMConfig]
    opponent_families: FamilyConfig
    optimization: OptimizationConfig
    explorer: ExplorerConfig = ExplorerConfig()
    human_replay: HumanConfig = HumanConfig()
    evaluation: EvalConfig
    execution: ExecutionConfig = ExecutionConfig()
    initial_prompt: str = Field(min_length=1)
    opponent_prompt: str = Field(min_length=1)

    @model_validator(mode="after")
    def _rules(self) -> "RunConfig":
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("conditions must be unique")
        if len(set(self.focal_roles)) != len(self.focal_roles):
            raise ValueError("focal_roles must be unique")
        if set(self.models) != {"player", "opponent", "heldout_opponent", "optimizer"}:
            raise ValueError("models must define player, opponent, heldout_opponent and optimizer")
        if "timeout_winner" in self.game:
            raise ValueError("game.timeout_winner is not allowed: a game that reaches the tick limit is "
                             "unresolved (no winner, score 0)")
        game = GameConfig.from_dict(self.game)
        if self.human_replay.n_seats > game.n_players - 1:
            raise ValueError("human_replay.n_seats must leave the focal seat model-controlled")
        if self.opponent_families.training == self.opponent_families.unseen_ai:
            raise ValueError("opponent_families.unseen_ai must differ from opponent_families.training")
        problem = heldout_problem(self.models)
        if problem:
            raise ValueError(problem)
        return self

    @property
    def needs_human(self) -> bool:
        return "H" in self.conditions or "human_present" in self.evaluation.test_pools

    def sha256(self) -> str:
        return sha256_text(json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")))


def heldout_problem(models: dict[str, LLMConfig]) -> str | None:
    """The unseen_ai pool must not be the population the prompts were trained against."""
    held = models["heldout_opponent"]
    for role in ("opponent", "player"):
        if held.slug == models[role].slug:
            return (f"models.heldout_opponent ({held.slug}) is the same model as models.{role}: the unseen_ai "
                    "pool needs a held-out opponent model that takes no part in training")
    if held.config_id in {models[r].config_id for r in ("player", "opponent", "optimizer")}:
        return "models.heldout_opponent needs its own config_id"
    return None


def load_config(path: Path) -> RunConfig:
    return RunConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


# ---- playing one game -----------------------------------------------------------------


@dataclass(frozen=True)
class PromptVersion:
    prompt_version_id: str
    text: str
    parent_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return sha256_text(self.text)


@dataclass(frozen=True)
class Slot:
    """One planned game: engine seed plus the balanced focal seat and role."""

    index: int
    seed: int
    focal_seat: int
    focal_role: str


def plan_slots(game_config: GameConfig, focal_roles: list[str], n: int, *labels: Any) -> list[Slot]:
    """``n`` slots whose (focal seat, focal role) pairs cycle through every combination.

    Each combination is used floor(n / k) or ceil(n / k) times (k = seats x roles), in an
    order shuffled by ``labels``. The engine deals roles from the seed, so for each slot
    seeds are drawn (deterministically) until the focal seat holds the planned role.
    """
    combos = [(seat, role) for role in focal_roles for seat in range(game_config.n_players)]
    random.Random(derive_seed(*labels, "balance")).shuffle(combos)
    slots = []
    for g in range(n):
        seat, role = combos[g % len(combos)]
        for attempt in range(100_000):
            seed = derive_seed(*labels, "slot", g, attempt)
            if Game(game_config, seed).team(seat) == TEAM_OF_ROLE[role]:
                break
        else:  # pragma: no cover - a role every game has is found within a few draws
            raise RuntimeError(f"no seed gives seat {seat} the role {role}")
        slots.append(Slot(g, seed, seat, role))
    return slots


@dataclass
class GameJob:
    game_id: str
    condition: str          # training_condition of the focal prompt: H | S | E | baseline
    env: str                # controllers of the nonfocal seats: H | S | E
    phase: str              # optimization | evaluation
    iteration: int | None
    seed: int
    prompt: PromptVersion
    focal_seat: int
    focal_role: str
    test_population: str | None = None            # evaluation only: human_present | unseen_ai
    opponent_role: str = "opponent"               # models key of the nonfocal model seats
    period: int | None = None
    match_id: str | None = None                   # pairs a trained game with its own baseline game
    evaluation_slot_key: str | None = None        # shared by every arm on the same evaluation slot
    keep_points: bool = False
    start: dict[str, Any] | None = None           # snapshot to resume from (replay probe)
    forced: dict[int, Action] | None = None       # actions forced at the first step
    parent_replay_point_id: str | None = None
    assign_seed: int | None = None                # seat-assignment seed (kept from the parent game)
    head_events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GameResult:
    job: GameJob
    trace: dict[str, Any]
    outcome: dict[str, Any]
    stats: list[tuple[str, list[str], str]]       # (context, legal signatures, chosen) per LLM decision
    points: list[dict[str, Any]]                  # focal decision points (only when keep_points)
    error: Exception | None = None                # set when the game was interrupted

    @property
    def score(self) -> float:
        return self.outcome["score"]

    @property
    def focal_won(self) -> bool:
        return self.outcome["focal_won"]

    @property
    def resolved(self) -> bool:
        return self.outcome["status"] == "resolved"


_KIND_OF_ENGINE_EVENT = {"elimination": "elimination", "game_end": "game_end"}


class GamePlayer:
    """Builds seat controllers for an environment and plays games to the end."""

    def __init__(self, cfg: RunConfig, client: Any, lineage: dict[str, Any],
                 human: HumanReplayData | None, live_human: HumanSeatAdapter | None = None,
                 on_start: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.cfg, self.client, self.lineage, self.human, self.live_human = cfg, client, lineage, human, live_human
        self.on_start = on_start or (lambda record: None)
        self.game_config = GameConfig.from_dict(cfg.game)
        self.opponent_prompt = PromptVersion("p-opponent", cfg.opponent_prompt)

    @staticmethod
    def _assign_seed(job: GameJob) -> int:
        return job.seed if job.assign_seed is None else job.assign_seed

    def opponent_family(self, job: GameJob) -> str:
        families = self.cfg.opponent_families
        return families.unseen_ai if job.opponent_role == "heldout_opponent" else families.training

    def _human_seat(self, job: GameJob, seat: int) -> Any:
        adapter = self.cfg.human_replay.adapter
        if adapter == "live_human":
            if self.live_human is None:
                raise RuntimeError("human adapter live_human needs a live HumanSeatAdapter")
            return LiveHumanSeat(self.live_human, job.game_id, seat)
        if adapter == "archived_replay":
            if self.human is None:
                raise RuntimeError("human adapter archived_replay needs archived replay data")
            return HumanReplaySeat(self.human, self._assign_seed(job), seat)
        raise RuntimeError("a game with human seats needs human_replay.adapter (live_human or archived_replay)")

    def controllers(self, game: Game, job: GameJob,
                    table: RarityTable | None) -> tuple[dict[int, Any], list[int], int | None]:
        """Seat controllers, the human seats and the explorer seat. Only the focal seat gets the
        prompt under test; humans and the explorer are always nonfocal."""
        n = self.game_config.n_players
        if game.team(job.focal_seat) != TEAM_OF_ROLE[job.focal_role]:
            raise RuntimeError(f"{job.game_id}: seat {job.focal_seat} does not hold the planned role {job.focal_role}")
        nonfocal = [s for s in range(n) if s != job.focal_seat]
        human_seats: list[int] = []
        explorer_seat: int | None = None
        if job.env == "H":
            rng = random.Random(derive_seed(self._assign_seed(job), "human-seats"))
            human_seats = sorted(rng.sample(nonfocal, self.cfg.human_replay.n_seats))
        elif job.env == "E":
            if table is None:
                raise RuntimeError("environment E needs the explorer's rarity table")
            explorer_seat = random.Random(derive_seed(self._assign_seed(job), "explorer-seat")).choice(nonfocal)
        seats: dict[int, Any] = {}
        for seat in range(n):
            if seat == job.focal_seat:
                seats[seat] = LLMSeat(self.client, self.cfg.models["player"], job.prompt.text,
                                      job.prompt.prompt_version_id)
            elif seat in human_seats:
                seats[seat] = self._human_seat(job, seat)
            else:
                base = LLMSeat(self.client, self.cfg.models[job.opponent_role], self.opponent_prompt.text,
                               self.opponent_prompt.prompt_version_id)
                seats[seat] = (ExplorerSeat(base, table, self.cfg.explorer.override_rate)
                               if seat == explorer_seat else base)
        return seats, human_seats, explorer_seat

    def play(self, job: GameJob, table: RarityTable | None = None) -> GameResult:
        gc = self.game_config
        game = Game.from_snapshot(gc, job.start) if job.start else Game(gc, job.seed)
        seats, human_seats, explorer_seat = self.controllers(game, job, table)
        focal = job.focal_seat
        focal_team = game.team(focal)
        human_adapter = self.cfg.human_replay.adapter if human_seats else None
        trace_id = f"t-{job.game_id}"
        base = {"lineage": self.lineage, "game_id": job.game_id, "trace_id": trace_id,
                "experiment_id": self.cfg.experiment_id, "training_condition": job.condition,
                "test_population": job.test_population, "phase": job.phase,
                "iteration": job.iteration, "seed": job.seed, "focal_seat": focal,
                "focal_role": job.focal_role, "explorer_seat": explorer_seat,
                "human_adapter": human_adapter, "opponent_family": self.opponent_family(job),
                "evaluation_slot_key": job.evaluation_slot_key}
        # the start is on disk before the first move, so an interrupted game is never lost
        self.on_start({**{k: v for k, v in base.items() if k != "lineage"}, "run_id": self.lineage["run_id"],
                       "prompt_version_id": job.prompt.prompt_version_id, "human_seats": human_seats,
                       "n_human_seats": len(human_seats), "period": job.period, "match_id": job.match_id,
                       "focal_team": focal_team, "parent_replay_point_id": job.parent_replay_point_id,
                       "started_utc": datetime.now(UTC).isoformat(timespec="seconds")})
        events: list[dict[str, Any]] = []
        stats: list[tuple[str, list[str], str]] = []
        points: list[dict[str, Any]] = []
        counters = {"llm_calls": 0, "fallbacks": 0, "focal_decisions": 0, "focal_fallbacks": 0,
                    "explorer_overrides": 0, "human_actions": 0, "human_replay_misses": 0}

        def emit(kind: str, phase: str, tick: int, seat: int | None = None, content: str | None = None,
                 payload: dict[str, Any] | None = None, llm_call: dict[str, Any] | None = None) -> int:
            events.append({"index": len(events), "round": tick, "phase": phase, "kind": kind,
                           "seat": seat, "content": content, "payload": payload or {},
                           "llm_call": llm_call})
            return len(events) - 1

        emit("system", "setup", game.tick, content="game start" if not job.start else "replay branch start",
             payload={"game_config": gc.to_dict(), "engine_seed": game.seed, "env": job.env,
                      "teams": [game.team(s) for s in range(gc.n_players)],
                      "controllers": {str(s): c.controller for s, c in seats.items()},
                      "focal_seat": focal, "focal_role": job.focal_role, "focal_team": focal_team,
                      "explorer_seat": explorer_seat, "human_seats": human_seats,
                      "human_adapter": human_adapter, "test_population": job.test_population,
                      "opponent_family": self.opponent_family(job),
                      "opponent_model": self.cfg.models[job.opponent_role].slug,
                      "period": job.period, "match_id": job.match_id,
                      "evaluation_slot_key": job.evaluation_slot_key, "state_sha256": game.state_hash(),
                      "human_replay_source": self.human.source if human_adapter == "archived_replay" else None})
        for head in job.head_events:
            emit(head["kind"], game.phase, game.tick, head.get("seat"), head.get("content"), head.get("payload"),
                 head.get("llm_call"))
        step = 0
        after_human = after_explorer = False
        error: Exception | None = None
        try:
            while not game.is_over:
                phase, tick = game.phase, game.tick
                snapshot = game.snapshot() if job.keep_points else None
                state_hash = game.state_hash() if job.keep_points else None
                actions: dict[int, Action] = {}
                step_points = []
                saw_human = saw_explorer = False
                for seat in game.to_act():
                    legal = game.legal_actions(seat)
                    first_index = len(events)
                    if step == 0 and job.forced and seat in job.forced:
                        action = dict(job.forced[seat])
                        emit("action", phase, tick, seat, json.dumps(action, sort_keys=True),
                             {"action": action, "forced_by_replay": True})
                        actions[seat] = action
                        continue
                    obs = game.observe(seat)
                    if self.cfg.execution.store_observations:
                        emit("observation", phase, tick, seat, payload={"observation": obs})
                    decision = seats[seat].decide(obs, legal, derive_seed(job.seed, job.game_id, step, seat), gc)
                    for ev in decision.events:
                        emit(ev["kind"], phase, tick, seat, ev.get("content"), ev.get("payload"), ev.get("llm_call"))
                        counters["llm_calls"] += ev["kind"] == "llm_call"
                    action = decision.action
                    payload: dict[str, Any] = {"action": action, "fallback": decision.fallback}
                    if decision.controller == "human":
                        payload["human_adapter"] = human_adapter
                        payload["replay" if human_adapter == "archived_replay" else "live"] = decision.meta
                        counters["human_actions"] += 1
                        counters["human_replay_misses"] += bool(decision.meta.get("miss"))
                        saw_human = True
                        kind = "human_action"
                    else:
                        kind = "vote" if action["type"] in ("vote", "vote_skip") else "action"
                        counters["fallbacks"] += decision.fallback
                        stats.append((RarityTable.context(phase, game.team(seat)),
                                      sorted({action_signature(a) for a in legal}), action_signature(action)))
                        if decision.explorer:
                            counters["explorer_overrides"] += 1
                            saw_explorer = True
                        if seat == focal:
                            counters["focal_decisions"] += 1
                            counters["focal_fallbacks"] += decision.fallback
                            if job.keep_points and len(legal) > 1:
                                step_points.append({"seat": seat, "event_index": first_index, "tick": tick,
                                                    "phase": phase, "team": focal_team, "snapshot": snapshot,
                                                    "state_sha256": state_hash, "after_human": after_human,
                                                    "after_explorer": after_explorer, "legal": legal,
                                                    "observation": obs})
                    emit(kind, phase, tick, seat,
                         action.get("message") or json.dumps(canonical(action), sort_keys=True), payload)
                    actions[seat] = action
                for point in step_points:
                    point["actions"] = {s: dict(a) for s, a in actions.items()}
                points.extend(step_points)
                for ev in game.step(actions):
                    emit(_KIND_OF_ENGINE_EVENT.get(ev["kind"], "system"), phase, tick, ev.get("seat"),
                         ev["kind"], {k: v for k, v in ev.items() if k != "kind"})
                after_human, after_explorer = saw_human, saw_explorer
                step += 1
        except (BudgetExceeded, ModelCallError) as exc:
            error = exc
            emit("system", game.phase, game.tick, content="interrupted",
                 payload={"error": type(exc).__name__, "detail": str(exc)[:300]})
        # Only a real terminal state has a winner. The tick limit and interruptions are unresolved:
        # no winner and score 0 whatever the focal role. A lethal sabotage (sabotage_timeout) is a
        # real hidden win and stays one.
        end_reason = "interrupted" if error is not None else game.end_reason
        resolved = error is None and end_reason != "max_ticks" and game.winner is not None
        winner = game.winner if resolved else None
        focal_won = resolved and winner == focal_team
        status = "resolved" if resolved else "unresolved"
        trace = {**base, "status": status, "prompt_version_id": job.prompt.prompt_version_id,
                 "parent_replay_point_id": job.parent_replay_point_id, "events": events}
        outcome = {
            **base, "status": status, "end_reason": end_reason, "winning_team": winner,
            "n_rounds": max(1, game.tick), "focal_won": focal_won, "score": 1.0 if focal_won else 0.0,
            "period": job.period, "match_id": job.match_id,
            "seats": [{
                "seat": s, "role": ROLE_OF_TEAM[game.team(s)], "team": game.team(s),
                "controller": c.controller, "human_source": getattr(c, "human_source", None),
                "llm_config_id": c.llm.config_id if c.controller == "llm" else None,
                "prompt_version_id": c.prompt_version_id, "is_focal": s == focal,
                "is_explorer": s == explorer_seat,
                "survived": game.s["alive"][s], "won": resolved and game.team(s) == winner,
            } for s, c in sorted(seats.items())],
            "metrics": {**{k: float(v) for k, v in counters.items()},
                        "ticks": float(game.tick), "meetings": float(game.s["meeting_count"]),
                        "n_human_seats": float(len(human_seats)), f"end_{end_reason}": 1.0},
        }
        return GameResult(job, trace, outcome, stats, points, error)


# ---- the experiment -------------------------------------------------------------------


def wilson(wins: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


class Experiment:
    def __init__(self, cfg: RunConfig, client: Any, *, root: Path, run_id: str,
                 human: HumanReplayData | None = None, live_human: HumanSeatAdapter | None = None,
                 log: Callable[[str], None] = print) -> None:
        self.cfg, self.client, self.root, self.run_id, self.human, self.log = cfg, client, Path(root), run_id, human, log
        self.manifest_sha256 = cfg.sha256()
        self.lineage = {"origin": "fresh", "run_id": run_id, "manifest_sha256": self.manifest_sha256}
        self._start_lock = threading.Lock()
        self.player = GamePlayer(cfg, client, self.lineage, human, live_human, self._record_start)
        self.data_dir = self.root / "data" / "fresh" / run_id
        self.trace_dir = self.root / "traces" / "fresh" / run_id
        self.counts = {"started_games": 0, "optimization_games": 0, "probe_games": 0, "evaluation_games": 0,
                       "unresolved_games": 0, "interrupted_games": 0, "preferences": 0, "replay_points": 0}

    # -- storage --
    def _records(self, path: Path, model: type, rows: list[dict[str, Any]]) -> None:
        if rows:
            records = [model.model_validate(row) for row in rows]
            if model in (Trace, GameOutcome):     # the runner only writes current-contract records
                for record in records:
                    validate_current(record)
            write_jsonl(path, records, root=self.root)

    def _plain(self, name: str, rows: list[dict[str, Any]]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with (self.data_dir / name).open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

    def _record_start(self, record: dict[str, Any]) -> None:
        """Append one line to games_started.jsonl; called by the player before a game's first move."""
        with self._start_lock:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            with (self.data_dir / "games_started.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
            self.counts["started_games"] += 1

    def _play_all(self, tag: str, jobs: list[GameJob], table: RarityTable | None = None,
                  outcomes_dir: str = "outcomes") -> list[GameResult]:
        """Play ``jobs``, write every started game (also unresolved and interrupted ones), then
        re-raise the error that interrupted the batch, if any. Jobs that had not started when a
        game was interrupted are not started."""
        frozen = table.copy() if table is not None else None
        stop = threading.Event()

        def one(job: GameJob) -> GameResult | None:
            if stop.is_set():
                return None
            result = self.player.play(job, frozen)
            if result.error is not None:
                stop.set()
            return result

        with ThreadPoolExecutor(max_workers=self.cfg.execution.max_workers) as pool:
            results = [r for r in pool.map(one, jobs) if r is not None]
        self._records(self.trace_dir / f"{tag}.jsonl", Trace, [r.trace for r in results])
        self._records(self.data_dir / outcomes_dir / f"{tag}.jsonl", GameOutcome, [r.outcome for r in results])
        self.counts["unresolved_games"] += sum(not r.resolved for r in results)
        self.counts["interrupted_games"] += sum(r.error is not None for r in results)
        errors = [r.error for r in results if r.error is not None]
        if errors:
            raise errors[0]
        return results

    def _slots(self, n: int, *labels: Any) -> list[Slot]:
        return plan_slots(self.player.game_config, list(self.cfg.focal_roles), n, *labels)

    # -- candidate generation --
    def generate(self, cond: str, run: int, rnd: int, champion: PromptVersion, feedback: str) -> list[PromptVersion]:
        n = self.cfg.optimization.stages[0].candidates
        llm = self.cfg.models["optimizer"]
        limit = self.cfg.optimization.max_prompt_chars

        def one(k: int) -> PromptVersion:
            directive = MUTATION_DIRECTIVES[(k - 1) % len(MUTATION_DIRECTIVES)]
            messages = [
                {"role": "system", "content":
                    "You improve the strategy guidance given to language-model players of a hidden-role "
                    "social-deduction game. The guidance is read by one player only (the other seats "
                    f"never see it), who in a given game holds one of these roles: {', '.join(self.cfg.focal_roles)}. "
                    f"Return the full new guidance (at most {limit} characters) inside "
                    "<guidance></guidance> tags and nothing else."},
                {"role": "user", "content":
                    f"Current guidance:\n<guidance>{champion.text}</guidance>\n\nEvidence from play:\n"
                    f"{feedback}\n\nEdit directive: {directive}"},
            ]
            seed = derive_seed(self.cfg.base_seed, "generate", cond, run, rnd, k)
            reply = self.client.call(llm, messages, seed=seed, tags={"kind": "optimizer"})
            start, end = reply.text.find("<guidance>"), reply.text.rfind("</guidance>")
            ok = 0 <= start < end
            text = reply.text[start + 10:end].strip()[:limit] if ok else ""
            if not text:
                ok, text = False, f"{champion.text.strip()}\n{directive}"[:limit]
            return PromptVersion(f"{cond}-r{run}-o{rnd}-c{k}", text, champion.prompt_version_id, {
                "directive": directive, "generation_fallback": not ok, "optimizer_config_id": llm.config_id,
                "optimizer_model_requested": llm.slug, "optimizer_model_served": reply.served_model,
                "optimizer_provider": reply.provider, "optimizer_response_id": reply.response_id,
                "request_seed": seed, "feedback_sha256": sha256_text(feedback)})

        with ThreadPoolExecutor(max_workers=self.cfg.execution.max_workers) as pool:
            new = list(pool.map(one, range(1, n)))
        return [champion, *new]

    # -- tournament --
    def tournament(self, cond: str, run: int, rnd: int, candidates: list[PromptVersion],
                   table: RarityTable | None) -> tuple[PromptVersion, list[GameResult], list[dict[str, Any]]]:
        opt = self.cfg.optimization
        run_seed = derive_seed(self.cfg.base_seed, "run", run)
        active = list(range(len(candidates)))
        wins = {k: 0 for k in active}
        played = {k: 0 for k in active}
        standings, final_results = [], []
        for si, stage in enumerate(opt.stages):
            active = active[: stage.candidates]
            last = si == len(opt.stages) - 1
            # every candidate of the stage plays the same slots: seed, focal seat and focal role
            slots = self._slots(stage.games, run_seed, "opt", rnd, si)
            jobs = [GameJob(game_id=f"{cond}-r{run}-o{rnd}-s{si}-c{k}-g{slot.index}", condition=cond, env=cond,
                            phase="optimization", iteration=rnd, seed=slot.seed, prompt=candidates[k],
                            focal_seat=slot.focal_seat, focal_role=slot.focal_role,
                            keep_points=last and slot.index < opt.probes_per_round)
                    for k in active for slot in slots]
            job_order = list(active)
            try:
                results = self._play_all(f"opt-{cond}-run{run:02d}-round{rnd:02d}-stage{si}", jobs, table)
            finally:
                self.counts["optimization_games"] = self._count_outcomes("outcomes", "opt-")
            stage_wins = {k: 0 for k in active}
            for i, result in enumerate(results):
                k = job_order[i // stage.games]
                stage_wins[k] += result.focal_won
                if table is not None:
                    for context, legal, chosen in result.stats:
                        table.update(context, legal, chosen)
            for k in active:
                wins[k] += stage_wins[k]
                played[k] += stage.games
            active.sort(key=lambda k: (-stage_wins[k], -wins[k] / played[k], k))
            standings.append({"condition": cond, "run": run, "round": rnd, "stage": si,
                              "games_per_candidate": stage.games,
                              "ranking": [{"prompt_version_id": candidates[k].prompt_version_id,
                                           "stage_wins": stage_wins[k], "cumulative_wins": wins[k],
                                           "cumulative_games": played[k]} for k in active]})
            if last:
                at = job_order.index(active[0]) * stage.games
                final_results = results[at: at + stage.games]
            self.log(f"  [{cond} run {run} round {rnd}] stage {si}: " + ", ".join(
                f"{candidates[k].prompt_version_id}={stage_wins[k]}/{stage.games}" for k in active))
        return candidates[active[0]], final_results, standings

    def _count_outcomes(self, directory: str, prefix: str) -> int:
        """Outcome records on disk (the count that survives an interrupted batch)."""
        return sum(sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
                   for path in (self.data_dir / directory).glob(f"{prefix}*.jsonl"))

    # -- replay probes --
    def probes(self, cond: str, run: int, rnd: int, winner: PromptVersion, finals: list[GameResult],
               table: RarityTable | None) -> tuple[list[dict[str, Any]], list[str]]:
        opt = self.cfg.optimization
        points_rows, pref_rows, branch_results, notes = [], [], [], []
        for result in finals:
            if not result.job.keep_points or not result.points:
                continue
            rng = random.Random(derive_seed(result.job.seed, "probe", cond, rnd))
            wanted = "after_human" if cond == "H" else "after_explorer" if cond == "E" else None
            special = [p for p in result.points if wanted and p[wanted]]
            point = rng.choice(special or result.points)
            selected_by = ("human_turn" if cond == "H" else "explorer") if special else "uniform_sample"
            seat, legal = point["seat"], point["legal"]
            original = point["actions"][seat]
            others = [a for a in legal if a != canonical(original)]
            head: list[dict[str, Any]] = []
            if cond == "E" and table is not None:
                ctx = RarityTable.context(point["phase"], point["team"])
                sigs = sorted({action_signature(a) for a in others})
                target = table.rarest(ctx, sigs, rng)
                others = [a for a in others if action_signature(a) == target]
                head.append({"kind": "explorer_branch", "seat": seat,
                             "content": f"explorer probes rare focal response {target}",
                             "payload": {"context": ctx, "target_signature": target,
                                         "rarity_score": table.score(ctx, target)}})
            chooser = LLMSeat(self.client, self.cfg.models["player"], winner.text, winner.prompt_version_id)
            if len(others) == 1 and others[0]["type"] != "speak":
                alt = dict(others[0])
            else:
                picked = chooser.decide(point["observation"], others, derive_seed(result.job.seed, "alt", rnd),
                                        self.player.game_config)
                alt = picked.action
                head += [{**ev, "seat": seat} for ev in picked.events]
            rp_id = f"rp-{result.job.game_id}-e{point['event_index']}"
            points_rows.append({"lineage": self.lineage, "replay_point_id": rp_id,
                                "experiment_id": self.cfg.experiment_id, "trace_id": result.trace["trace_id"],
                                "game_id": result.job.game_id, "training_condition": cond,
                                "event_index": point["event_index"], "round": point["tick"], "seat": seat,
                                "selected_by": selected_by, "state_sha256": point["state_sha256"],
                                "note": f"phase={point['phase']}" + (
                                    f"; human seats via {self.cfg.human_replay.adapter}" if cond == "H" else "")})
            jobs = []
            for label, action in (("a", original), ("b", alt)):
                forced = {**point["actions"], seat: action}
                for i in range(opt.rollouts_per_branch):
                    # same focal seat and role, human seats and explorer seat as the parent game
                    jobs.append(replace(result.job, game_id=f"{result.job.game_id}-probe-{label}{i}",
                                        seed=derive_seed(result.job.seed, "rollout", i), prompt=winner,
                                        keep_points=False, start=point["snapshot"], forced=forced,
                                        parent_replay_point_id=rp_id, assign_seed=result.job.seed,
                                        head_events=head if label == "b" else []))
            try:
                rolled = self._play_all(f"probe-{cond}-run{run:02d}-round{rnd:02d}-{result.job.game_id}", jobs,
                                        table, "probe_outcomes")
            finally:
                self.counts["probe_games"] = self._count_outcomes("probe_outcomes", "probe-")
            branch_results += rolled
            n = opt.rollouts_per_branch
            rate_a = sum(r.focal_won for r in rolled[:n]) / n
            rate_b = sum(r.focal_won for r in rolled[n:]) / n
            choice = "a" if rate_a > rate_b else "b" if rate_b > rate_a else "tie"
            text_a, text_b = (json.dumps(x, sort_keys=True) for x in (original, alt))
            pref_rows.append({
                "lineage": self.lineage, "preference_id": f"pref-{rp_id}", "experiment_id": self.cfg.experiment_id,
                "training_condition": cond, "replay_point_id": rp_id,
                "option_a": {"candidate_id": f"{rp_id}-a", "kind": "action", "text": text_a},
                "option_b": {"candidate_id": f"{rp_id}-b", "kind": "action", "text": text_b},
                "choice": choice, "source": "explorer" if cond == "E" else "self_play_outcome",
                "strength": abs(rate_a - rate_b),
                "rationale": f"focal-seat win rate over {n} rollout(s) per branch (unresolved games score 0): "
                             f"a={rate_a:.3f}, b={rate_b:.3f}; "
                             f"point selected_by={selected_by}"})
            better = {"a": "the original was better", "b": "the alternative was better", "tie": "no difference"}[choice]
            notes.append(f"- {point['phase']} at tick {point['tick']} ({selected_by}): original {text_a} vs "
                         f"alternative {text_b}: {better} (win rate {rate_a:.2f} vs {rate_b:.2f}).")
        tag = f"probe-{cond}-run{run:02d}-round{rnd:02d}"
        self._records(self.data_dir / "replay_points" / f"{tag}.jsonl", ReplayPoint, points_rows)
        self._records(self.data_dir / "preferences" / f"{tag}.jsonl", Preference, pref_rows)
        self.counts["replay_points"] += len(points_rows)
        self.counts["preferences"] += len(pref_rows)
        return pref_rows, notes

    @staticmethod
    def _digest(finals: list[GameResult], notes: list[str]) -> str:
        n = len(finals)
        wins = sum(r.focal_won for r in finals)
        reasons: dict[str, int] = {}
        for r in finals:
            for key in r.outcome["metrics"]:
                if key.startswith("end_"):
                    reasons[key[4:]] = reasons.get(key[4:], 0) + 1
        unresolved = sum(not r.resolved for r in finals)
        lines = [f"Current guidance won {wins} of {n} final-stage games "
                 f"({unresolved} ended unresolved at the tick limit and count as not won).",
                 "How games ended: " + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())) + "."]
        if notes:
            lines += ["Replayed decisions (same state, two different actions, played to the end):", *notes]
        return "\n".join(lines)

    # -- optimization of one condition/run --
    def optimize(self, cond: str, run: int) -> PromptVersion:
        champion = PromptVersion("p-initial", self.cfg.initial_prompt)
        table = RarityTable() if cond == "E" else None
        feedback = "No games have been played with this guidance yet."
        for rnd in range(self.cfg.optimization.n_rounds):
            candidates = self.generate(cond, run, rnd, champion, feedback)
            self._plain("prompt_versions.jsonl", [
                {"condition": cond, "run": run, "round": rnd, "prompt_version_id": c.prompt_version_id,
                 "parent_id": c.parent_id, "sha256": c.sha256, "text": c.text, **c.meta} for c in candidates[1:]])
            champion, finals, standings = self.tournament(cond, run, rnd, candidates, table)
            self._plain("tournament.jsonl", standings)
            _, notes = self.probes(cond, run, rnd, champion, finals, table)
            feedback = self._digest(finals, notes)
            self._plain("round_feedback.jsonl", [{"condition": cond, "run": run, "round": rnd,
                                                  "champion": champion.prompt_version_id, "feedback": feedback}])
        if table is not None:
            self._plain("explorer_rarity.jsonl", [{"condition": cond, "run": run, "counts": table.counts}])
        return champion

    # -- frozen evaluation --
    def evaluate(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Each trained prompt plays ``games_per_pool`` games in every test pool. Every trained
        game is followed in the job list by its matched baseline game (same period, seed, focal
        role and seat, human seats and opponent family), so both arms are played interleaved."""
        ev = self.cfg.evaluation
        pools: dict[str, dict[str, Any]] = {}
        for pool in ev.test_pools:
            role = "heldout_opponent" if pool == "unseen_ai" else "opponent"
            pools[pool] = {
                "nonfocal_seats": (f"{self.cfg.human_replay.n_seats} human seat(s) via "
                                   f"{self.cfg.human_replay.adapter}; other seats: models.opponent"
                                   if pool == "human_present" else "all seats: models.heldout_opponent"),
                "opponent_model_role": role, "opponent_model": self.cfg.models[role].slug,
                "opponent_family": (self.cfg.opponent_families.unseen_ai if pool == "unseen_ai"
                                    else self.cfg.opponent_families.training),
                "slots": [{"index": s.index, "seed": s.seed, "focal_seat": s.focal_seat,
                           "focal_role": s.focal_role, "period": s.index // ev.period_size}
                          for s in self._slots(ev.games_per_pool, ev.base_seed, "eval", pool)]}
        frozen = {"run_id": self.run_id, "manifest_sha256": self.manifest_sha256,
                  "frozen_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                  "games_per_trained_run_per_pool": ev.games_per_pool, "test_pools": pools,
                  "baseline": "one matched baseline game per trained game, interleaved",
                  "models": {k: v.model_dump(mode="json") for k, v in self.cfg.models.items()},
                  "opponent_prompt_sha256": sha256_text(self.cfg.opponent_prompt),
                  "entries": [{"condition": e["condition"], "run": e["run"],
                               "prompt_version_id": e["prompt"].prompt_version_id,
                               "sha256": e["prompt"].sha256, "text": e["prompt"].text} for e in entries]}
        self.data_dir.mkdir(parents=True, exist_ok=True)
        path = self.data_dir / "frozen_prompts.json"
        path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        frozen = json.loads(path.read_text(encoding="utf-8"))  # evaluate exactly what is on disk
        prompts = {}
        for entry in frozen["entries"]:
            if sha256_text(entry["text"]) != entry["sha256"]:
                raise RuntimeError("frozen prompt hash mismatch")
            prompts[(entry["condition"], entry["run"])] = PromptVersion(entry["prompt_version_id"], entry["text"])
        baseline = prompts[("baseline", None)]
        rows = []
        for pool, spec in frozen["test_pools"].items():
            pool_tag = pool.replace("_", "-")
            for (cond, run), prompt in prompts.items():
                if cond == "baseline":
                    continue
                tag = f"eval-{pool_tag}-{cond}-run{run:02d}"
                jobs = []
                for slot in spec["slots"]:
                    shared = dict(env="H" if pool == "human_present" else "S", phase="evaluation", iteration=None,
                                  seed=slot["seed"], focal_seat=slot["focal_seat"], focal_role=slot["focal_role"],
                                  test_population=pool, opponent_role=spec["opponent_model_role"],
                                  period=slot["period"], match_id=f"m-{tag}-g{slot['index']}",
                                  evaluation_slot_key=evaluation_slot_key(
                                      pool, slot["seed"], slot["focal_seat"], slot["focal_role"], slot["period"]))
                    jobs.append(GameJob(game_id=f"{tag}-g{slot['index']}", condition=cond, prompt=prompt, **shared))
                    jobs.append(GameJob(game_id=f"{tag}-g{slot['index']}-baseline", condition="baseline",
                                        prompt=baseline, **shared))
                try:
                    results = self._play_all(tag, jobs)
                finally:
                    self.counts["evaluation_games"] = self._count_outcomes("outcomes", "eval-")
                trained, matched = results[0::2], results[1::2]
                row: dict[str, Any] = {"test_population": pool, "training_condition": cond, "run": run,
                                       "opponent_family": spec["opponent_family"],
                                       "prompt_version_id": prompt.prompt_version_id,
                                       "prompt_sha256": prompt.sha256, "n_games": len(trained)}
                for label, games in (("trained", trained), ("matched_baseline", matched)):
                    wins = sum(r.focal_won for r in games)
                    low, high = wilson(wins, len(games))
                    row[label] = {"n_games": len(games), "focal_wins": wins,
                                  "unresolved": sum(not r.resolved for r in games),
                                  "mean_score": wins / len(games), "wilson95": [low, high]}
                row["mean_score_difference"] = row["trained"]["mean_score"] - row["matched_baseline"]["mean_score"]
                rows.append(row)
                self.log(f"  [eval {pool} {cond} run {run}] trained {row['trained']['focal_wins']}/{len(trained)}, "
                         f"matched baseline {row['matched_baseline']['focal_wins']}/{len(matched)}")
        return rows

    def run(self) -> dict[str, Any]:
        for directory in (self.data_dir, self.trace_dir):
            if directory.exists():
                raise FileExistsError(f"{directory} already exists; a fresh run never reuses a run_id")
        self.data_dir.mkdir(parents=True)
        # the backend label is written next to the resolved config, so a run directory says which
        # backend produced it (offline_scripted or openrouter) even when no summary was written
        resolved = {**self.cfg.model_dump(mode="json"), "backend": getattr(self.client, "backend", "unknown")}
        (self.data_dir / "config.resolved.json").write_text(
            json.dumps(resolved, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        entries: list[dict[str, Any]] = [
            {"condition": "baseline", "run": None, "prompt": PromptVersion("p-initial", self.cfg.initial_prompt)}]
        status = "complete"
        error = None
        evaluation: list[dict[str, Any]] = []
        try:
            for run in range(self.cfg.n_runs):
                for cond in self.cfg.conditions:
                    self.log(f"optimizing condition {cond}, run {run}")
                    entries.append({"condition": cond, "run": run, "prompt": self.optimize(cond, run)})
            self.log("frozen evaluation")
            evaluation = self.evaluate(entries)
        except (BudgetExceeded, ModelCallError) as exc:
            status, error = "aborted", f"{type(exc).__name__}: {exc}"
        summary = {
            "run_id": self.run_id, "experiment_id": self.cfg.experiment_id, "status": status, "error": error,
            "backend": getattr(self.client, "backend", "unknown"),
            "note": ("OFFLINE SCRIPTED BACKEND: pipeline check only, these are not model results"
                     if getattr(self.client, "backend", "") != "openrouter" else
                     "observed counts from this run only"),
            "manifest_sha256": self.manifest_sha256, "conditions": self.cfg.conditions, "n_runs": self.cfg.n_runs,
            "games_per_round": self.cfg.optimization.games_per_round, "n_rounds": self.cfg.optimization.n_rounds,
            "test_pools": list(self.cfg.evaluation.test_pools),
            "games_per_trained_run_per_pool": self.cfg.evaluation.games_per_pool,
            "opponent_families": self.cfg.opponent_families.model_dump(),
            "human_adapter": self.cfg.human_replay.adapter if self.cfg.needs_human else None,
            "human_replay": None if self.human is None else {"source": self.human.source, "sha256": self.human.sha256},
            "counts": self.counts, "llm_usage": self.client.usage.as_dict(), "evaluation": evaluation,
            "data_dir": str(self.data_dir), "trace_dir": str(self.trace_dir),
        }
        (self.data_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return summary


# ---- command line -----------------------------------------------------------------------


class Refused(Exception):
    pass


def prepare(cfg: RunConfig, *, offline: bool, out: Path | None, root: Path, model: str | None = None,
            heldout_model: str | None = None, live_human: HumanSeatAdapter | None = None,
            now: datetime | None = None) -> Experiment:
    """Preflight checks, then a ready Experiment. Raises Refused with a clear reason."""
    if model or heldout_model:
        # --model replaces the training roles only; the held-out opponent keeps its own model
        slugs = {k: (heldout_model if k == "heldout_opponent" else model) or v.slug for k, v in cfg.models.items()}
        models = {k: v.model_copy(update={"slug": slugs[k]}) for k, v in cfg.models.items()}
        problem = heldout_problem(models)
        if problem:
            raise Refused(problem)
        cfg = cfg.model_copy(update={"models": models})
    human = None
    if cfg.needs_human:
        needed_by = ", ".join((["condition H"] if "H" in cfg.conditions else [])
                              + (["test pool human_present"] if "human_present" in cfg.evaluation.test_pools else []))
        adapter = cfg.human_replay.adapter
        if adapter is None:
            raise Refused(f"{needed_by} needs human seats, and human_replay.adapter is not set. Set it to "
                          "live_human (people play through a HumanSeatAdapter) or archived_replay (with "
                          "human_replay.path; recorded as a replay, never as live play)")
        if adapter == "live_human":
            if live_human is None:
                raise Refused(f"{needed_by}: human_replay.adapter is live_human, but no live HumanSeatAdapter "
                              "is connected (the command line has none; pass prepare(..., live_human=adapter)). "
                              "Archived trajectories are never substituted for live people")
        else:
            human = HumanReplayData.load(Path(cfg.human_replay.path))
            if human.source != "archived_human" and not cfg.human_replay.allow_synthetic:
                raise Refused("human replay file is a synthetic fixture; it can only be used with "
                              "human_replay.allow_synthetic: true (pipeline tests), never as human data")
    usage = Usage(cfg.execution.max_llm_calls)
    stamp = f"{(now or datetime.now(UTC)).astimezone(UTC):%Y%m%dT%H%M%SZ}-{cfg.sha256()[:8]}"
    if offline:
        if out is None or inside_repo(Path(out), root):
            raise Refused("--offline needs --out pointing outside the repository, so scripted output "
                          "can never land in the fresh data zones")
        return Experiment(cfg, ScriptedChatClient(usage), root=Path(out), run_id=f"offline-{stamp}", human=human,
                          live_human=live_human)
    placeholders = [k for k, v in cfg.models.items() if v.slug.startswith("placeholder/")]
    if placeholders:
        raise Refused(f"model slug not set for: {', '.join(placeholders)} (edit the config, or pass --model "
                      "for the training roles and --heldout-model for heldout_opponent)")
    try:
        client = OpenRouterChatClient(usage=usage)
    except MissingAPIKeyError as exc:
        raise Refused(str(exc)) from exc
    return Experiment(cfg, client, root=Path(out) if out else root, run_id=stamp, human=human,
                      live_human=live_human)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m humanplay.experiment", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd, text in (("plan", "print game and call-count estimates; no calls made"),
                      ("run", "run the experiment")):
        p = sub.add_parser(cmd, help=text)
        p.add_argument("--config", required=True)
    p.add_argument("--offline", action="store_true", help="deterministic scripted backend, no network (needs --out)")
    p.add_argument("--out", help="root for data/fresh and traces/fresh (default: repository root)")
    p.add_argument("--model", help="override the OpenRouter slug of the player, opponent and optimizer roles")
    p.add_argument("--heldout-model", help="override the OpenRouter slug of the held-out opponent (unseen_ai pool)")
    args = parser.parse_args(argv)
    cfg = load_config(Path(args.config))
    if args.command == "plan":
        opt = cfg.optimization
        per_cell = opt.n_rounds * opt.games_per_round
        probes = opt.n_rounds * opt.probes_per_round * 2 * opt.rollouts_per_branch
        cells = len(cfg.conditions) * cfg.n_runs
        ev = cfg.evaluation
        # per trained run and pool: games_per_pool trained games + as many matched baseline games
        eval_games = cells * len(ev.test_pools) * 2 * ev.games_per_pool
        print(json.dumps({
            "config_sha256": cfg.sha256(), "conditions": cfg.conditions, "n_runs": cfg.n_runs,
            "stages": [[s.candidates, s.games] for s in opt.stages], "games_per_round": opt.games_per_round,
            "rounds_per_run": opt.n_rounds, "optimization_games_per_condition_run": per_cell,
            "probe_games_per_condition_run": probes, "focal_seats_per_game": 1,
            "focal_roles": cfg.focal_roles, "test_pools": ev.test_pools,
            "evaluation_games_per_trained_run_per_pool": ev.games_per_pool,
            "matched_baseline_games_per_trained_run_per_pool": ev.games_per_pool,
            "evaluation_games": eval_games, "total_games": cells * (per_cell + probes) + eval_games,
            "max_llm_calls": cfg.execution.max_llm_calls}, indent=2))
        return 0
    try:
        experiment = prepare(cfg, offline=args.offline, out=Path(args.out) if args.out else None,
                             root=repo_root(), model=args.model, heldout_model=args.heldout_model)
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    summary = experiment.run()
    print(json.dumps({k: summary[k] for k in ("run_id", "status", "error", "backend", "note", "counts",
                                              "test_pools", "human_adapter", "llm_usage", "evaluation",
                                              "data_dir", "trace_dir")}, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
