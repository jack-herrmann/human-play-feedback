"""Contracts between the runner, the game engine, the model client and human seats.

Nothing here talks to the network. A fresh run is:

    manifest --build_plan--> RunPlan --FreshRunner.run--> traces/fresh/<run_id>/
                                                          data/fresh/<run_id>/

The runner owns orchestration and storage, the GameEngine owns game rules, the
ChatClient owns model calls, and a HumanSeatAdapter supplies human moves in condition H.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field

from humanplay.config import ResolvedExperiment
from humanplay.schemas.common import Condition, Identifier, Phase, Sha256, StrictModel
from humanplay.schemas.llm import LLMConfig
from humanplay.schemas.manifest import GameSpec
from humanplay.schemas.outcome import GameOutcome
from humanplay.schemas.trace import Trace


class EngineNotImplementedError(NotImplementedError):
    """Raised by every code path that would need the game engine or a model call."""


class PreflightError(Exception):
    """A fresh run was refused before any game started."""


# --- model calls -----------------------------------------------------------------


class ChatMessage(StrictModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(StrictModel):
    llm: LLMConfig
    messages: list[ChatMessage] = Field(min_length=1)
    seed: int | None = None
    tags: dict[str, str] = Field(default_factory=dict)


class ChatResponse(StrictModel):
    content: str
    response_id: str | None = None
    served_slug: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None


@runtime_checkable
class ChatClient(Protocol):
    def complete(self, request: ChatRequest) -> ChatResponse: ...


# --- one game --------------------------------------------------------------------


class GameRequest(StrictModel):
    run_id: Identifier
    manifest_sha256: Sha256
    experiment_id: Identifier
    game_id: Identifier
    condition: Condition
    phase: Phase
    iteration: int | None = None
    seed: int
    game: GameSpec
    focal_prompt: str
    prompt_version_id: Identifier
    human_seats: int = 0
    parent_replay_point_id: Identifier | None = None


class GameResult(StrictModel):
    trace: Trace
    outcome: GameOutcome


@runtime_checkable
class HumanSeatAdapter(Protocol):
    """Source of human moves for condition H (terminal, web UI, ...)."""

    def act(self, game_id: str, seat: int, observation: str) -> str: ...


@runtime_checkable
class GameEngine(Protocol):
    """Plays one game (manifest-route seam; the working engine is ``humanplay.engine``)."""

    def play(
        self,
        request: GameRequest,
        *,
        llms: dict[str, LLMConfig],
        client: ChatClient,
        human: HumanSeatAdapter | None = None,
    ) -> GameResult: ...


# --- run planning ----------------------------------------------------------------


class ConditionPlan(StrictModel):
    condition: Condition
    human_seats: int
    optimization_iterations: int
    optimization_games: int
    explorer_branch_games: int
    evaluation_seeds: list[int]


class RunPlan(StrictModel):
    run_id: Identifier
    experiment_id: Identifier
    manifest_sha256: Sha256
    created_utc: str
    spec_status: Literal["placeholder", "paper_spec"]
    conditions: list[ConditionPlan]
    requires_human: bool
    total_games: int


def build_plan(experiment: ResolvedExperiment, *, now: datetime | None = None) -> RunPlan:
    """Deterministically expand a manifest into the games a fresh run would play."""
    manifest = experiment.manifest
    now = now or datetime.now(UTC)
    n_eval = manifest.evaluation.n_games_per_condition
    plans = []
    for position, spec in enumerate(manifest.conditions):
        offset = 0 if manifest.evaluation.paired_seeds else position * n_eval
        seeds = [manifest.evaluation.base_seed + offset + i for i in range(n_eval)]
        opt = spec.optimization
        opt_games = opt.n_iterations * opt.games_per_iteration if opt else 0
        branches = (
            opt_games * spec.explorer.replay_points_per_game * spec.explorer.branches_per_replay_point
            if spec.explorer
            else 0
        )
        plans.append(
            ConditionPlan(
                condition=spec.condition,
                human_seats=spec.human_seats,
                optimization_iterations=opt.n_iterations if opt else 0,
                optimization_games=opt_games,
                explorer_branch_games=branches,
                evaluation_seeds=seeds,
            )
        )
    return RunPlan(
        run_id=f"{now.astimezone(UTC):%Y%m%dT%H%M%SZ}-{experiment.manifest_sha256[:8]}",
        experiment_id=manifest.experiment_id,
        manifest_sha256=experiment.manifest_sha256,
        created_utc=now.astimezone(UTC).isoformat(timespec="seconds"),
        spec_status=manifest.spec_status,
        conditions=plans,
        requires_human=any(plan.human_seats for plan in plans),
        total_games=sum(
            p.optimization_games + p.explorer_branch_games + len(p.evaluation_seeds) for p in plans
        ),
    )


class FreshRunner(ABC):
    """Orchestrates a fresh experiment and is the only writer of the fresh zones."""

    @abstractmethod
    def preflight(
        self,
        experiment: ResolvedExperiment,
        plan: RunPlan,
        *,
        root: Path,
        human: HumanSeatAdapter | None = None,
    ) -> None:
        """Raise PreflightError if the run must not start."""

    @abstractmethod
    def run(
        self,
        experiment: ResolvedExperiment,
        plan: RunPlan,
        *,
        root: Path,
        engine: GameEngine,
        human: HumanSeatAdapter | None = None,
    ) -> Path:
        """Play every planned game; return the run's data directory."""
