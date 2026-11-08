"""Manifest-route OpenRouter runner: settings, preflight checks and stubs. No network calls.

The executable runner and its OpenRouter client are ``humanplay.experiment`` and
``humanplay.models.OpenRouterChatClient``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from humanplay.config import ResolvedExperiment
from humanplay.runner.interface import (
    ChatRequest,
    ChatResponse,
    EngineNotImplementedError,
    FreshRunner,
    GameEngine,
    HumanSeatAdapter,
    PreflightError,
    RunPlan,
)

API_KEY_ENV = "OPENROUTER_API_KEY"
BASE_URL_ENV = "OPENROUTER_BASE_URL"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class OpenRouterSettings:
    base_url: str = DEFAULT_BASE_URL
    api_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls) -> "OpenRouterSettings":
        return cls(
            base_url=os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL,
            api_key=os.environ.get(API_KEY_ENV) or None,
        )


class OpenRouterClient:
    """Manifest-route ChatClient stub. The working client is ``humanplay.models.OpenRouterChatClient``."""

    def __init__(self, settings: OpenRouterSettings) -> None:
        self.settings = settings

    def complete(self, request: ChatRequest) -> ChatResponse:
        raise EngineNotImplementedError("the manifest route makes no model calls; use humanplay.models.OpenRouterChatClient")


class OpenRouterRunner(FreshRunner):
    def __init__(self, settings: OpenRouterSettings | None = None) -> None:
        self.settings = settings or OpenRouterSettings.from_env()

    def run_dirs(self, plan: RunPlan, root: Path) -> tuple[Path, Path]:
        return root / "data" / "fresh" / plan.run_id, root / "traces" / "fresh" / plan.run_id

    def preflight(
        self,
        experiment: ResolvedExperiment,
        plan: RunPlan,
        *,
        root: Path,
        human: HumanSeatAdapter | None = None,
    ) -> None:
        problems = []
        if experiment.manifest.spec_status != "paper_spec":
            problems.append("manifest spec_status is 'placeholder'; enter the paper's design first")
        if plan.manifest_sha256 != experiment.manifest_sha256:
            problems.append("plan was built from a different manifest")
        if not self.settings.api_key:
            problems.append(f"{API_KEY_ENV} is not set")
        if plan.requires_human and human is None:
            problems.append("condition H needs a HumanSeatAdapter")
        for directory in self.run_dirs(plan, root):
            if directory.exists():
                problems.append(f"{directory} already exists; a fresh run never reuses a run_id")
        if problems:
            raise PreflightError("; ".join(problems))

    def run(
        self,
        experiment: ResolvedExperiment,
        plan: RunPlan,
        *,
        root: Path,
        engine: GameEngine | None = None,
        human: HumanSeatAdapter | None = None,
    ) -> Path:
        self.preflight(experiment, plan, root=root, human=human)
        raise EngineNotImplementedError(
            "the manifest route is not wired to the game engine; "
            "run `humanplay run fresh --config experiments/runner/<name>.yaml` instead"
        )
