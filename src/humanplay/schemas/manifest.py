"""Experiment manifest: the config that fully determines a fresh run."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from humanplay.schemas.common import SCHEMA_VERSION, Condition, Identifier, NonEmptyStr, StrictModel

FeedbackSource = Literal["human_play", "self_play", "explorer_self_play"]

_FEEDBACK_FOR: dict[Condition, str] = {
    Condition.H: "human_play",
    Condition.S: "self_play",
    Condition.E: "explorer_self_play",
}

LLMRole = Literal["player", "opponent", "optimizer", "explorer"]


class RoleSpec(StrictModel):
    name: Identifier
    team: Identifier
    count: int = Field(ge=1)


class GameSpec(StrictModel):
    game_id: Identifier
    n_players: int = Field(ge=3)
    roles: list[RoleSpec] = Field(min_length=2)
    max_rounds: int = Field(ge=1)
    focal_team: Identifier = Field(description="Team whose prompt is being optimized")

    @model_validator(mode="after")
    def _consistent(self) -> "GameSpec":
        if sum(role.count for role in self.roles) != self.n_players:
            raise ValueError("role counts must sum to n_players")
        if len({role.name for role in self.roles}) != len(self.roles):
            raise ValueError("role names must be unique")
        teams = {role.team for role in self.roles}
        if len(teams) < 2:
            raise ValueError("a social-deduction game needs at least two teams")
        if self.focal_team not in teams:
            raise ValueError("focal_team must be one of the role teams")
        return self


class OptimizationSpec(StrictModel):
    feedback_source: FeedbackSource
    n_iterations: int = Field(ge=1)
    games_per_iteration: int = Field(ge=1)


class ExplorerSpec(StrictModel):
    strategy: NonEmptyStr
    replay_points_per_game: int = Field(ge=1)
    branches_per_replay_point: int = Field(ge=2)


class ConditionSpec(StrictModel):
    condition: Condition
    label: NonEmptyStr
    human_seats: int = Field(default=0, ge=0)
    optimization: OptimizationSpec | None = None
    explorer: ExplorerSpec | None = None

    @property
    def requires_human(self) -> bool:
        return self.human_seats > 0

    @model_validator(mode="after")
    def _condition_rules(self) -> "ConditionSpec":
        cond = self.condition
        if cond is Condition.BASELINE:
            if self.optimization is not None:
                raise ValueError("baseline has no optimization loop")
        else:
            if self.optimization is None:
                raise ValueError(f"condition {cond.value} requires an optimization spec")
            expected = _FEEDBACK_FOR[cond]
            if self.optimization.feedback_source != expected:
                raise ValueError(f"condition {cond.value} requires feedback_source={expected!r}")
        if (cond is Condition.H) != (self.human_seats > 0):
            raise ValueError("human_seats must be >= 1 for H and 0 for every other condition")
        if (cond is Condition.E) != (self.explorer is not None):
            raise ValueError("explorer spec is required for E and forbidden elsewhere")
        return self


class EvaluationSpec(StrictModel):
    n_games_per_condition: int = Field(ge=1)
    base_seed: int = Field(ge=0)
    paired_seeds: bool = Field(
        default=True,
        description="Use the same evaluation seeds for every condition",
    )


class ExperimentManifest(StrictModel):
    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    experiment_id: Identifier
    title: NonEmptyStr
    description: str = ""
    spec_status: Literal["placeholder", "paper_spec"] = Field(
        description=(
            "'placeholder' until every design parameter has been entered from the paper's "
            "reported experimental design; fresh runs refuse placeholder manifests."
        )
    )
    game: GameSpec
    conditions: list[ConditionSpec] = Field(min_length=1)
    evaluation: EvaluationSpec
    llms: dict[LLMRole, Identifier] = Field(
        description="role -> model config id (file experiments/models/<id>.yaml)"
    )
    initial_prompt_file: NonEmptyStr = Field(
        description="Path, relative to the manifest, of the starting (baseline) prompt"
    )

    @model_validator(mode="after")
    def _manifest_rules(self) -> "ExperimentManifest":
        seen = [spec.condition for spec in self.conditions]
        if len(set(seen)) != len(seen):
            raise ValueError("each condition may appear at most once")
        for role in ("player", "opponent"):
            if role not in self.llms:
                raise ValueError(f"llms must define the {role!r} role")
        if any(spec.optimization for spec in self.conditions) and "optimizer" not in self.llms:
            raise ValueError("llms must define 'optimizer' when any condition optimizes")
        if Condition.E in seen and "explorer" not in self.llms:
            raise ValueError("llms must define 'explorer' when condition E is present")
        for spec in self.conditions:
            if spec.human_seats >= self.game.n_players:
                raise ValueError("human_seats must leave at least one model-controlled seat")
        return self

    def condition(self, condition: Condition) -> ConditionSpec:
        for spec in self.conditions:
            if spec.condition is condition:
                return spec
        raise KeyError(condition)
