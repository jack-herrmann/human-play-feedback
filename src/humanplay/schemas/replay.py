"""Replay points: decision states from which a game can be re-played."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from humanplay.schemas.common import Condition, Identifier, Record, Seat, Sha256, training_condition_field
from humanplay.schemas.trace import ResponseVariant


class ReplayPoint(Record):
    replay_point_id: Identifier
    experiment_id: Identifier
    trace_id: Identifier
    game_id: Identifier
    training_condition: Condition = training_condition_field()
    event_index: int = Field(ge=0, description="Index of the trace event the replay resumes before")
    round: int = Field(ge=0)
    seat: Seat = Field(description="Seat that decides at this point")
    selected_by: Literal["human_turn", "explorer", "uniform_sample", "heuristic"]
    state_sha256: Sha256 = Field(description="Hash of the serialized game state at this point")
    context_id: Identifier | None = Field(
        default=None, description="Replay context id shared by the branches replayed from this point")
    response_variants: list[ResponseVariant] = Field(
        default_factory=list, description="Controlled response variants replayed from this point")
    note: str | None = None

    @property
    def condition(self) -> Condition:
        """Legacy name of ``training_condition``."""
        return self.training_condition

    @model_validator(mode="after")
    def _selector_rules(self) -> "ReplayPoint":
        if self.response_variants and self.context_id is None:
            raise ValueError("response_variants require context_id")
        if len(set(self.response_variants)) != len(self.response_variants):
            raise ValueError("response_variants must be distinct")
        if self.selected_by == "human_turn" and self.condition is not Condition.H:
            raise ValueError("selected_by='human_turn' is only valid in condition H")
        if self.selected_by == "explorer" and self.condition is not Condition.E:
            raise ValueError("selected_by='explorer' is only valid in condition E")
        return self
