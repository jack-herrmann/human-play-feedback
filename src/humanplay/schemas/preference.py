"""Preferences: pairwise comparisons that drive prompt optimization."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from humanplay.schemas.common import Condition, Identifier, Record, StrictModel, training_condition_field


class Candidate(StrictModel):
    candidate_id: Identifier
    kind: Literal["action", "message", "trajectory", "prompt_version"]
    text: str | None = None
    ref: Identifier | None = Field(
        default=None, description="trace_id or prompt_version_id, depending on kind"
    )

    @model_validator(mode="after")
    def _has_content(self) -> "Candidate":
        if self.text is None and self.ref is None:
            raise ValueError("a candidate needs text or ref")
        return self


class Preference(Record):
    preference_id: Identifier
    experiment_id: Identifier
    training_condition: Condition = training_condition_field()
    replay_point_id: Identifier | None = None
    option_a: Candidate
    option_b: Candidate
    choice: Literal["a", "b", "tie"]
    source: Literal["human", "explorer", "self_play_outcome", "llm_judge"]
    annotator_id: Identifier | None = None
    strength: float | None = Field(default=None, ge=0.0, le=1.0)
    rationale: str | None = None

    @property
    def condition(self) -> Condition:
        """Legacy name of ``training_condition``."""
        return self.training_condition

    @model_validator(mode="after")
    def _preference_rules(self) -> "Preference":
        if self.option_a.candidate_id == self.option_b.candidate_id:
            raise ValueError("option_a and option_b must be different candidates")
        if self.option_a.kind != self.option_b.kind:
            raise ValueError("both options must be the same kind")
        if self.condition is Condition.BASELINE:
            raise ValueError("baseline collects no preferences")
        if self.source == "human" and self.condition is not Condition.H:
            raise ValueError("source='human' is only valid in condition H")
        if self.source == "explorer" and self.condition is not Condition.E:
            raise ValueError("source='explorer' is only valid in condition E")
        if self.source == "human" and self.annotator_id is None:
            raise ValueError("human preferences require a (pseudonymous) annotator_id")
        return self
