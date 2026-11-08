"""Player-experience observations: enjoyment ratings, quits and returns of human participants."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, model_validator

from humanplay.schemas.common import Condition, Identifier, Record, training_condition_field

ExperienceKind = Literal["enjoyment", "quit", "return"]
EXPERIENCE_KINDS: tuple[ExperienceKind, ...] = ("enjoyment", "quit", "return")


class ExperienceObservation(Record):
    """One observation of one participant.

    enjoyment  ``value`` is the participant's enjoyment rating (a finite score)
    quit       ``value`` is 1 when the participant quit before the session's scheduled end, else 0
    return     ``value`` is 1 when the participant came back for a later session, else 0

    ``training_condition`` is the arm whose prompt the participant played with. A missing
    observation is a missing record: it is never entered as 0.
    """

    observation_id: Identifier
    experiment_id: Identifier
    participant_id: Identifier = Field(description="Pseudonymous participant id")
    training_condition: Condition = training_condition_field()
    kind: ExperienceKind
    value: float
    session_id: Identifier | None = None
    game_id: Identifier | None = None

    @property
    def condition(self) -> Condition:
        return self.training_condition

    @model_validator(mode="after")
    def _experience_rules(self) -> "ExperienceObservation":
        if not math.isfinite(self.value):
            raise ValueError("value must be finite")
        if self.kind in ("quit", "return") and self.value not in (0.0, 1.0):
            raise ValueError(f"a {self.kind} observation is 0 or 1")
        if self.training_condition is Condition.BASELINE:
            raise ValueError("experience observations belong to a trained arm (H, S or E)")
        return self
