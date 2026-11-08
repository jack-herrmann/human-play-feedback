"""Post-freeze preferences: raters compare frozen H / S / E champions."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, model_validator

from humanplay.schemas.common import Identifier, Record

FrozenCondition = Literal["H", "S", "E"]


class PostFreezePreference(Record):
    """One post-freeze comparison: a rater saw two frozen champions and chose one or skipped.

    ``exposure_order`` lists the two conditions in the order they were shown. ``choice`` is
    the preferred condition; a skipped comparison has ``skipped = true`` and no choice.
    ``ratings`` are paired: when present they hold one rating for each exposed condition.
    These records are separate from ``Preference``, which drives prompt optimization.
    """

    preference_id: Identifier
    experiment_id: Identifier
    annotator_id: Identifier = Field(description="Pseudonymous rater id")
    context_id: Identifier | None = Field(default=None, description="Replay context shown, if any")
    exposure_order: tuple[FrozenCondition, FrozenCondition] = Field(
        description="The two conditions compared, in the order they were shown")
    choice: FrozenCondition | None = None
    skipped: bool = False
    ratings: dict[FrozenCondition, float] | None = Field(
        default=None, description="Paired ratings: one per exposed condition")

    @model_validator(mode="after")
    def _post_freeze_rules(self) -> "PostFreezePreference":
        if self.exposure_order[0] == self.exposure_order[1]:
            raise ValueError("exposure_order must name two different conditions")
        if self.skipped != (self.choice is None):
            raise ValueError("skipped must be true exactly when choice is missing")
        if self.choice is not None and self.choice not in self.exposure_order:
            raise ValueError("choice must be one of the exposed conditions")
        if self.ratings is not None:
            if set(self.ratings) != set(self.exposure_order):
                raise ValueError("ratings are paired: one rating for each exposed condition")
            if not all(math.isfinite(value) for value in self.ratings.values()):
                raise ValueError("ratings must be finite")
        return self
