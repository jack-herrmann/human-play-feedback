"""Shared building blocks for every record type."""

from __future__ import annotations

from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

SCHEMA_VERSION = "0.1.0"

Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]


class StrictModel(BaseModel):
    """Base model: unknown keys are errors and instances are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Condition(StrEnum):
    """Experimental conditions.

    H         human-present play feeds the prompt optimizer
    S         AI-only self-play feeds the prompt optimizer
    E         explorer-guided self-play feeds the prompt optimizer
    baseline  the unoptimized starting prompt (no optimization loop)
    """

    H = "H"
    S = "S"
    E = "E"
    BASELINE = "baseline"


TestPopulation = Literal["human_present", "unseen_ai"]
"""Frozen-evaluation test pool. Independent of the training condition: a prompt trained in
any condition (or the baseline) is tested in both pools.

human_present  the test game has human-controlled seats
unseen_ai      every seat is a model, and the nonfocal seats use a held-out opponent family
               that never appeared during training
"""

HumanAdapter = Literal["live_human", "archived_replay"]
"""How human-controlled seats were driven: people playing live, or archived human
decisions replayed by the runner. A replay is never recorded as live play."""


def training_condition_field() -> "Condition":
    """Field for the arm a prompt was trained in. Reads the legacy key ``condition`` too."""
    return Field(validation_alias=AliasChoices("training_condition", "condition"),
                 description="Arm whose optimization produced the prompt (H, S, E) or baseline")


class Phase(StrEnum):
    OPTIMIZATION = "optimization"
    EVALUATION = "evaluation"


class DataOrigin(StrEnum):
    """Where a record came from. The two values never share a storage zone."""

    FRESH = "fresh"
    ARCHIVED = "archived"


class ArchiveRef(StrictModel):
    """Pointer into the external research archive (never an absolute path)."""

    archive_id: Identifier
    relative_path: NonEmptyStr
    sha256: Sha256 | None = None

    @field_validator("relative_path")
    @classmethod
    def _relative_only(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value:
            raise ValueError("relative_path must be a POSIX path inside the archive root")
        return value


class Lineage(StrictModel):
    """Origin tag carried by every data record.

    fresh    -> produced by a runner in this repository: run_id and manifest_sha256 required
    archived -> imported from the external archive: archive_ref required
    """

    origin: DataOrigin
    run_id: Identifier | None = None
    manifest_sha256: Sha256 | None = None
    archive_ref: ArchiveRef | None = None

    @model_validator(mode="after")
    def _origin_fields(self) -> "Lineage":
        if self.origin is DataOrigin.FRESH:
            if self.run_id is None or self.manifest_sha256 is None:
                raise ValueError("fresh records require run_id and manifest_sha256")
            if self.archive_ref is not None:
                raise ValueError("fresh records must not carry archive_ref")
        else:
            if self.archive_ref is None:
                raise ValueError("archived records require archive_ref")
            if self.run_id is not None or self.manifest_sha256 is not None:
                raise ValueError("archived records must not carry run_id or manifest_sha256")
        return self


class Record(StrictModel):
    """Base for every persisted data record."""

    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    lineage: Lineage


Seat = Annotated[int, Field(ge=0)]


def evaluation_slot_key(test_population: str, seed: int, focal_seat: int, focal_role: str,
                        block: int | None) -> str:
    """Key of one frozen-evaluation slot, shared by every arm (and every run) that plays it.

    A slot is (test pool, engine seed, focal seat, focal role, matching block); the matching
    block is the evaluation period. Games of H, S, E and the baseline on the same slot carry
    the same key, so the bootstrap resamples them together. It is not ``match_id``, which
    pairs one trained game with its own baseline game.
    """
    period = "na" if block is None else str(block)
    return f"slot-{test_population}-s{seed}-seat{focal_seat}-{focal_role}-b{period}"
