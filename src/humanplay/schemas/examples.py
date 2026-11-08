"""Output of the balanced illustrative-example mode."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from humanplay.schemas.common import SCHEMA_VERSION, Condition, Identifier, Lineage, StrictModel

ILLUSTRATIVE_DISCLAIMER = (
    "Balanced illustrative examples. Cells are filled to an equal size by design, so "
    "counts, proportions and comparisons across cells carry no information about the "
    "underlying population of games. Not for population inference."
)


class ExampleCell(StrictModel):
    condition: Condition
    focal_won: bool
    requested: int = Field(ge=1)
    selected: int = Field(ge=0)


class Example(StrictModel):
    game_id: Identifier
    trace_id: Identifier
    condition: Condition
    focal_won: bool
    lineage: Lineage


class ExampleSet(StrictModel):
    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    inference_scope: Literal["illustrative_only"] = "illustrative_only"
    disclaimer: Literal[
        "Balanced illustrative examples. Cells are filled to an equal size by design, so "
        "counts, proportions and comparisons across cells carry no information about the "
        "underlying population of games. Not for population inference."
    ] = ILLUSTRATIVE_DISCLAIMER
    per_cell: int = Field(ge=1)
    seed: int = Field(ge=0)
    source_refs: list[str] = Field(min_length=1)
    cells: list[ExampleCell]
    examples: list[Example]
