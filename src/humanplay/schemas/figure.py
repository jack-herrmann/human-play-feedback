"""Figure specifications: structured, renderer-independent descriptions of a figure.

A FigureSpec is data about a figure (axes, series, points, intervals). It is never an
image and this package contains no plotting code.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from humanplay.schemas.common import SCHEMA_VERSION, Condition, Identifier, NonEmptyStr, StrictModel

EvidenceScope = Literal[
    "paper_result_spec",
    "illustrative_examples",
    "fresh_experiment",
    "archived_analysis",
]


class XAxis(StrictModel):
    label: NonEmptyStr
    kind: Literal["categorical", "numeric"]
    categories: list[NonEmptyStr] | None = None

    @model_validator(mode="after")
    def _categories_rule(self) -> "XAxis":
        if (self.kind == "categorical") != (self.categories is not None):
            raise ValueError("categories are required for, and only for, a categorical x axis")
        if self.categories is not None and len(set(self.categories)) != len(self.categories):
            raise ValueError("categories must be unique")
        return self


class YAxis(StrictModel):
    label: NonEmptyStr
    unit: Literal["rate", "count", "score", "other"]
    lower: float | None = None
    upper: float | None = None


class Point(StrictModel):
    x: str | float
    y: float
    ci_low: float | None = None
    ci_high: float | None = None
    n: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _interval_rule(self) -> "Point":
        if (self.ci_low is None) != (self.ci_high is None):
            raise ValueError("ci_low and ci_high must be given together")
        if self.ci_low is not None and not (self.ci_low <= self.y <= self.ci_high):
            raise ValueError("the interval must contain y")
        return self


class Series(StrictModel):
    series_id: Identifier
    label: NonEmptyStr
    condition: Condition | None = None
    points: list[Point] = Field(min_length=1)


class FigureBody(StrictModel):
    """Everything about a figure except where its numbers come from."""

    figure_id: Identifier
    title: NonEmptyStr
    kind: Literal["bar", "grouped_bar", "line", "scatter", "table"]
    x: XAxis
    y: YAxis
    series: list[Series] = Field(min_length=1)
    caption: str = ""
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _figure_rules(self) -> "FigureBody":
        ids = [series.series_id for series in self.series]
        if len(set(ids)) != len(ids):
            raise ValueError("series_id values must be unique")
        for series in self.series:
            xs = [point.x for point in series.points]
            if len(set(xs)) != len(xs):
                raise ValueError(f"series {series.series_id}: duplicate x values")
            for point in series.points:
                if self.x.kind == "categorical":
                    if point.x not in (self.x.categories or []):
                        raise ValueError(f"series {series.series_id}: x={point.x!r} is not a category")
                elif isinstance(point.x, str):
                    raise ValueError(f"series {series.series_id}: numeric x axis needs numeric x")
                values = [v for v in (point.y, point.ci_low, point.ci_high) if v is not None]
                if self.y.unit == "rate" and any(not 0.0 <= v <= 1.0 for v in values):
                    raise ValueError(f"series {series.series_id}: rates must lie in [0, 1]")
                if self.y.unit == "count" and any(v < 0 for v in values):
                    raise ValueError(f"series {series.series_id}: counts must be >= 0")
        return self


class FigureSpec(FigureBody):
    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    evidence_scope: EvidenceScope = Field(
        description="What the numbers in this spec are: stated once, carried everywhere"
    )
    source_refs: list[NonEmptyStr] = Field(
        min_length=1, description="Input files or spec ids the numbers were read from"
    )


class PaperResultSpec(StrictModel):
    """Input of the paper-result-spec mode: the figures as specified by the paper."""

    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    spec_id: Identifier
    title: NonEmptyStr
    expected_conditions: list[Condition] = Field(min_length=1)
    figures: list[FigureBody] = Field(min_length=1)
