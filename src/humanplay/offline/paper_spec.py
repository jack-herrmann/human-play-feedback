"""Offline mode 2: paper-result-spec validation.

Input:  a PaperResultSpec file (YAML/JSON) describing the paper's figures as data.
Output: one FigureSpec JSON per figure, stamped ``evidence_scope = "paper_result_spec"``,
        plus a validation report. No image is produced and no plotting library is used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from humanplay.io import dump_json, load_structured
from humanplay.schemas.common import StrictModel
from humanplay.schemas.figure import FigureSpec, PaperResultSpec


class Issue(StrictModel):
    level: Literal["error", "warning"]
    figure_id: str | None = None
    message: str


class PaperSpecReport(StrictModel):
    spec_id: str | None
    source_ref: str
    ok: bool
    n_figures: int
    issues: list[Issue]
    figure_files: list[str]


def check_spec(spec: PaperResultSpec) -> list[Issue]:
    """Cross-figure checks that the per-record schema cannot express."""
    issues: list[Issue] = []
    ids = [figure.figure_id for figure in spec.figures]
    for figure_id in sorted({i for i in ids if ids.count(i) > 1}):
        issues.append(Issue(level="error", figure_id=figure_id, message="duplicate figure_id"))
    expected = set(spec.expected_conditions)
    for figure in spec.figures:
        present = {series.condition for series in figure.series if series.condition is not None}
        if present:
            missing = sorted(c.value for c in expected - present)
            extra = sorted(c.value for c in present - expected)
            if missing:
                issues.append(
                    Issue(
                        level="error",
                        figure_id=figure.figure_id,
                        message=f"no series for expected condition(s): {', '.join(missing)}",
                    )
                )
            if extra:
                issues.append(
                    Issue(
                        level="error",
                        figure_id=figure.figure_id,
                        message=f"series for condition(s) not in expected_conditions: {', '.join(extra)}",
                    )
                )
        for series in figure.series:
            where = f"series {series.series_id}"
            if figure.x.categories is not None:
                absent = [c for c in figure.x.categories if c not in {p.x for p in series.points}]
                if absent:
                    issues.append(
                        Issue(
                            level="warning",
                            figure_id=figure.figure_id,
                            message=f"{where}: no point for categories {absent}",
                        )
                    )
            if any(point.n is None for point in series.points):
                issues.append(
                    Issue(level="warning", figure_id=figure.figure_id, message=f"{where}: n missing")
                )
            if figure.kind != "table" and any(point.ci_low is None for point in series.points):
                issues.append(
                    Issue(
                        level="warning",
                        figure_id=figure.figure_id,
                        message=f"{where}: uncertainty interval missing",
                    )
                )
    return issues


def to_figure_specs(spec: PaperResultSpec, source_ref: str) -> list[FigureSpec]:
    return [
        FigureSpec(
            **figure.model_dump(),
            evidence_scope="paper_result_spec",
            source_refs=[f"{source_ref}#{spec.spec_id}"],
        )
        for figure in spec.figures
    ]


def run(spec_path: Path, out_dir: Path) -> PaperSpecReport:
    """Validate a spec file; on success write ``<figure_id>.figure.json`` files and a report."""
    spec_path, out_dir = Path(spec_path), Path(out_dir)
    source_ref = spec_path.name
    try:
        spec = PaperResultSpec.model_validate(load_structured(spec_path))
    except ValidationError as error:
        issues = [
            Issue(level="error", message=f"{'.'.join(map(str, e['loc']))}: {e['msg']}")
            for e in error.errors()
        ]
        return PaperSpecReport(
            spec_id=None, source_ref=source_ref, ok=False, n_figures=0, issues=issues, figure_files=[]
        )
    issues = check_spec(spec)
    ok = not any(issue.level == "error" for issue in issues)
    files: list[str] = []
    if ok:
        out_dir.mkdir(parents=True, exist_ok=True)
        for figure in to_figure_specs(spec, source_ref):
            path = out_dir / f"{figure.figure_id}.figure.json"
            path.write_text(dump_json(figure), encoding="utf-8")
            files.append(path.name)
    report = PaperSpecReport(
        spec_id=spec.spec_id,
        source_ref=source_ref,
        ok=ok,
        n_figures=len(spec.figures),
        issues=issues,
        figure_files=files,
    )
    if ok:
        (out_dir / f"{spec.spec_id}.report.json").write_text(dump_json(report), encoding="utf-8")
    return report
