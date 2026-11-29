import json

import pytest
import yaml

from conftest import archived_lineage, outcome_dict
from humanplay.io import write_jsonl
from humanplay.offline import illustrative, paper_spec
from humanplay.schemas import ILLUSTRATIVE_DISCLAIMER, ExampleSet, FigureSpec, GameOutcome


def pool(wins=6, losses=3, conditions=("S", "E"), lineage=None):
    records = []
    for condition in conditions:
        for i in range(wins):
            records.append(outcome_dict(f"{condition}-w{i}", condition, True, lineage))
        for i in range(losses):
            records.append(outcome_dict(f"{condition}-l{i}", condition, False, lineage))
    return [GameOutcome.model_validate(r) for r in records]


def test_balanced_selection_is_equal_per_cell_and_deterministic():
    kwargs = dict(per_cell=2, seed=3, source_refs=["x.jsonl"])
    first = illustrative.select_balanced(pool(), **kwargs)
    again = illustrative.select_balanced(list(reversed(pool())), **kwargs)
    assert first == again
    assert [(c.condition, c.focal_won, c.selected) for c in first.cells] == [
        ("E", True, 2), ("E", False, 2), ("S", True, 2), ("S", False, 2),
    ]
    assert len(first.examples) == 8
    assert first != illustrative.select_balanced(pool(), per_cell=2, seed=4, source_refs=["x.jsonl"])


def test_output_is_labelled_illustrative_only_and_has_no_statistics():
    result = illustrative.select_balanced(pool(), per_cell=1, seed=0, source_refs=["x.jsonl"])
    dumped = result.model_dump(mode="json")
    assert dumped["inference_scope"] == "illustrative_only"
    assert dumped["disclaimer"] == ILLUSTRATIVE_DISCLAIMER
    assert "Not for population inference" in ILLUSTRATIVE_DISCLAIMER
    assert set(dumped) == {
        "schema_version", "inference_scope", "disclaimer", "per_cell", "seed",
        "source_refs", "cells", "examples",
    }
    assert set(dumped["cells"][0]) == {"condition", "focal_won", "requested", "selected"}
    with pytest.raises(ValueError):
        ExampleSet.model_validate({**dumped, "inference_scope": "population"})


def test_shortfall_and_mixed_origin_are_refused():
    with pytest.raises(illustrative.ShortfallError, match="S/loss"):
        illustrative.select_balanced(pool(losses=1), per_cell=2, seed=0, source_refs=["x"])
    relaxed = illustrative.select_balanced(
        pool(losses=1), per_cell=2, seed=0, source_refs=["x"], allow_shortfall=True
    )
    assert {c.selected for c in relaxed.cells} == {1, 2}
    mixed = pool(conditions=("S",)) + pool(conditions=("E",), lineage=archived_lineage())
    with pytest.raises(illustrative.MixedOriginError):
        illustrative.select_balanced(mixed, per_cell=1, seed=0, source_refs=["x"])


def test_run_writes_to_matching_zone_only(tmp_path):
    source = write_jsonl(tmp_path / "data/fresh/r1/outcomes.jsonl", pool(), root=tmp_path)
    from humanplay.paths import ZoneError

    with pytest.raises(ZoneError):
        illustrative.run([source], tmp_path / "data/derived/archived/ex.json", per_cell=1, seed=0, root=tmp_path)
    out = tmp_path / "data/derived/fresh/ex.json"
    illustrative.run([source], out, per_cell=1, seed=0, root=tmp_path)
    assert ExampleSet.model_validate_json(out.read_text()).per_cell == 1


def spec_dict():
    """Synthetic fixture values; not results."""
    def series(condition, y):
        return {
            "series_id": f"s-{condition}",
            "label": condition,
            "condition": condition,
            "points": [{"x": condition, "y": y, "ci_low": y - 0.1, "ci_high": y + 0.1, "n": 10}],
        }

    return {
        "spec_id": "fixture",
        "title": "Synthetic fixture",
        "expected_conditions": ["baseline", "S"],
        "figures": [
            {
                "figure_id": "fig-a",
                "title": "A",
                "kind": "bar",
                "x": {"label": "Condition", "kind": "categorical", "categories": ["baseline", "S"]},
                "y": {"label": "Rate", "unit": "rate"},
                "series": [series("baseline", 0.4), series("S", 0.5)],
            }
        ],
    }


def write_spec(tmp_path, data):
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_paper_spec_produces_structured_figure_specs_only(tmp_path):
    out = tmp_path / "out"
    report = paper_spec.run(write_spec(tmp_path, spec_dict()), out)
    assert report.ok and report.figure_files == ["fig-a.figure.json"]
    assert sorted(p.name for p in out.iterdir()) == ["fig-a.figure.json", "fixture.report.json"]
    figure = FigureSpec.model_validate_json((out / "fig-a.figure.json").read_text())
    assert figure.evidence_scope == "paper_result_spec"
    assert figure.source_refs == ["spec.yaml#fixture"]
    # one series per condition; each has a single category, hence a coverage warning
    assert {i.level for i in report.issues} == {"warning"}
    assert json.loads((out / "fixture.report.json").read_text())["ok"] is True


def test_paper_spec_errors_write_nothing(tmp_path):
    missing = spec_dict()
    missing["figures"][0]["series"].pop()
    report = paper_spec.run(write_spec(tmp_path, missing), tmp_path / "out")
    assert not report.ok and "S" in report.issues[0].message
    assert not (tmp_path / "out").exists()

    duplicate = spec_dict()
    duplicate["figures"].append(duplicate["figures"][0])
    assert not paper_spec.run(write_spec(tmp_path, duplicate), tmp_path / "out").ok

    invalid = spec_dict()
    invalid["figures"][0]["series"][0]["points"][0]["y"] = 2.0
    report = paper_spec.run(write_spec(tmp_path, invalid), tmp_path / "out")
    assert not report.ok and report.spec_id is None
    assert not (tmp_path / "out").exists()
