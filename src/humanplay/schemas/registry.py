"""Name -> model registry and JSON Schema export."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from humanplay.schemas.common import SCHEMA_VERSION
from humanplay.schemas.examples import ExampleSet
from humanplay.schemas.experience import ExperienceObservation
from humanplay.schemas.figure import FigureSpec, PaperResultSpec
from humanplay.schemas.llm import LLMConfig
from humanplay.schemas.manifest import ExperimentManifest
from humanplay.schemas.outcome import GameOutcome
from humanplay.schemas.post_freeze import PostFreezePreference
from humanplay.schemas.preference import Preference
from humanplay.schemas.release import ArchivedExampleListing, HumanAggregate, ImportPlan, ReleaseManifest
from humanplay.schemas.replay import ReplayPoint
from humanplay.schemas.start import GameStart
from humanplay.schemas.trace import Trace

SCHEMAS: dict[str, type[BaseModel]] = {
    "experiment_manifest": ExperimentManifest,
    "model_config": LLMConfig,
    "trace": Trace,
    "game_outcome": GameOutcome,
    "replay_point": ReplayPoint,
    "preference": Preference,
    "post_freeze_preference": PostFreezePreference,
    "figure_spec": FigureSpec,
    "paper_result_spec": PaperResultSpec,
    "example_set": ExampleSet,
    "data_release_manifest": ReleaseManifest,
    "import_plan": ImportPlan,
    "archived_example_listing": ArchivedExampleListing,
    "human_aggregate": HumanAggregate,
    "game_start": GameStart,
    "experience_observation": ExperienceObservation,
}


def json_schema(name: str) -> dict:
    schema = SCHEMAS[name].model_json_schema()
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"humanplay/{SCHEMA_VERSION}/{name}.schema.json",
        **schema,
    }


def render_json_schema(name: str) -> str:
    return json.dumps(json_schema(name), indent=2, sort_keys=True) + "\n"


def export_json_schemas(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in SCHEMAS:
        path = out_dir / f"{name}.schema.json"
        path.write_text(render_json_schema(name), encoding="utf-8")
        written.append(path)
    return written
