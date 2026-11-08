"""Validated reading and zone-checked writing of contract files."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

from humanplay.paths import check_write, repo_root
from humanplay.schemas.common import Record

M = TypeVar("M", bound=BaseModel)
R = TypeVar("R", bound=Record)


def load_structured(path: Path) -> object:
    """Load a .yaml/.yml/.json file into plain Python data."""
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix in {".yaml", ".yml"}:
        return yaml.safe_load(text)
    return json.loads(text)


def load_model(path: Path, model: type[M]) -> M:
    return model.model_validate(load_structured(path))


def read_jsonl(path: Path, model: type[M]) -> list[M]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(model.model_validate_json(line))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    return records


def dump_json(model: BaseModel) -> str:
    return json.dumps(model.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"


def write_jsonl(path: Path, records: Iterable[R], *, root: Path | None = None) -> Path:
    """Write data records as JSONL. Never overwrites; enforces the storage zones."""
    records = list(records)
    path = Path(path)
    check_write(path, {record.lineage.origin for record in records}, root or repo_root())
    if path.exists():
        raise FileExistsError(f"{path} exists; data files are write-once")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.model_dump(mode="json"), sort_keys=True) + "\n")
    return path
