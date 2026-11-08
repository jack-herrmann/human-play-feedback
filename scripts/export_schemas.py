#!/usr/bin/env python
"""Regenerate docs/schemas/*.schema.json from the pydantic models."""

from pathlib import Path

from humanplay.schemas import export_json_schemas

if __name__ == "__main__":
    for path in export_json_schemas(Path(__file__).resolve().parents[1] / "docs" / "schemas"):
        print(path)
