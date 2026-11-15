"""Privacy / allowlist checker for release exports.

Two export kinds exist and nothing else may be released:

``ai_trace``         full trace of an AI-only archived example. Free text is allowed
                     because every seat is a model, but the record must prove it is
                     AI-only, use only allowlisted keys, and contain no identifier keys
                     and no identifier-shaped strings.
``human_aggregate``  one number per (metric, cell) from human-present play. Allowlisted
                     keys only; every string must be an enumerated value; no nesting; cells
                     below the minimum size are refused.

Anything human-present that is not a ``human_aggregate`` is refused outright
(``human_trace_export_forbidden``). The checker works on plain JSON data so it can also be
pointed at raw archive files before they are converted.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import get_args

from pydantic import ValidationError

from humanplay.schemas.common import Phase, StrictModel
from humanplay.schemas.release import (
    HUMAN_MIN_CELL_SIZE,
    PAPER_CONDITION_LABELS,
    SOURCE_CONDITION_OF,
    HumanAggregate,
    HumanMetric,
    SourceCollection,
)

EXPORT_KINDS = ("ai_trace", "human_aggregate")


class Violation(StrictModel):
    code: str
    where: str
    detail: str


# --- shared scanning --------------------------------------------------------------------

IDENTIFIER_KEYS = frozenset(
    {
        "annotator_id", "participant_id", "player_id", "user_id", "userid", "uid", "account_id",
        "session_id", "device_id", "client_id", "visitor_id", "tracking_id", "cookie", "token",
        "name", "username", "user_name", "display_name", "nickname", "real_name", "first_name",
        "last_name", "email", "phone", "ip", "ip_address", "user_agent", "address", "location",
        "geo", "sunet", "sunet_id", "student_id", "discord", "discord_id", "handle",
    }
)
HUMAN_MARKER_VALUES = frozenset({"human", "human_action", "human_turn", "human_present"})
HUMAN_MARKER_KEYS = frozenset({"human", "is_human", "human_seat", "human_seats", "humans"})

PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
    "ipv4": re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"),
    "phone": re.compile(r"(?<![\w.])\+?\d{1,3}[ .-]?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\w)"),
    "url": re.compile(r"https?://\S+", re.IGNORECASE),
    "home_path": re.compile(r"/(?:Users|home)/[^/\s]+"),
    "uuid": re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE),
}


def _walk(value: object, where: str) -> Iterator[tuple[str, str | None, object]]:
    """Yield (where, key, value) for every node; key is the dict key leading to the node."""
    if isinstance(value, dict):
        for key, child in value.items():
            here = f"{where}.{key}" if where else str(key)
            yield here, str(key), child
            yield from _walk(child, here)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            here = f"{where}[{index}]"
            yield here, None, child
            yield from _walk(child, here)


def scan_identifiers(data: object, where: str = "") -> list[Violation]:
    """Identifier keys and identifier-shaped strings anywhere in a JSON value."""
    found = []
    for here, key, value in _walk(data, where):
        if key is not None and key.lower() in IDENTIFIER_KEYS:
            found.append(Violation(code="identifier_key", where=here, detail=f"key '{key}' is not releasable"))
        if isinstance(value, str):
            for name, pattern in PATTERNS.items():
                if pattern.search(value):
                    found.append(Violation(code=f"identifier_pattern_{name}", where=here, detail=f"{name}-shaped text"))
    return found


def scan_human_markers(data: object, where: str = "") -> list[Violation]:
    """Signs that a human took part: such a record can never be an AI-only trace export."""
    found = []
    for here, key, value in _walk(data, where):
        lowered = key.lower() if key is not None else None
        if lowered in HUMAN_MARKER_KEYS and value not in (False, None, 0, [], {}):
            found.append(Violation(code="human_trace_export_forbidden", where=here, detail=f"key '{key}' is set"))
        if isinstance(value, str) and value.lower() in HUMAN_MARKER_VALUES:
            found.append(Violation(code="human_trace_export_forbidden", where=here, detail=f"value '{value}'"))
        if lowered == "condition" and isinstance(value, str) and value == "H":
            found.append(Violation(code="human_trace_export_forbidden", where=here, detail="condition H"))
    return found


# --- ai_trace -----------------------------------------------------------------------------

AI_TRACE_KEYS = frozenset(
    {
        "schema_version", "export_kind", "entry_id", "source_collection", "source_condition",
        "phase", "pool", "paper_condition", "archive_ref", "seed", "seats", "events", "summary",
    }
)
AI_TRACE_REQUIRED = frozenset(
    {"export_kind", "entry_id", "source_collection", "source_condition", "phase", "pool", "archive_ref", "events"}
)
ARCHIVE_REF_KEYS = frozenset({"archive_id", "relative_path", "sha256"})
SEAT_KEYS = frozenset({"seat", "role", "team", "controller", "model_label", "survived", "won"})
EVENT_KEYS = frozenset({"index", "round", "phase", "kind", "seat", "content", "payload", "tokens", "latency_ms"})


def _keys(obj: dict, allowed: frozenset[str], where: str) -> list[Violation]:
    return [
        Violation(code="key_not_allowlisted", where=f"{where}.{key}" if where else str(key), detail="remove or allowlist")
        for key in obj
        if key not in allowed
    ]


def check_ai_trace_export(record: object) -> list[Violation]:
    if not isinstance(record, dict):
        return [Violation(code="not_an_object", where="", detail="export records are JSON objects")]
    found = scan_human_markers(record)
    found += _keys(record, AI_TRACE_KEYS, "")
    found += [
        Violation(code="missing_field", where=key, detail="required in ai_trace exports")
        for key in sorted(AI_TRACE_REQUIRED - record.keys())
    ]
    if record.get("export_kind") != "ai_trace":
        found.append(Violation(code="wrong_export_kind", where="export_kind", detail="expected 'ai_trace'"))
    if record.get("pool") != "AI_only":
        found.append(Violation(code="pool_not_ai_only", where="pool", detail="full traces are released for pool=AI_only only"))
    if record.get("phase") != "archived_example":
        found.append(Violation(code="phase_not_archived_example", where="phase", detail="expected 'archived_example'"))
    if record.get("paper_condition") is not None:
        found.append(Violation(code="relabelled_as_paper_condition", where="paper_condition", detail="must be null"))
    collection = record.get("source_collection")
    if collection not in [c.value for c in SourceCollection]:
        found.append(Violation(code="unknown_source_collection", where="source_collection", detail=str(collection)))
    elif record.get("source_condition") != SOURCE_CONDITION_OF[SourceCollection(collection)]:
        found.append(Violation(code="relabelled_source_condition", where="source_condition", detail="does not belong to source_collection"))
    if str(record.get("source_condition", "")).lower() in PAPER_CONDITION_LABELS:
        found.append(Violation(code="relabelled_as_paper_condition", where="source_condition", detail="H/S/E/baseline are paper lineages"))

    ref = record.get("archive_ref")
    if isinstance(ref, dict):
        found += _keys(ref, ARCHIVE_REF_KEYS, "archive_ref")
        path = ref.get("relative_path")
        if not isinstance(path, str) or path.startswith("/") or ".." in path.split("/"):
            found.append(Violation(code="archive_ref_not_relative", where="archive_ref.relative_path", detail="must be relative to the archive root"))
    elif "archive_ref" in record:
        found.append(Violation(code="bad_archive_ref", where="archive_ref", detail="expected an object"))

    for index, seat in enumerate(record.get("seats") or []):
        where = f"seats[{index}]"
        if not isinstance(seat, dict):
            found.append(Violation(code="not_an_object", where=where, detail="seat"))
            continue
        found += _keys(seat, SEAT_KEYS, where)
        if seat.get("controller", "llm") != "llm":
            found.append(Violation(code="pool_not_ai_only", where=f"{where}.controller", detail="every seat must be controller=llm"))
    events = record.get("events")
    if not isinstance(events, list):
        events = []
        if "events" in record:
            found.append(Violation(code="bad_events", where="events", detail="expected a list"))
    for index, event in enumerate(events):
        where = f"events[{index}]"
        if not isinstance(event, dict):
            found.append(Violation(code="not_an_object", where=where, detail="event"))
            continue
        found += _keys(event, EVENT_KEYS, where)

    # archive_ref.relative_path is a path by design; everything else is scanned for identifiers.
    scannable = {key: value for key, value in record.items() if key != "archive_ref"}
    found += scan_identifiers(scannable)
    return found


# --- human_aggregate ------------------------------------------------------------------------

HUMAN_AGGREGATE_KEYS = frozenset(HumanAggregate.model_fields)
HUMAN_AGGREGATE_ENUMS: dict[str, frozenset[str]] = {
    "schema_version": frozenset({"0.1.0"}),
    "record_type": frozenset({"human_aggregate"}),
    "origin": frozenset({"fresh", "archived"}),
    "condition": frozenset({"H"}),
    "phase": frozenset(p.value for p in Phase),
    "metric": frozenset(get_args(HumanMetric)),
}
_RUN_ID = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$")
_COUNT_KEYS = ("n_units", "n_games", "n_participants")


def check_human_aggregate(record: object) -> list[Violation]:
    if not isinstance(record, dict):
        return [Violation(code="not_an_object", where="", detail="export records are JSON objects")]
    found = _keys(record, HUMAN_AGGREGATE_KEYS, "")
    for key, value in record.items():
        if key.lower() in IDENTIFIER_KEYS:
            found.append(Violation(code="identifier_key", where=key, detail="identifiers are never released for human data"))
        if isinstance(value, (dict, list)):
            found.append(Violation(code="nested_value", where=key, detail="human aggregates are flat"))
        elif isinstance(value, str):
            if key in HUMAN_AGGREGATE_ENUMS:
                if value not in HUMAN_AGGREGATE_ENUMS[key]:
                    found.append(Violation(code="free_text", where=key, detail="value is not in the enumeration for this field"))
            elif key == "run_id":
                if not _RUN_ID.match(value):
                    found.append(Violation(code="free_text", where=key, detail="run_id must be the machine-generated run id"))
            else:
                found.append(Violation(code="free_text", where=key, detail="strings are not allowed in this field"))
    for key in _COUNT_KEYS:
        value = record.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value < HUMAN_MIN_CELL_SIZE:
            found.append(Violation(code="small_cell", where=key, detail=f"below the minimum cell size {HUMAN_MIN_CELL_SIZE}; suppress this cell"))
    if not found:
        try:
            HumanAggregate.model_validate(record)
        except ValidationError as error:
            for item in error.errors():
                found.append(Violation(code="schema", where=".".join(str(p) for p in item["loc"]), detail=item["msg"]))
    return found


# --- entry points -----------------------------------------------------------------------------


def check_export(record: object, kind: str) -> list[Violation]:
    if kind == "ai_trace":
        return check_ai_trace_export(record)
    if kind == "human_aggregate":
        return check_human_aggregate(record)
    raise ValueError(f"unknown export kind '{kind}' (expected one of {', '.join(EXPORT_KINDS)})")


def check_export_file(path: Path, kind: str) -> list[Violation]:
    """Check a .jsonl (one record per line) or .json (one record or a list) export file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        records = [(f"line {n}", json.loads(line)) for n, line in enumerate(text.splitlines(), 1) if line.strip()]
    else:
        loaded = json.loads(text)
        records = [(f"[{i}]", r) for i, r in enumerate(loaded)] if isinstance(loaded, list) else [("", loaded)]
    if not records:
        return [Violation(code="empty_export", where=str(path), detail="no records")]
    found = []
    for label, record in records:
        for violation in check_export(record, kind):
            where = f"{label}: {violation.where}" if label else violation.where
            found.append(violation.model_copy(update={"where": where}))
    return found
