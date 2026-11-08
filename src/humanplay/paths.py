"""Repository layout and storage zones.

Zones are the mechanism that keeps fresh experiments and archived analysis apart:

==========================  ==============  =========================================
directory                   zone            who may write
==========================  ==============  =========================================
data/fresh, traces/fresh    FRESH           runners only, records with origin=fresh
data/derived/fresh          FRESH           offline modes, inputs all origin=fresh
data/derived/archived       ARCHIVED        offline modes, inputs all origin=archived
data/archive, traces/archive  ARCHIVE_MIRROR  nobody (read-only view of the archive)
==========================  ==============  =========================================
"""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path

from humanplay.schemas.common import DataOrigin

REPO_ROOT_ENV = "HUMANPLAY_REPO_ROOT"
ARCHIVE_ROOT_ENV = "HUMANPLAY_ARCHIVE_ROOT"


class Zone(StrEnum):
    FRESH = "fresh"
    ARCHIVED = "archived"
    ARCHIVE_MIRROR = "archive_mirror"


ZONE_DIRS: dict[str, Zone] = {
    "data/fresh": Zone.FRESH,
    "traces/fresh": Zone.FRESH,
    "data/derived/fresh": Zone.FRESH,
    "data/derived/archived": Zone.ARCHIVED,
    "data/archive": Zone.ARCHIVE_MIRROR,
    "traces/archive": Zone.ARCHIVE_MIRROR,
}


class ZoneError(Exception):
    """A write would mix fresh and archived data, or touch a read-only zone."""


def repo_root(start: Path | None = None) -> Path:
    """Repository root: $HUMANPLAY_REPO_ROOT, else the nearest parent with pyproject.toml."""
    env = os.environ.get(REPO_ROOT_ENV)
    if env:
        return Path(env).resolve()
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "humanplay").is_dir():
            return candidate
    return here


def archive_root() -> Path | None:
    """Root of the external research archive, or None when not configured."""
    env = os.environ.get(ARCHIVE_ROOT_ENV)
    return Path(env).expanduser().resolve() if env else None


def zone_of(path: Path, root: Path) -> Zone | None:
    """Zone containing ``path``; None when the path is not inside the repository's zones."""
    try:
        relative = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None
    for prefix in sorted(ZONE_DIRS, key=len, reverse=True):
        if relative == prefix or relative.startswith(prefix + "/"):
            return ZONE_DIRS[prefix]
    return None


def inside_repo(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def check_write(path: Path, origins: set[DataOrigin], root: Path) -> None:
    """Raise ZoneError unless records with these origins may be written to ``path``.

    Paths outside the repository (scratch directories) are not zoned and are allowed,
    but a single file may still never mix origins.
    """
    if len(origins) > 1:
        raise ZoneError("one file may not mix fresh and archived records")
    if not inside_repo(path, root):
        return
    zone = zone_of(path, root)
    if zone is None:
        raise ZoneError(f"{path}: data records may only be written inside a storage zone")
    if zone is Zone.ARCHIVE_MIRROR:
        raise ZoneError(f"{path}: the archive mirror is read-only")
    for origin in origins:
        if origin.value != zone.value:
            raise ZoneError(f"{path}: origin={origin.value} records do not belong in the {zone.value} zone")
