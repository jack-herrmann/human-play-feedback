"""Read-only probe of the archive and the import plan for the release manifest.

This module opens archive files for reading only (stat, directory listing, optional
hashing). It never creates, renames or deletes anything under the archive, and it writes
no data records: when the archive is not mounted the plan says ``archive_unavailable``
and stops there. Converting transcripts into export records is step 4 of the plan and is
not implemented, because the transcript format has to be read from the mounted archive
first.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from humanplay.io import load_model
from humanplay.schemas.release import (
    EntryPlan,
    ImportPlan,
    ImportStep,
    PathProbe,
    ReleaseEntry,
    ReleaseManifest,
)

ARCHIVE_ROOT_ENV = "HUMANPLAY_ARCHIVE_ROOT"
DEFAULT_MANIFEST = Path("release") / "data_release_manifest.yaml"
TRANSCRIPT_GLOB = "*.jsonl.gz"

STEPS = [
    ImportStep(step=1, name="probe", implemented=True,
               action="Check that the archive root is mounted and every manifest path exists; "
                      "count *.jsonl.gz transcripts under each games_dir and compare with expected_count."),
    ImportStep(step=2, name="hash", implemented=True,
               action="With --hash: SHA-256 of each listed file, to be copied into the manifest by hand "
                      "(provenance_basis: probed_on_disk)."),
    ImportStep(step=3, name="read-format", implemented=False,
               action="Read one transcript, its .summary.json and measure.json from the mounted archive and "
                      "write down the actual field names before any converter is written."),
    ImportStep(step=4, name="convert", implemented=False,
               action="Convert selected entries to ai_trace export records (full_trace) or summary records "
                      "(compressed_summary) with lineage origin=archived and archive_ref pointing at the source. "
                      "Keep source_collection / source_condition; paper_condition stays null."),
    ImportStep(step=5, name="privacy-check", implemented=True,
               action="Run `humanplay release check-export --kind ai_trace` on every converted file; "
                      "any violation blocks the entry (eligibility stays eligible_pending_checks)."),
    ImportStep(step=6, name="write", implemented=False,
               action="Write passing exports write-once under data/derived/archived/release/<manifest_id>/. "
                      "Nothing is written to the archive, data/archive, traces/archive or any fresh zone."),
    ImportStep(step=7, name="mark-released", implemented=False,
               action="Set eligibility=eligible and release_status=released in the manifest for entries that passed."),
]


def load_manifest(path: Path) -> ReleaseManifest:
    return load_model(Path(path), ReleaseManifest)


def resolve_root(manifest: ReleaseManifest, archive_root: Path | None = None) -> Path:
    """Explicit argument, else $HUMANPLAY_ARCHIVE_ROOT, else the manifest's archive_root."""
    if archive_root is not None:
        return Path(archive_root)
    env = os.environ.get(ARCHIVE_ROOT_ENV)
    return Path(env).expanduser() if env else Path(manifest.archive_root)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _plan_entry(manifest: ReleaseManifest, entry: ReleaseEntry, root: Path, available: bool, do_hash: bool) -> EntryPlan:
    probes, observed, missing = [], None, False
    for source in entry.source_paths:
        target = root / manifest.relative(source.path)
        if not available:
            probes.append(PathProbe(role=source.role, path=source.path, probed_path=str(target), status="archive_unavailable"))
            continue
        if source.role in {"games_dir", "run_dir"}:
            found = target.is_dir()
        else:
            found = target.is_file()
        count = digest = None
        if found and source.role == "games_dir":
            count = sum(1 for _ in target.rglob(TRANSCRIPT_GLOB))
            observed = (observed or 0) + count
        if found and do_hash and target.is_file():
            digest = _sha256(target)
        missing = missing or not found
        probes.append(
            PathProbe(role=source.role, path=source.path, probed_path=str(target),
                      status="found" if found else "missing", n_transcripts=count, sha256=digest)
        )
    if not available:
        status = "archive_unavailable"
    elif missing:
        status = "missing_files"
    elif entry.record_kind == "transcript_collection" and observed != entry.expected_count:
        status = "count_mismatch"
    else:
        status = "ready"
    return EntryPlan(
        entry_id=entry.entry_id, source_collection=entry.source_collection,
        source_condition=entry.source_condition, phase=entry.phase, pool=entry.pool,
        release_form=entry.release_form, status=status, expected_count=entry.expected_count,
        observed_count=observed, paths=probes,
    )


def plan_import(manifest: ReleaseManifest, *, archive_root: Path | None = None, do_hash: bool = False) -> ImportPlan:
    root = resolve_root(manifest, archive_root)
    available = root.is_dir()
    return ImportPlan(
        manifest_id=manifest.manifest_id,
        archive_root=manifest.archive_root,
        probed_root=str(root),
        archive_status="available" if available else "archive_unavailable",
        entries=[_plan_entry(manifest, entry, root, available, do_hash) for entry in manifest.entries],
        steps=STEPS,
    )
