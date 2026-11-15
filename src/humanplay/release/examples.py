"""Archived examples as their own listing, kept apart from H/S/E paper results."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from humanplay.release.importer import plan_import
from humanplay.schemas.common import DataOrigin
from humanplay.schemas.outcome import GameOutcome
from humanplay.schemas.release import ArchivedExample, ArchivedExampleListing, ReleaseManifest


class RelabelError(Exception):
    """An H/S/E outcome record points at an archived example collection."""


def list_archived_examples(manifest: ReleaseManifest, *, archive_root: Path | None = None) -> ArchivedExampleListing:
    plan = plan_import(manifest, archive_root=archive_root)
    status = {entry.entry_id: entry.status for entry in plan.entries}
    return ArchivedExampleListing(
        manifest_id=manifest.manifest_id,
        archive_status=plan.archive_status,
        examples=[
            ArchivedExample(
                entry_id=e.entry_id, source_collection=e.source_collection,
                source_condition=e.source_condition, source_run_label=e.source_run_label,
                phase=e.phase, pool=e.pool, record_kind=e.record_kind, release_form=e.release_form,
                eligibility=e.eligibility, release_status=e.release_status,
                availability=status[e.entry_id], source_paths=[s.path for s in e.source_paths],
            )
            for e in manifest.entries
        ],
    )


def _prefixes(manifest: ReleaseManifest) -> list[str]:
    prefixes = []
    for entry in manifest.entries:
        for source in entry.source_paths:
            relative = manifest.relative(source.path)
            prefixes.append(relative)
            # The batch directory that holds a games dir (build/accept, ...) belongs to the collection too.
            if source.role == "games_dir":
                prefixes.append(relative.rsplit("/", 1)[0])
    return prefixes


def relabel_violations(outcomes: Iterable[GameOutcome], manifest: ReleaseManifest) -> list[str]:
    """game_ids of H/S/E/baseline outcome records whose archive_ref lies in an example collection."""
    prefixes = _prefixes(manifest)
    bad = []
    for outcome in outcomes:
        if outcome.lineage.origin is not DataOrigin.ARCHIVED:
            continue
        path = outcome.lineage.archive_ref.relative_path
        marker = path.split("/Home/", 1)[-1]
        if any(p == q or p.startswith(q + "/") for p in (path, marker) for q in prefixes):
            bad.append(outcome.game_id)
    return bad


def refuse_relabelled(outcomes: Iterable[GameOutcome], manifest: ReleaseManifest) -> None:
    bad = relabel_violations(outcomes, manifest)
    if bad:
        shown = ", ".join(bad[:5]) + (" ..." if len(bad) > 5 else "")
        raise RelabelError(
            f"{len(bad)} outcome record(s) carry an H/S/E/baseline condition but point at an archived "
            f"example collection (explorer_acceptance / live_runner_smoke): {shown}. These are not "
            "H/S/E lineages; list them with `humanplay offline archived-examples` instead."
        )
