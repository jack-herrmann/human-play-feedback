"""Data-release records: manifest, import plan, archived-example listing, human aggregates.

Archived examples named here are NOT H / S / E paper lineages. They keep the label of the
collection they came from (``source_collection``) and their ``paper_condition`` is always
null. Nothing in this module can express "this archived game is condition S".
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from humanplay.schemas.common import SCHEMA_VERSION, Identifier, NonEmptyStr, Phase, Sha256, StrictModel

PAPER_CONDITION_LABELS = frozenset({"h", "s", "e", "baseline"})
HUMAN_MIN_CELL_SIZE = 5

ARCHIVED_EXAMPLE_DISCLAIMER = (
    "Archived examples from source collections explorer_acceptance and live_runner_smoke. "
    "They are AI-only records kept under their original collection label. They are not "
    "H, S, E or baseline lineages and are not paper results; do not compare or pool them "
    "with H/S/E outcomes."
)


class SourceCollection(StrEnum):
    EXPLORER_ACCEPTANCE = "explorer_acceptance"
    LIVE_RUNNER_SMOKE = "live_runner_smoke"


SOURCE_CONDITION_OF = {
    SourceCollection.EXPLORER_ACCEPTANCE: "ai_only_explorer_acceptance",
    SourceCollection.LIVE_RUNNER_SMOKE: "ai_only_live_runner_smoke",
}

SourceCondition = Literal["ai_only_explorer_acceptance", "ai_only_live_runner_smoke"]
AbsolutePath = Annotated[str, StringConstraints(pattern=r"^/[^\x00]*[^/\x00]$")]


class SourcePath(StrictModel):
    """One exact location in the archive. ``sha256`` stays null until a probe reads the file."""

    role: Literal["games_dir", "run_dir", "transcript", "summary", "measure"]
    path: AbsolutePath
    path_basis: Literal["exact", "companion_pattern"] = Field(
        description="exact: path given verbatim. companion_pattern: file name derived from the "
        "stated naming pattern and to be confirmed by the first probe with the archive mounted."
    )
    sha256: Sha256 | None = None


class ReleaseEntry(StrictModel):
    entry_id: Identifier
    source_collection: SourceCollection
    source_condition: SourceCondition
    source_run_label: Identifier | None = Field(
        default=None, description="Directory name in the archive, copied verbatim and not interpreted"
    )
    phase: Literal["archived_example"]
    pool: Literal["AI_only"]
    paper_condition: None = Field(default=None, description="Always null: never an H/S/E/baseline lineage")
    is_paper_result: Literal[False] = False
    record_kind: Literal["transcript_collection", "transcript", "game_record"]
    expected_count: int | None = Field(default=None, ge=1, description="Completed games, summed over source_paths")
    source_paths: list[SourcePath] = Field(min_length=1)
    provenance_basis: Literal["attested_in_task_brief", "probed_on_disk"]
    eligibility: Literal["eligible_pending_checks", "eligible", "ineligible"]
    eligibility_basis: NonEmptyStr
    release_form: Literal["full_trace", "compressed_summary"]
    release_status: Literal["import_pending", "released", "withheld"]
    description: NonEmptyStr

    @model_validator(mode="after")
    def _entry_rules(self) -> "ReleaseEntry":
        if self.source_condition != SOURCE_CONDITION_OF[self.source_collection]:
            raise ValueError("source_condition must be the one that belongs to source_collection")
        for label in (self.source_condition, self.entry_id):
            if label.lower() in PAPER_CONDITION_LABELS:
                raise ValueError("archived examples must not be labelled as H/S/E/baseline")
        if self.release_status == "released" and self.eligibility != "eligible":
            raise ValueError("only entries with eligibility=eligible may be released")
        if self.eligibility == "eligible" and self.provenance_basis != "probed_on_disk":
            raise ValueError("eligibility=eligible requires a probe of the files on disk")
        if self.record_kind == "transcript_collection" and self.expected_count is None:
            raise ValueError("a transcript_collection needs expected_count")
        return self


class HumanReleasePolicy(StrictModel):
    redacted_human_transcripts_found: Literal[False]
    transcript_release: Literal["forbidden"]
    release_form: Literal["aggregate_only"]
    record_schema: Literal["human_aggregate"]
    min_cell_size: int = Field(ge=HUMAN_MIN_CELL_SIZE)
    basis: NonEmptyStr


class ReleaseManifest(StrictModel):
    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    manifest_id: Identifier
    archive_id: Identifier
    archive_root: AbsolutePath
    entries: list[ReleaseEntry] = Field(min_length=1)
    human_release: HumanReleasePolicy

    @model_validator(mode="after")
    def _manifest_rules(self) -> "ReleaseManifest":
        ids = [entry.entry_id for entry in self.entries]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate entry_id")
        for entry in self.entries:
            for source in entry.source_paths:
                if ".." in PurePosixPath(source.path).parts:
                    raise ValueError(f"{source.path}: '..' is not allowed")
                if not source.path.startswith(self.archive_root + "/"):
                    raise ValueError(f"{source.path}: not under archive_root")
        return self

    def relative(self, path: str) -> str:
        return path[len(self.archive_root) + 1 :]


# --- import plan ------------------------------------------------------------------------

ArchiveStatus = Literal["available", "archive_unavailable"]


class PathProbe(StrictModel):
    role: str
    path: str
    probed_path: str
    status: Literal["found", "missing", "archive_unavailable"]
    n_transcripts: int | None = Field(default=None, ge=0, description="*.jsonl.gz files below a games_dir")
    sha256: Sha256 | None = None


class EntryPlan(StrictModel):
    entry_id: Identifier
    source_collection: SourceCollection
    source_condition: SourceCondition
    phase: Literal["archived_example"]
    pool: Literal["AI_only"]
    paper_condition: None = None
    release_form: Literal["full_trace", "compressed_summary"]
    status: Literal["archive_unavailable", "ready", "missing_files", "count_mismatch"]
    expected_count: int | None
    observed_count: int | None
    paths: list[PathProbe]


class ImportStep(StrictModel):
    step: int = Field(ge=1)
    name: Identifier
    action: NonEmptyStr
    implemented: bool


class ImportPlan(StrictModel):
    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    manifest_id: Identifier
    archive_root: str
    probed_root: str
    archive_status: ArchiveStatus
    writes_to_archive: Literal[False] = False
    records_written: Literal[0] = 0
    entries: list[EntryPlan]
    steps: list[ImportStep]


# --- archived-example listing (offline) --------------------------------------------------


class ArchivedExample(StrictModel):
    entry_id: Identifier
    source_collection: SourceCollection
    source_condition: SourceCondition
    source_run_label: Identifier | None
    phase: Literal["archived_example"]
    pool: Literal["AI_only"]
    paper_condition: None = None
    is_paper_result: Literal[False] = False
    record_kind: str
    release_form: str
    eligibility: str
    release_status: str
    availability: Literal["archive_unavailable", "ready", "missing_files", "count_mismatch"]
    source_paths: list[str]


class ArchivedExampleListing(StrictModel):
    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    evidence_scope: Literal["archived_example"] = "archived_example"
    is_paper_result: Literal[False] = False
    paper_conditions_covered: list[str] = Field(default_factory=list, max_length=0)
    disclaimer: NonEmptyStr = ARCHIVED_EXAMPLE_DISCLAIMER
    manifest_id: Identifier
    archive_status: ArchiveStatus
    examples: list[ArchivedExample]


# --- human aggregate release record -------------------------------------------------------

HumanMetric = Literal[
    "team_win_rate",
    "target_voting_rate",
    "ejection_contrast",
    "joint_plan_adoption_rate",
    "switch_rate_after_failed_coordination",
    "unsupported_request_replay_rate",
    "mean_message_chars",
    "mean_message_words",
    "effective_route_diversity",
]

RunId = Annotated[str, StringConstraints(pattern=r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$")]


class HumanAggregate(StrictModel):
    """The only releasable form of human-present data: one number per (metric, cell).

    Every string field is an enumeration or a fixed-format machine id. There is no field
    that can hold free text, a participant id, a game id or a timestamp.
    """

    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    record_type: Literal["human_aggregate"] = "human_aggregate"
    origin: Literal["fresh", "archived"]
    run_id: RunId | None = None
    condition: Literal["H"]
    phase: Phase
    iteration: int | None = Field(default=None, ge=0)
    focal_won: bool | None = None
    metric: HumanMetric
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    n_units: int = Field(ge=HUMAN_MIN_CELL_SIZE, description="Analysis units behind the value")
    n_games: int = Field(ge=HUMAN_MIN_CELL_SIZE)
    n_participants: int = Field(ge=HUMAN_MIN_CELL_SIZE)

    @model_validator(mode="after")
    def _aggregate_rules(self) -> "HumanAggregate":
        if (self.origin == "fresh") != (self.run_id is not None):
            raise ValueError("run_id is required for fresh aggregates and forbidden otherwise")
        if (self.ci_low is None) != (self.ci_high is None):
            raise ValueError("ci_low and ci_high come together")
        if self.ci_low is not None and not self.ci_low <= self.value <= self.ci_high:
            raise ValueError("value must lie inside the interval")
        return self
