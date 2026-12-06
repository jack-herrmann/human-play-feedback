# Data release

What this repository can release from the external archive, in what form, and what stops a
bad export. Manifest: [`release/data_release_manifest.yaml`](../release/data_release_manifest.yaml).

## Status on 2026-12-06: `archive_unavailable`

The external SSD (`/Volumes/Project Archive`) was not mounted when the manifest was written.
Consequences, all visible in the manifest and in `humanplay release plan`:

- No archive file was read. Paths and the count of 276 come from the task brief
  (`provenance_basis: attested_in_task_brief`), not from a check on disk made here.
- Every `sha256` is null. No record was imported, converted or released.
- Every entry is `eligibility: eligible_pending_checks`, `release_status: import_pending`.
- Two file names (`live-mind-401-mvz9r05v.summary.json`, `measure.json`) follow the stated
  naming pattern and are marked `path_basis: companion_pattern`; the first probe confirms them.
- Nothing stands in for the missing files: no placeholder transcripts, counts or hashes exist.

## What the archived examples are, and are not

They are **archived examples**: AI-only games from two source collections. They are **not**
H, S, E or baseline lineages and they are **not paper results**. They keep their own labels:

| field | value |
|---|---|
| `source_collection` | `explorer_acceptance` or `live_runner_smoke` |
| `source_condition` | `ai_only_explorer_acceptance` or `ai_only_live_runner_smoke` |
| `phase` | `archived_example` |
| `pool` | `AI_only` |
| `paper_condition` | always `null` |
| `is_paper_result` | always `false` |

The schema has no way to write `S` or `E` into these fields, and
`source_condition` must match `source_collection`.

## Entries

Archive root: `/Volumes/Project Archive/Migration-2026-12-04/Home`

| entry | source_collection | what | release form |
|---|---|---|---|
| `explorer-acceptance-completed-games` | `explorer_acceptance` | 276 completed AI-only transcripts under `.aside/u/0/research/amog-research-kb/97_explorer_agents/build/accept/games`, `.../accept2/games`, `.../accept3/games` | compressed summary per game |
| `explorer-acceptance-luna-CC-s401` | `explorer_acceptance` | one complete transcript `build/accept/games/luna-CC-s401/live-mind-401-mvz9r05v.jsonl.gz` with its `.summary.json` and `measure.json` | full AI-only trace |
| `live-runner-smoke-n2-terra-smoke8k-opp-s5299` | `live_runner_smoke` | one complete smoke-game record, `amonggpt-experiments/si-lab/runs/N2-smoke/n2-terra-smoke8k-opp-s5299/` | full AI-only trace |

The second entry is one of the 276 games of the first. The manifest holds the full absolute
paths.

## Release forms

- **Full AI-only traces, for selected archived examples.** Only entries with
  `release_form: full_trace` (two today). Free text is allowed because every seat is a model.
- **Compressed summaries where a full trace is not needed.** The 276-game collection is
  released as one summary per game, not 276 full transcripts.
- **Human data: aggregate, privacy-safe records only.** No ready-made redacted human
  transcripts were found, and this repository does not create redactions. Human transcripts
  are therefore not released in any form (`transcript_release: forbidden`). The only
  human-derived release is the `human_aggregate` record: one number per (metric, cell).

## Privacy / allowlist checker

`humanplay release check-export --kind ai_trace|human_aggregate FILE` (code:
`src/humanplay/release/privacy.py`). Any violation exits 1 and the file must not be released.

`ai_trace` exports:

- only allowlisted keys at the top level, per seat and per event;
- the release manifest is required (`--manifest`, default `release/data_release_manifest.yaml`):
  `entry_id` must be an entry of it with `release_form: full_trace` that is not `ineligible` or
  `withheld`; `source_collection`, `source_condition`, `phase`, `pool` and
  `archive_ref.archive_id` must equal the entry's; `archive_ref.relative_path` must be one of the
  entry's source files or a file below its run or games directory; a `sha256` recorded in the
  manifest must match. Called without a manifest, the checker returns `manifest_not_checked`
  and approves nothing;
- `seats` must list every seat with its seat number and an explicit `controller: llm`. A
  missing seat list, a seat without a controller (`seat_controller_missing`) or an event of an
  undeclared seat (`event_seat_not_declared`) refuses the record: a controller is never assumed;
- `pool` must be `AI_only`, `phase` `archived_example`, `paper_condition` null, and
  `source_condition` must belong to `source_collection`;
- any sign of a human (a `human` controller, a `human_action` event, `condition: H`, an
  `is_human` flag) refuses the record: `human_trace_export_forbidden`;
- identifier keys (`annotator_id`, `user_id`, `email`, `name`, `ip`, `session_id`, ...) are
  refused anywhere, and all strings are scanned for emails, IP addresses, phone numbers,
  URLs, home-directory paths and UUIDs;
- `archive_ref.relative_path` must be relative to the archive root, and it is scanned for
  identifiers like every other string: emails, IP addresses, phone numbers, URLs, UUIDs,
  home directories (`Users/<name>`, `home/<name>`, with or without a leading slash) and
  identifier keys used as a path segment (`user_id=...`, `session_id/...`).

`human_aggregate` exports:

- only the fields of the `human_aggregate` schema; anything else is `key_not_allowlisted`;
- no free text: every string must be an enumerated value (`metric`, `phase`, ...) or the
  machine-generated `run_id`; other strings are `free_text`;
- no identifiers, no game ids, no timestamps, no nested values;
- `n_units`, `n_games` and `n_participants` must each be at least 5 (`small_cell`); smaller
  cells are suppressed, not released.

Limits: the pattern scan catches identifier-shaped text, not every possible personal detail
written in prose. That is why human free text is excluded by structure instead of filtered.
The AI-trace key allowlist is a first version; the real transcript fields could not be read
with the SSD unmounted, so the allowlist will need a pass once step 3 below is done.

## Importer plan

`humanplay release plan [--archive-root DIR] [--hash] [--require-archive] [--out FILE]`
prints an `import_plan`. It opens archive files for reading only and writes nothing to the
archive. With the SSD unmounted it reports `archive_unavailable` (exit 0, or exit 4 with
`--require-archive`) and stops.

| step | what | status |
|---|---|---|
| 1 probe | archive mounted? every path present? `*.jsonl.gz` count under the three `games` directories equals 276? | implemented |
| 2 hash | `--hash`: SHA-256 of each listed file, to be copied into the manifest | implemented |
| 3 read-format | read one transcript, summary and measure file; write down the real field names | not done (needs the SSD) |
| 4 convert | build `ai_trace` or summary records with `origin: archived` and an `archive_ref`; labels unchanged | not implemented |
| 5 privacy-check | `release check-export` on every converted file; a violation blocks the entry | implemented |
| 6 write | write-once under `data/derived/archived/release/<manifest_id>/`; never the archive, `data/archive`, `traces/archive` or a fresh zone | not implemented |
| 7 mark-released | set `eligibility: eligible`, `release_status: released` for entries that passed | manual |

Entry status after a probe: `ready`, `missing_files`, `count_mismatch` or `archive_unavailable`.
The manifest schema refuses `eligible` without `provenance_basis: probed_on_disk`, and
`released` without `eligible`.

## Offline examples: two separate commands

| command | reads | output | scope |
|---|---|---|---|
| `humanplay offline examples --outcomes ...` | `game_outcome` records with condition H / S / E / baseline | `example_set` | illustrative H/S/E examples |
| `humanplay offline archived-examples` | the release manifest | `archived_example_listing`, `evidence_scope: archived_example`, `is_paper_result: false` | archived examples only |

`offline examples` refuses any outcome record whose `archive_ref` points into one of the
manifest's collections, so an explorer-acceptance or smoke game cannot be presented as an
S or E game. `offline archived-examples` prints `ARCHIVED EXAMPLES - NOT H/S/E PAPER RESULTS`
and the archive status, and never contains a paper condition.

## Schemas

`data_release_manifest`, `import_plan`, `archived_example_listing`, `human_aggregate`
(models in `src/humanplay/schemas/release.py`, JSON Schemas in `docs/schemas/`).
