# Fresh experiments vs. archived analysis

Two kinds of data exist in this project and they are kept apart at every level.

| | fresh experiment | archived analysis |
|---|---|---|
| what it is | games played by this repository through the OpenRouter runner | records read from the external research archive |
| entry point | `humanplay run fresh --config ...` | offline modes reading archived records |
| needs | `OPENROUTER_API_KEY`, a runner config (`experiments/runner/*.yaml`), a human adapter for H and the human_present pool (live, or archived replay labelled as such) | `HUMANPLAY_ARCHIVE_ROOT` (read-only) |
| `lineage.origin` | `fresh` | `archived` |
| identified by | `run_id` + `manifest_sha256` | `archive_ref` (archive id, relative path, optional file hash) |
| raw records live in | `data/fresh/<run_id>/`, `traces/fresh/<run_id>/` | the archive itself; `data/archive/`, `traces/archive/` may link to it |
| derived outputs go to | `data/derived/fresh/` | `data/derived/archived/` |
| code | `humanplay.experiment`, `humanplay.engine`, `humanplay.models` | `humanplay.offline` |

## Rules enforced in code

1. **Lineage is mandatory and exclusive.** A record is fresh or archived, with exactly the
   fields of that shape (`schemas/common.py: Lineage`).
2. **One origin per file.** `io.write_jsonl` and the illustrative-example mode refuse a
   batch that mixes origins.
3. **Zones.** Inside the repository, records may only be written to a zone whose origin
   matches (`paths.check_write`). Fresh records cannot land in an archived directory or the
   reverse, and nothing is written to `data/archive/` or `traces/archive/`.
4. **Write-once.** Data and derived files are never overwritten. A fresh run never reuses a
   `run_id` and refuses to start if its directories exist.
5. **The archive is read-only.** No code path writes under `HUMANPLAY_ARCHIVE_ROOT`, and
   archive paths in records are relative, so records do not depend on one machine's layout.
6. **No cross-imports.** `humanplay.offline` does not import the runner modules and makes no
   model calls; the runner modules do not import `humanplay.offline`.
7. **Figures say what they show.** Every `figure_spec` has a required `evidence_scope`
   (`paper_result_spec`, `illustrative_examples`, `fresh_experiment`, `archived_analysis`).
   The paper-spec mode can only emit `paper_result_spec`.

## What each offline mode may read

| mode | fresh records | archived records | mixing in one call |
|---|---|---|---|
| illustrative examples | yes | yes | refused |
| paper-result-spec validation | reads neither; its only input is the spec file | | |

## Not built yet

The converting half of the archive importer (archive format -> `origin: archived` records).
The manifest of archived examples, the read-only probe and the import plan exist
(`humanplay release plan`, see [DATA_RELEASE.md](DATA_RELEASE.md)); conversion waits for the
archive to be mounted so the file formats can be read. It will write only derived files under
`data/derived/archived/`, never copies into the fresh zones. Archived examples listed in the
manifest are not H/S/E lineages and keep their own `source_collection` label.
