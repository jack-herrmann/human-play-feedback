# Data contract

Source of truth: the pydantic models in `src/humanplay/schemas/`. JSON Schemas (draft
2020-12) are exported to `docs/schemas/` with `humanplay schemas export`; a test fails when
they are stale. All models reject unknown keys. `schema_version` is `0.1.0`.

| schema name | model | file | purpose |
|---|---|---|---|
| `experiment_manifest` | `ExperimentManifest` | `experiments/manifests/*.yaml` | game, conditions, evaluation, model roles |
| `model_config` | `LLMConfig` | `experiments/models/<id>.yaml` | OpenRouter slug and sampling settings |
| `trace` | `Trace` | `traces/<zone>/<run_id>/<condition>/<game_id>.trace.json` | ordered event log of one game |
| `game_outcome` | `GameOutcome` | `data/<zone>/<run_id>/outcomes.jsonl` | one row per finished game |
| `replay_point` | `ReplayPoint` | `data/<zone>/<run_id>/replay_points.jsonl` | decision state a game can be replayed from |
| `preference` | `Preference` | `data/<zone>/<run_id>/preferences.jsonl` | pairwise comparison used by the optimizer |
| `post_freeze_preference` | `PostFreezePreference` | `data/<zone>/<run_id>/post_freeze_preferences.jsonl` | a rater's choice between two frozen H / S / E champions |
| `figure_spec` | `FigureSpec` | `paper/figure_specs/<figure_id>.figure.json` | structured figure description |
| `paper_result_spec` | `PaperResultSpec` | `experiments/paper_spec/*.yaml` | input of the paper-spec mode |
| `example_set` | `ExampleSet` | `data/derived/<zone>/*.json` | output of the illustrative-example mode |
| `data_release_manifest` | `ReleaseManifest` | `release/data_release_manifest.yaml` | archived examples, exact source paths, eligibility, release status |
| `import_plan` | `ImportPlan` | stdout or `data/derived/archived/` | read-only archive probe result and import steps |
| `archived_example_listing` | `ArchivedExampleListing` | stdout or `data/derived/archived/` | archived examples, never H/S/E paper results |
| `human_aggregate` | `HumanAggregate` | release export | the only releasable form of human-present data |

## Keys and joins

```text
experiment_id ─┬─ trace.trace_id ══ game_outcome.trace_id
               │  trace.game_id  ══ game_outcome.game_id
               ├─ replay_point.trace_id + event_index ──> trace.events[event_index]
               ├─ preference.replay_point_id ──> replay_point.replay_point_id
               └─ trace.parent_replay_point_id ──> replay_point (branch replays)
```

Ids match `^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`.

## Lineage (on every data record)

```json
{"origin": "fresh", "run_id": "20260102T030405Z-1a2b3c4d", "manifest_sha256": "<64 hex>"}
{"origin": "archived", "archive_ref": {"archive_id": "...", "relative_path": "...", "sha256": null}}
```

Exactly one of the two shapes is valid. `relative_path` must be relative to the archive root.

## Record rules worth knowing

- `trace`: event indexes are contiguous from 0; `llm_call` events carry call metadata
  (config id, prompt hash, tokens, latency); `iteration` is set exactly for optimization games.
- `game_outcome`: seats numbered 0..n-1; `won` equals `team == winning_team`; focal seats
  share a team and `focal_won` matches them; `metrics` is a free `name -> number` map.
- Current records (`schemas/current.py`): every trace and outcome the fresh runner writes, and
  every fresh trace or outcome checked by `humanplay validate records`, must have `focal_seat`
  and `focal_role`, exactly one focal seat and that seat model-controlled, exactly one nonfocal
  explorer seat in condition E optimization games and none anywhere else, and
  `test_population` on evaluation records. Leaving a field out does not skip a rule.
  `validate records ... --legacy` and archived records keep the older, looser shapes.
- `evaluation_slot_key` (outcome, trace, start ledger): `slot-<pool>-s<seed>-seat<n>-<role>-b<period>`,
  the same for every arm on an evaluation slot. `match_id` pairs one trained game with its
  baseline game.
- `game_start`: one `games_started.jsonl` line (run id, game id, focal seat, role and team,
  human seats, period, `match_id`, `evaluation_slot_key`).
- `experience_observation`: `kind` is `enjoyment` (a finite rating), `quit` or `return` (0 or 1);
  `participant_id` is pseudonymous; `training_condition` is H, S or E.
- `replay_point`: `selected_by` is `human_turn` (H only), `explorer` (E only),
  `uniform_sample` or `heuristic`; `state_sha256` identifies the game state.
- `preference`: two different candidates of the same kind; `choice` is `a`, `b` or `tie`;
  `source` is `human` (H only, needs a pseudonymous `annotator_id`), `explorer` (E only),
  `self_play_outcome` or `llm_judge`.
- `post_freeze_preference`: `exposure_order` names the two compared conditions (H / S / E) in
  the order shown; `choice` is one of them, or missing with `skipped: true`; `ratings`, when
  present, holds one rating per exposed condition (paired); `annotator_id` is pseudonymous.
- replay contexts: a `replay_point` may carry `context_id` and the `response_variants`
  replayed from it; a branch `trace` carries the same `context_id` and one `response_variant`
  (`contradiction`, `silence` or `endorsement`). A trace with `context_id` is a replay branch,
  not a game: it enters the repetition metrics only.
- `figure_spec`: `evidence_scope` is required and is one of `paper_result_spec`,
  `illustrative_examples`, `fresh_experiment`, `archived_analysis`.

## Human data

Human participants appear only as seat numbers and pseudonymous `annotator_id` values.
No names, emails or free-form identifiers belong in any record.
