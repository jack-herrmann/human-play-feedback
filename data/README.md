# data/

| directory | zone | written by | content |
|---|---|---|---|
| `fresh/<run_id>/` | fresh | `humanplay run fresh` only | `outcomes.jsonl`, `replay_points.jsonl`, `preferences.jsonl`, `run_plan.json` |
| `derived/fresh/` | fresh | offline modes | outputs computed only from fresh records |
| `derived/archived/` | archived | offline modes | outputs computed only from archived records |
| `archive/` | archive mirror | nobody | optional read-only link to `$HUMANPLAY_ARCHIVE_ROOT` |

Files are write-once. The contents of these directories are git-ignored.
See `docs/FRESH_VS_ARCHIVED.md`.
