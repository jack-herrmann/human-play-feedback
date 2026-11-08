# traces/

| directory | zone | content |
|---|---|---|
| `fresh/<run_id>/<condition>/<game_id>.trace.json` | fresh | one `trace` record per game played by this repository |
| `archive/` | archive mirror (read-only) | optional link to traces in the external archive |

Traces are git-ignored. A trace is joined to its outcome by `trace_id` / `game_id`.
