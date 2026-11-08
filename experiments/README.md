# experiments/

Configuration only. Nothing here is an output.

| path | content |
|---|---|
| `manifests/*.yaml` | experiment manifests (`experiment_manifest` schema): contract-level description, not executed |
| `models/<config_id>.yaml` | model configs (`model_config` schema), referenced by id from a manifest |
| `prompts/` | starting prompts referenced by `initial_prompt_file` |
| `runner/*.yaml` | configs of the implemented runner: `humanplay run plan|fresh --config ...` |
| `paper_spec/design.json` | the experimental design as supplied from the manuscript |
| `paper_spec/manuscript_values.json` | every reported result value, each labelled `manuscript_reported` |
| `paper_spec/build_figure_specs.py` | checks the values for internal consistency and writes the paper spec, `paper/figure_specs/` and the paper manifest |
| `paper_spec/hse-manuscript.json` | generated paper result spec, input of `humanplay offline paper-spec` |

A manifest is identified by the SHA-256 of its canonical JSON form. Every fresh record
stores that hash, so a result can always be tied to the exact configuration that produced it.

## Design (from `paper_spec/design.json`)

| parameter | value | where it is configured |
|---|---|---|
| conditions | H, S, E (plus the unoptimized baseline) | `runner/full.yaml: conditions`. H and the human_present test pool need human seats: the file says `human_replay.adapter: live_human`, which the command line cannot serve (no front end); the alternative is `archived_replay` with your own `human_replay.path` |
| independent runs per condition | 3 | `runner/full.yaml: n_runs` |
| rounds per run | 10 | `runner/full.yaml: optimization.n_rounds` |
| candidates per round | 8 | first tournament stage |
| selection tournament per round | 8x40, 4x60, 2x110 = 780 games (7800 per run) | `runner/full.yaml: optimization.stages`, `expected_games_per_round` |
| frozen evaluation | 800 games per run, 2400 per condition, per test pool | `runner/full.yaml: evaluation.games_per_pool`, `evaluation.test_pools` (plus one matched baseline game per trained game) |
| replay contexts | 240 per champion, 720 per condition | `design.json` only: not supported by the runner, whose probes (20 per round, 800 probe games per run) are optimization-time replay points |
| total games of `full.yaml` | 106200 = 9 runs x (7800 + 800) + 28800 evaluation | `humanplay run plan --config experiments/runner/full.yaml` |
| S/E-only variant, `unseen_ai` pool only (no people needed) | 61200 = 6 runs x (7800 selection + 800 probe + 800 trained evaluation + 800 matched baseline evaluation). Not the H/S/E design | a copy of `runner/full.yaml` with `conditions: [S, E]` and `evaluation.test_pools: [unseen_ai]` |
| total games of `smoke.yaml` | 14 = 6 selection + 4 probe + 2 trained evaluation + 2 matched baseline evaluation (S and E, `unseen_ai` only) | `humanplay run plan --config experiments/runner/smoke.yaml` |
| role weights | 58.8% hidden, 41.2% majority | `design.json` only |
| bootstrap | seed 20261203, 10000 replicates | `humanplay.offline.metrics` constants; `design.json` |

`manifests/main.yaml` carries the same design in the manifest schema (10 iterations x 780 games,
2400 evaluation games per condition and pool, 7 players) and stays `spec_status: placeholder`:
its game size, roles, prompt and the opponent / optimizer / explorer models are repository
defaults, not part of the supplied design, and the schema cannot express runs per condition,
the staged tournament or the two test pools. `humanplay run fresh` executes `runner/*.yaml`,
never a manifest.

## Models

| role | model | config |
|---|---|---|
| player (focal starting policy) | GPT-6-Luna, slug `openai/gpt-6-luna` | `models/player.yaml`, `runner/full.yaml: models.player` |
| opponent, optimizer | not specified by the design. Repository default: the player model, `openai/gpt-6-luna` | `models/*.yaml`, `runner/full.yaml: models` |
| explorer | not a separate model in the runner (it steers one opponent seat); `models/explorer.yaml` exists for the manifest schema | `models/explorer.yaml` |
| held-out opponent (unseen_ai pool) | not specified by the design. `full.yaml` ships the placeholder slug `placeholder/set-heldout-opponent`, and a fresh run is refused until it is replaced: `--heldout-model vendor/slug`. Must differ from player and opponent | `runner/full.yaml: models.heldout_opponent` |

The slug is the assumed OpenRouter name for GPT-6-Luna; confirm it against the OpenRouter model
list. For a fresh run any slug can be substituted without editing files:

```bash
humanplay run fresh --config experiments/runner/full.yaml --model vendor/slug --heldout-model other/slug
```

`--model` replaces the slug of the training roles only (player, opponent, optimizer) and never
the held-out opponent; `--heldout-model` is the only flag that sets the held-out opponent. A
fresh run is refused while the held-out slug is the placeholder, and `full.yaml` is also refused
from the command line until a live human adapter is connected (`human_replay.adapter:
live_human` needs your own `HumanSeatAdapter`, started from Python; see
[docs/REPRODUCTION.md](../docs/REPRODUCTION.md), section 5). Sampling values are repository
defaults, not design values.

Frozen-evaluation output is named `eval-<pool>-<condition>-run<NN>.jsonl` with the pool
hyphenated, for example `data/fresh/<run_id>/outcomes/eval-unseen-ai-S-run00.jsonl`.

## Paper values

```bash
python experiments/paper_spec/build_figure_specs.py --check   # consistency checks only
python experiments/paper_spec/build_figure_specs.py           # rewrite the spec, figure specs and manifest
```

All result values are `manuscript_reported`: copied from the manuscript, never computed from the
example archive or from a run. Index: [`paper/MANIFEST.md`](../paper/MANIFEST.md).
