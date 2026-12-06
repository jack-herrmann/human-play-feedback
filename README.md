# human-play-feedback

Course project for CS 329H (Machine Learning from Human Preferences), Stanford, Fall 2026.

## What this project is

An automated optimizer rewrites the prompt of an agent that plays a hidden-role
social-deduction game. The question is how the *source of gameplay experience* that feeds
the optimizer changes what it selects. Three sources are compared, plus a reference arm:

| condition | experience that feeds the optimizer |
|---|---|
| `H` | games with human decisions at the table |
| `S` | AI-only self-play |
| `E` | explorer-guided self-play: an explorer pushes opponent seats toward rare legal responses |
| `baseline` | none: the unoptimized starting prompt |

This repository holds four things:

1. **A runnable experiment pipeline** (`humanplay run ...`): a deterministic game engine, an
   OpenRouter model client, the optimization tournament, replay probes and frozen evaluation.
2. **Offline analysis** (`humanplay offline ...`): metrics with bootstrap intervals over game
   records, balanced example selection, and validation of the paper's figure and table values.
3. **The paper's figures and tables as structured data** (`paper/`), with a manifest.
4. **Data-release tooling** (`humanplay release ...`): a manifest of archived examples, a
   read-only import plan and a privacy checker.

### What you can and cannot reproduce from this repository

Read this before running anything. The three levels are different and are kept apart in the
commands, the file layout and the labels on every output.

| level | what it means | supported here |
|---|---|---|
| Run the implementation | the pipeline executes end to end and writes valid records | yes: offline dry run (no key) and live smoke (your OpenRouter key) |
| Recompute from records | metrics and intervals are recomputed from game records | yes, for records you supply, e.g. from your own fresh run. The repository ships **no** H/S/E per-game records |
| Verify the paper's numbers | the values in the paper are re-derived independently | **no** |

Three kinds of output exist. They are never mixed in one file, and each says what it is:

| kind | what it is | how it is labelled | what it supports |
|---|---|---|---|
| Fresh execution | games this repository plays itself: `humanplay run fresh` | `lineage.origin: fresh`; `summary.json` says `backend: openrouter` for live models or `offline_scripted` for the dry run | that the pipeline runs, and estimates for the games of that run only |
| Illustrative examples | a few games picked to show what play looks like: `offline examples`, `offline archived-examples` | `inference_scope: illustrative_only`; archived ones `is_paper_result: false` | nothing about rates or effect sizes |
| Paper specs | the paper's figure and table values, entered by hand: `paper/figure_specs/` | `manuscript_reported`, `evidence_scope: paper_result_spec` | that the entered values are well-formed and consistent with each other |

Every value under `paper/figure_specs/` is labelled `manuscript_reported`: it was copied
from the manuscript. None of those values is computed by this repository, from the example
archive, or from a fresh run. A fresh run produces new games from hosted models and is not
expected to match them. The archived examples are a small set of AI-only games from other
collections; they are not H/S/E lineages and say nothing about the size of any H/S/E effect.

## Installation

Requires Python 3.11 or newer (pinned versions were resolved on 3.13). No other system
dependency. Runtime dependencies are `pydantic` and `PyYAML` only.

```bash
git clone <repository-url> human-play-feedback
cd human-play-feedback
scripts/bootstrap.sh            # creates .venv, installs pinned dependencies and the package
source .venv/bin/activate
humanplay --version
```

## Quickstart (no API key, under a minute)

```bash
python -m pytest                                                        # full test suite, a few seconds
python -m humanplay run plan  --config experiments/runner/smoke.yaml    # game counts and budgets; no calls
python -m humanplay run fresh --config experiments/runner/smoke.yaml --offline --out /tmp/hp-offline
python -m humanplay offline paper-spec --spec experiments/paper_spec/hse-manuscript.json --out /tmp/hp-figs
```

`humanplay ...` and `python -m humanplay ...` are the same command.

`--offline` swaps the model for a scripted stand-in that picks options by hashing the
request. It exercises the whole pipeline (14 games, about 700 scripted calls, under a second)
and labels every output `offline_scripted`. Its results are not model behaviour. Offline
output must go outside the repository (`--out /tmp/...`) so it can never sit next to real
fresh data; the command is refused otherwise.

## Live OpenRouter smoke test

Requires `OPENROUTER_API_KEY`, your own key. It is read from the environment only; it is
never read from a file, written to disk or logged. Without it the command is refused before
any call.

```bash
export OPENROUTER_API_KEY=sk-or-...
python -m humanplay run plan  --config experiments/runner/smoke.yaml    # check the budget first
python -m humanplay run fresh --config experiments/runner/smoke.yaml    # live model calls
```

The smoke config runs conditions S and E once, with 5 players per game: one selection round
(2 candidates x 1 game, then 1 x 1: 3 games per condition), one replay probe per condition
(2 games), then frozen evaluation in the `unseen_ai` pool, where each trained prompt plays 1
game next to 1 matched baseline game (4 games). That is 14 short games (6 selection + 4
probe + 2 trained evaluation + 2 matched baseline evaluation), capped at 3,000 model calls.
Player, opponent and optimizer are `openai/gpt-4o-mini`; the held-out opponent is
`meta-llama/llama-3.1-8b-instruct`. `--model vendor/slug` changes the training roles only
(player, opponent, optimizer) and never the held-out opponent; `--heldout-model vendor/slug`
is the only flag that changes the held-out opponent. The two must differ. The smoke run has
no condition H and no human seats.

Output goes to `data/fresh/<run_id>/` and `traces/fresh/<run_id>/` (both git-ignored);
`summary.json` reports status, game counts, calls and tokens. Frozen-evaluation records are
written per test pool, condition and run as `eval-<pool>-<condition>-run<NN>.jsonl`, with the
pool name hyphenated: the smoke run writes `outcomes/eval-unseen-ai-S-run00.jsonl` and
`outcomes/eval-unseen-ai-E-run00.jsonl`, and traces of the same names under
`traces/fresh/<run_id>/`. Exit code 0 means the run
completed, 1 means it was refused before starting or aborted (budget or model error).

**The smoke test shows that the pipeline runs against live models. It does not test any
claim about H, S or E:** one game per cell carries no statistical information.

## Full experiments

```bash
python -m humanplay run plan --config experiments/runner/full.yaml
```

`experiments/runner/full.yaml` encodes the design in `experiments/paper_spec/design.json`:

| | per round | per run | whole design |
|---|---|---|---|
| conditions and runs | | | H, S, E x 3 independent runs = 9 trained runs |
| selection tournament | 8x40, 4x60, 2x110 = 780 games | 10 rounds = 7,800 games | 70,200 |
| replay probes | 20 probes x 2 branches x 2 rollouts = 80 games | 800 | 7,200 |
| frozen evaluation | | 800 games in each of 2 test pools, plus 800 matched baseline games each = 3,200 | 28,800 |
| total | | 11,800 | **106,200 games** |

The two test pools are `human_present` (a human seat at the table) and `unseen_ai` (every
other seat plays a held-out opponent model that took no part in training). 40,200 of the
games have a human seat: 25,800 in condition H and 14,400 in the `human_present` pool.

Two things must be supplied at run time. `run plan` reports both under `preflight`, and
`run fresh` is refused until they are met:

1. **A live human adapter.** The design is live human play, so the config says
   `human_replay.adapter: live_human`. The runner implements human seats and the adapter
   interface (`HumanSeatAdapter`), but the repository ships **no terminal or web front end**
   that implements it, so the command line cannot connect people and refuses the run. Options:
   - start the run from Python with your own adapter:
     `humanplay.experiment.prepare(cfg, ..., live_human=adapter).run()`;
   - replay archived human decisions instead: set
     `human_replay: {adapter: archived_replay, path: FILE}` (format
     `humanplay.human_replay.v1`). Every record of such a run is marked `archived_replay`,
     never live play. No such file ships with this repository, because human data is
     released as aggregates only;
   - run only the part without people: copy the config and set `conditions: [S, E]` and
     `evaluation.test_pools: [unseen_ai]`. That is **61,200 games**: 6 trained runs (S and E x 3)
     x (7,800 selection + 800 probe + 800 trained evaluation + 800 matched
     baseline evaluation) = 6 x 10,200 = 61,200. It is not the H/S/E design
     (106,200 games), needs no human adapter, and still needs the held-out opponent below.
2. **The held-out opponent model.** `models.heldout_opponent` ships as a placeholder slug
   (`placeholder/set-heldout-opponent`), and a fresh run is refused while it is a
   placeholder. Pass `--heldout-model vendor/slug` (or edit the config); it must differ from
   the player and opponent models. `--model` does not set it.

The player model is GPT-6-Luna (`openai/gpt-6-luna`, the slug assumed for it; confirm it
against the OpenRouter model list). The opponent and optimizer default to the same model;
these two defaults, all sampling values and both prompts are repository choices, not design
values. `--model vendor/slug` replaces the training roles (player, opponent, optimizer) for
one run and never the held-out opponent, which only `--heldout-model` controls. The explorer
of condition E is not a separate model: it steers one opponent seat toward its rarest legal
responses.

### What is implemented, and what needs live human input

| part | status |
|---|---|
| Live runner for S, E and the baseline in the `unseen_ai` pool | implemented and runnable from the command line with your OpenRouter key and a held-out model: the smoke config (14 games) and the S/E-only variant of the full design (61,200 games) |
| Condition H and the `human_present` pool | implemented in the runner (human seats, `live_human` and `archived_replay` adapters). Running them needs live human input through your own `HumanSeatAdapter` started from Python, or your own file of archived human decisions. Neither ships here |
| Offline analysis | every paper metric listed in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), section 5, is implemented in `humanplay offline analyze`. A row is `not_estimable`, with its reason, when the records it needs were not supplied |
| Computable from S/E `unseen_ai` records alone | `win_rate` and the E - S `win_rate_difference` in `unseen_ai`, `route_diversity`, `switching_rate`, `ejection_rate_after_targeted_accusation`, the optimization-preference share and the `diagnostic_` rows |
| Needs records with live human input | everything in `human_present`, every contrast with H (`win_rate_difference` H - S and H - E, `win_rate_interaction`, `recovery`, the same-target-voting and ejection differences), `same_target_voting_rate` (it counts what a human partner did), and `post_freeze_preference_share` / `post_freeze_skip_rate` (rater choices, supplied with `--post-freeze-preferences`; the runner does not collect them) |
| Needs externally annotated traces | `joint_plan_adoption_rate` and its H - S difference. The engine has no `plan` statement (its speak intents are accuse, defend, question, claim) and the runner writes no adoption evidence, so no trace produced here, fresh human-present play included, contains a plan opportunity. The metric is estimable only from traces annotated outside this repository with `statement` events of `intent: plan` (`plan_id` or `room`) and `human_action` events with `adopts_plan`; on runner traces the row is `not_estimable` and says so |
| Not produced by the runner | the design's 240 post-freeze replay contexts per champion, so the replay-context metrics (`unsupported_repetition_rate`, `endorsed_repetition_rate`, `unsupported_repetition_recovery`) are estimable only from replay-branch traces you supply; the runner's probes are optimization-time replay points. Resuming an interrupted run is not supported |

Details of the runner: [docs/FRESH_RUNNER.md](docs/FRESH_RUNNER.md).

## Offline analysis

No model calls and no key. The four `offline` commands and the `release` commands each have
their own input and output; none reads another's output.

| command | input | output | scope of the output |
|---|---|---|---|
| `humanplay offline analyze --outcomes F... [--traces F...] [--starts F...] [--preferences F...] [--post-freeze-preferences F...] [--experience F...] --out PATH` | `game_outcome`, `trace`, `preference`, `post_freeze_preference`, `experience_observation` records of one origin and `games_started.jsonl` start ledgers | one JSON of paper-metric and `diagnostic_` rows with eligible/success counts and two-stage bootstrap intervals (seed 20261203, 10,000 replicates); rows are `not_estimable` with a reason when evidence is absent | estimates for the records supplied, nothing else |
| `humanplay offline analyze ... --illustrative-per-cell N` | same | balanced example cells, no intervals | descriptive only, `supports_population_inference: false` |
| `humanplay offline examples --outcomes F... --per-cell N --out PATH` | `game_outcome` records with condition H / S / E / baseline | `example_set` JSON | `inference_scope: illustrative_only`; cells are equalized on purpose, so it contains no rates |
| `humanplay offline paper-spec --spec PATH [--out DIR]` | a `paper_result_spec` of manuscript-reported values | one `figure_spec` JSON per figure or table, plus a report (default `paper/figure_specs/`) | checks internal consistency of supplied values; computes nothing from records |
| `humanplay offline archived-examples [--out PATH]` | `release/data_release_manifest.yaml` | `archived_example_listing` JSON | archived AI-only examples; `is_paper_result: false`, never an H/S/E condition |
| `humanplay release manifest` | the release manifest | validation result on stdout | manifest is well-formed |
| `humanplay release plan [--hash] [--require-archive] [--out PATH]` | the release manifest and, read-only, the external archive | `import_plan` JSON | which listed files exist; imports nothing |
| `humanplay release check-export --kind ai_trace\|human_aggregate FILE` | one export file | violations on stderr, exit 1 if any | whether a file may be released |

`offline examples` refuses records that point into an archived-example collection, so an
archived game cannot be presented as an S or E game. Metric definitions are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), section 5.

## Data-release policy

Manifest: `release/data_release_manifest.yaml`. Full text: [docs/DATA_RELEASE.md](docs/DATA_RELEASE.md).

**Current state: this repository contains no game records, human or AI.** `data/` and
`traces/` hold only placeholders. The manifest's three entries are all `import_pending`
with null hashes, because the external archive drive was not mounted when the manifest was
written; `humanplay release plan` reports `archive_unavailable` until it is.

**Human data.** The policy is aggregate-only. Human transcripts are not released in any
form (`transcript_release: forbidden`); the repository contains no redacted human
transcripts and does not create redactions. The only human-derived record type that the
tooling will pass is `human_aggregate`: one number per (metric, cell), no free text, no
identifiers, game ids or timestamps, and every cell must have at least 5 participants,
games and units or it is suppressed. No `human_aggregate` file has been released yet.
The same limit applies to your own runs: a fresh run with human seats (live or replayed)
writes human decisions into its traces, and those traces must not be published. The
checker scans for identifier-shaped text; it cannot detect every personal detail in prose,
which is why human free text is excluded by structure rather than filtered.

**AI-only traces.** Full traces are large, so only selected ones are listed for full
release: two today (one explorer-acceptance game and one live-runner smoke game). The
276-game explorer-acceptance collection is listed as one compressed summary per game, not
276 transcripts. Traces written by your own fresh runs are complete (every model call with
requested and served model, tokens, latency and seed). The smoke run writes about 1.5 MB.
A full-size game writes about 150 KB of trace and records (measured on the scripted dry run),
so the full design would write roughly 16 GB. Fresh output is git-ignored and is not part of
this repository; anything you publish from it has to pass `humanplay release check-export`.

**What the archived examples are.** AI-only games from two source collections
(`explorer_acceptance`, `live_runner_smoke`), kept under their original labels with
`paper_condition: null` and `is_paper_result: false`. They show what games and traces on
the platform look like. They are not H, S, E or baseline lineages, they are not the records
behind the paper's figures, and they do not establish any of the paper's effects.

## Expected runtime and cost

Cost is tokens used times your OpenRouter price; `humanplay run plan` prints game counts
and the call cap, and `summary.json` of a finished run reports actual calls and tokens. The
figures below are estimates from offline dry runs (call counts and prompt sizes with the
scripted stand-in) and OpenRouter list prices read on 2026-12-06. Live games take different
paths, so treat them as orders of magnitude.

| run | games | model calls | time | cost |
|---|---|---|---|---|
| tests, offline dry run, offline analysis | 14 (dry run) | 0 | seconds | $0 |
| live smoke (`smoke.yaml`, `openai/gpt-4o-mini`) | 14 | about 700 expected; hard cap 3,000 | a few minutes | about $0.10 expected; under about $0.50 at the cap |
| full H + S + E (`full.yaml`, 3 runs each, both test pools) | 106,200 | about 15 million (about 143 per 7-player game; fewer in games with a human seat); no cap set | model time alone: about two weeks at 16 workers if a call takes 1 to 2 seconds. With live people, the 40,200 human-seat games set the pace instead | on the order of $2,000 at the assumed `openai/gpt-6-luna` price; depends on the slugs you choose |

Basis: about 450 to 550 prompt tokens per call; at most 120 (smoke) or 200 (full) output
tokens per player call; `openai/gpt-4o-mini` at $0.15 / $0.60 and `openai/gpt-6-luna` at
$0.10 / $0.50 per million input / output tokens. No full run has been made from this
repository, so the full-design row is an extrapolation from a 172-game scripted dry run, not
a measurement. The cost of the held-out opponent model is not included, because that model
is yours to choose. Set `execution.max_llm_calls` in the config to cap a run; a run that
hits the cap aborts and keeps what it has written.

## Schemas

Source of truth: the pydantic models in `src/humanplay/schemas/`. JSON Schemas (draft
2020-12) are exported to `docs/schemas/`; a test fails when they are stale. All models
reject unknown keys.

```bash
humanplay schemas list
humanplay validate records game_outcome data/fresh/<run_id>/outcomes/eval-unseen-ai-S-run00.jsonl
```

| schema | describes |
|---|---|
| `trace` | ordered event log of one game, including each model call |
| `game_outcome` | one row per game: seats, roles, winner, focal result |
| `replay_point` | a decision state a game can be replayed from |
| `preference` | pairwise comparison of two branches, fed to the optimizer |
| `example_set` | output of `offline examples` |
| `figure_spec`, `paper_result_spec` | structured figure or table, and the input it is built from |
| `data_release_manifest`, `import_plan`, `archived_example_listing` | release tooling |
| `human_aggregate` | the only releasable human-derived record |
| `experiment_manifest`, `model_config` | contract-level experiment description (`experiments/manifests/`, `experiments/models/`) |

Every data record carries `lineage.origin`: `fresh` (played by this repository, tied to a
`run_id` and config hash) or `archived` (read from the external archive). The two never
share a file or directory. See [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md) and
[docs/FRESH_VS_ARCHIVED.md](docs/FRESH_VS_ARCHIVED.md).

## Repository map

```text
src/humanplay/
  cli.py            the humanplay command (argument parsing only)
  engine.py         deterministic game engine
  models.py         OpenRouter client, scripted offline client, seat controllers
  experiment.py     runner: tournament, replay probes, frozen evaluation
  offline/          analysis.py, metrics.py, illustrative.py, paper_spec.py
  release/          importer.py (read-only plan), privacy.py (checker), examples.py
  schemas/          record types and JSON Schema export
  runner/           contract-level interfaces and manifest plan (HumanSeatAdapter lives here);
                    the executable runner is experiment.py
experiments/
  runner/           smoke.yaml, full.yaml: inputs of humanplay run
  paper_spec/       design.json, manuscript_values.json, build_figure_specs.py
  manifests/, models/, prompts/   contract-level description of the same design
                    (spec_status: placeholder; not what run fresh executes)
paper/              figure_specs/*.figure.json, MANIFEST.md, manifest.json
release/            data_release_manifest.yaml
data/, traces/      fresh / archive / derived zones; contents git-ignored
docs/               REPRODUCTION, FRESH_RUNNER, DATA_RELEASE, DATA_CONTRACT, ARCHITECTURE, schemas/
tests/              pytest suite
scripts/            bootstrap.sh, export_schemas.py
```

## Figure and table manifest

Full manifest with links to inputs and scripts: [paper/MANIFEST.md](paper/MANIFEST.md)
(machine-readable: `paper/manifest.json`). All files are in `paper/figure_specs/`.

| item | type | content | file |
|---|---|---|---|
| `fig-win-rates` | figure | frozen-evaluation win rate by test pool | `fig-win-rates.figure.json` |
| `fig-win-rate-contrasts` | figure | win-rate contrasts between conditions | `fig-win-rate-contrasts.figure.json` |
| `fig-explorer-recovery` | figure | share of the H-S gap recovered by E | `fig-explorer-recovery.figure.json` |
| `fig-route-diversity` | figure | route diversity by condition | `fig-route-diversity.figure.json` |
| `fig-switching-repetition` | figure | switching and unsupported repetition by condition | `fig-switching-repetition.figure.json` |
| `fig-coordination` | figure | coordination behaviour, H vs S | `fig-coordination.figure.json` |
| `fig-preference` | figure | preference share | `fig-preference.figure.json` |
| `tab-behavior-contrasts` | table | behavioural contrasts | `tab-behavior-contrasts.figure.json` |
| `tab-experience` | table | player experience, H vs S | `tab-experience.figure.json` |
| `tab-experience-contrasts` | table | player-experience contrasts, H - S | `tab-experience-contrasts.figure.json` |

All ten are built from `experiments/paper_spec/manuscript_values.json` (43 values, each
`manuscript_reported`) by `experiments/paper_spec/build_figure_specs.py`. The specs are data
(axes, series, points, intervals). The repository has no plotting code and does not
regenerate the images in the paper.

## Baseline and third-party attribution

- **Baseline arm.** The unoptimized starting prompt (`initial_prompt` in
  `experiments/runner/*.yaml`), written for this repository. In a fresh run it is evaluated
  next to every optimized prompt: each trained game has a matched baseline game with the same
  seed, focal seat and role. The baseline values in `paper/` are
  manuscript-reported like all others.
- **Models.** Fresh runs call hosted models through [OpenRouter](https://openrouter.ai)
  under your account and its terms. The design's focal model is GPT-6-Luna
  (`openai/gpt-6-luna`); the smoke config uses `openai/gpt-4o-mini`.
- **Platform components (not included).** The archived examples were produced on the
  AmogSchool platform by its TypeScript game engine and summarized by its Python analysis
  utilities. Neither is part of this repository. The engine in `src/humanplay/engine.py` was
  written for this repository and is not the platform engine, so fresh games here are not
  games on the platform.
- **Python packages.** pydantic, pydantic-core, annotated-types, typing-inspection (MIT),
  PyYAML (MIT), typing-extensions (PSF-2.0); for tests pytest, pluggy, iniconfig (MIT),
  packaging (Apache-2.0 or BSD-2-Clause), Pygments (BSD-2-Clause).

Licence and full attribution: [LICENSE.md](LICENSE.md).

## More documentation

- [docs/REPRODUCTION.md](docs/REPRODUCTION.md): exact commands and the output of each
- [docs/FRESH_RUNNER.md](docs/FRESH_RUNNER.md): runner design, seeds, output files
- [docs/DATA_RELEASE.md](docs/DATA_RELEASE.md): release manifest, privacy checker, import plan
- [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md), [docs/FRESH_VS_ARCHIVED.md](docs/FRESH_VS_ARCHIVED.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
