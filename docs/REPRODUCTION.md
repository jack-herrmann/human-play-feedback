# Reproduction guide

Exact commands, what each reads, and what each writes. Run everything from the repository
root with the virtual environment active. `humanplay ...` and `python -m humanplay ...` are
the same command.

Three different things can be meant by "reproduce". This guide covers the first two.

| | what | where |
|---|---|---|
| A | run the implementation end to end | sections 1 to 5 |
| B | recompute metrics from game records you have | section 6 |
| C | independently re-derive the numbers in the paper | not possible from this repository; see section 9 |

Keep three kinds of output apart. Fresh execution (sections 3 to 5) produces new games and is
labelled `origin: fresh`. Illustrative examples (`offline examples`, `offline
archived-examples`) show what games look like and carry no rates. Paper specs (section 7)
hold the manuscript's values, labelled `manuscript_reported`; no command computes them.

## 0. Setup

```bash
scripts/bootstrap.sh
source .venv/bin/activate
humanplay --version              # humanplay 0.1.0
```

Writes `.venv/`. Python 3.11 or newer.

## 1. Tests (no key, seconds)

```bash
python -m pytest
```

Expected: every test passes (`N passed`, no failures). Covers the engine, the runner on the scripted backend, the offline
analysis, the schemas, the release manifest and the privacy checker. No network.

## 2. Budget check (no key, no calls)

```bash
python -m humanplay run plan --config experiments/runner/smoke.yaml
python -m humanplay run plan --config experiments/runner/full.yaml
```

Reads the config only. Prints one JSON object to stdout and writes nothing. Fields:

| field | smoke.yaml | full.yaml |
|---|---|---|
| `conditions`, `n_runs` | `["S","E"]`, 1 | `["H","S","E"]`, 3 |
| `stages` | `[[2,1],[1,1]]` | `[[8,40],[4,60],[2,110]]` |
| `games_per_round`, `rounds_per_run` | 3, 1 | 780, 10 |
| `optimization_games_per_condition_run` (selection games per run) | 3 | 7800 |
| `probe_games_per_condition_run` | 2 | 800 |
| `test_pools` | `["unseen_ai"]` | `["human_present","unseen_ai"]` |
| `evaluation_games_per_trained_run_per_pool` | 1 | 800 |
| `matched_baseline_games_per_trained_run_per_pool` | 1 | 800 |
| `evaluation_games` | 4 | 28800 |
| `total_games` | 14 | 106200 |
| `budget.max_llm_calls` | 3000 (hard stop) | null (no cap) |
| `budget.max_workers` | 4 | 16 |
| `budget.models` | slug, output-token limit and timeout per role | same |
| `preflight.placeholder_model_roles` | `[]` | `["heldout_opponent"]` |
| `preflight.human_adapter` | null (no human seats) | `"live_human"` |
| `preflight.live_human_adapter_not_available_from_cli` | false | true |
| `preflight.would_be_refused` | true until `OPENROUTER_API_KEY` is set | true from the command line, see section 5 |

Arithmetic of `full.yaml`: 9 trained runs x (7800 + 800) = 77400, plus 9 runs x 2 pools x
(800 trained + 800 matched baseline) = 28800, total 106200.

Arithmetic of `smoke.yaml`: 2 trained runs (S and E) x (3 selection + 2 probe) = 10, plus
2 runs x 1 pool x (1 trained + 1 matched baseline) = 4, total 14 (6 selection, 4 probe,
2 trained evaluation, 2 baseline evaluation).

Arithmetic of the S/E-only variant of `full.yaml` (`conditions: [S, E]`,
`evaluation.test_pools: [unseen_ai]`, section 5): 6 trained runs x (7800 selection + 800
probe + 800 trained evaluation + 800 matched baseline evaluation) = 6 x 10200 = 61200.

## 3. Offline dry run (no key, under a second)

```bash
python -m humanplay run fresh --config experiments/runner/smoke.yaml --offline --out /tmp/hp-offline
```

Same runner as a live run, with a scripted stand-in instead of a model. `--out` must be
outside the repository; the command is refused otherwise. Progress lines, then a JSON summary
on stdout with `"status": "complete"`, `"backend": "offline_scripted"` and counts of 6
optimization games, 4 probe games and 4 evaluation games (14 started games, about 700
scripted calls). The same `"backend": "offline_scripted"` label is written into
`config.resolved.json`, next to the resolved config, as well as into `summary.json`. Files:

```text
/tmp/hp-offline/data/fresh/offline-<UTC stamp>-<config hash>/
  config.resolved.json  summary.json  frozen_prompts.json  games_started.jsonl
  prompt_versions.jsonl  tournament.jsonl  round_feedback.jsonl  explorer_rarity.jsonl
  outcomes/opt-{S,E}-run00-round00-stage{0,1}.jsonl
  outcomes/eval-unseen-ai-S-run00.jsonl  outcomes/eval-unseen-ai-E-run00.jsonl
  probe_outcomes/  replay_points/  preferences/
/tmp/hp-offline/traces/fresh/offline-<UTC stamp>-<config hash>/*.jsonl
```

Evaluation files are named `eval-<pool>-<condition>-run<NN>.jsonl`, with the pool name
hyphenated (`unseen-ai`, `human-present`) and the run index zero-padded; traces use the same
names. A smoke run therefore always has `outcomes/eval-unseen-ai-S-run00.jsonl`.

These are pipeline-check outputs. Scripted replies are hash-derived, not model behaviour.
Nothing in this output, or in an analysis or example set computed from it (section 6),
establishes or estimates any effect of the full study: it shows that the files are written
and validate, nothing more.

## 4. Live smoke test (requires `OPENROUTER_API_KEY`)

```bash
export OPENROUTER_API_KEY=sk-or-...
python -m humanplay run fresh --config experiments/runner/smoke.yaml
```

The key is your own and is read from the environment only. Optional: `--model vendor/slug`
replaces the training roles only (player, opponent, optimizer) and never the held-out
opponent; `--heldout-model vendor/slug` is the only flag that sets the held-out opponent of
the `unseen_ai` pool. The two must be different models.

14 games (conditions S and E, no human seats), about 700 model calls expected, hard cap
3,000; a few minutes; about $0.10 on `openai/gpt-4o-mini` (estimate, see README "Expected
runtime and cost"). Writes the same file set as section 3 under `data/fresh/<run_id>/` and
`traces/fresh/<run_id>/` in the repository, with `"backend": "openrouter"` in `summary.json`
and `config.resolved.json`. `<run_id>` is
`<UTC stamp>-<first 8 hex of the config hash>` and is printed in the summary. Each
`llm_call` trace event records the requested model, served model, provider, response id,
tokens, latency and request seed.

Exit code 0: complete. Exit code 1: refused before any call (missing key, unset model slug,
missing human adapter) or aborted (call cap or model error); an aborted run keeps the stages
already written and records `"status": "aborted"` in `summary.json`.

What it establishes: the pipeline runs against live models. It does not test the paper's
claims, and model sampling is not reproducible between live runs even with fixed seeds.

## 5. Full design (not runnable from the command line as shipped)

```bash
python -m humanplay run plan  --config experiments/runner/full.yaml
python -m humanplay run fresh --config experiments/runner/full.yaml --heldout-model vendor/slug
```

The second command is refused today, with this message:

```text
refused: condition H, test pool human_present: human_replay.adapter is live_human, but no live
HumanSeatAdapter is connected (the command line has none; pass prepare(..., live_human=adapter)).
```

Condition H and the `human_present` test pool need a person in one seat of 40,200 of the
106,200 games. The **live-human adapter is unavailable from the command line**: the interface
exists (`humanplay.runner.HumanSeatAdapter`, `human_replay.adapter: live_human`), but the
repository ships no terminal or web front end that implements it. What you can do:

| route | what to change | what you get |
|---|---|---|
| live people | write a `HumanSeatAdapter` and start the run from Python: `humanplay.experiment.prepare(cfg, offline=False, out=None, root=repo_root, live_human=adapter).run()` | the design as specified |
| archived replay | in a copy of `full.yaml`: `human_replay: {adapter: archived_replay, path: FILE, n_seats: 1}`; `FILE` is JSONL in the `humanplay.human_replay.v1` format ([FRESH_RUNNER.md](FRESH_RUNNER.md)) | H and `human_present` with replayed human decisions; every record says `archived_replay`, never live play. No such file ships with this repository |
| no people | in a copy of `full.yaml`: `conditions: [S, E]`, `evaluation.test_pools: [unseen_ai]` | 61,200 games = 6 trained runs x (7,800 selection + 800 probe + 800 trained evaluation + 800 matched baseline evaluation); S and E against a held-out model only. Runnable from the command line once the held-out model is set. Not the H/S/E design |

In every route `models.heldout_opponent` must be set (`--heldout-model vendor/slug`, or edit
the config): `full.yaml` ships it as the placeholder slug `placeholder/set-heldout-opponent`,
a run is refused while it is a placeholder, and it must differ from the player and opponent
models. The opponent and optimizer default to the player model, `openai/gpt-6-luna`;
`--model vendor/slug` replaces those three training roles and never the held-out opponent.
Size, time and cost: README "Expected runtime and cost". The full 106,200-game design has not
been run from this repository, and an interrupted run cannot be resumed.

## 6. Offline analysis of a fresh run

Set `RUN` to a run id from section 4 (for the dry run of section 3, point the paths at
`/tmp/hp-offline/...` and write the outputs under `/tmp` as well).

```bash
RUN=<run_id>
humanplay validate records game_outcome data/fresh/$RUN/outcomes/eval-unseen-ai-S-run00.jsonl

humanplay offline analyze \
  --outcomes data/fresh/$RUN/outcomes/eval-*.jsonl \
  --traces   traces/fresh/$RUN/eval-*.jsonl \
  --preferences data/fresh/$RUN/preferences/*.jsonl \
  --starts data/fresh/$RUN/games_started.jsonl \
  --out data/derived/fresh/$RUN-analysis.json

humanplay offline examples \
  --outcomes data/fresh/$RUN/outcomes/eval-*.jsonl \
  --per-cell 1 --allow-shortfall \
  --out data/derived/fresh/$RUN-examples.json
```

| command | reads | writes | prints |
|---|---|---|---|
| `validate records` | one record file | nothing | `ok  N game_outcome record(s) in ...` |
| `offline analyze` | outcomes, traces, preferences and the start ledger of one origin | one JSON: metric rows with `estimate`, `ci`, `analysis_unit`, `denominator_basis`, or `not_estimable` with a reason | `wrote ...: mode=analysis, N results, M not estimable` |
| `offline examples` | outcomes with condition H / S / E / baseline | one `example_set` JSON, `inference_scope: illustrative_only` | number of examples and cells, the disclaimer and the scope note |

Always pass `--starts data/fresh/$RUN/games_started.jsonl`. The start ledger has one line per
game, written before its first move; with it, a game that was started and then interrupted
before any trace or outcome was written stays in the denominator, counted once as not won.
Without it such a game is invisible to the analysis and drops out of the denominator.

The example set and the analysis of an offline dry run (section 3) or a smoke run (section 4)
are pipeline checks. `offline examples` output is `illustrative_only` and carries no rates,
and neither file establishes any effect of the full study.

`offline analyze` implements every paper metric (list: [ARCHITECTURE.md](ARCHITECTURE.md),
section 5). What a given set of records supports:

| records supplied | estimable | `not_estimable` |
|---|---|---|
| smoke run (section 3 or 4): S and E, `unseen_ai` only, one trained game per condition | `route_diversity` and `diagnostic_` rows; `switching_rate` and `ejection_rate_after_targeted_accusation` only when the game has an eligible event; optimization-preference share | `win_rate` and the E - S `win_rate_difference`, in `unseen_ai` too: one focal role and one slot are present, and both need the hidden and the majority focal role (`win_rate`: `no games with focal role(s) ...`; the difference: no `evaluation_slot_key` common to E and S for the missing role). Also everything in the next row's `not_estimable` column |
| S and E, `unseen_ai` only, with both focal roles on slots common to both arms (S/E-only variant) | `win_rate` and E - S `win_rate_difference` in `unseen_ai`, `route_diversity`, `switching_rate`, `ejection_rate_after_targeted_accusation`, optimization-preference share, `diagnostic_` rows | everything in `human_present`, every contrast with H, `win_rate_interaction`, `recovery`, `joint_plan_adoption_rate`, `same_target_voting_rate` |
| plus condition H and `human_present` (needs live human input or archived human decisions) | all of the above | `joint_plan_adoption_rate` and its H - S difference: still `not_estimable`, see the next row |
| plus externally annotated traces with `plan` statements (`plan_id` / `room`) and `adopts_plan` on human actions; the engine and the runner emit neither, in any condition | `joint_plan_adoption_rate`, `joint_plan_adoption_rate_difference` | |
| plus `--post-freeze-preferences FILE` (rater choices; not collected by the runner) | `post_freeze_preference_share`, `post_freeze_skip_rate` | |
| plus replay-branch traces (`context_id`, `response_variant`; not produced by the runner) | `unsupported_repetition_rate`, `endorsed_repetition_rate`, `unsupported_repetition_recovery` (the last also needs H) | |

Cross-arm contrasts use only games on `evaluation_slot_key` values common to both arms; a
win-rate contrast is `not_estimable` when the hidden or the majority role has no common slot.
Interrupted games stay in the per-started-game denominators as not won and are left out of
completed-game counts, route classes and loss examples.

Defaults of `offline analyze`: bootstrap seed 20261203, 10,000 replicates (`--seed`,
`--replicates`). With a smoke run most rows are `not_estimable` or have very wide intervals:
there is one trained game and one matched baseline game per condition. In particular the
smoke `win_rate` and the E - S `win_rate_difference` are `not_estimable`, because one focal
role and one slot are present. Output files are write-once; choose a new name to rerun.

## 7. Paper figure and table specifications

```bash
python experiments/paper_spec/build_figure_specs.py --check
humanplay offline paper-spec --spec experiments/paper_spec/hse-manuscript.json --out /tmp/hp-figs
```

| command | reads | writes | prints |
|---|---|---|---|
| `build_figure_specs.py --check` | `experiments/paper_spec/manuscript_values.json`, `design.json`, `experiments/runner/full.yaml` (must agree with the design) | nothing | `consistent: 43 values, 10 figures/tables` |
| `offline paper-spec` | `experiments/paper_spec/hse-manuscript.json` | 10 `*.figure.json` files and a report in `--out` (default `paper/figure_specs/`) | warnings on stderr, then the written paths |

Without `--check`, `build_figure_specs.py` rewrites `hse-manuscript.json`,
`paper/figure_specs/` and `paper/MANIFEST.md`. Both routes produce structured data, not
images. Input values are `manuscript_reported`: these commands check that the supplied
values are internally consistent and well-formed. They do not compute them from game
records.

## 8. Archived examples and release checks

```bash
humanplay release manifest
humanplay release plan
humanplay offline archived-examples
humanplay release check-export --kind human_aggregate FILE
humanplay release check-export --kind ai_trace FILE
```

| command | reads | writes | result without the archive drive |
|---|---|---|---|
| `release manifest` | `release/data_release_manifest.yaml` | nothing | `ok`, three entries, all `import_pending` |
| `release plan` | manifest; archive files read-only | `import_plan` JSON to stdout (or `--out` under `data/derived/archived/`) | `archive_status: archive_unavailable`, exit 0 (exit 4 with `--require-archive`) |
| `offline archived-examples` | manifest | `archived_example_listing` JSON to stdout (or `--out`) | listing with `is_paper_result: false`; stderr says `ARCHIVED EXAMPLES - NOT H/S/E PAPER RESULTS` |
| `release check-export` | one export file | nothing | `ok ...` or one line per violation and exit 1 |

The archive is an external drive that is not part of this repository. With it mounted, set
`HUMANPLAY_ARCHIVE_ROOT` or pass `--archive-root`. Converting and writing archived records
(import steps 4 and 6 in [DATA_RELEASE.md](DATA_RELEASE.md)) is not implemented, so no
archived record can be produced by these commands today.

## 9. What is not reproducible from this repository

- **The numbers in the paper.** They are entered as `manuscript_reported` values. No
  per-game H/S/E records are included, so no command here recomputes or verifies them.
- **Condition H and the human-present test pool.** The runner implements both, but they need
  live human input: a live `HumanSeatAdapter` (no front end ships here) or a file of archived
  human decisions (none is included; human data is released as aggregates only, and no
  aggregate file has been released yet). See section 5. What does run without people is the
  smoke config and the 61,200-game S/E-only variant.
- **The 240 replay contexts per champion.** The runner's replay probes are optimization-time
  replay points; it does not produce the design's post-freeze replay contexts.
- **Identical fresh games.** Engine set-up is seeded and deterministic, but hosted-model
  responses and provider routing are not, and one different action changes the rest of a game.
- **The paper's images.** Figure specifications are data; there is no plotting code.
- **Platform games.** The engine here is not the platform engine that played the archived
  examples.
