# Fresh-experiment runner (`humanplay.experiment`)

Implemented in three modules that sit next to the contract package and reuse its schemas,
storage zones and `OPENROUTER_API_KEY` settings:

| module | contents |
|-|-|
| `humanplay/engine.py` | deterministic game: hidden minority vs. majority, rooms, tasks, kills, sabotage timers and repairs, body reports, emergency meetings, discussion, votes, terminal outcomes, snapshots and state hashes |
| `humanplay/models.py` | `OpenRouterChatClient` (stdlib HTTP, key from the environment only), `ScriptedChatClient` (offline, deterministic, not a model), `LLMSeat`, `ExplorerSeat` + `RarityTable`, `HumanReplaySeat` + `HumanReplayData` (archived-replay adapter), `LiveHumanSeat` (live-human adapter) |
| `humanplay/experiment.py` | config, balanced focal-seat slots, candidate generation, staged tournament, replay probes and preferences, frozen evaluation, export, CLI |

## Design

* Round = generate candidates (champion + optimizer rewrites) -> staged tournament on
  shared seeds -> replay probes on the winner's final-stage games -> feedback for the next round.
  `experiments/runner/full.yaml` is 8x40, 4x60, 2x110 = 780 selection games per round, 10 rounds
  per run (7800), plus 20 probes per round x 2 branches x 2 rollouts (800 probe games per run).
* One focal seat per game. Only that seat plays the prompt under test (player model); every
  other model seat plays the opponent prompt with the opponent model. Focal seat and focal role
  (`focal_roles`, default crew and saboteur) cycle through every seat x role combination, so
  each is used equally often (within one game) in a stage or test pool. The focal seat and
  role are written to every trace, outcome and `games_started.jsonl` line.
* `training_condition` (S, E, H, baseline) says where the prompt came from. S: every nonfocal
  seat is a model. E: exactly one nonfocal seat is the explorer, which with probability
  `explorer.override_rate` is restricted to its rarest legal response class (chosen / offered
  counts per phase and team, updated between stages); E probes also branch on a rare focal
  response. H: `human_replay.n_seats` nonfocal seats are human seats.
* Human seats need `human_replay.adapter`, and there is no default. `live_human`: people play
  through a `HumanSeatAdapter` passed to `prepare(..., live_human=...)`; the command line has
  none, so it refuses. `archived_replay`: decisions are replayed from `human_replay.path`
  (JSONL, `humanplay.human_replay.v1`, see `HumanReplayData`; unknown keys are rejected, and a
  file marked `source: synthetic_fixture` is refused unless `allow_synthetic: true`, tests
  only). Records carry `human_adapter` and per-seat `human_source`, so a replay is never
  recorded as live play.
* Seeds: everything derives from `base_seed` by hashing labels. Runs share nothing but the
  config; conditions within a run share game slots (seed, focal seat, focal role); all
  candidates of a stage play the same slots. Model sampling itself is not reproducible
  across live runs.
* Frozen evaluation: final prompts are written with hashes to `frozen_prompts.json`, read
  back and hash-checked. `test_population` is separate from `training_condition`: every
  trained prompt plays `evaluation.games_per_pool` games (800 in `full.yaml`) in each pool of
  `evaluation.test_pools`. `human_present`: human seats through the human adapter, other
  seats the training opponent. `unseen_ai`: every nonfocal seat uses `models.heldout_opponent`,
  which must be a different model from `models.opponent` and `models.player` and is never
  used in training. Each trained game is followed by a matched baseline game (same
  `match_id`, period, seed, focal seat and role, human seats, opponent family), so baseline
  and trained games are interleaved. Every evaluation trace, outcome and start line also has
  `evaluation_slot_key` (pool, seed, focal seat, focal role, period), shared by all arms on
  the slot; the offline bootstrap resamples on it.
* Started and unresolved games: a game is appended to `games_started.jsonl` before its first
  move. A game that reaches the tick limit is `status: unresolved`: `winning_team` is null
  and `score` is 0 whatever the focal role (`game.timeout_winner` is rejected). A sabotage
  timer that runs out is a real hidden win. A game cut off by the call budget or a model
  error still gets its trace and an unresolved outcome (`end_reason: interrupted`) before the
  run stops; games not yet started at that point are not started. Offline, an interrupted game
  stays in the per-started-game win denominators as not won; it is not a completed game, has
  no route class and is never used as a loss example.
* Not emitted: plan statements and plan adoption. The engine's speak intents are `accuse`,
  `defend`, `question` and `claim`; there is no `plan` intent, and neither model seats nor
  human seats (live or replayed) produce `plan_id` or `adopts_plan`. `joint_plan_adoption_rate`
  therefore requires externally annotated traces and is `not_estimable` on every trace this
  runner writes, human-present games included.

## Output (`data/fresh/<run_id>/`, `traces/fresh/<run_id>/`)

`games_started.jsonl` (one line per game, written before play), `traces/*.jsonl` (Trace; each `llm_call` event carries requested model, served model,
provider, response id, tokens, latency, request seed), `outcomes/`, `probe_outcomes/`
(GameOutcome), `replay_points/`, `preferences/`, plus `prompt_versions.jsonl`,
`tournament.jsonl`, `round_feedback.jsonl`, `explorer_rarity.jsonl`, `frozen_prompts.json`,
`config.resolved.json`, `summary.json`. Record files validate with
`humanplay validate records <kind> <file>`.

File names in `outcomes/` and `traces/`: `opt-<cond>-run<NN>-round<NN>-stage<k>.jsonl` for
selection stages and `eval-<pool>-<cond>-run<NN>.jsonl` for frozen evaluation, with the pool
name hyphenated (`unseen-ai`, `human-present`). Trained and matched baseline games of one
pool, condition and run share a file. Example from a smoke run:
`outcomes/eval-unseen-ai-S-run00.jsonl`.

## Sizes (from `humanplay run plan`)

| config | conditions x runs | selection + probe games | evaluation games | total |
|-|-|-|-|-|
| `smoke.yaml` | S, E x 1 | 2 x (3 + 2) = 10 | 2 x 1 pool x (1 + 1) = 4 | 14 |
| `full.yaml` | H, S, E x 3 | 9 x (7800 + 800) = 77400 | 9 x 2 pools x (800 + 800) = 28800 | 106200 |
| `full.yaml` with `conditions: [S, E]`, `test_pools: [unseen_ai]` | S, E x 3 | 6 x (7800 + 800) = 51600 | 6 x 1 pool x (800 + 800) = 9600 | 61200 |

The smoke total is 6 selection + 4 probe + 2 trained evaluation + 2 matched baseline
evaluation games. The S/E-only row is six trained runs x (7800 selection + 800 probe + 800
trained evaluation + 800 matched baseline evaluation); it needs no human seats and is not the
H/S/E design.

`full.yaml` ships with two runtime requirements, both reported by `run plan` under `preflight`:
a live human adapter (`human_replay.adapter: live_human`; none is available from the command
line, so pass your own `HumanSeatAdapter` to `prepare(..., live_human=...)`; the alternative is
`archived_replay` with your own `human_replay.path`) and the held-out opponent, which ships as
the placeholder slug `placeholder/set-heldout-opponent`
(`preflight.placeholder_model_roles: ["heldout_opponent"]`) and must be replaced with
`--heldout-model vendor/slug`. `--model` changes the training roles only (player, opponent,
optimizer) and never the held-out opponent. `models.opponent` and
`models.optimizer` default to the player model. The explorer has no model of its own. The
design's 240 post-freeze replay contexts per champion are not produced by the runner; its probes
are optimization-time replay points (200 per run in `full.yaml`).

## Run

`python -m humanplay run` (or `humanplay run`) is the public entry point; it passes its
arguments to this module unchanged (`python -m humanplay.experiment plan|run` remains
equivalent, without the `budget` and `preflight` blocks in the plan).

```bash
source .venv/bin/activate
python -m pytest                                                        # engine + offline end-to-end tests
python -m humanplay run plan --config experiments/runner/full.yaml      # game counts and budgets, no calls

# live smoke test: requires OPENROUTER_API_KEY (14 short games, unseen_ai pool only; hard cap of 3000 calls)
export OPENROUTER_API_KEY=...                                           # your own key
python -m humanplay run fresh --config experiments/runner/smoke.yaml
#   --model vendor/slug           overrides the training roles only: player, opponent, optimizer
#   --heldout-model vendor/slug   the only flag that overrides the held-out opponent (unseen_ai pool)

# offline pipeline check, no key, no network; output must go outside the repository
python -m humanplay run fresh --config experiments/runner/smoke.yaml --offline --out /tmp/hp-offline
```

The offline backend picks options by hashing the request. Its output is labelled
`offline_scripted` everywhere and is only a pipeline check.

Not implemented: resuming an interrupted run (an aborted run keeps the stages already
written and records `status: aborted` in `summary.json`), and a live-human front end (the
`live_human` adapter exists, but no terminal or web `HumanSeatAdapter` ships with the repository).
