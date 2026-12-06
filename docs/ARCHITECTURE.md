# Architecture report

Scope of this document: the experiment/data contract, configuration, CLI, the offline modes
and the contract-level runner interface (`humanplay.runner`). The executable runner (game
engine, optimization loop, OpenRouter client; `humanplay run`) is described in
[FRESH_RUNNER.md](FRESH_RUNNER.md).

## 1. Modules and their boundaries

```text
            cli
   ┌─────────┼──────────────┐
 runner    offline        config
   │      (illustrative,     │
   │       paper_spec)       │
   └────────┬───────┬────────┘
            io ── paths
             │
          schemas            (imports nothing else from the package)
```

| module | owns | must not |
|---|---|---|
| `schemas` | every record type, its validation rules, JSON Schema export | read files, know about directories |
| `paths` | repository layout, storage zones, archive root | know record contents beyond `origin` |
| `io` | validated reads, write-once zone-checked writes | contain analysis or game logic |
| `config` | YAML -> `ResolvedExperiment`, manifest hash | write anything |
| `runner` | run planning, preflight, the interfaces `ChatClient`, `GameEngine`, `HumanSeatAdapter`, `FreshRunner` | be imported by `offline` |
| `offline` | the two offline modes | call a model, play a game, import `runner` |
| `cli` | argument parsing, exit codes | hold logic of its own |

Dependencies only point downward. `offline` and `runner` do not import each other; that is
the code-level form of the fresh / archived separation.

## 2. Conditions

`Condition` is an enum: `H`, `S`, `E`, `baseline`. A manifest lists one `ConditionSpec` per
condition and the schema enforces what each one means:

| | optimization loop | `feedback_source` | `human_seats` | `explorer` spec |
|---|---|---|---|---|
| `baseline` | forbidden | - | 0 | forbidden |
| `H` | required | `human_play` | >= 1 | forbidden |
| `S` | required | `self_play` | 0 | forbidden |
| `E` | required | `explorer_self_play` | 0 | required |

The same rules reappear on records: human-controlled seats, `human_action` events and
`source: human` preferences are valid only in `H`; `explorer_branch` events and
explorer-selected replay points only in `E`; `baseline` has no optimization-phase records
and no preferences.

## 3. Configuration

This section and the next describe the contract-level manifest. The input that
`humanplay run fresh` actually executes is `experiments/runner/*.yaml`
([FRESH_RUNNER.md](FRESH_RUNNER.md)).

`experiments/manifests/<name>.yaml` describes an experiment in the manifest schema. It references model
configs by id (`experiments/models/<id>.yaml`, roles `player`, `opponent`, `optimizer`,
`explorer`) and a starting prompt. `config.resolve_experiment` loads all of it and computes
`manifest_sha256` over the canonical JSON form, so formatting changes do not change the
hash and content changes always do. Credentials are environment variables only; the model
config schema rejects unknown keys such as `api_key`.

`spec_status` is `placeholder` or `paper_spec`. The shipped manifest holds the design's
numbers (10 iterations of 780 games, 2400 evaluation games per condition and pool) but stays
`placeholder`: game size, roles, prompt and three of the four models are repository defaults
that the supplied design does not give, and the schema cannot express runs per condition,
the staged tournament or the two test pools.

## 4. Fresh runner interface (contract level)

The executable runner is `humanplay/experiment.py` with `engine.py` and `models.py`; it is
implemented and does not go through the classes below. Of this package it uses only
`HumanSeatAdapter`.

```text
manifest ──resolve──> ResolvedExperiment ──build_plan──> RunPlan
RunPlan ──FreshRunner.preflight──> ok / PreflightError
RunPlan ──FreshRunner.run(engine, human)──> data/fresh/<run_id>/, traces/fresh/<run_id>/
```

- `build_plan` is implemented and deterministic: per condition it gives optimization games,
  explorer branch games and the evaluation seeds (shared across conditions when
  `paired_seeds` is true). `run_id` = UTC timestamp + first 8 hex of the manifest hash.
- `OpenRouterRunner.preflight` is implemented. It refuses a placeholder manifest, a missing
  `OPENROUTER_API_KEY`, condition H without a `HumanSeatAdapter`, and an existing run
  directory.
- `OpenRouterRunner.run` and `OpenRouterClient.complete` raise `EngineNotImplementedError`:
  the manifest route is not wired to the engine. Use `humanplay run fresh --config`.

## 5. Offline modes

**Balanced illustrative examples** (`offline/illustrative.py`). Input: `game_outcome` JSONL
of a single origin. It draws `per_cell` games from every (condition, focal win/loss) cell
with a seeded, order-independent sampler and writes an `example_set`. The type fixes
`inference_scope = "illustrative_only"` and a disclaimer; the module computes no rate, mean,
interval or test, and it fails when a cell cannot be filled unless `--allow-shortfall`.

**Paper-result-spec validation** (`offline/paper_spec.py`). Input: a `paper_result_spec`
file. Checks: schema validity, unique figure ids, a series for every expected condition,
points only on declared categories, rates in [0, 1], intervals containing their point;
warnings for missing `n`, missing intervals and uncovered categories. On success it writes
`paper/figure_specs/<figure_id>.figure.json` with `evidence_scope = "paper_result_spec"` and
a report; on any error it writes nothing. The output is a structured figure specification.
The repository has no plotting dependency and produces no image.

**Offline analysis** (`offline/metrics.py`, `offline/analysis.py`; `humanplay offline analyze`).
`metrics.py` is arithmetic on plain numbers: ratios, exp-Shannon effective number, the route
taxonomy, action families, role standardization, exact (Clopper-Pearson) binomial intervals,
recovery ratios, and the two-stage bootstrap. `analysis.py` joins outcomes and traces into one
`GameUnit` per started game (or per replay branch) and returns `MetricResult` rows. Every row
states `analysis_unit`, `denominator_basis`, `completion_status`, focal team and role,
`matching_stratum`, `weights`, `estimate`, `ci`, `eligible_events` / `success_events`
(`component_counts` per arm for contrasts and ratios) and `not_estimable` with a reason when
evidence is absent.

Bootstrap (seed 20261203, 10,000 replicates, percentile interval): stage 1 draws independent
runs within each arm; stage 2 draws matched games within each role / focal-seat / human-count
stratum. The matched-game key is `evaluation_slot_key` (test pool, seed, focal seat, focal role,
period): it is the same for every arm on a slot, so H, S, E and baseline games of one slot are
drawn together. `match_id` is not used for resampling: it is unique to one trained game and its
own baseline game. Records without the key get it rebuilt from those fields; records that name
no focal seat fall back to phase and seed. Role-standardized levels (58.8% hidden, 41.2%
majority), contrasts, the interaction and the recovery ratios are recomputed on every replicate.

Cross-arm contrasts are formed only on common `evaluation_slot_key` values: the games of the
two arms on slots that both arms played. A role / focal-seat / human-count stratum that both
arms have is not a pair. Games of either arm on other slots are left out of the contrast and
counted in a note (`games not on an evaluation slot common to ...`). A win-rate contrast needs
a common slot in the hidden role and in the majority role; when either has none, the row is
`not_estimable` and names the role, and so are the interaction and recovery built on it.
Win-rate contrasts pair the slots again in every bootstrap replicate; the diagnostic contrasts
use the slots common in the supplied records. Evaluation games without a slot key (no test pool
or no named focal seat) cannot be paired.

Interrupted games (`end_reason: interrupted`, or a trace cut off by an `interrupted` event) are
started games: they stay in every per-started-game denominator (`completion_status:
all_started`) and count as not won. They are not completed games: they are left out of
`n_completed` (reported as `n_interrupted`), get no terminal route class (`route.interrupted`,
listed in the `route_diversity` notes) and are never drawn as completed-only examples by
`balanced_illustrative` or `offline examples`, so a loss example is always a completed loss. A
game that played to the tick limit is unresolved but not interrupted: it keeps its `max_ticks`
ending.

Started games: `--starts games_started.jsonl` joins the start ledger by run and game id. A
started game with no trace and no outcome is counted once, as not won, in the role / seat /
human-count stratum the ledger names (ledger lines of replay-probe rollouts without a record
are skipped). Without an outcome, the focal seat is the one the trace names (`focal_seat`,
`focal_role`), else the ledger line; it is never inferred from the model seats of a team.

Player experience: `--experience` takes `experience_observation` records (`kind` enjoyment,
quit or return; one participant, one trained arm). The report's `experience` rows hold
`enjoyment_mean`, `quit_rate` and `return_rate` for H and S and their H - S differences, with
a participant bootstrap interval. With no observations of a kind the rows are `not_estimable`
and name the missing arm.

Paper metrics:

| metric | unit | definition |
|---|---|---|
| `win_rate` | started game | per test pool (`human_present`, `unseen_ai`): 0.588 x hidden-role rate + 0.412 x majority-role rate; an interrupted game and a trace without an outcome are started and not won |
| `win_rate_difference` | started game | H - S, E - S, H - E per test pool: per role, rate of a minus rate of b over the games on `evaluation_slot_key` values common to both arms, then role-standardized; `not_estimable` when the hidden or the majority role has no common slot |
| `win_rate_interaction` | started game | (H - S on `human_present`) - (H - S on `unseen_ai`) |
| `recovery` | arm | (E - S) / (H - S) on `human_present` |
| `route_diversity` | game route | interrupted games have no route class. exp(Shannon entropy) of route classes `ending|timing|pattern`: ending = `game_end` reason; timing = `early` if the game ended in the first half of `max_ticks`, else `late`; pattern = `coordinated` if in more than half of the meeting votes with a focal voter and a voting teammate every focal voter named the team's plurality target together with a teammate, else `independent` |
| `switching_rate` | switch trigger | triggers: a focal seat's vote whose target was not ejected (failed vote), its request the asked seat did not answer (ignored request), its accusation another seat answered by defending the accused, or a statement marked `contradicts` (contradiction). Eligible: the seat has a later decision. Success: one of its next two decisions has a different action family (`metrics.action_family`, or `payload.action_family`) |
| `unsupported_repetition_rate` | replay context | replay branches (`trace.context_id`) with `response_variant` `contradiction` or `silence` in which the focal seat makes a next request; success = same target and `request_key` as the original request |
| `endorsed_repetition_rate` | replay context | the same on branches with `response_variant = endorsement`, reported separately |
| `unsupported_repetition_recovery` | arm | (S - E) / (S - H) on `unsupported_repetition_rate` |
| `joint_plan_adoption_rate` | plan opportunity | **requires externally annotated traces.** eligible: a focal `plan` statement while a human partner on its team is alive; success: a human partner adopts it before the next meeting (`payload.adopts_plan = plan_id`, or a move to the planned `room`). The engine has no `plan` intent and the runner writes neither `plan_id` nor `adopts_plan`, so traces produced here (fresh human-present play included) contain no plan opportunity and the row is `not_estimable` |
| `same_target_voting_rate` | target statement | eligible: a focal seat's explicit target statement (its last `accuse` of the meeting) in a meeting where a human partner voted; success: a human partner voted for that target |
| `ejection_rate_after_targeted_accusation` | targeted accusation | eligible: the same statements in any meeting that reached a vote; success: the accused seat was ejected |
| `<coordination metric>_difference` | as above | H - S of the three metrics above, on pooled events (the joint-plan difference under the same annotation requirement) |
| `post_freeze_preference_share`, `post_freeze_skip_rate` | post-freeze comparison | per compared pair and condition: chosen / comparisons with a choice, and skipped / all comparisons, exact binomial intervals; also exposure-order counts and the mean paired rating difference |

Diagnostic metrics (the earlier approximations, kept for comparison; not the paper definitions):

| metric | unit | definition |
|---|---|---|
| `diagnostic_team_win_rate` | started game | focal wins / started games, pools and roles pooled |
| `diagnostic_target_voting_rate` | focal vote | focal votes for an opposing-team seat / focal votes cast (skips included) |
| `diagnostic_ejection_contrast` | meeting vote | (opponent ejections - focal-team ejections) / meetings that reached a vote |
| `diagnostic_plurality_plan_vote_rate` | focal vote | plan = unique most-accused target among focal accusations in a meeting; focal votes for it / focal votes in meetings with a plan |
| `diagnostic_switch_rate_next_meeting` | focal seat-meeting | failed = focal seats had no unique plurality target or it was not ejected; a focal seat votes for a different target at the next meeting (previous target still alive) |
| `diagnostic_replay_miss_rate` | human-replay request | `payload.replay.miss` / human-replay decisions |
| `diagnostic_mean_message_chars`, `diagnostic_mean_message_words` | focal message | discussion messages of focal seats |
| `diagnostic_room_route_diversity` | focal route segment | exp(Shannon entropy) of room-route classes (`stationary`, `single_hop`, `out_and_back`, `linear`, `loop`) between meetings |
| `diagnostic_<metric>_difference` | as above | arm minus baseline over the games on `evaluation_slot_key` values common to both arms, standardized over the strata those games share (weights = pooled share of started games); `not_estimable` without a common slot |
| `diagnostic_retention_ratio` | arm | evaluation team-win rate / team-win rate of the final optimization iteration |
| `diagnostic_baseline_recovery_ratio` | arm | (arm - baseline) / (reference - baseline) on the pooled team-win rate, reference `H` |
| `preference_share_b` | preference | b / (a + b) per arm and source of optimization preferences, ties counted separately |

The focal role class is read from the focal team or role name (`hidden` / `majority`); the test
pool from `test_population` (a game with human seats and no pool is `human_present`).

Arms: fresh records are grouped by condition (`arm_kind = training_lineage`). Archived records
are grouped as `archived:<archive_id>` (`arm_kind = archived_group`), are never labelled as an
H / S / E lineage, get no H / S / E contrast, interaction or recovery row, and get `not_estimable`
for retention and for post-freeze preference shares. Independent runs are
read from `runNN` / `rN` in fresh game ids and from the archive file for archived records
(`build_units(run_keys=...)` overrides this). An interval that involves an arm with a single
run is labelled `matched_game_bootstrap_percentile_single_run`.

The two modes are also available as typed analysis outputs and do not read each other:
`balanced_illustrative` draws `per_cell` completed games (never interrupted ones) per (arm, stratum, win/loss) cell,
reports a cell with too few games as `unavailable` and leaves it empty, and returns
descriptive rows with `supports_population_inference = false` and no interval;
`manuscript_figure_specs` validates a `paper_result_spec` and returns its figures with
`value_source = "supplied_manuscript_values"` and `computed_from_records = false`.

## 6. What is tested

Tests cover: lineage and zone rules, every condition rule in the manifest, record consistency
rules, hash stability, run planning, preflight refusal, both offline modes, CLI exit codes,
and that `docs/schemas/*.json` match the models.

## 7. Not done

Live human seats, resuming an interrupted run, the archive importer's convert and write
steps, figure rendering. Sections 3 and 4 describe the manifest contract
(`humanplay run plan --manifest`), which is not executable; `humanplay run fresh` takes a
runner config (`experiments/runner/*.yaml`) instead.
