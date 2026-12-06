"""The ``humanplay`` command.

Exit codes: 0 success, 1 validation failure, refused preflight or aborted run, 2 usage error,
4 archive unavailable (only with --require-archive).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from humanplay import __version__
from humanplay.config import ConfigError, resolve_experiment
from humanplay.io import dump_json, load_model, read_jsonl
from humanplay.paths import ZoneError, archive_root, repo_root
from humanplay.schemas import SCHEMAS, Condition, export_json_schemas

EXIT_OK, EXIT_INVALID, EXIT_ARCHIVE_UNAVAILABLE = 0, 1, 4

CONDITION_HELP = {
    Condition.H: "human-present play feeds the prompt optimizer",
    Condition.S: "AI-only self-play feeds the prompt optimizer",
    Condition.E: "explorer-guided self-play feeds the prompt optimizer",
    Condition.BASELINE: "unoptimized starting prompt",
}


def _cmd_conditions(args: argparse.Namespace) -> int:
    for condition in Condition:
        print(f"{condition.value:<9} {CONDITION_HELP[condition]}")
    return EXIT_OK


def _cmd_paths(args: argparse.Namespace) -> int:
    print(f"repo_root     {repo_root()}")
    print(f"archive_root  {archive_root() or '(HUMANPLAY_ARCHIVE_ROOT not set)'}")
    return EXIT_OK


def _cmd_schemas_list(args: argparse.Namespace) -> int:
    for name, model in SCHEMAS.items():
        print(f"{name:<20} {model.__module__}.{model.__name__}")
    return EXIT_OK


def _cmd_schemas_export(args: argparse.Namespace) -> int:
    out = Path(args.out) if args.out else repo_root() / "docs" / "schemas"
    for path in export_json_schemas(out):
        print(path)
    return EXIT_OK


def _cmd_validate_manifest(args: argparse.Namespace) -> int:
    experiment = resolve_experiment(Path(args.path), Path(args.models_dir) if args.models_dir else None)
    manifest = experiment.manifest
    print(f"ok  {manifest.experiment_id}  sha256={experiment.manifest_sha256}")
    print(f"    spec_status={manifest.spec_status}")
    print(f"    conditions={','.join(spec.condition.value for spec in manifest.conditions)}")
    return EXIT_OK


def _cmd_validate_records(args: argparse.Namespace) -> int:
    from humanplay.schemas.current import CurrentContractError, validate_fresh_as_current

    model = SCHEMAS[args.kind]
    path = Path(args.path)
    records = read_jsonl(path, model) if path.suffix == ".jsonl" else [load_model(path, model)]
    count = len(records)
    if args.kind in ("trace", "game_outcome") and not args.legacy:
        # fresh traces and outcomes must be current records: one focal model seat, one nonfocal
        # explorer in E optimization and none elsewhere, a test pool on evaluation records
        try:
            for record in records:
                validate_fresh_as_current(record)
        except CurrentContractError as error:
            print(f"invalid: {path}: {error}", file=sys.stderr)
            return EXIT_INVALID
    print(f"ok  {count} {args.kind} record(s) in {path}")
    return EXIT_OK


def _cmd_run_plan(args: argparse.Namespace) -> int:
    """Budgets of a fresh run. Reads configuration only; makes no model call."""
    if args.manifest:
        # Contract-level plan of an experiment manifest (seeds per condition). Not executable.
        from humanplay.runner import build_plan

        experiment = resolve_experiment(Path(args.manifest))
        sys.stdout.write(dump_json(build_plan(experiment)))
        return EXIT_OK

    import contextlib
    import io
    import json
    import os

    from humanplay import experiment as fresh

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = fresh.main(["plan", "--config", args.config])
    if code != EXIT_OK:
        sys.stdout.write(buffer.getvalue())
        return code
    plan = json.loads(buffer.getvalue())          # game counts, computed by the runner itself
    cfg = fresh.load_config(Path(args.config))
    placeholders = sorted(k for k, v in cfg.models.items() if v.slug.startswith("placeholder/"))
    # human seats (condition H, test pool human_present) need an explicit adapter: live_human or archived_replay
    human_missing = cfg.needs_human and cfg.human_replay.adapter is None
    live_human = cfg.needs_human and cfg.human_replay.adapter == "live_human"
    plan["budget"] = {
        "total_games": plan["total_games"],
        "max_llm_calls": cfg.execution.max_llm_calls,
        "max_llm_calls_note": (
            "hard stop: the run aborts and keeps what it has written once this many calls are made"
            if cfg.execution.max_llm_calls is not None
            else "no cap set: calls are bounded only by the game counts above"
        ),
        "max_workers": cfg.execution.max_workers,
        "models": {
            role: {
                "slug": llm.slug,
                "max_output_tokens": llm.max_output_tokens,
                "request_timeout_s": llm.request_timeout_s,
            }
            for role, llm in sorted(cfg.models.items())
        },
        "cost_note": "not estimated here: cost = tokens used x your OpenRouter price for each slug; "
                     "summary.json of a finished run reports calls and tokens (llm_usage)",
    }
    plan["preflight"] = {
        "openrouter_api_key_set": bool(os.environ.get("OPENROUTER_API_KEY")),
        "placeholder_model_roles": placeholders,
        "human_adapter": cfg.human_replay.adapter if cfg.needs_human else None,
        "human_adapter_missing": human_missing,
        "live_human_adapter_not_available_from_cli": live_human,
        "would_be_refused": (bool(placeholders) or human_missing or live_human
                             or not os.environ.get("OPENROUTER_API_KEY")),
        "note": "placeholder slugs can be replaced for one run with --model vendor/slug (player, opponent, "
                "optimizer) and --heldout-model vendor/slug (heldout_opponent)",
    }
    print(json.dumps(plan, indent=2))
    return EXIT_OK


def _cmd_run_fresh(args: argparse.Namespace) -> int:
    """Delegate to the experiment runner (``humanplay.experiment``); no logic lives here."""
    from humanplay import experiment as fresh

    argv = ["run", "--config", args.config]
    if args.offline:
        argv.append("--offline")
    if args.out:
        argv += ["--out", args.out]
    if args.model:
        argv += ["--model", args.model]
    if args.heldout_model:
        argv += ["--heldout-model", args.heldout_model]
    return fresh.main(argv)


SCOPE_NOTE = (
    "scope: H/S/E/baseline records only. Archived examples (explorer_acceptance, "
    "live_runner_smoke) are not H/S/E lineages and are listed separately by "
    "`humanplay offline archived-examples`."
)


def _release_manifest_path(arg: str | None) -> Path:
    from humanplay.release.importer import DEFAULT_MANIFEST

    return Path(arg) if arg else repo_root() / DEFAULT_MANIFEST


def _write_once_archived(out: Path, text: str) -> None:
    """Derived release/listing files go to the archived zone only and are never overwritten."""
    from humanplay.paths import check_write
    from humanplay.schemas import DataOrigin

    check_write(out, {DataOrigin.ARCHIVED}, repo_root())
    if out.exists():
        raise FileExistsError(f"{out} exists; derived files are write-once")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def _cmd_offline_archived_examples(args: argparse.Namespace) -> int:
    from humanplay.release.examples import list_archived_examples
    from humanplay.release.importer import load_manifest

    manifest = load_manifest(_release_manifest_path(args.manifest))
    listing = list_archived_examples(manifest, archive_root=Path(args.archive_root) if args.archive_root else None)
    text = dump_json(listing)
    if args.out:
        _write_once_archived(Path(args.out), text)
    else:
        sys.stdout.write(text)
    print("ARCHIVED EXAMPLES - NOT H/S/E PAPER RESULTS", file=sys.stderr)
    print(f"archive_status: {listing.archive_status}", file=sys.stderr)
    print(f"note: {listing.disclaimer}", file=sys.stderr)
    if listing.archive_status == "archive_unavailable" and args.require_archive:
        return EXIT_ARCHIVE_UNAVAILABLE
    return EXIT_OK


def _cmd_release_manifest(args: argparse.Namespace) -> int:
    from humanplay.release.importer import load_manifest

    manifest = load_manifest(_release_manifest_path(args.manifest))
    print(f"ok  {manifest.manifest_id}  archive_root={manifest.archive_root}")
    for e in manifest.entries:
        print(
            f"    {e.entry_id}: source_collection={e.source_collection.value} "
            f"source_condition={e.source_condition} phase={e.phase} pool={e.pool} "
            f"eligibility={e.eligibility} release_form={e.release_form} release_status={e.release_status}"
        )
    print(f"    human data: {manifest.human_release.release_form}, transcripts {manifest.human_release.transcript_release}")
    return EXIT_OK


def _cmd_release_plan(args: argparse.Namespace) -> int:
    from humanplay.release.importer import load_manifest, plan_import

    manifest = load_manifest(_release_manifest_path(args.manifest))
    plan = plan_import(
        manifest, archive_root=Path(args.archive_root) if args.archive_root else None, do_hash=args.hash
    )
    text = dump_json(plan)
    if args.out:
        _write_once_archived(Path(args.out), text)
    else:
        sys.stdout.write(text)
    print(f"archive_status: {plan.archive_status}", file=sys.stderr)
    if plan.archive_status == "archive_unavailable":
        print(
            f"archive_unavailable: {plan.probed_root} is not mounted. Nothing was read, imported or written; "
            "no records were created in place of the missing files.",
            file=sys.stderr,
        )
        return EXIT_ARCHIVE_UNAVAILABLE if args.require_archive else EXIT_OK
    for entry in plan.entries:
        print(f"{entry.status}: {entry.entry_id}", file=sys.stderr)
    return EXIT_OK if all(entry.status == "ready" for entry in plan.entries) else EXIT_INVALID


def _cmd_release_check_export(args: argparse.Namespace) -> int:
    from humanplay.release.privacy import check_export_file

    manifest = None
    if args.kind == "ai_trace":
        # a full trace is approved only against the release manifest (entry_id, source paths)
        from humanplay.release.importer import load_manifest

        manifest = load_manifest(_release_manifest_path(args.manifest))
    violations = check_export_file(Path(args.path), args.kind, manifest)
    for v in violations:
        print(f"violation {v.code} at {v.where or '<record>'}: {v.detail}", file=sys.stderr)
    if violations:
        print(f"refused: {len(violations)} violation(s) in {args.path}; do not release", file=sys.stderr)
        return EXIT_INVALID
    print(f"ok  {args.path} passes the {args.kind} allowlist")
    return EXIT_OK


def _cmd_offline_examples(args: argparse.Namespace) -> int:
    from humanplay.offline import illustrative
    from humanplay.release.examples import RelabelError, refuse_relabelled
    from humanplay.release.importer import load_manifest
    from humanplay.schemas import GameOutcome

    manifest_path = _release_manifest_path(None)
    if manifest_path.is_file():
        outcomes = [o for p in args.outcomes for o in read_jsonl(Path(p), GameOutcome)]
        try:
            refuse_relabelled(outcomes, load_manifest(manifest_path))
        except RelabelError as error:
            print(f"invalid: {error}", file=sys.stderr)
            return EXIT_INVALID
    try:
        example_set = illustrative.run(
            [Path(p) for p in args.outcomes],
            Path(args.out),
            per_cell=args.per_cell,
            seed=args.seed,
            allow_shortfall=args.allow_shortfall,
        )
    except (illustrative.ShortfallError, illustrative.MixedOriginError) as error:
        print(f"invalid: {error}", file=sys.stderr)
        return EXIT_INVALID
    print(f"wrote {args.out}: {len(example_set.examples)} examples in {len(example_set.cells)} cells")
    print(f"note: {example_set.disclaimer}")
    print(SCOPE_NOTE)
    return EXIT_OK


def _cmd_offline_paper_spec(args: argparse.Namespace) -> int:
    from humanplay.offline import paper_spec

    out = Path(args.out) if args.out else repo_root() / "paper" / "figure_specs"
    report = paper_spec.run(Path(args.spec), out)
    for issue in report.issues:
        where = f" [{issue.figure_id}]" if issue.figure_id else ""
        print(f"{issue.level}{where}: {issue.message}", file=sys.stderr)
    if not report.ok:
        print("invalid: no figure specs written", file=sys.stderr)
        return EXIT_INVALID
    for name in report.figure_files:
        print(out / name)
    return EXIT_OK


def _cmd_offline_analyze(args: argparse.Namespace) -> int:
    from humanplay.offline import analysis

    try:
        report = analysis.run(
            [Path(p) for p in args.outcomes],
            Path(args.out),
            trace_files=[Path(p) for p in args.traces],
            start_files=[Path(p) for p in args.starts],
            experience_files=[Path(p) for p in args.experience],
            preference_files=[Path(p) for p in args.preferences],
            post_freeze_preference_files=[Path(p) for p in args.post_freeze_preferences],
            illustrative_per_cell=args.illustrative_per_cell,
            seed=args.seed,
            n_replicates=args.replicates,
        )
    except analysis.MixedOriginError as error:
        print(f"invalid: {error}", file=sys.stderr)
        return EXIT_INVALID
    missing = sum(r.not_estimable for r in report.results)
    print(f"wrote {args.out}: mode={report.mode}, {len(report.results)} results, {missing} not estimable")
    return EXIT_OK


def _add_release_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--manifest", help="default: release/data_release_manifest.yaml")
    p.add_argument("--archive-root", help="default: $HUMANPLAY_ARCHIVE_ROOT, else the manifest's archive_root")
    p.add_argument("--out", help="write the JSON under data/derived/archived/ instead of stdout")
    p.add_argument("--require-archive", action="store_true", help="exit 4 when the archive is not mounted")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="humanplay",
        description="Experiment and data contract for the human-play-feedback project.",
    )
    parser.add_argument("--version", action="version", version=f"humanplay {__version__}")
    top = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = top.add_parser("conditions", help="list the experimental conditions")
    p.set_defaults(func=_cmd_conditions)
    p = top.add_parser("paths", help="show the repository and archive roots in use")
    p.set_defaults(func=_cmd_paths)

    schemas = top.add_parser("schemas", help="list or export JSON Schemas")
    sub = schemas.add_subparsers(dest="subcommand", required=True, metavar="SUBCOMMAND")
    p = sub.add_parser("list", help="list schema names")
    p.set_defaults(func=_cmd_schemas_list)
    p = sub.add_parser("export", help="write JSON Schema files (default: docs/schemas)")
    p.add_argument("--out", help="output directory")
    p.set_defaults(func=_cmd_schemas_export)

    validate = top.add_parser("validate", help="validate a manifest or data records")
    sub = validate.add_subparsers(dest="subcommand", required=True, metavar="SUBCOMMAND")
    p = sub.add_parser("manifest", help="validate a manifest and everything it references")
    p.add_argument("path")
    p.add_argument("--models-dir", help="default: <manifest dir>/../models")
    p.set_defaults(func=_cmd_validate_manifest)
    p = sub.add_parser("records", help="validate a .jsonl (many) or .json/.yaml (one) file")
    p.add_argument("kind", choices=sorted(SCHEMAS))
    p.add_argument("path")
    p.add_argument("--legacy", action="store_true",
                   help="trace / game_outcome: accept legacy record shapes for fresh records too "
                        "(default: fresh records must satisfy the current record contract)")
    p.set_defaults(func=_cmd_validate_records)

    run = top.add_parser(
        "run",
        help="fresh experiments through OpenRouter (your own key)",
        description="Fresh experiments. Input: a runner config (experiments/runner/*.yaml) and "
        "OPENROUTER_API_KEY. Output: data/fresh/<run_id>/ and traces/fresh/<run_id>/. "
        "Reads nothing from the archive and nothing from the paper values.",
    )
    sub = run.add_subparsers(dest="subcommand", required=True, metavar="SUBCOMMAND")
    p = sub.add_parser(
        "plan",
        help="print game counts and budgets of a fresh run (no calls made)",
        description="Print game counts, the model-call cap, worker count and model settings of a "
        "runner config, plus the preflight state. Makes no model call and writes nothing.",
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="runner config, e.g. experiments/runner/smoke.yaml")
    source.add_argument("--manifest", help="contract manifest (experiments/manifests/*.yaml): "
                        "print its seed plan instead; manifests are not executable")
    p.set_defaults(func=_cmd_run_plan)
    p = sub.add_parser(
        "fresh",
        help="play a fresh run with the experiment runner (live model calls)",
        description="Run the experiment runner (humanplay.experiment) on a runner config: "
        "optimization tournaments, replay probes, frozen evaluation. Needs OPENROUTER_API_KEY "
        "unless --offline. Live smoke test: --config experiments/runner/smoke.yaml",
    )
    p.add_argument("--config", required=True, help="runner config, e.g. experiments/runner/smoke.yaml")
    p.add_argument("--model", help="override the OpenRouter slug of the player, opponent and optimizer roles for this run")
    p.add_argument("--offline", action="store_true",
                   help="deterministic scripted backend, no network; pipeline check only (needs --out)")
    p.add_argument("--out", help="root for data/fresh and traces/fresh (default: repository root; "
                   "with --offline it must be outside the repository)")
    p.add_argument("--heldout-model", help="OpenRouter slug of the held-out opponent (unseen_ai test pool)")
    p.set_defaults(func=_cmd_run_fresh)

    offline = top.add_parser(
        "offline",
        help="offline modes (no model calls, no key)",
        description="Offline modes. No model calls. Each subcommand has its own input and output "
        "and none reads another's output: analyze and examples read H/S/E/baseline records; "
        "paper-spec reads manuscript-reported values; archived-examples reads the release manifest.",
    )
    sub = offline.add_subparsers(dest="subcommand", required=True, metavar="SUBCOMMAND")
    p = sub.add_parser(
        "examples",
        help="balanced illustrative-example selection over H/S/E/baseline records "
        "(not population inference; archived examples are under 'archived-examples')",
    )
    p.add_argument("--outcomes", nargs="+", required=True, help="game_outcome JSONL file(s)")
    p.add_argument("--per-cell", type=int, required=True, help="games per (condition, win/loss) cell")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="output ExampleSet JSON (under data/derived/...)")
    p.add_argument("--allow-shortfall", action="store_true", help="accept unbalanced cells")
    p.set_defaults(func=_cmd_offline_examples)
    p = sub.add_parser("analyze", help="metrics with a two-stage bootstrap, or balanced illustrative cells")
    p.add_argument("--outcomes", nargs="+", required=True, help="game_outcome file(s)")
    p.add_argument("--traces", nargs="*", default=[], help="trace file(s)")
    p.add_argument("--starts", nargs="*", default=[],
                   help="games_started.jsonl start ledger(s): a started game with no trace and no outcome "
                        "is counted once, as not won, in its focal stratum")
    p.add_argument("--experience", nargs="*", default=[],
                   help="experience_observation file(s): enjoyment, quit and return observations")
    p.add_argument("--preferences", nargs="*", default=[], help="preference file(s)")
    p.add_argument("--post-freeze-preferences", nargs="*", default=[],
                   help="post_freeze_preference file(s): H/S/E choices, skips, paired ratings, exposure order")
    p.add_argument("--out", required=True, help="output JSON (under data/derived/...)")
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--replicates", type=int, default=10000)
    p.add_argument("--illustrative-per-cell", type=int,
                   help="mode (a): balanced illustrative cells of this size, no population inference")
    p.set_defaults(func=_cmd_offline_analyze)
    p = sub.add_parser(
        "paper-spec",
        help="validate a paper result spec and write structured figure specs (no images)",
    )
    p.add_argument("--spec", required=True)
    p.add_argument("--out", help="output directory (default: paper/figure_specs)")
    p.set_defaults(func=_cmd_offline_paper_spec)
    p = sub.add_parser(
        "archived-examples",
        help="list archived examples from the release manifest (explorer_acceptance, "
        "live_runner_smoke); these are not H/S/E paper results",
    )
    _add_release_args(p)
    p.set_defaults(func=_cmd_offline_archived_examples)

    release = top.add_parser(
        "release",
        help="data-release manifest, import plan and privacy checks",
        description="Data release. Input: release/data_release_manifest.yaml, the external archive "
        "(read-only) or an export file. These commands validate and check; none imports or publishes.",
    )
    sub = release.add_subparsers(dest="subcommand", required=True, metavar="SUBCOMMAND")
    p = sub.add_parser("manifest", help="validate the data-release manifest")
    p.add_argument("--manifest", help="default: release/data_release_manifest.yaml")
    p.set_defaults(func=_cmd_release_manifest)
    p = sub.add_parser("plan", help="probe the archive read-only and print the import plan")
    _add_release_args(p)
    p.add_argument("--hash", action="store_true", help="also compute SHA-256 of listed files")
    p.set_defaults(func=_cmd_release_plan)
    p = sub.add_parser("check-export", help="privacy/allowlist check of an export file")
    p.add_argument("--kind", required=True, choices=["ai_trace", "human_aggregate"])
    p.add_argument("--manifest", help="release manifest an ai_trace is checked against "
                   "(default: release/data_release_manifest.yaml)")
    p.add_argument("path", help=".jsonl or .json export file")
    p.set_defaults(func=_cmd_release_check_export)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ValidationError as error:
        print(f"invalid: {error}", file=sys.stderr)
    except (ConfigError, ZoneError, FileNotFoundError, FileExistsError, ValueError) as error:  # incl. JSON errors
        print(f"invalid: {error}", file=sys.stderr)
    return EXIT_INVALID


if __name__ == "__main__":
    raise SystemExit(main())
