#!/usr/bin/env python3
"""Build the paper figure/table specs from the manuscript-reported values.

    python experiments/paper_spec/build_figure_specs.py [--check]

Reads   experiments/paper_spec/design.json            supplied experimental design
        experiments/paper_spec/manuscript_values.json supplied result values
Writes  experiments/paper_spec/hse-manuscript.json    PaperResultSpec (input of
                                                      `humanplay offline paper-spec`)
        paper/figure_specs/<id>.figure.json           one FigureSpec per figure/table
        paper/figure_specs/hse-manuscript.report.json validation report
        paper/figure_specs/hse-manuscript.values.json every plotted value with its status
        paper/manifest.json, paper/MANIFEST.md        figure/table manifest

Every number is copied from manuscript_values.json. This script computes no result: its
arithmetic only checks that the supplied numbers agree with each other and with the
runner configuration. With --check nothing is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from humanplay.offline import metrics, paper_spec
from humanplay.schemas.figure import PaperResultSpec

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
STATUS = "manuscript_reported"
SPEC_ID = "hse-manuscript"
STATUS_NOTE = (
    "value_status: manuscript_reported. Every point and interval in this spec is copied from the "
    "manuscript as supplied. None is computed from the example archive or from a run of this repository."
)
CONDITION_LABEL = {"baseline": "Unoptimized prompt", "H": "Human-present play",
                   "S": "AI-only self-play", "E": "Explorer-guided self-play"}

# figure_id -> layout. A cell is (x category, value_id). Series with `condition` are only
# used where all four arms appear (the paper-spec checker requires that).
FIGURES = [
    dict(figure_id="fig-win-rates", kind="grouped_bar", title="Frozen-evaluation win rate by test pool",
         x_label="Test pool", categories=["human_present", "unseen_ai"], y_label="Win rate (%)",
         caption="Win rate of the final prompts of H, S and E and of the unoptimized baseline on the "
                 "human-present and unseen-AI test pools.",
         series=[dict(series_id=c, label=CONDITION_LABEL[c], condition=c,
                      cells=[(p, f"win_rate.{p}.{c}") for p in ("human_present", "unseen_ai")])
                 for c in ("baseline", "H", "S", "E")],
         notes=["Design: 2400 frozen evaluation games per condition per test pool (800 per run, 3 runs); "
                "role weights 58.8% hidden, 41.2% majority. No n and no intervals were supplied for these levels "
                "beyond the design count; intervals are reported on the contrasts (fig-win-rate-contrasts)."]),
    dict(figure_id="fig-win-rate-contrasts", kind="bar", title="Win-rate contrasts between conditions",
         x_label="Contrast",
         categories=["H-S human_present", "H-S unseen_ai", "H-S interaction", "E-S human_present",
                     "E-S unseen_ai", "H-E human_present"],
         y_label="Difference in win rate (percentage points)",
         caption="Differences in win rate with their reported intervals. The interaction is the "
                 "human-present H-S difference minus the unseen-AI H-S difference.",
         series=[dict(series_id="difference", label="Difference (percentage points)", cells=[
             ("H-S human_present", "win_rate_diff.human_present.H-S"),
             ("H-S unseen_ai", "win_rate_diff.unseen_ai.H-S"),
             ("H-S interaction", "win_rate_interaction.H-S"),
             ("E-S human_present", "win_rate_diff.human_present.E-S"),
             ("E-S unseen_ai", "win_rate_diff.unseen_ai.E-S"),
             ("H-E human_present", "win_rate_diff.human_present.H-E")])],
         notes=["Bootstrap settings in the design: seed 20261203, 10000 replicates."]),
    dict(figure_id="fig-explorer-recovery", kind="bar", title="Share of the H-S gap recovered by E",
         x_label="Condition", categories=["E"], y_label="Recovery (%)",
         caption="Share of the human-present H-S win-rate gap recovered by explorer-guided self-play.",
         series=[dict(series_id="recovery", label="Recovery (%)", cells=[("E", "recovery.E")])],
         notes=["Agrees with the reported contrasts: 2.7 / 5.4 = 50.0%."]),
    dict(figure_id="fig-route-diversity", kind="bar", title="Route diversity by condition",
         x_label="Condition", categories=["H", "E", "S"], y_label="Route diversity (effective number of routes)",
         caption="Route diversity of the focal policy in each condition.",
         series=[dict(series_id="route_diversity", label="Route diversity",
                      cells=[(c, f"route_diversity.{c}") for c in "HES"])]),
    dict(figure_id="fig-switching-repetition", kind="grouped_bar",
         title="Switching and unsupported repetition by condition",
         x_label="Condition", categories=["H", "E", "S"], y_label="Share (%)",
         caption="Switching and unsupported repetition in each condition. Endorsement was reported as "
                 "approximately 71-72 in all three conditions.",
         series=[dict(series_id="switching", label="Switching (%)", cells=[(c, f"switching.{c}") for c in "HES"]),
                 dict(series_id="unsupported_repetition", label="Unsupported repetition (%)",
                      cells=[(c, f"unsupported_repetition.{c}") for c in "HES"])],
         notes=["Endorsement (value endorsement.all) is a reported range, approximately 71-72 for H, E and S, "
                "with no per-condition point value; it is listed in the values file and not drawn as a point."]),
    dict(figure_id="fig-coordination", kind="grouped_bar", title="Coordination behaviour, H vs S",
         x_label="Condition", categories=["H", "S"], y_label="Share (%)",
         caption="Joint-plan adoption and same-target voting in H and S.",
         series=[dict(series_id="joint_plan_adoption", label="Joint-plan adoption (%)",
                      cells=[(c, f"joint_plan_adoption.{c}") for c in "HS"]),
                 dict(series_id="same_target_vote", label="Same-target vote (%)",
                      cells=[(c, f"same_target_vote.{c}") for c in "HS"])]),
    dict(figure_id="tab-behavior-contrasts", kind="table", title="Behavioural contrasts",
         x_label="Metric", categories=["joint_plan_adoption", "same_target_vote", "ejection_contrast"],
         y_label="Contrast (percentage points)",
         caption="H-S differences in joint-plan adoption and same-target voting, and the ejection contrast, "
                 "with reported intervals.",
         series=[dict(series_id="h_minus_s", label="H - S difference", cells=[
             ("joint_plan_adoption", "joint_plan_adoption.H-S"), ("same_target_vote", "same_target_vote.H-S")]),
             dict(series_id="ejection_contrast", label="Ejection contrast (as reported)",
                  cells=[("ejection_contrast", "ejection_contrast")])],
         notes=["The ejection contrast was supplied as one estimate with its interval and without "
                "per-condition levels."]),
    dict(figure_id="fig-preference", kind="bar", title="Preference share",
         x_label="Condition", categories=["H", "E"], y_label="Preference share (%)",
         caption="Share of decided preferences: H 218 of 412 (exact interval), E 96 of 188.",
         series=[dict(series_id="preference_share", label="Preference share (%)",
                      cells=[("H", "preference.H"), ("E", "preference.E")])],
         notes=["H: 61 of 473 comparisons were skipped, leaving 412 decided. The H interval is the reported "
                "exact binomial interval. No interval was supplied for E."]),
    dict(figure_id="tab-experience", kind="table", title="Player experience, H vs S",
         x_label="Condition", categories=["H", "S"], y_label="Enjoyment (score); quit and return (%)",
         caption="Enjoyment, quit rate and return rate in H and S.",
         series=[dict(series_id=m, label=label, cells=[(c, f"{m}.{c}") for c in "HS"])
                 for m, label in (("enjoyment", "Enjoyment (score)"), ("quit", "Quit rate (%)"),
                                  ("return", "Return rate (%)"))]),
    dict(figure_id="tab-experience-contrasts", kind="table", title="Player-experience contrasts, H - S",
         x_label="Metric", categories=["enjoyment", "quit", "return"],
         y_label="H - S difference (score for enjoyment; percentage points for quit and return)",
         caption="H-S differences in enjoyment, quit rate and return rate with reported intervals.",
         series=[dict(series_id="h_minus_s", label="H - S difference",
                      cells=[(m, f"{m}.H-S") for m in ("enjoyment", "quit", "return")])]),
]


def load(name: str) -> dict:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def near(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol + 1e-9


def check(design: dict, values: dict[str, dict]) -> list[str]:
    """Internal-consistency checks on the supplied numbers. Returns a list of problems."""
    bad: list[str] = []

    def need(ok: bool, message: str) -> None:
        if not ok:
            bad.append(message)

    val = lambda key: values[key]["value"]  # noqa: E731
    for key, v in values.items():
        need(v.get("status") == STATUS, f"{key}: status must be {STATUS}")
        if "ci_low" in v and v["value"] is not None:
            need(v["ci_low"] <= v["value"] <= v["ci_high"], f"{key}: interval does not contain the value")

    # design arithmetic
    t = design["tournament"]
    per_round = sum(s["candidates"] * s["games"] for s in t["stages"])
    need(per_round == t["games_per_round"] == 780, "tournament games per round")
    need(per_round * design["rounds_per_run"] == t["games_per_run"], "tournament games per run")
    need(t["stages"][0]["candidates"] == design["candidates_per_round"], "candidates per round")
    ev, rp = design["frozen_evaluation"], design["replay"]
    need(ev["games_per_run_per_pool"] * design["runs_per_condition"] == ev["games_per_condition_per_pool"],
         "evaluation games per condition")
    need(rp["champions_per_condition"] == design["runs_per_condition"], "one champion per run")
    need(rp["contexts_per_champion"] * rp["champions_per_condition"] == rp["contexts_per_condition"],
         "replay contexts per condition")
    need(near(sum(design["role_weights_percent"].values()), 100.0, 0), "role weights sum to 100")
    need(design["bootstrap"] == {"seed": metrics.BOOTSTRAP_SEED, "replicates": metrics.BOOTSTRAP_REPLICATES},
         "bootstrap settings differ from humanplay.offline.metrics")

    # runner config agrees with the design
    cfg = yaml.safe_load((REPO / "experiments/runner/full.yaml").read_text(encoding="utf-8"))
    need(cfg["n_runs"] == design["runs_per_condition"], "full.yaml n_runs")
    need(cfg["optimization"]["n_rounds"] == design["rounds_per_run"], "full.yaml n_rounds")
    need(cfg["optimization"]["stages"] == t["stages"], "full.yaml stages")
    need(cfg["conditions"] == design["conditions"], "full.yaml conditions")
    need(cfg["optimization"].get("expected_games_per_round") == t["games_per_round"],
         "full.yaml expected_games_per_round")
    need(cfg["evaluation"]["games_per_pool"] == ev["games_per_run_per_pool"], "full.yaml evaluation.games_per_pool")
    need(cfg["evaluation"]["test_pools"] == ev["test_pools"], "full.yaml evaluation.test_pools")

    # reported contrasts agree with reported levels (levels have one decimal: tolerance 0.1)
    for pool in ("human_present", "unseen_ai"):
        for a, b in (("H", "S"), ("E", "S"), ("H", "E")):
            key = f"win_rate_diff.{pool}.{a}-{b}"
            if key in values:
                need(near(val(key), val(f"win_rate.{pool}.{a}") - val(f"win_rate.{pool}.{b}"), 0.1), key)
        for c in ("H", "S", "E"):
            need(values[f"win_rate.{pool}.{c}"]["n"] == ev["games_per_condition_per_pool"], f"n of {pool}.{c}")
    need(near(val("win_rate_interaction.H-S"),
              val("win_rate_diff.human_present.H-S") - val("win_rate_diff.unseen_ai.H-S"), 0.1), "interaction")
    need(near(val("recovery.E"),
              100 * val("win_rate_diff.human_present.E-S") / val("win_rate_diff.human_present.H-S"), 0.5), "recovery")
    for metric, tol in (("joint_plan_adoption", 1.0), ("same_target_vote", 1.0), ("enjoyment", 0.01),
                        ("quit", 0.1), ("return", 0.1)):
        need(near(val(f"{metric}.H-S"), val(f"{metric}.H") - val(f"{metric}.S"), tol), f"{metric} H-S")

    # preference counts
    for c in ("H", "E"):
        p = values[f"preference.{c}"]
        need(near(p["value"], 100 * p["successes"] / p["n"], 0.05), f"preference.{c} percentage")
    p = values["preference.H"]
    need(p["n"] + p["skipped"] == p["total_including_skipped"], "preference.H skipped + decided")
    low, high = metrics.clopper_pearson(p["successes"], p["n"])
    need(near(p["ci_low"], 100 * low, 0.05) and near(p["ci_high"], 100 * high, 0.05),
         f"preference.H exact interval (recomputed {100 * low:.2f}, {100 * high:.2f})")
    return bad


def build_spec(values: dict[str, dict]) -> tuple[dict, list[dict]]:
    figures, rows, used = [], [], set()
    for fig in FIGURES:
        series = []
        for s in fig["series"]:
            points = []
            for x, key in s["cells"]:
                v = values[key]
                used.add(key)
                point = {"x": x, "y": v["value"]}
                for field in ("ci_low", "ci_high", "n"):
                    if field in v:
                        point[field] = v[field]
                points.append(point)
                rows.append({"figure_id": fig["figure_id"], "series_id": s["series_id"], **point,
                             "unit": v["unit"], "value_id": key, "status": v["status"]})
            entry = {"series_id": s["series_id"], "label": s["label"], "points": points}
            if "condition" in s:
                entry["condition"] = s["condition"]
            series.append(entry)
        figures.append({
            "figure_id": fig["figure_id"], "title": fig["title"], "kind": fig["kind"],
            "x": {"label": fig["x_label"], "kind": "categorical", "categories": fig["categories"]},
            "y": {"label": fig["y_label"], "unit": "other"},
            "caption": fig["caption"], "series": series, "notes": [STATUS_NOTE, *fig.get("notes", [])],
        })
    unplotted = sorted(set(values) - used)
    if unplotted != ["endorsement.all"]:
        raise SystemExit(f"values not placed in a figure: {unplotted}")
    v = values["endorsement.all"]
    rows.append({"figure_id": "fig-switching-repetition", "series_id": None, "x": "H, E, S", "y": None,
                 "value_range": v["value_range"], "approximate": True, "unit": v["unit"],
                 "value_id": "endorsement.all", "status": v["status"], "plotted": False})
    spec = {"schema_version": "0.1.0", "spec_id": SPEC_ID,
            "title": "H / S / E manuscript-reported results (all values manuscript_reported)",
            "expected_conditions": ["baseline", "H", "S", "E"], "figures": figures}
    PaperResultSpec.model_validate(spec)
    return spec, rows


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_manifest(spec: dict, rows: list[dict]) -> None:
    script = "experiments/paper_spec/build_figure_specs.py"
    items = []
    for fig in spec["figures"]:
        fid = fig["figure_id"]
        items.append({
            "id": fid, "type": "table" if fig["kind"] == "table" else "figure", "kind": fig["kind"],
            "title": fig["title"], "value_status": STATUS, "evidence_scope": "paper_result_spec",
            "figure_spec": f"paper/figure_specs/{fid}.figure.json",
            "source_values": "experiments/paper_spec/manuscript_values.json",
            "value_ids": [r["value_id"] for r in rows if r["figure_id"] == fid],
            "paper_spec": f"experiments/paper_spec/{SPEC_ID}.json", "script": script,
        })
    manifest = {
        "schema": "humanplay.paper_manifest.v1", "spec_id": SPEC_ID, "value_status": STATUS,
        "statement": "Every value is manuscript_reported: copied from the manuscript as supplied, not computed "
                     "from the example archive or from any run of this repository.",
        "design": "experiments/paper_spec/design.json",
        "source_values": "experiments/paper_spec/manuscript_values.json",
        "paper_spec": f"experiments/paper_spec/{SPEC_ID}.json",
        "values_listing": f"paper/figure_specs/{SPEC_ID}.values.json",
        "validation_report": f"paper/figure_specs/{SPEC_ID}.report.json",
        "scripts": {"build": script, "validator": "src/humanplay/offline/paper_spec.py"},
        "commands": [f"python {script}",
                     f"humanplay offline paper-spec --spec experiments/paper_spec/{SPEC_ID}.json"],
        "items": items,
    }
    write_json(REPO / "paper/manifest.json", manifest)
    link = lambda p: f"[`{Path(p).name}`](../{p})"  # noqa: E731
    lines = [
        "# Paper figure and table manifest", "",
        "Generated by `experiments/paper_spec/build_figure_specs.py`; edit the inputs, not this file.", "",
        f"**Every value is `{STATUS}`**: copied from the manuscript as supplied. No value here is computed "
        "from the example archive or from a run of this repository. The specs are data (axes, series, points, "
        "intervals); no image is rendered.", "",
        "| item | type | title | figure spec (output) | source values (input) | paper spec (input) | script |",
        "|---|---|---|---|---|---|---|",
    ]
    for it in items:
        lines.append(f"| `{it['id']}` | {it['type']} | {it['title']} | {link(it['figure_spec'])} | "
                     f"{link(it['source_values'])} | {link(it['paper_spec'])} | {link(it['script'])} |")
    lines += ["", "## Shared files", "",
              f"- Design: {link(manifest['design'])}",
              f"- All plotted values with their status: {link(manifest['values_listing'])}",
              f"- Validation report: {link(manifest['validation_report'])}",
              f"- Validator: {link(manifest['scripts']['validator'])}",
              "- Machine-readable manifest with the value ids of each item: [`manifest.json`](manifest.json)",
              "", "## Rebuild", "", "```bash", *manifest["commands"][:1], "```", "",
              "The second route, `" + manifest["commands"][1] + "`, rewrites the same figure specs from the "
              "paper spec alone.", ""]
    (REPO / "paper/MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="run the consistency checks only; write nothing")
    args = parser.parse_args()
    design, doc = load("design.json"), load("manuscript_values.json")
    ids = [v["value_id"] for v in doc["values"]]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate value_id")
    values = {v["value_id"]: v for v in doc["values"]}
    problems = check(design, values)
    for problem in problems:
        print(f"inconsistent: {problem}", file=sys.stderr)
    if problems:
        return 1
    spec, rows = build_spec(values)
    print(f"consistent: {len(values)} values, {len(spec['figures'])} figures/tables")
    if args.check:
        return 0
    spec_path = HERE / f"{SPEC_ID}.json"
    write_json(spec_path, spec)
    out = REPO / "paper/figure_specs"
    report = paper_spec.run(spec_path, out)
    for issue in report.issues:
        print(f"{issue.level} [{issue.figure_id}]: {issue.message}", file=sys.stderr)
    if not report.ok:
        return 1
    write_json(out / f"{SPEC_ID}.values.json", {
        "schema": "humanplay.figure_values.v1", "spec_id": SPEC_ID, "value_status": STATUS,
        "source": "experiments/paper_spec/manuscript_values.json", "values": rows})
    write_manifest(spec, rows)
    print(f"wrote {len(report.figure_files)} figure specs to {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
