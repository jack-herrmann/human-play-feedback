"""Offline mode 1: balanced illustrative-example analysis.

Picks the same number of completed games from every (condition, focal_won) cell so that a
reader can look at comparable wins and losses side by side. Interrupted games are left out. Because the cells are equalized
on purpose, the output says nothing about how often anything happens. The output type
(ExampleSet) hard-codes ``inference_scope = "illustrative_only"`` and this module
computes no rate, mean, interval or test.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from pathlib import Path

from humanplay.io import dump_json, read_jsonl
from humanplay.paths import check_write, repo_root
from humanplay.schemas.common import Condition, Phase
from humanplay.schemas.examples import Example, ExampleCell, ExampleSet
from humanplay.schemas.outcome import GameOutcome


INTERRUPTED = "interrupted"


class ShortfallError(Exception):
    """A cell has fewer games than requested, so the set would not be balanced."""


class MixedOriginError(Exception):
    """Inputs mix fresh and archived records."""


def select_balanced(
    outcomes: Iterable[GameOutcome],
    *,
    per_cell: int,
    seed: int,
    source_refs: Sequence[str],
    conditions: Sequence[Condition] | None = None,
    phase: Phase | None = Phase.EVALUATION,
    allow_shortfall: bool = False,
) -> ExampleSet:
    """Deterministically choose ``per_cell`` completed games per (condition, focal_won) cell.

    Interrupted games (``end_reason = "interrupted"``) were cut off, not lost: they are not
    completed games and are never selected, so a loss cell holds completed losses only.
    """
    if per_cell < 1:
        raise ValueError("per_cell must be >= 1")
    pool = [o for o in outcomes if (phase is None or o.phase is phase) and o.end_reason != INTERRUPTED]
    if len({o.lineage.origin for o in pool}) > 1:
        raise MixedOriginError("fresh and archived outcomes must be analysed separately")
    if len({o.game_id for o in pool}) != len(pool):
        raise ValueError("duplicate game_id in inputs")
    wanted = list(conditions) if conditions else sorted({o.condition for o in pool}, key=str)

    cells, examples, short = [], [], []
    for condition in wanted:
        for focal_won in (True, False):
            members = sorted(
                (o for o in pool if o.condition is condition and o.focal_won is focal_won),
                key=lambda o: o.game_id,
            )
            rng = random.Random(f"{seed}:{condition.value}:{int(focal_won)}")
            chosen = rng.sample(members, min(per_cell, len(members)))
            if len(chosen) < per_cell:
                short.append(f"{condition.value}/{'win' if focal_won else 'loss'}")
            cells.append(
                ExampleCell(
                    condition=condition, focal_won=focal_won, requested=per_cell, selected=len(chosen)
                )
            )
            examples.extend(
                Example(
                    game_id=o.game_id,
                    trace_id=o.trace_id,
                    condition=o.condition,
                    focal_won=o.focal_won,
                    lineage=o.lineage,
                )
                for o in sorted(chosen, key=lambda o: o.game_id)
            )
    if short and not allow_shortfall:
        raise ShortfallError(f"not enough games to fill {per_cell} per cell in: {', '.join(short)}")
    return ExampleSet(
        per_cell=per_cell, seed=seed, source_refs=list(source_refs), cells=cells, examples=examples
    )


def run(
    outcome_files: Sequence[Path],
    out_path: Path,
    *,
    per_cell: int,
    seed: int,
    allow_shortfall: bool = False,
    root: Path | None = None,
) -> ExampleSet:
    """Read outcome JSONL files, select examples, write the ExampleSet JSON."""
    outcomes = [o for path in outcome_files for o in read_jsonl(Path(path), GameOutcome)]
    example_set = select_balanced(
        outcomes,
        per_cell=per_cell,
        seed=seed,
        source_refs=[str(path) for path in outcome_files],
        allow_shortfall=allow_shortfall,
    )
    out_path = Path(out_path)
    check_write(out_path, {e.lineage.origin for e in example_set.examples}, root or repo_root())
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists; derived files are write-once")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dump_json(example_set), encoding="utf-8")
    return example_set
