"""Current-contract checks for records written by the fresh runner.

``GameOutcome`` and ``Trace`` also accept older record shapes (several focal seats, no
``focal_seat``, evaluation games without a test pool) so that archived and legacy files
stay readable. A *current* record may not use any of those shapes, and it cannot escape a
rule by leaving a field out. These checks are applied by the fresh runner to every record
it writes and by ``humanplay validate records`` to every fresh trace and outcome.

Rules
-----
focal seat   ``focal_seat`` and ``focal_role`` are set; exactly one seat is focal and it is
             model-controlled
explorer     a condition-E optimization game has ``explorer_seat`` set and exactly one
             explorer seat, which is a nonfocal model seat; every other game has none
test pool    an evaluation record has ``test_population``
"""

from __future__ import annotations

from typing import TypeVar

from humanplay.schemas.common import Condition, DataOrigin, Phase
from humanplay.schemas.outcome import GameOutcome
from humanplay.schemas.trace import Trace

R = TypeVar("R", GameOutcome, Trace)


class CurrentContractError(ValueError):
    """A record does not satisfy the current record contract."""


def current_problems(record: GameOutcome | Trace) -> list[str]:
    """Every current-contract rule the record breaks (empty when it is a valid current record)."""
    problems: list[str] = []
    needs_explorer = record.training_condition is Condition.E and record.phase is Phase.OPTIMIZATION
    if record.focal_seat is None:
        problems.append("focal_seat is required: a current record names its one focal seat")
    if record.focal_role is None:
        problems.append("focal_role is required")
    if needs_explorer and record.explorer_seat is None:
        problems.append("explorer_seat is required: a condition E optimization game has exactly one explorer seat")
    if not needs_explorer and record.explorer_seat is not None:
        problems.append("explorer_seat is only valid in condition E optimization games")
    if record.explorer_seat is not None and record.explorer_seat == record.focal_seat:
        problems.append("the explorer seat is never the focal seat")
    if record.phase is Phase.EVALUATION and record.test_population is None:
        problems.append("test_population is required on evaluation records")
    if isinstance(record, GameOutcome):
        focal = [seat for seat in record.seats if seat.is_focal]
        if len(focal) != 1:
            problems.append(f"exactly one seat must be focal, found {len(focal)}")
        elif focal[0].controller != "llm":
            problems.append("the focal seat must be model-controlled")
        elif record.focal_seat is not None and focal[0].seat != record.focal_seat:
            problems.append("focal_seat must be the one focal seat")
        explorers = [seat for seat in record.seats if seat.is_explorer]
        if needs_explorer:
            if len(explorers) != 1:
                problems.append(f"exactly one seat must be the explorer in condition E optimization, "
                                f"found {len(explorers)}")
            elif explorers[0].is_focal or explorers[0].controller != "llm":
                problems.append("the explorer seat must be a nonfocal model seat")
            elif record.explorer_seat is not None and explorers[0].seat != record.explorer_seat:
                problems.append("explorer_seat must be the one explorer seat")
        elif explorers:
            problems.append("no seat may be an explorer outside condition E optimization")
    return problems


def validate_current(record: R) -> R:
    """Return the record, or raise ``CurrentContractError`` naming every broken rule."""
    problems = current_problems(record)
    if problems:
        raise CurrentContractError(f"{record.game_id}: not a current record: " + "; ".join(problems))
    return record


def validate_fresh_as_current(record: R) -> R:
    """Apply the current contract to fresh records; archived records keep the legacy rules."""
    return validate_current(record) if record.lineage.origin is DataOrigin.FRESH else record
