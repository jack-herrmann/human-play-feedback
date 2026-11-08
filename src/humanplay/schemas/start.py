"""Start ledger: one ``games_started.jsonl`` line per game, written before its first move.

The ledger is the denominator of record: a game that started and left no trace and no
outcome is still a started game. Lines are plain JSON written by the fresh runner (they
carry ``run_id`` instead of a lineage block).
"""

from __future__ import annotations

from pydantic import Field

from humanplay.schemas.common import (
    Condition,
    HumanAdapter,
    Identifier,
    Phase,
    Seat,
    StrictModel,
    TestPopulation,
    training_condition_field,
)


class GameStart(StrictModel):
    run_id: Identifier
    game_id: Identifier
    trace_id: Identifier | None = None
    experiment_id: Identifier | None = None
    training_condition: Condition = training_condition_field()
    test_population: TestPopulation | None = None
    phase: Phase
    iteration: int | None = Field(default=None, ge=0)
    seed: int = Field(ge=0)
    prompt_version_id: Identifier | None = None
    focal_seat: Seat
    focal_role: Identifier
    focal_team: Identifier | None = None
    explorer_seat: Seat | None = None
    human_adapter: HumanAdapter | None = None
    human_seats: list[Seat] = Field(default_factory=list)
    n_human_seats: int | None = Field(default=None, ge=0)
    opponent_family: Identifier | None = None
    period: int | None = Field(default=None, ge=0)
    match_id: Identifier | None = None
    evaluation_slot_key: Identifier | None = None
    parent_replay_point_id: Identifier | None = None
    started_utc: str | None = None

    @property
    def condition(self) -> Condition:
        return self.training_condition
