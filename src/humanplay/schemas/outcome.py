"""Per-game outcomes: one record per started game that reached the outcome writer.

``training_condition`` (which optimization arm produced the focal prompt) and
``test_population`` (which frozen-evaluation pool the game was played in) are separate
fields. A game that did not reach a real terminal state is ``status="unresolved"``: it has
no winner and scores zero whatever the focal role is.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from humanplay.schemas.common import (
    Condition,
    HumanAdapter,
    Identifier,
    Phase,
    Record,
    Seat,
    StrictModel,
    TestPopulation,
    evaluation_slot_key,
    training_condition_field,
)


class SeatOutcome(StrictModel):
    seat: Seat
    role: Identifier
    team: Identifier
    controller: Literal["human", "llm"]
    human_source: HumanAdapter | None = Field(
        default=None, description="For human seats: live people or an archived replay")
    llm_config_id: Identifier | None = None
    prompt_version_id: Identifier | None = None
    is_focal: bool
    is_explorer: bool = False
    survived: bool
    won: bool

    @model_validator(mode="after")
    def _controller_rule(self) -> "SeatOutcome":
        if (self.controller == "llm") != (self.llm_config_id is not None):
            raise ValueError("llm_config_id is required for llm seats and forbidden for human seats")
        if self.controller == "llm" and self.human_source is not None:
            raise ValueError("human_source is only valid for human seats")
        if self.is_explorer and (self.controller != "llm" or self.is_focal):
            raise ValueError("the explorer seat is a nonfocal llm seat")
        return self


class GameOutcome(Record):
    game_id: Identifier
    trace_id: Identifier
    experiment_id: Identifier
    training_condition: Condition = training_condition_field()
    test_population: TestPopulation | None = Field(
        default=None, description="Frozen-evaluation pool; never set for optimization games")
    phase: Phase
    iteration: int | None = Field(default=None, ge=0)
    seed: int = Field(ge=0)
    status: Literal["resolved", "unresolved"] = "resolved"
    end_reason: Identifier | None = None
    winning_team: Identifier | None = Field(default=None, description="null when unresolved")
    n_rounds: int = Field(ge=1)
    seats: list[SeatOutcome] = Field(min_length=3)
    focal_seat: Seat | None = Field(
        default=None, description="The one seat playing the prompt under test (set by the fresh runner)")
    focal_role: Identifier | None = None
    explorer_seat: Seat | None = None
    human_adapter: HumanAdapter | None = None
    opponent_family: Identifier | None = Field(
        default=None, description="Model family of the nonfocal model seats")
    period: int | None = Field(default=None, ge=0, description="Evaluation time block")
    match_id: Identifier | None = Field(
        default=None, description="Shared by a trained-prompt game and its matched baseline game")
    evaluation_slot_key: Identifier | None = Field(
        default=None,
        description="Evaluation slot (test pool, seed, focal seat, focal role, matching block); shared by "
                    "every arm on that slot. Used for cross-arm resampling; match_id pairs the baseline")
    focal_won: bool
    score: float | None = Field(default=None, ge=0.0, le=1.0, description="1 = focal win, 0 otherwise")
    metrics: dict[str, float] = Field(default_factory=dict)

    @property
    def condition(self) -> Condition:
        """Legacy name of ``training_condition``."""
        return self.training_condition

    @model_validator(mode="after")
    def _outcome_rules(self) -> "GameOutcome":
        if sorted(seat.seat for seat in self.seats) != list(range(len(self.seats))):
            raise ValueError("seats must be numbered 0..n-1 without gaps")
        if self.status == "unresolved":
            if self.winning_team is not None:
                raise ValueError("an unresolved game has no winning_team")
            if self.score != 0.0 or self.focal_won:
                raise ValueError("an unresolved game scores 0 and is not a focal win, whatever the role")
        elif self.winning_team is None:
            raise ValueError("a resolved game needs a winning_team")
        elif self.score is not None and self.score != float(self.focal_won):
            raise ValueError("score must be 1 for a focal win and 0 otherwise")
        if (self.phase is Phase.OPTIMIZATION) != (self.iteration is not None):
            raise ValueError("iteration is required for optimization games and forbidden otherwise")
        if self.phase is Phase.OPTIMIZATION and self.training_condition is Condition.BASELINE:
            raise ValueError("baseline has no optimization phase")
        if self.phase is Phase.OPTIMIZATION and self.test_population is not None:
            raise ValueError("test_population is only valid for evaluation games")
        humans = [seat for seat in self.seats if seat.controller == "human"]
        if self.test_population is None:
            if humans and self.training_condition is not Condition.H:
                raise ValueError("human-controlled seats are only valid in condition H "
                                 "or in the human_present test population")
        elif (self.test_population == "human_present") != bool(humans):
            raise ValueError("test_population human_present needs human seats; unseen_ai forbids them")
        if self.test_population == "unseen_ai" and self.opponent_family is None:
            raise ValueError("test_population unseen_ai needs the held-out opponent_family")
        sources = {seat.human_source for seat in humans}
        if self.human_adapter is not None and sources != {self.human_adapter}:
            raise ValueError("human_adapter must match human_source of every human seat")
        if self.human_adapter is None and sources - {None}:
            raise ValueError("human_adapter is required when seats declare a human_source")
        for seat in self.seats:
            if seat.won != (self.winning_team is not None and seat.team == self.winning_team):
                raise ValueError("seat.won must equal (seat.team == winning_team)")
        focal = [seat for seat in self.seats if seat.is_focal]
        if not focal:
            raise ValueError("at least one seat must be focal")
        if len({seat.team for seat in focal}) != 1:
            raise ValueError("focal seats must share one team")
        if self.focal_won != focal[0].won:
            raise ValueError("focal_won must match the focal seats' result")
        if self.focal_seat is not None:
            if [seat.seat for seat in focal] != [self.focal_seat]:
                raise ValueError("focal_seat must be the one and only is_focal seat")
            if focal[0].controller != "llm":
                raise ValueError("the focal seat is model-controlled")
            if self.focal_role is not None and self.focal_role != focal[0].role:
                raise ValueError("focal_role must be the focal seat's role")
        elif self.focal_role is not None:
            raise ValueError("focal_role needs focal_seat")
        explorers = [seat.seat for seat in self.seats if seat.is_explorer]
        if explorers != ([] if self.explorer_seat is None else [self.explorer_seat]):
            raise ValueError("explorer_seat must be the one and only is_explorer seat")
        if self.explorer_seat is not None and not (
                self.training_condition is Condition.E and self.phase is Phase.OPTIMIZATION):
            raise ValueError("an explorer seat is only valid in condition E optimization games")
        if self.evaluation_slot_key is not None:
            if self.phase is not Phase.EVALUATION:
                raise ValueError("evaluation_slot_key is only valid for evaluation games")
            if self.test_population is None or self.focal_seat is None or self.focal_role is None:
                raise ValueError("evaluation_slot_key needs test_population, focal_seat and focal_role")
            expected = evaluation_slot_key(self.test_population, self.seed, self.focal_seat, self.focal_role,
                                           self.period)
            if self.evaluation_slot_key != expected:
                raise ValueError(f"evaluation_slot_key must be {expected!r} "
                                 "(test pool, seed, focal seat, focal role, period)")
        return self
