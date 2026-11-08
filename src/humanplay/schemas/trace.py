"""Game traces: the ordered event log of one game."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, JsonValue, model_validator

from humanplay.schemas.common import (
    Condition,
    HumanAdapter,
    Identifier,
    Phase,
    Record,
    Seat,
    Sha256,
    StrictModel,
    TestPopulation,
    evaluation_slot_key,
    training_condition_field,
)

EventKind = Literal[
    "system",
    "observation",
    "llm_call",
    "action",
    "human_action",
    "vote",
    "elimination",
    "explorer_branch",
    "game_end",
]


ResponseVariant = Literal["contradiction", "silence", "endorsement"]
"""Controlled response given to a focal request in a replay branch."""


class LLMCall(StrictModel):
    llm_config_id: Identifier
    prompt_sha256: Sha256
    response_id: str | None = None
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    latency_ms: float | None = Field(default=None, ge=0)


class TraceEvent(StrictModel):
    index: int = Field(ge=0)
    round: int = Field(ge=0)
    phase: str = Field(description="Game phase label, e.g. 'discussion' or 'vote'")
    kind: EventKind
    seat: Seat | None = None
    content: str | None = None
    payload: dict[str, JsonValue] = Field(default_factory=dict)
    llm_call: LLMCall | None = None

    @model_validator(mode="after")
    def _llm_call_rule(self) -> "TraceEvent":
        if (self.kind == "llm_call") != (self.llm_call is not None):
            raise ValueError("llm_call details are required for, and only for, kind='llm_call'")
        return self


class Trace(Record):
    trace_id: Identifier
    game_id: Identifier
    experiment_id: Identifier
    training_condition: Condition = training_condition_field()
    test_population: TestPopulation | None = Field(
        default=None, description="Frozen-evaluation pool; never set for optimization traces")
    phase: Phase
    iteration: int | None = Field(default=None, ge=0)
    seed: int = Field(ge=0)
    prompt_version_id: Identifier
    focal_seat: Seat | None = Field(
        default=None, description="The one seat playing prompt_version_id (set by the fresh runner)")
    focal_role: Identifier | None = None
    explorer_seat: Seat | None = None
    human_adapter: HumanAdapter | None = None
    opponent_family: Identifier | None = None
    evaluation_slot_key: Identifier | None = Field(
        default=None, description="Evaluation slot shared by every arm on it (see GameOutcome)")
    status: Literal["resolved", "unresolved"] = "resolved"
    parent_replay_point_id: Identifier | None = Field(
        default=None, description="Set when this trace is a branch replayed from a replay point"
    )
    context_id: Identifier | None = Field(
        default=None,
        description="Replay context this trace is a branch of; branches of one context share the "
        "decision state and differ in response_variant",
    )
    response_variant: ResponseVariant | None = Field(
        default=None, description="Controlled response given to the focal request in this replay branch")
    events: list[TraceEvent]

    @property
    def condition(self) -> Condition:
        """Legacy name of ``training_condition``."""
        return self.training_condition

    @model_validator(mode="after")
    def _trace_rules(self) -> "Trace":
        for position, event in enumerate(self.events):
            if event.index != position:
                raise ValueError("event indexes must be contiguous and start at 0")
        kinds = {event.kind for event in self.events}
        if self.response_variant is not None and self.context_id is None:
            raise ValueError("response_variant requires context_id")
        if self.phase is Phase.OPTIMIZATION and self.test_population is not None:
            raise ValueError("test_population is only valid for evaluation traces")
        if "human_action" in kinds:
            if self.test_population is None and self.training_condition is not Condition.H:
                raise ValueError("human_action events are only valid in condition H "
                                 "or in the human_present test population")
            if self.test_population == "unseen_ai":
                raise ValueError("human_action events are not valid in test_population unseen_ai")
        if "explorer_branch" in kinds and (
                self.training_condition is not Condition.E or self.test_population is not None):
            raise ValueError("explorer_branch events are only valid in condition E training games")
        if self.explorer_seat is not None and not (
                self.training_condition is Condition.E and self.phase is Phase.OPTIMIZATION):
            raise ValueError("an explorer seat is only valid in condition E optimization traces")
        if self.explorer_seat is not None and self.explorer_seat == self.focal_seat:
            raise ValueError("the explorer seat is never the focal seat")
        if self.focal_role is not None and self.focal_seat is None:
            raise ValueError("focal_role needs focal_seat")
        if (self.phase is Phase.OPTIMIZATION) != (self.iteration is not None):
            raise ValueError("iteration is required for optimization traces and forbidden otherwise")
        if self.phase is Phase.OPTIMIZATION and self.training_condition is Condition.BASELINE:
            raise ValueError("baseline has no optimization phase")
        if self.evaluation_slot_key is not None:
            if self.phase is not Phase.EVALUATION:
                raise ValueError("evaluation_slot_key is only valid for evaluation traces")
            if self.test_population is None or self.focal_seat is None or self.focal_role is None:
                raise ValueError("evaluation_slot_key needs test_population, focal_seat and focal_role")
            prefix = evaluation_slot_key(self.test_population, self.seed, self.focal_seat, self.focal_role, 0)[:-1]
            if not self.evaluation_slot_key.startswith(prefix):
                raise ValueError("evaluation_slot_key must name this trace's test pool, seed, focal seat and role")
        return self
