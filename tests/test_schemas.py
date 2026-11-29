import json

import pytest
from pydantic import ValidationError

from conftest import archived_lineage, fresh_lineage, outcome_dict, trace_dict
from humanplay.schemas import (
    SCHEMAS,
    FigureSpec,
    GameOutcome,
    Lineage,
    LLMConfig,
    Preference,
    ReplayPoint,
    Trace,
)
from humanplay.schemas.registry import render_json_schema


def test_lineage_fresh_and_archived_are_exclusive():
    assert Lineage.model_validate(fresh_lineage()).origin == "fresh"
    assert Lineage.model_validate(archived_lineage()).origin == "archived"
    with pytest.raises(ValidationError):
        Lineage.model_validate({"origin": "fresh"})
    with pytest.raises(ValidationError):
        Lineage.model_validate({**fresh_lineage(), **archived_lineage(), "origin": "fresh"})
    with pytest.raises(ValidationError):
        Lineage.model_validate({**archived_lineage(), "run_id": "r1"})


@pytest.mark.parametrize("path", ["/abs/x", "../x", "a/../../x"])
def test_archive_ref_must_be_relative(path):
    with pytest.raises(ValidationError):
        Lineage.model_validate({"origin": "archived", "archive_ref": {"archive_id": "a", "relative_path": path}})


def test_unknown_keys_rejected():
    with pytest.raises(ValidationError):
        GameOutcome.model_validate(outcome_dict(surprise=1))


def test_model_config_has_no_credential_field():
    base = {"config_id": "m", "slug": "v/m", "temperature": 0.0, "max_output_tokens": 10}
    assert LLMConfig.model_validate(base).provider == "openrouter"
    with pytest.raises(ValidationError):
        LLMConfig.model_validate({**base, "api_key": "x"})


def test_outcome_consistency_rules():
    assert GameOutcome.model_validate(outcome_dict()).focal_won is True
    with pytest.raises(ValidationError, match="focal_won"):
        GameOutcome.model_validate(outcome_dict(focal_won=True) | {"focal_won": False})
    human = outcome_dict()
    human["seats"][0].update(controller="human", llm_config_id=None)
    with pytest.raises(ValidationError, match="condition H"):
        GameOutcome.model_validate(human)
    human["condition"] = "H"
    assert GameOutcome.model_validate(human).condition == "H"
    with pytest.raises(ValidationError, match="baseline"):
        GameOutcome.model_validate(outcome_dict(condition="baseline", phase="optimization", iteration=0))


def single_focal(**overrides):
    data = outcome_dict(focal_seat=0, focal_role="crewmate", score=1.0, **overrides)
    data["seats"][1]["is_focal"] = False
    return data


def test_training_condition_and_test_population_are_separate_fields():
    legacy = GameOutcome.model_validate(outcome_dict(condition="S"))
    assert legacy.training_condition == legacy.condition == "S" and legacy.test_population is None
    assert "condition" not in legacy.model_dump() and legacy.model_dump()["training_condition"] == "S"
    renamed = {("training_condition" if k == "condition" else k): v for k, v in outcome_dict(condition="E").items()}
    assert GameOutcome.model_validate(renamed).training_condition == "E"
    # an S-trained prompt tested with humans present: valid, and the two fields say so separately
    data = single_focal(condition="S", test_population="human_present", human_adapter="archived_replay")
    data["seats"][2].update(controller="human", llm_config_id=None, human_source="archived_replay")
    assert GameOutcome.model_validate(data).test_population == "human_present"
    with pytest.raises(ValidationError, match="human_adapter"):
        GameOutcome.model_validate({**data, "human_adapter": "live_human"})   # a replay is not live play
    with pytest.raises(ValidationError, match="unseen_ai forbids"):
        GameOutcome.model_validate({**data, "test_population": "unseen_ai", "opponent_family": "held-out"})
    with pytest.raises(ValidationError, match="needs human seats"):
        GameOutcome.model_validate(single_focal(test_population="human_present"))
    with pytest.raises(ValidationError, match="opponent_family"):
        GameOutcome.model_validate(single_focal(test_population="unseen_ai"))
    assert GameOutcome.model_validate(single_focal(test_population="unseen_ai", opponent_family="held-out"))
    with pytest.raises(ValidationError, match="only valid for evaluation"):
        GameOutcome.model_validate(single_focal(phase="optimization", iteration=0, test_population="unseen_ai",
                                                opponent_family="held-out"))
    with pytest.raises(ValidationError, match="test_population"):
        Trace.model_validate(trace_dict(phase="optimization", iteration=0, test_population="unseen_ai"))
    human_event = [{"index": 0, "round": 1, "phase": "vote", "kind": "human_action", "seat": 1}]
    assert Trace.model_validate(trace_dict(condition="E", events=human_event, test_population="human_present"))
    with pytest.raises(ValidationError, match="unseen_ai"):
        Trace.model_validate(trace_dict(condition="H", events=human_event, test_population="unseen_ai"))


def test_one_focal_seat_and_one_nonfocal_explorer_seat():
    assert GameOutcome.model_validate(single_focal()).focal_seat == 0
    with pytest.raises(ValidationError, match="one and only is_focal"):
        GameOutcome.model_validate(outcome_dict(focal_seat=0))            # two seats flagged focal
    with pytest.raises(ValidationError, match="focal_role"):
        GameOutcome.model_validate(single_focal() | {"focal_role": "impostor"})
    explorer = single_focal(condition="E", phase="optimization", iteration=0, explorer_seat=2)
    explorer["seats"][2]["is_explorer"] = True
    assert GameOutcome.model_validate(explorer).explorer_seat == 2
    two = single_focal(condition="E", phase="optimization", iteration=0, explorer_seat=2)
    two["seats"][1]["is_explorer"] = two["seats"][2]["is_explorer"] = True
    with pytest.raises(ValidationError, match="one and only is_explorer"):
        GameOutcome.model_validate(two)
    on_focal = single_focal(condition="E", phase="optimization", iteration=0, explorer_seat=0)
    on_focal["seats"][0]["is_explorer"] = True
    with pytest.raises(ValidationError, match="nonfocal"):
        GameOutcome.model_validate(on_focal)
    with pytest.raises(ValidationError, match="condition E"):
        GameOutcome.model_validate({**explorer, "condition": "S"})
    with pytest.raises(ValidationError, match="never the focal seat"):
        Trace.model_validate(trace_dict(condition="E", phase="optimization", iteration=0, focal_seat=1,
                                        explorer_seat=1))


@pytest.mark.parametrize("focal_is_crew", [True, False])
def test_unresolved_outcome_has_no_winner_and_scores_zero_for_either_role(focal_is_crew):
    data = outcome_dict(status="unresolved", winning_team=None, focal_won=False, score=0.0,
                        focal_seat=0 if focal_is_crew else 2, end_reason="max_ticks")
    for seat in data["seats"]:
        seat.update(won=False, is_focal=seat["seat"] == data["focal_seat"])
    outcome = GameOutcome.model_validate(data)
    assert outcome.winning_team is None and outcome.score == 0.0 and not outcome.focal_won
    with pytest.raises(ValidationError, match="no winning_team"):
        GameOutcome.model_validate({**data, "winning_team": "impostor"})
    with pytest.raises(ValidationError, match="scores 0"):
        GameOutcome.model_validate({**data, "score": 1.0})
    with pytest.raises(ValidationError, match="scores 0"):
        GameOutcome.model_validate({**data, "score": None})
    won = {**data, "seats": [{**s, "won": True} for s in data["seats"]]}
    with pytest.raises(ValidationError, match="seat.won"):
        GameOutcome.model_validate(won)
    with pytest.raises(ValidationError, match="needs a winning_team"):
        GameOutcome.model_validate({**data, "status": "resolved"})
    with pytest.raises(ValidationError, match="score must be"):
        GameOutcome.model_validate(outcome_dict(focal_won=True, score=0.0))


def test_trace_rules():
    assert len(Trace.model_validate(trace_dict()).events) == 2
    bad_index = trace_dict()
    bad_index["events"][1]["index"] = 5
    with pytest.raises(ValidationError, match="contiguous"):
        Trace.model_validate(bad_index)
    human_event = [{"index": 0, "round": 1, "phase": "vote", "kind": "human_action", "seat": 0}]
    with pytest.raises(ValidationError, match="condition H"):
        Trace.model_validate(trace_dict(condition="S", events=human_event))
    assert Trace.model_validate(trace_dict(condition="H", events=human_event))
    with pytest.raises(ValidationError, match="iteration"):
        Trace.model_validate(trace_dict(phase="optimization"))


def test_replay_point_and_preference_rules():
    point = {
        "lineage": fresh_lineage(),
        "replay_point_id": "rp1",
        "experiment_id": "exp",
        "trace_id": "t-g1",
        "game_id": "g1",
        "condition": "E",
        "event_index": 1,
        "round": 1,
        "seat": 0,
        "selected_by": "explorer",
        "state_sha256": "b" * 64,
    }
    assert ReplayPoint.model_validate(point)
    with pytest.raises(ValidationError):
        ReplayPoint.model_validate({**point, "condition": "S"})

    pref = {
        "lineage": fresh_lineage(),
        "preference_id": "pf1",
        "experiment_id": "exp",
        "condition": "H",
        "option_a": {"candidate_id": "a", "kind": "message", "text": "x"},
        "option_b": {"candidate_id": "b", "kind": "message", "text": "y"},
        "choice": "a",
        "source": "human",
        "annotator_id": "anon-1",
    }
    assert Preference.model_validate(pref)
    with pytest.raises(ValidationError, match="condition H"):
        Preference.model_validate({**pref, "condition": "S"})
    with pytest.raises(ValidationError, match="annotator_id"):
        Preference.model_validate({**pref, "annotator_id": None})
    with pytest.raises(ValidationError, match="different"):
        Preference.model_validate({**pref, "option_b": pref["option_a"]})


def figure_dict(**overrides):
    data = {
        "figure_id": "fig1",
        "title": "t",
        "kind": "bar",
        "evidence_scope": "paper_result_spec",
        "source_refs": ["spec.yaml#s"],
        "x": {"label": "Condition", "kind": "categorical", "categories": ["S", "E"]},
        "y": {"label": "Win rate", "unit": "rate"},
        "series": [
            {"series_id": "s", "label": "S", "condition": "S", "points": [{"x": "S", "y": 0.5}]},
        ],
    }
    data.update(overrides)
    return data


def test_figure_spec_rules():
    assert FigureSpec.model_validate(figure_dict())
    with pytest.raises(ValidationError):
        FigureSpec.model_validate({k: v for k, v in figure_dict().items() if k != "evidence_scope"})
    bad_rate = figure_dict()
    bad_rate["series"][0]["points"][0]["y"] = 1.5
    with pytest.raises(ValidationError, match="rates"):
        FigureSpec.model_validate(bad_rate)
    bad_cat = figure_dict()
    bad_cat["series"][0]["points"][0]["x"] = "Z"
    with pytest.raises(ValidationError, match="category"):
        FigureSpec.model_validate(bad_cat)
    bad_ci = figure_dict()
    bad_ci["series"][0]["points"][0].update(ci_low=0.6, ci_high=0.7)
    with pytest.raises(ValidationError, match="interval"):
        FigureSpec.model_validate(bad_ci)


def test_required_schemas_registered():
    required = {
        "experiment_manifest",
        "model_config",
        "trace",
        "game_outcome",
        "replay_point",
        "preference",
        "figure_spec",
    }
    assert required <= set(SCHEMAS)


def test_exported_json_schemas_are_current(repo):
    for name in SCHEMAS:
        path = repo / "docs" / "schemas" / f"{name}.schema.json"
        assert path.is_file(), f"run `humanplay schemas export` ({name} missing)"
        assert path.read_text() == render_json_schema(name), f"{name} schema is stale"
        assert json.loads(path.read_text())["$schema"].endswith("2020-12/schema")
