"""Record factories. All values are synthetic test fixtures."""

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SHA = "a" * 64


def fresh_lineage():
    return {"origin": "fresh", "run_id": "20260101T000000Z-aaaaaaaa", "manifest_sha256": SHA}


def archived_lineage():
    return {"origin": "archived", "archive_ref": {"archive_id": "arch", "relative_path": "games/x.jsonl"}}


def outcome_dict(game_id="g1", condition="S", focal_won=True, lineage=None, **overrides):
    winning = "crew" if focal_won else "impostor"
    seats = [
        {
            "seat": i,
            "role": "crewmate" if i < 2 else "impostor",
            "team": "crew" if i < 2 else "impostor",
            "controller": "llm",
            "llm_config_id": "player",
            "is_focal": i < 2,
            "survived": True,
            "won": ("crew" if i < 2 else "impostor") == winning,
        }
        for i in range(3)
    ]
    data = {
        "lineage": lineage or fresh_lineage(),
        "game_id": game_id,
        "trace_id": f"t-{game_id}",
        "experiment_id": "exp",
        "condition": condition,
        "phase": "evaluation",
        "seed": 1,
        "winning_team": winning,
        "n_rounds": 3,
        "seats": seats,
        "focal_won": focal_won,
    }
    data.update(overrides)
    return data


def trace_dict(condition="S", events=None, **overrides):
    data = {
        "lineage": fresh_lineage(),
        "trace_id": "t-g1",
        "game_id": "g1",
        "experiment_id": "exp",
        "condition": condition,
        "phase": "evaluation",
        "seed": 1,
        "prompt_version_id": "p0",
        "events": events
        if events is not None
        else [
            {"index": 0, "round": 0, "phase": "setup", "kind": "system", "content": "start"},
            {"index": 1, "round": 1, "phase": "discussion", "kind": "action", "seat": 0, "content": "hi"},
        ],
    }
    data.update(overrides)
    return data


@pytest.fixture
def repo():
    return REPO
