import copy

import pytest
import yaml
from pydantic import ValidationError

from humanplay.config import ConfigError, manifest_sha256, resolve_experiment
from humanplay.schemas import Condition, ExperimentManifest

MAIN = "experiments/manifests/main.yaml"


@pytest.fixture
def raw(repo):
    return yaml.safe_load((repo / MAIN).read_text())


def test_shipped_manifest_resolves(repo):
    experiment = resolve_experiment(repo / MAIN)
    assert {spec.condition for spec in experiment.manifest.conditions} == set(Condition)
    assert set(experiment.llms) == {"player", "opponent", "optimizer", "explorer"}
    assert experiment.manifest.spec_status == "placeholder"
    assert len(experiment.manifest_sha256) == 64


def test_hash_ignores_formatting_but_not_content(raw):
    a = ExperimentManifest.model_validate(raw)
    b = ExperimentManifest.model_validate(dict(reversed(list(raw.items()))))
    assert manifest_sha256(a) == manifest_sha256(b)
    changed = copy.deepcopy(raw)
    changed["evaluation"]["base_seed"] = 7
    assert manifest_sha256(ExperimentManifest.model_validate(changed)) != manifest_sha256(a)


def by_condition(raw, name):
    return next(c for c in raw["conditions"] if c["condition"] == name)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: by_condition(r, "H").update(human_seats=0), "human_seats"),
        (lambda r: by_condition(r, "S").update(human_seats=1), "human_seats"),
        (lambda r: by_condition(r, "E").pop("explorer"), "explorer"),
        (lambda r: by_condition(r, "S").update(explorer=by_condition(r, "E")["explorer"]), "explorer"),
        (lambda r: by_condition(r, "S")["optimization"].update(feedback_source="human_play"), "feedback_source"),
        (lambda r: by_condition(r, "baseline").update(optimization=by_condition(r, "S")["optimization"]), "baseline"),
        (lambda r: r["conditions"].append(by_condition(r, "S")), "at most once"),
        (lambda r: r["llms"].pop("explorer"), "explorer"),
        (lambda r: r["game"].update(n_players=9), "n_players"),
        (lambda r: r["game"].update(focal_team="nobody"), "focal_team"),
        (lambda r: r.update(unknown_key=1), "unknown_key"),
    ],
)
def test_manifest_rules(raw, mutate, message):
    mutate(raw)
    with pytest.raises(ValidationError, match=message):
        ExperimentManifest.model_validate(raw)


def test_missing_model_config(repo, tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        resolve_experiment(repo / MAIN, models_dir=tmp_path)
