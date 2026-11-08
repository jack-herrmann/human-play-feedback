"""Load experiment manifests and model configs from YAML."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from humanplay.io import load_model
from humanplay.schemas.llm import LLMConfig
from humanplay.schemas.manifest import ExperimentManifest


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class ResolvedExperiment:
    """A manifest together with everything it references, ready for a runner."""

    manifest: ExperimentManifest
    manifest_sha256: str
    llms: dict[str, LLMConfig]
    initial_prompt: str
    manifest_path: Path


def manifest_sha256(manifest: ExperimentManifest) -> str:
    """Hash of the canonical JSON form; independent of YAML formatting and comments."""
    canonical = json.dumps(manifest.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_manifest(path: Path) -> ExperimentManifest:
    return load_model(Path(path), ExperimentManifest)


def load_llm_config(models_dir: Path, config_id: str) -> LLMConfig:
    path = Path(models_dir) / f"{config_id}.yaml"
    if not path.is_file():
        raise ConfigError(f"model config {config_id!r} not found at {path}")
    config = load_model(path, LLMConfig)
    if config.config_id != config_id:
        raise ConfigError(f"{path}: config_id is {config.config_id!r}, expected {config_id!r}")
    return config


def resolve_experiment(manifest_path: Path, models_dir: Path | None = None) -> ResolvedExperiment:
    """Load a manifest plus its model configs and initial prompt.

    ``models_dir`` defaults to ``<manifest dir>/../models``.
    """
    manifest_path = Path(manifest_path).resolve()
    manifest = load_manifest(manifest_path)
    models_dir = Path(models_dir) if models_dir else manifest_path.parent.parent / "models"
    llms = {role: load_llm_config(models_dir, config_id) for role, config_id in manifest.llms.items()}
    prompt_path = manifest_path.parent / manifest.initial_prompt_file
    if not prompt_path.is_file():
        raise ConfigError(f"initial prompt not found at {prompt_path}")
    return ResolvedExperiment(
        manifest=manifest,
        manifest_sha256=manifest_sha256(manifest),
        llms=llms,
        initial_prompt=prompt_path.read_text(encoding="utf-8"),
        manifest_path=manifest_path,
    )
