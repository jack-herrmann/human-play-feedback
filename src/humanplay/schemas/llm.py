"""Model configuration ("model config" in the data contract)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, JsonValue

from humanplay.schemas.common import SCHEMA_VERSION, Identifier, NonEmptyStr, StrictModel


class LLMConfig(StrictModel):
    """One language-model configuration. Credentials never live here (see .env.example)."""

    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    config_id: Identifier
    provider: Literal["openrouter"] = "openrouter"
    slug: NonEmptyStr = Field(description="OpenRouter model slug, e.g. 'vendor/model-name'")
    temperature: float = Field(ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_output_tokens: int = Field(gt=0)
    request_timeout_s: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    extra_body: dict[str, JsonValue] = Field(default_factory=dict)
