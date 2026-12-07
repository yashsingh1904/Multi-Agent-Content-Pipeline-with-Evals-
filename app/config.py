from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    """Application settings loaded from `.env`."""

    model_config = ConfigDict(
        frozen=True,
        populate_by_name=True,
        str_strip_whitespace=True,
    )

    groq_api_key: str = Field(alias="GROQ_API_KEY", min_length=1)
    pipeline_model: str = Field(alias="PIPELINE_MODEL", min_length=1)
    judge_model: str = Field(alias="JUDGE_MODEL", min_length=1)
    critic_model: str = Field(default="", alias="CRITIC_MODEL")

    max_validation_retries: int = Field(default=2, alias="MAX_VALIDATION_RETRIES", ge=0)
    max_backoff_retries: int = Field(default=4, alias="MAX_BACKOFF_RETRIES", ge=0)
    requests_per_minute: int = Field(default=20, alias="REQUESTS_PER_MINUTE", gt=0)
    cache_enabled: bool = Field(default=True, alias="CACHE_ENABLED")
    structured_mode: Literal["json_schema", "json_object"] = Field(
        default="json_schema",
        alias="STRUCTURED_MODE",
    )
    max_source_chars: int = Field(default=20_000, alias="MAX_SOURCE_CHARS", gt=0)
    pass_score: int = Field(default=8, alias="PASS_SCORE", ge=1, le=10)
    max_rounds: int = Field(default=3, alias="MAX_ROUNDS", ge=1)

    @model_validator(mode="after")
    def _default_critic_model(self) -> "Settings":
        if not self.critic_model:
            object.__setattr__(self, "critic_model", self.pipeline_model)
        return self


_OPTIONAL_KEYS = (
    "CRITIC_MODEL",
    "MAX_VALIDATION_RETRIES",
    "MAX_BACKOFF_RETRIES",
    "REQUESTS_PER_MINUTE",
    "CACHE_ENABLED",
    "STRUCTURED_MODE",
    "MAX_SOURCE_CHARS",
    "PASS_SCORE",
    "MAX_ROUNDS",
)


def load_settings(env_path: Path | str = Path(".env")) -> Settings:
    """Load configuration keys from a `.env` file."""
    values = dotenv_values(env_path)
    data: dict[str, str | None] = {
        "GROQ_API_KEY": values.get("GROQ_API_KEY"),
        "PIPELINE_MODEL": values.get("PIPELINE_MODEL"),
        "JUDGE_MODEL": values.get("JUDGE_MODEL"),
    }
    for key in _OPTIONAL_KEYS:
        value = values.get(key)
        if value is not None:
            data[key] = value
    return Settings.model_validate(data)
