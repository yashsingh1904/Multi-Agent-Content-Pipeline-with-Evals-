from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings, load_settings


def test_load_settings_reads_values_from_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GROQ_API_KEY=gsk_test_key",
                "PIPELINE_MODEL=llama-3.3-70b-versatile",
                "JUDGE_MODEL=llama-3.1-8b-instant",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_file)

    assert isinstance(settings, Settings)
    assert settings.groq_api_key == "gsk_test_key"
    assert settings.pipeline_model == "llama-3.3-70b-versatile"
    assert settings.judge_model == "llama-3.1-8b-instant"
    assert settings.max_validation_retries == 2
    assert settings.max_backoff_retries == 4
    assert settings.requests_per_minute == 20
    assert settings.cache_enabled is True
    assert settings.structured_mode == "json_schema"
    assert settings.max_source_chars == 20_000
    assert settings.pass_score == 8
    assert settings.max_rounds == 3
    assert settings.critic_model == "llama-3.3-70b-versatile"
    assert settings.judge_model_2 is None
    assert settings.max_concurrent_runs == 2
    assert settings.log_content is False


def test_load_settings_overrides_optional_values(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GROQ_API_KEY=gsk_test_key",
                "PIPELINE_MODEL=llama-3.3-70b-versatile",
                "JUDGE_MODEL=llama-3.1-8b-instant",
                "JUDGE_MODEL_2=llama-3.3-70b-versatile",
                "CRITIC_MODEL=llama-3.1-70b-specdec",
                "MAX_VALIDATION_RETRIES=3",
                "MAX_BACKOFF_RETRIES=5",
                "REQUESTS_PER_MINUTE=10",
                "CACHE_ENABLED=false",
                "STRUCTURED_MODE=json_object",
                "MAX_SOURCE_CHARS=5000",
                "PASS_SCORE=9",
                "MAX_ROUNDS=4",
                "MAX_CONCURRENT_RUNS=5",
                "LOG_CONTENT=true",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_file)

    assert settings.judge_model_2 == "llama-3.3-70b-versatile"
    assert settings.critic_model == "llama-3.1-70b-specdec"
    assert settings.max_validation_retries == 3
    assert settings.max_backoff_retries == 5
    assert settings.requests_per_minute == 10
    assert settings.cache_enabled is False
    assert settings.structured_mode == "json_object"
    assert settings.max_source_chars == 5000
    assert settings.pass_score == 9
    assert settings.max_rounds == 4
    assert settings.max_concurrent_runs == 5
    assert settings.log_content is True


def test_load_settings_rejects_invalid_structured_mode(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GROQ_API_KEY=gsk_test_key",
                "PIPELINE_MODEL=llama-3.3-70b-versatile",
                "JUDGE_MODEL=llama-3.1-8b-instant",
                "STRUCTURED_MODE=xml",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_settings(env_file)


def test_load_settings_fails_when_env_file_is_missing(tmp_path: Path) -> None:
    missing_env = tmp_path / ".env"

    with pytest.raises(ValidationError):
        load_settings(missing_env)


@pytest.mark.parametrize(
    "missing_key",
    ["GROQ_API_KEY", "PIPELINE_MODEL", "JUDGE_MODEL"],
)
def test_load_settings_has_no_defaults_for_missing_keys(
    tmp_path: Path,
    missing_key: str,
) -> None:
    entries = {
        "GROQ_API_KEY": "gsk_test_key",
        "PIPELINE_MODEL": "llama-3.3-70b-versatile",
        "JUDGE_MODEL": "llama-3.1-8b-instant",
    }
    entries.pop(missing_key)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(f"{key}={value}" for key, value in entries.items()),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_settings(env_file)


@pytest.mark.parametrize("empty_value", ["", "   "])
def test_load_settings_rejects_empty_values(
    tmp_path: Path,
    empty_value: str,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                f"GROQ_API_KEY={empty_value}",
                "PIPELINE_MODEL=llama-3.3-70b-versatile",
                "JUDGE_MODEL=llama-3.1-8b-instant",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_settings(env_file)
