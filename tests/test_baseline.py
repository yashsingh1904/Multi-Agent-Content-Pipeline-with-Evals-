from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app import baseline as baseline_module
from app.baseline import BASELINE_PROMPT, PROMPT_VERSION, baseline
import app.llm as llm_module
from app.llm import set_transport
from app.schemas import Draft


def _chat_completion_payload(
    content: str,
    model: str = "llama-3.3-70b-versatile",
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-baseline-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
        },
    }


def _write_env(tmp_path: Path, **overrides: str) -> None:
    config = {
        "GROQ_API_KEY": "gsk_test_key",
        "PIPELINE_MODEL": "llama-3.3-70b-versatile",
        "JUDGE_MODEL": "llama-3.1-8b-instant",
        "CACHE_ENABLED": "false",
        "MAX_SOURCE_CHARS": "200",
    }
    config.update(overrides)
    (tmp_path / ".env").write_text(
        "\n".join(f"{k}={v}" for k, v in config.items()),
        encoding="utf-8",
    )


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.chdir(tmp_path)
    _write_env(tmp_path)
    monkeypatch.setattr(llm_module, "_bucket", None)
    monkeypatch.setattr(llm_module, "_bucket_rpm", None)
    set_transport(None)
    yield
    set_transport(None)


def test_baseline_makes_exactly_one_llm_call() -> None:
    assert PROMPT_VERSION == "v1"
    assert isinstance(BASELINE_PROMPT, str)

    expected = Draft(
        title="Widget 2.0 Launch",
        body="Acme launched Widget 2.0 in May, though availability remains limited.",
    )
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_chat_completion_payload(expected.model_dump_json()),
        )

    set_transport(httpx.MockTransport(handler))
    result = baseline("Acme launched Widget 2.0 in May; availability may vary.")

    assert result == expected
    assert len(captured) == 1
    assert captured[0]["model"] == "llama-3.3-70b-versatile"
    prompt = captured[0]["messages"][0]["content"]
    assert "Acme launched Widget 2.0 in May; availability may vary." in prompt
    assert "caveats" in prompt.lower()
    assert "invent numbers" in prompt.lower()


def test_baseline_rejects_overlong_source(tmp_path: Path) -> None:
    _write_env(tmp_path, MAX_SOURCE_CHARS="10")
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_chat_completion_payload("{}"))

    set_transport(httpx.MockTransport(handler))

    with pytest.raises(ValueError, match="MAX_SOURCE_CHARS"):
        baseline("12345678901")

    assert calls == 0


def test_baseline_cli_prints_draft_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source_file = tmp_path / "source.txt"
    source_file.write_text("Acme launched Widget 2.0 in May.", encoding="utf-8")

    expected = Draft(title="Widget 2.0", body="Acme launched Widget 2.0 in May.")
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json=_chat_completion_payload(expected.model_dump_json()),
        )

    set_transport(httpx.MockTransport(handler))
    baseline_module.main([str(source_file)])

    assert calls == 1
    output = capsys.readouterr().out
    assert json.loads(output) == expected.model_dump()
