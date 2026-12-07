from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.demo import main as demo_main
import app.llm as llm_module
from app.llm import set_transport
from app.schemas import Draft, Entity, Facts, Outline, OutlineSection
from app.stages import drafter, extractor, outliner


def _chat_completion_payload(
    content: str,
    model: str = "llama-3.3-70b-versatile",
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-stage-test",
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
            "prompt_tokens": 25,
            "completion_tokens": 15,
            "total_tokens": 40,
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


def _sample_facts() -> Facts:
    return Facts(
        summary="Acme launched Widget 2.0 in May.",
        key_points=[
            "Widget 2.0 launched in May.",
            "Battery life doubled to 24 hours.",
        ],
        entities=[Entity(name="Acme", role="manufacturer")],
        tone="informative",
        notable_quotes=["Battery life doubled to 24 hours."],
    )


def _sample_outline() -> Outline:
    return Outline(
        sections=[
            OutlineSection(
                heading="Launch Overview",
                purpose="Introduce the product launch.",
                points_used=[0],
            ),
            OutlineSection(
                heading="Battery Improvements",
                purpose="Highlight the battery upgrade.",
                points_used=[1],
            ),
        ]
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


def test_stage_prompt_versions_and_constants() -> None:
    assert extractor.PROMPT_VERSION == "v1"
    assert outliner.PROMPT_VERSION == "v1"
    assert drafter.PROMPT_VERSION == "v1"
    assert isinstance(extractor.EXTRACT_PROMPT, str)
    assert isinstance(outliner.OUTLINE_PROMPT, str)
    assert isinstance(drafter.DRAFT_PROMPT, str)


def test_extract_happy_path() -> None:
    expected = _sample_facts()
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_chat_completion_payload(expected.model_dump_json()),
        )

    set_transport(httpx.MockTransport(handler))
    result = extractor.extract("Acme launched Widget 2.0 in May.")

    assert result == expected
    assert len(captured) == 1
    assert captured[0]["model"] == "llama-3.3-70b-versatile"
    assert captured[0]["temperature"] == 0.2
    prompt = captured[0]["messages"][0]["content"]
    assert "Acme launched Widget 2.0 in May." in prompt
    assert "ONLY" in prompt


def test_extract_rejects_overlong_source(tmp_path: Path) -> None:
    _write_env(tmp_path, MAX_SOURCE_CHARS="10")
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_chat_completion_payload("{}"))

    set_transport(httpx.MockTransport(handler))

    with pytest.raises(ValueError, match="MAX_SOURCE_CHARS"):
        extractor.extract("12345678901")

    assert calls == 0


def test_make_outline_happy_path() -> None:
    facts = _sample_facts()
    expected = _sample_outline()
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_chat_completion_payload(expected.model_dump_json()),
        )

    set_transport(httpx.MockTransport(handler))
    result = outliner.make_outline(facts)

    assert result == expected
    assert len(captured) == 1
    assert captured[0]["model"] == "llama-3.3-70b-versatile"
    assert captured[0]["temperature"] == 0.2
    prompt = captured[0]["messages"][0]["content"]
    assert "Widget 2.0 launched in May." in prompt


@pytest.mark.parametrize(
    "bad_indices",
    [
        [-1],
        [2],
        [0, 5],
    ],
)
def test_make_outline_rejects_invalid_indices(bad_indices: list[int]) -> None:
    facts = _sample_facts()  # 2 key_points -> valid indices 0, 1
    bad_outline = Outline(
        sections=[
            OutlineSection(
                heading="Bad Section",
                purpose="Uses invalid index.",
                points_used=bad_indices,
            )
        ]
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_completion_payload(bad_outline.model_dump_json()),
        )

    set_transport(httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="out-of-range point index"):
        outliner.make_outline(facts)


def test_make_outline_rejects_index_when_key_points_empty() -> None:
    facts = Facts(
        summary="Empty points.",
        key_points=[],
        entities=[],
        tone="neutral",
        notable_quotes=[],
    )
    bad_outline = Outline(
        sections=[
            OutlineSection(
                heading="Intro",
                purpose="Test empty key_points.",
                points_used=[0],
            )
        ]
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_completion_payload(bad_outline.model_dump_json()),
        )

    set_transport(httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="empty"):
        outliner.make_outline(facts)


def test_write_draft_happy_path() -> None:
    facts = _sample_facts()
    outline = _sample_outline()
    expected = Draft(
        title="Acme Launches Widget 2.0",
        body="Acme launched Widget 2.0 in May, doubling battery life to 24 hours.",
    )
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_chat_completion_payload(expected.model_dump_json()),
        )

    set_transport(httpx.MockTransport(handler))
    result = drafter.write_draft(facts, outline)

    assert result == expected
    assert len(captured) == 1
    assert captured[0]["model"] == "llama-3.3-70b-versatile"
    assert captured[0]["temperature"] == 0.6
    prompt = captured[0]["messages"][0]["content"]
    assert "Launch Overview" in prompt
    assert "Widget 2.0 launched in May." in prompt


def test_demo_runs_three_stages_and_prints_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source_file = tmp_path / "article.txt"
    source_file.write_text("Acme launched Widget 2.0 in May.", encoding="utf-8")

    facts = _sample_facts()
    outline = _sample_outline()
    draft = Draft(title="Widget 2.0 Launch", body="Body grounded in facts.")
    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        draft.model_dump_json(),
    ]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    demo_main([str(source_file)])

    output = capsys.readouterr().out
    assert json.loads(facts.model_dump_json())["summary"] in output
    assert "Launch Overview" in output
    assert "Widget 2.0 Launch" in output
