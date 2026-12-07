from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
from pydantic import BaseModel
import pytest

import app.api as api_module
from app.api import app
from app.baseline import baseline
import app.llm as llm_module
from app.llm import LLMValidationError, call_llm, set_transport
from app.orchestrator import final_draft, run_pipeline
from app.schemas import (
    CriticReport,
    Draft,
    Entity,
    Facts,
    Issue,
    JudgeScore,
    Outline,
    OutlineSection,
    PairwiseResult,
)
from app.stages.extractor import extract
from app.stages.outliner import make_outline
from evals.judge import score
from evals.run_eval import resolve_pairwise, run_evaluation


def _chat_completion_payload(
    content: str,
    model: str = "llama-3.3-70b-versatile",
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-edge-test",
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
            "prompt_tokens": 15,
            "completion_tokens": 10,
            "total_tokens": 25,
        },
    }


def _write_env(tmp_path: Path, **overrides: str) -> None:
    config = {
        "GROQ_API_KEY": "gsk_edge_secret_placeholder",
        "PIPELINE_MODEL": "llama-3.3-70b-versatile",
        "JUDGE_MODEL": "llama-3.1-8b-instant",
        "CACHE_ENABLED": "false",
        "MAX_VALIDATION_RETRIES": "2",
        "MAX_SOURCE_CHARS": "50",
        "PASS_SCORE": "8",
        "MAX_ROUNDS": "3",
        "LOG_CONTENT": "false",
        "REQUESTS_PER_MINUTE": "100",
    }
    config.update(overrides)
    (tmp_path / ".env").write_text(
        "\n".join(f"{k}={v}" for k, v in config.items()),
        encoding="utf-8",
    )


def _sample_facts() -> Facts:
    return Facts(
        summary="Acme launched Widget 2.0 in May.",
        key_points=["Widget 2.0 launched in May."],
        entities=[Entity(name="Acme", role="company")],
        tone="informative",
        notable_quotes=[],
    )


def _sample_outline() -> Outline:
    return Outline(
        sections=[
            OutlineSection(heading="Launch", purpose="Overview", points_used=[0])
        ]
    )


@pytest.fixture(autouse=True)
def _isolated_env(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    if request.node.get_closest_marker("live") is not None:
        set_transport(None)
        yield
        return

    monkeypatch.chdir(tmp_path)
    _write_env(tmp_path)
    monkeypatch.setattr(llm_module, "_bucket", None)
    monkeypatch.setattr(llm_module, "_bucket_rpm", None)
    monkeypatch.setattr(api_module, "_semaphore", None)
    monkeypatch.setattr(api_module, "_semaphore_limit", None)
    set_transport(None)
    yield
    set_transport(None)


@pytest.mark.parametrize("empty_source", ["", "   ", "\n\t  "])
def test_edge_empty_or_whitespace_source_returns_422(empty_source: str) -> None:
    client = TestClient(app)
    resp = client.post("/generate", json={"text": empty_source})
    assert resp.status_code == 422


def test_edge_source_over_max_source_chars_raises_expected_error() -> None:
    overlong = "a" * 51

    with pytest.raises(ValueError, match="MAX_SOURCE_CHARS"):
        extract(overlong)

    with pytest.raises(ValueError, match="MAX_SOURCE_CHARS"):
        baseline(overlong)

    client = TestClient(app)
    resp = client.post("/generate", json={"text": overlong})
    assert resp.status_code == 422
    assert "MAX_SOURCE_CHARS" in resp.json()["detail"]


def test_edge_invalid_json_every_attempt_raises_after_retry_limit() -> None:
    class SimpleSchema(BaseModel):
        answer: str

    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json=_chat_completion_payload(f"{{invalid-json-{calls}"),
        )

    set_transport(httpx.MockTransport(handler))
    with pytest.raises(LLMValidationError) as exc_info:
        call_llm("Prompt", SimpleSchema)

    assert calls == 3  # 1 initial + MAX_VALIDATION_RETRIES (2)
    assert exc_info.value.raw_output == "{invalid-json-3"


def test_edge_critic_never_passes_stops_at_max_rounds_returns_best() -> None:
    facts = _sample_facts()
    outline = _sample_outline()
    d1 = Draft(title="Draft Alpha", body="Acme launched Widget 2.0 in May.")
    d2 = Draft(title="Draft Beta", body="Acme launched Widget 2.0 in May!")
    d3 = Draft(title="Draft Gamma", body="Acme launched Widget 2.0 in May.")
    r1 = CriticReport(
        score=5,
        issues=[Issue(type="coverage", description="Thin", quote="May.")],
    )
    r2 = CriticReport(
        score=7,
        issues=[Issue(type="clarity", description="Minor polish", quote="May!")],
    )
    r3 = CriticReport(
        score=6,
        issues=[Issue(type="tone", description="Flat", quote="May.")],
    )

    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        d1.model_dump_json(),
        r1.model_dump_json(),
        d2.model_dump_json(),
        r2.model_dump_json(),
        d3.model_dump_json(),
        r3.model_dump_json(),
    ]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    state = run_pipeline("Acme launched Widget 2.0 in May.")

    assert state.stop_reason == "max_rounds"
    assert state.round == 3
    assert state.best_index == 1
    assert final_draft(state) == d2


def test_edge_lower_scoring_revision_does_not_become_final_draft() -> None:
    facts = _sample_facts()
    outline = _sample_outline()
    d1 = Draft(title="First", body="Acme launched Widget 2.0 in May.")
    d2 = Draft(title="Second", body="Acme launched Widget 2.0.")
    d3 = Draft(title="Third", body="Widget 2.0.")
    r1 = CriticReport(
        score=7,
        issues=[Issue(type="clarity", description="Minor", quote="May.")],
    )
    r2 = CriticReport(
        score=3,
        issues=[Issue(type="coverage", description="Incomplete", quote="2.0.")],
    )
    r3 = CriticReport(
        score=4,
        issues=[Issue(type="coverage", description="Too brief", quote="2.0.")],
    )

    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        d1.model_dump_json(),
        r1.model_dump_json(),
        d2.model_dump_json(),
        r2.model_dump_json(),
        d3.model_dump_json(),
        r3.model_dump_json(),
    ]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    state = run_pipeline("Acme launched Widget 2.0 in May.")

    assert state.best_index == 0
    assert final_draft(state) == d1


def test_edge_outliner_out_of_range_index_raises_clear_error() -> None:
    facts = _sample_facts()  # 1 key_point -> valid index 0 only
    bad_outline = Outline(
        sections=[
            OutlineSection(
                heading="Overview",
                purpose="Bad index",
                points_used=[2],
            )
        ]
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_completion_payload(bad_outline.model_dump_json()),
        )

    set_transport(httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="out-of-range point index 2"):
        make_outline(facts)


def test_edge_judge_score_outside_1_to_5_rejected_and_retried() -> None:
    draft = Draft(title="Launch", body="Acme launched Widget 2.0 in May.")
    out_of_range = json.dumps(
        {
            "faithfulness": 6,
            "coverage": 4,
            "tone": 4,
            "clarity": 4,
            "reason": "too high",
        }
    )
    valid = JudgeScore(
        faithfulness=5,
        coverage=4,
        tone=4,
        clarity=4,
        reason="valid",
    ).model_dump_json()

    responses = [out_of_range, valid]
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    result = score("Acme launched Widget 2.0 in May.", draft, "Rubric")

    assert calls == 2
    assert result.faithfulness == 5


def test_edge_pairwise_disagreeing_orders_counted_as_tie(tmp_path: Path) -> None:
    assert (
        resolve_pairwise(
            PairwiseResult(winner="A", reason="first"),
            PairwiseResult(winner="A", reason="position bias"),
        )
        == "tie"
    )
    assert (
        resolve_pairwise(
            PairwiseResult(winner="B", reason="second"),
            PairwiseResult(winner="B", reason="position bias"),
        )
        == "tie"
    )

    (tmp_path / "evals" / "data").mkdir(parents=True)
    (tmp_path / "evals" / "data" / "doc.txt").write_text(
        "Acme launched Widget 2.0 in May.",
        encoding="utf-8",
    )
    (tmp_path / "evals" / "rubric.md").write_text("Rubric", encoding="utf-8")

    b_draft = Draft(title="B", body="Acme launched Widget 2.0 in May.")
    facts = _sample_facts()
    outline = _sample_outline()
    p_draft = Draft(title="P", body="Acme launched Widget 2.0 in May.")
    c_report = CriticReport(score=9, issues=[])
    j_score = JudgeScore(faithfulness=5, coverage=4, tone=4, clarity=4, reason="ok")
    ab = PairwiseResult(winner="A", reason="prefers first position")
    ba = PairwiseResult(winner="A", reason="prefers first position")

    responses = [
        b_draft.model_dump_json(),
        facts.model_dump_json(),
        outline.model_dump_json(),
        p_draft.model_dump_json(),
        c_report.model_dump_json(),
        j_score.model_dump_json(),
        j_score.model_dump_json(),
        ab.model_dump_json(),
        ba.model_dump_json(),
    ]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    result_path = run_evaluation(limit=1)
    saved = json.loads(result_path.read_text(encoding="utf-8"))

    assert saved["items"][0]["pairwise"]["outcome"] == "tie"
    assert saved["summary"]["pairwise"] == {
        "pipeline_wins": 0,
        "ties": 1,
        "baseline_wins": 0,
    }


def test_edge_api_never_includes_stack_traces_or_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TestClient(app)

    # 1) Validation failure -> 502
    set_transport(
        httpx.MockTransport(
            lambda _: httpx.Response(200, json=_chat_completion_payload("bad-json"))
        )
    )
    r_502 = client.post("/generate", json={"text": "Acme launched Widget 2.0."})
    assert r_502.status_code == 502
    assert "Traceback" not in r_502.text
    assert "gsk_edge_secret_placeholder" not in r_502.text

    # 2) Auth error -> 500 without secret
    set_transport(
        httpx.MockTransport(
            lambda _: httpx.Response(401, json={"error": {"message": "bad key"}})
        )
    )
    r_auth = client.post("/generate", json={"text": "Acme launched Widget 2.0."})
    assert r_auth.status_code == 500
    assert "Traceback" not in r_auth.text
    assert "gsk_edge_secret_placeholder" not in r_auth.text

    # 3) Unexpected error -> 500 with only run_id
    def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("internal stack secret gsk_edge_secret_placeholder")

    monkeypatch.setattr(api_module, "run_pipeline", boom)
    r_500 = client.post("/generate", json={"text": "Acme launched Widget 2.0."})
    assert r_500.status_code == 500
    assert list(r_500.json().keys()) == ["run_id"]
    assert "Traceback" not in r_500.text
    assert "gsk_edge_secret_placeholder" not in r_500.text


def test_edge_source_text_absent_from_logs_when_log_content_false(
    caplog: pytest.LogCaptureFixture,
) -> None:
    facts = _sample_facts()
    outline = _sample_outline()
    draft = Draft(title="Public", body="Acme launched Widget 2.0 in May.")
    report = CriticReport(score=9, issues=[])

    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        draft.model_dump_json(),
        report.model_dump_json(),
    ]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    client = TestClient(app)

    secret_source = "UNIQUE_PRIVATE_SOURCE_SENTINEL_XYZ"
    with caplog.at_level(logging.INFO):
        resp = client.post("/generate", json={"text": secret_source})

    assert resp.status_code == 200
    all_log_text = "\n".join(record.getMessage() for record in caplog.records)
    assert secret_source not in all_log_text
    assert "gsk_edge_secret_placeholder" not in all_log_text


@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Set RUN_LIVE_TESTS=1 to run live tests",
)
def test_live_smoke() -> None:
    class LiveAnswer(BaseModel):
        answer: str

    result = call_llm("Reply with the single word ok.", LiveAnswer)
    assert isinstance(result.answer, str)
    assert result.answer.strip() != ""
