from __future__ import annotations

import json
import logging
from pathlib import Path
import threading
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

import app.api as api_module
from app.api import app
import app.llm as llm_module
from app.llm import set_transport
from app.schemas import (
    CriticReport,
    Draft,
    Entity,
    Facts,
    Outline,
    OutlineSection,
)


def _chat_completion_payload(
    content: str,
    model: str = "llama-3.3-70b-versatile",
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-api-test",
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
        "GROQ_API_KEY": "gsk_super_secret_api_key",
        "PIPELINE_MODEL": "llama-3.3-70b-versatile",
        "JUDGE_MODEL": "llama-3.1-8b-instant",
        "CACHE_ENABLED": "false",
        "MAX_VALIDATION_RETRIES": "1",
        "MAX_SOURCE_CHARS": "200",
        "MAX_CONCURRENT_RUNS": "2",
        "LOG_CONTENT": "false",
        "REQUESTS_PER_MINUTE": "100",
    }
    config.update(overrides)
    (tmp_path / ".env").write_text(
        "\n".join(f"{k}={v}" for k, v in config.items()),
        encoding="utf-8",
    )


def _happy_responses() -> list[str]:
    facts = Facts(
        summary="Acme launched Widget 2.0 in May.",
        key_points=["Widget 2.0 launched in May."],
        entities=[Entity(name="Acme", role="company")],
        tone="informative",
        notable_quotes=[],
    )
    outline = Outline(
        sections=[
            OutlineSection(heading="Launch", purpose="Overview", points_used=[0])
        ]
    )
    draft = Draft(
        title="Widget 2.0 Launch",
        body="Acme launched Widget 2.0 in May.",
    )
    report = CriticReport(score=9, issues=[])
    return [
        facts.model_dump_json(),
        outline.model_dump_json(),
        draft.model_dump_json(),
        report.model_dump_json(),
    ]


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.chdir(tmp_path)
    _write_env(tmp_path)
    monkeypatch.setattr(llm_module, "_bucket", None)
    monkeypatch.setattr(llm_module, "_bucket_rpm", None)
    monkeypatch.setattr(api_module, "_semaphore", None)
    monkeypatch.setattr(api_module, "_semaphore_limit", None)
    set_transport(None)
    yield
    set_transport(None)


def test_health_returns_ok() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_generate_success_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    responses = _happy_responses()

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    client = TestClient(app)

    with caplog.at_level(logging.INFO):
        resp = client.post(
            "/generate",
            json={"text": "PRIVATE_INPUT_TEXT Acme launched Widget 2.0 in May."},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert set(data.keys()) == {
        "run_id",
        "final_draft",
        "stop_reason",
        "rounds",
        "total_latency_ms",
        "total_tokens",
    }
    assert data["final_draft"]["title"] == "Widget 2.0 Launch"
    assert data["stop_reason"] == "passed"
    assert data["rounds"] == 1
    assert data["total_tokens"] == 120

    run_id = data["run_id"]
    app_logs = [
        json.loads(r.message)
        for r in caplog.records
        if r.name in {"app.llm", "app.orchestrator"}
    ]
    assert len(app_logs) == 9  # 4 llm + 4 stages + 1 summary
    assert all(entry["run_id"] == run_id for entry in app_logs)
    raw_logs = "\n".join(r.message for r in caplog.records)
    assert "PRIVATE_INPUT_TEXT" not in raw_logs
    assert "Widget 2.0 Launch" not in raw_logs


def test_generate_debug_includes_stage_logs_drafts_and_reports() -> None:
    responses = _happy_responses()

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    client = TestClient(app)

    resp = client.post(
        "/generate",
        json={"text": "Acme launched Widget 2.0 in May.", "debug": True},
    )

    assert resp.status_code == 200
    data = resp.json()
    assert [s["name"] for s in data["stage_logs"]] == [
        "extract",
        "outline",
        "draft",
        "critique",
    ]
    assert len(data["drafts"]) == 1
    assert len(data["reports"]) == 1
    assert data["reports"][0]["score"] == 9


@pytest.mark.parametrize("bad_text", ["", "   \n\t  "])
def test_generate_empty_text_returns_422(bad_text: str) -> None:
    client = TestClient(app)
    resp = client.post("/generate", json={"text": bad_text})
    assert resp.status_code == 422


def test_generate_overlong_text_returns_422() -> None:
    client = TestClient(app)
    resp = client.post("/generate", json={"text": "x" * 201})
    assert resp.status_code == 422
    assert "MAX_SOURCE_CHARS" in resp.json()["detail"]


def test_generate_validation_failure_returns_502_with_run_id_and_no_trace() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload("not-valid-json"))

    set_transport(httpx.MockTransport(handler))
    client = TestClient(app)

    resp = client.post("/generate", json={"text": "Acme launched Widget 2.0."})

    assert resp.status_code == 502
    body = resp.json()
    assert "run_id" in body
    assert "detail" in body
    assert "Traceback" not in resp.text
    assert "not-valid-json" not in resp.text


def test_generate_auth_error_returns_500_without_api_key() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": "bad key"}},
        )

    set_transport(httpx.MockTransport(handler))
    client = TestClient(app)

    resp = client.post("/generate", json={"text": "Acme launched Widget 2.0."})

    assert resp.status_code == 500
    assert "gsk_super_secret_api_key" not in resp.text
    assert "Traceback" not in resp.text


def test_generate_unexpected_error_returns_500_with_only_run_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("secret internal failure")

    monkeypatch.setattr(api_module, "run_pipeline", boom)
    client = TestClient(app)

    resp = client.post("/generate", json={"text": "Acme launched Widget 2.0."})

    assert resp.status_code == 500
    body = resp.json()
    assert list(body.keys()) == ["run_id"]
    assert "secret internal failure" not in resp.text
    assert "Traceback" not in resp.text


def test_generate_concurrency_limit_returns_429(tmp_path: Path) -> None:
    _write_env(tmp_path, MAX_CONCURRENT_RUNS="2")

    in_flight_started = threading.Event()
    in_flight_count = 0
    count_lock = threading.Lock()
    release_event = threading.Event()

    def slow_handler(_: httpx.Request) -> httpx.Response:
        nonlocal in_flight_count
        with count_lock:
            in_flight_count += 1
            if in_flight_count >= 2:
                in_flight_started.set()
        release_event.wait(timeout=5.0)
        return httpx.Response(200, json=_chat_completion_payload("unused"))

    # Use per-thread sequential responses after holding on the first call
    call_lock = threading.Lock()
    thread_queues: dict[int, list[str]] = {}

    def coordinated_handler(_: httpx.Request) -> httpx.Response:
        nonlocal in_flight_count
        tid = threading.get_ident()
        with call_lock:
            if tid not in thread_queues:
                thread_queues[tid] = _happy_responses()
                in_flight_count += 1
                if in_flight_count == 2:
                    in_flight_started.set()
            content = thread_queues[tid].pop(0)
        release_event.wait(timeout=5.0)
        return httpx.Response(200, json=_chat_completion_payload(content))

    set_transport(httpx.MockTransport(coordinated_handler))
    client = TestClient(app)

    results: list[int] = []

    def make_request() -> None:
        r = client.post("/generate", json={"text": "Acme launched Widget 2.0."})
        results.append(r.status_code)

    t1 = threading.Thread(target=make_request)
    t2 = threading.Thread(target=make_request)
    t1.start()
    t2.start()

    assert in_flight_started.wait(timeout=5.0)
    resp_429 = client.post("/generate", json={"text": "Acme launched Widget 2.0."})
    assert resp_429.status_code == 429
    assert "run_id" in resp_429.json()

    release_event.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert results == [200, 200]
