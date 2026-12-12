from __future__ import annotations

import json
import logging
from pathlib import Path
import threading
from typing import Any

import groq
import httpx
from pydantic import BaseModel
import pytest

import app.llm as llm_module
from app.llm import (
    LLMAuthError,
    LLMValidationError,
    TokenBucket,
    call_llm,
    get_last_call_meta,
    set_run_id,
    set_transport,
)
from app.smoke import main as smoke_main


class SampleOutput(BaseModel):
    answer: str
    score: int


class AltOutput(BaseModel):
    answer: str
    score: int


def _chat_completion_payload(
    content: str,
    model: str = "llama-3.3-70b-versatile",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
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
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _write_env(tmp_path: Path, **overrides: str) -> None:
    config = {
        "GROQ_API_KEY": "gsk_secret_test_key",
        "PIPELINE_MODEL": "llama-3.3-70b-versatile",
        "JUDGE_MODEL": "llama-3.1-8b-instant",
        "MAX_VALIDATION_RETRIES": "2",
        "MAX_BACKOFF_RETRIES": "4",
        "REQUESTS_PER_MINUTE": "20",
        "CACHE_ENABLED": "true",
        "STRUCTURED_MODE": "json_schema",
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


def test_call_llm_success_json_schema(
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_chat_completion_payload('{"answer": "ok", "score": 9}'),
        )

    set_transport(httpx.MockTransport(handler))
    with caplog.at_level(logging.INFO, logger="app.llm"):
        result = call_llm("Give an answer", SampleOutput)

    assert result == SampleOutput(answer="ok", score=9)
    assert len(captured_bodies) == 1
    assert captured_bodies[0]["model"] == "llama-3.3-70b-versatile"
    assert captured_bodies[0]["response_format"]["type"] == "json_schema"
    assert (
        captured_bodies[0]["response_format"]["json_schema"]["schema"]
        == SampleOutput.model_json_schema()
    )

    log_records = [json.loads(r.message) for r in caplog.records if r.name == "app.llm"]
    assert len(log_records) == 1
    assert log_records[0]["model"] == "llama-3.3-70b-versatile"
    assert isinstance(log_records[0]["latency_ms"], float)
    assert log_records[0]["prompt_tokens"] == 10
    assert log_records[0]["completion_tokens"] == 5
    assert log_records[0]["retries_used"] == 0
    assert log_records[0]["cache_hit"] is False


def test_call_llm_json_object_mode(tmp_path: Path) -> None:
    _write_env(tmp_path, STRUCTURED_MODE="json_object")
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_chat_completion_payload('{"answer": "yes", "score": 7}'),
        )

    set_transport(httpx.MockTransport(handler))
    result = call_llm("Evaluate this text", SampleOutput)

    assert result == SampleOutput(answer="yes", score=7)
    assert captured_bodies[0]["response_format"] == {"type": "json_object"}
    sent_prompt = captured_bodies[0]["messages"][0]["content"]
    assert "JSON" in sent_prompt
    assert "score" in sent_prompt
    assert "answer" in sent_prompt


def test_call_llm_validation_retry_then_success(
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured_prompts: list[str] = []
    responses = [
        _chat_completion_payload(
            '{"answer": "only_answer"}',
            prompt_tokens=10,
            completion_tokens=4,
        ),
        _chat_completion_payload(
            '{"answer": "fixed", "score": 8}',
            prompt_tokens=20,
            completion_tokens=6,
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_prompts.append(body["messages"][0]["content"])
        return httpx.Response(200, json=responses.pop(0))

    set_transport(httpx.MockTransport(handler))
    with caplog.at_level(logging.INFO, logger="app.llm"):
        result = call_llm("Score this", SampleOutput)

    assert result == SampleOutput(answer="fixed", score=8)
    assert len(captured_prompts) == 2
    assert '{"answer": "only_answer"}' in captured_prompts[1]
    assert "score" in captured_prompts[1]

    log_record = json.loads(caplog.records[-1].message)
    assert log_record["retries_used"] == 1
    assert log_record["prompt_tokens"] == 30
    assert log_record["completion_tokens"] == 10


def test_call_llm_validation_failure_after_limit() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json=_chat_completion_payload(f"not-json-attempt-{calls}"),
        )

    set_transport(httpx.MockTransport(handler))
    with pytest.raises(LLMValidationError) as exc_info:
        call_llm("Score this", SampleOutput)

    assert calls == 3  # 1 initial + MAX_VALIDATION_RETRIES (2)
    assert exc_info.value.raw_output == "not-json-attempt-3"
    assert "not-json-attempt-3" in str(exc_info.value)


def test_call_llm_429_backoff_with_retry_after_then_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_calls: list[float] = []
    monkeypatch.setattr(llm_module.time, "sleep", sleep_calls.append)

    attempt = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "3"},
                json={"error": {"message": "rate limited"}},
            )
        if attempt == 2:
            return httpx.Response(
                503,
                json={"error": {"message": "upstream unavailable"}},
            )
        return httpx.Response(
            200,
            json=_chat_completion_payload('{"answer": "recovered", "score": 5}'),
        )

    set_transport(httpx.MockTransport(handler))
    result = call_llm("Retry test", SampleOutput)

    assert result == SampleOutput(answer="recovered", score=5)
    assert attempt == 3
    assert len(sleep_calls) == 2
    assert sleep_calls[0] == 3.0
    assert sleep_calls[1] >= 1.0


@pytest.mark.parametrize("status_code", [401, 403])
def test_call_llm_auth_error_without_retry(
    status_code: int,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sleep_calls: list[float] = []
    monkeypatch.setattr(llm_module.time, "sleep", sleep_calls.append)

    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            status_code,
            json={"error": {"message": "invalid credentials"}},
        )

    set_transport(httpx.MockTransport(handler))
    with caplog.at_level(logging.INFO, logger="app.llm"):
        with pytest.raises(LLMAuthError) as exc_info:
            call_llm("Auth test", SampleOutput)

    assert attempts == 1
    assert sleep_calls == []
    assert "gsk_secret_test_key" not in str(exc_info.value)
    assert all("gsk_secret_test_key" not in r.message for r in caplog.records)


def test_call_llm_cache_hit_and_miss(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    network_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal network_calls
        network_calls += 1
        return httpx.Response(
            200,
            json=_chat_completion_payload(
                f'{{"answer": "call-{network_calls}", "score": {network_calls}}}'
            ),
        )

    set_transport(httpx.MockTransport(handler))

    with caplog.at_level(logging.INFO, logger="app.llm"):
        first = call_llm("Prompt A", SampleOutput, temperature=0.2)
        second = call_llm("Prompt A", SampleOutput, temperature=0.2)
        diff_prompt = call_llm("Prompt B", SampleOutput, temperature=0.2)
        diff_temp = call_llm("Prompt A", SampleOutput, temperature=0.5)
        diff_model = call_llm(
            "Prompt A",
            SampleOutput,
            model="llama-3.1-8b-instant",
            temperature=0.2,
        )
        diff_schema = call_llm("Prompt A", AltOutput, temperature=0.2)

    assert first == second == SampleOutput(answer="call-1", score=1)
    assert diff_prompt.answer == "call-2"
    assert diff_temp.answer == "call-3"
    assert diff_model.answer == "call-4"
    assert diff_schema == AltOutput(answer="call-5", score=5)
    assert network_calls == 5
    assert len(list((tmp_path / ".cache").glob("*.json"))) == 5

    logs = [json.loads(r.message) for r in caplog.records if r.name == "app.llm"]
    assert logs[0]["cache_hit"] is False
    assert logs[1]["cache_hit"] is True
    assert logs[1]["prompt_tokens"] == 0
    assert logs[1]["completion_tokens"] == 0


def test_call_llm_skips_cache_when_disabled(tmp_path: Path) -> None:
    _write_env(tmp_path, CACHE_ENABLED="false")
    network_calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal network_calls
        network_calls += 1
        return httpx.Response(
            200,
            json=_chat_completion_payload(
                f'{{"answer": "n-{network_calls}", "score": {network_calls}}}'
            ),
        )

    set_transport(httpx.MockTransport(handler))
    first = call_llm("Prompt A", SampleOutput)
    second = call_llm("Prompt A", SampleOutput)

    assert first.score == 1
    assert second.score == 2
    assert network_calls == 2
    assert not (tmp_path / ".cache").exists()


def test_call_llm_throttling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_env(
        tmp_path,
        REQUESTS_PER_MINUTE="2",
        CACHE_ENABLED="false",
    )
    now = 100.0
    sleep_calls: list[float] = []

    def fake_monotonic() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleep_calls.append(seconds)
        now += seconds

    monkeypatch.setattr(llm_module.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(llm_module.time, "sleep", fake_sleep)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_completion_payload('{"answer": "ok", "score": 1}'),
        )

    set_transport(httpx.MockTransport(handler))
    call_llm("p1", SampleOutput)
    call_llm("p2", SampleOutput)
    call_llm("p3", SampleOutput)

    assert len(sleep_calls) == 1
    assert sleep_calls[0] == pytest.approx(30.0)


def test_token_bucket_thread_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep_calls: list[float] = []
    sleep_lock = threading.Lock()

    def record_sleep(seconds: float) -> None:
        with sleep_lock:
            sleep_calls.append(seconds)

    monkeypatch.setattr(llm_module.time, "monotonic", lambda: 1000.0)
    monkeypatch.setattr(llm_module.time, "sleep", record_sleep)

    bucket = TokenBucket(requests_per_minute=2)
    barrier = threading.Barrier(4)

    def worker() -> None:
        barrier.wait()
        bucket.acquire()

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(sleep_calls) == [pytest.approx(30.0), pytest.approx(60.0)]


def test_smoke_main_prints_result_latency_and_tokens(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_completion_payload(
                '{"answer": "hello"}',
                prompt_tokens=12,
                completion_tokens=3,
            ),
        )

    set_transport(httpx.MockTransport(handler))
    smoke_main()

    out = capsys.readouterr().out
    assert "hello" in out
    assert "Latency (ms):" in out
    assert "prompt_tokens=12" in out
    assert "completion_tokens=3" in out


def test_get_last_call_meta_and_run_id_in_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_completion_payload(
                '{"answer": "ok", "score": 5}',
                prompt_tokens=11,
                completion_tokens=7,
            ),
        )

    set_transport(httpx.MockTransport(handler))
    set_run_id("run-abc-123")
    try:
        with caplog.at_level(logging.INFO, logger="app.llm"):
            call_llm("Prompt meta", SampleOutput)
            meta_miss = get_last_call_meta()
            call_llm("Prompt meta", SampleOutput)
            meta_hit = get_last_call_meta()
    finally:
        set_run_id(None)

    assert meta_miss is not None
    assert meta_miss["prompt_tokens"] == 11
    assert meta_miss["completion_tokens"] == 7
    assert meta_miss["retries_used"] == 0
    assert meta_miss["cache_hit"] is False
    assert meta_miss["run_id"] == "run-abc-123"

    assert meta_hit is not None
    assert meta_hit["cache_hit"] is True
    assert meta_hit["prompt_tokens"] == 0
    assert meta_hit["run_id"] == "run-abc-123"

    logs = [json.loads(r.message) for r in caplog.records if r.name == "app.llm"]
    assert all(entry["run_id"] == "run-abc-123" for entry in logs)


def test_call_llm_retries_groq_json_validate_failed_then_succeeds() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Failed to validate JSON.",
                        "type": "invalid_request_error",
                        "code": "json_validate_failed",
                        "failed_generation": "",
                    }
                },
            )
        return httpx.Response(
            200,
            json=_chat_completion_payload('{"answer": "ok", "score": 9}'),
        )

    set_transport(httpx.MockTransport(handler))
    result = call_llm("Test prompt", SampleOutput)

    assert calls == 2
    assert result == SampleOutput(answer="ok", score=9)


def test_call_llm_raises_validation_error_after_json_validate_failed_limit() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Failed to validate JSON.",
                    "type": "invalid_request_error",
                    "code": "json_validate_failed",
                    "failed_generation": "{broken",
                }
            },
        )

    set_transport(httpx.MockTransport(handler))
    with pytest.raises(LLMValidationError) as exc_info:
        call_llm("Test prompt", SampleOutput)

    assert calls == 3
    assert exc_info.value.raw_output == "{broken"


def test_call_llm_does_not_retry_other_400_bad_request() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Invalid model.",
                    "type": "invalid_request_error",
                    "code": "model_not_found",
                }
            },
        )

    set_transport(httpx.MockTransport(handler))
    with pytest.raises(groq.BadRequestError):
        call_llm("Test prompt", SampleOutput)

    assert calls == 1
