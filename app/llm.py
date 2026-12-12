from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Literal, TypeVar

import groq
from groq import Groq
import httpx
from pydantic import BaseModel, ValidationError
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.config import Settings, load_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_CACHE_DIR = Path(".cache")
_transport: httpx.BaseTransport | None = None
_bucket_lock = threading.Lock()
_bucket: TokenBucket | None = None
_bucket_rpm: int | None = None
_call_context = threading.local()


class LLMValidationError(Exception):
    """Raised when LLM output fails JSON or Pydantic validation after retries."""

    def __init__(self, message: str, raw_output: str) -> None:
        super().__init__(f"{message}\nLast raw output: {raw_output}")
        self.raw_output = raw_output


class LLMAuthError(Exception):
    """Raised on HTTP 401 or 403 authentication/authorization failures."""


class TokenBucket:
    """Thread-safe token bucket rate limiter measured in requests per minute."""

    def __init__(self, requests_per_minute: int) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        self._capacity = float(requests_per_minute)
        self._tokens = float(requests_per_minute)
        self._refill_rate = requests_per_minute / 60.0
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Consume one token, sleeping outside the lock if the bucket is empty."""
        wait_seconds = 0.0
        with self._lock:
            now = time.monotonic()
            elapsed = max(0.0, now - self._last_refill)
            self._tokens = min(self._capacity, self._tokens + elapsed * self._refill_rate)
            self._last_refill = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
            else:
                deficit = 1.0 - self._tokens
                self._tokens -= 1.0
                wait_seconds = deficit / self._refill_rate
        if wait_seconds > 0.0:
            time.sleep(wait_seconds)


def set_transport(transport: httpx.BaseTransport | None) -> None:
    """Inject an HTTP transport (or None to restore default) for testing."""
    global _transport
    _transport = transport


def set_run_id(run_id: str | None) -> None:
    """Set the current thread's active run_id for structured LLM log lines."""
    _call_context.run_id = run_id


def get_last_call_meta() -> dict[str, Any] | None:
    """Return metadata from the most recent call_llm invocation on this thread."""
    meta = getattr(_call_context, "last_meta", None)
    return dict(meta) if meta is not None else None


def _get_rate_limiter(requests_per_minute: int) -> TokenBucket:
    global _bucket, _bucket_rpm
    with _bucket_lock:
        if _bucket is None or _bucket_rpm != requests_per_minute:
            _bucket = TokenBucket(requests_per_minute)
            _bucket_rpm = requests_per_minute
        return _bucket


def _cache_key(prompt: str, model: str, temperature: float, schema_name: str) -> str:
    payload = f"{prompt}\0{model}\0{temperature}\0{schema_name}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _cache_path(key: str, cache_dir: Path = _CACHE_DIR) -> Path:
    return cache_dir / f"{key}.json"


def _read_cache(path: Path, schema: type[T]) -> T | None:
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8")
        return schema.model_validate_json(raw)
    except (OSError, ValidationError):
        return None


def _write_cache(path: Path, value: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.model_dump_json(indent=2), encoding="utf-8")


def _build_response_format(
    schema: type[BaseModel],
    mode: Literal["json_schema", "json_object"],
) -> dict[str, Any]:
    if mode == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__[:64],
                "schema": schema.model_json_schema(),
            },
        }
    return {"type": "json_object"}


def _prepare_prompt(
    prompt: str,
    schema: type[BaseModel],
    mode: Literal["json_schema", "json_object"],
) -> str:
    if mode == "json_object":
        schema_json = json.dumps(schema.model_json_schema(), sort_keys=True)
        return (
            f"{prompt}\n\n"
            f"Respond ONLY with valid JSON matching this JSON schema:\n{schema_json}"
        )
    return prompt


def _append_validation_feedback(
    base_prompt: str,
    bad_output: str,
    error: Exception,
) -> str:
    return (
        f"{base_prompt}\n\n"
        f"Previous invalid output:\n{bad_output}\n\n"
        f"Validation error:\n{error}\n\n"
        "Please fix the error and return valid JSON."
    )


def _is_retryable_status(exc: BaseException) -> bool:
    return isinstance(exc, groq.APIStatusError) and (
        exc.status_code == 429 or 500 <= exc.status_code < 600
    )


def _extract_json_validate_failed_output(exc: groq.BadRequestError) -> str | None:
    """Return failed_generation if BadRequestError is Groq's json_validate_failed."""
    if not isinstance(exc.body, dict):
        return None
    err = exc.body.get("error")
    if not isinstance(err, dict) or err.get("code") != "json_validate_failed":
        return None
    failed = err.get("failed_generation")
    return str(failed) if failed is not None else ""


def _parse_retry_after(exc: BaseException | None) -> float | None:
    if not isinstance(exc, groq.APIStatusError) or exc.response is None:
        return None
    header = exc.response.headers.get("retry-after")
    if not header:
        return None
    try:
        return max(0.0, float(header))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(header)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


def _wait_with_retry_after(retry_state: RetryCallState) -> float:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    retry_after = _parse_retry_after(exc)
    if retry_after is not None:
        return retry_after
    return wait_exponential_jitter(initial=1, max=60, jitter=1)(retry_state)


def _create_client(settings: Settings) -> Groq:
    if _transport is not None:
        http_client = httpx.Client(transport=_transport)
        return Groq(
            api_key=settings.groq_api_key,
            max_retries=0,
            http_client=http_client,
        )
    return Groq(api_key=settings.groq_api_key, max_retries=0)


def _request_completion(
    client: Groq,
    prompt: str,
    model: str,
    temperature: float,
    response_format: dict[str, Any],
    settings: Settings,
    rate_limiter: TokenBucket,
) -> tuple[str, int, int, int]:
    backoff_retries = 0

    def _on_before_sleep(_: RetryCallState) -> None:
        nonlocal backoff_retries
        backoff_retries += 1

    def _single_call() -> Any:
        rate_limiter.acquire()
        return client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            response_format=response_format,  # type: ignore[arg-type]
        )

    try:
        retrying = Retrying(
            retry=retry_if_exception(_is_retryable_status),
            stop=stop_after_attempt(1 + settings.max_backoff_retries),
            wait=_wait_with_retry_after,
            sleep=lambda seconds: time.sleep(seconds),
            before_sleep=_on_before_sleep,
            reraise=True,
        )
        completion = retrying(_single_call)
    except groq.APIStatusError as exc:
        if exc.status_code in (401, 403):
            raise LLMAuthError(
                f"LLM request failed with HTTP {exc.status_code}"
            ) from exc
        raise

    raw_output = completion.choices[0].message.content or ""
    usage = completion.usage
    prompt_tokens = int(usage.prompt_tokens) if usage and usage.prompt_tokens else 0
    completion_tokens = (
        int(usage.completion_tokens) if usage and usage.completion_tokens else 0
    )
    return raw_output, prompt_tokens, completion_tokens, backoff_retries


def _parse_and_validate(raw_output: str, schema: type[T]) -> T:
    parsed = json.loads(raw_output)
    return schema.model_validate(parsed)


def _log_call(
    model: str,
    start_time: float,
    prompt_tokens: int,
    completion_tokens: int,
    retries_used: int,
    cache_hit: bool,
) -> None:
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    payload: dict[str, Any] = {
        "model": model,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "retries_used": retries_used,
        "cache_hit": cache_hit,
    }
    run_id = getattr(_call_context, "run_id", None)
    if run_id is not None:
        payload["run_id"] = run_id
    _call_context.last_meta = dict(payload)
    logger.info(json.dumps(payload))


def call_llm(
    prompt: str,
    schema: type[T],
    model: str | None = None,
    temperature: float = 0.2,
) -> T:
    """Call Groq chat completions and validate the structured response."""
    start_time = time.perf_counter()
    settings = load_settings()
    resolved_model = model or settings.pipeline_model
    prompt_tokens = 0
    completion_tokens = 0
    retries_used = 0
    cache_hit = False

    try:
        cache_file: Path | None = None
        if settings.cache_enabled:
            key = _cache_key(prompt, resolved_model, temperature, schema.__name__)
            cache_file = _cache_path(key)
            cached = _read_cache(cache_file, schema)
            if cached is not None:
                cache_hit = True
                return cached

        base_prompt = _prepare_prompt(prompt, schema, settings.structured_mode)
        response_format = _build_response_format(schema, settings.structured_mode)
        rate_limiter = _get_rate_limiter(settings.requests_per_minute)
        current_prompt = base_prompt
        last_raw_output = ""
        last_error: Exception | None = None

        with _create_client(settings) as client:
            for attempt in range(1 + settings.max_validation_retries):
                try:
                    raw_output, p_tokens, c_tokens, backoff_retries = (
                        _request_completion(
                            client=client,
                            prompt=current_prompt,
                            model=resolved_model,
                            temperature=temperature,
                            response_format=response_format,
                            settings=settings,
                            rate_limiter=rate_limiter,
                        )
                    )
                except groq.BadRequestError as exc:
                    failed_gen = _extract_json_validate_failed_output(exc)
                    if failed_gen is None:
                        raise
                    last_error = exc
                    last_raw_output = failed_gen
                    if attempt < settings.max_validation_retries:
                        retries_used += 1
                        current_prompt = _append_validation_feedback(
                            base_prompt,
                            failed_gen,
                            exc,
                        )
                        continue
                    raise LLMValidationError(
                        f"Groq JSON validation failed for {schema.__name__} "
                        f"after {settings.max_validation_retries} retries: {last_error}",
                        raw_output=last_raw_output,
                    ) from exc

                prompt_tokens += p_tokens
                completion_tokens += c_tokens
                retries_used += backoff_retries
                last_raw_output = raw_output

                try:
                    result = _parse_and_validate(raw_output, schema)
                except (json.JSONDecodeError, ValidationError) as exc:
                    last_error = exc
                    if attempt < settings.max_validation_retries:
                        retries_used += 1
                        current_prompt = _append_validation_feedback(
                            base_prompt,
                            raw_output,
                            exc,
                        )
                        continue
                    raise LLMValidationError(
                        f"Failed to validate response against {schema.__name__} "
                        f"after {settings.max_validation_retries} retries: {last_error}",
                        raw_output=last_raw_output,
                    ) from exc

                if cache_file is not None:
                    _write_cache(cache_file, result)
                return result

        raise LLMValidationError(
            f"Failed to validate response against {schema.__name__}: {last_error}",
            raw_output=last_raw_output,
        )
    finally:
        _log_call(
            model=resolved_model,
            start_time=start_time,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            retries_used=retries_used,
            cache_hit=cache_hit,
        )
