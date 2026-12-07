import json
import logging
import threading
import time
import uuid

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from app.config import load_settings
from app.llm import LLMAuthError, LLMValidationError
from app.orchestrator import final_draft, run_pipeline
from app.schemas import CriticReport, Draft, StageLog

logger = logging.getLogger(__name__)

app = FastAPI()

_semaphore_lock = threading.Lock()
_semaphore: threading.Semaphore | None = None
_semaphore_limit: int | None = None


class GenerateRequest(BaseModel):
    text: str
    debug: bool = False

    @field_validator("text")
    @classmethod
    def _non_empty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty.")
        return value


class GenerateResponse(BaseModel):
    run_id: str
    final_draft: Draft
    stop_reason: str | None
    rounds: int
    total_latency_ms: float
    total_tokens: int
    stage_logs: list[StageLog] | None = None
    drafts: list[Draft] | None = None
    reports: list[CriticReport] | None = None


def _get_semaphore(max_concurrent_runs: int) -> threading.Semaphore:
    global _semaphore, _semaphore_limit
    with _semaphore_lock:
        if _semaphore is None or _semaphore_limit != max_concurrent_runs:
            _semaphore = threading.Semaphore(max_concurrent_runs)
            _semaphore_limit = max_concurrent_runs
        return _semaphore


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post(
    "/generate",
    response_model=GenerateResponse,
    response_model_exclude_none=True,
)
def generate(body: GenerateRequest) -> GenerateResponse | JSONResponse:
    """Run the content pipeline on input text."""
    run_id = str(uuid.uuid4())
    try:
        settings = load_settings()
    except Exception:
        logger.error(json.dumps({"run_id": run_id, "stage": "config", "error": "configuration_error"}))
        return JSONResponse(status_code=500, content={"run_id": run_id})

    if len(body.text) > settings.max_source_chars:
        return JSONResponse(
            status_code=422,
            content={
                "detail": (
                    f"text length ({len(body.text)} chars) exceeds "
                    f"MAX_SOURCE_CHARS ({settings.max_source_chars})."
                )
            },
        )

    semaphore = _get_semaphore(settings.max_concurrent_runs)
    if not semaphore.acquire(blocking=False):
        logger.warning(json.dumps({"run_id": run_id, "stage": "concurrency", "error": "limit_exceeded"}))
        return JSONResponse(
            status_code=429,
            content={"detail": "Too many concurrent runs.", "run_id": run_id},
        )

    start_time = time.perf_counter()
    try:
        state = run_pipeline(body.text, run_id=run_id)
    except LLMValidationError:
        logger.error(json.dumps({"run_id": run_id, "stage": "pipeline", "error": "llm_validation_error"}))
        return JSONResponse(
            status_code=502,
            content={"detail": "LLM validation failed.", "run_id": run_id},
        )
    except LLMAuthError:
        logger.error(json.dumps({"run_id": run_id, "stage": "pipeline", "error": "llm_auth_error"}))
        return JSONResponse(
            status_code=500,
            content={"detail": "LLM service error."},
        )
    except Exception:
        logger.error(json.dumps({"run_id": run_id, "stage": "pipeline", "error": "unexpected_error"}))
        return JSONResponse(
            status_code=500,
            content={"run_id": run_id},
        )
    finally:
        semaphore.release()

    total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    total_tokens = sum(log.tokens for log in state.stage_logs)

    return GenerateResponse(
        run_id=run_id,
        final_draft=final_draft(state),
        stop_reason=state.stop_reason,
        rounds=state.round,
        total_latency_ms=total_latency_ms,
        total_tokens=total_tokens,
        stage_logs=state.stage_logs if body.debug else None,
        drafts=state.drafts if body.debug else None,
        reports=state.reports if body.debug else None,
    )
