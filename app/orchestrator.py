import json
import logging
import time
from typing import Any, Callable, TypeVar
import uuid

from pydantic import BaseModel

from app.config import load_settings
from app.llm import get_last_call_meta, set_run_id
from app.schemas import CriticReport, Draft, PipelineState, StageLog
from app.stages.critic import critique
from app.stages.drafter import write_draft
from app.stages.extractor import extract
from app.stages.outliner import make_outline
from app.stages.reviser import revise

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _best_draft_index(reports: list[CriticReport]) -> int:
    if not reports:
        raise ValueError("Cannot select best draft from empty reports.")
    best_idx = 0
    best_score = reports[0].score
    for idx, report in enumerate(reports[1:], start=1):
        if report.score > best_score:
            best_score = report.score
            best_idx = idx
    return best_idx


def final_draft(state: PipelineState) -> Draft:
    """Return the highest-scoring draft from a completed PipelineState."""
    if state.best_index is None or not (0 <= state.best_index < len(state.drafts)):
        raise ValueError("PipelineState does not contain a valid best draft.")
    return state.drafts[state.best_index]


def _run_stage(
    stage_name: str,
    fn: Callable[[], T],
    run_id: str,
    log_content: bool,
    round_num: int | None = None,
) -> tuple[T, StageLog]:
    start = time.perf_counter()
    result = fn()
    meta = get_last_call_meta()

    if meta is not None:
        latency_ms = float(meta.get("latency_ms", 0.0))
        retries_used = int(meta.get("retries_used", 0))
        tokens = int(meta.get("prompt_tokens", 0)) + int(
            meta.get("completion_tokens", 0)
        )
        cache_hit = bool(meta.get("cache_hit", False))
    else:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        retries_used = 0
        tokens = 0
        cache_hit = False

    score = result.score if isinstance(result, CriticReport) else None
    stage_log = StageLog(
        name=stage_name,
        latency_ms=latency_ms,
        retries_used=retries_used,
        tokens=tokens,
        cache_hit=cache_hit,
        round=round_num,
        score=score,
    )

    log_payload: dict[str, Any] = {
        "run_id": run_id,
        "stage": stage_name,
        "latency_ms": stage_log.latency_ms,
        "retries_used": stage_log.retries_used,
        "tokens": stage_log.tokens,
        "cache_hit": stage_log.cache_hit,
        "score": stage_log.score,
        "round": stage_log.round,
    }
    if log_content:
        log_payload["content"] = result.model_dump()
    logger.info(json.dumps(log_payload))
    return result, stage_log


def run_pipeline(source: str, run_id: str | None = None) -> PipelineState:
    """Run extract -> outline -> draft, then critique/revise until pass or MAX_ROUNDS."""
    settings = load_settings()
    resolved_run_id = run_id or str(uuid.uuid4())
    run_start = time.perf_counter()
    stage_logs: list[StageLog] = []

    set_run_id(resolved_run_id)
    try:
        facts, extract_log = _run_stage(
            "extract",
            lambda: extract(source),
            run_id=resolved_run_id,
            log_content=settings.log_content,
        )
        stage_logs.append(extract_log)

        outline, outline_log = _run_stage(
            "outline",
            lambda: make_outline(facts),
            run_id=resolved_run_id,
            log_content=settings.log_content,
        )
        stage_logs.append(outline_log)

        current_draft, draft_log = _run_stage(
            "draft",
            lambda: write_draft(facts, outline),
            run_id=resolved_run_id,
            log_content=settings.log_content,
        )
        stage_logs.append(draft_log)

        drafts: list[Draft] = []
        reports: list[CriticReport] = []
        stop_reason: str | None = None
        rounds_completed = 0

        for round_num in range(1, settings.max_rounds + 1):
            drafts.append(current_draft)
            report, critique_log = _run_stage(
                "critique",
                lambda: critique(facts, current_draft),
                run_id=resolved_run_id,
                log_content=settings.log_content,
                round_num=round_num,
            )
            stage_logs.append(critique_log)
            reports.append(report)
            rounds_completed = round_num

            if report.score >= settings.pass_score:
                stop_reason = "passed"
                break

            if round_num < settings.max_rounds:
                current_draft, revise_log = _run_stage(
                    "revise",
                    lambda: revise(facts, current_draft, report.issues),
                    run_id=resolved_run_id,
                    log_content=settings.log_content,
                    round_num=round_num,
                )
                stage_logs.append(revise_log)
            else:
                stop_reason = "max_rounds"

        best_idx = _best_draft_index(reports)
        total_latency_ms = round((time.perf_counter() - run_start) * 1000, 2)
        summary_payload: dict[str, Any] = {
            "run_id": resolved_run_id,
            "stage": "summary",
            "latency_ms": total_latency_ms,
            "retries_used": sum(s.retries_used for s in stage_logs),
            "tokens": sum(s.tokens for s in stage_logs),
            "score": reports[best_idx].score,
            "round": rounds_completed,
            "stop_reason": stop_reason,
        }
        if settings.log_content:
            summary_payload["source"] = source
            summary_payload["final_draft"] = drafts[best_idx].model_dump()
        logger.info(json.dumps(summary_payload))

        return PipelineState(
            source=source,
            facts=facts,
            outline=outline,
            drafts=drafts,
            reports=reports,
            stage_logs=stage_logs,
            round=rounds_completed,
            stop_reason=stop_reason,
            best_index=best_idx,
        )
    finally:
        set_run_id(None)
