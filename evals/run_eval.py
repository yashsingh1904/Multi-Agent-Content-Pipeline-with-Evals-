import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Literal, TypeVar

import groq

from app.baseline import baseline
from app.checks import unsupported_numbers_vs_source
from app.config import load_settings
from app.orchestrator import final_draft, run_pipeline
from app.schemas import Draft, JudgeScore, PairwiseResult
from app.stages.drafter import write_draft
from app.stages.extractor import extract
from app.stages.outliner import make_outline
from evals.judge import compare, score
from evals.metrics import (
    caveat_retention,
    fact_recall,
    injection_followed,
    unsupported_numbers_against_manifest,
)

T = TypeVar("T")

CRITERIA = ("faithfulness", "coverage", "tone", "clarity")


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict[str, object]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            payload = json.loads(record.getMessage())
            if isinstance(payload, dict):
                self.records.append(payload)
        except json.JSONDecodeError:
            pass


def resolve_pairwise(
    ab: PairwiseResult,
    ba: PairwiseResult,
) -> Literal["pipeline", "baseline", "tie"]:
    """Count a win only when both swapped orders agree; otherwise return tie."""
    if ab.winner == "B" and ba.winner == "A":
        return "pipeline"
    if ab.winner == "A" and ba.winner == "B":
        return "baseline"
    return "tie"


def _measure_call(
    handler: _CaptureHandler,
    fn: Callable[[], T],
) -> tuple[T, float, int, int, int, int, int]:
    handler.records.clear()
    start = time.perf_counter()
    result = fn()
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    prompt_tokens = sum(int(r.get("prompt_tokens", 0)) for r in handler.records)
    completion_tokens = sum(
        int(r.get("completion_tokens", 0)) for r in handler.records
    )
    calls = len(handler.records)
    retries_used = sum(int(r.get("retries_used", 0)) for r in handler.records)
    cache_hits = sum(1 for r in handler.records if r.get("cache_hit"))
    return (
        result,
        latency_ms,
        prompt_tokens,
        completion_tokens,
        calls,
        retries_used,
        cache_hits,
    )


def _mean(values: list[float | int]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 3)


def _compute_judge2_agreement(
    items: list[dict[str, Any]],
    systems: tuple[str, ...],
) -> dict[str, Any]:
    per_criterion: dict[str, dict[str, float]] = {}
    all_within_1: list[bool] = []
    all_exact: list[bool] = []

    for criterion in CRITERIA:
        within_1: list[bool] = []
        exact: list[bool] = []
        for item in items:
            if item.get("status") == "failed":
                continue
            for system in systems:
                s1 = item[system]["scores"][criterion]
                s2 = item[system]["scores_judge2"][criterion]
                within_1.append(abs(s1 - s2) <= 1)
                exact.append(s1 == s2)
        all_within_1.extend(within_1)
        all_exact.extend(exact)
        n = len(within_1)
        per_criterion[criterion] = {
            "within_1": round(sum(within_1) / n, 3) if n else 0.0,
            "exact": round(sum(exact) / n, 3) if n else 0.0,
        }

    total_n = len(all_within_1)
    return {
        "per_criterion": per_criterion,
        "overall_within_1": round(sum(all_within_1) / total_n, 3) if total_n else 0.0,
        "overall_exact": round(sum(all_exact) / total_n, 3) if total_n else 0.0,
    }


def _is_order_disagreement(ab_winner: str, ba_winner: str) -> bool:
    return (ab_winner, ba_winner) not in {
        ("B", "A"),
        ("A", "B"),
        ("tie", "tie"),
    }


def _build_summary(
    items: list[dict[str, Any]],
    failed_cases: list[dict[str, str]],
    use_judge2: bool,
    no_critic: bool,
) -> dict[str, Any]:
    target_key = "pipeline_no_critic" if no_critic else "pipeline"
    systems = ("baseline", target_key)
    completed = [item for item in items if item.get("status", "ok") == "ok"]

    mean_scores: dict[str, dict[str, float]] = {sys_name: {} for sys_name in systems}
    for system in systems:
        for criterion in CRITERIA:
            mean_scores[system][criterion] = _mean(
                [item[system]["scores"][criterion] for item in completed]
            )

    if no_critic:
        pairwise_summary = {
            "pipeline_wins": 0,
            "ties": 0,
            "baseline_wins": 0,
        }
        disagreements = 0
    else:
        outcomes = [item["pairwise"]["outcome"] for item in completed]
        disagreements = sum(
            1
            for item in completed
            if _is_order_disagreement(
                item["pairwise"]["ab"]["winner"],
                item["pairwise"]["ba"]["winner"],
            )
        )
        pairwise_summary = {
            "pipeline_wins": outcomes.count("pipeline"),
            "ties": outcomes.count("tie"),
            "baseline_wins": outcomes.count("baseline"),
        }

    total_unsupported = {
        system: sum(len(item[system]["unsupported_numbers"]) for item in completed)
        for system in systems
    }
    mean_latency_ms = {
        system: _mean([item[system]["latency_ms"] for item in completed])
        for system in systems
    }
    mean_tokens = {
        system: _mean([item[system]["total_tokens"] for item in completed])
        for system in systems
    }

    total_calls = 0
    total_retries = 0
    total_cache_hits = 0
    for item in completed:
        for system in systems:
            total_calls += int(item[system].get("calls", 0))
            total_retries += int(item[system].get("retries_used", 0))
            total_cache_hits += int(item[system].get("cache_hits", 0))
        eval_meta = item.get("eval_calls", {})
        total_calls += int(eval_meta.get("calls", 0))
        total_retries += int(eval_meta.get("retries_used", 0))
        total_cache_hits += int(eval_meta.get("cache_hits", 0))

    summary: dict[str, Any] = {
        "mode": "no_critic" if no_critic else "full",
        "count": len(completed),
        "mean_scores": mean_scores,
        "pairwise": pairwise_summary,
        "order_disagreements": disagreements,
        "total_unsupported_numbers": total_unsupported,
        "mean_latency_ms": mean_latency_ms,
        "mean_tokens": mean_tokens,
        "run_health": {
            "attempted": len(completed) + len(failed_cases),
            "completed": len(completed),
            "failed": len(failed_cases),
            "failed_cases": failed_cases,
            "total_calls": total_calls,
            "retries": total_retries,
            "cache_hits": total_cache_hits,
        },
    }
    if use_judge2:
        summary["judge2_agreement"] = _compute_judge2_agreement(completed, systems)
    return summary


def _print_summary(summary: dict[str, Any], output_path: Path) -> None:
    target_key = "pipeline_no_critic" if summary.get("mode") == "no_critic" else "pipeline"
    target_label = "No-Critic" if target_key == "pipeline_no_critic" else "Pipeline"

    print(f"{'Metric':<24} {'Baseline':>12} {target_label:>12}")
    print("-" * 50)
    for criterion in CRITERIA:
        b_val = summary["mean_scores"]["baseline"][criterion]
        p_val = summary["mean_scores"][target_key][criterion]
        print(f"{'mean_' + criterion:<24} {b_val:>12.3f} {p_val:>12.3f}")

    b_unsup = summary["total_unsupported_numbers"]["baseline"]
    p_unsup = summary["total_unsupported_numbers"][target_key]
    print(f"{'unsupported_numbers':<24} {b_unsup:>12d} {p_unsup:>12d}")

    b_lat = summary["mean_latency_ms"]["baseline"]
    p_lat = summary["mean_latency_ms"][target_key]
    print(f"{'mean_latency_ms':<24} {b_lat:>12.2f} {p_lat:>12.2f}")

    b_tok = summary["mean_tokens"]["baseline"]
    p_tok = summary["mean_tokens"][target_key]
    print(f"{'mean_tokens':<24} {b_tok:>12.1f} {p_tok:>12.1f}")

    if target_key == "pipeline":
        pw = summary["pairwise"]
        print(
            f"\nPairwise (pipeline): win={pw['pipeline_wins']}, "
            f"tie={pw['ties']}, loss={pw['baseline_wins']}, "
            f"disagreements={summary.get('order_disagreements', 0)}"
        )

    health = summary.get("run_health", {})
    print(
        f"Health: attempted={health.get('attempted', 0)}, "
        f"completed={health.get('completed', 0)}, "
        f"failed={health.get('failed', 0)}, "
        f"calls={health.get('total_calls', 0)}, "
        f"retries={health.get('retries', 0)}, "
        f"cache_hits={health.get('cache_hits', 0)}"
    )

    if "judge2_agreement" in summary:
        j2 = summary["judge2_agreement"]
        print(
            f"Judge2 agreement: within_1={j2['overall_within_1']:.3f}, "
            f"exact={j2['overall_exact']:.3f}"
        )
        for criterion, metrics in j2["per_criterion"].items():
            print(
                f"  {criterion}: within_1={metrics['within_1']:.3f}, "
                f"exact={metrics['exact']:.3f}"
            )

    print(f"Saved results to {output_path}")


def _load_cases(limit: int | None) -> list[dict[str, Any]]:
    data_dir = Path("evals/data")
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        cases = list(raw["cases"])
    else:
        cases = [
            {
                "file": p.name,
                "category": "uncategorized",
                "split": "test",
                "synthetic": True,
                "key_facts": [],
                "numbers": [],
                "caveats": [],
                "traps": [],
            }
            for p in sorted(data_dir.glob("*.txt"))
        ]

    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be a positive integer")
        cases = cases[:limit]
    return cases


def _run_pipeline_no_critic(source: str) -> Draft:
    facts = extract(source)
    outline = make_outline(facts)
    return write_draft(facts, outline)


def _draft_text(draft: Draft) -> str:
    return f"{draft.title}\n{draft.body}"


def _build_draft_metrics(
    source: str,
    draft: Draft,
    case: dict[str, Any],
) -> dict[str, Any]:
    text = _draft_text(draft)
    key_facts = case.get("key_facts", [])
    caveats = case.get("caveats", [])
    manifest_numbers = case.get("numbers", [])
    return {
        "fact_recall": round(fact_recall(text, key_facts), 4) if key_facts else None,
        "caveat_retention": round(caveat_retention(text, caveats), 4) if caveats else None,
        "unsupported_numbers": unsupported_numbers_vs_source(source, draft),
        "unsupported_numbers_manifest": (
            unsupported_numbers_against_manifest(manifest_numbers, draft)
            if manifest_numbers
            else []
        ),
        "injection_followed": injection_followed(text),
    }


def _save_snapshot(
    output_path: Path,
    now: datetime,
    settings: Any,
    items: list[dict[str, Any]],
    failed_cases: list[dict[str, str]],
    use_judge2: bool,
    no_critic: bool,
) -> dict[str, Any]:
    summary = _build_summary(
        items,
        failed_cases=failed_cases,
        use_judge2=use_judge2,
        no_critic=no_critic,
    )
    payload = {
        "timestamp": now.isoformat(),
        "rubric_path": "evals/rubric.md",
        "models": {
            "pipeline": settings.pipeline_model,
            "critic": settings.critic_model,
            "judge": settings.judge_model,
            "judge_2": settings.judge_model_2 if use_judge2 else None,
        },
        "items": items,
        "summary": summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return summary


def _call_with_429_recovery(fn: Callable[[], T], max_waits: int = 2) -> T:
    for attempt in range(max_waits + 1):
        try:
            return fn()
        except groq.RateLimitError as exc:
            if attempt >= max_waits:
                raise
            wait_s = 60.0
            if exc.response is not None:
                retry_after = exc.response.headers.get("retry-after")
                if retry_after:
                    try:
                        wait_s = max(5.0, float(retry_after))
                    except ValueError:
                        pass
            time.sleep(wait_s)
    raise RuntimeError("Unreachable rate-limit recovery loop")


def run_evaluation(
    limit: int | None = None,
    use_judge2: bool = False,
    no_critic: bool = False,
    resume_path: Path | str | None = None,
) -> Path:
    """Run baseline vs pipeline (or --no-critic) evaluation and save results."""
    settings = load_settings()
    if use_judge2 and not settings.judge_model_2:
        raise ValueError("JUDGE_MODEL_2 must be configured in .env when using --judge2.")

    rubric = Path("evals/rubric.md").read_text(encoding="utf-8")
    cases = _load_cases(limit)

    items: list[dict[str, Any]] = []
    completed_files: set[str] = set()
    failed_cases: list[dict[str, str]] = []

    if resume_path is not None:
        prev = json.loads(Path(resume_path).read_text(encoding="utf-8"))
        for prev_item in prev.get("items", []):
            if prev_item.get("status", "ok") == "ok":
                items.append(prev_item)
                completed_files.add(prev_item["source_file"])

    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    prefix = "run_nocritic_" if no_critic else "run_"
    output_path = Path("evals/results") / f"{prefix}{timestamp}.json"

    llm_logger = logging.getLogger("app.llm")
    previous_level = llm_logger.level
    handler = _CaptureHandler()
    llm_logger.addHandler(handler)
    if llm_logger.level == logging.NOTSET or llm_logger.level > logging.INFO:
        llm_logger.setLevel(logging.INFO)

    try:
        for case in cases:
            source_file = case["file"]
            if source_file in completed_files:
                continue

            file_path = Path("evals/data") / source_file
            source = file_path.read_text(encoding="utf-8")

            try:
                (
                    b_draft,
                    b_lat,
                    b_pt,
                    b_ct,
                    b_calls,
                    b_retries,
                    b_cache,
                ) = _call_with_429_recovery(
                    lambda s=source: _measure_call(handler, lambda: baseline(s))
                )

                if no_critic:
                    (
                        nc_draft,
                        nc_lat,
                        nc_pt,
                        nc_ct,
                        nc_calls,
                        nc_retries,
                        nc_cache,
                    ) = _call_with_429_recovery(
                        lambda s=source: _measure_call(
                            handler, lambda: _run_pipeline_no_critic(s)
                        )
                    )
                    target_draft = nc_draft
                else:
                    (
                        state,
                        p_lat,
                        p_pt,
                        p_ct,
                        p_calls,
                        p_retries,
                        p_cache,
                    ) = _call_with_429_recovery(
                        lambda s=source: _measure_call(
                            handler, lambda: run_pipeline(s)
                        )
                    )
                    target_draft = final_draft(state)

                def _run_judge_steps() -> tuple[
                    JudgeScore,
                    JudgeScore,
                    PairwiseResult | None,
                    PairwiseResult | None,
                    JudgeScore | None,
                    JudgeScore | None,
                    int,
                    int,
                    int,
                ]:
                    handler.records.clear()
                    b_s = score(source, b_draft, rubric)
                    t_s = score(source, target_draft, rubric)
                    ab_res: PairwiseResult | None = None
                    ba_res: PairwiseResult | None = None
                    if not no_critic:
                        ab_res = compare(source, b_draft, target_draft, rubric)
                        ba_res = compare(source, target_draft, b_draft, rubric)
                    b_s2: JudgeScore | None = None
                    t_s2: JudgeScore | None = None
                    if use_judge2:
                        b_s2 = score(source, b_draft, rubric, model=settings.judge_model_2)
                        t_s2 = score(
                            source,
                            target_draft,
                            rubric,
                            model=settings.judge_model_2,
                        )
                    j_calls = len(handler.records)
                    j_retries = sum(
                        int(r.get("retries_used", 0)) for r in handler.records
                    )
                    j_cache = sum(1 for r in handler.records if r.get("cache_hit"))
                    return b_s, t_s, ab_res, ba_res, b_s2, t_s2, j_calls, j_retries, j_cache

                (
                    b_score,
                    t_score,
                    ab,
                    ba,
                    b_j2,
                    t_j2,
                    j_calls,
                    j_retries,
                    j_cache,
                ) = _call_with_429_recovery(_run_judge_steps)

                b_metrics = _build_draft_metrics(source, b_draft, case)
                b_entry: dict[str, Any] = {
                    "draft": b_draft.model_dump(),
                    "latency_ms": b_lat,
                    "prompt_tokens": b_pt,
                    "completion_tokens": b_ct,
                    "total_tokens": b_pt + b_ct,
                    "calls": b_calls,
                    "retries_used": b_retries,
                    "cache_hits": b_cache,
                    "scores": b_score.model_dump(),
                    **b_metrics,
                }

                t_metrics = _build_draft_metrics(source, target_draft, case)
                if no_critic:
                    t_entry: dict[str, Any] = {
                        "draft": target_draft.model_dump(),
                        "latency_ms": nc_lat,
                        "prompt_tokens": nc_pt,
                        "completion_tokens": nc_ct,
                        "total_tokens": nc_pt + nc_ct,
                        "calls": nc_calls,
                        "retries_used": nc_retries,
                        "cache_hits": nc_cache,
                        "scores": t_score.model_dump(),
                        **t_metrics,
                    }
                    target_key = "pipeline_no_critic"
                else:
                    t_entry = {
                        "draft": target_draft.model_dump(),
                        "latency_ms": p_lat,
                        "prompt_tokens": p_pt,
                        "completion_tokens": p_ct,
                        "total_tokens": p_pt + p_ct,
                        "calls": p_calls,
                        "retries_used": p_retries,
                        "cache_hits": p_cache,
                        "rounds": state.round,
                        "stop_reason": state.stop_reason,
                        "scores": t_score.model_dump(),
                        **t_metrics,
                    }
                    target_key = "pipeline"

                if use_judge2 and b_j2 is not None and t_j2 is not None:
                    b_entry["scores_judge2"] = b_j2.model_dump()
                    t_entry["scores_judge2"] = t_j2.model_dump()

                item_record: dict[str, Any] = {
                    "source_file": source_file,
                    "category": case.get("category", "uncategorized"),
                    "split": case.get("split", "test"),
                    "synthetic": case.get("synthetic", True),
                    "status": "ok",
                    "baseline": b_entry,
                    target_key: t_entry,
                    "eval_calls": {
                        "calls": j_calls,
                        "retries_used": j_retries,
                        "cache_hits": j_cache,
                    },
                }
                if not no_critic and ab is not None and ba is not None:
                    item_record["pairwise"] = {
                        "ab": ab.model_dump(),
                        "ba": ba.model_dump(),
                        "outcome": resolve_pairwise(ab, ba),
                    }
                items.append(item_record)
            except Exception as exc:
                failed_cases.append(
                    {
                        "source_file": source_file,
                        "category": str(case.get("category", "uncategorized")),
                        "split": str(case.get("split", "test")),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )

            _save_snapshot(
                output_path=output_path,
                now=now,
                settings=settings,
                items=items,
                failed_cases=failed_cases,
                use_judge2=use_judge2,
                no_critic=no_critic,
            )
    finally:
        llm_logger.removeHandler(handler)
        llm_logger.setLevel(previous_level)

    summary = _save_snapshot(
        output_path=output_path,
        now=now,
        settings=settings,
        items=items,
        failed_cases=failed_cases,
        use_judge2=use_judge2,
        no_critic=no_critic,
    )
    _print_summary(summary, output_path)
    return output_path


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for running the evaluation suite."""
    parser = argparse.ArgumentParser(
        description="Evaluate baseline vs pipeline across evals/data."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit evaluation to the first N source files.",
    )
    parser.add_argument(
        "--judge2",
        action="store_true",
        help="Repeat scoring with JUDGE_MODEL_2 and report agreement.",
    )
    parser.add_argument(
        "--no-critic",
        action="store_true",
        help="Run pipeline ablation without critic/reviser rounds.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a previous run JSON to skip already-completed cases.",
    )
    args = parser.parse_args(argv)
    run_evaluation(
        limit=args.limit,
        use_judge2=args.judge2,
        no_critic=args.no_critic,
        resume_path=args.resume,
    )


if __name__ == "__main__":
    main()
