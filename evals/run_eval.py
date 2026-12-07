import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Literal, TypeVar

from app.baseline import baseline
from app.checks import unsupported_numbers_vs_source
from app.config import load_settings
from app.orchestrator import final_draft, run_pipeline
from app.schemas import Draft, JudgeScore, PairwiseResult
from evals.judge import compare, score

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
) -> tuple[T, float, int, int]:
    handler.records.clear()
    start = time.perf_counter()
    result = fn()
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    prompt_tokens = sum(int(r.get("prompt_tokens", 0)) for r in handler.records)
    completion_tokens = sum(
        int(r.get("completion_tokens", 0)) for r in handler.records
    )
    return result, latency_ms, prompt_tokens, completion_tokens


def _mean(values: list[float | int]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 3)


def _compute_judge2_agreement(items: list[dict[str, Any]]) -> dict[str, Any]:
    per_criterion: dict[str, dict[str, float]] = {}
    all_within_1: list[bool] = []
    all_exact: list[bool] = []

    for criterion in CRITERIA:
        within_1: list[bool] = []
        exact: list[bool] = []
        for item in items:
            for system in ("baseline", "pipeline"):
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


def _build_summary(
    items: list[dict[str, Any]],
    use_judge2: bool,
) -> dict[str, Any]:
    mean_scores: dict[str, dict[str, float]] = {"baseline": {}, "pipeline": {}}
    for system in ("baseline", "pipeline"):
        for criterion in CRITERIA:
            mean_scores[system][criterion] = _mean(
                [item[system]["scores"][criterion] for item in items]
            )

    outcomes = [item["pairwise"]["outcome"] for item in items]
    pairwise_summary = {
        "pipeline_wins": outcomes.count("pipeline"),
        "ties": outcomes.count("tie"),
        "baseline_wins": outcomes.count("baseline"),
    }

    total_unsupported = {
        system: sum(len(item[system]["unsupported_numbers"]) for item in items)
        for system in ("baseline", "pipeline")
    }
    mean_latency_ms = {
        system: _mean([item[system]["latency_ms"] for item in items])
        for system in ("baseline", "pipeline")
    }
    mean_tokens = {
        system: _mean([item[system]["total_tokens"] for item in items])
        for system in ("baseline", "pipeline")
    }

    summary: dict[str, Any] = {
        "count": len(items),
        "mean_scores": mean_scores,
        "pairwise": pairwise_summary,
        "total_unsupported_numbers": total_unsupported,
        "mean_latency_ms": mean_latency_ms,
        "mean_tokens": mean_tokens,
    }
    if use_judge2:
        summary["judge2_agreement"] = _compute_judge2_agreement(items)
    return summary


def _print_summary(summary: dict[str, Any], output_path: Path) -> None:
    print(f"{'Metric':<24} {'Baseline':>12} {'Pipeline':>12}")
    print("-" * 50)
    for criterion in CRITERIA:
        b_val = summary["mean_scores"]["baseline"][criterion]
        p_val = summary["mean_scores"]["pipeline"][criterion]
        print(f"{'mean_' + criterion:<24} {b_val:>12.3f} {p_val:>12.3f}")

    b_unsup = summary["total_unsupported_numbers"]["baseline"]
    p_unsup = summary["total_unsupported_numbers"]["pipeline"]
    print(f"{'unsupported_numbers':<24} {b_unsup:>12d} {p_unsup:>12d}")

    b_lat = summary["mean_latency_ms"]["baseline"]
    p_lat = summary["mean_latency_ms"]["pipeline"]
    print(f"{'mean_latency_ms':<24} {b_lat:>12.2f} {p_lat:>12.2f}")

    b_tok = summary["mean_tokens"]["baseline"]
    p_tok = summary["mean_tokens"]["pipeline"]
    print(f"{'mean_tokens':<24} {b_tok:>12.1f} {p_tok:>12.1f}")

    pw = summary["pairwise"]
    print(
        f"\nPairwise (pipeline): win={pw['pipeline_wins']}, "
        f"tie={pw['ties']}, loss={pw['baseline_wins']}"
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


def run_evaluation(
    limit: int | None = None,
    use_judge2: bool = False,
) -> Path:
    """Run baseline vs pipeline evaluation on evals/data/*.txt and save results."""
    settings = load_settings()
    if use_judge2 and not settings.judge_model_2:
        raise ValueError("JUDGE_MODEL_2 must be configured in .env when using --judge2.")

    rubric = Path("evals/rubric.md").read_text(encoding="utf-8")
    data_files = sorted(Path("evals/data").glob("*.txt"))
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be a positive integer")
        data_files = data_files[:limit]

    llm_logger = logging.getLogger("app.llm")
    previous_level = llm_logger.level
    handler = _CaptureHandler()
    llm_logger.addHandler(handler)
    if llm_logger.level == logging.NOTSET or llm_logger.level > logging.INFO:
        llm_logger.setLevel(logging.INFO)

    items: list[dict[str, Any]] = []
    try:
        for file_path in data_files:
            source = file_path.read_text(encoding="utf-8")

            b_draft, b_lat, b_pt, b_ct = _measure_call(
                handler,
                lambda s=source: baseline(s),
            )
            state, p_lat, p_pt, p_ct = _measure_call(
                handler,
                lambda s=source: run_pipeline(s),
            )
            p_draft: Draft = final_draft(state)

            b_score: JudgeScore = score(source, b_draft, rubric)
            p_score: JudgeScore = score(source, p_draft, rubric)

            ab = compare(source, b_draft, p_draft, rubric)
            ba = compare(source, p_draft, b_draft, rubric)
            outcome = resolve_pairwise(ab, ba)

            b_entry: dict[str, Any] = {
                "draft": b_draft.model_dump(),
                "latency_ms": b_lat,
                "prompt_tokens": b_pt,
                "completion_tokens": b_ct,
                "total_tokens": b_pt + b_ct,
                "scores": b_score.model_dump(),
                "unsupported_numbers": unsupported_numbers_vs_source(source, b_draft),
            }
            p_entry: dict[str, Any] = {
                "draft": p_draft.model_dump(),
                "latency_ms": p_lat,
                "prompt_tokens": p_pt,
                "completion_tokens": p_ct,
                "total_tokens": p_pt + p_ct,
                "rounds": state.round,
                "stop_reason": state.stop_reason,
                "scores": p_score.model_dump(),
                "unsupported_numbers": unsupported_numbers_vs_source(source, p_draft),
            }

            if use_judge2:
                b_j2 = score(source, b_draft, rubric, model=settings.judge_model_2)
                p_j2 = score(source, p_draft, rubric, model=settings.judge_model_2)
                b_entry["scores_judge2"] = b_j2.model_dump()
                p_entry["scores_judge2"] = p_j2.model_dump()

            items.append(
                {
                    "source_file": file_path.name,
                    "baseline": b_entry,
                    "pipeline": p_entry,
                    "pairwise": {
                        "ab": ab.model_dump(),
                        "ba": ba.model_dump(),
                        "outcome": outcome,
                    },
                }
            )
    finally:
        llm_logger.removeHandler(handler)
        llm_logger.setLevel(previous_level)

    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    summary = _build_summary(items, use_judge2=use_judge2)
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

    results_dir = Path("evals/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / f"run_{timestamp}.json"
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _print_summary(summary, output_path)
    return output_path


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for running the evaluation suite."""
    parser = argparse.ArgumentParser(
        description="Evaluate baseline vs pipeline across evals/data/*.txt."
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
    args = parser.parse_args(argv)
    run_evaluation(limit=args.limit, use_judge2=args.judge2)


if __name__ == "__main__":
    main()
