import argparse
import json
import logging
from pathlib import Path

from app.orchestrator import final_draft, run_pipeline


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


def _round_latencies(records: list[dict[str, object]], num_rounds: int) -> list[float]:
    latencies: list[float] = []
    # Initial 3 calls are extract, outline, draft; round 1 has critique at index 3;
    # subsequent rounds each have revise + critique.
    cursor = 3
    for round_idx in range(num_rounds):
        count = 1 if round_idx == 0 else 2
        slice_records = records[cursor : cursor + count]
        cursor += count
        total = sum(float(r.get("latency_ms", 0.0)) for r in slice_records)
        latencies.append(round(total, 2))
    return latencies


def main(argv: list[str] | None = None) -> None:
    """Run the full pipeline on a file and print the best draft and per-round summary."""
    parser = argparse.ArgumentParser(
        description="Run the full content pipeline with critique/revision rounds."
    )
    parser.add_argument("file", help="Path to the input text file.")
    args = parser.parse_args(argv)

    source = Path(args.file).read_text(encoding="utf-8")

    llm_logger = logging.getLogger("app.llm")
    previous_level = llm_logger.level
    handler = _CaptureHandler()
    llm_logger.addHandler(handler)
    if llm_logger.level == logging.NOTSET or llm_logger.level > logging.INFO:
        llm_logger.setLevel(logging.INFO)

    try:
        state = run_pipeline(source)
    finally:
        llm_logger.removeHandler(handler)
        llm_logger.setLevel(previous_level)

    best = final_draft(state)
    latencies = _round_latencies(handler.records, len(state.reports))

    print(best.model_dump_json(indent=2))
    print(f"Stop reason: {state.stop_reason} (best_index={state.best_index})")
    for idx, report in enumerate(state.reports):
        latency = latencies[idx] if idx < len(latencies) else 0.0
        print(
            f"Round {idx + 1}: score={report.score}, "
            f"issues={len(report.issues)}, latency_ms={latency:.2f}"
        )


if __name__ == "__main__":
    main()
