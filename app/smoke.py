import json
import logging

from pydantic import BaseModel

from app.llm import call_llm


class SmokeResponse(BaseModel):
    answer: str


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


def main() -> None:
    llm_logger = logging.getLogger("app.llm")
    previous_level = llm_logger.level
    handler = _CaptureHandler()
    llm_logger.addHandler(handler)
    if llm_logger.level == logging.NOTSET or llm_logger.level > logging.INFO:
        llm_logger.setLevel(logging.INFO)

    try:
        result = call_llm("Reply with a short greeting.", SmokeResponse)
    finally:
        llm_logger.removeHandler(handler)
        llm_logger.setLevel(previous_level)

    meta = handler.records[-1] if handler.records else {}
    print(f"Result: {result.model_dump()}")
    print(f"Latency (ms): {meta.get('latency_ms', 'unknown')}")
    print(
        "Token usage: "
        f"prompt_tokens={meta.get('prompt_tokens', 0)}, "
        f"completion_tokens={meta.get('completion_tokens', 0)}"
    )


if __name__ == "__main__":
    main()
