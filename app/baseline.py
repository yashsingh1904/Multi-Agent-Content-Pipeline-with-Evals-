import argparse
from pathlib import Path

from app.checks import validate_source_length
from app.config import load_settings
from app.llm import call_llm
from app.schemas import Draft

PROMPT_VERSION = "v1"

BASELINE_PROMPT = (
    "Write a faithful, well-structured piece from the source text below.\n"
    "Rules:\n"
    "- Use ONLY facts stated in the source; do not add outside knowledge or claims.\n"
    "- Preserve all caveats and uncertainty from the source.\n"
    "- Do NOT invent numbers, statistics, or percentages.\n\n"
    "Source:\n{source}"
)


def baseline(source: str) -> Draft:
    """Generate a Draft from source in a single LLM call."""
    settings = load_settings()
    validate_source_length(source, settings.max_source_chars)
    prompt = BASELINE_PROMPT.format(source=source)
    return call_llm(
        prompt=prompt,
        schema=Draft,
        model=settings.pipeline_model,
        temperature=0.6,
    )


def main(argv: list[str] | None = None) -> None:
    """Run the single-call baseline on a text file and print the Draft JSON."""
    parser = argparse.ArgumentParser(
        description="Run the single-call baseline on a text file."
    )
    parser.add_argument("file", help="Path to the input text file.")
    args = parser.parse_args(argv)

    source = Path(args.file).read_text(encoding="utf-8")
    draft = baseline(source)
    print(draft.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
