from app.config import load_settings
from app.llm import call_llm
from app.schemas import Facts

PROMPT_VERSION = "v1"

EXTRACT_PROMPT = (
    "Extract structured facts from the source text below.\n"
    "Rules:\n"
    "- Report ONLY what is explicitly stated in the source text.\n"
    "- Do NOT use any outside knowledge, assumptions, or extrapolations.\n"
    "- Include notable quotes verbatim from the source when present.\n\n"
    "Source:\n{source}"
)


def _validate_source_length(source: str, max_source_chars: int) -> None:
    if len(source) > max_source_chars:
        raise ValueError(
            f"Source length ({len(source)} chars) exceeds "
            f"MAX_SOURCE_CHARS ({max_source_chars})."
        )


def extract(source: str) -> Facts:
    """Extract structured Facts strictly from the provided source text."""
    settings = load_settings()
    _validate_source_length(source, settings.max_source_chars)
    prompt = EXTRACT_PROMPT.format(source=source)
    return call_llm(
        prompt=prompt,
        schema=Facts,
        model=settings.pipeline_model,
        temperature=0.2,
    )
