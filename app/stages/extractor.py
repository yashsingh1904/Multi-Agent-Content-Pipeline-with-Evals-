from app.checks import validate_source_length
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


def extract(source: str) -> Facts:
    """Extract structured Facts strictly from the provided source text."""
    settings = load_settings()
    validate_source_length(source, settings.max_source_chars)
    prompt = EXTRACT_PROMPT.format(source=source)
    return call_llm(
        prompt=prompt,
        schema=Facts,
        model=settings.pipeline_model,
        temperature=0.2,
    )
