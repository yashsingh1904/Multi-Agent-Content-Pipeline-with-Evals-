from app.config import load_settings
from app.llm import call_llm
from app.schemas import Facts, Outline

PROMPT_VERSION = "v1"

OUTLINE_PROMPT = (
    "Create a structured outline based solely on the extracted facts below.\n"
    "Rules:\n"
    "- Use ONLY the provided facts; do not invent new information.\n"
    "- For each section, set points_used to valid 0-based indices into facts.key_points.\n\n"
    "Facts:\n{facts_json}"
)


def _validate_outline_indices(outline: Outline, key_points_count: int) -> None:
    for section_idx, section in enumerate(outline.sections):
        for point_idx in section.points_used:
            if point_idx < 0 or point_idx >= key_points_count:
                valid_range = (
                    f"0..{key_points_count - 1}" if key_points_count > 0 else "empty"
                )
                raise ValueError(
                    f"Outline section {section_idx} ({section.heading!r}) has "
                    f"out-of-range point index {point_idx} "
                    f"(valid indices for facts.key_points: {valid_range})."
                )


def make_outline(facts: Facts) -> Outline:
    """Build a structured Outline from Facts and validate key_points indices."""
    settings = load_settings()
    prompt = OUTLINE_PROMPT.format(facts_json=facts.model_dump_json(indent=2))
    outline = call_llm(
        prompt=prompt,
        schema=Outline,
        model=settings.pipeline_model,
        temperature=0.2,
    )
    _validate_outline_indices(outline, len(facts.key_points))
    return outline
