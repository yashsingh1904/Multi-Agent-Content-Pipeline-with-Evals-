from app.config import load_settings
from app.llm import call_llm
from app.schemas import Draft, Facts, Outline

PROMPT_VERSION = "v1"

DRAFT_PROMPT = (
    "Write a cohesive draft following the outline and grounded strictly in the facts below.\n"
    "Rules:\n"
    "- Do NOT state anything that is not supported by the provided facts.\n"
    "- Match the tone indicated in the facts.\n"
    "- Cover every section in the outline in order.\n\n"
    "Facts:\n{facts_json}\n\n"
    "Outline:\n{outline_json}"
)


def write_draft(facts: Facts, outline: Outline) -> Draft:
    """Generate a Draft grounded strictly in the provided Facts and Outline."""
    settings = load_settings()
    prompt = DRAFT_PROMPT.format(
        facts_json=facts.model_dump_json(indent=2),
        outline_json=outline.model_dump_json(indent=2),
    )
    return call_llm(
        prompt=prompt,
        schema=Draft,
        model=settings.pipeline_model,
        temperature=0.6,
    )
