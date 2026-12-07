import json

from app.config import load_settings
from app.llm import call_llm
from app.schemas import Draft, Facts, Issue

PROMPT_VERSION = "v1"

REVISE_PROMPT = (
    "Revise the draft to fix ONLY the listed issues while keeping everything else unchanged.\n"
    "Rules:\n"
    "- Fix only the listed issues.\n"
    "- Keep all unaffected sentences, structure, and wording unchanged.\n"
    "- Do NOT add any new claims or details that are not supported by the facts.\n\n"
    "Facts:\n{facts_json}\n\n"
    "Current Draft:\n{draft_json}\n\n"
    "Issues to Fix:\n{issues_json}"
)


def revise(facts: Facts, draft: Draft, issues: list[Issue]) -> Draft:
    """Revise a Draft to fix only the specified Issues using only Facts."""
    settings = load_settings()
    issues_json = json.dumps(
        [issue.model_dump() for issue in issues],
        indent=2,
    )
    prompt = REVISE_PROMPT.format(
        facts_json=facts.model_dump_json(indent=2),
        draft_json=draft.model_dump_json(indent=2),
        issues_json=issues_json,
    )
    return call_llm(
        prompt=prompt,
        schema=Draft,
        model=settings.pipeline_model,
        temperature=0.2,
    )
