from app.checks import unsupported_numbers
from app.config import load_settings
from app.llm import call_llm
from app.schemas import CriticReport, Draft, Facts, Issue

PROMPT_VERSION = "v1"

CRITIC_PROMPT = (
    "Evaluate the draft below against ONLY the provided facts.\n"
    "Rules:\n"
    "- Score the draft from 1 (very poor) to 10 (publication-ready).\n"
    "- List every issue with type ('faithfulness', 'coverage', 'tone', or 'clarity'), "
    "a clear description, and the exact quote from the draft.\n"
    "- Weight faithfulness issues (any claim, number, entity, or detail not supported "
    "by the facts) most heavily.\n\n"
    "Facts:\n{facts_json}\n\n"
    "Draft:\n{draft_json}"
)


def _merge_unsupported_numbers(
    report: CriticReport,
    missing_numbers: list[str],
) -> CriticReport:
    if not missing_numbers:
        clamped = max(1, min(10, report.score))
        if clamped == report.score:
            return report
        return report.model_copy(update={"score": clamped})

    faithfulness_quotes = [
        issue.quote for issue in report.issues if issue.type == "faithfulness"
    ]
    added_issues = [
        Issue(
            type="faithfulness",
            description=f"Number or percentage '{num}' does not appear in the facts.",
            quote=num,
        )
        for num in missing_numbers
        if not any(num in quote for quote in faithfulness_quotes)
    ]
    if not added_issues:
        return report.model_copy(update={"score": max(1, min(10, report.score))})

    lowered_score = max(1, min(10, report.score) - 3 * len(added_issues))
    return CriticReport(
        score=lowered_score,
        issues=[*report.issues, *added_issues],
    )


def critique(facts: Facts, draft: Draft) -> CriticReport:
    """Critique a Draft against Facts and merge deterministic number checks."""
    settings = load_settings()
    prompt = CRITIC_PROMPT.format(
        facts_json=facts.model_dump_json(indent=2),
        draft_json=draft.model_dump_json(indent=2),
    )
    report = call_llm(
        prompt=prompt,
        schema=CriticReport,
        model=settings.critic_model,
        temperature=0.0,
    )
    missing_numbers = unsupported_numbers(facts, draft)
    return _merge_unsupported_numbers(report, missing_numbers)
