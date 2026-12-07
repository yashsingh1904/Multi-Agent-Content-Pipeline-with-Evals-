from app.config import load_settings
from app.llm import call_llm
from app.schemas import Draft, JudgeScore, PairwiseResult

PROMPT_VERSION = "v1"

SCORE_PROMPT = (
    "You are an impartial evaluator. Score the draft against the source text "
    "using the rubric below.\n"
    "Score each criterion (faithfulness, coverage, tone, clarity) as an integer "
    "from 1 to 5 and explain your reasoning.\n\n"
    "Rubric:\n{rubric}\n\n"
    "Source:\n{source}\n\n"
    "Draft:\n{draft_json}"
)

COMPARE_PROMPT = (
    "You are an impartial evaluator. Compare Draft A and Draft B against the "
    "source text using the rubric below.\n"
    "Return winner as 'A', 'B', or 'tie' and explain your reasoning.\n\n"
    "Rubric:\n{rubric}\n\n"
    "Source:\n{source}\n\n"
    "Draft A:\n{draft_a_json}\n\n"
    "Draft B:\n{draft_b_json}"
)


def score(
    source: str,
    draft: Draft,
    rubric: str,
    model: str | None = None,
) -> JudgeScore:
    """Score a Draft against a source and verbatim rubric using JUDGE_MODEL."""
    settings = load_settings()
    resolved_model = model or settings.judge_model
    prompt = SCORE_PROMPT.format(
        rubric=rubric,
        source=source,
        draft_json=draft.model_dump_json(indent=2),
    )
    return call_llm(
        prompt=prompt,
        schema=JudgeScore,
        model=resolved_model,
        temperature=0.0,
    )


def compare(
    source: str,
    draft_a: Draft,
    draft_b: Draft,
    rubric: str,
    model: str | None = None,
) -> PairwiseResult:
    """Compare Draft A and Draft B against a source and verbatim rubric."""
    settings = load_settings()
    resolved_model = model or settings.judge_model
    prompt = COMPARE_PROMPT.format(
        rubric=rubric,
        source=source,
        draft_a_json=draft_a.model_dump_json(indent=2),
        draft_b_json=draft_b.model_dump_json(indent=2),
    )
    return call_llm(
        prompt=prompt,
        schema=PairwiseResult,
        model=resolved_model,
        temperature=0.0,
    )
