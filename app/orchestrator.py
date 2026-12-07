from app.config import load_settings
from app.schemas import CriticReport, Draft, PipelineState
from app.stages.critic import critique
from app.stages.drafter import write_draft
from app.stages.extractor import extract
from app.stages.outliner import make_outline
from app.stages.reviser import revise


def _best_draft_index(reports: list[CriticReport]) -> int:
    if not reports:
        raise ValueError("Cannot select best draft from empty reports.")
    best_idx = 0
    best_score = reports[0].score
    for idx, report in enumerate(reports[1:], start=1):
        if report.score > best_score:
            best_score = report.score
            best_idx = idx
    return best_idx


def final_draft(state: PipelineState) -> Draft:
    """Return the highest-scoring draft from a completed PipelineState."""
    if state.best_index is None or not (0 <= state.best_index < len(state.drafts)):
        raise ValueError("PipelineState does not contain a valid best draft.")
    return state.drafts[state.best_index]


def run_pipeline(source: str) -> PipelineState:
    """Run extract -> outline -> draft, then critique/revise until pass or MAX_ROUNDS."""
    settings = load_settings()
    facts = extract(source)
    outline = make_outline(facts)
    current_draft = write_draft(facts, outline)

    drafts: list[Draft] = []
    reports: list[CriticReport] = []
    stop_reason: str | None = None
    rounds_completed = 0

    for round_num in range(1, settings.max_rounds + 1):
        drafts.append(current_draft)
        report = critique(facts, current_draft)
        reports.append(report)
        rounds_completed = round_num

        if report.score >= settings.pass_score:
            stop_reason = "passed"
            break

        if round_num < settings.max_rounds:
            current_draft = revise(facts, current_draft, report.issues)
        else:
            stop_reason = "max_rounds"

    return PipelineState(
        source=source,
        facts=facts,
        outline=outline,
        drafts=drafts,
        reports=reports,
        round=rounds_completed,
        stop_reason=stop_reason,
        best_index=_best_draft_index(reports),
    )
