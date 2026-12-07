import re

from app.schemas import Draft, Facts

_NUMBER_PATTERN = re.compile(r"(?<![\d.])\d+(?:,\d{3})*(?:\.\d+)?%?")


def _normalize_token(token: str) -> str:
    return token.replace(",", "")


def _extract_tokens(text: str) -> list[str]:
    return _NUMBER_PATTERN.findall(text)


def _facts_text(facts: Facts) -> str:
    parts: list[str] = [
        facts.summary,
        facts.tone,
        *facts.key_points,
        *facts.notable_quotes,
    ]
    for entity in facts.entities:
        parts.append(entity.name)
        parts.append(entity.role)
    return "\n".join(parts)


def validate_source_length(source: str, max_source_chars: int) -> None:
    """Raise ValueError if source exceeds max_source_chars."""
    if len(source) > max_source_chars:
        raise ValueError(
            f"Source length ({len(source)} chars) exceeds "
            f"MAX_SOURCE_CHARS ({max_source_chars})."
        )


def _find_unsupported_tokens(reference_text: str, draft: Draft) -> list[str]:
    reference_tokens = {
        _normalize_token(tok) for tok in _extract_tokens(reference_text)
    }
    draft_tokens = _extract_tokens(f"{draft.title}\n{draft.body}")

    seen: set[str] = set()
    missing: list[str] = []
    for token in draft_tokens:
        normalized = _normalize_token(token)
        if normalized not in reference_tokens and token not in seen:
            seen.add(token)
            missing.append(token)
    return missing


def unsupported_numbers(facts: Facts, draft: Draft) -> list[str]:
    """Return numbers or percentages in the draft absent from the facts."""
    return _find_unsupported_tokens(_facts_text(facts), draft)


def unsupported_numbers_vs_source(source: str, draft: Draft) -> list[str]:
    """Return numbers or percentages in the draft absent from the source."""
    return _find_unsupported_tokens(source, draft)
