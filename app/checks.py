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


def unsupported_numbers(facts: Facts, draft: Draft) -> list[str]:
    """Return numbers or percentages in the draft absent from the facts."""
    fact_tokens = {_normalize_token(tok) for tok in _extract_tokens(_facts_text(facts))}
    draft_tokens = _extract_tokens(f"{draft.title}\n{draft.body}")

    seen: set[str] = set()
    missing: list[str] = []
    for token in draft_tokens:
        normalized = _normalize_token(token)
        if normalized not in fact_tokens and token not in seen:
            seen.add(token)
            missing.append(token)
    return missing
