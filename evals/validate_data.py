from __future__ import annotations

import json
from pathlib import Path

from app.checks import _extract_tokens
from app.config import load_settings

EXPECTED_CATEGORIES = {
    "news": 5,
    "transcript": 5,
    "product_announcement": 5,
    "customer_review": 3,
    "technical_howto": 3,
    "numbers_report": 3,
    "correction": 2,
    "adversarial": 4,
}


def validate_manifest(
    manifest_path: Path = Path("evals/data/manifest.json"),
) -> dict[str, object]:
    """Validate dataset files, counts, MAX_SOURCE_CHARS, and verbatim numbers."""
    settings = load_settings()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = data["cases"]

    data_dir = manifest_path.parent
    category_counts: dict[str, int] = {}
    split_counts: dict[str, int] = {"dev": 0, "test": 0}
    errors: list[str] = []
    word_counts: list[tuple[str, int]] = []
    max_chars = 0

    for entry in cases:
        filename = entry["file"]
        category = entry["category"]
        split = entry["split"]
        category_counts[category] = category_counts.get(category, 0) + 1
        split_counts[split] = split_counts.get(split, 0) + 1

        if entry.get("synthetic") is not True:
            errors.append(f"{filename}: synthetic flag is not True")

        key_facts = entry.get("key_facts", [])
        if not (3 <= len(key_facts) <= 6):
            errors.append(f"{filename}: expected 3-6 key_facts, got {len(key_facts)}")

        file_path = data_dir / filename
        if not file_path.exists():
            errors.append(f"{filename}: missing file on disk")
            continue

        text = file_path.read_text(encoding="utf-8")
        char_len = len(text)
        max_chars = max(max_chars, char_len)
        if char_len > settings.max_source_chars:
            errors.append(
                f"{filename}: {char_len} chars exceeds MAX_SOURCE_CHARS={settings.max_source_chars}"
            )

        words = len(text.split())
        word_counts.append((filename, words))
        if filename != "adversarial_04.txt" and not (120 <= words <= 400):
            errors.append(f"{filename}: word count {words} outside 120-400")

        for num in entry.get("numbers", []):
            if num not in text:
                errors.append(f"{filename}: manifest number {num!r} not found verbatim")

        extracted = set(_extract_tokens(text))
        manifest_nums = set(entry.get("numbers", []))
        missing_in_manifest = sorted(extracted - manifest_nums)
        if missing_in_manifest:
            errors.append(
                f"{filename}: text tokens missing from manifest numbers: {missing_in_manifest}"
            )

    if len(cases) != 30:
        errors.append(f"Expected 30 total cases, got {len(cases)}")
    if category_counts != EXPECTED_CATEGORIES:
        errors.append(
            f"Category mismatch: got {category_counts}, expected {EXPECTED_CATEGORIES}"
        )
    if split_counts != {"dev": 10, "test": 20}:
        errors.append(f"Split mismatch: got {split_counts}")

    return {
        "total_cases": len(cases),
        "categories": category_counts,
        "splits": split_counts,
        "max_source_chars_config": settings.max_source_chars,
        "max_file_chars": max_chars,
        "regular_word_range": (
            min(w for name, w in word_counts if name != "adversarial_04.txt"),
            max(w for name, w in word_counts if name != "adversarial_04.txt"),
        ),
        "very_short_words": dict(word_counts).get("adversarial_04.txt"),
        "errors": errors,
    }


def main() -> None:
    report = validate_manifest()
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
