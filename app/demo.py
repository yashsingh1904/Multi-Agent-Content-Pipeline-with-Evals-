import argparse
from pathlib import Path

from app.stages.drafter import write_draft
from app.stages.extractor import extract
from app.stages.outliner import make_outline


def main(argv: list[str] | None = None) -> None:
    """Run extract, make_outline, and write_draft on an input text file."""
    parser = argparse.ArgumentParser(
        description="Run the 3-stage content pipeline on a text file."
    )
    parser.add_argument("file", help="Path to the input text file.")
    args = parser.parse_args(argv)

    source = Path(args.file).read_text(encoding="utf-8")

    facts = extract(source)
    print(facts.model_dump_json(indent=2))

    outline = make_outline(facts)
    print(outline.model_dump_json(indent=2))

    draft = write_draft(facts, outline)
    print(draft.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
