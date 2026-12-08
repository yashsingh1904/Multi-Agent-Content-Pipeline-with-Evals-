# Content Pipeline

Multi-agent content generation pipeline with structured extraction, outlining, drafting, critique/revision loops, evaluation harness, and FastAPI service.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- A Groq API key

## Setup

1. Install dependencies:
   ```bash
   uv sync
   ```
2. Copy `.env.example` to `.env` and fill in your configuration values (`GROQ_API_KEY`, `PIPELINE_MODEL`, `JUDGE_MODEL`, and any optional overrides):
   ```bash
   cp .env.example .env
   ```

## How to run

- **Demo (3-stage extract -> outline -> draft):**
  ```bash
  uv run python -m app.demo path/to/file.txt
  ```
- **Pipeline (with critique and revision loop):**
  ```bash
  uv run python -m app.run_pipeline path/to/file.txt
  ```
- **API (FastAPI server with `/health` and `/generate`):**
  ```bash
  uv run uvicorn app.api:app --reload
  ```
- **Evals (baseline vs pipeline on `evals/data/*.txt`):**
  ```bash
  uv run python -m evals.run_eval
  uv run python -m evals.run_eval --limit 2 --judge2
  ```
- **Tests:**
  ```bash
  uv run pytest
  ```
  To include the optional live smoke test:
  ```bash
  RUN_LIVE_TESTS=1 uv run pytest -m live
  ```

## Project structure

```text
app/
  __init__.py
  api.py             # FastAPI service (/health, /generate)
  baseline.py        # Single-call baseline generator and CLI
  checks.py          # Source length and deterministic number checks
  config.py          # Pydantic v2 settings loaded from .env
  demo.py            # 3-stage pipeline CLI
  llm.py             # Groq client, validation/backoff retries, rate limit, cache, logging
  orchestrator.py    # Multi-round pipeline loop and stage logging
  run_pipeline.py    # Full pipeline CLI
  schemas.py         # Pydantic v2 data schemas
  smoke.py           # Minimal live smoke check CLI
  stages/
    __init__.py
    extractor.py     # Source -> Facts
    outliner.py      # Facts -> Outline
    drafter.py       # Facts + Outline -> Draft
    critic.py        # Facts + Draft -> CriticReport
    reviser.py       # Facts + Draft + Issues -> Draft
evals/
  data/              # Input .txt evaluation sources
  human.py           # Blind CSV export and human-judge agreement metrics
  judge.py           # Pointwise scoring and pairwise comparison
  rubric.md          # Evaluation rubric
  run_eval.py        # Evaluation runner CLI
tests/
  test_api.py
  test_baseline.py
  test_config.py
  test_edge_cases.py
  test_evals.py
  test_llm.py
  test_orchestrator.py
  test_stages.py
```

## Architecture

TODO (author will write)

## Results

TODO (author will write)

## What failed and how I fixed it

TODO (author will write)

## Limitations

TODO (author will write)

## Next steps

TODO (author will write)
 