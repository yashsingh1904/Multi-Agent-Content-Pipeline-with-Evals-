from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.checks import unsupported_numbers
import app.llm as llm_module
from app.llm import set_transport
from app.orchestrator import final_draft, run_pipeline
from app.run_pipeline import main as run_pipeline_main
from app.schemas import (
    CriticReport,
    Draft,
    Entity,
    Facts,
    Issue,
    Outline,
    OutlineSection,
)
from app.stages import critic, reviser


def _chat_completion_payload(
    content: str,
    model: str = "llama-3.3-70b-versatile",
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-orch-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
        },
    }


def _write_env(tmp_path: Path, **overrides: str) -> None:
    config = {
        "GROQ_API_KEY": "gsk_test_key",
        "PIPELINE_MODEL": "llama-3.3-70b-versatile",
        "JUDGE_MODEL": "llama-3.1-8b-instant",
        "CRITIC_MODEL": "critic-model-test",
        "CACHE_ENABLED": "false",
        "PASS_SCORE": "8",
        "MAX_ROUNDS": "3",
    }
    config.update(overrides)
    (tmp_path / ".env").write_text(
        "\n".join(f"{k}={v}" for k, v in config.items()),
        encoding="utf-8",
    )


def _sample_facts() -> Facts:
    return Facts(
        summary="Acme launched Widget 2.0 in May for 1,200 early users.",
        key_points=[
            "Widget 2.0 launched in May.",
            "Battery life improved by 25% to 24 hours.",
        ],
        entities=[Entity(name="Acme", role="manufacturer")],
        tone="informative",
        notable_quotes=["Battery life improved by 25%."],
    )


def _sample_outline() -> Outline:
    return Outline(
        sections=[
            OutlineSection(
                heading="Overview",
                purpose="Summarize launch and battery gains.",
                points_used=[0, 1],
            )
        ]
    )


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.chdir(tmp_path)
    _write_env(tmp_path)
    monkeypatch.setattr(llm_module, "_bucket", None)
    monkeypatch.setattr(llm_module, "_bucket_rpm", None)
    set_transport(None)
    yield
    set_transport(None)


def test_unsupported_numbers_catches_invented_numbers_and_percentages() -> None:
    facts = _sample_facts()
    draft = Draft(
        title="Widget 2.0 for 1000 Early Users",
        body=(
            "Acme launched Widget 2.0 in May for 1200 users with 25% better battery "
            "lasting 24 hours, reaching 99.5% satisfaction and 50000 signups."
        ),
    )

    missing = unsupported_numbers(facts, draft)

    assert "1000" in missing
    assert "99.5%" in missing
    assert "50000" in missing
    # Present in facts (1,200 matches 1200; 2.0, 25%, 24 all appear in facts)
    assert "2.0" not in missing
    assert "1200" not in missing
    assert "25%" not in missing
    assert "24" not in missing


def test_critic_merges_unsupported_numbers_and_lowers_score() -> None:
    assert critic.PROMPT_VERSION == "v1"
    assert isinstance(critic.CRITIC_PROMPT, str)

    facts = _sample_facts()
    draft = Draft(
        title="Widget 2.0",
        body="Battery improved by 25% and revenue grew 40%.",
    )
    llm_report = CriticReport(score=9, issues=[])
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_chat_completion_payload(llm_report.model_dump_json()),
        )

    set_transport(httpx.MockTransport(handler))
    report = critic.critique(facts, draft)

    assert len(captured) == 1
    assert captured[0]["model"] == "critic-model-test"
    assert captured[0]["temperature"] == 0.0
    assert report.score < 8
    assert len(report.issues) == 1
    assert report.issues[0].type == "faithfulness"
    assert report.issues[0].quote == "40%"


def test_reviser_calls_pipeline_model_with_issues() -> None:
    assert reviser.PROMPT_VERSION == "v1"
    assert isinstance(reviser.REVISE_PROMPT, str)

    facts = _sample_facts()
    draft = Draft(title="Widget 2.0", body="Revenue grew 40%.")
    issues = [
        Issue(
            type="faithfulness",
            description="Unsupported percentage.",
            quote="40%",
        )
    ]
    revised = Draft(title="Widget 2.0", body="Battery life improved by 25%.")
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_chat_completion_payload(revised.model_dump_json()),
        )

    set_transport(httpx.MockTransport(handler))
    result = reviser.revise(facts, draft, issues)

    assert result == revised
    assert captured[0]["model"] == "llama-3.3-70b-versatile"
    assert "40%" in captured[0]["messages"][0]["content"]


def test_orchestrator_stops_when_score_passes() -> None:
    facts = _sample_facts()
    outline = _sample_outline()
    draft1 = Draft(title="Initial Draft", body="Widget 2.0 launched in May.")
    report1 = CriticReport(
        score=6,
        issues=[Issue(type="coverage", description="Add battery detail", quote="May.")],
    )
    draft2 = Draft(
        title="Revised Draft",
        body="Widget 2.0 launched in May with 25% better battery for 24 hours.",
    )
    report2 = CriticReport(score=9, issues=[])

    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        draft1.model_dump_json(),
        report1.model_dump_json(),
        draft2.model_dump_json(),
        report2.model_dump_json(),
    ]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    state = run_pipeline("Acme launched Widget 2.0 in May.")

    assert state.stop_reason == "passed"
    assert state.round == 2
    assert state.drafts == [draft1, draft2]
    assert state.reports == [report1, report2]
    assert state.best_index == 1
    assert final_draft(state) == draft2


def test_orchestrator_stops_at_max_rounds_and_records_every_round() -> None:
    facts = _sample_facts()
    outline = _sample_outline()
    draft1 = Draft(title="D1", body="Widget 2.0 launched in May.")
    draft2 = Draft(title="D2", body="Widget 2.0 launched in May for 1,200 users.")
    draft3 = Draft(
        title="D3",
        body="Widget 2.0 launched in May for 1,200 users with 24 hours battery.",
    )
    report1 = CriticReport(
        score=5,
        issues=[Issue(type="coverage", description="Missing users", quote="May.")],
    )
    report2 = CriticReport(
        score=6,
        issues=[Issue(type="coverage", description="Missing battery", quote="users.")],
    )
    report3 = CriticReport(
        score=7,
        issues=[Issue(type="clarity", description="Polish phrasing", quote="battery.")],
    )

    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        draft1.model_dump_json(),
        report1.model_dump_json(),
        draft2.model_dump_json(),
        report2.model_dump_json(),
        draft3.model_dump_json(),
        report3.model_dump_json(),
    ]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    state = run_pipeline("Source text")

    assert state.stop_reason == "max_rounds"
    assert state.round == 3
    assert len(state.drafts) == 3
    assert len(state.reports) == 3
    assert state.best_index == 2
    assert final_draft(state) == draft3


def test_orchestrator_keeps_best_draft_when_revision_scores_lower() -> None:
    facts = _sample_facts()
    outline = _sample_outline()
    draft1 = Draft(title="D1", body="Widget 2.0 launched in May.")
    draft2 = Draft(title="D2", body="Widget 2.0 launched.")
    draft3 = Draft(title="D3", body="Widget 2.0.")
    report1 = CriticReport(
        score=7,
        issues=[Issue(type="tone", description="Slightly terse", quote="May.")],
    )
    report2 = CriticReport(
        score=4,
        issues=[Issue(type="coverage", description="Too short", quote="launched.")],
    )
    report3 = CriticReport(
        score=7,  # tie with round 1 -> earliest (index 0) must win
        issues=[Issue(type="coverage", description="Still terse", quote="2.0.")],
    )

    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        draft1.model_dump_json(),
        report1.model_dump_json(),
        draft2.model_dump_json(),
        report2.model_dump_json(),
        draft3.model_dump_json(),
        report3.model_dump_json(),
    ]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    state = run_pipeline("Source text")

    assert state.stop_reason == "max_rounds"
    assert state.best_index == 0
    assert final_draft(state) == draft1


def test_run_pipeline_cli_prints_best_draft_and_round_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source_file = tmp_path / "input.txt"
    source_file.write_text("Acme launched Widget 2.0 in May.", encoding="utf-8")

    facts = _sample_facts()
    outline = _sample_outline()
    draft1 = Draft(title="Initial Draft", body="Widget 2.0 launched in May.")
    report1 = CriticReport(
        score=6,
        issues=[Issue(type="coverage", description="Add details", quote="May.")],
    )
    draft2 = Draft(
        title="Best Final Title",
        body="Widget 2.0 launched in May with 25% better battery.",
    )
    report2 = CriticReport(score=9, issues=[])

    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        draft1.model_dump_json(),
        report1.model_dump_json(),
        draft2.model_dump_json(),
        report2.model_dump_json(),
    ]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    run_pipeline_main([str(source_file)])

    output = capsys.readouterr().out
    assert "Best Final Title" in output
    assert "Round 1: score=6, issues=1, latency_ms=" in output
    assert "Round 2: score=9, issues=0, latency_ms=" in output


def test_orchestrator_records_stage_logs_and_respects_log_content(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    facts = _sample_facts()
    outline = _sample_outline()
    draft = Draft(
        title="Secret Draft Title",
        body="Widget 2.0 launched in May for 1,200 users with 25% better battery and 24 hours.",
    )
    report = CriticReport(score=9, issues=[])

    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        draft.model_dump_json(),
        report.model_dump_json(),
    ]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    with caplog.at_level(logging.INFO, logger="app.orchestrator"):
        state = run_pipeline("CONFIDENTIAL_SOURCE_TEXT", run_id="run-log-test")

    assert [s.name for s in state.stage_logs] == [
        "extract",
        "outline",
        "draft",
        "critique",
    ]
    assert all(s.tokens == 30 for s in state.stage_logs)
    assert all(s.retries_used == 0 for s in state.stage_logs)
    assert state.stage_logs[-1].score == 9
    assert state.stage_logs[-1].round == 1

    orch_logs = [
        json.loads(r.message)
        for r in caplog.records
        if r.name == "app.orchestrator"
    ]
    assert len(orch_logs) == 5  # 4 stages + 1 summary
    assert all(entry["run_id"] == "run-log-test" for entry in orch_logs)
    assert orch_logs[-1]["stage"] == "summary"
    assert orch_logs[-1]["tokens"] == 120
    assert orch_logs[-1]["score"] == 9
    assert orch_logs[-1]["round"] == 1
    raw_logs = "\n".join(r.message for r in caplog.records)
    assert "CONFIDENTIAL_SOURCE_TEXT" not in raw_logs
    assert "Secret Draft Title" not in raw_logs

    # Now enable LOG_CONTENT=true
    _write_env(tmp_path, LOG_CONTENT="true")
    caplog.clear()
    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        draft.model_dump_json(),
        report.model_dump_json(),
    ]
    with caplog.at_level(logging.INFO, logger="app.orchestrator"):
        run_pipeline("CONFIDENTIAL_SOURCE_TEXT", run_id="run-log-content")

    raw_logs_with_content = "\n".join(r.message for r in caplog.records)
    assert "CONFIDENTIAL_SOURCE_TEXT" in raw_logs_with_content
    assert "Secret Draft Title" in raw_logs_with_content
