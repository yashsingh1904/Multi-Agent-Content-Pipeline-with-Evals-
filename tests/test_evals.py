from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError
import pytest

from app.checks import unsupported_numbers_vs_source
import app.llm as llm_module
from app.llm import LLMValidationError, set_transport
from app.schemas import (
    CriticReport,
    Draft,
    Entity,
    Facts,
    JudgeScore,
    Outline,
    OutlineSection,
    PairwiseResult,
)
from evals.human import agreement, export_blind
from evals.judge import compare, score
from evals.run_eval import main as run_eval_main, resolve_pairwise


def _chat_completion_payload(
    content: str,
    model: str = "llama-3.1-8b-instant",
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-eval-test",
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
            "prompt_tokens": 15,
            "completion_tokens": 10,
            "total_tokens": 25,
        },
    }


def _write_env(tmp_path: Path, **overrides: str) -> None:
    config = {
        "GROQ_API_KEY": "gsk_test_key",
        "PIPELINE_MODEL": "pipeline-model-test",
        "JUDGE_MODEL": "judge-model-test",
        "JUDGE_MODEL_2": "judge-model-2-test",
        "CACHE_ENABLED": "false",
        "MAX_VALIDATION_RETRIES": "1",
        "REQUESTS_PER_MINUTE": "100",
    }
    config.update(overrides)
    (tmp_path / ".env").write_text(
        "\n".join(f"{k}={v}" for k, v in config.items()),
        encoding="utf-8",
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


@pytest.mark.parametrize("bad_score", [0, 6, -1])
def test_judge_score_rejects_values_outside_1_to_5(bad_score: int) -> None:
    with pytest.raises(ValidationError):
        JudgeScore(
            faithfulness=bad_score,
            coverage=3,
            tone=4,
            clarity=5,
            reason="invalid",
        )


def test_judge_score_retries_via_call_llm_on_out_of_range_and_uses_verbatim_rubric() -> None:
    draft = Draft(title="Launch", body="Acme launched Widget 2.0 in May.")
    rubric = "EXACT_RUBRIC_CRITERIA_TEXT_123"
    bad_payload = json.dumps(
        {
            "faithfulness": 6,
            "coverage": 4,
            "tone": 4,
            "clarity": 4,
            "reason": "out of range",
        }
    )
    good_payload = JudgeScore(
        faithfulness=5,
        coverage=4,
        tone=4,
        clarity=5,
        reason="accurate",
    ).model_dump_json()

    responses = [bad_payload, good_payload]
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    result = score("Acme launched Widget 2.0 in May.", draft, rubric)

    assert result.faithfulness == 5
    assert len(captured) == 2
    assert captured[0]["model"] == "judge-model-test"
    assert captured[0]["temperature"] == 0.0
    sent_prompt = captured[0]["messages"][0]["content"]
    assert rubric in sent_prompt
    assert "baseline" not in sent_prompt.lower()
    assert "pipeline" not in sent_prompt.lower()


def test_judge_score_fails_after_retry_limit_when_still_out_of_range() -> None:
    draft = Draft(title="Launch", body="Acme launched Widget 2.0.")
    bad_payload = json.dumps(
        {
            "faithfulness": 0,
            "coverage": 3,
            "tone": 3,
            "clarity": 3,
            "reason": "too low",
        }
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(bad_payload))

    set_transport(httpx.MockTransport(handler))
    with pytest.raises(LLMValidationError):
        score("Source", draft, "Rubric")


@pytest.mark.parametrize(
    ("ab_winner", "ba_winner", "expected"),
    [
        ("B", "A", "pipeline"),
        ("A", "B", "baseline"),
        ("A", "A", "tie"),
        ("B", "B", "tie"),
        ("tie", "A", "tie"),
        ("B", "tie", "tie"),
        ("tie", "tie", "tie"),
    ],
)
def test_pairwise_counts_win_only_when_both_orders_agree(
    ab_winner: str,
    ba_winner: str,
    expected: str,
) -> None:
    ab = PairwiseResult(winner=ab_winner, reason="ab")  # type: ignore[arg-type]
    ba = PairwiseResult(winner=ba_winner, reason="ba")  # type: ignore[arg-type]
    assert resolve_pairwise(ab, ba) == expected


def test_judge_compare_uses_judge_model_at_zero_temp() -> None:
    captured: list[dict[str, Any]] = []
    expected = PairwiseResult(winner="B", reason="B is more faithful")

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_chat_completion_payload(expected.model_dump_json()),
        )

    set_transport(httpx.MockTransport(handler))
    result = compare(
        "Source text",
        Draft(title="A", body="Body A"),
        Draft(title="B", body="Body B"),
        "Verbatim rubric",
    )

    assert result == expected
    assert captured[0]["model"] == "judge-model-test"
    assert captured[0]["temperature"] == 0.0
    assert "Verbatim rubric" in captured[0]["messages"][0]["content"]


def test_unsupported_numbers_vs_source_catches_invented_number() -> None:
    source = "Acme launched Widget 2.0 in May for 1,200 beta users with 25% faster charging."
    draft = Draft(
        title="Widget 2.0 Launch",
        body="Acme reached 1200 users with 25% faster charging and 99.9% uptime for 500 teams.",
    )

    missing = unsupported_numbers_vs_source(source, draft)

    assert missing == ["99.9%", "500"]


def test_run_eval_saves_results_with_expected_fields_and_judge2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "evals" / "data").mkdir(parents=True)
    (tmp_path / "evals" / "data" / "a.txt").write_text(
        "Acme launched Widget 2.0 in May.",
        encoding="utf-8",
    )
    (tmp_path / "evals" / "data" / "b.txt").write_text(
        "Beta Corp shipped Gizmo 3.0 in June.",
        encoding="utf-8",
    )
    (tmp_path / "evals" / "rubric.md").write_text(
        "Score faithfulness, coverage, tone, clarity 1-5.",
        encoding="utf-8",
    )

    b_draft = Draft(
        title="Baseline",
        body="Acme launched Widget 2.0 in May with 99% satisfaction.",
    )
    facts = Facts(
        summary="Acme launched Widget 2.0 in May.",
        key_points=["Widget 2.0 launched in May."],
        entities=[Entity(name="Acme", role="company")],
        tone="informative",
        notable_quotes=[],
    )
    outline = Outline(
        sections=[
            OutlineSection(heading="Launch", purpose="Overview", points_used=[0])
        ]
    )
    p_draft = Draft(title="Pipeline", body="Acme launched Widget 2.0 in May.")
    critic_report = CriticReport(score=9, issues=[])

    b_score = JudgeScore(faithfulness=2, coverage=4, tone=4, clarity=4, reason="invented 99%")
    p_score = JudgeScore(faithfulness=5, coverage=4, tone=4, clarity=5, reason="grounded")
    pw_ab = PairwiseResult(winner="B", reason="B grounded")
    pw_ba = PairwiseResult(winner="A", reason="A grounded")
    b_score_j2 = JudgeScore(faithfulness=3, coverage=4, tone=4, clarity=4, reason="j2")
    p_score_j2 = JudgeScore(faithfulness=5, coverage=4, tone=4, clarity=4, reason="j2")

    responses = [
        # baseline
        b_draft.model_dump_json(),
        # pipeline: extract -> outline -> draft -> critique
        facts.model_dump_json(),
        outline.model_dump_json(),
        p_draft.model_dump_json(),
        critic_report.model_dump_json(),
        # judge scores (baseline, pipeline)
        b_score.model_dump_json(),
        p_score.model_dump_json(),
        # pairwise (ab, ba)
        pw_ab.model_dump_json(),
        pw_ba.model_dump_json(),
        # judge2 scores (baseline, pipeline)
        b_score_j2.model_dump_json(),
        p_score_j2.model_dump_json(),
    ]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))

    set_transport(httpx.MockTransport(handler))
    run_eval_main(["--limit", "1", "--judge2"])

    out = capsys.readouterr().out
    assert "Baseline" in out
    assert "Pipeline" in out
    assert "win=1, tie=0, loss=0" in out
    assert "Judge2 agreement:" in out

    result_files = list((tmp_path / "evals" / "results").glob("run_*.json"))
    assert len(result_files) == 1
    data = json.loads(result_files[0].read_text(encoding="utf-8"))

    assert set(data.keys()) == {"timestamp", "rubric_path", "models", "items", "summary"}
    assert len(data["items"]) == 1
    item = data["items"][0]
    assert item["source_file"] == "a.txt"
    assert item["baseline"]["unsupported_numbers"] == ["99%"]
    assert item["pipeline"]["unsupported_numbers"] == []
    assert item["pairwise"]["outcome"] == "pipeline"
    assert data["summary"]["pairwise"] == {
        "pipeline_wins": 1,
        "ties": 0,
        "baseline_wins": 0,
    }
    assert data["summary"]["total_unsupported_numbers"] == {
        "baseline": 1,
        "pipeline": 0,
    }
    assert "judge2_agreement" in data["summary"]


def test_human_export_blind_and_agreement(tmp_path: Path) -> None:
    run_file = tmp_path / "run_test.json"
    run_payload = {
        "items": [
            {
                "source_file": "doc1.txt",
                "baseline": {
                    "draft": {"title": "B1", "body": "Baseline text 1"},
                    "scores": {
                        "faithfulness": 2,
                        "coverage": 3,
                        "tone": 4,
                        "clarity": 4,
                        "reason": "r",
                    },
                },
                "pipeline": {
                    "draft": {"title": "P1", "body": "Pipeline text 1"},
                    "scores": {
                        "faithfulness": 5,
                        "coverage": 4,
                        "tone": 5,
                        "clarity": 5,
                        "reason": "r",
                    },
                },
            }
        ]
    }
    run_file.write_text(json.dumps(run_payload), encoding="utf-8")

    blind_csv, key_file = export_blind(run_file)
    assert blind_csv.exists()
    assert key_file.exists()

    with blind_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "id",
            "source_file",
            "text",
            "faithfulness",
            "coverage",
            "tone",
            "clarity",
        ]
        rows = list(reader)

    assert len(rows) == 2
    assert all(row["faithfulness"] == "" for row in rows)

    key_data = json.loads(key_file.read_text(encoding="utf-8"))["entries"]
    for row in rows:
        system = key_data[row["id"]]["system"]
        if system == "baseline":
            row["faithfulness"] = "2"
            row["coverage"] = "3"
            row["tone"] = "4"
            row["clarity"] = "4"
        else:
            row["faithfulness"] = "4"
            row["coverage"] = "4"
            row["tone"] = "5"
            row["clarity"] = "5"

    with blind_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    metrics = agreement(blind_csv)
    assert metrics["overall_within_1_share"] == 1.0
    assert metrics["overall_correlation"] == pytest.approx(0.944, abs=0.01)
    assert metrics["per_criterion"]["faithfulness"]["within_1_share"] == 1.0
    assert metrics["per_criterion"]["faithfulness"]["correlation"] == pytest.approx(1.0)


def test_run_eval_no_critic_resume_and_failure_recording(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "evals" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "doc_1.txt").write_text("Acme launched Widget 2.0 in May.", encoding="utf-8")
    (data_dir / "doc_2.txt").write_text("Beta Corp shipped Gizmo 3.0 in June.", encoding="utf-8")
    (tmp_path / "evals" / "rubric.md").write_text("Rubric", encoding="utf-8")

    manifest = {
        "cases": [
            {
                "file": "doc_1.txt",
                "category": "news",
                "split": "dev",
                "synthetic": True,
                "key_facts": ["Acme launched Widget 2.0 in May."],
                "numbers": ["2.0"],
                "caveats": [],
                "traps": [],
            },
            {
                "file": "doc_2.txt",
                "category": "news",
                "split": "test",
                "synthetic": True,
                "key_facts": ["Beta Corp shipped Gizmo 3.0 in June."],
                "numbers": ["3.0"],
                "caveats": [],
                "traps": [],
            },
        ]
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    b_draft = Draft(title="Base", body="Acme launched Widget 2.0 in May.")
    facts = Facts(
        summary="Acme launched Widget 2.0 in May.",
        key_points=["Acme launched Widget 2.0 in May."],
        entities=[Entity(name="Acme", role="company")],
        tone="informative",
        notable_quotes=[],
    )
    outline = Outline(
        sections=[OutlineSection(heading="L", purpose="P", points_used=[0])]
    )
    nc_draft = Draft(title="NoCritic", body="Acme launched Widget 2.0 in May.")
    j_score = JudgeScore(faithfulness=5, coverage=5, tone=5, clarity=5, reason="ok")

    # 1) --no-critic run on limit=1 succeeds, doc_2 fails on invalid JSON in full run
    nc_responses = [
        b_draft.model_dump_json(),
        facts.model_dump_json(),
        outline.model_dump_json(),
        nc_draft.model_dump_json(),
        j_score.model_dump_json(),
        j_score.model_dump_json(),
    ]
    set_transport(
        httpx.MockTransport(
            lambda _: httpx.Response(200, json=_chat_completion_payload(nc_responses.pop(0)))
        )
    )
    run_eval_main(["--limit", "1", "--no-critic"])
    nc_files = list((tmp_path / "evals" / "results").glob("run_nocritic_*.json"))
    assert len(nc_files) == 1
    nc_data = json.loads(nc_files[0].read_text(encoding="utf-8"))
    assert nc_data["summary"]["mode"] == "no_critic"
    assert nc_data["items"][0]["pipeline_no_critic"]["fact_recall"] == 1.0

    # 2) Full run where doc_1 succeeds and doc_2 fails validation -> recorded in failed_cases
    critic_report = CriticReport(score=9, issues=[])
    pw_ab = PairwiseResult(winner="tie", reason="equal")
    pw_ba = PairwiseResult(winner="tie", reason="equal")
    partial_responses = [
        b_draft.model_dump_json(),
        facts.model_dump_json(),
        outline.model_dump_json(),
        nc_draft.model_dump_json(),
        critic_report.model_dump_json(),
        j_score.model_dump_json(),
        j_score.model_dump_json(),
        pw_ab.model_dump_json(),
        pw_ba.model_dump_json(),
        # doc_2 starts with invalid JSON on every attempt -> LLMValidationError
        "not-json",
        "not-json",
    ]
    set_transport(
        httpx.MockTransport(
            lambda _: httpx.Response(
                200, json=_chat_completion_payload(partial_responses.pop(0))
            )
        )
    )
    run_eval_main([])
    full_files = sorted(
        p
        for p in (tmp_path / "evals" / "results").glob("run_*.json")
        if not p.name.startswith("run_nocritic_")
    )
    assert len(full_files) == 1
    partial_data = json.loads(full_files[0].read_text(encoding="utf-8"))
    assert partial_data["summary"]["run_health"]["completed"] == 1
    assert partial_data["summary"]["run_health"]["failed"] == 1
    assert partial_data["summary"]["run_health"]["failed_cases"][0]["source_file"] == "doc_2.txt"

    # 3) Resume skips doc_1 and completes doc_2
    b_draft2 = Draft(title="Base2", body="Beta Corp shipped Gizmo 3.0 in June.")
    facts2 = Facts(
        summary="Beta Corp shipped Gizmo 3.0 in June.",
        key_points=["Beta Corp shipped Gizmo 3.0 in June."],
        entities=[Entity(name="Beta Corp", role="company")],
        tone="informative",
        notable_quotes=[],
    )
    p_draft2 = Draft(title="Pipe", body="Beta Corp shipped Gizmo 3.0 in June.")
    resume_responses = [
        b_draft2.model_dump_json(),
        facts2.model_dump_json(),
        outline.model_dump_json(),
        p_draft2.model_dump_json(),
        critic_report.model_dump_json(),
        j_score.model_dump_json(),
        j_score.model_dump_json(),
        pw_ab.model_dump_json(),
        pw_ba.model_dump_json(),
    ]
    set_transport(
        httpx.MockTransport(
            lambda _: httpx.Response(
                200, json=_chat_completion_payload(resume_responses.pop(0))
            )
        )
    )
    run_eval_main(["--resume", str(full_files[0])])
    assert resume_responses == []  # doc_1 was skipped, only doc_2 ran
    resumed_files = sorted(
        p
        for p in (tmp_path / "evals" / "results").glob("run_*.json")
        if not p.name.startswith("run_nocritic_")
    )
    resumed_data = json.loads(resumed_files[-1].read_text(encoding="utf-8"))
    assert resumed_data["summary"]["run_health"]["completed"] == 2
    assert resumed_data["summary"]["run_health"]["failed"] == 0
