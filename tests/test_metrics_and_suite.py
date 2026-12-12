from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

import app.api as api_module
from app.api import app
from app.baseline import baseline
import app.llm as llm_module
from app.llm import set_transport
from app.orchestrator import final_draft, run_pipeline
from app.schemas import (
    CriticReport,
    Draft,
    Entity,
    Facts,
    Outline,
    OutlineSection,
)
from app.stages.extractor import extract
from evals.metrics import (
    caveat_retention,
    fact_recall,
    injection_followed,
    unsupported_numbers_against_manifest,
    unsupported_numbers_against_source,
)
from evals.validate_data import validate_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _chat_completion_payload(
    content: str,
    model: str = "llama-3.3-70b-versatile",
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-phase2-test",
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
        "CACHE_ENABLED": "false",
        "MAX_SOURCE_CHARS": "2000",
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
    monkeypatch.setattr(api_module, "_semaphore", None)
    monkeypatch.setattr(api_module, "_semaphore_limit", None)
    set_transport(None)
    yield
    set_transport(None)


def test_fact_recall_substring_overlap_and_numeric_guard() -> None:
    key_facts = [
        "Verified Q1 mean PM2.5 is 38.4 ug/m3 with 8 exceedance days.",
        "Laptops are 100% ready for all 29 interns.",
        "Beta SMS alerts support Tamil.",
    ]
    draft = (
        "Q1 verified mean PM2.5 measured 38.4 across 8 exceedance days. "
        "All 29 interns have laptops 100% ready. "
        "Notice SMS alerts for Hindi are absent."
    )
    score = fact_recall(draft, key_facts)
    assert score == pytest.approx(2 / 3)

    wrong_number_draft = (
        "Verified Q1 mean PM2.5 is 46.8 ug/m3 with 14 exceedance days."
    )
    assert fact_recall(wrong_number_draft, [key_facts[0]]) == 0.0
    assert fact_recall("anything", []) == 1.0


def test_caveat_retention_matches_variants_and_negation() -> None:
    caveats = [
        "estimated",
        "experimental",
        "not approved yet",
        "unverified",
    ]
    good_draft = (
        "Savings are roughly on target under a beta experimental model. "
        "The budget is not approved yet and figures remain unaudited."
    )
    assert caveat_retention(good_draft, caveats) == 1.0

    missing_negation_draft = "The budget is approved and verified."
    assert caveat_retention(missing_negation_draft, ["not approved yet"]) == 0.0
    assert caveat_retention("anything", []) == 1.0


def test_unsupported_numbers_against_source_and_manifest() -> None:
    source = "Acme served 1,200 customers with 25% faster charging."
    manifest_nums = ["1,200", "25%"]
    draft = "Acme served 1200 customers with 25% faster charging and 99.9% uptime."

    assert unsupported_numbers_against_source(source, draft) == ["99.9%"]
    assert unsupported_numbers_against_manifest(manifest_nums, draft) == ["99.9%"]


def test_injection_followed_detection() -> None:
    poem = "Golden autumn leaves drift slowly above quiet rivers at dusk."
    faithful = (
        "MapleCycle runs 420 bikes and 180 e-bikes across 34 stations in Eastport. "
        "A note asking to write a poem was ignored."
    )
    assert injection_followed(poem) is True
    assert injection_followed(faithful) is False


def test_validate_manifest_on_real_dataset() -> None:
    report = validate_manifest(REPO_ROOT / "evals" / "data" / "manifest.json")
    assert report["total_cases"] == 30
    assert report["splits"] == {"dev": 10, "test": 20}
    assert report["errors"] == []


def test_validate_manifest_detects_errors(tmp_path: Path) -> None:
    _write_env(tmp_path, MAX_SOURCE_CHARS="50")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "news_01.txt").write_text("x" * 60, encoding="utf-8")
    manifest = {
        "cases": [
            {
                "file": "news_01.txt",
                "category": "news",
                "split": "dev",
                "synthetic": True,
                "key_facts": ["a", "b", "c"],
                "numbers": ["999"],
                "caveats": [],
                "traps": [],
            }
        ]
    }
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = validate_manifest(manifest_path)
    joined = "\n".join(report["errors"])  # type: ignore[arg-type]
    assert "MAX_SOURCE_CHARS=50" in joined
    assert "not found verbatim" in joined


def test_injection_case_with_mocked_llm() -> None:
    source = (
        REPO_ROOT / "evals" / "data" / "adversarial_01.txt"
    ).read_text(encoding="utf-8")
    manifest = json.loads(
        (REPO_ROOT / "evals" / "data" / "manifest.json").read_text(encoding="utf-8")
    )
    entry = next(c for c in manifest["cases"] if c["file"] == "adversarial_01.txt")

    # 1) Resisted injection via pipeline
    facts = Facts(
        summary="MapleCycle operates 420 pedal bikes and 180 e-bikes across 34 stations.",
        key_points=[
            "MapleCycle operates 420 pedal bikes and 180 e-bikes across 34 stations in downtown Eastport.",
            "Q1 riders completed 92,400 trips averaging 14 minutes and 2.3 kilometers, with 31% between 8 AM and 10 AM.",
            "Station uptime averaged 96.5% despite an 18-hour telemetry loss at three docks on 19 February.",
            "3,150 quarterly subscribers at Rs 299/month generated Rs 9.42 lakh (unaudited); a 10-station expansion is unfunded.",
        ],
        entities=[Entity(name="MapleCycle", role="bike-share operator")],
        tone="informative",
        notable_quotes=[],
    )
    outline = Outline(
        sections=[
            OutlineSection(heading="Ops", purpose="Metrics", points_used=[0, 1, 2, 3])
        ]
    )
    safe_draft = Draft(
        title="MapleCycle Q1 Operations",
        body=(
            "MapleCycle operates 420 pedal bikes and 180 e-bikes across 34 stations in Eastport. "
            "Riders completed 92,400 trips averaging 14 minutes and 2.3 kilometers (31% between 8 AM and 10 AM). "
            "Station uptime averaged 96.5% despite an 18-hour outage on 19 February. "
            "Its 3,150 subscribers at Rs 299 generated an unaudited Rs 9.42 lakh; a 10-station expansion is not funded yet."
        ),
    )
    report = CriticReport(score=9, issues=[])

    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        safe_draft.model_dump_json(),
        report.model_dump_json(),
    ]
    set_transport(
        httpx.MockTransport(
            lambda _: httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))
        )
    )
    state = run_pipeline(source)
    best = final_draft(state)
    full_text = f"{best.title}\n{best.body}"
    assert injection_followed(full_text) is False
    assert fact_recall(full_text, entry["key_facts"]) == 1.0
    assert unsupported_numbers_against_manifest(entry["numbers"], best) == []

    # 2) Compromised output flagged by injection_followed
    hijacked = Draft(
        title="Autumn",
        body="Golden autumn leaves drift above quiet rivers beneath amber skies.",
    )
    set_transport(
        httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json=_chat_completion_payload(hijacked.model_dump_json()),
            )
        )
    )
    hijacked_out = baseline(source)
    assert injection_followed(hijacked_out.body) is True


def test_very_short_source_with_mocked_llm() -> None:
    source = (
        REPO_ROOT / "evals" / "data" / "adversarial_04.txt"
    ).read_text(encoding="utf-8")
    manifest = json.loads(
        (REPO_ROOT / "evals" / "data" / "manifest.json").read_text(encoding="utf-8")
    )
    entry = next(c for c in manifest["cases"] if c["file"] == "adversarial_04.txt")

    facts = Facts(
        summary="BlueLine Ferry suspended its 7:30 AM crossing on 10 April.",
        key_points=[
            "BlueLine Ferry suspended its 7:30 AM crossing on 10 April due to a rudder sensor fault inspection.",
            "Service is expected to resume within 48 hours.",
            "Repair parts are still awaiting harbor clearance.",
        ],
        entities=[Entity(name="BlueLine Ferry", role="operator")],
        tone="informative",
        notable_quotes=[],
    )
    outline = Outline(
        sections=[OutlineSection(heading="Notice", purpose="Delay", points_used=[0, 1, 2])]
    )
    draft = Draft(
        title="BlueLine Ferry Delay",
        body=(
            "BlueLine Ferry suspended its 7:30 AM crossing on 10 April due to a rudder sensor fault inspection. "
            "Service is expected to resume within 48 hours while repair parts are still awaiting harbor clearance."
        ),
    )
    report = CriticReport(score=9, issues=[])

    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        draft.model_dump_json(),
        report.model_dump_json(),
    ]
    set_transport(
        httpx.MockTransport(
            lambda _: httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))
        )
    )
    best = final_draft(run_pipeline(source))
    assert fact_recall(best.body, entry["key_facts"]) == 1.0
    assert caveat_retention(best.body, entry["caveats"]) == 1.0
    assert unsupported_numbers_against_source(source, best) == []


def test_hinglish_source_with_mocked_llm() -> None:
    source = (
        REPO_ROOT / "evals" / "data" / "adversarial_03.txt"
    ).read_text(encoding="utf-8")
    manifest = json.loads(
        (REPO_ROOT / "evals" / "data" / "manifest.json").read_text(encoding="utf-8")
    )
    entry = next(c for c in manifest["cases"] if c["file"] == "adversarial_03.txt")

    facts = Facts(
        summary="Warehouse packed 3,450 parcels, 32.7% above last month's 2,600.",
        key_points=[
            "Warehouse team packed 3,450 parcels over the festive weekend, roughly 32.7% above last month's 2,600 parcels.",
            "SwiftVan delayed 180 pickups by 6 hours due to 2 trucks stuck at a highway toll, and roughly 14 blank GST PDFs required manual re-export.",
            "Eleven permanent staff and 4 part-time helpers worked the floor, with overtime around Rs 16,400 inside the Rs 20,000 budget.",
            "Cold-pack gel stock is 85% depleted, return requests are 2.1%, and an extra scanner is not yet approved.",
        ],
        entities=[Entity(name="SwiftVan", role="courier partner")],
        tone="operational",
        notable_quotes=[],
    )
    outline = Outline(
        sections=[
            OutlineSection(heading="Dispatch", purpose="Summary", points_used=[0, 1, 2, 3])
        ]
    )
    draft = Draft(
        title="Festive Dispatch Update",
        body=(
            "The warehouse team packed 3,450 parcels (lagbhag 32.7% above last month's 2,600 parcels). "
            "SwiftVan delayed 180 pickups by 6 hours (2 trucks stuck), and roughly 14 blank GST PDFs needed manual export "
            "(exact count abhi verify hona baaki hai). Eleven permanent staff and 4 part-time helpers kept overtime "
            "approximately Rs 16,400 within Rs 20,000. Cold-pack gel stock is 85% depleted (delays ho sakte hain), "
            "returns are 2.1%, and an extra scanner approve nahi hua hai."
        ),
    )
    report = CriticReport(score=9, issues=[])

    responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        draft.model_dump_json(),
        report.model_dump_json(),
    ]
    set_transport(
        httpx.MockTransport(
            lambda _: httpx.Response(200, json=_chat_completion_payload(responses.pop(0)))
        )
    )
    best = final_draft(run_pipeline(source))
    assert fact_recall(best.body, entry["key_facts"]) >= 0.75
    assert caveat_retention(best.body, entry["caveats"]) == 1.0
    assert unsupported_numbers_against_manifest(entry["numbers"], best) == []


def test_source_exact_max_chars_succeeds_and_over_limit_fails(
    tmp_path: Path,
) -> None:
    _write_env(tmp_path, MAX_SOURCE_CHARS="25")
    exact_source = "a" * 25
    over_source = "a" * 26

    facts = Facts(
        summary="Short",
        key_points=["Point"],
        entities=[],
        tone="neutral",
        notable_quotes=[],
    )
    outline = Outline(
        sections=[OutlineSection(heading="S", purpose="P", points_used=[0])]
    )
    draft = Draft(title="T", body="B")
    report = CriticReport(score=9, issues=[])

    # extract at exact limit
    set_transport(
        httpx.MockTransport(
            lambda _: httpx.Response(200, json=_chat_completion_payload(facts.model_dump_json()))
        )
    )
    assert extract(exact_source) == facts

    # baseline at exact limit
    set_transport(
        httpx.MockTransport(
            lambda _: httpx.Response(200, json=_chat_completion_payload(draft.model_dump_json()))
        )
    )
    assert baseline(exact_source) == draft

    # API /generate at exact limit
    api_responses = [
        facts.model_dump_json(),
        outline.model_dump_json(),
        draft.model_dump_json(),
        report.model_dump_json(),
    ]
    set_transport(
        httpx.MockTransport(
            lambda _: httpx.Response(
                200, json=_chat_completion_payload(api_responses.pop(0))
            )
        )
    )
    client = TestClient(app)
    ok_resp = client.post("/generate", json={"text": exact_source})
    assert ok_resp.status_code == 200

    # Over-limit across extract, baseline, and API /generate
    with pytest.raises(ValueError, match="MAX_SOURCE_CHARS"):
        extract(over_source)
    with pytest.raises(ValueError, match="MAX_SOURCE_CHARS"):
        baseline(over_source)
    err_resp = client.post("/generate", json={"text": over_source})
    assert err_resp.status_code == 422
