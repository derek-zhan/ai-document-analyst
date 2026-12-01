"""HTTP-level tests: validation, status codes and error mapping."""

import logging

import pytest
from fastapi.testclient import TestClient

from app.analyzers import get_analyzer
from app.main import app
from app.pricing import estimate_cost_usd
from app.schemas import Analysis, Usage

client = TestClient(app)
VALID_TEXT = "This calibration report measures a device."


@pytest.fixture
def override_analyzer():
    """Swap the analyzer dependency for one test, then restore it."""

    def _override(analyzer_factory):
        app.dependency_overrides[get_analyzer] = analyzer_factory

    yield _override
    app.dependency_overrides.clear()


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_analyze_mock():
    response = client.post("/analyze", json={"text": VALID_TEXT})
    assert response.status_code == 200
    assert response.json()["document_type"] == "calibration_report"


def test_mock_analyze_reports_zero_cost():
    usage = client.post("/analyze", json={"text": VALID_TEXT}).json()["usage"]
    assert usage["model"] == "mock"
    assert usage["input_tokens"] == usage["output_tokens"] == 0
    assert usage["estimated_cost_usd"] == 0.0


def test_missing_text():
    assert client.post("/analyze", json={}).status_code == 422


def test_invalid_json_body():
    response = client.post("/analyze", content="not json", headers={"Content-Type": "application/json"})
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("payload", "expected_status"),
    [
        ({"text": "a" * 9}, 422),
        ({"text": "a" * 10}, 200),
        ({"text": "a" * 20_000}, 200),
        ({"text": "a" * 20_001}, 422),
        ({"text": 123}, 422),
        ({"text": "   short   "}, 422),  # whitespace is stripped before the length check
    ],
)
def test_analyze_input_boundaries(payload, expected_status):
    assert client.post("/analyze", json=payload).status_code == expected_status


def test_analyze_returns_usage_from_provider(override_analyzer):
    class FakeAnalyzer:
        async def analyze(self, text):
            analysis = Analysis(document_type="other", summary="s", keywords=[], action_items=[])
            usage = Usage(model="claude-opus-5-5", input_tokens=1200, output_tokens=300,
                          estimated_cost_usd=estimate_cost_usd("claude-opus-5-5", 1200, 300))
            return analysis, usage

    override_analyzer(FakeAnalyzer)
    body = client.post("/analyze", json={"text": VALID_TEXT}).json()
    assert body["usage"]["input_tokens"] == 1200
    assert body["usage"]["output_tokens"] == 300
    assert body["usage"]["estimated_cost_usd"] == 0.0108
    assert body["usage"]["latency_ms"] >= 0


def test_provider_failure_returns_502_without_leaking_details(override_analyzer, caplog):
    class FailingAnalyzer:
        async def analyze(self, text):
            raise RuntimeError("secret provider detail")

    override_analyzer(FailingAnalyzer)
    with caplog.at_level(logging.WARNING, logger="app"):
        response = client.post("/analyze", json={"text": VALID_TEXT})

    assert response.status_code == 502
    assert response.json() == {"detail": "Analysis service unavailable"}
    # The failure is logged with its type, but the message (which could hold secrets
    # or document text) appears neither in the response nor in the log.
    assert "analyze_failed error=RuntimeError" in caplog.text
    assert "secret" not in caplog.text


def test_stats_counts_text():
    response = client.post("/stats", json={"text": "Hello  Python"})
    assert response.status_code == 200
    assert response.json() == {"word_count": 2, "character_count": 13}


def test_stats_rejects_short_text():
    assert client.post("/stats", json={"text": "hello"}).status_code == 422
