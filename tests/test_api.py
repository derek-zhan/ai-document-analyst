from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_analyze_mock():
    response = client.post("/analyze", json={"text": "This calibration report measures a device."})
    assert response.status_code == 200
    assert response.json()["document_type"] == "calibration_report"

def test_stats_counts_text():
    response = client.post("/stats", json={"text": "Hello  Python"})
    assert response.status_code == 200
    assert response.json() == {"word_count": 2, "character_count": 13}

def test_stats_rejects_short_text():
    assert client.post("/stats", json={"text": "hello"}).status_code == 422


def test_too_short():
    assert client.post("/analyze", json={"text": "short"}).status_code == 422


def test_missing_text():
    assert client.post("/analyze", json={}).status_code == 422

import pytest


@pytest.mark.parametrize(
    ("payload", "expected_status"),
    [
        ({"text": "a" * 9}, 422),
        ({"text": "a" * 10}, 200),
        ({"text": "a" * 20_000}, 200),
        ({"text": "a" * 20_001}, 422),
        ({"text": 123}, 422),
    ],
)
def test_analyze_input_boundaries(payload, expected_status):
    response = client.post("/analyze", json=payload)
    assert response.status_code == expected_status

from app.main import ClaudeAnalyzer, MockAnalyzer, OpenAIAnalyzer, get_analyzer


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, MockAnalyzer),
        ({"USE_LLM": "1"}, ClaudeAnalyzer),
        ({"USE_LLM": "1", "LLM_PROVIDER": "anthropic"}, ClaudeAnalyzer),
        ({"USE_LLM": "1", "LLM_PROVIDER": "openai"}, OpenAIAnalyzer),
    ],
)
def test_get_analyzer_selects_provider(monkeypatch, env, expected):
    for name in ("USE_LLM", "LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert isinstance(get_analyzer(), expected)


def test_analyze_provider_failure_returns_502():
    class FailingAnalyzer:
        async def analyze(self, text):
            raise RuntimeError("secret provider detail")

    app.dependency_overrides[get_analyzer] = FailingAnalyzer
    try:
        response = client.post("/analyze", json={"text": "This calibration report measures a device."})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 502
    assert "secret" not in response.text
