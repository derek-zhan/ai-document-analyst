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


from app.main import Analysis, Usage, estimate_cost_usd


def test_estimate_cost_known_model():
    # 1M input at $4 + 1M output at $20
    assert estimate_cost_usd("claude-opus-5-5", 1_000_000, 1_000_000) == 24.0
    assert estimate_cost_usd("claude-haiku-5-5", 2_000, 1_000) == 0.0007


def test_estimate_cost_unknown_model_is_none():
    assert estimate_cost_usd("some-unpriced-model", 100, 100) is None


def test_analyze_returns_usage_from_provider():
    class FakeClaude:
        async def analyze(self, text):
            analysis = Analysis(document_type="other", summary="s", keywords=[], action_items=[])
            usage = Usage(model="claude-opus-5-5", input_tokens=1200, output_tokens=300,
                          estimated_cost_usd=estimate_cost_usd("claude-opus-5-5", 1200, 300))
            return analysis, usage

    app.dependency_overrides[get_analyzer] = FakeClaude
    try:
        body = client.post("/analyze", json={"text": "Some technical document text."}).json()
    finally:
        app.dependency_overrides.clear()
    assert body["usage"]["input_tokens"] == 1200
    assert body["usage"]["output_tokens"] == 300
    assert body["usage"]["estimated_cost_usd"] == 0.0108
    assert body["usage"]["latency_ms"] >= 0


def test_mock_analyze_reports_zero_cost():
    usage = client.post("/analyze", json={"text": "This calibration report measures a device."}).json()["usage"]
    assert usage == {"model": "mock", "input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0, "latency_ms": usage["latency_ms"]}


from app.main import refusal_fallback_kwargs


def test_refusal_fallback_only_for_supported_models():
    assert refusal_fallback_kwargs("claude-haiku-5-5") == {}
    assert refusal_fallback_kwargs("claude-opus-5-5")["fallbacks"] == "default"
