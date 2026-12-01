"""Analyzer tests with fake SDK clients: no network, no cost.

The fakes only implement the one method each analyzer calls, and return objects with
just the attributes the analyzer reads (SimpleNamespace = a quick object with fields).
"""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.analyzers import (
    ClaudeAnalyzer,
    MalformedModelOutput,
    MockAnalyzer,
    OpenAIAnalyzer,
    get_analyzer,
    refusal_fallback_kwargs,
)
from app.main import app
from app.schemas import Analysis

GOOD_ANALYSIS = Analysis(
    document_type="calibration_report",
    summary="Device drifted 3.2%; recalibrate.",
    keywords=["calibration"],
    action_items=["Recalibrate before deployment"],
)


def fake_claude_client(stop_reason="end_turn", parsed_output=GOOD_ANALYSIS, model="claude-opus-5-5", error=None):
    """Build a fake AsyncAnthropic whose beta.messages.parse returns a canned response."""
    calls = []

    async def parse(**kwargs):
        calls.append(kwargs)
        if error:
            raise error
        return SimpleNamespace(
            stop_reason=stop_reason,
            parsed_output=parsed_output,
            model=model,
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
        )

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=parse)))
    return client, calls


# --- ClaudeAnalyzer ---------------------------------------------------------

async def test_claude_success_returns_analysis_and_usage():
    client, calls = fake_claude_client()
    analysis, usage = await ClaudeAnalyzer(client=client, model="claude-opus-5-5").analyze("some text")

    assert analysis == GOOD_ANALYSIS
    assert (usage.input_tokens, usage.output_tokens) == (1000, 200)
    assert usage.estimated_cost_usd == 0.008  # 1000*$4/1M + 200*$20/1M
    # The request carried the document as the user message and asked for our schema.
    assert calls[0]["messages"] == [{"role": "user", "content": "some text"}]
    assert calls[0]["output_format"] is Analysis


async def test_claude_reports_the_model_that_actually_answered():
    client, _ = fake_claude_client(model="claude-sonnet-5-5")  # e.g. a fallback model answered
    _, usage = await ClaudeAnalyzer(client=client, model="claude-opus-5-5").analyze("some text")
    assert usage.model == "claude-sonnet-5-5"
    assert usage.estimated_cost_usd == 0.004


async def test_claude_malformed_output_raises():
    client, _ = fake_claude_client(parsed_output=None, stop_reason="max_tokens")
    with pytest.raises(MalformedModelOutput, match="max_tokens"):
        await ClaudeAnalyzer(client=client, model="claude-opus-5-5").analyze("some text")


async def test_claude_refusal_raises():
    client, _ = fake_claude_client(stop_reason="refusal", parsed_output=None)
    with pytest.raises(MalformedModelOutput, match="declined"):
        await ClaudeAnalyzer(client=client, model="claude-opus-5-5").analyze("some text")


async def test_claude_sends_fallback_only_when_supported():
    client, calls = fake_claude_client()
    await ClaudeAnalyzer(client=client, model="claude-opus-5-5").analyze("some text")
    await ClaudeAnalyzer(client=client, model="claude-haiku-5-5").analyze("some text")
    assert calls[0]["fallbacks"] == "default"
    assert "fallbacks" not in calls[1]


def test_refusal_fallback_kwargs():
    assert refusal_fallback_kwargs("claude-haiku-5-5") == {}
    assert refusal_fallback_kwargs("claude-opus-5-5")["fallbacks"] == "default"


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_bad_model_output_becomes_502_through_the_api(stop_reason):
    """End to end: a real ClaudeAnalyzer (with a fake client) behind the real route."""
    client, _ = fake_claude_client(stop_reason=stop_reason, parsed_output=None)
    app.dependency_overrides[get_analyzer] = lambda: ClaudeAnalyzer(client=client, model="claude-opus-5-5")
    try:
        response = TestClient(app).post("/analyze", json={"text": "This calibration report measures a device."})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 502


# --- OpenAIAnalyzer ---------------------------------------------------------

async def test_openai_malformed_output_raises():
    async def parse(**kwargs):
        return SimpleNamespace(output_parsed=None, model="gpt-5.1-mini",
                               usage=SimpleNamespace(input_tokens=1, output_tokens=1))

    client = SimpleNamespace(responses=SimpleNamespace(parse=parse))
    with pytest.raises(MalformedModelOutput):
        await OpenAIAnalyzer(client=client).analyze("some text")


# --- MockAnalyzer and provider selection -------------------------------------

@pytest.mark.parametrize(
    ("text", "expected_type"),
    [
        ("This calibration report measures a device.", "calibration_report"),
        ("Read the operating manual before use.", "technical_manual"),
        ("Quarterly budget review notes.", "other"),
    ],
)
async def test_mock_classifies_document_type(text, expected_type):
    analysis, _ = await MockAnalyzer().analyze(text)
    assert analysis.document_type == expected_type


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
    # Real SDK clients need a key to construct (no request is made).
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert isinstance(get_analyzer(), expected)
