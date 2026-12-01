import pytest


@pytest.fixture(autouse=True)
def force_mock_mode(monkeypatch):
    """Tests never call a paid LLM, even if .env sets USE_LLM=1."""
    monkeypatch.setenv("USE_LLM", "0")
