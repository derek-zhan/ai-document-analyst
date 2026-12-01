from app.pricing import estimate_cost_usd


def test_estimate_cost_known_model():
    # 1M input at $4 + 1M output at $20
    assert estimate_cost_usd("claude-opus-5-5", 1_000_000, 1_000_000) == 24.0
    assert estimate_cost_usd("claude-haiku-5-5", 2_000, 1_000) == 0.0007


def test_estimate_cost_zero_tokens():
    assert estimate_cost_usd("claude-opus-5-5", 0, 0) == 0.0


def test_estimate_cost_unknown_model_is_none():
    assert estimate_cost_usd("some-unpriced-model", 100, 100) is None
