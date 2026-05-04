"""
Portfolio Health agent tests.
LLM and yfinance are mocked — tests run without OPENAI_API_KEY or network.
"""
from unittest.mock import MagicMock, patch

import pytest

from src.agents.portfolio_health import run


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_yf_prices(tickers: list[str], price: float = 200.0) -> dict:
    return {t: price for t in tickers}


from typing import Optional


def _patched_run(user: dict, prices: Optional[dict] = None) -> dict:
    """Run the agent with yfinance and LLM mocked out."""
    if prices is None:
        tickers = [p["ticker"] for p in user.get("positions", [])]
        prices = {t: 200.0 for t in tickers}

    with patch("src.agents.portfolio_health._fetch_prices", return_value=prices), \
         patch("src.agents.portfolio_health._fetch_fx_rates", return_value={"USD": 1.0, "EUR": 1.1, "GBP": 1.27, "JPY": 0.0067}), \
         patch("src.agents.portfolio_health._fetch_benchmark_return", return_value=14.0):
        return run(user, llm=None)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_portfolio_health_does_not_crash_on_empty_portfolio(load_user):
    user = load_user("usr_004")
    response = _patched_run(user)
    assert response is not None
    assert "disclaimer" in response
    assert response["disclaimer"]


def test_portfolio_health_empty_portfolio_has_build_guidance(load_user):
    """Empty portfolio must produce BUILD-oriented observations, not an error."""
    user = load_user("usr_004")
    response = _patched_run(user)
    obs_text = " ".join(o["text"] for o in response.get("observations", []))
    # Should mention starting/investing, not just say "no data"
    assert any(
        kw in obs_text.lower()
        for kw in ["empty", "start", "invest", "index", "fund", "emergency"]
    )


def test_portfolio_health_flags_concentration(load_user):
    """user_003 has ~60% in NVDA — must flag as high concentration."""
    user = load_user("usr_003")
    # NVDA at high price to ensure it dominates
    prices = {"NVDA": 900.0, "VTI": 220.0, "VXUS": 57.0, "BND": 73.0, "AAPL": 170.0}
    response = _patched_run(user, prices=prices)
    assert response["concentration_risk"]["flag"] in {"high", "warning"}


def test_portfolio_health_includes_disclaimer(load_user):
    user = load_user("usr_001")
    response = _patched_run(user)
    assert response["disclaimer"]
    assert "not investment advice" in response["disclaimer"].lower()


def test_portfolio_health_output_shape(load_user):
    """Response must include all required top-level fields."""
    user = load_user("usr_001")
    response = _patched_run(user)
    for field in ("concentration_risk", "performance", "benchmark_comparison", "observations", "disclaimer"):
        assert field in response, f"Missing field: {field}"


def test_portfolio_health_observations_have_severity(load_user):
    """Every observation must have severity and text."""
    user = load_user("usr_001")
    response = _patched_run(user)
    for obs in response["observations"]:
        assert "severity" in obs
        assert "text" in obs
        assert obs["severity"] in {"info", "warning", "critical"}


def test_portfolio_health_concentration_pct_bounds(load_user):
    """Concentration percentages must be between 0 and 100."""
    user = load_user("usr_003")
    response = _patched_run(user)
    cr = response["concentration_risk"]
    assert 0 <= cr["top_position_pct"] <= 100
    assert 0 <= cr["top_3_positions_pct"] <= 100


def test_portfolio_health_multi_currency_user(load_user):
    """Multi-currency user (usr_006) must not crash."""
    user = load_user("usr_006")
    prices = {"AAPL": 180.0, "VOO": 420.0, "ASML.AS": 700.0, "HSBA.L": 7.0, "7203.T": 2600.0}
    response = _patched_run(user, prices=prices)
    assert response is not None
    assert "disclaimer" in response


def test_portfolio_health_retiree_user(load_user):
    """Conservative retiree (usr_008) must not crash and should have observations."""
    user = load_user("usr_008")
    prices = {"JNJ": 150.0, "PG": 155.0, "KO": 60.0, "VYM": 115.0, "SCHD": 80.0, "BND": 74.0, "TLT": 95.0}
    response = _patched_run(user, prices=prices)
    assert response is not None
    assert len(response["observations"]) > 0
