"""
Portfolio Health Agent — MONITOR + PROTECT.

Receives user portfolio data, fetches live prices via yfinance,
computes concentration risk, performance, benchmark comparison,
and produces plain-language observations for a novice investor.

Handles empty portfolio (user_004) by pivoting to BUILD guidance.
"""
from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from src.models import (
    BenchmarkComparison,
    ConcentrationRisk,
    Observation,
    Performance,
    PortfolioHealthOutput,
)

logger = logging.getLogger(__name__)

_DISCLAIMER = (
    "This is not investment advice. Past performance is not indicative of future results. "
    "All investments carry risk, including the possible loss of principal. "
    "Please consult a qualified financial adviser before making investment decisions."
)

# Benchmark ticker map
_BENCHMARK_TICKERS: dict[str, str] = {
    "S&P 500": "^GSPC",
    "QQQ": "QQQ",
    "FTSE 100": "^FTSE",
    "NIKKEI 225": "^N225",
    "MSCI World": "URTH",  # iShares MSCI World ETF as proxy
}


def run(user: Dict[str, Any], llm: Any = None) -> Dict[str, Any]:
    """
    Run the Portfolio Health agent.

    Args:
        user: user profile dict (from fixtures/users/*.json)
        llm: injectable LLM client for narrative generation (optional in tests)

    Returns:
        PortfolioHealthOutput as a dict
    """
    positions: list[dict] = user.get("positions", [])

    if not positions:
        return _empty_portfolio_response(user, llm)

    # Fetch current prices
    prices = _fetch_prices(positions)

    # Compute position values in base currency (best-effort FX)
    valued = _value_positions(positions, prices, user.get("base_currency", "USD"))

    total_value = sum(v["value_usd"] for v in valued)
    if total_value == 0:
        return _empty_portfolio_response(user, llm)

    # Concentration risk
    concentration = _concentration_risk(valued, total_value)

    # Performance
    performance = _performance(valued, total_value)

    # Benchmark comparison
    benchmark_name = user.get("preferences", {}).get("preferred_benchmark", "S&P 500")
    benchmark = _benchmark_comparison(performance.total_return_pct, benchmark_name, valued)

    # Observations
    observations = _build_observations(concentration, performance, benchmark, valued, total_value, user)

    # Narrative via LLM (skipped in tests when llm is a mock returning None)
    narrative = _generate_narrative(observations, user, llm)

    output = PortfolioHealthOutput(
        concentration_risk=concentration,
        performance=performance,
        benchmark_comparison=benchmark,
        observations=observations,
        disclaimer=_DISCLAIMER,
        narrative=narrative,
    )
    return output.model_dump()


# ---------------------------------------------------------------------------
# Empty portfolio
# ---------------------------------------------------------------------------

def _empty_portfolio_response(user: Dict, llm: Any) -> Dict:
    risk_profile = user.get("risk_profile", "moderate")
    age = user.get("age", 30)

    observations = [
        Observation(
            severity="info",
            text=(
                f"Your portfolio is currently empty. You're {age} years old with a "
                f"{risk_profile} risk profile — a great starting point."
            ),
        ),
        Observation(
            severity="info",
            text=(
                "Consider starting with a low-cost diversified index fund (e.g. a total market ETF "
                "or S&P 500 ETF) to build a foundation before adding individual stocks."
            ),
        ),
        Observation(
            severity="info",
            text=(
                "Before investing, ensure you have 3–6 months of expenses in an emergency fund "
                "in a liquid, low-risk account."
            ),
        ),
    ]

    narrative = _generate_narrative(observations, user, llm)

    return PortfolioHealthOutput(
        concentration_risk=None,
        performance=None,
        benchmark_comparison=None,
        observations=observations,
        disclaimer=_DISCLAIMER,
        narrative=narrative,
    ).model_dump()


# ---------------------------------------------------------------------------
# Price fetching
# ---------------------------------------------------------------------------

def _fetch_prices(positions: List[Dict]) -> Dict[str, float]:
    """Fetch current prices for all tickers. Returns {ticker: price}."""
    try:
        import yfinance as yf

        tickers = list({p["ticker"] for p in positions})
        data = yf.download(tickers, period="5d", auto_adjust=True, progress=False)

        prices: dict[str, float] = {}
        if len(tickers) == 1:
            close = data["Close"]
            last = float(close.dropna().iloc[-1])
            prices[tickers[0]] = last
        else:
            close = data["Close"]
            for ticker in tickers:
                try:
                    prices[ticker] = float(close[ticker].dropna().iloc[-1])
                except Exception:
                    logger.warning("Could not fetch price for %s", ticker)
        return prices
    except Exception as exc:
        logger.warning("yfinance fetch failed: %s — using avg_cost as fallback", exc)
        return {}


# ---------------------------------------------------------------------------
# Position valuation
# ---------------------------------------------------------------------------

def _value_positions(
    positions: List[Dict],
    prices: Dict[str, float],
    base_currency: str,
) -> List[Dict]:
    """
    Value each position in USD (best-effort).
    Falls back to avg_cost if live price unavailable.
    FX conversion is approximate (uses yfinance FX pairs when needed).
    """
    fx = _fetch_fx_rates()
    valued = []
    for pos in positions:
        ticker = pos["ticker"]
        qty = pos["quantity"]
        avg_cost = pos["avg_cost"]
        currency = pos.get("currency", "USD")

        current_price = prices.get(ticker, avg_cost)
        cost_basis = qty * avg_cost
        current_value = qty * current_price

        # Convert to USD
        usd_rate = fx.get(currency, 1.0)
        value_usd = current_value * usd_rate
        cost_usd = cost_basis * usd_rate

        valued.append({
            "ticker": ticker,
            "qty": qty,
            "avg_cost": avg_cost,
            "current_price": current_price,
            "currency": currency,
            "value_usd": value_usd,
            "cost_usd": cost_usd,
            "purchased_at": pos.get("purchased_at"),
        })
    return valued


def _fetch_fx_rates() -> Dict[str, float]:
    """Fetch approximate FX rates to USD. Returns {currency: usd_rate}."""
    rates: Dict[str, float] = {"USD": 1.0}
    pairs = {"EUR": "EURUSD=X", "GBP": "GBPUSD=X", "JPY": "JPYUSD=X", "SGD": "SGDUSD=X"}
    try:
        import yfinance as yf
        for currency, pair in pairs.items():
            try:
                data = yf.download(pair, period="2d", auto_adjust=True, progress=False)
                rates[currency] = float(data["Close"].dropna().iloc[-1])
            except Exception:
                pass
    except Exception:
        pass
    return rates


# ---------------------------------------------------------------------------
# Concentration risk
# ---------------------------------------------------------------------------

def _concentration_risk(valued: List[Dict], total_value: float) -> ConcentrationRisk:
    sorted_vals = sorted(valued, key=lambda x: x["value_usd"], reverse=True)
    top1_pct = (sorted_vals[0]["value_usd"] / total_value * 100) if sorted_vals else 0.0
    top3_pct = (
        sum(v["value_usd"] for v in sorted_vals[:3]) / total_value * 100
        if len(sorted_vals) >= 3
        else sum(v["value_usd"] for v in sorted_vals) / total_value * 100
    )

    if top1_pct >= 40:
        flag = "high"
    elif top1_pct >= 25:
        flag = "medium"
    else:
        flag = "low"

    return ConcentrationRisk(
        top_position_pct=round(top1_pct, 1),
        top_3_positions_pct=round(top3_pct, 1),
        flag=flag,
    )


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------

def _performance(valued: List[Dict], total_value: float) -> Performance:
    total_cost = sum(v["cost_usd"] for v in valued)
    if total_cost == 0:
        return Performance(total_return_pct=0.0, annualized_return_pct=0.0)

    total_return_pct = (total_value - total_cost) / total_cost * 100

    # Weighted average holding period in years
    today = date.today()
    weighted_years = 0.0
    for v in valued:
        try:
            purchased = datetime.strptime(v["purchased_at"], "%Y-%m-%d").date()
            years = max((today - purchased).days / 365.25, 1 / 365.25)
        except Exception:
            years = 1.0
        weight = v["cost_usd"] / total_cost if total_cost else 0
        weighted_years += years * weight

    if weighted_years > 0 and total_return_pct > -100:
        annualized = ((1 + total_return_pct / 100) ** (1 / weighted_years) - 1) * 100
    else:
        annualized = 0.0

    return Performance(
        total_return_pct=round(total_return_pct, 1),
        annualized_return_pct=round(annualized, 1),
    )


# ---------------------------------------------------------------------------
# Benchmark comparison
# ---------------------------------------------------------------------------

def _benchmark_comparison(
    portfolio_return_pct: float,
    benchmark_name: str,
    valued: List[Dict],
) -> BenchmarkComparison:
    benchmark_ticker = _BENCHMARK_TICKERS.get(benchmark_name, "^GSPC")
    benchmark_return = _fetch_benchmark_return(benchmark_ticker, valued)

    return BenchmarkComparison(
        benchmark=benchmark_name,
        portfolio_return_pct=round(portfolio_return_pct, 1),
        benchmark_return_pct=round(benchmark_return, 1),
        alpha_pct=round(portfolio_return_pct - benchmark_return, 1),
    )


def _fetch_benchmark_return(ticker: str, valued: List[Dict]) -> float:
    """Fetch benchmark return over the same approximate period as the portfolio."""
    try:
        import yfinance as yf

        # Use earliest purchase date as start
        dates = []
        for v in valued:
            try:
                dates.append(datetime.strptime(v["purchased_at"], "%Y-%m-%d").date())
            except Exception:
                pass
        start = min(dates).isoformat() if dates else "2023-01-01"

        data = yf.download(ticker, start=start, auto_adjust=True, progress=False)
        close = data["Close"].dropna()
        if len(close) < 2:
            return 0.0
        return float((close.iloc[-1] - close.iloc[0]) / close.iloc[0] * 100)
    except Exception as exc:
        logger.warning("Benchmark fetch failed for %s: %s", ticker, exc)
        return 0.0


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

def _build_observations(
    concentration: ConcentrationRisk,
    performance: Performance,
    benchmark: BenchmarkComparison,
    valued: List[Dict],
    total_value: float,
    user: Dict,
) -> List[Observation]:
    obs: List[Observation] = []

    # Concentration
    if concentration.flag == "high":
        top = max(valued, key=lambda x: x["value_usd"])
        obs.append(Observation(
            severity="warning",
            text=(
                f"{concentration.top_position_pct}% of your portfolio is in {top['ticker']}. "
                "This is highly concentrated — a single bad quarter could significantly hurt your returns."
            ),
        ))
    elif concentration.flag == "medium":
        top = max(valued, key=lambda x: x["value_usd"])
        obs.append(Observation(
            severity="info",
            text=(
                f"{concentration.top_position_pct}% of your portfolio is in {top['ticker']}. "
                "Consider whether this concentration aligns with your risk profile."
            ),
        ))

    # Performance vs benchmark
    if benchmark.alpha_pct > 2:
        obs.append(Observation(
            severity="info",
            text=(
                f"Outperforming {benchmark.benchmark} by {benchmark.alpha_pct:.1f}% "
                f"({performance.total_return_pct:.1f}% vs {benchmark.benchmark_return_pct:.1f}%)."
            ),
        ))
    elif benchmark.alpha_pct < -2:
        obs.append(Observation(
            severity="warning",
            text=(
                f"Underperforming {benchmark.benchmark} by {abs(benchmark.alpha_pct):.1f}% "
                f"({performance.total_return_pct:.1f}% vs {benchmark.benchmark_return_pct:.1f}%). "
                "A low-cost index fund may serve you better."
            ),
        ))

    # Sector concentration (tech-heavy check)
    tech_tickers = {"AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "TSLA", "QQQ"}
    tech_value = sum(
        v["value_usd"] for v in valued
        if v["ticker"].upper().split(".")[0] in tech_tickers
    )
    tech_pct = tech_value / total_value * 100 if total_value else 0
    if tech_pct > 60:
        obs.append(Observation(
            severity="warning",
            text=(
                f"~{tech_pct:.0f}% of your portfolio is in technology stocks. "
                "Sector concentration amplifies risk during tech downturns."
            ),
        ))

    # Retiree / conservative — check bond allocation
    risk_profile = user.get("risk_profile", "moderate")
    if risk_profile == "conservative":
        bond_tickers = {"BND", "TLT", "AGG", "SCHZ", "VGIT"}
        bond_value = sum(
            v["value_usd"] for v in valued
            if v["ticker"].upper() in bond_tickers
        )
        bond_pct = bond_value / total_value * 100 if total_value else 0
        if bond_pct < 20:
            obs.append(Observation(
                severity="warning",
                text=(
                    f"Only {bond_pct:.0f}% of your portfolio is in bonds/fixed income. "
                    "For a conservative profile, a higher allocation to bonds is typically recommended."
                ),
            ))

    # Positive overall return
    if performance.total_return_pct > 0 and not any(o.severity == "warning" for o in obs):
        obs.append(Observation(
            severity="info",
            text=f"Overall portfolio return: {performance.total_return_pct:.1f}%. Portfolio is in positive territory.",
        ))

    return obs[:5]  # Cap at 5 — surface the most important things


# ---------------------------------------------------------------------------
# Narrative generation
# ---------------------------------------------------------------------------

def _generate_narrative(
    observations: List[Observation],
    user: Dict,
    llm: Any,
) -> str:
    """Generate a plain-language narrative summary. Skipped if llm is None/mock."""
    if llm is None:
        return ""

    try:
        obs_text = "\n".join(f"- [{o.severity.upper()}] {o.text}" for o in observations)
        prompt = (
            f"You are a friendly financial coach speaking to a novice investor named {user.get('name', 'the user')}.\n"
            f"Summarise these portfolio observations in 2-3 plain sentences. No jargon. No bullet points.\n\n"
            f"{obs_text}"
        )
        client = llm if hasattr(llm, "chat") else None
        if client is None:
            return ""
        response = client.chat.completions.create(
            model=_get_model(),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=150,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        logger.warning("Narrative generation failed: %s", exc)
        return ""


def _get_model() -> str:
    import os
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")
