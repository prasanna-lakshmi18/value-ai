"""
Intent Classifier — hybrid (rule-based + LLM).

Design:
- Deterministic rules for critical intents (portfolio)
- LLM for flexible understanding
- Safe fallback on failure

This ensures:
- reliability (demo-safe)
- low latency for key flows
- flexibility for general queries
"""
from __future__ import annotations

import json
import logging
from typing import Any, List, Optional

from openai import OpenAI

from src.models import ClassifierOutput

logger = logging.getLogger(__name__)


# ============================
# AGENT TAXONOMY
# ============================

_AGENT_TAXONOMY = """
portfolio_health      — structured assessment of the user's portfolio (concentration, performance, benchmarking)
market_research       — factual/recent info about an instrument, sector, or market event
investment_strategy   — advice/strategy: should I buy/sell/rebalance, allocation guidance
financial_planning    — long-term planning: retirement, goals, savings rate
financial_calculator  — deterministic numerical computation: DCA, mortgage, tax, future value, FX
risk_assessment       — risk metrics, exposure analysis, what-if scenarios
product_recommendation— recommend specific products/funds matching user profile
predictive_analysis   — forward-looking analysis: forecasts, trend extrapolation
customer_support      — platform issues, account questions, how-to-use-app
general_query         — educational, conversational, definitions, greetings, gibberish
"""


_ENTITY_SCHEMA = """
tickers: array of uppercase ticker strings
amount: number
currency: ISO 4217 string
rate: decimal
period_years: integer
frequency: one of daily|weekly|monthly|yearly
horizon: one of 6_months|1_year|5_years
time_period: one of today|this_week|this_month|this_year
topics: array of strings
sectors: array of strings
index: one of "S&P 500"|"FTSE 100"|"NIKKEI 225"|"MSCI World"
action: one of buy|sell|hold|hedge|rebalance
goal: one of retirement|education|house|FIRE|emergency_fund
"""


_SYSTEM_PROMPT = f"""You are an intent classifier for a wealth management platform.

Return ONLY valid JSON with:
- agent
- intent
- entities
- safety_verdict ("pass" or "review")

Agent taxonomy:
{_AGENT_TAXONOMY}

Entity schema:
{_ENTITY_SCHEMA}

Rules:
- Pick ONE primary intent
- Carry entities for follow-ups
- Route gibberish to general_query
- No explanation, only JSON
"""


# ============================
# CLASSIFIER
# ============================

def classify(
    query: str,
    history: Optional[List[str]] = None,
    llm: Any = None,
) -> ClassifierOutput:
    """
    Hybrid classifier:
    1. Rule-based routing for critical flows
    2. LLM classification
    3. Safe fallback
    """

    query_lower = query.lower()

    # ----------------------------------------
    # 1. RULE-BASED ROUTING (CRITICAL)
    # ----------------------------------------
    if any(keyword in query_lower for keyword in [
        "portfolio",
        "my investments",
        "my holdings",
        "how is my portfolio",
        "portfolio performance"
    ]):
        return ClassifierOutput(
            agent="portfolio_health",
            intent="portfolio analysis",
            entities={},
            safety_verdict="pass",
        )

    try:
        # ----------------------------------------
        # 2. TEST MODE (MOCK LLM)
        # ----------------------------------------
        if llm is not None:
            raw = llm(query=query, history=history or [])
            if isinstance(raw, dict):
                return ClassifierOutput(**raw)
            return raw

        # ----------------------------------------
        # 3. LLM CLASSIFICATION
        # ----------------------------------------
        client = OpenAI()

        messages: List[dict] = [
            {"role": "system", "content": _SYSTEM_PROMPT}
        ]

        if history:
            messages.append({
                "role": "user",
                "content": "History:\n" + "\n".join(history)
            })

        messages.append({
            "role": "user",
            "content": f"Query: {query}"
        })

        response = client.chat.completions.create(
            model=_get_model(),
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=300,
        )

        raw = json.loads(response.choices[0].message.content)

        return ClassifierOutput(
            agent=raw.get("agent", "general_query"),
            intent=raw.get("intent", "unknown"),
            entities=raw.get("entities", {}),
            safety_verdict=raw.get("safety_verdict", "pass"),
        )

    except Exception as exc:
        # ----------------------------------------
        # 4. SAFE FALLBACK
        # ----------------------------------------
        logger.warning(
            "Classifier failed, falling back to general_query: %s",
            exc
        )
        return ClassifierOutput(
            agent="general_query",
            intent="unknown",
            entities={},
            safety_verdict="pass",
        )


def _get_model() -> str:
    import os
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")