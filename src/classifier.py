"""
Intent Classifier — one LLM call per query.

Returns a ClassifierOutput covering: intent, extracted entities,
target agent, and an informational safety verdict.

Fallback: if the LLM call fails for any reason, routes to general_query
with empty entities rather than crashing the request.
"""
from __future__ import annotations

import json
import logging
from typing import Any, List, Optional

from openai import OpenAI

from src.models import ClassifierOutput

logger = logging.getLogger(__name__)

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
tickers: array of uppercase ticker strings (e.g. ["AAPL", "ASML.AS"])
amount: number
currency: ISO 4217 string (USD, EUR, GBP, JPY, SGD)
rate: decimal (0.08 for 8%)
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

Given a user query (and optional conversation history), return a JSON object with:
- "agent": the best matching agent from the taxonomy below
- "intent": a short description of what the user wants (≤10 words)
- "entities": extracted entities matching the schema below (omit fields not present)
- "safety_verdict": "pass" or "review" (informational only — flag if borderline)

Agent taxonomy:
{_AGENT_TAXONOMY}

Entity schema:
{_ENTITY_SCHEMA}

Rules:
- For follow-up queries that reference prior turns (pronouns, "it", "them", "that"), carry over the relevant entities from history
- For topic switches, do NOT carry over entities from the prior topic
- For gibberish or unrecognisable input, route to general_query
- For multi-intent queries, pick the PRIMARY intent
- Return ONLY valid JSON, no markdown, no explanation
"""


def classify(
    query: str,
    history: Optional[List[str]] = None,
    llm: Any = None,
) -> ClassifierOutput:
    """
    Classify a user query. Returns ClassifierOutput.

    Args:
        query: the current user message
        history: list of prior user turn strings (oldest first)
        llm: injectable LLM client (for testing). If None, uses OpenAI client from env.
    """
    try:
        if llm is not None:
            # Test path — llm is a mock; call it and expect a dict back
            raw = llm(query=query, history=history or [])
            if isinstance(raw, dict):
                return ClassifierOutput(**raw)
            return raw

        client = OpenAI()
        messages: List[dict] = [{"role": "system", "content": _SYSTEM_PROMPT}]

        if history:
            context = "Conversation history (prior user turns):\n" + "\n".join(
                f"- {t}" for t in history
            )
            messages.append({"role": "user", "content": context})

        messages.append({"role": "user", "content": f"Current query: {query}"})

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

    except Exception as exc:  # noqa: BLE001
        logger.warning("Classifier LLM call failed: %s — falling back to general_query", exc)
        return ClassifierOutput(
            agent="general_query",
            intent="unknown",
            entities={},
            safety_verdict="pass",
        )


def _get_model() -> str:
    import os
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")
