"""
Router — dispatches a ClassifierOutput to the correct agent.

portfolio_health runs through the orchestrator pipeline:
  portfolio_health_agent → risk_agent → growth_agent

All other agents return a structured stub response.
The router never crashes — unknown agents fall through to the stub.
"""
from __future__ import annotations

from typing import Any, Dict

from src.models import ClassifierOutput
from src.agents import portfolio_health, stub
from src.agents.risk_agent import RiskAgent
from src.agents.growth_agent import GrowthAgent
from src.orchestrator import run_pipeline


class _PortfolioHealthAgent:
    """Thin wrapper so portfolio_health.run fits the agent.run(context) interface."""
    def __init__(self, llm: Any = None):
        self._llm = llm

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        result = portfolio_health.run(context["portfolio"], llm=self._llm)
        context["portfolio_health"] = result
        return context


def route(
    classification: ClassifierOutput,
    user: Dict[str, Any],
    llm: Any = None,
) -> Dict[str, Any]:
    if classification.agent == "portfolio_health":
        context = {"portfolio": user}
        pipeline = [
            _PortfolioHealthAgent(llm=llm),
            RiskAgent(),
            GrowthAgent(),
        ]
        final_context = run_pipeline(context, pipeline)
        # Merge risk and growth into the portfolio health output
        result = final_context["portfolio_health"]
        result["risk"] = final_context.get("risk", [])
        result["growth"] = final_context.get("growth", "")
        return result

    return stub.run(classification)
