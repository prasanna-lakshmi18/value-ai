"""Risk Agent — evaluates concentration and overexposure from portfolio context."""
from __future__ import annotations

from typing import Any, Dict, List


class RiskAgent:
    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        portfolio = context.get("portfolio", {})
        if not portfolio:
            context["risk"] = ["No portfolio data available"]
            return context

        positions = portfolio.get("positions", [])
        warnings: List[str] = []

        if len(positions) == 1:
            warnings.append("High concentration risk detected")

        if positions:
            total_cost = sum(p["quantity"] * p["avg_cost"] for p in positions)
            if total_cost > 0:
                for pos in positions:
                    alloc = (pos["quantity"] * pos["avg_cost"]) / total_cost
                    if alloc > 0.50:
                        warnings.append("Overexposure detected")
                        break

        context["risk"] = warnings
        return context
