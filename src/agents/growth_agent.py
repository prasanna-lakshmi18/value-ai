"""Growth Agent — adds long-term growth guidance to context."""
from __future__ import annotations

from typing import Any, Dict


class GrowthAgent:
    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        context["growth"] = "Consider diversification for long-term growth"
        return context
