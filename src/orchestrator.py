"""
Orchestrator — runs a list of agents sequentially, passing context through each.
No external dependencies. Context is a plain dict.
"""
from __future__ import annotations

from typing import Any, Dict, List


def run_pipeline(context: Dict[str, Any], agents: List[Any]) -> Dict[str, Any]:
    for agent in agents:
        context = agent.run(context)
    return context
