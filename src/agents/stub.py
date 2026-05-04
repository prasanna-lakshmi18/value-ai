"""Stub agent — returned for all agents not yet implemented."""
from __future__ import annotations

from typing import Any, Dict
from src.models import ClassifierOutput, StubOutput


def run(classification: ClassifierOutput) -> Dict[str, Any]:
    return StubOutput(
        agent=classification.agent,
        intent=classification.intent,
        entities=classification.entities,
        message=(
            f"The '{classification.agent}' agent is not yet implemented in this build. "
            f"Your query was correctly classified and would be handled here in the full system."
        ),
    ).model_dump()
