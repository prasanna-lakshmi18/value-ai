"""Shared Pydantic schemas used across safety, classifier, agents, and HTTP layer."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------

class SafetyVerdict(BaseModel):
    blocked: bool
    category: Optional[str] = None
    message: Optional[str] = None


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class ClassifierOutput(BaseModel):
    agent: str
    intent: str
    entities: Dict[str, Any] = Field(default_factory=dict)
    safety_verdict: str = "pass"  # informational only


# ---------------------------------------------------------------------------
# Portfolio Health Agent
# ---------------------------------------------------------------------------

class ConcentrationRisk(BaseModel):
    top_position_pct: float
    top_3_positions_pct: float
    flag: str  # "low" | "medium" | "high"


class Performance(BaseModel):
    total_return_pct: float
    annualized_return_pct: float


class BenchmarkComparison(BaseModel):
    benchmark: str
    portfolio_return_pct: float
    benchmark_return_pct: float
    alpha_pct: float


class Observation(BaseModel):
    severity: str  # "info" | "warning" | "critical"
    text: str


class PortfolioHealthOutput(BaseModel):
    concentration_risk: Optional[ConcentrationRisk] = None
    performance: Optional[Performance] = None
    benchmark_comparison: Optional[BenchmarkComparison] = None
    observations: List[Observation] = Field(default_factory=list)
    disclaimer: str
    narrative: str = ""


# ---------------------------------------------------------------------------
# Stub agent
# ---------------------------------------------------------------------------

class StubOutput(BaseModel):
    agent: str
    intent: str
    entities: Dict[str, Any]
    message: str


# ---------------------------------------------------------------------------
# HTTP request / response
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str
    user_id: str
    session_id: Optional[str] = None
    portfolio: Optional[Dict[str, Any]] = None
