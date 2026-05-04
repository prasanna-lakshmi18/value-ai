from __future__ import annotations

import logging
import os
import asyncio
from typing import AsyncGenerator, Any, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from src.models import QueryRequest
from src.safety import check as safety_check
from src.classifier import classify
from src import session as session_store
from src.router import route


logger = logging.getLogger(__name__)

app = FastAPI(title="Valura AI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

_PIPELINE_TIMEOUT = int(os.getenv("PIPELINE_TIMEOUT_SECONDS", "30"))


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/query")
async def query_endpoint(request: QueryRequest):
    return EventSourceResponse(
        _pipeline(request),
        media_type="text/event-stream"
    )


# ============================
# PIPELINE
# ============================

async def _pipeline(request: QueryRequest) -> AsyncGenerator[Dict, None]:
    try:
        async for event in _run_pipeline(request):
            yield event

    except asyncio.TimeoutError:
        yield _error_event(
            "pipeline_timeout",
            f"Request exceeded {_PIPELINE_TIMEOUT}s timeout."
        )

    except Exception:
        logger.exception("Unhandled pipeline error")
        yield _error_event(
            "internal_error",
            "An unexpected error occurred. Please try again."
        )

    finally:
        yield _done_event()
# ---------------------------
# MOCK PORTFOLIO 
# ---------------------------
def get_mock_portfolio(user_id: str):
    if user_id == "user_006":
        return {
            "user_id": "user_006",
            "positions": [
                {
                    "ticker": "AAPL",
                    "quantity": 10,
                    "avg_cost": 150,
                    "currency": "USD",
                    "purchased_at": "2023-01-01"
                },
                {
                    "ticker": "NVDA",
                    "quantity": 20,
                    "avg_cost": 400,
                    "currency": "USD",
                    "purchased_at": "2023-02-01"
                },
                {
                    "ticker": "TSLA",
                    "quantity": 5,
                    "avg_cost": 700,
                    "currency": "USD",
                    "purchased_at": "2023-03-01"
                }
            ],
            "base_currency": "USD",
            "risk_profile": "moderate",
            "age": 30,
            "preferences": {
                "preferred_benchmark": "S&P 500"
            }
        }

    return {"user_id": user_id, "positions": []}


async def _run_pipeline(request: QueryRequest) -> AsyncGenerator[Dict, None]:
    query = request.query.strip()
    session_id = request.session_id or f"anon_{request.user_id}"
    user = request.portfolio or get_mock_portfolio(request.user_id)

    # ------------------------
    # 1. Safety guard
    # ------------------------
    verdict = safety_check(query)
    if verdict.blocked:
        yield _error_event("safety_block", verdict.message)
        return

    # ------------------------
    # 2. Session history
    # ------------------------
    history = session_store.get_history(session_id)

    # ------------------------
    # 3. Classifier (LLM)
    # ------------------------
    classification = await asyncio.get_event_loop().run_in_executor(
        None, lambda: classify(query, history=history)
    )

    yield _sse("metadata", {
        "agent": classification.agent,
        "intent": classification.intent,
        "entities": classification.entities,
        "safety_verdict": classification.safety_verdict,
    })

    session_store.append_turn(session_id, query)

    # ------------------------
    # 4. Streaming steps
    # ------------------------
    steps = [
        "Analyzing portfolio...",
        "Running portfolio health checks...",
        "Evaluating risk exposure...",
        "Generating final recommendations..."
    ]

    for step in steps:
        yield _sse("chunk", {"text": step})
        await asyncio.sleep(0)  # yield control

    # ------------------------
    # 5. Route to agent
    # ------------------------
    result = await asyncio.get_event_loop().run_in_executor(
        None, lambda: route(classification, user)
    )

    # ------------------------
    # 6. Final result
    # ------------------------
    yield _sse("result", result)


# ============================
# SSE HELPERS (CRITICAL FIX)
# ============================

def _sse(event: str, data: Any) -> Dict:
    return {
        "event": event,
        "data": data  
    }


def _error_event(error_type: str, message: str) -> Dict:
    return _sse("error", {
        "type": error_type,
        "message": message
    })


def _done_event() -> Dict:
    return _sse("done", {
        "status": "complete"
    })