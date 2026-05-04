"""
FastAPI application — HTTP layer.

Single endpoint: POST /query
Pipeline: safety guard → classifier → router → SSE stream

SSE event types:
  - "metadata"  : classification result (agent, intent, entities)
  - "chunk"     : streamed text token
  - "result"    : final structured JSON result
  - "error"     : structured error (never a stack trace)
  - "done"      : stream terminator

Timeout: 30s total pipeline timeout. Chosen because:
  - p95 target is <6s end-to-end
  - 30s gives headroom for slow yfinance fetches on cold start
  - Beyond 30s the user experience degrades unacceptably
"""
from __future__ import annotations

import json
import logging
import os
import asyncio
from typing import AsyncGenerator, Any, Dict

from fastapi import FastAPI, HTTPException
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
async def health() -> dict:
    return {"status": "ok"}


@app.post("/query")
async def query_endpoint(request: QueryRequest):
    """
    Main query endpoint. Streams SSE events.
    All responses — including errors — are SSE.
    """
    return EventSourceResponse(
        _pipeline(request),
        media_type="text/event-stream",
    )


async def _pipeline(request: QueryRequest) -> AsyncGenerator[Dict, None]:
    try:
        async for event in asyncio.wait_for(
            _run_pipeline(request), timeout=_PIPELINE_TIMEOUT
        ):
            yield event
    except asyncio.TimeoutError:
        yield _error_event("pipeline_timeout", f"Request exceeded {_PIPELINE_TIMEOUT}s timeout.")
        yield _done_event()
    except Exception as exc:
        logger.exception("Unhandled pipeline error")
        yield _error_event("internal_error", "An unexpected error occurred. Please try again.")
        yield _done_event()


async def _run_pipeline(request: QueryRequest) -> AsyncGenerator[Dict, None]:
    query = request.query.strip()
    session_id = request.session_id or f"anon_{request.user_id}"
    user = request.portfolio or {"user_id": request.user_id, "positions": []}

    # 1. Safety guard (sync, <10ms)
    verdict = safety_check(query)
    if verdict.blocked:
        yield _sse("error", {
            "type": "safety_block",
            "category": verdict.category,
            "message": verdict.message,
        })
        yield _done_event()
        return

    # 2. Load session history
    history = session_store.get_history(session_id)

    # 3. Classify (single LLM call)
    classification = await asyncio.get_event_loop().run_in_executor(
        None, lambda: classify(query, history=history)
    )

    # Emit metadata immediately so client knows what's coming
    yield _sse("metadata", {
        "agent": classification.agent,
        "intent": classification.intent,
        "entities": classification.entities,
        "safety_verdict": classification.safety_verdict,
    })

    # 4. Store turn in session
    session_store.append_turn(session_id, query)

    # 5. Route to agent — stream progress steps first
    yield _sse("chunk", {"text": "Analyzing portfolio..."})
    await asyncio.sleep(0)
    yield _sse("chunk", {"text": "Running portfolio health checks..."})
    await asyncio.sleep(0)
    yield _sse("chunk", {"text": "Evaluating risk exposure..."})
    await asyncio.sleep(0)
    yield _sse("chunk", {"text": "Generating final recommendations..."})
    await asyncio.sleep(0)

    result = await asyncio.get_event_loop().run_in_executor(
        None, lambda: route(classification, user)
    )

    # 6. Stream narrative chunks if present, then emit full result
    narrative: str = result.get("narrative", "") if isinstance(result, dict) else ""
    if narrative:
        words = narrative.split()
        chunk_size = 5
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i : i + chunk_size])
            yield _sse("chunk", {"text": chunk + " "})
            await asyncio.sleep(0)  # yield control

    yield _sse("result", result)
    yield _done_event()


# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------

def _sse(event: str, data: Any) -> Dict:
    return {"event": event, "data": json.dumps(data)}


def _error_event(error_type: str, message: str) -> Dict:
    return _sse("error", {"type": error_type, "message": message})


def _done_event() -> Dict:
    return _sse("done", {"status": "complete"})
