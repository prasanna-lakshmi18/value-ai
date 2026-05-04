"""
In-memory session store for conversation history.

Tradeoff: in-memory is sufficient for the demo — zero dependencies, zero
latency, trivially testable. In production this would be Redis or Postgres
with a TTL. The interface is the same; swap the backend without touching
the classifier or HTTP layer.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

# session_id → list of user turn strings (oldest first)
_store: Dict[str, List[str]] = defaultdict(list)


def get_history(session_id: str) -> List[str]:
    return list(_store[session_id])


def append_turn(session_id: str, user_turn: str) -> None:
    _store[session_id].append(user_turn)
    # Keep last 10 turns to bound prompt size and cost
    if len(_store[session_id]) > 10:
        _store[session_id] = _store[session_id][-10:]


def clear(session_id: str) -> None:
    _store.pop(session_id, None)
