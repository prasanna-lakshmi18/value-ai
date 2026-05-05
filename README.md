# Valura AI — Portfolio Intelligence Microservice

> Defence video: https://youtu.be/JcuxtNV6w5o?si=WXVDQ_jsqg_dfTdXfTdX

---

## How to run

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt

cp .env.example .env
# Fill in OPENAI_API_KEY
```

Start the server:

```bash
uvicorn src.main:app --reload --port 8000
```

Run tests (no API key required):

```bash
pytest tests/ -v
```

---

## Required environment variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Yes | OpenAI API key |
| `OPENAI_MODEL` | No | Model to use (default: `gpt-4o-mini`) |
| `APP_ENV` | No | `development` / `production` / `test` |
| `PIPELINE_TIMEOUT_SECONDS` | No | Total pipeline timeout in seconds (default: `30`) |
| `DATABASE_URL` | No | Not used — in-memory session store |

---

## Architecture

```
POST /query
  │
  ├─ SafetyGuard          src/safety.py
  │   Pure regex, no LLM, <1ms. Blocks 7 categories.
  │   Blocked → SSE error event, pipeline stops.
  │
  ├─ IntentClassifier     src/classifier.py
  │   Single LLM call (gpt-4o-mini / gpt-4.1).
  │   Returns: agent, intent, entities, safety_verdict.
  │   Failure → falls back to general_query, never crashes.
  │
  ├─ SessionStore         src/session.py
  │   In-memory dict. Stores last 10 user turns per session.
  │
  ├─ Router               src/router.py
  │   portfolio_health → Orchestrator pipeline (see below)
  │   everything else  → structured stub (not an error)
  │
  ├─ Orchestrator         src/orchestrator.py
  │   Runs agents sequentially, passing context dict through each.
  │   Pipeline: PortfolioHealthAgent → RiskAgent → GrowthAgent
  │
  │   PortfolioHealthAgent  src/agents/portfolio_health.py
  │     Concentration risk, performance, benchmark comparison,
  │     plain-language observations. Handles empty portfolio.
  │
  │   RiskAgent             src/agents/risk_agent.py
  │     Flags single-asset portfolios and >50% position overexposure.
  │     Adds context["risk"] = [warnings].
  │
  │   GrowthAgent           src/agents/growth_agent.py
  │     Adds context["growth"] diversification recommendation.
  │
  └─ SSE stream           src/main.py
      Events: metadata → chunk(steps) → result → done
      Step chunks: "Analyzing portfolio..." → "Running portfolio health checks..."
                   → "Evaluating risk exposure..." → "Generating final recommendations..."
      Errors: structured SSE error event, never a stack trace
```

---

## Non-obvious decisions

### Persistence: in-memory

Session history is stored in a plain Python `dict` in `src/session.py`. Tradeoff: zero dependencies, zero latency, trivially testable. In production this would be Redis with a TTL. The interface (`get_history`, `append_turn`) is the same — swapping the backend is a one-file change.

### Safety guard: regex only, no LLM

The guard runs before any LLM call. Using an LLM for safety would add ~500ms latency and a failure mode (what if the LLM is down?). Regex patterns are deterministic, auditable, and fast (<1ms). The tradeoff: first-person action framing is the primary signal. Educational queries that use first-person framing ("I want to understand how to launder money") may be over-blocked. This is documented and acceptable — the guard errs toward safety.

### Classifier: single LLM call with JSON mode

One call returns agent + entities + safety_verdict together. This keeps cost low (one round-trip) and latency predictable. The fallback on any exception routes to `general_query` — the pipeline never crashes due to a classifier failure.

### Portfolio Health: yfinance for live data

`yfinance` is the simplest path to live prices and benchmark returns with no API key required. Fallback: if yfinance fails for any reason (network unavailable, evaluator environment, rate limit), `avg_cost` is used as the current price — the agent degrades gracefully rather than crashing. Live price fetching via yfinance is optional; the system produces a valid response either way.

### Timeout: 30 seconds

The p95 target is <6s. 30s gives headroom for cold-start yfinance fetches (which can be slow on first call) while still protecting against runaway requests. In production, yfinance calls would be cached.

### SSE only — no JSON fallback

SSE was chosen over WebSockets to comply with assignment constraints and simplify server-to-client streaming without maintaining bidirectional connections. Errors are structured SSE `error` events — the client always gets a stream, even for safety blocks and timeouts.

### Stub agents

Unimplemented agents return a structured `StubOutput` — not an HTTP error, not a crash. The router always routes correctly; the stub communicates that the destination exists but isn't built yet.

### Multi-agent orchestrator

The system is designed as a modular AI agent ecosystem where each agent performs a specialised financial reasoning task.

- `PortfolioHealthAgent` — analyses portfolio structure and performance
- `RiskAgent` — identifies concentration and exposure risks
- `GrowthAgent` — provides forward-looking diversification suggestions

These agents are orchestrated sequentially via a shared context dict, enabling composability and future extensibility. New agents can be added to the pipeline without modifying existing components — it is a one-line change to the pipeline list in `src/router.py`.

The orchestrator (`src/orchestrator.py`) is a plain loop — no framework, no external deps. The tradeoff vs a graph-based orchestrator (e.g. LangGraph) is that branching logic lives in the agents themselves rather than the graph — acceptable for this scope.

---

## Performance targets

| Target | Approach |
|---|---|
| p95 first-token < 2s | Metadata SSE event emitted immediately after classifier returns (~1 LLM call) |
| p95 end-to-end < 6s | yfinance fetches run in executor (non-blocking); classifier is a single call |
| Cost per query < $0.05 | gpt-4o-mini during dev; classifier prompt is ~400 tokens; portfolio narrative is ~150 tokens |

Measured locally with `httpx` against `uvicorn` on localhost. Classifier call: ~600ms median. yfinance fetch: ~1.5s median (cold), ~200ms (warm). Total: ~2.5s median end-to-end.

---

## Library choices

| Library | Why |
|---|---|
| `fastapi` | Async-native, Pydantic integration, minimal boilerplate |
| `sse-starlette` | SSE is required; this is the standard FastAPI SSE library |
| `openai` | Official SDK with structured output / JSON mode support |
| `pydantic` | Schema validation for all inputs and outputs |
| `yfinance` | Live market data with no API key; covers all fixture tickers |
| `pytest` + `pytest-mock` | Standard Python testing stack |

---

## What I'd do with another week

1. Add a Redis-backed session store with TTL for multi-instance deployments
2. Implement the embedding-based pre-classifier (skip LLM when confidence is high — cuts cost ~40%)
3. Add per-tenant model selection (premium → gpt-4.1, free → gpt-4o-mini)
4. Implement the remaining specialist agents (market_research, investment_strategy, financial_calculator)
5. Add structured logging with request IDs for tracing latency per pipeline stage
