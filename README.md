# expenso-assistant

Standalone Assistant service for [Expenso](https://github.com/arunjoyt/expenso).
Runs the LangGraph agent and the FastMCP external-connector adapter in one
uvicorn process, alongside (not inside) the Frappe bench.

Design: `docs/adr/0008-in-app-assistant-architecture.md` in the `expenso` repo.
Streaks are tracked as issues **in the `expenso` repo** (P6-S3, P6-S5, P6-S7,
P7-S1, P7-S2).

## What it does

Live in production. The agent reads and writes real Expense and Income records
in the Expenso ledger.

- **Approval before every write.** Each proposed write pauses the run and shows
  a confirm card. The Member approves, edits, or rejects it.
- **Receipts.** A receipt photo in chat becomes a proposed Expense in the
  confirm card. The image is not stored.
- **Proactive Insights.** Scheduled read-only runs post budget-drift and
  monthly-summary messages into the thread.
- **Bounded runs.** A run stops on a wall-clock deadline, a recursion limit, or
  a tool-call cap. Each stop has its own error code.
- **Recovery.** A failed turn rolls the thread back to its state before the
  turn. Checkpoints are saved before the next step starts, so a crash during a
  resume cannot repeat a committed write.
- **Resilience.** Transient tool errors are retried, an optional fallback model
  takes over when the main model keeps failing, and the service reconnects
  after a Postgres restart.
- **Cost control.** A daily token cap per Member, and older tool results are
  cleared from the context.
- **Tracing.** Every run is traced in LangSmith (receipt images masked).
- **One tool layer.** `tools.py` backs both the in-app agent and the MCP
  connector for a Member's own Claude or ChatGPT.

The agent uses stock LangChain v1 middleware. The reasons are in ADR 0010
(`create_agent`) and ADR 0009 (Agents SDK, not chosen) in the `expenso` repo.

## Status

| Streak | State |
|--------|-------|
| P6-S3 — scaffold + `tools.py` + FastMCP adapter + PKCE auth | done |
| P6-S5 — LangGraph agent (reads) + SSE/`/resume` + tracing (LangSmith since ADR 0011) | done |
| P6-S7 — agent writes + confirm-card flow + concurrency guard | done |
| P7-S1 — receipts (multimodal, no image storage) | done |
| P7-S2 — proactive Insights (scheduled read-only runs) | done |

## Layout

```
src/expenso_assistant/
  config.py         settings + the coupled model/pricing constant + run bounds
  frappe_client.py  thin async Frappe REST client, bearer passthrough
  tools.py          the ONE tool definition (reads + writes) — both consumers bind here
  auth.py           resource-server auth: token introspection, OAuth proxy (PKCE),
                    resolve_member() + the FastAPI dependency + thread-id derivation
  mcp_server.py     FastMCP adapter — registers tools.py, SEP-2322 confirm on writes, MCP_ENABLED-gated
  agent/
    graph.py        create_agent + stock middleware (ADR 0010): cap, history editing, HITL confirm card
    middleware.py   the one custom middleware: prompt, receipt image, proactive instruction
    describe.py     confirm-card text per proposed write (from → to where the row was read)
    state.py        checkpointed state + per-run RunContext
    model.py        build_model() — the one place OpenAI is named
    prompt.py       system prompt, today's date filled in per run
    observability.py LangSmith tracer + image masking + daily token cap
    session.py      one chat turn: drive the graph, emit SSE, roll back on failure
  api/main.py       FastAPI: /health, /chat (SSE), /resume, /history, /mcp mount
```

## Develop

```bash
uv sync --extra dev
uv run pytest          # no Postgres / OpenAI / LangSmith needed — all faked
uv run ruff check .

# run the service against a local Frappe bench
cp .env.example .env   # set FRAPPE_URL etc.
uv run --env-file .env uvicorn expenso_assistant.api.main:app --reload --port 8080
```

## Deploy

`git pull && docker compose up -d --build` on the VPS. The `app` container runs
the checkpointer's `setup()` (Postgres DDL) on startup, so `assistant` must
exist in Postgres first (the compose `init-multiple-dbs.sh` handles it). `/health`
must be green before the in-app Assistant is switched on. Full runbook,
host-capacity notes and the verification checklist live in `docs/DEPLOYMENT.md`
in the `expenso` repo.
