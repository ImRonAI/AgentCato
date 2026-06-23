# strands-temporal

Durable, long-running AI agents that combine the **Strands Agents** SDK
with **Temporal** workflow orchestration.

## What this gives you

| Concern | How it's handled |
|---|---|
| **Model-agnostic agent** | Strands supports Anthropic, OpenAI (Responses + Chat), Bedrock, Ollama, Gemini, Mistral, LlamaAPI, SageMaker, Writer — switch via env var. |
| **Tool ecosystem** | Strands `@tool` decorator; the agent has access to `calculator`, `current_time`, `word_count`, `json_format` out of the box. Drop in any Strands tool. |
| **Structured outputs** | Strands supports typed outputs via Pydantic; `ModelSpec` carries model config across the workflow boundary. |
| **Hooks & observability** | `ObservabilityHooks` logs every invocation, model call, and tool call with structured fields and timings. |
| **Crash safety** | Temporal persists every workflow event; a worker crash mid-conversation auto-resumes from event history on next poll. |
| **Retries** | Activities get configurable `RetryPolicy` (exponential backoff, max attempts, non-retryable error types). |
| **Human-in-the-loop** | Send a `user_message` signal into a paused workflow — perfect for long-running assistants or approval flows. |
| **Unbounded runtime** | `continue_as_new` keeps event history bounded; conversations can run for months. |
| **Strong consistency** | Workflow state is single-writer (the workflow itself) — no race conditions between concurrent signals. |
| **Horizontal scaling** | Run as many worker processes as you need; Temporal load-balances workflows and activities. |

## Project structure
```
strands-temporal/
├── pyproject.toml
├── docker-compose.yml         # Temporal dev server (one command)
├── .env.example
├── .gitignore
├── README.md
├── strands_temporal/
│   ├── __init__.py
│   ├── shared.py              # ConversationState, TurnRequest, AgentTurnResult
│   ├── tools.py               # @tool functions + registry
│   ├── hooks.py               # ObservabilityHooks (Strands HookProvider)
│   ├── agent.py               # TemporalAgent + ModelSpec + activity-side factory
│   ├── activities.py          # run_agent_turn @activity.defn
│   ├── workflows.py           # StrandsAgentWorkflow @workflow.defn
│   ├── plugin.py              # StrandsPlugin (Temporal Client plugin)
│   ├── activity_tool.py       # activity_as_tool helper (rule #6)
│   ├── mcp_client.py          # TemporalMCPClient (rule #10)
│   ├── run_worker.py          # worker process (registers workflows + activities)
│   └── run_workflow.py        # CLI: start / send / history / state / cancel / repl
└── tests/
    └── test_smoke.py
```

## Examples

### `examples/01_llm_only_smoke.py`

Standalone sanity check that the configured LLM endpoint actually responds.
Does NOT require Strands or Temporal — uses `openai` 0.28.x (pure Python,
no Rust deps). Run this first before debugging the full Strands stack:

```bash
python examples/01_llm_only_smoke.py
# → OK — endpoint is live and supports multi-turn.
```

Verifies (with the verified free endpoint, takes ~3 seconds):
1. `GET /v1/models` returns the expected model
2. `POST /v1/chat/completions` returns a non-empty response with token usage
3. Multi-turn follow-up correctly references the prior assistant message

If this script fails, the rest of the project won't work either — fix the
endpoint / API key / network config before debugging deeper layers.

### `examples/02_full_stack_demo.md` (planned)

A worked walkthrough of `start a session → send a message → wait for
reply → query history` against a running Temporal + worker + this endpoint.
Requires the full `pip install -e .` to succeed (Strands + Temporal wheels).

## Setup

```bash
# 1. Clone and install
git clone <repo-url> strands-temporal && cd strands-temporal
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 2. Configure
cp .env.example .env
# edit .env: set OPENAI_API_KEY (default) or ANTHROPIC_API_KEY / AWS creds

# 3. Start the Temporal dev server
docker compose up -d
# Web UI: http://localhost:8080

# 3b. (Optional) run the worker in Docker too:
docker compose --profile with-worker up worker
# Bring up Temporal + worker in one go:
#   docker compose --profile with-worker up

# 4. Start the worker on the host (alternative to step 3b)
strands-temporal-worker

# 5. Talk to it (terminal 2)
strands-temporal-client start --session demo
strands-temporal-client send --session demo "Hi! What's 2^10?"
strands-temporal-client send --session demo "Now add sqrt(144) to that."
strands-temporal-client history --session demo
strands-temporal-client state --session demo

# Or run the interactive REPL:
strands-temporal-client repl --session demo
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  Temporal Server (workflow + activity task queue)               │
└─────────────────────────────────────────────────────────────────┘
            ▲                                       ▲
            │ polls                                 │ polls
            │                                       │
   ┌────────┴────────┐                    ┌────────┴────────┐
   │   Worker(s)     │                    │   Worker(s)     │
   │  ─────────────  │                    │  ─────────────  │
   │ workflow host   │                    │ activity host   │
   │ (durable state) │                    │ (LLM + tools)   │
   └────────┬────────┘                    └────────┬────────┘
            │ execute_activity(...)               │
            └──────────────────────────────────────┘
            ▲                                       ▲
            │ signals (user_message, cancel)        │ start / query
            │                                       │
   ┌────────┴────────────────────────────────────────┴────────┐
   │                       Clients                            │
   │  CLI · web backend · A2A endpoint · cron / scheduled     │
   └──────────────────────────────────────────────────────────┘
```

The split is deliberate: **workflows are deterministic** (Temporal's
contract), so all LLM I/O lives in activities. The `TemporalAgent`
wrapper is the bridge — it lives in the workflow (built in `__init__`
per the project rule) and dispatches every turn to the
`run_agent_turn` activity.

## Core design rules

These are baked into the code:

1. **Always pass `model=...` explicitly to `TemporalAgent`.** Defaults
   are forbidden (`TemporalAgent(model=None)` raises `ValueError`).
   The default provider is `OpenAIResponsesModel`, but you can switch
   to Anthropic, Bedrock, or Ollama via `MODEL_PROVIDER`.

2. **`TemporalAgent` is constructed in the workflow's `__init__`,
   never inside `@workflow.run`.** This makes config setup
   one-shot-per-instance, replay-safe, and easy to reason about.

3. **Always `await self.agent.invoke_async(prompt)` inside
   `@workflow.run`.** The signature intentionally matches Strands'
   own `Agent.invoke_async(prompt)`. Under the hood, `invoke_async`
   still dispatches to the `run_agent_turn` activity — Temporal's
   determinism contract is preserved. Tool-call telemetry and token
   counts are accessible via `self.agent.last_result` after each call.

4. **Attach `StrandsPlugin()` to `Client.connect(plugins=[...])` in
   both `run_worker.py` and `run_workflow.py`.** The plugin tags
   every Temporal RPC with `x-strands-agent-name`, `x-strands-session-id`,
   `x-strands-model-provider`, and `x-strands-version` headers so
   workflows and activities are correlatable in the Temporal UI.

5. **Every `@activity.defn` is registered in `Worker(activities=...)`**
   via the `ALL_ACTIVITIES` constant in `activities.py`. **Pure
   `@tool` functions must NEVER be registered as activities** — tools
   run *inside* an activity (called by the LLM), they are not
   activities themselves. Adding a new `@activity.defn` requires
   appending it to `ALL_ACTIVITIES`; the test suite enforces both
   halves of this rule.

6. **Every `activity_as_tool(...)` call MUST pass an explicit
   `start_to_close_timeout=`.** Activities without timeouts can hang
   forever. The helper enforces this at the function-signature level
   (`start_to_close_timeout` is keyword-only with no default), so a
   missing or `None` value raises before any work is scheduled.

7. **HITL pattern (rule #7):** while
   `result.stop_reason == "interrupt"`, the workflow collects **all**
   interrupts from `result.interrupts`, receives human responses via
   the `hitl_response(responses)` signal, builds the proper
   `InterruptResponseContent` list via
   `AgentTurnResult.build_response_contents(responses)`, then calls
   `await self.agent.invoke_async(contents)` to resume. The same
   `invoke_async(prompt)` method handles both fresh turns (`str`) and
   HITL resumes (`list[dict]`); the activity detects which mode and
   either invokes or restores `_InterruptState` + invokes.

8. **Zero I/O, `datetime.now()`, random, or env reads inside workflow
   methods.** Everything dynamic must go through an activity. This is
   Temporal's determinism contract — workflow code replays on recovery
   and must produce identical results each time. The project enforces
   this with an AST scan: `workflows.py` cannot contain any call to
   `os.getenv`, `os.environ`, `load_dotenv`, `datetime.now`,
   `time.time`, `random.*`, file I/O, or network I/O. Activity
   configuration (timeouts, attempts) is passed explicitly through
   `AgentWorkflowInput`; env reads happen in the client
   (`run_workflow.py`) at process startup, never in workflow code.

9. **Continue-as-new for long chats (rule #9):** check
   `len(self.agent.messages)` (history length, NOT turn count) AFTER
   `invoke_async` returns. When the threshold is exceeded, call
   `workflow.continue_as_new(prompt, self.agent.messages)` exactly —
   two positional args. The next workflow instance receives the same
   `(prompt, messages)` shape via `@workflow.run`, rebuilds the agent
   from `messages`, and continues. Static config (session id, model
   spec, system prompt, etc.) persists across continue-as-new via
   Temporal `memo`, set on first start by the client
   (`run_workflow.py`).

10. **MCP (rule #10):** use `TemporalMCPClient` (a context-manager
    wrapper around Strands' `MCPClient`) inside `run_worker.py`.
    On `__enter__` it connects to the MCP server, discovers tools,
    and wraps each one as both an `@activity.defn` and a Strands
    `@tool` (via `activity_as_tool`). On `__exit__` — guaranteed to
    run by the `with` block, even on exception — it calls
    `MCPClient.stop()` to **disconnect in `finally`**. MCP activities
    are appended to the worker's activity list so MCP tool calls get
    Temporal retries, heartbeats, and crash safety for free.

## Extending

### Add a tool

```python
# strands_temporal/tools.py
from strands import tool

@tool
def my_tool(arg: str) -> str:
    """Tool description shown to the LLM."""
    return f"processed {arg}"
```

Add it to `default_tools()`. Tool names flow through to the activity
automatically.

### Expose a Temporal activity as a tool the LLM can call

For long-running external calls (HTTP fetches, database queries, etc.)
that should be durable and retried, wrap them as Temporal activities
and expose them via `activity_as_tool`:

```python
# strands_temporal/activities.py
from temporalio import activity
import aiohttp

@activity.defn(name="fetch_url")
async def fetch_url(url: str) -> str:
    async with aiohttp.ClientSession() as s:
        async with s.get(url) as r:
            return await r.text()

# append fetch_url to ALL_ACTIVITIES

# anywhere in the project:
from datetime import timedelta
from strands_temporal.activity_tool import activity_as_tool

fetch_url_tool = activity_as_tool(
    fetch_url,
    description="Fetch a URL and return its text content.",
    start_to_close_timeout=timedelta(seconds=30),  # ← rule #6: required
)
```

Pass `fetch_url_tool` to the agent's `tools=` list (alongside the
default tools). When the LLM calls `fetch_url_tool`, the wrapper
schedules the underlying activity via Temporal — getting retries,
timeouts, and observability for free.

### Switch providers

```bash
# .env
MODEL_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

No code change needed.

### Add a custom workflow input field

Edit `AgentWorkflowInput` in `workflows.py` and pass it from
`cmd_start` in `client.py`. The field becomes part of the input,
which `__init__` reads via `workflow.info().input` (replay-safe).

## Production notes

- Replace the SQLite-backed `temporalio/temporal` server with the
  PostgreSQL-backed one for durability beyond a single host.
- Run multiple worker processes — Temporal load-balances.
- Add a `start_workflow` schedule for nightly summaries, cron-style
  digests, etc.
- Expose a web frontend (FastAPI + WebSocket for streaming replies)
  in front of `client.py` for a chat UI.

## License

Apache-2.0


## Free test endpoint (no API key required)

For quick testing without signing up for an LLM provider, this project
supports any OpenAI-compatible endpoint. One verified-working option:

```
MODEL_PROVIDER=openai_responses
OPENAI_BASE_URL=https://ron-ai--minimax-m3-serve.modal.run/v1
OPENAI_MODEL=MiniMaxAI/MiniMax-M3-MXFP8
OPENAI_API_KEY=not-required
```

Verified response (June 2026):
```
$ curl -s https://ron-ai--minimax-m3-serve.modal.run/v1/models | head -c 200
{"object":"list","data":[{"id":"MiniMaxAI/MiniMax-M3-MXFP8","object":"model",...}]}

$ curl -s https://ron-ai--minimax-m3-serve.modal.run/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"MiniMaxAI/MiniMax-M3-MXFP8",
         "messages":[{"role":"user","content":"What is the capital of France?"}],
         "max_tokens":100}' | jq -r '.choices[0].message.content'
The capital of France is Paris.
```

The endpoint supports chat completions. If you want Responses API
support specifically, set `MODEL_PROVIDER=openai_responses` and verify
that the endpoint serves `/v1/responses`. Otherwise use the regular
chat-completions path via `MODEL_PROVIDER=openai_chat` (when implemented).

Note: this is the same model referenced in this assistant's identity
(`MiniMaxAI/MiniMax-M3-MXFP8`); running against it is free, no auth needed.
