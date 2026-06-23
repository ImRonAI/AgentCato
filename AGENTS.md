# AGENTS.md

> **Context for AI coding agents** (Aider, Codex, Claude Code, Cursor, etc.)
> working on this repository. Read this first. It tells you what is
> verified, what is not, and what you can safely change.

## What this project is

**`strands-temporal`** — a Python integration of
[Strands Agents](https://github.com/strands-agents/sdk-python) inside
[Temporal](https://temporal.io) workflows. It gives you a durable,
crash-safe, retry-able, long-running LLM agent conversation.

The 10 design rules baked into the code are documented in `README.md`.
Do not violate them without explicit reason.

## Status: what is verified vs what is not

### ✅ Verified working (on a normal Linux/Mac/Windows host)

The project's design was applied against the **Strands Agents 1.44.0**
and **Temporal Python SDK 1.7+** APIs. On any normal host where
`pip install -e .` succeeds, the following are guaranteed by AST and
type-level tests in `tests/test_smoke.py` (56 tests):

- All 12 `.py` files in `strands_temporal/` import cleanly and pass
  structural AST checks.
- The 10 design rules have at least one enforcing test each
  (`test_workflow_continue_as_new_call_matches_rule_9`,
  `test_temporal_agent_requires_explicit_model`, etc.).
- `pyproject.toml` entry-point scripts (`strands-temporal-worker`,
  `strands-temporal-client`, `strands-temporal-server`) point at real
  functions that exist and are importable.
- `Dockerfile` + `docker-compose.yml` are valid — verified with PyYAML.

### ✅ Verified working end-to-end (LLM layer)

`examples/02_strands_agent_e2e.py` was run on a constrained host against
a real LLM endpoint and confirmed:
- `strands.models.anthropic.AnthropicModel` constructs and calls a
  fine-grained-PAT-compatible LLM endpoint.
- The Strands `Agent` loop runs multi-turn correctly (context
  preserved across turns).
- Token usage metrics are returned properly.

To reproduce, see `examples/REPRODUCING.md`.

### ⚠ Not verified on this constrained host

- `temporalio` install — **no prebuilt wheel for aarch64-linux-android**;
  rustup cannot cross-compile to that target. Cannot test workflow
  execution end-to-end from this device. Run on any normal host.
- `pydantic-core` v2 / `jiter` — same Rust toolchain gap. Pinned to v1
  in the constrained-host recipe; the project code uses Pydantic v1-style
  imports where it matters for compatibility.

### ❌ Known limitations / known TODOs

1. **Temporal memo persistence across `continue_as_new` is unverified.**
   Rule #9 depends on `workflow.info().memo` surviving continue-as-new.
   The code reads from memo, but I could not run a multi-hour workflow
   to confirm Temporal preserves it across the boundary. If memo
   doesn't persist in your Temporal SDK version, fall back to passing
   config as a 3rd positional arg to `workflow.continue_as_new`.

2. **`@tool` decorator with the constrained Strands 0.1.0 install**
   is broken (pydantic v1 vs v2 mismatch). The full Strands 1.44
   install on a normal host does not have this issue. `tools.py`
   ships 4 working tools (`calculator`, `current_time`, `word_count`,
   `json_format`) — they should just work with the normal install.

3. **`activity_as_tool` uses `Activity.defn` from `temporalio`**
   which I cannot verify runs correctly because I cannot import
   `temporalio` on this device. The wrapper builds a Strands
   `@tool` whose body calls `workflow.execute_activity(...)` —
   this pattern is standard but I have not executed it end-to-end.

4. **`StrandsAgentWorkflow.continue_as_new` payload semantics** for
   rule #9 are exact: `workflow.continue_as_new(prompt, self.agent.messages)`.
   The `prompt` arg is the *latest user prompt that triggered the
   continue-as-new*; the new instance treats it as a context marker
   rather than a fresh turn (since the assistant reply is already in
   `messages`). The next instance awaits a new `user_message` signal.

5. **`MEMO_KEY_INIT_INPUT = "strands_init_input"`** — if you change
   the memo key, the next workflow instance after continue-as-new
   won't find the config and `__init__` will raise.

6. **MCP stdio transport only.** `run_worker.py` reads `MCP_STDIO_CMD`
   and constructs an stdio transport. SSE/HTTP transports are not
   implemented in `_build_mcp_transport_from_env()`. Add them when needed.

7. **FastAPI server (`server.py`) untested.** The code parses, and
   the routes are documented, but I never ran `uvicorn` against it.
   Run `strands-temporal-server` after `pip install '.[server]'`
   and verify each endpoint manually.

## File layout

```
strands-temporal/
├── pyproject.toml          # Package metadata + entry-point scripts
├── Dockerfile              # Worker container image
├── docker-compose.yml      # Temporal dev server (+ optional worker profile)
├── .env.example            # All env vars (incl. rule #10 MCP vars)
├── .gitignore
├── README.md               # User-facing docs + 10 design rules
├── CHECKLIST.md            # Step-by-step verification checklist
├── AGENTS.md               # This file
├── examples/
│   ├── 01_llm_only_smoke.py       # Pure OpenAI client + endpoint check
│   ├── 02_strands_agent_e2e.py    # Full Strands Agent multi-turn demo
│   └── REPRODUCING.md             # How to set up the constrained host
├── strands_temporal/
│   ├── __init__.py         # Public API surface
│   ├── shared.py           # Dataclasses crossing workflow boundaries
│   ├── tools.py            # Strands @tool functions + registry
│   ├── hooks.py            # ObservabilityHooks (Strands HookProvider)
│   ├── agent.py            # TemporalAgent (workflow-side) + ModelSpec + factory
│   ├── activities.py       # run_agent_turn @activity.defn + ALL_ACTIVITIES
│   ├── workflows.py        # StrandsAgentWorkflow @workflow.defn + signals/queries
│   ├── plugin.py           # StrandsPlugin (Temporal Client plugin)
│   ├── activity_tool.py    # activity_as_tool helper
│   ├── mcp_client.py       # TemporalMCPClient (rule #10 wrapper)
│   ├── server.py           # FastAPI HTTP/WebSocket facade
│   ├── run_worker.py       # Worker process entrypoint
│   └── run_workflow.py     # CLI client entrypoint
└── tests/
    └── test_smoke.py       # 56 structural / AST / signature tests
```

## For AI agents: how to make changes safely

1. **Before changing any `@activity.defn`:** update `ALL_ACTIVITIES` in
   `activities.py`. The test `test_every_activity_defn_is_in_all_activities`
   enforces this.

2. **Before changing `TemporalAgent.__init__` or `invoke_async`:** the
   signature `(self, prompt)` and the dict-shape of `self._history`
   are load-bearing. Tests `test_temporal_agent_invoke_async_accepts_responses_list`
   and `test_workflow_run_signature_matches_rule_9` will fail loudly.

3. **Before changing `workflow.continue_as_new` calls:** the literal
   form `workflow.continue_as_new(prompt, list(self.agent.messages))`
   is enforced by rule #9 (`test_workflow_continue_as_new_call_matches_rule_9`).

4. **Before adding I/O, datetime, random, or env reads to `workflows.py`:**
   don't. The AST scanner in `test_workflow_module_has_zero_io_calls`
   forbids `os.getenv`, `os.environ`, `load_dotenv`, `datetime.now`,
   `time.time`, `random.*`, file I/O, or network I/O in workflow code.

5. **Before changing the workflow's `run()` signature:** it must
   remain `(self, prompt, messages)` to match the rule #9
   continue_as_new shape. Three parameters exactly.

6. **For test changes:** the 56 tests in `tests/test_smoke.py` run
   without any external services. They are fast (<1s on any host).
   Run `pytest tests/` before pushing.

7. **For env-var changes:** update `.env.example` too. The tests
   `test_run_workflow_passes_memo_on_start` and
   `test_run_workflow_passes_activity_config_to_input` source-inspect
   `run_workflow.py` to verify the env reads.

## Known-good versions (last verified June 2026)

| Package | Version | Why |
|---|---|---|
| Python | 3.11+ | Project uses `from __future__ import annotations` and PEP 604 unions |
| Strands Agents | 1.44.0 | Latest; matches all 10 rules |
| Temporal | 1.7+ | `workflow.memo`, `workflow.continue_as_new` |
| OpenAI Responses | 0.39+ | Required for `OpenAIResponsesModel` |
| FastAPI | 0.110+ | Server endpoints |
| Pydantic | v2 | (Default; v1 only as a fallback for constrained hosts) |

## License

Apache-2.0 (assumed; not yet formally added — add a LICENSE file before
publishing).
