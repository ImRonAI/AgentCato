# Verification Checklist

A concrete, copy-pasteable script for running this project end-to-end on a
normal host (Linux / macOS / Windows with WSL). Run these in order and paste
back any failures — that's the fastest path to making the project real.

## 0. Prerequisites

You need:

- Python ≥ 3.11
- Docker + docker compose
- An LLM API key (OpenAI or Anthropic — Anthropic recommended)
- ~5 minutes

## 1. Clone & install

```bash
git clone <repo-url> strands-temporal && cd strands-temporal
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

**Expected:** `pip install` completes without errors. The `temporalio` wheel
must install successfully. If it doesn't, your platform may need a Rust
toolchain — see https://temporal.io/blog/python-sdk-1-0-release-notes.

## 2. Configure

```bash
cp .env.example .env
# Edit .env: set ANTHROPIC_API_KEY (or OPENAI_API_KEY), MODEL_PROVIDER
```

Minimum viable `.env`:
```
MODEL_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
TEMPORAL_ADDRESS=localhost:7233
LOG_LEVEL=INFO
```

## 3. Start Temporal

```bash
docker compose up -d temporal
```

**Expected:** container stays up. Healthcheck passes within ~30s.

Verify:
```bash
curl -sI http://localhost:8080 | head -1
# → HTTP/1.1 200 OK
```

## 4. Run the tests

```bash
pytest tests/ -v
```

**Expected:** all tests pass. Report:
- Total tests run
- Pass/fail/skip counts
- Any failure tracebacks verbatim

If any test fails, that's the most valuable thing to send me. Tests that
require running against a real Temporal server are intentionally absent —
they live in `tests/test_smoke.py` as structural / import-time checks only.

## 5. Start the worker

```bash
strands-temporal-worker
```

**Expected:** logs show:
- `worker_connecting address=localhost:7233 ...`
- `worker_ready workflows=[StrandsAgentWorkflow] activities=['run_agent_turn']`
- No errors

Leave this running in one terminal.

## 6. Start a conversation

In a second terminal:
```bash
strands-temporal-client start --session smoke-1
# → ✓ Workflow started: strands-agent-smoke-1 ...
```

Send a message:
```bash
strands-temporal-client send --session smoke-1 "Hello, who are you?"
# → ✓ Sent to strands-agent-smoke-1: Hello, who are you?
```

Get the response:
```bash
strands-temporal-client history --session smoke-1
# → [user] Hello, who are you?
# → [assistant] I'm Atlas, a helpful AI assistant with ...
```

Get the workflow state:
```bash
strands-temporal-client state --session smoke-1
# → { "session_id": "smoke-1", "turn_count": 1, "total_input_tokens": ..., ... }
```

## 7. Visual check

Open the Temporal UI: http://localhost:8080

You should see:
- A workflow named `StrandsAgentWorkflow`
- Each turn as a `run_agent_turn` activity with inputs/outputs visible
- The `x-strands-*` headers on RPCs (rule #4)

## 8. Test continue-as-new (rule #9)

Send enough messages to exceed `MAX_MESSAGES_BEFORE_CONTINUE_AS_NEW` (default 200):

```bash
for i in {1..250}; do
  strands-temporal-client send --session smoke-1 "msg $i: tell me a fact"
  sleep 2
done
strands-temporal-client history --session smoke-1 | wc -l
```

**Expected:** the workflow `run_id` changes after the threshold (visible in
`strands-temporal-client state --session ...` — but note that `run_id` is
not exposed via state, you'd need to query Temporal UI). Conversation
history remains continuous across the handoff.

## 9. Test HITL (rule #7)

HITL requires a custom tool that raises an interrupt. The default tools
(`calculator`, `current_time`, `word_count`, `json_format`) do not.
For a meaningful HITL test, define a tool with a `BeforeToolCallEvent`
hook that calls `event.interrupt(...)` — see `strands_temporal/hooks.py`
for the hook pattern.

If you skip this step, that's fine — just note that HITL is not yet
end-to-end tested.

## 10. Test MCP (rule #10)

Set `MCP_STDIO_CMD` to a real MCP server command. For example, the
official `mcp-server-git` if you have it installed:

```bash
MCP_STDIO_CMD="uvx mcp-server-git --repository /path/to/some/repo" \
  strands-temporal-worker
```

**Expected:** the worker logs `TemporalMCPClient_started tools=N activities=N`
where N is the number of tools the MCP server exposes. Those tools become
available to the agent automatically.

If you don't have an MCP server handy, this is optional.

## What to send me if something breaks

When you report a failure, please include:

1. The exact command you ran
2. The full error message / traceback
3. Output of `pip show strands-temporal temporalio strands-agents | grep -E '^(Name|Version|Location)'`
4. Output of `python --version`
5. OS (e.g. `Ubuntu 24.04`, `macOS 14.5`, `Windows 11 WSL2`)

With that I can fix anything that's actually broken.
