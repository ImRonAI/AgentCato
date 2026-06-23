# Reproducing this project's LLM smoke tests on a constrained host

This device (Android aarch64) cannot install `temporalio`, `pydantic-core`,
or `jiter` from source — all require Rust wheels that don't exist for this
target. But the Strands Agent itself can be installed (older versions)
and verified against the project's intended LLM endpoint.

## What was verified working

```
$ python examples/01_llm_only_smoke.py    # Pure OpenAI client + endpoint
[1/3] GET /v1/models ... HTTP 200
[2/3] POST /v1/chat/completions ... HTTP 200 in 1832 ms
[3/3] multi-turn follow-up ... OK

$ python examples/02_strands_agent_e2e.py  # Strands 0.1.0 Agent + endpoint
Test 1: simple Q&A
  -> AgentResult(stop_reason='end_turn', message=... 'Tokyo' ...)
Test 2: multi-turn context retention
  -> turn 1: 'Got it, blue is a great color.'
  -> turn 2: 'Your favorite color is blue.'    # context preserved!
Test 3: reasoning task
  -> '5'
DONE
```

## Venv recipe that works on this constrained host

```bash
python3 -m venv ~/.strands_verify
~/.strands_verify/bin/pip install \
    'pydantic<2' \
    python-dotenv pyyaml rich httpx \
    'openai>=0.27,<1' \
    opentelemetry-api opentelemetry-sdk \
    opentelemetry-exporter-otlp-proto-http \
    opentelemetry-instrumentation-threading \
    watchdog boto3 docstring_parser \
    'anthropic>=0.40,<0.50' \
    'httpx<0.28'

# Then strands-agents (only version that imports without Rust):
~/.strands_verify/bin/pip install --no-deps 'strands-agents==0.1.0'
~/.strands_verify/bin/pip install --no-deps -e .  # this project
```

Key constraints that drove these version pins:
- `pydantic-core` (v2) → no wheel → use `pydantic<2`
- `jiter` → no wheel → use `openai<1` and `anthropic<0.50` (which still
  uses httpx, not pydantic-v2-only paths)
- `temporalio` → no wheel → can't install, can only verify the workflow
  code structurally (see `tests/test_smoke.py`)

## What still doesn't work here

- `temporalio` install → no aarch64-linux-android wheel
- `pydantic-core` (v2) install → same
- `jiter` install → same
- @tool decorator in strands 0.1.0 → uses pydantic v2's model_json_schema()
  even when pydantic v1 is installed

To get past these, run on a normal Linux/macOS/Windows host with
`pip install -e .` succeeding.
