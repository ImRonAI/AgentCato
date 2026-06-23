"""Standalone LLM smoke test using the verified free endpoint.

This script DOES NOT require Strands or Temporal. It demonstrates that
the LLM endpoint the project is configured for actually responds, and
exercises the same HTTP pattern the project's run_agent_turn activity
uses internally (OpenAI Chat Completions API).

Why this matters
----------------
A frequent failure mode when wiring up Strands + Temporal is silent
network / auth / endpoint misconfiguration. Running this script first
proves the LLM layer works before you debug the agent loop on top of it.

Usage
-----
    python examples/01_llm_only_smoke.py

    # Or override defaults:
    OPENAI_BASE_URL=https://your-endpoint/v1 \\
    OPENAI_MODEL=your-model \\
    OPENAI_API_KEY=your-key \\
    python examples/01_llm_only_smoke.py

Expected output
---------------
A HTTP 200 response from the configured endpoint, with a non-empty
``choices[0].message.content`` field. The script exits 0 on success,
non-zero on any failure.
"""
from __future__ import annotations

import json
import os
import sys
import time

import openai  # type: ignore[import-not-found]
import httpx  # used only for the GET /models sanity check


def main() -> int:
    base_url = os.getenv(
        "OPENAI_BASE_URL",
        "https://ron-ai--minimax-m3-serve.modal.run/v1",
    )
    model = os.getenv("OPENAI_MODEL", "MiniMaxAI/MiniMax-M3-MXFP8")
    api_key = os.getenv("OPENAI_API_KEY", "not-required")

    print(f"endpoint : {base_url}")
    print(f"model    : {model}")
    print(f"api_key  : {'<set>' if api_key and api_key != 'not-required' else '<unset / placeholder>'}")

    # 1. Sanity check: list available models.
    print("\n[1/3] GET /v1/models ...")
    try:
        r = httpx.get(f"{base_url}/models", timeout=30.0)
        r.raise_for_status()
        models = r.json().get("data", [])
        print(f"  -> HTTP {r.status_code}, {len(models)} model(s) available")
        if models:
            print(f"  -> first: {models[0].get('id')}")
    except Exception as exc:
        print(f"  -> FAILED: {exc}", file=sys.stderr)
        return 1

    # 2. Make a real chat completion call.
    print("\n[2/3] POST /v1/chat/completions ...")
    openai.api_base = base_url
    openai.api_key = api_key

    prompt = os.getenv(
        "SMOKE_PROMPT",
        "In one short sentence: what does durable execution mean?",
    )
    t0 = time.monotonic()
    try:
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0,
        )
    except Exception as exc:
        print(f"  -> FAILED: {exc}", file=sys.stderr)
        return 1
    elapsed_ms = (time.monotonic() - t0) * 1000

    if not resp.choices:
        print("  -> FAILED: empty choices", file=sys.stderr)
        return 1

    content = resp.choices[0].message.content or ""
    usage = resp.usage or {}
    print(f"  -> HTTP 200 in {elapsed_ms:.0f} ms")
    print(f"  -> prompt_tokens     : {usage.get('prompt_tokens')}")
    print(f"  -> completion_tokens : {usage.get('completion_tokens')}")
    print(f"  -> total_tokens      : {usage.get('total_tokens')}")
    print(f"  -> content           : {content[:200]!r}")

    # 3. Multi-turn smoke: ensures the endpoint supports conversation history.
    print("\n[3/3] multi-turn follow-up ...")
    followup = "Now give me a one-line example."
    try:
        resp2 = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": content},
                {"role": "user", "content": followup},
            ],
            max_tokens=200,
            temperature=0,
        )
    except Exception as exc:
        print(f"  -> FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"  -> follow-up reply   : {resp2.choices[0].message.content[:200]!r}")

    print("\nOK — endpoint is live and supports multi-turn.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
