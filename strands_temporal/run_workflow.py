"""Run workflow client — start workflows and drive them via signals/queries.

Per project rule #4, ``Client.connect`` is invoked with
``plugins=[StrandsPlugin(...)]`` so every RPC carries Strands-aware
metadata (session id, agent name, model provider).

Subcommands
-----------
    start    Start a new conversation workflow
    send     Send a user message to an existing workflow
    history  Query a workflow's full conversation history
    state    Query a workflow's state (turn count, tokens, status)
    cancel   Send a cancel signal to a workflow
    repl     Interactive REPL for an existing workflow session

Examples
--------
    strands-temporal-client start --session demo
    strands-temporal-client send --session demo "Hello!"
    strands-temporal-client history --session demo
    strands-temporal-client repl --session demo
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import uuid
from datetime import timedelta
from typing import Any

from dotenv import load_dotenv
from temporalio.client import Client

from strands_temporal.plugin import StrandsPlugin, default_plugin
from strands_temporal.shared import TurnRequest
from strands_temporal.workflows import AgentWorkflowInput

load_dotenv()
logger = logging.getLogger("strands_temporal.run_workflow")


def _build_default_model() -> Any:
    """Build the default model for the workflow input.

    Rule #1: pass an explicit model object (never rely on defaults
    inside TemporalAgent). Default provider is OpenAI Responses.
    """
    provider = os.getenv("MODEL_PROVIDER", "openai_responses").lower()
    if provider == "openai_responses":
        from strands.models.openai_responses import OpenAIResponsesModel

        client_args: dict[str, Any] = {}
        if api_key := os.getenv("OPENAI_API_KEY"):
            client_args["api_key"] = api_key
        return OpenAIResponsesModel(
            client_args=client_args,
            model_id=os.getenv("OPENAI_MODEL", "gpt-4o"),
            params={"max_output_tokens": 4096},
        )
    from strands_temporal.agent import ModelSpec, _build_model_from_spec

    if provider == "anthropic":
        spec = ModelSpec(
            provider="anthropic",
            model_id=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
            client_args={},
            params={"max_tokens": 4096},
        )
    elif provider == "bedrock":
        spec = ModelSpec(
            provider="bedrock",
            model_id=os.getenv("BEDROCK_MODEL", "anthropic.claude-sonnet-4-5-20250929-v1:0"),
            client_args={"region_name": os.getenv("AWS_REGION", "us-east-1")},
            params={},
        )
    elif provider == "ollama":
        spec = ModelSpec(
            provider="ollama",
            model_id=os.getenv("OLLAMA_MODEL", "llama3.1"),
            client_args={"host": os.getenv("OLLAMA_HOST", "http://localhost:11434")},
            params={},
        )
    else:
        raise ValueError(f"Unknown MODEL_PROVIDER={provider!r}")
    return _build_model_from_spec(spec)


def _session_to_workflow_id(session_id: str) -> str:
    return f"strands-agent-{session_id}"


def _plugin_for_session(session_id: str) -> StrandsPlugin:
    """Build a StrandsPlugin tagged with this session's id and agent name."""
    return StrandsPlugin(
        agent_name=os.getenv("AGENT_NAME", "Atlas"),
        session_id=session_id,
        model_provider=os.getenv("MODEL_PROVIDER", "openai_responses"),
    )


async def _connect(session_id: str | None = None) -> Client:
    """Connect to Temporal with StrandsPlugin attached (rule #4)."""
    address = os.getenv("TEMPORAL_ADDRESS", "localhost:7233")
    namespace = os.getenv("TEMPORAL_NAMESPACE", "default")
    plugin = _plugin_for_session(session_id or "")
    return await Client.connect(
        address,
        namespace=namespace,
        plugins=[plugin],
    )


# ── Subcommands ────────────────────────────────────────────────────────────
async def cmd_start(args: argparse.Namespace) -> None:
    client = await _connect(args.session)
    workflow_id = _session_to_workflow_id(args.session)
    live_model = _build_default_model()
    from strands_temporal.agent import ModelSpec

    spec = ModelSpec.from_model(live_model)
    input_args = AgentWorkflowInput(
        session_id=args.session,
        user_id=args.user or "anonymous",
        agent_name=os.getenv("AGENT_NAME", "Atlas"),
        system_prompt=os.getenv(
            "SYSTEM_PROMPT",
            "You are a helpful AI assistant with access to tools. "
            "Be concise, accurate, and friendly.",
        ),
        model=spec,
        # Rule #9: threshold is now history-length (messages), not turn-count.
        max_messages_before_continue_as_new=int(
            os.getenv("MAX_MESSAGES_BEFORE_CONTINUE_AS_NEW", "200")
        ),
        # Rule #8: env reads happen here in the client (not in the workflow).
        # The workflow receives these as plain dataclass fields.
        activity_timeout_seconds=int(os.getenv("AGENT_ACTIVITY_TIMEOUT", "300")),
        max_activity_attempts=int(os.getenv("AGENT_ACTIVITY_ATTEMPTS", "3")),
    )
    # Rule #9: persist config via Temporal memo. Memo survives
    # continue-as-new, so subsequent workflow instances (created by
    # workflow.continue_as_new(prompt, self.agent.messages)) recover
    # config without needing it passed as positional args.
    from strands_temporal.workflows import init_input_memo_payload

    handle = await client.start_workflow(
        "StrandsAgentWorkflow",
        # First-start args: empty prompt + empty messages. The workflow
        # rebuilds its agent from `messages`; on first start, both are
        # empty and the workflow awaits the first user_message signal.
        args=["", []],
        id=workflow_id,
        task_queue=os.getenv("TEMPORAL_TASK_QUEUE", "strands-temporal"),
        execution_timeout=timedelta(days=365),
        memo=init_input_memo_payload(input_args),
    )
    print(f"✓ Workflow started: {workflow_id} (run_id={handle.result_run_id})")


async def cmd_send(args: argparse.Namespace) -> None:
    client = await _connect(args.session)
    workflow_id = _session_to_workflow_id(args.session)
    handle = client.get_workflow_handle(workflow_id)
    request = TurnRequest(text=args.message, metadata={"source": "cli"})
    await handle.signal("user_message", request)
    preview = args.message[:80] + ("..." if len(args.message) > 80 else "")
    print(f"✓ Sent to {workflow_id}: {preview}")


async def cmd_history(args: argparse.Namespace) -> None:
    client = await _connect(args.session)
    workflow_id = _session_to_workflow_id(args.session)
    handle = client.get_workflow_handle(workflow_id)
    history = await handle.query("get_history")
    for msg in history:
        role = msg.get("role", "?")
        content = msg.get("content", "")
        print(f"[{role}] {content}")


async def cmd_state(args: argparse.Namespace) -> None:
    client = await _connect(args.session)
    workflow_id = _session_to_workflow_id(args.session)
    handle = client.get_workflow_handle(workflow_id)
    state = await handle.query("get_state")
    print(json.dumps(state, indent=2))


async def cmd_cancel(args: argparse.Namespace) -> None:
    client = await _connect(args.session)
    workflow_id = _session_to_workflow_id(args.session)
    handle = client.get_workflow_handle(workflow_id)
    await handle.signal("cancel")
    print(f"✓ Cancel signal sent to {workflow_id}")


async def cmd_repl(args: argparse.Namespace) -> None:
    """Interactive REPL: type messages, get replies via history polling."""
    client = await _connect(args.session)
    workflow_id = _session_to_workflow_id(args.session)
    handle = client.get_workflow_handle(workflow_id)
    print(f"REPL connected to {workflow_id}. Type /quit to exit, /state for status.")

    last_seen_turns = 0
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/state":
            state = await handle.query("get_state")
            print(json.dumps(state, indent=2))
            continue
        if line == "/history":
            history = await handle.query("get_history")
            for msg in history:
                print(f"[{msg.get('role')}] {msg.get('content', '')}")
            continue

        await handle.signal("user_message", TurnRequest(text=line))

        # Wait for the workflow to register a new assistant turn.
        deadline = asyncio.get_event_loop().time() + 120
        while asyncio.get_event_loop().time() < deadline:
            await asyncio.sleep(1.0)
            state = await handle.query("get_state")
            if state["turn_count"] > last_seen_turns:
                last_seen_turns = state["turn_count"]
                history = await handle.query("get_history")
                if history and history[-1].get("role") == "assistant":
                    print(f"agent> {history[-1]['content']}")
                break
        else:
            print("(timeout waiting for response)")


def main() -> None:
    parser = argparse.ArgumentParser(prog="strands-temporal-client")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start", help="Start a new conversation workflow")
    p_start.add_argument("--session", required=True, help="Session id (used in workflow id)")
    p_start.add_argument("--user", help="User identifier")

    p_send = sub.add_parser("send", help="Send a message to an existing workflow")
    p_send.add_argument("--session", required=True)
    p_send.add_argument("message", help="User message text")

    p_hist = sub.add_parser("history", help="Print full conversation history")
    p_hist.add_argument("--session", required=True)

    p_state = sub.add_parser("state", help="Print workflow state")
    p_state.add_argument("--session", required=True)

    p_cancel = sub.add_parser("cancel", help="Cancel a workflow")
    p_cancel.add_argument("--session", required=True)

    p_repl = sub.add_parser("repl", help="Interactive REPL")
    p_repl.add_argument("--session", required=True)

    args = parser.parse_args()
    log_level = os.getenv("LOG_LEVEL", "WARNING").upper()
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    )

    dispatch = {
        "start": cmd_start,
        "send": cmd_send,
        "history": cmd_history,
        "state": cmd_state,
        "cancel": cmd_cancel,
        "repl": cmd_repl,
    }
    asyncio.run(dispatch[args.cmd](args))


if __name__ == "__main__":
    main()
