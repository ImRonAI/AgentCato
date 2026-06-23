"""Temporal activities — the only place LLM/tool I/O actually happens.

Per Temporal's determinism contract, workflow code cannot perform I/O
or call non-deterministic SDKs. Every Strands agent invocation lives
here. The workflow class schedules these activities; this module
executes them.

Activities get:
- Crash-safe retries (configurable per-call ``RetryPolicy``)
- Heartbeating for long-running calls
- Timeouts (start_to_close, schedule_to_close)
- Cancellation propagation

The activity's return type (``AgentTurnResult``) is JSON-serializable
so the workflow can store it, ship it back to clients via queries,
or hand it across a continue-as-new boundary.

HITL resume (rule #7)
---------------------
When ``RunAgentTurnInput.interrupt_responses`` is provided, the
activity treats the call as a *resume from interrupt*: it rebuilds
the agent, restores the previous ``_InterruptState`` from
``interrupt_state``, and calls ``agent.invoke_async(responses)``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from temporalio import activity

from strands_temporal.agent import ModelSpec, build_agent_from_spec
from strands_temporal.shared import AgentTurnResult, InterruptRecord

logger = logging.getLogger("strands_temporal.activities")


@dataclass
class RunAgentTurnInput:
    """Payload sent from ``TemporalAgent.invoke_async()`` to this activity.

    Held as a dataclass so Temporal's JSON converter handles it cleanly.

    For rule #7 HITL resume, set ``interrupt_responses`` (the
    ``InterruptResponseContent`` list) and ``interrupt_state`` (the
    serialised ``_InterruptState`` from the previous turn).
    """
    agent_name: str
    system_prompt: str
    model_spec: ModelSpec
    tool_names: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    prompt: str = ""
    max_tool_calls_per_turn: int = 8
    # ── Rule #7: HITL resume fields ────────────────────────────────────
    interrupt_responses: list[dict[str, Any]] | None = None
    interrupt_state: dict[str, Any] | None = None


@activity.defn(name="run_agent_turn")
async def run_agent_turn(payload: RunAgentTurnInput) -> AgentTurnResult:
    """Run a single Strands agent turn (or resume from an interrupt).

    Builds a fresh agent per call (SDK clients are short-lived and
    don't leak across worker polls), replays the conversation
    history, and asks the agent to respond to ``payload.prompt``.

    If ``payload.interrupt_responses`` is provided, this is a rule #7
    resume call: the agent's ``_InterruptState`` is restored from
    ``payload.interrupt_state`` and ``agent.invoke_async(responses)``
    is used in place of ``agent.invoke_async(prompt)``.
    """
    activity.heartbeat("starting agent turn")

    is_resume = payload.interrupt_responses is not None

    agent, hooks = build_agent_from_spec(
        agent_name=payload.agent_name,
        system_prompt=payload.system_prompt,
        spec=payload.model_spec,
        tool_names=payload.tool_names,
        history=payload.history,
        hooks=None,
    )

    # ── Rule #7: restore interrupt state on resume ─────────────────────
    if is_resume and payload.interrupt_state is not None:
        from strands.interrupt import _InterruptState

        agent._interrupt_state = _InterruptState.from_dict(payload.interrupt_state)
        logger.info(
            "agent_resume_from_interrupt pending=%d",
            len(agent._interrupt_state.interrupts),
        )

    activity.heartbeat("agent built, invoking model")
    logger.info(
        "agent_turn_start agent=%s provider=%s model=%s history=%d prompt_len=%d resume=%s",
        payload.agent_name,
        payload.model_spec.provider,
        payload.model_spec.model_id,
        len(payload.history),
        len(payload.prompt),
        is_resume,
    )

    # ── Rule #7: invoke_async(responses) on resume, else prompt ───────
    if is_resume:
        result = agent(payload.interrupt_responses)
    else:
        result = agent(payload.prompt)
    activity.heartbeat("model invocation returned")

    # Extract the assistant text.
    response_text = ""
    try:
        content_blocks = result.message.get("content", [])
        response_text = "".join(
            b.get("text", "") for b in content_blocks if isinstance(b, dict)
        )
    except Exception as exc:  # defensive — never lose the turn
        logger.exception("failed to extract response text: %s", exc)
        response_text = str(result)

    # Telemetry.
    usage = getattr(result, "metrics", None) or {}
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    stopped = str(getattr(result, "stop_reason", "end_turn"))

    # ── Rule #7: capture interrupts when stop_reason == "interrupt" ────
    interrupts: list[InterruptRecord] = []
    interrupt_state_dict: dict[str, Any] | None = None
    if stopped == "interrupt":
        raw_interrupts = getattr(result, "interrupts", None) or []
        for intr in raw_interrupts:
            try:
                interrupts.append(
                    InterruptRecord(
                        id=str(getattr(intr, "id", "")),
                        name=str(getattr(intr, "name", "")),
                        reason=getattr(intr, "reason", None),
                    )
                )
            except Exception as exc:
                logger.warning("failed to serialise interrupt: %s", exc)
        # Snapshot the live interrupt state so the workflow can resume
        # from this exact point in a later activity call.
        try:
            interrupt_state_dict = agent._interrupt_state.to_dict()
        except Exception as exc:
            logger.warning("failed to snapshot interrupt_state: %s", exc)

    turn_result = AgentTurnResult(
        turn_number=len(payload.history) + 1,
        response_text=response_text,
        tool_calls=list(hooks.tool_calls),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        stopped_reason=stopped,
        interrupts=interrupts,
        interrupt_state=interrupt_state_dict,
    )

    logger.info(
        "agent_turn_end agent=%s tool_calls=%d in_tok=%d out_tok=%d stopped=%s interrupts=%d",
        payload.agent_name, len(turn_result.tool_calls),
        turn_result.input_tokens, turn_result.output_tokens,
        stopped, len(interrupts),
    )
    activity.heartbeat("agent turn complete")
    return turn_result


# ── Heartbeat helper for activities that wrap streaming runs ──────────────
async def heartbeat_loop(stop_event: Any, interval_seconds: int = 10) -> None:
    """Send heartbeats while a long-running operation is in flight.

    Example: if you swap the synchronous ``agent(prompt)`` call for a
    streaming loop, run this in a background task to keep Temporal
    informed. The loop exits when ``stop_event`` is set.
    """
    import asyncio

    while not stop_event.is_set():
        activity.heartbeat("still running")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
        except asyncio.TimeoutError:
            continue


# ── Activity registry (rule #5) ────────────────────────────────────────────
#
# Per project rule #5, the worker registers EVERY @activity.defn defined
# in this package — nothing more, nothing less. Add new activities here
# (and ONLY @activity.defn functions here — never @tool functions from
# strands_temporal.tools; tools run INSIDE an activity, they're not
# activities themselves).
#
# `run_worker.py` imports this list and passes it to
# Worker(activities=ALL_ACTIVITIES), so forgetting to add a new
# activity is mechanically impossible.
ALL_ACTIVITIES: list = [run_agent_turn]
