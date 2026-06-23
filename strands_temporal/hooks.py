"""Strands hooks for observability and tool-call capture.

Hooks let us tap into Strands' lifecycle events without modifying the
agent's main loop. We use them to:

- Emit structured log lines for every invocation, model call, and tool call
- Capture per-tool-call timing and results (returned to Temporal as
  Activity result data)
- Optionally enforce tool budgets per turn
"""
from __future__ import annotations

import logging
import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from strands.hooks import (
    AfterInvocationEvent,
    AfterModelCallEvent,
    AfterToolCallEvent,
    BeforeInvocationEvent,
    BeforeModelCallEvent,
    BeforeToolCallEvent,
    HookProvider,
    MessageAddedEvent,
)

from strands_temporal.shared import ToolCallRecord

logger = logging.getLogger("strands_temporal.hooks")


class ObservabilityHooks(HookProvider):
    """Hooks that record structured observability data per turn.

    The agent driver creates one instance per activity invocation, reads
    `tool_calls` after the agent finishes, and ships them back to Temporal.
    """

    def __init__(self, max_tool_calls_per_turn: int = 8) -> None:
        self._max_tool_calls = max_tool_calls_per_turn
        self.tool_calls: list[ToolCallRecord] = []
        self._tool_start_times: dict[str, float] = {}
        self._tool_call_count = 0

    # ── invocation lifecycle ─────────────────────────────────────────────
    def register_hooks(self, registry: Any, **kwargs: Any) -> None:  # type: ignore[override]
        registry.add_callback(BeforeInvocationEvent, self._before_invocation)
        registry.add_callback(AfterInvocationEvent, self._after_invocation)
        registry.add_callback(BeforeModelCallEvent, self._before_model)
        registry.add_callback(AfterModelCallEvent, self._after_model)
        registry.add_callback(BeforeToolCallEvent, self._before_tool)
        registry.add_callback(AfterToolCallEvent, self._after_tool)
        registry.add_callback(MessageAddedEvent, self._on_message_added)

    def _before_invocation(self, event: BeforeInvocationEvent) -> None:
        logger.info(
            "agent_invocation_start",
            extra={"agent": getattr(event.agent, "name", "agent")},
        )

    def _after_invocation(self, event: AfterInvocationEvent) -> None:
        logger.info(
            "agent_invocation_end",
            extra={
                "agent": getattr(event.agent, "name", "agent"),
                "tool_calls": len(self.tool_calls),
            },
        )

    # ── model call lifecycle ─────────────────────────────────────────────
    def _before_model(self, _event: BeforeModelCallEvent) -> None:
        logger.debug("model_call_start")

    def _after_model(self, event: AfterModelCallEvent) -> None:
        usage = getattr(event, "stop_response", None)
        logger.debug("model_call_end usage=%s", usage)

    # ── tool call lifecycle ──────────────────────────────────────────────
    def _before_tool(self, event: BeforeToolCallEvent) -> None:
        if self._tool_call_count >= self._max_tool_calls:
            event.cancel_tool_call = "max_tool_calls_per_turn_exceeded"
            logger.warning("tool_call_denied max=%d", self._max_tool_calls)
            return
        tool_name = event.tool_call.get("name", "<unknown>")
        self._tool_start_times[tool_name + str(self._tool_call_count)] = time.monotonic()
        self._tool_call_count += 1
        logger.info(
            "tool_call_start",
            extra={"tool": tool_name, "args": event.tool_call.get("arguments", {})},
        )

    def _after_tool(self, event: AfterToolCallEvent) -> None:
        tool_name = event.tool_call.get("name", "<unknown>")
        key = tool_name + str(self._tool_call_count - 1)
        started = self._tool_start_times.pop(key, time.monotonic())
        duration_ms = (time.monotonic() - started) * 1000.0
        try:
            result_text = event.tool_result.get("content", [{}])[0].get("text", "")  # type: ignore[index]
        except Exception:
            result_text = str(event.tool_result)
        record = ToolCallRecord(
            name=tool_name,
            arguments=dict(event.tool_call.get("arguments", {}) or {}),
            result=result_text,
            duration_ms=duration_ms,
            error=None if not str(event.tool_result).lower().startswith("error") else str(event.tool_result),
        )
        self.tool_calls.append(record)
        logger.info(
            "tool_call_end",
            extra={"tool": tool_name, "duration_ms": duration_ms, "result_preview": str(result_text)[:120]},
        )

    def _on_message_added(self, event: MessageAddedEvent) -> None:
        msg = getattr(event, "message", {})
        role = msg.get("role", "?")
        if role == "assistant":
            text = "".join(
                b.get("text", "") for b in msg.get("content", []) if isinstance(b, dict)
            )
            logger.debug("assistant_message_added preview=%r", text[:160])
