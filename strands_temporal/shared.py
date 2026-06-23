"""Shared types passed between Temporal workflows, activities, and clients.

Temporal requires all values crossing workflow boundaries to be
serializable (JSON-friendly). These dataclasses are designed for that.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant", "system", "tool"]


@dataclass
class TurnRequest:
    """A single user turn sent into a running conversation via signal.

    Attributes:
        text: The raw user message.
        metadata: Optional caller-supplied metadata (request id, source, etc.).
    """
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallRecord:
    """A record of a tool invocation made by the agent during a turn."""
    name: str
    arguments: dict[str, Any]
    result: Any
    duration_ms: float
    error: str | None = None


@dataclass
class InterruptRecord:
    """Serialisable form of a Strands ``Interrupt``.

    Populated in ``AgentTurnResult.interrupts`` when
    ``result.stop_reason == "interrupt"``. The workflow uses these to
    render prompts for the human; the response goes back into the
    activity as an ``InterruptResponseContent`` list.

    Attributes:
        id: Unique interrupt id — must match ``Interrupt.id`` in Strands.
        name: User-defined interrupt name (e.g. ``"for_delete_tool"``).
        reason: Human-readable reason shown to the user.
    """
    id: str
    name: str
    reason: Any = None

    def to_response_content(self, response: Any) -> dict[str, Any]:
        """Build an ``InterruptResponseContent`` dict for this interrupt.

        The dict format is what Strands' ``agent.invoke_async(responses)``
        expects for resuming from an interrupt (rule #7).
        """
        return {
            "interruptResponse": {
                "interruptId": self.id,
                "response": response,
            }
        }


@dataclass
class AgentTurnResult:
    """The structured output of a single agent turn.

    Returned from the activity to the workflow, then exposed to clients
    via Temporal queries and as signal completion payloads.

    Attributes:
        turn_number: Monotonically-increasing turn index.
        response_text: The final assistant text (may be empty if the
            agent paused with ``stop_reason == "interrupt"``).
        tool_calls: Per-tool-call records captured by
            :class:`ObservabilityHooks`.
        input_tokens / output_tokens: Token usage for the turn.
        stopped_reason: The agent's ``stop_reason`` (e.g. ``"end_turn"``,
            ``"interrupt"``, ``"max_tokens"``).
        interrupts: List of pending interrupts (populated only when
            ``stopped_reason == "interrupt"``).
        interrupt_state: Serialised ``_InterruptState`` for resuming the
            agent in a later activity call (rule #7).
    """
    turn_number: int
    response_text: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    stopped_reason: str = "end_turn"
    interrupts: list[InterruptRecord] = field(default_factory=list)
    interrupt_state: dict[str, Any] | None = None

    @property
    def is_interrupt(self) -> bool:
        """True iff the agent paused for human input (rule #7 trigger)."""
        return self.stopped_reason == "interrupt" and bool(self.interrupts)

    def build_response_contents(self, responses: dict[str, Any]) -> list[dict[str, Any]]:
        """Build an ``InterruptResponseContent`` list from a {interrupt_id: response} map.

        Used by the workflow in rule #7's HITL loop: collect all
        interrupts, get the user's responses, build the proper
        ``InterruptResponseContent`` list, then call
        ``invoke_async(responses)``.
        """
        contents: list[dict[str, Any]] = []
        for intr in self.interrupts:
            if intr.id not in responses:
                raise KeyError(
                    f"No response provided for interrupt id={intr.id!r} "
                    f"(name={intr.name!r}). All interrupts must be answered "
                    f"before invoking async resume."
                )
            contents.append(intr.to_response_content(responses[intr.id]))
        return contents

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_number": self.turn_number,
            "response_text": self.response_text,
            "tool_calls": [
                {
                    "name": tc.name,
                    "arguments": tc.arguments,
                    "result": tc.result,
                    "duration_ms": tc.duration_ms,
                    "error": tc.error,
                }
                for tc in self.tool_calls
            ],
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "stopped_reason": self.stopped_reason,
            "interrupts": [
                {"id": i.id, "name": i.name, "reason": i.reason}
                for i in self.interrupts
            ],
            "interrupt_state": self.interrupt_state,
        }


@dataclass
class ConversationState:
    """Full conversation state, passed into continue-as-new when the
    workflow event history grows large.

    Temporal persists this across continue-as-new boundaries; the user
    perceives an uninterrupted, arbitrarily-long conversation.
    """
    session_id: str
    user_id: str
    system_prompt: str
    agent_name: str
    history: list[dict[str, Any]] = field(default_factory=list)
    turn_count: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
