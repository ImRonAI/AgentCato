"""Temporal workflow that hosts a long-running Strands agent.

This is where the two frameworks meet:

- **Strands** provides the model-agnostic agent, hooks, tools,
  structured outputs, and conversation management.

- **Temporal** provides durability (workflow state is replayable from
  event history), retries (activities are retried on transient
  failures), human-in-the-loop (signals let external callers send
  user messages into a paused workflow), and unbounded runtime
  (``continue_as_new`` keeps event history bounded for years-long
  conversations).

The workflow:

1. Holds a :class:`TemporalAgent` instance in ``__init__`` — built
   once per workflow instance, deterministically (rule #2). Replays
   rebuild it identically because ``__init__`` is pure (no I/O).

2. Uses ``await self.agent.invoke_async(prompt)`` inside
   ``@workflow.run`` (rule #3). The signature is intentionally
   identical to Strands' own ``Agent.invoke_async(prompt)``; the
   implementation dispatches to the ``run_agent_turn`` activity
   under the hood so Temporal's determinism contract is preserved.

3. Awaits ``user_message`` signals between turns. Each signal triggers
   exactly one LLM activity call via ``invoke_async``.

4. **HITL loop (rule #7)**: while ``result.stop_reason == "interrupt"``,
   collects all interrupts, builds the proper ``InterruptResponseContent``
   list from human responses (received via the ``hitl_response`` signal),
   and calls ``await self.agent.invoke_async(responses)`` to resume.

5. **Continue-as-new (rule #9)**: AFTER ``invoke_async`` returns, checks
   ``len(self.agent.messages)`` against the history-length threshold. If
   exceeded, calls ``workflow.continue_as_new(prompt, self.agent.messages)``
   exactly per the rule — the next instance rebuilds state from
   ``messages`` (no prior history in the call) and persists static
   config via Temporal ``memo``.

6. **Zero I/O in workflow methods (rule #8)**: no env reads, no
   ``datetime.now()``, no random, no file/network I/O. Even
   ``load_dotenv()`` is forbidden at module level. All dynamic
   values are passed explicitly through ``AgentWorkflowInput`` (on
   first start) and persisted via memo (across continue-as-new).
"""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from temporalio import workflow

from strands_temporal.shared import (
    ConversationState,
    TurnRequest,
)

# NOTE (rule #8): we deliberately do NOT call load_dotenv() here. Workflow
# modules must be deterministic and free of I/O; .env loading belongs in
# the client (run_workflow.py) and worker (run_worker.py) entrypoints,
# which read env vars at process startup and pass values explicitly
# through AgentWorkflowInput.

logger = logging.getLogger("strands_temporal.workflow")

# Memo key used to persist static config across continue-as-new (rule #9).
# Config (session_id, model, system_prompt, etc.) is set on first start
# via client.start_workflow(memo={"init_input": ...}). Subsequent
# instances after continue-as_new read it back here.
_MEMO_KEY_INIT_INPUT = "strands_init_input"

# Default max conversation history (messages) before continue-as-new fires.
# Override via AgentWorkflowInput.max_messages_before_continue_as_new.
DEFAULT_MAX_MESSAGES = 200


# ── Workflow input ─────────────────────────────────────────────────────────
@dataclass
class AgentWorkflowInput:
    """Static config for the conversation (session, model, system prompt, ...).

    Persisted across continue-as-new via Temporal memo (rule #9). The
    client writes this to memo on first start; every new workflow
    instance (including ones created by continue-as-new) reads it back
    in ``__init__``.
    """
    session_id: str
    user_id: str
    agent_name: str
    system_prompt: str
    model: Any  # ModelSpec
    tool_names: list[str] = field(default_factory=list)
    activity_timeout_seconds: int = 300
    max_activity_attempts: int = 3
    max_messages_before_continue_as_new: int = DEFAULT_MAX_MESSAGES


# ── The workflow ───────────────────────────────────────────────────────────
@workflow.defn(name="StrandsAgentWorkflow")
class StrandsAgentWorkflow:
    """Long-running, durable Strands agent workflow.

    Signals
    -------
    - ``user_message(TurnRequest)``    — new user turn (rule #3).
    - ``hitl_response(dict)``          — interrupt responses (rule #7).
    - ``cancel()``                     — graceful shutdown.

    Queries
    -------
    - ``get_history()``                — full conversation so far.
    - ``get_state()``                  — turn count, token totals, status.
    - ``get_pending_interrupts()``     — list of interrupts awaiting HITL.

    Continue-as-new (rule #9)
    -------------------------
    On history-length threshold breach:
        workflow.continue_as_new(prompt, self.agent.messages)
    The next instance reads ``init_input`` from memo and rebuilds state
    from the passed ``messages`` list.
    """

    def __init__(self) -> None:
        # ── Rule #2 + rule #9: pure init, config from memo (no env) ────
        info = workflow.info()
        init_dict = (info.memo or {}).get(_MEMO_KEY_INIT_INPUT)
        if init_dict is None:
            raise RuntimeError(
                f"Workflow memo missing {_MEMO_KEY_INIT_INPUT!r}. "
                f"Client must pass memo={'{'}'{_MEMO_KEY_INIT_INPUT}': init_input.asdict(){'}'} "
                f"on start_workflow()."
            )
        self._init_input: AgentWorkflowInput = AgentWorkflowInput(**init_dict)

        live_model = _rebuild_model_from_spec(self._init_input.model)

        # Agent starts with empty history on a fresh instance. The run()
        # method is responsible for seeding history from `messages` on
        # continue-as-new continuations.
        self.agent = _build_temporal_agent(self._init_input, live_model, history=[])

        # ── Mutable workflow state (replay-rebuilt from event history)
        self._state = ConversationState(
            session_id=self._init_input.session_id,
            user_id=self._init_input.user_id,
            system_prompt=self._init_input.system_prompt,
            agent_name=self._init_input.agent_name,
            history=self.agent.history,  # shared reference
            turn_count=0,
            total_input_tokens=0,
            total_output_tokens=0,
        )
        self._pending_prompt: TurnRequest | None = None
        self._pending_hitl_responses: dict[str, Any] | None = None
        self._cancelled: bool = False

    # ── Signal handlers ─────────────────────────────────────────────────
    @workflow.signal
    async def user_message(self, request: TurnRequest) -> None:
        """Receive a new user turn (rule #3)."""
        self._pending_prompt = request

    @workflow.signal
    async def hitl_response(self, responses: dict[str, Any]) -> None:
        """Receive human responses to one or more interrupts (rule #7)."""
        self._pending_hitl_responses = dict(responses)

    @workflow.signal
    async def cancel(self) -> None:
        """Request graceful cancellation of the conversation."""
        self._cancelled = True
        self._pending_prompt = None
        self._pending_hitl_responses = None

    # ── Query handlers ──────────────────────────────────────────────────
    @workflow.query
    def get_history(self) -> list[dict[str, Any]]:
        """Return the full conversation history so far."""
        return list(self._state.history)

    @workflow.query
    def get_state(self) -> dict[str, Any]:
        """Return workflow-level state: counts, totals, status."""
        return {
            "session_id": self._state.session_id,
            "user_id": self._state.user_id,
            "agent_name": self._state.agent_name,
            "turn_count": self._state.turn_count,
            "total_input_tokens": self._state.total_input_tokens,
            "total_output_tokens": self._state.total_output_tokens,
            "history_length": len(self.agent.messages),
            "cancelled": self._cancelled,
            "awaiting_hitl": self._pending_hitl_responses is None
            and bool(
                getattr(self.agent, "last_result", None)
                and getattr(self.agent.last_result, "is_interrupt", False)
            ),
        }

    @workflow.query
    def get_pending_interrupts(self) -> list[dict[str, Any]]:
        """Return the list of interrupts currently awaiting HITL responses (rule #7)."""
        last = getattr(self.agent, "last_result", None)
        if last is None:
            return []
        return [
            {"id": i.id, "name": i.name, "reason": i.reason}
            for i in getattr(last, "interrupts", [])
        ]

    # ── Main workflow loop ──────────────────────────────────────────────
    @workflow.run
    async def run(
        self,
        prompt: str = "",
        messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Workflow entrypoint.

        Per rule #9: ``(prompt, messages)`` is exactly the signature
        ``workflow.continue_as_new(prompt, self.agent.messages)`` uses,
        so the next instance's ``run()`` is called with the same shape.

        First start: client passes ``("", None)`` (or ``("", [])``);
        the workflow starts with an empty history and awaits the first
        ``user_message`` signal.

        Continuation: the previous instance called
        ``workflow.continue_as_new(prompt, self.agent.messages)``; this
        instance rebuilds the agent's history from ``messages`` and
        resumes the main loop (awaiting the next ``user_message``
        signal — the in-flight ``prompt`` is treated as a context
        marker, not a new turn, since its assistant reply is already
        in ``messages``).
        """
        # ── Rule #9: rebuild agent state from passed messages ──────────
        if messages:
            self.agent._history = list(messages)
            # Reset last_result; the assistant message in `messages` is
            # already the latest assistant turn.
            self.agent.last_result = None

        if prompt and not messages:
            # Defensive: a non-empty prompt with empty messages is unusual.
            logger.info(
                "workflow_resume_with_prompt session=%s prompt_len=%d",
                self._state.session_id, len(prompt),
            )

        logger.info(
            "workflow_run session=%s user=%s agent=%s model=%s history_len=%d",
            self._state.session_id, self._state.user_id,
            self._init_input.agent_name, self._init_input.model.model_id,
            len(self.agent.messages),
        )

        while not self._cancelled:
            # ── Outer loop: wait for a user_message signal ─────────────
            await workflow.wait_condition(
                lambda: self._pending_prompt is not None or self._cancelled,
                timeout=timedelta(hours=24),
            )
            if self._cancelled:
                break
            assert self._pending_prompt is not None
            request = self._pending_prompt
            self._pending_prompt = None

            # ── Rule #3: invoke_async(prompt) ──────────────────────────
            await self.agent.invoke_async(request.text)

            # ── Rule #7: HITL loop ─────────────────────────────────────
            while (
                not self._cancelled
                and getattr(self.agent, "last_result", None) is not None
                and self.agent.last_result.is_interrupt
            ):
                interrupts = self.agent.last_result.interrupts
                logger.info(
                    "awaiting_hitl session=%s pending=%d names=%s",
                    self._state.session_id,
                    len(interrupts),
                    [i.name for i in interrupts],
                )

                await workflow.wait_condition(
                    lambda: self._pending_hitl_responses is not None
                    or self._cancelled,
                    timeout=timedelta(hours=24),
                )
                if self._cancelled:
                    break
                assert self._pending_hitl_responses is not None
                responses_map = self._pending_hitl_responses
                self._pending_hitl_responses = None

                contents = self.agent.last_result.build_response_contents(
                    responses_map
                )
                await self.agent.invoke_async(contents)

            if self._cancelled:
                break

            # ── Telemetry + bookkeeping ───────────────────────────────
            last = self.agent.last_result
            self._state.turn_count += 1
            self._state.total_input_tokens += int(getattr(last, "input_tokens", 0))
            self._state.total_output_tokens += int(getattr(last, "output_tokens", 0))

            logger.info(
                "turn_complete turn=%d tokens_in=%d tokens_out=%d tools=%d",
                self._state.turn_count,
                int(getattr(last, "input_tokens", 0)),
                int(getattr(last, "output_tokens", 0)),
                len(getattr(last, "tool_calls", []) or []),
            )

            # ── Rule #9: history-length threshold AFTER invoke_async ────
            # Check `len(self.agent.messages)` — the actual message count,
            # not turn_count — and continue-as-new with (prompt, messages).
            if len(self.agent.messages) >= self._init_input.max_messages_before_continue_as_new:
                logger.info(
                    "continue_as_new session=%s history_len=%d threshold=%d",
                    self._state.session_id,
                    len(self.agent.messages),
                    self._init_input.max_messages_before_continue_as_new,
                )
                workflow.continue_as_new(
                    request.text,
                    list(self.agent.messages),
                )

        return {
            "session_id": self._state.session_id,
            "turn_count": self._state.turn_count,
            "total_input_tokens": self._state.total_input_tokens,
            "total_output_tokens": self._state.total_output_tokens,
            "cancelled": self._cancelled,
        }


# ── Helpers (workflow-sandbox-safe) ────────────────────────────────────────
def _rebuild_model_from_spec(spec: Any) -> Any:
    """Rebuild a live model object from a ModelSpec inside workflow __init__."""
    from strands_temporal.agent import _build_model_from_spec as factory
    return factory(spec)


def _build_temporal_agent(
    init_input: AgentWorkflowInput,
    live_model: Any,
    history: list[dict[str, Any]],
):
    """Construct the TemporalAgent wrapper used by the workflow."""
    from strands_temporal.agent import TemporalAgent

    return TemporalAgent(
        name=init_input.agent_name,
        model=live_model,
        system_prompt=init_input.system_prompt,
        tool_names=list(init_input.tool_names) if init_input.tool_names else None,
        history=history,
        max_tool_calls_per_turn=8,
        activity_timeout_seconds=init_input.activity_timeout_seconds,
        max_activity_attempts=init_input.max_activity_attempts,
    )


def init_input_memo_payload(init_input: AgentWorkflowInput) -> dict[str, Any]:
    """Serialize an AgentWorkflowInput for use as Temporal memo (rule #9).

    Used by the client (run_workflow.py) on first start_workflow().
    Memo persists across continue-as-new, so the next workflow
    instance can recover config without re-passing it.
    """
    return {_MEMO_KEY_INIT_INPUT: dataclasses.asdict(init_input)}
