"""Strands agent factory + project-local ``TemporalAgent`` wrapper.

This module defines:

- :class:`ModelSpec`: a JSON-serializable description of a model
  provider + its config. Used to cross the workflow -> activity
  boundary, since raw Strands model objects are not serializable.

- :class:`TemporalAgent`: a project-local wrapper that holds an
  agent's configuration. Per project rule #2, it is constructed in
  the workflow's ``__init__`` (never inside ``@workflow.run``) so its
  config is set up exactly once per workflow instance, deterministically.

  ``TemporalAgent.invoke_async(prompt)`` is an async coroutine that
  **must** be awaited from inside a workflow (per project rule #3).
  Under the hood it dispatches to a Temporal activity that performs
  the actual LLM call — Temporal's replay-determinism contract is
  preserved. The ``invoke_async`` name intentionally mirrors Strands'
  own ``Agent.invoke_async(prompt)`` so workflow code reads like
  ordinary Strands code.

- :func:`build_agent_from_spec`: used by activities to reconstruct
  a real Strands ``Agent`` from a :class:`ModelSpec` and execute a turn.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Literal

from dotenv import load_dotenv

from strands_temporal.tools import default_tool_names, default_tools, get_tools_by_name

load_dotenv()
logger = logging.getLogger("strands_temporal.agent")

ModelProvider = Literal["openai_responses", "anthropic", "bedrock", "ollama"]


# ── ModelSpec ──────────────────────────────────────────────────────────────
@dataclass
class ModelSpec:
    """JSON-serializable description of a model + its config.

    Workflow payloads cannot include live SDK objects (network clients,
    credential handles, etc.), so we ship a plain dict across the
    boundary and reconstruct the model inside the activity.
    """
    provider: ModelProvider
    model_id: str
    client_args: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    stateful: bool = False

    @classmethod
    def from_model(cls, model: Any) -> "ModelSpec":
        """Extract a ModelSpec from a live Strands model instance.

        The rules-of-the-road for new providers:
          - Must accept ``client_args`` and ``**model_config`` kwargs.
          - Must expose ``self.config`` (a dict) and ``self.client_args``.
        """
        provider = _provider_name(model)
        config = getattr(model, "config", {}) or {}
        client_args = getattr(model, "client_args", {}) or {}
        return cls(
            provider=provider,
            model_id=config.get("model_id", "unknown"),
            client_args=dict(client_args),
            params=dict(config.get("params") or {}),
            stateful=bool(config.get("stateful", False)),
        )


def _provider_name(model: Any) -> ModelProvider:
    """Map a Strands model instance back to a provider identifier."""
    fqn = f"{type(model).__module__}.{type(model).__name__}"
    table: dict[str, ModelProvider] = {
        "strands.models.openai_responses.OpenAIResponsesModel": "openai_responses",
        "strands.models.anthropic.AnthropicModel": "anthropic",
        "strands.models.bedrock.BedrockModel": "bedrock",
        "strands.models.ollama.OllamaModel": "ollama",
    }
    if fqn in table:
        return table[fqn]
    raise ValueError(
        f"Cannot extract ModelSpec from model of type {fqn}. "
        "Wrap it explicitly or extend _provider_name."
    )


# ── TemporalAgent (workflow-side wrapper) ──────────────────────────────────
class TemporalAgent:
    """Project-local wrapper for an agent bound to a Temporal workflow.

    Construction (per rule #2) happens inside the workflow class
    ``__init__``. The constructor is pure: it stores config and a
    serializable :class:`ModelSpec`. **No I/O, no network, no time
    access — Temporal's replay-determinism requires it.**

    The actual LLM call is performed by the ``run_agent_turn`` activity
    (see ``activities.py``). This wrapper exposes the same async
    surface as Strands' own ``Agent.invoke_async(prompt)``:

        self.agent = TemporalAgent(name=..., model=OpenAIResponsesModel(...), history=...)
        response_text = await self.agent.invoke_async("Hello!")

    The signature matches rule #3: ``invoke_async(prompt)``, exactly
    one positional argument. Internally, ``invoke_async`` still
    dispatches to ``workflow.execute_activity(...)`` so Temporal's
    determinism contract holds.
    """

    def __init__(
        self,
        *,
        name: str,
        model: Any,
        system_prompt: str | None = None,
        tool_names: list[str] | None = None,
        history: list[dict[str, Any]] | None = None,
        max_tool_calls_per_turn: int = 8,
        activity_timeout_seconds: int = 300,
        max_activity_attempts: int = 3,
    ) -> None:
        # Rule #1: always pass model explicitly; never rely on defaults.
        if model is None:
            raise ValueError(
                "TemporalAgent requires an explicit model= argument "
                "(e.g. OpenAIResponsesModel(...)). Defaults are forbidden."
            )
        self.name = name
        self.model = model
        self.system_prompt = system_prompt or ""
        self.tool_names = list(tool_names) if tool_names else default_tool_names()
        self.max_tool_calls_per_turn = max_tool_calls_per_turn
        self.activity_timeout_seconds = activity_timeout_seconds
        self.max_activity_attempts = max_activity_attempts

        # Serialized form for crossing the workflow boundary.
        self.spec = ModelSpec.from_model(model)

        # Shared history reference. The workflow passes its own list
        # here so the agent and the workflow see the same conversation.
        # invoke_async appends to this list on each call.
        self._history: list[dict[str, Any]] = history if history is not None else []

        # Last activity result (AgentTurnResult). Set after each
        # successful invoke_async. Workflow reads this for telemetry
        # (token counts, tool calls, etc.) without changing the
        # invoke_async(prompt) signature.
        self.last_result: Any = None

        # Activity to dispatch to (resolved by name in the worker).
        self._activity_name = "run_agent_turn"

    @property
    def history(self) -> list[dict[str, Any]]:
        """Shared conversation history list reference."""
        return self._history

    @property
    def messages(self) -> list[dict[str, Any]]:
        """Alias for :attr:`history` matching Strands' native ``agent.messages``.

        Per rule #9: ``len(self.agent.messages)`` is the history-length
        signal that triggers ``workflow.continue_as_new(prompt,
        self.agent.messages)``.
        """
        return self._history

    async def invoke_async(self, prompt: "str | list[dict[str, Any]]") -> str:
        """Async agent invocation — rule #3 syntactic form, rule #7 resume support.

        Two calling modes:

        1. **New turn** (rule #3):
               await self.agent.invoke_async("Hello!")
           ``prompt`` is a ``str``; the user/assistant turn pair is
           appended to ``self._history``; the activity builds a fresh
           agent and calls ``agent.invoke_async(prompt)``.

        2. **HITL resume** (rule #7):
               await self.agent.invoke_async(responses)
           ``prompt`` is a ``list[dict]`` of ``InterruptResponseContent``.
           The activity restores the previous agent's ``_InterruptState``
           from ``self.last_result.interrupt_state`` and calls
           ``agent.invoke_async(responses)`` to resume. No new user
           message is appended to history — the resume preserves the
           in-flight turn.

        In both modes the return value is the assistant text (or empty
        if the agent paused again with another interrupt). Workflow
        code should always check ``self.agent.last_result.is_interrupt``
        after the call to detect whether another HITL round is needed.

        Must be called from within a Temporal workflow. Calling it
        outside a workflow raises ``RuntimeError``.
        """
        from datetime import timedelta

        from temporalio import workflow
        from temporalio.common import RetryPolicy

        from strands_temporal.activities import RunAgentTurnInput
        from strands_temporal.shared import AgentTurnResult

        if not workflow.in_workflow():
            raise RuntimeError(
                "TemporalAgent.invoke_async() must be awaited from within a "
                "Temporal workflow method. The LLM call itself happens in "
                "an activity (see activities.py)."
            )

        # ── Rule #7: detect HITL resume vs. new turn ───────────────────
        is_hitl_resume = isinstance(prompt, list)
        if is_hitl_resume:
            # No user message appended on resume — the prior turn is
            # still in flight. Pass the responses + state to the activity.
            interrupt_responses = list(prompt)
            interrupt_state = (
                self.last_result.interrupt_state
                if self.last_result is not None
                else None
            )
            if interrupt_state is None:
                raise RuntimeError(
                    "Cannot resume from interrupt: no interrupt_state "
                    "found on self.last_result. The previous turn must "
                    "have stopped with stop_reason == 'interrupt'."
                )
            activity_prompt = ""  # not used on resume
        else:
            # New turn: append user message to shared history.
            self._history.append({"role": "user", "content": prompt})
            interrupt_responses = None
            interrupt_state = None
            activity_prompt = prompt

        retry = RetryPolicy(
            maximum_attempts=self.max_activity_attempts,
            initial_interval=timedelta(seconds=1),
            backoff_coefficient=2.0,
            maximum_interval=timedelta(seconds=30),
            non_retryable_error_types=["ContextWindowOverflowException"],
        )

        payload = RunAgentTurnInput(
            agent_name=self.name,
            system_prompt=self.system_prompt,
            model_spec=self.spec,
            tool_names=list(self.tool_names),
            history=list(self._history),
            prompt=activity_prompt,
            max_tool_calls_per_turn=self.max_tool_calls_per_turn,
            interrupt_responses=interrupt_responses,
            interrupt_state=interrupt_state,
        )

        result: AgentTurnResult = await workflow.execute_activity(
            self._activity_name,
            payload,
            start_to_close_timeout=timedelta(seconds=self.activity_timeout_seconds),
            retry_policy=retry,
        )

        # On a non-resume call, append the assistant turn to shared history.
        # On resume, history was already extended by the activity's
        # response; we don't double-append.
        if not is_hitl_resume:
            self._history.append(
                {"role": "assistant", "content": result.response_text}
            )

        # Stash for workflow-side telemetry + HITL bookkeeping.
        self.last_result = result

        return result.response_text


# ── Activity-side factory ─────────────────────────────────────────────────
def build_agent_from_spec(
    *,
    agent_name: str,
    system_prompt: str,
    spec: ModelSpec,
    tool_names: list[str],
    history: list[dict[str, Any]] | None = None,
    hooks: Any | None = None,
) -> tuple[Any, Any]:
    """Reconstruct a real Strands ``Agent`` from a ModelSpec.

    Called from inside the activity. The agent is built fresh per turn
    so the LLM SDK clients are short-lived and don't leak connections
    across worker polls. History is replayed so the agent sees the full
    conversation.
    """
    model = _build_model_from_spec(spec)
    tools = get_tools_by_name(tool_names)
    if not tools:
        tools = default_tools()

    from strands import Agent
    from strands.agent.conversation_manager import SlidingWindowConversationManager
    from strands_temporal.hooks import ObservabilityHooks

    if hooks is None:
        hooks = ObservabilityHooks(max_tool_calls=8)

    agent = Agent(
        name=agent_name,
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        hooks=[hooks],
        conversation_manager=SlidingWindowConversationManager(window_size=40),
    )

    if history:
        for msg in history:
            agent.messages.append(msg)

    logger.info(
        "agent_built provider=%s model_id=%s tool_count=%d history_len=%d",
        spec.provider, spec.model_id, len(tools), len(history or []),
    )
    return agent, hooks


def _build_model_from_spec(spec: ModelSpec) -> Any:
    """Instantiate a live Strands model from a ModelSpec."""
    if spec.provider == "openai_responses":
        from strands.models.openai_responses import OpenAIResponsesModel

        return OpenAIResponsesModel(
            client_args=dict(spec.client_args),
            model_id=spec.model_id,
            params=dict(spec.params),
            stateful=spec.stateful,
        )
    if spec.provider == "anthropic":
        from strands.models.anthropic import AnthropicModel

        return AnthropicModel(
            client_args=dict(spec.client_args),
            model_id=spec.model_id,
            params=dict(spec.params),
        )
    if spec.provider == "bedrock":
        from strands.models.bedrock import BedrockModel

        return BedrockModel(
            client_args=dict(spec.client_args),
            model_id=spec.model_id,
        )
    if spec.provider == "ollama":
        from strands.models.ollama import OllamaModel

        host = (spec.client_args or {}).get("host", "http://localhost:11434")
        return OllamaModel(host=host, model_id=spec.model_id)

    raise ValueError(f"Unknown model provider: {spec.provider!r}")
