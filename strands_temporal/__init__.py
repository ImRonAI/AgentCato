"""Strands-Temporal: durable, long-running AI agents.

Public API surface — most users only need these:

- :class:`TemporalAgent` — workflow-side agent wrapper (rule: built in
  workflow ``__init__``, never in ``@workflow.run``).
- :class:`StrandsAgentWorkflow` — the Temporal workflow itself.
- :class:`RunAgentTurnInput` / :func:`run_agent_turn` — the activity
  that calls the LLM.
- :class:`ModelSpec` — JSON-serializable model description for
  crossing the workflow boundary.
- :class:`StrandsPlugin` — Temporal Client plugin that tags every
  RPC with Strands-aware metadata (rule #4).
- :class:`ConversationState`, :class:`AgentTurnResult`,
  :class:`TurnRequest` — shared dataclasses.
"""
from strands_temporal.agent import ModelSpec, TemporalAgent
from strands_temporal.workflows import AgentWorkflowInput, StrandsAgentWorkflow
from strands_temporal.activities import ALL_ACTIVITIES, RunAgentTurnInput, run_agent_turn
from strands_temporal.plugin import StrandsPlugin, default_plugin
from strands_temporal.activity_tool import activity_as_tool, has_explicit_timeout
from strands_temporal.mcp_client import TemporalMCPClient
from strands_temporal.shared import (
    AgentTurnResult,
    ConversationState,
    InterruptRecord,
    ToolCallRecord,
    TurnRequest,
)

__all__ = [
    "TemporalAgent",
    "StrandsAgentWorkflow",
    "AgentWorkflowInput",
    "RunAgentTurnInput",
    "run_agent_turn",
    "ALL_ACTIVITIES",
    "StrandsPlugin",
    "default_plugin",
    "activity_as_tool",
    "has_explicit_timeout",
    "TemporalMCPClient",
    "ModelSpec",
    "ConversationState",
    "AgentTurnResult",
    "InterruptRecord",
    "ToolCallRecord",
    "TurnRequest",
]

__version__ = "0.1.0"
