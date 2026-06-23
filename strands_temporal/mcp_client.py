"""Project-local wrapper: expose MCP tools as Temporal activities + Strands tools.

``TemporalMCPClient`` (rule #10) connects to a Model Context Protocol
server, discovers its tools, and produces:

- ``@activity.defn`` functions (one per MCP tool) — registered in
  ``ALL_ACTIVITIES`` so the Temporal worker can schedule them with
  retries, heartbeats, and crash safety.
- Strands ``@tool`` wrappers (via :func:`activity_as_tool` from rule
  #6) — added to the agent's ``tools=`` list so the LLM can invoke
  each MCP tool during a turn.

Lifecycle (rule #10's "disconnect in ``finally``"):

    with TemporalMCPClient(transport_callable) as mcp:
        worker_activities.extend(mcp.activities())
        agent_tools.extend(mcp.tools())
        # ... run worker ...
    # __exit__ calls MCPClient.stop() → MCP transport closed

Context-manager semantics guarantee the MCP transport is closed even
if the worker crashes. Errors during shutdown are logged but do not
swallow the original exception (Python's ``__exit__`` semantics).

Why this pattern
----------------
MCP gives the LLM access to external tools (file systems, databases,
APIs, ...) via a standard protocol. Wrapping each MCP tool call as a
Temporal activity gives:

- Automatic retries on transient failures (e.g. flaky API)
- Heartbeating for long-running tool calls (Temporal knows the worker
  is alive)
- Crash safety: an in-flight MCP tool call resumes after worker crash
- Observability: every MCP tool invocation appears in the Temporal UI
  alongside agent activities
- Strong consistency: same workflow determinism rules apply to MCP
"""
from __future__ import annotations

import logging
import uuid
from contextlib import AbstractContextManager
from datetime import timedelta
from typing import Any, Callable

from strands.tools.mcp.mcp_client import MCPClient

logger = logging.getLogger("strands_temporal.mcp_client")


class TemporalMCPClient(AbstractContextManager["TemporalMCPClient"]):
    """Wrap an MCP server so its tools become Temporal activities.

    Usage:

        from strands_temporal.mcp_client import TemporalMCPClient

        # Define how to talk to your MCP server (stdio, SSE, etc.)
        transport = lambda: (
            read_stream,   # anyio stream
            write_stream,  # anyio stream
        )

        with TemporalMCPClient(transport) as mcp:
            # mcp.activities() → list of @activity.defn callables
            # mcp.tools()      → list of Strands @tool wrappers
            ...
        # MCP transport is closed here, even on exception (rule #10).

    Args:
        transport_callable: Callable returning an MCPTransport
            ``(read_stream, write_stream)`` tuple. Required.
        prefix: Optional string prefix prepended to all tool names
            (useful when multiple MCP servers expose tools with the
            same name).
        default_timeout_seconds: ``start_to_close_timeout`` for each
            generated activity (rule #6).
        startup_timeout: Timeout for MCP server initialization.
        tool_filters: Optional MCP-level tool filters.
    """

    def __init__(
        self,
        transport_callable: Callable[..., Any],
        *,
        prefix: str = "mcp_",
        default_timeout_seconds: int = 30,
        startup_timeout: int = 30,
        tool_filters: dict[str, Any] | None = None,
    ) -> None:
        self._mcp_client = MCPClient(
            transport_callable,
            startup_timeout=startup_timeout,
            tool_filters=tool_filters,
        )
        self._prefix = prefix
        self._default_timeout_seconds = default_timeout_seconds
        self._started: bool = False
        self._activities: list[Callable[..., Any]] = []
        self._tools: list[Callable[..., Any]] = []

    # ── Context manager protocol (rule #10: "disconnect in finally") ────
    def __enter__(self) -> "TemporalMCPClient":
        """Start the MCP client and discover tools.

        Raises:
            MCPClientInitializationError: if the MCP server fails to
                initialize within ``startup_timeout`` seconds.
        """
        self._mcp_client.start()
        self._started = True
        self._discover_and_wrap_tools()
        logger.info(
            "TemporalMCPClient_started tools=%d activities=%d",
            len(self._tools), len(self._activities),
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Stop the MCP client (rule #10's "disconnect in finally").

        Always called, even on exception. Errors during shutdown are
        logged but do not mask the original exception (Python's
        ``__exit__`` semantics: returning ``None`` / falsy means we
        did not handle the exception).
        """
        try:
            self._mcp_client.stop(exc_type, exc_val, exc_tb)
        except Exception as exc:  # noqa: BLE001 — defensive shutdown
            logger.warning("MCP client stop raised during shutdown: %s", exc)
        finally:
            self._started = False
            self._activities.clear()
            self._tools.clear()
            logger.info("TemporalMCPClient_disconnected")

    # ── Public accessors ────────────────────────────────────────────────
    @property
    def activities(self) -> list[Callable[..., Any]]:
        """List of ``@activity.defn`` callables (one per MCP tool).

        Pass these to ``Worker(activities=[..., *mcp.activities])``.
        """
        return list(self._activities)

    @property
    def tools(self) -> list[Callable[..., Any]]:
        """List of Strands ``@tool`` wrappers (one per MCP tool).

        Pass these to ``Agent(tools=[..., *mcp.tools])`` so the LLM
        can call them.
        """
        return list(self._tools)

    # ── Internal: tool discovery + wrapping ─────────────────────────────
    def _discover_and_wrap_tools(self) -> None:
        """Discover MCP tools and produce activity + tool pairs.

        Imported lazily so this module loads without the MCP SDK
        installed (only required at runtime when TemporalMCPClient is
        actually used).
        """
        from temporalio import activity

        from strands_temporal.activity_tool import activity_as_tool

        mcp_tools = self._mcp_client.load_tools()
        if not mcp_tools:
            logger.warning("TemporalMCPClient: MCP server exposed zero tools")
            return

        for tool in mcp_tools:
            activity_fn = self._build_activity_fn(tool, activity)
            tool_wrapper = self._build_tool_wrapper(activity_fn, tool, activity_as_tool)
            self._activities.append(activity_fn)
            self._tools.append(tool_wrapper)

    def _build_activity_fn(self, tool: Any, activity_module: Any) -> Callable[..., Any]:
        """Create an ``@activity.defn`` function that calls the MCP tool."""
        mcp_name = tool.mcp_tool.name
        activity_name = f"{self._prefix}call_{mcp_name}"

        @activity_module.defn(name=activity_name)
        async def call_mcp_tool(**kwargs: Any) -> Any:
            """Call MCP tool ``mcp_name`` with the given arguments."""
            activity_module.heartbeat(f"calling MCP tool {mcp_name}")
            return await self._mcp_client.call_tool_async(
                tool_use_id=str(uuid.uuid4()),
                name=mcp_name,
                arguments=kwargs,
                read_timeout_seconds=timedelta(seconds=self._default_timeout_seconds),
            )

        return call_mcp_tool

    def _build_tool_wrapper(
        self,
        activity_fn: Callable[..., Any],
        tool: Any,
        activity_as_tool_fn: Callable[..., Any],
    ) -> Callable[..., Any]:
        """Wrap the MCP activity as a Strands ``@tool`` (rule #6)."""
        description = ""
        try:
            description = tool.tool_spec.get("description", "") or ""
        except Exception:
            description = f"Call MCP tool {tool.tool_name}."
        return activity_as_tool_fn(
            activity_fn,
            name=f"{self._prefix}{tool.tool_name}",
            description=description,
            start_to_close_timeout=timedelta(seconds=self._default_timeout_seconds),
        )
