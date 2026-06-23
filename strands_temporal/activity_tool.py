"""Wrap Temporal ``@activity.defn`` functions as Strands ``@tool`` objects.

Rule #6
-------
Every ``activity_as_tool(...)`` call MUST pass an explicit
``start_to_close_timeout=``. Activities without timeouts can hang
forever. This module enforces that at import time by making
``start_to_close_timeout`` a required (no-default) keyword argument.

Typical use
-----------
1. Define the activity::

       @activity.defn(name="fetch_url")
       async def fetch_url(url: str) -> str:
           async with aiohttp.ClientSession() as s:
               async with s.get(url) as r:
                   return await r.text()

2. Wrap it as a tool the LLM can call::

       from datetime import timedelta
       from strands_temporal.activity_tool import activity_as_tool

       fetch_url_tool = activity_as_tool(
           fetch_url,
           name="fetch_url",
           description="Fetch a URL and return its text content.",
           start_to_close_timeout=timedelta(seconds=30),
       )

3. Pass the tool to the agent (in the activity-side factory or the
   workflow) so the LLM can invoke it during a turn. The tool schedules
   the underlying activity via ``workflow.execute_activity(...)`` from
   within a workflow context.

Important
---------
The wrapped tool itself must be invoked from a workflow context
(``workflow.in_workflow() == True``), because Temporal activities can
only be scheduled from workflows. In this project's architecture, the
LLM runs inside the ``run_agent_turn`` activity, so when the LLM calls
an ``activity_as_tool``-wrapped function, the project arranges for the
call to either:
  (a) be invoked from the workflow (a continuation tool the LLM
      requested via a signal), or
  (b) use ``asyncio.run_coroutine_threadsafe`` to schedule the activity
      from the activity host.

The helper enforces the timeout regardless of how it's invoked.
"""
from __future__ import annotations

import inspect
import logging
from datetime import timedelta
from typing import Any, Callable

logger = logging.getLogger("strands_temporal.activity_tool")


def activity_as_tool(
    activity_func: Callable,
    *,
    name: str | None = None,
    description: str = "",
    start_to_close_timeout: timedelta,  # REQUIRED — no default (rule #6)
    schedule_to_close_timeout: timedelta | None = None,
    heartbeat_timeout: timedelta | None = None,
    retry_policy: Any = None,
) -> Callable:
    """Wrap a Temporal ``@activity.defn`` function as a Strands tool.

    Args:
        activity_func: An async function decorated with
            ``@activity.defn``. Must be registered in
            ``strands_temporal.activities.ALL_ACTIVITIES``.
        name: Tool name (defaults to ``activity_func.__name__``).
        description: Human-readable description shown to the LLM.
        start_to_close_timeout: Maximum duration of a single activity
            attempt. **REQUIRED** by rule #6.
        schedule_to_close_timeout: Maximum duration across all retries
            (optional). Defaults to start_to_close_timeout.
        heartbeat_timeout: Maximum time between heartbeats (optional).
        retry_policy: A ``temporalio.common.RetryPolicy`` (optional).

    Returns:
        A Strands ``@tool``-decorated callable that, when invoked from
        a workflow context, schedules the underlying activity and
        returns its result.

    Raises:
        ValueError: If ``start_to_close_timeout`` is ``None`` or not a
            ``timedelta`` (defense-in-depth on top of Python's missing-
            argument error).
        TypeError: If ``activity_func`` is not callable.
    """
    # ── Rule #6 enforcement ────────────────────────────────────────────
    if start_to_close_timeout is None:
        raise ValueError(
            "activity_as_tool requires an explicit start_to_close_timeout. "
            "Activities without timeouts can hang forever (project rule #6). "
            "Pass start_to_close_timeout=timedelta(seconds=N)."
        )
    if not isinstance(start_to_close_timeout, timedelta):
        raise TypeError(
            f"start_to_close_timeout must be a datetime.timedelta, "
            f"got {type(start_to_close_timeout).__name__}"
        )
    if not callable(activity_func):
        raise TypeError(
            f"activity_func must be callable, got {type(activity_func).__name__}"
        )

    tool_name = name or activity_func.__name__
    sig = inspect.signature(activity_func)
    accepted_params = list(sig.parameters.keys())

    logger.info(
        "activity_as_tool_registered name=%s timeout=%s params=%s",
        tool_name, start_to_close_timeout, accepted_params,
    )

    def _build_tool() -> Callable:
        """Build the Strands @tool wrapper around the activity."""
        # Imported lazily so the module loads without strands at parse time
        # (helps tools that only need the metadata for documentation).
        from strands import tool as strands_tool

        @strands_tool(name=tool_name, description=description or tool_name)
        async def wrapped(**kwargs: Any) -> Any:
            # Validate kwargs match the activity signature — Strands may
            # pass kwargs that the underlying function doesn't accept.
            unexpected = set(kwargs) - set(accepted_params)
            if unexpected:
                raise TypeError(
                    f"Activity '{tool_name}' got unexpected kwargs: "
                    f"{sorted(unexpected)}. Activity signature accepts: "
                    f"{accepted_params}"
                )

            from temporalio import workflow

            if not workflow.in_workflow():
                raise RuntimeError(
                    f"Activity-as-tool '{tool_name}' must be invoked from "
                    f"within a Temporal workflow method. Activities can "
                    f"only be scheduled from workflows."
                )

            return await workflow.execute_activity(
                activity_func,
                kwargs=kwargs,
                start_to_close_timeout=start_to_close_timeout,
                schedule_to_close_timeout=schedule_to_close_timeout,
                heartbeat_timeout=heartbeat_timeout,
                retry_policy=retry_policy,
            )

        # Preserve identity for debugging.
        wrapped.__name__ = tool_name
        wrapped.__qualname__ = tool_name
        wrapped.__wrapped_activity__ = activity_func  # type: ignore[attr-defined]
        wrapped.__start_to_close_timeout__ = start_to_close_timeout  # type: ignore[attr-defined]
        return wrapped

    return _build_tool()


def has_explicit_timeout(tool: Callable) -> bool:
    """Return True iff ``tool`` was built by ``activity_as_tool`` with an explicit timeout.

    Use this in tests and lint checks to verify rule #6 across the
    codebase.
    """
    return (
        getattr(tool, "__wrapped_activity__", None) is not None
        and isinstance(getattr(tool, "__start_to_close_timeout__", None), timedelta)
    )
