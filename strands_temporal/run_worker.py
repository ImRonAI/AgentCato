"""Run the Temporal worker — hosts workflows + activities and polls the queue.

Per project rule #4, ``Client.connect`` is invoked with
``plugins=[StrandsPlugin(...)]`` so every RPC carries Strands-aware
metadata (session id, agent name, model provider).

Run with::

    python -m strands_temporal.run_worker

(or the installed script ``strands-temporal-worker``).

Configuration is via env vars (see ``.env.example``). The worker hosts:

- ``StrandsAgentWorkflow``  — the durable conversation workflow
- ``run_agent_turn``        — the activity that actually calls the LLM
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal

from dotenv import load_dotenv
from temporalio.client import Client
from temporalio.worker import Worker

from strands_temporal.activities import ALL_ACTIVITIES
from strands_temporal.mcp_client import TemporalMCPClient
from strands_temporal.plugin import default_plugin
from strands_temporal.workflows import StrandsAgentWorkflow

load_dotenv()

logger = logging.getLogger("strands_temporal.run_worker")


async def run() -> None:
    address = os.getenv("TEMPORAL_ADDRESS", "localhost:7233")
    namespace = os.getenv("TEMPORAL_NAMESPACE", "default")
    task_queue = os.getenv("TEMPORAL_TASK_QUEUE", "strands-temporal")

    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    )

    logger.info(
        "worker_connecting address=%s namespace=%s queue=%s",
        address, namespace, task_queue,
    )

    # ── Rule #4: attach StrandsPlugin to Client.connect ────────────────
    client = await Client.connect(
        address,
        namespace=namespace,
        plugins=[default_plugin()],
    )

    # ── Rule #10: optionally connect to MCP server ────────────────────
    # When MCP_STDIO_CMD is set, launch an MCP server and register its
    # tools as Temporal activities. The context manager guarantees
    # disconnect in finally — even on worker crash.
    mcp_transport = _build_mcp_transport_from_env()
    if mcp_transport is not None:
        with TemporalMCPClient(mcp_transport) as mcp:
            activities = list(ALL_ACTIVITIES) + mcp.activities
            logger.info(
                "worker_activities_combined base=%d mcp=%d total=%d",
                len(ALL_ACTIVITIES), len(mcp.activities), len(activities),
            )
            await _run_worker_with_activities(client, task_queue, activities)
        # MCP disconnect happens here, via __exit__ (rule #10).
    else:
        await _run_worker_with_activities(
            client, task_queue, list(ALL_ACTIVITIES)
        )


def _build_mcp_transport_from_env():
    """Build an MCP transport callable from env vars, or None if MCP not configured.

    Supported configurations (set one):

    - ``MCP_STDIO_CMD`` — command to spawn an MCP server over stdio.
      Example: ``MCP_STDIO_CMD=python -m my_mcp_server``

    Returns:
        A transport callable suitable for ``MCPClient(transport_callable)``,
        or ``None`` if MCP is not configured.
    """
    if not (cmd := os.getenv("MCP_STDIO_CMD", "").strip()):
        return None

    # Build an stdio transport for the configured command. Imported lazily
    # so this module loads without the MCP SDK at import time.
    from mcp.client.stdio import stdio_client, StdioServerParameters

    parts = cmd.split()
    params = StdioServerParameters(command=parts[0], args=parts[1:])

    def transport():
        return stdio_client(params)

    logger.info("mcp_transport_configured cmd=%s", cmd)
    return transport


async def _run_worker_with_activities(client, task_queue, activities) -> None:
    """Start a Worker with the given activity list and run until signal."""
    worker = Worker(
        client,
        task_queue=task_queue,
        workflows=[StrandsAgentWorkflow],
        # ── Rule #5: register EVERY @activity.defn via ALL_ACTIVITIES.
        # Rule #10: MCP-derived activities are appended here.
        # Pure @tool functions must NEVER appear here.
        activities=activities,
        graceful_shutdown_timeout=30.0,
    )

    logger.info(
        "worker_ready workflows=[StrandsAgentWorkflow] activities=%s",
        [a.__name__ for a in activities],
    )

    stop_event = asyncio.Event()

    def _signal_handler() -> None:
        logger.info("worker_signal_received shutting_down")
        stop_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            pass

    async with worker:
        await stop_event.wait()
        logger.info("worker_stopped")


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
