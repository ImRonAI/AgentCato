"""Project-local Temporal Client plugins.

This module defines :class:`StrandsPlugin`, a Temporal ``Client``
plugin that adds Strands-aware metadata to outgoing RPC calls. Pass
an instance to ``Client.connect(plugins=[StrandsPlugin(...)])``.

Why a plugin?
-------------
Temporal plugins run on every workflow / activity RPC, so they're the
right place to inject cross-cutting concerns that should appear in the
Temporal UI / event history:

- A stable session-id header so multi-turn conversations are
  correlatable across signals, activities, and continue-as-new
  boundaries.
- The agent name + model provider so workflows started by different
  agents can be filtered in the UI.
- A hook point for future OpenTelemetry exporters or auth headers
  that need to apply to every call.
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger("strands_temporal.plugin")


def _temporal_plugin_base() -> type:
    """Return ``temporalio.client.Plugin`` if available, else ``object``.

    The fallback keeps imports safe in environments where temporalio
    isn't installed (e.g. lightweight CI / docs builds). The base
    class is only used for type identity — Temporal introspects
    ``configure_client`` via duck-typing at runtime.
    """
    try:
        from temporalio.client import Plugin

        return Plugin
    except Exception:
        return object


class StrandsPlugin(_temporal_plugin_base()):
    """Temporal Client plugin that tags every RPC with Strands metadata.

    Usage::

        from strands_temporal.plugin import StrandsPlugin
        from temporalio.client import Client

        client = await Client.connect(
            "localhost:7233",
            plugins=[StrandsPlugin(agent_name="Atlas", session_id="demo")],
        )

    Constructed with explicit fields; no global state. The plugin is
    pure (no I/O in ``__init__``) so it's safe to construct anywhere,
    including inside a Temporal workflow's ``__init__`` if you ever
    want per-workflow metadata.
    """

    #: Header names used on outgoing RPCs. Kept as class constants so
    #: they're easy to reference from tests / observability code.
    HEADER_AGENT = "x-strands-agent-name"
    HEADER_SESSION = "x-strands-session-id"
    HEADER_MODEL = "x-strands-model-provider"
    HEADER_VERSION = "x-strands-version"

    def __init__(
        self,
        *,
        agent_name: str = "",
        session_id: str = "",
        model_provider: str | None = None,
        extra_metadata: dict[str, str] | None = None,
    ) -> None:
        self.agent_name = agent_name
        self.session_id = session_id
        self.model_provider = model_provider or os.getenv("MODEL_PROVIDER", "openai_responses")
        self.extra_metadata = dict(extra_metadata or {})

    def metadata(self) -> dict[str, str]:
        """Return the metadata this plugin will inject into RPC calls."""
        from strands_temporal import __version__

        base = {
            self.HEADER_AGENT: self.agent_name,
            self.HEADER_SESSION: self.session_id,
            self.HEADER_MODEL: self.model_provider,
            self.HEADER_VERSION: __version__,
        }
        base.update(self.extra_metadata)
        # Strip empties — Temporal chokes on empty-string metadata values.
        return {k: v for k, v in base.items() if v}

    # ── Temporal Plugin interface ───────────────────────────────────────
    def configure_client(self, config: Any) -> Any:
        """Called by Temporal once when ``Client.connect`` is invoked.

        Merges our metadata into whatever the config exposes. The
        ``try/except`` is defensive: different Temporal SDK versions
        use slightly different attribute names (``metadata``,
        ``rpc_metadata``, ``headers``).
        """
        md = self.metadata()
        # Convert to bytes — Temporal expects bytes for header values
        # in most SDK versions.
        md_bytes = {k: v.encode("utf-8") for k, v in md.items()}

        for attr in ("metadata", "rpc_metadata", "headers"):
            if hasattr(config, attr):
                try:
                    current = getattr(config, attr) or {}
                    if isinstance(current, dict):
                        merged = {**current, **md_bytes}
                        setattr(config, attr, merged)
                        logger.debug(
                            "strands_plugin_attached attr=%s keys=%s",
                            attr, sorted(md.keys()),
                        )
                        break
                except Exception as exc:
                    logger.debug(
                        "strands_plugin_attr_skipped attr=%s err=%s", attr, exc
                    )
        return config

    def configure_worker(self, config: Any) -> Any:
        """Optional Plugin hook — Temporal calls it on ``Worker(...)`` too."""
        return self.configure_client(config)


def default_plugin(*, agent_name: str = "", session_id: str = "") -> StrandsPlugin:
    """Convenience factory: a StrandsPlugin pre-filled from env vars."""
    return StrandsPlugin(
        agent_name=agent_name or os.getenv("AGENT_NAME", ""),
        session_id=session_id,
        model_provider=os.getenv("MODEL_PROVIDER", "openai_responses"),
    )
