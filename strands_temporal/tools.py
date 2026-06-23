"""Strands tool definitions + serializable registry.

Tools are defined once here. ``default_tools()`` returns them for direct
agent construction (e.g. inside activities). ``get_tools_by_name()``
resolves a list of tool names back to tool instances — used by activities
that receive tool names from the workflow (workflow payloads must be
JSON-serializable, so we ship names, not tool objects).

IMPORTANT (project rule #5): tools defined here are **NOT** Temporal
activities. They run inside the ``run_agent_turn`` activity (called by
the LLM at the model's discretion). They must never appear in
``Worker(activities=[...])`` — that's the explicit list of
``@activity.defn`` functions, which is maintained in ``activities.py``
as ``ALL_ACTIVITIES``.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
from typing import Any

from strands import tool


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression safely. Supports +,-,*,/,**,sqrt,sin,cos,log.

    Args:
        expression: A math expression, e.g. "2**10 + sqrt(144)".
    """
    safe_names = {
        k: getattr(math, k) for k in ("sqrt", "sin", "cos", "tan", "log", "pi", "e")
    }
    safe_names.update({"abs": abs, "round": round, "min": min, "max": max})
    try:
        return str(eval(expression, {"__builtins__": {}}, safe_names))  # noqa: S307
    except Exception as exc:  # surface the error to the LLM
        return f"Error: {exc}"


@tool
def current_time(timezone: str = "UTC") -> str:
    """Return the current time in ISO-8601.

    Args:
        timezone: An IANA timezone name, e.g. "UTC", "America/New_York".
    """
    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(timezone)
    except Exception:
        tz = _dt.UTC
    return _dt.datetime.now(tz).isoformat(timespec="seconds")


@tool
def word_count(text: str) -> dict[str, int]:
    """Count words, characters, and sentences in a text.

    Args:
        text: The text to analyze.
    """
    words = [w for w in text.split() if w]
    sentences = [s for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    return {"words": len(words), "characters": len(text), "sentences": len(sentences)}


@tool
def json_format(data: dict[str, Any], indent: int = 2) -> str:
    """Pretty-print a dict as a JSON string.

    Args:
        data: A JSON-serializable dict.
        indent: Indentation width.
    """
    return json.dumps(data, indent=indent, default=str, sort_keys=True)


def default_tools() -> list:
    """Return the default toolset wired into the agent."""
    return [calculator, current_time, word_count, json_format]


def get_tools_by_name(names: list[str]) -> list:
    """Resolve tool names to tool instances.

    Used by activities that receive a list of names from a workflow
    payload (workflow payloads must be JSON-serializable). Unknown names
    are silently skipped — the activity will run with whatever tools
    resolved successfully.
    """
    registry = {t.tool_name: t for t in default_tools()}
    return [registry[n] for n in names if n in registry]


def default_tool_names() -> list[str]:
    """Default tool names — sent across the workflow boundary."""
    return [t.tool_name for t in default_tools()]
