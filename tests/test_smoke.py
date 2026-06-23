"""Smoke tests for the strands-temporal project.

These tests verify imports, dataclass structure, and pure-Python helpers
without requiring Temporal, Strands, or an LLM API to be installed.
For real end-to-end tests (workflow + activity), run a Temporal
dev server and a worker, then drive them via the CLI.
"""
from __future__ import annotations

import asyncio

import pytest


def test_shared_types_importable():
    from strands_temporal.shared import (
        AgentTurnResult,
        ConversationState,
        ToolCallRecord,
        TurnRequest,
    )
    req = TurnRequest(text="hi")
    assert req.text == "hi"
    res = AgentTurnResult(turn_number=1, response_text="hello")
    assert res.to_dict()["response_text"] == "hello"
    tc = ToolCallRecord(name="x", arguments={}, result="y", duration_ms=1.0)
    assert tc.name == "x"
    state = ConversationState(
        session_id="s", user_id="u", system_prompt="p", agent_name="a"
    )
    assert state.turn_count == 0


def test_default_tool_names_nonempty():
    from strands_temporal.tools import default_tool_names, default_tools

    names = default_tool_names()
    tools = default_tools()
    assert len(names) >= 1
    assert len(names) == len(tools)


def test_get_tools_by_name_resolves():
    from strands_temporal.tools import get_tools_by_name

    tools = get_tools_by_name(["calculator"])
    assert len(tools) == 1
    assert tools[0].tool_name == "calculator"


def test_get_tools_by_name_skips_unknown():
    from strands_temporal.tools import get_tools_by_name

    tools = get_tools_by_name(["calculator", "does_not_exist"])
    assert len(tools) == 1


def test_model_spec_roundtrip():
    """ModelSpec is the serialization unit across the workflow boundary."""
    from strands_temporal.agent import ModelSpec

    spec = ModelSpec(
        provider="openai_responses",
        model_id="gpt-4o",
        client_args={"api_key": "redacted"},
        params={"max_output_tokens": 1024},
        stateful=False,
    )
    d = spec.__dict__.copy()
    spec2 = ModelSpec(**d)
    assert spec2.provider == "openai_responses"
    assert spec2.model_id == "gpt-4o"
    assert spec2.params == {"max_output_tokens": 1024}


def test_workflow_input_serializable():
    from strands_temporal.agent import ModelSpec
    from strands_temporal.workflows import AgentWorkflowInput

    inp = AgentWorkflowInput(
        session_id="s1",
        user_id="u1",
        agent_name="Atlas",
        system_prompt="You are helpful.",
        model=ModelSpec(provider="openai_responses", model_id="gpt-4o"),
    )
    d = inp.__dict__.copy()
    inp2 = AgentWorkflowInput(**d)
    assert inp2.session_id == "s1"
    assert inp2.model.model_id == "gpt-4o"


def test_activity_input_serializable():
    from strands_temporal.activities import RunAgentTurnInput
    from strands_temporal.agent import ModelSpec

    payload = RunAgentTurnInput(
        agent_name="Atlas",
        system_prompt="p",
        model_spec=ModelSpec(provider="openai_responses", model_id="gpt-4o"),
        tool_names=["calculator"],
        history=[{"role": "user", "content": "hi"}],
        prompt="hello",
        max_tool_calls_per_turn=8,
    )
    assert payload.tool_names == ["calculator"]
    assert payload.history[0]["content"] == "hi"


def test_temporal_agent_requires_explicit_model():
    """Rule #1: TemporalAgent must reject implicit defaults."""
    from strands_temporal.agent import TemporalAgent

    with pytest.raises(ValueError, match="explicit model"):
        TemporalAgent(name="x", model=None)


def test_provider_table_known_providers():
    from strands_temporal.agent import _provider_name

    class FakeAnthropic: ...
    FakeAnthropic.__module__ = "strands.models.anthropic"
    FakeAnthropic.__name__ = "AnthropicModel"
    assert _provider_name(FakeAnthropic()) == "anthropic"


def test_provider_table_unknown_raises():
    from strands_temporal.agent import _provider_name

    class FakeUnknown:
        pass

    with pytest.raises(ValueError, match="Cannot extract ModelSpec"):
        _provider_name(FakeUnknown())


def test_invoke_async_signature_matches_rule_3():
    """Rule #3: TemporalAgent.invoke_async takes exactly one positional arg (prompt).

    Mirrors Strands' own Agent.invoke_async(prompt) so workflow code reads
    naturally: ``await self.agent.invoke_async(prompt)``.
    """
    import inspect

    from strands_temporal.agent import TemporalAgent

    sig = inspect.signature(TemporalAgent.invoke_async)
    params = list(sig.parameters.values())
    # self, prompt — no other positional args.
    assert len(params) == 2
    assert params[0].name == "self"
    assert params[1].name == "prompt"
    # prompt must be positional (no * separator before it).
    assert params[1].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD


def test_invoke_async_requires_workflow_context():
    """Rule #3 corollary: invoke_async must raise outside a workflow."""
    from strands_temporal.agent import TemporalAgent

    class FakeModel:
        config = {"model_id": "fake"}
        client_args = {}

    agent = TemporalAgent(
        name="x",
        model=FakeModel(),
        history=[],
    )

    async def _try_invoke() -> None:
        await agent.invoke_async("hi")

    with pytest.raises(RuntimeError, match="within a Temporal workflow"):
        asyncio.run(_try_invoke())


def test_workflow_loop_calls_invoke_async():
    """Rule #3: @workflow.run uses ``await self.agent.invoke_async(prompt)``.

    We inspect the source of StrandsAgentWorkflow.run to assert the
    exact syntactic form. This is a guardrail so future refactors
    can't silently move the LLM call out of the activity.
    """
    import inspect

    from strands_temporal.workflows import StrandsAgentWorkflow

    source = inspect.getsource(StrandsAgentWorkflow.run)
    assert "await self.agent.invoke_async(" in source, (
        "Workflow run method must use ``await self.agent.invoke_async(...)`` "
        "per rule #3."
    )


# ── Rule #4 tests ────────────────────────────────────────────────────────
def test_strands_plugin_metadata_includes_session():
    """Rule #4: StrandsPlugin tags RPCs with agent + session + model metadata."""
    from strands_temporal.plugin import StrandsPlugin

    p = StrandsPlugin(agent_name="Atlas", session_id="demo-123", model_provider="openai_responses")
    md = p.metadata()
    assert md["x-strands-agent-name"] == "Atlas"
    assert md["x-strands-session-id"] == "demo-123"
    assert md["x-strands-model-provider"] == "openai_responses"
    assert "x-strands-version" in md


def test_strands_plugin_strips_empties():
    """Empty values get filtered out — Temporal chokes on empty headers."""
    from strands_temporal.plugin import StrandsPlugin

    p = StrandsPlugin(agent_name="", session_id="only-session")
    md = p.metadata()
    assert "x-strands-agent-name" not in md
    assert md["x-strands-session-id"] == "only-session"


def test_strands_plugin_configure_client_is_defensive():
    """configure_client should never raise — it does best-effort metadata injection."""
    from strands_temporal.plugin import StrandsPlugin

    p = StrandsPlugin(agent_name="x")

    # Object with no metadata/headers attr → returned unchanged.
    class Bare:
        pass

    out = p.configure_client(Bare())
    assert isinstance(out, Bare)

    # Object with a metadata dict → values merged.
    class WithMetadata:
        metadata = {"existing": b"value"}

    out = p.configure_client(WithMetadata())
    assert out.metadata["existing"] == b"value"
    assert b"x-strands-agent-name" in [v if isinstance(v, bytes) else v.encode() for v in out.metadata.values()] \
        or any(v == p.agent_name for v in out.metadata.values())


def test_run_worker_attaches_strands_plugin():
    """Rule #4: Client.connect in run_worker.py passes plugins=[StrandsPlugin(...)]."""
    import inspect

    from strands_temporal import run_worker

    source = inspect.getsource(run_worker)
    assert "Client.connect(" in source
    assert "plugins=[" in source, "run_worker must pass plugins=[...] to Client.connect"
    assert "StrandsPlugin" in source or "default_plugin" in source


def test_run_workflow_attaches_strands_plugin():
    """Rule #4: Client.connect in run_workflow.py passes plugins=[StrandsPlugin(...)]."""
    import inspect

    from strands_temporal import run_workflow

    source = inspect.getsource(run_workflow)
    assert "Client.connect(" in source
    assert "plugins=[" in source, "run_workflow must pass plugins=[...] to Client.connect"
    assert "StrandsPlugin" in source or "default_plugin" in source


def test_default_plugin_uses_env_vars(monkeypatch):
    """default_plugin() reads MODEL_PROVIDER / AGENT_NAME from environment."""
    monkeypatch.setenv("MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("AGENT_NAME", "Hermes")
    from strands_temporal.plugin import default_plugin

    p = default_plugin(session_id="s")
    md = p.metadata()
    assert md["x-strands-agent-name"] == "Hermes"
    assert md["x-strands-session-id"] == "s"
    assert md["x-strands-model-provider"] == "anthropic"


# ── Rule #5 tests ────────────────────────────────────────────────────────
def _discover_activity_defn_names() -> list[str]:
    """Parse activities.py source and return names of all @activity.defn functions.

    Uses ``ast`` so we don't need to import the module (which requires
    temporalio). Robust to whitespace / comment changes.
    """
    import ast
    import os

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    activities_path = os.path.join(here, "strands_temporal", "activities.py")
    with open(activities_path) as f:
        tree = ast.parse(f.read())

    activity_names: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            # @activity.defn
            if isinstance(decorator, ast.Attribute) and decorator.attr == "defn":
                activity_names.append(node.name)
            # @activity.defn(name="...")
            elif (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and decorator.func.attr == "defn"
            ):
                activity_names.append(node.name)
    return activity_names


def _discover_tool_function_names() -> list[str]:
    """Parse tools.py source and return names of all @tool-decorated functions."""
    import ast
    import os

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tools_path = os.path.join(here, "strands_temporal", "tools.py")
    with open(tools_path) as f:
        tree = ast.parse(f.read())

    tool_names: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            # @tool
            if isinstance(decorator, ast.Name) and decorator.id == "tool":
                tool_names.append(node.name)
            # @tool(name="...")
            elif (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Name)
                and decorator.func.id == "tool"
            ):
                tool_names.append(node.name)
    return tool_names


def test_all_activities_list_exists_and_includes_run_agent_turn():
    """Rule #5: ALL_ACTIVITIES exists and contains the @activity.defn function."""
    from strands_temporal.activities import ALL_ACTIVITIES

    assert isinstance(ALL_ACTIVITIES, list)
    assert len(ALL_ACTIVITIES) >= 1
    names = {a.__name__ for a in ALL_ACTIVITIES}
    assert "run_agent_turn" in names


def test_every_activity_defn_is_in_all_activities():
    """Rule #5: every @activity.defn in activities.py is registered in ALL_ACTIVITIES.

    This catches the failure mode where someone adds a new
    ``@activity.defn`` function but forgets to append it to
    ``ALL_ACTIVITIES`` — the worker would silently never invoke it.
    """
    activity_defn_names = set(_discover_activity_defn_names())
    # Sanity: we expect at least run_agent_turn to be present.
    assert "run_agent_turn" in activity_defn_names

    from strands_temporal.activities import ALL_ACTIVITIES

    registered_names = {a.__name__ for a in ALL_ACTIVITIES}

    missing = activity_defn_names - registered_names
    assert not missing, (
        f"Rule #5 violation: these @activity.defn functions are not "
        f"registered in ALL_ACTIVITIES: {sorted(missing)}. "
        f"Add them to activities.ALL_ACTIVITIES so run_worker.py picks "
        f"them up automatically."
    )


def test_no_tool_function_in_all_activities():
    """Rule #5: pure @tool functions must NEVER be registered as activities."""
    tool_names = set(_discover_tool_function_names())
    assert "calculator" in tool_names  # sanity
    assert "current_time" in tool_names

    from strands_temporal.activities import ALL_ACTIVITIES

    registered_names = {a.__name__ for a in ALL_ACTIVITIES}

    overlap = tool_names & registered_names
    assert not overlap, (
        f"Rule #5 violation: these are @tool functions but appear in "
        f"ALL_ACTIVITIES (must NEVER happen): {sorted(overlap)}"
    )


def test_run_worker_uses_all_activities_constant():
    """Rule #5: run_worker.py must reference ALL_ACTIVITIES (no hardcoded list)."""
    import inspect

    from strands_temporal import run_worker

    source = inspect.getsource(run_worker)
    assert "ALL_ACTIVITIES" in source, (
        "run_worker.py must pass activities=ALL_ACTIVITIES to Worker(...) "
        "per rule #5 — no hardcoded activity lists."
    )
    assert "activities=[" in source and "activities=ALL_ACTIVITIES" in source


def test_run_worker_source_never_references_tool_names():
    """Rule #5 corollary: tool function names must never appear in run_worker source.

    This catches the failure mode where someone copy-pastes a tool name
    into the activities list. Stricter than the previous test because
    it catches string-form references too.
    """
    import inspect

    from strands_temporal import run_worker
    from strands_temporal.tools import default_tool_names

    source = inspect.getsource(run_worker)
    for tool_name in default_tool_names():
        assert tool_name not in source, (
            f"Rule #5 violation: tool '{tool_name}' appears in run_worker.py. "
            f"Tools are NOT activities and must never be registered as such."
        )


# ── Rule #6 tests ────────────────────────────────────────────────────────
def test_activity_as_tool_requires_timeout_positional():
    """Rule #6: activity_as_tool REQUIRES an explicit start_to_close_timeout.

    Calling without it raises TypeError (Python's missing-argument
    error) — the rule is enforced at the function-signature level.
    """
    from strands_temporal.activity_tool import activity_as_tool

    async def some_activity(x: int) -> int:
        return x

    with pytest.raises(TypeError):
        # No start_to_close_timeout kwarg → TypeError.
        activity_as_tool(some_activity, name="some_activity")  # type: ignore[call-arg]


def test_activity_as_tool_rejects_none_timeout():
    """Rule #6: passing start_to_close_timeout=None raises ValueError."""
    from strands_temporal.activity_tool import activity_as_tool

    async def some_activity(x: int) -> int:
        return x

    with pytest.raises(ValueError, match="start_to_close_timeout"):
        activity_as_tool(
            some_activity,
            start_to_close_timeout=None,  # type: ignore[arg-type]
        )


def test_activity_as_tool_rejects_non_timedelta_timeout():
    """Rule #6: start_to_close_timeout must be a timedelta, not a number."""
    from strands_temporal.activity_tool import activity_as_tool

    async def some_activity(x: int) -> int:
        return x

    with pytest.raises(TypeError, match="timedelta"):
        activity_as_tool(
            some_activity,
            start_to_close_timeout=30,  # type: ignore[arg-type]
        )


def test_activity_as_tool_rejects_non_callable():
    """activity_as_tool must reject non-callable activity_func."""
    from strands_temporal.activity_tool import activity_as_tool
    from datetime import timedelta

    with pytest.raises(TypeError, match="callable"):
        activity_as_tool(
            "not a function",  # type: ignore[arg-type]
            start_to_close_timeout=timedelta(seconds=30),
        )


def test_activity_as_tool_returns_tool_with_timeout_metadata():
    """Rule #6: has_explicit_timeout() returns True for tools built by activity_as_tool."""
    from datetime import timedelta

    from strands_temporal.activity_tool import activity_as_tool, has_explicit_timeout

    async def my_activity(url: str) -> str:
        return f"fetched {url}"

    wrapped = activity_as_tool(
        my_activity,
        name="my_activity",
        description="Demo activity.",
        start_to_close_timeout=timedelta(seconds=30),
    )
    assert has_explicit_timeout(wrapped)
    assert wrapped.__start_to_close_timeout__ == timedelta(seconds=30)  # type: ignore[attr-defined]


def test_activity_as_tool_uses_activity_name_as_default():
    """If no name is given, the tool is named after the activity function."""
    from datetime import timedelta

    from strands_temporal.activity_tool import activity_as_tool, has_explicit_timeout

    async def fetch_url(url: str) -> str:
        return url

    wrapped = activity_as_tool(
        fetch_url,
        start_to_close_timeout=timedelta(seconds=10),
    )
    assert wrapped.__name__ == "fetch_url"
    assert has_explicit_timeout(wrapped)


def test_activity_as_tool_is_keyword_only_timeout():
    """Rule #6: start_to_close_timeout must be kw-only — no positional pass-through.

    Prevents the failure mode where someone forgets the kwarg name and
    passes a positional value that gets interpreted as some other arg.
    """
    import inspect
    from datetime import timedelta

    from strands_temporal.activity_tool import activity_as_tool

    sig = inspect.signature(activity_as_tool)
    timeout_param = sig.parameters["start_to_close_timeout"]
    assert timeout_param.kind == inspect.Parameter.KEYWORD_ONLY
    assert timeout_param.default is inspect.Parameter.empty  # no default


# ── Rule #7 tests ────────────────────────────────────────────────────────
def test_interrupt_record_to_response_content():
    """Rule #7: InterruptRecord builds the proper InterruptResponseContent dict."""
    from strands_temporal.shared import InterruptRecord

    intr = InterruptRecord(id="abc-123", name="for_delete_tool", reason="APPROVAL")
    content = intr.to_response_content("A")

    assert content == {
        "interruptResponse": {
            "interruptId": "abc-123",
            "response": "A",
        }
    }


def test_agent_turn_result_is_interrupt_property():
    """Rule #7: is_interrupt is True iff stop_reason=='interrupt' and interrupts is non-empty."""
    from strands_temporal.shared import AgentTurnResult, InterruptRecord

    # No interrupts → not an interrupt.
    r1 = AgentTurnResult(turn_number=1, response_text="hello", stopped_reason="end_turn")
    assert r1.is_interrupt is False

    # stop_reason='interrupt' but no interrupts → False (degenerate).
    r2 = AgentTurnResult(turn_number=1, response_text="", stopped_reason="interrupt", interrupts=[])
    assert r2.is_interrupt is False

    # Proper interrupt state.
    r3 = AgentTurnResult(
        turn_number=1,
        response_text="",
        stopped_reason="interrupt",
        interrupts=[InterruptRecord(id="i1", name="for_delete", reason="APPROVAL")],
    )
    assert r3.is_interrupt is True


def test_build_response_contents_collects_all_interrupts():
    """Rule #7: build_response_contents maps every interrupt to its response."""
    from strands_temporal.shared import AgentTurnResult, InterruptRecord

    result = AgentTurnResult(
        turn_number=1,
        response_text="",
        stopped_reason="interrupt",
        interrupts=[
            InterruptRecord(id="i1", name="for_delete", reason="APPROVAL"),
            InterruptRecord(id="i2", name="for_email", reason="RECIPIENT"),
            InterruptRecord(id="i3", name="for_payment", reason="AMOUNT"),
        ],
    )

    contents = result.build_response_contents({"i1": "A", "i2": "alice@x.com", "i3": 100})

    # All three interrupts collected (rule #7: "collect ALL interrupts").
    assert len(contents) == 3
    by_id = {c["interruptResponse"]["interruptId"]: c["interruptResponse"]["response"] for c in contents}
    assert by_id == {"i1": "A", "i2": "alice@x.com", "i3": 100}


def test_build_response_contents_raises_when_missing():
    """Rule #7 corollary: must answer every interrupt before resuming."""
    from strands_temporal.shared import AgentTurnResult, InterruptRecord

    result = AgentTurnResult(
        turn_number=1,
        response_text="",
        stopped_reason="interrupt",
        interrupts=[
            InterruptRecord(id="i1", name="for_delete", reason="APPROVAL"),
            InterruptRecord(id="i2", name="for_email", reason="RECIPIENT"),
        ],
    )

    # Only answered i1 — should raise.
    with pytest.raises(KeyError, match="i2"):
        result.build_response_contents({"i1": "A"})


def test_run_agent_turn_input_has_hitl_fields():
    """Rule #7: RunAgentTurnInput carries interrupt_responses + interrupt_state."""
    import dataclasses
    from strands_temporal.activities import RunAgentTurnInput

    fields = {f.name for f in dataclasses.fields(RunAgentTurnInput)}
    assert "interrupt_responses" in fields
    assert "interrupt_state" in fields


def test_workflow_exposes_hitl_signal_and_query():
    """Rule #7: workflow has hitl_response signal + get_pending_interrupts query."""
    import inspect

    from strands_temporal.workflows import StrandsAgentWorkflow

    # hitl_response must be a workflow.signal method.
    assert hasattr(StrandsAgentWorkflow, "hitl_response")
    sig = inspect.signature(StrandsAgentWorkflow.hitl_response)
    # self + responses arg.
    assert len(sig.parameters) == 2
    assert "responses" in sig.parameters

    # get_pending_interrupts must be a workflow.query method.
    assert hasattr(StrandsAgentWorkflow, "get_pending_interrupts")


def test_workflow_loop_implements_hitl_loop():
    """Rule #7: @workflow.run contains the rule's loop pattern.

    Inspects the source of StrandsAgentWorkflow.run for:
      - reading last_result.is_interrupt
      - awaiting the hitl_response signal
      - calling build_response_contents(...)
      - calling invoke_async(...) on resume
    """
    import inspect

    from strands_temporal.workflows import StrandsAgentWorkflow

    source = inspect.getsource(StrandsAgentWorkflow.run)
    assert "is_interrupt" in source, "rule #7: workflow must check result.is_interrupt"
    assert "build_response_contents" in source, "rule #7: workflow must build InterruptResponseContent list"
    # The resume branch uses await self.agent.invoke_async(...) per rule #3.
    assert source.count("await self.agent.invoke_async(") >= 2, (
        "rule #7: invoke_async must be called twice — once for the user prompt, "
        "once for the HITL resume."
    )


def test_temporal_agent_invoke_async_accepts_responses_list():
    """Rule #7: invoke_async's parameter accepts both str and list[dict].

    Same single positional argument, just different types per mode.
    """
    import inspect

    from strands_temporal.agent import TemporalAgent

    sig = inspect.signature(TemporalAgent.invoke_async)
    params = list(sig.parameters.values())
    # Still (self, prompt) — rule #3 syntactic form preserved.
    assert len(params) == 2
    assert params[1].name == "prompt"
    # The annotation is now a Union (str | list[dict]).
    ann = str(params[1].annotation)
    assert "str" in ann and ("list" in ann or "List" in ann or "dict" in ann)


# ── Rule #8 tests ────────────────────────────────────────────────────────
def _workflow_source() -> str:
    """Return the source of workflows.py for AST inspection."""
    import os

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    workflows_path = os.path.join(here, "strands_temporal", "workflows.py")
    with open(workflows_path) as f:
        return f.read()


def _forbidden_call_names() -> dict[str, list[str]]:
    """Map of forbidden patterns to the qualified name fragments that trigger them.

    Rule #8 forbids any I/O, datetime.now(), random, or env reads inside
    workflow methods. This map is what the AST scanner looks for.
    """
    return {
        # Env reads
        "env_read": ["os.getenv", "os.environ", "load_dotenv"],
        # Time
        "time_now": ["datetime.now", "datetime.utcnow", "time.time", "time.sleep"],
        # Random
        "random": ["random.", "secrets."],
        # File I/O
        "file_io": ["open(", "pathlib.Path", ".read(", ".write("],
        # Network
        "network": [
            "requests.", "urllib.", "httpx.", "aiohttp.",
            "socket.", "http.client",
        ],
    }


def _scan_for_forbidden_calls(source: str, filename: str) -> list[str]:
    """Walk the AST and return human-readable descriptions of any forbidden call.

    Only flags calls whose textual source contains a forbidden name
    fragment. Comments and string literals are tolerated (we walk AST
    nodes, not raw text, so docstrings/comments are skipped).
    """
    import ast

    tree = ast.parse(source, filename=filename)
    forbidden = _forbidden_call_names()
    findings: list[str] = []

    def _name_of(node: ast.AST) -> str:
        """Best-effort dotted name for a Call.func node."""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = _name_of(node.value)
            return f"{base}.{node.attr}" if base else node.attr
        return ""

    for node in ast.walk(tree):
        # Module-level imports — flag any of the forbidden imports.
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                full = f"{node.module}.{alias.name}" if node.module else alias.name
                for patterns in forbidden.values():
                    if any(p.rstrip(".") in full for p in patterns):
                        findings.append(
                            f"{filename}:{node.lineno}: forbidden import: {full}"
                        )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                for patterns in forbidden.values():
                    if any(p.rstrip(".") in alias.name for p in patterns):
                        findings.append(
                            f"{filename}:{node.lineno}: forbidden import: {alias.name}"
                        )
        # Calls inside function bodies.
        elif isinstance(node, ast.Call):
            name = _name_of(node.func)
            for category, patterns in forbidden.items():
                for p in patterns:
                    if p in name:
                        findings.append(
                            f"{filename}:{node.lineno}: forbidden {category} call: {name}()"
                        )

    return findings


def test_workflow_module_has_zero_io_calls():
    """Rule #8: zero I/O, datetime.now, random, env reads, or load_dotenv in workflows.py.

    AST-walks the workflow module and asserts no forbidden call
    pattern appears anywhere — including module-level imports.
    """
    source = _workflow_source()
    findings = _scan_for_forbidden_calls(source, "workflows.py")

    # Filter out findings that are clearly inside strings/comments.
    # AST walk already excludes string literals, but be defensive.
    assert not findings, (
        "Rule #8 violation — workflows.py must have ZERO forbidden calls:\n  "
        + "\n  ".join(findings)
    )


def test_workflow_does_not_import_dotenv():
    """Rule #8: workflows.py must not import load_dotenv (or any dotenv symbols)."""
    import ast

    tree = ast.parse(_workflow_source())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "dotenv", (
                f"Rule #8: workflows.py must not import dotenv (line {node.lineno}). "
                f"load_dotenv() belongs in run_worker.py / run_workflow.py entrypoints."
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "dotenv", (
                    f"Rule #8: workflows.py must not import dotenv (line {node.lineno})."
                )


def test_workflow_input_carries_activity_config():
    """Rule #8: AgentWorkflowInput carries activity_timeout_seconds + max_activity_attempts.

    The client reads env vars and passes these as dataclass fields,
    so the workflow never needs to call os.getenv().
    """
    import dataclasses

    from strands_temporal.workflows import AgentWorkflowInput

    fields = {f.name for f in dataclasses.fields(AgentWorkflowInput)}
    assert "activity_timeout_seconds" in fields, (
        "AgentWorkflowInput must carry activity_timeout_seconds — "
        "rule #8 forbids env reads in workflow code."
    )
    assert "max_activity_attempts" in fields, (
        "AgentWorkflowInput must carry max_activity_attempts — "
        "rule #8 forbids env reads in workflow code."
    )


def test_build_temporal_agent_takes_config_from_input():
    """Rule #8: _build_temporal_agent reads config from input, not from env."""
    import inspect

    from strands_temporal.workflows import _build_temporal_agent

    source = inspect.getsource(_build_temporal_agent)
    # No env reads in this helper.
    assert "os.getenv" not in source, (
        "Rule #8 violation: _build_temporal_agent must not call os.getenv(). "
        "Read activity_timeout_seconds / max_activity_attempts from "
        "AgentWorkflowInput instead."
    )
    # Pulls from init_input explicitly.
    assert "init_input.activity_timeout_seconds" in source
    assert "init_input.max_activity_attempts" in source


def test_run_workflow_passes_activity_config_to_input():
    """Rule #8 corollary: the client (run_workflow.py) reads env vars and passes them in.

    This is where env reads are ALLOWED (process startup, not workflow code).
    """
    import inspect

    from strands_temporal import run_workflow

    source = inspect.getsource(run_workflow)
    # Client reads env vars for activity config.
    assert 'os.getenv("AGENT_ACTIVITY_TIMEOUT"' in source, (
        "run_workflow.py must read AGENT_ACTIVITY_TIMEOUT from env and pass to AgentWorkflowInput"
    )
    assert 'os.getenv("AGENT_ACTIVITY_ATTEMPTS"' in source, (
        "run_workflow.py must read AGENT_ACTIVITY_ATTEMPTS from env and pass to AgentWorkflowInput"
    )


# ── Rule #9 tests ────────────────────────────────────────────────────────
def test_temporal_agent_messages_aliases_history():
    """Rule #9: TemporalAgent.messages is an alias for the shared history list."""
    from strands_temporal.agent import TemporalAgent

    class FakeModel:
        config = {"model_id": "fake"}
        client_args = {}

    agent = TemporalAgent(name="x", model=FakeModel(), history=[])
    assert agent.messages is agent.history
    # Mutating via messages must be visible via history (same list).
    agent.messages.append({"role": "user", "content": "hi"})
    assert agent.history[-1]["content"] == "hi"


def test_workflow_input_has_max_messages_field():
    """Rule #9: AgentWorkflowInput carries max_messages_before_continue_as_new (history length)."""
    import dataclasses

    from strands_temporal.workflows import AgentWorkflowInput

    fields = {f.name for f in dataclasses.fields(AgentWorkflowInput)}
    assert "max_messages_before_continue_as_new" in fields, (
        "AgentWorkflowInput must have max_messages_before_continue_as_new — "
        "rule #9 thresholds on history length, not turn count."
    )


def test_workflow_run_signature_matches_rule_9():
    """Rule #9: workflow.run accepts (prompt, messages) — exactly the
    signature produced by ``workflow.continue_as_new(prompt, self.agent.messages)``.
    """
    import inspect

    from strands_temporal.workflows import StrandsAgentWorkflow

    sig = inspect.signature(StrandsAgentWorkflow.run)
    params = list(sig.parameters.values())
    # self, prompt, messages — exactly 3 parameters (self + 2 positional args).
    assert len(params) == 3, (
        f"rule #9: StrandsAgentWorkflow.run must accept (prompt, messages) — "
        f"got {len(params)} params: {[p.name for p in params]}"
    )
    assert params[1].name == "prompt", f"expected second arg 'prompt', got {params[1].name!r}"
    assert params[2].name == "messages", f"expected third arg 'messages', got {params[2].name!r}"


def test_workflow_checks_history_length_after_invoke_async():
    """Rule #9: the threshold check uses len(self.agent.messages) AFTER invoke_async."""
    import inspect

    from strands_temporal.workflows import StrandsAgentWorkflow

    source = inspect.getsource(StrandsAgentWorkflow.run)
    # The history-length check uses self.agent.messages.
    assert "len(self.agent.messages)" in source, (
        "rule #9: workflow must check len(self.agent.messages) for the "
        "continue-as-new threshold"
    )
    # The check appears AFTER an invoke_async call.
    invoke_pos = source.find("invoke_async(")
    check_pos = source.find("len(self.agent.messages)")
    assert invoke_pos > 0 and check_pos > invoke_pos, (
        "rule #9: history-length check must come AFTER invoke_async"
    )


def test_workflow_continue_as_new_call_matches_rule_9():
    """Rule #9: the exact call is workflow.continue_as_new(prompt, self.agent.messages).

    Source-inspects the workflow to assert the literal pattern. Extra
    arguments beyond the rule's two would mean we deviated.
    """
    import inspect
    import re

    from strands_temporal.workflows import StrandsAgentWorkflow

    source = inspect.getsource(StrandsAgentWorkflow.run)
    # Find every continue_as_new(...) call in the workflow.
    pattern = re.compile(r"workflow\.continue_as_new\s*\(([^)]+)\)", re.DOTALL)
    matches = pattern.findall(source)
    assert matches, "workflow.run must call workflow.continue_as_new(...)"

    # At least one call must match rule #9's literal pattern.
    rule9_matched = False
    for args in matches:
        # Strip newlines and whitespace for comparison.
        norm = " ".join(args.split())
        # Must be: prompt, list(self.agent.messages)  — exactly two positional args.
        if (
            "request.text" in norm
            and "list(self.agent.messages)" in norm
            and norm.count(",") == 1
        ):
            rule9_matched = True
            break
    assert rule9_matched, (
        "rule #9 violation: workflow.continue_as_new must be called exactly as\n"
        "    workflow.continue_as_new(prompt, list(self.agent.messages))\n"
        "with no extra positional args. Found calls: " + repr(matches)
    )


def test_workflow_uses_memo_for_init_input_persistence():
    """Rule #9: config persists across continue-as-new via Temporal memo."""
    import inspect

    from strands_temporal.workflows import StrandsAgentWorkflow, init_input_memo_payload

    # The helper exists and serializes init_input.
    assert callable(init_input_memo_payload)

    # __init__ reads from info.memo.
    init_source = inspect.getsource(StrandsAgentWorkflow.__init__)
    assert "info.memo" in init_source, (
        "rule #9: __init__ must read init_input from info.memo so config "
        "survives continue-as-new"
    )


def test_run_workflow_passes_memo_on_start():
    """Rule #9 corollary: the client writes init_input to memo on first start."""
    import inspect

    from strands_temporal import run_workflow

    source = inspect.getsource(run_workflow)
    assert "init_input_memo_payload" in source, (
        "run_workflow.py must call init_input_memo_payload() to serialize config"
    )
    assert "memo=" in source, (
        "run_workflow.py must pass memo=... to client.start_workflow()"
    )
    # First-start args are (empty prompt, empty messages) per rule #9 signature.
    assert 'args=["", []]' in source or "args=['', []]" in source, (
        "rule #9: run_workflow.py must start with empty prompt + empty messages "
        "(args=['<empty>', []]) so run(prompt, messages) matches the rule signature"
    )


# ── Rule #10 tests ───────────────────────────────────────────────────────
def test_temporal_mcp_client_is_context_manager():
    """Rule #10: TemporalMCPClient must be a context manager so its
    ``__exit__`` (which disconnects from MCP) runs even on exception.

    AbstractContextManager guarantees ``__enter__`` and ``__exit__``;
    we assert both are present and ``__exit__`` exists.
    """
    import inspect

    from strands_temporal.mcp_client import TemporalMCPClient

    # Subclass of AbstractContextManager ⇒ has __enter__ and __exit__.
    from contextlib import AbstractContextManager
    assert issubclass(TemporalMCPClient, AbstractContextManager), (
        "TemporalMCPClient must subclass AbstractContextManager so its "
        "__exit__ runs in finally (rule #10)."
    )

    # Both dunder methods are defined and have the right shape.
    assert hasattr(TemporalMCPClient, "__enter__")
    assert hasattr(TemporalMCPClient, "__exit__")
    enter_sig = inspect.signature(TemporalMCPClient.__enter__)
    exit_sig = inspect.signature(TemporalMCPClient.__exit__)
    # __exit__ takes (exc_type, exc_val, exc_tb) per Python protocol.
    assert list(exit_sig.parameters) == ["self", "exc_type", "exc_val", "exc_tb"], (
        "TemporalMCPClient.__exit__ must accept (exc_type, exc_val, exc_tb) "
        "so it can forward shutdown to the underlying MCPClient.stop()."
    )


def test_temporal_mcp_client_exposes_activities_and_tools():
    """Rule #10: ``TemporalMCPClient`` exposes ``.activities`` and ``.tools`` lists."""
    from strands_temporal.mcp_client import TemporalMCPClient

    for attr in ("activities", "tools"):
        assert hasattr(TemporalMCPClient, attr), (
            f"TemporalMCPClient must expose .{attr} (rule #10)"
        )


def test_temporal_mcp_client_exit_calls_stop():
    """Rule #10: __exit__ must call stop() on the underlying MCPClient — that's the disconnect."""
    import inspect

    from strands_temporal.mcp_client import TemporalMCPClient

    source = inspect.getsource(TemporalMCPClient.__exit__)
    assert "_mcp_client.stop(" in source, (
        "rule #10 violation: TemporalMCPClient.__exit__ must call "
        "self._mcp_client.stop(...) to disconnect the MCP transport. "
        "This is what guarantees disconnect-in-finally semantics."
    )


def test_run_worker_uses_temporal_mcp_client():
    """Rule #10: run_worker.py must use TemporalMCPClient in a `with` block."""
    import inspect

    from strands_temporal import run_worker

    source = inspect.getsource(run_worker)
    assert "TemporalMCPClient" in source, (
        "run_worker.py must import and use TemporalMCPClient (rule #10)."
    )
    # The pattern must be `with TemporalMCPClient(...)` so __exit__ runs.
    assert "with TemporalMCPClient(" in source, (
        "rule #10 violation: TemporalMCPClient must be used inside a `with` "
        "block so __exit__ (and therefore MCP disconnect) runs in finally."
    )
    # MCP activities must be registered with the Worker.
    assert "mcp.activities" in source or "mcp.activities)" in source or "mcp.activities " in source, (
        "rule #10: MCP activities must be appended to the worker's activities list"
    )


def test_run_worker_logs_disconnect_on_mcp_exit():
    """Rule #10 corollary: log line confirms MCP disconnect happened."""
    import inspect

    from strands_temporal.mcp_client import TemporalMCPClient

    source = inspect.getsource(TemporalMCPClient.__exit__)
    assert "TemporalMCPClient_disconnected" in source, (
        "TemporalMCPClient.__exit__ should log a disconnect line so operators "
        "can verify the MCP transport was closed."
    )
