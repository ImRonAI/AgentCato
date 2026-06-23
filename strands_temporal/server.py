"""FastAPI HTTP/WebSocket server exposing the Strands-Temporal workflow.

Run with::

    uvicorn strands_temporal.server:app --host 0.0.0.0 --port 8000

Or via the entrypoint script::

    strands-temporal-server

Endpoints
---------
- ``POST /sessions``                          — start a new conversation workflow
- ``POST /sessions/{sid}/messages``           — send a user message (signal)
- ``POST /sessions/{sid}/hitl``               — submit HITL responses
- ``POST /sessions/{sid}/cancel``             — cancel the workflow
- ``GET  /sessions/{sid}/history``            — query conversation history
- ``GET  /sessions/{sid}/state``              — query workflow state
- ``GET  /sessions/{sid}/interrupts``         — list pending HITL interrupts
- ``WS   /sessions/{sid}/stream``             — WebSocket: live assistant replies

The server is a thin facade over ``run_workflow.py``'s CLI logic. It
deliberately does NOT re-implement Temporal client logic — it reuses
``_connect``, the session-id helpers, and the same env-var wiring.

Streaming notes
---------------
The WebSocket endpoint polls ``get_state`` and ``get_history`` once per
second to surface new assistant turns in real time. This is a simple,
robust approach that doesn't require streaming-activity support. If
you need lower latency, swap the polling loop for Temporal's
``workflow`` describe + custom update signals.
"""
from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("strands_temporal.server")


# ── Lazy imports for FastAPI / Temporal client ─────────────────────────────
# Imported inside functions so the module loads on systems without
# these packages installed (e.g. docs builds). Tests can import this
# module without triggering the heavy deps.
def _get_fastapi():
    try:
        from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
        from fastapi.responses import JSONResponse
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI server requires `pip install fastapi pydantic uvicorn`. "
            "Install with: pip install 'strands-temporal[server]'"
        ) from exc
    return FastAPI, HTTPException, WebSocket, WebSocketDisconnect, JSONResponse, BaseModel, Field


def _get_temporal_client():
    from temporalio.client import Client

    return Client


# ── Pydantic request / response schemas ────────────────────────────────────
def _schemas():
    """Build pydantic models lazily so this module imports without FastAPI."""
    _, _, _, _, _, BaseModel, Field = _get_fastapi()

    class StartSessionRequest(BaseModel):
        user_id: str = Field(default="anonymous", description="User identifier")
        agent_name: str | None = Field(default=None)
        system_prompt: str | None = Field(default=None)

    class StartSessionResponse(BaseModel):
        session_id: str
        workflow_id: str
        run_id: str

    class MessageRequest(BaseModel):
        text: str = Field(min_length=1, max_length=32_000)
        metadata: dict[str, Any] = Field(default_factory=dict)

    class HitlRequest(BaseModel):
        """Map of interrupt_id -> user response value."""
        responses: dict[str, Any]

    class StateResponse(BaseModel):
        session_id: str
        user_id: str
        agent_name: str
        turn_count: int
        total_input_tokens: int
        total_output_tokens: int
        history_length: int = 0
        cancelled: bool
        awaiting_hitl: bool

    class HistoryMessage(BaseModel):
        role: str
        content: str

    class HistoryResponse(BaseModel):
        session_id: str
        messages: list[HistoryMessage]

    class PendingInterrupt(BaseModel):
        id: str
        name: str
        reason: Any | None = None

    return (
        StartSessionRequest, StartSessionResponse, MessageRequest,
        HitlRequest, StateResponse, HistoryMessage, HistoryResponse,
        PendingInterrupt,
    )


# ── App factory ────────────────────────────────────────────────────────────
def create_app() -> Any:
    """Construct the FastAPI app. Imports FastAPI lazily."""
    (
        FastAPI, HTTPException, WebSocket, WebSocketDisconnect, JSONResponse,
        BaseModel, Field,
    ) = _get_fastapi()
    Client = _get_temporal_client()

    (
        StartSessionRequest, StartSessionResponse, MessageRequest,
        HitlRequest, StateResponse, HistoryMessage, HistoryResponse,
        PendingInterrupt,
    ) = _schemas()

    # ── Helpers (shared with run_workflow.py logic) ───────────────────
    from strands_temporal.agent import ModelSpec
    from strands_temporal.plugin import StrandsPlugin
    from strands_temporal.shared import TurnRequest
    from strands_temporal.workflows import AgentWorkflowInput, init_input_memo_payload

    def _session_to_workflow_id(session_id: str) -> str:
        return f"strands-agent-{session_id}"

    async def _connect(session_id: str | None = None) -> Any:
        address = os.getenv("TEMPORAL_ADDRESS", "localhost:7233")
        namespace = os.getenv("TEMPORAL_NAMESPACE", "default")
        return await Client.connect(
            address,
            namespace=namespace,
            plugins=[StrandsPlugin(
                agent_name=os.getenv("AGENT_NAME", "Atlas"),
                session_id=session_id or "",
                model_provider=os.getenv("MODEL_PROVIDER", "openai_responses"),
            )],
        )

    def _build_default_model() -> Any:
        """Same model-resolution as run_workflow.py:cmd_start."""
        provider = os.getenv("MODEL_PROVIDER", "openai_responses").lower()
        if provider == "openai_responses":
            from strands.models.openai_responses import OpenAIResponsesModel
            client_args: dict[str, Any] = {}
            if api_key := os.getenv("OPENAI_API_KEY"):
                client_args["api_key"] = api_key
            return OpenAIResponsesModel(
                client_args=client_args,
                model_id=os.getenv("OPENAI_MODEL", "gpt-4o"),
                params={"max_output_tokens": 4096},
            )
        # Defer to activity-side factory for other providers.
        from strands_temporal.agent import _build_model_from_spec as factory
        from strands_temporal.agent import ModelSpec as Spec
        if provider == "anthropic":
            return factory(Spec(
                provider="anthropic",
                model_id=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
                client_args={},
                params={"max_tokens": 4096},
            ))
        if provider == "bedrock":
            return factory(Spec(
                provider="bedrock",
                model_id=os.getenv("BEDROCK_MODEL", "anthropic.claude-sonnet-4-5-20250929-v1:0"),
                client_args={"region_name": os.getenv("AWS_REGION", "us-east-1")},
                params={},
            ))
        if provider == "ollama":
            return factory(Spec(
                provider="ollama",
                model_id=os.getenv("OLLAMA_MODEL", "llama3.1"),
                client_args={"host": os.getenv("OLLAMA_HOST", "http://localhost:11434")},
                params={},
            ))
        raise ValueError(f"Unknown MODEL_PROVIDER={provider!r}")

    @asynccontextmanager
    async def lifespan(app: Any):
        # Connect once on startup, reuse across requests.
        app.state.temporal_client = await _connect()
        logger.info("server_started address=%s", os.getenv("TEMPORAL_ADDRESS"))
        yield
        logger.info("server_stopped")

    app = FastAPI(
        title="Strands-Temporal Agent Server",
        version="0.1.0",
        description=(
            "HTTP/WebSocket facade over the durable Strands + Temporal "
            "agent workflow. Start conversations, send messages, handle "
            "human-in-the-loop interrupts, and stream replies."
        ),
        lifespan=lifespan,
    )

    # ── Routes ─────────────────────────────────────────────────────────
    @app.post("/sessions", response_model=StartSessionResponse)
    async def start_session(req: StartSessionRequest) -> Any:
        client: Client = app.state.temporal_client
        workflow_id = _session_to_workflow_id(req.user_id + "-" + _new_session_id())
        live_model = _build_default_model()
        spec = ModelSpec.from_model(live_model)
        input_args = AgentWorkflowInput(
            session_id=workflow_id,
            user_id=req.user_id,
            agent_name=req.agent_name or os.getenv("AGENT_NAME", "Atlas"),
            system_prompt=req.system_prompt or os.getenv(
                "SYSTEM_PROMPT",
                "You are a helpful AI assistant with access to tools.",
            ),
            model=spec,
            max_messages_before_continue_as_new=int(
                os.getenv("MAX_MESSAGES_BEFORE_CONTINUE_AS_NEW", "200")
            ),
            activity_timeout_seconds=int(os.getenv("AGENT_ACTIVITY_TIMEOUT", "300")),
            max_activity_attempts=int(os.getenv("AGENT_ACTIVITY_ATTEMPTS", "3")),
        )
        handle = await client.start_workflow(
            "StrandsAgentWorkflow",
            args=["", []],
            id=workflow_id,
            task_queue=os.getenv("TEMPORAL_TASK_QUEUE", "strands-temporal"),
            execution_timeout=_timedelta(days=365),
            memo=init_input_memo_payload(input_args),
        )
        return StartSessionResponse(
            session_id=workflow_id,
            workflow_id=workflow_id,
            run_id=handle.result_run_id,
        )

    @app.post("/sessions/{sid}/messages")
    async def send_message(sid: str, req: MessageRequest) -> JSONResponse:
        client: Client = app.state.temporal_client
        handle = client.get_workflow_handle(_session_to_workflow_id(sid))
        await handle.signal("user_message", TurnRequest(text=req.text, metadata=req.metadata))
        return JSONResponse({"status": "queued", "session_id": sid})

    @app.post("/sessions/{sid}/hitl")
    async def send_hitl(sid: str, req: HitlRequest) -> JSONResponse:
        client: Client = app.state.temporal_client
        handle = client.get_workflow_handle(_session_to_workflow_id(sid))
        await handle.signal("hitl_response", req.responses)
        return JSONResponse({"status": "queued", "session_id": sid})

    @app.post("/sessions/{sid}/cancel")
    async def cancel(sid: str) -> JSONResponse:
        client: Client = app.state.temporal_client
        handle = client.get_workflow_handle(_session_to_workflow_id(sid))
        await handle.signal("cancel")
        return JSONResponse({"status": "cancel_signal_sent", "session_id": sid})

    @app.get("/sessions/{sid}/history", response_model=HistoryResponse)
    async def history(sid: str) -> Any:
        client: Client = app.state.temporal_client
        handle = client.get_workflow_handle(_session_to_workflow_id(sid))
        try:
            msgs = await handle.query("get_history")
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"workflow not found: {exc}")
        return HistoryResponse(
            session_id=sid,
            messages=[HistoryMessage(role=m.get("role", "?"), content=m.get("content", "")) for m in msgs],
        )

    @app.get("/sessions/{sid}/state", response_model=StateResponse)
    async def state(sid: str) -> Any:
        client: Client = app.state.temporal_client
        handle = client.get_workflow_handle(_session_to_workflow_id(sid))
        try:
            st = await handle.query("get_state")
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"workflow not found: {exc}")
        return StateResponse(**st)

    @app.get("/sessions/{sid}/interrupts", response_model=list[PendingInterrupt])
    async def interrupts(sid: str) -> Any:
        client: Client = app.state.temporal_client
        handle = client.get_workflow_handle(_session_to_workflow_id(sid))
        try:
            data = await handle.query("get_pending_interrupts")
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"workflow not found: {exc}")
        return [PendingInterrupt(**i) for i in data]

    @app.websocket("/sessions/{sid}/stream")
    async def stream(websocket: WebSocket, sid: str) -> None:
        """Stream new assistant replies over WebSocket.

        Protocol:
          - Client connects.
          - Server sends ``{"event": "ready"}``.
          - On each new assistant message, server sends
            ``{"event": "message", "role": "assistant", "content": "..."}``.
          - Server sends ``{"event": "interrupt", "interrupts": [...]}`` when
            HITL interrupts become available.
          - Server sends ``{"event": "done"}`` when the workflow ends.

        The client sends ``{"type": "message", "text": "..."}`` to enqueue
        user messages and ``{"type": "hitl", "responses": {...}}`` to
        answer interrupts.
        """
        await websocket.accept()
        client: Client = app.state.temporal_client
        handle = client.get_workflow_handle(_session_to_workflow_id(sid))
        await websocket.send_json({"event": "ready", "session_id": sid})

        async def poll_state():
            """Background task: surface new assistant turns + interrupts."""
            last_turn = -1
            last_interrupt_count = -1
            while True:
                await asyncio.sleep(1.0)
                try:
                    st = await handle.query("get_state")
                    if st.get("turn_count", 0) != last_turn:
                        last_turn = st["turn_count"]
                        msgs = await handle.query("get_history")
                        if msgs and msgs[-1].get("role") == "assistant":
                            await websocket.send_json({
                                "event": "message",
                                "role": "assistant",
                                "content": msgs[-1]["content"],
                            })
                    if st.get("awaiting_hitl", False):
                        ints = await handle.query("get_pending_interrupts")
                        if len(ints) != last_interrupt_count:
                            last_interrupt_count = len(ints)
                            await websocket.send_json({
                                "event": "interrupt",
                                "interrupts": ints,
                            })
                except Exception as exc:
                    logger.debug("stream_poll_error: %s", exc)
                    await websocket.send_json({"event": "error", "detail": str(exc)})
                    return

        poll_task = asyncio.create_task(poll_state())
        try:
            while True:
                payload = await websocket.receive_json()
                kind = payload.get("type")
                if kind == "message":
                    await handle.signal(
                        "user_message",
                        TurnRequest(text=payload["text"], metadata=payload.get("metadata", {})),
                    )
                elif kind == "hitl":
                    await handle.signal("hitl_response", payload.get("responses", {}))
                elif kind == "cancel":
                    await handle.signal("cancel")
                elif kind == "ping":
                    await websocket.send_json({"event": "pong"})
                else:
                    await websocket.send_json({"event": "error", "detail": f"unknown type: {kind}"})
        except WebSocketDisconnect:
            logger.info("websocket_disconnect sid=%s", sid)
        finally:
            poll_task.cancel()

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok"})

    return app


# Module-level ASGI app for uvicorn: `uvicorn strands_temporal.server:app`
try:
    app = create_app()
except RuntimeError:
    # FastAPI not installed — module still importable for tests.
    app = None


# ── Helpers ────────────────────────────────────────────────────────────────
def _new_session_id() -> str:
    """Generate a short unique session suffix."""
    import uuid
    return uuid.uuid4().hex[:12]


def _timedelta(**kwargs: int) -> Any:
    from datetime import timedelta
    return timedelta(**kwargs)


# ── CLI entrypoint ─────────────────────────────────────────────────────────
def main() -> None:
    import uvicorn
    host = os.getenv("SERVER_HOST", "0.0.0.0")
    port = int(os.getenv("SERVER_PORT", "8000"))
    log_level = os.getenv("LOG_LEVEL", "info").lower()
    logging.basicConfig(level=log_level.upper())
    uvicorn.run(
        "strands_temporal.server:app",
        host=host,
        port=port,
        log_level=log_level,
        reload=False,
    )


if __name__ == "__main__":
    main()
