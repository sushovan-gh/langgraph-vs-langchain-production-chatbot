"""FastAPI backend: chat, approve/reject and state inspection over HTTP.

Endpoints:
    POST /chat                       start a turn (new or existing thread)
    POST /chat/{thread_id}/approve   resume a paused thread with approved true/false
    GET  /chat/{thread_id}/state     the latest checkpoint for that thread
    GET  /health                     liveness plus the active mode

Why the approval decision is a separate endpoint: in production the reviewer is usually
not the person chatting. The pause lives in the checkpoint, not in server memory, so the
approval can arrive minutes later, through another worker, or after a restart.

Run: `uvicorn src.api:app --reload`
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.config import Settings
from src.graph import SupportAssistant, TurnResult


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    approved: bool = True
    reviewer: str = "api-reviewer"


class TurnResponse(BaseModel):
    thread_id: str
    status: str
    answer: str | None
    proposed_action: dict[str, Any] | None
    retry_count: int
    doc_grade: str | None


def to_response(turn: TurnResult) -> TurnResponse:
    values = turn.state.get("values", {})
    return TurnResponse(
        thread_id=turn.thread_id,
        status=turn.status,
        answer=turn.answer,
        proposed_action=turn.proposed_action,
        retry_count=int(values.get("retry_count", 0)),
        doc_grade=values.get("doc_grade"),
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """App factory so tests can inject temp-directory settings."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Built at startup, not import time, so importing the module never needs Ollama.
        app.state.assistant = SupportAssistant(settings or Settings.from_env())
        yield
        app.state.assistant.close()

    app = FastAPI(title="Support Ticket Assistant (LangGraph)", version="0.1.0", lifespan=lifespan)

    def assistant(request: Request) -> SupportAssistant:
        return request.app.state.assistant

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        s = assistant(request).settings
        return {
            "status": "ok",
            "mock_mode": s.mock_mode,
            "model": "mock" if s.mock_mode else s.ollama_model,
        }

    @app.post("/chat", response_model=TurnResponse)
    def chat(body: ChatRequest, request: Request) -> TurnResponse:
        bot = assistant(request)
        if body.thread_id and bot.pending_approval(body.thread_id):
            raise HTTPException(
                409, "thread is waiting for approval; call /chat/{thread_id}/approve first"
            )
        return to_response(bot.ask(body.message, body.thread_id))

    @app.post("/chat/{thread_id}/approve", response_model=TurnResponse)
    def approve(thread_id: str, body: ApprovalRequest, request: Request) -> TurnResponse:
        bot = assistant(request)
        if not bot.exists(thread_id):
            raise HTTPException(404, "unknown thread_id")
        if not bot.pending_approval(thread_id):
            raise HTTPException(409, "thread is not waiting for approval")
        return to_response(bot.decide(thread_id, body.approved, body.reviewer))

    @app.get("/chat/{thread_id}/state")
    def state(thread_id: str, request: Request) -> dict[str, Any]:
        bot = assistant(request)
        if not bot.exists(thread_id):
            raise HTTPException(404, "unknown thread_id")
        return bot.snapshot(thread_id)

    return app


app = create_app()
