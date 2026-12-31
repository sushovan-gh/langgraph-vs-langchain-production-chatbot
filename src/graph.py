"""Graph wiring plus a small service facade used by the CLI demo, API and UI.

Why a facade (`SupportAssistant`): the three front ends must start turns, resume
interrupts and read checkpoints in exactly the same way. Keeping that logic here means
the FastAPI routes and Streamlit callbacks stay thin and cannot drift apart.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, RetryPolicy

from src.config import Settings
from src.ingest import build_index
from src.llm import get_chat_model
from src.nodes import (
    NodeDeps,
    make_nodes,
    make_route_after_grade,
    route_after_approval,
    route_after_propose,
)
from src.state import SupportState, new_turn
from src.tools import DocSearch, TicketStore

# Each loop iteration is three steps (retrieve, grade, rewrite), so 3 retries plus the
# answer and approval path fit comfortably; anything beyond this is a bug, not a retry.
RECURSION_LIMIT = 40


def build_graph(deps: NodeDeps, checkpointer: BaseCheckpointSaver | None) -> CompiledStateGraph:
    """Wire the cyclic graph: grade -> rewrite -> retrieve is the loop-back path.

    execute_action gets a RetryPolicy because a locked or briefly unavailable database is
    the classic transient tool failure; the write is idempotent so retrying is safe.
    """
    nodes = make_nodes(deps)
    builder = StateGraph(SupportState)
    for name, fn in nodes.items():
        if name == "execute_action":
            builder.add_node(
                name,
                fn,
                retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.05, jitter=False),
            )
        else:
            builder.add_node(name, fn)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        make_route_after_grade(deps.max_retries),
        {"rewrite_query": "rewrite_query", "generate_answer": "generate_answer"},
    )
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("generate_answer", "propose_action")
    builder.add_conditional_edges(
        "propose_action", route_after_propose, {"human_approval": "human_approval", END: END}
    )
    builder.add_conditional_edges(
        "human_approval", route_after_approval, {"execute_action": "execute_action", END: END}
    )
    builder.add_edge("execute_action", END)
    return builder.compile(checkpointer=checkpointer)


def open_checkpointer(settings: Settings) -> SqliteSaver:
    """SQLite checkpointer shared across threads (FastAPI and Streamlit use worker threads).

    SqliteSaver serialises access with its own lock, so check_same_thread=False is safe.
    """
    settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.checkpoint_db, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


@dataclass
class TurnResult:
    """What a front end needs after a turn or a resume."""

    thread_id: str
    status: Literal["completed", "awaiting_approval"]
    answer: str | None
    proposed_action: dict[str, Any] | None
    state: dict[str, Any] = field(default_factory=dict)


def message_dicts(messages: list[BaseMessage]) -> list[dict[str, str]]:
    return [{"role": m.type, "content": str(m.content)} for m in messages]


class SupportAssistant:
    """Owns the compiled graph, checkpointer and ticket store for one process."""

    def __init__(
        self,
        settings: Settings,
        llm: BaseChatModel | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> None:
        self.settings = settings
        store = build_index(settings)
        self.search = DocSearch(store, settings.top_k)
        self.tickets = TicketStore(settings.tickets_db)
        self.llm = llm or get_chat_model(settings)
        self.checkpointer = checkpointer or open_checkpointer(settings)
        self.deps = NodeDeps(self.llm, self.search, self.tickets, settings.max_retries)
        self.graph = build_graph(self.deps, self.checkpointer)

    @staticmethod
    def config(
        thread_id: str, callbacks: list[BaseCallbackHandler] | None = None
    ) -> RunnableConfig:
        cfg: RunnableConfig = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": RECURSION_LIMIT,
        }
        if callbacks:
            cfg["callbacks"] = callbacks
        return cfg

    def ask(
        self,
        question: str,
        thread_id: str | None = None,
        callbacks: list[BaseCallbackHandler] | None = None,
    ) -> TurnResult:
        """Run one user turn until it finishes or pauses for approval."""
        thread_id = thread_id or str(uuid.uuid4())
        self.graph.invoke(new_turn(question), self.config(thread_id, callbacks), durability="sync")
        return self.result(thread_id)

    def stream_ask(self, question: str, thread_id: str) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield (node_name, update) as each node finishes, for the live UI panel."""
        for chunk in self.graph.stream(
            new_turn(question), self.config(thread_id), stream_mode="updates", durability="sync"
        ):
            for node, update in chunk.items():
                yield node, update if isinstance(update, dict) else {}

    def decide(self, thread_id: str, approved: bool, reviewer: str = "reviewer") -> TurnResult:
        """Resume a paused thread with the human's decision."""
        if not self.pending_approval(thread_id):
            raise LookupError(f"thread {thread_id} is not waiting for approval")
        self.graph.invoke(
            Command(resume={"approved": approved, "reviewer": reviewer}),
            self.config(thread_id),
            durability="sync",
        )
        return self.result(thread_id)

    def resume(
        self, thread_id: str, callbacks: list[BaseCallbackHandler] | None = None
    ) -> TurnResult:
        """Continue a thread from its last checkpoint after a crash (input None = resume)."""
        self.graph.invoke(None, self.config(thread_id, callbacks), durability="sync")
        return self.result(thread_id)

    def pending_approval(self, thread_id: str) -> bool:
        snap = self.graph.get_state(self.config(thread_id))
        return bool(snap.interrupts)

    def exists(self, thread_id: str) -> bool:
        return bool(self.graph.get_state(self.config(thread_id)).values)

    def snapshot(self, thread_id: str) -> dict[str, Any]:
        """A JSON-friendly view of the latest checkpoint for the API and UI."""
        snap = self.graph.get_state(self.config(thread_id))
        values = dict(snap.values)
        values["messages"] = message_dicts(values.get("messages", []))
        return {
            "thread_id": thread_id,
            "values": values,
            "next": list(snap.next),
            "awaiting_approval": bool(snap.interrupts),
            "checkpoint_id": snap.config.get("configurable", {}).get("checkpoint_id"),
        }

    def result(self, thread_id: str) -> TurnResult:
        snap = self.snapshot(thread_id)
        values = snap["values"]
        waiting = snap["awaiting_approval"]
        last = values["messages"][-1]["content"] if values.get("messages") else None
        return TurnResult(
            thread_id=thread_id,
            status="awaiting_approval" if waiting else "completed",
            answer=last,
            proposed_action=values.get("proposed_action"),
            state=snap,
        )

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()

    def close(self) -> None:
        self.tickets.close()
        conn = getattr(self.checkpointer, "conn", None)
        if conn is not None:
            conn.close()
