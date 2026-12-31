"""The shared state that flows through every LangGraph node.

Why a TypedDict and not a class with methods: LangGraph checkpoints the state after every
node, so it must be plain, serialisable data. Keeping it flat also makes the live state
panel in the UI and the GET /state endpoint a direct view of what the checkpointer stores.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

DocGrade = Literal["relevant", "weak"]
ApprovalStatus = Literal["pending", "approved", "rejected"]


class RetrievedDoc(TypedDict):
    """One retrieved chunk; the source file name is what answers cite."""

    source: str
    section: str
    content: str
    score: float


class ProposedAction(TypedDict, total=False):
    """A database write that has been planned but not executed.

    `action_id` is generated once, when the action is proposed, and stored in the
    checkpoint. If the process dies after the write but before the next checkpoint, the
    resumed run reuses the same id and the ticket store ignores the duplicate.
    """

    action_id: str
    kind: Literal["create_ticket", "update_ticket"]
    ticket_id: int
    title: str
    description: str
    priority: str
    status: str
    changes: dict[str, str]


class SupportState(TypedDict, total=False):
    """Per-thread conversation state.

    `messages` uses the `add_messages` reducer so turns accumulate across the thread; every
    other key is overwritten by the node that owns it and reset at the start of each turn.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    rewritten_query: str | None
    documents: list[RetrievedDoc]
    doc_grade: DocGrade | None
    retry_count: int
    proposed_action: ProposedAction | None
    approval_status: ApprovalStatus | None
    final_answer: str | None
    action_result: dict[str, Any] | None


def new_turn(question: str) -> dict[str, Any]:
    """Input for a new user turn: append the message and clear last turn's working fields."""
    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "rewritten_query": None,
        "documents": [],
        "doc_grade": None,
        "retry_count": 0,
        "proposed_action": None,
        "approval_status": None,
        "final_answer": None,
        "action_result": None,
    }
