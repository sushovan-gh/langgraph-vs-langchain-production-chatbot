"""The seven LangGraph nodes and the routing functions between them.

Why nodes are built by a factory that closes over a `NodeDeps` object: nodes must be plain
`(state, config) -> update` functions for LangGraph, but they need a model, a search tool
and a database. Injecting them here (instead of importing globals) lets tests swap in temp
databases and lets the benchmark wrap the same nodes in a different model.
"""

from __future__ import annotations

import logging
import os
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
from langgraph.types import interrupt

from src.llm import ANSWER_PROMPT, GRADE_PROMPT, REWRITE_PROMPT, format_docs
from src.state import ProposedAction, SupportState
from src.tools import DocSearch, TicketStore

log = logging.getLogger("support.graph")

NodeFn = Callable[[SupportState, RunnableConfig], dict[str, Any]]


@dataclass
class NodeDeps:
    """Everything the nodes touch outside the state."""

    llm: BaseChatModel
    search: DocSearch
    tickets: TicketStore
    max_retries: int = 3


def traced(name: str) -> Callable[[NodeFn], NodeFn]:
    """Log every node transition with retry_count and doc_grade.

    The log line is what makes the loop visible in a terminal. The SIMULATE_CRASH_AT hook
    kills the process with os._exit (no cleanup, no exception handlers) right before the
    named node runs, which is how the demo and tests reproduce a real crash.
    """

    def decorator(fn: NodeFn) -> NodeFn:
        @wraps(fn)
        def wrapper(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
            if os.environ.get("SIMULATE_CRASH_AT") == name:
                log.warning("node=%s SIMULATED CRASH: process killed before this node ran", name)
                logging.shutdown()
                os._exit(137)
            update = fn(state, config)
            merged = {**state, **update}
            log.info(
                "node=%-15s retry_count=%s doc_grade=%s",
                name,
                merged.get("retry_count", 0),
                merged.get("doc_grade") or "-",
            )
            return update

        return wrapper

    return decorator


def parse_grade(text: str) -> Literal["relevant", "weak"]:
    """Map free-form model output to a grade, defaulting to weak when unsure.

    Defaulting to weak is the safe side: a wrong 'weak' costs one extra retrieval, a wrong
    'relevant' lets the model answer from bad context.
    """
    words = re.findall(r"[a-z]+", text.lower())
    if "weak" in words or "irrelevant" in words or "not" in words:
        return "weak"
    return "relevant" if "relevant" in words else "weak"


_CREATE = re.compile(r"\b(create|open|file|raise|submit|log)\b[\w\s]{0,20}?\bticket\b", re.I)
_UPDATE = re.compile(
    r"\b(update|change|set|close|escalate)\b[\w\s]{0,20}?\bticket\s*#?\s*(\d+)", re.I
)
_STATUS = re.compile(r"\b(open|in[_ ]progress|resolved|closed?)\b", re.I)
_PRIORITY = re.compile(r"\b(low|normal|high|urgent)\b", re.I)


def detect_ticket_action(question: str, answer: str) -> ProposedAction | None:
    """Rule-based intent detection for ticket writes.

    Deliberately not an LLM call: the write path must be deterministic and auditable, and
    a model hallucinating 'the user wants a ticket' should never be able to start one.
    The human approval step is still required for every action this returns.
    """
    update = _UPDATE.search(question)
    if update:
        changes: dict[str, str] = {}
        status = _STATUS.search(question[update.end() :])
        priority = _PRIORITY.search(question[update.end() :])
        if update.group(1).lower() == "close":
            changes["status"] = "closed"
        elif status:
            word = status.group(1).lower().replace(" ", "_")
            changes["status"] = "closed" if word == "close" else word
        if priority:
            changes["priority"] = priority.group(1).lower()
        if update.group(1).lower() == "escalate" and "priority" not in changes:
            changes["priority"] = "urgent"
        return ProposedAction(
            action_id=str(uuid.uuid4()),
            kind="update_ticket",
            ticket_id=int(update.group(2)),
            changes=changes,
        )
    if _CREATE.search(question):
        lowered = question.lower()
        if re.search(r"\b(outage|down|data loss|urgent)\b", lowered):
            priority = "urgent"
        elif re.search(r"\b(blocked|asap|cannot|can't)\b", lowered):
            priority = "high"
        else:
            priority = "normal"
        title = re.sub(
            r"^.*?\bticket\b[:\s-]*(for|about|saying|that)?\s*", "", question, flags=re.I
        )
        title = (title or question).strip().rstrip(".?!")[:80] or "Support request"
        return ProposedAction(
            action_id=str(uuid.uuid4()),
            kind="create_ticket",
            title=title[0].upper() + title[1:],
            description=f"Customer message: {question}\nAssistant answer: {answer}",
            priority=priority,
        )
    return None


def make_nodes(deps: NodeDeps) -> dict[str, NodeFn]:
    """Create the node functions bound to concrete dependencies."""
    parser = StrOutputParser()

    @traced("retrieve")
    def retrieve(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
        query = state.get("rewritten_query") or state["question"]
        return {"documents": deps.search.search(query)}

    @traced("grade_documents")
    def grade_documents(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
        chain = GRADE_PROMPT | deps.llm | parser
        raw = chain.invoke(
            {
                "question": state["question"],
                "query": state.get("rewritten_query") or state["question"],
                "context": format_docs(state.get("documents", [])),
            },
            config,
        )
        return {"doc_grade": parse_grade(raw)}

    @traced("rewrite_query")
    def rewrite_query(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
        attempt = state.get("retry_count", 0) + 1
        chain = REWRITE_PROMPT | deps.llm | parser
        raw = chain.invoke(
            {
                "question": state["question"],
                "query": state.get("rewritten_query") or state["question"],
                "attempt": attempt,
            },
            config,
        )
        new_query = (
            raw.strip().strip('"').splitlines()[0][:200] if raw.strip() else state["question"]
        )
        log.info("rewrite %d/%d: %r", attempt, deps.max_retries, new_query)
        return {"rewritten_query": new_query, "retry_count": attempt}

    @traced("generate_answer")
    def generate_answer(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
        note = ""
        if state.get("doc_grade") != "relevant":
            note = (
                "RETRIEVAL_NOTE: the grader marked these documents as weak after "
                f"{state.get('retry_count', 0)} query rewrites; they probably do not contain the answer.\n"
            )
        chain = ANSWER_PROMPT | deps.llm | parser
        answer = chain.invoke(
            {
                "retrieval_note": note,
                "question": state["question"],
                "context": format_docs(state.get("documents", [])),
            },
            config,
        ).strip()
        return {"final_answer": answer, "messages": [AIMessage(content=answer)]}

    @traced("propose_action")
    def propose_action(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
        action = detect_ticket_action(state["question"], state.get("final_answer") or "")
        if action is None:
            return {"proposed_action": None}
        return {"proposed_action": action, "approval_status": "pending"}

    @traced("human_approval")
    def human_approval(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
        # interrupt() saves a checkpoint and stops the run here. On resume the node runs
        # again from the top and interrupt() returns the human's decision instead.
        decision = interrupt(
            {
                "type": "approval_request",
                "proposed_action": state.get("proposed_action"),
                "question": "Approve this database write?",
            }
        )
        approved = (
            decision.get("approved")
            if isinstance(decision, dict)
            else str(decision).lower() in {"approve", "approved", "yes", "true"}
        )
        if approved:
            return {"approval_status": "approved"}
        msg = "Ticket action rejected by the reviewer. Nothing was written to the database."
        return {"approval_status": "rejected", "messages": [AIMessage(content=msg)]}

    @traced("execute_action")
    def execute_action(state: SupportState, config: RunnableConfig) -> dict[str, Any]:
        action = state.get("proposed_action")
        if not action or state.get("approval_status") != "approved":
            # Defence in depth: routing already prevents this, but a write must never
            # depend on a single check.
            raise PermissionError("execute_action reached without an approved action")
        result = deps.tickets.apply(action)
        verb = "created" if action["kind"] == "create_ticket" else "updated"
        msg = f"Ticket #{result['ticket_id']} {verb}."
        return {"action_result": result, "messages": [AIMessage(content=msg)]}

    return {
        "retrieve": retrieve,
        "grade_documents": grade_documents,
        "rewrite_query": rewrite_query,
        "generate_answer": generate_answer,
        "propose_action": propose_action,
        "human_approval": human_approval,
        "execute_action": execute_action,
    }


def make_route_after_grade(max_retries: int) -> Callable[[SupportState], str]:
    """Loop back while the grade is weak and retry budget remains.

    The hard cap is what stops an LLM that always says 'weak' from looping forever; the
    graph's recursion_limit is a second, coarser safety net.
    """

    def route_after_grade(state: SupportState) -> str:
        if state.get("doc_grade") == "relevant":
            return "generate_answer"
        if state.get("retry_count", 0) >= max_retries:
            log.info(
                "retry budget exhausted (%d); answering with a weak-retrieval warning", max_retries
            )
            return "generate_answer"
        return "rewrite_query"

    return route_after_grade


def route_after_propose(state: SupportState) -> str:
    """Only sensitive actions go to the human; plain Q&A ends here."""
    return "human_approval" if state.get("proposed_action") else END


def route_after_approval(state: SupportState) -> str:
    return "execute_action" if state.get("approval_status") == "approved" else END
