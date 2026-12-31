"""Behaviour of the LangGraph version: loop, retry cap, checkpoint resume and HITL."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from dataclasses import replace

import pytest

from src.config import ROOT, Settings
from src.graph import SupportAssistant
from src.linear_chain import build_linear_chain, run_linear
from src.llm import REFUSAL, OllamaUnavailableError, UsageTracker, get_chat_model

WEAK_Q = "What is the refund policy for annual plan?"
NO_ANSWER_Q = "Can Quillstack teleport quantum invoices to Mars?"
CREATE_Q = "Please create a ticket: our CSV export is blocked and we cannot download invoices."


def test_loop_retries_on_weak_docs(assistant: SupportAssistant) -> None:
    turn = assistant.ask(WEAK_Q, "t-loop")
    values = turn.state["values"]
    assert values["retry_count"] == 1
    assert values["doc_grade"] == "relevant"
    assert values["rewritten_query"]
    assert "30 days" in values["final_answer"]
    assert "yearly-commitment-terms.md" in values["final_answer"]


def test_max_retries_stops(assistant: SupportAssistant) -> None:
    tracker = UsageTracker()
    turn = assistant.ask(NO_ANSWER_Q, "t-cap", callbacks=[tracker])
    values = turn.state["values"]
    assert values["retry_count"] == assistant.settings.max_retries == 3
    assert values["doc_grade"] == "weak"
    assert values["final_answer"] == REFUSAL
    # 4 grades + 3 rewrites + 1 answer: bounded, never an infinite loop.
    assert tracker.calls == 8


def test_retry_cap_is_configurable(settings: Settings) -> None:
    bot = SupportAssistant(replace(settings, max_retries=1))
    try:
        assert bot.ask(NO_ANSWER_Q, "t-cap1").state["values"]["retry_count"] == 1
    finally:
        bot.close()


def test_checkpoint_resume(settings: Settings) -> None:
    """Kill a real child process mid-graph, then resume the thread in this process."""
    SupportAssistant(settings).close()  # build the index before the child starts
    env = {
        **os.environ,
        "MOCK_MODE": "true",
        "CHROMA_DIR": str(settings.chroma_dir),
        "CHECKPOINT_DB": str(settings.checkpoint_db),
        "TICKETS_DB": str(settings.tickets_db),
        "SIMULATE_CRASH_AT": "rewrite_query",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "src.demo", "--crash-worker", "t-crash"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 137, proc.stderr[-2000:]

    bot = SupportAssistant(settings)
    try:
        snap = bot.graph.get_state(bot.config("t-crash"))
        assert snap.next == ("rewrite_query",)
        assert snap.values["doc_grade"] == "weak"
        tracker = UsageTracker()
        turn = bot.resume("t-crash", callbacks=[tracker])
        assert "30 days" in turn.state["values"]["final_answer"]
        # rewrite + grade + answer. The pre-crash grade call is not repeated.
        assert tracker.calls == 3
    finally:
        bot.close()


def test_hitl_blocks_write_until_approved(assistant: SupportAssistant) -> None:
    turn = assistant.ask(CREATE_Q, "t-hitl")
    assert turn.status == "awaiting_approval"
    assert turn.proposed_action and turn.proposed_action["kind"] == "create_ticket"
    assert assistant.tickets.count() == 0
    assert assistant.snapshot("t-hitl")["next"] == ["human_approval"]

    done = assistant.decide("t-hitl", approved=True)
    assert done.status == "completed"
    assert assistant.tickets.count() == 1
    ticket = assistant.tickets.get(1)
    assert ticket is not None and ticket["status"] == "open" and ticket["priority"] == "high"
    assert done.answer == "Ticket #1 created."


def test_hitl_rejection_does_not_write(assistant: SupportAssistant) -> None:
    assistant.ask(CREATE_Q, "t-reject")
    turn = assistant.decide("t-reject", approved=False)
    assert turn.state["values"]["approval_status"] == "rejected"
    assert assistant.tickets.count() == 0
    assert "Nothing was written" in (turn.answer or "")


def test_linear_chain_has_no_retry(assistant: SupportAssistant) -> None:
    chain = build_linear_chain(assistant.search.store, assistant.llm, assistant.settings.top_k)
    tracker = UsageTracker()
    result = run_linear(chain, WEAK_Q, [tracker])
    assert tracker.calls == 1 and result.retries == 0
    assert "yearly-commitment-terms.md" not in result.sources
    # The one-pass chain answers from the monthly policy: a confident wrong answer.
    assert "14 days" in result.answer and "30 days" not in result.answer


def test_plain_question_does_not_pause(assistant: SupportAssistant) -> None:
    turn = assistant.ask("How long is a password reset link valid?", "t-plain")
    assert turn.status == "completed"
    assert "30 minutes" in (turn.answer or "")
    assert turn.state["values"]["retry_count"] == 0


def test_update_ticket_goes_through_approval(assistant: SupportAssistant) -> None:
    assistant.ask(CREATE_Q, "t-up")
    assistant.decide("t-up", approved=True)
    turn = assistant.ask("Please update ticket #1 to resolved", "t-up")
    assert turn.status == "awaiting_approval"
    assert turn.proposed_action == {
        **turn.proposed_action,
        "kind": "update_ticket",
        "ticket_id": 1,
        "changes": {"status": "resolved"},
    }
    assert assistant.tickets.get(1)["status"] == "open"  # type: ignore[index]
    assistant.decide("t-up", approved=True)
    assert assistant.tickets.get(1)["status"] == "resolved"  # type: ignore[index]


def test_execute_action_retries_transient_tool_failure(
    assistant: SupportAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_apply = assistant.tickets.apply
    calls = {"n": 0}

    def flaky(action):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_apply(action)

    monkeypatch.setattr(assistant.tickets, "apply", flaky)
    assistant.ask(CREATE_Q, "t-flaky")
    turn = assistant.decide("t-flaky", approved=True)
    assert calls["n"] == 2
    assert assistant.tickets.count() == 1
    assert turn.answer == "Ticket #1 created."


def test_apply_is_idempotent(assistant: SupportAssistant) -> None:
    action = {
        "action_id": "same-id",
        "kind": "create_ticket",
        "title": "t",
        "description": "d",
        "priority": "low",
    }
    first = assistant.tickets.apply(action)  # type: ignore[arg-type]
    second = assistant.tickets.apply(action)  # type: ignore[arg-type]
    assert first["ticket_id"] == second["ticket_id"] and second["duplicate"] is True
    assert assistant.tickets.count() == 1


def test_real_mode_without_ollama_gives_clear_error(settings: Settings) -> None:
    real = replace(settings, mock_mode=False, ollama_base_url="http://127.0.0.1:9")
    with pytest.raises(OllamaUnavailableError, match="MOCK_MODE=true"):
        get_chat_model(real)
