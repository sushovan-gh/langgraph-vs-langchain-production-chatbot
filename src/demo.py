"""Three scripted scenarios that show what the graph does and the linear chain cannot.

Usage: `python -m src.demo` (all scenarios) or `python -m src.demo --scenario B`.

A) Weak retrieval: the linear chain answers from the wrong article; the graph grades the
   documents as weak, rewrites the query, loops back and answers from the right one.
B) Crash and resume: a child process is killed with os._exit in the middle of the loop;
   a fresh process resumes the same thread_id from the SQLite checkpoint.
C) Human in the loop: a ticket request pauses before the database write; approve writes
   exactly one row, reject writes nothing.

Why the demo uses its own temp databases: it must be repeatable and must never leave demo
tickets or threads in the databases that the UI and API use.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import tempfile
import uuid
from dataclasses import replace
from pathlib import Path

from src.config import ROOT, Settings
from src.graph import SupportAssistant
from src.linear_chain import build_linear_chain, run_linear
from src.llm import MOCK_WEAK_TRIGGER, OllamaUnavailableError

WEAK_QUESTION = "What is the refund policy for annual plan?"
assert MOCK_WEAK_TRIGGER in WEAK_QUESTION.lower()


def banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)


def scenario_a(settings: Settings) -> None:
    banner("SCENARIO A - weak retrieval: linear chain vs LangGraph loop")
    assistant = SupportAssistant(settings)
    try:
        chain = build_linear_chain(assistant.search.store, assistant.llm, settings.top_k)
        print(f"Question: {WEAK_QUESTION}")
        print(
            "Ground truth (yearly-commitment-terms.md): full refund within 30 days, then pro-rata credit.\n"
        )
        lin = run_linear(chain, WEAK_QUESTION)
        print("--- Linear LCEL chain (retrieve -> generate, one pass) ---")
        print(f"sources : {lin.sources}")
        print(f"retries : {lin.retries}")
        print(f"answer  : {lin.answer}\n", flush=True)
        print(
            "--- LangGraph (retrieve -> grade -> rewrite -> retrieve ... -> generate) ---",
            flush=True,
        )
        turn = assistant.ask(WEAK_QUESTION, f"demo-a-{uuid.uuid4().hex[:6]}")
        values = turn.state["values"]
        print(f"rewritten_query : {values.get('rewritten_query')}")
        print(f"sources         : {[d['source'] for d in values['documents']]}")
        print(f"retry_count     : {values['retry_count']}  doc_grade: {values['doc_grade']}")
        print(f"answer          : {values['final_answer']}")
        ok_graph = "30 days" in (values["final_answer"] or "")
        ok_lin = "30 days" in lin.answer
        print(f"\nContains the 30-day fact -> linear: {ok_lin}, langgraph: {ok_graph}")
    finally:
        assistant.close()


def _crash_worker(thread_id: str) -> None:
    """Child process body for scenario B; SIMULATE_CRASH_AT makes it die mid-graph."""
    assistant = SupportAssistant(Settings.from_env())
    assistant.ask(WEAK_QUESTION, thread_id)
    print("worker finished without crashing (SIMULATE_CRASH_AT was not set)")


def scenario_b(settings: Settings) -> None:
    banner("SCENARIO B - kill the process mid-run, resume from the SQLite checkpoint")
    thread_id = f"demo-b-{uuid.uuid4().hex[:6]}"
    env = {
        **os.environ,
        "MOCK_MODE": "true" if settings.mock_mode else "false",
        "CHROMA_DIR": str(settings.chroma_dir),
        "CHECKPOINT_DB": str(settings.checkpoint_db),
        "TICKETS_DB": str(settings.tickets_db),
        "SIMULATE_CRASH_AT": "rewrite_query",
    }
    print(
        f"thread_id={thread_id}. Starting a worker process that will be killed before rewrite_query...",
        flush=True,
    )
    proc = subprocess.run(
        [sys.executable, "-m", "src.demo", "--crash-worker", thread_id],
        cwd=ROOT,
        env=env,
        check=False,
    )
    print(f"worker exit code: {proc.returncode} (137 = killed, no cleanup ran)\n", flush=True)

    assistant = SupportAssistant(settings)  # a brand-new process-level object, same DB file
    try:
        cfg = assistant.config(thread_id)
        history = list(assistant.graph.get_state_history(cfg))
        snap = assistant.graph.get_state(cfg)
        print(f"checkpoints saved before the crash: {len(history)}")
        print(
            f"last saved state: retry_count={snap.values.get('retry_count')} doc_grade={snap.values.get('doc_grade')}"
        )
        print(f"next node to run: {list(snap.next)}")
        print(
            "Resuming with graph.invoke(None, config) - retrieve and grade are NOT re-run:\n",
            flush=True,
        )
        turn = assistant.resume(thread_id)
        print(f"\nanswer after resume: {turn.state['values']['final_answer']}")
        print(f"checkpoints now: {len(list(assistant.graph.get_state_history(cfg)))}")
    finally:
        assistant.close()


def scenario_c(settings: Settings) -> None:
    banner("SCENARIO C - human-in-the-loop approval before a database write")
    assistant = SupportAssistant(settings)
    try:
        for decision in (True, False):
            thread_id = f"demo-c-{uuid.uuid4().hex[:6]}"
            question = (
                "Please create a ticket: our CSV export is blocked and we cannot download invoices."
            )
            before = assistant.tickets.count()
            turn = assistant.ask(question, thread_id)
            print(f"\nthread_id={thread_id}\nuser: {question}")
            print(f"status: {turn.status}")
            print(f"proposed_action: {turn.proposed_action}")
            print(
                f"tickets in DB while paused: {assistant.tickets.count()} (before: {before})",
                flush=True,
            )
            label = "APPROVE" if decision else "REJECT"
            print(f"reviewer clicks {label} -> graph resumes with Command(resume=...)", flush=True)
            turn = assistant.decide(thread_id, approved=decision, reviewer="demo-reviewer")
            print(f"assistant: {turn.answer}")
            print(f"tickets in DB after {label.lower()}: {assistant.tickets.count()}")
    finally:
        assistant.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the three LangGraph demo scenarios.")
    parser.add_argument("--scenario", choices=["A", "B", "C", "all"], default="all")
    parser.add_argument("--crash-worker", metavar="THREAD_ID", help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="  [log] %(name)s | %(message)s", stream=sys.stdout
    )
    for noisy in ("httpx", "chromadb", "sentence_transformers", "support.ingest"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.crash_worker:
        _crash_worker(args.crash_worker)
        return

    base = Settings.from_env()
    tmp = Path(tempfile.mkdtemp(prefix="support-demo-"))
    settings = replace(base, checkpoint_db=tmp / "checkpoints.db", tickets_db=tmp / "tickets.db")
    mode = (
        "MOCK (deterministic fake LLM, hashing embeddings)"
        if settings.mock_mode
        else f"REAL ({settings.ollama_model} via Ollama, CPU)"
    )
    print(f"Mode: {mode}\nCheckpoint DB: {settings.checkpoint_db}")
    try:
        if args.scenario in ("A", "all"):
            scenario_a(settings)
        if args.scenario in ("B", "all"):
            scenario_b(settings)
        if args.scenario in ("C", "all"):
            scenario_c(settings)
    except OllamaUnavailableError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
