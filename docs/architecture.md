# Architecture

This document explains how the two versions are wired, what is stored where, and why each
design choice was made. The README has the short version.

## Components

| Component | File | Role |
|---|---|---|
| Settings | `src/config.py` | One frozen dataclass read from `.env`; every front end uses the same values. |
| Models | `src/llm.py` | Prompts, `ChatOllama` factory with health check, deterministic `MockSupportLLM`, hashing or MiniLM embeddings, call/token tracker. |
| Index | `src/ingest.py` | Splits 9 markdown articles into 27 section chunks and stores them in a persistent Chroma collection. |
| Tools | `src/tools.py` | `DocSearch` (top-k cosine search) and `TicketStore` (SQLite, idempotent writes). |
| State | `src/state.py` | `SupportState` TypedDict that the checkpointer saves after every node. |
| Nodes | `src/nodes.py` | The 7 nodes, routing functions and rule-based ticket intent detection. |
| Graph | `src/graph.py` | Wiring, `SqliteSaver`, and the `SupportAssistant` facade used by the demo, API and UI. |
| Baseline | `src/linear_chain.py` | `retriever | prompt | llm | parser` in LCEL. |

## The graph

```mermaid
flowchart TD
    S([START]) --> R[retrieve]
    R --> G[grade_documents]
    G -->|relevant| A[generate_answer]
    G -->|weak and retry_count < MAX_RETRIES| W[rewrite_query]
    G -->|weak and budget used up| A
    W -->|retry_count + 1| R
    A --> P[propose_action]
    P -->|no ticket intent| E([END])
    P -->|create or update intent| H[human_approval<br/>interrupt]
    H -->|approved| X[execute_action<br/>RetryPolicy x3]
    H -->|rejected| E
    X --> E
```

### Per-turn state reset

A thread can hold many turns. `new_turn()` appends the new human message (the `messages`
key has an `add_messages` reducer) and resets every working field (`retry_count`,
`documents`, `proposed_action`...) so one turn's retry budget or pending action never
leaks into the next.

### Why grading uses the original question

`grade_documents` sees both the original question and the current search query, but is
asked whether the documents answer the **question**. Grading against the rewritten query
would let a bad rewrite "pass" by retrieving documents that match itself.

### Why the answer prompt is shared

Both versions call the same `ANSWER_PROMPT` with byte-identical context formatting. The
graph adds one `RETRIEVAL_NOTE` line only when it answers after using up its retry budget
with a weak grade. That line is information the linear chain cannot have, which is exactly
the architectural difference being measured.

## Checkpointing

* `SqliteSaver` writes a checkpoint after every super-step into `checkpoints.db`, keyed by
  `thread_id`.
* Turns run with `durability="sync"`, so the checkpoint is on disk before the next node
  starts. With the default asynchronous mode a hard kill could lose the last step.
* Resuming is `graph.invoke(None, {"configurable": {"thread_id": ...}})`: LangGraph loads the
  latest checkpoint and runs only the pending node(s). Scenario B kills a child process with
  `os._exit(137)` (no `finally` blocks, no flush) to prove this against a real crash.

## Human in the loop

* `propose_action` decides **what** would be written and generates an `action_id`, but writes
  nothing.
* `human_approval` calls `interrupt(payload)`. LangGraph saves the state and returns control;
  `get_state(config).interrupts` is non-empty while paused.
* The reviewer resumes with `Command(resume={"approved": true|false})`. The node runs again
  from the top and `interrupt()` now returns the decision.
* `execute_action` re-checks `approval_status == "approved"` before writing (defence in
  depth), and `TicketStore.apply` ignores an `action_id` it has already applied, so retries
  and resumes cannot double-write.

## Tool failure

`execute_action` has `RetryPolicy(max_attempts=3)`. A transient `sqlite3.OperationalError`
("database is locked") is retried automatically; the test
`test_execute_action_retries_transient_tool_failure` injects one failure and checks that
exactly one ticket is written.

## Infinite-loop protection

Two independent limits: the routing function stops rewriting after `MAX_RETRIES` (default
3), and the graph runs with `recursion_limit=40` so even a routing bug ends with an error
instead of an endless CPU bill.

## Mock mode

`MOCK_MODE=true` swaps in:

* `HashingEmbeddings`: 384-dimensional stable-hash bag of words. No torch, no download.
* `MockSupportLLM`: reads the `TASK:` line of each prompt.
  * Grading: queries containing "refund policy for annual plan" are always `weak`; otherwise
    `relevant` if at least half the query's content words appear in the documents.
  * Rewriting: a fixed rewrite for that phrase, keyword expansion otherwise.
  * Answering: refuses if a `RETRIEVAL_NOTE` is present; otherwise returns the context
    sentence with the most word overlap. This imitates a model that trusts whatever
    context it is given.

The mock exists so the mechanics are testable offline. It is scripted, so mock-mode
"results" prove wiring, not quality. Quality numbers come only from `benchmark.py` in real
mode.

## Production path

| Local choice | Production swap | Why |
|---|---|---|
| `SqliteSaver` | `PostgresSaver` (`langgraph-checkpoint-postgres`) | Many workers share one durable store; same `thread_id` API. |
| In-process API state | Stateless API pods + Postgres checkpoints | Any pod can resume any thread, including approvals that arrive hours later. |
| Chroma on disk | Managed vector DB or pgvector | Replication and backups. |
| Python logging | LangSmith or OpenTelemetry tracing | Per-node traces, token costs and replay. |
| SQLite tickets | The real ticketing system API, behind the same approval node | The approval gate does not change. |
