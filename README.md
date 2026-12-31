# LangGraph vs LangChain: a Production-Style Support Chatbot

[![CI](https://github.com/sushovan-gh/langgraph-vs-langchain-production-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/sushovan-gh/langgraph-vs-langchain-production-chatbot/actions/workflows/ci.yml) ![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![LangGraph](https://img.shields.io/badge/LangGraph-1.3-1C3C3C) ![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C) ![Ollama](https://img.shields.io/badge/Ollama-llama3.1%3A8b-000000?logo=ollama&logoColor=white) ![ChromaDB](https://img.shields.io/badge/ChromaDB-local-FF6446) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

**One support-ticket assistant, built twice: a linear LangChain (LCEL) chain and a LangGraph state machine with a retry loop, crash-safe checkpoints and a human approval gate. Then measured honestly on a CPU.**

> Part of my [AI engineering portfolio](https://github.com/sushovan-gh).

## Demo

![LangGraph vs linear chain on llama3.1:8b, CPU only: both versions answered 85.7% of 14 questions correctly; LangGraph used 3.1 LLM calls per question instead of 1.0 and was 35% slower on average (65.3 s vs 48.4 s). Unanswerable questions cost LangGraph 78.8 s vs 17.4 s.](docs/assets/hero.png)

Everything below is a real capture from `MOCK_MODE=true python -m src.demo` (full output in [docs/demo-output.txt](docs/demo-output.txt)). Mock mode uses a scripted fake LLM, so this shows the **mechanics**. The [benchmark](#benchmark-real-llama31-8b-on-cpu) shows what a real model does.

```text
SCENARIO A - weak retrieval: linear chain vs LangGraph loop
Question: What is the refund policy for annual plan?
--- Linear LCEL chain (retrieve -> generate, one pass) ---
sources : ['plans-and-pricing.md', 'refunds.md', 'refunds.md']
answer  : Our refund policy for monthly plans is simple: request a refund within 14 days ... [refunds.md]
--- LangGraph ---
  [log] support.graph | node=retrieve        retry_count=0 doc_grade=-
  [log] support.graph | node=grade_documents retry_count=0 doc_grade=weak
  [log] support.graph | rewrite 1/3: 'yearly commitment cancelled refunded 30 days start date'
  [log] support.graph | node=rewrite_query   retry_count=1 doc_grade=weak
  [log] support.graph | node=retrieve        retry_count=1 doc_grade=weak
  [log] support.graph | node=grade_documents retry_count=1 doc_grade=relevant
  [log] support.graph | node=generate_answer retry_count=1 doc_grade=relevant
answer          : If you cancel within 30 days of the start date, the full amount is refunded ... [yearly-commitment-terms.md]

SCENARIO B - kill the process mid-run, resume from the SQLite checkpoint
  [log] support.graph | node=rewrite_query SIMULATED CRASH: process killed before this node ran
worker exit code: 137 (137 = killed, no cleanup ran)
checkpoints saved before the crash: 4
next node to run: ['rewrite_query']
Resuming with graph.invoke(None, config) - retrieve and grade are NOT re-run:
  [log] support.graph | node=rewrite_query   retry_count=1 doc_grade=weak
  ...
answer after resume: If you cancel within 30 days of the start date, the full amount is refunded ...

SCENARIO C - human-in-the-loop approval before a database write
status: awaiting_approval
proposed_action: {'kind': 'create_ticket', 'title': 'Our CSV export is blocked and we cannot download invoices', 'priority': 'high', ...}
tickets in DB while paused: 0 (before: 0)
reviewer clicks APPROVE -> graph resumes with Command(resume=...)
assistant: Ticket #1 created.
tickets in DB after approve: 1
...
reviewer clicks REJECT -> graph resumes with Command(resume=...)
assistant: Ticket action rejected by the reviewer. Nothing was written to the database.
tickets in DB after reject: 1
```

## The problem: why a linear A -> B -> C flow breaks in production

A typical RAG chain is `retrieve -> prompt -> LLM -> answer`. It is easy to build and fine for demos, but it has four structural gaps:

| Failure | What happens in a linear chain | What the graph does |
|---|---|---|
| **Weak retrieval** | The model gets whatever the retriever returned and must answer from it. Users phrase things differently from the docs ("annual plan" vs "yearly commitment"). | `grade_documents` checks the context; if it is weak, `rewrite_query` loops back to `retrieve` (max 3 times). |
| **Tool failure** | An exception ends the whole request. | `execute_action` has a `RetryPolicy`; writes are idempotent, so retrying is safe. |
| **No recovery** | A crash or redeploy loses the in-flight request. | `SqliteSaver` checkpoints after every node; `invoke(None, thread_id)` resumes. |
| **Unsafe writes** | If the chain can call "create ticket", it will, every time the model decides to. | `interrupt()` pauses before any write; only an explicit approval resumes into `execute_action`. |

## When to use what

| | Plain SDK (`ollama`/`openai` client) | LangChain (LCEL) | CrewAI | LangGraph |
|---|---|---|---|---|
| **Shape** | Your own code calling a model | Linear pipelines of runnables | Role-based agents that delegate tasks | Explicit state machine (nodes, edges, cycles) |
| **Best for** | One or two prompts, full control, fewest dependencies | Simple RAG and extraction pipelines, swapping models and retrievers | Quick multi-agent prototypes where roles map to the problem | Loops, branching, long-running or resumable flows, approvals |
| **Loops / branching** | Hand-written | Limited (`RunnableBranch`), no cycles | Implicit, decided by agents | First-class, conditional edges and cycles |
| **Persistence / resume** | Build it yourself | None built in | Limited | Checkpointers (SQLite, Postgres) per `thread_id` |
| **Human approval** | Build it yourself | None built in | Human-input flag on tasks | `interrupt()` + `Command(resume=...)` |
| **Cost** | Least code to learn, most code to write | Abstraction layers to learn | Less control over call count and order | More upfront design; more LLM calls if you add grading |

**LangGraph is NOT needed for simple Q&A.** If retrieval is good and nothing is written anywhere, a 10-line LCEL chain (or the plain SDK) is cheaper, faster and easier to debug. This repo's own benchmark shows that: on direct questions both versions were 100% correct and the graph added an extra LLM call per question.

## Architecture

```mermaid
flowchart TD
    S([START]) --> R[retrieve<br/>Chroma top-k]
    R --> G[grade_documents<br/>LLM: relevant / weak]
    G -->|relevant| A[generate_answer]
    G -->|weak, retry_count < 3| W[rewrite_query]
    G -->|weak, retries used up| A
    W -->|retry_count + 1| R
    A --> P[propose_action<br/>rule-based ticket intent]
    P -->|no ticket intent| E([END])
    P -->|create / update ticket| H[human_approval<br/>interrupt]
    H -->|approved| X[execute_action<br/>SQLite write, RetryPolicy]
    H -->|rejected| E
    X --> E
    CP[(SqliteSaver<br/>checkpoints.db)] -.-|after every node| G
    T[(tickets.db)] -.- X
```

The linear baseline is `retriever | prompt | llm | parser` with the **same** retriever, answer prompt and model ([src/linear_chain.py](src/linear_chain.py)). State is a `TypedDict` with `messages, question, rewritten_query, documents, doc_grade, retry_count, proposed_action, approval_status, final_answer` (plus `action_result`). Design notes are in [docs/architecture.md](docs/architecture.md).

### Superpower 1: a cyclic graph with conditional branching

```python
# src/graph.py
builder.add_edge("retrieve", "grade_documents")
builder.add_conditional_edges(
    "grade_documents",
    make_route_after_grade(deps.max_retries),
    {"rewrite_query": "rewrite_query", "generate_answer": "generate_answer"},
)
builder.add_edge("rewrite_query", "retrieve")  # the loop-back path a linear chain does not have

# src/nodes.py
def route_after_grade(state: SupportState) -> str:
    if state.get("doc_grade") == "relevant":
        return "generate_answer"
    if state.get("retry_count", 0) >= max_retries:  # hard cap: no infinite loops
        return "generate_answer"
    return "rewrite_query"
```

When the budget runs out, `generate_answer` adds a `RETRIEVAL_NOTE` telling the model the context was graded weak, which pushes it to refuse instead of guessing.

### Superpower 2: checkpointing for crash recovery

```python
conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
graph = builder.compile(checkpointer=SqliteSaver(conn))

config = {"configurable": {"thread_id": "customer-42"}}
graph.invoke(new_turn(question), config, durability="sync")  # checkpoint written before the next node
# ... process is killed ...
graph.invoke(None, config)  # a fresh process continues from the last saved node
```

Scenario B kills a real child process with `os._exit(137)`. The resumed run made 3 LLM calls (rewrite, grade, answer), not 4, so the grading done before the crash was not repeated (asserted in `test_checkpoint_resume`).

### Superpower 3: human-in-the-loop before sensitive actions

```python
def human_approval(state, config):
    decision = interrupt({"type": "approval_request", "proposed_action": state["proposed_action"]})
    return {"approval_status": "approved" if decision.get("approved") else "rejected"}

# later, from the UI button or POST /chat/{thread_id}/approve
graph.invoke(Command(resume={"approved": True, "reviewer": "alice"}), config)
```

`propose_action` builds the write (with an `action_id`) but never executes it. While paused, the ticket table is untouched. `execute_action` checks the approval again and `TicketStore.apply` ignores an `action_id` it has already applied, so a retry or resume cannot create a duplicate ticket. Ticket intent is detected with rules, not the LLM, so a hallucination cannot start a write.

## Benchmark (real llama3.1:8b on CPU)

`python benchmark.py` runs 14 support questions through both versions with **llama3.1:8b via Ollama and all-MiniLM-L6-v2 embeddings, top-3 retrieval, on an 8-core Xeon with 15 GB RAM and no GPU**. All numbers are CPU numbers. Another process was using about one core during the run, so treat latency as indicative.

* **Questions** ([data/benchmark_questions.json](data/benchmark_questions.json)): 5 direct, 6 "weak" (worded differently from the docs, e.g. "pay for the whole year and quit", "my card was declined"), 3 unanswerable. The ground truth was written before the run, and the questions were not changed after it.
* **Scoring**: transparent keyword check (for example "30 minutes", "read-only", "recovery code"). Unanswerable questions count as correct only if the answer refuses. **No LLM judge**, so the scorer cannot share the model's blind spots.
* **Fairness**: same retriever, answer prompt, model, temperature 0 and seed. The run order alternates per question, and a warm-up call loads the model first.

| System | Questions | Correct | Weak wording correct | Unanswerable refused | Hallucination rate | Mean retries | LLM calls / question | Output tokens / question | Mean latency (CPU) | p50 latency (CPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| Linear LCEL chain | 14 | **85.7%** | 66.7% | 100% | 0.0% | 0.00 | 1.00 | 33.9 | **48.4 s** | 43.5 s |
| LangGraph | 14 | **85.7%** | 66.7% | 100% | 0.0% | 0.57 | 3.14 | 50.4 | 65.3 s | 55.0 s |

| Question type | Linear latency | LangGraph latency | LangGraph LLM calls |
|---|---|---|---|
| Direct (5) | 44.1 s | 43.5 s | 2.0 |
| Weak wording (6) | 67.4 s | 76.6 s | 2.67 |
| Unanswerable (3) | 17.4 s | 78.8 s | 6.0 |

![Accuracy by question type](results/accuracy_by_category.png)
![Latency by question type](results/latency_by_category.png)

Raw rows: [results/benchmark.csv](results/benchmark.csv), summary: [results/benchmark_summary.csv](results/benchmark_summary.csv), run metadata: [results/benchmark_meta.json](results/benchmark_meta.json) (total runtime 27 min).

### Sensitivity run: top-1 retrieval

To check whether the loop helps when first-pass retrieval is harsher, I ran the same 14 questions again with `--top-k 1`. This setting was decided before seeing its results, and the questions did not change. Same model and CPU; total runtime 19 min.

| System (top-1) | Correct | Weak wording correct | Unanswerable refused | Hallucination rate | Mean retries | LLM calls / question | Mean latency (CPU) | p50 latency (CPU) |
|---|---|---|---|---|---|---|---|---|
| Linear LCEL chain | **85.7%** | 66.7% | 100% | 0.0% | 0.00 | 1.00 | **33.1 s** | 31.5 s |
| LangGraph | **85.7%** | 66.7% | 100% | 0.0% | 0.64 | 3.29 | 49.2 s | 42.9 s |

The result was the same: a tie on accuracy, with LangGraph **49% slower**. This time the grader correctly marked the annual-plan refund question as **weak** and the graph used all 3 rewrites, but none of the rewritten queries brought "Yearly Commitment Terms" into the top-1 result, so it still answered "I don't know". The loop fired at the right moment and still could not fix the retrieval. Files: [results/topk1/](results/topk1/).

### What the numbers say (honest conclusion)

* **On this data the loop did not change a single outcome.** Both versions got the same 12 of 14 right. The grader asked for a rewrite on 2 weak questions (card declined, new phone), but the linear chain had already answered those correctly from its first retrieval.
* **The grader and the rewriter are the bottleneck, not the graph.** On "refund policy for annual plan" with top-3, llama3.1:8b graded the *monthly* refund article as **relevant**, so the loop never fired. With top-1 the grade was correct (weak), but three rewrites still missed the right article. A loop is only as good as its grade and its rewrites.
* **Llama 3.1 did not hallucinate in the linear chain.** With a strict "answer only from context" prompt, the real model refused all 3 unanswerable questions without any graph. The mock's scripted "answers from the wrong article" failure did not happen with the real model.
* **The cost is real.** LangGraph averaged 3.14 LLM calls instead of 1.0 and was **35% slower** (65.3 s vs 48.4 s mean on CPU; 49% slower in the top-1 run). The worst case is unanswerable questions: the graph spends its whole retry budget (up to 8 calls) before refusing, **4.5x slower** than the chain (78.8 s vs 17.4 s).
* **Where LangGraph clearly earns its place here is not accuracy. It's checkpoint recovery and the approval gate.** Those are about safety and operations, and the tests prove them deterministically: an unapproved write never reaches the database, and a killed process resumes without repeating finished nodes.

**I would use the retry loop** when retrieval is known to be noisy and a wrong answer is expensive, and only with a grader that has been checked on labelled examples. **I would use LangGraph without the loop** whenever the bot can write to a system of record or runs long, multi-step work. **I would not use it** for plain FAQ-style Q&A.

## Quickstart

### Mock mode (no Ollama, no model downloads)

```bash
uv venv --python 3.13 && source .venv/bin/activate
uv pip install -r requirements-ci.txt          # light: no torch
MOCK_MODE=true pytest -v                        # 26 tests
MOCK_MODE=true python -m src.demo               # scenarios A, B and C
```

For the UI and API in mock mode, install the full `requirements.txt` and set `MOCK_MODE=true` in `.env` (`cp .env.example .env`).

### Ollama mode (real model, CPU is fine)

```bash
pip install -r requirements.txt && ollama pull llama3.1:8b && streamlit run app.py
```

`requirements.txt` pulls CPU-only torch from the PyTorch CPU index. The first run downloads all-MiniLM-L6-v2 (about 90 MB) and indexes the docs automatically. If Ollama is not running, the app stops with: *"Ollama is not reachable at http://localhost:11434 ... Or set MOCK_MODE=true in .env to run the deterministic mock without Ollama."*

### Run each piece

| What | Command |
|---|---|
| Build or rebuild the vector index | `python -m src.ingest` (`--reset` to rebuild) |
| All three demos | `python -m src.demo` |
| One demo | `python -m src.demo --scenario A` (or `B`, `C`) |
| Streamlit UI | `streamlit run app.py` |
| FastAPI | `uvicorn src.api:app --reload`, then open http://localhost:8000/docs |
| Tests | `MOCK_MODE=true pytest -v` |
| Lint | `ruff check .` |
| Real benchmark (about 27 min on CPU) | `python benchmark.py` |
| Benchmark wiring check | `python benchmark.py --mock` (writes to `results/mock/`, ignored by Git) |
| Hero image from results | `python scripts/make_hero.py` |

API example:

```bash
curl -s -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message": "Please create a ticket: SSO is down", "thread_id": "t1"}'   # status: awaiting_approval
curl -s localhost:8000/chat/t1/state                                          # next: ["human_approval"]
curl -s -X POST localhost:8000/chat/t1/approve -H 'content-type: application/json' \
  -d '{"approved": true}'                                                      # "Ticket #1 created."
```

The UI shows the chat, a live panel (current node, `retry_count`, `doc_grade`, `approval_status`, `thread_id`, checkpoint id), Approve and Reject buttons when the graph is paused, and the graph drawn from `graph.get_graph()` (rendered locally with Graphviz, with the `draw_mermaid()` source next to it).

### Tests

26 tests, all offline in mock mode, including the six required ones:

| Test | Proves |
|---|---|
| `test_loop_retries_on_weak_docs` | Weak grade leads to a rewrite and a second retrieval, then a correct answer from the right article. |
| `test_max_retries_stops` | An always-weak query stops after 3 rewrites with exactly 8 LLM calls and a refusal. |
| `test_checkpoint_resume` | A child process killed with `os._exit` resumes from SQLite without repeating finished nodes. |
| `test_hitl_blocks_write_until_approved` | No ticket row exists while paused; one row after approval. |
| `test_hitl_rejection_does_not_write` | Rejection writes nothing. |
| `test_linear_chain_has_no_retry` | The chain makes one LLM call and answers from the wrong article. |

Others cover ticket updates, a transient `database is locked` failure retried by `RetryPolicy`, idempotent writes, the configurable retry cap, the clear Ollama-missing error, and the API (approve, reject, 404 and 409).

## Project structure

```text
app.py                     Streamlit UI (chat, live state panel, approve/reject, graph view)
benchmark.py               real-model comparison -> results/*.csv + *.png
src/
  config.py                settings from .env (one frozen dataclass)
  state.py                 SupportState TypedDict and per-turn reset
  llm.py                   prompts, ChatOllama factory + health check, mock LLM, embeddings, usage tracker
  ingest.py                markdown -> section chunks -> Chroma (python -m src.ingest)
  tools.py                 DocSearch and idempotent SQLite TicketStore
  nodes.py                 the 7 nodes, routing functions, ticket intent rules, transition logging
  graph.py                 graph wiring, SqliteSaver, SupportAssistant facade
  linear_chain.py          LCEL baseline
  demo.py                  scenarios A/B/C (python -m src.demo)
  api.py                   FastAPI: /chat, /chat/{id}/approve, /chat/{id}/state
data/sample_docs/          9 help-centre articles for a fictional SaaS product, Quillstack
data/benchmark_questions.json  14 questions with ground truth
tests/                     26 offline tests
docs/architecture.md       design notes; docs/demo-output.txt; docs/assets/hero.png
scripts/make_hero.py       hero card from results/benchmark_summary.csv
results/                   benchmark CSVs, charts, metadata, run log
```

The sample docs are entirely fictional. "Plans and pricing" talks about the "annual plan" a lot but says nothing about refunds, while the actual rule lives in "Yearly Commitment Terms". That is the intentionally ambiguous topic that triggers weak retrieval.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| LLM | Ollama, `llama3.1:8b` (configurable via `OLLAMA_MODEL`) | Local and free, and runs on CPU. |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface` | Small (about 90 MB) and fast on CPU. |
| Vector DB | ChromaDB, persistent on disk | No server to run. |
| Orchestration | LangGraph 1.3, LangChain core (LCEL) | The two architectures being compared. |
| Checkpoints | `langgraph-checkpoint-sqlite` | Crash-safe state with no Postgres or Redis needed. |
| Serving | FastAPI and Streamlit | API for integration, UI for demos. |
| Tooling | Python 3.13, uv, ruff, pytest, GitHub Actions | CI runs lint, tests and the demo in mock mode without torch or Ollama. |

## Interview Q&A

**1. Why not just LangChain?**
LCEL is a pipeline: data flows one way. There is no native way to say "if the documents are weak, go back to retrieval", no saved state between steps, and no pause in the middle. You can hand-write those in Python around a chain, but then you are building a state machine yourself. LangGraph is that state machine, with persistence included. For one-pass Q&A, LCEL is the better choice, as the benchmark shows.

**2. Why not CrewAI?**
CrewAI models *roles* (researcher, writer) that delegate to each other, and the agents decide the control flow. Here the control flow is the product requirement: grade, retry at most 3 times, never write without approval. That needs to be explicit, testable and deterministic, which is what a graph with conditional edges gives you. Six of the tests assert exact paths and call counts. That is hard to do when agents choose the path.

**3. How does checkpointing work?**
The graph is compiled with `SqliteSaver`. After every super-step, LangGraph serialises the full state plus the pending next nodes under the `thread_id`. `graph.invoke(None, config)` loads the latest checkpoint and continues with the pending node. I run with `durability="sync"` so the write finishes before the next node starts. Because of this, a hard kill (`os._exit`) still leaves a usable checkpoint. `get_state_history` gives time travel for debugging.

**4. How does HITL work?**
`human_approval` calls `interrupt(payload)`. LangGraph saves the state and returns control to the caller with the payload, and the API reports `awaiting_approval`. Nothing is held in memory, so the decision can come hours later from another process. `Command(resume={"approved": ...})` re-runs the node, `interrupt()` returns the decision, and the conditional edge routes to `execute_action` or `END`. The write path is also protected by an approval re-check and an idempotency key.

**5. What if the LLM loops forever?**
It can't, for three reasons. The router stops after `MAX_RETRIES=3` rewrites and answers with a "context was weak" note. The graph runs with `recursion_limit=40`, so a routing bug raises instead of spinning. And grade parsing defaults to `weak` on unclear output, which costs one bounded retry rather than an unbounded one. `test_max_retries_stops` asserts exactly 8 LLM calls in the worst case.

**6. How would you scale this to Postgres/Redis in production?**
Swap `SqliteSaver` for `PostgresSaver` (`langgraph-checkpoint-postgres`). The `thread_id` API is unchanged, and any stateless API pod can resume any thread, including approvals that arrive later. Use Redis for short-lived things: rate limits, a semantic cache of answers, and pub/sub to push "awaiting approval" events to reviewer UIs. Move Chroma to a managed vector store or pgvector, run the LLM behind a serving layer such as vLLM on a GPU, and keep the approval node unchanged in front of the real ticketing API.

## Future work

* **Postgres checkpointer** (`PostgresSaver`) for multi-worker deployments and durable approvals.
* **Redis** for answer caching, rate limiting and approval notifications.
* **LangSmith tracing** (or OpenTelemetry) for per-node traces, token counts and replaying failed threads.
* A grader calibrated on labelled examples (the benchmark shows it is the weak link), and a cheaper small model for grading.
* An LLM judge alongside the keyword scorer, with agreement reported.

## License

[MIT](LICENSE)

---

Part of my [AI engineering portfolio](https://github.com/sushovan-gh).
