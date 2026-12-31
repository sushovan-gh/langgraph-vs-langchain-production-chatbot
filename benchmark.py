"""Real-model comparison of the linear chain and the LangGraph version.

Usage:
    python benchmark.py            # real mode: llama3.1:8b via Ollama + all-MiniLM-L6-v2, CPU
    python benchmark.py --mock     # wiring check with the mock LLM; writes to results/mock/
    python benchmark.py --top-k 1 --out results/topk1   # sensitivity run with tighter retrieval

Why this design:
* Both systems share the retriever, the answer prompt and the model, so the measured gap
  is the architecture (grade + rewrite loop) and nothing else.
* Questions run in alternating order (linear then graph, graph then linear) so slow drift
  in CPU speed does not favour one system.
* Correctness is a transparent keyword check against ground truth written before the run
  (data/benchmark_questions.json). No LLM judge is used, so the scorer cannot share the
  answering model's blind spots. Unanswerable questions count as correct only if refused.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import tempfile
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import ROOT, Settings
from src.graph import SupportAssistant
from src.linear_chain import build_linear_chain, run_linear
from src.llm import UsageTracker

QUESTIONS = ROOT / "data" / "benchmark_questions.json"
REFUSAL_MARKERS = (
    "don't know",
    "do not know",
    "does not contain",
    "doesn't contain",
    "no information",
    "not mentioned",
)
SYSTEMS = ("linear_chain", "langgraph")


def is_refusal(answer: str) -> bool:
    text = answer.lower().replace("\u2019", "'")
    return any(m in text for m in REFUSAL_MARKERS)


def score(answer: str, expect: list[list[str]]) -> dict[str, Any]:
    """Classify an answer as correct, wrong, over-refusal or hallucination."""
    refused = is_refusal(answer)
    if not expect:  # unanswerable
        return {
            "refused": refused,
            "correct": refused,
            "outcome": "correct_refusal" if refused else "hallucinated",
        }
    text = answer.lower()
    hit = all(any(alt.lower() in text for alt in group) for group in expect)
    if hit:
        return {"refused": refused, "correct": True, "outcome": "correct"}
    return {
        "refused": refused,
        "correct": False,
        "outcome": "over_refusal" if refused else "wrong_answer",
    }


def run(settings: Settings, out_dir: Path) -> list[dict[str, Any]]:
    questions = json.loads(QUESTIONS.read_text())
    tmp = Path(tempfile.mkdtemp(prefix="bench-"))
    # Fresh checkpoint and ticket databases: benchmark threads must not leak into the demo.
    settings = replace(
        settings, checkpoint_db=tmp / "checkpoints.db", tickets_db=tmp / "tickets.db"
    )
    assistant = SupportAssistant(settings)
    chain = build_linear_chain(assistant.search.store, assistant.llm, settings.top_k)
    # Warm-up so model load time is not charged to whichever system runs first.
    t0 = time.perf_counter()
    assistant.llm.invoke("Reply with OK.")
    assistant.search.search("warm up")
    logging.info("warm-up took %.1fs", time.perf_counter() - t0)

    rows: list[dict[str, Any]] = []
    for i, q in enumerate(questions):
        order = SYSTEMS if i % 2 == 0 else SYSTEMS[::-1]
        for system in order:
            tracker = UsageTracker()
            start = time.perf_counter()
            if system == "linear_chain":
                res = run_linear(chain, q["question"], [tracker])
                answer, retries, grade, sources = res.answer, 0, "", res.sources
            else:
                turn = assistant.ask(q["question"], f"bench-{q['id']}", callbacks=[tracker])
                values = turn.state["values"]
                answer = values.get("final_answer") or ""
                retries = int(values.get("retry_count", 0))
                grade = values.get("doc_grade") or ""
                sources = [d["source"] for d in values.get("documents", [])]
            latency = time.perf_counter() - start
            row = {
                "id": q["id"],
                "category": q["category"],
                "system": system,
                "question": q["question"],
                **score(answer, q["expect"]),
                "retries": retries,
                "final_grade": grade,
                "llm_calls": tracker.calls,
                "output_tokens": tracker.output_tokens,
                "latency_s": round(latency, 2),
                "sources": ";".join(sources),
                "answer": " ".join(answer.split()),
            }
            rows.append(row)
            logging.info(
                "%s %-12s %-16s %5.1fs calls=%d retries=%d",
                q["id"],
                system,
                row["outcome"],
                latency,
                tracker.calls,
                retries,
            )
    assistant.close()
    write_csv(out_dir / "benchmark.csv", rows)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarise(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per system and category, plus an 'all' row per system."""
    out = []
    for system in SYSTEMS:
        for category in ("direct", "weak", "unanswerable", "all"):
            sel = [
                r
                for r in rows
                if r["system"] == system and (category == "all" or r["category"] == category)
            ]
            if not sel:
                continue
            n = len(sel)
            lat = sorted(float(r["latency_s"]) for r in sel)
            unans = [r for r in sel if r["category"] == "unanswerable"]
            answerable = [r for r in sel if r["category"] != "unanswerable"]
            out.append(
                {
                    "system": system,
                    "category": category,
                    "n": n,
                    "accuracy_pct": round(100 * sum(bool(r["correct"]) for r in sel) / n, 1),
                    "hallucination_pct": round(
                        100 * sum(r["outcome"] == "hallucinated" for r in unans) / len(unans), 1
                    )
                    if unans
                    else "",
                    "wrong_answer_pct": round(
                        100
                        * sum(r["outcome"] == "wrong_answer" for r in answerable)
                        / len(answerable),
                        1,
                    )
                    if answerable
                    else "",
                    "over_refusal_pct": round(
                        100
                        * sum(r["outcome"] == "over_refusal" for r in answerable)
                        / len(answerable),
                        1,
                    )
                    if answerable
                    else "",
                    "mean_retries": round(sum(int(r["retries"]) for r in sel) / n, 2),
                    "mean_llm_calls": round(sum(int(r["llm_calls"]) for r in sel) / n, 2),
                    "mean_output_tokens": round(sum(int(r["output_tokens"]) for r in sel) / n, 1),
                    "mean_latency_s": round(sum(lat) / n, 1),
                    "p50_latency_s": round(
                        lat[n // 2] if n % 2 else (lat[n // 2 - 1] + lat[n // 2]) / 2, 1
                    ),
                    "max_latency_s": round(lat[-1], 1),
                }
            )
    return out


def plot(summary: list[dict[str, Any]], out_dir: Path, label: str) -> None:
    """Two charts: accuracy by question type, and mean latency with LLM calls annotated."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats = ["direct", "weak", "unanswerable", "all"]
    colors = {"linear_chain": "#7AA2FF", "langgraph": "#3DDCB4"}
    get = {(r["system"], r["category"]): r for r in summary}
    for metric, fname, ylabel, title in (
        (
            "accuracy_pct",
            "accuracy_by_category.png",
            "Correct answers (%)",
            "Answer correctness by question type",
        ),
        (
            "mean_latency_s",
            "latency_by_category.png",
            "Mean latency per question (s)",
            "Latency by question type",
        ),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
        width = 0.38
        for j, system in enumerate(SYSTEMS):
            xs = [i + (j - 0.5) * width for i in range(len(cats))]
            vals = [float(get[(system, c)][metric]) for c in cats]
            bars = ax.bar(xs, vals, width, label=system.replace("_", " "), color=colors[system])
            for x, v, c in zip(xs, vals, cats, strict=True):
                extra = (
                    f"\n{get[(system, c)]['mean_llm_calls']} calls"
                    if metric == "mean_latency_s"
                    else ""
                )
                ax.text(x, v, f"{v:g}{extra}", ha="center", va="bottom", fontsize=8)
            del bars
        ns = {c: get[("langgraph", c)]["n"] for c in cats}
        ax.set_xticks(range(len(cats)), [f"{c}\n(n={ns[c]})" for c in cats])
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\n{label}", fontsize=10)
        top = max(float(r[metric]) for r in summary if r["category"] in cats)
        ax.set_ylim(0, 115 if metric == "accuracy_pct" else top * 1.25)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_dir / fname)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mock", action="store_true", help="use the mock LLM (writes to results/mock/)"
    )
    parser.add_argument(
        "--top-k", type=int, default=None, help="override TOP_K for a sensitivity run"
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="output directory (default results/)"
    )
    parser.add_argument(
        "--plot-only", action="store_true", help="redraw charts from an existing benchmark.csv"
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s"
    )
    for noisy in ("httpx", "chromadb", "sentence_transformers", "support.graph"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings = replace(Settings.from_env(), mock_mode=args.mock)
    if args.top_k:
        settings = replace(settings, top_k=args.top_k)
    out_dir = args.out or ROOT / "results" / ("mock" if args.mock else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    label = (
        "mock LLM (scripted)"
        if args.mock
        else f"{settings.ollama_model} on CPU, all-MiniLM-L6-v2, top-{settings.top_k}"
    )
    if args.plot_only:
        with (out_dir / "benchmark.csv").open(newline="") as fh:
            saved = list(csv.DictReader(fh))
        for r in saved:
            r["correct"] = r["correct"] == "True"
        plot(summarise(saved), out_dir, label)
        return
    started = time.perf_counter()
    rows = run(settings, out_dir)
    summary = summarise(rows)
    write_csv(out_dir / "benchmark_summary.csv", summary)
    label = (
        "mock LLM (scripted)"
        if args.mock
        else f"{settings.ollama_model} on CPU, all-MiniLM-L6-v2, top-{settings.top_k}"
    )
    plot(summary, out_dir, label)
    meta = {
        "model": "mock" if args.mock else settings.ollama_model,
        "embeddings": "hashing (mock)" if args.mock else settings.embedding_model,
        "top_k": settings.top_k,
        "max_retries": settings.max_retries,
        "questions": len(rows) // 2,
        "hardware": "8-core Xeon, 15 GB RAM, no GPU (CPU only)",
        "python": platform.python_version(),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "total_runtime_s": round(time.perf_counter() - started, 1),
    }
    (out_dir / "benchmark_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    cols = [
        "system",
        "category",
        "n",
        "accuracy_pct",
        "hallucination_pct",
        "mean_retries",
        "mean_llm_calls",
        "mean_latency_s",
    ]
    print(" | ".join(cols))
    for r in summary:
        print(" | ".join(str(r[c]) for c in cols))


if __name__ == "__main__":
    main()
