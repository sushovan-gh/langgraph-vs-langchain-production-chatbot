# Results

All files here come from real runs of `benchmark.py` on an 8-core Xeon with 15 GB RAM and no GPU (CPU only), with llama3.1:8b in Ollama and all-MiniLM-L6-v2 embeddings.

| File | Contents |
|---|---|
| `benchmark.csv` | One row per question and system: outcome, retries, final grade, LLM calls, output tokens, latency, retrieved sources and the full answer. |
| `benchmark_summary.csv` | Per system and question type: accuracy, hallucination, wrong-answer and over-refusal rates, retries, calls, tokens, latency (mean, p50, max). |
| `benchmark_meta.json` | Model, embeddings, top-k, retry cap, hardware, Python version, finish time and total runtime. |
| `accuracy_by_category.png`, `latency_by_category.png` | Charts drawn from the summary. |
| `run_log.txt` | Per-question log lines from the run (timestamps are box-local, America/Los_Angeles). |
| `topk1/` | The same files for the sensitivity run with top-1 retrieval. |

Re-draw charts without a model: `python benchmark.py --plot-only` (or `--plot-only --out results/topk1 --top-k 1`).
