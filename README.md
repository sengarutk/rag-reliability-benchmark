# RAG Reliability Benchmark — Agentic RAG + Evaluation Harness

A research-grade benchmarking harness to measure **RAG reliability tradeoffs** across retrieval/reranking/agentic policies, with reproducible multi-seed experiments and paper-style plots.

This project focuses on *systems + reliability*, not raw QA SOTA.

---

## Why this repo?

RAG pipelines are typically optimized for QA accuracy, but production deployments must optimize for:

- **Correctness**: answer is correct
- **Faithfulness**: answer is supported by retrieved evidence
- **Reliability**: low unsupported/hallucinated outputs
- **Latency**: retrieval + reranking + agentic strategies add compute cost

This benchmark makes these tradeoffs measurable via **controlled ablations + multi-seed runs**, producing:
- accuracy vs unsupported frontier
- latency vs accuracy frontier
- Pareto frontiers

---

## Key Features

### Retrieval & RAG Policies
- **Dense retrieval** (FAISS index)
- **BM25 lexical baseline**
- **Optional cross-encoder reranking**
- **Optional agentic policy**: query rewrite + second pass RAG
- **Optional extractive fallback** (when generation is verbose / unreliable)

### Evaluation Harness
- Experiment tracking in `runs/runs.csv`
- Per-run JSON artifacts saved for inspection
- Deterministic seeding
- Multi-seed reproducibility (mean ± std)

### Metrics
- `acc_exact` — exact normalized match
- `acc_fuzzy` — robust QA scoring (short gold inside longer response)
- `faithfulness` — proxy support score from retrieved context
- `unsupported_rate` — hallucination proxy derived from faithfulness threshold
- `avg_latency_s` — end-to-end avg latency per query

---

## Repo Layout
````
rag-reliability-benchmark/
data/
raw/
processed/
corpus.jsonl
faiss.index
idmap.json
runs/
runs.csv
summary_multiseed.csv
plots/
frontier_all.png
frontier_toy_qa.png
frontier_adversarial_qa.png
latency_vs_accuracy_all.png
latency_vs_accuracy_toy_qa.png
latency_vs_accuracy_adversarial_qa.png
scripts/
00_make_eval_sets.py
01_build_index.py
02_run_eval.py
03_plot_results.py
20_run_grid.py
21_summarize_results.py
22_export_summary_table.py
src/
answerer.py
config.py
dataset.py
extractive.py
metrics.py
plotting.py
rag.py
retrievers.py
utils.py
requirements.txt
README.md

````
---

## Setup (Python 3.10)

### 1) Create venv
````
python -m venv .venv
````
### 2) Activate venv
Windows PowerShell
````
.venv\Scripts\Activate.ps1
````
Linux/macOS
````
source .venv/bin/activate
````
### 3) Install dependencies
````
pip install -r requirements.txt
````
## Quickstart: Run End-to-End
### 1) Generate eval datasets
````
python -m scripts.00_make_eval_sets
````
### 2) Build index (dense retrieval)
````
python -m scripts.01_build_index
````
### 3) Run one benchmark config
Example: Dense + Rerank + Agentic

````
python -m scripts.02_run_eval --dataset toy_qa --retriever dense --top_k 5 --rerank --agentic --seed 42
````
### 4) Plot results
````
python -m scripts.03_plot_results
````
## Experiment Grid (Ablations + Multi-seed)
Run the full benchmark grid:

- datasets: toy_qa, adversarial_qa

- retrievers: dense, bm25

- top_k: {3, 5, 10}

- rerank: on/off

- agentic: on/off

````
python -m scripts.20_run_grid
````
Summarize multi-seed results:
````
python -m scripts.21_summarize_results
````
Export summary table (used for README results table):
````
python -m scripts.22_export_summary_table
````
---
## Results
- Reliability Frontier (All datasets)
- Accuracy vs unsupported (hallucination proxy). Dashed curve is Pareto frontier of mean config performance.


- Reliability Frontier (toy_qa)

- Reliability Frontier (adversarial_qa)

- Latency vs Accuracy (All datasets)

## Multi-seed Results (mean ± std)
The table below summarizes the key multi-seed experiments:
````
Dataset	Run	Retriever	top_k	Rerank	Agentic	Fuzzy Acc (↑)	Unsupported Rate (↓)	Avg Latency (s)	Faithfulness (↑)
toy_qa	multiseed	dense	5	1	0	0.7500 ± 0.0000	0.0000 ± 0.0000	0.4371 ± 0.0127	1.0000 ± 0.0000
toy_qa	multiseed	dense	5	1	1	0.7500 ± 0.0000	0.0000 ± 0.0000	0.4370 ± 0.0105	1.0000 ± 0.0000
toy_qa	multiseed	dense	5	0	0	0.5000 ± 0.0000	0.0000 ± 0.0000	0.4305 ± 0.0081	0.9000 ± 0.0000
adversarial_qa	multiseed	dense	5	1	1	1.0000 ± 0.0000	0.3333 ± 0.0000	0.4379 ± 0.0118	0.6667 ± 0.0000
````
## Key Findings
- Dense retrieval consistently outperforms BM25 on QA accuracy.

- Cross-encoder reranking improves the reliability frontier, increasing accuracy without increasing unsupported answers on toy_qa.

- Agentic query rewriting improves adversarial accuracy, but reliability failures persist (unsupported answers remain measurable).

- Pareto frontiers highlight clear systems tradeoffs:
1) higher accuracy often requires more compute (latency)

2) adversarial settings shift the frontier (robustness harder)

## Notes on Reliability Metric
This repo uses a lightweight reliability proxy:

- faithfulness: measures fraction of prediction content tokens supported by retrieved contexts

- unsupported_rate: fraction of predictions below a faithfulness threshold

This is intended for systems evaluation and trend analysis, not as a perfect semantic evaluator.

## Reproducibility
- All scripts are deterministic given a seed (--seed)

- All run configurations are logged to runs/runs.csv

- Plots can be regenerated at any time from runs.csv

- Multi-seed experiments compute mean ± std for stable comparisons

