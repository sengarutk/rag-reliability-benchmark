import subprocess
import sys
from itertools import product

PY = sys.executable

def run(cmd):
    print("\n>>", " ".join(cmd))
    subprocess.check_call(cmd)

def main():
    # ---- Phase 1: Ablation grid (single seed) ----
    seed_grid = [42]

    datasets = ["toy_qa", "adversarial_qa"]
    retrievers = ["dense", "bm25"]
    top_ks = [3, 5, 10]
    rerank_flags = [0, 1]
    agentic_flags = [0, 1]

    # sensible constraints to avoid pointless runs
    # - BM25 doesn't really benefit from rerank much (but keep once)
    # - agentic makes sense primarily with dense + rerank
    configs = []

    for dataset, retriever, top_k, rerank, agentic, seed in product(
        datasets, retrievers, top_ks, rerank_flags, agentic_flags, seed_grid
    ):
        if retriever == "bm25":
            # keep BM25 minimal
            if top_k != 5:
                continue
            if rerank == 1 or agentic == 1:
                continue

        if agentic == 1 and rerank == 0:
            # agentic without rerank is usually not worth the extra ablation
            continue

        configs.append((dataset, retriever, top_k, rerank, agentic, seed))

    for dataset, retriever, top_k, rerank, agentic, seed in configs:
        cmd = [
            PY, "-m", "scripts.02_run_eval",
            "--dataset", dataset,
            "--retriever", retriever,
            "--top_k", str(top_k),
            "--seed", str(seed),
            "--run_name", "grid"
        ]
        if rerank:
            cmd.append("--rerank")
        if agentic:
            cmd.append("--agentic")

        run(cmd)

    # ---- Phase 2: Multi-seed confirmation runs (research-grade) ----
    print("\n========== MULTI-SEED CONFIRMATION RUNS ==========")

    multi_seeds = [42, 43, 44]

    # strongest configs to multi-seed (dense only)
    best_configs = [
        ("toy_qa", "dense", 5, 0, 0),
        ("toy_qa", "dense", 5, 1, 0),
        ("toy_qa", "dense", 5, 1, 1),
        ("adversarial_qa", "dense", 5, 1, 1),
    ]

    for dataset, retriever, top_k, rerank, agentic in best_configs:
        for seed in multi_seeds:
            cmd = [
                PY, "-m", "scripts.02_run_eval",
                "--dataset", dataset,
                "--retriever", retriever,
                "--top_k", str(top_k),
                "--seed", str(seed),
                "--run_name", "multiseed"
            ]
            if rerank:
                cmd.append("--rerank")
            if agentic:
                cmd.append("--agentic")

            run(cmd)

    # plots at the end
    run([PY, "-m", "scripts.03_plot_results"])
    print("\nDone: grid + multiseed runs complete. Plots updated.")


if __name__ == "__main__":
    main()
