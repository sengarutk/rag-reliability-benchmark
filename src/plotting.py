import os
from typing import List, Tuple

import pandas as pd
import matplotlib.pyplot as plt

from .utils import ensure_dir


def label_row(r) -> str:
    rr = "rerank" if int(r["rerank"]) == 1 else "no-rerank"
    ag = "agentic" if int(r["agentic"]) == 1 else "no-agent"
    return f"{r['retriever']}-k{int(r['top_k'])}-{rr}-{ag}"


def pareto_frontier(points: List[Tuple[float, float]]) -> List[int]:
    """
    Pareto for:
      x = unsupported_rate  (minimize)
      y = acc_fuzzy         (maximize)
    """
    keep = []
    for i, (xi, yi) in enumerate(points):
        dominated = False
        for j, (xj, yj) in enumerate(points):
            if i == j:
                continue
            if (xj <= xi and yj >= yi) and (xj < xi or yj > yi):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return keep


def _apply_clean_axes(ax, dataset_name: str):
    # stable axes (prevents adversarial zoom weirdness)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)

    # for toy dataset, you can tighten y a bit (optional)
    if dataset_name == "toy_qa":
        ax.set_ylim(0.2, 1.05)


def _legend_outside(ax):
    # move legend outside plot area (cleaner)
    ax.legend(
        fontsize=8,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
        frameon=True
    )


def _plot_frontier(df: pd.DataFrame, out_path: str, title: str, dataset_name: str):
    df = df.copy()
    df["label"] = df.apply(label_row, axis=1)

    plt.figure(figsize=(10, 6))
    ax = plt.gca()

    # scatter per config
    for lbl, g in df.groupby("label"):
        ax.scatter(g["unsupported_rate"], g["acc_fuzzy"], label=lbl, alpha=0.85)

    ax.set_xlabel("Unsupported rate (↓)")
    ax.set_ylabel("Fuzzy accuracy (↑)")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)

    _apply_clean_axes(ax, dataset_name)

    # pareto frontier on mean-per-config
    agg = df.groupby("label", as_index=False).agg({
        "unsupported_rate": "mean",
        "acc_fuzzy": "mean",
        "avg_latency_s": "mean"
    })

    pts = list(zip(agg["unsupported_rate"].tolist(), agg["acc_fuzzy"].tolist()))
    keep = pareto_frontier(pts)
    pareto = agg.iloc[keep].sort_values("unsupported_rate")

    ax.plot(
        pareto["unsupported_rate"],
        pareto["acc_fuzzy"],
        linewidth=2.5,
        linestyle="--",
        marker="o",
        label="Pareto frontier (mean)"
    )

    # annotate ONLY pareto configs (prevents clutter)
    for _, r in pareto.iterrows():
        ax.annotate(
            r["label"],
            (r["unsupported_rate"], r["acc_fuzzy"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8
        )

    _legend_outside(ax)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def _plot_latency(df: pd.DataFrame, out_path: str, title: str):
    df = df.copy()
    df["label"] = df.apply(label_row, axis=1)

    plt.figure(figsize=(10, 6))
    ax = plt.gca()

    for lbl, g in df.groupby("label"):
        ax.scatter(g["avg_latency_s"], g["acc_fuzzy"], label=lbl, alpha=0.85)

    ax.set_xlabel("Avg latency (s)")
    ax.set_ylabel("Fuzzy accuracy (↑)")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)

    _legend_outside(ax)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_runs(csv_path: str, out_dir: str):
    df = pd.read_csv(csv_path)
    ensure_dir(out_dir)

    datasets = sorted(df["dataset"].unique().tolist())

    for dset in datasets:
        sub = df[df["dataset"] == dset].copy()
        if len(sub) == 0:
            continue

        _plot_frontier(
            sub,
            os.path.join(out_dir, f"frontier_{dset}.png"),
            title=f"RAG Reliability Frontier — {dset}",
            dataset_name=dset
        )

        _plot_latency(
            sub,
            os.path.join(out_dir, f"latency_vs_accuracy_{dset}.png"),
            title=f"Latency vs Accuracy — {dset}"
        )

    # combined plots (optional but good for README)
    _plot_frontier(
        df,
        os.path.join(out_dir, "frontier_all.png"),
        title="RAG Reliability Frontier — All datasets",
        dataset_name="all"
    )
    _plot_latency(
        df,
        os.path.join(out_dir, "latency_vs_accuracy_all.png"),
        title="Latency vs Accuracy — All datasets"
    )
