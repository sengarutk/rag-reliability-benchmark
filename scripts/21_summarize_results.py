import pandas as pd

CSV = "runs/runs.csv"

def mean_std(df, cols):
    out = {}
    for c in cols:
        out[c] = (df[c].mean(), df[c].std(ddof=0))
    return out

def main():
    df = pd.read_csv(CSV)

    # show last 25 runs
    print("\n=== Tail of runs.csv ===")
    print(df.tail(25).to_string(index=False))

    # filter multiseed runs only
    ms = df[df["run_name"] == "multiseed"].copy()
    if len(ms) == 0:
        print("\nNo multiseed runs found yet.")
        return

    # group key
    group_cols = ["dataset", "retriever", "top_k", "rerank", "agentic"]
    metric_cols = ["acc_fuzzy", "unsupported_rate", "avg_latency_s", "faithfulness"]

    print("\n=== Multi-seed Summary (mean ± std) ===")
    rows = []
    for key, g in ms.groupby(group_cols):
        stats = mean_std(g, metric_cols)
        row = dict(zip(group_cols, key))
        for m in metric_cols:
            mu, sd = stats[m]
            row[m] = f"{mu:.4f} ± {sd:.4f}"
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(by=["dataset", "acc_fuzzy"], ascending=[True, False])
    print(out.to_string(index=False))

    # show best config per dataset (by fuzzy acc, tie-break by unsupported then latency)
    print("\n=== Best Config Per Dataset (multi-seed) ===")
    ms_numeric = ms.copy()
    best = (
        ms_numeric.sort_values(
            by=["dataset", "acc_fuzzy", "unsupported_rate", "avg_latency_s"],
            ascending=[True, False, True, True]
        )
        .groupby("dataset")
        .head(1)
    )
    print(best[group_cols + metric_cols + ["seed"]].to_string(index=False))

if __name__ == "__main__":
    main()