import pandas as pd

CSV = "runs/runs.csv"
OUT = "runs/summary_multiseed.csv"

def main():
    df = pd.read_csv(CSV)
    ms = df[df["run_name"].str.contains("multiseed") | df["run_name"].str.contains("extractive")].copy()

    group_cols = ["dataset", "retriever", "top_k", "rerank", "agentic", "run_name"]
    metrics = ["acc_fuzzy", "unsupported_rate", "avg_latency_s", "faithfulness"]

    agg = ms.groupby(group_cols)[metrics].agg(["mean", "std"]).reset_index()

    # flatten columns
    agg.columns = ["_".join([c for c in col if c]) if isinstance(col, tuple) else col for col in agg.columns.values]

    # cleaner formatting for csv
    for m in metrics:
        mu = f"{m}_mean"
        sd = f"{m}_std"
        agg[f"{m}_meanpmstd"] = agg[mu].round(4).astype(str) + " ± " + agg[sd].fillna(0).round(4).astype(str)

    cols = group_cols + [f"{m}_meanpmstd" for m in metrics]
    out = agg[cols].sort_values(by=["dataset", "acc_fuzzy_meanpmstd"], ascending=[True, False])

    out.to_csv(OUT, index=False)
    print("Wrote:", OUT)
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()
