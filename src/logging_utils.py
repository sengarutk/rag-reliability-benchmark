import csv, os
from datetime import datetime
from typing import Dict, Any
from .utils import ensure_dir

RUNS_CSV_HEADER = [
    "timestamp",
    "run_name",
    "dataset",
    "retriever",
    "top_k",
    "rerank",
    "agentic",
    "seed",
    "num_examples",
    "acc_exact",
    "acc_fuzzy",
    "faithfulness",
    "unsupported_rate",
    "avg_latency_s",
]

def append_run_row(csv_path: str, row: Dict[str, Any]) -> None:
    ensure_dir(os.path.dirname(csv_path))
    exists = os.path.exists(csv_path)

    row = dict(row)
    row.setdefault("timestamp", datetime.utcnow().isoformat())

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RUNS_CSV_HEADER)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in RUNS_CSV_HEADER})
