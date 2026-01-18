from typing import Dict, Any, List
from .dataset import QAExample
from .metrics import exact_match, fuzzy_match, faithfulness, unsupported_rate


def eval_run(examples: List[QAExample], rag_fn) -> Dict[str, Any]:
    preds = []
    ems, fms, faiths, unsups, lats = [], [], [], [], []

    for ex in examples:
        out = rag_fn(ex.question)
        pred = out["answer"]
        ctxs = out.get("ctxs", [])
        lat = float(out.get("latency_s", 0.0))

        em = exact_match(pred, ex.answer)
        fm = fuzzy_match(pred, ex.answer)
        fa = faithfulness(pred, ctxs)
        un = unsupported_rate(pred, ctxs)

        ems.append(em); fms.append(fm); faiths.append(fa); unsups.append(un); lats.append(lat)

        preds.append({
            "qid": ex.qid,
            "question": ex.question,
            "gold": ex.answer,
            "pred": pred,
            "confidence": out.get("confidence", 0.0),
            "faithfulness": fa,
            "unsupported": un,
            "latency_s": lat,
            "steps": out.get("steps", []),
        })

    return {
        "num_examples": len(examples),
        "acc_exact": sum(ems) / max(1, len(ems)),
        "acc_fuzzy": sum(fms) / max(1, len(fms)),
        "faithfulness": sum(faiths) / max(1, len(faiths)),
        "unsupported_rate": sum(unsups) / max(1, len(unsups)),
        "avg_latency_s": sum(lats) / max(1, len(lats)),
        "predictions": preds,
    }
