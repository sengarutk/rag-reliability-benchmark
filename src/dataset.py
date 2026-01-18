from dataclasses import dataclass
from typing import Dict, List, Any
from .utils import read_jsonl


@dataclass
class QAExample:
    qid: str
    question: str
    answer: str
    evidence: List[str]


def load_eval_set(path: str) -> List[QAExample]:
    rows = read_jsonl(path)
    return [
        QAExample(
            qid=str(r["qid"]),
            question=r["question"],
            answer=r["answer"],
            evidence=list(r.get("evidence", [])),
        )
        for r in rows
    ]


def load_corpus(path: str) -> List[Dict[str, Any]]:
    return read_jsonl(path)
