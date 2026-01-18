import re
from typing import List, Dict, Any

from rapidfuzz.fuzz import partial_ratio


def normalize_text(s: str) -> str:
    """
    Normalize for QA evaluation:
    - lowercase
    - remove punctuation (keep alnum + whitespace)
    - collapse spaces
    """
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def exact_match(pred: str, gold: str) -> int:
    return int(normalize_text(pred) == normalize_text(gold))


def contains_match(pred: str, gold: str) -> int:
    """
    True if normalized gold is a substring of normalized prediction.
    This is very important for RAG because models answer in full sentences.
    """
    p = normalize_text(pred)
    g = normalize_text(gold)
    if not g:
        return 0
    return int(g in p)


def fuzzy_match(pred: str, gold: str, thr: int = 80) -> int:
    """
    Robust fuzzy matching for short gold answers inside longer predicted strings.
    Uses partial_ratio (more correct than ratio for this use case).
    """
    p = normalize_text(pred)
    g = normalize_text(gold)

    if not p or not g:
        return 0

    # strongest: substring
    if g in p:
        return 1

    # partial_ratio handles "Paris" vs "The capital is Paris"
    s1 = partial_ratio(p, g)
    s2 = partial_ratio(g, p)
    return int(max(s1, s2) >= thr)


def faithfulness(pred: str, ctxs: List[Dict[str, Any]]) -> float:
    """
    Lightweight faithfulness proxy:
    fraction of content tokens in prediction supported by retrieved context.
    """
    ctx_text = " ".join([c.get("text", "") for c in ctxs]).lower()
    pred_tokens = [t for t in normalize_text(pred).split() if len(t) >= 4]
    if not pred_tokens:
        return 0.0
    hit = sum(1 for t in pred_tokens if t in ctx_text)
    return hit / len(pred_tokens)


def unsupported_rate(pred: str, ctxs: List[Dict[str, Any]], thr: float = 0.35) -> float:
    """
    Returns 1.0 if predicted answer is likely unsupported by retrieved context.
    """
    return float(faithfulness(pred, ctxs) < thr)
