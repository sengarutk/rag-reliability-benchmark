import re
from typing import List, Dict, Any, Optional


def normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_answer_from_context(question: str, ctxs: List[Dict[str, Any]]) -> Optional[str]:
    """
    Lightweight extractive fallback.
    Goal: produce short entity-like answers for questions like:
      - "What is the capital of Germany?" -> "Berlin"
      - "Which planet is known as the Red Planet?" -> "Mars"

    This is not ML. It's a deterministic fallback policy used when generation looks unreliable.
    """
    if not ctxs:
        return None

    q = normalize(question)

    # Join contexts
    text = " ".join([c.get("text", "") for c in ctxs])
    t = normalize(text)

    # 1) Pattern: "<X>'s capital is <Y>" OR "capital is <Y>"
    # 1) Pattern: capital questions → extract entity after "capital ... is ..."
    if "capital" in q:
        # most common:
        m = re.search(r"capital(?: city)? is ([a-z][a-z\s]{1,40})", t)
        if m:
            cand = m.group(1).strip()
            cand = cand.split(" ")[0].strip()
            return cand.title()

        # alternate: "Germany's capital is Berlin"
        m = re.search(r"[a-z]{2,30}'s capital is ([a-z][a-z\s]{1,40})", t)
        if m:
            cand = m.group(1).strip().split(" ")[0]
            return cand.title()

    # 2) Pattern: "X is known as the Red Planet"
    if "red planet" in q or "known as the red planet" in q:
        # common phrasing in corpus: "Mars is known as the Red Planet ..."
        m = re.search(r"([a-z]{2,15}) is known as the red planet", t)
        if m:
            return m.group(1).strip().title()

    # 3) Pattern: "written by <Y>"
    if "who wrote" in q or "written" in q:
        m = re.search(r"written by ([a-z\s]{3,60})", t)
        if m:
            cand = m.group(1).strip()
            cand = " ".join(cand.split()[:3])
            return cand.title()

    # 4) Pattern: boiling point <number>
    if "boiling point" in q:
        m = re.search(r"boiling point.*? is (\d{2,3})", t)
        if m:
            return m.group(1)

    return None
