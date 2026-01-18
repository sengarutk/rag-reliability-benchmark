from dataclasses import dataclass
from typing import List, Dict, Any
import time
import re

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from .extractive import extract_answer_from_context


@dataclass
class AnswerResult:
    answer: str
    confidence: float
    latency_s: float


class Answerer:
    """
    Generator + Extractive Fallback:

    - First attempts model generation.
    - If output looks unreliable OR too verbose, fallback to extractive answer from retrieved ctx.
    - This reduces unsupported hallucinations significantly on adversarial sets.
    """

    def __init__(self, model_name: str, max_new_tokens: int = 96, enable_extractive_fallback: bool = True):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()

        self.max_new_tokens = max_new_tokens
        self.enable_extractive_fallback = enable_extractive_fallback

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def _prompt(self, question: str, ctxs: List[Dict[str, Any]]) -> str:
        context_block = "\n\n".join([f"[Doc {i+1}] {c['text']}" for i, c in enumerate(ctxs)])

        return (
            "You are a careful research assistant.\n"
            "Answer ONLY using the provided documents.\n"
            "If the answer is not present in the documents, output exactly: INSUFFICIENT_CONTEXT\n\n"
            f"DOCUMENTS:\n{context_block}\n\n"
            f"QUESTION: {question}\n"
            "FINAL ANSWER:"
        )

    def _postprocess_answer(self, raw: str) -> str:
        if "FINAL ANSWER:" in raw:
            raw = raw.split("FINAL ANSWER:", 1)[-1]

        raw = raw.strip()

        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if not lines:
            return "INSUFFICIENT_CONTEXT"

        ans = lines[0]

        # remove doc marker echoes like "[Doc 6]"
        ans = re.sub(r"\[Doc\s*\d+\]\s*", "", ans).strip()

        if ans.lower().startswith("documents"):
            return "INSUFFICIENT_CONTEXT"

        if "insufficient_context" in ans.lower():
            return "INSUFFICIENT_CONTEXT"

        ans = ans.replace("FINAL ANSWER:", "").strip()

        if len(ans) > 200:
            ans = ans[:200].rstrip()

        return ans

    def _should_fallback(self, ans: str) -> bool:
        """
        Decide if extractive fallback should trigger.
        Conservative to avoid harming normal cases.
        """
        if ans == "INSUFFICIENT_CONTEXT":
            return True
        if len(ans.split()) > 18:
            return True
        # if it looks like generic hallucination phrasing
        bad = ["i think", "maybe", "not sure", "cannot confirm"]
        if any(b in ans.lower() for b in bad):
            return True
        return False

    def generate(self, question: str, ctxs: List[Dict[str, Any]]) -> AnswerResult:
        prompt = self._prompt(question, ctxs)

        t0 = time.time()
        toks = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            out = self.model.generate(
                **toks,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        latency = time.time() - t0
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)

        ans = self._postprocess_answer(text)

        # Extractive fallback
        if self.enable_extractive_fallback and self._should_fallback(ans):
            ext = extract_answer_from_context(question, ctxs)
            if ext is not None and ext.strip():
                ans = ext.strip()

        # confidence heuristic
        conf = 0.15 if ans == "INSUFFICIENT_CONTEXT" else 0.70
        return AnswerResult(answer=ans, confidence=conf, latency_s=latency)
