from typing import Any, Dict, List

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from .utils import save_json


class DenseRetriever:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        emb = self.model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return emb.astype("float32")

    def build_faiss(self, corpus: List[Dict[str, Any]], index_path: str, idmap_path: str):
        import faiss
        texts = [c["text"] for c in corpus]
        ids = [c["doc_id"] for c in corpus]
        emb = self.embed(texts)

        dim = emb.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(emb)

        faiss.write_index(index, index_path)
        save_json(idmap_path, ids)


class BM25Retriever:
    def __init__(self, corpus: List[Dict[str, Any]]):
        self.corpus = corpus
        tokenized = [c["text"].lower().split() for c in corpus]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int):
        scores = self.bm25.get_scores(query.lower().split())
        idxs = np.argsort(scores)[::-1][:top_k]
        return [self.corpus[i] for i in idxs]
