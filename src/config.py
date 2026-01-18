from dataclasses import dataclass


@dataclass
class RAGConfig:
    retriever: str = "dense"   # dense | bm25
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 5

    rerank: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 5

    agentic: bool = True
    max_steps: int = 2
    confidence_threshold: float = 0.55

    answer_model: str = "distilgpt2"
    max_new_tokens: int = 96

    seed: int = 42
    run_name: str = "rag_reliability"

    corpus_path: str = "data/processed/corpus.jsonl"
    index_path: str = "data/processed/faiss.index"
    idmap_path: str = "data/processed/idmap.json"
