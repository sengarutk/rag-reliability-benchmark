import argparse
from src.config import RAGConfig
from src.utils import seed_everything, ensure_dir, load_json, save_json
from src.dataset import load_eval_set, load_corpus
from src.retriever import DenseRetriever, BM25Retriever
from src.reranker import CrossEncoderReranker
from src.answerer import Answerer
from src.agentic import AgenticRAG
from src.eval_harness import eval_run
from src.logging_utils import append_run_row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="toy_qa")
    ap.add_argument("--retriever", type=str, default="dense", choices=["dense", "bm25"])
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--agentic", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run_name", type=str, default="rag_reliability")
    args = ap.parse_args()

    cfg = RAGConfig(
        retriever=args.retriever,
        top_k=args.top_k,
        rerank=args.rerank,
        agentic=args.agentic,
        seed=args.seed,
        run_name=args.run_name,
    )
    seed_everything(cfg.seed)

    examples = load_eval_set(f"data/eval_sets/{args.dataset}.jsonl")
    corpus = load_corpus(cfg.corpus_path)
    corpus_map = {c["doc_id"]: c for c in corpus}

    # retrieval
    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(cfg.embedding_model)

    if cfg.retriever == "dense":
        import faiss
        index = faiss.read_index(cfg.index_path)
        idmap = load_json(cfg.idmap_path)

        def retrieve_fn(q):
            q_emb = dense.embed([q])
            scores, idxs = index.search(q_emb, cfg.top_k)
            docs = [corpus_map[idmap[i]] for i in idxs[0]]
            return docs
    else:
        def retrieve_fn(q):
            return bm25.search(q, cfg.top_k)

    # rerank wrapper
    if cfg.rerank:
        rr = CrossEncoderReranker(cfg.reranker_model)
        base_retrieve = retrieve_fn
        def retrieve_fn(q):
            docs = base_retrieve(q)
            return rr.rerank(q, docs, top_n=min(cfg.rerank_top_n, len(docs)))

    answerer = Answerer(cfg.answer_model, max_new_tokens=cfg.max_new_tokens)

    # RAG function
    if cfg.agentic:
        agent = AgenticRAG(answerer, confidence_threshold=cfg.confidence_threshold, max_steps=cfg.max_steps)
        rag_fn = lambda question: agent.run(question, retrieve_fn)
    else:
        def rag_fn(question):
            ctxs = retrieve_fn(question)
            res = answerer.generate(question, ctxs)
            return {"answer": res.answer, "confidence": res.confidence, "ctxs": ctxs, "latency_s": res.latency_s, "steps": []}

    # eval
    results = eval_run(examples, rag_fn)

    ensure_dir("runs/artifacts")
    out_path = f"runs/artifacts/{args.run_name}_{args.dataset}_{args.retriever}_k{args.top_k}_rerank{int(args.rerank)}_agent{int(args.agentic)}_seed{args.seed}.json"
    save_json(out_path, results)

    append_run_row("runs/runs.csv", {
        "run_name": args.run_name,
        "dataset": args.dataset,
        "retriever": args.retriever,
        "top_k": args.top_k,
        "rerank": int(args.rerank),
        "agentic": int(args.agentic),
        "seed": args.seed,
        **{k: results[k] for k in ["num_examples","acc_exact","acc_fuzzy","faithfulness","unsupported_rate","avg_latency_s"]}
    })

    print("Saved artifact:", out_path)
    print("Summary:", {k: results[k] for k in ["acc_exact","acc_fuzzy","faithfulness","unsupported_rate","avg_latency_s"]})

if __name__ == "__main__":
    main()
