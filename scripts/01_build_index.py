from src.utils import ensure_dir, write_jsonl
from src.retriever import DenseRetriever

def main():
    ensure_dir("data/processed")

    corpus = [
        {"doc_id":"d1","text":"France's capital city is Paris."},
        {"doc_id":"d2","text":"Mars is known as the Red Planet because of iron oxide on its surface."},
        {"doc_id":"d3","text":"Hamlet was written by William Shakespeare."},
        {"doc_id":"d4","text":"The boiling point of water at sea level is 100 degrees Celsius."},
        {"doc_id":"d5","text":"Germany's capital is Berlin."},
    ]
    write_jsonl("data/processed/corpus.jsonl", corpus)

    retriever = DenseRetriever("sentence-transformers/all-MiniLM-L6-v2")
    retriever.build_faiss(
        corpus=corpus,
        index_path="../data/processed/faiss.index",
        idmap_path="../data/processed/idmap.json"
    )
    print("Corpus + FAISS index built.")

if __name__ == "__main__":
    main()
