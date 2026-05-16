import os
import pickle
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def embed_texts(texts):
    return get_model().encode(texts).astype("float32")


def build_bm25_index(chunks):
    corpus = [chunk["text"].lower().split() for chunk in chunks]
    return BM25Okapi(corpus)


def bm25_search(query, chunks, bm25, k=5):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:k]
    return [chunks[i] for i in top_indices]


def filter_chunks(
    chunks,
    company=None,
    speaker=None,
    year=None,
    filing_type=None,
    source_contains=None,
):
    filtered = chunks

    if company:
        filtered = [c for c in filtered if c.get("company", "").lower() == company.lower()]

    if speaker:
        filtered = [c for c in filtered if speaker.lower() in c.get("speaker", "").lower()]

    if year:
        filtered = [c for c in filtered if str(c.get("year", "")).lower() == str(year).lower()]

    if filing_type:
        filtered = [c for c in filtered if c.get("filing_type", "").lower() == filing_type.lower()]

    if source_contains:
        filtered = [c for c in filtered if source_contains.lower() in c.get("source", "").lower()]

    return filtered


def build_faiss_index(embeddings):
    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings, dtype=np.float32))
    return index


def search(query, chunks, index, k=5):
    q_embed = embed_texts([query])[0]
    _, indices = index.search(np.array([q_embed], dtype=np.float32), k)
    return [chunks[i] for i in indices[0]]


def save_index(index, chunks):
    faiss.write_index(index, "faiss.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)


def load_index():
    index = faiss.read_index("faiss.index")
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def build_or_load_index(chunks, force_rebuild=False):
    should_load = os.path.exists("faiss.index") and os.path.exists("chunks.pkl") and not force_rebuild
    if should_load:
        print("Loading existing FAISS index and chunk store...")
        return load_index()

    print("Building new FAISS index...")
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    index = build_faiss_index(embeddings)
    save_index(index, chunks)
    return index, chunks


def hybrid_retrieve(query, chunks, index, k=5):
    bm25_index = build_bm25_index(chunks)
    faiss_results = search(query, chunks, index, k=k)
    bm25_results = bm25_search(query, chunks, bm25_index, k=k)

    results = []
    seen = set()
    for r in faiss_results + bm25_results:
        if r["chunk_id"] not in seen:
            results.append(r)
            seen.add(r["chunk_id"])
    return results


def print_retrieval_debug(results):
    print("\n--- Retrieved Chunks ---\n")
    for i, r in enumerate(results, start=1):
        snippet = r["text"][:300].replace("\n", " ")
        print(f"{i}. Chunk ID: {r['chunk_id']}")
        print(f"   Company: {r['company']}")
        print(f"   Source: {r['source']}")
        print(f"   Speaker: {r['speaker']}")
        print(f"   Text: {snippet}")
        print()
