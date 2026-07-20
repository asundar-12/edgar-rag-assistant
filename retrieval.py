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
    # all-MiniLM-L6-v2 is trained for cosine similarity, so L2-normalize and
    # pair with an inner-product index to make dot product == cosine.
    embeddings = get_model().encode(texts).astype("float32")
    faiss.normalize_L2(embeddings)
    return embeddings


_bm25 = None
_bm25_size = None


def build_bm25_index(chunks):
    corpus = [chunk["text"].lower().split() for chunk in chunks]
    return BM25Okapi(corpus)


def get_bm25(chunks):
    """BM25 over the full corpus, tokenized once and reused across queries."""
    global _bm25, _bm25_size
    if _bm25 is None or _bm25_size != len(chunks):
        _bm25 = build_bm25_index(chunks)
        _bm25_size = len(chunks)
    return _bm25


def bm25_search(query, chunks, bm25, k=5, allowed_ids=None):
    scores = bm25.get_scores(query.lower().split())
    if allowed_ids is not None:
        mask = np.full(len(scores), False)
        mask[list(allowed_ids)] = True
        scores = np.where(mask, scores, -np.inf)
    top_indices = np.argsort(scores)[::-1][:k]
    return [int(i) for i in top_indices if np.isfinite(scores[i])]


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
    index = faiss.IndexFlatIP(dim)
    index.add(np.array(embeddings, dtype=np.float32))
    return index


def search(query, chunks, index, k=5, allowed_ids=None):
    """Dense search over the prebuilt index, optionally restricted to allowed_ids."""
    q_embed = embed_texts([query])
    params = None
    if allowed_ids is not None:
        selector = faiss.IDSelectorArray(np.fromiter(allowed_ids, dtype="int64"))
        params = faiss.SearchParameters()
        params.sel = selector
    _, indices = index.search(q_embed, k, params=params)
    return [int(i) for i in indices[0] if i != -1]


def save_index(index, chunks):
    faiss.write_index(index, "faiss.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)


def load_index():
    index = faiss.read_index("faiss.index")
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def is_current_index(index, chunks):
    """Indexes built before the switch to cosine used L2 over un-normalized
    vectors; reusing one would silently rank by the wrong metric."""
    return index.metric_type == faiss.METRIC_INNER_PRODUCT and index.ntotal == len(chunks)


def build_or_load_index(chunks, force_rebuild=False):
    should_load = os.path.exists("faiss.index") and os.path.exists("chunks.pkl") and not force_rebuild
    if should_load:
        print("Loading existing FAISS index and chunk store...")
        index, stored_chunks = load_index()
        if is_current_index(index, stored_chunks):
            return index, stored_chunks
        print("Stored index is stale (wrong metric or size); rebuilding...")

    print("Building new FAISS index...")
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    index = build_faiss_index(embeddings)
    save_index(index, chunks)
    return index, chunks


def append_to_index(index, all_chunks, new_chunks, persist=True):
    """Append new chunks to a live index and corpus, in place.

    Returns (index, all_chunks). IndexFlatIP assigns row ids sequentially on add,
    so ids stay aligned with positions in all_chunks as long as the caller
    numbered new_chunks from len(all_chunks) -- which is asserted below, because
    a mismatch corrupts every subsequent citation rather than raising.
    """
    if not new_chunks:
        return index, all_chunks

    expected = list(range(len(all_chunks), len(all_chunks) + len(new_chunks)))
    if [c["chunk_id"] for c in new_chunks] != expected:
        raise ValueError(
            "new_chunks must be numbered contiguously from len(all_chunks); "
            f"expected {expected[0]}..{expected[-1]}"
        )

    embeddings = embed_texts([c["text"] for c in new_chunks])
    index.add(embeddings)
    all_chunks.extend(new_chunks)

    if index.ntotal != len(all_chunks):
        raise RuntimeError(
            f"index/corpus drift after append: {index.ntotal} vs {len(all_chunks)}"
        )

    # BM25 is rebuilt lazily by get_bm25 on the next query, which detects the
    # size change. Dropping it here keeps that invalidation explicit.
    global _bm25, _bm25_size
    _bm25 = None
    _bm25_size = None

    if persist:
        save_index(index, all_chunks)

    return index, all_chunks


def rrf_fuse(ranked_lists, k=5, rrf_k=60):
    """Reciprocal Rank Fusion: combine rankings by summed 1/(rrf_k + rank)."""
    scores = {}
    for ranked in ranked_lists:
        for rank, cid in enumerate(ranked):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [cid for cid, _ in ordered[:k]]


def hybrid_retrieve(query, chunks, index, k=5, allowed_ids=None, candidates=None):
    """Fuse dense and BM25 rankings into a single top-k list.

    Each retriever contributes `candidates` results, which RRF narrows to k.
    chunk_id doubles as the position in `chunks` and the FAISS row id.
    """
    if candidates is None:
        candidates = max(k * 4, 20)

    dense_ids = search(query, chunks, index, k=candidates, allowed_ids=allowed_ids)
    sparse_ids = bm25_search(query, chunks, get_bm25(chunks), k=candidates, allowed_ids=allowed_ids)

    by_id = {c["chunk_id"]: c for c in chunks}
    return [by_id[cid] for cid in rrf_fuse([dense_ids, sparse_ids], k=k) if cid in by_id]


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
