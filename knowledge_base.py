"""Mutable corpus + index shared by the agent's tools.

The CLI treats the index as build-once. An agent ingests mid-session, so index
and chunks have to stay consistent while several tool calls touch them. All
mutation goes through this object and is serialized by a lock.
"""
import os
import threading

from ingestion import assign_global_chunk_ids
from retrieval import (
    append_to_index,
    build_faiss_index,
    embed_texts,
    filter_chunks,
    hybrid_retrieve,
    is_current_index,
    load_index,
    save_index,
)


class KnowledgeBase:
    def __init__(self, index=None, chunks=None):
        self.index = index
        self.chunks = chunks if chunks is not None else []
        self._lock = threading.Lock()

    @classmethod
    def load(cls):
        """Load the persisted corpus, or start empty if none exists yet."""
        if not (os.path.exists("faiss.index") and os.path.exists("chunks.pkl")):
            return cls(index=None, chunks=[])

        index, chunks = load_index()
        if not is_current_index(index, chunks):
            raise RuntimeError(
                "Stored FAISS index is stale (wrong metric or size). "
                "Rebuild it with: python main.py --rebuild"
            )
        return cls(index=index, chunks=chunks)

    def has_filing(self, accession_number):
        """Accession number is EDGAR's unique id for a filing, so it is the
        dedupe key -- company+year would collide on amended filings."""
        return any(c.get("accession_number") == accession_number for c in self.chunks)

    def companies(self):
        seen = {}
        for chunk in self.chunks:
            key = (chunk.get("company"), chunk.get("year"), chunk.get("filing_type"))
            seen[key] = seen.get(key, 0) + 1
        return [
            {"company": c, "year": y, "filing_type": f, "chunks": n}
            for (c, y, f), n in sorted(seen.items(), key=lambda kv: str(kv[0]))
        ]

    def add_chunks(self, new_chunks):
        """Number and append new chunks, growing the index in place."""
        if not new_chunks:
            return 0

        with self._lock:
            assign_global_chunk_ids(new_chunks, start=len(self.chunks))

            if self.index is None:
                # First filing: no index to append to, so build one.
                embeddings = embed_texts([c["text"] for c in new_chunks])
                self.index = build_faiss_index(embeddings)
                self.chunks = list(new_chunks)
                save_index(self.index, self.chunks)
            else:
                self.index, self.chunks = append_to_index(
                    self.index, self.chunks, new_chunks
                )

            return len(new_chunks)

    def retrieve(self, question, k=8, **filters):
        """Filtered hybrid retrieval against the current corpus."""
        if self.index is None or not self.chunks:
            return []

        filtered = filter_chunks(self.chunks, **filters)
        if not filtered:
            return []

        allowed_ids = {c["chunk_id"] for c in filtered}
        if len(allowed_ids) == len(self.chunks):
            allowed_ids = None

        return hybrid_retrieve(
            question, self.chunks, self.index, k=k, allowed_ids=allowed_ids
        )
