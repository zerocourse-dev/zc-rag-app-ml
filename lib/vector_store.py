# Vector Store — Nearest-Neighbour Retrieval
#
# The store holds (id, text, vector) records and answers the core RAG
# question: given a query vector, which stored chunks are most similar?
# This is an exhaustive (brute-force) cosine search — correct and simple,
# which is all a knowledge base of this size needs.

from __future__ import annotations

import numpy as np

from lib.embeddings import cosine_similarity


class VectorStore:
    """An in-memory store of embedded documents.

    Keep records in insertion order. search() returns the top-k by cosine
    similarity, breaking ties deterministically by insertion order
    (earlier inserts win), so results never depend on dict or set
    ordering.
    """

    def __init__(self):
        self._ids = []
        self._texts = []
        self._vecs = []

    def __len__(self):
        return len(self._ids)

    def add(self, id, text, vec):
        """Add a record. Raise ValueError on a duplicate id.

        @param id: hashable — unique identifier for the chunk
        @param text: str — the chunk text (returned with results)
        @param vec: np.ndarray — the chunk's embedding
        """
        raise NotImplementedError("Implement VectorStore.add")

    def search(self, query_vec, k):
        """Return the top-k most similar records.

        Score every record against query_vec by cosine similarity, sort
        descending, and break ties by insertion order (earlier first).
        Return at most k results; return [] if k <= 0.

        @param query_vec: np.ndarray
        @param k: int
        @return: list[dict] — each {"id", "text", "score"}, highest first
        """
        raise NotImplementedError("Implement VectorStore.search")
