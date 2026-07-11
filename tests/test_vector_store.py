"""Tests for the vector store. Students: DO NOT modify this file."""

import numpy as np
import pytest

from lib.vector_store import VectorStore


def unit(*components):
    v = np.array(components, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n else v


class TestVectorStore:
    def test_len_tracks_adds(self):
        s = VectorStore()
        assert len(s) == 0
        s.add("a", "text a", unit(1, 0))
        assert len(s) == 1

    def test_duplicate_id_raises(self):
        s = VectorStore()
        s.add("a", "t", unit(1, 0))
        with pytest.raises(ValueError):
            s.add("a", "t2", unit(0, 1))

    def test_search_returns_most_similar_first(self):
        s = VectorStore()
        s.add("x", "x axis", unit(1, 0))
        s.add("y", "y axis", unit(0, 1))
        s.add("diag", "diagonal", unit(1, 1))
        results = s.search(unit(1, 0), k=3)
        assert results[0]["id"] == "x"

    def test_search_returns_expected_ids_in_order(self):
        s = VectorStore()
        s.add("a", "a", unit(1, 0, 0))
        s.add("b", "b", unit(0, 1, 0))
        s.add("c", "c", unit(1, 1, 0))
        results = s.search(unit(1, 0, 0), k=2)
        assert [r["id"] for r in results] == ["a", "c"]

    def test_search_includes_text_and_score(self):
        s = VectorStore()
        s.add("a", "hello world", unit(1, 0))
        [r] = s.search(unit(1, 0), k=1)
        assert r["text"] == "hello world"
        assert r["score"] == pytest.approx(1.0)

    def test_k_larger_than_store_returns_all(self):
        s = VectorStore()
        s.add("a", "a", unit(1, 0))
        s.add("b", "b", unit(0, 1))
        assert len(s.search(unit(1, 0), k=10)) == 2

    def test_k_zero_returns_empty(self):
        s = VectorStore()
        s.add("a", "a", unit(1, 0))
        assert s.search(unit(1, 0), k=0) == []

    def test_tie_broken_by_insertion_order(self):
        s = VectorStore()
        # Two records with identical vectors -> identical scores.
        s.add("first", "f", unit(1, 0))
        s.add("second", "s", unit(1, 0))
        results = s.search(unit(1, 0), k=2)
        assert [r["id"] for r in results] == ["first", "second"]

    def test_scores_are_descending(self):
        s = VectorStore()
        s.add("a", "a", unit(1, 0))
        s.add("b", "b", unit(0.8, 0.6))
        s.add("c", "c", unit(0, 1))
        scores = [r["score"] for r in s.search(unit(1, 0), k=3)]
        assert scores == sorted(scores, reverse=True)
