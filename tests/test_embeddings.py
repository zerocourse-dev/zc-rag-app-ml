"""Tests for embeddings. Students: DO NOT modify this file."""

import numpy as np
import pytest

from lib.embeddings import LocalEmbedder, cosine_similarity, tokenize


class TestTokenize:
    def test_lowercases_and_splits(self):
        assert tokenize("The Cat, sat!") == ["the", "cat", "sat"]

    def test_keeps_alphanumerics(self):
        assert tokenize("model2 v3") == ["model2", "v3"]

    def test_empty_string(self):
        assert tokenize("") == []


class TestLocalEmbedder:
    def test_embed_is_deterministic(self):
        corpus = ["the cat sat", "the dog ran", "a bird flew"]
        e1 = LocalEmbedder().fit(corpus)
        e2 = LocalEmbedder().fit(corpus)
        v1 = e1.embed("the cat sat")
        v2 = e2.embed("the cat sat")
        assert np.allclose(v1, v2)

    def test_identical_text_similarity_is_one(self):
        e = LocalEmbedder().fit(["alpha beta gamma", "delta epsilon"])
        v = e.embed("alpha beta gamma")
        assert cosine_similarity(v, v) == pytest.approx(1.0)

    def test_vectors_are_l2_normalized(self):
        e = LocalEmbedder().fit(["one two three", "four five six"])
        v = e.embed("one two three")
        assert np.linalg.norm(v) == pytest.approx(1.0)

    def test_disjoint_text_low_similarity(self):
        e = LocalEmbedder().fit(
            ["apple orange banana", "car truck van bus"]
        )
        fruit = e.embed("apple orange banana")
        vehicle = e.embed("car truck van bus")
        assert cosine_similarity(fruit, vehicle) < 0.1

    def test_related_text_higher_than_unrelated(self):
        e = LocalEmbedder().fit(
            [
                "the sun is a bright star in the sky",
                "database indexes speed up query lookups",
            ]
        )
        q = e.embed("bright star sky")
        related = e.embed("the sun is a bright star in the sky")
        unrelated = e.embed("database indexes speed up query lookups")
        assert cosine_similarity(q, related) > cosine_similarity(q, unrelated)

    def test_out_of_vocabulary_text_is_zero_vector(self):
        e = LocalEmbedder().fit(["known words only"])
        v = e.embed("completely different xyzzy")
        assert np.linalg.norm(v) == pytest.approx(0.0)

    def test_empty_text_is_zero_vector(self):
        e = LocalEmbedder().fit(["some corpus text"])
        assert np.linalg.norm(e.embed("")) == pytest.approx(0.0)

    def test_vocabulary_is_sorted_and_stable(self):
        e = LocalEmbedder().fit(["gamma alpha beta"])
        assert list(e.vocabulary_.keys()) == ["alpha", "beta", "gamma"]

    def test_embed_before_fit_raises(self):
        # RuntimeError but specifically NOT NotImplementedError (a
        # subclass) — an unimplemented stub must not satisfy this.
        with pytest.raises(RuntimeError) as exc:
            LocalEmbedder().embed("anything")
        assert not isinstance(exc.value, NotImplementedError)

    def test_fit_empty_corpus_raises(self):
        with pytest.raises(ValueError):
            LocalEmbedder().fit([])

    def test_rarer_term_weighted_higher(self):
        # 'zebra' appears once, 'the' appears in every doc -> zebra higher idf
        corpus = ["the zebra runs", "the dog runs", "the cat runs"]
        e = LocalEmbedder().fit(corpus)
        assert e.idf_[e.vocabulary_["zebra"]] > e.idf_[e.vocabulary_["the"]]


class TestCosineSimilarity:
    def test_orthogonal_is_zero(self):
        assert cosine_similarity(
            np.array([1.0, 0.0]), np.array([0.0, 1.0])
        ) == pytest.approx(0.0)

    def test_opposite_is_negative_one(self):
        assert cosine_similarity(
            np.array([1.0, 0.0]), np.array([-1.0, 0.0])
        ) == pytest.approx(-1.0)

    def test_zero_vector_returns_zero(self):
        assert cosine_similarity(
            np.array([0.0, 0.0]), np.array([1.0, 1.0])
        ) == 0.0
