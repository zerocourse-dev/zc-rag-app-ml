"""Tests for evaluation metrics. Students: DO NOT modify this file."""

import pytest

from lib.embeddings import LocalEmbedder
from lib.evaluation import (
    answer_contains_citation,
    answer_faithfulness,
    context_precision,
    evaluate_qa,
    retrieval_recall_at_k,
)
from lib.rag import FakeLLM, RagPipeline
from lib.vector_store import VectorStore
from tests.fixtures import DOCS, QA_SET


class TestRecallAtK:
    def test_full_recall(self):
        assert retrieval_recall_at_k({"a", "b"}, ["a", "b", "c"]) == 1.0

    def test_partial_recall(self):
        assert retrieval_recall_at_k({"a", "b"}, ["a", "x"], k=2) == 0.5

    def test_zero_recall(self):
        assert retrieval_recall_at_k({"a"}, ["x", "y"]) == 0.0

    def test_empty_gold_is_one(self):
        assert retrieval_recall_at_k(set(), ["a"]) == 1.0

    def test_k_cutoff_applied(self):
        assert retrieval_recall_at_k({"a", "b"}, ["x", "a", "b"], k=1) == 0.0


class TestContextPrecision:
    def test_all_relevant(self):
        assert context_precision({"a", "b"}, ["a", "b"]) == 1.0

    def test_half_relevant(self):
        assert context_precision({"a"}, ["a", "x"]) == 0.5

    def test_empty_retrieved_is_zero(self):
        assert context_precision({"a"}, []) == 0.0

    def test_k_cutoff(self):
        assert context_precision({"a"}, ["a", "x", "y"], k=1) == 1.0


class TestFaithfulness:
    def test_grounded_answer_is_faithful(self):
        contexts = [{"text": "magma reaches the surface and becomes lava"}]
        result = answer_faithfulness("magma becomes lava at the surface", contexts)
        assert result["faithful"] is True
        assert result["score"] > 0.5

    def test_hallucinated_answer_is_unfaithful(self):
        contexts = [{"text": "magma reaches the surface and becomes lava"}]
        result = answer_faithfulness(
            "quantum computers factor enormous prime numbers quickly", contexts
        )
        assert result["faithful"] is False

    def test_empty_answer_is_unfaithful(self):
        assert answer_faithfulness("", [{"text": "anything here"}])["faithful"] is False


class TestCitation:
    def test_detects_citation(self):
        assert answer_contains_citation("As shown in [2], the answer is X.")

    def test_no_citation(self):
        assert not answer_contains_citation("The answer is X.")


class TestEvaluateQA:
    def test_perfect_retrieval_scores_high(self):
        p = RagPipeline(LocalEmbedder(), VectorStore(), FakeLLM())
        p.ingest(DOCS)
        report = evaluate_qa(p, QA_SET, k=1)
        # Each question's gold chunk is the top-1 result -> recall 1.0.
        assert report["recall_at_k"] == pytest.approx(1.0)
        assert report["n"] == len(QA_SET)

    def test_report_has_per_question_detail(self):
        p = RagPipeline(LocalEmbedder(), VectorStore(), FakeLLM())
        p.ingest(DOCS)
        report = evaluate_qa(p, QA_SET, k=2)
        assert len(report["per_question"]) == len(QA_SET)
        assert all("retrieved_ids" in q for q in report["per_question"])

    def test_metrics_within_unit_interval(self):
        p = RagPipeline(LocalEmbedder(), VectorStore(), FakeLLM())
        p.ingest(DOCS)
        report = evaluate_qa(p, QA_SET, k=3)
        for key in ("recall_at_k", "context_precision", "faithfulness"):
            assert 0.0 <= report[key] <= 1.0
