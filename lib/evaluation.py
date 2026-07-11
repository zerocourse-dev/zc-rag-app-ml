# Evaluation — Measuring a RAG System
#
# "It seems to work" is not an evaluation. A real RAG system is measured:
# does retrieval surface the right chunks (recall@k, precision), and is
# the generated answer actually grounded in what was retrieved
# (faithfulness)? This module implements those metrics and a harness that
# runs them over a labelled QA set.

from __future__ import annotations

from lib.embeddings import tokenize


def retrieval_recall_at_k(gold_ids, retrieved_ids, k=None):
    """Fraction of gold chunk ids that appear in the top-k retrieved.

    Return 1.0 if gold_ids is empty. If k is given, only consider the
    first k retrieved ids.

    @param gold_ids: iterable — ids that SHOULD be retrieved
    @param retrieved_ids: list — ids returned by the retriever, in order
    @param k: int | None
    @return: float — in [0.0, 1.0]

    Examples:
        >>> retrieval_recall_at_k({"a", "b"}, ["a", "c", "b"], k=2)
        0.5
    """
    raise NotImplementedError("Implement retrieval_recall_at_k")


def context_precision(gold_ids, retrieved_ids, k=None):
    """Fraction of retrieved chunks that are relevant (in gold).

    Return 0.0 if nothing was retrieved (within the k cutoff).

    @param gold_ids: iterable
    @param retrieved_ids: list
    @param k: int | None
    @return: float — in [0.0, 1.0]
    """
    raise NotImplementedError("Implement context_precision")


def answer_faithfulness(answer, contexts, threshold=0.5):
    """Heuristic: is the answer grounded in the retrieved contexts?

    Compute the fraction of the answer's content words (length > 2) that
    also appear in the concatenated context vocabulary. Return
    {"score": float, "faithful": score >= threshold}. An answer with no
    content words scores 0.0 and is not faithful.

    @param answer: str
    @param contexts: list[dict] — records with a "text" key
    @param threshold: float
    @return: dict
    """
    raise NotImplementedError("Implement answer_faithfulness")


def answer_contains_citation(answer):
    """Whether the answer cites a context marker like [1].

    @param answer: str
    @return: bool
    """
    raise NotImplementedError("Implement answer_contains_citation")


def evaluate_qa(pipeline, qa_set, k=3):
    """Run retrieval + faithfulness metrics over a labelled QA set.

    For each item {"question", "gold_ids"}, call pipeline.answer, compute
    recall@k, context precision, and faithfulness, and average them.
    Return {"recall_at_k", "context_precision", "faithfulness", "n",
    "per_question"} where per_question carries per-item detail including
    "retrieved_ids".

    @param pipeline: a RagPipeline (already ingested)
    @param qa_set: list[dict]
    @param k: int
    @return: dict
    """
    raise NotImplementedError("Implement evaluate_qa")
