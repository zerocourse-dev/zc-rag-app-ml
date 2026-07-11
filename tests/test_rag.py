"""Tests for the RAG pipeline. Students: DO NOT modify this file."""

import pytest

from lib.embeddings import LocalEmbedder
from lib.rag import FakeLLM, RagPipeline, SYSTEM_PROMPT
from lib.vector_store import VectorStore
from tests.fixtures import DOCS, QA_SET


def build_pipeline(llm=None, chunk_size=40, chunk_overlap=8):
    return RagPipeline(
        LocalEmbedder(),
        VectorStore(),
        llm or FakeLLM(),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


class TestIngest:
    def test_ingest_returns_chunk_count(self):
        p = build_pipeline()
        n = p.ingest(DOCS)
        assert n == len(p.store)
        assert n >= len(DOCS)

    def test_ingest_empty_docs_raises(self):
        p = build_pipeline()
        with pytest.raises(ValueError):
            p.ingest([])

    def test_retrieve_before_ingest_raises(self):
        # RuntimeError but specifically NOT NotImplementedError (a
        # subclass) — an unimplemented stub must not satisfy this.
        p = build_pipeline()
        with pytest.raises(RuntimeError) as exc:
            p.retrieve("anything")
        assert not isinstance(exc.value, NotImplementedError)

    def test_ids_follow_doc_chunk_scheme(self):
        p = build_pipeline()
        p.ingest(DOCS)
        # Every fixture doc is one chunk at the default size.
        ids = [r["id"] for r in p.retrieve("plants sunlight energy", k=10)]
        assert "0-0" in ids


class TestRetrieve:
    def test_retrieves_relevant_chunk_first(self):
        p = build_pipeline()
        p.ingest(DOCS)
        top = p.retrieve("how do plants use sunlight", k=1)
        assert top[0]["id"] == "0-0"

    def test_retrieves_k_results(self):
        p = build_pipeline()
        p.ingest(DOCS)
        assert len(p.retrieve("water rain clouds", k=3)) == 3

    def test_each_topic_retrieves_its_own_doc(self):
        p = build_pipeline()
        p.ingest(DOCS)
        for item in QA_SET:
            top = p.retrieve(item["question"], k=1)
            assert top[0]["id"] == item["gold_ids"][0], item["question"]


class TestBuildPrompt:
    def test_prompt_includes_system_and_question(self):
        p = build_pipeline()
        prompt = p.build_prompt("What is X?", [{"id": "a", "text": "X is Y"}])
        assert SYSTEM_PROMPT in prompt
        assert "What is X?" in prompt

    def test_prompt_numbers_contexts(self):
        p = build_pipeline()
        prompt = p.build_prompt(
            "q", [{"id": "a", "text": "first"}, {"id": "b", "text": "second"}]
        )
        assert "[1] first" in prompt
        assert "[2] second" in prompt

    def test_prompt_with_no_contexts_still_has_question(self):
        p = build_pipeline()
        prompt = p.build_prompt("lonely question", [])
        assert "lonely question" in prompt


class TestAnswer:
    def test_answer_returns_answer_contexts_and_prompt(self):
        p = build_pipeline()
        p.ingest(DOCS)
        result = p.answer("who invented the printing press", k=2)
        assert set(result) == {"answer", "contexts", "prompt"}
        assert len(result["contexts"]) == 2

    def test_answer_uses_retrieved_context(self):
        # FakeLLM echoes the context markers it saw; a grounded answer
        # therefore references [1].
        p = build_pipeline()
        p.ingest(DOCS)
        result = p.answer("how do honeybees make honey", k=2)
        assert "[1]" in result["answer"]

    def test_answer_is_deterministic(self):
        p1 = build_pipeline()
        p1.ingest(DOCS)
        p2 = build_pipeline()
        p2.ingest(DOCS)
        q = "what is magma called at the surface"
        assert p1.answer(q)["answer"] == p2.answer(q)["answer"]

    def test_canned_fake_llm_is_used(self):
        llm = FakeLLM(canned={"printing press": "Gutenberg, around 1440."})
        p = build_pipeline(llm=llm)
        p.ingest(DOCS)
        result = p.answer("who invented the printing press", k=2)
        assert result["answer"] == "Gutenberg, around 1440."

    def test_fake_llm_records_last_prompt(self):
        llm = FakeLLM()
        p = build_pipeline(llm=llm)
        p.ingest(DOCS)
        p.answer("water cycle", k=1)
        assert llm.last_prompt is not None
        assert "water" in llm.last_prompt.lower()
