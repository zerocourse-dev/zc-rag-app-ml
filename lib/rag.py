# RAG Pipeline — Retrieval-Augmented Generation
#
# This ties the pieces together: ingest documents (chunk -> embed ->
# store), retrieve the most relevant chunks for a query, assemble a
# grounded prompt, and hand it to a language model for the final answer.
#
# The language model is INJECTED, not hard-wired. Any object with a
# `.complete(prompt) -> str` method works — a real API client in
# production, and the deterministic FakeLLM below in tests. That is what
# makes the whole pipeline testable offline.

from __future__ import annotations

from lib.chunking import chunk_document

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using ONLY the "
    "context below. If the context does not contain the answer, say you "
    "don't know. Cite the context by its [n] marker."
)


class FakeLLM:
    """A deterministic stand-in for a real language model.

    It does not generate anything intelligent — it produces a fixed,
    inspectable response derived from the prompt so tests can assert on
    the pipeline's behaviour without a network call or randomness.

    The default response echoes the retrieved context markers (e.g. [1])
    it was given, which lets a test verify the answer was grounded in
    retrieval. If constructed with a `canned` mapping of
    question-substring -> answer, it returns the matching canned answer.
    It records the last prompt it saw on `self.last_prompt`.
    """

    def __init__(self, canned=None):
        self._canned = canned or {}
        self.last_prompt = None

    def complete(self, prompt):
        raise NotImplementedError("Implement FakeLLM.complete")


class RagPipeline:
    """End-to-end retrieval-augmented generation.

    @param embedder: an object with fit(corpus) and embed(text)
    @param store: a VectorStore
    @param llm_client: an object with complete(prompt) -> str
    """

    def __init__(self, embedder, store, llm_client, chunk_size=40, chunk_overlap=8):
        self.embedder = embedder
        self.store = store
        self.llm = llm_client
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._ingested = False

    def ingest(self, docs):
        """Chunk, embed, and store a list of documents.

        Chunk every doc, fit the embedder on ALL chunks first (so IDF sees
        the whole corpus), then embed and store each chunk with an id of
        the form "<doc_index>-<chunk_index>". Raise ValueError if no
        chunks are produced. Return the number of chunks stored.

        @param docs: list[str]
        @return: int
        """
        raise NotImplementedError("Implement RagPipeline.ingest")

    def retrieve(self, query, k=3):
        """Return the top-k stored chunks for a query.

        Embed the query and search the store. Raise RuntimeError if called
        before ingest().

        @param query: str
        @param k: int
        @return: list[dict] — {"id", "text", "score"}
        """
        raise NotImplementedError("Implement RagPipeline.retrieve")

    def build_prompt(self, query, contexts):
        """Assemble the final prompt from a query and retrieved contexts.

        Include SYSTEM_PROMPT, then each context numbered with a [n]
        marker (e.g. "[1] ..."), then the question. The [n] markers let
        the model cite sources and let tests verify grounding.

        @param query: str
        @param contexts: list[dict] — records with a "text" key
        @return: str
        """
        raise NotImplementedError("Implement RagPipeline.build_prompt")

    def answer(self, query, k=3):
        """Retrieve, build a prompt, and generate an answer.

        @param query: str
        @param k: int
        @return: dict — {"answer", "contexts", "prompt"}
        """
        raise NotImplementedError("Implement RagPipeline.answer")
