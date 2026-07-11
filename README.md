# RAG Application — Retrieval-Augmented Generation from Scratch

Build the machinery behind every "chat with your documents" app: split a
knowledge base into chunks, embed them, retrieve the relevant ones for a
question, assemble a grounded prompt, generate an answer, and — the part
most tutorials skip — **evaluate** whether retrieval and the answer were
actually any good.

Everything here is deterministic and offline. The embeddings are a
TF-IDF vectorizer you implement (a real retrieval baseline, no model
download), and the language model is *injected* — a `FakeLLM` in the
tests, a real API client when you deploy. That separation is the whole
point: your pipeline is testable without a network call or an API key.

## What you build

| Module | What it does |
|---|---|
| `lib/chunking.py` | Sliding-window word chunks with overlap, no text lost at boundaries |
| `lib/embeddings.py` | A deterministic TF-IDF `LocalEmbedder` + `cosine_similarity` |
| `lib/vector_store.py` | Brute-force top-k cosine retrieval with deterministic tie-breaking |
| `lib/rag.py` | `RagPipeline` (ingest → retrieve → build_prompt → answer) + a `FakeLLM` test double |
| `lib/evaluation.py` | recall@k, context precision, a faithfulness heuristic, and a QA-set harness |

Work in that order — each module builds on the one above it.

## Getting started

```bash
pip install -r requirements.txt
pytest
```

Every test fails until you implement the function it covers. Make them
pass one module at a time. The tests run against a small fixed knowledge
base in `tests/fixtures.py` (five topics, five gold-labelled questions),
so results are reproducible.

## Why an injected LLM

`RagPipeline` takes an `llm_client` — any object with a
`.complete(prompt) -> str` method. In tests you pass `FakeLLM`, which
returns a deterministic response derived from the prompt (so a test can
prove the answer was grounded in the retrieved context). In production
you pass a real client. Nothing about the retrieval, chunking, or
evaluation logic changes.

## The deploy milestone

The checkpoint also asks you to **deploy** the app against a real LLM.
That half is written up in `DEPLOY.md` and reviewed by Bodhi — wire a
real client (Claude via the Anthropic API / RubyLLM, or another
provider) behind the same `.complete` interface, point it at a knowledge
base you care about, and host it. Your `evaluate_qa` metrics become your
before/after evidence that retrieval is working.

## Tips

- **Chunking:** advance by `size - overlap` words and stop when a window
  reaches the end — no tiny trailing chunk, and every word appears at
  least once.
- **Embeddings:** sort the vocabulary so the layout is stable; use a
  smoothed IDF so nothing divides by zero; L2-normalize so cosine
  similarity is a dot product.
- **Retrieval ties:** when two chunks score equally, the earlier insert
  must win — otherwise your results depend on iteration order.
- **Faithfulness:** a grounded answer reuses the vocabulary of its
  sources; a hallucinated one invents terms the context never mentioned.
