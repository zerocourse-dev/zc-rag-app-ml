# Deploy Milestone — Wire a Real LLM and Ship It

> This is the written half of the checkpoint. Replace every
> `<!-- TODO -->` with your own work. Bodhi reviews this document
> alongside your code.

Your pipeline already works offline with `FakeLLM`. Deployment means
swapping in a real language model behind the same `.complete(prompt)`
interface, pointing the knowledge base at real documents, and hosting the
result — without changing your retrieval, chunking, or evaluation code.

## Real LLM client

<!-- TODO -->
Describe the client you wired in (Claude via the Anthropic API / RubyLLM,
or another provider). Show the adapter class that implements
`.complete(prompt) -> str`, where the API key comes from (an environment
variable, never committed), and how you handle rate limits and errors.

## The knowledge base

<!-- TODO -->
What documents did you ingest, and why? What chunk size and overlap did
you settle on, and what did you observe when you changed them?

## Hosting

<!-- TODO -->
How and where you deployed it (a small web service, a CLI, a serverless
function). Include how a user asks a question and gets an answer.

## Before/after evaluation

<!-- TODO -->
Run `evaluate_qa` against a labelled question set for your knowledge base.
Report recall@k, context precision, and faithfulness. What did you change
to improve them, and did the numbers move?
