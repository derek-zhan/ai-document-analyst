# Learning plan: AI Document Analyst (4 weeks)

The goal is not only to build the project, but to be able to **explain the process and the techniques in an interview**: what you built, why it's designed that way, how you measured it, and what you'd do next.

Each day has four parts:
- **Build:** what gets added to the project
- **Learn:** the techniques and concepts behind it
- **Say it:** a 2–3 sentence answer you can give in an interview
- **Be ready for:** follow-up questions interviewers ask, with short answers

---

## The story framework (use it for any question about this project)

Interviewers remember a **process** more than a list of features. Tell every part of this project as:

1. **Problem:** what a user needs ("find the right calibration fact across 16 documents, and cite it")
2. **Baseline:** the simplest thing that works
3. **Measure:** an eval set with numbers, broken down by failure type
4. **Iterate:** one change at a time, re-measured against the baseline
5. **Trade-offs:** what you didn't do, and why (cost, latency, complexity)

**The one-liner:** "A FastAPI service that answers questions over technical documents with cited sources. I built it eval-first: every retrieval and answer change is measured against a labelled question set, including trap questions for near-duplicate products, outdated documents, unanswerable questions and prompt injection."

## Numbers to quote (update as you go)

| Metric | Value | Day |
|---|---|---|
| Corpus | 16 documents (6 PDFs) → 66 chunks | 6 |
| Tests | 80, none call a paid API or download a model | 7 |
| Semantic retrieval, k=5 | hit 0.91 · recall 0.80 · MRR 0.58 | 7 |
| Weakest categories | similar devices MRR 0.33, exact IDs MRR 0.41, multi-hop recall 0.53 | 7 |
| Hybrid retrieval, k=5 | _fill in_ | 8 |
| Answer faithfulness / correct refusals | _fill in_ | 10 |
| Cost and latency per answer | _fill in_ | 13 |

---

# Week 1: LLM service foundation ✅

### Day 1: API skeleton
- **Build:** FastAPI app, `/health`, `/stats`, Pydantic request models, first tests.
- **Learn:** request validation at the boundary; why typed schemas beat hand-written `if` checks; automatic OpenAPI docs.
- **Say it:** "Every request is validated by Pydantic before my code runs, so bad input becomes a clean 422 instead of a crash deep in the logic."
- **Be ready for:** *Why FastAPI?* Async support, type-driven validation, free OpenAPI docs.

### Day 2: LLM structured output
- **Build:** `/analyze` returning a typed `Analysis` (document type, summary, keywords, action items); Claude as default, OpenAI switchable; mock mode.
- **Learn:** structured outputs (the model is constrained to a JSON schema); validating the model's output as well as the user's input; provider abstraction.
- **Say it:** "I treat the LLM like an unreliable external service: its output is validated against the same Pydantic schema, and malformed output is a handled error, not a crash."
- **Be ready for:** *How do you get reliable JSON from an LLM?* Structured outputs / JSON schema, then validate anyway. *Why a mock mode?* Free, fast, deterministic dev and tests.

### Day 3: Cost, tokens and latency
- **Build:** token usage, estimated cost and latency in every response and log line; `.env` loading.
- **Learn:** pricing is per input/output token; output tokens cost more; measure before optimizing.
- **Say it:** "Every call reports tokens, cost and latency, so I can say what a feature costs per request rather than guess."
- **Be ready for:** *How would you cut cost?* A smaller model for easy tasks, prompt caching, shorter context (better retrieval), batching.

### Day 4: Tool calling
- **Build:** a manual tool-use loop with a read-only `get_device_specs` tool.
- **Learn:** the model *asks* for a tool call, your code runs it and returns the result, and the loop repeats until a final answer. Tools give the model facts it can't know. Read-only tools are safe by design.
- **Say it:** "I wrote the tool loop by hand instead of using a framework, so I understand exactly what an agent does: request, execute, return, repeat, with a step limit."
- **Be ready for:** *What can go wrong?* Infinite loops (cap the steps), bad tool arguments (validate them), unsafe actions (read-only tools or human approval).

### Day 5: Production structure
- **Build:** split into modules; SDK clients injected through the constructor; structured logging; tests with fake clients.
- **Learn:** dependency injection makes failures testable (refusals, malformed output, provider errors) at no cost; never log document text or provider error bodies.
- **Say it:** "Every external dependency is injectable, so my tests simulate provider failures for free and the suite never calls a paid API."
- **Be ready for:** *How do you test LLM code?* Fakes for deterministic logic tests; separate evals for quality.

# Week 2: Retrieval-augmented generation (RAG)

### Day 6: Ingestion ✅
- **Build:** loaders for text, CSV and PDF; cleaning; line-aware chunking with overlap; contextual headers; ingestion report; JSONL output.
- **Learn:** chunk size trade-off (too big dilutes the match, too small loses context); overlap keeps facts from being cut in half; **contextual headers** (a lone table row doesn't say which device it describes); deterministic chunk IDs make eval labels stable; report failures per file instead of crashing.
- **Say it:** "Retrieval quality is decided mostly at ingestion. I chunk along line boundaries with overlap, and prefix each chunk with its document title, so a table row like 'E-106 | temperature fault' still carries the fact that it's about the CAL-200."
- **Be ready for:** *How did you choose chunk size?* Started at about 500 characters to fit one table or section; the eval decides whether to change it. *Scanned PDFs?* Detected as empty pages in the report; OCR would be the next step.

### Day 7: Semantic search + retrieval evaluation ✅
- **Build:** local embeddings (bge-small via fastembed); numpy vector index with save/load; cosine search; `/search`; 25 labelled questions; hit@k, recall@k, MRR per category.
- **Learn:**
  - Embeddings map meaning to vectors; cosine similarity on unit vectors is a dot product.
  - Index offline, embed only the query online.
  - Brute force is exact and under 1 ms at this scale; vector DBs add approximate search (HNSW) for millions of vectors.
  - Store the model name with the index: vectors from different models aren't comparable, and mixing them fails silently.
  - **Evaluate retrieval separately from generation:** if the right chunk isn't retrieved, no prompt can fix the answer.
  - Metrics: hit@k (found anything), recall@k (found everything needed; this is the one that matters for multi-hop), MRR (how high it ranks).
- **Say it:** "Before writing any answer prompt, I built a labelled question set and measured retrieval alone. Semantic search got 0.91 hit@5, but MRR was only 0.33 on near-duplicate products and 0.41 on exact part numbers, and multi-hop recall was 0.53. That breakdown told me exactly what to fix next."
- **Be ready for:**
  - *Why not Pinecone/pgvector?* 66 vectors; exact search is faster and simpler. I'd move to pgvector once data needs to live in a database or reaches hundreds of thousands of vectors.
  - *Why a local model?* Free, private, no key; it sits behind an interface, so swapping to Voyage or OpenAI is one class.
  - *Can the similarity score detect "no answer"?* No: unanswerable questions scored up to 0.79, overlapping answerable ones. The answer step has to decide.

### Day 8: Hybrid search
- **Build:** BM25 keyword search; merge it with semantic search using Reciprocal Rank Fusion (RRF); re-run the Day 7 eval and compare.
- **Learn:** keyword search wins on exact identifiers and semantic search wins on paraphrase; RRF merges *ranks*, not scores (the two score scales aren't comparable); tokenization matters for IDs like `E-106`.
- **Say it:** "Semantic search missed exact part numbers, so I added BM25 and fused the rankings with RRF. The exact-ID category went from X to Y without hurting the others."
- **Be ready for:** *Why RRF over a weighted score sum?* No score normalization or tuning needed, and it's robust. *What's BM25?* TF-IDF with saturation and document-length normalization.

### Day 9: Grounded answers with citations
- **Build:** `/ask`: retrieve → prompt with numbered sources → answer with citations to chunk IDs → refuse when the sources don't contain the answer.
- **Learn:** grounding prompts; citation formats; treating retrieved text as data, not instructions; how to handle conflicting sources (prefer the latest revision, flag the conflict).
- **Say it:** "Every claim cites a source chunk, and the model is told to say it doesn't know when the sources don't cover the question. Citations make answers checkable."
- **Be ready for:** *How do you reduce hallucination?* Better retrieval, grounding instructions, mandatory citations, refusal path, then measure it (Day 10).

### Day 10: End-to-end RAG evaluation
- **Build:** answer-level eval: correctness, faithfulness (is every claim supported by the cited chunks?), citation accuracy, correct refusal on unanswerable questions. LLM-as-judge plus a few exact-match checks.
- **Learn:** retrieval metrics vs generation metrics; LLM-as-judge and its biases (check it against your own labels on a sample); regression testing for prompts.
- **Say it:** "I split evaluation into retrieval and generation, so when a score drops I know which stage broke."
- **Be ready for:** *Can you trust an LLM judge?* Only after checking agreement with human labels; use clear rubrics and a different or stronger model.

### Day 11: Reranking and query rewriting
- **Build:** a cross-encoder reranker on the top 20; query rewriting or decomposition for multi-hop questions; compare against Day 8.
- **Learn:** bi-encoder (fast, embeds separately) vs cross-encoder (slow, reads query and chunk together, more accurate); retrieve-many-then-rerank; decomposing questions improves multi-hop recall.
- **Say it:** "Embeddings are fast but coarse, so I retrieve 20 candidates and let a cross-encoder rerank them. That's the standard two-stage design."
- **Be ready for:** *Latency cost?* Measure it; rerank only the top N.

### Day 12: Metadata, freshness and conflicts
- **Build:** document metadata (type, revision, date, device); filters; prefer current revisions; flag outdated sources (the Rev B card trap).
- **Learn:** similarity ≠ correctness or freshness; metadata filtering before or after vector search; superseded documents.
- **Say it:** "Semantic search ranked an outdated quick-start card first for E-106. I added revision metadata so answers prefer the current manual and mention the conflict."

### Day 13: Cost and latency optimization
- **Build:** prompt caching, embedding cache, model routing (small model for easy questions), latency breakdown per stage.
- **Learn:** where time and money go in a RAG call; caching strategies; the trade-off between p50 and p95 latency.
- **Say it:** "I measured cost and latency per stage, then cut them with caching and routing, and checked on the eval set that quality didn't drop."

### Day 14: Prompt injection and guardrails
- **Build:** tests for the injected supplier letter; input/output checks; system prompt hardening; never let document text change instructions.
- **Learn:** direct vs indirect prompt injection; defense in depth (separating data from instructions, least-privilege tools, output validation); you can't fully "solve" injection, only limit what it can do.
- **Say it:** "My corpus includes a planted injection. I test that the system still reports the defective batch instead of obeying the document, and tools are read-only, so a successful injection can't take actions."

# Week 3: Agents

### Day 15: Agent with retrieval tools
- **Build:** an agent loop with `search_docs`, `get_asset`, and a date/arithmetic tool.
- **Learn:** RAG as a tool versus a fixed pipeline; tool design (clear names, narrow inputs, useful errors).

### Day 16: Multi-step reasoning
- **Build:** the agent answers multi-hop questions (bulletin + asset register, SOP + report).
- **Learn:** planning, step limits, stopping conditions; when an agent beats a pipeline and when it's slower, costlier and less predictable.

### Day 17: Reliability
- **Build:** tool-error handling, retries with backoff, timeouts, max steps, structured tool results.
- **Learn:** failure modes of agents (loops, wrong tool, hallucinated arguments) and how to contain each one.

### Day 18: Agent evaluation
- **Build:** task-success eval plus trajectory checks (did it use the right tools, and how many steps did it take?).
- **Learn:** outcome vs process metrics; measuring cost per successful task.

### Day 19: Human in the loop
- **Build:** a "propose action" tool (e.g. flag an asset as overdue) that requires approval.
- **Learn:** read vs write tools; approval gates; audit logs.

### Day 20: Observability
- **Build:** traces per request (retrieval, prompt, tool calls, tokens, latency) with request IDs.
- **Learn:** what to log, what never to log (document text, PII), and debugging from traces.

### Day 21: Week review
- **Build:** refactor, update the README and numbers, write an architecture diagram.
- **Practice:** explain the whole system out loud in 2 minutes.

# Week 4: Product and delivery

### Day 22: UI
- **Build:** a chat UI with clickable citations and source previews.

### Day 23: Streaming
- **Build:** stream answers token by token (server-sent events).
- **Learn:** perceived latency vs total latency.

### Day 24: Docker and deployment
- **Build:** Dockerfile, environment config, deploy to a cloud host.

### Day 25: CI with an eval gate
- **Build:** GitHub Actions running tests plus the retrieval eval; fail the build if metrics regress.
- **Learn:** evals as regression tests for prompts and retrieval.

### Day 26: Feedback and monitoring
- **Build:** thumbs up/down on answers; log failures into new eval questions.
- **Learn:** the data flywheel: production failures become test cases.

### Day 27: Portfolio polish
- **Build:** README with results tables, architecture diagram, 2-minute demo video.

### Day 28: Interview practice
- **Practice:** the 2-minute overview, a 10-minute deep dive, and the follow-up questions from every day above. Prepare one "hardest bug" story and one "trade-off I made" story.
