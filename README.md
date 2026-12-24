# AI Document Analyst

A FastAPI service that analyzes technical documents (calibration reports, manuals) with an LLM and returns a typed result: document type, summary, keywords and action items, plus token usage and estimated cost for every call.

Part of a four-week Applied AI portfolio project. This is the Week 1 foundation; retrieval (RAG), agents and a UI come next.

## Features

- `POST /analyze`: structured document analysis, validated by Pydantic on the way in and on the way out
- **Claude by default** (Anthropic SDK structured outputs), with OpenAI switchable through one setting
- **Mock mode** (the default): runs with no API key and no cost
- **Token, cost and latency** reported in every response and logged
- **Safe failures:** provider errors become a generic `502`; error details never reach clients or logs
- **Tool calling demo:** a manual tool-use loop with a read-only `get_device_specs` tool ([scripts/tool_demo.py](scripts/tool_demo.py))
- **Hybrid search:** `POST /search` combining local embeddings and BM25 keyword search with rank fusion (no API key, no cost)
- **Retrieval evaluation:** 25 labelled questions with hit@k, recall@k and MRR, comparing search modes by question type
- 89 automated tests; none of them call a paid API or download a model

## Setup

Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to try the API.

## Sample requests

```bash
curl -X POST http://127.0.0.1:8000/analyze -H 'Content-Type: application/json' \
  -d '{"text":"The calibration report indicates a 3.2% measurement deviation. The device requires recalibration before deployment."}'
```

Response (real-LLM mode):

```json
{
  "document_type": "calibration_report",
  "summary": "...",
  "keywords": ["calibration", "measurement deviation"],
  "action_items": ["Recalibrate the device before deployment"],
  "usage": {"model": "claude-opus-5-5", "input_tokens": 180, "output_tokens": 95,
            "estimated_cost_usd": 0.00262, "latency_ms": 2140}
}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `POST /analyze` | Analyze a document (10–20,000 characters) |
| `POST /ask` | Answer a question from the documents, with cited quotes, or abstain |
| `POST /stats` | Word and character counts |
| `POST /search` | Search the corpus: `{"query": "...", "k": 5, "mode": "hybrid"}` (or `semantic`, `keyword`) |

## Search (Days 7–8)

```bash
python -m app.ingest                 # corpus -> data/processed/chunks.jsonl
python -m app.retrieval              # embed chunks -> data/processed/index_*.{npy,json}
python -m scripts.eval_retrieval     # compare semantic / keyword / hybrid, saved to data/eval/results/
python -m scripts.eval_retrieval --mode hybrid --k 3 --show-misses
```

Three modes, chosen per request with `"mode"` in `POST /search` (default `hybrid`):

- **semantic:** chunks embedded with `BAAI/bge-small-en-v1.5` via fastembed (ONNX on CPU, ~70 MB downloaded once); exact cosine similarity in numpy. For ~100 chunks this takes well under a millisecond, so a vector database would add complexity without benefit. The index records which model built it and refuses to load with a different one.
- **keyword:** BM25, written from scratch (~60 lines). The tokenizer keeps identifiers like `E-106` or `AD-250-NPT` whole, and also indexes their parts.
- **hybrid:** both rankings merged with Reciprocal Rank Fusion (RRF, k=60). RRF combines rank positions rather than raw scores, because cosine (0–1) and BM25 (0–30) scores aren't on comparable scales.

Results on the 22 answerable questions in [data/eval/retrieval_questions.jsonl](data/eval/retrieval_questions.jsonl). Each cell is hit@k / recall@k / MRR:

| k = 5 | n | semantic | keyword | hybrid |
|---|---|---|---|---|
| overall | 22 | 1.00 / 0.89 / 0.73 | 0.95 / 0.91 / 0.75 | **1.00 / 0.92 / 0.84** |
| similar devices | 5 | 1.00 / 1.00 / 0.63 | 1.00 / 1.00 / 0.70 | 1.00 / 1.00 / 0.77 |
| exact identifiers | 5 | 1.00 / 1.00 / 0.61 | 1.00 / 1.00 / 0.63 | 1.00 / 1.00 / 0.65 |
| single fact | 7 | 1.00 / 1.00 / 0.81 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| multi-hop | 5 | 1.00 / 0.53 / 0.84 | 0.80 / 0.60 / 0.57 | 1.00 / 0.63 / 0.87 |

Hybrid has the best overall MRR (0.84 vs 0.73 semantic), meaning the right chunk ranks higher. The remaining weak spot is **multi-hop recall (0.63)**: questions that need 2–3 documents usually retrieve only some of them. Similarity scores also can't tell an unanswerable question apart from an answerable one.

Labels are **evidence groups**: a question needs one chunk from each group, and any chunk in a group counts, because the same fact often appears in several chunks. The Day 7 labels listed only one chunk per fact, which under-reported semantic search (MRR 0.58 instead of 0.73); they were corrected on Day 8.

## Ask a question

Needs the search index (see above). `USE_LLM` picks the answerer: a simple rule-based mock by default, a real model when set to `1`.

```bash
curl -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"How long must the CAL-250 warm up before use?"}'
```

The response has `answer`, `abstained`, `citations` (`source`, `page`, `quote`) and `usage`. Every quote is checked in code against the passage it cites; if none survives, the service abstains instead of answering. The check proves that a quote exists, not that it supports the answer; that needs the Day 10 evaluation.

## Configuration

Copy `.env.example` to `.env`. The app loads it automatically; variables already set in your shell take priority. Never commit `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `USE_LLM` | `0` | `1` calls a real model (paid); anything else uses mock mode |
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `openai` |
| `ANTHROPIC_API_KEY` | none | Required when the provider is `anthropic` |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Any Claude model ID, e.g. `claude-haiku-5-5` for low cost |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | none / `gpt-5.1-mini` | Used when the provider is `openai` |

## Tool calling demo

Makes real, paid API calls (about $0.01 per question on Opus):

```bash
python -m scripts.tool_demo "Compare the tolerances of CAL-200 and PRS-310"
```

## Tests

```bash
pytest -q
```

Tests always run in mock mode or with fake SDK clients, even if `.env` sets `USE_LLM=1`.

## Project layout

```
app/
  main.py       HTTP routes, logging, error mapping
  schemas.py    Pydantic request/response models
  analyzers.py  Mock, Claude and OpenAI analyzers + provider selection
  pricing.py    Token prices and cost estimates
  ingest.py     Load, clean and chunk the corpus (Day 6)
  embeddings.py Embedder interface + local fastembed model (Day 7)
  retrieval.py  Vector index, semantic/keyword/hybrid retrievers, RRF (Days 7–8)
  keyword.py    BM25 keyword search and tokenizer (Day 8)
  retrieval_eval.py  hit@k, recall@k, MRR (Day 7)
scripts/
  tool_demo.py  Manual tool-calling loop (Day 4)
  eval_retrieval.py  Run the retrieval evaluation (Day 7)
tests/          pytest suite (API, analyzers, pricing, tool demo, health client)
```
