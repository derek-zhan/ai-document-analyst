# AI Document Analyst (Week 1 starter)

Python 3.11+ recommended. Starts in **mock mode**, so no API key or paid requests are needed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to try `POST /analyze`.

```bash
curl -X POST http://127.0.0.1:8000/analyze -H 'Content-Type: application/json' -d '{"text":"The calibration report indicates a 3.2% measurement deviation. The device requires recalibration before deployment."}'
```

## Tests

```bash
pytest -q
```

## Enable a real LLM (optional, incurs API usage costs)

Create `.env` from `.env.example` and set `USE_LLM=1`. Claude is the default provider:

- `LLM_PROVIDER=anthropic` (default) needs `ANTHROPIC_API_KEY`; model via `ANTHROPIC_MODEL` (default `claude-opus-5-5`).
- `LLM_PROVIDER=openai` needs `OPENAI_API_KEY`; model via `OPENAI_MODEL`.

Then launch with:

```bash
set -a; source .env; set +a
uvicorn app.main:app --reload
```

For Windows PowerShell, set the variables in your shell instead. Never commit `.env`.

## Exercises

1. Add a word count and character count to a separate utility module.
2. Add a `/stats` endpoint.
3. Implement a `GET /health` test and invalid-input tests.
4. Add a latency log around model calls.
5. Make the mock analyzer return action items using simple rules.
6. Add tests using dependency overrides to simulate provider errors.

The mock mode intentionally does not provide genuine summarization. It allows you to build and test the API without model costs.
