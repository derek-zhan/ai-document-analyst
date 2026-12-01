"""HTTP layer: routes, logging and error mapping. Business logic lives in other modules."""

import logging
import time

from dotenv import load_dotenv

# Load settings from .env before anything reads them (shell variables take priority).
load_dotenv()

from fastapi import Depends, FastAPI, HTTPException  # noqa: E402

from app.analyzers import get_analyzer  # noqa: E402
from app.schemas import AnalyzeRequest, AnalyzeResponse, Stats, StatsRequest  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("app")

app = FastAPI(title="AI Document Analyst", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest, analyzer=Depends(get_analyzer)):
    started = time.perf_counter()
    try:
        analysis, usage = await analyzer.analyze(request.text)
    except Exception as exc:
        # Log enough to debug (error type, HTTP status, provider error code) but never the
        # message body, which can echo document text. Clients only get a generic 502.
        logger.warning(
            "analyze_failed error=%s status=%s code=%s",
            type(exc).__name__,
            getattr(exc, "status_code", None),
            getattr(exc, "code", None),
        )
        raise HTTPException(status_code=502, detail="Analysis service unavailable") from exc

    usage.latency_ms = round((time.perf_counter() - started) * 1000)
    logger.info(
        "analyze_ok model=%s input_tokens=%d output_tokens=%d cost_usd=%s latency_ms=%d",
        usage.model,
        usage.input_tokens,
        usage.output_tokens,
        usage.estimated_cost_usd,
        usage.latency_ms,
    )
    return AnalyzeResponse(**analysis.model_dump(), usage=usage)


@app.post("/stats", response_model=Stats)
async def stats(request: StatsRequest):
    words = request.text.split()
    return Stats(word_count=len(words), character_count=len(request.text))
