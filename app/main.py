"""HTTP layer: routes, logging and error mapping. Business logic lives in other modules."""

import logging
import time

from dotenv import load_dotenv

# Load settings from .env before anything reads them (shell variables take priority).
load_dotenv()

from fastapi import Depends, FastAPI, HTTPException  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402

from app.analyzers import get_analyzer  # noqa: E402
from app.answering import answer_question, get_answerer, get_searcher  # noqa: E402
from app.retrieval import get_retrievers  # noqa: E402
from app.schemas import (  # noqa: E402
    AnalyzeRequest,
    AnalyzeResponse,
    AskRequest,
    AskResponse,
    SearchRequest,
    SearchResponse,
    Stats,
    StatsRequest,
)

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


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest, searcher=Depends(get_searcher), answerer=Depends(get_answerer)):
    started = time.perf_counter()
    try:
        # Search is ordinary blocking code; a worker thread keeps the server responsive.
        hits = await run_in_threadpool(searcher.search, request.question)
    except Exception as exc:
        logger.warning("ask_failed stage=search error=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Search service unavailable") from exc

    try:
        result, usage = await answer_question(request.question, hits, answerer)
    except Exception as exc:
        logger.warning(
            "ask_failed stage=answer error=%s status=%s code=%s",
            type(exc).__name__,
            getattr(exc, "status_code", None),
            getattr(exc, "code", None),
        )
        raise HTTPException(status_code=502, detail="Answer service unavailable") from exc

    usage.latency_ms = round((time.perf_counter() - started) * 1000)
    logger.info(
        "ask_ok model=%s hits=%d abstained=%s citations=%d input_tokens=%d output_tokens=%d cost_usd=%s latency_ms=%d",
        usage.model,
        len(hits),
        result.abstained,
        len(result.citations),
        usage.input_tokens,
        usage.output_tokens,
        usage.estimated_cost_usd,
        usage.latency_ms,
    )
    return AskResponse(**result.model_dump(), usage=usage)


@app.post("/stats", response_model=Stats)
async def stats(request: StatsRequest):
    words = request.text.split()
    return Stats(word_count=len(words), character_count=len(request.text))


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest, retrievers=Depends(get_retrievers)):
    # Sync (def, not async def): embedding is CPU-bound, so FastAPI runs it in a thread
    # pool instead of blocking the event loop.
    started = time.perf_counter()
    hits = retrievers[request.mode].search(request.query, request.k)
    logger.info(
        "search_ok mode=%s k=%d hits=%d top_score=%s latency_ms=%d",
        request.mode,
        request.k,
        len(hits),
        hits[0].score if hits else None,
        round((time.perf_counter() - started) * 1000),
    )
    return SearchResponse(query=request.query, mode=request.mode, hits=hits)
