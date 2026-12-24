"""Grounded answering: answer a question using only passages found by search.

Day 9, built step by step:
  Step 1  The search interface this module needs, plus a stub
"""

from typing import Protocol

from pydantic import BaseModel

from app.ingest import Chunk


# --- Step 1: what we need from search -------------------------------------------

class SearchHit(BaseModel):
    """One search result: a chunk (which knows its source and page) and how well it matched."""

    chunk: Chunk
    score: float  # higher = better match


class Searcher(Protocol):
    """Anything with this method can feed /ask (like a C# interface, but matched by shape:
    a class does not have to declare that it implements it)."""

    async def search(self, query: str, k: int = 5) -> list[SearchHit]: ...


class StubSearcher:
    """Temporary stand-in for semantic search. It ignores the question and always returns
    the same passages, so the answering code has to notice when they don't help."""

    async def search(self, query: str, k: int = 5) -> list[SearchHit]:
        warm_up = Chunk(
            source="cal-200-user-manual.pdf", page=3, index=0, title="CAL-200 Pressure Calibrator - User Manual",
            text="4.1 Start-up\n1. Press and hold POWER for 2 seconds.\n"
                 "2. Allow the instrument to warm up for 30 minutes before use.",
        )
        interval = Chunk(
            source="sop-022-out-of-tolerance.md", page=1, index=2, title="SOP-022 Out-of-Tolerance Handling",
            text="## 4. Corrective actions\n- After an OOT, halve the calibration interval for that unit.",
        )
        return [SearchHit(chunk=warm_up, score=0.8), SearchHit(chunk=interval, score=0.4)][:k]


def get_searcher() -> Searcher:
    """FastAPI dependency: the one place that decides which search /ask uses."""
    return StubSearcher()
