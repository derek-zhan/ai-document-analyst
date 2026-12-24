"""Grounded answering: answer a question using only passages found by search.

Day 9, built step by step:
  Step 1  The search interface this module needs, plus a stub
"""

from typing import Protocol

from pydantic import BaseModel


# --- Step 1: what we need from search -------------------------------------------

class SearchHit(BaseModel):
    """One search result: a passage, where it came from, and how well it matched."""

    id: str
    source: str
    page: int
    title: str
    text: str
    score: float  # higher = better; the scale depends on the search method


class Searcher(Protocol):
    """Anything with this method can feed /ask (like a C# interface, but matched by shape:
    a class does not have to declare that it implements it)."""

    def search(self, query: str, k: int = 5) -> list[SearchHit]: ...


class StubSearcher:
    """Temporary stand-in for semantic search. It ignores the question and always returns
    the same passages, so the answering code has to notice when they don't help."""

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        warm_up = SearchHit(
            id="cal-200-user-manual.pdf#p3#c0", source="cal-200-user-manual.pdf", page=3, score=0.8,
            title="CAL-200 Pressure Calibrator - User Manual",
            text="4.1 Start-up\n1. Press and hold POWER for 2 seconds.\n"
                 "2. Allow the instrument to warm up for 30 minutes before taking calibration readings.",
        )
        interval = SearchHit(
            id="sop-022-out-of-tolerance.md#p1#c2", source="sop-022-out-of-tolerance.md", page=1, score=0.4,
            title="SOP-022 Out-of-Tolerance Handling",
            text="## 4. Corrective actions\n- After an OOT, halve the calibration interval for that unit.",
        )
        return [warm_up, interval][:k]


def get_searcher() -> Searcher:
    """FastAPI dependency: the one place that decides which search /ask uses."""
    return StubSearcher()
