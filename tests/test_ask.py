"""Tests for grounded answering and POST /ask. No network, no database, no cost."""

from app.answering import StubSearcher


async def test_stub_search_returns_hits_with_source_and_page_best_first():
    hits = await StubSearcher().search("anything")
    assert (hits[0].chunk.source, hits[0].chunk.page) == ("cal-200-user-manual.pdf", 3)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert len(await StubSearcher().search("anything", k=1)) == 1
