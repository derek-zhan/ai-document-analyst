"""Tests for grounded answering and POST /ask. No network, no database, no cost."""

from app.answering import StubSearcher


def test_stub_search_returns_hits_with_source_and_page_best_first():
    hits = StubSearcher().search("anything")
    assert (hits[0].source, hits[0].page) == ("cal-200-user-manual.pdf", 3)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert len(StubSearcher().search("anything", k=1)) == 1
