"""Tests for the evaluation: the labels are checked against the real corpus on purpose,
because a label that no longer matches the documents makes every score wrong."""

import pytest

from app.evaluation import CORPUS_DIR, Evidence, Question, find_broken_labels, load_questions
from app.ingest import Chunk, chunk_pages, load_corpus


def make_chunk(text: str, source: str = "a.md", page: int = 1) -> Chunk:
    return Chunk(source=source, page=page, index=0, text=text)


# --- Step 1: labeled questions ---------------------------------------------------

def test_question_set_is_large_enough_and_ids_are_unique():
    questions = load_questions()
    assert sum(q.answerable for q in questions) >= 30
    assert len({q.id for q in questions}) == len(questions)


@pytest.mark.parametrize("max_chars", [300, 500, 1000])
def test_every_label_matches_the_corpus_at_any_chunk_size(max_chars):
    pages, _ = load_corpus(CORPUS_DIR)
    assert find_broken_labels(load_questions(), chunk_pages(pages, max_chars=max_chars)) == []


def test_evidence_needs_the_right_file_page_and_text():
    evidence = Evidence(source="a.md", page=1, quote="30 minutes")
    assert evidence.is_in(make_chunk("Warm up for 30\nminutes."))  # a line break is fine
    assert not evidence.is_in(make_chunk("Warm up for 15 minutes."))
    assert not evidence.is_in(make_chunk("Warm up for 30 minutes.", source="b.md"))
    assert not evidence.is_in(make_chunk("Warm up for 30 minutes.", page=2))


def test_broken_label_is_reported():
    wrong = Evidence(source="a.md", page=1, quote="not there")
    question = Question(id="q1", category="lookup", question="?", answer="-", facts=[[wrong]])
    assert find_broken_labels([question], [make_chunk("something else")]) == ["q1: a.md page 1: 'not there'"]
