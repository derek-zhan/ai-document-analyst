"""Checks on the labeled questions themselves. These use the real corpus on purpose: a label
that points at a chunk that no longer exists would count a correct search as a miss."""

from pathlib import Path

from app.ingest import chunk_pages, load_corpus
from app.retrieval_eval import load_questions

DATA = Path(__file__).resolve().parent.parent / "data"
QUESTIONS = load_questions(DATA / "eval" / "retrieval_questions.jsonl")


def test_question_set_is_large_enough_and_ids_are_unique():
    assert sum(q.answerable for q in QUESTIONS) >= 30
    assert len({q.id for q in QUESTIONS}) == len(QUESTIONS)


def test_every_question_has_an_expected_answer():
    assert [q.id for q in QUESTIONS if not q.answer] == []


def test_every_label_points_at_a_real_chunk():
    pages, _ = load_corpus(DATA / "corpus")
    real_ids = {chunk.id for chunk in chunk_pages(pages)}
    broken = [(q.id, chunk_id) for q in QUESTIONS for group in q.evidence for chunk_id in group if chunk_id not in real_ids]
    assert broken == []
