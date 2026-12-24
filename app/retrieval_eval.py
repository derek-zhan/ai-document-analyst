"""Retrieval evaluation: does the right chunk show up in the top k results?

We grade retrieval on its own, before any LLM writes an answer. If the right chunk
never reaches the model, no prompt can fix the answer, so this is the first thing to measure.

Labels are EVIDENCE GROUPS: a list of groups, each group a list of interchangeable chunks.
A question needs one chunk from every group. Example: "Is CAL200-20418 affected by SB-2026-07?"
needs (the asset register row OR the certificate, which both give its firmware) AND (the bulletin).
Listing alternatives matters: the same fact often appears in several chunks, and a label with
only one of them marks correct retrievals as misses.

Metrics (per question, then averaged):
- hit@k:    1 if ANY group is satisfied in the top k, else 0
- recall@k: fraction of groups satisfied in the top k (all of them are needed for multi-hop)
- MRR:      1 / rank of the first relevant chunk (1.0 = ranked first, 0.5 = second, 0 = missing)
"""

import json
from pathlib import Path

from pydantic import BaseModel

from app.retrieval import Searcher


class EvalQuestion(BaseModel):
    id: str
    category: str
    question: str
    evidence: list[list[str]]  # groups of chunk IDs; empty = the corpus can't answer it
    answer: str = ""  # what a correct answer says; used to judge generated answers, not retrieval

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)


class QuestionResult(EvalQuestion):
    retrieved: list[str]
    top_score: float
    hit: float
    recall: float
    reciprocal_rank: float


def load_questions(path: Path) -> list[EvalQuestion]:
    with path.open(encoding="utf-8") as f:
        return [EvalQuestion(**json.loads(line)) for line in f if line.strip()]


def _satisfied(retrieved: list[str], evidence: list[list[str]]) -> list[bool]:
    found = set(retrieved)
    return [bool(found & set(group)) for group in evidence]


def hit_at_k(retrieved: list[str], evidence: list[list[str]]) -> float:
    return float(any(_satisfied(retrieved, evidence)))


def recall_at_k(retrieved: list[str], evidence: list[list[str]]) -> float:
    return sum(_satisfied(retrieved, evidence)) / len(evidence)


def reciprocal_rank(retrieved: list[str], evidence: list[list[str]]) -> float:
    relevant = {chunk_id for group in evidence for chunk_id in group}
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1 / rank
    return 0.0


def evaluate(retriever: Searcher, questions: list[EvalQuestion], k: int = 5) -> list[QuestionResult]:
    results = []
    for q in questions:
        hits = retriever.search(q.question, k)
        retrieved = [h.id for h in hits]
        answerable = q.answerable
        results.append(
            QuestionResult(
                **q.model_dump(),
                retrieved=retrieved,
                top_score=hits[0].score if hits else 0.0,
                # Unanswerable questions have no right chunk; they're kept only to compare
                # top scores, and excluded from the averages by summarize().
                hit=hit_at_k(retrieved, q.evidence) if answerable else 0.0,
                recall=recall_at_k(retrieved, q.evidence) if answerable else 0.0,
                reciprocal_rank=reciprocal_rank(retrieved, q.evidence) if answerable else 0.0,
            )
        )
    return results


def summarize(results: list[QuestionResult]) -> dict[str, dict[str, float]]:
    """Average metrics per category and overall, over answerable questions only."""
    answerable = [r for r in results if r.answerable]
    groups = {"overall": answerable}
    for r in answerable:
        groups.setdefault(r.category, []).append(r)
    return {
        name: {
            "n": len(rs),
            "hit": round(sum(r.hit for r in rs) / len(rs), 3),
            "recall": round(sum(r.recall for r in rs) / len(rs), 3),
            "mrr": round(sum(r.reciprocal_rank for r in rs) / len(rs), 3),
        }
        for name, rs in groups.items()
        if rs
    }
