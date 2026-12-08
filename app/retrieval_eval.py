"""Retrieval evaluation: does the right chunk show up in the top k results?

We grade retrieval on its own, before any LLM writes an answer. If the right chunk
never reaches the model, no prompt can fix the answer, so this is the first thing to measure.

Metrics (per question, then averaged):
- hit@k:    1 if ANY relevant chunk is in the top k, else 0
- recall@k: fraction of the relevant chunks found in the top k (matters for multi-hop)
- MRR:      1 / rank of the first relevant chunk (1.0 = ranked first, 0.5 = second, 0 = missing)
"""

import json
from pathlib import Path

from pydantic import BaseModel

from app.retrieval import Retriever


class EvalQuestion(BaseModel):
    id: str
    category: str
    question: str
    relevant: list[str]  # chunk IDs; empty = the corpus can't answer it


class QuestionResult(BaseModel):
    id: str
    category: str
    question: str
    relevant: list[str]
    retrieved: list[str]
    top_score: float
    hit: float
    recall: float
    reciprocal_rank: float


def load_questions(path: Path) -> list[EvalQuestion]:
    with path.open(encoding="utf-8") as f:
        return [EvalQuestion(**json.loads(line)) for line in f if line.strip()]


def hit_at_k(retrieved: list[str], relevant: list[str]) -> float:
    return float(any(r in relevant for r in retrieved))


def recall_at_k(retrieved: list[str], relevant: list[str]) -> float:
    return len(set(retrieved) & set(relevant)) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1 / rank
    return 0.0


def evaluate(retriever: Retriever, questions: list[EvalQuestion], k: int = 5) -> list[QuestionResult]:
    results = []
    for q in questions:
        hits = retriever.search(q.question, k)
        retrieved = [h.id for h in hits]
        answerable = bool(q.relevant)
        results.append(
            QuestionResult(
                **q.model_dump(),
                retrieved=retrieved,
                top_score=hits[0].score if hits else 0.0,
                # Unanswerable questions have no right chunk; they're kept only to compare
                # top scores, and excluded from the averages by summarize().
                hit=hit_at_k(retrieved, q.relevant) if answerable else 0.0,
                recall=recall_at_k(retrieved, q.relevant) if answerable else 0.0,
                reciprocal_rank=reciprocal_rank(retrieved, q.relevant) if answerable else 0.0,
            )
        )
    return results


def summarize(results: list[QuestionResult]) -> dict[str, dict[str, float]]:
    """Average metrics per category and overall, over answerable questions only."""
    answerable = [r for r in results if r.relevant]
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
