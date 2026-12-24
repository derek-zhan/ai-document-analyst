"""Search evaluation: labeled questions, and the rules that decide whether a search found the answer.

Step 1  Labeled questions   <- you are here

The questions live in data/eval/questions.json.
Run:  python -m app.evaluation   (checks every label against the real corpus)
"""

import json
import sys
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from app.ingest import Chunk, chunk_pages, load_corpus

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = ROOT / "data" / "eval" / "questions.json"
CORPUS_DIR = ROOT / "data" / "corpus"


def _normalize(text: str) -> str:
    """Join wrapped lines, so a quote still matches where the PDF broke it across two lines."""
    return " ".join(text.split())


class Evidence(BaseModel):
    """One place in the corpus that states a fact.

    We store a short quote instead of a chunk ID. Chunk IDs change whenever the chunk size
    changes; the quote stays true, so the same questions can compare different settings.
    """

    source: str
    page: int  # for CSV files this is the row number, as in Chunk.page
    quote: str

    def is_in(self, chunk: Chunk) -> bool:
        return (
            chunk.source == self.source
            and chunk.page == self.page
            and _normalize(self.quote) in _normalize(chunk.text)
        )


class Question(BaseModel):
    id: str
    category: str  # e.g. "identifier" or "multi_hop"; lets the report show WHERE a search fails
    question: str
    answer: str  # what a correct answer says (for judging generated answers later)
    # Outer list: every fact the answer needs. Inner list: places that state that fact,
    # any one of which is enough. An empty outer list means the corpus has no answer.
    facts: list[list[Evidence]]

    @property
    def answerable(self) -> bool:
        return bool(self.facts)


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    return [Question.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]


def find_broken_labels(questions: list[Question], chunks: list[Chunk]) -> list[str]:
    """Evidence no chunk contains. A wrong label would blame the search for our own mistake."""
    return [
        f"{question.id}: {evidence.source} page {evidence.page}: {evidence.quote!r}"
        for question in questions
        for fact in question.facts
        for evidence in fact
        if not any(evidence.is_in(chunk) for chunk in chunks)
    ]


if __name__ == "__main__":
    questions = load_questions()
    pages, _ = load_corpus(CORPUS_DIR)
    broken = find_broken_labels(questions, chunk_pages(pages))

    for category, count in Counter(q.category for q in questions).items():
        print(f"  {category:15} {count:3}")
    print(f"\n{len(questions)} questions, {sum(q.answerable for q in questions)} answerable, {len(broken)} broken labels")
    for label in broken:
        print(f"  BROKEN {label}")
    if broken:
        sys.exit(1)
