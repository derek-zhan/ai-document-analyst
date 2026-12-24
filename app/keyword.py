"""Keyword search with BM25: the classic search-engine ranking function.

Semantic search matches meaning; BM25 matches exact words. That makes BM25 strong
exactly where embeddings are weak: identifiers like E-106, AD-250-NPT or PRS310-31077,
which carry little "meaning" but must match character for character.

BM25 scores a chunk higher when:
- it contains the query's words (term frequency), with diminishing returns (k1),
- those words are rare across the corpus (inverse document frequency, IDF),
- the chunk is short, so the match isn't diluted (length normalization, b).
"""

import math
import re
from collections import Counter

from app.ingest import Chunk

# Keeps identifiers whole: "E-106", "AD-250-NPT", "3.2.1", "CAL200-20418" are one token each.
TOKEN = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")

# Words so common they carry no signal. BM25's IDF already down-weights them; removing
# them also keeps question phrasing ("what is the ...") from matching everything a little.
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its must of on or "
    "our should that the their this to was what when where which who why will with".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase tokens. Compound identifiers are kept whole AND split into parts, so
    "CAL-200" matches the exact ID strongly, and "CAL 200" or "200 bar" still match partly."""
    tokens = []
    for token in TOKEN.findall(text.lower()):
        if token in STOPWORDS:
            continue
        tokens.append(token)
        parts = re.split(r"[-./]", token)
        if len(parts) > 1:
            tokens.extend(p for p in parts if p not in STOPWORDS)
    return tokens


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1  # how fast repeated words stop adding score (1.2 to 2.0 is typical)
        self.b = b  # how much long chunks are penalized (0 = not at all, 1 = fully)
        # Same text the embedder sees: the contextual header supplies the device name.
        self.doc_terms = [Counter(tokenize(c.embedding_text)) for c in chunks]
        self.doc_lengths = [sum(t.values()) for t in self.doc_terms]
        self.avg_length = sum(self.doc_lengths) / len(chunks) if chunks else 0.0
        doc_freq = Counter(term for terms in self.doc_terms for term in terms)
        n = len(chunks)
        # Rare terms get high IDF; a term in every chunk gets close to 0.
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()}

    def scores(self, query: str) -> list[float]:
        query_terms = set(tokenize(query))
        result = []
        for terms, length in zip(self.doc_terms, self.doc_lengths):
            score = 0.0
            for term in query_terms:
                tf = terms.get(term, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            result.append(score)
        return result
