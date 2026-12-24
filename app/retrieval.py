"""Retrieval: semantic (Day 7), keyword/BM25 and hybrid (Day 8).

Semantic: embed every chunk once (offline), then compare the query vector against all
chunk vectors. This is what a vector database does, minus the approximate-nearest-
neighbour index it adds for millions of vectors. For ~100 chunks, exact brute-force
search takes well under a millisecond, so plain numpy is the right tool.

Hybrid: run semantic and BM25 search, then merge the two rankings with Reciprocal
Rank Fusion. All retrievers share one method: search(query, k) -> list[SearchHit].
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

from app.embeddings import Embedder
from app.ingest import Chunk
from app.keyword import BM25Index
from app.schemas import SearchHit

INDEX_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODES = ("semantic", "keyword", "hybrid")


def _hit(chunk: Chunk, score: float) -> SearchHit:
    return SearchHit(
        id=chunk.id, source=chunk.source, page=chunk.page, title=chunk.title, text=chunk.text,
        score=round(float(score), 4),
    )


def _top_k(chunks: list[Chunk], scores, k: int) -> list[SearchHit]:
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])  # stable: ties keep corpus order
    return [_hit(chunks[i], scores[i]) for i in order[:k]]


class Searcher(Protocol):
    def search(self, query: str, k: int = 5) -> list[SearchHit]: ...


class IndexMismatch(Exception):
    """The saved index was built with a different embedding model than the one in use."""


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, model_name: str):
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.chunks = chunks
        self.vectors = vectors  # shape (n_chunks, dim), each row unit length
        self.model_name = model_name

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorIndex":
        # Embed the contextual header + text (Day 6), not the bare chunk text.
        vectors = embedder.embed_documents([c.embedding_text for c in chunks])
        return cls(chunks, vectors, embedder.model_name)

    def save(self, directory: Path) -> None:
        """Two files: vectors (binary, compact) and metadata (JSON, readable).
        Rows in the vectors file line up with the chunk list in the metadata."""
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "index_vectors.npy", self.vectors)
        meta = {
            "model": self.model_name,
            "dim": int(self.vectors.shape[1]),
            "chunks": [c.model_dump() for c in self.chunks],
        }
        (directory / "index_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, expected_model: str | None = None) -> "VectorIndex":
        meta = json.loads((directory / "index_meta.json").read_text(encoding="utf-8"))
        # Vectors from two different models live in unrelated spaces: comparing them
        # gives meaningless scores with no error. Refuse instead.
        if expected_model and meta["model"] != expected_model:
            raise IndexMismatch(f"index built with {meta['model']}, but querying with {expected_model}; rebuild it")
        vectors = np.load(directory / "index_vectors.npy")
        return cls([Chunk(**c) for c in meta["chunks"]], vectors, meta["model"])

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[SearchHit]:
        scores = self.vectors @ query_vector  # cosine similarity, since all vectors are unit length
        return _top_k(self.chunks, scores, k)


class SemanticRetriever:
    """Vector index + the embedder that matches it."""

    def __init__(self, index: VectorIndex, embedder: Embedder):
        if index.model_name != embedder.model_name:
            raise IndexMismatch(f"index model {index.model_name} != embedder model {embedder.model_name}")
        self.index = index
        self.embedder = embedder

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        return self.index.search(self.embedder.embed_query(query), k)


class KeywordRetriever:
    """BM25 over the same chunks. Built in memory at startup: for ~100 chunks that takes
    milliseconds, so there's nothing worth saving to disk."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Index(chunks)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        scores = self.bm25.scores(query)
        # Chunks sharing no query word score 0: they aren't matches, so don't return them.
        return [h for h in _top_k(self.chunks, scores, k) if h.score > 0]


def reciprocal_rank_fusion(rankings: list[list[SearchHit]], rrf_k: int = 60) -> list[SearchHit]:
    """Merge rankings by POSITION, not score: each list adds 1 / (rrf_k + rank) to a chunk.

    Cosine similarities (0 to 1) and BM25 scores (0 to ~30) are on unrelated scales, so
    adding them would let BM25 dominate. Ranks are always comparable. rrf_k = 60 (the value
    from the original paper) flattens the curve, so being 1st vs 3rd matters less than
    appearing in both lists. The returned score is the fused RRF score."""
    fused: dict[str, float] = {}
    hits: dict[str, SearchHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            fused[hit.id] = fused.get(hit.id, 0.0) + 1 / (rrf_k + rank)
            hits.setdefault(hit.id, hit)
    order = sorted(fused, key=lambda chunk_id: -fused[chunk_id])
    return [hits[i].model_copy(update={"score": round(fused[i], 4)}) for i in order]


class HybridRetriever:
    def __init__(self, semantic: SemanticRetriever, keyword: KeywordRetriever, candidates: int = 20):
        self.semantic = semantic
        self.keyword = keyword
        self.candidates = candidates  # how deep to look in each list before fusing

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        depth = max(k, self.candidates)
        return reciprocal_rank_fusion(
            [self.semantic.search(query, depth), self.keyword.search(query, depth)]
        )[:k]


def build_retrievers(index: VectorIndex, embedder: Embedder) -> dict[str, Searcher]:
    semantic = SemanticRetriever(index, embedder)
    keyword = KeywordRetriever(index.chunks)
    return {"semantic": semantic, "keyword": keyword, "hybrid": HybridRetriever(semantic, keyword)}


@lru_cache(maxsize=1)
def get_retrievers() -> dict[str, Searcher]:
    """FastAPI dependency. Loaded once on the first /search call, then reused, so the
    model and index are read from disk once per process, not once per request."""
    from fastapi import HTTPException

    from app.embeddings import FastEmbedEmbedder

    embedder = FastEmbedEmbedder()
    try:
        index = VectorIndex.load(INDEX_DIR, expected_model=embedder.model_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Search index not built. Run: python -m app.retrieval") from exc
    return build_retrievers(index, embedder)


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


if __name__ == "__main__":
    # Build the index: python -m app.retrieval
    import time

    from app.embeddings import FastEmbedEmbedder

    chunks = load_chunks(INDEX_DIR / "chunks.jsonl")
    started = time.perf_counter()
    index = VectorIndex.build(chunks, FastEmbedEmbedder())
    index.save(INDEX_DIR)
    print(f"Embedded {len(chunks)} chunks with {index.model_name} in {time.perf_counter() - started:.1f}s "
          f"-> data/processed/index_vectors.npy {index.vectors.shape}")
