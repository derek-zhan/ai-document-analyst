"""Semantic retrieval: embed every chunk once (offline), then answer queries by
comparing the query vector against all chunk vectors.

This is what a vector database does, minus the approximate-nearest-neighbour index
it adds for millions of vectors. For ~100 chunks, exact brute-force search takes
well under a millisecond, so plain numpy is the right tool.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.embeddings import Embedder
from app.ingest import Chunk
from app.schemas import SearchHit

INDEX_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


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
        top = np.argsort(-scores)[:k]  # highest scores first
        return [
            SearchHit(
                id=self.chunks[i].id,
                source=self.chunks[i].source,
                page=self.chunks[i].page,
                title=self.chunks[i].title,
                text=self.chunks[i].text,
                score=round(float(scores[i]), 4),
            )
            for i in top
        ]


class Retriever:
    """Index + the embedder that matches it: the one object the API and evals need."""

    def __init__(self, index: VectorIndex, embedder: Embedder):
        if index.model_name != embedder.model_name:
            raise IndexMismatch(f"index model {index.model_name} != embedder model {embedder.model_name}")
        self.index = index
        self.embedder = embedder

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        return self.index.search(self.embedder.embed_query(query), k)


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """FastAPI dependency. Loaded once on the first /search call, then reused, so the
    model and index are read from disk once per process, not once per request."""
    from fastapi import HTTPException

    from app.embeddings import FastEmbedEmbedder

    embedder = FastEmbedEmbedder()
    try:
        index = VectorIndex.load(INDEX_DIR, expected_model=embedder.model_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Search index not built. Run: python -m app.retrieval") from exc
    return Retriever(index, embedder)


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
