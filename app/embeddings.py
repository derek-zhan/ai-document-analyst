"""Text embedders: turn text into unit-length vectors for semantic search.

Same pattern as analyzers.py: one small interface, swappable implementations,
and a fake one in tests so they never download a model.
"""

from typing import Protocol

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"  # 384 dimensions, ~70 MB, runs on CPU


class Embedder(Protocol):
    """Documents and queries use separate methods: BGE embeds them asymmetrically
    (queries get an instruction prefix), and mixing them up silently hurts retrieval."""

    model_name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...  # shape (n, dim)
    def embed_query(self, text: str) -> np.ndarray: ...  # shape (dim,)


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to length 1 so that cosine similarity == dot product.
    All-zero rows stay zero instead of becoming NaN."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)


class FastEmbedEmbedder:
    """Local ONNX embedding model: free, no API key, no PyTorch."""

    dim = 384

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None  # loaded on first use

    def _get_model(self):
        # Imported and loaded lazily: importing this module (API startup, tests) never
        # downloads or loads the model, and works even where fastembed isn't installed.
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # fastembed returns a generator; materialize it exactly once.
        return normalize(np.array(list(self._get_model().passage_embed(texts))))

    def embed_query(self, text: str) -> np.ndarray:
        vector = next(iter(self._get_model().query_embed(text)))
        return normalize(vector.reshape(1, -1))[0]
