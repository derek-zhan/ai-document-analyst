"""Retrieval tests with a fake embedder: no model download, deterministic, instant."""

import re
import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.embeddings import normalize
from app.ingest import Chunk
from app.main import app
from app.retrieval import IndexMismatch, Retriever, VectorIndex, get_retriever
from app.retrieval_eval import EvalQuestion, evaluate, hit_at_k, recall_at_k, reciprocal_rank, summarize


class FakeEmbedder:
    """Bag-of-words hashing: texts sharing words get similar vectors. Crude, but it
    behaves like a real embedder for testing (shapes, normalization, ranking)."""

    model_name = "fake-bow"
    dim = 64

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"[a-z0-9-]+", text.lower()):
            v[zlib.crc32(word.encode()) % self.dim] += 1
        return v

    def embed_documents(self, texts):
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize(np.array([self._vector(t) for t in texts]))

    def embed_query(self, text):
        return normalize(self._vector(text).reshape(1, -1))[0]


CHUNKS = [
    Chunk(source="manual.pdf", page=1, index=0, title="Manual", text="warm-up time is 30 minutes"),
    Chunk(source="manual.pdf", page=2, index=0, title="Manual", text="error E-106 means temperature fault"),
    Chunk(source="register.csv", page=1, index=0, title="Register", text="asset A-1002 overdue"),
]


@pytest.fixture
def retriever():
    embedder = FakeEmbedder()
    return Retriever(VectorIndex.build(CHUNKS, embedder), embedder)


# --- normalize -------------------------------------------------------------------

def test_normalize_gives_unit_rows_and_keeps_zero_rows_finite():
    out = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert out.dtype == np.float32
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.all(out[1] == 0) and np.all(np.isfinite(out))


# --- index and search --------------------------------------------------------------

def test_search_ranks_best_match_first(retriever):
    hits = retriever.search("what is the warm-up time", k=2)
    assert hits[0].id == "manual.pdf#p1#c0"
    assert hits[0].score >= hits[1].score
    assert len(hits) == 2


def test_k_larger_than_index_returns_all_chunks(retriever):
    assert len(retriever.search("anything", k=10)) == len(CHUNKS)


def test_save_and_load_round_trip(tmp_path, retriever):
    retriever.index.save(tmp_path)
    loaded = VectorIndex.load(tmp_path, expected_model="fake-bow")
    assert [c.id for c in loaded.chunks] == [c.id for c in CHUNKS]
    assert np.allclose(loaded.vectors, retriever.index.vectors)


def test_load_refuses_index_from_another_model(tmp_path, retriever):
    retriever.index.save(tmp_path)
    with pytest.raises(IndexMismatch):
        VectorIndex.load(tmp_path, expected_model="some-other-model")


def test_retriever_refuses_mismatched_embedder(retriever):
    class Other(FakeEmbedder):
        model_name = "other"

    with pytest.raises(IndexMismatch):
        Retriever(retriever.index, Other())


def test_index_rejects_chunk_vector_count_mismatch():
    with pytest.raises(ValueError):
        VectorIndex(CHUNKS, np.zeros((2, 4), dtype=np.float32), "fake-bow")


# --- metrics ---------------------------------------------------------------------

def test_metrics():
    retrieved = ["a", "b", "c"]
    assert hit_at_k(retrieved, ["c", "z"]) == 1.0
    assert hit_at_k(retrieved, ["z"]) == 0.0
    assert recall_at_k(retrieved, ["a", "c", "z", "y"]) == 0.5
    assert reciprocal_rank(retrieved, ["b"]) == 0.5
    assert reciprocal_rank(retrieved, ["z"]) == 0.0


def test_summarize_excludes_unanswerable_questions(retriever):
    questions = [
        EvalQuestion(id="1", category="fact", question="warm-up time", relevant=["manual.pdf#p1#c0"]),
        EvalQuestion(id="2", category="none", question="price", relevant=[]),
    ]
    summary = summarize(evaluate(retriever, questions, k=1))
    assert summary["overall"] == {"n": 1, "hit": 1.0, "recall": 1.0, "mrr": 1.0}
    assert "none" not in summary


# --- API -------------------------------------------------------------------------

@pytest.fixture
def client(retriever):
    app.dependency_overrides[get_retriever] = lambda: retriever
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_search_endpoint(client):
    response = client.post("/search", json={"query": "error E-106", "k": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["hits"][0]["id"] == "manual.pdf#p2#c0"
    assert set(body["hits"][0]) == {"id", "source", "page", "title", "text", "score"}


@pytest.mark.parametrize("payload", [{"query": ""}, {"query": "ok", "k": 0}, {"query": "ok", "k": 21}])
def test_search_endpoint_validates_input(client, payload):
    assert client.post("/search", json=payload).status_code == 422
