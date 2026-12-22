"""Retrieval tests with a fake embedder: no model download, deterministic, instant."""

import re
import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.embeddings import normalize
from app.ingest import Chunk
from app.main import app
from app.keyword import BM25Index, tokenize
from app.retrieval import (
    HybridRetriever,
    IndexMismatch,
    KeywordRetriever,
    SemanticRetriever,
    VectorIndex,
    build_retrievers,
    get_retrievers,
    reciprocal_rank_fusion,
)
from app.schemas import SearchHit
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
    return SemanticRetriever(VectorIndex.build(CHUNKS, embedder), embedder)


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
        SemanticRetriever(retriever.index, Other())


def test_index_rejects_chunk_vector_count_mismatch():
    with pytest.raises(ValueError):
        VectorIndex(CHUNKS, np.zeros((2, 4), dtype=np.float32), "fake-bow")


# --- metrics ---------------------------------------------------------------------

def test_metrics_with_evidence_groups():
    retrieved = ["a", "b", "c"]
    # Any chunk in a group satisfies it.
    assert hit_at_k(retrieved, [["z", "c"]]) == 1.0
    assert hit_at_k(retrieved, [["z"]]) == 0.0
    # Two of four groups satisfied (alternatives in one group don't count twice).
    assert recall_at_k(retrieved, [["a", "b"], ["c"], ["z"], ["y"]]) == 0.5
    assert reciprocal_rank(retrieved, [["z"], ["b"]]) == 0.5
    assert reciprocal_rank(retrieved, [["z"]]) == 0.0


def test_summarize_excludes_unanswerable_questions(retriever):
    questions = [
        EvalQuestion(id="1", category="fact", question="warm-up time", evidence=[["manual.pdf#p1#c0"]]),
        EvalQuestion(id="2", category="none", question="price", evidence=[]),
    ]
    summary = summarize(evaluate(retriever, questions, k=1))
    assert summary["overall"] == {"n": 1, "hit": 1.0, "recall": 1.0, "mrr": 1.0}
    assert "none" not in summary


# --- keyword search (BM25) -------------------------------------------------------

def test_tokenize_keeps_identifiers_whole_and_split():
    tokens = tokenize("What does error E-106 mean on the CAL-200?")
    assert "e-106" in tokens and "cal-200" in tokens  # exact identifier
    assert "106" in tokens and "cal" in tokens  # parts, for partial matches
    assert "what" not in tokens and "the" not in tokens  # stopwords dropped


def test_bm25_rare_terms_outweigh_common_ones():
    chunks = [
        Chunk(source="a", page=1, index=0, text="pressure pressure pressure sensor"),
        Chunk(source="b", page=1, index=0, text="pressure snubber"),
        Chunk(source="c", page=1, index=0, text="pressure gauge"),
    ]
    scores = BM25Index(chunks).scores("pressure snubber")
    assert scores[1] == max(scores)  # "snubber" is rare, so it decides the ranking


def test_keyword_search_finds_exact_id_and_skips_non_matches():
    hits = KeywordRetriever(CHUNKS).search("E-106", k=5)
    assert [h.id for h in hits] == ["manual.pdf#p2#c0"]  # chunks with no shared word aren't returned


# --- fusion ----------------------------------------------------------------------

def _hits(*ids):
    return [SearchHit(id=i, source="s", page=1, title="", text="", score=0.0) for i in ids]


def test_rrf_rewards_agreement_between_rankings():
    fused = reciprocal_rank_fusion([_hits("a", "b", "c"), _hits("c", "b", "d")], rrf_k=60)
    ids = [h.id for h in fused]
    # b is 2nd in both lists; it beats a and d, which are 1st or 3rd in only one list.
    assert ids.index("b") < ids.index("a") and ids.index("b") < ids.index("d")
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 63, abs=1e-4)  # c: 3rd + 1st
    assert set(ids) == {"a", "b", "c", "d"}


def test_hybrid_returns_k_fused_hits(retriever):
    hybrid = HybridRetriever(retriever, KeywordRetriever(CHUNKS))
    hits = hybrid.search("error E-106 temperature", k=2)
    assert len(hits) == 2
    assert hits[0].id == "manual.pdf#p2#c0"


# --- API -------------------------------------------------------------------------

@pytest.fixture
def client(retriever):
    retrievers = build_retrievers(retriever.index, retriever.embedder)
    app.dependency_overrides[get_retrievers] = lambda: retrievers
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.mark.parametrize("mode", ["semantic", "keyword", "hybrid"])
def test_search_endpoint_modes(client, mode):
    response = client.post("/search", json={"query": "error E-106", "k": 1, "mode": mode})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == mode
    assert body["hits"][0]["id"] == "manual.pdf#p2#c0"
    assert set(body["hits"][0]) == {"id", "source", "page", "title", "text", "score"}


def test_search_defaults_to_hybrid(client):
    assert client.post("/search", json={"query": "error E-106"}).json()["mode"] == "hybrid"


@pytest.mark.parametrize(
    "payload", [{"query": ""}, {"query": "ok", "k": 0}, {"query": "ok", "k": 21}, {"query": "ok", "mode": "fuzzy"}]
)
def test_search_endpoint_validates_input(client, payload):
    assert client.post("/search", json=payload).status_code == 422
