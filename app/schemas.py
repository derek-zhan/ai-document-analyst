"""Request/response models. Pydantic validates every request before our code runs."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints


class AnalyzeRequest(BaseModel):
    text: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=10,
            max_length=20_000,
        ),
    ]


class StatsRequest(BaseModel):
    text: str = Field(min_length=10)


class Analysis(BaseModel):
    """What the model must return. Also used as the structured-output schema sent to the LLM."""

    document_type: Literal["calibration_report", "technical_manual", "other"]
    summary: str
    keywords: list[str]
    action_items: list[str]


class Usage(BaseModel):
    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float | None
    latency_ms: int = 0


class AnalyzeResponse(Analysis):
    usage: Usage


class Stats(BaseModel):
    word_count: int
    character_count: int


class Citation(BaseModel):
    source: str  # file name
    page: int  # page number (row number for CSV files)
    quote: str  # exact words from that page


class GroundedAnswer(BaseModel):
    answer: str
    abstained: bool  # True = the documents did not contain (verifiable) evidence
    citations: list[Citation]


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]


class AskResponse(GroundedAnswer):
    usage: Usage


class SearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)]
    k: int = Field(default=5, ge=1, le=20)
    mode: Literal["semantic", "keyword", "hybrid"] = "hybrid"


class SearchHit(BaseModel):
    """One retrieved chunk. id/source/page are what a RAG answer will cite (Day 9)."""

    id: str
    source: str
    page: int
    title: str
    text: str
    # Higher = better, but the scale depends on the mode: cosine similarity (semantic),
    # BM25 score (keyword) or RRF score (hybrid). Compare scores within one mode only.
    score: float


class SearchResponse(BaseModel):
    query: str
    mode: str
    hits: list[SearchHit]
