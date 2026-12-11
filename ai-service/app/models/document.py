from dataclasses import dataclass


@dataclass
class ParsedPage:
    """Text extracted from one document page."""

    text: str
    page_number: int
    source: str


@dataclass
class DocumentChunk:
    """A chunk with source metadata and its optional Qdrant point ID."""

    text: str
    page_number: int
    chunk_index: int
    source: str
    document_id: int | None = None
    user_id: int | None = None
    qdrant_id: str | None = None


@dataclass
class DenseSearchResult:
    chunk: DocumentChunk
    score: float


@dataclass
class SparseSearchResult:
    chunk: DocumentChunk
    score: float


@dataclass
class HybridSearchResult:
    chunk: DocumentChunk
    rrf_score: float
    rerank_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None


@dataclass
class Prompt:
    system_prompt: str
    user_prompt: str
