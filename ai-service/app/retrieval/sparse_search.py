"""Keyword retrieval using Qdrant's scoring-enabled full-text BM25 index."""

import logging

from app.config.settings import SPARSE_TOP_K
from app.models.document import DocumentChunk, SparseSearchResult
from app.vectordb.qdrant import QdrantVectorDB

logger = logging.getLogger(__name__)


class SparseRetriever:
    """Retrieve keyword matches using Qdrant's full-text BM25 index."""

    def __init__(self, vector_db: QdrantVectorDB | None = None) -> None:
        self.vector_db = vector_db if vector_db is not None else QdrantVectorDB()

    def retrieve(
        self,
        query: str,
        user_id: int,
        top_k: int = SPARSE_TOP_K,
        document_id: int | None = None,
    ) -> list[SparseSearchResult]:
        """Return up to top_k BM25 matches for query, scoped by user_id."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        points = self.vector_db.search_bm25(
            query=query,
            user_id=user_id,
            limit=top_k,
            document_id=document_id,
        )

        results: list[SparseSearchResult] = []
        skipped_empty = 0
        missing_source = 0

        for point in points:
            payload = point.payload or {}
            text = payload.get("text") or ""
            if not text.strip():
                skipped_empty += 1
                continue

            source = payload.get("source") or ""
            if not source:
                missing_source += 1

            chunk = DocumentChunk(
                text=text,
                page_number=payload.get("page_number", 0),
                chunk_index=payload.get("chunk_index", 0),
                source=source,
                document_id=payload.get("document_id"),
                user_id=payload.get("user_id"),
                qdrant_id=str(point.id),
            )
            results.append(SparseSearchResult(chunk=chunk, score=float(point.score or 0.0)))

        if skipped_empty or missing_source:
            logger.warning(
                "BM25 retrieval for user_id=%s skipped %d empty-text points (%d missing source).",
                user_id,
                skipped_empty,
                missing_source,
            )
        logger.info("BM25 retrieval for user_id=%s returned %d results.", user_id, len(results))
        return results
