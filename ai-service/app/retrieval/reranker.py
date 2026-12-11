"""Candidate reranking using Qdrant Cloud's hosted ColBERT inference."""

import logging
from typing import List

from app.config.settings import RERANKER_TOP_K
from app.models.document import HybridSearchResult
from app.vectordb.qdrant import QdrantVectorDB

logger = logging.getLogger(__name__)


def _rrf_fallback(results: List[HybridSearchResult], top_k: int) -> List[HybridSearchResult]:
    """Return top_k candidates ordered by RRF score when ColBERT reranking cannot run."""
    return sorted(results, key=lambda item: item.rrf_score, reverse=True)[:top_k]


class ColBERTReranker:
    """Rerank retrieved Qdrant points with hosted late-interaction vectors."""

    def __init__(self, vector_db: QdrantVectorDB | None = None) -> None:
        self.vector_db = vector_db if vector_db is not None else QdrantVectorDB()

    def rerank_results(
        self,
        query: str,
        user_id: int,
        results: List[HybridSearchResult],
        top_k: int = RERANKER_TOP_K,
        document_id: int | None = None,
    ) -> List[HybridSearchResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        if not results:
            return []

        candidates = {
            result.chunk.qdrant_id: result
            for result in results
            if result.chunk.qdrant_id is not None
        }
        if not candidates:
            logger.warning("No Qdrant IDs available for ColBERT reranking; using RRF order.")
            return _rrf_fallback(results, top_k)

        logger.info(
            "ColBERT reranking %d candidate point IDs for user_id=%s (top_k=%d).",
            len(candidates),
            user_id,
            top_k,
        )

        try:
            points = self.vector_db.rerank(
                query=query,
                user_id=user_id,
                point_ids=candidates.keys(),
                limit=top_k,
                document_id=document_id,
            )
        except Exception as exc:
            logger.warning("ColBERT reranking failed (%s); falling back to RRF ranking.", exc)
            return _rrf_fallback(results, top_k)

        reranked: List[HybridSearchResult] = []
        for point in points:
            result = candidates.get(str(point.id))
            if result is not None:
                result.rerank_score = float(point.score or 0.0)
                reranked.append(result)

        if not reranked:
            logger.warning("ColBERT reranker returned no matching points; using RRF order.")
            return _rrf_fallback(results, top_k)

        logger.debug("ColBERT reranker returned %d results.", len(reranked))
        return reranked
