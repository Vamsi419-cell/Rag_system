"""
Retrieval Evaluator

Evaluates the retrieval pipeline (dense + sparse + hybrid + reranker)
using ground-truth relevant chunks.

Metrics computed:
    - Hit Rate (Hit@k): Did at least one relevant chunk appear in top-k?
    - MRR (Mean Reciprocal Rank): Where is the first relevant chunk ranked?
    - Precision@k: What fraction of top-k chunks are relevant?
    - Recall@k: What fraction of relevant chunks were retrieved in top-k?

Ground-truth semantics:
    - None: annotation is missing/invalid.
    - []: query is unanswerable; retrieval relevance metrics are undefined.
"""

import logging
from typing import Dict, List, Optional

from app.models.document import HybridSearchResult


logger = logging.getLogger(__name__)


class RetrievalEvaluator:
    """
    Computes retrieval quality metrics using chunk-level
    ground-truth relevance.
    """

    @staticmethod
    def hit_at_k(
        results: List[HybridSearchResult],
        relevant_chunk_ids: Optional[List[int]],
        k: int = 5,
    ) -> Optional[float]:
        """
        Hit@k: 1 if at least one relevant chunk is
        present in the top-k results, otherwise 0.

        None or [] -> no valid relevance score -> None
        """
        if not relevant_chunk_ids:
            return None

        top_k_chunks = {
            result.chunk.chunk_index
            for result in results[:k]
        }

        return (
            1.0
            if top_k_chunks & set(relevant_chunk_ids)
            else 0.0
        )

    @staticmethod
    def reciprocal_rank(
        results: List[HybridSearchResult],
        relevant_chunk_ids: Optional[List[int]],
        k: int = 5,
    ) -> Optional[float]:
        """
        MRR contribution: reciprocal rank of the first
        relevant chunk.

        None or [] -> no valid relevance score -> None
        """
        if not relevant_chunk_ids:
            return None

        relevant_set = set(relevant_chunk_ids)

        for rank, result in enumerate(results[:k], start=1):
            if result.chunk.chunk_index in relevant_set:
                return 1.0 / rank

        return 0.0

    @staticmethod
    def precision_at_k(
        results: List[HybridSearchResult],
        relevant_chunk_ids: Optional[List[int]],
        k: int = 5,
    ) -> Optional[float]:
        """
        Precision@k: fraction of the top-k retrieved chunks
        that are relevant.

        None or [] -> no valid relevance score -> None
        """
        if not relevant_chunk_ids:
            return None

        relevant_set = set(relevant_chunk_ids)
        top_k = results[:k]

        if not top_k:
            return 0.0

        relevant_count = sum(
            1
            for result in top_k
            if result.chunk.chunk_index in relevant_set
        )

        return relevant_count / k

    @staticmethod
    def recall_at_k(
        results: List[HybridSearchResult],
        relevant_chunk_ids: Optional[List[int]],
        k: int = 5,
    ) -> Optional[float]:
        """
        Recall@k: fraction of ground-truth relevant chunks
        that appear in the top-k results.

        Recall@k =
            |relevant ∩ retrieved_top_k| / |relevant|

        None or [] -> no valid relevance score -> None
        """
        if not relevant_chunk_ids:
            return None

        relevant_set = set(relevant_chunk_ids)

        top_k_chunks = {
            result.chunk.chunk_index
            for result in results[:k]
        }

        return (
            len(relevant_set & top_k_chunks)
            / len(relevant_set)
        )

    @staticmethod
    def compute_all(
        results: List[HybridSearchResult],
        relevant_chunk_ids: Optional[List[int]],
        k: int = 5,
    ) -> Dict[str, Optional[float]]:
        """
        Compute all retrieval metrics for a single query.
        """
        return {
            "hit_at_k": RetrievalEvaluator.hit_at_k(
                results,
                relevant_chunk_ids,
                k,
            ),
            "mrr": RetrievalEvaluator.reciprocal_rank(
                results,
                relevant_chunk_ids,
                k,
            ),
            "precision_at_k": RetrievalEvaluator.precision_at_k(
                results,
                relevant_chunk_ids,
                k,
            ),
            "recall_at_k": RetrievalEvaluator.recall_at_k(
                results,
                relevant_chunk_ids,
                k,
            ),
        }