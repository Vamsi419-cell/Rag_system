"""Dense and BM25 retrieval combined with Reciprocal Rank Fusion."""

import atexit
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import logging
from typing import Dict, Hashable, List

from app.config.settings import DENSE_TOP_K, HYBRID_TOP_K, RRF_K, SPARSE_TOP_K
from app.models.document import HybridSearchResult
from app.observability.langfuse import observe
from app.retrieval.dense_search import DenseRetriever
from app.retrieval.sparse_search import SparseRetriever

logger = logging.getLogger(__name__)

# Reuse a bounded worker pool across requests to avoid per-query thread creation overhead.
_RETRIEVAL_EXECUTOR = ThreadPoolExecutor(
    max_workers=16,
    thread_name_prefix="hybrid-retrieval",
)
atexit.register(_RETRIEVAL_EXECUTOR.shutdown, wait=False)


def _result_key(chunk) -> Hashable:
    if chunk.qdrant_id is not None:
        return chunk.qdrant_id
    return (chunk.document_id, chunk.source, chunk.chunk_index)


class HybridRetriever:
    """Fuse dense and keyword rankings with reciprocal rank fusion."""

    def __init__(
        self,
        rrf_k: int = RRF_K,
        dense: DenseRetriever | None = None,
        sparse: SparseRetriever | None = None,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than 0.")
        self.dense = dense if dense is not None else DenseRetriever()
        self.sparse = sparse if sparse is not None else SparseRetriever()
        self.rrf_k = rrf_k

    def _run_dense(
        self,
        query: str,
        user_id: int,
        top_k: int,
        document_id: int | None,
    ):
        with observe("rag.retrieval.dense", metadata={"top_k": top_k}) as dense_span:
            results = self.dense.retrieve(
                query=query,
                user_id=user_id,
                top_k=top_k,
                document_id=document_id,
            )
            dense_span.metadata["result_count"] = len(results)
            return results

    def _run_sparse(
        self,
        query: str,
        user_id: int,
        top_k: int,
        document_id: int | None,
    ):
        with observe("rag.retrieval.bm25", metadata={"top_k": top_k}) as sparse_span:
            results = self.sparse.retrieve(
                query=query,
                user_id=user_id,
                top_k=top_k,
                document_id=document_id,
            )
            sparse_span.metadata["result_count"] = len(results)
            return results

    def retrieve(
        self,
        query: str,
        user_id: int,
        dense_top_k: int = DENSE_TOP_K,
        sparse_top_k: int = SPARSE_TOP_K,
        final_top_k: int = HYBRID_TOP_K,
        document_id: int | None = None,
    ) -> List[HybridSearchResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if dense_top_k <= 0 or sparse_top_k <= 0 or final_top_k <= 0:
            raise ValueError("top_k parameters must be greater than 0.")

        # Copy the current context into each thread so Langfuse and stage timings stay attached.
        dense_ctx = copy_context()
        sparse_ctx = copy_context()
        dense_future = _RETRIEVAL_EXECUTOR.submit(
            dense_ctx.run,
            self._run_dense,
            query,
            user_id,
            dense_top_k,
            document_id,
        )
        sparse_future = _RETRIEVAL_EXECUTOR.submit(
            sparse_ctx.run,
            self._run_sparse,
            query,
            user_id,
            sparse_top_k,
            document_id,
        )
        dense_results = dense_future.result()
        sparse_results = sparse_future.result()

        logger.info(
            "Hybrid candidates for user_id=%s: dense=%d, bm25=%d.",
            user_id,
            len(dense_results),
            len(sparse_results),
        )
        fused: Dict[Hashable, HybridSearchResult] = {}

        with observe(
            "rag.retrieval.rrf_fusion",
            metadata={"dense_count": len(dense_results), "bm25_count": len(sparse_results)},
        ) as fusion_span:
            for rank, result in enumerate(dense_results, start=1):
                key = _result_key(result.chunk)
                fused[key] = HybridSearchResult(
                    chunk=result.chunk,
                    rrf_score=1 / (self.rrf_k + rank),
                    dense_rank=rank,
                )

            for rank, result in enumerate(sparse_results, start=1):
                key = _result_key(result.chunk)
                score = 1 / (self.rrf_k + rank)
                if key in fused:
                    fused[key].rrf_score += score
                    fused[key].sparse_rank = rank
                else:
                    fused[key] = HybridSearchResult(
                        chunk=result.chunk,
                        rrf_score=score,
                        sparse_rank=rank,
                    )

            ranked = sorted(fused.values(), key=lambda result: result.rrf_score, reverse=True)
            fusion_span.metadata["unique_candidate_count"] = len(fused)

        logger.info(
            "Hybrid RRF fusion for user_id=%s: fused=%d, returned=%d (limit=%d).",
            user_id,
            len(fused),
            min(len(ranked), final_top_k),
            final_top_k,
        )
        return ranked[:final_top_k]
