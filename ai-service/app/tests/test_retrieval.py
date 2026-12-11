"""Unit tests for retrieval components."""

import threading
import types
import unittest
from unittest.mock import Mock

from app.config.settings import DENSE_TOP_K, RERANKER_TOP_K, SPARSE_TOP_K
from app.models.document import (
    DenseSearchResult,
    DocumentChunk,
    HybridSearchResult,
    SparseSearchResult,
)
from app.retrieval.dense_search import DenseRetriever
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import ColBERTReranker
from app.retrieval.sparse_search import SparseRetriever


class TestSingleStageRetrievers(unittest.TestCase):
    def test_dense_retrieve_uses_settings_default_top_k_and_maps_chunks(self) -> None:
        vector_db = Mock()
        vector_db.search_dense.return_value = [
            types.SimpleNamespace(
                id="pt-1",
                score=0.91,
                payload={
                    "text": "Attention is all you need.",
                    "page_number": 1,
                    "chunk_index": 0,
                    "source": "paper.pdf",
                    "document_id": 10,
                    "user_id": 7,
                },
            )
        ]

        retriever = DenseRetriever(vector_db=vector_db)
        results = retriever.retrieve("what is attention?", user_id=7, document_id=10)

        vector_db.search_dense.assert_called_once_with(
            query="what is attention?",
            user_id=7,
            limit=DENSE_TOP_K,
            document_id=10,
        )
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], DenseSearchResult)
        self.assertEqual(results[0].score, 0.91)
        self.assertEqual(results[0].chunk.qdrant_id, "pt-1")
        self.assertEqual(results[0].chunk.source, "paper.pdf")

    def test_sparse_retrieve_uses_settings_default_top_k_and_maps_chunks(self) -> None:
        vector_db = Mock()
        vector_db.search_bm25.return_value = [
            types.SimpleNamespace(
                id="pt-2",
                score=12.4,
                payload={
                    "text": "BM25 keyword hit",
                    "page_number": 3,
                    "chunk_index": 5,
                    "source": "manual.pdf",
                    "document_id": 14,
                    "user_id": 9,
                },
            )
        ]

        retriever = SparseRetriever(vector_db=vector_db)
        results = retriever.retrieve("BM25 keyword", user_id=9, document_id=14)

        vector_db.search_bm25.assert_called_once_with(
            query="BM25 keyword",
            user_id=9,
            limit=SPARSE_TOP_K,
            document_id=14,
        )
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], SparseSearchResult)
        self.assertEqual(results[0].score, 12.4)
        self.assertEqual(results[0].chunk.qdrant_id, "pt-2")

    def test_retrievers_skip_empty_text_points_and_validate_inputs(self) -> None:
        vector_db = Mock()
        points = [
            types.SimpleNamespace(id="bad", score=0.5, payload={"text": "   ", "source": "a.pdf"}),
            types.SimpleNamespace(id="ok", score=0.8, payload={"text": "Valid chunk", "source": "a.pdf"}),
        ]
        vector_db.search_dense.return_value = points
        vector_db.search_bm25.return_value = points

        for retriever in (DenseRetriever(vector_db=vector_db), SparseRetriever(vector_db=vector_db)):
            results = retriever.retrieve("valid", user_id=1)
            self.assertEqual([item.chunk.qdrant_id for item in results], ["ok"])

            with self.assertRaises(ValueError):
                retriever.retrieve("   ", user_id=1)
            with self.assertRaises(ValueError):
                retriever.retrieve("valid", user_id=1, top_k=0)


class TestHybridRetriever(unittest.TestCase):
    def test_retrieve_runs_dense_and_sparse_in_parallel_and_fuses_with_rrf(self) -> None:
        c_only_dense = DocumentChunk(text="dense top", page_number=1, chunk_index=0, source="a.pdf", qdrant_id="id-1")
        c_both = DocumentChunk(text="shared chunk", page_number=2, chunk_index=1, source="a.pdf", qdrant_id="id-2")
        c_only_sparse = DocumentChunk(text="sparse top", page_number=3, chunk_index=2, source="a.pdf", qdrant_id="id-3")

        barrier = threading.Barrier(2, timeout=2.0)

        def fake_dense(**_kwargs):
            barrier.wait()
            return [
                DenseSearchResult(chunk=c_only_dense, score=0.95),
                DenseSearchResult(chunk=c_both, score=0.88),
            ]

        def fake_sparse(**_kwargs):
            barrier.wait()
            return [
                SparseSearchResult(chunk=c_only_sparse, score=14.0),
                SparseSearchResult(chunk=c_both, score=11.0),
            ]

        dense = Mock()
        dense.retrieve.side_effect = fake_dense
        sparse = Mock()
        sparse.retrieve.side_effect = fake_sparse

        hybrid = HybridRetriever(rrf_k=60, dense=dense, sparse=sparse)
        results = hybrid.retrieve("test query", user_id=5, final_top_k=2)

        self.assertEqual(len(results), 2)
        # c_both ranked 2nd in both lists (2 / 62) beats rank-1 in a single list (1 / 61).
        self.assertEqual(results[0].chunk.qdrant_id, "id-2")
        self.assertEqual(results[0].dense_rank, 2)
        self.assertEqual(results[0].sparse_rank, 2)
        self.assertAlmostEqual(results[0].rrf_score, 2.0 / 62.0)

    def test_hybrid_validates_rrf_and_top_k_arguments(self) -> None:
        with self.assertRaises(ValueError):
            HybridRetriever(rrf_k=0, dense=Mock(), sparse=Mock())

        hybrid = HybridRetriever(dense=Mock(), sparse=Mock())
        with self.assertRaises(ValueError):
            hybrid.retrieve("   ", user_id=1)
        with self.assertRaises(ValueError):
            hybrid.retrieve("hello", user_id=1, final_top_k=0)


class TestColBERTReranker(unittest.TestCase):
    def test_rerank_uses_settings_default_top_k_and_preserves_rerank_order(self) -> None:
        c1 = DocumentChunk(text="first", page_number=1, chunk_index=0, source="a.pdf", qdrant_id="id-1")
        c2 = DocumentChunk(text="second", page_number=2, chunk_index=1, source="a.pdf", qdrant_id="id-2")
        candidates = [
            HybridSearchResult(chunk=c1, rrf_score=0.03),
            HybridSearchResult(chunk=c2, rrf_score=0.02),
        ]

        vector_db = Mock()
        vector_db.rerank.return_value = [
            types.SimpleNamespace(id="id-2", score=18.5),
            types.SimpleNamespace(id="id-1", score=12.0),
        ]

        reranker = ColBERTReranker(vector_db=vector_db)
        reranked = reranker.rerank_results("test query", user_id=5, results=candidates, document_id=9)

        self.assertEqual(vector_db.rerank.call_args.kwargs["limit"], RERANKER_TOP_K)
        self.assertEqual([item.chunk.qdrant_id for item in reranked], ["id-2", "id-1"])
        self.assertEqual(reranked[0].rerank_score, 18.5)

    def test_rerank_falls_back_to_rrf_on_error_and_validates_inputs(self) -> None:
        c1 = DocumentChunk(text="low rrf", page_number=1, chunk_index=0, source="a.pdf", qdrant_id="id-1")
        c2 = DocumentChunk(text="high rrf", page_number=2, chunk_index=1, source="a.pdf", qdrant_id="id-2")
        candidates = [
            HybridSearchResult(chunk=c1, rrf_score=0.01),
            HybridSearchResult(chunk=c2, rrf_score=0.04),
        ]

        vector_db = Mock()
        vector_db.rerank.side_effect = RuntimeError("colbert timeout")

        reranker = ColBERTReranker(vector_db=vector_db)
        fallback = reranker.rerank_results("test query", user_id=5, results=candidates, top_k=1)

        self.assertEqual([item.chunk.qdrant_id for item in fallback], ["id-2"])

        with self.assertRaises(ValueError):
            reranker.rerank_results("  ", user_id=5, results=candidates)
        with self.assertRaises(ValueError):
            reranker.rerank_results("test", user_id=5, results=candidates, top_k=0)


if __name__ == "__main__":
    unittest.main()
