"""Unit tests for QdrantVectorDB initialization, retries, rollback, and tenant guards."""

import types
import unittest
from unittest.mock import Mock, patch

from app.config.settings import (
    COLBERT_VECTOR_SIZE,
    DENSE_TOP_K,
    DENSE_VECTOR_SIZE,
    RERANKER_TOP_K,
    SPARSE_TOP_K,
)
from app.models.document import DocumentChunk
from app.vectordb.qdrant import QdrantVectorDB


def _make_fake_qdrant_client(
    dense_size: int = DENSE_VECTOR_SIZE,
    colbert_size: int = COLBERT_VECTOR_SIZE,
) -> Mock:
    client = Mock()
    client.collection_exists.return_value = True
    client.get_collection.return_value = types.SimpleNamespace(
        config=types.SimpleNamespace(
            params=types.SimpleNamespace(
                vectors={
                    "dense": types.SimpleNamespace(size=dense_size),
                    "multi": types.SimpleNamespace(size=colbert_size),
                }
            )
        ),
        payload_schema={
            "text": object(),
            "user_id": object(),
            "document_id": object(),
            "chunk_index": object(),
        },
    )
    return client


class TestQdrantVectorDB(unittest.TestCase):
    def setUp(self) -> None:
        QdrantVectorDB._shared_client = None
        QdrantVectorDB._initialized_collections.clear()

    def tearDown(self) -> None:
        QdrantVectorDB._shared_client = None
        QdrantVectorDB._initialized_collections.clear()

    def test_collection_setup_runs_only_once_across_multiple_instances(self) -> None:
        fake_client = _make_fake_qdrant_client()
        QdrantVectorDB._shared_client = fake_client

        QdrantVectorDB(collection_name="test_col")
        QdrantVectorDB(collection_name="test_col")
        QdrantVectorDB(collection_name="test_col")

        self.assertEqual(fake_client.collection_exists.call_count, 1)
        self.assertEqual(fake_client.create_payload_index.call_count, 4)
        self.assertEqual(fake_client.get_collection.call_count, 1)

    def test_collection_setup_rejects_vector_dimension_mismatch(self) -> None:
        QdrantVectorDB._shared_client = _make_fake_qdrant_client(dense_size=1024)

        with self.assertRaises(RuntimeError) as ctx:
            QdrantVectorDB(collection_name="wrong_dim_col")
        self.assertIn("size=1024", str(ctx.exception))

    def test_insert_chunks_deletes_stale_tail_chunks_for_reindexed_document(self) -> None:
        fake_client = _make_fake_qdrant_client()
        QdrantVectorDB._shared_client = fake_client
        db = QdrantVectorDB(collection_name="test_col")

        chunks = [
            DocumentChunk(
                text=f"chunk {idx}",
                page_number=1,
                chunk_index=idx,
                source="paper.pdf",
                document_id=10,
                user_id=2,
            )
            for idx in range(3)
        ]

        db.insert_chunks(chunks)

        fake_client.upsert.assert_called_once()
        fake_client.delete.assert_called_once()
        selector = fake_client.delete.call_args.kwargs["points_selector"]
        conditions = selector.filter.must
        self.assertEqual(conditions[0].key, "document_id")
        self.assertEqual(conditions[0].match.value, 10)
        self.assertEqual(conditions[1].key, "user_id")
        self.assertEqual(conditions[1].match.value, 2)
        self.assertEqual(conditions[2].key, "chunk_index")
        self.assertEqual(conditions[2].range.gte, 3)

    def test_insert_chunks_retries_transient_error_and_rolls_back_partial_batches(self) -> None:
        fake_client = _make_fake_qdrant_client()
        QdrantVectorDB._shared_client = fake_client
        db = QdrantVectorDB(collection_name="test_col")

        chunks = [
            DocumentChunk(
                text=f"chunk {idx}",
                page_number=1,
                chunk_index=idx,
                source="big.pdf",
                document_id=20,
                user_id=5,
            )
            for idx in range(40)
        ]

        # Batch 1 succeeds, batch 2 fails transiently across all retries -> roll back batch 1.
        fake_client.upsert.side_effect = [
            None,
            TimeoutError("qdrant timeout"),
            TimeoutError("qdrant timeout"),
            TimeoutError("qdrant timeout"),
        ]

        with patch("app.vectordb.qdrant.time.sleep"):
            with self.assertRaises(TimeoutError):
                db.insert_chunks(chunks)

        self.assertEqual(fake_client.upsert.call_count, 4)
        fake_client.delete.assert_called_once()
        rollback_selector = fake_client.delete.call_args.kwargs["points_selector"]
        self.assertEqual(len(rollback_selector.points), 32)

    def test_point_id_isolates_users_with_and_without_document_id(self) -> None:
        c1 = DocumentChunk(text="a", page_number=1, chunk_index=0, source="notes.pdf", user_id=1)
        c2 = DocumentChunk(text="a", page_number=1, chunk_index=0, source="notes.pdf", user_id=2)
        self.assertNotEqual(QdrantVectorDB._point_id(c1), QdrantVectorDB._point_id(c2))

        d1 = DocumentChunk(
            text="a", page_number=1, chunk_index=0, source="notes.pdf", document_id=10, user_id=1
        )
        d2 = DocumentChunk(
            text="a", page_number=1, chunk_index=0, source="notes.pdf", document_id=10, user_id=2
        )
        self.assertNotEqual(QdrantVectorDB._point_id(d1), QdrantVectorDB._point_id(d2))

    def test_delete_document_includes_optional_user_id_and_searches_use_settings_defaults(self) -> None:
        fake_client = _make_fake_qdrant_client()
        fake_client.query_points.return_value = types.SimpleNamespace(points=[])
        QdrantVectorDB._shared_client = fake_client
        db = QdrantVectorDB(collection_name="test_col")

        db.delete_document(document_id=99, user_id=7)
        del_conditions = fake_client.delete.call_args.kwargs["points_selector"].filter.must
        self.assertEqual(del_conditions[0].key, "document_id")
        self.assertEqual(del_conditions[1].key, "user_id")
        self.assertEqual(del_conditions[1].match.value, 7)

        db.search_dense("q", user_id=7)
        self.assertEqual(fake_client.query_points.call_args.kwargs["limit"], DENSE_TOP_K)
        db.search_bm25("q", user_id=7)
        self.assertEqual(fake_client.query_points.call_args.kwargs["limit"], SPARSE_TOP_K)
        db.rerank("q", user_id=7, point_ids=["id-1"])
        self.assertEqual(fake_client.query_points.call_args.kwargs["limit"], RERANKER_TOP_K)


if __name__ == "__main__":
    unittest.main()
