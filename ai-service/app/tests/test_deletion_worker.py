"""Unit tests for deletion_worker job parsing, user_id forwarding, and error isolation."""

import json
import unittest
from unittest.mock import Mock

from app.workers.deletion_worker import _parse_deletion_job, _process_deletion_job


class TestDeletionWorker(unittest.TestCase):
    def test_parse_deletion_job_handles_with_and_without_user_id(self) -> None:
        with_user = json.dumps({"documentId": 42, "userId": 7, "action": "DELETE"})
        self.assertEqual(_parse_deletion_job(with_user), (42, 7))

        account_cleanup = json.dumps({"documentId": 99})
        self.assertEqual(_parse_deletion_job(account_cleanup), (99, None))

        bad_action = json.dumps({"documentId": 99, "action": "INDEX"})
        with self.assertRaises(ValueError):
            _parse_deletion_job(bad_action)

    def test_process_deletion_job_forwards_user_id_and_swallows_qdrant_error(self) -> None:
        vector_db = Mock()

        _process_deletion_job(
            vector_db,
            json.dumps({"documentId": 42, "userId": 7, "action": "DELETE"}),
        )
        vector_db.delete_document.assert_called_once_with(42, user_id=7)

        vector_db.delete_document.reset_mock()
        vector_db.delete_document.side_effect = RuntimeError("qdrant down")
        # Qdrant failure should be logged and contained without bubbling up to reset Redis.
        _process_deletion_job(vector_db, json.dumps({"documentId": 50}))
        vector_db.delete_document.assert_called_once_with(50, user_id=None)

    def test_process_deletion_job_ignores_invalid_json(self) -> None:
        vector_db = Mock()
        _process_deletion_job(vector_db, "{not-valid-json")
        vector_db.delete_document.assert_not_called()


if __name__ == "__main__":
    unittest.main()
