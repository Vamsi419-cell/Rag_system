"""Unit tests for ingestion_worker job validation, status callbacks, and cleanup."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

from app.services.status_callback import update_document_status
from app.workers.ingestion_worker import _format_error_message, _parse_job, _process_job


class TestIngestionWorker(unittest.TestCase):
    def test_parse_job_extracts_sanitized_fields_and_rejects_empty_filename(self) -> None:
        raw = json.dumps(
            {
                "documentId": 12,
                "userId": 7,
                "fileName": "../../reports/annual_summary.pdf",
                "minIoKey": "uploads/7/annual_summary.pdf",
            }
        )
        self.assertEqual(
            _parse_job(raw),
            (12, 7, "annual_summary.pdf", "uploads/7/annual_summary.pdf"),
        )

        for bad_name in ["", "   ", "/", ".", ".."]:
            bad_raw = json.dumps(
                {
                    "documentId": 12,
                    "userId": 7,
                    "fileName": bad_name,
                    "minIoKey": "uploads/7/doc.pdf",
                }
            )
            with self.assertRaises(ValueError):
                _parse_job(bad_raw)

    def test_format_error_message_never_returns_empty_string(self) -> None:
        self.assertEqual(_format_error_message(TimeoutError()), "TimeoutError")
        self.assertEqual(
            _format_error_message(ValueError("bad pdf")),
            "ValueError: bad pdf",
        )

    def test_process_job_success_downloads_ingests_cleans_up_and_marks_indexed(self) -> None:
        pipeline = Mock()
        created_paths: list[str] = []

        def fake_download(_key: str, dest: str) -> str:
            created_paths.append(dest)
            Path(dest).write_text("dummy", encoding="utf-8")
            return dest

        raw = json.dumps(
            {
                "documentId": 42,
                "userId": 9,
                "fileName": "policy.pdf",
                "minIoKey": "docs/policy.pdf",
            }
        )

        with (
            patch("app.workers.ingestion_worker.download_document", side_effect=fake_download),
            patch("app.workers.ingestion_worker.update_document_status") as mock_status,
        ):
            _process_job(pipeline, raw)

        self.assertEqual(len(created_paths), 1)
        self.assertFalse(Path(created_paths[0]).exists())
        pipeline.ingest.assert_called_once_with(
            file_path=created_paths[0],
            document_id=42,
            user_id=9,
            source_name="policy.pdf",
        )
        self.assertEqual(
            [call.args for call in mock_status.call_args_list],
            [
                (42, "PROCESSING", None),
                (42, "INDEXED", None),
            ],
        )

    def test_process_job_failure_reports_non_empty_error_and_removes_temp_file(self) -> None:
        pipeline = Mock()
        pipeline.ingest.side_effect = TimeoutError()
        created_paths: list[str] = []

        def fake_download(_key: str, dest: str) -> str:
            created_paths.append(dest)
            return dest

        raw = json.dumps(
            {
                "documentId": 55,
                "userId": 3,
                "fileName": "notes.txt",
                "minIoKey": "docs/notes.txt",
            }
        )

        with (
            patch("app.workers.ingestion_worker.download_document", side_effect=fake_download),
            patch("app.workers.ingestion_worker.update_document_status") as mock_status,
        ):
            _process_job(pipeline, raw)

        self.assertEqual(len(created_paths), 1)
        self.assertFalse(Path(created_paths[0]).exists())
        self.assertEqual(
            [call.args for call in mock_status.call_args_list],
            [
                (55, "PROCESSING", None),
                (55, "FAILED", "TimeoutError"),
            ],
        )

    def test_status_callback_retries_transient_http_errors_and_reuses_client(self) -> None:
        ok_response = Mock()
        ok_response.raise_for_status.return_value = None

        fake_client = Mock()
        fake_client.patch.side_effect = [
            httpx.ConnectError("connection reset"),
            ok_response,
            ok_response,
        ]

        with (
            patch("app.services.status_callback.SPRING_BOOT_BASE_URL", "http://localhost:8080"),
            patch("app.services.status_callback.INTERNAL_API_KEY", "secret-key"),
            patch("app.services.status_callback._http_client", None),
            patch("app.services.status_callback.httpx.Client", return_value=fake_client) as client_cls,
            patch("app.services.status_callback.time.sleep") as mock_sleep,
        ):
            update_document_status(77, "INDEXED")
            update_document_status(78, "INDEXED")

        client_cls.assert_called_once()
        self.assertEqual(fake_client.patch.call_count, 3)
        mock_sleep.assert_called_once_with(1.0)


if __name__ == "__main__":
    unittest.main()
