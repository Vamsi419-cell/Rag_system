"""HTTP endpoint tests for /health and /query using FastAPI TestClient."""

import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app import main as main_module
from app.api import chat as chat_module


class TestApiEndpoints(unittest.TestCase):
    def test_health_and_query_endpoints(self) -> None:
        fake_pipeline = Mock()
        fake_pipeline.answer_question.return_value = {
            "answer": "There are 5354 images [1].",
            "sources": [
                {
                    "citationIndex": 1,
                    "fileName": "paper.pdf",
                    "pageNumber": 2,
                    "chunkId": 3,
                    "text": "MVTec AD contains 5354 images.",
                }
            ],
        }

        with (
            patch.object(main_module, "ENABLE_EMBEDDED_WORKERS", False),
            patch.object(chat_module, "_get_pipeline", return_value=fake_pipeline),
            TestClient(main_module.app) as client,
        ):
            health_resp = client.get("/health")
            self.assertEqual(health_resp.status_code, 200)
            self.assertEqual(health_resp.json(), {"status": "healthy"})

            bad_resp = client.post("/query", json={"query": "   ", "userId": 1})
            self.assertEqual(bad_resp.status_code, 400)

            ok_resp = client.post(
                "/query",
                json={"query": "How many images?", "userId": 7, "sessionId": 11, "documentId": 42},
            )
            self.assertEqual(ok_resp.status_code, 200)
            body = ok_resp.json()
            self.assertEqual(body["answer"], "There are 5354 images [1].")
            self.assertEqual(body["sessionId"], 11)
            self.assertEqual(len(body["sources"]), 1)
            self.assertEqual(body["sources"][0]["fileName"], "paper.pdf")
            fake_pipeline.answer_question.assert_called_once_with(
                query="How many images?",
                user_id=7,
                document_id=42,
                session_id=11,
            )


if __name__ == "__main__":
    unittest.main()
