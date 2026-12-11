"""Unit tests for IngestionPipeline orchestration, guards, and error reporting."""

import unittest
from unittest.mock import Mock

from app.ingestion.parser import DocumentParseError
from app.ingestion.pipeline import IngestionPipeline
from app.models.document import DocumentChunk, ParsedPage


class TestIngestionPipeline(unittest.TestCase):
    def test_ingest_tags_chunks_uses_source_name_in_logs_and_returns_count(self) -> None:
        parser = Mock()
        parser.parse.return_value = [
            ParsedPage(text="Page 1 text", page_number=1, source="tmpXYZ.pdf"),
        ]
        chunker = Mock()
        chunker.chunk_document.return_value = [
            DocumentChunk(text="Page 1 text", page_number=1, chunk_index=0, source="tmpXYZ.pdf"),
            DocumentChunk(text="More text", page_number=1, chunk_index=1, source="tmpXYZ.pdf"),
        ]
        vector_db = Mock()

        pipeline = IngestionPipeline(chunker=chunker, parser=parser, vector_db=vector_db)

        with self.assertLogs("app.ingestion.pipeline", level="INFO") as logs:
            count = pipeline.ingest(
                file_path="/tmp/tmpXYZ.pdf",
                document_id=12,
                user_id=7,
                source_name="handbook.pdf",
            )

        self.assertEqual(count, 2)
        chunked_pages = chunker.chunk_document.call_args.args[0]
        self.assertEqual(chunked_pages[0].source, "handbook.pdf")

        inserted = vector_db.insert_chunks.call_args.args[0]
        self.assertEqual(len(inserted), 2)
        for chunk in inserted:
            self.assertEqual(chunk.document_id, 12)
            self.assertEqual(chunk.user_id, 7)
            self.assertEqual(chunk.source, "handbook.pdf")

        joined_logs = "\n".join(logs.output)
        self.assertIn("handbook.pdf", joined_logs)
        self.assertNotIn("/tmp/tmpXYZ.pdf", joined_logs)
        self.assertIn("status=success", joined_logs)

    def test_ingest_rejects_empty_parsed_pages_without_upserting(self) -> None:
        parser = Mock()
        parser.parse.return_value = []
        chunker = Mock()
        vector_db = Mock()

        pipeline = IngestionPipeline(chunker=chunker, parser=parser, vector_db=vector_db)

        with self.assertLogs("app.ingestion.pipeline", level="INFO") as logs:
            with self.assertRaises(DocumentParseError) as ctx:
                pipeline.ingest(
                    file_path="/tmp/tmpempty.pdf",
                    document_id=99,
                    user_id=3,
                    source_name="scanned.pdf",
                )

        self.assertIn("scanned.pdf", str(ctx.exception))
        chunker.chunk_document.assert_not_called()
        vector_db.insert_chunks.assert_not_called()
        self.assertIn("status=error", "\n".join(logs.output))

    def test_ingest_rejects_empty_chunker_output_without_upserting(self) -> None:
        parser = Mock()
        parser.parse.return_value = [
            ParsedPage(text="   ", page_number=1, source="blank.txt"),
        ]
        chunker = Mock()
        chunker.chunk_document.return_value = []
        vector_db = Mock()

        pipeline = IngestionPipeline(chunker=chunker, parser=parser, vector_db=vector_db)

        with self.assertLogs("app.ingestion.pipeline", level="INFO") as logs:
            with self.assertRaises(DocumentParseError) as ctx:
                pipeline.ingest(
                    file_path="/tmp/tmpblank.txt",
                    document_id=100,
                    user_id=3,
                    source_name="blank.txt",
                )

        self.assertIn("blank.txt", str(ctx.exception))
        vector_db.insert_chunks.assert_not_called()
        self.assertIn("status=error", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
