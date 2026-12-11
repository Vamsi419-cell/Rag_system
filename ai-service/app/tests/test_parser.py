"""Unit tests for DocumentParser validation, PDF extraction, and TXT decoding."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.ingestion.parser import (
    DocumentParseError,
    DocumentParser,
    UnsupportedFileTypeError,
)


class TestDocumentParser(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = DocumentParser()

    def test_missing_file_and_directory_raise_expected_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "missing.pdf"
            with self.assertRaises(FileNotFoundError):
                self.parser.parse(str(missing))

            dir_named_pdf = Path(tmpdir) / "folder.pdf"
            dir_named_pdf.mkdir()
            with self.assertRaises(DocumentParseError):
                self.parser.parse(str(dir_named_pdf))

    def test_unsupported_extension_raises_specific_value_error(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".docx") as handle:
            with self.assertRaises(UnsupportedFileTypeError) as ctx:
                self.parser.parse(handle.name)
            self.assertIsInstance(ctx.exception, ValueError)

    def test_txt_parsing_supports_utf8_bom_empty_and_invalid_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            good = Path(tmpdir) / "notes.txt"
            good.write_bytes("\ufeffHello world".encode("utf-8"))
            pages = self.parser.parse(str(good))
            self.assertEqual(len(pages), 1)
            self.assertEqual(pages[0].text, "Hello world")
            self.assertEqual(pages[0].page_number, 1)
            self.assertEqual(pages[0].source, "notes.txt")

            blank = Path(tmpdir) / "blank.txt"
            blank.write_text("   \n\t ", encoding="utf-8")
            self.assertEqual(self.parser.parse(str(blank)), [])

            bad = Path(tmpdir) / "binary.txt"
            bad.write_bytes(b"\xff\xfe\xfa\xfb")
            with self.assertRaises(DocumentParseError):
                self.parser.parse(str(bad))

    def test_pdf_parsing_preserves_page_numbers_and_wraps_extractor_failures(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".pdf") as handle:
            with patch(
                "app.ingestion.parser.pymupdf4llm.to_markdown",
                return_value=[
                    {"text": "Page 1 content"},
                    {"text": "   "},
                    {"text": "Page 3 content"},
                ],
            ):
                pages = self.parser.parse(handle.name)

            self.assertEqual([p.page_number for p in pages], [1, 3])
            self.assertEqual([p.text for p in pages], ["Page 1 content", "Page 3 content"])

            with patch(
                "app.ingestion.parser.pymupdf4llm.to_markdown",
                side_effect=RuntimeError("corrupt xref table"),
            ):
                with self.assertRaises(DocumentParseError) as ctx:
                    self.parser.parse(handle.name)
                self.assertIn("corrupt xref table", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
