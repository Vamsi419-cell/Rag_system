"""Extract page-level text from supported PDF and TXT documents."""

from pathlib import Path
from typing import Any

import pymupdf4llm #library used for document extraction 

from app.models.document import ParsedPage


class UnsupportedFileTypeError(ValueError):
    """Raised when a document's file extension is not supported."""


class DocumentParseError(RuntimeError):
    """Raised when a supported document cannot be read or decoded."""

#main class
class DocumentParser:
    """Extracts text from supported documents while preserving page metadata."""

    SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})

    def parse(self, file_path: str) -> list[ParsedPage]:
        """Validate and parse a document into non-empty ParsedPage objects."""
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        if not path.is_file():
            raise DocumentParseError(f"Path is not a regular file: {file_path}")

        extension = path.suffix.lower()
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(f"Unsupported file type: {extension or '<none>'}")

        if extension == ".pdf":
            return self._parse_pdf(path)
        return self._parse_txt(path)
    #helper function to check if parsing done properly 
    def _extract_pdf_pages(self, path: Path) -> list[dict[str, Any]]:
        """Isolate PyMuPDF4LLM extraction and normalize low-level PDF failures."""
        try:
            return pymupdf4llm.to_markdown(str(path), page_chunks=True)
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to extract PDF '{path.name}': {exc}"
            ) from exc
    #function to parse .pdf files
    def _parse_pdf(self, path: Path) -> list[ParsedPage]:
        """Extract Markdown pages from pdf."""
        pages: list[ParsedPage] = []
        for page_number, page_data in enumerate(self._extract_pdf_pages(path), start=1):
            text = page_data.get("text", "")
            # Filter blank pages after enumerate() so subsequent page numbers stay accurate.
            if not text.strip():
                continue
            pages.append(
                ParsedPage(
                    text=text,
                    page_number=page_number,
                    source=path.name,
                )
            )
        return pages
    #function to parse .txt files
    def _parse_txt(self, path: Path) -> list[ParsedPage]:
        """Read a UTF-8  text file as a single page."""
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentParseError(
                f"Failed to decode text file '{path.name}' as UTF-8."
            ) from exc
        except OSError as exc:
            raise DocumentParseError(
                f"Failed to read text file '{path.name}': {exc}"
            ) from exc

        if not text.strip():
            return []

        return [
            ParsedPage(
                text=text,
                page_number=1,
                source=path.name,
            )
        ]
