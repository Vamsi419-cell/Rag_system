"""Markdown-aware recursive token chunker."""

from typing import Any

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from app.config.settings import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DENSE_EMBEDDING_MODEL,
)
from app.ingestion.chunking.base import (
    BaseChunker,
    load_tokenizer,
    validate_chunk_params,
)
from app.models.document import DocumentChunk, ParsedPage

_HEADER_LEVELS: list[tuple[str, str]] = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
    ("####", "Header 4"),
]


class MarkdownRecursiveChunker(BaseChunker):
    """Splits Markdown pages by headers first, then recursively by token budget."""

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        model_name: str = DENSE_EMBEDDING_MODEL,
        tokenizer: Any | None = None,
    ) -> None:
        validate_chunk_params(chunk_size, chunk_overlap)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = tokenizer if tokenizer is not None else load_tokenizer(model_name)
        #splits headers
        self.header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=_HEADER_LEVELS,
            strip_headers=False,
        )
        #recursively split oversized headers
        self.text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            self.tokenizer,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
    #clear higher level headers when deeper header found
    @staticmethod
    def _update_active_headers(
        active_headers: dict[str, str],
        metadata: dict[str, Any],
    ) -> None:
        """Update active Markdown heading state and clear deeper sub-levels on change."""
        for idx, (_, name) in enumerate(_HEADER_LEVELS):
            if name in metadata:
                active_headers[name] = metadata[name]
                for _, deeper_name in _HEADER_LEVELS[idx + 1 :]:
                    active_headers.pop(deeper_name, None)
    #adds previous headers to chunks that are split across pages
    @staticmethod
    def _format_header_prefix(active_headers: dict[str, str]) -> str:
        """Build a Markdown heading prefix from active headers for page continuations."""
        lines = [
            f"{marker} {active_headers[name]}"
            for marker, name in _HEADER_LEVELS
            if name in active_headers
        ]
        return "\n".join(lines)

    def chunk_document(self, pages: list[ParsedPage]) -> list[DocumentChunk]:
        """Split parsed pages into token-bounded chunks while preserving section headers."""
        chunks: list[DocumentChunk] = []
        chunk_index = 0
        active_headers: dict[str, str] = {}

        for page in pages:
            if not page.text.strip():
                continue

            markdown_documents = self.header_splitter.split_text(page.text)

            for document in markdown_documents:
                has_own_headers = any(name in document.metadata for _, name in _HEADER_LEVELS)
                if has_own_headers:
                    self._update_active_headers(active_headers, document.metadata)
                elif active_headers and document.page_content.strip():
                    # Carry section context across page breaks when a section continues
                    # onto the next page without repeating its Markdown heading.
                    prefix = self._format_header_prefix(active_headers)
                    if prefix:
                        document.page_content = f"{prefix}\n{document.page_content}"

                for split_document in self.text_splitter.split_documents([document]):
                    text = split_document.page_content.strip()
                    if not text:
                        continue

                    chunks.append(
                        DocumentChunk(
                            text=text,
                            page_number=page.page_number,
                            chunk_index=chunk_index,
                            source=page.source,
                        )
                    )
                    chunk_index += 1

        return chunks
