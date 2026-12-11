"""Fixed-size sliding-window token chunker."""

from typing import Any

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


class FixedChunker(BaseChunker):
    """Fixed-size token-based chunker using a sliding window."""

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

    def chunk_document(self, pages: list[ParsedPage]) -> list[DocumentChunk]:
        """Split pages into fixed-size overlapping token chunks."""
        chunks: list[DocumentChunk] = []
        chunk_index = 0
        stride = self.chunk_size - self.chunk_overlap
        #skips empty pages
        for page in pages:
            if not page.text.strip():
                continue

            tokens = self.tokenizer.encode(
                page.text,
                add_special_tokens=False,
            )
            start = 0

            while start < len(tokens):
                end = start + self.chunk_size
                chunk_tokens = tokens[start:end]
                chunk_text = self.tokenizer.decode(
                    chunk_tokens,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )

                chunks.append(
                    DocumentChunk(
                        text=chunk_text,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        source=page.source,
                    )
                )
                chunk_index += 1

                if end >= len(tokens):
                    break
                start += stride

        return chunks
