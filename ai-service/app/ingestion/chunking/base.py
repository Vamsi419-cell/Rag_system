"""Base interface and shared helpers for document chunking strategies."""

from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Any

from transformers import AutoTokenizer

from app.models.document import DocumentChunk, ParsedPage


def validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate token chunk size and overlap bounds."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")


@lru_cache(maxsize=4)
def load_tokenizer(model_name: str) -> Any:
    """Load and cache a HuggingFace tokenizer, preferring the baked local cache."""
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except (OSError, ValueError):
        return AutoTokenizer.from_pretrained(model_name)


class BaseChunker(ABC):
    """Abstract base class for document chunkers."""

    @abstractmethod
    def chunk_document(self, pages: list[ParsedPage]) -> list[DocumentChunk]:
        """Split parsed pages into document chunks."""
