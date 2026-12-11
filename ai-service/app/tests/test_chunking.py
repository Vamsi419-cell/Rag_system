"""Unit tests for chunk parameter validation, MarkdownRecursiveChunker, and FixedChunker."""

import unittest
from unittest.mock import patch

from transformers import PreTrainedTokenizerBase

from app.config.settings import CHUNK_OVERLAP, CHUNK_SIZE
from app.ingestion.chunking.base import load_tokenizer, validate_chunk_params
from app.ingestion.chunking.fixed_chunk import FixedChunker
from app.ingestion.chunking.markdown_chunk import MarkdownRecursiveChunker
from app.models.document import ParsedPage


class _WhitespaceTokenizer(PreTrainedTokenizerBase):
    """Minimal HuggingFace-compatible tokenizer for offline unit tests."""

    def encode(self, text: str, add_special_tokens: bool = False, **kwargs) -> list[int]:
        del add_special_tokens, kwargs
        return [idx for idx, _ in enumerate(text.split())]

    def decode(
        self,
        tokens: list[int],
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
        **kwargs,
    ) -> str:
        del skip_special_tokens, clean_up_tokenization_spaces, kwargs
        return " ".join(f"w{tok}" for tok in tokens)


class TestChunking(unittest.TestCase):
    def test_validate_chunk_params_rejects_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            validate_chunk_params(0, 0)
        with self.assertRaises(ValueError):
            validate_chunk_params(100, -1)
        with self.assertRaises(ValueError):
            validate_chunk_params(100, 100)

    def test_markdown_chunker_carries_headers_across_page_breaks(self) -> None:
        chunker = MarkdownRecursiveChunker(
            chunk_size=30,
            chunk_overlap=5,
            tokenizer=_WhitespaceTokenizer(),
        )
        pages = [
            ParsedPage(
                text="# 3. Methodology\n## 3.1 Setup\nFirst page details.",
                page_number=1,
                source="paper.pdf",
            ),
            ParsedPage(
                text="Continuation paragraph on next page without repeated heading.",
                page_number=2,
                source="paper.pdf",
            ),
            ParsedPage(
                text="# 4. Conclusion\nFinal summary text.",
                page_number=3,
                source="paper.pdf",
            ),
        ]

        chunks = chunker.chunk_document(pages)

        self.assertEqual([c.chunk_index for c in chunks], [0, 1, 2])
        self.assertEqual([c.page_number for c in chunks], [1, 2, 3])
        self.assertIn("# 3. Methodology", chunks[1].text)
        self.assertIn("## 3.1 Setup", chunks[1].text)
        self.assertIn("Continuation paragraph", chunks[1].text)
        self.assertNotIn("Methodology", chunks[2].text)

    def test_markdown_chunker_splits_oversized_section_with_overlap(self) -> None:
        chunker = MarkdownRecursiveChunker(
            chunk_size=12,
            chunk_overlap=3,
            tokenizer=_WhitespaceTokenizer(),
        )
        long_body = " ".join(f"word{i}" for i in range(30))
        pages = [ParsedPage(text=f"# Intro\n{long_body}", page_number=1, source="doc.pdf")]

        chunks = chunker.chunk_document(pages)

        self.assertGreater(len(chunks), 1)
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))
        self.assertTrue(all(c.page_number == 1 and c.source == "doc.pdf" for c in chunks))

    def test_fixed_chunker_splits_with_sliding_window(self) -> None:
        chunker = FixedChunker(
            chunk_size=5,
            chunk_overlap=2,
            tokenizer=_WhitespaceTokenizer(),
        )
        pages = [
            ParsedPage(
                text="one two three four five six seven eight",
                page_number=2,
                source="notes.txt",
            )
        ]

        chunks = chunker.chunk_document(pages)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].text, "w0 w1 w2 w3 w4")
        self.assertEqual(chunks[1].text, "w3 w4 w5 w6 w7")
        self.assertEqual(chunks[0].page_number, 2)
        self.assertEqual(chunks[1].chunk_index, 1)

    def test_load_tokenizer_prefers_local_cache_then_falls_back(self) -> None:
        load_tokenizer.cache_clear()
        sentinel = object()
        with patch(
            "app.ingestion.chunking.base.AutoTokenizer.from_pretrained",
            side_effect=[OSError("not cached"), sentinel],
        ) as mock_from_pretrained:
            tok = load_tokenizer("fake/model")

        self.assertIs(tok, sentinel)
        self.assertEqual(mock_from_pretrained.call_count, 2)
        self.assertEqual(
            mock_from_pretrained.call_args_list[0].kwargs,
            {"local_files_only": True},
        )
        self.assertEqual(mock_from_pretrained.call_args_list[1].kwargs, {})
        load_tokenizer.cache_clear()

    def test_markdown_chunker_uses_settings_defaults(self) -> None:
        chunker = MarkdownRecursiveChunker(tokenizer=_WhitespaceTokenizer())
        self.assertEqual(chunker.chunk_size, CHUNK_SIZE)
        self.assertEqual(chunker.chunk_overlap, CHUNK_OVERLAP)


if __name__ == "__main__":
    unittest.main()
