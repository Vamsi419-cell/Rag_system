"""Unit tests for hybrid query routing, query rewriting, summary sampling, and alignment."""

import re
import unittest
from unittest.mock import Mock

from app.generation import memory as memory_module
from app.generation.memory import ConversationTurn, SessionMemoryStore
from app.generation.prompt_builder import PromptBuilder
from app.generation.query_router import QueryRouter
from app.generation.rag_pipeline import (
    DEFAULT_ABSTENTION_ANSWER,
    RAGPipeline,
    align_evidence_excerpt,
    extract_relevant_excerpt,
    format_answer_markdown,
    parse_generation_response,
    sample_summary_results,
    summarize_loaded_documents,
)
from app.models.document import DocumentChunk, HybridSearchResult


ABSTENTION_PATTERN = re.compile(
    r"\b(i\s+don['’]?t\s+know|not enough information|"
    r"does not (?:provide|mention|specify)|not mentioned|"
    r"cannot answer|unable to answer|insufficient information)\b",
    re.IGNORECASE,
)


def _make_pipeline() -> RAGPipeline:
    pipeline = object.__new__(RAGPipeline)
    pipeline.hybrid_retriever = Mock()
    pipeline.reranker = Mock()
    pipeline.vector_db = Mock()
    pipeline.prompt_builder = PromptBuilder()
    pipeline.llm = Mock()
    pipeline.query_router = QueryRouter(pipeline.llm)
    return pipeline


def _make_chunk(idx: int, text: str = "") -> DocumentChunk:
    return DocumentChunk(
        text=text or f"Chunk {idx} text.",
        page_number=1 + idx // 3,
        chunk_index=idx,
        source="paper.pdf",
        document_id=10,
        user_id=1,
        qdrant_id=f"id-{idx}",
    )


class TestHybridQueryRouter(unittest.TestCase):
    def test_llm_router_handles_conversational_and_meta_queries_with_doc_metadata(self) -> None:
        pipeline = _make_pipeline()
        pipeline.vector_db.scroll_chunks.return_value = [_make_chunk(0), _make_chunk(3)]
        pipeline.llm.generate.side_effect = [
            '{"intent": "conversational", "search_query": "do you have all information about the document"}',
            "Yes, I have access to paper.pdf (2 chunks, pages 1-2) and can answer questions about it.",
        ]

        result = pipeline.answer_question(
            query="do you have all information about the document",
            user_id=1,
            document_id=10,
        )

        pipeline.vector_db.scroll_chunks.assert_called_once_with(user_id=1, document_id=10)
        pipeline.hybrid_retriever.retrieve.assert_not_called()
        self.assertEqual(pipeline.llm.generate.call_count, 2)
        conv_prompt = pipeline.llm.generate.call_args_list[1].kwargs["prompt"]
        self.assertIn("paper.pdf (2 chunks, pages 1-2)", conv_prompt.user_prompt)
        self.assertEqual(result["sources"], [])

    def test_conversational_route_survives_metadata_lookup_error(self) -> None:
        pipeline = _make_pipeline()
        pipeline.vector_db.scroll_chunks.side_effect = RuntimeError("qdrant unavailable")
        pipeline.llm.generate.side_effect = [
            '{"intent": "conversational", "search_query": "are you capatble o assiting me"}',
            "Yes! I can answer questions about your uploaded documents.",
        ]

        result = pipeline.answer_question(
            query="are you capatble o assiting me",
            user_id=1,
            document_id=10,
        )

        self.assertEqual(result["answer"], "Yes! I can answer questions about your uploaded documents.")
        self.assertEqual(result["sources"], [])
        self.assertIn("No indexed documents found", summarize_loaded_documents([]))
        tmp_chunk = _make_chunk(0)
        tmp_chunk.source = "tmp42g7aasj.pdf"
        self.assertEqual(
            summarize_loaded_documents([tmp_chunk]),
            "Uploaded document #10 (1 chunks, pages 1-1)",
        )

    def test_llm_router_rewrites_search_query_for_retrieval(self) -> None:
        pipeline = _make_pipeline()
        chunk = _make_chunk(0, "MVTec AD contains 5354 high-resolution color images.")
        retrieved = [HybridSearchResult(chunk=chunk, rrf_score=0.5)]
        pipeline.hybrid_retriever.retrieve.return_value = retrieved
        pipeline.reranker.rerank_results.return_value = retrieved
        pipeline.llm.generate.side_effect = [
            '{"intent": "document_query", "search_query": "MVTec AD total image count"}',
            '{"answer": "It contains 5354 images [1].", "evidence": [{"citationIndex": 1, "text": "MVTec AD contains 5354 high-resolution color images."}]}',
        ]

        output = pipeline.answer_question(
            query="hey can u tell me how many imgs mvtec ad has?",
            user_id=1,
            document_id=10,
        )

        pipeline.hybrid_retriever.retrieve.assert_called_once_with(
            query="MVTec AD total image count",
            user_id=1,
            document_id=10,
        )
        pipeline.reranker.rerank_results.assert_called_once()
        self.assertEqual(
            pipeline.reranker.rerank_results.call_args.kwargs["query"],
            "MVTec AD total image count",
        )
        self.assertEqual(output["answer"], "It contains 5354 images [1].")
        self.assertEqual(len(output["sources"]), 1)

    def test_llm_router_handles_document_summary_via_ordered_sampling(self) -> None:
        pipeline = _make_pipeline()
        chunks = [_make_chunk(i) for i in range(20)]
        pipeline.vector_db.scroll_chunks.return_value = chunks
        pipeline.llm.generate.side_effect = [
            '{"intent": "document_summary", "search_query": "summarize this document"}',
            '{"answer": "Overview [1][2].", "evidence": [{"citationIndex": 1, "text": "Chunk 0 text."}]}',
        ]

        output = pipeline.answer_question(
            query="summarize this document",
            user_id=1,
            document_id=10,
        )

        pipeline.vector_db.scroll_chunks.assert_called_once_with(user_id=1, document_id=10)
        pipeline.hybrid_retriever.retrieve.assert_not_called()
        pipeline.reranker.rerank_results.assert_not_called()
        summary_prompt = pipeline.llm.generate.call_args_list[1].kwargs["prompt"]
        self.assertIn("SAMPLED DOCUMENT EXCERPTS", summary_prompt.user_prompt)
        self.assertIn("Do NOT refuse to summarize", summary_prompt.user_prompt)
        self.assertEqual(output["answer"], "Overview [1][2].")

    def test_router_falls_back_gracefully_on_llm_error_or_bad_json(self) -> None:
        llm_err = Mock()
        llm_err.generate.side_effect = RuntimeError("timeout")
        d1 = QueryRouter(llm_err).route("What is a REST API?", document_id=10)
        self.assertEqual(d1.intent, "document_query")
        self.assertEqual(d1.search_query, "What is a REST API?")
        self.assertEqual(d1.source, "fallback")

        llm_bad = Mock()
        llm_bad.generate.return_value = "not json"
        d2 = QueryRouter(llm_bad).route("What is a REST API?", document_id=10)
        self.assertEqual(d2.intent, "document_query")
        self.assertEqual(d2.source, "fallback")

        llm_unknown = Mock()
        llm_unknown.generate.return_value = '{"intent": "unknown_route", "search_query": "x"}'
        d3 = QueryRouter(llm_unknown).route("What is a REST API?", document_id=10)
        self.assertEqual(d3.intent, "document_query")
        self.assertEqual(d3.source, "fallback")

    def test_router_trims_long_history_answers_and_keeps_original_query_for_non_search(self) -> None:
        llm = Mock()
        llm.generate.return_value = '{"intent": "conversational", "search_query": "rewritten"}'
        long_answer = "A" * 600
        decision = QueryRouter(llm).route(
            query="  thanks!  ",
            document_id=10,
            history=[ConversationTurn(question="What is this?", answer=long_answer)],
        )

        sent_prompt = llm.generate.call_args.kwargs["prompt"].user_prompt
        self.assertIn("What is this?", sent_prompt)
        self.assertNotIn(long_answer, sent_prompt)
        self.assertEqual(decision.intent, "conversational")
        self.assertEqual(decision.search_query, "thanks!")


class TestResponseParsingAndAlignment(unittest.TestCase):
    def test_parse_generation_response_handles_think_tags_and_fences(self) -> None:
        raw = '<think>internal reasoning</think>\n```json\n{"answer": "5354 images [1].", "evidence": []}\n```'
        parsed = parse_generation_response(raw)
        self.assertEqual(parsed["answer"], "5354 images [1].")
        self.assertEqual(parsed["evidence"], [])

    def test_parse_generation_response_sanitizes_latex_escapes_and_truncation(self) -> None:
        raw_latex = r'{"answer": "Entropy \(H_i\) and margin \(M_i\) [1].", "evidence": [{"citationIndex": 1, "text": "Entropy H_i."}]}'
        parsed = parse_generation_response(raw_latex)
        self.assertIn("Entropy", parsed["answer"])
        self.assertEqual(len(parsed["evidence"]), 1)

        truncated = '{"answer": "Uncertainty [1].", "evidence": [{"citationIndex": 1, "text": "Valid quote"}, {"citationIndex": 2, "text": "Here'
        recovered = parse_generation_response(truncated)
        self.assertEqual(recovered["answer"], "Uncertainty [1].")
        self.assertEqual(len(recovered["evidence"]), 1)

        mid_answer_truncated = '{"answer": "UA-KF-OVT uses entropy and margin for tracking, evaluated using TETA, Assoc'
        recovered_mid = parse_generation_response(mid_answer_truncated)
        self.assertEqual(
            recovered_mid["answer"],
            "UA-KF-OVT uses entropy and margin for tracking, evaluated using TETA, Assoc",
        )

    def test_extract_relevant_excerpt_returns_full_chunk_and_cleanly_truncates_long_text(self) -> None:
        paragraph = (
            "Section one discusses hardware benchmarks and image sizes across datasets. "
            "Uncertainty is computed from normalized Shannon entropy H_i, top-two margin M_i, "
            "and peak score S_i. "
            "These three complementary signals are combined with convex weights."
        )
        full = extract_relevant_excerpt(paragraph, "ignored", max_chars=1200)
        self.assertEqual(full, paragraph)

        truncated = extract_relevant_excerpt(paragraph + " **B. Extra Heading", "ignored", max_chars=180)
        self.assertTrue(truncated.endswith("..."))
        self.assertLessEqual(len(truncated), 183)

        bold_cut = extract_relevant_excerpt(
            "Opening context sentence. **B. Appearance-Memory Gating** Next sentence.",
            max_chars=36,
        )
        self.assertNotIn("**B.", bold_cut)

    def test_parse_generation_response_falls_back_for_plain_text(self) -> None:
        parsed = parse_generation_response("There is not enough information in the documents.")
        self.assertEqual(parsed["answer"], "There is not enough information in the documents.")
        self.assertEqual(parsed["evidence"], [])

    def test_parse_generation_response_keeps_markdown_containing_json_example(self) -> None:
        markdown_with_json = 'The payload schema is:\n```json\n{"userId": 1, "role": "ADMIN"}\n```\n[1]'
        parsed = parse_generation_response(markdown_with_json)
        self.assertIn('"userId": 1', parsed["answer"])
        self.assertEqual(parsed["evidence"], [])

    def test_align_evidence_excerpt_preserves_original_pdf_slice(self) -> None:
        chunk_text = "We introduce the\nMVTec AD   dataset containing\n5354 high-resolution images."
        quote = "We introduce the MVTec AD dataset containing 5354 high-resolution images."
        aligned = align_evidence_excerpt(quote, chunk_text)
        self.assertEqual(aligned, chunk_text)

    def test_align_evidence_excerpt_returns_none_for_fabricated_quote(self) -> None:
        chunk_text = "The dataset contains 5354 images."
        self.assertIsNone(align_evidence_excerpt("Trained on 8 A100 GPUs.", chunk_text))

    def test_align_evidence_excerpt_tolerates_dashes_and_partial_overlap(self) -> None:
        chunk_text = "M_i = clip(1 – (p_i,(1) – p_i,(2)), 0, 1) measures margin."
        quote = "M_i = clip(1 - (p_i,(1) - p_i,(2)), 0, 1) measures margin."
        self.assertEqual(align_evidence_excerpt(quote, chunk_text), chunk_text)

    def test_sample_summary_results_covers_start_middle_and_end(self) -> None:
        chunks = [_make_chunk(i) for i in range(20)]
        sampled = sample_summary_results(chunks, limit=5)
        indices = [item.chunk.chunk_index for item in sampled]
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 19)
        self.assertEqual(len(indices), 5)

    def test_format_answer_markdown_normalizes_latex_delimiters(self) -> None:
        raw = r"The **metric** \(M_i\) is:\n\[S_i = \text{clip}(1 - \max_c \hat{s}_{ic}, 0, 1)\]【3】 and 【1, 2】."
        formatted = format_answer_markdown(raw)
        self.assertIn("**metric**", formatted)
        self.assertIn("$M_i$", formatted)
        self.assertIn("$$\nS_i = \\text{clip}(1 - \\max_c \\hat{s}_{ic}, 0, 1)\n$$", formatted)
        self.assertIn("[3] and [1][2].", formatted)


class TestEndToEndPipelineBehavior(unittest.TestCase):
    def test_empty_retrieval_returns_eval_compatible_abstention(self) -> None:
        pipeline = _make_pipeline()
        pipeline.memory = SessionMemoryStore(max_turns=3)
        pipeline.hybrid_retriever.retrieve.return_value = []
        pipeline.llm.generate.return_value = (
            '{"intent": "document_query", "search_query": "REST API"}'
        )

        with unittest.mock.patch.object(memory_module, "REDIS_HOST", ""):
            result = pipeline.answer_question(query="What is a REST API?", user_id=1, session_id=55)
            self.assertEqual(pipeline.memory.get_history(1, 55), [])

        self.assertRegex(result["answer"], ABSTENTION_PATTERN)
        self.assertEqual(result["sources"], [])
        self.assertEqual(pipeline.llm.generate.call_count, 1)

        with self.assertRaises(ValueError):
            pipeline.answer_question(query="   ", user_id=1)

    def test_cited_source_uses_aligned_excerpt_and_falls_back_on_mismatch(self) -> None:
        pipeline = _make_pipeline()
        chunk_1 = DocumentChunk(
            text="Line one\nof the dataset\ndescription.",
            page_number=1,
            chunk_index=0,
            source="paper.pdf",
            document_id=10,
            user_id=1,
            qdrant_id="id-1",
        )
        chunk_2 = DocumentChunk(
            text="Second chunk full text.",
            page_number=2,
            chunk_index=1,
            source="paper.pdf",
            document_id=10,
            user_id=1,
            qdrant_id="id-2",
        )
        results = [
            HybridSearchResult(chunk=chunk_1, rrf_score=0.5),
            HybridSearchResult(chunk=chunk_2, rrf_score=0.4),
        ]
        pipeline.hybrid_retriever.retrieve.return_value = results
        pipeline.reranker.rerank_results.return_value = results
        pipeline.llm.generate.side_effect = [
            '{"intent": "document_query", "search_query": "Summarize facts"}',
            (
                '{"answer": "Fact one [1] and fact two [2].", '
                '"evidence": ['
                '{"citationIndex": 1, "text": "Line one of the dataset description."}, '
                '{"citationIndex": 2, "text": "Non-matching paraphrase"}'
                "]}"
            ),
        ]

        output = pipeline.answer_question(query="Summarize facts", user_id=1, document_id=10)

        self.assertEqual(output["answer"], "Fact one [1] and fact two [2].")
        self.assertEqual(len(output["sources"]), 2)
        self.assertEqual(output["sources"][0]["text"], chunk_1.text)
        self.assertEqual(output["sources"][1]["text"], chunk_2.text)

    def test_plain_text_answer_extracts_relevant_excerpt_for_sources(self) -> None:
        pipeline = _make_pipeline()
        chunk_1 = DocumentChunk(
            text=(
                "Introductory remarks on object detection datasets and training splits. "
                "The uncertainty score u_i combines entropy H_i, margin M_i, and peak score S_i. "
                "Each term is weighted with lambda values before clipping to [0, 1]. "
                "Other unrelated dataset licensing notes appear at the bottom of the page. "
                "Further formatting remarks cover table layouts and figure captions."
            ),
            page_number=3,
            chunk_index=5,
            source="paper.pdf",
            document_id=10,
            user_id=1,
            qdrant_id="id-1",
        )
        results = [HybridSearchResult(chunk=chunk_1, rrf_score=0.6)]
        pipeline.hybrid_retriever.retrieve.return_value = results
        pipeline.reranker.rerank_results.return_value = results
        pipeline.llm.generate.side_effect = [
            '{"intent": "document_query", "search_query": "uncertainty formula"}',
            "The uncertainty score u_i combines entropy H_i, margin M_i, and peak score S_i [1].",
        ]

        output = pipeline.answer_question(
            query="Tell me uncertainty and its formula",
            user_id=1,
            document_id=10,
        )

        self.assertEqual(
            output["answer"],
            "The uncertainty score u_i combines entropy H_i, margin M_i, and peak score S_i [1].",
        )
        self.assertEqual(len(output["sources"]), 1)
        self.assertIn("uncertainty score u_i", output["sources"][0]["text"])
        self.assertIn("lambda values", output["sources"][0]["text"])

    def test_non_abstention_answer_without_inline_citations_falls_back_to_top_sources(self) -> None:
        pipeline = _make_pipeline()
        chunk_1 = _make_chunk(0, "Uncertainty combines Shannon entropy, top-two margin, and peak score.")
        results = [HybridSearchResult(chunk=chunk_1, rrf_score=0.5)]
        pipeline.hybrid_retriever.retrieve.return_value = results
        pipeline.reranker.rerank_results.return_value = results
        pipeline.llm.generate.side_effect = [
            '{"intent": "document_query", "search_query": "uncertainty components"}',
            "Uncertainty combines Shannon entropy, top-two margin, and peak score.",
        ]

        output = pipeline.answer_question(query="What is uncertainty?", user_id=1, document_id=10)

        self.assertEqual(len(output["sources"]), 1)
        self.assertEqual(output["sources"][0]["citationIndex"], 1)
        self.assertIn("Shannon entropy", output["sources"][0]["text"])

    def test_default_abstention_constant_matches_eval_pattern(self) -> None:
        self.assertRegex(DEFAULT_ABSTENTION_ANSWER, ABSTENTION_PATTERN)


class TestSessionMemory(unittest.TestCase):
    def test_in_memory_store_keeps_last_three_turns_and_isolates_users(self) -> None:
        with unittest.mock.patch.object(memory_module, "REDIS_HOST", ""):
            store = SessionMemoryStore(max_turns=3)
            for i in range(1, 6):
                store.append_turn(1, 42, f"Q{i}", f"A{i}")
            store.append_turn(2, 42, "Other user Q", "Other user A")

            u1_history = store.get_history(1, 42)
            u2_history = store.get_history(2, 42)

        self.assertEqual(
            u1_history,
            [
                ConversationTurn("Q3", "A3"),
                ConversationTurn("Q4", "A4"),
                ConversationTurn("Q5", "A5"),
            ],
        )
        self.assertEqual(u2_history, [ConversationTurn("Other user Q", "Other user A")])

    def test_redis_memory_store_trims_and_degrades_gracefully_on_error(self) -> None:
        fake_pipe = Mock()
        fake_redis = Mock()
        fake_redis.pipeline.return_value = fake_pipe
        fake_redis.lrange.return_value = ['{"question": "Q1", "answer": "A1"}']

        with (
            unittest.mock.patch.object(memory_module, "REDIS_HOST", "localhost"),
            unittest.mock.patch.object(memory_module, "get_redis_client", return_value=fake_redis),
        ):
            store = SessionMemoryStore(max_turns=3, ttl_seconds=3600)
            store.append_turn(1, 9, "Q2", "A2")
            history = store.get_history(1, 9)

            fake_pipe.rpush.assert_called_once()
            fake_pipe.ltrim.assert_called_once_with("docchat:history:user:1:session:9", -3, -1)
            fake_pipe.expire.assert_called_once_with("docchat:history:user:1:session:9", 3600)
            fake_pipe.execute.assert_called_once()
            self.assertEqual(history, [ConversationTurn("Q1", "A1")])

            fake_redis.lrange.side_effect = RuntimeError("redis down")
            self.assertEqual(store.get_history(1, 9), [])
            fake_redis.close.assert_called_once()

    def test_redis_memory_store_skips_malformed_items_without_dropping_valid_turns(self) -> None:
        fake_redis = Mock()
        fake_redis.lrange.return_value = [
            "not-json",
            '["not", "a", "dict"]',
            '{"question": "Q1", "answer": "A1"}',
        ]

        with (
            unittest.mock.patch.object(memory_module, "REDIS_HOST", "localhost"),
            unittest.mock.patch.object(memory_module, "get_redis_client", return_value=fake_redis),
        ):
            store = SessionMemoryStore(max_turns=3)
            history = store.get_history(1, 9)

        self.assertEqual(history, [ConversationTurn("Q1", "A1")])
        fake_redis.close.assert_not_called()

    def test_pipeline_passes_last_turns_to_router_and_prompt_then_saves_turn(self) -> None:
        with unittest.mock.patch.object(memory_module, "REDIS_HOST", ""):
            pipeline = _make_pipeline()
            pipeline.memory = SessionMemoryStore(max_turns=3)
            pipeline.memory.append_turn(1, 77, "What is MVTec AD?", "An anomaly detection dataset.")

            chunk = _make_chunk(0, "It contains 5354 high-resolution images.")
            retrieved = [HybridSearchResult(chunk=chunk, rrf_score=0.5)]
            pipeline.hybrid_retriever.retrieve.return_value = retrieved
            pipeline.reranker.rerank_results.return_value = retrieved
            pipeline.llm.generate.side_effect = [
                '{"intent": "document_query", "search_query": "MVTec AD total image count"}',
                '{"answer": "It has 5354 images [1].", "evidence": [{"citationIndex": 1, "text": "It contains 5354 high-resolution images."}]}',
            ]

            result = pipeline.answer_question(
                query="How many images does it have?",
                user_id=1,
                document_id=10,
                session_id=77,
            )

            router_prompt = pipeline.llm.generate.call_args_list[0].kwargs["prompt"]
            answer_prompt = pipeline.llm.generate.call_args_list[1].kwargs["prompt"]
            self.assertIn("What is MVTec AD?", router_prompt.user_prompt)
            self.assertIn("An anomaly detection dataset.", answer_prompt.user_prompt)
            self.assertEqual(result["answer"], "It has 5354 images [1].")
            saved = pipeline.memory.get_history(1, 77)
            self.assertEqual(len(saved), 2)
            self.assertEqual(saved[-1].question, "How many images does it have?")


if __name__ == "__main__":
    unittest.main()
