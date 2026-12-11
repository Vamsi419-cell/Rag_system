"""Unit tests for Langfuse generation/usage tracking and TraceSummary timing logs."""

import types
import unittest
from unittest.mock import Mock, patch

from app.generation.llm import LLMService
from app.generation.prompt_builder import PromptBuilder
from app.generation.query_router import QueryRouter
from app.generation.rag_pipeline import RAGPipeline
from app.ingestion.pipeline import IngestionPipeline
from app.models.document import DocumentChunk, HybridSearchResult, ParsedPage, Prompt
from app.observability import langfuse as lf


class _FakeSDKObservation:
    def __init__(self) -> None:
        self.updates: list[dict] = []

    def update(self, **kwargs) -> None:
        self.updates.append(kwargs)


class _FakeSpanContext:
    def __init__(self, obs: _FakeSDKObservation) -> None:
        self.obs = obs
        self.exited_with: tuple | None = None

    def __enter__(self) -> _FakeSDKObservation:
        return self.obs

    def __exit__(self, exc_type, exc, tb) -> None:
        self.exited_with = (exc_type, exc, tb)


class _FakeLangfuseClient:
    def __init__(self) -> None:
        self.started: list[dict] = []
        self.observations: list[_FakeSDKObservation] = []
        self.flushed = False

    def start_as_current_observation(self, **kwargs):
        self.started.append(kwargs)
        obs = _FakeSDKObservation()
        self.observations.append(obs)
        return _FakeSpanContext(obs)

    def flush(self) -> None:
        self.flushed = True


class TestObservability(unittest.TestCase):
    def test_observe_generation_forwards_model_and_usage_details(self) -> None:
        fake_client = _FakeLangfuseClient()
        with patch.object(lf, "_get_client", return_value=fake_client):
            with lf.collect_trace_summary("rag.query") as summary:
                with lf.observe(
                    "rag.generation.answer",
                    as_type="generation",
                    model="openai/gpt-oss-20b",
                    model_parameters={"temperature": 0.2},
                    metadata={"stage": "answer"},
                ) as gen:
                    gen.usage_details = {"input": 120, "output": 45, "total": 165}

            lf.flush()

        self.assertTrue(fake_client.flushed)
        self.assertEqual(len(fake_client.started), 1)
        started = fake_client.started[0]
        self.assertEqual(started["as_type"], "generation")
        self.assertEqual(started["model"], "openai/gpt-oss-20b")
        self.assertEqual(started["model_parameters"], {"temperature": 0.2})

        update = fake_client.observations[0].updates[0]
        self.assertEqual(update["usage_details"], {"input": 120, "output": 45, "total": 165})
        self.assertIn("duration_ms", update["metadata"])
        self.assertEqual(summary.total_input_tokens, 120)
        self.assertEqual(summary.total_output_tokens, 45)
        self.assertEqual(summary.total_tokens, 165)

    def test_llm_service_records_token_usage_from_groq_response(self) -> None:
        fake_client = _FakeLangfuseClient()
        service = object.__new__(LLMService)
        service.model_name = "openai/gpt-oss-20b"
        service.client = Mock()
        service.client.chat.completions.create.return_value = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="Hello world"))],
            usage=types.SimpleNamespace(prompt_tokens=80, completion_tokens=15, total_tokens=95),
        )

        with patch.object(lf, "_get_client", return_value=fake_client):
            with lf.collect_trace_summary("rag.query") as summary:
                text = service.generate(
                    Prompt(system_prompt="sys", user_prompt="usr"),
                    trace_name="rag.generation.answer",
                    stage="answer",
                )

        self.assertEqual(text, "Hello world")
        self.assertEqual(summary.total_input_tokens, 80)
        self.assertEqual(summary.total_output_tokens, 15)
        self.assertEqual(summary.total_tokens, 95)
        self.assertIn("rag.generation.answer=", summary.format_stages())

    def test_llm_service_recovers_from_empty_max_tokens_and_json_validate_failed(self) -> None:
        service = object.__new__(LLMService)
        service.model_name = "openai/gpt-oss-20b"
        service.client = Mock()
        service.client.chat.completions.create.side_effect = [
            types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="<think>reasoning</think>"))],
                usage=None,
            ),
            RuntimeError("Error code: 400 - {'error': {'code': 'json_validate_failed'}}"),
            types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"intent":"document_query"}'))],
                usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
        ]

        text = service.generate(
            Prompt(system_prompt="sys", user_prompt="usr"),
            response_format={"type": "json_object"},
            max_tokens=160,
        )
        self.assertEqual(text, '{"intent":"document_query"}')
        self.assertEqual(service.client.chat.completions.create.call_count, 3)

    def test_llm_service_passes_reasoning_effort_and_falls_back_if_unsupported(self) -> None:
        service = object.__new__(LLMService)
        service.model_name = "llama-custom"
        service.client = Mock()
        service.client.chat.completions.create.side_effect = [
            RuntimeError("reasoning_effort is not supported for this model"),
            types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="OK"), finish_reason="stop")],
                usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
            ),
        ]

        text = service.generate(Prompt(system_prompt="sys", user_prompt="usr"))
        self.assertEqual(text, "OK")
        first_call = service.client.chat.completions.create.call_args_list[0].kwargs
        second_call = service.client.chat.completions.create.call_args_list[1].kwargs
        self.assertEqual(first_call["reasoning_effort"], "low")
        self.assertEqual(first_call["max_completion_tokens"], 4096)
        self.assertNotIn("reasoning_effort", second_call)

    def test_rag_pipeline_logs_trace_summary_with_stage_timings_and_tokens(self) -> None:
        fake_client = _FakeLangfuseClient()
        service = object.__new__(LLMService)
        service.model_name = "openai/gpt-oss-20b"
        service.client = Mock()
        service.client.chat.completions.create.side_effect = [
            types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content='{"intent": "document_query", "search_query": "MVTec images"}'
                        )
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=60, completion_tokens=20, total_tokens=80),
            ),
            types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content='{"answer": "5354 images [1].", "evidence": [{"citationIndex": 1, "text": "MVTec AD has 5354 images."}]}'
                        )
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=200, completion_tokens=30, total_tokens=230),
            ),
        ]

        chunk = DocumentChunk(
            text="MVTec AD has 5354 images.",
            page_number=1,
            chunk_index=0,
            source="mvtec.pdf",
            document_id=10,
            user_id=1,
            qdrant_id="q-1",
        )
        pipeline = object.__new__(RAGPipeline)
        pipeline.hybrid_retriever = Mock()
        pipeline.hybrid_retriever.retrieve.return_value = [HybridSearchResult(chunk=chunk, rrf_score=0.5)]
        pipeline.reranker = Mock()
        pipeline.reranker.rerank_results.return_value = [HybridSearchResult(chunk=chunk, rrf_score=0.5)]
        pipeline.vector_db = Mock()
        pipeline.prompt_builder = PromptBuilder()
        pipeline.llm = service
        pipeline.query_router = QueryRouter(service)

        with patch.object(lf, "_get_client", return_value=fake_client):
            with self.assertLogs("app.generation.rag_pipeline", level="INFO") as logs:
                result = pipeline.answer_question("How many images?", user_id=1, document_id=10)

        self.assertEqual(result["answer"], "5354 images [1].")
        trace_logs = [line for line in logs.output if "TRACE rag.query" in line]
        self.assertEqual(len(trace_logs), 1)
        self.assertIn("intent=document_query", trace_logs[0])
        self.assertIn("tokens(in=260, out=50, total=310)", trace_logs[0])
        self.assertIn("rag.generation.router=", trace_logs[0])
        self.assertIn("rag.generation.answer=", trace_logs[0])

    def test_ingestion_pipeline_logs_stage_trace(self) -> None:
        pipeline = object.__new__(IngestionPipeline)
        pipeline.parser = Mock()
        pipeline.parser.parse.return_value = [ParsedPage(text="hello", page_number=1, source="a.pdf")]
        pipeline.chunker = Mock()
        pipeline.chunker.chunk_document.return_value = [
            DocumentChunk(text="hello", page_number=1, chunk_index=0, source="a.pdf")
        ]
        pipeline.vector_db = Mock()

        with self.assertLogs("app.ingestion.pipeline", level="INFO") as logs:
            pipeline.ingest("/tmp/tmp42g7aasj.pdf", document_id=42, user_id=7, source_name="real_report.pdf")

        saved_chunks = pipeline.vector_db.insert_chunks.call_args.args[0]
        self.assertEqual(saved_chunks[0].source, "real_report.pdf")
        trace_logs = [line for line in logs.output if "TRACE rag.ingestion" in line]
        self.assertEqual(len(trace_logs), 1)
        self.assertIn("rag.ingestion.parse=", trace_logs[0])
        self.assertIn("rag.ingestion.chunk=", trace_logs[0])
        self.assertIn("rag.ingestion.upsert=", trace_logs[0])


if __name__ == "__main__":
    unittest.main()
