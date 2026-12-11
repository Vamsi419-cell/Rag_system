"""Unit checks for worker shutdown without Redis, Qdrant, or model services."""

import sys
import types
from threading import Event
from unittest.mock import Mock


def _stub_module(name: str, **attributes: object) -> None:
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module


# Keep the worker imports independent of optional service dependencies. These
# tests replace the actual external integrations below with deterministic fakes.
_stub_module("dotenv", load_dotenv=lambda *args, **kwargs: None)
_stub_module("redis", Redis=object)
_stub_module("app.storage.minio_client", download_document=lambda *args: None)
_stub_module(
    "app.services.status_callback",
    update_document_status=lambda *args: None,
)
_stub_module("app.ingestion.pipeline", IngestionPipeline=Mock())
_stub_module(
    "app.ingestion.chunking.markdown_chunk",
    MarkdownRecursiveChunker=Mock(),
)
_stub_module(
    "app.vectordb.qdrant",
    QdrantVectorDB=Mock(),
)

from app.workers import deletion_worker, ingestion_worker  # noqa: E402


class _FakeRedis:
    def __init__(self, stop_event: Event) -> None:
        self.stop_event = stop_event
        self.closed = False

    def brpop(self, _queue: str, timeout: int):
        assert timeout == 5
        self.stop_event.set()
        return None

    def close(self) -> None:
        self.closed = True


class _NonBlockingEvent(Event):
    def wait(self, timeout: float | None = None) -> bool:
        return self.is_set()


def test_ingestion_worker_stops_after_poll_and_closes_redis(monkeypatch) -> None:
    stop_event = Event()
    redis_client = _FakeRedis(stop_event)
    monkeypatch.setattr(
        ingestion_worker,
        "get_redis_client",
        lambda: redis_client,
    )

    ingestion_worker.run_ingestion_worker(stop_event)

    assert redis_client.closed


def test_ingestion_worker_recovers_when_pipeline_startup_fails(monkeypatch) -> None:
    stop_event = _NonBlockingEvent()
    first_client = _FakeRedis(stop_event)
    second_client = _FakeRedis(stop_event)
    get_client = Mock(side_effect=[first_client, second_client])
    create_pipeline = Mock(side_effect=[RuntimeError("Qdrant unavailable"), Mock()])
    monkeypatch.setattr(ingestion_worker, "get_redis_client", get_client)
    monkeypatch.setattr(ingestion_worker, "IngestionPipeline", create_pipeline)

    ingestion_worker.run_ingestion_worker(stop_event)

    assert get_client.call_count == 2
    assert create_pipeline.call_count == 2
    assert first_client.closed
    assert second_client.closed


def test_deletion_worker_stops_after_poll_and_closes_redis(monkeypatch) -> None:
    stop_event = Event()
    redis_client = _FakeRedis(stop_event)
    monkeypatch.setattr(
        deletion_worker,
        "get_redis_client",
        lambda: redis_client,
    )

    deletion_worker.run_deletion_worker(stop_event)

    assert redis_client.closed


def test_deletion_worker_recovers_when_qdrant_startup_fails(monkeypatch) -> None:
    stop_event = _NonBlockingEvent()
    first_client = _FakeRedis(stop_event)
    second_client = _FakeRedis(stop_event)
    get_client = Mock(side_effect=[first_client, second_client])
    create_vector_db = Mock(side_effect=[RuntimeError("Qdrant unavailable"), Mock()])
    monkeypatch.setattr(deletion_worker, "get_redis_client", get_client)
    monkeypatch.setattr(deletion_worker, "QdrantVectorDB", create_vector_db)

    deletion_worker.run_deletion_worker(stop_event)

    assert get_client.call_count == 2
    assert create_vector_db.call_count == 2
    assert first_client.closed
    assert second_client.closed
