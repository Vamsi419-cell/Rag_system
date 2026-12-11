"""Background Redis worker that downloads uploaded files and runs ingestion."""

import json
import logging
import tempfile
from pathlib import Path
from threading import Event

from app.config.settings import INGESTION_QUEUE_NAME
from app.ingestion.chunking.markdown_chunk import MarkdownRecursiveChunker
from app.ingestion.pipeline import IngestionPipeline
from app.observability.langfuse import observe
from app.services.status_callback import update_document_status
from app.storage.minio_client import download_document
from app.workers.redis_client import get_redis_client

logger = logging.getLogger(__name__)

#extracting information from json given by backend(springboot)
def _parse_job(raw_message: str) -> tuple[int, int, str, str]:
    """Validate and extract (document_id, user_id, file_name, object_key) from JSON."""
    event = json.loads(raw_message)
    if not isinstance(event, dict):
        raise ValueError("Job must be a JSON object.")

    document_id = int(event["documentId"])
    user_id = int(event["userId"])

    raw_file_name = event["fileName"]
    if not isinstance(raw_file_name, str):
        raise ValueError("fileName must be a string.")
    file_name = Path(raw_file_name.strip()).name
    if not file_name or file_name in {".", ".."}:
        raise ValueError("fileName must be a non-empty filename.")

    object_key = event["minIoKey"]
    if not isinstance(object_key, str) or not object_key.strip():
        raise ValueError("minIoKey must be a non-empty string.")

    return document_id, user_id, file_name, object_key

#function to format error message
def _format_error_message(exc: Exception) -> str:
    """Format a non-empty failure message within the backend column limit."""
    detail = str(exc).strip()
    message = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    return message[:2000]

#safe check function
def _safe_update_status(
    document_id: int,
    status: str,
    error_message: str | None = None,
) -> None:
    """Send a backend status callback without crashing the worker loop on failure."""
    try:
        update_document_status(document_id, status, error_message)
    except Exception:
        logger.exception(
            "Could not send %s status callback for document %s.",
            status,
            document_id,
        )


def _process_job(pipeline: IngestionPipeline, raw_message: str) -> None:
    """Download one queued document from MinIO, ingest it, and report final status."""
    try:
        document_id, user_id, file_name, object_key = _parse_job(raw_message)
    except (json.JSONDecodeError, ValueError, KeyError, TypeError):
        logger.exception("Invalid ingestion job received.")
        return

    logger.info("Received ingestion job for documentId=%s, userId=%s", document_id, user_id)
    _safe_update_status(document_id, "PROCESSING")

    temporary_path: str | None = None
    suffix = Path(file_name).suffix or ".tmp"

    try:
        # Close the temp file handle before MinIO writes to its path.
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temporary_path = temp_file.name

        # Wrap download + ingestion together so Langfuse keeps both spans under one trace.
        with observe(
            "rag.ingestion.job",
            metadata={"document_id": document_id, "file_ext": Path(file_name).suffix.lower()},
        ):
            with observe("rag.ingestion.download", metadata={"document_id": document_id}):
                download_document(object_key, temporary_path)

            pipeline.ingest(
                file_path=temporary_path,
                document_id=document_id,
                user_id=user_id,
                source_name=file_name,
            )
    except Exception as exc:
        logger.exception("Ingestion failed for document %s.", document_id)
        _safe_update_status(document_id, "FAILED", _format_error_message(exc))
    else:
        _safe_update_status(document_id, "INDEXED")
    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)


def run_ingestion_worker(stop_event: Event | None = None) -> None:
    """Read and process document ingestion jobs from Redis until stop_event is set."""
    stop_event = stop_event or Event()
    logger.info("Waiting for jobs in queue: %s", INGESTION_QUEUE_NAME)
    client = None
    pipeline = None

    try:
        while not stop_event.is_set():
            try:
                if client is None:
                    client = get_redis_client()
                if pipeline is None:
                    pipeline = IngestionPipeline(chunker=MarkdownRecursiveChunker())

                result = client.brpop(INGESTION_QUEUE_NAME, timeout=5)
                if result is None:
                    continue

                _, message = result
                _process_job(pipeline, message)
            except KeyboardInterrupt:
                logger.info("Ingestion worker stopping.")
                break
            except Exception:
                logger.exception("Error while reading the ingestion queue.")
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        logger.exception("Could not close the ingestion Redis client.")
                    client = None
                stop_event.wait(1)
    finally:
        if client is not None:
            client.close()
