"""Background Redis worker that removes deleted document chunks from Qdrant."""

import json
import logging
from threading import Event

from app.config.settings import DELETION_QUEUE_NAME
from app.observability.langfuse import observe
from app.vectordb.qdrant import QdrantVectorDB
from app.workers.redis_client import get_redis_client

logger = logging.getLogger(__name__)


def _parse_deletion_job(raw_message: str) -> tuple[int, int | None]:
    """Validate and extract (document_id, optional user_id) from a deletion message."""
    event = json.loads(raw_message)
    if not isinstance(event, dict):
        raise ValueError("Job must be a JSON object.")

    action = event.get("action")
    if action is not None and action != "DELETE":
        raise ValueError(f"Unsupported deletion action: {action}")

    document_id = int(event["documentId"])
    raw_user_id = event.get("userId")
    user_id = int(raw_user_id) if raw_user_id is not None else None
    return document_id, user_id


def _process_deletion_job(vector_db: QdrantVectorDB, raw_message: str) -> None:
    """Delete one document's Qdrant chunks without tearing down the Redis loop on errors."""
    try:
        document_id, user_id = _parse_deletion_job(raw_message)
    except (json.JSONDecodeError, ValueError, KeyError, TypeError):
        logger.exception("Invalid deletion job received.")
        return

    logger.info("Deleting document_id=%s (user_id=%s)", document_id, user_id)
    try:
        with observe("rag.deletion.job", metadata={"document_id": document_id}):
            vector_db.delete_document(document_id, user_id=user_id)
        logger.info("Deleted document_id=%s from Qdrant.", document_id)
    except Exception:
        logger.exception("Failed to delete document_id=%s from Qdrant.", document_id)


def run_deletion_worker(stop_event: Event | None = None) -> None:
    """Continuously process deletion events from Redis until stop_event is set."""
    stop_event = stop_event or Event()
    logger.info("Waiting for deletion jobs in queue: %s", DELETION_QUEUE_NAME)
    client = None
    vector_db = None

    try:
        while not stop_event.is_set():
            try:
                if client is None:
                    client = get_redis_client()
                if vector_db is None:
                    vector_db = QdrantVectorDB()

                result = client.brpop(DELETION_QUEUE_NAME, timeout=5)
                if result is None:
                    continue

                _, message = result
                _process_deletion_job(vector_db, message)
            except KeyboardInterrupt:
                logger.info("Deletion worker stopping.")
                break
            except Exception:
                logger.exception("Error while reading the deletion queue.")
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        logger.exception("Could not close the deletion Redis client.")
                    client = None
                stop_event.wait(1)
    finally:
        if client is not None:
            client.close()
