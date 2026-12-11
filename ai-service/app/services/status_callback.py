"""Send document processing status updates to Spring Boot."""

import logging
import threading
import time

import httpx

from app.config.settings import (
    INTERNAL_API_KEY,
    SPRING_BOOT_BASE_URL,
)

logger = logging.getLogger(__name__)

ALLOWED_STATUSES = {"PROCESSING", "INDEXED", "FAILED"}
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_http_client: httpx.Client | None = None
_client_lock = threading.Lock()


def _get_http_client() -> httpx.Client:
    """Reuse a shared HTTP client pool across callbacks instead of reconnecting each time."""
    global _http_client
    if _http_client is None:
        with _client_lock:
            if _http_client is None:
                _http_client = httpx.Client(timeout=15.0)
    return _http_client


def _is_retryable_callback_error(exc: Exception) -> bool:
    """Return True for network blips or 429/5xx responses from Spring Boot."""
    if isinstance(exc, httpx.RequestError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRYABLE_STATUS_CODES
    return False


def update_document_status(
    document_id: int,
    status: str,
    error_message: str | None = None,
    max_retries: int = 2,
) -> None:
    """Send a document status update to the backend, retrying transient errors."""
    if status not in ALLOWED_STATUSES:
        raise ValueError(f"Invalid document status: {status}")

    if not SPRING_BOOT_BASE_URL:
        raise ValueError("SPRING_BOOT_BASE_URL is not configured.")

    if not INTERNAL_API_KEY:
        raise ValueError("INTERNAL_API_KEY is not configured.")

    url = (
        f"{SPRING_BOOT_BASE_URL.rstrip('/')}"
        f"/api/internal/documents/{document_id}/status"
    )
    payload = {
        "status": status,
        "errorMessage": error_message if status == "FAILED" else None,
    }
    headers = {"X-API-KEY": INTERNAL_API_KEY}
    client = _get_http_client()

    for attempt in range(max_retries + 1):
        try:
            response = client.patch(url, json=payload, headers=headers)
            response.raise_for_status()
            logger.info("Document %s status updated to %s.", document_id, status)
            return
        except Exception as exc:
            if attempt >= max_retries or not _is_retryable_callback_error(exc):
                raise
            delay = float(2**attempt)
            logger.warning(
                "Status callback failed for document %s (%s); retrying in %.1fs (%d/%d).",
                document_id,
                exc,
                delay,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)
