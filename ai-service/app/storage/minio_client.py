
"""
MinIO client for downloading uploaded documents.
"""

import logging
from pathlib import Path

from minio import Minio

from app.config.settings import (
    MINIO_ENDPOINT,
    MINIO_ACCESS_KEY,
    MINIO_SECRET_KEY,
    MINIO_BUCKET,
    MINIO_SECURE,
)

logger = logging.getLogger(__name__)


def get_minio_client() -> Minio:
    """Create a MinIO client using application settings."""

    if not MINIO_ENDPOINT:
        raise ValueError("MINIO_ENDPOINT is not configured.")

    if not MINIO_ACCESS_KEY or not MINIO_SECRET_KEY:
        raise ValueError("MinIO credentials are not configured.")

    return Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_SECURE,
    )


def download_document(
    object_key: str,
    destination: str,
) -> str:
    """
    Download an object from MinIO.

    Args:
        object_key: Object key received from the Redis message.
        destination: Local path where the file will be saved.

    Returns:
        The downloaded file's local path.
    """

    if not MINIO_BUCKET:
        raise ValueError("MINIO_BUCKET is not configured.")

    destination_path = Path(destination)
    destination_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    client = get_minio_client()

    try:
        client.fget_object(
            MINIO_BUCKET,
            object_key,
            str(destination_path),
        )

        logger.info(
            "Downloaded MinIO object '%s' to '%s'.",
            object_key,
            destination_path,
        )

        return str(destination_path)

    except Exception:
        logger.exception(
            "Failed to download MinIO object: %s",
            object_key,
        )
        raise
