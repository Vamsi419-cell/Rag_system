"""Application configuration loaded from the service's .env file or process environment."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")


# Qdrant Cloud hosted inference models.
QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip()
QDRANT_COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION_NAME",
    "documents_hybrid_v2",
)
DENSE_EMBEDDING_MODEL = os.getenv(
    "DENSE_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
COLBERT_MODEL_NAME = os.getenv(
    "COLBERT_MODEL_NAME",
    "answerdotai/answerai-colbert-small-v1",
)
DENSE_VECTOR_SIZE = 384
COLBERT_VECTOR_SIZE = 96

# Kept for the optional evaluation tools.
EMBEDDING_MODEL_NAME = DENSE_EMBEDDING_MODEL


# LLM (generation & evaluation)
LLM_MODEL_NAME = (
    os.getenv("LLM_MODEL_NAME", "openai/gpt-oss-20b").strip()
    or "openai/gpt-oss-20b"
)
LLM_BASE_URL = (
    os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").strip()
    or "https://api.groq.com/openai/v1"
)
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_COMPLETION_TOKENS = int(os.getenv("LLM_MAX_COMPLETION_TOKENS", "4096"))
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low").strip()

# Chunking (kept under all-MiniLM-L6-v2's 256-token window to avoid dense truncation)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "240"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))

# Retrieval
DENSE_TOP_K = int(os.getenv("DENSE_TOP_K", "35"))
SPARSE_TOP_K = int(os.getenv("SPARSE_TOP_K", "35"))
HYBRID_TOP_K = int(os.getenv("HYBRID_TOP_K", "35"))
RERANKER_TOP_K = int(os.getenv("RERANKER_TOP_K", "5"))
RRF_K = 60

# Session conversation memory
CHAT_HISTORY_MAX_TURNS = int(os.getenv("CHAT_HISTORY_MAX_TURNS", "3"))
CHAT_HISTORY_TTL_SECONDS = int(os.getenv("CHAT_HISTORY_TTL_SECONDS", "86400"))

# Redis
REDIS_HOST = os.getenv("REDIS_HOST", "")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "")
REDIS_TLS = os.getenv("REDIS_TLS", "false").lower() == "true"
INGESTION_QUEUE_NAME = "document_ingestion_queue"
DELETION_QUEUE_NAME = "document_deletion_queue"

# MinIO
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "")
MINIO_SECURE = os.getenv("MINIO_SECURE", "false").lower() == "true"

# Spring Boot callbacks
SPRING_BOOT_BASE_URL = os.getenv("SPRING_BOOT_BASE_URL", "")
INTERNAL_API_KEY = os.getenv("INTERNAL_API_KEY", "")

# Set false when scaling FastAPI API pods separately from standalone Redis worker pods.
ENABLE_EMBEDDED_WORKERS = os.getenv("ENABLE_EMBEDDED_WORKERS", "true").lower() == "true"
