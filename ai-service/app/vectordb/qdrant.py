"""Qdrant file """

import logging
import threading
import time
import uuid
from typing import Callable, Iterable, TypeVar

from qdrant_client import QdrantClient, models

from app.config.settings import (
    COLBERT_MODEL_NAME,
    COLBERT_VECTOR_SIZE,
    DENSE_EMBEDDING_MODEL,
    DENSE_TOP_K,
    DENSE_VECTOR_SIZE,
    QDRANT_API_KEY,
    QDRANT_COLLECTION_NAME,
    QDRANT_URL,
    RERANKER_TOP_K,
    SPARSE_TOP_K,
)
from app.models.document import DocumentChunk

logger = logging.getLogger(__name__)
#generic type variable used to preserve return types
_T = TypeVar("_T")
#http status code for retry 
_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
#error message keywords for retry
_TRANSIENT_TOKENS = ("timed out", "timeout", "temporarily unavailable", "429", "502", "503", "504")
#batch size (change based on avaliable ram )
_UPSERT_BATCH_SIZE = 32

_PAYLOAD_INDEXES: list[tuple[str, models.PayloadSchemaType | models.TextIndexParams]] = [
    # Scoring-enabled full-text index provides BM25 keyword search on Qdrant Cloud.
    ("text", models.TextIndexParams(type=models.TextIndexType.TEXT, scoring=True)),
    ("user_id", models.PayloadSchemaType.INTEGER),
    ("document_id", models.PayloadSchemaType.INTEGER),
    # Required for range-deleting stale tail chunks during re-ingestion.
    ("chunk_index", models.PayloadSchemaType.INTEGER),
]

#check if it is retryable error 
def _is_transient_qdrant_error(exc: Exception) -> bool:
    """Return True for network timeouts or retryable 429/5xx Qdrant Cloud errors."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in _TRANSIENT_STATUS_CODES:
        return True
    message = str(exc).lower()
    return any(token in message for token in _TRANSIENT_TOKENS)

#main class
class QdrantVectorDB:
    """Qdrant Cloud client using server-side dense, BM25, and ColBERT inference."""

    _shared_client: QdrantClient | None = None
    _client_lock = threading.Lock() #ensures thread safe client initialization
    _initialized_collections: set[str] = set() #set of collections that have been initialized

    def __init__(self, collection_name: str = QDRANT_COLLECTION_NAME) -> None:
        self.collection_name = collection_name
        self.client = self._get_client()
        self._ensure_collection_ready()

    @classmethod #all the users use same qdrant client and collection
    def _get_client(cls) -> QdrantClient:
        """Return a process-wide QdrantClient initialized under a thread lock."""
        if cls._shared_client is None:
            with cls._client_lock:
                if cls._shared_client is None:
                    if not QDRANT_URL or not QDRANT_API_KEY:
                        raise RuntimeError(
                            "QDRANT_URL and QDRANT_API_KEY must be set before using Qdrant Cloud."
                        )
                    cls._shared_client = QdrantClient(
                        url=QDRANT_URL,
                        api_key=QDRANT_API_KEY,
                        cloud_inference=True,
                        timeout=60,
                    )
        return cls._shared_client

    @staticmethod #retry function 
    def _with_retry(
        operation_name: str,
        fn: Callable[[], _T],
        max_retries: int = 2,
    ) -> _T:
        """Retry transient Qdrant Cloud failures with short exponential backoff."""
        for attempt in range(max_retries + 1):
            try:
                return fn()
            except Exception as exc:
                if attempt >= max_retries or not _is_transient_qdrant_error(exc):
                    raise
                #exponential backoff    
                delay = float(2**attempt)
                logger.warning(
                    "Transient Qdrant error during %s (%s); retrying in %.1fs (%d/%d).",
                    operation_name,
                    exc,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(delay)
        raise RuntimeError(f"Qdrant operation {operation_name} failed after retries.")

    def _ensure_collection_ready(self) -> None:
        """Verify or initialize the collection and payload indexes once per process."""
        if self.collection_name in self._initialized_collections:
            return

        with self._client_lock:
            if self.collection_name in self._initialized_collections:
                return
            self._create_collection_if_missing()
            self._ensure_payload_indexes()
            self._verify_collection_schema()
            self._initialized_collections.add(self.collection_name)

    def _create_collection_if_missing(self) -> None:
        if self.client.collection_exists(self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                #HSNW enabled by default
                "dense": models.VectorParams(
                    size=DENSE_VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
                # Disable HNSW on ColBERT multi-vectors; they are only scored during reranking.
                "multi": models.VectorParams(
                    size=COLBERT_VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM,
                    ),
                    hnsw_config=models.HnswConfigDiff(m=0),
                ),
            },
        )
        logger.info("Created Qdrant collection %s.", self.collection_name)
    #creating index for all the important feilds we defined
    def _ensure_payload_indexes(self) -> None:
        for field_name, schema in _PAYLOAD_INDEXES:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=schema,
                wait=True,
            )
    #checks if collection is ready and configured properly.
    def _verify_collection_schema(self) -> None:
        """Fail fast if existing collection vectors or payload indexes mismatch settings."""
        info = self.client.get_collection(self.collection_name)
        vectors = info.config.params.vectors
        vector_names = sorted(vectors.keys()) if isinstance(vectors, dict) else ["default"]
        payload_schema = info.payload_schema or {}

        logger.info(
            "Qdrant collection=%s vectors=%s payload_indexes=%s.",
            self.collection_name,
            vector_names,
            sorted(payload_schema.keys()),
        )

        missing_vectors = {"dense", "multi"} - set(vector_names)
        missing_indexes = {name for name, _ in _PAYLOAD_INDEXES} - set(payload_schema.keys())
        if missing_vectors or missing_indexes:
            raise RuntimeError(
                f"Qdrant collection '{self.collection_name}' configuration mismatch: "
                f"missing_vectors={sorted(missing_vectors)} "
                f"missing_payload_indexes={sorted(missing_indexes)}"
            )

        if isinstance(vectors, dict):
            expected_sizes = {"dense": DENSE_VECTOR_SIZE, "multi": COLBERT_VECTOR_SIZE}
            for vec_name, expected_size in expected_sizes.items():
                actual_size = getattr(vectors.get(vec_name), "size", None)
                if isinstance(actual_size, int) and actual_size != expected_size:
                    raise RuntimeError(
                        f"Qdrant collection '{self.collection_name}' vector '{vec_name}' "
                        f"has size={actual_size}, expected {expected_size}. "
                        "Use a fresh QDRANT_COLLECTION_NAME for a different embedding model."
                    )

    @staticmethod
    def _point_id(chunk: DocumentChunk) -> str:
        """Build a deterministic UUIDv5 scoped by user so re-indexing overwrites in place."""
        user_part = f"user:{chunk.user_id}:" if chunk.user_id is not None else ""
        target = (
            f"document:{chunk.document_id}"
            if chunk.document_id is not None
            else f"source:{chunk.source}"
        )
        key = f"{user_part}{target}:chunk:{chunk.chunk_index}"
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, key))

    @classmethod #building points for chunks 
    def _build_point(cls, chunk: DocumentChunk) -> models.PointStruct:
        """Convert a DocumentChunk into a Qdrant PointStruct using hosted cloud inference."""
        return models.PointStruct(
            id=cls._point_id(chunk),
            vector={
                "dense": models.Document(text=chunk.text, model=DENSE_EMBEDDING_MODEL),
                "multi": models.Document(text=chunk.text, model=COLBERT_MODEL_NAME),
            },
            payload={
                "text": chunk.text,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "source": chunk.source,
                "document_id": chunk.document_id,
                "user_id": chunk.user_id,
            },
        )

    @staticmethod #filter
    def _build_filter(
        user_id: int | None = None,
        document_id: int | None = None,
        min_chunk_index: int | None = None,
    ) -> models.Filter:
        """Build a Qdrant payload filter for tenant, document, and chunk range."""
        conditions: list[models.Condition] = []
        if document_id is not None:
            conditions.append(
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            )
        if user_id is not None:
            conditions.append(
                models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))
            )
        if min_chunk_index is not None:
            conditions.append(
                models.FieldCondition(
                    key="chunk_index",
                    range=models.Range(gte=min_chunk_index),
                )
            )
        return models.Filter(must=conditions)
    #function for point ingestion in batches
    def _upsert_in_batches(self, points: list[models.PointStruct]) -> None:
        """Upload points in bounded batches and roll back partial points on failure."""
        uploaded_ids: list[str] = []
        try:
            for start in range(0, len(points), _UPSERT_BATCH_SIZE):
                batch = points[start : start + _UPSERT_BATCH_SIZE]
                self._with_retry(
                    "upsert",
                    lambda b=batch: self.client.upsert(
                        collection_name=self.collection_name,
                        points=b,
                        wait=True,
                    ),
                )
                uploaded_ids.extend(str(point.id) for point in batch)
        except Exception:
            if uploaded_ids:
                logger.warning(
                    "Rolling back %d partially uploaded Qdrant points after batch failure.",
                    len(uploaded_ids),
                )
                #delete the partial points that are uploaded
                try:
                    self.client.delete(
                        collection_name=self.collection_name,
                        points_selector=models.PointIdsList(points=uploaded_ids),
                        wait=True,
                    )
                except Exception:
                    logger.exception("Could not roll back partially uploaded Qdrant points.")
            raise

    def _cleanup_stale_tail_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Delete leftover tail chunks when a re-ingested document shrinks in chunk count."""
        max_index_by_doc: dict[tuple[int | None, int], int] = {}
        for chunk in chunks:
            if chunk.document_id is not None:
                doc_key = (chunk.user_id, chunk.document_id)
                prev = max_index_by_doc.get(doc_key, -1)
                if chunk.chunk_index > prev:
                    max_index_by_doc[doc_key] = chunk.chunk_index
        #cleanup the stale chunks
        for (user_id, doc_id), max_idx in max_index_by_doc.items():
            self._with_retry(
                "cleanup_stale_chunks",
                lambda u=user_id, d=doc_id, m=max_idx: self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.FilterSelector(
                        filter=self._build_filter(
                            user_id=u,
                            document_id=d,
                            min_chunk_index=m + 1,
                        )
                    ),
                    wait=True,
                ),
            )
    #inserting chunks
    def insert_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Embed and upsert document chunks on Qdrant Cloud, cleaning up stale tails."""
        if not chunks:
            return

        if any(chunk.user_id is None for chunk in chunks):
            logger.warning(
                "Inserting chunks with user_id=None; they will be excluded from user-filtered searches."
            )

        points = [self._build_point(chunk) for chunk in chunks]
        self._upsert_in_batches(points)
        self._cleanup_stale_tail_chunks(chunks)
        logger.info("Inserted %d chunks into Qdrant Cloud.", len(points))
    #deleting chunks
    def delete_document(self, document_id: int, user_id: int | None = None) -> None:
        """Delete all stored chunks for a document (optionally scoped by user_id)."""
        point_filter = self._build_filter(user_id=user_id, document_id=document_id)
        self._with_retry(
            "delete_document",
            lambda: self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=point_filter),
                wait=True,
            ),
        )
        logger.info("Deleted Qdrant chunks for document_id=%s", document_id)
    #dense search
    def search_dense(
        self,
        query: str,
        user_id: int,
        limit: int = DENSE_TOP_K,
        document_id: int | None = None,
    ):
        """Run semantic dense vector search scoped to user_id (and optional document_id)."""
        return self._with_retry(
            "search_dense",
            lambda: self.client.query_points(
                collection_name=self.collection_name,
                query=models.Document(text=query, model=DENSE_EMBEDDING_MODEL),
                using="dense",
                query_filter=self._build_filter(user_id=user_id, document_id=document_id),
                limit=limit,
                with_payload=True,
            ).points,
        )
    #bm25 search
    def search_bm25(
        self,
        query: str,
        user_id: int,
        limit: int = SPARSE_TOP_K,
        document_id: int | None = None,
    ):
        """Run full-text BM25 keyword search scoped to user_id (and optional document_id)."""
        return self._with_retry(
            "search_bm25",
            lambda: self.client.query_points(
                collection_name=self.collection_name,
                query=models.TextQuery(text=query),
                using="text",
                query_filter=self._build_filter(user_id=user_id, document_id=document_id),
                limit=limit,
                with_payload=True,
            ).points,
        )
    #reranking
    def rerank(
        self,
        query: str,
        user_id: int,
        point_ids: Iterable[str],
        limit: int = RERANKER_TOP_K,
        document_id: int | None = None,
    ):
        """Rerank a candidate set of Qdrant point IDs using hosted ColBERT late interaction."""
        ids = list(point_ids)
        if not ids:
            return []

        point_filter = self._build_filter(user_id=user_id, document_id=document_id)
        point_filter.must.append(models.HasIdCondition(has_id=ids))
        return self._with_retry(
            "rerank",
            lambda: self.client.query_points(
                collection_name=self.collection_name,
                query=models.Document(text=query, model=COLBERT_MODEL_NAME),
                using="multi",
                query_filter=point_filter,
                limit=limit,
                with_payload=True,
            ).points,
        )

    def scroll_chunks(
        self,
        user_id: int,
        document_id: int | None = None,
        limit: int = 200,
    ) -> list[DocumentChunk]:
        """Fetch ordered chunks for a user or document without similarity ranking."""
        scroll_filter = self._build_filter(user_id=user_id, document_id=document_id)
        chunks: list[DocumentChunk] = []
        offset = None

        while len(chunks) < limit:
            batch_limit = min(100, limit - len(chunks))
            records, offset = self._with_retry(
                "scroll_chunks",
                lambda bl=batch_limit, off=offset: self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=scroll_filter,
                    limit=bl,
                    offset=off,
                    with_payload=True,
                ),
            )
            if not records:
                break
            for record in records:
                payload = record.payload or {}
                text = payload.get("text", "")
                if not text:
                    continue
                chunks.append(
                    DocumentChunk(
                        text=text,
                        page_number=payload.get("page_number", 0),
                        chunk_index=payload.get("chunk_index", 0),
                        source=payload.get("source", ""),
                        document_id=payload.get("document_id"),
                        user_id=payload.get("user_id"),
                        qdrant_id=str(record.id),
                    )
                )
            if offset is None:
                break

        chunks.sort(
            key=lambda chunk: (
                chunk.document_id if chunk.document_id is not None else 0,
                chunk.chunk_index,
            )
        )
        return chunks
