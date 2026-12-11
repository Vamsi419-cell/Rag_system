"""Document ingestion: parse, chunk, then let Qdrant Cloud embed and index."""

import logging
from pathlib import Path

from app.ingestion.chunking.base import BaseChunker
from app.ingestion.parser import DocumentParseError, DocumentParser
from app.observability.langfuse import collect_trace_summary, observe
from app.vectordb.qdrant import QdrantVectorDB

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Orchestrates document parsing, chunking, and Qdrant ingestion."""

    def __init__(
        self,
        chunker: BaseChunker,
        parser: DocumentParser | None = None,
        vector_db: QdrantVectorDB | None = None,
    ) -> None:
        self.parser = parser if parser is not None else DocumentParser()
        self.chunker = chunker
        self.vector_db = vector_db if vector_db is not None else QdrantVectorDB()

    def ingest(
        self,
        file_path: str,
        document_id: int | None = None,
        user_id: int | None = None,
        source_name: str | None = None,
    ) -> int:
        """Parse, chunk, tag, and index a document; return the number of indexed chunks."""
        display_name = source_name or Path(file_path).name
        file_ext = Path(source_name or file_path).suffix.lower()
        logger.info("Starting ingestion: %s (document_id=%s)", display_name, document_id)
        #initialization
        status = "error"
        chunk_count = 0
        #creating trace summary object
        with collect_trace_summary("rag.ingestion") as summary:
            root_span = None
            try:
                #creating root observation
                with observe(
                    "rag.ingestion",
                    metadata={"file_ext": file_ext, "document_id": document_id},
                ) as root_span:
                #creating parsing observation
                    with observe("rag.ingestion.parse", metadata={"file_ext": file_ext}) as parse_span:
                        pages = self.parser.parse(file_path)
                        if source_name:
                            # Workers download objects to random temp filenames; preserve the real upload name.
                            for page in pages:
                                page.source = source_name
                        parse_span.metadata["page_count"] = len(pages)

                    if not pages:
                        raise DocumentParseError(
                            f"No extractable text found in '{display_name}'. "
                            "The file may be empty or a scanned PDF without OCR."
                        )
                #creating chunking observation
                    with observe("rag.ingestion.chunk") as chunk_span:
                        chunks = self.chunker.chunk_document(pages)
                        chunk_span.metadata["chunk_count"] = len(chunks)

                    if not chunks:
                        raise DocumentParseError(
                            f"Chunker produced no chunks for '{display_name}'."
                        )

                    for chunk in chunks:
                        chunk.document_id = document_id
                        chunk.user_id = user_id
                        if source_name:
                            chunk.source = source_name
                    #creating observation for vector db
                    with observe(
                        "rag.ingestion.upsert",
                        metadata={"chunk_count": len(chunks)},
                    ):
                        self.vector_db.insert_chunks(chunks)

                    chunk_count = len(chunks)
                    status = "success"
                    root_span.metadata.update(
                        status=status,
                        page_count=len(pages),
                        chunk_count=chunk_count,
                    )
            finally:
                total_ms = root_span.duration_ms if root_span is not None else 0.0
                logger.info(
                    "TRACE rag.ingestion | document_id=%s status=%s total_ms=%.1f | stages=[%s]",
                    document_id,
                    status,
                    total_ms,
                    summary.format_stages(),
                )

        logger.info(
            "Ingestion complete: %s (document_id=%s, user_id=%s, chunks=%d)",
            display_name,
            document_id,
            user_id,
            chunk_count,
        )
        return chunk_count
