
import logging
import threading

from fastapi import APIRouter, HTTPException

from app.models.request import ChatRequest
from app.models.response import ChatResponse
from app.generation.rag_pipeline import RAGPipeline


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Chat"])

# Load the RAG pipeline once per worker under a lock so cold-start spikes don't race.
_pipeline: RAGPipeline | None = None
_pipeline_lock = threading.Lock()


def _get_pipeline() -> RAGPipeline:
    """Lazy-initialize and return the thread-safe singleton RAG pipeline."""
    global _pipeline

    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                logger.info("Initializing RAG pipeline (first request)...")
                _pipeline = RAGPipeline()
                logger.info("RAG pipeline ready.")

    return _pipeline


@router.post("/query", response_model=ChatResponse)
def query(request: ChatRequest) -> ChatResponse:
    """
    Receive a query from the Spring Boot backend
    and return a RAG-generated answer with its sources.
    """

    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty.",
        )

    try:
        pipeline = _get_pipeline()

        result = pipeline.answer_question(
            query=request.query,
            user_id=request.userId,
            document_id=request.documentId,
            session_id=request.sessionId,
        )

        response = ChatResponse(
            answer=result["answer"],
            sessionId=request.sessionId,
            sources=result.get("sources", []),
        )
        logger.info(
            "Returning /query response for session_id=%s with %d sources.",
            request.sessionId,
            len(response.sources),
        )
        return response

    except Exception as e:
        logger.exception("Error processing query")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate answer: {e}",
        ) from e
