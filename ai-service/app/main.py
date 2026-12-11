
import asyncio
import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config.logging import setup_logging
from app.config.settings import ENABLE_EMBEDDED_WORKERS
from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.workers.ingestion_worker import run_ingestion_worker
from app.workers.deletion_worker import run_deletion_worker
from app.observability.langfuse import flush as flush_langfuse


# Initialize logging before anything else.
setup_logging()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start optional embedded background workers alongside the API."""
    stop_event = threading.Event()
    worker_tasks: list[asyncio.Task[None]] = []

    if ENABLE_EMBEDDED_WORKERS:
        logger.info("Starting RAG AI Service embedded Redis workers.")
        worker_tasks = [
            asyncio.create_task(asyncio.to_thread(run_ingestion_worker, stop_event)),
            asyncio.create_task(asyncio.to_thread(run_deletion_worker, stop_event)),
        ]
    else:
        logger.info("Embedded Redis workers disabled (ENABLE_EMBEDDED_WORKERS=false).")

    try:
        yield
    finally:
        if worker_tasks:
            logger.info("Stopping RAG AI Service embedded workers.")
            # Workers poll Redis with a finite timeout and then observe this signal.
            stop_event.set()
            await asyncio.gather(*worker_tasks, return_exceptions=True)
        flush_langfuse()


app = FastAPI(
    title="RAG AI Service",
    version="1.0.0",
    description="Retrieval-Augmented Generation API",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(chat_router)
