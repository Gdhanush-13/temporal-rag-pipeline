"""
Temporal Worker — entry-point for the RAG pipeline worker process.

Responsibilities
────────────────────────────────────────────────────────────────────────────
1. Load configuration from .env (OPENAI_API_KEY, MILVUS_*, TEMPORAL_*).
2. Connect to the Temporal server.
3. Ensure the Milvus collection exists (idempotent — safe to run multiple times).
4. Register the DocumentWorkflow and all four activities on the task queue.
5. Start the worker and block until interrupted (Ctrl-C / SIGTERM).

Asyncio concurrency model
────────────────────────────────────────────────────────────────────────────
The Temporal Python SDK Worker runs natively on an asyncio event loop.  When
the worker receives an Activity task from Temporal, it schedules the
corresponding coroutine on that same event loop.  Because our activities use
httpx.AsyncClient (fetch), asyncio.run_in_executor (parse / store), and
openai.AsyncOpenAI (embed), none of them block the event loop thread.

This means a *single worker process* can be executing dozens of in-flight
embedding API calls or Milvus writes simultaneously — far more efficient than
a thread-per-activity model where each blocking call would need its own thread.

The workflow itself also runs on the event loop; asyncio.gather() inside the
workflow schedules all embedding / store activity tasks at once and awaits
them collectively, minimising total wall-clock time proportional to network RTT
rather than N × RTT.
"""

import asyncio
import os
import sys

from dotenv import load_dotenv
from temporalio.client import Client
from temporalio.worker import Worker

from activities.fetch_activity import fetch_document
from activities.parse_activity import parse_document
from activities.embed_activity import generate_embedding
from activities.store_activity import store_chunk
from workflows.document_workflow import DocumentWorkflow
from milvus.schema import get_milvus_client, init_collection
from utils.logger import configure_logging, get_logger

# ── Bootstrap ────────────────────────────────────────────────────────────────

load_dotenv()
configure_logging(level=os.getenv("LOG_LEVEL", "INFO"))
logger = get_logger(__name__)


async def _ensure_milvus_ready() -> None:
    """Connect to Milvus and create the collection if it does not exist yet.

    This runs once at worker startup so activities never have to worry about
    schema initialisation — they can assume the collection is ready.
    """
    collection_name = os.getenv("MILVUS_COLLECTION_NAME", "document_chunks")
    logger.info(
        "Initialising Milvus collection '%s' (no-op if already exists)…",
        collection_name,
    )
    client = get_milvus_client()
    init_collection(client, collection_name, drop_existing=False)
    client.close()
    logger.info("Milvus is ready.")


async def main() -> None:
    temporal_host = os.getenv("TEMPORAL_HOST", "localhost")
    temporal_port = int(os.getenv("TEMPORAL_PORT", "7233"))
    temporal_address = f"{temporal_host}:{temporal_port}"
    task_queue = os.getenv("TEMPORAL_TASK_QUEUE", "rag-pipeline")

    logger.info("Connecting to Temporal at %s…", temporal_address)
    client = await Client.connect(temporal_address)
    logger.info("Connected to Temporal.")

    # Make sure Milvus schema is in place before we start accepting work
    await _ensure_milvus_ready()

    logger.info(
        "Starting worker on task queue '%s'…  (press Ctrl-C to stop)",
        task_queue,
    )

    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[DocumentWorkflow],
        activities=[
            fetch_document,
            parse_document,
            generate_embedding,
            store_chunk,
        ],
        # max_concurrent_activities controls how many activity coroutines may
        # run simultaneously on this worker.  The asyncio model means these are
        # truly concurrent (not just interleaved) for I/O-bound activities.
        max_concurrent_activities=20,
        # max_concurrent_workflow_tasks controls in-flight workflow coroutines.
        max_concurrent_workflow_tasks=10,
    ):
        logger.info("Worker is running and polling for tasks…")
        # Block until the process is interrupted.  The 'async with Worker'
        # context manager handles clean shutdown on exit.
        await asyncio.Event().wait()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Worker stopped by user (KeyboardInterrupt).")
        sys.exit(0)
