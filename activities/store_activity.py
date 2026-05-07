"""
Store Activity — persists a document chunk and its embedding into Milvus.

Design notes
────────────────────────────────────────────────────────────────────────────
• We open a fresh MilvusClient connection per activity invocation rather than
  keeping a long-lived module-level client.  This is intentional: Temporal
  activities run in the worker's event loop and may be retried on different
  worker instances.  A fresh connection eliminates stale-connection surprises
  at the cost of a small per-invocation overhead, which is negligible compared
  to the embedding API call that precedes this step.

  If throughput ever becomes a concern here, a connection pool (e.g. managed
  via a context variable set during worker startup) would be the right upgrade.

• pymilvus MilvusClient.insert() is synchronous.  We run it in an executor
  to avoid blocking the event loop, consistent with how we handle partition()
  in the parse activity.

• The collection is expected to exist by the time this activity runs.  The
  worker.py startup code calls milvus.schema.init_collection() to create it
  if absent, so activities never need to handle the "collection missing" case.
"""

import asyncio
import os
from typing import List

from pymilvus import MilvusClient, exceptions as milvus_exc
from temporalio import activity
from temporalio.exceptions import ApplicationError

from utils.logger import get_logger

logger = get_logger(__name__)


def _sync_insert(
    uri: str,
    collection_name: str,
    file_id: str,
    chunk_index: int,
    chunk_text: str,
    embedding: List[float],
) -> None:
    """Perform the synchronous Milvus insert.

    Factored out so it can be called via run_in_executor without
    capturing the activity's coroutine frame in the closure.
    """
    client = MilvusClient(uri=uri)
    try:
        client.insert(
            collection_name=collection_name,
            data=[
                {
                    "file_id": file_id,
                    "chunk_index": chunk_index,
                    "chunk_text": chunk_text,
                    "embedding": embedding,
                }
            ],
        )
    finally:
        client.close()


@activity.defn(name="store_chunk")
async def store_chunk(
    file_id: str,
    chunk_index: int,
    chunk_text: str,
    embedding: List[float],
) -> None:
    """Insert a single chunk and its embedding vector into Milvus.

    Args:
        file_id:      Source document identifier (links rows to a document).
        chunk_index:  Position of the chunk within its document.
        chunk_text:   Raw text content of the chunk.
        embedding:    Float vector produced by the embed activity.

    Raises:
        ApplicationError: For Milvus connection or write failures.
    """
    collection_name = os.getenv("MILVUS_COLLECTION_NAME", "document_chunks")
    host = os.getenv("MILVUS_HOST", "localhost")
    port = os.getenv("MILVUS_PORT", "19530")
    uri = f"http://{host}:{port}"

    logger.info(
        "Storing chunk file_id=%s chunk_index=%d (%d chars, dim=%d) → %s",
        file_id,
        chunk_index,
        len(chunk_text),
        len(embedding),
        collection_name,
    )

    loop = asyncio.get_event_loop()

    try:
        await loop.run_in_executor(
            None,
            _sync_insert,
            uri,
            collection_name,
            file_id,
            chunk_index,
            chunk_text,
            embedding,
        )
    except milvus_exc.MilvusException as exc:
        # MilvusException covers both connection and write errors.
        # We treat them as retryable — a brief service hiccup should resolve.
        raise ApplicationError(
            f"Milvus write failed for file_id={file_id} chunk_index={chunk_index}: {exc}",
            type="MilvusWriteError",
            non_retryable=False,
        ) from exc
    except Exception as exc:
        raise ApplicationError(
            f"Unexpected error storing chunk: {exc}",
            type="StoreUnexpectedError",
            non_retryable=False,
        ) from exc

    logger.info(
        "Chunk stored successfully: file_id=%s chunk_index=%d",
        file_id,
        chunk_index,
    )
