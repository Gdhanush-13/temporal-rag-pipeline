"""
DocumentWorkflow — orchestrates the full document ingestion pipeline.

Execution flow
────────────────────────────────────────────────────────────────────────────
  1. Validate file extension (fast, in-workflow — no activity needed).
  2. fetch_document     → download raw bytes from the given URL.
  3. parse_document     → split bytes into ordered text chunks.
  4. generate_embedding → embed ALL chunks concurrently (asyncio.gather).
  5. store_chunk        → write ALL chunk+vector pairs to Milvus concurrently.
  6. Return a summary dict to the caller.

Concurrency model
────────────────────────────────────────────────────────────────────────────
Steps 4 and 5 are each fanned out via asyncio.gather(), which schedules all
activity tasks simultaneously.  Temporal schedules them on the task queue; the
worker's event loop dispatches them concurrently without blocking.  This is
the key efficiency win over a sequential for-loop: for a 50-chunk document,
embedding latency drops from ~50 × Tapi to ~1 × Tapi (assuming enough
concurrency allowance on the OpenAI side).

The same fan-out pattern applies to Milvus writes — all inserts are dispatched
in parallel so the total store time is bounded by the slowest single insert,
not by chunk_count × Tinsert.

Retry policies
────────────────────────────────────────────────────────────────────────────
Each activity has its own retry policy tuned to its failure characteristics:
• fetch    — 5 attempts, 5 s initial interval, exponential back-off.
• parse    — 3 attempts (parsing errors are usually deterministic).
• embed    — 8 attempts, longer back-off to weather OpenAI rate limits.
• store    — 5 attempts, short back-off for transient Milvus hiccups.

Non-retryable error types are declared per activity so Temporal can fail fast
on errors that will never resolve on their own (e.g. 404, bad API key).
"""

import asyncio
from dataclasses import dataclass
from datetime import timedelta
from typing import List

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError

# Import activities — NOTE: in Temporal Python SDK these are imported here
# only for type resolution / IDE support.  The actual binding happens at
# worker registration time.  We therefore use string-based activity names
# in execute_activity() calls to avoid importing heavy libraries into the
# workflow sandbox.
with workflow.unsafe.imports_not_sandboxed():
    from utils.file_validator import get_extension_from_url, validate_extension
    from utils.logger import get_logger

logger = get_logger(__name__)


# ── Input / Output dataclasses ──────────────────────────────────────────────

@dataclass
class WorkflowInput:
    """Parameters accepted by DocumentWorkflow.run()."""
    file_id: str   # Caller-provided unique identifier for the document
    file_url: str  # Publicly accessible URL of the document to ingest


@dataclass
class WorkflowResult:
    """Summary returned when the workflow completes successfully."""
    file_id: str
    file_url: str
    extension: str
    total_chunks: int
    message: str


# ── Retry policies ──────────────────────────────────────────────────────────

_FETCH_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=5),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(seconds=60),
    maximum_attempts=5,
    non_retryable_error_types=["FileNotFound", "AccessDenied", "UnsupportedFileType",
                                "UnknownFileType", "FileTooLarge"],
)

_PARSE_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=3),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(seconds=30),
    maximum_attempts=3,
    non_retryable_error_types=["EmptyDocument", "EmptyChunks"],
)

_EMBED_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=10),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(seconds=120),
    maximum_attempts=8,
    non_retryable_error_types=["AuthenticationError", "BadRequest", "EmptyChunk"],
)

_STORE_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=3),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(seconds=60),
    maximum_attempts=5,
)


# ── Workflow definition ─────────────────────────────────────────────────────

@workflow.defn(name="DocumentWorkflow")
class DocumentWorkflow:
    """End-to-end document ingestion workflow.

    Accepts a file ID and URL, downloads the document, parses it into chunks,
    generates embeddings for each chunk in parallel, and stores all chunks
    in Milvus — also in parallel.
    """

    @workflow.run
    async def run(self, params: WorkflowInput) -> WorkflowResult:
        workflow.logger.info(
            "Starting DocumentWorkflow: file_id=%s url=%s",
            params.file_id,
            params.file_url,
        )

        # ── Step 1: Validate file extension before any expensive I/O ────────
        extension = get_extension_from_url(params.file_url)
        if extension is None:
            # We cannot determine the type from the URL alone; let fetch try
            # via Content-Type.  The fetch activity raises a clear error if
            # it still cannot determine the type.
            workflow.logger.warning(
                "Could not determine extension from URL — will rely on "
                "Content-Type header detected during fetch."
            )
        else:
            try:
                validate_extension(extension)
            except ValueError as exc:
                raise ApplicationError(
                    str(exc),
                    type="UnsupportedFileType",
                    non_retryable=True,
                ) from exc

        # ── Step 2: Fetch document ───────────────────────────────────────────
        workflow.logger.info("Step 2/5 — Fetching document…")
        fetch_result = await workflow.execute_activity(
            "fetch_document",
            params.file_url,
            start_to_close_timeout=timedelta(minutes=5),
            retry_policy=_FETCH_RETRY,
        )
        # fetch_result is a dict when returned across the Temporal boundary
        detected_extension: str = fetch_result["extension"]
        file_bytes: bytes = fetch_result["file_bytes"]

        workflow.logger.info(
            "Fetch complete: extension=%s size=%d bytes",
            detected_extension,
            len(file_bytes),
        )

        # ── Step 3: Parse document ───────────────────────────────────────────
        workflow.logger.info("Step 3/5 — Parsing document…")
        parse_result = await workflow.execute_activity(
            "parse_document",
            args=[file_bytes, detected_extension],
            start_to_close_timeout=timedelta(minutes=10),
            retry_policy=_PARSE_RETRY,
        )
        chunks: List[str] = parse_result["chunks"]
        total_elements: int = parse_result["total_elements"]

        workflow.logger.info(
            "Parse complete: %d chunks from %d elements",
            len(chunks),
            total_elements,
        )

        # ── Step 4: Generate embeddings concurrently ─────────────────────────
        workflow.logger.info(
            "Step 4/5 — Generating embeddings for %d chunks (concurrent)…",
            len(chunks),
        )

        embed_tasks = [
            workflow.execute_activity(
                "generate_embedding",
                args=[chunk_text, chunk_idx],
                start_to_close_timeout=timedelta(minutes=3),
                retry_policy=_EMBED_RETRY,
            )
            for chunk_idx, chunk_text in enumerate(chunks)
        ]

        # asyncio.gather dispatches all embedding activities simultaneously.
        # The worker's event loop handles all the in-flight HTTP requests to
        # OpenAI without blocking — this is where asyncio pays off.
        embed_results = await asyncio.gather(*embed_tasks)

        workflow.logger.info(
            "Embedding complete for %d chunks", len(embed_results)
        )

        # ── Step 5: Store chunks + embeddings concurrently ───────────────────
        workflow.logger.info(
            "Step 5/5 — Storing %d chunks to Milvus (concurrent)…",
            len(chunks),
        )

        store_tasks = [
            workflow.execute_activity(
                "store_chunk",
                args=[
                    params.file_id,
                    result["chunk_index"],
                    chunks[result["chunk_index"]],
                    result["embedding"],
                ],
                start_to_close_timeout=timedelta(minutes=2),
                retry_policy=_STORE_RETRY,
            )
            for result in embed_results
        ]

        await asyncio.gather(*store_tasks)

        workflow.logger.info(
            "All %d chunks stored successfully for file_id=%s",
            len(chunks),
            params.file_id,
        )

        # ── Workflow complete ────────────────────────────────────────────────
        summary = WorkflowResult(
            file_id=params.file_id,
            file_url=params.file_url,
            extension=detected_extension,
            total_chunks=len(chunks),
            message=(
                f"Successfully ingested {len(chunks)} chunks from "
                f"{detected_extension} document (file_id={params.file_id})."
            ),
        )
        workflow.logger.info(summary.message)
        return summary
