"""
Parse Activity — converts raw document bytes into text chunks.

Design notes
────────────────────────────────────────────────────────────────────────────
• unstructured's partition() family of functions understand a wide variety of
  document formats (PDF, DOCX, XLSX, …) and return a list of Element objects
  each tagged with semantic type (Title, NarrativeText, Table, etc.).

• We write the bytes to a NamedTemporaryFile before calling partition().
  unstructured infers the parser from the file extension, so we must preserve
  it in the temp-file name.  The file is deleted in a finally block.

• Chunking strategy:
    - We concatenate consecutive elements until we would exceed MAX_CHUNK_SIZE
      characters, then start a new chunk.  This keeps chunks semantically
      coherent (we never split in the middle of a sentence from a single
      element) while honouring the embedding model's effective context length.
    - Title elements act as natural boundaries — a new title always starts a
      fresh chunk so that headings are never orphaned at the tail of a chunk.
    - We strip leading/trailing whitespace and skip blank elements so the
      embedding model does not waste tokens on empty strings.

• partition() is a CPU+I/O-bound call that can take a few seconds on large
  PDFs.  Running it inside a Temporal activity (which executes in a thread pool
  by default for sync activities, or directly on the event loop for async ones)
  is the right pattern.  Since partition() has no async API, we off-load it to
  an executor to avoid blocking the event loop.
"""

import asyncio
import os
import tempfile
from dataclasses import dataclass, field
from typing import List

from temporalio import activity
from temporalio.exceptions import ApplicationError

from utils.logger import get_logger

logger = get_logger(__name__)

MAX_CHUNK_SIZE: int = int(os.getenv("MAX_CHUNK_SIZE", "1000"))

# Element types that act as hard chunk boundaries (a new title = new chunk)
_BOUNDARY_TYPES = {"Title", "Header"}


@dataclass
class ParseResult:
    """Return type for the parse activity."""
    chunks: List[str]          # ordered list of text chunks
    total_elements: int        # raw element count before chunking (for logging)


def _partition_bytes(file_bytes: bytes, extension: str) -> list:
    """Call unstructured.partition() on *file_bytes* saved to a temp file.

    We defer the import to here so that an import error surfaces clearly as a
    parse failure rather than an obscure worker startup crash.
    """
    try:
        from unstructured.partition.auto import partition
    except ImportError as exc:
        raise RuntimeError(
            "unstructured library is not installed or not importable. "
            "Run: pip install unstructured[all-docs]"
        ) from exc

    # extension already has a leading dot (e.g. '.pdf')
    suffix = extension if extension.startswith(".") else f".{extension}"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name
        tmp.write(file_bytes)

    try:
        elements = partition(filename=tmp_path)
    finally:
        os.unlink(tmp_path)

    return elements


def _chunk_elements(elements: list, max_chunk_size: int) -> List[str]:
    """Combine unstructured elements into bounded text chunks.

    Rules:
    1. Title/Header elements start a new chunk regardless of current size.
    2. Any element that would push the current chunk past max_chunk_size
       triggers a flush, then the element starts the next chunk.
    3. Elements longer than max_chunk_size are included as their own chunk
       (we never truncate content).
    """
    chunks: List[str] = []
    current_parts: List[str] = []
    current_size: int = 0

    def flush():
        nonlocal current_parts, current_size
        if current_parts:
            chunks.append(" ".join(current_parts).strip())
        current_parts = []
        current_size = 0

    for element in elements:
        text = str(element).strip()
        if not text:
            continue

        element_type = type(element).__name__

        # Hard boundary: heading elements always start a fresh chunk
        if element_type in _BOUNDARY_TYPES and current_parts:
            flush()

        # If adding this element would bust the limit, flush first
        if current_parts and (current_size + len(text) + 1) > max_chunk_size:
            flush()

        current_parts.append(text)
        current_size += len(text) + 1  # +1 for the space separator

    flush()  # emit the final in-progress chunk
    return [c for c in chunks if c]  # paranoid: filter any empty strings


@activity.defn(name="parse_document")
async def parse_document(file_bytes: bytes, extension: str) -> ParseResult:
    """Parse *file_bytes* into text chunks using unstructured.

    The heavy CPU/I/O work is off-loaded to a thread pool executor so that the
    asyncio event loop remains free to handle heartbeats and other tasks while
    parsing is in progress.

    Args:
        file_bytes: Raw bytes of the downloaded document.
        extension:  File extension (e.g. '.pdf') used to select the right parser.

    Returns:
        ParseResult containing ordered text chunks.

    Raises:
        ApplicationError: For parsing failures or empty documents.
    """
    logger.info(
        "Parsing document (extension=%s, size=%d bytes)",
        extension,
        len(file_bytes),
    )

    loop = asyncio.get_event_loop()

    try:
        # partition() is synchronous and CPU-bound; run it in an executor so
        # we do not block the event loop (which would stall Temporal heartbeats
        # and prevent other coroutines from making progress).
        elements = await loop.run_in_executor(
            None,  # use the default ThreadPoolExecutor
            _partition_bytes,
            file_bytes,
            extension,
        )
    except Exception as exc:
        raise ApplicationError(
            f"Document parsing failed: {exc}",
            type="ParseError",
            non_retryable=False,  # transient issues (e.g. libmagic) may resolve on retry
        ) from exc

    if not elements:
        raise ApplicationError(
            "unstructured returned no elements — document may be empty or corrupt.",
            type="EmptyDocument",
            non_retryable=True,
        )

    logger.info("Extracted %d raw elements; chunking now…", len(elements))

    chunks = _chunk_elements(elements, max_chunk_size=MAX_CHUNK_SIZE)

    if not chunks:
        raise ApplicationError(
            "Chunking produced zero text chunks from the parsed elements.",
            type="EmptyChunks",
            non_retryable=True,
        )

    logger.info(
        "Produced %d chunks from %d elements (max_chunk_size=%d)",
        len(chunks),
        len(elements),
        MAX_CHUNK_SIZE,
    )

    return ParseResult(chunks=chunks, total_elements=len(elements))
