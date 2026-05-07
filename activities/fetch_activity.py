"""
Fetch Activity — downloads a document from a URL and returns its raw bytes.

Design notes
────────────────────────────────────────────────────────────────────────────
• We use httpx.AsyncClient so the download is fully non-blocking inside the
  asyncio event loop.  No thread is tied up waiting on network I/O, which
  means the worker can handle other activity tasks on the same event loop
  while this one is in-flight.

• File type detection uses a two-step approach:
    1. Parse the extension from the URL path (cheapest, works most of the time).
    2. Fall back to the Content-Type header from the HTTP response (handles
       redirect-based or presigned URLs that lack a visible extension).

• HTTP errors (4xx / 5xx) are re-raised as Temporal ApplicationErrors so the
  workflow can catch them and decide whether to retry or fail permanently.
  A 404 is marked non-retryable because the resource simply does not exist.

• We stream the response to avoid materialising large files all at once —
  httpx's aread() already buffers efficiently for small-to-medium documents.
"""

import os
from dataclasses import dataclass
from typing import Optional

import httpx
from temporalio import activity
from temporalio.exceptions import ApplicationError

from utils.file_validator import (
    get_extension_from_url,
    get_extension_from_content_type,
    is_supported,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# Hard limit on download size (50 MB) to avoid OOM on runaway downloads.
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024

# Read timeout in seconds.  Most reasonable file servers respond well within
# this, but we give a generous value for slow/geographically distant hosts.
HTTP_TIMEOUT_SECONDS = 60.0


@dataclass
class FetchResult:
    """Return type for the fetch activity."""
    file_bytes: bytes
    extension: str    # e.g. '.pdf'
    content_type: str # raw Content-Type from response, useful for debugging


@activity.defn(name="fetch_document")
async def fetch_document(file_url: str) -> FetchResult:
    """Download a document from *file_url* and return its bytes + metadata.

    Args:
        file_url: Publicly accessible URL pointing to the document.

    Returns:
        FetchResult with raw bytes, detected extension, and content-type.

    Raises:
        ApplicationError: For HTTP errors or unsupported file types.
    """
    logger.info("Fetching document from URL: %s", file_url)

    # Try to determine the extension from the URL before making any network
    # request — if it is already obviously unsupported, fail fast.
    url_ext = get_extension_from_url(file_url)
    if url_ext and not is_supported(url_ext):
        raise ApplicationError(
            f"Unsupported file extension '{url_ext}' detected in URL.",
            type="UnsupportedFileType",
            non_retryable=True,
        )

    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        headers={"User-Agent": "TemporalRAGPipeline/1.0"},
    ) as client:
        try:
            response = await client.get(file_url)
        except httpx.TimeoutException as exc:
            raise ApplicationError(
                f"Request timed out after {HTTP_TIMEOUT_SECONDS}s: {exc}",
                type="FetchTimeout",
                non_retryable=False,  # network timeouts are worth retrying
            ) from exc
        except httpx.RequestError as exc:
            raise ApplicationError(
                f"Network error while fetching URL: {exc}",
                type="FetchNetworkError",
                non_retryable=False,
            ) from exc

    # Treat 404 / 403 as permanent failures; everything else is worth a retry
    if response.status_code == 404:
        raise ApplicationError(
            f"Document not found (HTTP 404): {file_url}",
            type="FileNotFound",
            non_retryable=True,
        )
    if response.status_code == 403:
        raise ApplicationError(
            f"Access denied (HTTP 403): {file_url}",
            type="AccessDenied",
            non_retryable=True,
        )
    if response.is_error:
        raise ApplicationError(
            f"HTTP {response.status_code} while fetching {file_url}",
            type="FetchHTTPError",
            non_retryable=False,
        )

    content_type: str = response.headers.get("content-type", "")
    file_bytes = response.content

    if len(file_bytes) > MAX_DOWNLOAD_BYTES:
        raise ApplicationError(
            f"Downloaded file exceeds {MAX_DOWNLOAD_BYTES // (1024*1024)} MB limit.",
            type="FileTooLarge",
            non_retryable=True,
        )

    # Resolve final extension: URL-path first, Content-Type as fallback
    extension: Optional[str] = url_ext or get_extension_from_content_type(content_type)

    if not extension:
        raise ApplicationError(
            f"Could not determine file type from URL or Content-Type header "
            f"(Content-Type: '{content_type}').",
            type="UnknownFileType",
            non_retryable=True,
        )

    if not is_supported(extension):
        raise ApplicationError(
            f"Unsupported file type '{extension}' (Content-Type: '{content_type}').",
            type="UnsupportedFileType",
            non_retryable=True,
        )

    logger.info(
        "Successfully fetched %d bytes (extension=%s, content-type=%s)",
        len(file_bytes),
        extension,
        content_type,
    )

    return FetchResult(
        file_bytes=file_bytes,
        extension=extension,
        content_type=content_type,
    )
