"""
Embed Activity — generates a dense vector embedding for a single text chunk.

Design notes
────────────────────────────────────────────────────────────────────────────
• We use openai.AsyncOpenAI so the API call is truly non-blocking.  Many
  chunks are embedded concurrently (via asyncio.gather in the workflow), which
  means a single worker process can keep dozens of in-flight HTTP requests to
  OpenAI without spawning any additional threads.

• Rate-limit handling (application-level):
  Temporal will retry the whole activity on failure, but an OpenAI 429
  (RateLimitError) needs exponential back-off *before* the retry so we do
  not burn through our retry budget instantly.  We use tenacity to add a
  jittered exponential back-off around the OpenAI call itself.  The tenacity
  retry is intentionally short (max 3 attempts with up to 60 s total) — if it
  still fails, we let the exception propagate and Temporal's activity retry
  policy takes over with its own schedule.

• The embedding vector dimension for text-embedding-3-large is 3072.  We do
  not request a reduced dimensionality so the Milvus schema stays simple and
  retrieval quality is maximised.
"""

import os
import asyncio
from dataclasses import dataclass
from typing import List

import openai
from openai import AsyncOpenAI, RateLimitError, APIStatusError, APIConnectionError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential_jitter,
    retry_if_exception_type,
    before_sleep_log,
)
from temporalio import activity
from temporalio.exceptions import ApplicationError

from utils.logger import get_logger

logger = get_logger(__name__)

OPENAI_EMBEDDING_MODEL = "text-embedding-3-large"

# We build a module-level client so it is reused across activity invocations
# in the same worker process (shared connection pool).
_openai_client: AsyncOpenAI | None = None


def _get_openai_client() -> AsyncOpenAI:
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable is not set. "
                "Add it to your .env file."
            )
        _openai_client = AsyncOpenAI(api_key=api_key)
    return _openai_client


@dataclass
class EmbedResult:
    """Return type for the embed activity."""
    chunk_index: int
    embedding: List[float]


# tenacity decorator for application-level rate-limit back-off.
# This runs *inside* the activity, so it burns retries on the OpenAI side
# before the activity itself is considered failed by Temporal.
_retry_on_rate_limit = retry(
    retry=retry_if_exception_type(RateLimitError),
    wait=wait_exponential_jitter(initial=2, max=60, jitter=5),
    stop=stop_after_attempt(4),
    before_sleep=before_sleep_log(logger, 30),  # log.WARNING level = 30
    reraise=True,
)


async def _call_embeddings_api(text: str) -> List[float]:
    """Thin wrapper around the OpenAI embeddings endpoint with tenacity retry."""
    client = _get_openai_client()

    @_retry_on_rate_limit
    async def _inner():
        response = await client.embeddings.create(
            model=OPENAI_EMBEDDING_MODEL,
            input=text,
        )
        return response.data[0].embedding

    return await _inner()


@activity.defn(name="generate_embedding")
async def generate_embedding(chunk_text: str, chunk_index: int) -> EmbedResult:
    """Generate an embedding vector for *chunk_text* using OpenAI.

    Args:
        chunk_text:  The raw text of the chunk to embed.
        chunk_index: The position of this chunk in the document (for logging).

    Returns:
        EmbedResult with the chunk_index and embedding vector.

    Raises:
        ApplicationError: For non-retryable API errors (e.g. invalid key,
                          malformed input) or if the text is empty.
    """
    if not chunk_text or not chunk_text.strip():
        raise ApplicationError(
            f"chunk_index={chunk_index}: received empty text, cannot embed.",
            type="EmptyChunk",
            non_retryable=True,
        )

    logger.info(
        "Generating embedding for chunk_index=%d (%d chars)",
        chunk_index,
        len(chunk_text),
    )

    try:
        embedding = await _call_embeddings_api(chunk_text)
    except RateLimitError as exc:
        # After tenacity gives up, surface as a retryable Temporal error.
        raise ApplicationError(
            f"OpenAI rate limit exceeded after back-off retries: {exc}",
            type="RateLimitExceeded",
            non_retryable=False,
        ) from exc
    except openai.AuthenticationError as exc:
        raise ApplicationError(
            f"OpenAI authentication failed — check OPENAI_API_KEY: {exc}",
            type="AuthenticationError",
            non_retryable=True,
        ) from exc
    except openai.BadRequestError as exc:
        raise ApplicationError(
            f"OpenAI rejected the request (bad input?): {exc}",
            type="BadRequest",
            non_retryable=True,
        ) from exc
    except (APIStatusError, APIConnectionError) as exc:
        # Transient server-side or network error — let Temporal retry
        raise ApplicationError(
            f"OpenAI API error: {exc}",
            type="OpenAIAPIError",
            non_retryable=False,
        ) from exc

    logger.debug(
        "Embedding generated for chunk_index=%d (dim=%d)",
        chunk_index,
        len(embedding),
    )

    return EmbedResult(chunk_index=chunk_index, embedding=embedding)
