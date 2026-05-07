"""
Structured logging setup for the RAG pipeline.

We keep stdlib logging as the engine — no heavy third-party dependency — but
configure it with a consistent format that includes timestamps, log level, the
logger name, and the message.  Every module in the pipeline calls get_logger()
rather than logging.getLogger() directly so the format is always applied.
"""

import logging
import sys
from typing import Optional


_LOG_FORMAT = "%(asctime)s  %(levelname)-8s  %(name)s  —  %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Track whether basicConfig has already been called; calling it twice in the
# same process is a no-op in Python, but being explicit avoids confusion.
_configured = False


def configure_logging(level: str = "INFO") -> None:
    """Apply pipeline-wide logging configuration.

    Call this once at process entry-points (worker.py, trigger.py).  Subsequent
    calls from library code will be silently ignored because _configured guards
    against double-setup.
    """
    global _configured
    if _configured:
        return

    numeric_level = getattr(logging, level.upper(), logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))

    logging.basicConfig(
        level=numeric_level,
        handlers=[handler],
    )

    # Quiet down noisy third-party libraries that tend to flood DEBUG output
    for noisy_lib in ("httpx", "httpcore", "urllib3", "pymilvus", "grpc"):
        logging.getLogger(noisy_lib).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a named logger, ensuring the pipeline format is configured.

    If configure_logging() has not yet been called (e.g. when importing a
    module in isolation during tests), we do a default INFO-level setup so
    that log messages are never silently swallowed.
    """
    configure_logging()
    return logging.getLogger(name or __name__)
