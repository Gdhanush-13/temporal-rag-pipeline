"""
File type validation helpers.

Keeping validation logic here (rather than inline in the workflow) makes it
easy to unit-test and to extend the supported-type list without touching
workflow code.
"""

import os
from typing import Optional

# The pipeline supports these extensions.  Keys are canonical lowercase
# extensions; values are the MIME types we accept in Content-Type headers.
SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf":  "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".doc":  "application/msword",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls":  "application/vnd.ms-excel",
}


def get_extension_from_url(url: str) -> Optional[str]:
    """Extract the file extension from a URL path component.

    Returns the lowercase extension (e.g. '.pdf') or None if there is no
    recognisable extension in the URL.
    """
    # Strip query-string and fragment before inspecting the path
    path = url.split("?")[0].split("#")[0]
    _, ext = os.path.splitext(path)
    return ext.lower() if ext else None


def get_extension_from_content_type(content_type: str) -> Optional[str]:
    """Map a Content-Type header value back to a file extension.

    Useful when the URL itself has no extension (e.g. a signed S3 URL or a
    redirect-based download endpoint).
    """
    # Strip parameters like '; charset=utf-8'
    mime = content_type.split(";")[0].strip().lower()
    for ext, known_mime in SUPPORTED_EXTENSIONS.items():
        if mime == known_mime.lower():
            return ext
    return None


def is_supported(extension: str) -> bool:
    """Return True if the extension (with or without leading dot) is supported."""
    if not extension.startswith("."):
        extension = f".{extension}"
    return extension.lower() in SUPPORTED_EXTENSIONS


def validate_extension(extension: str) -> None:
    """Raise ValueError if the extension is not in SUPPORTED_EXTENSIONS.

    The workflow calls this to produce a clean ApplicationError before any
    expensive I/O begins.
    """
    if not is_supported(extension):
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS.keys()))
        raise ValueError(
            f"Unsupported file type '{extension}'. "
            f"Supported types are: {supported}."
        )
