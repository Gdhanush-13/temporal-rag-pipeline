"""
Milvus collection schema and initialisation helpers.

Schema design rationale
─────────────────────────────────────────────────────────────────────────────
• id            — auto-generated INT64 primary key; Milvus requires one.
• file_id       — VARCHAR(256): links every chunk back to the source document.
                  Indexed as a scalar field so we can filter by file during
                  retrieval without a full scan.
• chunk_index   — INT64: preserves the original ordering of chunks within a
                  document.  Useful for reconstructing context windows around
                  a retrieved chunk.
• chunk_text    — VARCHAR(65535): the raw text of the chunk.  Milvus does not
                  perform full-text search on this field; it is stored purely
                  for returning the source text alongside search results.
• embedding     — FLOAT_VECTOR(3072): the dense vector produced by
                  text-embedding-3-large.  3072 is the native output dimension
                  for that model; we do *not* reduce dimensionality so that we
                  preserve maximum retrieval quality.

Index strategy
─────────────────────────────────────────────────────────────────────────────
HNSW (Hierarchical Navigable Small World) is a graph-based ANN index.  It
offers excellent recall/latency trade-offs for medium-to-large collections and
does not require the collection to be loaded fully into GPU memory.  We use
cosine similarity (IP after normalisation) because OpenAI embeddings are
L2-normalised by default.
"""

import os
from typing import Optional

from pymilvus import (
    MilvusClient,
    CollectionSchema,
    FieldSchema,
    DataType,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# Embedding dimension produced by text-embedding-3-large
EMBEDDING_DIM = 3072

# HNSW build parameters — M controls graph connectivity (higher = better recall
# but more memory); ef_construction controls build-time search depth.
HNSW_INDEX_PARAMS = {
    "index_type": "HNSW",
    "metric_type": "COSINE",
    "params": {"M": 16, "efConstruction": 200},
}


def _build_schema() -> CollectionSchema:
    """Construct and return the Milvus CollectionSchema for document chunks."""
    fields = [
        FieldSchema(
            name="id",
            dtype=DataType.INT64,
            is_primary=True,
            auto_id=True,
            description="Auto-generated primary key",
        ),
        FieldSchema(
            name="file_id",
            dtype=DataType.VARCHAR,
            max_length=256,
            description="Source document identifier",
        ),
        FieldSchema(
            name="chunk_index",
            dtype=DataType.INT64,
            description="Position of this chunk within the source document",
        ),
        FieldSchema(
            name="chunk_text",
            dtype=DataType.VARCHAR,
            max_length=65_535,
            description="Original text content of the chunk",
        ),
        FieldSchema(
            name="embedding",
            dtype=DataType.FLOAT_VECTOR,
            dim=EMBEDDING_DIM,
            description="Dense vector from text-embedding-3-large",
        ),
    ]
    return CollectionSchema(
        fields=fields,
        description="Document chunks with embeddings for RAG retrieval",
        enable_dynamic_field=False,
    )


def init_collection(
    client: MilvusClient,
    collection_name: str,
    drop_existing: bool = False,
) -> None:
    """Ensure the target collection exists with the correct schema and index.

    Args:
        client:          An already-connected MilvusClient instance.
        collection_name: Name of the collection to create or verify.
        drop_existing:   If True, drop and recreate the collection.  Useful
                         during development; never set True in production.
    """
    existing = client.list_collections()

    if collection_name in existing:
        if drop_existing:
            logger.warning(
                "drop_existing=True — dropping collection '%s'", collection_name
            )
            client.drop_collection(collection_name)
        else:
            logger.info(
                "Collection '%s' already exists — skipping creation", collection_name
            )
            return

    logger.info("Creating Milvus collection '%s'", collection_name)
    schema = _build_schema()

    client.create_collection(
        collection_name=collection_name,
        schema=schema,
    )

    # Create HNSW index on the embedding field
    client.create_index(
        collection_name=collection_name,
        field_name="embedding",
        index_params=HNSW_INDEX_PARAMS,
    )

    # Load the collection into memory so it is immediately queryable
    client.load_collection(collection_name=collection_name)

    logger.info(
        "Collection '%s' created with HNSW index (dim=%d, metric=COSINE)",
        collection_name,
        EMBEDDING_DIM,
    )


def get_milvus_client(
    host: Optional[str] = None,
    port: Optional[int] = None,
) -> MilvusClient:
    """Create and return a connected MilvusClient.

    Reads MILVUS_HOST / MILVUS_PORT from the environment if not provided
    explicitly.  The URI format used here (host:port) is the simplest way to
    connect to a standalone Milvus instance without a proxy.
    """
    host = host or os.getenv("MILVUS_HOST", "localhost")
    port = port or int(os.getenv("MILVUS_PORT", "19530"))
    uri = f"http://{host}:{port}"

    logger.debug("Connecting to Milvus at %s", uri)
    return MilvusClient(uri=uri)
