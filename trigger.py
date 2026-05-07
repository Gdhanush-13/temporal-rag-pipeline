"""
Workflow trigger — CLI script for submitting a DocumentWorkflow run.

Usage
────────────────────────────────────────────────────────────────────────────
    python trigger.py --file-id "my-doc-001" --file-url "https://example.com/sample.pdf"

The script connects to the Temporal server, starts the workflow, waits for it
to complete (or fail), and prints a clear summary.  Exit code is 0 on success
and 1 on failure, making it safe to use in CI pipelines.
"""

import argparse
import asyncio
import os
import sys
import uuid

from dotenv import load_dotenv
from temporalio.client import Client, WorkflowFailureError
from temporalio.exceptions import ApplicationError

from workflows.document_workflow import DocumentWorkflow, WorkflowInput
from utils.logger import configure_logging, get_logger

load_dotenv()
configure_logging(level=os.getenv("LOG_LEVEL", "INFO"))
logger = get_logger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="trigger.py",
        description="Trigger the Temporal RAG ingestion pipeline for a document.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python trigger.py --file-id doc-001 --file-url https://arxiv.org/pdf/1706.03762
  python trigger.py --file-id inv-q4 --file-url https://example.com/report.docx
        """,
    )
    parser.add_argument(
        "--file-id",
        required=True,
        help="Unique identifier for this document (used as a key in Milvus).",
    )
    parser.add_argument(
        "--file-url",
        required=True,
        help="Publicly accessible URL of the document to ingest.",
    )
    parser.add_argument(
        "--task-queue",
        default=os.getenv("TEMPORAL_TASK_QUEUE", "rag-pipeline"),
        help="Temporal task queue name (default: rag-pipeline).",
    )
    parser.add_argument(
        "--workflow-id",
        default=None,
        help=(
            "Optional explicit Temporal workflow ID.  "
            "Defaults to 'rag-{file_id}-{uuid4_short}'."
        ),
    )
    return parser.parse_args()


async def run(args: argparse.Namespace) -> int:
    """Connect to Temporal, submit the workflow, and wait for the result.

    Returns 0 on success, 1 on failure.
    """
    temporal_host = os.getenv("TEMPORAL_HOST", "localhost")
    temporal_port = int(os.getenv("TEMPORAL_PORT", "7233"))
    temporal_address = f"{temporal_host}:{temporal_port}"

    logger.info("Connecting to Temporal at %s…", temporal_address)
    client = await Client.connect(temporal_address)

    workflow_id = args.workflow_id or (
        f"rag-{args.file_id}-{str(uuid.uuid4())[:8]}"
    )

    params = WorkflowInput(
        file_id=args.file_id,
        file_url=args.file_url,
    )

    print(f"\n{'─' * 60}")
    print(f"  Triggering DocumentWorkflow")
    print(f"  Workflow ID : {workflow_id}")
    print(f"  File ID     : {args.file_id}")
    print(f"  File URL    : {args.file_url}")
    print(f"  Task Queue  : {args.task_queue}")
    print(f"{'─' * 60}\n")

    logger.info("Starting workflow '%s'…", workflow_id)

    try:
        result = await client.execute_workflow(
            DocumentWorkflow.run,
            params,
            id=workflow_id,
            task_queue=args.task_queue,
        )

        print(f"\n{'═' * 60}")
        print("  ✓  Workflow completed successfully!")
        print(f"{'═' * 60}")
        print(f"  File ID     : {result['file_id']}")
        print(f"  Extension   : {result['extension']}")
        print(f"  Chunks      : {result['total_chunks']}")
        print(f"  Message     : {result['message']}")
        print(f"{'═' * 60}\n")

        logger.info(
            "Workflow '%s' completed — %d chunks ingested.",
            workflow_id,
            result["total_chunks"],
        )
        return 0

    except WorkflowFailureError as exc:
        # Temporal wraps the original error; unwrap it for a cleaner message.
        cause = exc.__cause__
        error_type = getattr(cause, "type", "Unknown")
        error_msg = str(cause) if cause else str(exc)

        print(f"\n{'═' * 60}")
        print("  ✗  Workflow FAILED")
        print(f"{'═' * 60}")
        print(f"  Workflow ID : {workflow_id}")
        print(f"  Error Type  : {error_type}")
        print(f"  Message     : {error_msg}")
        print(f"{'═' * 60}\n")

        logger.error(
            "Workflow '%s' failed [%s]: %s",
            workflow_id,
            error_type,
            error_msg,
        )
        return 1

    except Exception as exc:
        print(f"\n  ✗  Unexpected error: {exc}\n")
        logger.exception("Unexpected error triggering workflow '%s'", workflow_id)
        return 1


def main() -> None:
    args = _parse_args()
    exit_code = asyncio.run(run(args))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
