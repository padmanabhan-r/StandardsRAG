"""
Metrics tracking for StandardsRAG operations.
Custom @track decorators for non-LLM operations.
"""

import time
from typing import Dict, Any, Optional
from functools import wraps
from loguru import logger

try:
    from opik import track
    OPIK_AVAILABLE = True
except ImportError:
    OPIK_AVAILABLE = False

    # No-op decorator
    def track(*args, **kwargs):
        def decorator(func):
            return func
        return decorator if not args else decorator(args[0])


def track_ingestion_metrics(
    name: str = "pdf_ingestion",
    tags: Optional[list] = None,
):
    """
    Track PDF ingestion operations.

    Usage:
        @track_ingestion_metrics(name="process_pdf", tags=["phase-1", "ingestion"])
        def process_pdf(pdf_path):
            ...
    """
    default_tags = ["standardsrag", "ingestion", "phase-1"]
    if tags:
        default_tags.extend(tags)

    return track(name=name, tags=default_tags)


def track_embedding_metrics(
    name: str = "generate_embeddings",
    tags: Optional[list] = None,
):
    """
    Track embedding generation operations.

    Usage:
        @track_embedding_metrics(name="embed_batch", tags=["phase-2", "embeddings"])
        def embed_batch(texts):
            ...
    """
    default_tags = ["standardsrag", "embeddings", "phase-2"]
    if tags:
        default_tags.extend(tags)

    return track(name=name, tags=default_tags)


def track_retrieval_metrics(
    name: str = "hybrid_retrieval",
    tags: Optional[list] = None,
):
    """
    Track retrieval operations.

    Usage:
        @track_retrieval_metrics(name="search", tags=["phase-3", "retrieval"])
        def retrieve(query):
            ...
    """
    default_tags = ["standardsrag", "retrieval", "phase-3"]
    if tags:
        default_tags.extend(tags)

    return track(name=name, tags=default_tags)


def track_cost_metrics(operation: str, usage: Dict[str, int]) -> Dict[str, Any]:
    """
    Calculate and track cost metrics for LLM operations.

    Args:
        operation: Operation name (e.g., "generation", "reranking")
        usage: Token usage dictionary (input_tokens, output_tokens)

    Returns:
        Cost metrics dictionary
    """
    # Claude Sonnet 4.5 pricing (as of Jan 2025)
    PRICING = {
        "claude-sonnet-4-5-20250929": {
            "input": 3.00 / 1_000_000,   # $3 per million input tokens
            "output": 15.00 / 1_000_000  # $15 per million output tokens
        }
    }

    model = "claude-sonnet-4-5-20250929"  # Default model
    rates = PRICING.get(model, PRICING["claude-sonnet-4-5-20250929"])

    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)

    input_cost = input_tokens * rates["input"]
    output_cost = output_tokens * rates["output"]
    total_cost = input_cost + output_cost

    metrics = {
        "operation": operation,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_cost_usd": round(input_cost, 6),
        "output_cost_usd": round(output_cost, 6),
        "total_cost_usd": round(total_cost, 6),
    }

    logger.info(
        f"Cost metrics for {operation}: "
        f"{input_tokens} input + {output_tokens} output tokens = ${total_cost:.6f}"
    )

    return metrics


def measure_latency(func):
    """
    Decorator to measure and log function latency.

    Usage:
        @measure_latency
        def slow_function():
            ...
    """
    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        latency_ms = (time.time() - start_time) * 1000

        logger.debug(f"{func.__name__} latency: {latency_ms:.2f} ms")
        return result

    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        start_time = time.time()
        result = await func(*args, **kwargs)
        latency_ms = (time.time() - start_time) * 1000

        logger.debug(f"{func.__name__} latency: {latency_ms:.2f} ms")
        return result

    # Return appropriate wrapper based on function type
    import asyncio
    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    else:
        return sync_wrapper
