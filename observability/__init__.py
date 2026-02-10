"""
Observability Layer - Opik Integration
Comprehensive tracing and monitoring for StandardsRAG.
"""

from .opik_config import (
    configure_opik,
    get_opik_client,
    update_current_trace,
    track_anthropic_call,
)
from .metrics import (
    track_ingestion_metrics,
    track_embedding_metrics,
    track_retrieval_metrics,
    track_cost_metrics,
    measure_latency,
)

__all__ = [
    "configure_opik",
    "get_opik_client",
    "update_current_trace",
    "track_anthropic_call",
    "track_ingestion_metrics",
    "track_embedding_metrics",
    "track_retrieval_metrics",
    "track_cost_metrics",
    "measure_latency",
]
