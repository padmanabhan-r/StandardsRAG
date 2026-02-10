"""
Cross-encoder reranking for retrieval results.
"""

from typing import List, Dict, Any, Optional
from sentence_transformers import CrossEncoder
from loguru import logger


class Reranker:
    """Cross-encoder based reranker for search results."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: Optional[str] = None,
    ):
        """
        Initialize reranker.

        Args:
            model_name: HuggingFace cross-encoder model
            device: Device to use (auto-detected if None)
        """
        self.model_name = model_name
        logger.info(f"Loading reranker model: {model_name}")

        self.model = CrossEncoder(model_name, device=device)
        logger.info(f"Reranker loaded (device={self.model.device})")

    def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rerank search results using cross-encoder.

        Args:
            query: Search query
            results: List of search results
            top_k: Number of results to return (None = all)

        Returns:
            Reranked results with updated scores
        """
        if not results:
            return []

        # Prepare query-document pairs
        pairs = [(query, result["text"]) for result in results]

        # Get reranking scores
        logger.debug(f"Reranking {len(pairs)} results")
        rerank_scores = self.model.predict(pairs)

        # Update scores
        reranked_results = []
        for result, score in zip(results, rerank_scores):
            reranked_result = result.copy()
            reranked_result["original_score"] = result["score"]
            reranked_result["score"] = float(score)
            reranked_results.append(reranked_result)

        # Sort by new scores
        reranked_results.sort(key=lambda x: x["score"], reverse=True)

        if top_k:
            reranked_results = reranked_results[:top_k]

        logger.info(f"Reranked {len(results)} → {len(reranked_results)} results")
        return reranked_results


# Singleton instance
_reranker: Optional[Reranker] = None


def get_reranker(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> Reranker:
    """
    Get or create reranker singleton.

    Args:
        model_name: HuggingFace model name

    Returns:
        Reranker instance
    """
    global _reranker

    if _reranker is None:
        _reranker = Reranker(model_name=model_name)

    return _reranker
