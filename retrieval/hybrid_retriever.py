"""
Hybrid retrieval combining vector search, BM25, and reranking.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
from loguru import logger

from storage import VectorStore, DocumentStore, get_embedding_generator
from .bm25_search import BM25Search
from .reranker import get_reranker


class HybridRetriever:
    """
    Hybrid retrieval pipeline with quality gates.

    Combines:
    1. Vector search (semantic similarity)
    2. BM25 search (keyword matching)
    3. Reciprocal Rank Fusion (RRF)
    4. Reranking (cross-encoder)
    5. Quality filtering
    """

    def __init__(
        self,
        vector_store: VectorStore,
        doc_store: DocumentStore,
        use_reranking: bool = True,
        min_quality_chunks: int = 2,
        confidence_threshold: float = 0.5,
    ):
        """
        Initialize hybrid retriever.

        Args:
            vector_store: Vector store instance
            doc_store: Document store instance
            use_reranking: Whether to use reranking
            min_quality_chunks: Minimum number of high-quality chunks required
            confidence_threshold: Minimum confidence score for quality chunks
        """
        self.vector_store = vector_store
        self.doc_store = doc_store
        self.use_reranking = use_reranking
        self.min_quality_chunks = min_quality_chunks
        self.confidence_threshold = confidence_threshold

        # Initialize embedding generator
        self.embedding_gen = get_embedding_generator()

        # Initialize BM25 index with all chunks from doc store
        logger.info("Building BM25 index...")
        all_chunks = self._load_all_chunks()
        self.bm25_search = BM25Search(all_chunks)

        # Initialize reranker if enabled
        if self.use_reranking:
            self.reranker = get_reranker()
        else:
            self.reranker = None

        logger.info("Hybrid retriever initialized")

    def _load_all_chunks(self) -> List[Dict[str, Any]]:
        """Load all chunks from document store for BM25 indexing."""
        chunks = self.doc_store.get_chunks_by_filters(limit=10000)
        return [
            {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "doc_type": chunk.doc_type,
                "section": chunk.section,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "content_type": chunk.content_type,
                "text": chunk.text,
                "risk_level": chunk.risk_level,
            }
            for chunk in chunks
        ]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        rerank_top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Hybrid retrieval with quality gates.

        Args:
            query: Search query
            top_k: Number of final results
            filters: Metadata filters
            vector_weight: Weight for vector search in RRF
            bm25_weight: Weight for BM25 search in RRF
            rerank_top_k: Number of results to rerank

        Returns:
            Dictionary with results, quality metrics, and refusal flag
        """
        logger.info(f"Retrieving for query: '{query[:50]}...'")

        # 1. Vector search
        query_embedding = self.embedding_gen.embed_text(query)
        vector_results = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=rerank_top_k * 2,  # Get more for RRF
            filters=filters,
        )
        logger.info(f"Vector search: {len(vector_results)} results")

        # 2. BM25 search
        bm25_results = self.bm25_search.search(
            query=query,
            top_k=rerank_top_k * 2,
            filters=filters,
        )
        logger.info(f"BM25 search: {len(bm25_results)} results")

        # 3. Reciprocal Rank Fusion (RRF)
        fused_results = self._reciprocal_rank_fusion(
            vector_results=vector_results,
            bm25_results=bm25_results,
            vector_weight=vector_weight,
            bm25_weight=bm25_weight,
            top_k=rerank_top_k,
        )
        logger.info(f"RRF fusion: {len(fused_results)} results")

        # 4. Reranking (if enabled)
        if self.use_reranking and self.reranker and fused_results:
            reranked_results = self.reranker.rerank(
                query=query,
                results=fused_results,
                top_k=top_k,
            )
        else:
            reranked_results = fused_results[:top_k]

        # 5. Quality gate: Check if we have enough high-quality chunks
        quality_check = self._check_quality(reranked_results)

        return {
            "query": query,
            "results": reranked_results,
            "total_results": len(reranked_results),
            "confidence": quality_check["confidence"],
            "high_quality_chunks": quality_check["high_quality_count"],
            "refused": quality_check["refused"],
            "refusal_reason": quality_check.get("refusal_reason"),
            "metadata": {
                "vector_results": len(vector_results),
                "bm25_results": len(bm25_results),
                "reranked": self.use_reranking,
                "filters": filters,
            },
        }

    def _reciprocal_rank_fusion(
        self,
        vector_results: List[Dict[str, Any]],
        bm25_results: List[Dict[str, Any]],
        vector_weight: float,
        bm25_weight: float,
        top_k: int,
        k: int = 60,
    ) -> List[Dict[str, Any]]:
        """
        Combine results using Reciprocal Rank Fusion.

        RRF formula: score = Σ (weight / (k + rank))

        Args:
            vector_results: Results from vector search
            bm25_results: Results from BM25 search
            vector_weight: Weight for vector results
            bm25_weight: Weight for BM25 results
            top_k: Number of results to return
            k: RRF constant (typically 60)

        Returns:
            Fused and sorted results
        """
        # Build rank dictionaries
        chunk_scores = {}

        # Add vector search ranks
        for rank, result in enumerate(vector_results, start=1):
            chunk_id = result["chunk_id"]
            rrf_score = vector_weight / (k + rank)

            if chunk_id not in chunk_scores:
                chunk_scores[chunk_id] = {
                    "chunk": result,
                    "rrf_score": 0.0,
                    "vector_rank": None,
                    "bm25_rank": None,
                }

            chunk_scores[chunk_id]["rrf_score"] += rrf_score
            chunk_scores[chunk_id]["vector_rank"] = rank

        # Add BM25 ranks
        for rank, result in enumerate(bm25_results, start=1):
            chunk_id = result["chunk_id"]
            rrf_score = bm25_weight / (k + rank)

            if chunk_id not in chunk_scores:
                chunk_scores[chunk_id] = {
                    "chunk": result,
                    "rrf_score": 0.0,
                    "vector_rank": None,
                    "bm25_rank": None,
                }

            chunk_scores[chunk_id]["rrf_score"] += rrf_score
            chunk_scores[chunk_id]["bm25_rank"] = rank

        # Sort by RRF score
        sorted_chunks = sorted(
            chunk_scores.values(),
            key=lambda x: x["rrf_score"],
            reverse=True,
        )

        # Format results
        fused_results = []
        for item in sorted_chunks[:top_k]:
            result = item["chunk"].copy()
            result["score"] = item["rrf_score"]
            result["fusion_metadata"] = {
                "vector_rank": item["vector_rank"],
                "bm25_rank": item["bm25_rank"],
            }
            fused_results.append(result)

        return fused_results

    def _check_quality(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Check retrieval quality and determine if we should refuse.

        Args:
            results: Retrieved results

        Returns:
            Quality check results
        """
        if not results:
            return {
                "confidence": 0.0,
                "high_quality_count": 0,
                "refused": True,
                "refusal_reason": "No results found",
            }

        # Count high-quality chunks (above threshold)
        high_quality_chunks = [
            r for r in results if r["score"] >= self.confidence_threshold
        ]

        # Calculate average confidence
        avg_confidence = np.mean([r["score"] for r in results])

        # Determine if we should refuse
        refused = len(high_quality_chunks) < self.min_quality_chunks
        refusal_reason = None

        if refused:
            refusal_reason = (
                f"Insufficient high-quality chunks: found {len(high_quality_chunks)}, "
                f"minimum required is {self.min_quality_chunks}"
            )

        return {
            "confidence": float(avg_confidence),
            "high_quality_count": len(high_quality_chunks),
            "refused": refused,
            "refusal_reason": refusal_reason,
        }
