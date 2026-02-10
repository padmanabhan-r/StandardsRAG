"""
BM25 keyword search for hybrid retrieval.
"""

from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from loguru import logger


class BM25Search:
    """BM25-based keyword search for document chunks."""

    def __init__(self, chunks: List[Dict[str, Any]]):
        """
        Initialize BM25 search index.

        Args:
            chunks: List of chunk dictionaries from document store
        """
        self.chunks = chunks
        self.chunk_ids = [chunk["chunk_id"] for chunk in chunks]

        # Tokenize texts
        self.tokenized_corpus = [
            self._tokenize(chunk["text"]) for chunk in chunks
        ]

        # Build BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.info(f"BM25 index built with {len(chunks)} chunks")

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """
        Simple tokenization (lowercase + split).

        Args:
            text: Input text

        Returns:
            List of tokens
        """
        return text.lower().split()

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search using BM25.

        Args:
            query: Search query
            top_k: Number of results
            filters: Metadata filters (doc_type, doc_id, etc.)

        Returns:
            List of results with scores
        """
        # Tokenize query
        tokenized_query = self._tokenize(query)

        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)

        # Create results with scores
        results = []
        for idx, score in enumerate(scores):
            chunk = self.chunks[idx]

            # Apply filters if provided
            if filters:
                if "doc_type" in filters and chunk.get("doc_type") != filters["doc_type"]:
                    continue
                if "doc_id" in filters and chunk.get("doc_id") != filters["doc_id"]:
                    continue
                if "risk_level" in filters and chunk.get("risk_level") != filters["risk_level"]:
                    continue
                if "content_type" in filters and chunk.get("content_type") != filters["content_type"]:
                    continue

            results.append({
                "chunk_id": chunk["chunk_id"],
                "score": float(score),
                "doc_id": chunk["doc_id"],
                "doc_type": chunk["doc_type"],
                "section": chunk["section"],
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
                "content_type": chunk["content_type"],
                "text": chunk["text"],
                "risk_level": chunk.get("risk_level"),
            })

        # Sort by score and return top_k
        results.sort(key=lambda x: x["score"], reverse=True)
        logger.info(f"BM25 search returned {len(results[:top_k])} results")

        return results[:top_k]
