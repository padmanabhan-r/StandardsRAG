"""
Vector store using Qdrant for semantic search.
"""

from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from loguru import logger

from ingest.chunk_schema import Chunk


class VectorStore:
    """Qdrant-based vector store for chunk embeddings."""

    def __init__(
        self,
        collection_name: str = "standards_chunks",
        embedding_dim: int = 384,
        url: Optional[str] = None,
        path: Optional[Path] = None,
    ):
        """
        Initialize vector store.

        Args:
            collection_name: Name of Qdrant collection
            embedding_dim: Dimension of embedding vectors
            url: Qdrant server URL (e.g., "http://localhost:6333" for Docker)
            path: Path for local file storage (ignored if url provided)
        """
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim

        # Initialize client
        if url:
            # Connect to Qdrant server (Docker or remote)
            self.client = QdrantClient(url=url)
            logger.info(f"Qdrant client initialized (server at {url})")
        elif path:
            # Local file-based storage
            path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))
            logger.info(f"Qdrant client initialized (local storage at {path})")
        else:
            # In-memory storage
            self.client = QdrantClient(":memory:")
            logger.info("Qdrant client initialized (in-memory)")

        # Create collection if needed
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create collection if it doesn't exist."""
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self.collection_name not in collection_names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_dim, distance=Distance.COSINE
                ),
            )
            logger.info(f"Created collection '{self.collection_name}'")
        else:
            logger.info(f"Using existing collection '{self.collection_name}'")

    def upsert_chunks(
        self, chunks: List[Chunk], embeddings: np.ndarray
    ) -> None:
        """
        Store chunks with their embeddings.

        Args:
            chunks: List of chunks
            embeddings: Array of embeddings (shape: [len(chunks), embedding_dim])
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) must match embedding count ({len(embeddings)})"
            )

        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension ({embeddings.shape[1]}) must match "
                f"expected dimension ({self.embedding_dim})"
            )

        # Convert to Qdrant points
        points = []
        for chunk, embedding in zip(chunks, embeddings):
            point = PointStruct(
                id=chunk.chunk_id,
                vector=embedding.tolist(),
                payload={
                    "doc_id": chunk.metadata.doc_id,
                    "doc_type": chunk.metadata.doc_type,
                    "section": chunk.metadata.section,
                    "page_start": chunk.metadata.page_start,
                    "page_end": chunk.metadata.page_end,
                    "content_type": chunk.metadata.content_type,
                    "text": chunk.text,
                    "risk_level": chunk.metadata.risk_level,
                },
            )
            points.append(point)

        # Upsert in batches
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(collection_name=self.collection_name, points=batch)

        logger.info(f"Upserted {len(points)} chunks to vector store")

    def similarity_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve similar chunks by embedding.

        Args:
            query_embedding: Query vector
            top_k: Number of results
            filters: Metadata filters (doc_type, doc_id, risk_level, content_type)
            score_threshold: Minimum similarity score

        Returns:
            List of results with chunk data and scores
        """
        # Build filter
        qdrant_filter = None
        if filters:
            conditions = []

            if "doc_type" in filters:
                conditions.append(
                    FieldCondition(
                        key="doc_type", match=MatchValue(value=filters["doc_type"])
                    )
                )

            if "doc_id" in filters:
                conditions.append(
                    FieldCondition(
                        key="doc_id", match=MatchValue(value=filters["doc_id"])
                    )
                )

            if "risk_level" in filters:
                conditions.append(
                    FieldCondition(
                        key="risk_level", match=MatchValue(value=filters["risk_level"])
                    )
                )

            if "content_type" in filters:
                conditions.append(
                    FieldCondition(
                        key="content_type", match=MatchValue(value=filters["content_type"])
                    )
                )

            if conditions:
                qdrant_filter = Filter(must=conditions)

        # Search (using query_points in newer Qdrant versions)
        search_results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding.tolist(),
            limit=top_k,
            query_filter=qdrant_filter,
            score_threshold=score_threshold,
        ).points

        # Format results
        results = []
        for result in search_results:
            results.append(
                {
                    "chunk_id": result.id,
                    "score": result.score,
                    "doc_id": result.payload["doc_id"],
                    "doc_type": result.payload["doc_type"],
                    "section": result.payload["section"],
                    "page_start": result.payload["page_start"],
                    "page_end": result.payload["page_end"],
                    "content_type": result.payload["content_type"],
                    "text": result.payload["text"],
                    "risk_level": result.payload.get("risk_level"),
                }
            )

        logger.info(
            f"Found {len(results)} results (top_k={top_k}, "
            f"filters={filters is not None})"
        )
        return results

    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get collection information.

        Returns:
            Dictionary with collection stats
        """
        info = self.client.get_collection(collection_name=self.collection_name)
        return {
            "collection_name": self.collection_name,
            "points_count": info.points_count,
            "vectors_count": info.points_count,  # In newer Qdrant, vectors_count = points_count
            "status": info.status,
            "optimizer_status": info.optimizer_status,
        }

    def delete_collection(self) -> None:
        """Delete the collection."""
        self.client.delete_collection(collection_name=self.collection_name)
        logger.warning(f"Deleted collection '{self.collection_name}'")
