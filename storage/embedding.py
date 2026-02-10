"""
Embedding generation using sentence-transformers.
Local-first approach with option for API-based embeddings.
"""

from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger


class EmbeddingGenerator:
    """Generate embeddings for text chunks."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
    ):
        """
        Initialize embedding generator.

        Args:
            model_name: HuggingFace model name. Default is lightweight and fast.
            device: Device to use ('cuda', 'mps', 'cpu'). Auto-detected if None.
        """
        self.model_name = model_name
        logger.info(f"Loading embedding model: {model_name}")

        # Load model
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

        logger.info(
            f"Embedding model loaded (dim={self.embedding_dim}, device={self.model.device})"
        )

    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.

        Args:
            text: Input text

        Returns:
            Embedding vector as numpy array
        """
        embedding = self.model.encode(text, convert_to_numpy=True, show_progress_bar=False)
        return embedding

    def embed_batch(
        self, texts: List[str], batch_size: int = 32, show_progress: bool = True
    ) -> np.ndarray:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of input texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar

        Returns:
            Array of embeddings (shape: [len(texts), embedding_dim])
        """
        logger.info(f"Generating embeddings for {len(texts)} texts (batch_size={batch_size})")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )

        logger.info(f"Generated {len(embeddings)} embeddings")
        return embeddings

    def get_embedding_dim(self) -> int:
        """Get embedding dimensionality."""
        return self.embedding_dim


# Singleton instance for reuse
_embedding_generator: Optional[EmbeddingGenerator] = None


def get_embedding_generator(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> EmbeddingGenerator:
    """
    Get or create embedding generator singleton.

    Args:
        model_name: HuggingFace model name

    Returns:
        EmbeddingGenerator instance
    """
    global _embedding_generator

    if _embedding_generator is None:
        _embedding_generator = EmbeddingGenerator(model_name=model_name)

    return _embedding_generator
