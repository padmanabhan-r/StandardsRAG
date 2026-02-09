"""
Ingestion Layer - Phase 1
Converts PDFs into structured, metadata-rich chunks.
"""

from .chunk_schema import Chunk, ChunkMetadata
from .pdf_extractor import PDFExtractor
from .processor import IngestionProcessor

__all__ = ["Chunk", "ChunkMetadata", "PDFExtractor", "IngestionProcessor"]
