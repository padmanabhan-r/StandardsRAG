"""
Chunk Schema Definition
Defines the structure of processed document chunks.
"""

from typing import Literal, Optional
from uuid import uuid4
from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """Metadata for a document chunk."""

    doc_id: str = Field(..., description="Document identifier (e.g., NIST_800_171)")
    doc_type: Literal["compliance", "regulatory", "engineering"] = Field(
        ..., description="Document category"
    )
    section: str = Field(..., description="Section title or identifier")
    page_start: int = Field(..., description="Starting page number")
    page_end: int = Field(..., description="Ending page number")
    content_type: Literal["text", "table"] = Field(
        ..., description="Type of content in this chunk"
    )
    risk_level: Optional[Literal["high", "medium", "low"]] = Field(
        None, description="Risk classification if applicable"
    )


class Chunk(BaseModel):
    """A single chunk of processed document content."""

    chunk_id: str = Field(default_factory=lambda: str(uuid4()))
    metadata: ChunkMetadata
    text: str = Field(..., description="The actual content text")

    def to_dict(self) -> dict:
        """Convert to dictionary for storage."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.metadata.doc_id,
            "doc_type": self.metadata.doc_type,
            "section": self.metadata.section,
            "page_start": self.metadata.page_start,
            "page_end": self.metadata.page_end,
            "content_type": self.metadata.content_type,
            "text": self.text,
            "risk_level": self.metadata.risk_level,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        """Create chunk from dictionary."""
        metadata = ChunkMetadata(
            doc_id=data["doc_id"],
            doc_type=data["doc_type"],
            section=data["section"],
            page_start=data["page_start"],
            page_end=data["page_end"],
            content_type=data["content_type"],
            risk_level=data.get("risk_level"),
        )
        return cls(
            chunk_id=data["chunk_id"],
            metadata=metadata,
            text=data["text"]
        )
