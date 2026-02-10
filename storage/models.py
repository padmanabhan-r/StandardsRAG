"""
Database models for document storage.
"""

from datetime import datetime
from typing import Optional
from sqlalchemy import Column, String, Integer, Float, DateTime, Text, Index
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()


class DocumentChunk(Base):
    """Document chunk stored in relational database."""

    __tablename__ = "document_chunks"

    # Primary key
    chunk_id = Column(String(36), primary_key=True)

    # Document metadata
    doc_id = Column(String(255), nullable=False, index=True)
    doc_type = Column(String(50), nullable=False, index=True)
    section = Column(String(500), nullable=False)

    # Page information
    page_start = Column(Integer, nullable=False)
    page_end = Column(Integer, nullable=False)

    # Content
    content_type = Column(String(20), nullable=False)
    text = Column(Text, nullable=False)

    # Optional fields
    risk_level = Column(String(20), nullable=True, index=True)

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    # Indexes for common queries
    __table_args__ = (
        Index("idx_doc_type_risk", "doc_type", "risk_level"),
        Index("idx_doc_id_pages", "doc_id", "page_start", "page_end"),
    )

    def __repr__(self) -> str:
        return (
            f"<DocumentChunk(chunk_id={self.chunk_id}, "
            f"doc_id={self.doc_id}, section={self.section[:30]}...)>"
        )


class DocumentMetadata(Base):
    """Document-level metadata."""

    __tablename__ = "document_metadata"

    doc_id = Column(String(255), primary_key=True)
    doc_type = Column(String(50), nullable=False)
    filename = Column(String(500), nullable=False)
    total_pages = Column(Integer, nullable=False)
    total_chunks = Column(Integer, nullable=False)
    text_chunks = Column(Integer, nullable=False)
    table_chunks = Column(Integer, nullable=False)

    # Timestamps
    processed_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def __repr__(self) -> str:
        return (
            f"<DocumentMetadata(doc_id={self.doc_id}, "
            f"filename={self.filename}, chunks={self.total_chunks})>"
        )
