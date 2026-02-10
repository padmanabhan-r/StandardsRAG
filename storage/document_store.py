"""
Document store using SQLite or PostgreSQL for metadata and full-text storage.
"""

from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from loguru import logger

from ingest.chunk_schema import Chunk
from .models import Base, DocumentChunk, DocumentMetadata


class DocumentStore:
    """SQL-based document store for chunks and metadata (SQLite or PostgreSQL)."""

    def __init__(self, db_url: Union[str, Path]):
        """
        Initialize document store.

        Args:
            db_url: Database URL or Path
                - PostgreSQL: "postgresql://user:password@localhost:5432/dbname"
                - SQLite file: Path("/path/to/db.sqlite")
                - SQLite memory: ":memory:"

        Examples:
            # PostgreSQL
            DocumentStore("postgresql://user:pass@localhost:5432/standardsrag")

            # SQLite file
            DocumentStore(Path("data/documents.db"))

            # SQLite in-memory
            DocumentStore(":memory:")
        """
        # Handle both Path and string URLs
        if isinstance(db_url, Path):
            # SQLite file path
            db_url.parent.mkdir(parents=True, exist_ok=True)
            connection_string = f"sqlite:///{db_url}"
            self.db_type = "sqlite"
        elif db_url == ":memory:":
            # SQLite in-memory
            connection_string = "sqlite:///:memory:"
            self.db_type = "sqlite"
        elif db_url.startswith("postgresql"):
            # PostgreSQL
            connection_string = db_url
            self.db_type = "postgresql"
        else:
            raise ValueError(
                f"Invalid db_url: {db_url}. "
                "Expected PostgreSQL URL or Path to SQLite file"
            )

        self.connection_string = connection_string

        # Create engine
        engine_kwargs = {"echo": False}

        # SQLite-specific: disable same-thread check for Jupyter notebooks
        if self.db_type == "sqlite":
            engine_kwargs["connect_args"] = {"check_same_thread": False}

        self.engine = create_engine(connection_string, **engine_kwargs)

        # Create tables
        Base.metadata.create_all(self.engine)

        logger.info(
            f"Document store initialized ({self.db_type}): "
            f"{db_url if isinstance(db_url, str) else db_url}"
        )

    def store_chunks(self, chunks: List[Chunk]) -> None:
        """
        Store chunks in database.

        Args:
            chunks: List of chunks to store
        """
        if not chunks:
            logger.warning("No chunks to store")
            return

        with Session(self.engine) as session:
            for chunk in chunks:
                db_chunk = DocumentChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.metadata.doc_id,
                    doc_type=chunk.metadata.doc_type,
                    section=chunk.metadata.section,
                    page_start=chunk.metadata.page_start,
                    page_end=chunk.metadata.page_end,
                    content_type=chunk.metadata.content_type,
                    text=chunk.text,
                    risk_level=chunk.metadata.risk_level,
                )
                session.merge(db_chunk)  # Insert or update

            session.commit()
            logger.info(f"Stored {len(chunks)} chunks")

    def store_document_metadata(
        self,
        doc_id: str,
        doc_type: str,
        filename: str,
        total_pages: int,
        chunks: List[Chunk],
    ) -> None:
        """
        Store document-level metadata.

        Args:
            doc_id: Document identifier
            doc_type: Document type (compliance, regulatory, engineering)
            filename: Original filename
            total_pages: Total page count
            chunks: List of chunks for counting
        """
        text_chunks = len([c for c in chunks if c.metadata.content_type == "text"])
        table_chunks = len([c for c in chunks if c.metadata.content_type == "table"])

        with Session(self.engine) as session:
            metadata = DocumentMetadata(
                doc_id=doc_id,
                doc_type=doc_type,
                filename=filename,
                total_pages=total_pages,
                total_chunks=len(chunks),
                text_chunks=text_chunks,
                table_chunks=table_chunks,
            )
            session.merge(metadata)
            session.commit()
            logger.info(f"Stored metadata for {doc_id}")

    def get_chunk_by_id(self, chunk_id: str) -> Optional[DocumentChunk]:
        """
        Retrieve chunk by ID.

        Args:
            chunk_id: Chunk identifier

        Returns:
            DocumentChunk or None
        """
        with Session(self.engine) as session:
            stmt = select(DocumentChunk).where(DocumentChunk.chunk_id == chunk_id)
            return session.scalar(stmt)

    def get_chunks_by_doc_id(self, doc_id: str) -> List[DocumentChunk]:
        """
        Retrieve all chunks for a document.

        Args:
            doc_id: Document identifier

        Returns:
            List of chunks
        """
        with Session(self.engine) as session:
            stmt = select(DocumentChunk).where(DocumentChunk.doc_id == doc_id)
            return list(session.scalars(stmt).all())

    def get_chunks_by_filters(
        self,
        doc_type: Optional[str] = None,
        doc_id: Optional[str] = None,
        risk_level: Optional[str] = None,
        content_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[DocumentChunk]:
        """
        Retrieve chunks by metadata filters.

        Args:
            doc_type: Filter by document type
            doc_id: Filter by document ID
            risk_level: Filter by risk level
            content_type: Filter by content type (text/table)
            limit: Maximum results

        Returns:
            List of matching chunks
        """
        with Session(self.engine) as session:
            stmt = select(DocumentChunk)

            if doc_type:
                stmt = stmt.where(DocumentChunk.doc_type == doc_type)
            if doc_id:
                stmt = stmt.where(DocumentChunk.doc_id == doc_id)
            if risk_level:
                stmt = stmt.where(DocumentChunk.risk_level == risk_level)
            if content_type:
                stmt = stmt.where(DocumentChunk.content_type == content_type)

            stmt = stmt.limit(limit)
            return list(session.scalars(stmt).all())

    def get_document_metadata(self, doc_id: str) -> Optional[DocumentMetadata]:
        """
        Retrieve document metadata.

        Args:
            doc_id: Document identifier

        Returns:
            DocumentMetadata or None
        """
        with Session(self.engine) as session:
            stmt = select(DocumentMetadata).where(DocumentMetadata.doc_id == doc_id)
            return session.scalar(stmt)

    def get_all_documents(self) -> List[DocumentMetadata]:
        """
        Retrieve all document metadata.

        Returns:
            List of document metadata
        """
        with Session(self.engine) as session:
            stmt = select(DocumentMetadata)
            return list(session.scalars(stmt).all())

    def get_stats(self) -> Dict[str, Any]:
        """
        Get database statistics.

        Returns:
            Dictionary of stats
        """
        with Session(self.engine) as session:
            total_chunks = session.query(DocumentChunk).count()
            total_docs = session.query(DocumentMetadata).count()

            # Count by doc_type
            from sqlalchemy import func

            doc_type_counts = (
                session.query(
                    DocumentChunk.doc_type, func.count(DocumentChunk.chunk_id)
                )
                .group_by(DocumentChunk.doc_type)
                .all()
            )

            return {
                "total_chunks": total_chunks,
                "total_documents": total_docs,
                "chunks_by_type": {doc_type: count for doc_type, count in doc_type_counts},
            }
