"""
Ingestion Processor
Main processing pipeline for converting PDFs to chunks.
"""

import json
from pathlib import Path
from typing import List, Dict, Literal
from loguru import logger

from .pdf_extractor import PDFExtractor
from .chunk_schema import Chunk, ChunkMetadata


class IngestionProcessor:
    """Processes PDFs into structured chunks."""

    # Document type mapping
    DOC_TYPE_MAP = {
        "NIST": "compliance",
        "ISO": "compliance",
        "wellarchitected": "engineering",
        "CELEX": "regulatory",
        "SBS": "compliance",
    }

    def __init__(self, output_dir: Path):
        """
        Initialize processor.

        Args:
            output_dir: Directory to save processed chunks
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _determine_doc_type(self, filename: str) -> Literal["compliance", "regulatory", "engineering"]:
        """Determine document type from filename."""
        for key, doc_type in self.DOC_TYPE_MAP.items():
            if key in filename:
                return doc_type
        return "compliance"  # default

    def _generate_doc_id(self, filename: str) -> str:
        """Generate document ID from filename."""
        # Remove extension and clean up
        doc_id = Path(filename).stem
        doc_id = doc_id.replace(".", "_").replace(" ", "_")
        return doc_id

    def _extract_section_from_text(self, text: str, page_num: int) -> str:
        """
        Extract section title from text.
        Simple heuristic: look for numbered sections or use page number.
        """
        if not text:
            return f"Page {page_num}"

        lines = text.split("\n")
        for line in lines[:5]:  # Check first few lines
            line = line.strip()
            # Look for numbered sections like "3.1 Access Control"
            if len(line) < 100 and any(char.isdigit() for char in line[:10]):
                return line

        # Fallback to first non-empty line
        for line in lines:
            if line.strip() and len(line.strip()) < 100:
                return line.strip()

        return f"Page {page_num}"

    def _chunk_text(self, text: str, max_length: int = 1000) -> List[str]:
        """
        Split text into chunks of reasonable size.

        Args:
            text: Text to chunk
            max_length: Maximum characters per chunk

        Returns:
            List of text chunks
        """
        if len(text) <= max_length:
            return [text]

        chunks = []
        paragraphs = text.split("\n\n")
        current_chunk = []
        current_length = 0

        for para in paragraphs:
            para_length = len(para)

            if current_length + para_length > max_length and current_chunk:
                # Save current chunk and start new one
                chunks.append("\n\n".join(current_chunk))
                current_chunk = [para]
                current_length = para_length
            else:
                current_chunk.append(para)
                current_length += para_length

        if current_chunk:
            chunks.append("\n\n".join(current_chunk))

        return chunks

    def process_pdf(
        self,
        pdf_path: Path,
        chunk_size: int = 1000
    ) -> List[Chunk]:
        """
        Process a single PDF into chunks.

        Args:
            pdf_path: Path to PDF file
            chunk_size: Target chunk size in characters

        Returns:
            List of processed chunks
        """
        logger.info(f"Processing {pdf_path.name}")

        doc_id = self._generate_doc_id(pdf_path.name)
        doc_type = self._determine_doc_type(pdf_path.name)
        chunks = []

        with PDFExtractor(pdf_path) as extractor:
            pages_data = extractor.extract_all()

            for page_data in pages_data:
                page_num = page_data["page_number"]
                text = page_data["text"]
                tables = page_data["tables"]

                # Process text content
                if text and text.strip():
                    section = self._extract_section_from_text(text, page_num)
                    text_chunks = self._chunk_text(text, chunk_size)

                    for i, chunk_text in enumerate(text_chunks):
                        metadata = ChunkMetadata(
                            doc_id=doc_id,
                            doc_type=doc_type,
                            section=section if i == 0 else f"{section} (cont.)",
                            page_start=page_num,
                            page_end=page_num,
                            content_type="text",
                        )

                        chunk = Chunk(
                            metadata=metadata,
                            text=chunk_text
                        )
                        chunks.append(chunk)

                # Process tables
                for table_idx, table in enumerate(tables):
                    if not table:
                        continue

                    table_text = PDFExtractor.table_to_text(table)

                    metadata = ChunkMetadata(
                        doc_id=doc_id,
                        doc_type=doc_type,
                        section=f"Table {table_idx + 1} (Page {page_num})",
                        page_start=page_num,
                        page_end=page_num,
                        content_type="table",
                    )

                    chunk = Chunk(
                        metadata=metadata,
                        text=table_text
                    )
                    chunks.append(chunk)

        logger.info(f"Created {len(chunks)} chunks from {pdf_path.name}")
        return chunks

    def save_chunks(self, chunks: List[Chunk], doc_id: str):
        """
        Save chunks to JSON file.

        Args:
            chunks: List of chunks to save
            doc_id: Document identifier for filename
        """
        output_file = self.output_dir / f"{doc_id}_chunks.json"

        chunks_data = [chunk.to_dict() for chunk in chunks]

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved {len(chunks)} chunks to {output_file}")

    def process_directory(
        self,
        pdf_dir: Path,
        chunk_size: int = 1000
    ) -> Dict[str, List[Chunk]]:
        """
        Process all PDFs in a directory.

        Args:
            pdf_dir: Directory containing PDFs
            chunk_size: Target chunk size

        Returns:
            Dictionary mapping doc_id to chunks
        """
        pdf_dir = Path(pdf_dir)
        all_chunks = {}

        pdf_files = list(pdf_dir.glob("*.pdf"))
        logger.info(f"Found {len(pdf_files)} PDF files to process")

        for pdf_path in pdf_files:
            try:
                chunks = self.process_pdf(pdf_path, chunk_size)
                doc_id = self._generate_doc_id(pdf_path.name)
                all_chunks[doc_id] = chunks
                self.save_chunks(chunks, doc_id)
            except Exception as e:
                logger.error(f"Error processing {pdf_path.name}: {e}")
                continue

        logger.info(f"Processing complete. Processed {len(all_chunks)} documents")
        return all_chunks
