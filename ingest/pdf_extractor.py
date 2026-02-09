"""
PDF Extraction Logic
Handles text and table extraction from PDF documents.
"""

import pdfplumber
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger


class PDFExtractor:
    """Extracts text and tables from PDF documents."""

    def __init__(self, pdf_path: Path):
        """
        Initialize PDF extractor.

        Args:
            pdf_path: Path to the PDF file
        """
        self.pdf_path = pdf_path
        self.pdf = None

    def __enter__(self):
        """Context manager entry."""
        self.pdf = pdfplumber.open(self.pdf_path)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        if self.pdf:
            self.pdf.close()

    def extract_page_text(self, page_num: int) -> Optional[str]:
        """
        Extract text from a single page.

        Args:
            page_num: Page number (0-indexed)

        Returns:
            Extracted text or None if extraction fails
        """
        if not self.pdf or page_num >= len(self.pdf.pages):
            return None

        try:
            page = self.pdf.pages[page_num]
            text = page.extract_text()
            return text.strip() if text else None
        except Exception as e:
            logger.error(f"Error extracting text from page {page_num}: {e}")
            return None

    def extract_page_tables(self, page_num: int) -> List[List[List[str]]]:
        """
        Extract tables from a single page.

        Args:
            page_num: Page number (0-indexed)

        Returns:
            List of tables, where each table is a list of rows
        """
        if not self.pdf or page_num >= len(self.pdf.pages):
            return []

        try:
            page = self.pdf.pages[page_num]
            tables = page.extract_tables()
            return tables if tables else []
        except Exception as e:
            logger.error(f"Error extracting tables from page {page_num}: {e}")
            return []

    def get_page_count(self) -> int:
        """Get total number of pages in the PDF."""
        return len(self.pdf.pages) if self.pdf else 0

    def extract_all(self) -> List[Dict[str, Any]]:
        """
        Extract all content from the PDF.

        Returns:
            List of dictionaries with page content
        """
        if not self.pdf:
            return []

        pages_data = []

        for page_num in range(len(self.pdf.pages)):
            page_data = {
                "page_num": page_num,
                "page_number": page_num + 1,  # 1-indexed for display
                "text": self.extract_page_text(page_num),
                "tables": self.extract_page_tables(page_num),
                "has_tables": False,
            }

            if page_data["tables"]:
                page_data["has_tables"] = True

            pages_data.append(page_data)

        logger.info(f"Extracted {len(pages_data)} pages from {self.pdf_path.name}")
        return pages_data

    @staticmethod
    def table_to_text(table: List[List[str]]) -> str:
        """
        Convert a table to formatted text.

        Args:
            table: Table as list of rows

        Returns:
            Formatted table text
        """
        if not table:
            return ""

        # Simple markdown-style table formatting
        lines = []
        for i, row in enumerate(table):
            # Clean cells
            cells = [str(cell).strip() if cell else "" for cell in row]
            lines.append(" | ".join(cells))

            # Add separator after header
            if i == 0:
                lines.append(" | ".join(["---"] * len(cells)))

        return "\n".join(lines)
