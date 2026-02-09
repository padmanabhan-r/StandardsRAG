#!/usr/bin/env python3
"""
Example script to run the ingestion pipeline.

Usage:
    python examples/run_ingestion.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from ingest import IngestionProcessor
from loguru import logger
import config

def main():
    """Run the ingestion pipeline on all PDFs."""

    logger.info("=" * 80)
    logger.info("StandardsRAG - Phase 1 Ingestion Pipeline")
    logger.info("=" * 80)

    # Initialize processor
    processor = IngestionProcessor(output_dir=config.PROCESSED_CHUNKS_DIR)

    # Check if PDFs exist
    pdf_files = list(config.RAW_PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        logger.error(f"No PDF files found in {config.RAW_PDF_DIR}")
        logger.info("Please place PDF files in data/raw_pdfs/")
        return

    logger.info(f"Found {len(pdf_files)} PDF files")

    # Process target documents
    target_docs = [
        "NIST.SP.800-171r2.pdf",
        "ISO_IEC_27001.pdf",
        "wellarchitected-framework.pdf"
    ]

    logger.info(f"\nProcessing {len(target_docs)} target documents...")

    for doc_name in target_docs:
        pdf_path = config.RAW_PDF_DIR / doc_name

        if not pdf_path.exists():
            logger.warning(f"Skipping {doc_name} (not found)")
            continue

        logger.info(f"\n📄 Processing {doc_name}...")

        try:
            # Process PDF
            chunks = processor.process_pdf(pdf_path, chunk_size=config.DEFAULT_CHUNK_SIZE)

            # Save chunks
            doc_id = processor._generate_doc_id(doc_name)
            processor.save_chunks(chunks, doc_id)

            # Stats
            text_chunks = len([c for c in chunks if c.metadata.content_type == "text"])
            table_chunks = len([c for c in chunks if c.metadata.content_type == "table"])

            logger.success(f"✓ Created {len(chunks)} chunks ({text_chunks} text, {table_chunks} tables)")

        except Exception as e:
            logger.error(f"✗ Error processing {doc_name}: {e}")
            continue

    logger.info("\n" + "=" * 80)
    logger.success("Ingestion complete! Check data/processed_chunks/ for output")
    logger.info("=" * 80)

    # Summary
    output_files = list(config.PROCESSED_CHUNKS_DIR.glob("*.json"))
    logger.info(f"\nGenerated {len(output_files)} chunk files:")
    for file in output_files:
        size_kb = file.stat().st_size / 1024
        logger.info(f"  - {file.name} ({size_kb:.1f} KB)")

if __name__ == "__main__":
    main()
