"""
Examples of Opik tracing integration across all StandardsRAG phases.

Run these examples after installing Opik and configuring environment variables.
"""

from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from observability import (
    configure_opik,
    track_ingestion_metrics,
    track_embedding_metrics,
    track_retrieval_metrics,
    measure_latency,
)


# =============================================================================
# PHASE 1: Ingestion with Opik Tracing
# =============================================================================

@track_ingestion_metrics(name="process_pdf_with_tracing", tags=["example", "pdf-extraction"])
def process_pdf_traced(pdf_path: Path):
    """Example: Traced PDF processing."""
    from ingest import IngestionProcessor

    processor = IngestionProcessor(output_dir=Path("data/processed_chunks"))
    chunks = processor.process_pdf(pdf_path)

    return {
        "pdf_name": pdf_path.name,
        "total_chunks": len(chunks),
        "text_chunks": len([c for c in chunks if c.metadata.content_type == "text"]),
        "table_chunks": len([c for c in chunks if c.metadata.content_type == "table"]),
    }


# =============================================================================
# PHASE 2: Embedding Generation with Opik Tracing
# =============================================================================

@track_embedding_metrics(name="generate_embeddings_batch", tags=["example", "sentence-transformers"])
@measure_latency
def generate_embeddings_traced(texts: list):
    """Example: Traced embedding generation."""
    from storage import get_embedding_generator

    embedding_gen = get_embedding_generator()
    embeddings = embedding_gen.embed_batch(texts, batch_size=32, show_progress=True)

    return {
        "num_texts": len(texts),
        "embedding_shape": embeddings.shape,
        "embedding_dim": embeddings.shape[1],
    }


# =============================================================================
# PHASE 3: Retrieval with Opik Tracing
# =============================================================================

@track_retrieval_metrics(name="hybrid_retrieval_search", tags=["example", "hybrid-search"])
@measure_latency
def hybrid_search_traced(query: str, top_k: int = 5):
    """Example: Traced hybrid retrieval."""
    from storage import VectorStore, DocumentStore
    from retrieval import HybridRetriever

    # Initialize storage (assuming already populated from Phase 2)
    vector_store = VectorStore(
        collection_name="standards_chunks",
        embedding_dim=384,
        path=Path("data/vector_db"),
    )
    doc_store = DocumentStore(db_path=Path("data/documents.db"))

    # Initialize retriever
    retriever = HybridRetriever(
        vector_store=vector_store,
        doc_store=doc_store,
        use_reranking=True,
        min_quality_chunks=2,
        confidence_threshold=0.5,
    )

    # Perform retrieval
    result = retriever.retrieve(
        query=query, top_k=top_k, vector_weight=0.6, bm25_weight=0.4
    )

    return {
        "query": query,
        "total_results": result["total_results"],
        "confidence": result["confidence"],
        "refused": result["refused"],
        "high_quality_chunks": result["high_quality_chunks"],
    }


# =============================================================================
# MAIN: Run Examples
# =============================================================================

if __name__ == "__main__":
    # Configure Opik first
    print("Configuring Opik...")
    configured = configure_opik()

    if not configured:
        print("⚠ Opik not configured - tracing will be disabled")
        print("  To enable tracing:")
        print("  1. Install opik: pip install opik")
        print("  2. Set OPIK_API_KEY environment variable")
        print("  3. Set OPIK_PROJECT_NAME=StandardsRAG")
        print()

    # =============================================================================
    # Example 1: Trace PDF Ingestion
    # =============================================================================
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Traced PDF Ingestion")
    print("=" * 80)

    pdf_path = Path("data/raw_pdfs/ISO_IEC_27001.pdf")
    if pdf_path.exists():
        result = process_pdf_traced(pdf_path)
        print(f"✓ Processed {result['pdf_name']}")
        print(f"  Total chunks: {result['total_chunks']}")
        print(f"  Text chunks: {result['text_chunks']}")
        print(f"  Table chunks: {result['table_chunks']}")
    else:
        print(f"⚠ PDF not found: {pdf_path}")

    # =============================================================================
    # Example 2: Trace Embedding Generation
    # =============================================================================
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Traced Embedding Generation")
    print("=" * 80)

    sample_texts = [
        "Access control requirements for sensitive data",
        "Encryption standards for data at rest",
        "Incident response procedures",
    ]

    result = generate_embeddings_traced(sample_texts)
    print(f"✓ Generated embeddings for {result['num_texts']} texts")
    print(f"  Embedding shape: {result['embedding_shape']}")
    print(f"  Embedding dimension: {result['embedding_dim']}")

    # =============================================================================
    # Example 3: Trace Hybrid Retrieval
    # =============================================================================
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Traced Hybrid Retrieval")
    print("=" * 80)

    db_path = Path("data/documents.db")
    if db_path.exists():
        query = "What are the access control requirements?"
        result = hybrid_search_traced(query, top_k=3)

        print(f"✓ Query: {result['query']}")
        print(f"  Results: {result['total_results']}")
        print(f"  Confidence: {result['confidence']:.4f}")
        print(f"  High quality chunks: {result['high_quality_chunks']}")
        print(f"  Refused: {result['refused']}")
    else:
        print(f"⚠ Database not found: {db_path}")
        print("  Run Phase 2 notebook first to populate the database")

    # =============================================================================
    # Summary
    # =============================================================================
    print("\n" + "=" * 80)
    print("OPIK TRACING EXAMPLES COMPLETE")
    print("=" * 80)

    if configured:
        print("\n✓ All traces have been sent to Opik")
        print("  View them in your Opik workspace:")
        print("  https://www.comet.com/opik/")
        print("\n  Filter by tags:")
        print("  - tag:phase-1 AND tag:ingestion")
        print("  - tag:phase-2 AND tag:embeddings")
        print("  - tag:phase-3 AND tag:retrieval")
    else:
        print("\n✓ Examples ran successfully (without Opik tracing)")
        print("  Configure Opik to enable observability")
