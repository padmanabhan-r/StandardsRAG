# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

StandardsRAG is a production-shaped RAG (Retrieval-Augmented Generation) proof-of-concept system for enterprise compliance standards and frameworks. The project prioritizes **correctness over coverage**, **validation over fluency**, and **refusal over hallucination**.

**Current Status:** Phase 1 (Ingestion Layer) complete. The system processes PDFs into structured chunks with rich metadata for downstream RAG operations.

## Development Setup

### Environment Setup
```bash
# Activate virtual environment (uses Python 3.13)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import pdfplumber; import pydantic; print('✓ Dependencies installed')"
```

### Running the Ingestion Pipeline

**Option 1: CLI script**
```bash
python examples/run_ingestion.py
```

**Option 2: Jupyter notebook**
```bash
jupyter notebook notebooks/01_ingestion_testing.ipynb
```

**Option 3: Python API**
```python
from pathlib import Path
from ingest import IngestionProcessor

processor = IngestionProcessor(output_dir=Path("data/processed_chunks"))
chunks = processor.process_pdf(Path("data/raw_pdfs/NIST.SP.800-171r2.pdf"))
```

### Testing
Currently no automated tests (tests/__init__.py exists but empty). Use the Jupyter notebook for manual testing.

## Architecture

### Module Structure

The codebase follows a phased architecture approach:

- **ingest/**: Phase 1 (Complete) - PDF extraction and chunking
  - `pdf_extractor.py`: Text and table extraction using pdfplumber
  - `chunk_schema.py`: Pydantic models for chunks (Chunk, ChunkMetadata)
  - `processor.py`: Main pipeline orchestrating extraction and chunking

- **storage/**: Phase 2 (Planned) - Vector store (Qdrant) + document DB
- **retrieval/**: Phase 3 (Planned) - Hybrid search with metadata filtering
- **validation/**: Phase 4 (Planned) - Coverage and confidence checks
- **generation/**: Phase 5 (Planned) - LLM-based answer generation
- **api/**: Phase 6 (Planned) - FastAPI endpoints
- **observability/**: Phase 7 (Planned) - Logging, metrics, cost tracking

### Key Design Principles

1. **Search small, generate big**: Efficient retrieval over large context windows
2. **Local-first**: Can run entirely without cloud dependencies
3. **No agents, no tools, no multi-modal reasoning**: Deliberately simple
4. **Validation over fluency**: System should refuse to answer rather than hallucinate

### Configuration

Central configuration in `config.py`:
- Project paths (DATA_DIR, RAW_PDF_DIR, PROCESSED_CHUNKS_DIR)
- Chunking parameters (DEFAULT_CHUNK_SIZE=1000, MAX_CHUNK_SIZE=2000)
- Document type mapping (NIST/ISO→compliance, wellarchitected→engineering)
- Risk keyword lists for future classification

### Data Flow (Phase 1)

1. PDFs in `data/raw_pdfs/` → PDFExtractor extracts text/tables per page
2. IngestionProcessor chunks text (max 1000 chars) preserving paragraph boundaries
3. Each chunk gets metadata: doc_id, doc_type, section, pages, content_type
4. Chunks serialized as JSON to `data/processed_chunks/`

### Chunk Schema

```python
{
  "chunk_id": "uuid",
  "doc_id": "NIST_SP_800-171r2",
  "doc_type": "compliance | regulatory | engineering",
  "section": "3.1 Access Control",
  "page_start": 21,
  "page_end": 22,
  "content_type": "text | table",
  "text": "...",
  "risk_level": "high | medium | low | None"
}
```

## Document Types

The system recognizes three document categories:
- **compliance**: NIST, ISO standards (structured control frameworks)
- **regulatory**: GDPR, legal requirements
- **engineering**: AWS Well-Architected, best practices

Document type is inferred from filename using `DOC_TYPE_MAP` in config.py and processor.py.

## Core System Guarantees (Future Phases)

These architectural constraints will be enforced in later phases:
1. Never answer without citations
2. Refuse low-confidence queries
3. Enforce document-level permissions before retrieval
4. Track and control token usage
5. Prefer precision over recall

## Code Style & Conventions

### Python Standards
- **Style Guide**: PEP 8 compliance
- **Type Hints**: Required for all function signatures
- **Formatting**: Use `black` (line length: 100 characters)
- **Linting**: Use `ruff` for fast, comprehensive linting
- **Import Sorting**: Use `isort` with black-compatible profile

### Naming Conventions
- **Files**: `snake_case.py`
- **Classes**: `PascalCase`
- **Functions/Variables**: `snake_case`
- **Constants**: `UPPER_SNAKE_CASE`
- **Private Methods**: `_leading_underscore`

### Type Hints Example
```python
from typing import List, Optional, Dict, Any
from pathlib import Path

async def process_document(
    pdf_path: Path,
    chunk_size: int = 1000,
    filters: Optional[Dict[str, Any]] = None
) -> List[Chunk]:
    """
    Process PDF into structured chunks.

    Args:
        pdf_path: Path to PDF file
        chunk_size: Target size in characters
        filters: Optional metadata filters

    Returns:
        List of processed chunks with metadata
    """
    ...
```

### Pydantic Model Patterns

All data models use Pydantic for validation:

```python
from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional
from datetime import datetime

class ChunkMetadata(BaseModel):
    """Metadata for document chunks."""

    doc_id: str = Field(..., description="Document identifier")
    doc_type: Literal["compliance", "regulatory", "engineering"]
    section: str = Field(..., min_length=1, max_length=500)
    page_start: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)
    content_type: Literal["text", "table"]
    risk_level: Optional[Literal["high", "medium", "low"]] = None

    @field_validator('section')
    @classmethod
    def validate_section(cls, v: str) -> str:
        """Ensure section is not empty whitespace."""
        if not v.strip():
            raise ValueError('Section cannot be empty')
        return v.strip()

    model_config = {
        "json_schema_extra": {
            "example": {
                "doc_id": "NIST_SP_800-171r2",
                "doc_type": "compliance",
                "section": "3.1 Access Control",
                "page_start": 21,
                "page_end": 22,
                "content_type": "text"
            }
        }
    }
```

## Error Handling

### Exception Hierarchy
```python
class StandardsRAGException(Exception):
    """Base exception for StandardsRAG."""
    pass

class IngestionError(StandardsRAGException):
    """Error during PDF ingestion."""
    pass

class ChunkingError(StandardsRAGException):
    """Error during text chunking."""
    pass

class ValidationError(StandardsRAGException):
    """Error during validation phase."""
    pass

class RetrievalError(StandardsRAGException):
    """Error during retrieval phase."""
    pass

class GenerationError(StandardsRAGException):
    """Error during LLM generation."""
    pass
```

### Error Handling Pattern
```python
from loguru import logger

def process_pdf_safe(pdf_path: Path) -> Optional[List[Chunk]]:
    """Process PDF with proper error handling."""
    try:
        chunks = processor.process_pdf(pdf_path)
        return chunks
    except PDFExtractionError as e:
        logger.error(f"Failed to extract PDF {pdf_path.name}: {e}")
        return None
    except ChunkingError as e:
        logger.error(f"Failed to chunk document {pdf_path.name}: {e}")
        return None
    except Exception as e:
        logger.exception(f"Unexpected error processing {pdf_path.name}")
        raise IngestionError(f"Processing failed: {e}") from e
```

## Testing Strategy

### Test Structure
```
tests/
├── unit/              # Unit tests for individual functions
│   ├── test_chunking.py
│   ├── test_extraction.py
│   └── test_validation.py
├── integration/       # Integration tests across modules
│   ├── test_ingestion_pipeline.py
│   └── test_retrieval_pipeline.py
├── fixtures/          # Test data and fixtures
│   └── sample_pdfs/
└── conftest.py        # Pytest configuration
```

### Unit Test Example
```python
import pytest
from pathlib import Path
from ingest.processor import IngestionProcessor
from ingest.chunk_schema import Chunk

def test_chunk_text_basic():
    """Test basic text chunking."""
    processor = IngestionProcessor(output_dir=Path("/tmp"))
    text = "Short text that fits in one chunk."

    chunks = processor._chunk_text(text, max_length=1000)

    assert len(chunks) == 1
    assert chunks[0] == text

def test_chunk_text_respects_paragraphs():
    """Test that chunking preserves paragraph boundaries."""
    processor = IngestionProcessor(output_dir=Path("/tmp"))
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."

    chunks = processor._chunk_text(text, max_length=30)

    assert len(chunks) > 1
    assert "\n\n" not in chunks[0] or len(chunks[0]) <= 30

@pytest.mark.asyncio
async def test_process_pdf_creates_chunks(tmp_path, sample_pdf):
    """Test PDF processing creates valid chunks."""
    processor = IngestionProcessor(output_dir=tmp_path)

    chunks = processor.process_pdf(sample_pdf)

    assert len(chunks) > 0
    assert all(isinstance(c, Chunk) for c in chunks)
    assert all(c.metadata.doc_id for c in chunks)
```

### Integration Test Example
```python
def test_end_to_end_ingestion(tmp_path):
    """Test complete ingestion pipeline."""
    processor = IngestionProcessor(output_dir=tmp_path)
    pdf_dir = Path("data/raw_pdfs")

    # Process all PDFs
    all_chunks = processor.process_directory(pdf_dir)

    # Verify outputs
    assert len(all_chunks) > 0

    # Verify JSON files created
    output_files = list(tmp_path.glob("*.json"))
    assert len(output_files) > 0

    # Verify chunk structure
    for doc_id, chunks in all_chunks.items():
        assert all(c.chunk_id for c in chunks)
        assert all(c.metadata.doc_type in ["compliance", "regulatory", "engineering"]
                   for c in chunks)
```

## Logging Best Practices

### Structured Logging with Loguru
```python
from loguru import logger
import sys

# Configure logger (typically in main.py or config.py)
logger.remove()  # Remove default handler
logger.add(
    sys.stderr,
    format=config.LOG_FORMAT,
    level=config.LOG_LEVEL,
    colorize=True
)

# Add file logging for production
logger.add(
    "logs/standardsrag_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="30 days",
    level="INFO",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
)

# Usage in code
logger.info("Processing PDF",
            pdf_name=pdf_path.name,
            size_mb=pdf_path.stat().st_size / 1024 / 1024)

logger.debug("Chunk created",
             chunk_id=chunk.chunk_id,
             length=len(chunk.text))

logger.error("Failed to extract page",
             pdf=pdf_path.name,
             page=page_num,
             error=str(e))
```

## Future Phase Guidelines

### Phase 2: Storage Layer (Vector Store)

**Technologies:**
- Vector Store: Qdrant (local-first)
- Document Store: SQLite or PostgreSQL with pgvector
- Embeddings: sentence-transformers (local) or OpenAI/Cohere APIs

**Key Patterns:**
```python
from typing import List
import numpy as np

class VectorStore:
    """Interface for vector storage operations."""

    async def upsert_chunks(
        self,
        chunks: List[Chunk],
        embeddings: np.ndarray
    ) -> None:
        """Store chunks with their embeddings."""
        ...

    async def similarity_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        """Retrieve similar chunks."""
        ...
```

### Phase 3: Retrieval Layer

**Hybrid Search Strategy:**
1. Vector search (semantic similarity)
2. Keyword search (BM25)
3. Metadata filtering (doc_type, risk_level)
4. Reciprocal Rank Fusion to combine results
5. Reranking (optional, for top 3-5)

**Filters to Implement:**
- Document type filtering
- Risk level filtering
- Page range filtering
- Section-based filtering

### Phase 4: Validation Layer

**Validation Checks:**
1. **Coverage Check**: Does retrieved context contain answer?
2. **Confidence Scoring**: Are chunks relevant enough?
3. **Citation Verification**: Can all claims be cited?
4. **Threshold Enforcement**: Refuse if confidence < threshold

**Refusal Pattern:**
```python
if confidence_score < CONFIDENCE_THRESHOLD:
    return {
        "answer": "I don't have enough verified information to answer this safely.",
        "confidence": confidence_score,
        "refused": True,
        "reason": "Low confidence in retrieved context"
    }
```

### Phase 5: Generation Layer

**Prompt Template:**
```python
SYSTEM_PROMPT = """You are an assistant for enterprise compliance and security standards.
Your role is to provide accurate answers based ONLY on the provided context.

Rules:
- ONLY use information from the context
- Cite sources with [doc_id, page X]
- If context is insufficient, say so clearly
- Never infer or extrapolate beyond the context
- Maintain precision over comprehensiveness
"""

USER_PROMPT = """Context:
{context}

Question: {question}

Provide a concise answer with citations. If the context doesn't contain sufficient
information, acknowledge this limitation."""
```

**Generation Pattern:**
```python
from anthropic import AsyncAnthropic

async def generate_answer(
    query: str,
    chunks: List[Chunk],
    model: str = "claude-sonnet-4-5-20250929"
) -> Dict[str, Any]:
    """Generate answer using Claude with retrieved chunks."""

    client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    context = format_chunks_as_context(chunks)

    message = await client.messages.create(
        model=model,
        max_tokens=2048,
        temperature=0.0,  # Deterministic for consistency
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": USER_PROMPT.format(context=context, question=query)
        }]
    )

    return {
        "answer": message.content[0].text,
        "usage": {
            "input_tokens": message.usage.input_tokens,
            "output_tokens": message.usage.output_tokens
        },
        "model": message.model
    }
```

### Phase 6: API Layer

**FastAPI Patterns:**
```python
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel

app = FastAPI(title="StandardsRAG API")

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    filters: Optional[Dict[str, Any]] = None
    top_k: int = Field(default=5, ge=1, le=10)

class QueryResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]
    confidence: float
    refused: bool
    usage: Dict[str, int]

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(
    request: QueryRequest,
    pipeline = Depends(get_rag_pipeline)
):
    """Query the RAG system."""
    try:
        result = await pipeline.run(
            query=request.query,
            filters=request.filters,
            top_k=request.top_k
        )
        return result
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail="Internal error")
```

### Phase 7: Observability

**Metrics to Track:**
- Query latency (p50, p95, p99)
- Retrieval time vs generation time
- Token usage (input/output)
- Cost per query
- Refusal rate
- Cache hit rates
- Error rates by type

**Cost Tracking:**
```python
def calculate_cost(usage: Dict[str, int], model: str) -> float:
    """Calculate API cost for query."""
    # Claude Sonnet 4.5 pricing (as of Jan 2025)
    PRICING = {
        "claude-sonnet-4-5-20250929": {
            "input": 3.00 / 1_000_000,   # $3 per million input tokens
            "output": 15.00 / 1_000_000  # $15 per million output tokens
        }
    }

    rates = PRICING.get(model, PRICING["claude-sonnet-4-5-20250929"])
    cost = (usage["input_tokens"] * rates["input"] +
            usage["output_tokens"] * rates["output"])

    logger.info("Query cost calculated",
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                cost_usd=f"${cost:.4f}")

    return cost
```

## Environment Variables (Future Phases)

Create `.env` file for local development:
```bash
# API Keys (Phase 5+)
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...  # If using for embeddings

# Database (Phase 2+)
DATABASE_URL=sqlite:///./standardsrag.db
# Or: postgresql+asyncpg://user:pass@localhost:5432/standardsrag

# Vector Store (Phase 2+)
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_COLLECTION=standards_chunks

# Application (Phase 6+)
ENVIRONMENT=development
LOG_LEVEL=INFO
API_V1_PREFIX=/api/v1

# RAG Configuration
CHUNK_SIZE=1000
MAX_CHUNK_SIZE=2000
RETRIEVAL_TOP_K=5
CONFIDENCE_THRESHOLD=0.7

# Cost Control (Phase 7)
MAX_TOKENS_PER_QUERY=2048
ENABLE_CACHING=true
CACHE_TTL_SECONDS=3600
```

## Important Notes

- Phase 1 is complete but future phases (storage, retrieval, validation, generation, API) are placeholder modules
- The system uses uv for dependency management (uv.lock exists alongside requirements.txt)
- Logging uses loguru with custom formatting defined in config.py
- Tables are extracted as separate chunks with markdown-style formatting
- Section detection is heuristic-based (looks for numbered sections in first few lines)
- **No agents, no tools**: Keep the architecture deliberately simple
- **Local-first**: All future phases should support local execution without cloud dependencies (though cloud options can be available)
