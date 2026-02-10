"""
Central configuration for StandardsRAG.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_PDF_DIR = DATA_DIR / "raw_pdfs"
PROCESSED_CHUNKS_DIR = DATA_DIR / "processed_chunks"
VECTOR_DB_DIR = DATA_DIR / "vector_db"
DOC_DB_PATH = DATA_DIR / "documents.db"

# Qdrant configuration
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")  # Docker default
QDRANT_COLLECTION = "standards_chunks"

# PostgreSQL configuration
# Build DATABASE_URL from individual components or use DATABASE_URL directly
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "standardsrag")

# Construct PostgreSQL URL
POSTGRES_URL = os.getenv(
    "DATABASE_URL",
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# Fallback to SQLite if PostgreSQL not configured
USE_POSTGRES = os.getenv("USE_POSTGRES", "true").lower() == "true"

# Chunking parameters
DEFAULT_CHUNK_SIZE = 1000
MAX_CHUNK_SIZE = 2000

# Document type mapping
DOC_TYPE_MAP = {
    "NIST": "compliance",
    "ISO": "compliance",
    "wellarchitected": "engineering",
    "GDPR": "regulatory",
}

# Risk keyword lists (for future classification)
HIGH_RISK_KEYWORDS = [
    "authentication",
    "encryption",
    "access control",
    "authorization",
    "audit",
    "password",
    "cryptographic",
]

MEDIUM_RISK_KEYWORDS = [
    "monitoring",
    "logging",
    "backup",
    "recovery",
    "patch",
    "update",
]

# Logging configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)
