"""
Configuration settings for StandardsRAG
"""

from pathlib import Path
from typing import Literal

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_PDF_DIR = DATA_DIR / "raw_pdfs"
PROCESSED_CHUNKS_DIR = DATA_DIR / "processed_chunks"

# Ingestion settings (Phase 1)
DEFAULT_CHUNK_SIZE = 1000  # characters
MAX_CHUNK_SIZE = 2000

# Document type mapping
DOC_TYPE_MAP = {
    "NIST": "compliance",
    "ISO": "compliance",
    "wellarchitected": "engineering",
    "CELEX": "regulatory",
    "SBS": "compliance",
}

# Risk level keywords (for future use)
HIGH_RISK_KEYWORDS = [
    "critical",
    "security",
    "access control",
    "authentication",
    "authorization",
    "encryption",
    "vulnerability",
]

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
