"""
Application Configuration
Loads settings from environment variables or .env with safe defaults.
"""

import os
from typing import List
from pydantic import BaseModel

class Settings(BaseModel):
    PROJECT_NAME: str = "Explainable NLP for Medical Simplification"
    VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api/v1"
    
    # Environment
    ENV: str = os.getenv("ENV", "development")
    DEBUG: bool = os.getenv("DEBUG", "true").lower() in ("true", "1", "yes")
    
    # Database
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", 
        "postgresql+psycopg2://postgres:postgres@localhost:5432/medsimplify"
    )
    SQLITE_FALLBACK_URL: str = "sqlite:///./data/medsimplify.db"
    
    # CORS
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "*"
    ]
    
    # Paths
    BASE_DIR: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    DATASET_DIR: str = os.getenv("DATASET_DIR", os.path.join(BASE_DIR, "frontend", "datasets"))
    DATA_DIR: str = os.getenv("DATA_DIR", os.path.join(BASE_DIR, "backend", "data"))
    PROCESSED_DATA_DIR: str = os.path.join(DATA_DIR, "processed")
    KNOWLEDGE_BASE_DIR: str = os.path.join(DATA_DIR, "knowledge_base")
    MODELS_DIR: str = os.path.join(BASE_DIR, "backend", "models")
    CHECKPOINTS_DIR: str = os.getenv("CHECKPOINTS_DIR", os.path.join(MODELS_DIR, "checkpoints"))
    
    # File Limits
    MAX_UPLOAD_SIZE: int = 25 * 1024 * 1024  # 25 MB
    ALLOWED_EXTENSIONS: List[str] = [
        "pdf", "docx", "doc", "txt", "rtf", "csv", "tsv", "json",
        "png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif", "gif"
    ]
    
    # NLP & ML Models
    EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    SIMPLIFICATION_MODEL_NAME: str = os.getenv("SIMPLIFICATION_MODEL_NAME", "google/flan-t5-base")
    FALLBACK_MODEL_NAME: str = "t5-small"
    SPACY_MODEL: str = "en_core_web_sm"
    
    # OCR
    TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", "")
    
    # Device
    DEVICE: str = "cpu"  # Will be dynamically selected in ML modules if cuda is available

settings = Settings()

