# Production Dockerfile for Explainable NLP Medical Backend
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    ENV=production

# Install essential system libraries for OpenCV, PyMuPDF, and Tesseract OCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    tesseract-ocr \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency specifications
COPY backend/requirements.txt /app/backend/requirements.txt

# Install python dependencies
RUN pip install --upgrade pip setuptools wheel && \
    pip install -r /app/backend/requirements.txt && \
    python -m spacy download en_core_web_sm

# Copy backend source code and datasets
COPY backend/ /app/backend/
COPY frontend/datasets/ /app/frontend/datasets/

# Create persistent data directories
RUN mkdir -p /app/backend/data/processed \
             /app/backend/data/knowledge_base \
             /app/backend/data/evaluation_results \
             /app/backend/models/checkpoints

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

