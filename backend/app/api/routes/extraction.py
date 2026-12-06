"""
Document Extraction & Layout Analysis Route
Exposes digital/OCR page extraction plus structured layout reconstruction,
clinical section detection, and normalized lab panel interpretation.
"""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from typing import Dict, Any, List
from sqlalchemy.orm import Session

from backend.app.database.connection import get_db
from backend.app.database.repositories import DocumentRepository
from backend.app.services.document_service import DocumentService
from backend.app.models.schemas import DocumentExtractRequest, DocumentExtractResponse

router = APIRouter(prefix="/documents", tags=["Extraction"])


class LayoutAnalyzeRequest(BaseModel):
    text: str


@router.post("/extract", response_model=DocumentExtractResponse)
def extract_document(req: DocumentExtractRequest, db: Session = Depends(get_db)):
    doc = DocumentRepository.get_document(db, req.document_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    full_text = "\n\n".join([p.extracted_text for p in doc.pages if p.extracted_text])
    return {
        "document_id": doc.id,
        "page_count": len(doc.pages),
        "full_text": full_text,
        "pages": doc.pages
    }


@router.post("/analyze-layout", response_model=Dict[str, Any])
def analyze_document_layout(req: LayoutAnalyzeRequest):
    """
    Analyzes clinical text to extract structured laboratory panels (HIGH / LOW / NORMAL / UNKNOWN)
    and clinical document sections without confusing reference ranges with measured values.
    """
    lab_panels = DocumentService.parse_lab_panels(req.text)
    sections = DocumentService.detect_document_sections(req.text)
    normalized_text = DocumentService.normalize_lab_panels(req.text)
    return {
        "lab_panels": lab_panels,
        "sections": sections,
        "normalized_text": normalized_text,
        "total_labs_detected": len(lab_panels)
    }
