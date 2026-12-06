"""
HL7 FHIR R4 Interoperability Routes
Provides validated FHIR R4 document bundle generation and retrieval.
"""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import Dict, List, Any, Optional
from sqlalchemy.orm import Session

from backend.app.database.connection import get_db
from backend.app.database.repositories import DocumentRepository
from backend.app.models.database_models import Simplification
from backend.app.services.fhir_service import FHIRService

router = APIRouter(prefix="/fhir", tags=["HL7 FHIR Interoperability"])


class FHIRBundleRequest(BaseModel):
    document_id: str
    original_text: str
    simplified_text: str
    filename: Optional[str] = "Clinical_Document"
    detected_terms: Optional[List[Dict[str, Any]]] = []
    preservation_score: Optional[float] = 100.0


@router.post("/bundle", response_model=Dict[str, Any])
async def create_fhir_bundle(req: FHIRBundleRequest):
    """Generate and structurally validate an HL7 FHIR R4 Bundle."""
    bundle = FHIRService.generate_patient_bundle(
        document_id=req.document_id,
        filename=req.filename or "Clinical_Document",
        original_text=req.original_text,
        simplified_text=req.simplified_text,
        detected_terms=req.detected_terms,
        preservation_score=req.preservation_score if req.preservation_score is not None else 100.0
    )
    validation = FHIRService.validate_fhir_bundle(bundle)
    return {
        **bundle,
        "validation": validation
    }


@router.get("/bundle/{document_id}", response_model=Dict[str, Any])
async def get_fhir_bundle_by_doc(document_id: str, db: Session = Depends(get_db)):
    """Retrieve saved document and simplification and export as validated FHIR R4 Bundle."""
    doc = DocumentRepository.get_document(db, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    simp = (
        db.query(Simplification)
        .filter(Simplification.document_id == document_id)
        .order_by(Simplification.created_at.desc())
        .first()
    )
    orig_text = simp.original_text if simp else (doc.pages[0].extracted_text if doc.pages else "")
    simp_text = simp.simplified_text if simp else orig_text

    bundle = FHIRService.generate_patient_bundle(
        document_id=doc.id,
        filename=doc.filename,
        original_text=orig_text,
        simplified_text=simp_text,
        preservation_score=100.0
    )
    validation = FHIRService.validate_fhir_bundle(bundle)
    return {
        **bundle,
        "validation": validation
    }
