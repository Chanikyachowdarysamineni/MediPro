"""
PHI De-Identification Routes
Provides HIPAA Safe Harbor endpoints for clinical text sanitization and audit.
"""

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from typing import Dict, List, Any, Optional

from backend.app.services.phi_service import PHIService

router = APIRouter(prefix="/phi", tags=["HIPAA De-Identification"])

class DeidentifyRequest(BaseModel):
    text: str = Field(..., description="Raw clinical text to de-identify")
    mode: str = Field("pseudonymize", description="'pseudonymize' or 'redact'")

class DeidentifyResponse(BaseModel):
    deidentified_text: str
    phi_detected_count: int
    safe_harbor_compliant: bool
    mode: str
    replacement_map: Dict[str, str]
    entities: List[Dict[str, Any]] = []
    categories_covered: List[str] = []
    hipaa_operational_notice: Optional[str] = None

class ReidentifyRequest(BaseModel):
    text: str = Field(..., description="Pseudonymized text")
    replacement_map: Dict[str, str] = Field(..., description="Authorized replacement mapping")

class ReidentifyResponse(BaseModel):
    reidentified_text: str

@router.post("/deidentify", response_model=DeidentifyResponse)
async def deidentify_clinical_text(req: DeidentifyRequest):
    """Sanitize clinical text across 18 HIPAA Safe Harbor identifier categories."""
    if not req.text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text cannot be empty"
        )
    result = PHIService.deidentify(req.text, mode=req.mode)
    return DeidentifyResponse(
        deidentified_text=result["deidentified_text"],
        phi_detected_count=result["phi_detected_count"],
        safe_harbor_compliant=result["safe_harbor_compliant"],
        mode=result["mode"],
        replacement_map=result["replacement_map"],
        entities=result.get("entities", []),
        categories_covered=result.get("categories_covered", []),
        hipaa_operational_notice=result.get("hipaa_operational_notice")
    )

@router.post("/reidentify", response_model=ReidentifyResponse)
async def reidentify_clinical_text(req: ReidentifyRequest):
    """Re-identify pseudonymized text for authorized clinician audit."""
    reidentified = PHIService.reidentify(req.text, req.replacement_map)
    return ReidentifyResponse(reidentified_text=reidentified)
