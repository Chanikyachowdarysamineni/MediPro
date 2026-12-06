"""
Explainability Route
"""

from fastapi import APIRouter
from backend.app.services.explanation_service import ExplanationService
from backend.app.models.schemas import (
    ExplainabilityAnalyzeRequest, ExplainabilityAnalyzeResponse
)

router = APIRouter(prefix="/explainability", tags=["Explainability"])

@router.post("/analyze", response_model=ExplainabilityAnalyzeResponse)
def analyze_model_explainability(req: ExplainabilityAnalyzeRequest):
    return ExplanationService.analyze_explainability(
        original_text=req.original_text,
        simplified_text=req.simplified_text
    )

