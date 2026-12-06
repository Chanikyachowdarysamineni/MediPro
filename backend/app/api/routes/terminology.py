"""
Terminology Route
Provides medical terminology detection, context-aware explanation, and dictionary browsing.
"""

from fastapi import APIRouter, Depends, Query
from typing import List, Dict, Any, Optional
from backend.app.services.terminology_service import TerminologyService
from backend.app.services.retrieval_service import RetrievalService, CURATED_MEDLINEPLUS_KB
from backend.app.services.acronym_disambiguator import AcronymDisambiguator
from backend.app.models.schemas import (
    TerminologyDetectRequest, TerminologyDetectResponse,
    TerminologyExplainRequest, TerminologyExplainResponse,
    DetectedTermSchema,
    WordTokensAnalyzeRequest, WordTokensAnalyzeResponse,
    AcronymDisambiguateRequest, AcronymDisambiguateResponse
)

router = APIRouter(prefix="/terminology", tags=["Terminology"])

@router.post("/detect", response_model=TerminologyDetectResponse)
def detect_medical_terminology(req: TerminologyDetectRequest):
    terms = TerminologyService.detect_terms(req.text, threshold=req.threshold)
    mcs = TerminologyService.calculate_medical_complexity_score(req.text)
    
    # Attach plain language definitions and grounding provenance where available
    for t in terms:
        exp = RetrievalService.retrieve_explanation(t["term"], context=req.text)
        t["definition"] = exp.get("definition")
        t["plain_language"] = exp.get("plain_language")
        t["source_title"] = exp.get("source_title")
        t["source_url"] = exp.get("source_url")
        t["grounded_in_kb"] = exp.get("grounded_in_kb")
        t["grounding_status"] = exp.get("grounding_status")
        t["context_relevance"] = exp.get("context_relevance")
        t["supporting_evidence"] = exp.get("supporting_evidence")

    return {
        "terms": terms,
        "total_detected": len(terms),
        "medical_complexity_score": mcs
    }

@router.post("/explain", response_model=TerminologyExplainResponse)
def explain_terminology(req: TerminologyExplainRequest):
    return RetrievalService.retrieve_explanation(req.term, context=req.context)

@router.post("/disambiguate", response_model=AcronymDisambiguateResponse)
def disambiguate_acronyms(req: AcronymDisambiguateRequest):
    """
    Context-aware disambiguation of polysemous clinical acronyms (MS, PE, CA, MI, CVA, DM, PT, RA)
    with confidence scoring, alternative senses, supporting terms, and clarification abstention.
    """
    return AcronymDisambiguator.disambiguate_with_details(req.text)

@router.post("/analyze-words", response_model=WordTokensAnalyzeResponse)
def analyze_words(req: WordTokensAnalyzeRequest):
    """
    Exhaustive word-by-word token analyzer.
    Checks, identifies, classifies, and assesses complexity and preservation for every single word.
    """
    return TerminologyService.analyze_word_tokens(req.text, summary_text=req.summary_text)

@router.get("/dictionary")
def browse_dictionary(query: Optional[str] = Query(None), limit: int = Query(5000)):
    """Provides dictionary entries for the frontend /terminology page. Returns ALL entries by default."""
    RetrievalService.initialize_kb()
    entries = RetrievalService._kb_entries

    if query:
        q_lower = query.lower()
        filtered = [
            e for e in entries
            if q_lower in e["term"].lower() or q_lower in e.get("plain_language", "").lower()
               or q_lower in e.get("definition", "").lower()
        ]
        return filtered[:limit]

    # Return all entries (no arbitrary cap) up to the requested limit
    return entries[:limit]

