"""
Unit Tests for NLP Pipeline, Terminology, RAG, Simplification, and Clinical Fact Verification
"""

import pytest
from backend.app.services.terminology_service import TerminologyService
from backend.app.services.retrieval_service import RetrievalService
from backend.app.services.simplification_service import SimplificationService
from backend.app.services.verification_service import VerificationService

def test_terminology_detection():
    text = "The patient presents with severe hypertension and bilateral edema. Prescribed metformin 500 mg bid."
    terms = TerminologyService.detect_terms(text)
    detected_names = [t["term"].lower() for t in terms]
    
    assert any("hypertension" in t for t in detected_names)
    assert any("edema" in t for t in detected_names)
    assert any("metformin" in t for t in detected_names)
    assert any("500 mg" in t for t in detected_names)
    assert any("bid" in t for t in detected_names)

def test_retrieval_explanation():
    exp = RetrievalService.retrieve_explanation("hypertension")
    assert "high blood pressure" in exp["plain_language"].lower()
    assert exp["grounded_in_kb"] is True
    assert "medlineplus" in exp["source_url"].lower()

def test_simplification_preserves_clinical_numbers_and_dosages():
    orig = "Patient with acute dyspnea and hypertension. Started on lisinopril 10 mg qd po."
    res = SimplificationService.generate_simplification(orig)
    simp = res["simplified_text"]

    # Must preserve dosage and medication
    assert "10 mg" in simp
    assert "once daily" in simp or "by mouth" in simp
    assert "high blood pressure" in simp or "shortness of breath" in simp

def test_verification_valid_preservation():
    orig = "Prescribed metformin 500 mg bid. No signs of myocardial infarction."
    good_simp = "Prescribed metformin (blood sugar medicine) 500 mg twice a day. No signs of heart attack."
    res = VerificationService.verify_clinical_fidelity(orig, good_simp)
    assert res["is_clinically_valid"] is True
    assert res["preservation"]["score"] == 100.0
    assert len(res["preservation"]["critical_alerts"]) == 0

def test_verification_detects_dosage_alteration():
    orig = "Prescribed metformin 500 mg bid."
    bad_simp = "Prescribed blood sugar medicine 250 mg twice a day."
    res = VerificationService.verify_clinical_fidelity(orig, bad_simp)
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True
    assert any("dosage" in a.lower() for a in res["preservation"]["critical_alerts"])

def test_verification_detects_dropped_negation():
    orig = "No evidence of acute myocardial infarction."
    bad_simp = "Patient has heart attack."
    res = VerificationService.verify_clinical_fidelity(orig, bad_simp)
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True
    assert any("negation" in a.lower() for a in res["preservation"]["critical_alerts"])

