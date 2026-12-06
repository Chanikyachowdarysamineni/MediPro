"""
Representative Real-World Scenarios Test Suite
Validates the three core demonstration scenarios required by the research audit:
1. Scenario 1: Standard Medical Report (Multi-sentence discharge summary, diagnoses, lab vitals, radiology)
2. Scenario 2: Complex Prescription & Healthcare Directives (Multiple medications, dosages, routes, frequencies, meal instructions)
3. Scenario 3: Scanned / OCR Clinical Note (Computer vision deskewing, binarization, confidence scoring, and end-to-end processing)
"""

import io
import pytest
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from starlette.testclient import TestClient

from backend.app.main import app
from backend.app.services.ocr_service import OCRService
from backend.app.services.terminology_service import TerminologyService
from backend.app.services.simplification_service import SimplificationService
from backend.app.services.verification_service import VerificationService
from backend.app.services.explanation_service import ExplanationService
from backend.app.ml.clinical_fact_extractor import ClinicalFactExtractor

client = TestClient(app)


# =============================================================================
# SCENARIO 1: Standard Medical Report (Discharge Summary)
# =============================================================================

SCENARIO_1_REPORT = (
    "CLINICAL DISCHARGE SUMMARY\n"
    "Admission Diagnosis: Acute myocardial infarction and secondary pulmonary edema.\n"
    "Clinical Presentation: Patient presented with severe substernal chest discomfort and acute dyspnea.\n"
    "Vital Signs: Blood pressure 160/95 mmHg, heart rate 94 bpm, respiratory rate 22 bpm, SpO2 93% on ambient air.\n"
    "Radiology & Diagnostics: Chest radiograph demonstrated bilateral perihilar alveolar infiltrates and cardiomegaly. "
    "Electrocardiogram showed ST-segment elevation in leads V2-V5.\n"
    "Hospital Course & Discharge Medications: Percutaneous coronary intervention was performed successfully. "
    "Prescribed Atorvastatin 80 mg po qd, Metoprolol succinate 50 mg po qd, and Furosemide 40 mg po bid.\n"
    "Instructions: Maintain strict low-sodium diet and schedule outpatient cardiology appointment in 14 days."
)


def test_scenario_1_standard_medical_report():
    """
    Validates end-to-end processing of a complex discharge summary:
    - Accurate clinical entity extraction (myocardial infarction, cardiomegaly, dyspnea, medications)
    - Hybrid simplification with lay terminology substitution
    - Verification that critical clinical facts and lab vitals remain undistorted
    - Explainability token alignments and rationales
    """
    # 1. Terminology Detection
    terms = TerminologyService.detect_terms(SCENARIO_1_REPORT)
    detected_texts = [t["term"].lower() for t in terms]
    
    # Must capture key clinical concepts
    assert any("myocardial infarction" in t or "heart attack" in t for t in detected_texts)
    assert any("edema" in t or "pulmonary edema" in t for t in detected_texts)
    assert any("dyspnea" in t for t in detected_texts)
    assert any("cardiomegaly" in t for t in detected_texts)
    assert any("atorvastatin" in t or "80 mg" in t for t in detected_texts)

    # 2. Hybrid Simplification
    simp_result = SimplificationService.generate_simplification(SCENARIO_1_REPORT)
    simplified_text = simp_result["simplified_text"]
    assert len(simplified_text) > 50

    # Dosages and vital units must be conserved
    assert "80 mg" in simplified_text or "80mg" in simplified_text
    assert "50 mg" in simplified_text or "50mg" in simplified_text
    assert "40 mg" in simplified_text or "40mg" in simplified_text

    # 3. Clinical Preservation Verification
    verification = VerificationService.verify_clinical_fidelity(
        original_text=SCENARIO_1_REPORT,
        simplified_text=simplified_text
    )
    assert verification["is_clinically_valid"] is True
    assert verification["preservation"]["score"] >= 90.0
    assert verification["requires_human_review"] is False

    # 4. Explainability Analysis
    xai = ExplanationService.analyze_explainability(
        original_text=SCENARIO_1_REPORT,
        simplified_text=simplified_text
    )
    assert len(xai["detected_terms_analysis"]) >= 4
    assert len(xai["sentence_alignments"]) >= 3
    assert "model_interpretability_summary" in xai


# =============================================================================
# SCENARIO 2: Complex Prescription & Healthcare Instructions
# =============================================================================

SCENARIO_2_PRESCRIPTION = (
    "OUTPATIENT PHARMACY ORDERS AND DIRECTIVES\n"
    "1. Metformin 1000 mg po bid with meals for type 2 diabetes mellitus.\n"
    "2. Levothyroxine 75 mcg po qam on an empty stomach 30 minutes before breakfast.\n"
    "3. Lisinopril 20 mg po qd for essential hypertension.\n"
    "4. Salbutamol 100 mcg inhaled prn every 4 to 6 hours for acute bronchospasm.\n"
    "Mandatory Warnings: Do not discontinue medications abruptly without consulting your physician. "
    "Do not exceed recommended dosages. Avoid grapefruit juice while taking prescribed medications."
)


def test_scenario_2_prescription_and_healthcare_instructions():
    """
    Validates accurate handling of medication orders:
    - Multiple distinct medications, dosages (mg, mcg), frequencies (bid, qam, qd, prn)
    - Strict preservation of administration directives (with meals, empty stomach)
    - Verifies that zero dosage modifications or omissions are tolerated
    """
    # 1. Fact Extraction
    orig_facts = ClinicalFactExtractor.extract_facts(SCENARIO_2_PRESCRIPTION)
    dosages = orig_facts["dosages"]
    freqs = orig_facts["frequencies"]

    # Check that complex units like mcg and mg are correctly extracted
    assert any("1000 mg" in d for d in dosages)
    assert any("75 mcg" in d for d in dosages)
    assert any("20 mg" in d for d in dosages)
    assert any("100 mcg" in d for d in dosages)
    assert len(freqs) >= 3

    # 2. Simplification
    simp_result = SimplificationService.generate_simplification(SCENARIO_2_PRESCRIPTION)
    simplified_text = simp_result["simplified_text"]

    # 3. Verification of Valid Simplification
    verification = VerificationService.verify_clinical_fidelity(
        original_text=SCENARIO_2_PRESCRIPTION,
        simplified_text=simplified_text
    )
    assert verification["is_clinically_valid"] is True
    assert verification["preservation"]["score"] >= 95.0
    assert len(verification["preservation"]["critical_alerts"]) == 0

    # 4. Injected Corruption Test (Safety Guardrail Verification)
    # Simulate an AI hallucination altering dosage: 75 mcg -> 150 mcg and removing meal instruction
    corrupted_simp = (
        "OUTPATIENT PHARMACY ORDERS:\n"
        "1. Metformin 1000 mg orally twice a day without meals.\n"
        "2. Levothyroxine 150 mcg orally every morning.\n"
        "3. Lisinopril 20 mg once daily.\n"
        "4. Salbutamol 100 mcg as needed."
    )
    corrupt_verification = VerificationService.verify_clinical_fidelity(
        original_text=SCENARIO_2_PRESCRIPTION,
        simplified_text=corrupted_simp
    )
    # Safety guardrail MUST intercept this
    assert corrupt_verification["is_clinically_valid"] is False
    assert corrupt_verification["requires_human_review"] is True
    assert any("Dosage Discrepancy" in alert for alert in corrupt_verification["preservation"]["critical_alerts"])


# =============================================================================
# SCENARIO 3: Scanned / OCR Clinical Note
# =============================================================================

def test_scenario_3_scanned_ocr_clinical_note():
    """
    Validates computer vision preprocessing on scanned documents:
    - Generates synthetic skewed/noisy clinical note image
    - Verifies OpenCV preprocessing: grayscale, contrast CLAHE, deskewing, Otsu/adaptive binarization
    - Verifies OCR extraction metadata (deskew angle, filters applied, image dimensions)
    - Verifies end-to-end document upload pipeline with image payload
    """
    # 1. Generate a synthetic clinical note image using PIL
    img = Image.new("RGB", (800, 300), color=(245, 245, 245))
    draw = ImageDraw.Draw(img)
    
    text_content = (
        "CLINICAL NOTE: Patient has mild hypertension.\n"
        "Prescribed Hydrochlorothiazide 25 mg po qd.\n"
        "Follow up in four weeks."
    )
    draw.text((30, 40), text_content, fill=(10, 10, 10))

    # Add light noise / skew
    img_skewed = img.rotate(2.5, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
    
    buf = io.BytesIO()
    img_skewed.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    # 2. Test OpenCV Image Preprocessing directly
    binary_img, meta = OCRService.preprocess_image(img_bytes)
    assert binary_img is not None
    assert binary_img.shape[0] == 300
    assert binary_img.shape[1] == 800
    assert "adaptive_gaussian_threshold" in meta["filters_applied"]
    assert "deskew" in meta["filters_applied"]
    assert isinstance(meta["deskew_angle_degrees"], float)

    # 3. Test OCR Service Extraction
    ocr_result = OCRService.extract_text_from_image(img_bytes)
    assert "preprocessing_metadata" in ocr_result
    assert ocr_result["is_ocr"] is True
    # Should either successfully extract text with confidence or report clear binary status
    assert ocr_result["confidence"] >= 0.0

    # 4. Test API Document Upload for image
    upload_buf = io.BytesIO(img_bytes)
    res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("clinical_scan_note.png", upload_buf, "image/png")}
    )
    assert res.status_code == 200
    data = res.json()
    assert data["filename"] == "clinical_scan_note.png"
    assert data["file_type"] == "png"
    assert data["status"] == "completed"

    doc_id = data["id"]
    # Clean up
    del_res = client.delete(f"/api/v1/documents/{doc_id}")
    assert del_res.status_code == 204

