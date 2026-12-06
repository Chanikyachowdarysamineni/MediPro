"""
Independent Unit Tests for CPS Thresholds, Hard Alert Gate & Lab Panel Validation (Phases 7 & 8)
"""

import pytest
from backend.app.services.verification_service import VerificationService
from backend.app.services.document_service import DocumentService
from backend.app.services.fhir_service import FHIRService


def test_cps_high_score_with_critical_alert_fails_validity():
    # 9 preserved clinical facts, 1 altered dosage (81 mg -> 82 mg) -> CPS >= 85 yet must FAIL
    orig = (
        "Take metformin 500 mg twice daily with food. BP 120/80 mmHg. HR 72 bpm. Temp 98.6. "
        "No chest pain. No fever. Glucose 110 mg/dL. Potassium 4.0 mEq/L. Take aspirin 81 mg daily."
    )
    bad = (
        "Take metformin 500 mg twice daily with food. BP 120/80 mmHg. HR 72 bpm. Temp 98.6. "
        "No chest pain. No fever. Glucose 110 mg/dL. Potassium 4.0 mEq/L. Take aspirin 82 mg daily."
    )
    res = VerificationService.verify_clinical_fidelity(orig, bad)
    assert res["cps"] >= 85.0
    assert len(res["critical_alerts"]) >= 1
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True


def test_cps_low_score_with_zero_critical_alerts_fails_validity():
    # No discrete numeric/drug/negation facts, but completely unrelated output -> low CPS (< 85) & 0 alerts
    orig = "Patient suffers from chronic seasonal rhinitis and mild headache."
    bad = "Mountain weather forecast predicts sunny skies tomorrow morning."
    res = VerificationService.verify_clinical_fidelity(orig, bad)
    assert len(res["critical_alerts"]) == 0
    assert res["cps"] < 85.0
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True


def test_cps_high_score_with_zero_critical_alerts_passes_validity():
    orig = "Take metformin 500 mg twice daily with food. No pneumonia."
    good = "Take metformin 500 mg twice daily with food. No pneumonia."
    res = VerificationService.verify_clinical_fidelity(orig, good)
    assert res["cps"] >= 85.0
    assert len(res["critical_alerts"]) == 0
    assert res["is_clinically_valid"] is True


def test_cps_missing_and_altered_dosage_and_units():
    assert VerificationService.verify_clinical_fidelity("Take 500 mg daily.", "Take daily.")["is_clinically_valid"] is False
    assert VerificationService.verify_clinical_fidelity("Take 500 mg daily.", "Take 250 mg daily.")["is_clinically_valid"] is False
    assert VerificationService.verify_clinical_fidelity("TSH is 8.5 mIU/L.", "TSH is 8.5.")["is_clinically_valid"] is False


def test_cps_negation_uncertainty_and_contradictory_instructions():
    assert VerificationService.verify_clinical_fidelity("No evidence of pneumonia.", "Shows pneumonia.")["is_clinically_valid"] is False
    assert VerificationService.verify_clinical_fidelity("Possible pulmonary embolism.", "Confirmed pulmonary embolism.")["is_clinically_valid"] is False
    assert VerificationService.verify_clinical_fidelity("Take with food.", "Take on an empty stomach.")["is_clinically_valid"] is False


def test_lab_panel_edge_cases_and_fhir_validation():
    text = (
        "• Glucose: 184 mg/dL [70 - 99]\n"
        "• Sodium: 139 mEq/L [136 - 145]\n"
        "• eGFR: 38 mL/min/1.73m2 [> 60]\n"
        "• Ferritin: 42 mg/dL\n"
        "• WBC: [4.5 - 11.0] High"
    )
    panels = DocumentService.parse_lab_panels(text)
    by_name = {p["test_name"]: p for p in panels}
    assert by_name["Glucose"]["abnormality_status"] == "HIGH"
    assert by_name["Sodium"]["abnormality_status"] == "NORMAL"
    assert by_name["eGFR"]["abnormality_status"] == "LOW"
    assert by_name["Ferritin"]["abnormality_status"] == "UNKNOWN"
    assert "WBC" not in by_name  # Missing patient value must NOT treat 4.5 from reference range as measured value

    missing = DocumentService.detect_missing_lab_values(text)
    assert len(missing) == 1 and missing[0]["test_name"] == "WBC" and missing[0]["abnormality_status"] == "MISSING_VALUE"

    bundle = FHIRService.generate_patient_bundle(
        document_id="doc-lab-val",
        filename="labs.pdf",
        original_text=text,
        simplified_text="Reviewed lab values.",
        preservation_score=100.0
    )
    assert FHIRService.validate_fhir_bundle(bundle)["valid"] is True

