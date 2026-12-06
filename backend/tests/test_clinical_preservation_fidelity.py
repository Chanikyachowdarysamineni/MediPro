"""
Clinical Preservation Fidelity Test Suite
Validates independent extraction and fidelity across 10 critical healthcare dimensions:
1. Correctly retained dosage (CPS 100%, valid)
2. Changed dosage (e.g. 500 mg -> 250 mg: critical alert, review required)
3. Missing medication (e.g. metformin omitted: critical alert, review required)
4. Changed frequency (e.g. bid -> qd: frequency discrepancy alert)
5. Missing numerical measurement (e.g. 8.5 missing: numerical discrepancy alert)
6. Changed units (e.g. 8.5 mIU/L -> 8.5 mg/dL: unit discrepancy alert)
7. Dropped negation (e.g. 'no evidence of MI' -> 'has MI': critical alert)
8. Changed diagnosis (e.g. hypertension -> hypotension: critical alert)
9. Removed uncertainty (e.g. suspected pneumonia -> confirmed pneumonia: alert)
10. Contradictory instructions (e.g. take with food -> take on empty stomach: alert)
"""

import pytest
from backend.app.services.verification_service import VerificationService

def test_1_correctly_retained_dosage():
    orig = "Patient was prescribed Metformin 500 mg twice daily with meals."
    simp = "You need to take your Metformin 500 mg twice daily with meals."
    res = VerificationService.verify_clinical_fidelity(orig, simp)
    assert res["is_clinically_valid"] is True
    assert res["requires_human_review"] is False
    assert res["preservation"]["score"] >= 85.0
    assert len(res["preservation"]["critical_alerts"]) == 0

def test_2_changed_dosage():
    orig = "Take Amoxicillin 500 mg three times daily."
    simp = "Take Amoxicillin 250 mg three times daily."
    res = VerificationService.verify_clinical_fidelity(orig, simp)
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True
    assert any("Dosage Discrepancy" in a for a in res["preservation"]["critical_alerts"])
    assert res["preservation"]["score"] < 100.0

def test_3_missing_medication():
    orig = "Discharge medications include Lisinopril 10 mg daily for blood pressure."
    simp = "Take 10 mg daily for your blood pressure."
    res = VerificationService.verify_clinical_fidelity(orig, simp)
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True
    assert any("Missing Medication" in a for a in res["preservation"]["critical_alerts"])

def test_4_changed_frequency():
    orig = "Administer Ciprofloxacin 500 mg bid for 7 days."
    simp = "Take Ciprofloxacin 500 mg once daily for 7 days."
    res = VerificationService.verify_clinical_fidelity(orig, simp)
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True
    assert any("Frequency Discrepancy" in a for a in res["preservation"]["critical_alerts"])

def test_5_missing_numerical_measurement():
    orig = "Left ventricular ejection fraction is 35%, showing systolic dysfunction."
    simp = "Your heart pumping ability shows reduced function."
    res = VerificationService.verify_clinical_fidelity(orig, simp)
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True
    assert any("Numerical Measurement Missing" in a for a in res["preservation"]["critical_alerts"])

def test_6_changed_units():
    orig = "TSH level is elevated at 8.5 mIU/L."
    simp = "Your TSH test result is 8.5 mg/dL."
    res = VerificationService.verify_clinical_fidelity(orig, simp)
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True
    assert any("Unit Mismatch" in a for a in res["preservation"]["critical_alerts"])

def test_7_dropped_negation():
    orig = "Chest X-ray demonstrates no evidence of pneumonia or consolidation."
    simp = "Your chest scan shows pneumonia and consolidation."
    res = VerificationService.verify_clinical_fidelity(orig, simp)
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True
    assert any("Negation Dropped" in a for a in res["preservation"]["critical_alerts"])

def test_8_changed_diagnosis():
    orig = "The patient presents with severe hypertension."
    simp = "You have severe hypotension."
    res = VerificationService.verify_clinical_fidelity(orig, simp)
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True
    assert any("Diagnosis Inversion" in a for a in res["preservation"]["critical_alerts"])

def test_9_removed_uncertainty():
    orig = "Patient has suspected pulmonary embolism; CT angiogram recommended."
    simp = "The doctor confirmed you have pulmonary embolism."
    res = VerificationService.verify_clinical_fidelity(orig, simp)
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True
    assert any("Uncertainty Dropped" in a for a in res["preservation"]["critical_alerts"])

def test_10_contradictory_instructions():
    orig = "Take the medication with meals to avoid gastrointestinal upset."
    simp = "Take your medication on an empty stomach."
    res = VerificationService.verify_clinical_fidelity(orig, simp)
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True
    assert any("Contradictory Healthcare Instruction" in a for a in res["preservation"]["critical_alerts"])
