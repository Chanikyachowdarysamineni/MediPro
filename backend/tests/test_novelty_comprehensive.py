"""
Comprehensive Novelty & Clinical Safety Validation Suite (Phase 16)
Covers Scenarios A–J plus boundary, failure, concurrency, and robustness tests:
A. Dosage Preservation
B. Negation Preservation
C. Diagnostic Uncertainty Preservation
D. Context-Aware Acronym Disambiguation (Neurology vs Cardiology + Abstention)
E. Lab Value Normalization (Measured Value vs Reference Range separation + UNKNOWN)
F. Contradictory Instructions Detection
G. Negation Scope Extraction with Adversative Termination
H. Knowledge Grounding & Safe Abstention
I. HL7 FHIR R4 Bundle Structural Validation & No-Fabrication
J. HIPAA Safe Harbor 18-Category PHI De-identification
Plus: Two-Pass Critic Auto-Repair, 4-Pillar Schedule Grounding, Literacy/Multilingual,
3-Level XAI Sensitivity Attribution, Unified Evaluation Report, Malformed/Empty/Long Docs, Concurrency.
"""

import io
from concurrent.futures import ThreadPoolExecutor
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.ml.clinical_fact_extractor import ClinicalFactExtractor
from backend.app.services.simplification_service import SimplificationService
from backend.app.services.acronym_disambiguator import AcronymDisambiguator
from backend.app.services.retrieval_service import RetrievalService
from backend.app.services.document_service import DocumentService
from backend.app.services.verification_service import VerificationService
from backend.app.services.phi_service import PHIService
from backend.app.services.fhir_service import FHIRService
from backend.app.services.evaluation_service import EvaluationService
from backend.app.services.explanation_service import ExplanationService
from backend.app.core.exceptions import DocumentProcessingException, FileValidationException

client = TestClient(app)


# A. Dosage Preservation
def test_a_dosage_preservation():
    orig = "Take metformin 500 mg twice daily."
    res = SimplificationService.generate_simplification(orig)
    simp = res["simplified_text"].lower()
    assert "metformin" in simp
    assert "500 mg" in simp
    assert "twice daily" in simp or "twice a day" in simp
    ver = VerificationService.verify_clinical_fidelity(orig, res["simplified_text"])
    assert ver["is_clinically_valid"] is True
    assert ver["dimension_scores"]["dosage_preservation"] == 100.0


# B. Negation Preservation
def test_b_negation_preservation():
    orig = "No evidence of pneumonia."
    res = SimplificationService.generate_simplification(orig)
    assert any(n in res["simplified_text"].lower() for n in ["no evidence of", "no", "not", "without"])
    ver = VerificationService.verify_clinical_fidelity(orig, "Patient has pneumonia.")
    assert ver["is_clinically_valid"] is False
    assert ver["dimension_scores"]["negation_preservation"] < 100.0


# C. Diagnostic Uncertainty
def test_c_diagnostic_uncertainty():
    orig = "Possible pulmonary embolism."
    res = SimplificationService.generate_simplification(orig)
    assert "possible" in res["simplified_text"].lower()
    ver_bad = VerificationService.verify_clinical_fidelity(orig, "Confirmed pulmonary embolism.")
    assert ver_bad["is_clinically_valid"] is False
    assert ver_bad["requires_human_review"] is True
    assert any("uncertainty" in a.lower() for a in ver_bad["critical_alerts"])


# D. Acronym Disambiguation (Neurology vs Cardiology + Abstention)
def test_d_acronym_disambiguation():
    neuro_res = AcronymDisambiguator.disambiguate_with_details(
        "Neurology consult: MRI brain shows demyelinating lesions consistent with MS relapse."
    )
    card_res = AcronymDisambiguator.disambiguate_with_details(
        "Cardiology echo: diastolic murmur at apex suggests MS with reduced mitral valve area."
    )
    ambig_res = AcronymDisambiguator.disambiguate_with_details(
        "History of MS."
    )
    assert "multiple sclerosis" in neuro_res["acronyms"][0]["predicted_expansion"].lower()
    assert "mitral stenosis" in card_res["acronyms"][0]["predicted_expansion"].lower()
    assert ambig_res["acronyms"][0]["requires_clarification"] is True
    assert ambig_res["clarification_needed_count"] >= 1


# E. Lab Value Normalization & Reference Range Separation
def test_e_lab_value_normalization():
    lab_text = (
        "Laboratory Panel:\n"
        "• WBC: 14.8 10*3/uL [4.5 - 11.0] High\n"
        "• eGFR: 38 mL/min/1.73m2 [> 60] Low\n"
        "• Sodium: 139 mEq/L [136 - 145] Normal\n"
        "• Ferritin: 42 mg/dL"
    )
    panels = DocumentService.parse_lab_panels(lab_text)
    by_name = {p["test_name"]: p for p in panels}
    assert by_name["WBC"]["measured_value"] == "14.8"
    assert by_name["WBC"]["reference_range"].startswith("4.5 - 11.0")
    assert by_name["WBC"]["abnormality_status"] == "HIGH"
    assert by_name["eGFR"]["measured_value"] == "38"
    assert by_name["eGFR"]["abnormality_status"] == "LOW"
    assert by_name["Sodium"]["abnormality_status"] == "NORMAL"
    assert by_name["Ferritin"]["abnormality_status"] == "UNKNOWN"


# F. Contradictory Instructions Detection
def test_f_contradictory_instructions():
    orig = "Take this medication with food."
    bad_simp = "Take this medication on an empty stomach."
    ver = VerificationService.verify_clinical_fidelity(orig, bad_simp)
    assert ver["is_clinically_valid"] is False
    assert ver["requires_human_review"] is True
    assert any("instruction" in f["category"] for f in ver["findings"])


# G. Negation Scope with Adversative Termination
def test_g_negation_scope_adversative():
    text = "Patient denies chest pain or fever, but reports persistent headache."
    scope = ClinicalFactExtractor.extract_negation_scope(text)
    neg_joined = " ".join(scope["negated_concepts"]).lower()
    aff_joined = " ".join(scope["affirmed_concepts"]).lower()
    assert "chest pain" in neg_joined
    assert "fever" in neg_joined
    assert "headache" in aff_joined
    assert "headache" not in neg_joined


# H. Knowledge Grounding & Abstention
def test_h_knowledge_grounding_abstention():
    unknown = RetrievalService.retrieve_explanation("xenoimmunoneuropathy")
    assert unknown["grounded_in_kb"] is False
    assert "requires clinician review" in unknown["definition"].lower()

    known = RetrievalService.retrieve_explanation("hypertension", context="Patient has severe hypertension and high blood pressure.")
    assert known["grounded_in_kb"] is True
    assert "medlineplus" in known["source_url"].lower()
    assert known["context_relevance"] > 0.0
    assert known["supporting_evidence"]


# I. HL7 FHIR R4 Bundle Validation & Real Endpoint Retrieval
def test_i_fhir_export_and_validation():
    orig = "Diagnosis: Hypertension. Take lisinopril 10 mg once daily.\n• Glucose: 184 mg/dL [70 - 99] High"
    simp = "Diagnosis: High blood pressure (hypertension). Take lisinopril 10 mg once daily."
    bundle = FHIRService.generate_patient_bundle(
        document_id="doc-fhir-test",
        filename="clinic_note.pdf",
        original_text=orig,
        simplified_text=simp,
        detected_terms=[{"term": "lisinopril", "category": "medication", "plain_language": "blood pressure medicine"}],
        preservation_score=100.0
    )
    validation = FHIRService.validate_fhir_bundle(bundle)
    assert validation["valid"] is True
    assert validation["errors"] == []
    rtypes = {e["resource"]["resourceType"] for e in bundle["entry"]}
    assert {"Composition", "DiagnosticReport", "MedicationStatement", "Observation", "Provenance"}.issubset(rtypes)

    api_res = client.post("/api/v1/fhir/bundle", json={
        "document_id": "doc-fhir-test",
        "original_text": orig,
        "simplified_text": simp,
        "filename": "clinic_note.pdf",
        "preservation_score": 100.0
    })
    assert api_res.status_code == 200
    assert api_res.json()["validation"]["valid"] is True


# J. PHI Redaction Across Extended Safe Harbor Categories Preserving Clinical Facts
def test_j_phi_18_categories_and_fact_preservation():
    raw = (
        "Patient Name: Jane Doe. Dr. John Smith. DOB: 04/12/1980. Age: 92 years old. "
        "MRN: MRN-884210. Phone: (555) 234-5678. Fax: 555-987-6543. "
        "Email: jane.doe@example.com. SSN: 123-45-6789. Address: 742 Evergreen Terrace Street. "
        "ZIP: 10001. Insurance ID: POL99281. Account No: ACC44551. License No: DL987654. "
        "VIN: 1HGCM82633A004352. Device Serial: SN99112233. Portal: https://portal.hospital.org/u/12 "
        "IP: 192.168.10.25. Biometric ID: BIO77881. Encounter ID: ENC55123. "
        "Clinical Note: Prescribed metformin 500 mg twice daily for Type 2 Diabetes. Glucose: 180 mg/dL."
    )
    res = PHIService.deidentify(raw, mode="pseudonymize")
    deid = res["deidentified_text"]
    assert len(res["categories_covered"]) == 18
    assert res["phi_detected_count"] >= 14
    assert "Jane Doe" not in deid
    assert "123-45-6789" not in deid
    assert "192.168.10.25" not in deid
    assert "jane.doe@example.com" not in deid
    # Clinical facts MUST remain untouched
    assert "metformin 500 mg twice daily" in deid
    assert "180 mg/dL" in deid


# Two-Pass Auto-Repair, 4-Pillar Schedule Fidelity, Multilingual, XAI, Unified Evaluation
def test_two_pass_auto_repair_and_contradiction_flag():
    orig = "Take metformin 500 mg twice daily. No evidence of fracture. Suspect asthma."
    incomplete_draft = "Take medicine twice daily."
    rep = SimplificationService.two_pass_critic_repair(orig, incomplete_draft)
    assert rep["was_repaired"] is True
    assert "500 mg" in rep["repaired_text"]
    assert "metformin" in rep["repaired_text"].lower()

    # Contradiction cannot be silently marked safe
    contradictory = SimplificationService.two_pass_critic_repair(
        "Patient has hypertension. Take with food.",
        "Patient has hypotension. Take on an empty stomach."
    )
    assert contradictory["requires_human_review"] is True
    assert contradictory["repair_status"] == "requires_clinician_review"


def test_four_pillar_summary_and_no_fabricated_schedule():
    orig = "Diagnosis: Hypertension. Prescribed lisinopril 10 mg once daily in the morning."
    ps = SimplificationService.generate_pure_summary(orig)
    assert len(ps["sections"]) == 4
    schedule = ps["medication_schedule"]
    assert "Morning" in schedule and len(schedule["Morning"]) == 1
    assert len(schedule.get("Bedtime", [])) == 0  # Never invented unstated bedtime dose!
    assert "fact_preservation_score" in ps


def test_literacy_and_multilingual_preservation():
    orig = "Patient diagnosed with hypertension. Take lisinopril 10 mg twice daily with meals."
    g5 = SimplificationService.generate_simplification(orig, audience_level="grade_5")
    cg = SimplificationService.generate_simplification(orig, audience_level="caregiver")
    es = SimplificationService.generate_simplification(orig, language="es")
    assert "high blood pressure" in g5["simplified_text"].lower()
    assert "Caregiver Support Notes" in cg["simplified_text"]
    assert "dos veces al día" in es["simplified_text"].lower()
    assert "10 mg" in es["simplified_text"] and "lisinopril" in es["simplified_text"].lower()


def test_explainability_and_unified_evaluation_report():
    orig = "Patient has acute dyspnea and hypertension. Prescribed lisinopril 10 mg once daily."
    simp = "Patient has shortness of breath (dyspnea) and high blood pressure (hypertension). Take lisinopril 10 mg once daily."
    xai = ExplanationService.analyze_explainability(orig, simp)
    assert all(t.get("is_causal_proof") is False for t in xai["level_c_model_attribution"])
    assert "NOT constitute proof of clinical causality" in xai["interpretability_methodology"]

    rep = EvaluationService.generate_evaluation_report(orig, simp, reference_text=simp)
    assert "metrics" in rep and "limitations_and_disclaimers" in rep
    assert rep["metrics"]["sari"] is not None
    assert rep["metrics"]["critical_discrepancy_rate"] == 0.0


# Edge cases: Empty, Malformed PDF, Unsupported Format, Long Doc, Invalid API, Concurrency
def test_edge_cases_and_concurrency():
    with pytest.raises(DocumentProcessingException):
        DocumentService.process_file_bytes("empty.txt", b"")

    with pytest.raises(FileValidationException):
        DocumentService.process_file_bytes("bad.exe", b"MZ\x90\x00")

    with pytest.raises(Exception):
        DocumentService.process_file_bytes("corrupt.pdf", b"%PDF-1.4\n%%%CORRUPT_GARBAGE_BYTES")

    long_doc = ("Patient presents with hypertension and takes lisinopril 10 mg once daily. " * 60).strip()
    long_res = SimplificationService.generate_simplification(long_doc)
    assert "10 mg" in long_res["simplified_text"]

    bad_phi = client.post("/api/v1/phi/deidentify", json={"text": "   "})
    assert bad_phi.status_code == 400

    # Concurrent API safety check
    def _call_verify(_):
        return client.post("/api/v1/simplification/verify", json={
            "original_text": "Take lisinopril 10 mg once daily.",
            "simplified_text": "Take lisinopril 10 mg once daily."
        }).status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        codes = list(pool.map(_call_verify, range(6)))
    assert all(c == 200 for c in codes)
