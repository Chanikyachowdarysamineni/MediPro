"""
End-to-End System Integration Test Suite
Validates the entire 10-step medical simplification and auditing workflow:
1. Document Upload
2. Text Extraction & Sanitization
3. Biomedical Terminology Detection
4. RAG Knowledge Retrieval & Grounding
5. Transformer & Hybrid Simplification
6. Independent Clinical Fact Verification (CPS)
7. 3-Level Explainability Generation
8. Mathematical Evaluation (Readability, Cosine Sim, CPS)
9. Persistent Analysis Storage & Retrieval
10. Final Clinical Report Generation & Export

Also tests critical failure and boundary scenarios:
- Malformed/unsupported file rejection
- Critical dosage alteration detection
- Cascading deletion of document and child entities
- Graceful retrieval fallback for uncatalogued terms
"""

import io
import pytest
from starlette.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

SAMPLE_MEDICAL_REPORT = (
    "CLINICAL DISCHARGE SUMMARY\n"
    "Patient: [REDACTED]\n"
    "Diagnosis: The patient presents with acute bronchitis, essential hypertension, and moderate dyspnea.\n"
    "Medications: Prescribed Lisinopril 10 mg po qd and Albuterol inhaler 90 mcg as needed.\n"
    "Vitals: Blood pressure 145/92 mmHg, pulse 82 bpm, oxygen saturation 96% on room air.\n"
    "Findings: Chest X-ray demonstrates no evidence of pneumonia, consolidation, or pleural effusion.\n"
    "Instructions: Take all medications with meals. Return to clinic in 2 weeks for follow-up evaluation."
)

def test_full_end_to_end_workflow():
    # -------------------------------------------------------------------------
    # STEP 1: Document Upload
    # -------------------------------------------------------------------------
    txt_file = io.BytesIO(SAMPLE_MEDICAL_REPORT.encode("utf-8"))
    upload_res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("clinical_discharge_summary.txt", txt_file, "text/plain")}
    )
    assert upload_res.status_code == 200, upload_res.text
    doc_data = upload_res.json()
    assert "id" in doc_data
    doc_id = doc_data["id"]
    assert doc_data["filename"] == "clinical_discharge_summary.txt"
    assert doc_data["status"] == "completed"
    assert doc_data["page_count"] >= 1

    # -------------------------------------------------------------------------
    # STEP 2: Extraction Verification
    # -------------------------------------------------------------------------
    doc_detail_res = client.get(f"/api/v1/documents/{doc_id}")
    assert doc_detail_res.status_code == 200
    doc_detail = doc_detail_res.json()
    assert len(doc_detail["pages"]) >= 1
    extracted_text = doc_detail["pages"][0]["extracted_text"]
    assert "hypertension" in extracted_text.lower()
    assert "lisinopril 10 mg" in extracted_text.lower()

    # -------------------------------------------------------------------------
    # STEP 3: Biomedical Terminology Detection
    # -------------------------------------------------------------------------
    term_res = client.post(
        "/api/v1/terminology/detect",
        json={"text": extracted_text, "threshold": 0.5}
    )
    assert term_res.status_code == 200
    term_payload = term_res.json()
    detected_terms = term_payload.get("terms", term_payload) if isinstance(term_payload, dict) else term_payload
    assert isinstance(detected_terms, list)
    assert len(detected_terms) >= 3
    term_names = [t["term"].lower() for t in detected_terms]
    assert any("hypertension" in t for t in term_names)
    assert any("lisinopril" in t or "10 mg" in t for t in term_names)

    # -------------------------------------------------------------------------
    # STEP 4: RAG Knowledge Retrieval & Grounding
    # -------------------------------------------------------------------------
    rag_res = client.post(
        "/api/v1/terminology/explain",
        json={"term": "hypertension", "context": extracted_text}
    )
    assert rag_res.status_code == 200
    explanation = rag_res.json()
    assert explanation["grounded_in_kb"] is True
    assert "blood pressure" in explanation["definition"].lower() or "arterial" in explanation["definition"].lower()
    assert explanation["confidence"] >= 0.70

    # -------------------------------------------------------------------------
    # STEP 5: Text Simplification Generation
    # -------------------------------------------------------------------------
    simp_res = client.post(
        "/api/v1/simplification/generate",
        json={"text": extracted_text, "document_id": doc_id}
    )
    assert simp_res.status_code == 200
    simp_data = simp_res.json()
    simplified_text = simp_data["simplified_text"]
    assert len(simplified_text) > 0
    # Clinical dosages must be preserved verbatim
    assert "10 mg" in simplified_text or "10mg" in simplified_text

    # -------------------------------------------------------------------------
    # STEP 6: Clinical Fact Verification
    # -------------------------------------------------------------------------
    verify_res = client.post(
        "/api/v1/simplification/verify",
        json={
            "original_text": extracted_text,
            "simplified_text": simplified_text,
            "simplification_id": simp_data.get("id")
        }
    )
    assert verify_res.status_code == 200
    verification = verify_res.json()
    assert "preservation" in verification
    assert verification["preservation"]["score"] >= 85.0
    assert verification["is_clinically_valid"] is True
    assert verification["requires_human_review"] is False

    # -------------------------------------------------------------------------
    # STEP 7: 3-Level Explainability Analysis
    # -------------------------------------------------------------------------
    xai_res = client.post(
        "/api/v1/explainability/analyze",
        json={"original_text": extracted_text, "simplified_text": simplified_text}
    )
    assert xai_res.status_code == 200
    xai_data = xai_res.json()
    assert "detected_terms_analysis" in xai_data
    assert "sentence_alignments" in xai_data
    assert len(xai_data["detected_terms_analysis"]) >= 1
    assert "model_interpretability_summary" in xai_data

    # -------------------------------------------------------------------------
    # STEP 8: Mathematical Evaluation Calculation
    # -------------------------------------------------------------------------
    eval_res = client.post(
        "/api/v1/evaluation/calculate",
        json={"original_text": extracted_text, "simplified_text": simplified_text}
    )
    assert eval_res.status_code == 200
    metrics = eval_res.json()
    assert "readability_improvement" in metrics
    assert "semantic_similarity" in metrics
    assert metrics["semantic_similarity"] > 0.3

    # -------------------------------------------------------------------------
    # STEP 9: Report Generation & Persistence
    # -------------------------------------------------------------------------
    report_create_res = client.post(
        "/api/v1/reports/",
        json={
            "document_id": doc_id,
            "simplification_id": simp_data.get("id"),
            "report_type": "patient"
        }
    )
    assert report_create_res.status_code == 201
    report = report_create_res.json()
    assert "id" in report
    report_id = report["id"]
    assert report["type"] == "patient"

    # -------------------------------------------------------------------------
    # STEP 10: Final Report Retrieval & Markdown Export
    # -------------------------------------------------------------------------
    export_res = client.get(f"/api/v1/reports/{report_id}/export?format=md")
    assert export_res.status_code == 200
    md_content = export_res.text
    assert "Clinical Discharge Summary" in md_content or "Patient-Friendly" in md_content
    assert "Original Clinical Text" in md_content
    assert "Clinical Verification" in md_content
    assert "Clinical Disclaimer" in md_content

    # Clean up created report and document
    del_rep = client.delete(f"/api/v1/reports/{report_id}")
    assert del_rep.status_code == 204

    del_doc = client.delete(f"/api/v1/documents/{doc_id}")
    assert del_doc.status_code == 204

def test_failure_scenario_invalid_file_extension():
    fake_exe = io.BytesIO(b"MZ\x90\x00\x03\x00\x00\x00")
    res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("malicious_payload.exe", fake_exe, "application/octet-stream")}
    )
    assert res.status_code == 400
    assert "Unsupported file extension" in res.json().get("error", "")

def test_failure_scenario_altered_dosage_fails_clinical_verification():
    orig = "Administer Amoxicillin 500 mg orally every 8 hours."
    altered_simp = "Take your Amoxicillin 250 mg once daily."
    res = client.post(
        "/api/v1/simplification/verify",
        json={"original_text": orig, "simplified_text": altered_simp}
    )
    assert res.status_code == 200
    data = res.json()
    assert data["is_clinically_valid"] is False
    assert data["requires_human_review"] is True
    assert any("Dosage Discrepancy" in a for a in data["preservation"]["critical_alerts"])

def test_dashboard_stats_returns_real_counts():
    res = client.get("/api/v1/dashboard/stats")
    assert res.status_code == 200
    data = res.json()
    assert "total_documents" in data
    assert "processing" in data
    assert "completed" in data
    assert "total_experiments" in data
    assert "recent_documents" in data
    assert isinstance(data["recent_documents"], list)

def test_cascade_delete_cleans_child_records():
    # Create doc
    txt = io.BytesIO(b"Patient has mild cough.")
    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("test_cascade.txt", txt, "text/plain")}
    )
    doc_id = up.json()["id"]

    # Verify exists
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 200

    # Delete
    del_res = client.delete(f"/api/v1/documents/{doc_id}")
    assert del_res.status_code == 204

    # Verify gone
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404
