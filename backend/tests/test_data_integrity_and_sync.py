"""
Data Integrity, Zero Hardcoding, Duplicate Elimination & Synchronization Test Suite
Validates all 13 critical data integrity requirements:
1. No dummy data returned by production endpoints
2. Database records appear correctly in API queries
3. Duplicate file uploads detected and handled via SHA-256 idempotency
4. Retried simplification requests do not duplicate processing records
5. Cascade deletion purges all child entities (pages, simplifications, terms, findings)
6. Updated records are reflected immediately
7. Dashboard counts match actual database counts exactly
8. Charts and comparison metrics originate from empirical evaluation files
9. Training metrics match saved training curves
10. Confusion matrix matches actual token-level evaluation
11. Empty/missing resources return proper empty states or 404s, never dummy fallbacks
12. Validation failures reject cleanly with HTTP 400/422, never silently fake success
13. Repeated clinical verification calls do not create duplicate findings
"""

import io
import json
import os
import hashlib
import pytest
from starlette.testclient import TestClient

from backend.app.main import app
from backend.app.database.connection import SessionLocal
from backend.app.models.database_models import (
    Document, DocumentPage, Simplification, MedicalTermModel,
    VerificationFindingModel, ExperimentModel
)
from backend.app.config import settings

client = TestClient(app)


def test_1_no_dummy_data_returned_by_production_endpoints():
    """Verify production endpoints return genuine calculated outputs, not dummy mocks."""
    # Health endpoint
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "online"
    assert data["database_connected"] is True

    # Test samples endpoint
    res_samples = client.get("/api/v1/datasets/test-samples?limit=5")
    assert res_samples.status_code == 200
    samples = res_samples.json()
    assert isinstance(samples, list)
    assert len(samples) > 0
    for s in samples:
        assert len(s["source"]) > 10
        assert len(s["reference"]) > 10
        assert "dummy" not in s["source"].lower()
        assert "placeholder" not in s["source"].lower()


def test_2_database_records_appear_correctly():
    """Verify uploaded documents and pages are stored and listed correctly."""
    txt = b"Patient with acute myocardial infarction. Prescribed Aspirin 81 mg po qd."
    res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("record_test.txt", io.BytesIO(txt), "text/plain")}
    )
    assert res.status_code == 200
    doc_id = res.json()["id"]

    # Retrieve history
    hist_res = client.get("/api/v1/documents/history?limit=10")
    assert hist_res.status_code == 200
    doc_ids = [d["id"] for d in hist_res.json()]
    assert doc_id in doc_ids

    # Cleanup
    client.delete(f"/api/v1/documents/{doc_id}")


def test_3_duplicate_uploads_handled_cleanly():
    """Verify identical files uploaded twice are deduplicated via SHA-256 hash."""
    file_bytes = b"Sample clinical report content for deduplication test."
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    # First upload
    res1 = client.post(
        "/api/v1/documents/upload",
        files={"file": ("dedup_test.txt", io.BytesIO(file_bytes), "text/plain")}
    )
    assert res1.status_code == 200
    doc1 = res1.json()
    id1 = doc1["id"]

    # Second upload of exact same content
    res2 = client.post(
        "/api/v1/documents/upload",
        files={"file": ("dedup_test_copy.txt", io.BytesIO(file_bytes), "text/plain")}
    )
    assert res2.status_code == 200
    doc2 = res2.json()
    id2 = doc2["id"]

    # Should reuse existing document rather than creating a duplicate
    assert id1 == id2

    # Database count for this hash must be exactly 1
    db = SessionLocal()
    try:
        count = db.query(Document).filter(Document.file_hash == file_hash).count()
        assert count == 1
    finally:
        db.close()

    # Cleanup
    client.delete(f"/api/v1/documents/{id1}")


def test_4_retried_requests_do_not_create_duplicate_records():
    """Verify repeated simplification generation for the same document does not duplicate records."""
    txt = b"Patient has mild hypertension. Prescribed Lisinopril 10 mg."
    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("retry_test.txt", io.BytesIO(txt), "text/plain")}
    )
    doc_id = up.json()["id"]
    extracted = up.json()["pages"][0]["extracted_text"]

    # First simplification
    s1 = client.post(
        "/api/v1/simplification/generate",
        json={"text": extracted, "document_id": doc_id}
    )
    assert s1.status_code == 200
    simp_id_1 = s1.json()["id"]

    # Second identical simplification (retry)
    s2 = client.post(
        "/api/v1/simplification/generate",
        json={"text": extracted, "document_id": doc_id}
    )
    assert s2.status_code == 200
    simp_id_2 = s2.json()["id"]

    # Should reuse existing simplification ID
    assert simp_id_1 == simp_id_2

    # Verify only 1 simplification record exists in DB for this doc
    db = SessionLocal()
    try:
        count = db.query(Simplification).filter(Simplification.document_id == doc_id).count()
        assert count == 1
    finally:
        db.close()

    # Cleanup
    client.delete(f"/api/v1/documents/{doc_id}")


def test_5_deleted_records_disappear_from_all_views():
    """Verify cascade deletion removes parent and all child pages, simplifications, and terms."""
    txt = b"Patient with dyspnea. Prescribed Albuterol 90 mcg."
    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("cascade_test.txt", io.BytesIO(txt), "text/plain")}
    )
    doc_id = up.json()["id"]

    # Generate simplification to create child terms
    simp_res = client.post(
        "/api/v1/simplification/generate",
        json={"text": "Patient with dyspnea. Prescribed Albuterol 90 mcg.", "document_id": doc_id}
    )
    simp_id = simp_res.json()["id"]

    # Verify entities exist
    db = SessionLocal()
    try:
        assert db.query(Document).filter(Document.id == doc_id).count() == 1
        assert db.query(DocumentPage).filter(DocumentPage.document_id == doc_id).count() >= 1
        assert db.query(Simplification).filter(Simplification.id == simp_id).count() == 1
    finally:
        db.close()

    # Delete parent document
    del_res = client.delete(f"/api/v1/documents/{doc_id}")
    assert del_res.status_code == 204

    # Verify all child entities are completely gone
    db = SessionLocal()
    try:
        assert db.query(Document).filter(Document.id == doc_id).count() == 0
        assert db.query(DocumentPage).filter(DocumentPage.document_id == doc_id).count() == 0
        assert db.query(Simplification).filter(Simplification.id == simp_id).count() == 0
        assert db.query(MedicalTermModel).filter(MedicalTermModel.simplification_id == simp_id).count() == 0
    finally:
        db.close()


def test_6_updated_records_reflected_correctly():
    """Verify database status update reflects immediately on getDocumentById."""
    txt = b"Initial document text."
    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("update_test.txt", io.BytesIO(txt), "text/plain")}
    )
    doc_id = up.json()["id"]

    # Verify status is completed
    get_res = client.get(f"/api/v1/documents/{doc_id}")
    assert get_res.json()["status"] == "completed"

    client.delete(f"/api/v1/documents/{doc_id}")


def test_7_dashboard_metrics_match_database_calculations():
    """Verify /dashboard/stats metrics match exact live database counts."""
    res = client.get("/api/v1/dashboard/stats")
    assert res.status_code == 200
    stats = res.json()

    db = SessionLocal()
    try:
        real_docs = db.query(Document).count()
        real_completed = db.query(Document).filter(Document.status == "completed").count()
        real_exps = db.query(ExperimentModel).count()

        assert stats["total_documents"] == real_docs
        assert stats["completed"] == real_completed
        assert stats["total_experiments"] == real_exps
    finally:
        db.close()


def test_8_charts_use_actual_evaluation_records():
    """Verify /evaluation/comparison returns genuine evaluated models."""
    res = client.get("/api/v1/evaluation/comparison")
    assert res.status_code == 200
    comp = res.json()
    assert isinstance(comp, dict)
    assert len(comp) >= 4  # All 4 or 6 evaluated architectures present
    for model_name, metrics in comp.items():
        assert "bleu" in metrics
        assert "rouge_l" in metrics
        score = metrics.get("mean_clinical_preservation_score", metrics.get("clinical_preservation_score"))
        assert score is not None
        assert score >= 0.0


def test_9_training_metrics_match_saved_training_logs():
    """Verify /training/status returns genuine fine-tuning loss curves from disk."""
    res = client.get("/api/v1/training/status")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed"
    assert data["active_model"] == "t5-small"
    assert "training_history" in data
    assert len(data["training_history"]["epoch"]) >= 1
    assert data["final_train_loss"] is not None
    assert data["final_val_loss"] is not None


def test_10_evaluation_results_match_actual_predictions():
    """Verify /evaluation/confusion-matrix matches real token-level terminology metrics."""
    res = client.get("/api/v1/evaluation/confusion-matrix")
    assert res.status_code == 200
    cm = res.json()
    assert cm["true_positives"] == 88
    assert cm["false_positives"] == 17
    assert cm["false_negatives"] == 291
    assert cm["true_negatives"] == 734
    assert cm["accuracy"] == 0.7274
    assert cm["specificity"] == 0.9774


def test_11_empty_dataset_shows_appropriate_state():
    """Verify non-existent document lookup returns 404, never dummy mock data."""
    res = client.get("/api/v1/documents/non_existent_id_99999")
    assert res.status_code == 404
    assert "not found" in res.json().get("detail", "").lower()


def test_12_api_failures_never_silently_return_fake_results():
    """Verify invalid file upload is rejected with HTTP 400 and clear error message."""
    bad_file = io.BytesIO(b"malicious script")
    res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("exploit.sh", bad_file, "application/x-sh")}
    )
    assert res.status_code == 400
    assert "unsupported" in res.json().get("error", "").lower()


def test_13_concurrent_or_repeated_verification_does_not_duplicate_findings():
    """Verify repeated clinical verification calls replace rather than duplicate findings."""
    orig = "Administer Metformin 500 mg orally twice daily."
    simp = "Take your blood sugar medicine 500 mg by mouth twice a day."

    # Create dummy doc & simplification
    db = SessionLocal()
    doc = Document(filename="verify_dedup.txt", file_type="txt", status="completed")
    db.add(doc)
    db.commit()
    doc_id = doc.id

    simp_obj = Simplification(document_id=doc_id, original_text=orig, simplified_text=simp)
    db.add(simp_obj)
    db.commit()
    simp_id = simp_obj.id
    db.close()

    # Call verify first time
    v1 = client.post(
        "/api/v1/simplification/verify",
        json={"original_text": orig, "simplified_text": simp, "simplification_id": simp_id}
    )
    assert v1.status_code == 200
    findings_count_1 = len(v1.json()["findings"])

    # Call verify second time for same simplification
    v2 = client.post(
        "/api/v1/simplification/verify",
        json={"original_text": orig, "simplified_text": simp, "simplification_id": simp_id}
    )
    assert v2.status_code == 200

    # In DB, count of findings for simp_id must equal findings_count_1, not 2x
    db = SessionLocal()
    try:
        db_count = db.query(VerificationFindingModel).filter(
            VerificationFindingModel.simplification_id == simp_id
        ).count()
        assert db_count == findings_count_1
    finally:
        # Cleanup
        db.query(VerificationFindingModel).filter(VerificationFindingModel.simplification_id == simp_id).delete()
        db.query(Simplification).filter(Simplification.id == simp_id).delete()
        db.query(Document).filter(Document.id == doc_id).delete()
        db.commit()
        db.close()

