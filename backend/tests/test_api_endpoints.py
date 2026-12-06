"""
Integration Tests for FastAPI REST Endpoints
"""

import pytest
from fastapi.testclient import TestClient
from backend.app.main import app

@pytest.fixture(scope="module")
def client():
    return TestClient(app)

def test_health_endpoint(client):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "online"
    assert data["database_connected"] is True

def test_terminology_detect_endpoint(client):
    res = client.post("/api/v1/terminology/detect", json={
        "text": "The patient has hypertension and dyspnea. Prescribed lisinopril 10 mg qd."
    })
    assert res.status_code == 200
    data = res.json()
    assert data["total_detected"] > 0
    terms = [t["term"].lower() for t in data["terms"]]
    assert any("hypertension" in t for t in terms)

def test_terminology_explain_endpoint(client):
    res = client.post("/api/v1/terminology/explain", json={
        "term": "hypertension",
        "context": "Patient has severe hypertension."
    })
    assert res.status_code == 200
    data = res.json()
    assert "high blood pressure" in data["plain_language"].lower()

def test_simplification_generate_endpoint(client):
    res = client.post("/api/v1/simplification/generate", json={
        "text": "The patient presents with hypertension and acute dyspnea. Prescribed metformin 500 mg bid."
    })
    assert res.status_code == 200
    data = res.json()
    assert "high blood pressure" in data["simplified_text"].lower() or "500 mg" in data["simplified_text"]
    assert "id" in data and data["id"] is not None

def test_simplification_stream_endpoint(client):
    res = client.post("/api/v1/simplification/stream", json={
        "text": "Patient has hypertension. Prescribed lisinopril 10 mg qd."
    })
    assert res.status_code == 200
    assert "text/event-stream" in res.headers.get("content-type", "")
    content = res.text
    assert "data: " in content
    assert "token" in content
    assert "is_final" in content

def test_simplification_auto_repair_endpoint(client):
    # Candidate draft accidentally omitted dosage
    orig = "Prescribed lisinopril 20 mg daily. Denies chest pain."
    draft = "Take lisinopril daily."
    res = client.post("/api/v1/simplification/auto-repair", json={
        "original_text": orig,
        "draft_text": draft
    })
    assert res.status_code == 200
    data = res.json()
    assert data["was_repaired"] is True
    assert "20 mg" in data["repaired_text"] or "20mg" in data["repaired_text"]

def test_simplification_batch_endpoint(client):
    res = client.post("/api/v1/simplification/batch", json={
        "texts": [
            "Patient diagnosed with hypertension.",
            "Take lisinopril 10 mg once daily po."
        ]
    })
    assert res.status_code == 200
    data = res.json()
    assert data["total_processed"] == 2
    assert len(data["items"]) == 2
    assert "combined_simplified" in data

def test_simplification_verify_endpoint(client):
    res = client.post("/api/v1/simplification/verify", json={
        "original_text": "Prescribed metformin 500 mg bid. No myocardial infarction.",
        "simplified_text": "Prescribed metformin (blood sugar medicine) 500 mg twice a day. No heart attack."
    })
    assert res.status_code == 200
    data = res.json()
    assert data["is_clinically_valid"] is True
    assert data["preservation"]["score"] == 100.0

def test_evaluation_calculate_endpoint(client):
    res = client.post("/api/v1/evaluation/calculate", json={
        "original_text": "Patient has hypertension and acute dyspnea.",
        "simplified_text": "Patient has high blood pressure and shortness of breath.",
        "reference_text": "Patient has high blood pressure and breathing difficulty."
    })
    assert res.status_code == 200
    data = res.json()
    assert "original_readability" in data
    assert "simplified_readability" in data
    assert "semantic_similarity" in data
    assert data["rouge_l"] is not None

def test_explainability_analyze_endpoint(client):
    res = client.post("/api/v1/explainability/analyze", json={
        "original_text": "Patient diagnosed with hypertension. Take lisinopril 10 mg qd po.",
        "simplified_text": "Patient has high blood pressure. Take lisinopril 10 mg once daily by mouth."
    })
    assert res.status_code == 200
    data = res.json()
    assert len(data["detected_terms_analysis"]) > 0
    assert "medical_disclaimer" in data

def test_documents_history_endpoint(client):
    res = client.get("/api/v1/documents/history")
    assert res.status_code == 200
    assert isinstance(res.json(), list)

def test_datasets_endpoint(client):
    res = client.get("/api/v1/datasets")
    assert res.status_code == 200
    assert len(res.json()) >= 2

def test_dataset_records_endpoint(client):
    res = client.get("/api/v1/datasets/records?dataset=med-easi&split=test&limit=3")
    assert res.status_code == 200
    data = res.json()
    assert "records" in data
    assert len(data["records"]) == 3
    assert "source" in data["records"][0]
    assert "reference" in data["records"][0]

def test_clear_document_history_endpoint(client):
    res = client.delete("/api/v1/documents/history/clear")
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert "cleared_count" in data

def test_analyze_words_endpoint(client):
    text = "Patient with acute bronchitis takes amoxicillin 500mg twice daily. Denies shortness of breath."
    res = client.post("/api/v1/terminology/analyze-words", json={"text": text})
    assert res.status_code == 200
    data = res.json()
    assert "tokens" in data
    assert "summary_stats" in data
    assert data["summary_stats"]["total_tokens"] > 0
    assert data["summary_stats"]["medications_count"] >= 1
    assert data["summary_stats"]["dosages_count"] >= 1
    assert data["summary_stats"]["negations_count"] >= 1

def test_pure_summary_endpoint(client):
    text = "Patient diagnosed with hypertension. Prescribed lisinopril 10mg once daily with water. No chest pain."
    res = client.post("/api/v1/simplification/pure-summary", json={"text": text})
    assert res.status_code == 200
    data = res.json()
    assert "pure_summary" in data
    assert "sections" in data
    assert len(data["sections"]) >= 3
    assert data["is_certified_pure"] is True
    assert "10mg" in data["prescriptions_dosages"].lower() or "10mg" in data["pure_summary"].lower()

def test_training_token_metrics_endpoint(client):
    res = client.get("/api/v1/training/token-metrics")
    assert res.status_code == 200
    data = res.json()
    assert "token_metrics" in data
    assert len(data["token_metrics"]) >= 5
    assert data["macro_avg_f1"] >= 90.0

