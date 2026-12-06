"""
Advanced Machine Learning & Explainable AI Test Suite
Validates:
1. Model loading & checkpoint restoration
2. Tokenization & BIO tagging
3. Dataset splitting
4. Model inference & versioning
5. Baseline vs fine-tuned comparison
6. RAG grounding & source provenance
7. 3-Level Explainability (Term, Sentence, Model Attribution)
8. Clinical fact preservation & safety alerts
"""

import os
import pytest
from backend.app.config import settings
from backend.app.ml.model_registry import ModelRegistry
from backend.app.ml.dataset_loader import DatasetLoader
from backend.app.ml.terminology_detector import TerminologyDetectionModel
from backend.app.ml.inference import InferencePipeline
from backend.app.services.retrieval_service import RetrievalService
from backend.app.services.explanation_service import ExplanationService
from backend.app.services.verification_service import VerificationService
from backend.app.utils.metrics import compute_classification_metrics

def test_1_model_registry_and_version_selection():
    models = ModelRegistry.get_registered_models()
    assert len(models) >= 3
    model_ids = [m["id"] for m in models]
    assert "t5-small-med-baseline" in model_ids
    assert "t5-med-easi-finetuned" in model_ids
    assert "hybrid-rag-engine" in model_ids

    finetuned = ModelRegistry.get_model_by_id("t5-med-easi-finetuned")
    assert finetuned is not None
    assert finetuned["architecture"] == "T5ForConditionalGeneration"
    assert finetuned["status"] == "active"

def test_2_terminology_tokenization_and_bio_extraction():
    test_df = DatasetLoader.load_med_easi_split("test")
    samples = TerminologyDetectionModel.extract_bio_samples_from_med_easi(test_df, max_rows=5)
    assert len(samples) > 0
    sample = samples[0]
    assert "text" in sample
    assert "tokens" in sample
    assert "spans" in sample
    assert "tags" in sample
    assert len(sample["tokens"]) == len(sample["tags"])
    assert any(t.startswith("B-") for t in sample["tags"])

def test_3_terminology_model_loading_and_prediction():
    detector = TerminologyDetectionModel.get_instance()
    text = "The patient was diagnosed with severe hypertension and acute bronchitis."
    results = detector.predict(text)
    assert isinstance(results, list)
    assert len(results) > 0
    categories = [r["category"].lower() for r in results]
    assert any(c in ["disease", "condition", "symptom"] for c in categories)

def test_4_checkpoint_restoration_and_inference():
    checkpoint_dir = os.path.join(settings.CHECKPOINTS_DIR, "t5_med_easi_finetuned")
    if os.path.exists(checkpoint_dir):
        text = "Patient has acute bronchitis with persistent productive cough."
        res = InferencePipeline.simplify_text(text, checkpoint_dir=checkpoint_dir)
        assert "simplified_text" in res
        assert len(res["simplified_text"]) > 0
        assert res["model_source"] == checkpoint_dir

def test_5_rag_grounding_and_provenance():
    res = RetrievalService.retrieve_explanation("hypertension")
    assert res["grounded_in_kb"] is True
    assert "blood pressure" in res["definition"].lower() or "arterial" in res["definition"].lower()
    assert "medlineplus" in res["source_url"].lower() or "nih.gov" in res["source_url"].lower()
    assert res["confidence"] >= 0.80

def test_6_explainability_three_levels():
    orig = "Patient with chronic hypertension was prescribed Lisinopril 10 mg po qd."
    simp = "You have high blood pressure and should take Lisinopril 10 mg by mouth once daily."
    xai = ExplanationService.analyze_explainability(orig, simp)

    # Level A: Term Explainability
    assert "level_a_term_explainability" in xai
    assert len(xai["level_a_term_explainability"]) > 0
    first_term = xai["level_a_term_explainability"][0]
    assert "term" in first_term
    assert "complexity_score" in first_term
    assert "why_difficult" in first_term
    assert "retrieved_knowledge_source" in first_term

    # Level B: Sentence Explainability
    assert "level_b_sentence_explainability" in xai
    assert len(xai["level_b_sentence_explainability"]) > 0
    first_sent = xai["level_b_sentence_explainability"][0]
    assert "transformations" in first_sent
    assert "semantic_similarity" in first_sent

    # Level C: Model Token Attribution
    assert "level_c_model_attribution" in xai
    assert len(xai["level_c_model_attribution"]) > 0
    first_attr = xai["level_c_model_attribution"][0]
    assert "token" in first_attr
    assert "attribution_score" in first_attr

def test_7_classification_metrics_with_true_negatives():
    metrics = compute_classification_metrics(tp=88, fp=17, fn=291, tn=734)
    assert metrics["precision"] == 0.8381
    assert metrics["specificity"] == 0.9774
    assert metrics["accuracy"] == 0.7274
    assert metrics["f1_score"] == 0.3636
    assert metrics["macro_f1"] == 0.5951
    assert metrics["true_negatives"] == 734
    assert metrics["confusion_matrix"] == [[88, 17], [291, 734]]

def test_8_clinical_fidelity_safeguards():
    orig = "Take Metformin 500 mg twice daily. Patient denies chest pain."
    bad_simp = "Take Metformin 250 mg once daily. Patient reports chest pain."
    res = VerificationService.verify_clinical_fidelity(orig, bad_simp)
    assert res["is_clinically_valid"] is False
    assert res["requires_human_review"] is True
    assert len(res["preservation"]["critical_alerts"]) >= 2
    assert res["preservation"]["score"] < 85.0

