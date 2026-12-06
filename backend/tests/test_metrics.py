"""
Unit Tests for Mathematical Formulas and Evaluation Metrics
"""

import pytest
import numpy as np
from backend.app.utils.readability import compute_flesch_reading_ease
from backend.app.utils.metrics import (
    compute_classification_metrics,
    compute_rouge_scores,
    compute_bleu_score
)
from backend.app.ml.embeddings import EmbeddingModel
from backend.app.services.terminology_service import TerminologyService

def test_flesch_reading_ease():
    difficult_text = (
        "The patient manifested symptomatic acute cardiopulmonary decompensation "
        "necessitating aggressive intravenous pharmacotherapeutic interventions."
    )
    easy_text = "The cat sat on the mat. The dog ran in the sun."
    
    diff_res = compute_flesch_reading_ease(difficult_text)
    easy_res = compute_flesch_reading_ease(easy_text)

    assert diff_res["flesch_reading_ease"] < easy_res["flesch_reading_ease"]
    assert easy_res["flesch_reading_ease"] >= 70.0

def test_empty_readability_safe():
    empty_res = compute_flesch_reading_ease("")
    assert empty_res["flesch_reading_ease"] == 0.0
    assert empty_res["total_words"] == 0

def test_classification_metrics():
    # TP=80, FP=20, FN=10
    # Precision = 80 / (80+20) = 0.8
    # Recall = 80 / (80+10) = 80/90 = 0.8889
    # F1 = 2 * (0.8 * 0.8889) / (0.8 + 0.8889) = 0.8421
    res = compute_classification_metrics(tp=80, fp=20, fn=10)
    assert res["precision"] == 0.8
    assert res["recall"] == round(80/90, 4)
    assert res["f1_score"] == 0.8421
    assert res["confusion_matrix"] == [[80, 20], [10, 0]]

def test_cosine_similarity():
    vec_a = np.array([1.0, 0.0, 0.0])
    vec_b = np.array([1.0, 0.0, 0.0])
    vec_c = np.array([0.0, 1.0, 0.0])

    assert EmbeddingModel.cosine_similarity(vec_a, vec_b) == 1.0
    assert EmbeddingModel.cosine_similarity(vec_a, vec_c) == 0.0

def test_rouge_scores():
    candidate = "The patient has high blood pressure and chest pain."
    reference = "The patient has high blood pressure and chest pain."
    scores = compute_rouge_scores(candidate, reference)

    assert scores["rouge1"] == 1.0
    assert scores["rouge2"] == 1.0
    assert scores["rougeL"] == 1.0

def test_medical_complexity_score():
    med_text = "The patient presents with severe hypertension, dyspnea, and myocardial infarction."
    mcs = TerminologyService.calculate_medical_complexity_score(med_text)
    assert mcs > 0.0

