"""
Unit Tests for Dataset Loading and Preprocessing
"""

import pytest
from backend.app.ml.dataset_loader import DatasetLoader
from backend.app.ml.preprocessing import (
    normalize_medical_text,
    expand_clinical_abbreviations,
    split_into_medical_sentences
)

def test_med_easi_splits():
    train_df = DatasetLoader.load_med_easi_split("train")
    assert len(train_df) == 1397
    assert "Expert" in train_df.columns
    assert "Simple" in train_df.columns

    val_df = DatasetLoader.load_med_easi_split("validation")
    assert len(val_df) == 196

    test_df = DatasetLoader.load_med_easi_split("test")
    assert len(test_df) == 300

def test_readme_knowledge_base():
    df = DatasetLoader.load_readme_knowledge_base(sample_limit=50)
    assert len(df) == 50
    assert "term" in df.columns
    assert "lay_definition" in df.columns

def test_text_normalization():
    raw = "Patient  has   severe\tdyspnea.\n\nTake 1  tab."
    norm = normalize_medical_text(raw)
    assert "  " not in norm
    assert "severe dyspnea" in norm

def test_clinical_abbreviation_expansion():
    text = "Take 500 mg po bid for 10 days."
    expanded = expand_clinical_abbreviations(text)
    assert "by mouth" in expanded
    assert "twice a day" in expanded

def test_medical_sentence_splitting():
    text = "Patient presents with Dr. Smith. Blood pressure is 140/90 mmHg. Prescribed metformin 500 mg."
    sentences = split_into_medical_sentences(text)
    assert len(sentences) == 3
    assert "Dr. Smith" in sentences[0]

