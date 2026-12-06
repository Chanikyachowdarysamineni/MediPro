"""
Readability Calculation Engine
Implements Flesch Reading Ease (FRE), Flesch-Kincaid Grade Level (FKGL),
and readability classifications with safe zero-denominator handling.
"""

import re
import textstat
from typing import Dict, Any
from backend.app.ml.preprocessing import split_into_medical_sentences

def count_syllables_robust(word: str) -> int:
    """Robust syllable counter with safe offline fallback when NLTK cmudict is unavailable."""
    try:
        return max(1, textstat.syllable_count(word))
    except (LookupError, Exception):
        w = word.lower().strip()
        if len(w) <= 3:
            return 1
        w = re.sub(r'(?:[^laeiouy]|ed|es|e)$', '', w)
        w = re.sub(r'^y', '', w)
        matches = re.findall(r'[aeiouy]{1,2}', w)
        return max(1, len(matches))

def classify_reading_ease(score: float) -> str:
    if score >= 90:
        return "Very Easy (5th grade)"
    elif score >= 80:
        return "Easy (6th grade)"
    elif score >= 70:
        return "Fairly Easy (7th grade)"
    elif score >= 60:
        return "Standard / Plain English (8th-9th grade)"
    elif score >= 50:
        return "Fairly Difficult (10th-12th grade)"
    elif score >= 30:
        return "Difficult (College)"
    else:
        return "Very Difficult / Specialized Academic (Graduate level)"

def compute_flesch_reading_ease(text: str) -> Dict[str, Any]:
    """
    FRE = 206.835 - 1.015 * (W / S) - 84.6 * (SY / W)
    Where:
    W = Total words
    S = Total sentences
    SY = Total syllables
    Handles empty text and zero denominators safely.
    """
    if not text or not text.strip():
        return {
            "flesch_reading_ease": 0.0,
            "flesch_kincaid_grade": 0.0,
            "reading_level": "N/A (Empty)",
            "average_words_per_sentence": 0.0,
            "average_syllables_per_word": 0.0,
            "total_words": 0,
            "total_sentences": 0,
            "total_syllables": 0
        }

    words = text.split()
    total_words = len(words)
    sentences = split_into_medical_sentences(text)
    total_sentences = max(1, len(sentences))

    # Compute syllables
    total_syllables = sum(count_syllables_robust(w) for w in words)
    total_syllables = max(total_syllables, total_words)  # every word has at least 1 syllable

    # Safe denominators
    w_per_s = total_words / total_sentences if total_sentences > 0 else 0.0
    sy_per_w = total_syllables / total_words if total_words > 0 else 0.0

    # Mathematical Formula
    fre_score = 206.835 - (1.015 * w_per_s) - (84.6 * sy_per_w)
    fre_score = round(max(0.0, min(100.0, fre_score)), 2)

    # Flesch-Kincaid Grade Level: 0.39 * (W / S) + 11.8 * (SY / W) - 15.59
    fk_grade = (0.39 * w_per_s) + (11.8 * sy_per_w) - 15.59
    fk_grade = round(max(0.0, fk_grade), 2)

    return {
        "flesch_reading_ease": fre_score,
        "flesch_kincaid_grade": fk_grade,
        "reading_level": classify_reading_ease(fre_score),
        "average_words_per_sentence": round(w_per_s, 2),
        "average_syllables_per_word": round(sy_per_w, 2),
        "total_words": total_words,
        "total_sentences": total_sentences,
        "total_syllables": total_syllables
    }

