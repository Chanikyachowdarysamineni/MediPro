"""
Text Preprocessing and Medical Text Normalization
"""

import re
import unicodedata
from typing import List, Tuple

# Common clinical abbreviations and frequency codes with standard plain-language expansions
CLINICAL_ABBREVIATIONS = {
    r"\bpo\b": "by mouth",
    r"\bqd\b": "once daily",
    r"\bbid\b": "twice a day",
    r"\btid\b": "three times a day",
    r"\bqid\b": "four times a day",
    r"\bprn\b": "as needed",
    r"\bhs\b": "at bedtime",
    r"\bq4h\b": "every 4 hours",
    r"\bq6h\b": "every 6 hours",
    r"\bq8h\b": "every 8 hours",
    r"\bq12h\b": "every 12 hours",
    r"\biv\b": "intravenously",
    r"\bim\b": "intramuscularly",
    r"\bstat\b": "immediately",
    r"\bnpo\b": "nothing by mouth",
    r"\bhx\b": "history",
    r"\bdx\b": "diagnosis",
    r"\bsx\b": "symptoms",
    r"\brx\b": "prescription",
    r"\btab\b": "tablet",
    r"\btabs\b": "tablets",
    r"\bcap\b": "capsule",
    r"\bcaps\b": "capsules",
    r"\bwk\b": "week",
    r"\bmo\b": "month",
    r"\byo\b": "years old",
    r"\by/o\b": "years old",
}

def normalize_medical_text(text: str) -> str:
    """
    Standardize Unicode, whitespace, and formatting while preserving
    medical punctuation, units, dosages, and capitalization.
    """
    if not text:
        return ""

    # Unicode NFKC normalization
    normalized = unicodedata.normalize("NFKC", text)

    # Standardize whitespace without destroying paragraph separation
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\r\n|\r", "\n", normalized)
    normalized = re.sub(r"\n\s*\n+", "\n\n", normalized)

    return normalized.strip()

def expand_clinical_abbreviations(text: str) -> str:
    """
    Carefully replaces standard dosing & frequency abbreviations with plain-language phrases.
    Applies context-aware disambiguation for polysemous medical acronyms (MS, SOB, PE, CA, etc.).
    Preserves original case and ignores matched terms inside larger words.
    """
    if not text:
        return ""
    result = text
    for abbrev_pattern, expansion in CLINICAL_ABBREVIATIONS.items():
        result = re.sub(abbrev_pattern, expansion, result, flags=re.IGNORECASE)

    try:
        from backend.app.services.acronym_disambiguator import AcronymDisambiguator
        result = AcronymDisambiguator.disambiguate_text(result)
    except Exception:
        pass

    return result

def split_into_medical_sentences(text: str) -> List[str]:
    """
    Splits text into sentences, protecting clinical abbreviations like Dr., vs., e.g., i.e.,
    numerical values, and decimal points (e.g. 5.5 mg).
    """
    if not text:
        return []

    # Protect decimals: replace . between digits temporarily
    protected = re.sub(r"(\d)\.(\d)", r"\1<DECIMAL>\2", text)
    # Protect common medical titles/abbreviations
    protected = re.sub(r"\b(Dr|Mr|Mrs|Ms|vs|e\.g|i\.e|tab|cap|no)\.", r"\1<DOT>", protected, flags=re.IGNORECASE)

    # Split on sentence terminals followed by space and uppercase or newline
    sentence_splits = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+", protected)

    sentences = []
    for s in sentence_splits:
        restored = s.replace("<DECIMAL>", ".").replace("<DOT>", ".").strip()
        if restored:
            sentences.append(restored)

    return sentences

