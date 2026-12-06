"""
Pydantic Schemas for API Requests and Responses
"""

from typing import List, Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field

# Document Schemas
class DocumentBase(BaseModel):
    filename: str
    file_type: str
    file_size: int = 0
    source: str = "upload"

class DocumentResponse(DocumentBase):
    id: str
    user_id: Optional[str] = None
    status: str
    page_count: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

class DocumentPageResponse(BaseModel):
    id: str
    document_id: str
    page_number: int
    extracted_text: Optional[str] = None
    ocr_confidence: Optional[float] = None
    ocr_status: str
    text_corrected: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True

class DocumentDetailResponse(DocumentResponse):
    pages: List[DocumentPageResponse] = []

class DocumentExtractRequest(BaseModel):
    document_id: str
    apply_ocr_if_needed: bool = True

class DocumentExtractResponse(BaseModel):
    document_id: str
    page_count: int
    full_text: str
    pages: List[DocumentPageResponse]

# Medical Terminology Schemas
class DetectedTermSchema(BaseModel):
    term: str
    category: str = "general"
    start_char: int
    end_char: int
    context: Optional[str] = None
    complexity_score: float = 1.0
    confidence: float = 1.0
    definition: Optional[str] = None
    plain_language: Optional[str] = None
    source_title: Optional[str] = None
    source_url: Optional[str] = None
    grounded_in_kb: Optional[bool] = None
    grounding_status: Optional[str] = None
    context_relevance: Optional[float] = None
    supporting_evidence: Optional[str] = None

class TerminologyDetectRequest(BaseModel):
    text: str
    threshold: float = 0.5

class TerminologyDetectResponse(BaseModel):
    terms: List[DetectedTermSchema]
    total_detected: int
    medical_complexity_score: float

class TerminologyExplainRequest(BaseModel):
    term: str
    context: Optional[str] = None

class TerminologyExplainResponse(BaseModel):
    term: str
    plain_language: str
    definition: str
    source_title: str
    source_url: str
    confidence: float
    context_relevance: float
    grounded_in_kb: bool
    grounding_status: Optional[str] = None
    supporting_evidence: Optional[str] = None

class AcronymDisambiguateRequest(BaseModel):
    text: str

class AcronymDetailSchema(BaseModel):
    original_acronym: str
    predicted_expansion: str
    alternative_meanings: List[str]
    confidence_score: float
    supporting_contextual_terms: List[str]
    clinical_specialty_detected: str
    disambiguation_explanation: str
    requires_clarification: bool

class AcronymDisambiguateResponse(BaseModel):
    disambiguated_text: str
    acronyms: List[AcronymDetailSchema]
    clarification_needed_count: int

# Word-by-Word Analysis Schemas
class WordTokenSchema(BaseModel):
    index: int
    word: str
    normalized_word: str
    start_char: int
    end_char: int
    category: str
    is_medical: bool
    is_critical_fact: bool
    complexity_score: float
    complexity_level: int
    syllable_count: int
    pos_tag: Optional[str] = None
    plain_language: Optional[str] = None
    definition: Optional[str] = None
    source_url: Optional[str] = None
    preservation_status: str
    entity_text: Optional[str] = None

class WordAnalysisSummaryStats(BaseModel):
    total_tokens: int
    medical_tokens: int
    critical_facts_count: int
    medications_count: int
    dosages_count: int
    frequencies_count: int
    conditions_count: int
    symptoms_count: int
    negations_count: int
    measurements_count: int
    average_token_complexity: float
    medical_density_pct: float
    preservation_rate: Optional[float] = None

class WordTokensAnalyzeRequest(BaseModel):
    text: str
    summary_text: Optional[str] = None

class WordTokensAnalyzeResponse(BaseModel):
    tokens: List[WordTokenSchema]
    summary_stats: WordAnalysisSummaryStats

# Simplification Schemas
class SimplificationGenerateRequest(BaseModel):
    document_id: Optional[str] = None
    text: str
    user_id: Optional[str] = None
    target_grade_level: Optional[int] = 8
    audience_level: Optional[str] = "grade_8"  # "grade_5", "grade_8", "caregiver"
    language: Optional[str] = "en"  # "en", "es", "hi", "fr", "de"

class SimplificationGenerateResponse(BaseModel):
    id: Optional[str] = None
    original_text: str
    simplified_text: str
    detected_terms: List[DetectedTermSchema]
    repair_status: Optional[str] = None
    repairs_applied: Optional[List[str]] = None
    requires_human_review: Optional[bool] = None
    translation_meta: Optional[Dict[str, Any]] = None
    created_at: datetime

class PureSummarySection(BaseModel):
    title: str
    content: str
    facts_retained: List[str] = []

class PureSummaryGenerateRequest(BaseModel):
    text: str
    audience_level: Optional[str] = "grade_8"
    language: Optional[str] = "en"

class PureSummaryGenerateResponse(BaseModel):
    original_text: str
    pure_summary: str
    sections: List[PureSummarySection]
    findings_diagnosis: str
    prescriptions_dosages: str
    precautions_warnings: str
    next_steps_care: Optional[str] = None
    medication_schedule: Optional[Dict[str, List[str]]] = None
    source_references: Optional[List[Dict[str, str]]] = None
    fact_preservation_score: float
    hallucinations_detected: int
    is_certified_pure: bool
    requires_human_review: Optional[bool] = None
    verification_note: Optional[str] = None
    critical_alerts: List[str] = []
    created_at: datetime

class SimplificationAutoRepairRequest(BaseModel):
    original_text: str
    draft_text: str

class SimplificationAutoRepairResponse(BaseModel):
    original_text: str
    repaired_text: str
    was_repaired: bool
    repairs_applied: List[str] = []
    unrepairable_flags: List[str] = []
    repair_status: str = "clean_no_repair_needed"
    requires_human_review: bool = False

class SimplificationBatchRequest(BaseModel):
    texts: List[str]
    document_id: Optional[str] = None
    audience_level: Optional[str] = "grade_8"
    language: Optional[str] = "en"

class SimplificationBatchResponse(BaseModel):
    items: List[SimplificationGenerateResponse]
    combined_simplified: str
    total_processed: int

# Verification Schemas
class VerificationFindingSchema(BaseModel):
    category: str
    severity: str  # "info", "warning", "critical"
    original_text: Optional[Any] = None
    generated_text: Optional[Any] = None
    explanation: Optional[str] = None

class ClinicalPreservationScoreSchema(BaseModel):
    score: float
    total_original_facts: int
    preserved_facts: int
    diagnosis_preservation: float
    medication_preservation: float
    dosage_preservation: float
    numerical_preservation: float
    negation_preservation: float
    unit_preservation: Optional[float] = 100.0
    frequency_preservation: Optional[float] = 100.0
    uncertainty_preservation: Optional[float] = 100.0
    instruction_preservation: Optional[float] = 100.0
    meaning_preservation: Optional[float] = 100.0
    critical_alerts: List[str] = []

class SimplificationVerifyRequest(BaseModel):
    original_text: str
    simplified_text: str
    simplification_id: Optional[str] = None

class SimplificationVerifyResponse(BaseModel):
    simplification_id: Optional[str] = None
    findings: List[VerificationFindingSchema]
    preservation: ClinicalPreservationScoreSchema
    dimension_scores: Optional[Dict[str, float]] = None
    warnings: Optional[List[str]] = None
    original_facts: Optional[Dict[str, Any]] = None
    simplified_facts: Optional[Dict[str, Any]] = None
    repair_status: Optional[str] = None
    verification_disclaimer: Optional[str] = None
    is_clinically_valid: bool
    requires_human_review: bool

# Evaluation Schemas
class ReadabilityMetricsSchema(BaseModel):
    flesch_reading_ease: float
    flesch_kincaid_grade: float
    reading_level: str
    average_words_per_sentence: float
    average_syllables_per_word: float

class EvaluationCalculateRequest(BaseModel):
    original_text: str
    simplified_text: str
    reference_text: Optional[str] = None

class EvaluationCalculateResponse(BaseModel):
    original_readability: ReadabilityMetricsSchema
    simplified_readability: ReadabilityMetricsSchema
    readability_improvement: float
    original_complexity_score: float
    simplified_complexity_score: float
    complexity_reduction: float
    semantic_similarity: float
    clinical_preservation: ClinicalPreservationScoreSchema
    critical_discrepancy_rate: Optional[float] = 0.0
    rouge_1: Optional[float] = None
    rouge_2: Optional[float] = None
    rouge_l: Optional[float] = None
    bleu: Optional[float] = None
    sari: Optional[float] = None

class ConfusionMatrixSchema(BaseModel):
    task: str
    classes: List[str]
    matrix: List[List[int]]
    precision: float
    recall: float
    f1_score: float

# Explainability Schemas
class ExplainabilityAnalyzeRequest(BaseModel):
    original_text: str
    simplified_text: str

class TermExplanationDetail(BaseModel):
    term: str
    category: str
    original_context: str
    simplified_equivalent: str
    why_classified_complex: str
    retrieved_explanation: str
    source_reference: str
    model_confidence: float

class SentenceAlignment(BaseModel):
    original_sentence: str
    simplified_sentence: str
    transformations: List[str]  # e.g., ["replaced_jargon", "split_sentence", "simplified_dosage"]
    sentence_similarity: float

class ExplainabilityAnalyzeResponse(BaseModel):
    detected_terms_analysis: List[Any]
    sentence_alignments: List[Any]
    level_a_term_explainability: Optional[List[Dict[str, Any]]] = None
    level_b_sentence_explainability: Optional[List[Dict[str, Any]]] = None
    level_c_model_attribution: Optional[List[Dict[str, Any]]] = None
    model_interpretability_summary: str
    interpretability_methodology: Optional[str] = None
    medical_disclaimer: str

# Dataset and Experiment Schemas
class DatasetRecordSchema(BaseModel):
    id: str
    name: str
    source: str
    license: Optional[str] = None
    sample_count: int
    split_config: Optional[str] = None
    description: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True

class ExperimentCreateRequest(BaseModel):
    model_id: str
    dataset_id: str
    epochs: int = 3
    batch_size: int = 8
    learning_rate: float = 0.0001
    seed: int = 42

class ExperimentResponse(BaseModel):
    id: str
    model_id: Optional[str]
    dataset_id: Optional[str]
    status: str
    config: Dict[str, Any]
    metrics: Dict[str, Any]
    started_at: Optional[datetime]
    completed_at: Optional[datetime]
    created_at: datetime

    class Config:
        from_attributes = True

class EvaluationRunResponse(BaseModel):
    id: str
    model_id: Optional[str]
    dataset_id: Optional[str]
    sample_count: int
    metrics: Dict[str, Any]
    created_at: datetime

    class Config:
        from_attributes = True

