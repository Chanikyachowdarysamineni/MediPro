"""
Unified Clinical Evaluation Service
Combines Readability (FRE, FKGL), Medical Complexity Score (MCS), Semantic Similarity,
Lexical Metrics (ROUGE-1/2/L, BLEU, SARI), and 10-Dimension Clinical Preservation Score (CPS).
Separates automated model evaluation metrics from clinical validation requirements.
"""

from typing import Dict, Any, Optional
from backend.app.utils.readability import compute_flesch_reading_ease
from backend.app.utils.metrics import compute_rouge_scores, compute_bleu_score, compute_sari_score
from backend.app.ml.embeddings import EmbeddingModel
from backend.app.services.terminology_service import TerminologyService
from backend.app.services.verification_service import VerificationService


class EvaluationService:
    @classmethod
    def evaluate_simplification(
        cls,
        original_text: str,
        simplified_text: str,
        reference_text: Optional[str] = None
    ) -> Dict[str, Any]:
        """Unified evaluation pipeline returning all readability, semantic, lexical, and safety metrics."""
        return cls.calculate_all_metrics(original_text, simplified_text, reference_text)

    @classmethod
    def compare_original_and_simplified(cls, original_text: str, simplified_text: str) -> Dict[str, Any]:
        """Compares original clinical note against simplified patient output across all key deltas."""
        metrics = cls.calculate_all_metrics(original_text, simplified_text)
        return {
            "flesch_reading_ease_original": metrics["original_readability"]["flesch_reading_ease"],
            "flesch_reading_ease_simplified": metrics["simplified_readability"]["flesch_reading_ease"],
            "flesch_kincaid_grade_original": metrics["original_readability"]["flesch_kincaid_grade"],
            "flesch_kincaid_grade_simplified": metrics["simplified_readability"]["flesch_kincaid_grade"],
            "readability_improvement": metrics["readability_improvement"],
            "medical_complexity_original": metrics["original_complexity_score"],
            "medical_complexity_simplified": metrics["simplified_complexity_score"],
            "complexity_reduction": metrics["complexity_reduction"],
            "semantic_similarity": metrics["semantic_similarity"],
            "clinical_preservation_score": metrics["clinical_preservation"]["score"],
            "critical_discrepancy_rate": metrics["critical_discrepancy_rate"]
        }

    @classmethod
    def generate_evaluation_report(
        cls,
        original_text: str,
        simplified_text: str,
        reference_text: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generates a structured research & safety evaluation report with metric explanations and limitations."""
        metrics = cls.calculate_all_metrics(original_text, simplified_text, reference_text)
        comparison = cls.compare_original_and_simplified(original_text, simplified_text)

        return {
            "metrics": metrics,
            "comparison_summary": comparison,
            "metric_interpretations": {
                "readability": "Higher Flesch Reading Ease (FRE) and lower Flesch-Kincaid Grade Level (FKGL) indicate simpler patient comprehension.",
                "medical_complexity_score": "Percentage of high-complexity clinical jargon tokens relative to document length.",
                "semantic_similarity": "Sentence-Transformer cosine similarity verifying overall topic coherence.",
                "rouge_bleu_sari": "Surface overlap and simplification edit metrics (only meaningful when a human reference simplification is provided).",
                "clinical_preservation_score": "10-dimension automated audit verifying retention of dosages, numbers, units, frequencies, negations, uncertainty, and instructions."
            },
            "limitations_and_disclaimers": {
                "readability_vs_safety": "High readability, BLEU, ROUGE, or SARI scores never prove clinical accuracy or patient safety.",
                "model_eval_vs_clinical_validation": "Automated metrics evaluate computational model behavior only. Real clinical deployment requires prospective physician review and IRB/regulatory validation."
            }
        }

    @classmethod
    def calculate_all_metrics(
        cls,
        original_text: str,
        simplified_text: str,
        reference_text: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes all mathematical evaluations:
        - Flesch Reading Ease & Flesch-Kincaid Grade Level
        - Medical Complexity Score (Original & Simplified) + Reduction
        - Cosine Similarity (Semantic Preservation)
        - Clinical Preservation Score (CPS) & Critical Discrepancy Rate
        - ROUGE-1, ROUGE-2, ROUGE-L, BLEU, SARI (when reference provided)
        """
        orig_read = compute_flesch_reading_ease(original_text)
        simp_read = compute_flesch_reading_ease(simplified_text)
        read_improvement = round(simp_read["flesch_reading_ease"] - orig_read["flesch_reading_ease"], 2)

        orig_mcs = TerminologyService.calculate_medical_complexity_score(original_text)
        simp_mcs = TerminologyService.calculate_medical_complexity_score(simplified_text)
        mcs_reduction = round(max(0.0, orig_mcs - simp_mcs), 2)

        orig_emb = EmbeddingModel.encode(original_text)
        simp_emb = EmbeddingModel.encode(simplified_text)
        cosine_sim = EmbeddingModel.cosine_similarity(orig_emb, simp_emb)

        verification_res = VerificationService.verify_clinical_fidelity(original_text, simplified_text)
        preservation = verification_res["preservation"]
        total_facts = max(1, preservation.get("total_original_facts", 0))
        num_alerts = len(preservation.get("critical_alerts", []))
        critical_discrepancy_rate = round(min(100.0, (num_alerts / total_facts) * 100.0), 2) if preservation.get("total_original_facts", 0) > 0 else (100.0 if num_alerts > 0 else 0.0)

        rouge_scores = {}
        bleu = None
        sari = None
        if reference_text and reference_text.strip():
            rouge_scores = compute_rouge_scores(simplified_text, reference_text)
            bleu = compute_bleu_score(simplified_text, reference_text)
            sari = compute_sari_score(original_text, simplified_text, reference_text)

        return {
            "original_readability": orig_read,
            "simplified_readability": simp_read,
            "readability_improvement": read_improvement,
            "original_complexity_score": orig_mcs,
            "simplified_complexity_score": simp_mcs,
            "complexity_reduction": mcs_reduction,
            "semantic_similarity": cosine_sim,
            "clinical_preservation": preservation,
            "critical_discrepancy_rate": critical_discrepancy_rate,
            "rouge_1": rouge_scores.get("rouge1"),
            "rouge_2": rouge_scores.get("rouge2"),
            "rouge_l": rouge_scores.get("rougeL"),
            "bleu": bleu,
            "sari": sari
        }
