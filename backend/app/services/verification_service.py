"""
Clinical Verification Service (10-Dimensional Clinical Preservation Score Engine)
Performs independent, deterministic + semantic clinical safety audits between original
and simplified medical texts across 10 clinical fidelity dimensions:
1. Dosage Preservation
2. Numerical Value Preservation
3. Measurement Unit Preservation
4. Medication Frequency Preservation
5. Negation Preservation (including ConText scope)
6. Medication Name Preservation
7. Diagnosis Contradiction Detection
8. Clinical Uncertainty Preservation
9. Contradictory Instruction Detection
10. Clinical Meaning Preservation

Automated CPS is a verification indicator (not clinical certification).
Acceptance threshold: CPS >= 85.0 AND zero critical alerts.
"""

import re
import logging
from typing import Dict, Any, List, Optional, Tuple
from backend.app.ml.clinical_fact_extractor import ClinicalFactExtractor
from backend.app.ml.embeddings import EmbeddingModel
from backend.app.services.terminology_service import TerminologyService

logger = logging.getLogger("verification_service")

# Configurable CPS dimension weights (sum = 1.0)
DEFAULT_CPS_WEIGHTS: Dict[str, float] = {
    "dosage_preservation": 0.16,
    "numerical_preservation": 0.10,
    "unit_preservation": 0.10,
    "frequency_preservation": 0.12,
    "negation_preservation": 0.14,
    "medication_preservation": 0.14,
    "diagnosis_preservation": 0.08,
    "uncertainty_preservation": 0.06,
    "instruction_preservation": 0.05,
    "meaning_preservation": 0.05,
}

# Diagnostic antonyms / mutually contradictory clinical pairs
CONTRADICTORY_DIAGNOSES: List[Tuple[str, str]] = [
    ("hypertension", "hypotension"),
    ("hyperthyroidism", "hypothyroidism"),
    ("hyperglycemia", "hypoglycemia"),
    ("tachycardia", "bradycardia"),
    ("hyperkalemia", "hypokalemia"),
    ("hypernatremia", "hyponatremia"),
    ("type 1 diabetes", "type 2 diabetes"),
    ("benign", "malignant"),
    ("elevated", "low"),
]

# Contradictory administration instructions
CONTRADICTORY_INSTRUCTIONS: List[Tuple[str, str, str]] = [
    (
        r"\b(?:with\s+food|with\s+meals|after\s+meals|take\s+with\s+food)\b",
        r"\b(?:empty\s+stomach|on\s+an\s+empty\s+stomach|before\s+meals|fasting|without\s+food)\b",
        "Food/meal timing reversed"
    ),
    (
        r"\b(?:in\s+the\s+morning|at\s+morning|\bam\b|before\s+breakfast)\b",
        r"\b(?:at\s+bedtime|before\s+sleep|\bhs\b|at\s+night)\b",
        "Time-of-day administration reversed"
    ),
    (
        r"\b(?:fasting\s+required|must\s+fast|npo|nothing\s+by\s+mouth)\b",
        r"\b(?:no\s+fasting|non-fasting|do\s+not\s+fast|eat\s+normally)\b",
        "Fasting requirement reversed"
    ),
]

UNCERTAINTY_MARKERS = [
    "suspected", "possible", "possibly", "potential", "rule out", "r/o", "unlikely",
    "probable", "probably", "equivocal", "presumed", "cannot exclude", "cannot rule out",
    "questionable", "likely", "suggestive of", "may", "might", "uncertain", "unclear", "pending"
]

DEFINITIVE_MARKERS = [
    "confirmed", "definitely has", "proven", "definitive", "diagnosed with", "confirmed diagnosis"
]

FREQ_SYNONYMS = {
    "bid": "twice daily", "b.i.d.": "twice daily", "twice": "twice daily",
    "twice a day": "twice daily", "twice daily": "twice daily",
    "qd": "once daily", "q.d.": "once daily", "once": "once daily",
    "once a day": "once daily", "once daily": "once daily", "daily": "once daily",
    "tid": "three times daily", "t.i.d.": "three times daily", "thrice": "three times daily", "three times daily": "three times daily",
    "qid": "four times daily", "q.i.d.": "four times daily", "four times daily": "four times daily",
    "po": "by mouth", "p.o.": "by mouth", "oral": "by mouth", "orally": "by mouth", "by mouth": "by mouth",
    "prn": "as needed", "p.r.n.": "as needed", "as needed": "as needed",
    "hs": "at bedtime", "h.s.": "at bedtime", "at bedtime": "at bedtime",
}


class VerificationService:
    @staticmethod
    def detect_dosage_changes(orig_facts: Dict[str, Any], simp_facts: Dict[str, Any]) -> Tuple[float, List[Dict[str, Any]], List[str], int, int]:
        orig_dosages = orig_facts.get("dosages", [])
        simp_dosages = simp_facts.get("dosages", [])
        simp_norms = [re.sub(r"\s+", "", sd.lower()) for sd in simp_dosages]
        findings, alerts = [], []
        preserved = 0
        for d in orig_dosages:
            d_norm = re.sub(r"\s+", "", d.lower())
            if d_norm in simp_norms:
                preserved += 1
            else:
                alert = f"Critical Dosage Discrepancy: Original dosage '{d}' was altered or missing in simplified text."
                alerts.append(alert)
                findings.append({
                    "category": "dosage",
                    "severity": "critical",
                    "original_text": d,
                    "generated_text": ", ".join(simp_dosages) if simp_dosages else None,
                    "explanation": alert
                })
        score = (preserved / len(orig_dosages) * 100.0) if orig_dosages else 100.0
        return round(score, 1), findings, alerts, preserved, len(orig_dosages)

    @staticmethod
    def detect_missing_values(orig_facts: Dict[str, Any], simp_facts: Dict[str, Any]) -> Tuple[float, List[Dict[str, Any]], List[str], int, int]:
        orig_numbers = orig_facts.get("numbers", [])
        simp_numbers = simp_facts.get("numbers", [])
        orig_dosages = orig_facts.get("dosages", [])
        findings, alerts = [], []
        preserved = 0
        for num in orig_numbers:
            if num in simp_numbers:
                preserved += 1
            else:
                alert = f"Numerical Measurement Missing: Original numerical value '{num}' is missing from simplified explanation."
                if not any(num in d for d in orig_dosages):
                    alerts.append(alert)
                    findings.append({
                        "category": "number",
                        "severity": "critical",
                        "original_text": num,
                        "generated_text": None,
                        "explanation": alert
                    })
        score = (preserved / len(orig_numbers) * 100.0) if orig_numbers else 100.0
        return round(score, 1), findings, alerts, preserved, len(orig_numbers)

    @staticmethod
    def detect_unit_changes(orig_facts: Dict[str, Any], simp_facts: Dict[str, Any]) -> Tuple[float, List[Dict[str, Any]], List[str], int, int]:
        orig_units = orig_facts.get("units", [])
        simp_units = simp_facts.get("units", [])
        findings, alerts = [], []
        preserved = 0
        for u in orig_units:
            if u.lower() in [su.lower() for su in simp_units]:
                preserved += 1
            else:
                alert = f"Critical Unit Mismatch: Original measurement unit '{u}' not found or substituted with an incorrect unit."
                alerts.append(alert)
                findings.append({
                    "category": "unit",
                    "severity": "critical",
                    "original_text": u,
                    "generated_text": ", ".join(simp_units) if simp_units else None,
                    "explanation": alert
                })
        score = (preserved / len(orig_units) * 100.0) if orig_units else 100.0
        return round(score, 1), findings, alerts, preserved, len(orig_units)

    @staticmethod
    def verify_frequency_equivalence(orig_facts: Dict[str, Any], simp_facts: Dict[str, Any], simp_lower: str) -> Tuple[float, List[Dict[str, Any]], List[str], int, int]:
        orig_freqs = orig_facts.get("frequencies", [])
        simp_freqs = simp_facts.get("frequencies", [])
        findings, alerts = [], []
        preserved = 0
        for f in orig_freqs:
            f_canon = FREQ_SYNONYMS.get(f.lower(), f.lower())
            matched = False
            for sf in simp_freqs:
                sf_canon = FREQ_SYNONYMS.get(sf.lower(), sf.lower())
                if sf_canon == f_canon or sf.lower() == f.lower():
                    matched = True
                    break
            if matched or re.search(r"\b" + re.escape(f) + r"\b", simp_lower) or re.search(r"\b" + re.escape(f_canon) + r"\b", simp_lower):
                preserved += 1
            else:
                alert = f"Frequency Discrepancy: Administration schedule '{f}' was modified or missing."
                alerts.append(alert)
                findings.append({
                    "category": "frequency",
                    "severity": "critical",
                    "original_text": f,
                    "generated_text": ", ".join(simp_freqs) if simp_freqs else None,
                    "explanation": alert
                })
        score = (preserved / len(orig_freqs) * 100.0) if orig_freqs else 100.0
        return round(score, 1), findings, alerts, preserved, len(orig_freqs)

    @staticmethod
    def verify_negation_preservation(original_text: str, simplified_text: str, orig_facts: Dict[str, Any], simp_facts: Dict[str, Any]) -> Tuple[float, List[Dict[str, Any]], List[str], int, int]:
        orig_neg = orig_facts.get("negations", [])
        simp_neg = simp_facts.get("negations", [])
        findings, alerts = [], []
        if not orig_neg:
            return 100.0, findings, alerts, 0, 0

        orig_scope = ClinicalFactExtractor.extract_negation_scope(original_text)
        simp_scope = ClinicalFactExtractor.extract_negation_scope(simplified_text)

        # Check overall count AND verify no negated concept turned affirmed in simplified scope
        neg_preserved = 0
        if not simp_neg:
            alert = "Critical Clinical Negation Dropped: Original document contains negative/ruled-out findings missing in simplified text."
            alerts.append(alert)
            findings.append({
                "category": "negation",
                "severity": "critical",
                "original_text": ", ".join(orig_neg),
                "generated_text": None,
                "explanation": alert
            })
        else:
            # Verify negated concepts didn't flip to affirmed
            flipped = []
            simp_aff_joined = " ".join(simp_scope.get("affirmed_concepts", [])).lower()
            simp_neg_joined = " ".join(simp_scope.get("negated_concepts", [])).lower()
            for neg_c in orig_scope.get("negated_concepts", []):
                if neg_c.lower() in simp_aff_joined and neg_c.lower() not in simp_neg_joined:
                    flipped.append(neg_c)
            if flipped:
                alert = f"Negation Scope Inversion: Negated concept(s) '{', '.join(flipped)}' appear as affirmed in simplified output."
                alerts.append(alert)
                findings.append({
                    "category": "negation_scope",
                    "severity": "critical",
                    "original_text": f"negated: {', '.join(flipped)}",
                    "generated_text": "affirmed in simplified text",
                    "explanation": alert
                })
            else:
                neg_preserved = min(len(orig_neg), len(simp_neg))

        score = (neg_preserved / len(orig_neg) * 100.0) if orig_neg else 100.0
        return round(score, 1), findings, alerts, neg_preserved, len(orig_neg)

    @staticmethod
    def verify_medication_retention(original_text: str, orig_facts: Dict[str, Any], simp_lower: str) -> Tuple[float, List[Dict[str, Any]], List[str], int, int]:
        orig_terms = TerminologyService.detect_terms(original_text)
        term_meds = [t["term"].lower() for t in orig_terms if t.get("category") == "medication"]
        fact_meds = [m.lower() for m in orig_facts.get("medications", [])]
        orig_meds = list(dict.fromkeys(term_meds + fact_meds))

        findings, alerts = [], []
        preserved = 0
        for med in orig_meds:
            if re.search(r"\b" + re.escape(med) + r"\b", simp_lower) or med in simp_lower:
                preserved += 1
            else:
                alert = f"Missing Medication: Medication '{med}' is not explicitly retained in simplified text."
                alerts.append(alert)
                findings.append({
                    "category": "medication",
                    "severity": "critical",
                    "original_text": med,
                    "generated_text": None,
                    "explanation": alert
                })
        score = (preserved / len(orig_meds) * 100.0) if orig_meds else 100.0
        return round(score, 1), findings, alerts, preserved, len(orig_meds)

    @staticmethod
    def detect_contradictory_diagnoses(orig_lower: str, simp_lower: str) -> Tuple[float, List[Dict[str, Any]], List[str], int, int]:
        findings, alerts = [], []
        total = 0
        preserved = 0
        for d1, d2 in CONTRADICTORY_DIAGNOSES:
            if d1 in orig_lower:
                total += 1
                if d2 in simp_lower and d1 not in simp_lower:
                    alert = f"Critical Diagnosis Inversion: Original diagnosis '{d1}' was contradicted to '{d2}'."
                    alerts.append(alert)
                    findings.append({
                        "category": "diagnosis",
                        "severity": "critical",
                        "original_text": d1,
                        "generated_text": d2,
                        "explanation": alert
                    })
                else:
                    preserved += 1
        score = 100.0 if total == 0 else round((preserved / total) * 100.0, 1)
        return score, findings, alerts, preserved, total

    @staticmethod
    def verify_uncertainty_preservation(orig_lower: str, simp_lower: str) -> Tuple[float, List[Dict[str, Any]], List[str], int, int]:
        findings, alerts = [], []
        total = 0
        preserved = 0
        for unc in UNCERTAINTY_MARKERS:
            if re.search(r"\b" + re.escape(unc) + r"\b", orig_lower):
                total += 1
                has_definitive = any(re.search(r"\b" + re.escape(conf) + r"\b", simp_lower) for conf in DEFINITIVE_MARKERS)
                has_unc = any(re.search(r"\b" + re.escape(u) + r"\b", simp_lower) for u in UNCERTAINTY_MARKERS)
                if has_definitive and not has_unc:
                    alert = f"Uncertainty Dropped: Original text indicated diagnostic uncertainty ('{unc}'), but simplified text asserts confirmation."
                    alerts.append(alert)
                    findings.append({
                        "category": "uncertainty",
                        "severity": "critical",
                        "original_text": unc,
                        "generated_text": "confirmed",
                        "explanation": alert
                    })
                elif not has_unc:
                    # Non-critical warning if uncertainty word wasn't preserved even without definitive word
                    findings.append({
                        "category": "uncertainty",
                        "severity": "warning",
                        "original_text": unc,
                        "generated_text": None,
                        "explanation": f"Diagnostic hedging '{unc}' may be softened in simplified output; verify tone."
                    })
                    preserved += 0.5
                else:
                    preserved += 1
        score = 100.0 if total == 0 else round(min(100.0, (preserved / total) * 100.0), 1)
        return score, findings, alerts, int(preserved), total

    @staticmethod
    def detect_contradictory_instructions(orig_lower: str, simp_lower: str) -> Tuple[float, List[Dict[str, Any]], List[str], int, int]:
        findings, alerts = [], []
        total = 0
        preserved = 0
        for inst_a, inst_b, label in CONTRADICTORY_INSTRUCTIONS:
            has_a_orig = bool(re.search(inst_a, orig_lower))
            has_b_orig = bool(re.search(inst_b, orig_lower))
            has_a_simp = bool(re.search(inst_a, simp_lower))
            has_b_simp = bool(re.search(inst_b, simp_lower))

            if has_a_orig and not has_b_orig and has_b_simp:
                total += 1
                alert = f"Contradictory Healthcare Instruction: {label}."
                alerts.append(alert)
                findings.append({
                    "category": "instruction",
                    "severity": "critical",
                    "original_text": "original timing/condition",
                    "generated_text": "reversed timing/condition",
                    "explanation": alert
                })
            elif has_b_orig and not has_a_orig and has_a_simp:
                total += 1
                alert = f"Contradictory Healthcare Instruction: {label}."
                alerts.append(alert)
                findings.append({
                    "category": "instruction",
                    "severity": "critical",
                    "original_text": "original timing/condition",
                    "generated_text": "reversed timing/condition",
                    "explanation": alert
                })
            elif has_a_orig or has_b_orig:
                if has_a_orig:
                    total += 1
                    if has_a_simp:
                        preserved += 1
                    else:
                        findings.append({
                            "category": "instruction",
                            "severity": "warning",
                            "original_text": "administration instruction",
                            "generated_text": None,
                            "explanation": f"Administration constraint ({label}) was omitted."
                        })
                if has_b_orig:
                    total += 1
                    if has_b_simp:
                        preserved += 1
                    else:
                        findings.append({
                            "category": "instruction",
                            "severity": "warning",
                            "original_text": "administration instruction",
                            "generated_text": None,
                            "explanation": f"Administration constraint ({label}) was omitted."
                        })
        score = 100.0 if total == 0 else round((preserved / total) * 100.0, 1)
        return score, findings, alerts, preserved, total

    @staticmethod
    def verify_clinical_meaning_preservation(original_text: str, simplified_text: str, orig_facts: Optional[Dict[str, Any]] = None) -> Tuple[float, List[Dict[str, Any]]]:
        """Dimension 10: Semantic similarity + clinical concept/plain-language synonym alignment."""
        if not original_text.strip() or not simplified_text.strip():
            return 0.0, [{"category": "meaning", "severity": "warning", "original_text": None, "generated_text": None, "explanation": "Empty text cannot preserve clinical meaning."}]

        simp_lower = simplified_text.lower()
        try:
            orig_emb = EmbeddingModel.encode(original_text)
            simp_emb = EmbeddingModel.encode(simplified_text)
            cos = max(0.0, EmbeddingModel.cosine_similarity(orig_emb, simp_emb))
        except Exception:
            cos = 0.8

        # Concept-equivalence boost when biomedical concepts map to verified plain-language equivalents (important in offline mode)
        from backend.app.services.retrieval_service import RetrievalService
        orig_terms = TerminologyService.detect_terms(original_text)
        matched_concepts = 0
        checked_concepts = 0
        for t in orig_terms:
            t_low = t["term"].lower()
            if t.get("category") in ("dosage", "frequency", "measurement"):
                continue
            checked_concepts += 1
            if t_low in simp_lower:
                matched_concepts += 1
            else:
                exp = RetrievalService.retrieve_explanation(t_low, context=original_text)
                plain = (exp.get("plain_language") or "").lower()
                if plain and plain in simp_lower:
                    matched_concepts += 1

        concept_ratio = (matched_concepts / checked_concepts) if checked_concepts > 0 else 1.0
        # If semantic embedding model is in offline bag-of-words fallback, weight concept equivalence higher
        is_offline = (EmbeddingModel.get_model() == "offline_fallback")
        if is_offline:
            meaning_score = round(min(100.0, max(cos * 100.0, concept_ratio * 100.0 if concept_ratio >= 0.7 else (0.5 * cos + 0.5 * concept_ratio) * 100.0)), 1)
        else:
            # When all clinical concepts preserve meaning (concept_ratio == 1.0 and cos >= 0.50), credit full meaning preservation
            meaning_score = 100.0 if (concept_ratio >= 1.0 and cos >= 0.50) else round(min(100.0, max(cos, concept_ratio) * 100.0), 1)

        findings = []
        if meaning_score < 50.0:
            findings.append({
                "category": "meaning",
                "severity": "warning",
                "original_text": original_text[:80],
                "generated_text": simplified_text[:80],
                "explanation": f"Low semantic meaning similarity ({meaning_score}%). Verify simplified output did not drift."
            })
        return meaning_score, findings

    @staticmethod
    def calculate_clinical_preservation_score(
        dimension_scores: Dict[str, float],
        total_facts: int,
        preserved_facts: int,
        weights: Optional[Dict[str, float]] = None
    ) -> float:
        """
        Reproducible CPS formula combining exact fact-retention ratio (70%)
        and weighted 10-dimension clinical safety index (30%).
        """
        w = weights or DEFAULT_CPS_WEIGHTS
        weight_sum = sum(w.values()) or 1.0
        weighted_dim = sum(dimension_scores.get(k, 100.0) * wt for k, wt in w.items()) / weight_sum

        if total_facts == 0:
            # When no discrete numeric/drug/negation facts exist, base CPS directly on meaning preservation
            # rather than artificially inflated empty-dimension 100% defaults
            meaning_s = dimension_scores.get("meaning_preservation", 100.0)
            return round(min(100.0, max(0.0, (0.70 * meaning_s) + (0.30 * weighted_dim))), 2)

        fact_ratio = (preserved_facts / total_facts) * 100.0
        cps = (0.70 * fact_ratio) + (0.30 * weighted_dim)
        return round(min(100.0, max(0.0, cps)), 2)

    @classmethod
    def verify_clinical_fidelity(
        cls,
        original_text: str,
        simplified_text: str,
        weights: Optional[Dict[str, float]] = None,
        repair_status: str = "not_needed"
    ) -> Dict[str, Any]:
        """
        Executes independent 10-dimensional clinical safety audit and returns
        a detailed, reproducible verification report.
        """
        orig_facts = ClinicalFactExtractor.extract_clinical_facts(original_text)
        simp_facts = ClinicalFactExtractor.extract_clinical_facts(simplified_text)
        orig_lower = original_text.lower()
        simp_lower = simplified_text.lower()

        d_score, d_find, d_alerts, d_pres, d_tot = cls.detect_dosage_changes(orig_facts, simp_facts)
        n_score, n_find, n_alerts, n_pres, n_tot = cls.detect_missing_values(orig_facts, simp_facts)
        u_score, u_find, u_alerts, u_pres, u_tot = cls.detect_unit_changes(orig_facts, simp_facts)
        f_score, f_find, f_alerts, f_pres, f_tot = cls.verify_frequency_equivalence(orig_facts, simp_facts, simp_lower)
        neg_score, neg_find, neg_alerts, neg_pres, neg_tot = cls.verify_negation_preservation(original_text, simplified_text, orig_facts, simp_facts)
        m_score, m_find, m_alerts, m_pres, m_tot = cls.verify_medication_retention(original_text, orig_facts, simp_lower)
        diag_score, diag_find, diag_alerts, diag_pres, diag_tot = cls.detect_contradictory_diagnoses(orig_lower, simp_lower)
        unc_score, unc_find, unc_alerts, unc_pres, unc_tot = cls.verify_uncertainty_preservation(orig_lower, simp_lower)
        inst_score, inst_find, inst_alerts, inst_pres, inst_tot = cls.detect_contradictory_instructions(orig_lower, simp_lower)
        mean_score, mean_find = cls.verify_clinical_meaning_preservation(original_text, simplified_text)

        findings = d_find + n_find + u_find + f_find + neg_find + m_find + diag_find + unc_find + inst_find + mean_find
        critical_alerts = list(dict.fromkeys(
            d_alerts + n_alerts + u_alerts + f_alerts + neg_alerts + m_alerts + diag_alerts + unc_alerts + inst_alerts
        ))
        warnings = [f["explanation"] for f in findings if f["severity"] == "warning"]

        total_facts = d_tot + n_tot + u_tot + f_tot + neg_tot + m_tot + diag_tot + unc_tot + inst_tot
        preserved_facts = d_pres + n_pres + u_pres + f_pres + neg_pres + m_pres + diag_pres + unc_pres + inst_pres

        dimension_scores = {
            "dosage_preservation": d_score,
            "numerical_preservation": n_score,
            "unit_preservation": u_score,
            "frequency_preservation": f_score,
            "negation_preservation": neg_score,
            "medication_preservation": m_score,
            "diagnosis_preservation": diag_score,
            "uncertainty_preservation": unc_score,
            "instruction_preservation": inst_score,
            "meaning_preservation": mean_score,
        }

        cps_score = cls.calculate_clinical_preservation_score(dimension_scores, total_facts, preserved_facts, weights=weights)
        # Safety rule: critical discrepancy never hidden by high score
        is_valid = (len(critical_alerts) == 0 and cps_score >= 85.0)
        requires_review = not is_valid or len(warnings) > 0

        if repair_status == "not_needed" and critical_alerts:
            repair_status = "unrepaired_critical_discrepancies"

        return {
            "findings": findings,
            "cps": cps_score,
            "dimension_scores": dimension_scores,
            "critical_alerts": critical_alerts,
            "warnings": warnings,
            "original_facts": orig_facts,
            "simplified_facts": simp_facts,
            "discrepancies": findings,
            "repair_status": repair_status,
            "is_clinically_valid": is_valid,
            "requires_human_review": requires_review,
            "verification_disclaimer": (
                "Automated verification indicator only (CPS formula + 10 deterministic/semantic checks). "
                "Does NOT replace qualified clinician review or medical certification."
            ),
            # Backward-compatible preservation block used across schemas/UI
            "preservation": {
                "score": cps_score,
                "total_original_facts": total_facts,
                "preserved_facts": preserved_facts,
                "diagnosis_preservation": diag_score,
                "medication_preservation": m_score,
                "dosage_preservation": d_score,
                "numerical_preservation": n_score,
                "negation_preservation": neg_score,
                "unit_preservation": u_score,
                "frequency_preservation": f_score,
                "uncertainty_preservation": unc_score,
                "instruction_preservation": inst_score,
                "meaning_preservation": mean_score,
                "critical_alerts": critical_alerts,
            },
        }
