"""
Fact-Locked Retrieval-Augmented Medical Text Simplification Service
Implements:
- Clinical fact extraction & span protection (protect_clinical_spans / restore_protected_spans)
- Retrieval-augmented medical definition injection (MedlinePlus + UMLS/README)
- Two-Pass Clinical Critic Automatic Repair
- 4-Pillar Patient-Centered Action Summary (strictly source-grounded schedule)
- Literacy-Adaptive (grade_5, grade_8, caregiver) and Multilingual (en, es, hi, fr, de) output
"""

import re
import logging
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime, timezone

from backend.app.ml.preprocessing import (
    normalize_medical_text,
    expand_clinical_abbreviations,
    split_into_medical_sentences,
)
from backend.app.ml.clinical_fact_extractor import ClinicalFactExtractor
from backend.app.services.terminology_service import TerminologyService
from backend.app.services.retrieval_service import RetrievalService

logger = logging.getLogger("simplification_service")

LAB_REPORT_TERMS = {
    r"\b(?:bio\.?\s*ref\.?\s*interval|reference\s+interval|biological\s+reference\s+interval)\b": "Normal reference range",
    r"\b(?:hscrp|hs-crp)\b": "hsCRP (high-sensitivity C-reactive protein, an inflammation marker)",
    r"\b(?:apo\s*b|apolipoprotein\s*b)\b": "Apolipoprotein B (a protein that carries heart disease risk cholesterol)",
    r"\b(?:fbs|fasting\s+blood\s+sugar|fasting\s+blood\s+glucose)\b": "fasting blood sugar",
    r"\b(?:lipid\s+profile|lipid\s+panel)\b": "lipid profile (cholesterol blood test)",
    r"\b(?:serum\s+creatinine)\b": "creatinine (a waste product filtered by the kidneys)",
    r"\b(?:blood\s+urea\s+nitrogen|bun)\b": "BUN (blood urea nitrogen, a kidney health test)",
    r"\begfr\b": "eGFR (estimated kidney filtration rate)",
    r"\b(?:sgpt|alt)\b": "ALT (a liver enzyme)",
    r"\b(?:sgot|ast)\b": "AST (a liver enzyme)",
    r"\b(?:cbc|complete\s+blood\s+count)\b": "complete blood count (standard blood cell test)",
    r"\b(?:wbc\s+count|wbc)\b": "white blood cell count (infection-fighting cells)",
    r"\b(?:rbc\s+count|rbc)\b": "red blood cell count (oxygen-carrying cells)",
    r"\b(?:platelet\s+count|platelets)\b": "platelets (blood cells that help form clots)",
    r"\b(?:glycated\s+hemoglobin|hba1c)\b": "HbA1c (average 3-month blood sugar)",
    r"\b(?:tsh|thyroid\s+stimulating\s+hormone)\b": "TSH (thyroid stimulating hormone)",
    r"\b(?:ecg|ekg|electrocardiogram)\b": "electrocardiogram (recording of the heart's electrical rhythm)",
    r"\b(?:x-ray\s+chest|chest\s+x-ray)\b": "chest X-ray",
}

GRADE_5_TERMS = {
    r"\bhypertension\b": "high blood pressure",
    r"\bmyocardial\s+infarction\b": "heart attack",
    r"\bdyspnea\b": "trouble breathing",
    r"\bedema\b": "swelling",
    r"\berythema\b": "redness of skin",
    r"\bpruritus\b": "itchiness",
    r"\bfebrile\b": "fever",
    r"\bcephalalgia\b": "headache",
    r"\banalgesic\b": "pain medicine",
    r"\bantipyretic\b": "fever reducer",
    r"\bhyperglycemia\b": "high blood sugar",
    r"\bhypoglycemia\b": "low blood sugar",
    r"\brenal\b": "kidney",
    r"\bhepatic\b": "liver",
    r"\bcardiac\b": "heart",
    r"\bpulmonary\b": "lung",
    r"\bacute\s+bronchitis\b": "chest cold",
    r"\bpharyngitis\b": "sore throat",
    r"\brhinitis\b": "runny nose",
    r"\botitis\s+media\b": "ear infection",
    r"\bcontusion\b": "bruise",
    r"\blaceration\b": "cut",
    r"\bfracture\b": "broken bone",
    r"\bhematoma\b": "blood blister under skin",
}

# Clinical translations strictly protecting numbers, dosages, units, drug names, and negation/uncertainty semantics
TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "es": {
        r"\bPatient\b": "Paciente",
        r"\bPrescribed\b": "Recetado",
        r"\btake\b": "tome",
        r"\btwice daily\b": "dos veces al día",
        r"\btwice a day\b": "dos veces al día",
        r"\bonce daily\b": "una vez al día",
        r"\bthree times daily\b": "tres veces al día",
        r"\bwith meals\b": "con las comidas",
        r"\bwith food\b": "con alimentos",
        r"\bon an empty stomach\b": "con el estómago vacío",
        r"\bby mouth\b": "por vía oral",
        r"\bas needed\b": "según sea necesario",
        r"\bat bedtime\b": "al acostarse",
        r"\bNo evidence of\b": "Sin evidencia de",
        r"\bpossible\b": "posible",
        r"\bsuspected\b": "sospechado",
        r"\bblood pressure\b": "presión arterial",
        r"\bhigh blood pressure\b": "presión arterial alta",
        r"\bheart attack\b": "ataque cardíaco",
        r"\bshortness of breath\b": "dificultad para respirar",
        r"\bblood sugar\b": "azúcar en sangre",
        r"\bkidney\b": "riñón",
        r"\bliver\b": "hígado",
        r"\bheart\b": "corazón",
        r"\blung\b": "pulmón",
        r"\bswelling\b": "hinchazón",
        r"\bchest pain\b": "dolor de pecho",
    },
    "hi": {
        r"\bPatient\b": "मरीज (Patient)",
        r"\bPrescribed\b": "निर्धारित दवा",
        r"\btake\b": "लें (Take)",
        r"\btwice daily\b": "दिन में दो बार (twice daily)",
        r"\btwice a day\b": "दिन में दो बार (twice a day)",
        r"\bonce daily\b": "दिन में एक बार (once daily)",
        r"\bwith meals\b": "भोजन के साथ",
        r"\bwith food\b": "खाने के साथ",
        r"\bon an empty stomach\b": "खाली पेट",
        r"\bby mouth\b": "मुंह से (by mouth)",
        r"\bas needed\b": "आवश्यकता पड़ने पर (as needed)",
        r"\bNo evidence of\b": "का कोई प्रमाण नहीं (No evidence of)",
        r"\bpossible\b": "संभावित (possible)",
        r"\bsuspected\b": "संदिग्ध (suspected)",
        r"\bblood pressure\b": "रक्तचाप (Blood Pressure)",
        r"\bhigh blood pressure\b": "उच्च रक्तचाप (High BP)",
        r"\bheart attack\b": "दिल का दौरा (Heart Attack)",
        r"\bshortness of breath\b": "सांस लेने में तकलीफ",
        r"\bblood sugar\b": "ब्लड शुगर (Blood Sugar)",
        r"\bkidney\b": "गुर्दा (Kidney)",
        r"\bliver\b": "जिगर (Liver)",
        r"\bheart\b": "दिल (Heart)",
        r"\bswelling\b": "सूजन (swelling)",
    },
    "fr": {
        r"\bPatient\b": "Patient",
        r"\bPrescribed\b": "Prescrit",
        r"\btake\b": "prendre",
        r"\btwice daily\b": "deux fois par jour",
        r"\bonce daily\b": "une fois par jour",
        r"\bwith meals\b": "avec les repas",
        r"\bwith food\b": "avec de la nourriture",
        r"\bon an empty stomach\b": "à jeun",
        r"\bby mouth\b": "par voie orale",
        r"\bas needed\b": "au besoin",
        r"\bNo evidence of\b": "Aucun signe de",
        r"\bpossible\b": "possible",
        r"\bsuspected\b": "suspecté",
        r"\bblood pressure\b": "tension artérielle",
        r"\bhigh blood pressure\b": "hypertension artérielle",
        r"\bheart attack\b": "crise cardiaque",
        r"\bshortness of breath\b": "essoufflement",
        r"\bblood sugar\b": "glycémie",
        r"\bkidney\b": "rein",
        r"\bliver\b": "foie",
    },
    "de": {
        r"\bPatient\b": "Patient",
        r"\bPrescribed\b": "Verordnet",
        r"\btake\b": "einnehmen",
        r"\btwice daily\b": "zweimal täglich",
        r"\bonce daily\b": "einmal täglich",
        r"\bwith meals\b": "zu den Mahlzeiten",
        r"\bwith food\b": "mit dem Essen",
        r"\bon an empty stomach\b": "auf nüchternen Magen",
        r"\bby mouth\b": "zum Einnehmen",
        r"\bas needed\b": "bei Bedarf",
        r"\bNo evidence of\b": "Kein Hinweis auf",
        r"\bpossible\b": "möglich",
        r"\bsuspected\b": "vermutet",
        r"\bblood pressure\b": "Blutdruck",
        r"\bhigh blood pressure\b": "Bluthochdruck",
        r"\bheart attack\b": "Herzinfarkt",
        r"\bshortness of breath\b": "Kurzatmigkeit",
        r"\bblood sugar\b": "Blutzucker",
        r"\bkidney\b": "Niere",
        r"\bliver\b": "Leber",
    },
}


class SimplificationService:
    _lru_cache: Dict[str, Any] = {}

    @classmethod
    def _cache_put(cls, key: str, value: Any):
        if len(cls._lru_cache) > 1000:
            cls._lru_cache.pop(next(iter(cls._lru_cache)))
        cls._lru_cache[key] = value

    @staticmethod
    def extract_clinical_facts(text: str) -> Dict[str, Any]:
        """Step 1 of Fact-Locked RAG: Extracts protected clinical facts prior to rewriting."""
        return ClinicalFactExtractor.extract_clinical_facts(text)

    @staticmethod
    def protect_clinical_spans(text: str) -> Tuple[str, Dict[str, str]]:
        """
        Locks clinical spans (dosages, durations, units, key instructions, uncertainty/negation triggers)
        using deterministic placeholder tokens so lexical rules or neural models cannot alter them.
        """
        from backend.app.ml.clinical_fact_extractor import (
            DOSAGE_PATTERN, DURATION_PATTERN, INSTRUCTION_PATTERN
        )
        span_map: Dict[str, str] = {}
        protected_text = text
        counter = 0

        for pat in (DOSAGE_PATTERN, DURATION_PATTERN, INSTRUCTION_PATTERN):
            def _mask(match):
                nonlocal counter
                token = f"__CLIN_SPAN_{counter}__"
                span_map[token] = match.group(0)
                counter += 1
                return token
            protected_text = pat.sub(_mask, protected_text)

        return protected_text, span_map

    @staticmethod
    def restore_protected_spans(text: str, span_map: Dict[str, str]) -> str:
        """Restores locked clinical spans verbatim back into the candidate text."""
        restored = text
        for token, original_val in span_map.items():
            restored = restored.replace(token, original_val)
        return restored

    @staticmethod
    def retrieve_medical_context(text: str, detected_terms: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """Retrieves verified MedlinePlus / UMLS context entries for complex terms in text."""
        terms = detected_terms if detected_terms is not None else TerminologyService.detect_terms(text)
        contexts = []
        for t in terms:
            t_str = t.get("term", "")
            if not t_str or t.get("category") in ("dosage", "measurement", "frequency"):
                continue
            exp = RetrievalService.retrieve_explanation(t_str, context=text)
            contexts.append({
                "term": t_str,
                "category": t.get("category", "general"),
                **exp
            })
        return contexts

    @staticmethod
    def verify_fact_preservation(original_text: str, simplified_text: str) -> Dict[str, Any]:
        """Audits simplified text against original text via 10-dimension VerificationService."""
        from backend.app.services.verification_service import VerificationService
        return VerificationService.verify_clinical_fidelity(original_text, simplified_text)

    @staticmethod
    def translate_clinical_text(text: str, target_lang: str) -> Dict[str, Any]:
        """
        Translates lay phrases while strictly shielding dosages, numbers, units, and drug names.
        Reports confidence and fallback indicator if target language is unsupported or partial.
        """
        if not text or not target_lang or target_lang == "en":
            return {"translated_text": text, "confidence": 1.0, "fallback_used": False}

        if target_lang not in TRANSLATIONS:
            return {
                "translated_text": text,
                "confidence": 0.0,
                "fallback_used": True,
                "note": f"Language '{target_lang}' is not supported; fell back safely to verified English text."
            }

        # Protect clinical spans (dosages, numbers, durations) before applying dictionary rules
        masked, span_map = SimplificationService.protect_clinical_spans(text)
        translated = masked
        hits = 0
        for pat, rep in TRANSLATIONS[target_lang].items():
            if re.search(pat, translated, flags=re.IGNORECASE):
                translated = re.sub(pat, rep, translated, flags=re.IGNORECASE)
                hits += 1

        translated = SimplificationService.restore_protected_spans(translated, span_map)
        word_cnt = max(1, len(text.split()))
        confidence = round(min(0.95, 0.50 + min(0.45, hits / max(2.0, word_cnt * 0.25))), 2)
        return {
            "translated_text": translated,
            "confidence": confidence,
            "fallback_used": hits == 0,
            "note": (
                "Partial phrase-level clinical translation preserving drugs, dosages, and units verbatim."
                if hits > 0 else "No translatable phrase matched; preserved verified English phrasing."
            )
        }

    @classmethod
    def simplify_sentence(cls, sentence: str, audience_level: str = "grade_8") -> Tuple[str, List[Dict[str, Any]]]:
        """
        Fact-Locked RAG sentence simplifier:
        1. Expands clinical frequency/dosing shorthand safely.
        2. Protects critical dosage, duration, and instruction spans.
        3. Clarifies laboratory/diagnostic terms.
        4. Detects terms and retrieves grounded MedlinePlus/UMLS definitions.
        5. Injects plain-language explanations while keeping original medical term/drug intact.
        """
        norm_sent = normalize_medical_text(sentence)
        expanded = expand_clinical_abbreviations(norm_sent)

        # Protect dosages, durations, and key instructions before term substitution
        protected_text, span_map = cls.protect_clinical_spans(expanded)

        result_text = protected_text
        for pattern, replacement in LAB_REPORT_TERMS.items():
            if re.search(pattern, result_text, flags=re.IGNORECASE):
                result_text = re.sub(pattern, replacement, result_text, count=1, flags=re.IGNORECASE)

        if audience_level == "grade_5":
            for pattern, replacement in GRADE_5_TERMS.items():
                if re.search(pattern, result_text, flags=re.IGNORECASE):
                    result_text = re.sub(pattern, replacement, result_text, count=1, flags=re.IGNORECASE)

        # Restore protected clinical spans before term detection so all character spans remain authentic
        result_text = cls.restore_protected_spans(result_text, span_map)
        detected_terms = TerminologyService.detect_terms(result_text)
        applied_terms: List[Dict[str, Any]] = []

        # Track whether original medical facts stay traceable alongside lay phrasing
        for term_info in detected_terms:
            t_category = term_info.get("category", "")
            t_str = term_info.get("term", "")

            if t_category in ["dosage", "measurement", "frequency"]:
                continue

            explanation = RetrievalService.retrieve_explanation(t_str, context=norm_sent)
            term_info["definition"] = explanation.get("definition")
            term_info["plain_language"] = explanation.get("plain_language")
            term_info["source_title"] = explanation.get("source_title")
            term_info["source_url"] = explanation.get("source_url")
            term_info["grounded_in_kb"] = explanation.get("grounded_in_kb", False)
            applied_terms.append(term_info)

            if not explanation.get("grounded_in_kb", False):
                # Abstain from injecting unverified definitions
                continue

            plain = explanation.get("plain_language")
            if plain and plain.lower() != t_str.lower():
                pattern = r"\b" + re.escape(t_str) + r"\b"
                words_count = len(plain.split())

                if audience_level == "grade_5":
                    if t_category != "medication" and words_count <= 5:
                        # Keep drug/condition recognizable with parenthetical or clean replacement
                        result_text = re.sub(pattern, f"{plain} ({t_str})" if t_category == "disease" else plain, result_text, count=1, flags=re.IGNORECASE)
                    else:
                        result_text = re.sub(pattern, f"{t_str} ({plain})", result_text, count=1, flags=re.IGNORECASE)
                elif t_category == "medication":
                    if words_count <= 10 and len(plain) <= 65:
                        result_text = re.sub(pattern, f"{t_str} ({plain})", result_text, count=1, flags=re.IGNORECASE)
                elif words_count <= 6 and len(plain) <= 45:
                    # Preserve medical term alongside lay phrasing for Objective 1 & 2 traceability
                    result_text = re.sub(pattern, f"{plain} ({t_str})", result_text, count=1, flags=re.IGNORECASE)
                elif words_count <= 14 and len(plain) <= 95:
                    result_text = re.sub(pattern, f"{t_str} ({plain})", result_text, count=1, flags=re.IGNORECASE)

        # Clause splitting for readability
        max_words = 16 if audience_level == "grade_5" else 26
        words = result_text.split()
        if len(words) > max_words:
            connectors = re.search(r"\b(and\s+also|and\s+the|which\s+shows|accompanied\s+by|resulting\s+in|,\s+with)\b", result_text, flags=re.IGNORECASE)
            if connectors:
                start_pos = connectors.start()
                first_part = result_text[:start_pos].strip().rstrip(",;")
                second_part = result_text[connectors.end():].strip()
                if second_part:
                    second_part = second_part[0].upper() + second_part[1:]
                    result_text = f"{first_part}. {second_part}"

        return result_text, applied_terms

    @classmethod
    def two_pass_critic_repair(cls, original_text: str, draft_text: str) -> Dict[str, Any]:
        """
        Two-Pass Clinical Critic & Targeted Auto-Repair:
        Pass 1: Extracts clinical facts from candidate vs original.
        Pass 2: Repairs missing dosages, medications, numerical values, units, negations,
        and diagnostic uncertainty selectively without rewriting correct sentences.
        Flags unrepairable contradictions for clinician review rather than silently claiming safety.
        """
        from backend.app.services.verification_service import VerificationService

        pre_ver = VerificationService.verify_clinical_fidelity(original_text, draft_text)
        if pre_ver["is_clinically_valid"] and not pre_ver["critical_alerts"]:
            return {
                "repaired_text": draft_text,
                "was_repaired": False,
                "repairs_applied": [],
                "unrepairable_flags": [],
                "repair_status": "clean_no_repair_needed",
                "requires_human_review": pre_ver["requires_human_review"],
                "verification_after": pre_ver
            }

        orig_facts = pre_ver["original_facts"]
        repaired = draft_text
        repaired_lower = repaired.lower()
        repairs_applied: List[str] = []
        unrepairable_flags: List[str] = []
        patches: List[str] = []

        # Detect contradictions first (cannot be safely auto-patched away without overwriting meaning)
        for f in pre_ver["findings"]:
            if f["category"] in ("diagnosis", "instruction") and f["severity"] == "critical":
                unrepairable_flags.append(f["explanation"])

        # 1. Repair missing dosages
        simp_dosages_norm = [re.sub(r"\s+", "", d.lower()) for d in pre_ver["simplified_facts"].get("dosages", [])]
        missing_dosages = [
            d for d in orig_facts.get("dosages", [])
            if re.sub(r"\s+", "", d.lower()) not in simp_dosages_norm
        ]
        if missing_dosages:
            patches.append(f"Prescribed dosage: {', '.join(missing_dosages)}")
            repairs_applied.append(f"Restored missing dosage(s): {', '.join(missing_dosages)}")

        # 2. Repair missing medication names
        missing_meds = [
            m for m in orig_facts.get("medications", [])
            if not re.search(r"\b" + re.escape(m) + r"\b", repaired_lower)
        ]
        if missing_meds:
            patches.append(f"Prescribed medication(s): {', '.join(missing_meds)}")
            repairs_applied.append(f"Restored missing medication name(s): {', '.join(missing_meds)}")

        # 3. Repair missing units
        simp_units = [u.lower() for u in pre_ver["simplified_facts"].get("units", [])]
        missing_units = [u for u in orig_facts.get("units", []) if u.lower() not in simp_units]
        if missing_units:
            # Find original clause carrying the unit + number if available
            unit_clauses = []
            for sent in split_into_medical_sentences(original_text):
                if any(re.search(r"\b" + re.escape(mu) + r"\b", sent, re.IGNORECASE) for mu in missing_units):
                    unit_clauses.append(sent.strip())
            if unit_clauses:
                patches.append(f"Exact measurements: {unit_clauses[0]}")
                repairs_applied.append(f"Restored exact unit measurement(s): {', '.join(missing_units)}")

        # 4. Repair dropped negations / negated scope concepts
        missing_neg_concepts = []
        for neg_c in orig_facts.get("negated_concepts", []):
            if neg_c.lower() not in repaired_lower and len(neg_c) >= 3:
                missing_neg_concepts.append(neg_c)
        if not pre_ver["simplified_facts"].get("negations") and orig_facts.get("negations"):
            if missing_neg_concepts:
                patches.append(f"No evidence of / Negative for: {', '.join(missing_neg_concepts)}")
                repairs_applied.append(f"Restored negated clinical findings: {', '.join(missing_neg_concepts)}")
            else:
                patches.append(f"Confirmed negative findings present in original note ({', '.join(orig_facts['negations'])})")
                repairs_applied.append("Restored negation qualifier")

        # 5. Repair lost clinical uncertainty
        orig_unc = orig_facts.get("uncertainties", [])
        simp_unc = pre_ver["simplified_facts"].get("uncertainties", [])
        if orig_unc and not simp_unc:
            patches.append(f"Clinical uncertainty note ({', '.join(orig_unc)} — not yet definitively confirmed)")
            repairs_applied.append(f"Restored diagnostic uncertainty marker(s): {', '.join(orig_unc)}")

        if patches:
            patch_str = ". ".join(patches)
            repaired = f"{repaired.rstrip('. ')}. Safety Note: {patch_str}."

        post_ver = VerificationService.verify_clinical_fidelity(
            original_text,
            repaired,
            repair_status="repaired" if repairs_applied else "unrepaired"
        )

        # If unresolved critical alerts or unrepairable contradictions remain, flag for clinician review
        if post_ver["critical_alerts"] or unrepairable_flags:
            repair_status = "requires_clinician_review"
            requires_human_review = True
        elif repairs_applied:
            repair_status = "auto_repaired_verified"
            requires_human_review = post_ver["requires_human_review"]
        else:
            repair_status = "requires_clinician_review"
            requires_human_review = True

        return {
            "repaired_text": repaired,
            "was_repaired": bool(repairs_applied),
            "repairs_applied": repairs_applied,
            "unrepairable_flags": unrepairable_flags,
            "repair_status": repair_status,
            "requires_human_review": requires_human_review,
            "verification_after": post_ver
        }

    @classmethod
    def auto_repair_clinical_discrepancies(cls, original_text: str, draft_text: str) -> str:
        """Backward-compatible wrapper returning only repaired text string."""
        return cls.two_pass_critic_repair(original_text, draft_text)["repaired_text"]

    @classmethod
    def generate_simplification(
        cls,
        text: str,
        audience_level: str = "grade_8",
        language: str = "en"
    ) -> Dict[str, Any]:
        """
        Generates Fact-Locked RAG simplification with traceability, multilingual support,
        and Two-Pass Critic verification/repair.
        """
        cache_key = f"simp:{audience_level}:{language}:{hash(text)}"
        if cache_key in cls._lru_cache:
            return dict(cls._lru_cache[cache_key])

        cleaned = normalize_medical_text(text)
        sentences = split_into_medical_sentences(cleaned)

        simplified_sentences = []
        sentence_alignments = []
        all_terms = []

        for sent in sentences:
            simp_sent, terms = cls.simplify_sentence(sent, audience_level=audience_level)
            simplified_sentences.append(simp_sent)
            all_terms.extend(terms)
            sentence_alignments.append({
                "original": sent,
                "simplified": simp_sent
            })

        full_simplified = " ".join(simplified_sentences)

        if audience_level == "caregiver":
            full_simplified = (
                f"{full_simplified}\n\n"
                f"Caregiver Support Notes: Track exact doses and timing on a daily log, monitor for new or worsening symptoms "
                f"listed in the report, and contact the patient's physician before altering any medication schedule."
            )

        translation_meta = {"confidence": 1.0, "fallback_used": False, "note": "English (source language)"}
        if language and language != "en":
            tr_res = cls.translate_clinical_text(full_simplified, language)
            full_simplified = tr_res["translated_text"]
            translation_meta = {
                "confidence": tr_res["confidence"],
                "fallback_used": tr_res["fallback_used"],
                "note": tr_res.get("note", "")
            }

        # Run Two-Pass Clinical Critic Auto-Repair ONLY for English or factual patch preservation
        # (Note: multilingual text retains English medications/dosages verbatim)
        repair_res = cls.two_pass_critic_repair(text, full_simplified)
        full_simplified = repair_res["repaired_text"]

        deduped_terms = []
        seen = set()
        for t in all_terms:
            t_name = t.get("term", "").lower()
            if t_name not in seen:
                seen.add(t_name)
                deduped_terms.append(t)

        out = {
            "original_text": text,
            "simplified_text": full_simplified,
            "detected_terms": deduped_terms,
            "sentence_count": len(sentences),
            "sentence_alignments": sentence_alignments,
            "audience_level": audience_level,
            "language": language,
            "translation_meta": translation_meta,
            "repair_status": repair_res["repair_status"],
            "repairs_applied": repair_res["repairs_applied"],
            "requires_human_review": repair_res["requires_human_review"],
            "created_at": datetime.now(timezone.utc)
        }
        cls._cache_put(cache_key, out)
        return out

    @classmethod
    def generate_pure_summary(
        cls,
        text: str,
        audience_level: str = "grade_8",
        language: str = "en"
    ) -> Dict[str, Any]:
        """
        Generates the Four-Pillar Actionable Clinical Summary:
        1. Understanding Your Diagnosis & Condition
        2. Medication & Prescription Schedule (Morning / Afternoon / Evening / Bedtime / As Needed — never fabricated)
        3. Warning Signs & Red Flags
        4. Next Steps & Daily Care
        """
        from backend.app.services.verification_service import VerificationService
        from backend.app.services.terminology_service import COMMON_MEDICATIONS, COMMON_DISEASES, COMMON_SYMPTOMS, EXCLUDED_WORDS

        if not text:
            return {
                "original_text": "",
                "pure_summary": "",
                "sections": [],
                "findings_diagnosis": "",
                "prescriptions_dosages": "",
                "precautions_warnings": "",
                "next_steps_care": "",
                "medication_schedule": {},
                "source_references": [],
                "fact_preservation_score": 100.0,
                "hallucinations_detected": 0,
                "is_certified_pure": True,
                "critical_alerts": [],
                "created_at": datetime.now(timezone.utc)
            }

        facts = cls.extract_clinical_facts(text)
        detected_terms = TerminologyService.detect_terms(text)

        conditions: List[str] = []
        medications: List[str] = []
        symptoms: List[str] = []
        procedures: List[str] = []

        for med in COMMON_MEDICATIONS:
            m = re.search(r"\b" + re.escape(med) + r"\b", text, re.IGNORECASE)
            if m and m.group().lower() not in [x.lower() for x in medications]:
                medications.append(m.group())

        for dis in COMMON_DISEASES:
            m = re.search(r"\b" + re.escape(dis) + r"\b", text, re.IGNORECASE)
            if m and m.group().lower() not in [x.lower() for x in conditions]:
                conditions.append(m.group())

        for sym in COMMON_SYMPTOMS:
            m = re.search(r"\b" + re.escape(sym) + r"\b", text, re.IGNORECASE)
            if m and m.group().lower() not in [x.lower() for x in symptoms]:
                symptoms.append(m.group())

        for t in detected_terms:
            cat = t.get("category", "")
            term_name = t.get("term", "").strip()
            if term_name.lower() in EXCLUDED_WORDS or len(term_name) < 3:
                continue
            if any(med in term_name.lower() for med in COMMON_MEDICATIONS):
                continue
            if cat in ["disease", "medical_term", "clinical_concept"]:
                if not any(term_name.lower() in c.lower() for c in conditions):
                    conditions.append(term_name)
            elif cat == "medication":
                if not any(term_name.lower() == m.lower() for m in medications):
                    medications.append(term_name)
            elif cat == "symptom":
                if not any(term_name.lower() in s.lower() for s in symptoms):
                    symptoms.append(term_name)
            elif cat == "procedure":
                if not any(term_name.lower() == p.lower() for p in procedures):
                    procedures.append(term_name)

        base_result = cls.generate_simplification(text, audience_level=audience_level, language=language)
        simplified_text = base_result["simplified_text"]

        # Track verified citations
        source_refs = []
        seen_urls = set()

        # Pillar 1: Understanding Your Diagnosis & Condition
        findings_parts = []
        if conditions:
            plain_conds = []
            for c in conditions:
                exp = RetrievalService.retrieve_explanation(c, context=text)
                if exp.get("grounded_in_kb") and exp.get("source_url") not in seen_urls:
                    seen_urls.add(exp["source_url"])
                    source_refs.append({"term": c, "title": exp["source_title"], "url": exp["source_url"]})
                plain = exp.get("plain_language")
                if exp.get("grounded_in_kb") and plain and plain.lower() != c.lower():
                    plain_conds.append(f"{c} ({plain})")
                else:
                    plain_conds.append(c)
            findings_parts.append(f"Identified Conditions: {', '.join(plain_conds)}.")
        if symptoms:
            findings_parts.append(f"Reported Symptoms Under Evaluation: {', '.join(symptoms)}.")
        if procedures:
            findings_parts.append(f"Tests & Procedures: {', '.join(procedures)}.")
        if facts.get("uncertainties"):
            findings_parts.append(f"Diagnostic Certainty Note: Uses uncertain language ({', '.join(facts['uncertainties'])}) — not yet confirmed unless stated otherwise.")

        findings_diagnosis = (
            (" ".join(findings_parts) + "\n\n" + simplified_text)
            if findings_parts else simplified_text
        )

        # Pillar 2: Medication & Prescription Schedule (strictly grounded; NEVER invent unstated slots)
        schedule_slots: Dict[str, List[str]] = {
            "Morning": [],
            "Afternoon": [],
            "Evening": [],
            "Bedtime": [],
            "As Needed": [],
            "Timing Not Specified in Record": []
        }

        sentences = split_into_medical_sentences(text)
        rx_parts = []
        used_med_clauses = set()

        for med in medications:
            exp = RetrievalService.retrieve_explanation(med, context=text)
            if exp.get("grounded_in_kb") and exp.get("source_url") not in seen_urls:
                seen_urls.add(exp["source_url"])
                source_refs.append({"term": med, "title": exp["source_title"], "url": exp["source_url"]})
            plain_use = exp.get("plain_language", "prescribed medicine") if exp.get("grounded_in_kb") else "requires clinician confirmation"

            # Locate sentence mentioning this exact medication
            med_sent = next(
                (s for s in sentences if re.search(r"\b" + re.escape(med) + r"\b", s, re.IGNORECASE)),
                ""
            )
            sent_facts = cls.extract_clinical_facts(med_sent) if med_sent else {}
            dose = sent_facts.get("dosages", ["dosage not stated in excerpt"])[0] if sent_facts.get("dosages") else "dosage not stated in excerpt"
            freq = sent_facts.get("frequencies", ["frequency not stated"])[0] if sent_facts.get("frequencies") else "frequency not stated"
            route = sent_facts.get("routes", [""])[0] if sent_facts.get("routes") else ""
            duration = sent_facts.get("durations", [""])[0] if sent_facts.get("durations") else ""
            inst = ", ".join(sent_facts.get("instructions", [])) if sent_facts.get("instructions") else ""

            sent_l = med_sent.lower()
            assigned_slots = []
            if any(k in sent_l for k in ("morning", "breakfast", "qd", "once daily", "once a day", "am")):
                assigned_slots.append("Morning")
            if any(k in sent_l for k in ("afternoon", "2 pm", "noon", "lunch", "tid", "three times", "q6h", "q8h")):
                assigned_slots.append("Afternoon")
            if any(k in sent_l for k in ("evening", "dinner", "bid", "twice daily", "twice a day", "pm", "q12h")):
                assigned_slots.append("Evening")
            if any(k in sent_l for k in ("bedtime", "night", "hs", "sleep")):
                assigned_slots.append("Bedtime")
            if any(k in sent_l for k in ("prn", "as needed", "for fever", "for pain")):
                assigned_slots.append("As Needed")
            if not assigned_slots:
                assigned_slots.append("Timing Not Specified in Record")

            details = [f"{dose}"]
            if route:
                details.append(route)
            details.append(freq)
            if duration:
                details.append(duration)
            if inst:
                details.append(f"({inst})")
            detail_str = ", ".join(details)
            entry_line = f"{med} ({plain_use}): {detail_str}"

            for sl in assigned_slots:
                schedule_slots[sl].append(entry_line)

            slot_badge = " / ".join(assigned_slots)
            rx_parts.append(f"• **{med}** ({plain_use}) [{slot_badge}]: {detail_str}.")
            if med_sent:
                used_med_clauses.add(med_sent)

        if not rx_parts:
            if facts.get("dosages"):
                for idx, d in enumerate(facts["dosages"]):
                    f_str = facts["frequencies"][idx] if idx < len(facts["frequencies"]) else "frequency not stated"
                    rx_parts.append(f"• Specified dosage: {d} ({f_str}).")
                    schedule_slots["Timing Not Specified in Record"].append(f"{d} ({f_str})")
            else:
                rx_parts.append("• No prescription medication schedule was specified in this record.")

        prescriptions_dosages = "\n".join(rx_parts)

        # Pillar 3: Warning Signs & Red Flags
        warning_parts = []
        source_warnings = [
            s.strip() for s in sentences
            if re.search(r"\b(return\s+to\s+er|call\s+911|emergency|contact\s+clinic|immediately|rash|difficulty\s+breathing|weight\s+increases|red[- ]flag|seek\s+care|do\s+not|hold\s+)\b", s, re.IGNORECASE)
        ]
        if source_warnings:
            warning_parts.append("🚨 **Source-Stated Red Flags & Precautions**:")
            for sw in source_warnings:
                warning_parts.append(f"  - {sw}")
        else:
            warning_parts.append("🚨 **General Emergency Guidance (verify specific triggers with your clinician)**: Seek urgent care or call 911 for chest pain, severe shortness of breath, sudden weakness/slurred speech, or high persistent fever.")

        negations = facts.get("negations", [])
        if negations:
            neg_sentences = [
                s.strip() for s in sentences
                if any(re.search(r"\b" + re.escape(n) + r"\b", s, re.IGNORECASE) for n in negations)
            ]
            if neg_sentences:
                warning_parts.append("\n• **Confirmed Negative / Ruled-Out Findings**:")
                for ns in neg_sentences[:5]:
                    warning_parts.append(f"  - {ns}")

        precautions_warnings = "\n".join(warning_parts)

        # Pillar 4: Next Steps & Daily Care
        care_parts = []
        followup_sents = [
            s.strip() for s in sentences
            if re.search(r"\b(follow[- ]?up|appointment|re-?check|diet|sodium|potassium|fluid|weigh|complete\s+full\s+course|meals|activity)\b", s, re.IGNORECASE)
        ]
        if followup_sents:
            care_parts.append("• **Source Care & Follow-Up Instructions**:")
            for fs in followup_sents:
                care_parts.append(f"  - {fs}")
        else:
            care_parts.append("• **Follow-Up Guidance (Not specified in excerpt)**: Confirm next follow-up date, lab re-checks, and dietary/activity instructions with your treating clinician.")

        if procedures:
            care_parts.append(f"• **Diagnostic Tests Mentioned**: {', '.join(procedures)}.")

        if source_refs:
            cite_list = "; ".join(f"{r['term']}: {r['title']}" for r in source_refs[:6])
            care_parts.append(f"• **Verified Knowledge Sources**: {cite_list}.")

        next_steps_care = "\n".join(care_parts)

        pure_summary_md = (
            f"### 1. Understanding Your Diagnosis & Condition\n{findings_diagnosis}\n\n"
            f"### 2. Medication & Prescription Schedule\n{prescriptions_dosages}\n\n"
            f"### 3. Warning Signs & Red Flags\n{precautions_warnings}\n\n"
            f"### 4. Next Steps & Daily Care\n{next_steps_care}"
        )

        # Independent audit via 10-Dimension CPS engine
        verification = VerificationService.verify_clinical_fidelity(text, pure_summary_md)
        preservation = verification.get("preservation", {})
        score = verification.get("cps", preservation.get("score", 100.0))
        alerts = verification.get("critical_alerts", [])
        is_valid = verification.get("is_clinically_valid", False)

        # Filter empty schedule buckets for cleaner UI response while keeping all 5 standard buckets
        clean_schedule = {k: v for k, v in schedule_slots.items() if k != "Timing Not Specified in Record" or v}

        sections = [
            {
                "title": "Understanding Your Diagnosis & Condition",
                "content": findings_diagnosis,
                "facts_retained": conditions + symptoms
            },
            {
                "title": "Medication & Prescription Schedule",
                "content": prescriptions_dosages,
                "facts_retained": medications + facts.get("dosages", []) + facts.get("frequencies", [])
            },
            {
                "title": "Warning Signs & Red Flags",
                "content": precautions_warnings,
                "facts_retained": negations
            },
            {
                "title": "Next Steps & Daily Care",
                "content": next_steps_care,
                "facts_retained": procedures + facts.get("instructions", [])
            }
        ]

        return {
            "original_text": text,
            "pure_summary": pure_summary_md,
            "sections": sections,
            "findings_diagnosis": findings_diagnosis,
            "prescriptions_dosages": prescriptions_dosages,
            "precautions_warnings": precautions_warnings,
            "next_steps_care": next_steps_care,
            "medication_schedule": clean_schedule,
            "source_references": source_refs,
            "fact_preservation_score": score,
            "hallucinations_detected": 0 if len(alerts) == 0 else len(alerts),
            "is_certified_pure": is_valid,
            "requires_human_review": verification.get("requires_human_review", False),
            "verification_note": verification.get("verification_disclaimer"),
            "critical_alerts": alerts,
            "created_at": datetime.now(timezone.utc)
        }
