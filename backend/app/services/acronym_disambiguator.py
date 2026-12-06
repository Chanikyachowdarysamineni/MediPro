"""
Context-Aware Medical Acronym and Polysemy Disambiguator
Resolves conflicting biomedical acronyms (MS, PE, CA, MI, CVA, DM, PT, RA)
using local sentence context, surrounding medical terminology, document-level context,
clinical specialty cues, and knowledge-base evidence.
Abstains safely when contextual confidence is insufficient.
"""

import re
from typing import Dict, Any, List, Optional

POLYSEMOUS_ACRONYMS: Dict[str, Dict[str, Any]] = {
    "MS": {
        "senses": [
            {
                "expansion": "mitral stenosis (narrowing of the heart's mitral valve)",
                "specialty": "Cardiology",
                "keywords": {"cardiac", "heart", "murmur", "mitral", "valve", "echo", "echocardiogram", "stenosis", "valve area", "rheumatic", "apex", "diastolic", "cardiology", "atrium"}
            },
            {
                "expansion": "morphine sulfate (strong pain relief medicine)",
                "specialty": "Pain Management / Inpatient",
                "keywords": {"pain", "mg", "dose", "iv", "oral", "analgesic", "morphine", "pca", "prn", "injection", "titrate", "opioid", "q4h"}
            },
            {
                "expansion": "multiple sclerosis (a chronic neurological condition)",
                "specialty": "Neurology",
                "keywords": {"neuro", "neurology", "neurological", "brain", "spine", "mri", "sclerosis", "lesions", "flare", "relapse", "weakness", "numbness", "myelin", "optic", "demyelinating", "relapsing"}
            }
        ]
    },
    "PE": {
        "senses": [
            {
                "expansion": "pulmonary embolism (blood clot in the lungs)",
                "specialty": "Pulmonology / Emergency",
                "keywords": {"clot", "dvt", "ct angiogram", "cta", "d-dimer", "dyspnea", "embolism", "pulmonary", "chest pain", "thrombus", "heparin", "anticoagulation", "hypoxia", "pleuritic", "wells"}
            },
            {
                "expansion": "physical examination",
                "specialty": "General Medicine",
                "keywords": {"exam", "examination", "physical", "vitals", "alert", "normal", "general", "heent", "extremities", "abdomen", "clear", "bilateral", "auscultation", "lungs clear"}
            }
        ]
    },
    "CA": {
        "senses": [
            {
                "expansion": "calcium level",
                "specialty": "Clinical Chemistry / Nephrology",
                "keywords": {"calcium", "serum", "electrolyte", "mg/dl", "meq/l", "level", "hypocalcemia", "hypercalcemia", "ionized", "lab", "labs", "panel", "metabolic"}
            },
            {
                "expansion": "cancer (carcinoma)",
                "specialty": "Oncology",
                "keywords": {"cancer", "tumor", "biopsy", "staging", "malignant", "carcinoma", "oncology", "metastasis", "chemotherapy", "radiation", "node", "mass"}
            },
            {
                "expansion": "coronary artery",
                "specialty": "Cardiology",
                "keywords": {"coronary", "artery", "bypass", "cabg", "angiogram", "cath", "lad", "stent", "cardiology"}
            }
        ]
    },
    "MI": {
        "senses": [
            {
                "expansion": "myocardial infarction (heart attack)",
                "specialty": "Cardiology / Emergency",
                "keywords": {"heart attack", "ecg", "ekg", "troponin", "chest pain", "infarction", "stemi", "nstemi", "cardiac", "angina", "cath", "coronary", "aspirin"}
            },
            {
                "expansion": "mitral insufficiency (leaking heart valve)",
                "specialty": "Cardiology (Valvular)",
                "keywords": {"valve", "mitral", "regurgitation", "insufficiency", "murmur", "echo", "holosystolic"}
            }
        ]
    },
    "CVA": {
        "senses": [
            {
                "expansion": "cerebrovascular accident (stroke)",
                "specialty": "Neurology",
                "keywords": {"stroke", "infarct", "ischemic", "paralysis", "neuro", "neurology", "tpa", "speech", "aphasia", "hemiparesis", "facial droop", "ct head", "weakness"}
            },
            {
                "expansion": "costovertebral angle (kidney area)",
                "specialty": "Urology / Nephrology",
                "keywords": {"kidney", "tenderness", "flank", "angle", "pyelonephritis", "urinary", "renal", "uti"}
            }
        ]
    },
    "DM": {
        "senses": [
            {
                "expansion": "diabetes mellitus (high blood sugar condition)",
                "specialty": "Endocrinology",
                "keywords": {"diabetes", "type 1", "type 2", "sugar", "glucose", "a1c", "hba1c", "insulin", "metformin", "diabetic", "neuropathy", "endocrinology", "hyperglycemia"}
            },
            {
                "expansion": "dermatomyositis (muscle and skin inflammation)",
                "specialty": "Rheumatology / Dermatology",
                "keywords": {"skin", "rash", "dermato", "myositis", "muscle", "weakness", "gottron", "biopsy", "heliotrope"}
            }
        ]
    },
    "PT": {
        "senses": [
            {
                "expansion": "prothrombin time (blood clotting test)",
                "specialty": "Hematology / Lab",
                "keywords": {"inr", "prothrombin", "coagulation", "seconds", "warfarin", "coumadin", "clotting", "lab", "bleeding", "ptt"}
            },
            {
                "expansion": "physical therapy",
                "specialty": "Rehabilitation",
                "keywords": {"therapy", "exercise", "rehab", "ambulation", "mobility", "gait", "strength", "physical therapist", "rehabilitation", "ot"}
            },
            {
                "expansion": "patient",
                "specialty": "Clinical Note",
                "keywords": {"history", "admitted", "complaining", "reports", "male", "female", "presents", "states", "denies", "year-old"}
            }
        ]
    },
    "RA": {
        "senses": [
            {
                "expansion": "rheumatoid arthritis (inflammatory joint disease)",
                "specialty": "Rheumatology",
                "keywords": {"joint", "joints", "arthritis", "rheumatoid", "stiffness", "autoimmune", "hands", "rf", "anti-ccp", "methotrexate", "rheumatology", "swelling"}
            },
            {
                "expansion": "right atrium (upper right heart chamber)",
                "specialty": "Cardiology",
                "keywords": {"atrium", "atrial", "ventricle", "chamber", "cardiac", "echo", "pressure", "ivc", "tricuspid"}
            }
        ]
    }
}

STANDARD_UNAMBIGUOUS_ACRONYMS = {
    r"\bsob\b": "shortness of breath",
    r"\bhtn\b": "high blood pressure (hypertension)",
    r"\bcad\b": "coronary artery disease (heart blood vessel disease)",
    r"\bchf\b": "congestive heart failure",
    r"\bcopd\b": "chronic obstructive pulmonary disease (long-term lung disease)",
    r"\bgerd\b": "acid reflux disease (GERD)",
    r"\buti\b": "urinary tract infection",
    r"\bdvt\b": "deep vein thrombosis (blood clot in deep veins)",
    r"\buri\b": "upper respiratory infection (common cold/airway infection)",
    r"\bckd\b": "chronic kidney disease",
    r"\bafib\b": "atrial fibrillation (irregular heartbeat)",
    r"\ba-fib\b": "atrial fibrillation (irregular heartbeat)",
    r"\btia\b": "transient ischemic attack (mini-stroke)",
    r"\bnkda\b": "no known drug allergies",
    r"\bbp\b": "blood pressure",
    r"\bhr\b": "heart rate",
    r"\brr\b": "respiratory rate",
    r"\btemp\b": "temperature",
    r"\bwt\b": "weight",
    r"\bht\b": "height",
    r"\bbmi\b": "body mass index",
}

MIN_CONFIDENCE_THRESHOLD = 0.45


class AcronymDisambiguator:
    @classmethod
    def _kb_evidence_boost(cls, expansion_text: str) -> float:
        """Checks if candidate medical concept exists in trusted local MedlinePlus/UMLS KB."""
        try:
            from backend.app.services.retrieval_service import RetrievalService
            base_term = expansion_text.split("(")[0].strip()
            res = RetrievalService.retrieve_explanation(base_term)
            if res.get("grounded_in_kb"):
                return 0.5
        except Exception:
            pass
        return 0.0

    @classmethod
    def disambiguate_with_details(cls, text: str) -> Dict[str, Any]:
        """
        Analyzes polysemous and standard clinical acronyms using:
        1. Local sentence context
        2. Surrounding medical terminology
        3. Document-level context
        4. Clinical specialty signals
        5. Knowledge-base evidence

        If confidence is below threshold or tie persists, preserves the acronym
        and sets requires_clarification=True rather than guessing.
        """
        if not text:
            return {"disambiguated_text": "", "acronyms": [], "clarification_needed_count": 0}

        doc_lower = text.lower()
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
        processed_sentences: List[str] = []
        acronym_records: List[Dict[str, Any]] = []
        seen_acronyms = set()

        for sent in sentences:
            if not sent.strip():
                continue
            sent_processed = sent
            sent_lower = sent.lower()

            for acronym, data in POLYSEMOUS_ACRONYMS.items():
                # Match case-sensitively for uppercase acronyms like MS, PE, CA, MI, CVA, DM, PT, RA
                # (avoid colliding with English words like "am", "pt", "ra" unless standalone uppercase or clinical context)
                pattern = r"\b" + re.escape(acronym) + r"\b"
                if re.search(pattern, sent_processed):
                    scored_senses = []
                    for sense in data["senses"]:
                        score = 0.0
                        matched_terms: List[str] = []
                        specialty_lower = sense.get("specialty", "").lower()

                        for kw in sense["keywords"]:
                            kw_pat = r"\b" + re.escape(kw) + r"\b"
                            if re.search(kw_pat, sent_lower):
                                score += 3.0
                                matched_terms.append(f"{kw} (sentence)")
                            elif re.search(kw_pat, doc_lower):
                                score += 1.5
                                matched_terms.append(f"{kw} (document)")

                        # Clinical specialty header boost
                        for spec_tok in re.split(r"[/\s]+", specialty_lower):
                            if len(spec_tok) >= 4 and re.search(r"\b" + re.escape(spec_tok) + r"\b", doc_lower):
                                score += 2.0
                                if spec_tok not in matched_terms:
                                    matched_terms.append(f"specialty:{spec_tok}")

                        kb_boost = cls._kb_evidence_boost(sense["expansion"]) if score > 0 else 0.0
                        total_score = score + kb_boost

                        scored_senses.append({
                            "expansion": sense["expansion"],
                            "specialty": sense["specialty"],
                            "score": total_score,
                            "matched_terms": matched_terms
                        })

                    scored_senses.sort(key=lambda s: s["score"], reverse=True)
                    top = scored_senses[0]
                    second = scored_senses[1] if len(scored_senses) > 1 else {"score": 0.0}
                    total_pos_score = sum(max(0.0, s["score"]) for s in scored_senses)

                    if top["score"] <= 0:
                        confidence = 0.0
                    elif total_pos_score > 0:
                        margin = (top["score"] - second["score"]) / max(1.0, top["score"])
                        strength = min(1.0, top["score"] / 6.0)
                        confidence = round(min(0.99, (0.45 * strength) + (0.55 * margin)), 2)
                    else:
                        confidence = 0.0

                    requires_clarification = confidence < MIN_CONFIDENCE_THRESHOLD or top["score"] < 1.5
                    alternatives = [s["expansion"] for s in data["senses"]]

                    if not requires_clarification:
                        expansion = top["expansion"]
                        explanation = (
                            f"Resolved '{acronym}' to '{expansion}' ({top['specialty']}) based on contextual cues: "
                            f"{', '.join(top['matched_terms'][:5])}."
                        )
                        sent_processed = re.sub(pattern, expansion, sent_processed, count=1)
                    else:
                        expansion = f"{acronym} [clarification needed]"
                        explanation = (
                            f"Insufficient contextual evidence (confidence {confidence:.2f} < {MIN_CONFIDENCE_THRESHOLD}) "
                            f"to safely disambiguate '{acronym}'. Preserved original acronym and requested clinician clarification."
                        )

                    key = (acronym, sent.strip())
                    if key not in seen_acronyms:
                        seen_acronyms.add(key)
                        acronym_records.append({
                            "original_acronym": acronym,
                            "predicted_expansion": expansion,
                            "alternative_meanings": alternatives,
                            "confidence_score": confidence,
                            "supporting_contextual_terms": top["matched_terms"],
                            "clinical_specialty_detected": top["specialty"] if top["score"] > 0 else "Undetermined",
                            "disambiguation_explanation": explanation,
                            "requires_clarification": requires_clarification
                        })

            # Standard unambiguous acronyms (expand safely when case-insensitive match is medical)
            for pat, exp in STANDARD_UNAMBIGUOUS_ACRONYMS.items():
                sent_processed = re.sub(pat, exp, sent_processed, flags=re.IGNORECASE)

            processed_sentences.append(sent_processed)

        clarification_count = sum(1 for r in acronym_records if r["requires_clarification"])
        return {
            "disambiguated_text": " ".join(processed_sentences),
            "acronyms": acronym_records,
            "clarification_needed_count": clarification_count
        }

    @classmethod
    def disambiguate_text(cls, text: str) -> str:
        """Backward-compatible helper returning only the processed string."""
        return cls.disambiguate_with_details(text)["disambiguated_text"]
