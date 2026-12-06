"""
Clinical Fact Extractor & Negation Scope Engine
Extracts clinical facts: medications, dosages, numbers, units, frequencies,
durations, diagnoses, negations, clinical uncertainty, and key administration instructions.
Implements ConText/NegEx-inspired syntactic negation scope extraction with adversative termination.
"""

import re
from typing import Dict, Any, Set, List

# Clinical quantity and attribute regex patterns
NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\b")
DOSAGE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\s*(?:mg|mcg|ug|g|ml|l|units?|iu|meq|tablets?|tabs?|caps?|capsules?|puffs?|drops?)(?:/\d+(?:\.\d+)?\s*(?:ml|mg|kg))?\b",
    re.IGNORECASE
)
UNIT_PATTERN = re.compile(
    r"\b(?:mg|mcg|ug|g|ml|miu/l|mmhg|mg/dl|mmol/l|g/dl|u/l|iu/l|bpm|%|cells/mcl|10\*3/ul|k/ul|pg/ml|meq/l|ml/min(?:/1\.73m2)?|°f|°c)\b",
    re.IGNORECASE
)
FREQUENCY_PATTERN = re.compile(
    r"\b(?:once\s+daily|twice\s+daily|three\s+times\s+daily|four\s+times\s+daily|once\s+a\s+day|twice\s+a\s+day|once|twice|thrice|daily|every\s+\d+(?:\s*(?:to|-)\s*\d+)?\s*(?:hours?|hrs?|days?|weeks?)|qd|bid|tid|qid|prn|hs|q4h|q6h|q8h|q12h|q\.?\s*d\.?|b\.?\s*i\.?\s*d\.?|t\.?\s*i\.?\s*d\.?|as\s+needed|at\s+bedtime)\b",
    re.IGNORECASE
)
ROUTE_PATTERN = re.compile(
    r"\b(?:po|by\s+mouth|orally|oral|iv|intravenously|intravenous|im|intramuscularly|subcutaneous|sc|subq|topical|inhaled|inhalation|sublingual)\b",
    re.IGNORECASE
)
DURATION_PATTERN = re.compile(
    r"\b(?:for\s+\d+(?:\s*(?:to|-)\s*\d+)?\s+(?:days?|weeks?|wks?|months?|mos?|years?|yrs?)|x\s*\d+\s*(?:days?|weeks?|d|w)|until\s+(?:completed|finished|resolved))\b",
    re.IGNORECASE
)
NEGATION_PATTERN = re.compile(
    r"\b(?:no\s+evidence\s+of|absence\s+of|negative\s+for|free\s+of|ruled\s+out|rule\s+out|denies|denied|without|never|no|not|absent|unremarkable\s+for)\b",
    re.IGNORECASE
)
UNCERTAINTY_PATTERN = re.compile(
    r"\b(?:cannot\s+(?:exclude|rule\s+out)|suspected|possible|possibly|potential|potentially|probable|probably|likely|unlikely|equivocal|presumed|questionable|suggestive\s+of|appears\s+to\s+be|differential\s+includes|may\s+be|might\s+be)\b",
    re.IGNORECASE
)
INSTRUCTION_PATTERN = re.compile(
    r"\b(?:with\s+(?:food|meals|water|milk)|after\s+meals|before\s+(?:meals|breakfast)|on\s+an\s+empty\s+stomach|without\s+food|fasting|do\s+not\s+(?:fast|crush|chew|skip)|complete\s+full\s+course|weigh\s+daily|limit\s+fluid|low[- ]sodium|avoid\s+[a-z\s]{3,25}|call\s+911|return\s+to\s+(?:er|emergency)|seek\s+immediate)\b",
    re.IGNORECASE
)

# Adversative conjunctions that terminate negation scope
SCOPE_TERMINATORS = re.compile(
    r"\b(?:but|however|although|though|yet|except|aside\s+from|other\s+than|apart\s+from|whereas|while)\b",
    re.IGNORECASE
)


class ClinicalFactExtractor:
    @classmethod
    def extract_negation_scope(cls, text: str) -> Dict[str, Any]:
        """
        ConText / NegEx-inspired syntactic negation scope extractor.
        Delineates negated clinical concepts from affirmed clinical concepts,
        halting negation scope at adversative clauses (e.g., 'but', 'however', 'although').
        """
        if not text:
            return {"negated_concepts": [], "affirmed_concepts": [], "clause_breakdown": []}

        negated_concepts: List[str] = []
        affirmed_concepts: List[str] = []
        clause_breakdown: List[Dict[str, Any]] = []

        # Split sentences and semicolons/newlines
        clauses = re.split(r"[.;\n]+", text)
        for raw_clause in clauses:
            clause = raw_clause.strip()
            if not clause:
                continue

            # Recursively split on adversative terminators
            segments = SCOPE_TERMINATORS.split(clause)
            for seg_idx, segment in enumerate(segments):
                seg = segment.strip()
                if not seg:
                    continue

                neg_match = NEGATION_PATTERN.search(seg)
                if neg_match:
                    # Handle pre-negated part if meaningful (rare, e.g. "headache present, no fever")
                    prefix = seg[:neg_match.start()].strip().rstrip(",")
                    if len(prefix) >= 4 and not re.match(r"^(?:the|patient|pt|he|she|they)$", prefix, re.IGNORECASE):
                        affirmed_concepts.append(prefix)
                        clause_breakdown.append({
                            "clause": prefix,
                            "polarity": "affirmed",
                            "trigger": None,
                            "concepts": [prefix]
                        })

                    trigger = neg_match.group(0).strip()
                    scope_text = seg[neg_match.end():].strip()
                    sub_items = re.split(r",|\band\b|\bor\b|\bnor\b", scope_text)
                    seg_negated = []
                    for item in sub_items:
                        cleaned = re.sub(r"^[^\w]+|[^\w]+$", "", item).strip()
                        cleaned = re.sub(r"^(?:any|a|an|the|of|for)\s+", "", cleaned, flags=re.IGNORECASE).strip()
                        if len(cleaned) >= 3 and cleaned.lower() not in {"any", "a", "an", "the", "evidence", "of", "for"}:
                            negated_concepts.append(cleaned)
                            seg_negated.append(cleaned)
                    if seg_negated:
                        clause_breakdown.append({
                            "clause": seg,
                            "polarity": "negated",
                            "trigger": trigger,
                            "concepts": seg_negated
                        })
                else:
                    # Affirmed statement (e.g., after "but reports headache")
                    cleaned = re.sub(
                        r"^(?:patient\s+)?(?:reports|complains\s+of|has|notes|exhibits|presents\s+with|positive\s+for|confirmed)\s+",
                        "",
                        seg,
                        flags=re.IGNORECASE
                    ).strip()
                    cleaned = re.sub(r"^[^\w]+|[^\w]+$", "", cleaned).strip()
                    if len(cleaned) >= 3:
                        sub_aff = [
                            re.sub(r"^[^\w]+|[^\w]+$", "", x).strip()
                            for x in re.split(r",|\band\b", cleaned)
                        ]
                        valid_aff = [x for x in sub_aff if len(x) >= 3]
                        affirmed_concepts.extend(valid_aff if valid_aff else [cleaned])
                        clause_breakdown.append({
                            "clause": seg,
                            "polarity": "affirmed",
                            "trigger": None,
                            "concepts": valid_aff if valid_aff else [cleaned]
                        })

        return {
            "negated_concepts": list(dict.fromkeys(negated_concepts)),
            "affirmed_concepts": list(dict.fromkeys(affirmed_concepts)),
            "clause_breakdown": clause_breakdown
        }

    @classmethod
    def extract_clinical_facts(cls, text: str) -> Dict[str, Any]:
        """
        Comprehensive clinical fact extractor returning medications, dosages, numbers,
        units, frequencies, routes, durations, diagnoses/conditions, negations,
        uncertainty markers, and clinical instructions.
        """
        if not text:
            return {
                "medications": [],
                "diagnoses": [],
                "dosages": [],
                "units": [],
                "numbers": [],
                "frequencies": [],
                "routes": [],
                "durations": [],
                "negations": [],
                "negated_concepts": [],
                "affirmed_concepts": [],
                "uncertainties": [],
                "instructions": [],
                "total_facts_count": 0
            }

        text_lower = text.lower()
        dosages = list(dict.fromkeys(d.strip() for d in DOSAGE_PATTERN.findall(text_lower)))
        units = list(dict.fromkeys(u.strip() for u in UNIT_PATTERN.findall(text_lower)))
        numbers = list(dict.fromkeys(n.strip() for n in NUMBER_PATTERN.findall(text_lower)))
        frequencies = list(dict.fromkeys(f.strip() for f in FREQUENCY_PATTERN.findall(text_lower)))
        routes = list(dict.fromkeys(r.strip() for r in ROUTE_PATTERN.findall(text_lower)))
        durations = list(dict.fromkeys(dur.strip() for dur in DURATION_PATTERN.findall(text_lower)))
        negations = list(dict.fromkeys(neg.strip() for neg in NEGATION_PATTERN.findall(text_lower)))
        uncertainties = list(dict.fromkeys(u.strip() for u in UNCERTAINTY_PATTERN.findall(text_lower)))
        instructions = list(dict.fromkeys(inst.strip() for inst in INSTRUCTION_PATTERN.findall(text_lower)))

        # Medication and diagnosis extraction via TerminologyService patterns
        medications: List[str] = []
        diagnoses: List[str] = []
        try:
            from backend.app.services.terminology_service import COMMON_MEDICATIONS, COMMON_DISEASES
            for med in COMMON_MEDICATIONS:
                if re.search(r"\b" + re.escape(med) + r"\b", text_lower):
                    medications.append(med)
            for dis in COMMON_DISEASES:
                if re.search(r"\b" + re.escape(dis) + r"\b", text_lower):
                    diagnoses.append(dis)
        except Exception:
            pass

        scope_info = cls.extract_negation_scope(text)

        return {
            "medications": list(dict.fromkeys(medications)),
            "diagnoses": list(dict.fromkeys(diagnoses)),
            "dosages": dosages,
            "units": units,
            "numbers": numbers,
            "frequencies": frequencies,
            "routes": routes,
            "durations": durations,
            "negations": negations,
            "negated_concepts": scope_info["negated_concepts"],
            "affirmed_concepts": scope_info["affirmed_concepts"],
            "uncertainties": uncertainties,
            "instructions": instructions,
            "total_facts_count": (
                len(medications) + len(dosages) + len(numbers) +
                len(negations) + len(frequencies) + len(uncertainties)
            )
        }

    @staticmethod
    def extract_facts(text: str) -> Dict[str, Any]:
        """Backward-compatible wrapper returning structured clinical facts."""
        return ClinicalFactExtractor.extract_clinical_facts(text)
