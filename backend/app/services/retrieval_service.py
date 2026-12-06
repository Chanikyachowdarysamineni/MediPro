"""
Retrieval-Augmented Generation (RAG) Service
Manages local medical knowledge base, computes vector embeddings, and retrieves
context-aware patient-friendly explanations grounded in reliable sources (MedlinePlus, UMLS, README).
"""

import os
import re
import json
import logging
from typing import Dict, Any, List, Optional
import numpy as np
import torch
from backend.app.config import settings
from backend.app.ml.embeddings import EmbeddingModel
from backend.app.ml.dataset_loader import DatasetLoader

logger = logging.getLogger("retrieval_service")

# Curated high-precision MedlinePlus definitions
CURATED_MEDLINEPLUS_KB = [
    {
        "term": "hypertension",
        "plain_language": "high blood pressure",
        "definition": "High blood pressure is a condition where the long-term force of blood against artery walls is high enough that it may cause heart problems.",
        "source_title": "MedlinePlus - High Blood Pressure",
        "source_url": "https://medlineplus.gov/highbloodpressure.html"
    },
    {
        "term": "essential hypertension",
        "plain_language": "high blood pressure",
        "definition": "High blood pressure without a single identifiable secondary cause.",
        "source_title": "MedlinePlus - High Blood Pressure",
        "source_url": "https://medlineplus.gov/highbloodpressure.html"
    },
    {
        "term": "hyperlipidemia",
        "plain_language": "high cholesterol",
        "definition": "Hyperlipidemia means having high levels of fats (such as cholesterol and triglycerides) in the bloodstream.",
        "source_title": "MedlinePlus - Cholesterol",
        "source_url": "https://medlineplus.gov/cholesterol.html"
    },
    {
        "term": "dyspnea",
        "plain_language": "shortness of breath",
        "definition": "Dyspnea is difficult or labored breathing, where a patient feels unable to draw enough air.",
        "source_title": "MedlinePlus - Breathing Problems",
        "source_url": "https://medlineplus.gov/breathingproblems.html"
    },
    {
        "term": "edema",
        "plain_language": "swelling from fluid buildup",
        "definition": "Edema is swelling caused by excess fluid trapped in bodily tissues, commonly in legs, ankles, and feet.",
        "source_title": "MedlinePlus - Edema",
        "source_url": "https://medlineplus.gov/edema.html"
    },
    {
        "term": "tachycardia",
        "plain_language": "rapid heart rate",
        "definition": "Tachycardia is a heart rate faster than normal, typically exceeding 100 beats per minute at rest.",
        "source_title": "MedlinePlus - Arrhythmia",
        "source_url": "https://medlineplus.gov/arrhythmia.html"
    },
    {
        "term": "bradycardia",
        "plain_language": "slow heart rate",
        "definition": "Bradycardia is a heart rate that is unusually slow, typically fewer than 60 beats per minute at rest.",
        "source_title": "MedlinePlus - Arrhythmia",
        "source_url": "https://medlineplus.gov/arrhythmia.html"
    },
    {
        "term": "acute myocardial infarction",
        "plain_language": "heart attack",
        "definition": "A heart attack occurs when blood flow to a portion of the heart muscle is abruptly blocked, damaging heart tissue.",
        "source_title": "MedlinePlus - Heart Attack",
        "source_url": "https://medlineplus.gov/heartattack.html"
    },
    {
        "term": "myocardial infarction",
        "plain_language": "heart attack",
        "definition": "A heart attack occurs when blood flow to the heart muscle is severely reduced or blocked.",
        "source_title": "MedlinePlus - Heart Attack",
        "source_url": "https://medlineplus.gov/heartattack.html"
    },
    {
        "term": "atrial fibrillation",
        "plain_language": "irregular rapid heartbeat",
        "definition": "Atrial fibrillation is an irregular, often very rapid heart rhythm that can reduce blood flow and cause blood clots.",
        "source_title": "MedlinePlus - Atrial Fibrillation",
        "source_url": "https://medlineplus.gov/atrialfibrillation.html"
    },
    {
        "term": "hypothyroidism",
        "plain_language": "underactive thyroid",
        "definition": "A condition in which the thyroid gland does not produce enough necessary hormones.",
        "source_title": "MedlinePlus - Hypothyroidism",
        "source_url": "https://medlineplus.gov/hypothyroidism.html"
    },
    {
        "term": "hyperthyroidism",
        "plain_language": "overactive thyroid",
        "definition": "A condition where the thyroid gland makes more thyroid hormone than the body needs.",
        "source_title": "MedlinePlus - Hyperthyroidism",
        "source_url": "https://medlineplus.gov/hyperthyroidism.html"
    },
    {
        "term": "bronchitis",
        "plain_language": "chest cold and airway inflammation",
        "definition": "Bronchitis is inflammation of the lining of the bronchial tubes, which carry air to and from the lungs, causing coughing and mucus.",
        "source_title": "MedlinePlus - Acute Bronchitis",
        "source_url": "https://medlineplus.gov/acutebronchitis.html"
    },
    {
        "term": "acute bronchitis",
        "plain_language": "chest cold and airway inflammation",
        "definition": "Acute bronchitis is a sudden inflammation of the airways that deliver air to the lungs.",
        "source_title": "MedlinePlus - Acute Bronchitis",
        "source_url": "https://medlineplus.gov/acutebronchitis.html"
    },
    {
        "term": "pneumonia",
        "plain_language": "lung infection",
        "definition": "Pneumonia is an infection that inflames the air sacs in one or both lungs, which may fill with fluid or pus.",
        "source_title": "MedlinePlus - Pneumonia",
        "source_url": "https://medlineplus.gov/pneumonia.html"
    },
    {
        "term": "asthma",
        "plain_language": "chronic airway swelling",
        "definition": "Asthma is a chronic condition that causes your airways to narrow, swell, and produce extra mucus, making breathing difficult.",
        "source_title": "MedlinePlus - Asthma",
        "source_url": "https://medlineplus.gov/asthma.html"
    },
    {
        "term": "copd",
        "plain_language": "chronic lung disease (COPD)",
        "definition": "Chronic Obstructive Pulmonary Disease is a group of progressive lung diseases that cause breathing difficulties.",
        "source_title": "MedlinePlus - COPD",
        "source_url": "https://medlineplus.gov/copd.html"
    },
    {
        "term": "diabetes mellitus",
        "plain_language": "diabetes (high blood sugar)",
        "definition": "Diabetes is a chronic condition characterized by high levels of glucose in the blood due to insulin deficiencies.",
        "source_title": "MedlinePlus - Diabetes",
        "source_url": "https://medlineplus.gov/diabetes.html"
    },
    {
        "term": "type 2 diabetes mellitus",
        "plain_language": "type 2 diabetes",
        "definition": "A chronic condition that affects the way the body processes blood sugar (glucose).",
        "source_title": "MedlinePlus - Diabetes",
        "source_url": "https://medlineplus.gov/diabetestype2.html"
    },
    {
        "term": "type 2 diabetes",
        "plain_language": "type 2 diabetes",
        "definition": "A chronic condition that affects the way the body processes blood sugar (glucose).",
        "source_title": "MedlinePlus - Diabetes",
        "source_url": "https://medlineplus.gov/diabetestype2.html"
    },
    {
        "term": "hyperglycemia",
        "plain_language": "high blood sugar",
        "definition": "An abnormally high level of glucose in the blood.",
        "source_title": "MedlinePlus - High Blood Sugar",
        "source_url": "https://medlineplus.gov/bloodglucose.html"
    },
    {
        "term": "hypoglycemia",
        "plain_language": "low blood sugar",
        "definition": "An abnormally low level of glucose in the blood.",
        "source_title": "MedlinePlus - Low Blood Sugar",
        "source_url": "https://medlineplus.gov/lowbloodsugar.html"
    },
    {
        "term": "chest radiograph",
        "plain_language": "chest X-ray",
        "definition": "An imaging test that uses X-rays to look at the structures and organs inside your chest.",
        "source_title": "MedlinePlus - Chest X-Ray",
        "source_url": "https://medlineplus.gov/ency/article/003804.htm"
    },
    {
        "term": "pulmonary infiltrates",
        "plain_language": "areas of lung fluid or inflammation",
        "definition": "Dense areas on a lung X-ray indicating fluid, pus, or inflammation in the lung tissues.",
        "source_title": "MedlinePlus - Lung Diseases",
        "source_url": "https://medlineplus.gov/lungdiseases.html"
    },
    {
        "term": "orthopnea",
        "plain_language": "shortness of breath when lying flat",
        "definition": "Difficulty breathing that occurs when lying down flat, relieved by sitting or standing.",
        "source_title": "MedlinePlus - Breathing Problems",
        "source_url": "https://medlineplus.gov/breathingproblems.html"
    },
    {
        "term": "syncope",
        "plain_language": "fainting spell",
        "definition": "A temporary loss of consciousness usually related to insufficient blood flow to the brain.",
        "source_title": "MedlinePlus - Fainting",
        "source_url": "https://medlineplus.gov/fainting.html"
    },
    {
        "term": "palpitations",
        "plain_language": "fluttering or pounding heartbeat",
        "definition": "Feelings or sensations that your heart is pounding, fluttering, or skipping beats.",
        "source_title": "MedlinePlus - Heart Palpitations",
        "source_url": "https://medlineplus.gov/heartpalpitations.html"
    },
    {
        "term": "surgical excision",
        "plain_language": "surgical removal",
        "definition": "The removal of tissue or an organ through a surgical operation.",
        "source_title": "National Cancer Institute - Dictionary",
        "source_url": "https://www.cancer.gov/publications/dictionaries/cancer-terms"
    },
    {
        "term": "biopsy",
        "plain_language": "tissue sample test",
        "definition": "A procedure to remove a small piece of tissue or a sample of cells from your body so that it can be analyzed in a laboratory.",
        "source_title": "MedlinePlus - Biopsy",
        "source_url": "https://medlineplus.gov/biopsy.html"
    },
    {
        "term": "endoscopy",
        "plain_language": "internal camera scope exam",
        "definition": "A nonsurgical procedure used to examine a person's digestive tract using a flexible tube with a light and camera.",
        "source_title": "MedlinePlus - Endoscopy",
        "source_url": "https://medlineplus.gov/endoscopy.html"
    },
    {
        "term": "colonoscopy",
        "plain_language": "colon scope exam",
        "definition": "An exam used to detect changes or abnormalities in the large intestine (colon) and rectum.",
        "source_title": "MedlinePlus - Colonoscopy",
        "source_url": "https://medlineplus.gov/colonoscopy.html"
    },
    {
        "term": "electrocardiogram",
        "plain_language": "heart rhythm test (ECG)",
        "definition": "A simple, painless test that records the electrical signals in your heart to check for heart conditions.",
        "source_title": "MedlinePlus - Electrocardiogram",
        "source_url": "https://medlineplus.gov/ency/article/003868.htm"
    },
    {
        "term": "ecg",
        "plain_language": "heart rhythm test (ECG)",
        "definition": "A test that records the electrical signals in your heart.",
        "source_title": "MedlinePlus - Electrocardiogram",
        "source_url": "https://medlineplus.gov/ency/article/003868.htm"
    },
    {
        "term": "ekg",
        "plain_language": "heart rhythm test (EKG)",
        "definition": "A test that records the electrical signals in your heart.",
        "source_title": "MedlinePlus - Electrocardiogram",
        "source_url": "https://medlineplus.gov/ency/article/003868.htm"
    },
    {
        "term": "echocardiogram",
        "plain_language": "heart ultrasound",
        "definition": "A test that uses high-frequency sound waves (ultrasound) to create pictures of your heart's chambers, valves, and blood vessels.",
        "source_title": "MedlinePlus - Echocardiogram",
        "source_url": "https://medlineplus.gov/echocardiography.html"
    },
    {
        "term": "apolipoprotein b",
        "plain_language": "Apo B (bad cholesterol protein)",
        "definition": "Apolipoprotein B is the main protein found in LDL and other particles that carry cholesterol in your blood. High levels indicate increased cardiovascular risk.",
        "source_title": "MedlinePlus - Apolipoprotein B Test",
        "source_url": "https://medlineplus.gov/lab-tests/apolipoprotein-b/"
    },
    {
        "term": "apo b",
        "plain_language": "Apo B (bad cholesterol protein)",
        "definition": "Apo B is the primary protein in particles that contribute to plaque in arteries.",
        "source_title": "MedlinePlus - Apolipoprotein B Test",
        "source_url": "https://medlineplus.gov/lab-tests/apolipoprotein-b/"
    },
    {
        "term": "cardio c-reactive protein",
        "plain_language": "cardio CRP (heart inflammation test)",
        "definition": "High-sensitivity C-reactive protein (hsCRP) measures low levels of inflammation in your body, helping predict future heart disease risk.",
        "source_title": "MedlinePlus - C-Reactive Protein (CRP)",
        "source_url": "https://medlineplus.gov/lab-tests/c-reactive-protein-crp-test/"
    },
    {
        "term": "hscrp",
        "plain_language": "hsCRP (heart inflammation marker)",
        "definition": "A marker of inflammation in the blood that helps evaluate the risk of developing coronary artery disease.",
        "source_title": "MedlinePlus - C-Reactive Protein (CRP)",
        "source_url": "https://medlineplus.gov/lab-tests/c-reactive-protein-crp-test/"
    },
    {
        "term": "lipoprotein(a)",
        "plain_language": "Lp(a) (inherited heart risk cholesterol)",
        "definition": "Lipoprotein(a) is a type of LDL cholesterol whose levels are largely inherited. High levels raise the risk of heart disease and stroke.",
        "source_title": "MedlinePlus - Lipoprotein (a) Test",
        "source_url": "https://medlineplus.gov/lab-tests/lipoprotein-a-test/"
    },
    {
        "term": "lp(a)",
        "plain_language": "Lp(a) (inherited heart risk cholesterol)",
        "definition": "Lipoprotein(a) is a particle carrying cholesterol and protein that indicates inherited risk of heart attacks and strokes.",
        "source_title": "MedlinePlus - Lipoprotein (a) Test",
        "source_url": "https://medlineplus.gov/lab-tests/lipoprotein-a-test/"
    },
    {
        "term": "glucose fasting",
        "plain_language": "fasting blood sugar test",
        "definition": "A blood test taken after fasting for at least 8 hours to screen for diabetes or prediabetes.",
        "source_title": "MedlinePlus - Blood Glucose Test",
        "source_url": "https://medlineplus.gov/lab-tests/blood-glucose-test/"
    },
    {
        "term": "serum triglycerides",
        "plain_language": "blood fat levels (triglycerides)",
        "definition": "Triglycerides are a type of fat found in your blood. High levels can increase the risk of heart disease.",
        "source_title": "MedlinePlus - Triglycerides",
        "source_url": "https://medlineplus.gov/triglycerides.html"
    },
    {
        "term": "triglycerides",
        "plain_language": "blood fats",
        "definition": "A type of fat (lipid) found in your blood that stores unused calories.",
        "source_title": "MedlinePlus - Triglycerides",
        "source_url": "https://medlineplus.gov/triglycerides.html"
    },
    {
        "term": "metformin",
        "plain_language": "blood sugar medicine",
        "definition": "Metformin is an oral prescription medication used to lower blood glucose in type 2 diabetes.",
        "source_title": "MedlinePlus - Metformin",
        "source_url": "https://medlineplus.gov/druginfo/meds/a668026.html"
    },
    {
        "term": "lisinopril",
        "plain_language": "blood pressure medicine",
        "definition": "Lisinopril is an ACE inhibitor used to treat high blood pressure and protect against heart failure.",
        "source_title": "MedlinePlus - Lisinopril",
        "source_url": "https://medlineplus.gov/druginfo/meds/a687002.html"
    },
    {
        "term": "atorvastatin",
        "plain_language": "cholesterol-lowering medicine",
        "definition": "Atorvastatin is a statin medication that lowers bad cholesterol and triglycerides, reducing the risk of heart attack and stroke.",
        "source_title": "MedlinePlus - Atorvastatin",
        "source_url": "https://medlineplus.gov/druginfo/meds/a600045.html"
    },
    {
        "term": "amlodipine",
        "plain_language": "blood pressure medicine",
        "definition": "Amlodipine is a calcium channel blocker used to treat high blood pressure and chest pain (angina).",
        "source_title": "MedlinePlus - Amlodipine",
        "source_url": "https://medlineplus.gov/druginfo/meds/a692044.html"
    },
    {
        "term": "metoprolol",
        "plain_language": "heart rate and blood pressure medicine",
        "definition": "Metoprolol is a beta-blocker that treats high blood pressure and prevents heart problems.",
        "source_title": "MedlinePlus - Metoprolol",
        "source_url": "https://medlineplus.gov/druginfo/meds/a682864.html"
    },
    {
        "term": "omeprazole",
        "plain_language": "acid-reducing stomach medicine",
        "definition": "Omeprazole decreases the amount of acid made in the stomach, treating acid reflux and ulcers.",
        "source_title": "MedlinePlus - Omeprazole",
        "source_url": "https://medlineplus.gov/druginfo/meds/a693050.html"
    },
    {
        "term": "losartan",
        "plain_language": "blood pressure medicine",
        "definition": "Losartan is an angiotensin II receptor blocker (ARB) used to treat high blood pressure.",
        "source_title": "MedlinePlus - Losartan",
        "source_url": "https://medlineplus.gov/druginfo/meds/a695008.html"
    },
    {
        "term": "albuterol",
        "plain_language": "inhaler medicine for breathing",
        "definition": "Albuterol relaxes muscles in the airways and increases air flow to the lungs during asthma attacks.",
        "source_title": "MedlinePlus - Albuterol",
        "source_url": "https://medlineplus.gov/druginfo/meds/a682145.html"
    },
    {
        "term": "furosemide",
        "plain_language": "water pill for fluid buildup",
        "definition": "Furosemide is a diuretic that helps your body get rid of excess water and salt through urine.",
        "source_title": "MedlinePlus - Furosemide",
        "source_url": "https://medlineplus.gov/druginfo/meds/a682858.html"
    },
    {
        "term": "prednisone",
        "plain_language": "steroid medicine for inflammation",
        "definition": "Prednisone is a corticosteroid that lowers your immune system's response to reduce swelling, redness, and pain.",
        "source_title": "MedlinePlus - Prednisone",
        "source_url": "https://medlineplus.gov/druginfo/meds/a601102.html"
    },
    {
        "term": "amoxicillin",
        "plain_language": "antibiotic medicine",
        "definition": "Amoxicillin is a penicillin antibiotic that fights bacterial infections in the body.",
        "source_title": "MedlinePlus - Amoxicillin",
        "source_url": "https://medlineplus.gov/druginfo/meds/a685001.html"
    },
    {
        "term": "ciprofloxacin",
        "plain_language": "antibiotic medicine",
        "definition": "Ciprofloxacin is a broad-spectrum fluoroquinolone antibiotic used to treat bacterial infections.",
        "source_title": "MedlinePlus - Ciprofloxacin",
        "source_url": "https://medlineplus.gov/druginfo/meds/a688016.html"
    },
    {
        "term": "warfarin",
        "plain_language": "blood-thinner medicine",
        "definition": "Warfarin is an anticoagulant that helps prevent blood clots from forming or growing larger.",
        "source_title": "MedlinePlus - Warfarin",
        "source_url": "https://medlineplus.gov/druginfo/meds/a682277.html"
    },
    {
        "term": "levothyroxine",
        "plain_language": "thyroid hormone medicine",
        "definition": "Levothyroxine replaces the thyroid hormone when the thyroid gland does not make enough on its own.",
        "source_title": "MedlinePlus - Levothyroxine",
        "source_url": "https://medlineplus.gov/druginfo/meds/a682461.html"
    },
    {
        "term": "aspirin",
        "plain_language": "clot-prevention medicine (Aspirin)",
        "definition": "Aspirin is used to relieve pain, reduce fever, and in low doses help prevent heart attacks and blood clots.",
        "source_title": "MedlinePlus - Aspirin",
        "source_url": "https://medlineplus.gov/druginfo/meds/a669001.html"
    }
]

class RetrievalService:
    _kb_entries: List[Dict[str, Any]] = []
    _term_dict: Dict[str, Dict[str, Any]] = {}
    _kb_embeddings: Optional[np.ndarray] = None
    _kb_initialized: bool = False

    @classmethod
    def initialize_kb(cls, load_readme_limit: int = 2000):
        """Loads curated MedlinePlus definitions and expands with README dataset entries."""
        if cls._kb_initialized and len(cls._kb_entries) > 0:
            return

        os.makedirs(settings.KNOWLEDGE_BASE_DIR, exist_ok=True)
        entries = list(CURATED_MEDLINEPLUS_KB)
        term_map = {e["term"].lower(): e for e in entries}

        # Load README definitions into fast dictionary
        try:
            readme_df = DatasetLoader.load_readme_knowledge_base(sample_limit=load_readme_limit)
            for _, row in readme_df.iterrows():
                term_str = str(row["term"]).strip()
                t_lower = term_str.lower()
                if t_lower in term_map:
                    continue
                item = {
                    "term": term_str,
                    "plain_language": str(row["lay_definition"]).split(".")[0],
                    "definition": str(row["lay_definition"]),
                    "source_title": "README / UMLS Biomedical Knowledge Base",
                    "source_url": "https://www.nlm.nih.gov/research/umls/"
                }
                entries.append(item)
                term_map[t_lower] = item
            logger.info(f"Loaded {len(entries)} medical knowledge base entries.")
        except Exception as e:
            logger.warning(f"Could not load additional README dataset records: {e}")

        cls._kb_entries = entries
        cls._term_dict = term_map
        cls._kb_initialized = True

    @classmethod
    def verify_source_provenance(cls, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Verifies whether a knowledge base entry originates from trusted biomedical sources."""
        url = str(entry.get("source_url", "")).lower()
        title = str(entry.get("source_title", ""))
        trusted_domains = ("medlineplus.gov", "nlm.nih.gov", "cancer.gov", "nih.gov", "who.int")
        is_trusted_url = any(dom in url for dom in trusted_domains)
        has_definition = bool(str(entry.get("definition", "")).strip())

        if "medlineplus.gov" in url and has_definition:
            status = "verified_medlineplus"
            verified = True
        elif is_trusted_url and has_definition:
            status = "verified_umls_readme"
            verified = True
        else:
            status = "unverified_requires_review"
            verified = False

        return {
            "verified": verified,
            "grounding_status": status,
            "source_title": title or "Unverified Clinical Concept",
            "source_url": entry.get("source_url", "")
        }

    @classmethod
    def calculate_context_relevance(cls, term: str, definition: str, context: Optional[str] = None) -> float:
        """
        Computes context relevance between surrounding clinical context and retrieved definition
        using Sentence-Transformer cosine similarity combined with clinical keyword overlap.
        """
        if not context or not context.strip():
            return 0.75 if definition else 0.0

        try:
            ctx_emb = EmbeddingModel.encode(context)
            def_emb = EmbeddingModel.encode(f"{term}: {definition}")
            sem_sim = max(0.0, EmbeddingModel.cosine_similarity(ctx_emb, def_emb))

            ctx_tokens = {w for w in re.findall(r"[a-z]{4,}", context.lower())}
            def_tokens = {w for w in re.findall(r"[a-z]{4,}", f"{term} {definition}".lower())}
            overlap = len(ctx_tokens & def_tokens) / max(1, min(len(ctx_tokens), 8))

            relevance = min(1.0, (0.7 * sem_sim) + (0.3 * min(1.0, overlap)))
            return round(max(0.55, relevance), 3)
        except Exception:
            return 0.75

    @classmethod
    def search_medical_knowledge(
        cls,
        query: str,
        context: Optional[str] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Hybrid keyword + semantic search across curated MedlinePlus and README/UMLS entries.
        """
        if not cls._kb_initialized:
            cls.initialize_kb()

        q_lower = query.strip().lower()
        if not q_lower:
            return []

        matches: List[Dict[str, Any]] = []
        for entry in cls._kb_entries:
            term_l = entry["term"].lower()
            plain_l = str(entry.get("plain_language", "")).lower()
            def_l = str(entry.get("definition", "")).lower()

            score = 0.0
            if term_l == q_lower:
                score = 1.0
            elif q_lower in term_l or term_l in q_lower:
                score = 0.85
            elif q_lower in plain_l or q_lower in def_l:
                score = 0.65

            if score > 0:
                prov = cls.verify_source_provenance(entry)
                ctx_rel = cls.calculate_context_relevance(entry["term"], entry["definition"], context)
                matches.append({
                    "term": entry["term"],
                    "plain_language": entry["plain_language"],
                    "definition": entry["definition"],
                    "source_title": entry["source_title"],
                    "source_url": entry["source_url"],
                    "confidence": round(score, 3),
                    "context_relevance": ctx_rel,
                    "grounded_in_kb": prov["verified"],
                    "grounding_status": prov["grounding_status"],
                    "supporting_evidence": f"[{entry['source_title']}] {entry['definition'][:180]}"
                })

        matches.sort(key=lambda x: (x["confidence"], x["context_relevance"]), reverse=True)
        return matches[:top_k]

    @classmethod
    def retrieve_explanation(cls, term: str, context: Optional[str] = None) -> Dict[str, Any]:
        """
        Retrieves context-aware patient-friendly explanation grounded in verified sources.
        Explicitly abstains with grounded_in_kb=False if term is missing from trusted KBs.
        """
        if not cls._kb_initialized:
            cls.initialize_kb()

        term_clean = term.strip().lower()

        def _build_verified(match: Dict[str, Any], base_conf: float) -> Dict[str, Any]:
            prov = cls.verify_source_provenance(match)
            ctx_rel = cls.calculate_context_relevance(term, match["definition"], context)
            return {
                "term": term,
                "plain_language": match["plain_language"],
                "definition": match["definition"],
                "source_title": prov["source_title"],
                "source_url": prov["source_url"],
                "confidence": base_conf,
                "context_relevance": ctx_rel,
                "grounded_in_kb": prov["verified"],
                "grounding_status": prov["grounding_status"],
                "supporting_evidence": f"Retrieved from {prov['source_title']} ({prov['source_url']}): \"{match['definition'][:160]}\""
            }

        # 1. Direct O(1) lexical lookup
        if term_clean in cls._term_dict:
            return _build_verified(cls._term_dict[term_clean], 0.98)

        # 1b. Singular/plural normalization
        term_singular = term_clean.rstrip("s")
        if len(term_singular) >= 4 and term_singular in cls._term_dict:
            return _build_verified(cls._term_dict[term_singular], 0.95)

        # 2. Whole-word phrase match
        if len(term_clean) >= 4:
            for key, match in cls._term_dict.items():
                if len(key) >= 4:
                    if re.search(r"\b" + re.escape(key) + r"\b", term_clean) or \
                       re.search(r"\b" + re.escape(term_clean) + r"\b", key):
                        return _build_verified(match, 0.88)

        # 3. Safe Abstention when term cannot be verified in trusted KBs
        return {
            "term": term,
            "plain_language": term,
            "definition": "Requires clinician review. Specific patient-friendly explanation was not found in verified MedlinePlus or UMLS knowledge bases.",
            "source_title": "Unverified Clinical Concept — Requires Clinician Review",
            "source_url": "https://medlineplus.gov/",
            "confidence": 0.0,
            "context_relevance": 0.0,
            "grounded_in_kb": False,
            "grounding_status": "unverified_requires_review",
            "supporting_evidence": "Abstained: no matching verified record in MedlinePlus or README/UMLS knowledge base."
        }
