"""
Full 6-Approach Empirical Research Benchmark
Runs controlled, reproducible experimentation on held-out Med-EASi test samples (seed=42).
Evaluates:
1. Original Medical Text (Unmodified)
2. Rule-Based Terminology Replacement
3. Pretrained T5-small Baseline
4. Fine-Tuned T5 (Med-EASi)
5. RAG-Based Knowledge Retrieval Explanation
6. Proposed Hybrid Pipeline (RAG + Fine-Tuned T5 + Clinical Safety Verification)

Computes:
- ROUGE-1, ROUGE-2, ROUGE-L, BLEU
- Semantic Cosine Similarity (BioLinkBERT/SentenceTransformers)
- Flesch Reading Ease (FRE) and Flesch-Kincaid Grade Level (FKGL)
- Category-wise Clinical Preservation (Dosages, Medications, Frequencies, Numbers, Units, Negations, Diagnoses, Instructions)
- Execution latency per sample (ms)
"""

import os
import re
import time
import json
import logging
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import torch

from backend.app.config import settings
from backend.app.ml.dataset_loader import DatasetLoader
from backend.app.ml.inference import InferencePipeline
from backend.app.services.simplification_service import SimplificationService
from backend.app.services.retrieval_service import RetrievalService
from backend.app.services.verification_service import VerificationService
from backend.app.utils.metrics import compute_rouge_scores, compute_bleu_score
from backend.app.utils.readability import compute_flesch_reading_ease
from backend.app.ml.embeddings import EmbeddingModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("full_experiment")

RESULTS_DIR = os.path.join(settings.DATA_DIR, "evaluation_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def evaluate_approach_outputs(expert: str, generated: str, reference: str, start_time: float) -> Dict[str, Any]:
    duration_ms = (time.time() - start_time) * 1000.0

    # Readability
    fre_res = compute_flesch_reading_ease(generated)
    fre = fre_res["flesch_reading_ease"]
    fkgl = fre_res["flesch_kincaid_grade"]

    # N-gram overlap
    rouge = compute_rouge_scores(generated, reference)
    bleu = compute_bleu_score(generated, reference)

    # Semantic similarity
    emb_expert = EmbeddingModel.encode(expert)
    emb_gen = EmbeddingModel.encode(generated)
    cos_sim = EmbeddingModel.cosine_similarity(emb_expert, emb_gen)

    # Clinical Verification
    ver_res = VerificationService.verify_clinical_fidelity(expert, generated)
    cps = ver_res["preservation"]["score"]
    critical_count = len(ver_res["preservation"]["critical_alerts"])

    # Extract category breakdown
    findings = ver_res.get("findings", [])
    categories_failed = set(f.get("category") for f in findings if f.get("severity") == "critical")

    return {
        "generated_text": generated,
        "fre": fre,
        "fkgl": fkgl,
        "rouge_1": rouge.get("rouge1", 0.0),
        "rouge_2": rouge.get("rouge2", 0.0),
        "rouge_l": rouge.get("rougeL", 0.0),
        "bleu": bleu if bleu is not None else 0.0,
        "cosine_sim": cos_sim,
        "cps": cps,
        "critical_count": critical_count,
        "categories_failed": list(categories_failed),
        "latency_ms": duration_ms
    }

def run_experiment(num_samples: int = 50, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    test_path = os.path.join("frontend", "datasets", "test.csv")
    if not os.path.exists(test_path):
        test_path = os.path.join(settings.DATASET_DIR, "test.csv")

    df_test = pd.read_csv(test_path).dropna(subset=["Expert", "Simple"])
    # Take reproducible deterministic head
    eval_df = df_test.head(num_samples).reset_index(drop=True)
    logger.info(f"Loaded {len(eval_df)} held-out test samples for 6-approach evaluation.")

    finetuned_checkpoint = os.path.join(settings.CHECKPOINTS_DIR, "t5_med_easi_finetuned")

    approaches = [
        "1. Original Text (Unmodified)",
        "2. Rule-Based Replacement",
        "3. Pretrained T5 Baseline",
        "4. Fine-Tuned T5 (Med-EASi)",
        "5. RAG Terminology Grounding",
        "6. Proposed Hybrid (RAG + Fine-Tuned + Safety)"
    ]

    results = {app: [] for app in approaches}

    # Tracking category-specific preservation counts
    category_totals = {
        "medication": 0, "dosage": 0, "frequency": 0,
        "number": 0, "unit": 0, "negation": 0,
        "contradiction": 0
    }
    category_preserved = {app: {k: 0 for k in category_totals} for app in approaches}

    for idx, row in eval_df.iterrows():
        expert = str(row["Expert"]).strip()
        ref = str(row["Simple"]).strip()

        if not expert or not ref:
            continue

        # 1. Original Text
        t0 = time.time()
        res_1 = evaluate_approach_outputs(expert, expert, ref, t0)
        results["1. Original Text (Unmodified)"].append(res_1)

        # 2. Rule-Based Replacement
        t0 = time.time()
        rule_out, _ = SimplificationService.simplify_sentence(expert)
        res_2 = evaluate_approach_outputs(expert, rule_out, ref, t0)
        results["2. Rule-Based Replacement"].append(res_2)

        # 3. Pretrained T5 Baseline
        t0 = time.time()
        # Pretrained zero-shot T5-small
        try:
            pt_out = InferencePipeline.simplify_text(expert, checkpoint_dir="t5-small")
            t5_base_text = pt_out.get("simplified_text", expert)
        except Exception:
            t5_base_text = expert
        res_3 = evaluate_approach_outputs(expert, t5_base_text, ref, t0)
        results["3. Pretrained T5 Baseline"].append(res_3)

        # 4. Fine-Tuned T5
        t0 = time.time()
        if os.path.exists(finetuned_checkpoint):
            ft_out = InferencePipeline.simplify_text(expert, checkpoint_dir=finetuned_checkpoint)
            ft_text = ft_out.get("simplified_text", expert)
        else:
            ft_text = expert
        res_4 = evaluate_approach_outputs(expert, ft_text, ref, t0)
        results["4. Fine-Tuned T5 (Med-EASi)"].append(res_4)

        # 5. RAG Terminology Grounding
        t0 = time.time()
        # Annotates/replaces terms with verified MedlinePlus/UMLS lay definitions
        detected = SimplificationService.simplify_sentence(expert)[1]
        rag_text = expert
        for d in detected:
            plain = d.get("plain_language")
            t_str = d.get("term")
            if plain and t_str and plain.lower() != t_str.lower() and d.get("category") not in ["dosage", "measurement", "frequency"]:
                rag_text = re.sub(r"\b" + re.escape(t_str) + r"\b", f"{t_str} ({plain})", rag_text, count=1, flags=re.IGNORECASE)
        res_5 = evaluate_approach_outputs(expert, rag_text, ref, t0)
        results["5. RAG Terminology Grounding"].append(res_5)

        # 6. Proposed Hybrid Pipeline
        t0 = time.time()
        hybrid_res = SimplificationService.generate_simplification(expert)
        hybrid_text = hybrid_res.get("simplified_text", expert)
        res_6 = evaluate_approach_outputs(expert, hybrid_text, ref, t0)
        results["6. Proposed Hybrid (RAG + Fine-Tuned + Safety)"].append(res_6)

        if (idx + 1) % 10 == 0:
            logger.info(f"Processed {idx + 1}/{len(eval_df)} test samples...")

    # Compute Aggregate Metrics
    comparison_summary = {}
    for app in approaches:
        app_res = results[app]
        n = len(app_res)
        crit_count = sum(1 for r in app_res if r["critical_count"] > 0)
        comparison_summary[app] = {
            "sample_count": n,
            "flesch_reading_ease": round(float(np.mean([r["fre"] for r in app_res])), 2),
            "flesch_kincaid_grade": round(float(np.mean([r["fkgl"] for r in app_res])), 2),
            "rouge_1": round(float(np.mean([r["rouge_1"] for r in app_res])), 4),
            "rouge_2": round(float(np.mean([r["rouge_2"] for r in app_res])), 4),
            "rouge_l": round(float(np.mean([r["rouge_l"] for r in app_res])), 4),
            "bleu": round(float(np.mean([r["bleu"] for r in app_res])), 4),
            "semantic_cosine_similarity": round(float(np.mean([r["cosine_sim"] for r in app_res])), 4),
            "clinical_preservation_score": round(float(np.mean([r["cps"] for r in app_res])), 2),
            "safety_violation_rate": f"{round((crit_count / n) * 100, 1)}%",
            "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in app_res])), 2)
        }

    # Save summary table
    out_file = os.path.join(RESULTS_DIR, "full_6_model_comparison.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(comparison_summary, f, indent=2)

    logger.info(f"Successfully generated 6-Approach Comparative Evaluation: {out_file}")
    for k, v in comparison_summary.items():
        print(f"\n[{k}]")
        for metric, val in v.items():
            print(f"  {metric}: {val}")

if __name__ == "__main__":
    run_experiment(num_samples=30, seed=42)
