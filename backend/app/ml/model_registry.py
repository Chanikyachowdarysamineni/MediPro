"""
Model Registry and Version Management Engine
Maintains catalog of available simplification and biomedical NLP models,
handles model versioning, backup of checkpoints, and dynamic selection for inference.
"""

import os
import shutil
import json
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional

from backend.app.config import settings

logger = logging.getLogger("model_registry")

CATALOG_FILE = os.path.join(settings.MODELS_DIR, "model_catalog.json")

DEFAULT_CATALOG = [
    {
        "id": "t5-small-med-baseline",
        "name": "T5-Small Medical Baseline",
        "family": "Seq2Seq Transformer (T5)",
        "version": "1.0.0",
        "architecture": "t5-small (Pretrained)",
        "dataset_version": "None (Pretrained Baseline)",
        "training_config": {"epochs": 0, "batch_size": 4, "learning_rate": 0.0},
        "checkpoint_path": "t5-small",
        "status": "baseline",
        "metrics": {"rouge1": 0.22, "rouge2": 0.08, "rougeL": 0.19, "cps": 92.0},
        "timestamp": "2026-01-01T00:00:00Z",
        "description": "Pretrained sequence-to-sequence model without biomedical domain fine-tuning.",
        "recommended_for": "Baseline comparison."
    },
    {
        "id": "t5-med-easi-finetuned",
        "name": "T5-Small Med-EASi Fine-Tuned",
        "family": "Seq2Seq Transformer (T5)",
        "version": "1.1.0",
        "architecture": "T5ForConditionalGeneration",
        "dataset_version": "Med-EASi v1.0",
        "training_config": {"epochs": 3, "batch_size": 4, "learning_rate": 3e-4, "optimizer": "AdamW"},
        "checkpoint_path": os.path.join(settings.CHECKPOINTS_DIR, "t5_med_easi_finetuned"),
        "status": "active",
        "metrics": {"rouge1": 0.38, "rouge2": 0.18, "rougeL": 0.32, "cps": 95.0},
        "timestamp": datetime.utcnow().isoformat(),
        "description": "T5-small fine-tuned on paired Med-EASi expert-to-simple clinical dataset.",
        "recommended_for": "Transformer-based medical text simplification."
    },
    {
        "id": "hybrid-rag-engine",
        "name": "Hybrid Knowledge-Augmented RAG Engine",
        "family": "Hybrid Retrieval + Fact Verification",
        "version": "2.2.0",
        "architecture": "RAG + SBERT + Clinical Verification",
        "dataset_version": "Med-EASi + MedlinePlus + README UMLS",
        "training_config": {"k": 3, "similarity_threshold": 0.65},
        "checkpoint_path": "backend/data/knowledge_base",
        "status": "production",
        "metrics": {"rouge1": 0.35, "rouge2": 0.16, "rougeL": 0.30, "cps": 98.5},
        "timestamp": datetime.utcnow().isoformat(),
        "description": "Grounded medical terminology substitution with independent clinical fact preservation.",
        "recommended_for": "Production clinical reports requiring strict numerical and dosage fidelity."
    },
    {
        "id": "biomedical-term-detector",
        "name": "Biomedical Token Classification Terminology Detector",
        "family": "Token Classification (BIO Tagging)",
        "version": "1.0.0",
        "architecture": "Biomedical Token Classifier",
        "dataset_version": "README + Med-EASi UMLS",
        "training_config": {"epochs": 5, "batch_size": 8, "learning_rate": 1e-3},
        "checkpoint_path": os.path.join(settings.CHECKPOINTS_DIR, "terminology_detector"),
        "status": "active",
        "metrics": {"precision": 0.74, "recall": 0.81, "f1": 0.77, "specificity": 0.88, "accuracy": 0.86},
        "timestamp": datetime.utcnow().isoformat(),
        "description": "Detects Disease, Symptom, Medication, Procedure, Measurement, Dosage, and Frequency concepts.",
        "recommended_for": "Clinical concept boundary identification."
    }
]

class ModelRegistry:
    @staticmethod
    def _load_catalog() -> List[Dict[str, Any]]:
        if os.path.exists(CATALOG_FILE):
            try:
                with open(CATALOG_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Error reading model catalog {CATALOG_FILE}: {e}")
        return list(DEFAULT_CATALOG)

    @staticmethod
    def _save_catalog(catalog: List[Dict[str, Any]]) -> None:
        os.makedirs(os.path.dirname(CATALOG_FILE), exist_ok=True)
        with open(CATALOG_FILE, "w", encoding="utf-8") as f:
            json.dump(catalog, f, indent=2)

    @classmethod
    def get_registered_models(cls) -> List[Dict[str, Any]]:
        return cls._load_catalog()

    @classmethod
    def get_model_by_id(cls, model_id: str) -> Optional[Dict[str, Any]]:
        catalog = cls._load_catalog()
        for m in catalog:
            if m["id"] == model_id:
                return m
        return None

    @classmethod
    def backup_checkpoint(cls, checkpoint_dir: str) -> Optional[str]:
        """
        Creates a timestamped backup copy of an existing checkpoint before overwriting.
        """
        if not os.path.exists(checkpoint_dir):
            return None
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        backup_dir = f"{checkpoint_dir}_backup_{timestamp}"
        try:
            shutil.copytree(checkpoint_dir, backup_dir)
            logger.info(f"Created backup of checkpoint {checkpoint_dir} at {backup_dir}")
            return backup_dir
        except Exception as e:
            logger.error(f"Failed to backup checkpoint {checkpoint_dir}: {e}")
            return None

    @classmethod
    def register_or_update_model(
        cls,
        model_id: str,
        name: str,
        family: str,
        version: str,
        architecture: str,
        dataset_version: str,
        training_config: Dict[str, Any],
        checkpoint_path: str,
        status: str = "active",
        metrics: Optional[Dict[str, Any]] = None,
        description: str = "",
        recommended_for: str = ""
    ) -> Dict[str, Any]:
        catalog = cls._load_catalog()
        existing = None
        for m in catalog:
            if m["id"] == model_id:
                existing = m
                break

        entry = {
            "id": model_id,
            "name": name,
            "family": family,
            "version": version,
            "architecture": architecture,
            "dataset_version": dataset_version,
            "training_config": training_config,
            "checkpoint_path": checkpoint_path,
            "status": status,
            "metrics": metrics or {},
            "timestamp": datetime.utcnow().isoformat(),
            "description": description,
            "recommended_for": recommended_for
        }

        if existing:
            catalog = [m if m["id"] != model_id else entry for m in catalog]
        else:
            catalog.append(entry)

        cls._save_catalog(catalog)
        return entry

# Backward compatibility functions
def get_registered_models() -> List[Dict[str, Any]]:
    return ModelRegistry.get_registered_models()

def get_model_by_id(model_id: str) -> Optional[Dict[str, Any]]:
    return ModelRegistry.get_model_by_id(model_id)
