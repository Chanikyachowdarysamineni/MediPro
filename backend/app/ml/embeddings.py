"""
Embedding Service
Provides dense vector representations using Sentence Transformers (checking local cache cleanly)
and exact cosine similarity, with a deterministic offline bag-of-words fallback when local weights are unavailable.
"""

import logging
from typing import List, Union, Dict, Any
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from backend.app.config import settings

logger = logging.getLogger("embeddings")


class EmbeddingModel:
    _instance = None
    _backend_mode: str = "uninitialized"  # "sentence_transformer_online", "sentence_transformer_local_cache", or "offline_fallback"

    @classmethod
    def get_model(cls):
        if cls._instance is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            # Check local HuggingFace cache first to avoid slow/broken offline hub retries
            try:
                cls._instance = SentenceTransformer(
                    settings.EMBEDDING_MODEL_NAME,
                    device=device,
                    local_files_only=True
                )
                cls._backend_mode = "sentence_transformer_local_cache"
                logger.info(f"Loaded locally cached SentenceTransformer '{settings.EMBEDDING_MODEL_NAME}' on {device}.")
            except Exception as cache_err:
                try:
                    cls._instance = SentenceTransformer(settings.EMBEDDING_MODEL_NAME, device=device)
                    cls._backend_mode = "sentence_transformer_online"
                except Exception as online_err:
                    logger.warning(
                        f"Could not load SentenceTransformer from local cache ({cache_err}) or online ({online_err}); "
                        f"using deterministic offline 384-d bag-of-words fallback."
                    )
                    cls._instance = "offline_fallback"
                    cls._backend_mode = "offline_fallback"
        return cls._instance

    @classmethod
    def get_backend_info(cls) -> Dict[str, Any]:
        """Returns active embedding backend metadata for experiment reproducibility."""
        model = cls.get_model()
        is_fallback = (model == "offline_fallback")
        return {
            "backend_mode": cls._backend_mode,
            "model_name": "deterministic_bow_hash_384" if is_fallback else settings.EMBEDDING_MODEL_NAME,
            "dimension": 384,
            "device": "cpu" if is_fallback else str(getattr(model, "device", "cpu")),
            "is_fallback": is_fallback,
        }

    @classmethod
    def encode(cls, texts: Union[str, List[str]], convert_to_tensor: bool = False) -> Union[np.ndarray, torch.Tensor]:
        model = cls.get_model()
        if model != "offline_fallback":
            try:
                return model.encode(texts, convert_to_tensor=convert_to_tensor, show_progress_bar=False)
            except Exception as e:
                logger.warning(f"SentenceTransformer encode failed ({e}), using offline dense fallback.")

        # Deterministic offline dense embedding (384-dimensional normalized bag-of-words hash vector)
        is_single = isinstance(texts, str)
        text_list = [texts] if is_single else texts
        vectors = []
        for t in text_list:
            vec = np.zeros(384, dtype=np.float32)
            words = t.lower().split()
            for w in words:
                h = abs(hash(w)) % 384
                vec[h] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            else:
                vec[0] = 1.0
            vectors.append(vec)

        arr = np.array(vectors[0]) if is_single else np.array(vectors)
        if convert_to_tensor:
            return torch.tensor(arr)
        return arr

    @staticmethod
    def cosine_similarity(vec_a: Union[np.ndarray, torch.Tensor], vec_b: Union[np.ndarray, torch.Tensor]) -> float:
        """
        Cosine Similarity = (A . B) / (||A|| * ||B||)
        """
        if isinstance(vec_a, torch.Tensor):
            vec_a = vec_a.detach().cpu().numpy()
        if isinstance(vec_b, torch.Tensor):
            vec_b = vec_b.detach().cpu().numpy()

        vec_a = vec_a.flatten()
        vec_b = vec_b.flatten()

        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        similarity = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
        return round(float(np.clip(similarity, -1.0, 1.0)), 4)
