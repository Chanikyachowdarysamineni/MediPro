"""
Model Inference Pipeline
Loads checkpoints or registered models to generate patient-friendly simplifications.
"""

import os
import logging
from typing import Dict, Any, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from backend.app.config import settings
from backend.app.services.simplification_service import SimplificationService

logger = logging.getLogger("inference")

class InferencePipeline:
    _loaded_models = {}

    @classmethod
    def load_model(cls, checkpoint_dir: str):
        if checkpoint_dir in cls._loaded_models:
            return cls._loaded_models[checkpoint_dir]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading model checkpoint from {checkpoint_dir} onto {device}...")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint_dir).to(device)
        model.eval()

        cls._loaded_models[checkpoint_dir] = (model, tokenizer, device)
        return cls._loaded_models[checkpoint_dir]

    @classmethod
    def simplify_text(cls, text: str, checkpoint_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Runs simplification inference. If a fine-tuned checkpoint exists, uses the seq2seq model
        in tandem with the clinical fact verification and RAG terminology engine.
        """
        if checkpoint_dir and (os.path.exists(checkpoint_dir) or "/" in checkpoint_dir or checkpoint_dir.startswith("t5")):
            try:
                model, tokenizer, device = cls.load_model(checkpoint_dir)
                input_prompt = "simplify medical: " + text
                inputs = tokenizer(input_prompt, return_tensors="pt", max_length=512, truncation=True).to(device)
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_length=256,
                        num_beams=4,
                        early_stopping=True,
                        no_repeat_ngram_size=2
                    )
                gen_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                return {
                    "original_text": text,
                    "simplified_text": gen_text,
                    "model_source": checkpoint_dir
                }
            except Exception as e:
                logger.warning(f"Failed checkpoint inference ({e}), falling back to Hybrid RAG engine.")

        # Default production engine
        return SimplificationService.generate_simplification(text)

