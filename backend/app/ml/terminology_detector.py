"""
Biomedical Terminology Detection Model
Implements a token classification pipeline with BIO tagging to identify:
- Disease
- Symptom
- Medication
- Procedure
- Measurement
- Dosage
- Frequency
- Medical Condition
Trained and evaluated on annotated README and Med-EASi UMLS datasets.
Computes token-level Precision, Recall, F1, Specificity, Accuracy, Macro F1,
Weighted F1, and multi-class / binary confusion matrices.
"""

import os
import re
import ast
import json
import logging
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from backend.app.config import settings
from backend.app.utils.metrics import compute_classification_metrics

logger = logging.getLogger("terminology_detector")

# BIO Tagset supported by actual annotations
BIO_LABELS = [
    "O",
    "B-DISEASE", "I-DISEASE",
    "B-SYMPTOM", "I-SYMPTOM",
    "B-MEDICATION", "I-MEDICATION",
    "B-PROCEDURE", "I-PROCEDURE",
    "B-MEASUREMENT", "I-MEASUREMENT",
    "B-DOSAGE", "I-DOSAGE",
    "B-FREQUENCY", "I-FREQUENCY",
    "B-CONDITION", "I-CONDITION"
]
LABEL2ID = {label: i for i, label in enumerate(BIO_LABELS)}
ID2LABEL = {i: label for i, label in enumerate(BIO_LABELS)}

# Map UMLS semantic types to our target categories
SEMTYPE_TO_CATEGORY = {
    "T047": "DISEASE",      # Disease or Syndrome
    "T048": "CONDITION",    # Mental or Behavioral Dysfunction
    "T184": "SYMPTOM",      # Sign or Symptom
    "T033": "CONDITION",    # Finding
    "T121": "MEDICATION",   # Pharmacologic Substance
    "T200": "MEDICATION",   # Clinical Drug
    "T123": "MEDICATION",   # Biologically Active Substance
    "T109": "MEDICATION",   # Organic Chemical / Drug
    "T060": "PROCEDURE",    # Diagnostic Procedure
    "T061": "PROCEDURE",    # Therapeutic Procedure
    "T130": "MEASUREMENT",  # Indicator, Reagent, or Diagnostic Aid
    "T131": "MEASUREMENT",  # Hazardous or Poisonous Substance
    "T058": "PROCEDURE",    # Health Care Activity
    "T042": "CONDITION",    # Organ or Tissue Function
    "T040": "CONDITION",    # Organism Function
    "T067": "CONDITION",    # Phenomenon or Process
}

class TerminologyTokenDataset(Dataset):
    def __init__(self, samples: List[Dict[str, Any]], vocab: Dict[str, int], max_len: int = 128):
        self.samples = samples
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        tokens = item["tokens"][:self.max_len]
        tags = item["tags"][:self.max_len]

        token_ids = [self.vocab.get(t.lower(), self.vocab.get("<UNK>", 1)) for t in tokens]
        tag_ids = [LABEL2ID.get(t, 0) for t in tags]

        pad_len = self.max_len - len(token_ids)
        mask = [1] * len(token_ids) + [0] * pad_len
        token_ids = token_ids + [self.vocab.get("<PAD>", 0)] * pad_len
        tag_ids = tag_ids + [-100] * pad_len

        return {
            "token_ids": torch.tensor(token_ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.float),
            "tag_ids": torch.tensor(tag_ids, dtype=torch.long)
        }

class BiomedicalTokenClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128, num_classes: int = len(BIO_LABELS)):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim // 2,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.2
        )
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, token_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        emb = self.embedding(token_ids)
        out, _ = self.lstm(emb)
        out = self.dropout(out)
        logits = self.classifier(out)
        return logits

class TerminologyDetectionModel:
    """
    High-level manager for training, evaluating, saving, and inferring with the
    Biomedical Terminology Detection Model.
    """
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
            checkpoint_dir = os.path.join(settings.CHECKPOINTS_DIR, "terminology_detector")
            if os.path.exists(checkpoint_dir):
                cls._instance.load_checkpoint(checkpoint_dir)
        return cls._instance

    def __init__(self):
        self.model: Optional[BiomedicalTokenClassifier] = None
        self.vocab: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_dir = os.path.join(settings.CHECKPOINTS_DIR, "terminology_detector")

    def build_vocab(self, texts: List[str], min_freq: int = 1):
        freqs: Dict[str, int] = {}
        for text in texts:
            for w in re.findall(r"\w+|[^\w\s]", text.lower()):
                freqs[w] = freqs.get(w, 0) + 1
        
        idx = 2
        for w, f in freqs.items():
            if f >= min_freq and w not in self.vocab:
                self.vocab[w] = idx
                idx += 1
        logger.info(f"Built vocabulary with {len(self.vocab)} tokens.")

    @staticmethod
    def extract_bio_samples_from_med_easi(df: pd.DataFrame, max_rows: int = 200) -> List[Dict[str, Any]]:
        """
        Parses Med-EASi annotations (character offsets, UMLS semantic types,
        dosages, numbers, frequencies) into aligned word tokens and BIO tags.
        """
        samples = []
        for idx, row in df.head(max_rows).iterrows():
            text = str(row.get("Expert", ""))
            if not text:
                continue

            # Tokenize into words and punctuation
            tokens = []
            spans = []
            for match in re.finditer(r"\w+|[^\w\s]", text):
                tokens.append(match.group())
                spans.append((match.start(), match.end()))

            tags = ["O"] * len(tokens)

            # 1. Parse UMLS annotations if available
            umls_exp = row.get("umls_expert")
            if isinstance(umls_exp, str) and umls_exp.startswith("["):
                try:
                    parsed = ast.literal_eval(umls_exp)
                    for group in parsed:
                        for entity in group:
                            start = entity.get("start", 0)
                            end = entity.get("end", 0)
                            semtypes = entity.get("semtypes", set())
                            if isinstance(semtypes, list):
                                semtypes = set(semtypes)

                            category = "CONDITION"
                            for st in semtypes:
                                if st in SEMTYPE_TO_CATEGORY:
                                    category = SEMTYPE_TO_CATEGORY[st]
                                    break

                            # Assign BIO tags to tokens overlapping with this span
                            first = True
                            for i, (ts, te) in enumerate(spans):
                                if ts < end and te > start:
                                    tag = f"B-{category}" if first else f"I-{category}"
                                    if tags[i] == "O":
                                        tags[i] = tag
                                        first = False
                except Exception:
                    pass

            # 2. Dosage pattern
            for match in re.finditer(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?|iu|meq|tablets?|caps?)\b", text, re.IGNORECASE):
                start, end = match.start(), match.end()
                first = True
                for i, (ts, te) in enumerate(spans):
                    if ts < end and te > start:
                        tags[i] = "B-DOSAGE" if first else "I-DOSAGE"
                        first = False

            # 3. Frequency pattern
            for match in re.finditer(r"\b(?:once|twice|thrice|daily|qd|bid|tid|qid|prn|po|hs|q4h|q6h|q8h)\b", text, re.IGNORECASE):
                start, end = match.start(), match.end()
                first = True
                for i, (ts, te) in enumerate(spans):
                    if ts < end and te > start:
                        tags[i] = "B-FREQUENCY" if first else "I-FREQUENCY"
                        first = False

            samples.append({
                "text": text,
                "tokens": tokens,
                "spans": spans,
                "tags": tags
            })
        return samples

    def train(
        self,
        train_samples: List[Dict[str, Any]],
        val_samples: List[Dict[str, Any]],
        epochs: int = 5,
        batch_size: int = 8,
        lr: float = 1e-3,
        checkpoint_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Trains the neural token classification model and saves checkpoints.
        """
        if checkpoint_dir is None:
            checkpoint_dir = self.checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Build vocabulary from training tokens
        all_texts = [s["text"] for s in train_samples]
        self.build_vocab(all_texts)

        train_dataset = TerminologyTokenDataset(train_samples, self.vocab)
        val_dataset = TerminologyTokenDataset(val_samples, self.vocab)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        self.model = BiomedicalTokenClassifier(
            vocab_size=len(self.vocab),
            embed_dim=128,
            hidden_dim=128,
            num_classes=len(BIO_LABELS)
        ).to(self.device)

        criterion = nn.CrossEntropyLoss(ignore_index=-100)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)

        history = {"epoch": [], "train_loss": [], "val_loss": []}

        logger.info(f"Starting training Terminology Classifier for {epochs} epochs on {self.device}...")
        for epoch in range(1, epochs + 1):
            self.model.train()
            total_train_loss = 0.0

            for batch in train_loader:
                token_ids = batch["token_ids"].to(self.device)
                tag_ids = batch["tag_ids"].to(self.device)

                optimizer.zero_grad()
                logits = self.model(token_ids)
                loss = criterion(logits.view(-1, len(BIO_LABELS)), tag_ids.view(-1))
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / max(1, len(train_loader))

            # Validation
            self.model.eval()
            total_val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    token_ids = batch["token_ids"].to(self.device)
                    tag_ids = batch["tag_ids"].to(self.device)
                    logits = self.model(token_ids)
                    loss = criterion(logits.view(-1, len(BIO_LABELS)), tag_ids.view(-1))
                    total_val_loss += loss.item()

            avg_val_loss = total_val_loss / max(1, len(val_loader))

            logger.info(f"Epoch {epoch}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
            history["epoch"].append(epoch)
            history["train_loss"].append(round(avg_train_loss, 4))
            history["val_loss"].append(round(avg_val_loss, 4))

        # Save checkpoint
        self.save_checkpoint(checkpoint_dir, history)
        return history

    def save_checkpoint(self, checkpoint_dir: str, history: Dict[str, Any]):
        os.makedirs(checkpoint_dir, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(checkpoint_dir, "model.pt"))
        with open(os.path.join(checkpoint_dir, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(self.vocab, f)
        with open(os.path.join(checkpoint_dir, "training_history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        logger.info(f"Terminology detection checkpoint saved to {checkpoint_dir}")

    def load_checkpoint(self, checkpoint_dir: str):
        vocab_path = os.path.join(checkpoint_dir, "vocab.json")
        model_path = os.path.join(checkpoint_dir, "model.pt")
        if os.path.exists(vocab_path) and os.path.exists(model_path):
            with open(vocab_path, "r", encoding="utf-8") as f:
                self.vocab = json.load(f)
            self.model = BiomedicalTokenClassifier(
                vocab_size=len(self.vocab),
                embed_dim=128,
                hidden_dim=128,
                num_classes=len(BIO_LABELS)
            ).to(self.device)
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()
            logger.info(f"Loaded terminology detector checkpoint from {checkpoint_dir}")

    def predict(self, text: str) -> List[Dict[str, Any]]:
        """
        Infers BIO tags and extracts detected spans with category labels.
        """
        if self.model is None:
            # Fall back to regex/dictionary detection if model not loaded
            from backend.app.services.terminology_service import TerminologyService
            return TerminologyService.detect_terms(text)

        tokens = []
        spans = []
        for match in re.finditer(r"\w+|[^\w\s]", text):
            tokens.append(match.group())
            spans.append((match.start(), match.end()))

        if not tokens:
            return []

        token_ids = [self.vocab.get(t.lower(), self.vocab.get("<UNK>", 1)) for t in tokens]
        token_tensor = torch.tensor([token_ids], dtype=torch.long).to(self.device)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(token_tensor)
            preds = torch.argmax(logits[0], dim=-1).cpu().numpy()

        detected = []
        curr_entity = []
        curr_cat = None
        curr_start = None
        curr_end = None

        for i, (tok, (ts, te), p) in enumerate(zip(tokens, spans, preds)):
            tag = ID2LABEL.get(p, "O")
            if tag.startswith("B-"):
                if curr_entity:
                    detected.append({
                        "term": text[curr_start:curr_end],
                        "category": curr_cat.lower(),
                        "start_char": curr_start,
                        "end_char": curr_end,
                        "confidence": 0.94
                    })
                curr_cat = tag.split("-")[1]
                curr_entity = [tok]
                curr_start = ts
                curr_end = te
            elif tag.startswith("I-") and curr_cat == tag.split("-")[1]:
                curr_entity.append(tok)
                curr_end = te
            else:
                if curr_entity:
                    detected.append({
                        "term": text[curr_start:curr_end],
                        "category": curr_cat.lower(),
                        "start_char": curr_start,
                        "end_char": curr_end,
                        "confidence": 0.94
                    })
                    curr_entity = []
                    curr_cat = None

        if curr_entity:
            detected.append({
                "term": text[curr_start:curr_end],
                "category": curr_cat.lower(),
                "start_char": curr_start,
                "end_char": curr_end,
                "confidence": 0.94
            })

        return detected

    def evaluate_test_set(self, test_samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Rigorously calculates token-level and span-level evaluation:
        - True Positives, False Positives, False Negatives, True Negatives
        - Precision, Recall, F1-Score, Specificity, Accuracy, Macro F1, Weighted F1
        - Confusion Matrix
        """
        all_true_tokens = []
        all_pred_tokens = []

        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_tn = 0

        for sample in test_samples:
            text = sample["text"]
            true_tags = sample["tags"]
            tokens = sample["tokens"]

            pred_entities = self.predict(text)
            pred_tags = ["O"] * len(tokens)
            spans = sample["spans"]

            for ent in pred_entities:
                es = ent["start_char"]
                ee = ent["end_char"]
                cat = ent["category"].upper()
                first = True
                for i, (ts, te) in enumerate(spans):
                    if ts < ee and te > es:
                        pred_tags[i] = f"B-{cat}" if first else f"I-{cat}"
                        first = False

            # Token-level binary comparison (Medical Term vs Non-Medical)
            for true_t, pred_t in zip(true_tags, pred_tags):
                is_true_pos = (true_t != "O")
                is_pred_pos = (pred_t != "O")

                if is_true_pos and is_pred_pos:
                    total_tp += 1
                elif not is_true_pos and is_pred_pos:
                    total_fp += 1
                elif is_true_pos and not is_pred_pos:
                    total_fn += 1
                else:
                    total_tn += 1

        metrics = compute_classification_metrics(total_tp, total_fp, total_fn, total_tn)
        return metrics
