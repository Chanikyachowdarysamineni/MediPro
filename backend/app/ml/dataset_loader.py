"""
Dataset Loader Pipeline
Provides PyTorch Dataset wrappers and loaders for Med-EASi and README datasets.
"""

import os
import ast
import logging
from typing import Dict, Any, List, Optional
import pandas as pd
import torch
from torch.utils.data import Dataset
from backend.app.config import settings
from backend.app.ml.preprocessing import normalize_medical_text

logger = logging.getLogger("dataset_loader")

class MedEASiDataset(Dataset):
    """PyTorch Dataset for fine-tuning seq2seq simplification models."""
    def __init__(self, df: pd.DataFrame, tokenizer=None, max_source_len: int = 256, max_target_len: int = 256):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        source_text = "simplify medical: " + normalize_medical_text(str(row["Expert"]))
        target_text = normalize_medical_text(str(row["Simple"]))

        if self.tokenizer is None:
            return {"source": source_text, "target": target_text}

        source_inputs = self.tokenizer(
            source_text,
            max_length=self.max_source_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        target_inputs = self.tokenizer(
            target_text,
            max_length=self.max_target_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        labels = target_inputs["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": source_inputs["input_ids"].squeeze(0),
            "attention_mask": source_inputs["attention_mask"].squeeze(0),
            "labels": labels
        }

class DatasetLoader:
    @staticmethod
    def load_med_easi_split(split: str = "train", dataset_dir: str = None) -> pd.DataFrame:
        """Loads train.csv, validation.csv, or test.csv safely."""
        if dataset_dir is None:
            dataset_dir = settings.DATASET_DIR

        filename = f"{split}.csv"
        filepath = os.path.join(dataset_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Med-EASi dataset file not found: {filepath}")

        df = pd.read_csv(filepath)
        # Drop duplicates and rows with missing expert or simple text
        df = df.dropna(subset=["Expert", "Simple"])
        df = df[df["Expert"].astype(str).str.strip() != ""]
        df = df[df["Simple"].astype(str).str.strip() != ""]
        return df

    @staticmethod
    def load_readme_knowledge_base(sample_limit: Optional[int] = 20000, dataset_dir: str = None) -> pd.DataFrame:
        """
        Loads and standardizes high-quality jargon definitions from readme_exp_good.csv
        and readme_syn_good.csv.
        """
        if dataset_dir is None:
            dataset_dir = settings.DATASET_DIR

        dfs = []
        exp_good = os.path.join(dataset_dir, "readme_exp_good.csv")
        syn_good = os.path.join(dataset_dir, "readme_syn_good.csv")

        nrows = (sample_limit * 2) if sample_limit else None
        if os.path.exists(exp_good):
            df_exp = pd.read_csv(exp_good, nrows=nrows)
            df_exp = df_exp.dropna(subset=["ann_text", "gpt_generated"])
            df_exp["clinical_def"] = df_exp["split_print"].astype(str).apply(
                lambda s: s.strip("[]'\" ") if isinstance(s, str) else ""
            )
            df_exp = df_exp[["ann_text", "clinical_def", "gpt_generated", "gpt_text_to_annotate"]]
            dfs.append(df_exp)

        if os.path.exists(syn_good):
            df_syn = pd.read_csv(syn_good, nrows=nrows)
            df_syn = df_syn.dropna(subset=["ann_text", "gpt_generated"])
            df_syn["clinical_def"] = df_syn["gen_def"].astype(str).apply(
                lambda s: s.strip("[]'\" ") if isinstance(s, str) else ""
            )
            df_syn = df_syn[["ann_text", "clinical_def", "gpt_generated", "gpt_text_to_annotate"]]
            dfs.append(df_syn)

        if not dfs:
            raise FileNotFoundError(f"Neither readme_exp_good.csv nor readme_syn_good.csv found in {dataset_dir}")

        combined = pd.concat(dfs, ignore_index=True)
        # Deduplicate on medical jargon term (case-insensitive)
        combined["term_lower"] = combined["ann_text"].astype(str).str.strip().str.lower()
        deduped = combined.drop_duplicates(subset=["term_lower"]).copy()
        deduped = deduped.rename(columns={
            "ann_text": "term",
            "gpt_generated": "lay_definition",
            "gpt_text_to_annotate": "ehr_context"
        })

        if sample_limit and len(deduped) > sample_limit:
            return deduped.head(sample_limit)

        return deduped

