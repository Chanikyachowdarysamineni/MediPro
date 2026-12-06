"""
Model Training and Fine-Tuning Script
Fine-tunes sequence-to-sequence transformers (T5 / FLAN-T5) on the Med-EASi dataset.
Saves reproducible checkpoints, configurations, training curves, and validation metrics.
"""

import os
import time
import json
import random
import argparse
import logging
from datetime import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup

from backend.app.config import settings
from backend.app.ml.dataset_loader import DatasetLoader, MedEASiDataset
from backend.app.database.connection import SessionLocal
from backend.app.models.database_models import ExperimentModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("train")

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def run_training(
    base_model_name: str = "t5-small",
    epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 3e-4,
    seed: int = 42,
    max_samples: int = None,
    output_dir: str = None
):
    set_seed(seed)
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device} for training.")

    if output_dir is None:
        output_dir = os.path.join(settings.CHECKPOINTS_DIR, "t5_med_easi_finetuned")

    # If checkpoint exists, backup before overwriting
    if os.path.exists(output_dir):
        from backend.app.ml.model_registry import ModelRegistry
        ModelRegistry.backup_checkpoint(output_dir)

    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Med-EASi Datasets
    logger.info("Loading Med-EASi training and validation splits...")
    train_df = DatasetLoader.load_med_easi_split("train")
    val_df = DatasetLoader.load_med_easi_split("validation")

    if max_samples:
        train_df = train_df.head(max_samples)
        val_df = val_df.head(max(2, max_samples // 5))

    logger.info(f"Loaded {len(train_df)} training samples and {len(val_df)} validation samples.")

    # 2. Tokenizer & Model
    logger.info(f"Initializing tokenizer and model: {base_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name).to(device)

    train_dataset = MedEASiDataset(train_df, tokenizer=tokenizer)
    val_dataset = MedEASiDataset(val_df, tokenizer=tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps
    )

    history = {"epoch": [], "train_loss": [], "val_loss": []}

    # 3. Training Loop
    logger.info("Starting training loop...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # Validation
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                total_val_loss += outputs.loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        logger.info(f"Epoch {epoch}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        history["epoch"].append(epoch)
        history["train_loss"].append(round(avg_train_loss, 4))
        history["val_loss"].append(round(avg_val_loss, 4))

    duration_sec = round(time.time() - start_time, 2)

    # 4. Save Checkpoint & Metadata
    logger.info(f"Saving fine-tuned model checkpoint to {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    training_metadata = {
        "model_name": base_model_name,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "training_samples": len(train_df),
        "validation_samples": len(val_df),
        "duration_seconds": duration_sec,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "training_history": history,
        "saved_at": datetime.utcnow().isoformat()
    }

    with open(os.path.join(output_dir, "training_metadata.json"), "w") as f:
        json.dump(training_metadata, f, indent=2)

    # Save to evaluation results directory as well
    eval_curves_path = os.path.join(settings.DATA_DIR, "evaluation_results", "training_curves.json")
    os.makedirs(os.path.dirname(eval_curves_path), exist_ok=True)
    with open(eval_curves_path, "w", encoding="utf-8") as f:
        json.dump(training_metadata, f, indent=2)

    # Register model in ModelRegistry
    from backend.app.ml.model_registry import ModelRegistry
    ModelRegistry.register_or_update_model(
        model_id="t5-med-easi-finetuned",
        name="T5-Small Med-EASi Fine-Tuned",
        family="Seq2Seq Transformer (T5)",
        version="1.1.0",
        architecture="T5ForConditionalGeneration",
        dataset_version="Med-EASi",
        training_config={
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "samples": len(train_df)
        },
        checkpoint_path=output_dir,
        status="active",
        metrics={
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss": history["val_loss"][-1],
            "duration_seconds": duration_sec
        },
        description="Fine-tuned T5-small model trained on Med-EASi medical text simplification paired dataset.",
        recommended_for="Transformer-based medical report simplification."
    )

    # Record experiment in database
    db = SessionLocal()
    try:
        exp = ExperimentModel(
            model_id=base_model_name,
            dataset_id="Med-EASi",
            status="completed",
            config={
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "seed": seed,
                "device": str(device)
            },
            metrics={
                "train_loss": history["train_loss"][-1],
                "val_loss": history["val_loss"][-1],
                "duration_sec": duration_sec,
                "epochs_completed": epochs
            },
            started_at=datetime.utcfromtimestamp(start_time),
            completed_at=datetime.utcnow()
        )
        db.add(exp)
        db.commit()
        logger.info(f"Experiment record persisted to database with ID: {exp.id}")
    except Exception as e:
        logger.error(f"Failed to record experiment in database: {e}")
        db.rollback()
    finally:
        db.close()

    logger.info(f"Training completed successfully in {duration_sec}s.")
    return training_metadata

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Medical Simplification Model")
    parser.add_argument("--model", type=str, default="t5-small")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=20, help="Subset for fast verification")
    args = parser.parse_args()

    run_training(
        base_model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        max_samples=args.max_samples
    )

