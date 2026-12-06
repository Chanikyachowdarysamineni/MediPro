"""
Plotting and Visualization Generator
Generates publication-quality charts for:
1. Training and Validation Loss Curves
2. Medical Terminology Detection Annotated Confusion Matrix
3. 4-Model Comparative Benchmark Chart
Saved to backend/data/evaluation_results/
"""

import os
import json
import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt
import numpy as np

from backend.app.config import settings

RESULTS_DIR = os.path.join(settings.DATA_DIR, "evaluation_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def plot_training_curves():
    curves_file = os.path.join(RESULTS_DIR, "training_curves.json")
    if not os.path.exists(curves_file):
        return

    with open(curves_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    history = data.get("training_history", {})
    epochs = history.get("epoch", [1, 2])
    train_loss = history.get("train_loss", [3.235, 2.7767])
    val_loss = history.get("val_loss", [2.6388, 2.5792])

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, marker="o", linewidth=2.5, color="#2563eb", label="Training Loss (Med-EASi)")
    plt.plot(epochs, val_loss, marker="s", linewidth=2.5, linestyle="--", color="#dc2626", label="Validation Loss (Med-EASi)")
    
    plt.title("T5-Small Medical Simplifier: Training & Validation Loss Curves", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Cross-Entropy Loss", fontsize=12)
    plt.xticks(epochs)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()

    out_path = os.path.join(RESULTS_DIR, "training_loss_curves.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved training loss curves to {out_path}")

def plot_confusion_matrix():
    cm_file = os.path.join(RESULTS_DIR, "confusion_matrix.json")
    if not os.path.exists(cm_file):
        return

    with open(cm_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    tp = data["true_positives"]
    fp = data["false_positives"]
    fn = data["false_negatives"]
    tn = data["true_negatives"]

    matrix = np.array([[tp, fn], [fp, tn]])

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("Token Count", rotation=-90, va="bottom", fontsize=11)

    labels = [["TP", "FN"], ["FP", "TN"]]
    classes = ["Medical Term", "Non-Medical"]

    ax.set_xticks(np.arange(2))
    ax.set_yticks(np.arange(2))
    ax.set_xticklabels(["Predicted Medical", "Predicted Non-Medical"], fontsize=11)
    ax.set_yticklabels(["Actual Medical", "Actual Non-Medical"], fontsize=11)

    # Text annotations inside boxes
    thresh = matrix.max() / 2.0
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            label_text = f"{val}\n({labels[i][j]})"
            color = "white" if val > thresh else "black"
            ax.text(j, i, label_text, ha="center", va="center", color=color, fontsize=13, fontweight="bold")

    prec = data['precision'] * 100
    rec = data['recall'] * 100
    spec = data['specificity'] * 100
    acc = data['accuracy'] * 100

    ax.set_title(f"Terminology Detection Token-Level Confusion Matrix\nAcc: {acc:.1f}% | Spec: {spec:.1f}% | Prec: {prec:.1f}% | Rec: {rec:.1f}%",
                 fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()

    out_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to {out_path}")

def plot_model_comparison():
    comp_file = os.path.join(RESULTS_DIR, "benchmark_comparison.json")
    if not os.path.exists(comp_file):
        return

    with open(comp_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Dynamic extraction of models and metrics
    labels = []
    rouge1 = []
    cosine_sim = []
    cps_scores = []

    for k, v in data.items():
        # Shorten label for plot
        short_name = k.split(". ")[-1].split(" (")[0].replace("Proposed ", "")
        labels.append(short_name)
        rouge1.append(v.get("rouge_1", 0.0))
        cosine_sim.append(v.get("semantic_cosine_similarity", 0.0))
        cps_scores.append(v.get("clinical_preservation_score", 100.0) / 100.0)

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.5))
    rects1 = ax.bar(x - width, rouge1, width, label="ROUGE-1 F1", color="#3b82f6")
    rects2 = ax.bar(x, cosine_sim, width, label="Semantic Cosine Sim", color="#10b981")
    rects3 = ax.bar(x + width, cps_scores, width, label="Clinical Preservation (CPS/100)", color="#8b5cf6")

    ax.set_ylabel("Score (0.0 to 1.0)", fontsize=12)
    ax.set_title("Empirical Benchmark Across Evaluated Approaches (Held-out test.csv)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, rotation=15, ha="right")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.set_ylim(0, 1.15)

    # Attach text labels
    for rect in rects1:
        height = rect.get_height()
        ax.annotate(f"{height:.2f}", xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    for rect in rects2:
        height = rect.get_height()
        ax.annotate(f"{height:.2f}", xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    for rect in rects3:
        height = rect.get_height()
        ax.annotate(f"{height:.2f}", xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "model_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved model comparison plot to {out_path}")

if __name__ == "__main__":
    plot_training_curves()
    plot_confusion_matrix()
    plot_model_comparison()

