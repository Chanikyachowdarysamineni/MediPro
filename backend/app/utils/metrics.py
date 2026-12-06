"""
Evaluation Metrics Engine
Implements Precision, Recall, F1, Confusion Matrix, ROUGE (1, 2, L), BLEU, and SARI.
"""

from typing import List, Dict, Any, Tuple
import numpy as np
from rouge_score import rouge_scorer
import nltk

def compute_classification_metrics(tp: int, fp: int, fn: int, tn: int = 0) -> Dict[str, Any]:
    """
    Computes comprehensive binary classification metrics:
    - Precision = TP / (TP + FP)
    - Recall / Sensitivity = TP / (TP + FN)
    - F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
    - Specificity = TN / (TN + FP)
    - Accuracy = (TP + TN) / (TP + FP + FN + TN)
    - Negative Predictive Value (NPV) = TN / (TN + FN)
    - Balanced Accuracy = (Sensitivity + Specificity) / 2
    - Macro F1 = (F1_pos + F1_neg) / 2
    - Weighted F1 = (N_pos * F1_pos + N_neg * F1_neg) / (N_pos + N_neg)
    Safe zero-denominator handling.
    """
    total = tp + fp + fn + tn
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Specificity: True Negative Rate
    specificity = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # Accuracy
    accuracy = ((tp + tn) / total) if total > 0 else 0.0

    # Negative Predictive Value
    npv = (tn / (tn + fn)) if (tn + fn) > 0 else 0.0

    # Balanced Accuracy
    balanced_acc = (recall + specificity) / 2.0

    # Negative class metrics for Macro / Weighted F1
    prec_neg = (tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    rec_neg = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1_neg = (2 * prec_neg * rec_neg / (prec_neg + rec_neg)) if (prec_neg + rec_neg) > 0 else 0.0

    n_pos = tp + fn
    n_neg = tn + fp
    macro_f1 = (f1 + f1_neg) / 2.0
    weighted_f1 = ((n_pos * f1) + (n_neg * f1_neg)) / total if total > 0 else 0.0

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "specificity": round(float(specificity), 4),
        "accuracy": round(float(accuracy), 4),
        "npv": round(float(npv), 4),
        "balanced_accuracy": round(float(balanced_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "confusion_matrix": [
            [tp, fp],
            [fn, tn]
        ],
        "confusion_matrix_annotated": {
            "actual_positive": {"predicted_positive": tp, "predicted_negative": fn},
            "actual_negative": {"predicted_positive": fp, "predicted_negative": tn}
        }
    }

def compute_rouge_scores(candidate: str, reference: str) -> Dict[str, float]:
    """
    Computes ROUGE-1, ROUGE-2, and ROUGE-L F-measures against human reference text.
    """
    if not candidate or not reference:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, candidate)

    return {
        "rouge1": round(float(scores["rouge1"].fmeasure), 4),
        "rouge2": round(float(scores["rouge2"].fmeasure), 4),
        "rougeL": round(float(scores["rougeL"].fmeasure), 4)
    }

def compute_bleu_score(candidate: str, reference: str) -> float:
    """Computes sentence-level BLEU score with smoothing."""
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        cand_tokens = candidate.lower().split()
        ref_tokens = [reference.lower().split()]
        smoothie = SmoothingFunction().method1
        score = sentence_bleu(ref_tokens, cand_tokens, smoothing_function=smoothie)
        return round(float(score), 4)
    except Exception:
        return 0.0


def _ngrams(tokens: List[str], n: int) -> set:
    return {tuple(tokens[i:i+n]) for i in range(max(0, len(tokens) - n + 1))}


def compute_sari_score(original: str, candidate: str, reference: str) -> float:
    """
    Computes SARI (System output Against References and against Input sentence)
    averaging unigram..4-gram F1 for Add, Keep, and Delete simplification operations.
    """
    if not original or not candidate or not reference:
        return 0.0

    orig_t = original.lower().split()
    cand_t = candidate.lower().split()
    ref_t = reference.lower().split()

    def _f1(p: float, r: float) -> float:
        return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    add_scores, keep_scores, del_scores = [], [], []
    for n in range(1, 5):
        o_ng = _ngrams(orig_t, n)
        c_ng = _ngrams(cand_t, n)
        r_ng = _ngrams(ref_t, n)

        # Add: n-grams added by candidate vs original that match reference
        c_add = c_ng - o_ng
        r_add = r_ng - o_ng
        if c_add or r_add:
            inter = len(c_add & r_add)
            p = inter / max(1, len(c_add))
            r = inter / max(1, len(r_add))
            add_scores.append(_f1(p, r))
        else:
            add_scores.append(1.0)

        # Keep: n-grams kept from original that should be kept
        c_keep = c_ng & o_ng
        r_keep = r_ng & o_ng
        if c_keep or r_keep:
            inter = len(c_keep & r_keep)
            p = inter / max(1, len(c_keep))
            r = inter / max(1, len(r_keep))
            keep_scores.append(_f1(p, r))
        else:
            keep_scores.append(1.0)

        # Delete: n-grams deleted from original that should be deleted
        c_del = o_ng - c_ng
        r_del = o_ng - r_ng
        if c_del or r_del:
            inter = len(c_del & r_del)
            p = inter / max(1, len(c_del))
            r = inter / max(1, len(r_del))
            del_scores.append(_f1(p, r))
        else:
            del_scores.append(1.0)

    sari = (float(np.mean(add_scores)) + float(np.mean(keep_scores)) + float(np.mean(del_scores))) / 3.0
    return round(sari * 100.0, 2)


