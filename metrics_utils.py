from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict:
    y_pred = (y_prob >= threshold).astype(np.int64)
    return {
        "threshold": round(float(threshold), 3),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "pos_precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "pos_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "pos_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "neg_precision": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "neg_recall": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),  # [[TN, FP], [FN, TP]]
    }


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Tune classification threshold on validation set ONLY to maximize macro-F1."""
    best_t, best_score = 0.5, -1.0
    for t in np.linspace(0.05, 0.90, 86):
        preds = (y_prob >= t).astype(np.int64)
        score = f1_score(y_true, preds, average="macro", zero_division=0)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return best_t


def evaluate_model(name: str, y_val: np.ndarray, val_probs: np.ndarray) -> Dict:
    default_m = compute_metrics(y_val, val_probs, threshold=0.50)
    best_t = find_best_f1_threshold(y_val, val_probs)
    tuned_m = compute_metrics(y_val, val_probs, threshold=best_t)
    print(f"\n--- {name} (Validation Set) ---")
    print(
        f"  PR-AUC: {default_m['pr_auc']:.4f} | ROC-AUC: {default_m['roc_auc']:.4f}"
    )
    print(
        f"  @0.50 -> Macro-F1: {default_m['macro_f1']:.4f} | "
        f"Pos P/R: {default_m['pos_precision']:.4f}/{default_m['pos_recall']:.4f} | "
        f"CM: {default_m['confusion_matrix']}"
    )
    print(
        f"  @{tuned_m['threshold']:.2f} (val-tuned) -> Macro-F1: {tuned_m['macro_f1']:.4f} | "
        f"Pos P/R: {tuned_m['pos_precision']:.4f}/{tuned_m['pos_recall']:.4f} | "
        f"CM: {tuned_m['confusion_matrix']}"
    )
    return {"default_0.50": default_m, "val_tuned_macro_f1": tuned_m}


def plot_pr_curves(y_val: np.ndarray, model_probs: Dict[str, np.ndarray], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    baseline = float(y_val.mean())
    for label, probs in model_probs.items():
        precision, recall, _ = precision_recall_curve(y_val, probs)
        ap = average_precision_score(y_val, probs)
        plt.plot(recall, precision, label=f"{label} (PR-AUC = {ap:.4f})")
    plt.axhline(baseline, linestyle="--", color="gray", label=f"No-skill baseline ({baseline:.4f})")
    plt.xlabel("Recall (Sensitivity for <30 Readmission)")
    plt.ylabel("Precision")
    plt.title("Validation Precision-Recall Curves")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nSaved PR curve plot to {out_path}")