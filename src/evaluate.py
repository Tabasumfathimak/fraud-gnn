"""
Shared evaluation utilities. Fraud datasets are heavily imbalanced, so
accuracy is intentionally NOT the headline metric here -- see the
README for why.
"""

import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, classification_report,
)


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)

    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    # ROC-AUC / PR-AUC require both classes present in y_true
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        metrics["pr_auc"] = average_precision_score(y_true, y_proba)
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    return metrics


def print_report(name: str, y_true, y_pred, y_proba):
    m = compute_metrics(y_true, y_pred, y_proba)
    print(f"\n=== {name} ===")
    print(f"Precision: {m['precision']:.4f}  Recall: {m['recall']:.4f}  "
          f"F1: {m['f1']:.4f}  ROC-AUC: {m['roc_auc']:.4f}  PR-AUC: {m['pr_auc']:.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_true, y_pred))
    return m


def results_table(results: dict) -> str:
    """results: {model_name: metrics_dict}. Returns a markdown table string."""
    lines = ["| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
             "|---|---|---|---|---|---|"]
    for name, m in results.items():
        lines.append(
            f"| {name} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
            f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} |"
        )
    return "\n".join(lines)
