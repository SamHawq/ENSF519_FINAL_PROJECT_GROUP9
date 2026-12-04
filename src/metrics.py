"""Evaluation metrics. CG (computer-generated) is the positive class."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)


def compute_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    """Compute accuracy, precision, recall, F1, ROC-AUC and the false-flag rate for the CG class at a threshold."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        # share of genuine reviews wrongly flagged -- the cost the marketplace cares most about
        "false_flag_rate": fp / max(fp + tn, 1),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    try:
        out["roc_auc"] = roc_auc_score(y_true, prob)
    except ValueError:
        out["roc_auc"] = float("nan")
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def tune_threshold(y_true, prob) -> float:
    """Pick the decision threshold that maximises F1 on *validation* data."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    scores = [f1_score(y_true, (prob >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])
