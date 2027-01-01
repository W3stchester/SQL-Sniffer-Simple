"""Shared scoring metrics for training and hyperparameter experiments."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

RANDOM_STATE = 42
CLASSIFIER_PARAMS = dict(C=4.0, solver="liblinear", max_iter=1000, class_weight="balanced")


def timestamp_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def score_metrics(y_true, y_pred, y_score=None, metrics_list: list[str] | None = None) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    requested = set(metrics_list) if metrics_list is not None else {"accuracy", "precision", "recall", "f1"}
    out: dict[str, Any] = {}
    if "accuracy" in requested:
        out["accuracy"] = float(accuracy_score(y_true, y_pred)) * 100
    if "precision" in requested:
        out["precision"] = float(precision_score(y_true, y_pred, zero_division=0)) * 100
    if "recall" in requested:
        out["recall"] = float(recall_score(y_true, y_pred, zero_division=0)) * 100
    if "f1" in requested:
        out["f1"] = float(f1_score(y_true, y_pred, zero_division=0)) * 100
    if requested & {"roc_auc", "average_precision", "pr_auc"}:
        both = len(set(int(v) for v in y_true)) == 2
        if "roc_auc" in requested:
            out["roc_auc"] = float(roc_auc_score(y_true, y_score)) * 100 if (y_score is not None and both) else None
        for name in requested & {"average_precision", "pr_auc"}:
            out[name] = float(average_precision_score(y_true, y_score)) * 100 if (y_score is not None and both) else None
    out["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    out["samples"] = int(len(y_true))
    return out
