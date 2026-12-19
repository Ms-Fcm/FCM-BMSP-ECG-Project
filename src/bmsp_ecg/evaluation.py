"""Metric computation, per-class tables, cluster bootstrap confidence intervals."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
)

from .config import AAMI_CLASSES, BOOTSTRAP_REPLICATES, POSITIVE_CLASS, SEED


def task_classes(task: str) -> list:
    if task == "aami5":
        return list(AAMI_CLASSES)
    if task == "veb_binary":
        return [0, 1]
    raise ValueError(f"Unknown task: {task}")


def task_targets(meta: pd.DataFrame, task: str) -> np.ndarray:
    if task == "aami5":
        return meta["aami"].to_numpy()
    if task == "veb_binary":
        return (meta["aami"].to_numpy() == POSITIVE_CLASS).astype(int)
    raise ValueError(f"Unknown task: {task}")


def _safe_auroc(y_true: np.ndarray, score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(roc_auc_score(y_true, score))
    except ValueError:
        return None


def compute_metrics(
    task: str,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: list | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute threshold-based and threshold-free metrics for one task.

    Macro-F1 is computed over classes that actually occur in ``y_true`` (all
    five AAMI classes on DS2).  The VEB metrics use class V as positive.
    """
    classes = list(task_classes(task) if classes is None else classes)
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=np.float64)
    present = [c for c in classes if np.any(y_true == c)]
    n = len(y_true)

    if task == "veb_binary":
        score = y_proba[:, classes.index(1)]
        pred = (score >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        per_class = _per_class_rows(y_true, pred, classes, y_proba)
        out: dict[str, Any] = {
            "task": task,
            "n": int(n),
            "accuracy": float(accuracy_score(y_true, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
            "macro_f1": float(f1_score(y_true, pred, labels=[0, 1], average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, pred, labels=[0, 1], average="weighted", zero_division=0)),
            "threshold": float(threshold),
            "veb_precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            "veb_recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
            "veb_f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
            "veb_specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
            "veb_auroc": _safe_auroc(y_true, score),
            "veb_auprc": float(average_precision_score(y_true, score)) if len(np.unique(y_true)) == 2 else None,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "classes_present": [int(c) for c in present],
            "per_class": per_class,
            "confusion_matrix": {
                "labels": [0, 1],
                "matrix": confusion_matrix(y_true, pred, labels=[0, 1]).astype(int).tolist(),
            },
        }
        return out

    # Five-class AAMI classification
    pred_idx = np.argmax(y_proba, axis=1)
    pred = np.asarray(classes, dtype=object)[pred_idx]
    labels_present = present
    per_class = _per_class_rows(y_true, pred, classes, y_proba)
    v_idx = classes.index(POSITIVE_CLASS)
    y_veb = (y_true == POSITIVE_CLASS).astype(int)
    score_veb = y_proba[:, v_idx]
    auroc_each: list[float] = []
    for j, c in enumerate(classes):
        a = _safe_auroc((y_true == c).astype(int), y_proba[:, j])
        if a is not None:
            auroc_each.append(a)
    out = {
        "task": task,
        "n": int(n),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, labels=labels_present, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, labels=labels_present, average="weighted", zero_division=0)),
        "auroc_ovr_macro": float(np.mean(auroc_each)) if auroc_each else None,
        "auroc_ovr_valid_classes": int(len(auroc_each)),
        "veb_precision": float(per_class[classes.index(POSITIVE_CLASS)]["precision"]),
        "veb_recall": float(per_class[classes.index(POSITIVE_CLASS)]["recall"]),
        "veb_f1": float(per_class[classes.index(POSITIVE_CLASS)]["f1"]),
        "veb_auroc": _safe_auroc(y_veb, score_veb),
        "veb_auprc": float(average_precision_score(y_veb, score_veb)) if len(np.unique(y_veb)) == 2 else None,
        "classes_present": list(labels_present),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": classes,
            "matrix": confusion_matrix(y_true, pred, labels=classes).astype(int).tolist(),
        },
    }
    return out


def _per_class_rows(y_true, y_pred, classes, y_proba) -> list[dict[str, Any]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    rows: list[dict[str, Any]] = []
    for j, c in enumerate(classes):
        support_j = int(support[j])
        row: dict[str, Any] = {
            "class": str(c) if not isinstance(c, (int, np.integer)) else int(c),
            "support": support_j,
            "precision": float(precision[j]),
            "recall": float(recall[j]),
            "f1": float(f1[j]),
        }
        if y_proba.shape[1] == len(classes) and support_j > 0:
            y_bin = (np.asarray(y_true) == c).astype(int)
            row["auroc_ovr"] = _safe_auroc(y_bin, np.asarray(y_proba)[:, j])
        else:
            row["auroc_ovr"] = None
        rows.append(row)
    return rows


def flatten_result(result: dict[str, Any]) -> dict[str, Any]:
    """Flat scalar dictionary suitable for a one-row CSV record."""
    keep = [
        "task", "n", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
        "threshold", "veb_precision", "veb_recall", "veb_f1", "veb_specificity",
        "veb_auroc", "veb_auprc", "auroc_ovr_macro", "auroc_ovr_valid_classes",
        "tn", "fp", "fn", "tp",
    ]
    return {k: result.get(k) for k in keep if k in result}


def cluster_bootstrap(
    task: str,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    groups: np.ndarray,
    n_boot: int = BOOTSTRAP_REPLICATES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Record-cluster percentile bootstrap (resample patients/records, pool beats).

    Beats from one record are correlated, so resampling individual beats would
    understate uncertainty.  Each replicate samples records with replacement
    and recomputes the metric on the pooled beats.
    """
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    index_by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}
    classes = task_classes(task)
    fixed_present = [c for c in classes if np.any(np.asarray(y_true) == c)]
    point = compute_metrics(task, y_true, y_proba, classes)
    if task == "veb_binary":
        keys = ["veb_f1", "veb_recall", "veb_precision", "veb_auroc", "macro_f1", "balanced_accuracy"]
    else:
        keys = ["macro_f1", "balanced_accuracy", "veb_f1", "veb_recall", "veb_precision", "veb_auroc"]
    draws: dict[str, list[float]] = {k: [] for k in keys}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for b in range(n_boot):
            chosen = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            idx = np.concatenate([index_by_group[g] for g in chosen])
            yb = y_true[idx]
            pb = y_proba[idx]
            if len(np.unique(yb)) < 2:
                continue
            res = compute_metrics(task, yb, pb, classes)
            if task == "aami5":
                # Keep the estimand fixed across bootstrap resamples: a class
                # that is absent from a resample contributes F1=0 instead of
                # silently being dropped from the macro average.
                pred_b = np.asarray(classes, dtype=object)[np.argmax(pb, axis=1)]
                res["macro_f1"] = float(f1_score(
                    yb, pred_b, labels=fixed_present, average="macro", zero_division=0
                ))
                res["balanced_accuracy"] = float(recall_score(
                    yb, pred_b, labels=fixed_present, average="macro", zero_division=0
                ))
            for k in keys:
                val = res.get(k)
                if val is not None and np.isfinite(val):
                    draws[k].append(float(val))
    out: dict[str, Any] = {
        "method": "record-cluster percentile bootstrap",
        "n_boot_requested": int(n_boot),
        "n_boot_valid": int(len(next(iter(draws.values()), []))),
        "seed": int(seed),
        "metrics": {},
    }
    for k in keys:
        arr = np.asarray(draws[k], dtype=float)
        out["metrics"][k] = {
            "point": float(point[k]) if point.get(k) is not None else None,
            "ci95_low": float(np.percentile(arr, 2.5)) if len(arr) else None,
            "ci95_high": float(np.percentile(arr, 97.5)) if len(arr) else None,
            "n_valid": int(len(arr)),
        }
    return out


def per_record_metrics(
    task: str,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    records: np.ndarray,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compute the principal metric(s) separately for every record."""
    rows: list[dict[str, Any]] = []
    classes = task_classes(task)
    for rec in np.unique(records):
        mask = records == rec
        res = compute_metrics(task, y_true[mask], y_proba[mask], classes, threshold=threshold)
        rows.append({
            "task": task,
            "record": str(rec),
            "n": int(mask.sum()),
            "accuracy": res["accuracy"],
            "balanced_accuracy": res["balanced_accuracy"],
            "macro_f1": res["macro_f1"],
            "veb_precision": res.get("veb_precision"),
            "veb_recall": res.get("veb_recall"),
            "veb_f1": res.get("veb_f1"),
            "veb_auroc": res.get("veb_auroc"),
            "veb_true_count": int(((y_true[mask] == POSITIVE_CLASS) if task == "aami5" else (y_true[mask] == 1)).sum()),
            "veb_pred_count": int(((np.asarray(classes)[np.argmax(y_proba[mask], axis=1)] == POSITIVE_CLASS)
                                    if task == "aami5" else (y_proba[mask, classes.index(1)] >= threshold)).sum()),
        })
    return pd.DataFrame(rows)
