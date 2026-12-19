"""Model definitions, balanced class weighting and within-DS1 CV tuning."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import CLASS_WEIGHT_MODE, MODEL_CANDIDATES, SEED


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    family: str
    params: dict[str, Any]

    @property
    def params_json(self) -> str:
        return json.dumps(self.params, sort_keys=True)


def candidate_grid() -> list[Candidate]:
    """Flatten the pre-specified, modest hyperparameter grids per model family."""
    out: list[Candidate] = []
    for family, configs in MODEL_CANDIDATES.items():
        for i, cfg in enumerate(configs):
            out.append(Candidate(f"{family}__cfg{i + 1}", family, dict(cfg)))
    return out


def class_weight_vector(y: np.ndarray, mode: str = CLASS_WEIGHT_MODE) -> np.ndarray:
    """Per-sample class weights, normalised to mean 1.

    Modes
    -----
    none
        All weights equal 1 (no cost-sensitive learning).
    balanced
        Full inverse-frequency weights ``n / (K * n_c)``.
    sqrt_balanced
        Square-root inverse-frequency weights ``sqrt(n / (K * n_c))``.
        Extreme rare-class weights grow far more slowly (Q has only 8 DS1
        beats), while common classes still receive less weight.

    Weights are computed on the training fold only and rescaled to mean 1 so
    that regularisation and the effective learning rate remain comparable.
    """
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    n = len(y)
    if mode == "none":
        return np.ones(n, dtype=np.float64)
    if mode == "balanced":
        power = 1.0
    elif mode == "sqrt_balanced":
        power = 0.5
    else:
        raise ValueError(f"Unknown class-weight mode: {mode}")
    raw = {
        c: (n / (len(classes) * float(count))) ** power
        for c, count in zip(classes, counts)
    }
    mean_weight = sum(count * raw[c] for c, count in zip(classes, counts)) / n
    out = np.asarray([raw[v] / mean_weight for v in y], dtype=np.float64)
    if not np.isfinite(out).all() or np.any(out <= 0):
        raise ValueError("Invalid class-weight vector")
    return out


def balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    """Backward-compatible full inverse-frequency class weights (mean 1)."""
    return class_weight_vector(y, mode="balanced")


def build_estimator(family: str, params: dict[str, Any], seed: int = SEED):
    """Construct an unfitted estimator for a model family and parameter set."""
    p = dict(params)
    if family == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=float(p.get("C", 1.0)),
                class_weight=None,
                solver="lbfgs",
                max_iter=1000,
                random_state=seed,
            )),
        ])
    if family == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 300)),
            max_features=p.get("max_features", "sqrt"),
            min_samples_leaf=int(p.get("min_samples_leaf", 1)),
            n_jobs=-1,
            random_state=seed,
        )
    if family == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=float(p.get("learning_rate", 0.08)),
            max_iter=int(p.get("max_iter", 220)),
            max_leaf_nodes=int(p.get("max_leaf_nodes", 31)),
            l2_regularization=float(p.get("l2_regularization", 1.0)),
            min_samples_leaf=int(p.get("min_samples_leaf", 30)),
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=seed,
        )
    raise ValueError(f"Unknown model family: {family}")


def fit_estimator(
    family: str,
    params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = SEED,
    weight_mode: str = CLASS_WEIGHT_MODE,
):
    """Fit a model with the same mean-normalised cost-sensitive weights.

    Every family receives the same per-sample weight vector computed from the
    supplied training labels only.  This avoids inconsistencies between native
    ``class_weight`` options and makes the weighting ablation directly
    comparable across families.
    """
    model = build_estimator(family, params, seed=seed)
    start = time.perf_counter()
    sw = class_weight_vector(y_train, mode=weight_mode)
    if family == "logreg":
        model.fit(X_train, y_train, clf__sample_weight=sw)
    else:
        model.fit(X_train, y_train, sample_weight=sw)
    elapsed = time.perf_counter() - start
    return model, elapsed


def predict_proba_aligned(model, X: np.ndarray, expected_classes: list) -> np.ndarray:
    """Return probabilities with columns in ``expected_classes`` order.

    A class absent from a training fold receives probability zero.  This keeps
    scoring well-defined on tiny CV folds without changing any final model.
    """
    proba = np.asarray(model.predict_proba(X), dtype=np.float64)
    model_classes = list(model.classes_)
    out = np.zeros((X.shape[0], len(expected_classes)), dtype=np.float64)
    for j, cls in enumerate(expected_classes):
        if cls in model_classes:
            out[:, j] = proba[:, model_classes.index(cls)]
    return out
