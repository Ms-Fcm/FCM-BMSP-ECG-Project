#!/usr/bin/env python
"""Post-hoc robustness analysis for the known 201/202 same-subject overlap.

The de Chazal DS1/DS2 split is record-disjoint, not strictly subject-disjoint:
PhysioNet notes that records 201 (DS1) and 202 (DS2) come from the same
subject.  This script quantifies that caveat in two ways:

1. Use the already trained selected models and simply omit record 202 from
   the DS2 evaluation.
2. Retrain the *same* selected family and hyperparameters after removing
   record 201 from DS1, then evaluate on DS2 without record 202.

Neither variant is used for model selection.  Output: results/sensitivity_201_202.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bmsp_ecg.config import AAMI_CLASSES, RESULTS_DIR, SEED  # noqa: E402
from bmsp_ecg.evaluation import compute_metrics, flatten_result, task_targets  # noqa: E402
from bmsp_ecg.models import fit_estimator, predict_proba_aligned  # noqa: E402


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main() -> int:
    head = json.loads((RESULTS_DIR / "headline_results.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "note": "Post-hoc sensitivity analysis only; no model or hyperparameter selection used these results.",
        "issue": "Records 201 (DS1) and 202 (DS2) are from the same subject according to PhysioNet; the standard de Chazal split is record-disjoint, not strictly subject-disjoint.",
        "variants": {},
    }
    for task in ["aami5", "veb_binary"]:
        info = head["best_model_by_task"][task]
        family = info["family"]
        params = info["params"]
        variant_results: dict[str, Any] = {}
        if task == "aami5":
            classes = list(AAMI_CLASSES)
        else:
            classes = [0, 1]
        # (1) Existing selected predictions, omit record 202 from evaluation.
        pred = pd.read_csv(RESULTS_DIR / f"predictions_ds2_{task}.csv.gz")
        keep = pred["record"].astype(str) != "202"
        y_keep = task_targets(pred.loc[keep], task)
        proba_keep = np.zeros((int(keep.sum()), len(classes)))
        prob_cols = [f"p_{c}" for c in classes] if task == "aami5" else ["p_nonveb", "p_veb"]
        for j, col in enumerate(prob_cols):
            proba_keep[:, j] = pred.loc[keep, col].to_numpy()
        res1 = compute_metrics(task, y_keep, proba_keep, classes)
        variant_results["eval_ds2_without_202_saved_model"] = {
            "n_test": int(keep.sum()),
            "n_removed": int((~keep).sum()),
            **flatten_result(res1),
            "per_class": res1["per_class"],
        }

        # (2) Strict subject-pair sensitivity: retrain without record 201 in DS1,
        #     evaluate on DS2 without record 202, same family/hyperparameters.
        ds1 = joblib.load(RESULTS_DIR / "cache" / "features_ds1.joblib")
        ds2 = joblib.load(RESULTS_DIR / "cache" / "features_ds2.joblib")
        X1, meta1 = ds1["X"], ds1["meta"]
        X2, meta2 = ds2["X"], ds2["meta"]
        m1 = meta1["record"].astype(str) != "201"
        m2 = meta2["record"].astype(str) != "202"
        y1 = task_targets(meta1.loc[m1], task)
        y2 = task_targets(meta2.loc[m2], task)
        model, fit_seconds = fit_estimator(family, params, X1[m1.to_numpy()], y1, seed=SEED)
        proba2 = predict_proba_aligned(model, X2[m2.to_numpy()], classes)
        res2 = compute_metrics(task, y2, proba2, classes)
        variant_results["retrain_ds1_without_201_eval_ds2_without_202"] = {
            "n_train": int(m1.sum()),
            "n_test": int(m2.sum()),
            "fit_seconds": float(fit_seconds),
            **flatten_result(res2),
            "per_class": res2["per_class"],
        }
        # post-hoc retained full-DS2 headline for direct comparison
        variant_results["headline_full_ds2"] = info["test_metrics"]
        out["variants"][task] = variant_results

    path = RESULTS_DIR / "sensitivity_201_202.json"
    path.write_text(json.dumps(jsonable(out), indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
