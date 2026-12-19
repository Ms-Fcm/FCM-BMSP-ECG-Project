#!/usr/bin/env python
"""Run the complete patient-independent MIT-BIH beat-classification study.

Stages
------
1. Build transparent beat features from expert annotations (DS1 and DS2).
2. Tune three model families with 5-fold grouped CV *inside DS1 only*.
3. Retrain each selected family on all of DS1 and evaluate once on DS2.
4. Save predictions, metrics, confidence intervals, per-record results,
   an RR/morphology ablation and an OOF-threshold sensitivity analysis.

Run from the repository root:
    .\\.venv\\Scripts\\python.exe scripts/run_pipeline.py
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
import warnings
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bmsp_ecg import __version__ as PACKAGE_VERSION  # noqa: E402
from bmsp_ecg.config import (  # noqa: E402
    AAMI_CLASSES,
    ALL_RECORDS,
    BOOTSTRAP_REPLICATES,
    BANDPASS_HIGH_HZ,
    BANDPASS_LOW_HZ,
    CLASS_WEIGHT_MODE,
    CV_FOLDS,
    DATA_DIR,
    DS1_RECORDS,
    DS2_RECORDS,
    FEATURE_VIEWS,
    FILTER_ORDER,
    FS,
    MODEL_CANDIDATES,
    MODEL_DISPLAY_NAMES,
    N_WAVEFORM_POINTS,
    POST_R_S,
    PRE_R_S,
    RESULTS_DIR,
    SEED,
    TASKS,
    WEIGHT_MODES_FOR_ABLATION,
)
from bmsp_ecg.evaluation import (  # noqa: E402
    cluster_bootstrap,
    compute_metrics,
    flatten_result,
    per_record_metrics,
    task_classes,
    task_targets,
)
from bmsp_ecg.features import (  # noqa: E402
    FEATURE_NAMES,
    build_split,
    feature_view_indices,
)
from bmsp_ecg.models import (  # noqa: E402
    Candidate,
    candidate_grid,
    fit_estimator,
    predict_proba_aligned,
)

LOGGER = logging.getLogger("bmsp.pipeline")


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(jsonable(obj), f, indent=2, ensure_ascii=False)


def setup_logging(results_dir: Path) -> Path:
    log_dir = results_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "run_pipeline.log"
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    LOGGER.addHandler(fh)
    LOGGER.addHandler(sh)
    LOGGER.propagate = False
    return log_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--folds", type=int, default=CV_FOLDS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--force-features", action="store_true",
                   help="Ignore the cached feature arrays and rebuild them.")
    p.add_argument("--skip-ablation", action="store_true")
    p.add_argument("--skip-weight-analysis", action="store_true")
    return p.parse_args()


def build_or_load_features(data_dir: Path, cache_dir: Path, force: bool):
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for split, records in [("ds1", DS1_RECORDS), ("ds2", DS2_RECORDS)]:
        cache_path = cache_dir / f"features_{split}.joblib"
        if cache_path.exists() and not force:
            LOGGER.info("Loading cached features: %s", cache_path)
            cached = joblib.load(cache_path)
            X, meta, stats = cached["X"], cached["meta"], cached["stats"]
            if X.shape[1] != len(FEATURE_NAMES) or len(meta) != len(X):
                raise ValueError(f"Feature cache {cache_path} is inconsistent; use --force-features")
        else:
            t0 = time.perf_counter()
            LOGGER.info("Building features for %s (%d records)...", split.upper(), len(records))
            X, meta, stats_obj = build_split(records, data_dir=data_dir)
            stats = [asdict(s) for s in stats_obj]
            joblib.dump({"X": X, "meta": meta, "stats": stats}, cache_path, compress=3)
            LOGGER.info("Built %s in %.1f s: X=%s, classes=%s",
                        split.upper(), time.perf_counter() - t0, X.shape,
                        meta["aami"].value_counts().reindex(AAMI_CLASSES).fillna(0).astype(int).to_dict())
        out[split] = {"X": X, "meta": meta, "stats": stats}
    return out


def write_dataset_summary(features: dict, results_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    for split in ["ds1", "ds2"]:
        stats = features[split]["stats"]
        for s in stats:
            rows.append({
                "split": split.upper(),
                "record": s["record"],
                "n_samples": s["n_samples"],
                "n_leads": s["n_leads"],
                "lead_1": s["lead_names"][0],
                "lead_2": s["lead_names"][1],
                "units_1": s["lead_units"][0],
                "units_2": s["lead_units"][1],
                "n_annotation_events": s["n_annotation_events"],
                "n_unmapped_annotation_events": s["n_unmapped_annotation_events"],
                "unmapped_symbol_counts": json.dumps(s["unmapped_symbol_counts"], sort_keys=True),
                "n_mapped_beats": s["n_mapped_beats"],
                "n_included_beats": s["n_included_beats"],
                "n_boundary_beats_dropped": s["n_boundary_beats_dropped"],
                "n_window_beats_dropped": s["n_window_beats_dropped"],
                "signal_min_mv": s["signal_min_mv"],
                "signal_max_mv": s["signal_max_mv"],
                "filtered_min_mv": s["filtered_min_mv"],
                "filtered_max_mv": s["filtered_max_mv"],
                **{f"n_{c}": s["class_counts_included"][c] for c in AAMI_CLASSES},
            })
    rec_df = pd.DataFrame(rows)
    rec_df.to_csv(results_dir / "record_extraction_stats.csv", index=False)

    split_counts = []
    for split in ["ds1", "ds2"]:
        meta = features[split]["meta"]
        for c in AAMI_CLASSES:
            split_counts.append({
                "split": split.upper(),
                "class": c,
                "count": int((meta["aami"] == c).sum()),
                "proportion": float((meta["aami"] == c).mean()),
            })
    split_df = pd.DataFrame(split_counts)
    split_df.to_csv(results_dir / "pipeline_class_counts.csv", index=False)

    all_stats = features["ds1"]["stats"] + features["ds2"]["stats"]
    unmapped_counts: dict[str, int] = {}
    for s in all_stats:
        for sym, cnt in s["unmapped_symbol_counts"].items():
            unmapped_counts[sym] = unmapped_counts.get(sym, 0) + int(cnt)
    summary = {
        "dataset": "MIT-BIH Arrhythmia Database v1.0.0",
        "doi": "10.13026/C2F305",
        "fs_hz": FS,
        "bandpass_hz": [BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ],
        "filter": f"Butterworth order {FILTER_ORDER}, SOS, zero-phase sosfiltfilt",
        "beat_window_s": {"pre_r": PRE_R_S, "post_r": POST_R_S},
        "window_samples": int(round((PRE_R_S + POST_R_S) * FS)) + 1,
        "n_features": int(features["ds1"]["X"].shape[1]),
        "n_waveform_points_per_lead": N_WAVEFORM_POINTS,
        "records_total_in_database": 48,
        "records_used": len(DS1_RECORDS) + len(DS2_RECORDS),
        "records_excluded_paced": ["102", "104", "107", "217"],
        "ds1_records": DS1_RECORDS,
        "ds2_records": DS2_RECORDS,
        "n_annotated_events_44": int(sum(s["n_annotation_events"] for s in all_stats)),
        "n_unmapped_annotation_events_44": int(sum(s["n_unmapped_annotation_events"] for s in all_stats)),
        "unmapped_annotation_symbol_counts_44": unmapped_counts,
        "n_mapped_beats_44": int(sum(s["n_mapped_beats"] for s in all_stats)),
        "n_boundary_beats_dropped_44": int(sum(s["n_boundary_beats_dropped"] for s in all_stats)),
        "n_window_beats_dropped_44": int(sum(s["n_window_beats_dropped"] for s in all_stats)),
        "n_included_beats_44": int(sum(s["n_included_beats"] for s in all_stats)),
        "counts_included": {
            "DS1": {c: int((features["ds1"]["meta"]["aami"] == c).sum()) for c in AAMI_CLASSES},
            "DS2": {c: int((features["ds2"]["meta"]["aami"] == c).sum()) for c in AAMI_CLASSES},
        },
        "n_included": {"DS1": int(len(features["ds1"]["meta"])), "DS2": int(len(features["ds2"]["meta"]))},
        "leads": {
            "note": "Both annotated leads are used as channel 0/channel 1; lead types differ by record as in the MIT-BIH headers.",
            "unique_lead_pairs": sorted(set(
                f"{s['lead_names'][0]} + {s['lead_names'][1]}" for s in all_stats
            )),
        },
    }
    save_json(summary, results_dir / "dataset_pipeline_summary.json")


def make_cv_folds(meta: pd.DataFrame, n_folds: int, seed: int):
    """Assign whole records to stratified folds inside DS1 only."""
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(meta), -1, dtype=int)
    groups = meta["record"].to_numpy()
    y_strat = meta["aami"].to_numpy()
    fold_rows = []
    for f, (train_idx, val_idx) in enumerate(cv.split(np.zeros(len(meta)), y_strat, groups)):
        fold[val_idx] = f
        fold_rows.append({
            "fold": int(f),
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "val_records": ",".join(sorted(pd.unique(groups[val_idx]))),
            "val_counts": json.dumps(pd.Series(y_strat[val_idx]).value_counts().to_dict(), sort_keys=True),
        })
    if (fold < 0).any():
        raise AssertionError("Some DS1 beats were not assigned to a fold")
    if pd.DataFrame({"record": groups, "fold": fold}).groupby("record")["fold"].nunique().max() != 1:
        raise AssertionError("A record appears in multiple CV folds (leakage)")
    return fold, pd.DataFrame(fold_rows)


def cv_one_candidate(
    task: str,
    cand: Candidate,
    X: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    n_folds: int,
    seed: int,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Cross-validate one candidate inside DS1 and return fold rows and OOF proba."""
    classes = task_classes(task)
    oof_proba = np.full((len(y), len(classes)), np.nan, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for f in range(n_folds):
        tr = fold != f
        va = fold == f
        model, fit_seconds = fit_estimator(cand.family, cand.params, X[tr], y[tr], seed=seed)
        proba = predict_proba_aligned(model, X[va], classes)
        oof_proba[va] = proba
        res = compute_metrics(task, y[va], proba, classes)
        row = {
            "task": task,
            "family": cand.family,
            "candidate_id": cand.candidate_id,
            "params_json": cand.params_json,
            "fold": int(f),
            "n_train": int(tr.sum()),
            "n_val": int(va.sum()),
            "fit_seconds": float(fit_seconds),
            **flatten_result(res),
        }
        rows.append(row)
        LOGGER.info("    CV %s | %s | fold %d | n_val=%d | %s=%.4f | fit %.1fs",
                    task, cand.candidate_id, f, int(va.sum()),
                    TASKS[task]["primary_metric"], row[TASKS[task]["primary_metric"]], fit_seconds)
    if np.isnan(oof_proba).any():
        raise AssertionError(f"OOF probabilities missing for {task}/{cand.candidate_id}")
    return rows, oof_proba


def aggregate_cv(per_fold: pd.DataFrame) -> pd.DataFrame:
    numeric = [
        "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
        "veb_precision", "veb_recall", "veb_f1", "veb_specificity",
        "veb_auroc", "veb_auprc", "auroc_ovr_macro",
    ]
    keys = ["task", "family", "candidate_id", "params_json"]
    rows = []
    for key, sub in per_fold.groupby(keys, sort=False, dropna=False):
        row = dict(zip(keys, key))
        row["n_folds"] = int(sub["fold"].nunique())
        row["mean_fit_seconds"] = float(sub["fit_seconds"].mean())
        for m in numeric:
            vals = pd.to_numeric(sub[m], errors="coerce").dropna()
            row[f"{m}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def select_best_candidates(
    cv_agg: pd.DataFrame, oof_metrics: pd.DataFrame
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per task/family choose by the pre-specified pooled DS1 OOF primary metric.

    A validation fold can lack one of the rare classes (e.g. F in fold 1), so a
    plain mean of per-fold macro-F1 values would average over different class
    sets.  Pooled out-of-fold predictions keep every DS1 class and beat count
    fixed, so they are used for selection.  Mean +/- SD of per-fold metrics is
    still reported as a stability check.
    """
    selected: dict[str, dict[str, dict[str, Any]]] = {}
    for task in TASKS:
        primary = TASKS[task]["primary_metric"]
        selected[task] = {}
        for family in MODEL_CANDIDATES:
            sub = cv_agg[(cv_agg["task"] == task) & (cv_agg["family"] == family)].copy()
            if sub.empty:
                raise AssertionError(f"No CV rows for {task}/{family}")
            oof = oof_metrics[(oof_metrics["task"] == task) & (oof_metrics["family"] == family)].copy()
            if oof.empty:
                raise AssertionError(f"No OOF rows for {task}/{family}")
            sub = sub.merge(oof, on=["task", "family", "candidate_id", "params_json"],
                            validate="one_to_one")
            sub = sub.sort_values(
                [primary, f"{primary}_mean", "veb_f1", "veb_f1_mean"],
                ascending=False, kind="mergesort",
            )
            row = sub.iloc[0]
            selected[task][family] = {
                "candidate_id": row["candidate_id"],
                "params": json.loads(row["params_json"]),
                "params_json": row["params_json"],
                "selection_metric": primary,
                "selection_basis": "pooled DS1 out-of-fold predictions (5-fold grouped CV)",
                "oof_selection_value": float(row[primary]),
                "cv_mean": float(row[f"{primary}_mean"]),
                "cv_std": float(row[f"{primary}_std"]),
                "oof_macro_f1": float(row["macro_f1"]),
                "oof_veb_f1": float(row["veb_f1"]),
                "cv_veb_f1_mean": float(row["veb_f1_mean"]) if not pd.isna(row["veb_f1_mean"]) else None,
                "cv_veb_f1_std": float(row["veb_f1_std"]) if not pd.isna(row["veb_f1_std"]) else None,
                "cv_macro_f1_mean": float(row["macro_f1_mean"]),
                "cv_macro_f1_std": float(row["macro_f1_std"]),
                "cv_balanced_accuracy_mean": float(row["balanced_accuracy_mean"]),
                "cv_auroc_veb_mean": float(row["veb_auroc_mean"]) if not pd.isna(row["veb_auroc_mean"]) else None,
                "cv_accuracy_mean": float(row["accuracy_mean"]),
            }
        best_family = max(selected[task], key=lambda fam: selected[task][fam]["oof_selection_value"])
        selected[task]["_best_family"] = best_family
    return selected


def predictions_frame(meta: pd.DataFrame, proba: np.ndarray, task: str, expected_classes: list) -> pd.DataFrame:
    df = meta.copy().reset_index(drop=True)
    if task == "aami5":
        for j, c in enumerate(expected_classes):
            df[f"p_{c}"] = proba[:, j].astype(np.float64)
        pred_cls = np.asarray(expected_classes)[np.argmax(proba, axis=1)]
        df["pred_aami"] = pred_cls
        df["pred_veb"] = (pred_cls == "V").astype(int)
        df["p_veb"] = df["p_V"]
    elif task == "veb_binary":
        df["p_nonveb"] = proba[:, 0]
        df["p_veb"] = proba[:, 1]
        df["pred_veb"] = (proba[:, 1] >= 0.5).astype(int)
    else:
        raise ValueError(task)
    df["true_veb"] = (df["aami"] == "V").astype(int)
    return df


def top_confusions(result: dict[str, Any]) -> list[dict[str, Any]]:
    labels = result["confusion_matrix"]["labels"]
    mat = np.asarray(result["confusion_matrix"]["matrix"])
    out = []
    for i, true_c in enumerate(labels):
        for j, pred_c in enumerate(labels):
            if i != j and mat[i, j] > 0:
                out.append({
                    "true": str(true_c), "predicted": str(pred_c),
                    "count": int(mat[i, j]),
                    "share_of_true": float(mat[i, j] / mat[i].sum()) if mat[i].sum() else 0.0,
                })
    return sorted(out, key=lambda x: x["count"], reverse=True)


def main() -> int:
    args = parse_args()
    t_start = time.perf_counter()
    results_dir: Path = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = setup_logging(results_dir)
    args.data_dir = args.data_dir.resolve()
    cache_dir = results_dir / "cache"

    LOGGER.info("=" * 78)
    LOGGER.info("MIT-BIH inter-patient ECG pipeline")
    LOGGER.info("Data dir: %s | results dir: %s | seed=%d | folds=%d", args.data_dir, results_dir, args.seed, args.folds)
    LOGGER.info("Python %s | numpy %s | pandas %s | sklearn %s",
                platform.python_version(), np.__version__, pd.__version__, sklearn.__version__)
    LOGGER.info("Cost-sensitive learning: weight_mode=%s (mean-normalised sqrt inverse-frequency class weights)", CLASS_WEIGHT_MODE)
    LOGGER.info("Log file: %s", log_path)
    if not args.data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.data_dir}. Run scripts/download_data.py first.")

    features = build_or_load_features(args.data_dir, cache_dir, args.force_features)
    X1, meta1 = features["ds1"]["X"], features["ds1"]["meta"]
    X2, meta2 = features["ds2"]["X"], features["ds2"]["meta"]
    if X1.shape[1] != X2.shape[1]:
        raise AssertionError("DS1/DS2 feature dimension mismatch")
    if set(meta1["record"]) & set(meta2["record"]):
        raise AssertionError("Record overlap between DS1 and DS2")
    LOGGER.info("DS1: X=%s, class counts=%s", X1.shape, meta1["aami"].value_counts().to_dict())
    LOGGER.info("DS2: X=%s, class counts=%s", X2.shape, meta2["aami"].value_counts().to_dict())
    write_dataset_summary(features, results_dir)

    # Save the full protocol configuration alongside the results.
    config_snapshot = {
        "package_version": PACKAGE_VERSION,
        "seed": args.seed,
        "cv_folds": args.folds,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "data_dir": str(args.data_dir),
        "feature_names": FEATURE_NAMES,
        "dataset_summary": json.loads((results_dir / "dataset_pipeline_summary.json").read_text(encoding="utf-8")),
        "model_candidates": {k: v for k, v in MODEL_CANDIDATES.items()},
        "tasks": TASKS,
        "feature_views": list(FEATURE_VIEWS),
        "fixed_threshold_binary": 0.5,
        "class_weight_mode": CLASS_WEIGHT_MODE,
        "class_weight_definition": "sqrt(n/(K*n_c)) per-sample weights, mean-normalised to 1, computed from the training fold only",
        "weight_modes_for_ablation": list(WEIGHT_MODES_FOR_ABLATION),
    }
    save_json(config_snapshot, results_dir / "pipeline_config.json")
    save_json({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "package_versions": {
            "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
            "scipy": __import__("scipy").__version__, "wfdb": __import__("wfdb").__version__,
            "matplotlib": __import__("matplotlib").__version__,
        },
        "command": " ".join(sys.argv),
        "seed": args.seed,
        "cv_folds": args.folds,
    }, results_dir / "run_metadata.json")

    # ------------------------------------------------------------------
    # Within-DS1 folds
    # ------------------------------------------------------------------
    fold, fold_summary = make_cv_folds(meta1, args.folds, args.seed)
    fold_summary.to_csv(results_dir / "cv_folds_summary.csv", index=False)
    fold_map = pd.DataFrame({"record": meta1["record"].to_numpy(), "fold": fold})
    if fold_map.groupby("record")["fold"].nunique().max() != 1:
        raise AssertionError("Fold leakage check failed")
    fold_map.drop_duplicates().sort_values(["fold", "record"]).to_csv(
        results_dir / "cv_record_folds.csv", index=False
    )
    LOGGER.info("Grouped CV folds (DS1 only):")
    for _, r in fold_summary.iterrows():
        LOGGER.info("  fold %d: val_records=%s", int(r["fold"]), r["val_records"])

    # ------------------------------------------------------------------
    # CV tuning
    # ------------------------------------------------------------------
    grid = candidate_grid()
    per_fold_rows: list[dict[str, Any]] = []
    oof_candidate_rows: list[dict[str, Any]] = []
    oof_store: dict[tuple[str, str], np.ndarray] = {}
    t_cv = time.perf_counter()
    for task in TASKS:
        y1 = task_targets(meta1, task)
        LOGGER.info("-" * 70)
        LOGGER.info("CV tuning: %s (%s) | %d candidates x %d folds",
                    task, TASKS[task]["description"], len(grid), args.folds)
        for ci, cand in enumerate(grid, 1):
            LOGGER.info("  [%d/%d] %s %s", ci, len(grid), cand.candidate_id, cand.params_json)
            rows, oof = cv_one_candidate(task, cand, X1, y1, fold, args.folds, args.seed)
            per_fold_rows.extend(rows)
            oof_store[(task, cand.candidate_id)] = oof
            oof_res = compute_metrics(task, y1, oof, task_classes(task))
            oof_candidate_rows.append({
                "task": task, "family": cand.family,
                "candidate_id": cand.candidate_id, "params_json": cand.params_json,
                **flatten_result(oof_res),
            })
    cv_per_fold = pd.DataFrame(per_fold_rows)
    cv_per_fold.to_csv(results_dir / "cv_per_fold.csv", index=False)
    cv_agg = aggregate_cv(cv_per_fold)
    cv_agg.to_csv(results_dir / "cv_results.csv", index=False)
    cv_oof = pd.DataFrame(oof_candidate_rows)
    cv_oof.to_csv(results_dir / "cv_oof_results.csv", index=False)
    LOGGER.info("CV tuning finished in %.1f min", (time.perf_counter() - t_cv) / 60.0)

    selected = select_best_candidates(cv_agg, cv_oof)
    save_json(selected, results_dir / "tuning_summary.json")
    for task in TASKS:
        for family in MODEL_CANDIDATES:
            info = selected[task][family]
            LOGGER.info("SELECTED %s | %s | %s %s | OOF %s=%.4f | fold mean %.4f +/- %.4f",
                        task, family, info["candidate_id"], info["params"],
                        info["selection_metric"], info["oof_selection_value"],
                        info["cv_mean"], info["cv_std"])
        LOGGER.info("BEST FAMILY (by DS1 CV only) for %s: %s", task, selected[task]["_best_family"])

    # Save OOF predictions of the family selected by CV for each task.
    oof_metric_rows = []
    for task in TASKS:
        classes = task_classes(task)
        y1 = task_targets(meta1, task)
        fam = selected[task]["_best_family"]
        cand_id = selected[task][fam]["candidate_id"]
        oof = oof_store[(task, cand_id)]
        oof_df = predictions_frame(meta1, oof, task, classes)
        oof_df["fold"] = fold
        oof_df.to_csv(results_dir / f"oof_predictions_ds1_{task}.csv.gz", index=False, compression="gzip")
        res = compute_metrics(task, y1, oof, classes)
        row = {"task": task, "model": fam, "candidate_id": cand_id, "evaluation": "DS1_oof_pooled", **flatten_result(res)}
        oof_metric_rows.append(row)
        save_json(res, results_dir / f"oof_metrics_{task}.json")
        LOGGER.info("DS1 OOF pooled metrics %s [%s]: macro_f1=%.4f veb_f1=%.4f",
                    task, fam, res.get("macro_f1", float("nan")), res.get("veb_f1", float("nan")))
    pd.DataFrame(oof_metric_rows).to_csv(results_dir / "oof_metrics.csv", index=False)

    # ------------------------------------------------------------------
    # Retrain each model family's selected config on all of DS1; test once on DS2
    # ------------------------------------------------------------------
    test_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    confusion_store: dict[str, Any] = {}
    fit_rows: list[dict[str, Any]] = []
    best_predictions: dict[str, pd.DataFrame] = {}
    best_results: dict[str, dict[str, Any]] = {}

    for task in TASKS:
        classes = task_classes(task)
        y1 = task_targets(meta1, task)
        y2 = task_targets(meta2, task)
        LOGGER.info("=" * 70)
        LOGGER.info("Final training/evaluation: %s", task)
        for family in MODEL_CANDIDATES:
            info = selected[task][family]
            model, fit_seconds = fit_estimator(family, info["params"], X1, y1, seed=args.seed)
            proba2 = predict_proba_aligned(model, X2, classes)
            res = compute_metrics(task, y2, proba2, classes)
            row = {
                "task": task, "family": family, "model_name": MODEL_DISPLAY_NAMES[family],
                "candidate_id": info["candidate_id"], "params_json": info["params_json"],
                "selection_metric": info["selection_metric"],
                "selection_basis": info["selection_basis"],
                "oof_selection_value": info["oof_selection_value"],
                "cv_mean": info["cv_mean"],
                "cv_std": info["cv_std"],
                "oof_macro_f1": info["oof_macro_f1"],
                "oof_veb_f1": info["oof_veb_f1"],
                "is_selected_by_cv": bool(family == selected[task]["_best_family"]),
                "final_fit_seconds": float(fit_seconds),
                **flatten_result(res),
            }
            test_rows.append(row)
            fit_rows.append({"task": task, "family": family, "fit_seconds": float(fit_seconds)})
            confusion_store.setdefault(task, {})[family] = res["confusion_matrix"]
            for pc in res["per_class"]:
                per_class_rows.append({
                    "task": task, "family": family, "model_name": MODEL_DISPLAY_NAMES[family],
                    "class": pc["class"], "support": pc["support"],
                    "precision": pc["precision"], "recall": pc["recall"],
                    "f1": pc["f1"], "auroc_ovr": pc["auroc_ovr"],
                })
            LOGGER.info(
                "TEST %s | %s | acc=%.4f bal_acc=%.4f macro_f1=%.4f VEB P/R/F1=%.4f/%.4f/%.4f AUROC=%.4f",
                task, family, res["accuracy"], res["balanced_accuracy"], res["macro_f1"],
                res["veb_precision"], res["veb_recall"], res["veb_f1"],
                res["veb_auroc"] if res.get("veb_auroc") is not None else float("nan"),
            )
            if family == selected[task]["_best_family"]:
                df = predictions_frame(meta2, proba2, task, classes)
                df.to_csv(results_dir / f"predictions_ds2_{task}.csv.gz", index=False, compression="gzip")
                best_predictions[task] = df
                best_results[task] = res
                save_json(res, results_dir / f"test_metrics_{task}_best.json")
                per_record_metrics(task, y2, proba2, meta2["record"].to_numpy()).to_csv(
                    results_dir / f"per_record_metrics_{task}.csv", index=False
                )
                boot = cluster_bootstrap(task, y2, proba2, meta2["record"].to_numpy(),
                                         n_boot=BOOTSTRAP_REPLICATES, seed=args.seed)
                save_json(boot, results_dir / f"bootstrap_ci_{task}.json")
                LOGGER.info("  Bootstrap CI %s: %s", task,
                            {k: (round(v["ci95_low"], 4), round(v["ci95_high"], 4))
                             for k, v in boot["metrics"].items() if v["ci95_low"] is not None})

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(results_dir / "test_metrics_all_models.csv", index=False)
    save_json(test_rows, results_dir / "test_metrics_all_models.json")
    pd.DataFrame(per_class_rows).to_csv(results_dir / "per_class_metrics_all_models.csv", index=False)
    save_json(confusion_store, results_dir / "confusion_matrices.json")
    pd.DataFrame(fit_rows).to_csv(results_dir / "final_fit_times.csv", index=False)

    # Combined per-record metrics for the selected model of each task.
    per_rec_frames = []
    for task in TASKS:
        p = results_dir / f"per_record_metrics_{task}.csv"
        if p.exists():
            per_rec_frames.append(pd.read_csv(p))
    if per_rec_frames:
        pd.concat(per_rec_frames, ignore_index=True).to_csv(results_dir / "per_record_metrics.csv", index=False)

    # ------------------------------------------------------------------
    # Pre-specified feature-view ablation (same selected model/hyperparams)
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Class-weight sensitivity inside DS1 CV (selected family/params only)
    # ------------------------------------------------------------------
    if not args.skip_weight_analysis:
        LOGGER.info("=" * 70)
        LOGGER.info("Class-weight sensitivity analysis inside DS1 CV (selected family/params, no retuning)")
        weight_rows: list[dict[str, Any]] = []
        for task in TASKS:
            classes = task_classes(task)
            y1 = task_targets(meta1, task)
            fam = selected[task]["_best_family"]
            params = selected[task][fam]["params"]
            for mode in WEIGHT_MODES_FOR_ABLATION:
                for f in range(args.folds):
                    tr = fold != f
                    va = fold == f
                    model, fit_seconds = fit_estimator(
                        fam, params, X1[tr], y1[tr], seed=args.seed, weight_mode=mode
                    )
                    proba = predict_proba_aligned(model, X1[va], classes)
                    res = compute_metrics(task, y1[va], proba, classes)
                    weight_rows.append({
                        "task": task, "family": fam, "weight_mode": mode, "fold": int(f),
                        "fit_seconds": float(fit_seconds), **flatten_result(res),
                    })
                    LOGGER.info("WEIGHT %s | %s | %-14s | fold %d | macro_f1=%.4f | VEB_F1=%.4f",
                                task, fam, mode, f, res["macro_f1"], res["veb_f1"])
        weight_df = pd.DataFrame(weight_rows)
        weight_df.to_csv(results_dir / "class_weight_cv_per_fold.csv", index=False)
        agg_rows = []
        for (task, family, mode), sub in weight_df.groupby(["task", "family", "weight_mode"], sort=False):
            row: dict[str, Any] = {"task": task, "family": family, "weight_mode": mode, "n_folds": int(len(sub))}
            for metric in ["accuracy", "balanced_accuracy", "macro_f1", "veb_precision", "veb_recall", "veb_f1"]:
                row[f"{metric}_mean"] = float(sub[metric].mean())
                row[f"{metric}_std"] = float(sub[metric].std(ddof=1))
            agg_rows.append(row)
        pd.DataFrame(agg_rows).to_csv(results_dir / "class_weight_cv_results.csv", index=False)
    else:
        LOGGER.info("Class-weight sensitivity analysis skipped by flag")

    ablation_rows: list[dict[str, Any]] = []
    if not args.skip_ablation:
        LOGGER.info("=" * 70)
        LOGGER.info("Feature-view ablation (same selected family/hyperparameters per task; no re-tuning)")
        for task in TASKS:
            classes = task_classes(task)
            y1 = task_targets(meta1, task)
            y2 = task_targets(meta2, task)
            fam = selected[task]["_best_family"]
            info = selected[task][fam]
            for view in FEATURE_VIEWS:
                cols = feature_view_indices(view)
                model, fit_seconds = fit_estimator(fam, info["params"], X1[:, cols], y1, seed=args.seed)
                proba2 = predict_proba_aligned(model, X2[:, cols], classes)
                res = compute_metrics(task, y2, proba2, classes)
                row = {
                    "task": task, "feature_view": view, "n_features": int(len(cols)),
                    "family": fam, "candidate_id": info["candidate_id"],
                    "params_json": info["params_json"], "fit_seconds": float(fit_seconds),
                    **flatten_result(res),
                }
                ablation_rows.append(row)
                LOGGER.info("ABLATION %s | %-10s | n_feat=%3d | macro_f1=%.4f | VEB F1=%.4f | VEB recall=%.4f | AUROC=%.4f",
                            task, view, len(cols), res["macro_f1"], res["veb_f1"],
                            res["veb_recall"], res["veb_auroc"] if res.get("veb_auroc") is not None else float("nan"))
        pd.DataFrame(ablation_rows).to_csv(results_dir / "ablation_results.csv", index=False)
    else:
        LOGGER.info("Ablation skipped by flag")

    # ------------------------------------------------------------------
    # OOF-threshold sensitivity for the binary VEB model (secondary analysis)
    # ------------------------------------------------------------------
    threshold_info: dict[str, Any] = {}
    if "veb_binary" in best_predictions:
        oof_df = pd.read_csv(results_dir / "oof_predictions_ds1_veb_binary.csv.gz")
        thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
        grid_rows = []
        for th in thresholds:
            pred = (oof_df["p_veb"].to_numpy() >= th).astype(int)
            y = oof_df["true_veb"].to_numpy()
            tp = int(((pred == 1) & (y == 1)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            fn = int(((pred == 0) & (y == 1)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            grid_rows.append({"threshold": float(th), "precision": prec, "recall": rec, "f1": f1,
                              "tp": tp, "fp": fp, "fn": fn})
        th_df = pd.DataFrame(grid_rows)
        best_row = th_df.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
        best_th = float(best_row["threshold"])
        y2 = task_targets(meta2, "veb_binary")
        prob2 = best_predictions["veb_binary"]["p_veb"].to_numpy()
        res_th = compute_metrics("veb_binary", y2, np.column_stack([1 - prob2, prob2]), [0, 1], threshold=best_th)
        threshold_info = {
            "note": "Secondary sensitivity analysis only. Threshold chosen to maximise F1 on DS1 OOF predictions and then evaluated once on DS2; headline binary results use the pre-specified 0.5 threshold.",
            "best_oof_threshold": best_th,
            "oof_metrics_at_best_threshold": {k: float(best_row[k]) for k in ["precision", "recall", "f1"]},
            "ds2_metrics_at_oof_threshold": flatten_result(res_th),
            "default_threshold_ds2": {
                "threshold": 0.5,
                "veb_precision": float(best_results["veb_binary"]["veb_precision"]),
                "veb_recall": float(best_results["veb_binary"]["veb_recall"]),
                "veb_f1": float(best_results["veb_binary"]["veb_f1"]),
            },
        }
        th_df.to_csv(results_dir / "threshold_analysis_oof_grid.csv", index=False)
        save_json(threshold_info, results_dir / "threshold_analysis.json")
        LOGGER.info("OOF-threshold sensitivity: best OOF threshold=%.2f, DS2 F1=%.4f vs fixed-0.5 F1=%.4f",
                    best_th, res_th["veb_f1"], best_results["veb_binary"]["veb_f1"])

    # ------------------------------------------------------------------
    # Compact headline summary + simple structured error analysis
    # ------------------------------------------------------------------
    headline: dict[str, Any] = {
        "n_ds1": int(len(meta1)), "n_ds2": int(len(meta2)),
        "counts_ds1": {c: int((meta1["aami"] == c).sum()) for c in AAMI_CLASSES},
        "counts_ds2": {c: int((meta2["aami"] == c).sum()) for c in AAMI_CLASSES},
        "best_model_by_task": {},
    }
    for task in TASKS:
        fam = selected[task]["_best_family"]
        rule = next(r for r in test_rows if r["task"] == task and r["family"] == fam)
        headline["best_model_by_task"][task] = {
            "family": fam,
            "model_name": MODEL_DISPLAY_NAMES[fam],
            "candidate_id": rule["candidate_id"],
            "params": json.loads(rule["params_json"]),
            "selection_rule": f"highest pooled out-of-fold {TASKS[task]['primary_metric']} across the 5 grouped CV folds within DS1",
            "selection_metric": rule["selection_metric"],
            "oof_selection_value": rule["oof_selection_value"],
            "cv_mean": rule["cv_mean"],
            "cv_std": rule["cv_std"],
            "oof_macro_f1": rule["oof_macro_f1"],
            "oof_veb_f1": rule["oof_veb_f1"],
            "test_metrics": flatten_result(best_results[task]),
            "test_per_class": best_results[task]["per_class"],
        }
    save_json(headline, results_dir / "headline_results.json")

    errors: dict[str, Any] = {}
    errors["aami5_top_confusions"] = top_confusions(best_results["aami5"])[:15]
    df_bin = best_predictions["veb_binary"]
    fn_rows = df_bin[(df_bin["true_veb"] == 1) & (df_bin["pred_veb"] == 0)]
    fp_rows = df_bin[(df_bin["true_veb"] == 0) & (df_bin["pred_veb"] == 1)]
    tp_rows = df_bin[(df_bin["true_veb"] == 1) & (df_bin["pred_veb"] == 1)]
    errors["binary_errors"] = {
        "fn_count": int(len(fn_rows)), "fp_count": int(len(fp_rows)), "tp_count": int(len(tp_rows)),
        "fn_true_symbol_counts": fn_rows["symbol"].value_counts().to_dict(),
        "fp_true_aami_counts": fp_rows["aami"].value_counts().to_dict(),
        "fn_by_record": fn_rows.groupby("record").size().sort_values(ascending=False).to_dict(),
        "fp_by_record": fp_rows.groupby("record").size().sort_values(ascending=False).to_dict(),
    }
    # Deterministic illustrative error cases: highest-confidence error on each side.
    examples = []
    if len(fn_rows):
        r = fn_rows.sort_values(["p_veb", "record", "sample"], ascending=[False, True, True]).iloc[0]
        examples.append({"type": "false_negative", **r[["record", "sample", "ann_index", "symbol", "aami", "time_s"]].to_dict(),
                         "p_veb": float(r["p_veb"]), "pred_veb": int(r["pred_veb"])})
    if len(fp_rows):
        r = fp_rows.sort_values(["p_veb", "record", "sample"], ascending=[False, True, True]).iloc[0]
        examples.append({"type": "false_positive", **r[["record", "sample", "ann_index", "symbol", "aami", "time_s"]].to_dict(),
                         "p_veb": float(r["p_veb"]), "pred_veb": int(r["pred_veb"])})
    if len(tp_rows):
        r = tp_rows.sort_values(["p_veb", "record", "sample"], ascending=[False, True, True]).iloc[0]
        examples.append({"type": "true_positive", **r[["record", "sample", "ann_index", "symbol", "aami", "time_s"]].to_dict(),
                         "p_veb": float(r["p_veb"]), "pred_veb": int(r["pred_veb"])})
    df_aami = best_predictions["aami5"]
    wrong_aami = df_aami[df_aami["aami"] != df_aami["pred_aami"]].copy()
    if len(wrong_aami):
        pcols = [f"p_{c}" for c in AAMI_CLASSES]
        wrong_aami["pred_conf"] = wrong_aami[pcols].max(axis=1)
        r = wrong_aami.sort_values(["pred_conf", "record", "sample"], ascending=[False, True, True]).iloc[0]
        examples.append({
            "type": "aami_high_confidence_error",
            **r[["record", "sample", "ann_index", "symbol", "aami", "time_s"]].to_dict(),
            "pred_aami": str(r["pred_aami"]), "p_veb": float(r["p_veb"]),
            "pred_conf": float(r["pred_conf"]),
        })
    errors["illustrative_examples"] = examples
    errors["aami_erroneous_true_class_counts"] = wrong_aami["aami"].value_counts().to_dict()
    errors["aami_erroneous_pred_class_counts"] = wrong_aami["pred_aami"].value_counts().to_dict()
    save_json(errors, results_dir / "error_analysis.json")
    LOGGER.info("Total pipeline wall time: %.1f min", (time.perf_counter() - t_start) / 60.0)
    LOGGER.info("Artifacts written to %s", results_dir)
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    raise SystemExit(main())
