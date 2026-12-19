#!/usr/bin/env python
"""Generate the main result figures from saved pipeline artifacts.

All plotted values are read from real pipeline outputs (results/*.csv, *.json,
predictions .csv.gz) or recomputed from the MIT-BIH signals.  The script does
not retrain models or change any result.  Run after scripts/run_pipeline.py:

    .\\.venv\\Scripts\\python.exe scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.signal import welch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bmsp_ecg.config import (  # noqa: E402
    AAMI_CLASSES,
    DATA_DIR,
    FIGURES_DIR,
    FS,
    MODEL_CANDIDATES,
    MODEL_DISPLAY_NAMES,
    POST_R_S,
    PRE_R_S,
    RESULTS_DIR,
)
from bmsp_ecg.data import load_record, map_symbols_to_aami  # noqa: E402
from bmsp_ecg.features import FEATURE_NAMES  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 140,
    "savefig.dpi": 230,
    "savefig.bbox": "tight",
    "axes.axisbelow": True,
})

CLASS_COLORS = {
    "N": "#3B6FB6",
    "S": "#E39A35",
    "V": "#C84B5A",
    "F": "#8064A2",
    "Q": "#6C757D",
}
MODEL_SHORT = {
    "logreg": "LR",
    "random_forest": "RF",
    "hist_gradient_boosting": "HGB",
}
MODEL_COLORS = {
    "logreg": "#7EA6C9",
    "random_forest": "#E0A458",
    "hist_gradient_boosting": "#79A87E",
}
MODEL_ORDER = ["logreg", "random_forest", "hist_gradient_boosting"]
TASK_TITLE = {
    "aami5": "AAMI five-class (N/S/V/F/Q)",
    "veb_binary": "Binary VEB detection (V vs non-V)",
}


def load_json(name: str):
    with open(RESULTS_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def save(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def annotate_bar_values(ax, bars, fmt="{:.3f}", fontsize=7.8, vertical=True, pad=6):
    for b in bars:
        h = b.get_height()
        if vertical:
            ax.text(b.get_x() + b.get_width() / 2, h + pad, fmt.format(h),
                    ha="center", va="bottom", fontsize=fontsize)
        else:
            ax.text(h + pad, b.get_y() + b.get_height() / 2, fmt.format(h),
                    ha="left", va="center", fontsize=fontsize)


def fig_preprocessing_demo():
    rd = load_record("208", data_dir=DATA_DIR)
    fs = rd.fs
    t = np.arange(rd.n_samples) / fs
    t0, t1 = 23.75, 31.75
    mask = (t >= t0) & (t <= t1)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.9), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax = axes[0]
    ax.plot(t[mask], rd.signal[mask, 0], color="#9E9E9E", lw=0.8, alpha=0.85, label="Raw lead 0")
    ax.plot(t[mask], rd.filtered[mask, 0], color="#145A8A", lw=1.05, label="0.5-40 Hz filtered")
    syms = map_symbols_to_aami(rd.ann_symbols)
    for c in ["N", "V", "S", "F"]:
        idx = np.flatnonzero((syms == c) & mask[rd.ann_samples])
        if len(idx):
            ss = rd.ann_samples[idx]
            ax.scatter(t[ss], rd.filtered[ss, 0], s=25 if c == "V" else 17,
                       marker="v", color=CLASS_COLORS[c], edgecolor="white", linewidth=0.4,
                       zorder=5, label=f"AAMI {c} R peaks (n={len(idx)})")
    ax.set_xlim(t0, t1)
    ax.set_xlabel("Time in record 208 (s)")
    ax.set_ylabel("Lead 0 (MLII), amplitude (mV)")
    ax.set_title("(a) Baseline-drift removal on a real 8 s excerpt")
    ax.grid(alpha=0.18, lw=0.5)
    ax.legend(loc="lower left", ncol=2, fontsize=7.5, borderaxespad=0.2)

    ax = axes[1]
    f_raw, p_raw = welch(rd.signal[:, 0], fs=fs, nperseg=4096, noverlap=2048)
    f_flt, p_flt = welch(rd.filtered[:, 0], fs=fs, nperseg=4096, noverlap=2048)
    select = f_raw >= 0.08
    ax.semilogx(f_raw[select], 10 * np.log10(p_raw[select] + 1e-20), color="#9E9E9E", lw=0.9,
                alpha=0.9, label="Raw lead 0")
    ax.semilogx(f_flt[select], 10 * np.log10(p_flt[select] + 1e-20), color="#145A8A", lw=1.1,
                label="Filtered lead 0")
    ax.axvspan(0.5, 40, color="#D6E6F2", alpha=0.6, zorder=0, label="Pass band 0.5-40 Hz")
    for edge in (0.5, 40):
        ax.axvline(edge, color="#145A8A", lw=0.8, ls="--", alpha=0.8)
    ax.set_xlim(0.1, 100)
    ax.set_xlabel("Frequency (Hz, log scale)")
    ax.set_ylabel("PSD (dB re 1 mV$^2$/Hz)")
    ax.set_title("(b) Whole-record power spectral density, lead 0")
    ax.grid(alpha=0.18, which="both", lw=0.45)
    ax.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig_preprocessing_demo.png")


def fig_feature_distributions():
    cache = RESULTS_DIR / "cache" / "features_ds2.joblib"
    if not cache.exists():
        print("Skipping feature distributions: run run_pipeline.py first (feature cache missing)")
        return
    d = joblib.load(cache)
    X, meta = d["X"], d["meta"]
    names = list(FEATURE_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8))
    ax = axes[0]
    prem_idx = names.index("rr_prematurity")
    classes_plot = ["N", "S", "V", "F"]
    vals = [X[meta["aami"].to_numpy() == c, prem_idx] for c in classes_plot]
    bp = ax.boxplot(vals, patch_artist=True, showfliers=False, widths=0.55,
                    medianprops={"color": "#222222", "lw": 1.4},
                    whiskerprops={"color": "#555555"}, capprops={"color": "#555555"})
    for patch, c in zip(bp["boxes"], classes_plot):
        patch.set_facecolor(CLASS_COLORS[c])
        patch.set_alpha(0.75)
    for i, c in enumerate(classes_plot, 1):
        n = int((meta["aami"] == c).sum())
        med = float(np.median(vals[i - 1]))
        ax.text(i, 1.265, f"n={n:,}\nmedian={med:.2f}", ha="center", va="top", fontsize=7.4)
    ax.set_xticks(range(1, len(classes_plot) + 1), classes_plot)
    ax.set_xlabel("True AAMI class (DS2)")
    ax.set_ylabel("Pre-RR / local median RR")
    ax.set_title("(a) Pre-RR prematurity ratio by class (DS2)")
    ax.grid(axis="y", alpha=0.18, lw=0.5)
    ax.set_ylim(0.15, 1.28)

    ax = axes[1]
    shape_cols = [i for i, n in enumerate(names) if n.startswith("shape_ch0_")]
    shape_t = np.linspace(-PRE_R_S, POST_R_S, len(shape_cols))
    for c in classes_plot:
        arr = X[meta["aami"].to_numpy() == c][:, shape_cols]
        if len(arr) < 3:
            continue
        med = np.median(arr, axis=0)
        q25, q75 = np.percentile(arr, [25, 75], axis=0)
        ax.plot(shape_t, med, color=CLASS_COLORS[c], lw=1.5, label=f"{c} (n={len(arr):,})")
        ax.fill_between(shape_t, q25, q75, color=CLASS_COLORS[c], alpha=0.12, lw=0)
    ax.axvline(0, color="#333333", ls=":", lw=0.9)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xlim(-PRE_R_S, POST_R_S)
    ax.set_xlabel("Time relative to annotated R peak (s)")
    ax.set_ylabel("Peak-normalised lead 0 amplitude (a.u.)")
    ax.set_title("(b) Median peak-normalised morphology, lead 0 (DS2)")
    ax.legend(loc="upper right", fontsize=7.4, ncol=2)
    ax.grid(alpha=0.18, lw=0.5)
    fig.tight_layout()
    save(fig, "fig_feature_distributions.png")


def fig_model_comparison():
    df = pd.read_csv(RESULTS_DIR / "test_metrics_all_models.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0))
    # (a) five-class
    ax = axes[0]
    sub = df[df["task"] == "aami5"].set_index("family").loc[MODEL_ORDER]
    metrics = ["macro_f1", "balanced_accuracy", "veb_f1"]
    labels = ["Macro-F1", "Balanced accuracy", "VEB F1"]
    x = np.arange(len(metrics))
    width = 0.25
    for k, family in enumerate(MODEL_ORDER):
        vals = [float(sub.loc[family, m]) for m in metrics]
        bars = ax.bar(x + (k - 1) * width, vals, width, color=MODEL_COLORS[family],
                      label=MODEL_SHORT[family], edgecolor="white", linewidth=0.4)
        annotate_bar_values(ax, bars, fmt="{:.3f}", fontsize=7.1, pad=0.012)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("DS2 test score")
    ax.set_title("(a) AAMI five-class models on held-out DS2")
    ax.grid(axis="y", alpha=0.18, lw=0.5)
    ax.legend(ncol=3, fontsize=7.8, loc="upper left")
    # star on selected family names in x tick or title not needed; add marker via legend not.
    best = sub.index[sub["is_selected_by_cv"].astype(bool)][0]
    ax.set_xlabel(f"Selected by DS1 CV: {best.replace('_', ' ')} (see Table 4)", fontsize=8)

    # (b) binary VEB
    ax = axes[1]
    sub = df[df["task"] == "veb_binary"].set_index("family").loc[MODEL_ORDER]
    metrics = ["veb_f1", "veb_recall", "veb_precision"]
    labels = ["VEB F1", "VEB recall (Se)", "VEB precision (PPV)"]
    x = np.arange(len(metrics))
    for k, family in enumerate(MODEL_ORDER):
        vals = [float(sub.loc[family, m]) for m in metrics]
        bars = ax.bar(x + (k - 1) * width, vals, width, color=MODEL_COLORS[family],
                      label=MODEL_SHORT[family], edgecolor="white", linewidth=0.4)
        annotate_bar_values(ax, bars, fmt="{:.3f}", fontsize=7.1, pad=0.012)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("DS2 test score")
    ax.set_title("(b) Binary VEB detection models on held-out DS2")
    ax.grid(axis="y", alpha=0.18, lw=0.5)
    ax.legend(ncol=3, fontsize=7.8, loc="upper left")
    best = sub.index[sub["is_selected_by_cv"].astype(bool)][0]
    ax.set_xlabel(f"Selected by DS1 CV: {best.replace('_', ' ')} (see Table 4)", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_model_comparison.png")


def fig_confusion_matrices():
    head = load_json("headline_results.json")
    conf = load_json("confusion_matrices.json")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), gridspec_kw={"width_ratios": [1.12, 0.95]})
    # 5-class row-normalised
    ax = axes[0]
    fam = head["best_model_by_task"]["aami5"]["family"]
    labels = conf["aami5"][fam]["labels"]
    mat = np.asarray(conf["aami5"][fam]["matrix"], dtype=float)
    row_sums = mat.sum(axis=1, keepdims=True)
    norm = mat / np.maximum(row_sums, 1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            color = "white" if norm[i, j] > 0.58 else "#17202A"
            ax.text(j, i, f"{int(mat[i, j]):,}\n{100 * norm[i, j]:.1f}%", ha="center", va="center",
                    fontsize=7.6, color=color, linespacing=1.05)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted AAMI class")
    ax.set_ylabel("True AAMI class")
    mt = head["best_model_by_task"]["aami5"]["test_metrics"]
    ax.set_title(f"(a) AAMI five-class, {MODEL_SHORT[fam]} (DS2)\n"
                 f"macro-F1={mt['macro_f1']:.3f}  balanced acc={mt['balanced_accuracy']:.3f}")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)

    # binary
    ax = axes[1]
    fam = head["best_model_by_task"]["veb_binary"]["family"]
    mt = head["best_model_by_task"]["veb_binary"]["test_metrics"]
    labels = conf["veb_binary"][fam]["labels"]
    mat = np.asarray(conf["veb_binary"][fam]["matrix"], dtype=int)
    row_sums = mat.sum(axis=1, keepdims=True)
    norm = mat / np.maximum(row_sums, 1)
    ax.imshow(norm, cmap="Reds", vmin=0, vmax=1, aspect="auto")
    cell_names = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            color = "white" if norm[i, j] > 0.60 else "#17202A"
            ax.text(j, i, f"{cell_names[i][j]} = {mat[i, j]:,}\n{100 * norm[i, j]:.1f}% of row",
                    ha="center", va="center", fontsize=9.0, color=color)
    ax.set_xticks([0, 1], ["Predicted\nnon-VEB", "Predicted\nVEB"])
    ax.set_yticks([0, 1], ["True\nnon-VEB", "True VEB"])
    ax.set_title(f"(b) Binary VEB detection, {MODEL_SHORT[fam]} (DS2)\n"
                 f"F1={mt['veb_f1']:.3f}  Se={mt['veb_recall']:.3f}  PPV={mt['veb_precision']:.3f}  AUROC={mt['veb_auroc']:.3f}")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, "fig_confusion_matrices.png")


def fig_roc_pr():
    head = load_json("headline_results.json")
    fam = head["best_model_by_task"]["veb_binary"]["family"]
    df = pd.read_csv(RESULTS_DIR / "predictions_ds2_veb_binary.csv.gz")
    y = df["true_veb"].to_numpy()
    score = df["p_veb"].to_numpy()
    fpr, tpr, _ = roc_curve(y, score)
    precision, recall, _ = precision_recall_curve(y, score)
    auroc = roc_auc_score(y, score)
    auprc = average_precision_score(y, score)
    prev = float(np.mean(y))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    ax = axes[0]
    ax.plot(fpr, tpr, color="#C84B5A", lw=1.9, label=f"{MODEL_SHORT[fam]} (AUROC={auroc:.3f})")
    ax.plot([0, 1], [0, 1], color="#777777", ls="--", lw=0.9, label="Chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("(a) ROC curve, binary VEB model on DS2")
    ax.grid(alpha=0.18, lw=0.5)
    ax.legend(loc="lower right", fontsize=8)
    ax = axes[1]
    ax.plot(recall, precision, color="#3B6FB6", lw=1.9, label=f"{MODEL_SHORT[fam]} (AUPRC={auprc:.3f})")
    ax.axhline(prev, color="#777777", ls="--", lw=0.9, label=f"Prevalence={prev:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Recall (sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title("(b) Precision-recall curve, binary VEB model on DS2")
    ax.grid(alpha=0.18, lw=0.5)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_roc_pr.png")


def fig_ablation():
    df = pd.read_csv(RESULTS_DIR / "ablation_results.csv")
    views = ["rr_morph", "morph_only", "rr_only"]
    view_labels = {
        "rr_morph": "RR +\nmorphology\n(218)",
        "morph_only": "Morphology\nonly (208)",
        "rr_only": "RR only\n(10)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9))
    for ax, task, metrics, labels in [
        (axes[0], "aami5", ["macro_f1", "balanced_accuracy", "veb_f1"],
         ["Macro-F1", "Balanced acc.", "VEB F1"]),
        (axes[1], "veb_binary", ["veb_f1", "veb_recall", "veb_precision"],
         ["VEB F1", "VEB recall", "VEB precision"]),
    ]:
        sub = df[df["task"] == task].set_index("feature_view")
        x = np.arange(len(views))
        width = 0.25
        for k, m in enumerate(metrics):
            vals = [float(sub.loc[v, m]) for v in views]
            bars = ax.bar(x + (k - 1) * width, vals, width, label=labels[k],
                          color=["#3B6FB6", "#E39A35", "#79A87E"][k], edgecolor="white", linewidth=0.4)
            annotate_bar_values(ax, bars, fmt="{:.3f}", fontsize=7.0, pad=0.012)
        ax.set_xticks(x, [view_labels[v] for v in views])
        ax.set_ylim(0, 1.16)
        ax.set_ylabel("DS2 test score")
        ax.set_title(f"({chr(97 + list(['aami5', 'veb_binary']).index(task))}) Ablation: {TASK_TITLE[task]}")
        ax.grid(axis="y", alpha=0.18, lw=0.5)
        ax.legend(ncol=3, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_ablation.png")


def _beat_axis(ax, rd, sample, ylim_pad_frac=0.12):
    fs = rd.fs
    t = np.arange(rd.n_samples) / fs
    center = sample / fs
    t0, t1 = center - 0.55, center + 0.55
    mask = (t >= t0) & (t <= t1)
    ax.plot(t[mask], rd.filtered[mask, 0], color="#145A8A", lw=1.15)
    ax.axvline(center, color="#222222", lw=0.8, ls=":")
    ax.axvspan(center - PRE_R_S, center + POST_R_S, color="#F2C14E", alpha=0.16, lw=0)
    yv = rd.filtered[mask, 0]
    if len(yv):
        lo, hi = float(yv.min()), float(yv.max())
        pad = max((hi - lo) * ylim_pad_frac, 0.08)
        ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(t0, t1)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Filtered lead 0 (mV)", fontsize=8.5)
    ax.grid(alpha=0.15, lw=0.45)


def fig_error_cases():
    errors = load_json("error_analysis.json")
    aami = pd.read_csv(RESULTS_DIR / "predictions_ds2_aami5.csv.gz")
    binary = pd.read_csv(RESULTS_DIR / "predictions_ds2_veb_binary.csv.gz")
    head = load_json("headline_results.json")
    aami_fam = head["best_model_by_task"]["aami5"]["family"]
    bin_fam = head["best_model_by_task"]["veb_binary"]["family"]
    examples = errors.get("illustrative_examples", [])
    by_type = {e["type"]: e for e in examples}
    panels = [
        ("true_positive", "(a) True VEB correctly detected"),
        ("false_negative", "(b) VEB missed (false negative)"),
        ("false_positive", "(c) Non-VEB falsely flagged (false positive)"),
        ("aami_high_confidence_error", "(d) High-confidence AAMI error"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.8))
    for ax, (etype, title) in zip(axes.flat, panels):
        ex = by_type.get(etype)
        if ex is None:
            ax.axis("off")
            ax.set_title(title + " (no example available)")
            continue
        rec = str(ex["record"])
        sample = int(ex["sample"])
        rd = load_record(rec, data_dir=DATA_DIR)
        _beat_axis(ax, rd, sample)
        brow = binary[(binary["record"].astype(str) == rec) & (binary["sample"] == sample)]
        arow = aami[(aami["record"].astype(str) == rec) & (aami["sample"] == sample)]
        true_sym = str(ex.get("symbol", ""))
        true_aami = str(ex.get("aami", ""))
        pveb = float(brow["p_veb"].iloc[0]) if len(brow) else float("nan")
        pred_aami = str(arow["pred_aami"].iloc[0]) if len(arow) else ""
        line1 = f"Record {rec} · t={float(ex['time_s']):.2f} s · true: {true_sym} ({true_aami})"
        if etype == "aami_high_confidence_error":
            line2 = f"predicted AAMI: {pred_aami} (p={float(ex.get('pred_conf', 0)):.2f}); P(VEB)={pveb:.3f}"
        elif etype in ("true_positive", "false_negative", "false_positive"):
            line2 = f"binary {MODEL_SHORT[bin_fam]} P(VEB)={pveb:.3f}; predicted VEB={int(brow['pred_veb'].iloc[0]) if len(brow) else '?'}"
        else:
            line2 = f"predicted AAMI={pred_aami}"
        ax.set_title(title + "\n" + line1 + "\n" + line2, fontsize=8.8, fontweight="normal")
    fig.suptitle("Illustrative DS2 error cases (highest-confidence case of each type; shaded band = beat window)",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save(fig, "fig_error_cases.png")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig_preprocessing_demo()
    fig_feature_distributions()
    fig_model_comparison()
    fig_confusion_matrices()
    fig_roc_pr()
    fig_ablation()
    fig_error_cases()


if __name__ == "__main__":
    main()
