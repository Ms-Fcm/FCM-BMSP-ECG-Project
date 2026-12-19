"""Central configuration for the MIT-BIH inter-patient ECG study.

Nothing in this module is estimated from the test set.  The record split is
the widely used de Chazal et al. (2004) DS1/DS2 protocol; the four paced
records (102, 104, 107, 217) are excluded from supervised beat classification.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "mitdb"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
REPORTS_DIR = ROOT / "reports"
DELIVERABLES_DIR = ROOT / "deliverables"

SEED = 42
FS = 360
EXPECTED_RECORD_SECONDS = 30 * 60
BANDPASS_LOW_HZ = 0.5
BANDPASS_HIGH_HZ = 40.0
FILTER_ORDER = 4

# Fixed beat window relative to the expert R-peak annotation.
PRE_R_S = 0.25
POST_R_S = 0.45
PRE_SAMPLES = int(round(PRE_R_S * FS))    # 90 samples
POST_SAMPLES = int(round(POST_R_S * FS))  # 162 samples
WINDOW_SAMPLES = PRE_SAMPLES + POST_SAMPLES + 1  # 253 samples
QRS_PRE_S = 0.08
QRS_POST_S = 0.10
N_WAVEFORM_POINTS = 48

# AAMI EC57-style five-class grouping used by de Chazal et al. (2004).
AAMI_CLASSES = ["N", "S", "V", "F", "Q"]
AAMI_TO_IDX = {c: i for i, c in enumerate(AAMI_CLASSES)}
AAMI_SYMBOL_TO_CLASS = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
POSITIVE_CLASS = "V"  # VEB / PVC detection positive class

# de Chazal et al. (2004), IEEE Trans. Biomed. Eng. 51(7):1196-1206.
DS1_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
    "223", "230",
]
DS2_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
    "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
    "233", "234",
]
PACED_RECORDS_EXCLUDED = ["102", "104", "107", "217"]
ALL_RECORDS = [f"{i:03d}" for i in range(100, 235) if f"{i:03d}" in
               set(DS1_RECORDS + DS2_RECORDS + PACED_RECORDS_EXCLUDED)]

CV_FOLDS = 5
BOOTSTRAP_REPLICATES = 1000

# Cost-sensitive learning.  In a DS1-only pilot, full inverse-frequency weights
# over-weighted the extremely rare Q class (8 training beats) and reduced
# validation F1.  Square-root inverse-frequency weights, normalised to mean 1,
# retain imbalance awareness without letting a handful of beats dominate the
# loss.  A DS1-CV weighting ablation reports "none", "sqrt_balanced" and
# "balanced" for the selected model as a sensitivity analysis.
CLASS_WEIGHT_MODE = "sqrt_balanced"
WEIGHT_MODES_FOR_ABLATION = ("none", "sqrt_balanced", "balanced")

# Feature views used in the pre-specified ablation.
FEATURE_VIEWS = ("rr_morph", "morph_only", "rr_only")

TASKS = {
    "aami5": {
        "description": "Five-class AAMI beat classification (N/S/V/F/Q)",
        "primary_metric": "macro_f1",
    },
    "veb_binary": {
        "description": "Binary ventricular ectopic beat detection (V vs non-V)",
        "primary_metric": "veb_f1",
    },
}

# Hyperparameter candidates. Model selection uses only grouped CV within DS1.
MODEL_CANDIDATES = {
    "logreg": [
        {"C": 0.03},
        {"C": 0.1},
        {"C": 0.3},
        {"C": 1.0},
    ],
    "random_forest": [
        {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 1},
        {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 3},
        {"n_estimators": 300, "max_features": 0.2, "min_samples_leaf": 1},
    ],
    "hist_gradient_boosting": [
        {"learning_rate": 0.08, "max_iter": 220, "max_leaf_nodes": 31,
         "l2_regularization": 1.0, "min_samples_leaf": 30},
        {"learning_rate": 0.05, "max_iter": 350, "max_leaf_nodes": 31,
         "l2_regularization": 1.0, "min_samples_leaf": 30},
        {"learning_rate": 0.08, "max_iter": 220, "max_leaf_nodes": 63,
         "l2_regularization": 2.0, "min_samples_leaf": 20},
    ],
}

MODEL_DISPLAY_NAMES = {
    "logreg": "Class-weighted logistic regression",
    "random_forest": "Class-weighted random forest",
    "hist_gradient_boosting": "Class-weighted histogram gradient boosting",
}
