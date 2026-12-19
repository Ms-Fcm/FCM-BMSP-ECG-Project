# Inter-Patient Detection of Ventricular Ectopic Beats from MIT-BIH ECG Using RR-Interval and Morphology Features

**Biomedical Signal Processing course project · December 2026**

**Repository:** <https://github.com/Ms-Fcm/FCM-BMSP-ECG-Project>

Reproducible signal-processing and machine-learning study for **inter-patient ventricular ectopic beat (VEB / PVC) detection** and **five-class AAMI beat classification** on the MIT-BIH Arrhythmia Database v1.0.0. All numbers and figures are generated locally from the public PhysioNet data by the scripts in this repository. No result is hand-entered.

![Annotated MIT-BIH ECG excerpt with fixed beat windows](figures/eda_ecg_segmentation.png)

## Research question

> Can an interpretable, record-disjoint (inter-patient) classifier using RR-interval and two-lead ECG morphology features detect ventricular ectopic beats (V vs non-V) and classify every AAMI beat class (N/S/V/F/Q) on unseen MIT-BIH records, and how much does RR context add to morphology?

The primary endpoint is **binary VEB detection** (positive = AAMI class V; negative = all other AAMI-mapped beats N/S/F/Q). The secondary endpoint is **five-class AAMI classification** (macro-F1 and per-class metrics). Both use the standard de Chazal DS1/DS2 split: 44 non-paced records, with 22 used for development/model selection and 22 held out for the headline test evaluation. DS2 measurements are also used in pre-specified secondary analyses, but never feed back into model or threshold selection. The split is record-disjoint; see the known 201/202 same-subject caveat and the post-hoc sensitivity analysis in [Limitations](#limitations).

## Headline results (held-out DS2 evaluation)

| Endpoint | Selected model (by DS1-only grouped CV) | Principal DS2 results |
|---|---|---|
| **Binary VEB detection** (V vs non-V) | Histogram gradient boosting (`hist_gradient_boosting__cfg2`: learning_rate=0.05, max_iter=350, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0) | **VEB F1 = 0.924**, recall (Se) = 0.915, precision (PPV) = 0.935, AUROC = 0.996, AUPRC = 0.973, balanced accuracy = 0.955 |
| **Five-class AAMI** (N/S/V/F/Q) | Histogram gradient boosting (`hist_gradient_boosting__cfg1`: learning_rate=0.08, max_iter=220, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0) | **macro-F1 = 0.474**, balanced accuracy = 0.526, VEB F1 = 0.934, accuracy = 0.929 |

Dataset and split: 48 MIT-BIH records; 44 non-paced records in the protocol (4 paced records excluded: 102, 104, 107, 217). After requiring both adjacent RR intervals and the full 253-sample beat window, **DS1 = 50,977 analysed beats** and **DS2 = 49,668 analysed beats** (total 100,645; 88 boundary beats excluded from 100,733 annotated AAMI beats).

Features: 10 RR-interval features + 208 morphology features (two leads; 48 absolute samples + 48 peak-normalised samples + 8 descriptors per lead). Models compared: logistic regression, random forest and histogram gradient boosting; cost-sensitive square-root inverse-frequency weights; grouped 5-fold CV entirely inside DS1.

All model comparisons, per-class metrics, confusion matrices, record-cluster bootstrap CIs, feature-view ablation, class-weight sensitivity, OOF-threshold sensitivity, 201/202 sensitivity and illustrative error cases are in [`results/`](results/).

## Documents

The two English PDF documents are the formal course deliverables:

- [`deliverables/BMSP_Course_Design_Report.pdf`](deliverables/BMSP_Course_Design_Report.pdf) — course design report, 24 pages.
- [`deliverables/BMSP_Code_Documentation.pdf`](deliverables/BMSP_Code_Documentation.pdf) — code documentation and reproduction guide, 8 pages.

## Dataset and attribution

- **Dataset:** MIT-BIH Arrhythmia Database, version 1.0.0, PhysioNet — <https://physionet.org/content/mitdb/1.0.0/> — DOI [10.13026/C2F305](https://doi.org/10.13026/C2F305).
- **Original paper:** G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," *IEEE Eng. Med. Biol. Mag.*, 20(3):45–50, 2001, doi:10.1109/51.932724.
- **Licence:** Open Data Commons Attribution License v1.0 (ODC-By 1.0). Raw data are **not redistributed** here; `data/mitdb/` is gitignored and recreated by `scripts/download_data.py`.
- **What the download script checks:** official `RECORDS` and `SHA256SUMS.txt`; all 48 × `.dat/.hea/.atr` files; 360 Hz, 2 leads, 650,000 samples per record; 48/48 wfdb loads; 112,647 annotation markers.
- **Attribution notice:** Contains information from the MIT-BIH Arrhythmia Database v1.0.0, available at https://physionet.org/content/mitdb/1.0.0/, made available under the Open Data Commons Attribution License v1.0 (https://opendatacommons.org/licenses/by/1-0/).

## Repository structure

```text
FCM-BMSP-ECG-Project/
├── README.md                     ← this file
├── requirements.txt              ← pinned runtime dependencies
├── LICENSE                       ← MIT for code; data attribution notice
├── .gitignore
├── data/                         ← only attribution/licence notes and download receipt (raw data gitignored)
├── src/bmsp_ecg/                 ← reusable Python package
│   ├── config.py                 ← protocol, split lists, seeds, windows, grids
│   ├── data.py                   ← wfdb I/O, 0.5–40 Hz zero-phase Butterworth filter, AAMI map
│   ├── features.py               ← fixed-window beat segmentation, 10 RR + 208 morphology features
│   ├── models.py                 ← LR / RF / HGB, class weights, probability alignment
│   ├── evaluation.py             ← metrics, per-class rows, record-cluster bootstrap
│   └── rpeak.py                  ← separate exploratory Pan–Tompkins-style R-peak detector
├── scripts/
│   ├── download_data.py          ← hash-verified MIT-BIH download
│   ├── eda.py                    ← dataset/annotation/quality EDA + three EDA figures
│   ├── evaluate_rpeaks.py        ← R-peak detector evaluation against expert annotations
│   ├── run_pipeline.py           ← full DS1 CV + DS2 test + ablations (one command)
│   ├── make_figures.py           ← all main result figures
│   ├── posthoc_sensitivity.py    ← 201/202 same-subject sensitivity analysis
│   ├── reproduce_all.py          ← one-command reproduction of all analysis stages
│   └── smoke_check.py            ← fast dataset/environment sanity check
├── tests/test_pipeline.py        ← fast unit tests on synthetic signals
├── results/                      ← metrics, predictions, logs (large caches gitignored)
├── figures/                      ← all figures used in the reports
├── docs/                         ← EDA, verified references, R-peak methods, literature notes
└── deliverables/
    ├── BMSP_Course_Design_Report.pdf
    └── BMSP_Code_Documentation.pdf
```

## Requirements and installation

Tested on **Windows 11, Python 3.11.9**, 20 logical CPUs. Dependencies are pinned in [`requirements.txt`](requirements.txt): wfdb 6.3.0, numpy 2.4.6, scipy 1.17.1, pandas 3.1.2, scikit-learn 1.9.1, matplotlib 3.11.2 and joblib 1.6.0. No GPU is required.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux/macOS, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.

## One-command reproduction

Run from the repository root after installing the environment:

```powershell
.\.venv\Scripts\python.exe scripts\reproduce_all.py
```

The script runs, in order: data download/verification → smoke check → EDA → R-peak study → full DS1-CV + DS2 pipeline → figures → 201/202 sensitivity. It writes a transcript to `results/logs/reproduce_all.log`. On the reference machine the full analysis took **60.7 minutes** (20 logical CPUs, no GPU). On a dataset already downloaded, the download stage is a quick hash check.

### Step-by-step commands

```powershell
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\smoke_check.py
.\.venv\Scripts\python.exe scripts\eda.py
.\.venv\Scripts\python.exe scripts\evaluate_rpeaks.py
.\.venv\Scripts\python.exe scripts\run_pipeline.py
.\.venv\Scripts\python.exe scripts\make_figures.py
.\.venv\Scripts\python.exe scripts\posthoc_sensitivity.py
```

The two PDF reports are included in `deliverables/`. The repository does not include a PDF-generation step: the reports are fixed documents produced for this submission and describe the same results stored in `results/`.

## Reproducibility protocol

- **Split:** standard de Chazal DS1/DS2 record lists (22 non-paced records each; paced records 102, 104, 107, 217 excluded). DS1 and DS2 are record-disjoint; records 201 and 202 are from the same subject and this caveat is analysed explicitly.
- **CV and selection:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` inside DS1 only; record is the group and AAMI label is the stratification variable. Candidates are selected by pooled OOF primary metric (AAMI macro-F1; binary VEB F1). Selection uncertainty is reported (RF is slightly better on some DS2 metrics).
- **Final evaluation:** each selected family is refit on all DS1 and evaluated on DS2; DS2 is not used for model, feature, weight or threshold selection. Secondary analyses on DS2 (ablation, threshold sensitivity, 201/202 sensitivity) are labelled as such and do not feed back into selection.
- **Weighting:** square-root inverse frequency, computed from the training fold only and normalised to mean 1. The weight-mode sensitivity uses DS1 CV only.
- **Uncertainty:** record-cluster percentile bootstrap (1,000 resamples of the 22 DS2 records; seed 42).
- **Metrics:** accuracy, balanced accuracy, macro-F1, weighted F1, per-class P/R/F1 and one-vs-rest AUROC, VEB precision/recall/F1, AUROC and AUPRC. Accuracy alone is not used for conclusions because N dominates.
- **Seed and environment:** seed 42 throughout; versions are pinned; no GPU.
- **Known protocol caveats:** single database; record-level (not strictly subject-level) split; heterogeneous lead configurations; expert R peaks used by the classifier; exploratory R-peak detector was developed with all 44 records visible and is not an independent DS2 hold-out; HGB early stopping uses an internal beat-level 10% split inside each DS1 training fold (no DS2 labels); F/Q are very rare; results are retrospective and not clinical.
- **R-peak study:** separate Pan–Tompkins-style detector evaluated against expert annotations at ±150 ms one-to-one matching. It is exploratory and does not enter the classifier.
- **What was not done:** no external validation, no full ANSI/AAMI EC57 compliance claim, no clinical or medical-device claim, no deep models, no probability calibration, no patient adaptation.

## What each script does

| Script | Purpose |
|---|---|
| `scripts/download_data.py` | Idempotent, SHA-256-verified download of MIT-BIH v1.0.0; writes `data/download_receipt.json`. |
| `scripts/smoke_check.py` | Fast checks of dataset files, headers, hashes and filter sanity. |
| `scripts/eda.py` | Dataset/annotation/quality EDA; writes tables, summary JSON and three EDA figures. |
| `scripts/evaluate_rpeaks.py` | Runs the custom R-peak detector and compares with expert R peaks at ±150 ms; writes R-peak metrics, CSVs and figure. |
| `scripts/run_pipeline.py` | Main experiment: DS1 grouped CV, selection, final DS1/DS2 evaluation, bootstrap, ablation, weight and threshold sensitivity, error analysis. |
| `scripts/make_figures.py` | Replots main result figures from saved outputs; never refits models. |
| `scripts/posthoc_sensitivity.py` | 201/202 same-subject sensitivity analysis. |
| `scripts/reproduce_all.py` | Runs all analysis stages in order and logs to `results/logs/reproduce_all.log`. |

## Data and signal processing summary

- **Dataset:** 48 records, 47 subjects, 360 Hz, 2 leads, 650,000 samples per lead (30.09 min each); 24.07 record-hours (48.15 lead-hours across both channels); 109,494 AAMI-mapped beat annotations across all 48 records (3,153 non-beat annotations ignored).
- **AAMI five-class grouping:** N = N, L, R, e, j; S = A, a, J, S; V = V, E; F = F; Q = /, f, Q. All beat symbols in the 44 non-paced records map exactly; paced symbols occur only in the four excluded records.
- **Analysed counts:** DS1 N=45,824, S=943, V=3,788, F=414, Q=8; DS2 N=44,218, S=1,836, V=3,219, F=388, Q=7.
- **Eligibility:** mapped beat, previous and next mapped beat exist, fixed window inside the record. The 88 boundary beats are dropped from evaluation but remain RR context for neighbours.
- **Window:** 0.25 s before the expert R peak to 0.45 s after (253 samples at 360 Hz). Filtering is zero-phase and does not shift the window.
- **Features (218):** 10 RR features (`rr_pre_s`, `rr_post_s`, `rr_local_median_s`, `rr_prematurity`, `rr_pause_ratio`, `rr_sum_ratio`, `rr_diff_s`, `rr_pre_post_ratio`, `rr_prev_ratio`, `rr_next_ratio`); per lead 48 absolute resampled samples, 48 peak-normalised shape samples and 8 descriptors: scale, peak-to-peak, RMS, QRS peak-to-peak, QRS energy, QRS energy fraction, maximum absolute QRS slope, zero crossings. Details in `src/bmsp_ecg/features.py`.
- **Models:** class-weighted logistic regression (StandardScaler, L2, C ∈ {0.03, 0.1, 0.3, 1.0}); random forest (300 trees, max_features `sqrt` or 0.2, min_samples_leaf 1 or 3); histogram gradient boosting (3 learning-rate/leaf/regularisation candidates). Full grids are in `src/bmsp_ecg/config.py` and `results/pipeline_config.json`.

## Output map

| Path | Contents |
|---|---|
| `results/headline_results.json` | Selected model per task, selection values, DS2 metrics and per-class rows. |
| `results/test_metrics_all_models.csv` | DS2 test metrics for all three model families on both tasks. |
| `results/cv_results.csv`, `cv_oof_results.csv`, `cv_per_fold.csv` | DS1 grouped-CV mean/SD and pooled OOF results for every candidate. |
| `results/cv_record_folds.csv` | Record-to-fold map for DS1. |
| `results/predictions_ds2_*.csv.gz`, `oof_predictions_ds1_*.csv.gz` | Per-beat truth, probabilities and predictions for selected models. |
| `results/per_class_metrics_all_models.csv`, `confusion_matrices.json` | Per-class metrics and confusion matrices. |
| `results/bootstrap_ci_*.json` | Record-cluster percentile bootstrap CIs (1,000 resamples). |
| `results/ablation_results.csv` | RR+morphology vs morphology-only vs RR-only. |
| `results/class_weight_cv_results.csv` | None vs sqrt-balanced vs balanced weighting (DS1 CV). |
| `results/threshold_analysis.json` | OOF-selected threshold sensitivity (not the headline result). |
| `results/sensitivity_201_202.json` | Same-subject sensitivity variants. |
| `results/error_analysis.json` | Error counts, top confusions and deterministic illustrative examples. |
| `results/rpeak_metrics.json`, `rpeak_per_record.csv`, `rpeak_errors_or_mismatches.csv` | Exploratory R-peak study outputs. |
| `results/per_record_metrics.csv` | Selected-model per-record DS2 performance. |
| `results/pipeline_config.json`, `run_metadata.json`, `logs/run_pipeline.log` | Configuration, run metadata and full reference run log. |
| `figures/*.png` | All figures (EDA, preprocessing, features, models, confusion matrices, ROC/PR, ablation, error cases, R-peak study). |
| `deliverables/` | Two English PDF documents: the course design report and the code documentation. |

## Tests and checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\smoke_check.py
```

The 12 unit tests use synthetic signals and run in under a second without the dataset. The reference run logs `PIPELINE_EXIT=0` and `Total pipeline wall time: 60.7 min`; the selected-model metrics can be recomputed from the saved per-beat predictions in `results/`.

## Results summary

- **Five-class AAMI per-class metrics (DS2, selected HGB):** N F1 = 0.963 (support 44,218); S F1 = 0.207 (1,836); V F1 = 0.934 (3,219); F F1 = 0.268 (388); Q F1 = 0.000 (7). Macro-F1 = 0.474, balanced accuracy = 0.526.
- **Feature-view ablation (DS2):** AAMI macro-F1 0.474 (RR+form), 0.391 (morphology only), 0.350 (RR only); binary VEB F1 0.924 (RR+form), 0.691 (morphology only), 0.710 (RR only). RR context and morphology are complementary.
- **Class-weight sensitivity (DS1 CV):** AAMI macro-F1: none 0.433, sqrt-balanced 0.456, balanced 0.434; binary VEB F1: none 0.799, sqrt-balanced 0.788, balanced 0.751. Full balancing is not uniformly better; the choice is reported honestly.
- **Same-subject sensitivity:** binary VEB F1 0.924 on full DS2; 0.926 when evaluating without record 202 (model unchanged); 0.915 when retraining without record 201 and evaluating without record 202. AAMI macro-F1 0.474 → 0.474 → 0.459.
- **Model selection nuance:** RF is slightly better on DS2 binary VEB F1 (0.930) and AAMI macro-F1 (0.486) than the DS1-OOF-selected HGB, but the model family was chosen by DS1-only CV; we do not swap models based on DS2.

## Limitations

- Single public database and a small number of subjects; no external validation.
- The standard de Chazal split is record-disjoint but not strictly subject-disjoint: records 201 and 202 are from the same subject. The sensitivity analysis in Section 4.8 / `results/sensitivity_201_202.json` gives the effect; the result should not be read as validating on independent subjects.
- Lead configurations vary by record; the classifier indexes channels rather than known lead names and has no lead-identity feature.
- Main classifier uses expert R-peak annotations; the separate R-peak detector was developed with DS2 visible and is exploratory, not an independent hold-out evaluation. No detector output is used in the classifier.
- F and Q are very rare and concentrated in few records; S/F/Q performance is the main limitation.
- HGB early stopping uses a random beat-level 10% split inside each DS1 training fold (not record-grouped). It uses no DS2 data but is a methodological nuance.
- Classical models only (LR/RF/HGB), small fixed grids, one seed, no probability calibration, no patient adaptation, no deep sequence models.
- Results are retrospective and for a course project, not a medical device or diagnostic tool. Reporting is EC57-style but is not a full EC57 compliance assessment.
- Data artefacts (ADC rail clipping in records 103/116/223, ventricular flutter in 207, long RR gaps in 232, extreme RR intervals) were retained; they are part of the real data.

## Licence and citation

The code is released under the MIT Licence (see [`LICENSE`](LICENSE)). The MIT-BIH Arrhythmia Database is made available under the Open Data Commons Attribution License v1.0 and must be attributed (see `data/DATA_SOURCE_AND_LICENSE.md`). If you use this project, please cite Moody & Mark (2001), MIT-BIH v1.0.0 (DOI 10.13026/C2F305), de Chazal et al. (2004) for the DS1/DS2 protocol, and PhysioNet (Goldberger et al., 2000). Verified references are in `docs/references_verified.md`.

## Notes on the reports

The formal English reports are `deliverables/BMSP_Course_Design_Report.pdf` (24 pages) and `deliverables/BMSP_Code_Documentation.pdf` (8 pages). The cover shows the student information, the project title, the date (December 2026) and the repository URL. The reported numbers come from the frozen DS1-selected models evaluated on DS2.
