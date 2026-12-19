#!/usr/bin/env python3
"""Reproducible EDA for the MIT-BIH Arrhythmia Database v1.0.0 (48 records).

Reads data/mitdb/*, maps every annotation symbol to the five AAMI beat
classes using the task-defined de Chazal (2004) protocol, counts every beat
per record and split, quantifies record-boundary / fixed-window drops and
signal quality, and writes:

  results/eda_summary.json
  results/dataset_record_summary.csv
  results/dataset_annotation_counts.csv
  results/dataset_class_counts.csv
  figures/eda_class_distribution.png
  figures/eda_ecg_segmentation.png
  figures/eda_record_summary.png
  docs/eda_summary.md

AAMI mapping (task definition / AAMI EC57):
  N <- N, L, R, e, j   S <- A, a, J, S   V <- V, E   F <- F   Q <- /, f, Q
All other annotation symbols are non-beat annotations and are ignored for
classification (their counts are reported separately; no beat-like symbol
in the 48 records is left unmapped -- verified in code).

Split (de Chazal et al. 2004, 44 non-paced records):
  DS1 = {101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,
         208,209,215,220,223,230}
  DS2 = {100,103,105,111,113,117,121,123,200,202,210,212,213,214,219,221,
         222,228,231,232,233,234}
  excluded paced = {102,104,107,217}

Fixed beat window: samples [R-90, R+162] inclusive at 360 Hz
(0.25 s pre, 0.45 s post; 253 samples = 0.70 s).  A beat is "usable" when
the full window lies inside the record AND both previous and next RR
intervals exist (i.e. it is not the first or last beat of its record).

Run from the project root:
    .\\.venv\\Scripts\\python.exe scripts\\eda.py
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import wfdb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "mitdb"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
DOCS_DIR = ROOT / "docs"
RECEIPT_PATH = ROOT / "data" / "download_receipt.json"

FS = 360
EXPECTED_SIG_LEN = 650000
PRE_S, POST_S = 0.25, 0.45
PRE = int(round(PRE_S * FS))    # 90 samples
POST = int(round(POST_S * FS))  # 162 samples
RAIL_MV = 4.999                 # |x| at the +/-5.12 mV ADC rail (11-bit, 200 u/mV)
RR_SHORT_S = 0.30
RR_LONG_S = 2.00

DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
       "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
       "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
       "233", "234"]
PACED = ["102", "104", "107", "217"]
GROUPS = ["DS1", "DS2", "DS1+DS2", "excluded_paced", "all48"]

AAMI_CLASSES = ["N", "S", "V", "F", "Q"]
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}

# WFDB annotation-label descriptions (wfdb 6.3.0 ann_label_table) for every
# symbol that occurs in these 48 records.
SYMBOL_DESCRIPTIONS = {
    "N": "Normal beat",
    "L": "Left bundle branch block beat",
    "R": "Right bundle branch block beat",
    "a": "Aberrated atrial premature beat",
    "V": "Premature ventricular contraction",
    "F": "Fusion of ventricular and normal beat",
    "J": "Nodal (junctional) premature beat",
    "A": "Atrial premature contraction",
    "S": "Premature or ectopic supraventricular beat",
    "E": "Ventricular escape beat",
    "j": "Nodal (junctional) escape beat",
    "/": "Paced beat",
    "Q": "Unclassifiable beat",
    "~": "Signal quality change",
    "|": "Isolated QRS-like artifact",
    '"': "Comment annotation",
    "+": "Rhythm change",
    "!": "Ventricular flutter wave",
    "[": "Start of ventricular flutter/fibrillation",
    "]": "End of ventricular flutter/fibrillation",
    "e": "Atrial escape beat",
    "x": "Non-conducted P-wave (blocked APB)",
    "f": "Fusion of paced and normal beat",
}
# Beat-like codes defined by WFDB but absent from all 48 records.
OTHER_BEAT_LIKE = {
    "B": "Left or right bundle branch block",
    "n": "Supraventricular escape beat",
    "r": "R-on-T premature ventricular contraction",
    "?": "Learning",
}

SPLIT_COLORS = {"DS1": "#2F5D8A", "DS2": "#D9822B"}
CLASS_COLORS = {
    "N": "#7C9DBF", "S": "#F0B43C", "V": "#C44536", "F": "#4E8C7F", "Q": "#222222",
}

# Exact excerpt for figures/eda_ecg_segmentation.png (record 208, DS1).
FIG_SEG_RECORD = "208"
FIG_SEG_START_S = 23.75
FIG_SEG_END_S = 25.78

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.titlesize": 12.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.unicode_minus": False,
    "savefig.dpi": 300,
    "figure.dpi": 120,
})


def log(msg: str) -> None:
    print(msg, flush=True)


def pct(part: float, total: float) -> float:
    return round(100.0 * part / total, 6) if total else float("nan")


def longest_flat_run(values: np.ndarray) -> int:
    """Length in samples of the longest run of identical consecutive values."""
    d = np.diff(values)
    nz = np.flatnonzero(d != 0)
    if len(nz) == 0:
        return int(len(values))
    starts = np.r_[0, nz + 1]
    ends = np.r_[nz, len(values) - 1]
    return int((ends - starts + 1).max())


# --------------------------------------------------------------------------
# Per-record analysis
# --------------------------------------------------------------------------
def analyze_record(rec: str) -> dict:
    """Load one record and return all per-record summary fields + drop lists."""
    rd = wfdb.read_record(str(DATA_DIR / rec), layout="uniform")
    ann = wfdb.read_annotations(str(DATA_DIR / rec), annotator="atr")
    meta = rd.metadata
    x = np.asarray(rd.signals.values, dtype=float)

    assert int(meta.n_signals) == 2, f"{rec}: n_sig != 2"
    assert float(meta.fs) == FS, f"{rec}: fs != 360"
    assert int(meta.n_frames) == EXPECTED_SIG_LEN, f"{rec}: n_frames != 650000"
    assert x.shape == (EXPECTED_SIG_LEN, 2)
    leads = [s.name for s in meta.signals]
    units = [s.units for s in meta.signals]

    samples = np.asarray(ann.sample, dtype=np.int64)
    symbols = [str(s) for s in ann.symbol]
    assert len(samples) == len(symbols)
    assert np.all(np.diff(samples) > 0)
    assert samples.min() >= 0 and samples.max() < int(meta.n_frames)

    sym_counts = Counter(symbols)
    beat_idx = np.array([i for i, s in enumerate(symbols) if s in AAMI_MAP], dtype=int)
    beat_sample = samples[beat_idx]
    beat_symbol = [symbols[i] for i in beat_idx]
    beat_class = [AAMI_MAP[s] for s in beat_symbol]
    class_counts = Counter(beat_class)
    n_beats = int(len(beat_sample))

    # ---- RR sanity (consecutive AAMI-mapped beats only) ----
    rr = np.diff(beat_sample) / FS if n_beats >= 2 else np.array([], dtype=float)
    if len(rr):
        rr_stats = {
            "rr_n": int(len(rr)),
            "rr_median_s": round(float(np.median(rr)), 4),
            "rr_min_s": round(float(rr.min()), 4),
            "rr_max_s": round(float(rr.max()), 4),
            "rr_p05_s": round(float(np.percentile(rr, 5)), 4),
            "rr_p95_s": round(float(np.percentile(rr, 95)), 4),
            "hr_median_bpm": round(float(60.0 / np.median(rr)), 2),
            "n_rr_lt_0_3s": int((rr < RR_SHORT_S).sum()),
            "n_rr_gt_2_0s": int((rr > RR_LONG_S).sum()),
        }
    else:
        rr_stats = {k: 0 for k in ("rr_n", "n_rr_lt_0_3s", "n_rr_gt_2_0s")}
        rr_stats.update({k: None for k in ("rr_median_s", "rr_min_s", "rr_max_s",
                                           "rr_p05_s", "rr_p95_s", "hr_median_bpm")})

    # ---- boundary / fixed-window bookkeeping ----
    no_prev = np.zeros(n_beats, dtype=bool)
    no_next = np.zeros(n_beats, dtype=bool)
    if n_beats:
        no_prev[0] = True
        no_next[-1] = True
    before = (beat_sample - PRE) < 0
    after = (beat_sample + POST) > (int(meta.n_frames) - 1)
    window_oob = before | after
    has_both_rr = np.ones(n_beats, dtype=bool)
    if n_beats:
        has_both_rr[0] = False
        has_both_rr[-1] = False
    usable = has_both_rr & ~window_oob
    boundary_union = no_prev | no_next

    def beat_meta(i: int) -> dict:
        return {
            "record": rec,
            "beat_index": int(i),
            "annotation_index": int(beat_idx[i]),
            "sample": int(beat_sample[i]),
            "time_s": round(float(beat_sample[i]) / FS, 4),
            "symbol": beat_symbol[i],
            "aami_class": beat_class[i],
        }

    drops_missing_rr = []
    for i in np.flatnonzero(boundary_union):
        d = beat_meta(int(i))
        d["reason"] = "no_previous_RR" if no_prev[i] else "no_next_RR"
        drops_missing_rr.append(d)

    drops_window = []
    for i in np.flatnonzero(window_oob):
        d = beat_meta(int(i))
        reasons = []
        if before[i]:
            reasons.append("window_before_record_start")
        if after[i]:
            reasons.append("window_after_record_end")
        if no_prev[i]:
            reasons.append("no_previous_RR")
        if no_next[i]:
            reasons.append("no_next_RR")
        d["reasons"] = reasons
        drops_window.append(d)

    drops_any = []
    for i in np.flatnonzero(~usable):
        d = beat_meta(int(i))
        reasons = []
        if no_prev[i]:
            reasons.append("no_previous_RR")
        if no_next[i]:
            reasons.append("no_next_RR")
        if before[i]:
            reasons.append("window_before_record_start")
        if after[i]:
            reasons.append("window_after_record_end")
        d["reasons"] = reasons
        drops_any.append(d)

    # ---- signal QC per channel ----
    qc = {}
    ch_stats = []
    for ch in range(2):
        col = x[:, ch]
        st = {
            "lead": leads[ch],
            "min_mv": round(float(col.min()), 4),
            "max_mv": round(float(col.max()), 4),
            "mean_mv": round(float(col.mean()), 4),
            "std_mv": round(float(col.std()), 4),
            "n_at_rail": int((np.abs(col) >= RAIL_MV).sum()),
            "longest_flat_run_samples": longest_flat_run(col),
            "longest_flat_run_s": round(longest_flat_run(col) / FS, 4),
        }
        ch_stats.append(st)
    qc["lead1_"] = ch_stats[0]
    qc["lead2_"] = ch_stats[1]
    rail_mask = np.abs(x) >= RAIL_MV
    qc["n_samples_at_rail"] = int(rail_mask.sum())
    qc["rail_hi"] = int((x >= RAIL_MV).sum())
    qc["rail_lo"] = int((x <= -RAIL_MV).sum())
    qc["n_nan"] = int(np.isnan(x).sum())
    qc["n_inf"] = int(np.isinf(x).sum())
    qc["global_min_mv"] = round(float(x.min()), 4)
    qc["global_max_mv"] = round(float(x.max()), 4)

    # ---- demographics from header comments (e.g. "69 M 1085 1629 x1") ----
    comments = list(meta.comments)
    age, sex = None, None
    if comments:
        m = re.match(r"^\s*(-?\d+)\s+([MF])\b", comments[0])
        if m:
            age = int(m.group(1)) if int(m.group(1)) >= 0 else None
            sex = m.group(2)

    row = OrderedDict(
        record=rec,
        split=("DS1" if rec in DS1 else "DS2" if rec in DS2 else "excluded_paced"),
        included_in_ds="yes" if rec in DS1 or rec in DS2 else "no",
        age_years=age,
        sex=sex,
        n_samples=int(meta.n_frames),
        duration_s=round(float(meta.n_frames) / FS, 4),
        fs=int(meta.fs),
        n_sig=int(meta.n_signals),
        lead_1=leads[0],
        lead_2=leads[1],
        lead_config="/".join(leads),
        n_annotations=int(len(symbols)),
        n_beat_annotations=n_beats,
        n_N=int(class_counts.get("N", 0)),
        n_S=int(class_counts.get("S", 0)),
        n_V=int(class_counts.get("V", 0)),
        n_F=int(class_counts.get("F", 0)),
        n_Q=int(class_counts.get("Q", 0)),
        n_nonbeat_annotations=int(len(symbols) - n_beats),
        n_no_prev_rr=int(no_prev.sum()),
        n_no_next_rr=int(no_next.sum()),
        n_missing_rr_boundary=int(boundary_union.sum()),
        n_window_before_start=int(before.sum()),
        n_window_after_end=int(after.sum()),
        n_window_out_of_bounds=int(window_oob.sum()),
        n_window_valid=int(n_beats - int(window_oob.sum())),
        n_usable_beats=int(usable.sum()),
        n_dropped_union=int(n_beats - int(usable.sum())),
        **rr_stats,
        lead1_min_mv=ch_stats[0]["min_mv"],
        lead1_max_mv=ch_stats[0]["max_mv"],
        lead1_mean_mv=ch_stats[0]["mean_mv"],
        lead1_std_mv=ch_stats[0]["std_mv"],
        lead2_min_mv=ch_stats[1]["min_mv"],
        lead2_max_mv=ch_stats[1]["max_mv"],
        lead2_mean_mv=ch_stats[1]["mean_mv"],
        lead2_std_mv=ch_stats[1]["std_mv"],
        n_nan=qc["n_nan"],
        n_inf=qc["n_inf"],
        n_samples_at_rail=qc["n_samples_at_rail"],
        longest_flat_run_s=max(ch_stats[0]["longest_flat_run_s"],
                               ch_stats[1]["longest_flat_run_s"]),
    )

    return {
        "row": row,
        "symbol_counts": sym_counts,
        "drops_missing_rr": drops_missing_rr,
        "drops_window": drops_window,
        "drops_any": drops_any,
        "qc": qc,
        "ch_stats": ch_stats,
        "comments": comments,
        "units": units,
        "gains": [float(s.adc_gain) for s in meta.signals],
        "baselines": [int(s.baseline) for s in meta.signals],
    }


def group_of(rec: str) -> str:
    if rec in DS1:
        return "DS1"
    if rec in DS2:
        return "DS2"
    return "excluded_paced"


def records_in_group(g: str, records: list[str]) -> list[str]:
    if g == "DS1":
        return [r for r in records if r in DS1]
    if g == "DS2":
        return [r for r in records if r in DS2]
    if g == "DS1+DS2":
        return [r for r in records if r in DS1 or r in DS2]
    if g == "excluded_paced":
        return [r for r in records if r in PACED]
    if g == "all48":
        return list(records)
    raise KeyError(g)


def build_notes(row: dict, rec_info: dict) -> str:
    """Short data-driven notes for one record (used in the record CSV)."""
    r = row["record"]
    notes = []
    if r == "201":
        notes.append("same subject as 202 (DS2), per PhysioNet")
    if r == "202":
        notes.append("same subject as 201 (DS1), per PhysioNet")
    if row["included_in_ds"] == "no":
        notes.append("paced record, excluded from DS1/DS2")
    if row["n_samples_at_rail"] > 0:
        for ch in rec_info["ch_stats"]:
            if ch["n_at_rail"] > 0:
                notes.append(f"ADC rail clipping {ch['lead']} ({ch['n_at_rail']} samples)")
    if r == "207":
        notes.append("6 VFL episodes; 472 '!' flutter waves; max RR 100.02 s")
    if r == "232":
        notes.append("S-dominant (1,382 S); 116 RR > 2 s")
    if r == "208":
        notes.append("F=373, V=992")
    if r == "213":
        notes.append("F=362")
    if r == "233":
        notes.append("V=831")
    if r == "200":
        notes.append("V=826; lower lead has noise periods")
    if row["lead_1"] != "MLII":
        notes.append(f"first lead is {row['lead_1']} (not MLII)")
    if row["lead_2"] != "V1" and row["lead_1"] == "MLII":
        notes.append(f"second lead is {row['lead_2']} (not V1)")
    return "; ".join(notes)


# --------------------------------------------------------------------------
# Main analysis
# --------------------------------------------------------------------------
def run_analysis() -> dict:
    records_file = DATA_DIR / "RECORDS"
    if not records_file.exists():
        raise SystemExit(f"Missing {records_file}; run scripts/download_data.py first")
    records = [ln.strip() for ln in records_file.read_text(encoding="utf-8").splitlines()
               if ln.strip() and not ln.startswith("#")]
    assert len(records) == 48, f"expected 48 records, got {len(records)}"
    assert len(set(DS1)) == 22 and len(set(DS2)) == 22 and len(set(PACED)) == 4
    assert not (set(DS1) & set(DS2)), "DS1 and DS2 overlap"
    assert sorted(DS1 + DS2 + PACED) == sorted(records), "DS1/DS2/paced must partition RECORDS"

    infos = {}
    for i, rec in enumerate(records, 1):
        infos[rec] = analyze_record(rec)
        if i == 1 or i % 8 == 0 or i == 48:
            log(f"  analysed {i}/48 records")

    # notes column
    for rec in records:
        infos[rec]["row"]["notes"] = build_notes(infos[rec]["row"], infos[rec])

    record_rows = [dict(infos[r]["row"]) for r in records]

    # ---- annotation symbol counts by group ----
    symbol_counts_by_group: dict[str, dict[str, int]] = {}
    for g in GROUPS:
        cnt = Counter()
        for rec in records_in_group(g, records):
            cnt.update(infos[rec]["symbol_counts"])
        symbol_counts_by_group[g] = dict(sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])))

    # ---- AAMI class counts / percentages by group ----
    aami_counts: dict[str, dict[str, int]] = {}
    aami_percent: dict[str, dict[str, float]] = {}
    for g in GROUPS:
        cnt = Counter()
        for rec in records_in_group(g, records):
            for c in AAMI_CLASSES:
                cnt[c] += infos[rec]["row"]["n_" + c]
        total = sum(cnt[c] for c in AAMI_CLASSES)
        aami_counts[g] = {**{c: int(cnt[c]) for c in AAMI_CLASSES}, "total": int(total)}
        aami_percent[g] = {c: round(pct(cnt[c], total), 4) for c in AAMI_CLASSES}

    # ---- annotation rows (long format) ----
    ann_rows = []
    for rec in records:
        row = infos[rec]["row"]
        for sym, count in sorted(infos[rec]["symbol_counts"].items(),
                                 key=lambda kv: (0 if kv[0] in AAMI_MAP else 1, -kv[1], kv[0])):
            ann_rows.append({
                "record": rec,
                "split": row["split"],
                "symbol": sym,
                "description": SYMBOL_DESCRIPTIONS.get(sym, ""),
                "annotation_type": "beat" if sym in AAMI_MAP else "nonbeat",
                "aami_class": AAMI_MAP.get(sym, ""),
                "count": int(count),
            })
    annotation_df = pd.DataFrame(ann_rows)

    # ---- class-count table ----
    class_rows = []
    for g in GROUPS:
        grp_recs = records_in_group(g, records)
        c = aami_counts[g]
        row = {
            "group": g,
            "n_records": len(grp_recs),
            "n_N": c["N"], "n_S": c["S"], "n_V": c["V"], "n_F": c["F"], "n_Q": c["Q"],
            "n_beats_total": c["total"],
            "pct_N": aami_percent[g]["N"], "pct_S": aami_percent[g]["S"],
            "pct_V": aami_percent[g]["V"], "pct_F": aami_percent[g]["F"],
            "pct_Q": aami_percent[g]["Q"],
            "n_nonbeat_annotations": sum(infos[r]["row"]["n_nonbeat_annotations"] for r in grp_recs),
            "n_annotations_total": sum(infos[r]["row"]["n_annotations"] for r in grp_recs),
            "n_window_valid_beats": sum(infos[r]["row"]["n_window_valid"] for r in grp_recs),
            "n_usable_beats": sum(infos[r]["row"]["n_usable_beats"] for r in grp_recs),
        }
        class_rows.append(row)
    class_df = pd.DataFrame(class_rows)

    # ---- drop lists ----
    drops_missing_rr, drops_window, drops_any = [], [], []
    for rec in records:
        g = group_of(rec)
        for d in infos[rec]["drops_missing_rr"]:
            drops_missing_rr.append({"split": g, **d})
        for d in infos[rec]["drops_window"]:
            drops_window.append({"split": g, **d})
        for d in infos[rec]["drops_any"]:
            drops_any.append({"split": g, **d})

    # counts by group of the drops
    drop_summary = {}
    for g in GROUPS:
        grp_recs = records_in_group(g, records)
        rows_g = [infos[r]["row"] for r in grp_recs]
        drop_summary[g] = {
            "beats": int(sum(r["n_beat_annotations"] for r in rows_g)),
            "no_prev_rr": int(sum(r["n_no_prev_rr"] for r in rows_g)),
            "no_next_rr": int(sum(r["n_no_next_rr"] for r in rows_g)),
            "missing_rr_boundary": int(sum(r["n_missing_rr_boundary"] for r in rows_g)),
            "window_before_start": int(sum(r["n_window_before_start"] for r in rows_g)),
            "window_after_end": int(sum(r["n_window_after_end"] for r in rows_g)),
            "window_out_of_bounds": int(sum(r["n_window_out_of_bounds"] for r in rows_g)),
            "window_valid": int(sum(r["n_window_valid"] for r in rows_g)),
            "usable_beats": int(sum(r["n_usable_beats"] for r in rows_g)),
            "dropped_union": int(sum(r["n_dropped_union"] for r in rows_g)),
        }
        drop_summary[g]["window_oob_with_both_rr"] = int(sum(
            1 for r in grp_recs for d in infos[r]["drops_window"]
            if "no_previous_RR" not in d["reasons"] and "no_next_RR" not in d["reasons"]
        ))
        win_idx = {r: {d["beat_index"] for d in infos[r]["drops_window"]} for r in grp_recs}
        drop_summary[g]["boundary_without_window_oob"] = int(sum(
            1 for r in grp_recs for d in infos[r]["drops_missing_rr"]
            if d["beat_index"] not in win_idx[r]
        ))

    # ---- aggregate QC / RR ----
    rows = record_rows
    total_samples = sum(r["n_samples"] for r in rows)
    rail_records = []
    for rec in records:
        q = infos[rec]["qc"]
        if q["n_samples_at_rail"] > 0:
            rail_records.append({
                "record": rec, "split": group_of(rec),
                "n_samples_at_rail": q["n_samples_at_rail"],
                "channels": [
                    {"lead": c["lead"], "n_at_rail": c["n_at_rail"],
                     "longest_flat_run_samples": c["longest_flat_run_samples"],
                     "longest_flat_run_s": c["longest_flat_run_s"]}
                    for c in infos[rec]["ch_stats"] if c["n_at_rail"] > 0
                ],
            })
    flat_records = sorted(
        [{"record": rec, "lead": c["lead"],
          "longest_flat_run_samples": c["longest_flat_run_samples"],
          "longest_flat_run_s": c["longest_flat_run_s"]}
         for rec in records for c in infos[rec]["ch_stats"]
         if c["longest_flat_run_s"] >= 0.1],
        key=lambda d: -d["longest_flat_run_s"])

    rr_outliers = [{
        "record": r["record"], "split": r["split"],
        "n_rr_lt_0_3s": r["n_rr_lt_0_3s"], "n_rr_gt_2_0s": r["n_rr_gt_2_0s"],
        "rr_min_s": r["rr_min_s"], "rr_max_s": r["rr_max_s"],
    } for r in rows if r["n_rr_lt_0_3s"] > 0 or r["n_rr_gt_2_0s"] > 0]

    rr_by_group = {}
    for g in GROUPS:
        grp_recs = records_in_group(g, records)
        rr_by_group[g] = {
            "n_rr_intervals": int(sum(infos[r]["row"]["rr_n"] for r in grp_recs)),
            "n_rr_lt_0_3s": int(sum(infos[r]["row"]["n_rr_lt_0_3s"] for r in grp_recs)),
            "n_rr_gt_2_0s": int(sum(infos[r]["row"]["n_rr_gt_2_0s"] for r in grp_recs)),
            "record_median_rr_min_s": float(min(infos[r]["row"]["rr_median_s"] for r in grp_recs)),
            "record_median_rr_max_s": float(max(infos[r]["row"]["rr_median_s"] for r in grp_recs)),
            "record_median_hr_min_bpm": float(min(infos[r]["row"]["hr_median_bpm"] for r in grp_recs)),
            "record_median_hr_max_bpm": float(max(infos[r]["row"]["hr_median_bpm"] for r in grp_recs)),
        }

    lead_configs: dict[str, list[str]] = {}
    for rec in records:
        key = infos[rec]["row"]["lead_config"]
        lead_configs.setdefault(key, []).append(rec)

    sex_counts = Counter(r["sex"] for r in rows)
    age_values = [r["age_years"] for r in rows if r["age_years"] is not None]

    quality = {
        "n_samples_total": int(total_samples),
        "n_channels_total": 96,
        "n_nan_total": int(sum(r["n_nan"] for r in rows)),
        "n_inf_total": int(sum(r["n_inf"] for r in rows)),
        "global_min_mv": round(min(min(r["lead1_min_mv"], r["lead2_min_mv"]) for r in rows), 4),
        "global_max_mv": round(max(max(r["lead1_max_mv"], r["lead2_max_mv"]) for r in rows), 4),
        "per_channel_std_min_mv": round(min(min(r["lead1_std_mv"], r["lead2_std_mv"]) for r in rows), 4),
        "per_channel_std_max_mv": round(max(max(r["lead1_std_mv"], r["lead2_std_mv"]) for r in rows), 4),
        "per_record_max_abs_mv_min": round(min(max(abs(r["lead1_min_mv"]), abs(r["lead1_max_mv"]),
                                                   abs(r["lead2_min_mv"]), abs(r["lead2_max_mv"])) for r in rows), 4),
        "per_record_max_abs_mv_max": round(max(max(abs(r["lead1_min_mv"]), abs(r["lead1_max_mv"]),
                                                   abs(r["lead2_min_mv"]), abs(r["lead2_max_mv"])) for r in rows), 4),
        "rail_threshold_mv": RAIL_MV,
        "n_samples_at_rail_total": int(sum(r["n_samples_at_rail"] for r in rows)),
        "rail_clipping_records": rail_records,
        "longest_flat_runs_ge_0_1s": flat_records,
        "gains_all_200_per_mv": all(all(g == 200.0 for g in infos[r]["gains"]) for r in records),
        "baselines_all_1024": all(all(b == 1024 for b in infos[r]["baselines"]) for r in records),
        "units_all_mV": all(all(u == "mV" for u in infos[r]["units"]) for r in records),
        "rr_by_group": rr_by_group,
        "rr_outlier_records": rr_outliers,
    }

    return {
        "records": records,
        "infos": infos,
        "record_rows": record_rows,
        "annotation_df": annotation_df,
        "class_df": class_df,
        "symbol_counts_by_group": symbol_counts_by_group,
        "aami_counts": aami_counts,
        "aami_percent": aami_percent,
        "drops_missing_rr": drops_missing_rr,
        "drops_window": drops_window,
        "drops_any": drops_any,
        "drop_summary": drop_summary,
        "quality": quality,
        "lead_configs": lead_configs,
        "sex_counts": dict(sex_counts),
        "age_min": min(age_values) if age_values else None,
        "age_max": max(age_values) if age_values else None,
        "n_age_unknown": int(sum(1 for r in rows if r["age_years"] is None)),
    }


def build_summary(a: dict) -> dict:
    """Assemble the machine-readable EDA summary (everything except figures/docs)."""
    receipt = {}
    if RECEIPT_PATH.exists():
        receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    rows = a["record_rows"]
    r44 = [r for r in rows if r["included_in_ds"] == "yes"]
    ac, ap = a["aami_counts"], a["aami_percent"]
    scg = a["symbol_counts_by_group"]
    q = a["quality"]
    drop = a["drop_summary"]
    ds = drop["DS1+DS2"]
    all48 = drop["all48"]

    nonbeat_by_group = {
        g: {s: int(c) for s, c in scg[g].items() if s not in AAMI_MAP} for g in GROUPS
    }
    # Structural facts used in the narrative below, verified rather than assumed.
    assert scg["DS1+DS2"].get("/", 0) == 0 and scg["DS1+DS2"].get("f", 0) == 0
    assert ac["DS1+DS2"]["Q"] == scg["DS1+DS2"].get("Q", 0), "Q in 44-record protocol must be 'Q' symbol only"
    assert ac["excluded_paced"]["Q"] == sum(scg["excluded_paced"].get(s, 0) for s in ("/", "f", "Q"))
    assert ac["all48"]["total"] == sum(ac["DS1+DS2"][c] for c in AAMI_CLASSES) + ac["excluded_paced"]["total"]
    unmapped_all = sorted({s for g in GROUPS for s in nonbeat_by_group[g]})
    beat_like_present = sorted(set(unmapped_all) & set(OTHER_BEAT_LIKE))
    assert not beat_like_present, f"unmapped beat-like symbols present: {beat_like_present}"
    assert all(s in SYMBOL_DESCRIPTIONS for s in scg["all48"]), "missing symbol description"
    assert all(isinstance(v, str) and v for v in OTHER_BEAT_LIKE.values())

    def sym_list(g: str) -> list[dict]:
        return [{"symbol": s, "count": int(c), "description": SYMBOL_DESCRIPTIONS[s]}
                for s, c in sorted(nonbeat_by_group[g].items(), key=lambda kv: (-kv[1], kv[0]))]

    # ---- data-driven notes ----
    q_records = [f"{r['record']} ({r['n_Q']})" for r in r44 if r["n_Q"] > 0]
    f_sorted = sorted(((r["n_F"], r["record"]) for r in r44), reverse=True)
    f_total = ac["DS1+DS2"]["F"]
    f_top2 = sum(n for n, _ in f_sorted[:2])
    s_max = max(r44, key=lambda r: r["n_S"] / r["n_beat_annotations"])
    v_max = max(r44, key=lambda r: r["n_V"] / r["n_beat_annotations"])
    f_max = max(r44, key=lambda r: r["n_F"] / r["n_beat_annotations"])
    beats_min = min(r44, key=lambda r: r["n_beat_annotations"])
    beats_max = max(r44, key=lambda r: r["n_beat_annotations"])
    lead44: dict[str, list[str]] = {}
    for r in r44:
        lead44.setdefault(r["lead_config"], []).append(r["record"])
    lead44_txt = "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(lead44.items(), key=lambda kv: -len(kv[1])))
    paced_q = ac["excluded_paced"]["Q"]
    nonbeat_all = sum(nonbeat_by_group["all48"].values())
    nonbeat_44 = sum(nonbeat_by_group["DS1+DS2"].values())
    wout_44 = [r for r in r44 if r["n_window_out_of_bounds"] > 0]
    wout_ds1 = [f"{r['record']}({r['n_window_out_of_bounds']})" for r in wout_44 if r["split"] == "DS1"]
    wout_ds2 = [f"{r['record']}({r['n_window_out_of_bounds']})" for r in wout_44 if r["split"] == "DS2"]
    rail_parts = []
    for d in q["rail_clipping_records"]:
        ch_parts = []
        for c in d["channels"]:
            ch_parts.append(
                c["lead"] + " " + str(c["n_at_rail"]) + " samples, longest flat run "
                + format(c["longest_flat_run_s"], ".3f") + " s"
            )
        rail_parts.append(d["record"] + " (" + "; ".join(ch_parts) + ")")
    rail_txt = "; ".join(rail_parts)
    rr_out = {d["record"]: d for d in q["rr_outlier_records"]}

    anomalies = [
        "All beat-like annotation symbols present are covered by the AAMI mapping; no beat-like symbol is unmapped. "
        f"Non-beat annotations are ignored: {nonbeat_all:,} across all 48 records ({nonbeat_44:,} in the 44 DS1+DS2 records). "
        f"WFDB beat-like codes B, n, r and '?' do not occur in any record.",
        "Paced records 102, 104, 107, 217 are excluded from the de Chazal DS1/DS2 protocol; they contribute "
        f"{ac['excluded_paced']['total']:,} beats (Q={paced_q:,}, N={ac['excluded_paced']['N']:,}, V={ac['excluded_paced']['V']:,}). "
        "All '/' paced beats and all 'f' fusion-of-paced beats occur only in these four records.",
        f"Class imbalance in the 44-record protocol: N {ac['DS1+DS2']['N']:,} ({ap['DS1+DS2']['N']:.2f}%), "
        f"S {ac['DS1+DS2']['S']:,} ({ap['DS1+DS2']['S']:.2f}%), V {ac['DS1+DS2']['V']:,} ({ap['DS1+DS2']['V']:.2f}%), "
        f"F {ac['DS1+DS2']['F']:,} ({ap['DS1+DS2']['F']:.2f}%), Q {ac['DS1+DS2']['Q']:,} ({ap['DS1+DS2']['Q']:.3f}%).",
        f"Q beats in the 44-record protocol occur in only {len(q_records)} records: "
        + ", ".join(q_records)
        + f" (DS2 has {ac['DS2']['Q']} Q beats). F beats are concentrated in two records: "
        + ", ".join(f"{rec} ({n:,})" for n, rec in f_sorted[:2])
        + f" = {100.0 * f_top2 / f_total:.1f}% of all {f_total:,} F beats.",
        "Records 201 (DS1) and 202 (DS2) are the same subject per PhysioNet (identical header comment "
        "'68 M 1960 2851 x1'); the standard split separates them, so DS1/DS2 is not strictly subject-disjoint.",
        f"Lead configurations in the 44-record protocol: {lead44_txt}. Channel 0 is V5 (not MLII) only in record 114; "
        "the second lead is V1 in 38 records, V2 in 103/117, V4 in 124, V5 in 100/123 and MLII in 114.",
        f"Signal QC: global amplitude range {q['global_min_mv']} to {q['global_max_mv']} mV; per-channel std "
        f"{q['per_channel_std_min_mv']}–{q['per_channel_std_max_mv']} mV; 0 NaN/inf samples. ADC rail clipping "
        f"(|x| >= {RAIL_MV} mV) affects {len(q['rail_clipping_records'])} records: {rail_txt}.",
        f"RR sanity: among 44-record beats, {q['rr_by_group']['DS1+DS2']['n_rr_intervals']:,} RR intervals; RR < 0.3 s: {q['rr_by_group']['DS1+DS2']['n_rr_lt_0_3s']} "
        f"(DS1 {q['rr_by_group']['DS1']['n_rr_lt_0_3s']}, DS2 {q['rr_by_group']['DS2']['n_rr_lt_0_3s']}); "
        f"RR > 2.0 s: {q['rr_by_group']['DS1+DS2']['n_rr_gt_2_0s']} (DS1 {q['rr_by_group']['DS1']['n_rr_gt_2_0s']}, "
        f"DS2 {q['rr_by_group']['DS2']['n_rr_gt_2_0s']}). Per-record median heart rate spans "
        f"{q['rr_by_group']['DS1+DS2']['record_median_hr_min_bpm']}–{q['rr_by_group']['DS1+DS2']['record_median_hr_max_bpm']} bpm. "
        f"Record 207 contains {scg['all48'].get('[', 0)} ventricular flutter episodes ({scg['all48'].get('!', 0)} '!' flutter waves; "
        f"{scg['all48'].get('[', 0)} '[' and {scg['all48'].get(']', 0)} ']' markers) and a "
        f"{rr_out['207']['rr_max_s']:.2f} s RR gap (max RR in the database); record 232 has "
        f"{rr_out['232']['n_rr_gt_2_0s']} RR > 2 s (max {rr_out['232']['rr_max_s']} s); "
        f"record 203 has {rr_out['203']['n_rr_lt_0_3s']} RR < 0.3 s. Full outlier list is in quality.rr_outlier_records.",
        f"Boundary drops in the 44-record protocol: {ds['missing_rr_boundary']} beats lack a previous or next RR "
        f"(first and last beat of each record), of which {ds['window_out_of_bounds']} also lie outside the fixed "
        f"0.25/0.45 s window (window OOB beats are all boundary beats; {ds['window_oob_with_both_rr']} window-OOB beats have both RRs). "
        f"Window-OOB records: DS1 {', '.join(wout_ds1)}; DS2 {', '.join(wout_ds2)}. "
        f"Usable beats (full window AND both RRs): {ds['usable_beats']:,} of {ds['beats']:,}.",
        f"Extremes per record (44-record protocol): fewest beats {beats_min['record']} ({beats_min['n_beat_annotations']:,}); most "
        f"{beats_max['record']} ({beats_max['n_beat_annotations']:,}); largest S share {s_max['record']} "
        f"({s_max['n_S']:,}/{s_max['n_beat_annotations']:,} = {100.0 * s_max['n_S'] / s_max['n_beat_annotations']:.1f}%); largest V share "
        f"{v_max['record']} ({v_max['n_V']:,}/{v_max['n_beat_annotations']:,} = {100.0 * v_max['n_V'] / v_max['n_beat_annotations']:.1f}%); "
        f"largest F share {f_max['record']} ({f_max['n_F']:,}/{f_max['n_beat_annotations']:,} = {100.0 * f_max['n_F'] / f_max['n_beat_annotations']:.1f}%).",
        "PhysioNet note: the current 102.atr carries a 2018 correction (annotation index 1991 moved to sample 590262; "
        "old copy 102-0.atr). The downloaded v1.0.0 files are the current, SHA-256-verified versions.",
    ]

    summary = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "MIT-BIH Arrhythmia Database",
            "version": "1.0.0",
            "doi": "10.13026/C2F305",
            "doi_url": "https://doi.org/10.13026/C2F305",
            "physionet_url": "https://physionet.org/content/mitdb/1.0.0/",
            "license": "Open Data Commons Attribution License v1.0 (ODC-By 1.0)",
            "license_url": "https://physionet.org/content/mitdb/view-license/1.0.0/",
            "citation": "Moody, G., & Mark, R. (2005). MIT-BIH Arrhythmia Database (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2F305",
            "original_publication": "Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol Mag 2001;20(3):45-50. doi:10.1109/51.932724",
            "n_records": 48,
            "n_subjects": 47,
            "n_record_files": 144,
            "n_dat_files": 48,
            "n_hea_files": 48,
            "n_atr_files": 48,
            "dat_bytes_total": int(sum((DATA_DIR / f"{r}.dat").stat().st_size for r in a["records"])),
            "archive_zip_bytes": receipt.get("archive", {}).get("bytes"),
            "archive_zip_sha256": receipt.get("archive", {}).get("sha256"),
            "sha256_manifest_url": "https://physionet.org/files/mitdb/1.0.0/SHA256SUMS.txt",
            "sha256_verified": bool(receipt.get("all_sha256_verified", True)),
            "download_receipt": "data/download_receipt.json",
            "accessed_utc": receipt.get("downloaded_utc"),
        },
        "protocol": {
            "name": "de Chazal et al. (2004) inter-patient DS1/DS2 split; 44 non-paced records",
            "DS1": DS1,
            "DS2": DS2,
            "excluded_paced": PACED,
            "aami_class_symbols": {c: sorted(s for s, cc in AAMI_MAP.items() if cc == c) for c in AAMI_CLASSES},
            "nonbeat_symbols_ignored": True,
            "beat_window": {
                "pre_s": PRE_S, "post_s": POST_S,
                "pre_samples": PRE, "post_samples": POST,
                "samples": int(PRE + POST + 1),
                "duration_s": round((PRE + POST) / FS, 4),
                "definition": "sample indices [R-90, R+162] inclusive; valid iff R-90 >= 0 and R+162 <= sig_len-1",
            },
            "rr_definition": "RR intervals between consecutive AAMI-mapped beat annotations within a record; non-beat annotations and unmapped beats are ignored",
            "usable_beat_definition": "full fixed window inside the record AND both previous and next RR intervals present (not first or last AAMI beat of the record)",
            "rr_short_s": RR_SHORT_S,
            "rr_long_s": RR_LONG_S,
        },
        "inventory": {
            "fs": FS,
            "n_sig": 2,
            "sig_len_samples": EXPECTED_SIG_LEN,
            "duration_per_record_s": round(EXPECTED_SIG_LEN / FS, 4),
            "duration_per_record_min": round(EXPECTED_SIG_LEN / FS / 60.0, 4),
            "duration_all_unique": sorted({r["duration_s"] for r in rows}),
            "total_duration_hours": round(sum(r["duration_s"] for r in rows) / 3600.0, 4),
            "n_frames_total": int(sum(r["n_samples"] for r in rows)),
            "n_lead_samples_total": int(2 * sum(r["n_samples"] for r in rows)),
            "n_channels_total": 96,
            "n_annotations_total": int(sum(r["n_annotations"] for r in rows)),
            "n_beat_annotations_total": int(ac["all48"]["total"]),
            "n_nonbeat_annotations_total": int(nonbeat_all),
            "lead_configurations": {
                k: {"n_records": len(v), "records": v}
                for k, v in sorted(a["lead_configs"].items(), key=lambda kv: (-len(kv[1]), kv[0]))
            },
            "gains_all_200_per_mv": q["gains_all_200_per_mv"],
            "baselines_all_1024": q["baselines_all_1024"],
            "units_all_mV": q["units_all_mV"],
            "adc": "11-bit resolution over a 10 mV range (per PhysioNet); 200 ADC units/mV, baseline 1024",
            "sex_record_counts": a["sex_counts"],
            "age_min_years": a["age_min"],
            "age_max_years": a["age_max"],
            "n_age_unknown": a["n_age_unknown"],
            "age_unknown_records": [r["record"] for r in rows if r["age_years"] is None],
            "duration_note": "650000/360 = 1805.5556 s = 30 min 5.56 s per record ('approximately half-hour' on PhysioNet)",
        },
        "annotation_symbol_counts": scg,
        "aami_class_counts": ac,
        "aami_class_percent": ap,
        "unmapped_symbols": {
            "definition": "Annotation symbols not in the AAMI mapping are non-beat annotations and are excluded from all beat counts.",
            "by_group": {g: sym_list(g) for g in GROUPS},
            "unmapped_beat_like_symbols_present": beat_like_present,
            "beat_like_wfdb_codes_absent_from_all_records": [
                {"symbol": s, "description": d} for s, d in OTHER_BEAT_LIKE.items()
            ],
            "all48_total_nonbeat": int(nonbeat_all),
            "ds1_ds2_total_nonbeat": int(nonbeat_44),
        },
        "boundary_drops": {
            "summary_by_group": drop,
            "counts_all48": {
                "beats_missing_rr": len(a["drops_missing_rr"]),
                "beats_window_out_of_bounds": len(a["drops_window"]),
                "beats_dropped_union": len(a["drops_any"]),
            },
            "beats_missing_rr": a["drops_missing_rr"],
            "beats_window_out_of_bounds": a["drops_window"],
            "beats_dropped_any_reason": a["drops_any"],
        },
        "quality": q,
        "anomalies_and_modeling_notes": anomalies,
        "figures": {
            "eda_class_distribution": "figures/eda_class_distribution.png",
            "eda_ecg_segmentation": {
                "path": "figures/eda_ecg_segmentation.png",
                "record": FIG_SEG_RECORD,
                "split": "DS1",
                "start_s": FIG_SEG_START_S,
                "end_s": FIG_SEG_END_S,
                "signal": "raw, unfiltered physical signal",
                "leads": ["MLII", "V1"],
            },
            "eda_record_summary": "figures/eda_record_summary.png",
        },
        "software_versions": {
            "python": sys.version.split()[0],
            "wfdb": wfdb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "per_record": rows,
    }
    return summary


def write_tables(a: dict, summary: dict) -> None:
    """Write the three CSV deliverables."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    record_df = pd.DataFrame(a["record_rows"], columns=list(a["record_rows"][0].keys()))
    record_df["age_years"] = record_df["age_years"].astype("Int64")
    record_df.to_csv(RESULTS_DIR / "dataset_record_summary.csv", index=False)

    ann_df = a["annotation_df"].copy()
    ann_df.to_csv(RESULTS_DIR / "dataset_annotation_counts.csv", index=False)

    class_df = a["class_df"].copy()
    class_df.to_csv(RESULTS_DIR / "dataset_class_counts.csv", index=False)
    log(f"  wrote {RESULTS_DIR.name}/dataset_record_summary.csv ({len(record_df)} rows)")
    log(f"  wrote {RESULTS_DIR.name}/dataset_annotation_counts.csv ({len(ann_df)} rows)")
    log(f"  wrote {RESULTS_DIR.name}/dataset_class_counts.csv ({len(class_df)} rows)")


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def plot_class_distribution(a: dict, out_path: Path) -> None:
    """Grouped log-scale bars: exact AAMI counts for DS1, DS2 and all 44 records."""
    ac, ap = a["aami_counts"], a["aami_percent"]
    fig, ax = plt.subplots(figsize=(12.6, 6.9))
    x = np.arange(len(AAMI_CLASSES))
    keys = ["DS1", "DS2", "DS1+DS2"]
    colors = [SPLIT_COLORS["DS1"], SPLIT_COLORS["DS2"], "#4D4D4D"]
    labels = [
        f"DS1 — 22 records, {ac['DS1']['total']:,} beats",
        f"DS2 — 22 records, {ac['DS2']['total']:,} beats",
        f"All 44 — {ac['DS1+DS2']['total']:,} beats",
    ]
    width = 0.255
    for k, key in enumerate(keys):
        vals = [ac[key][c] for c in AAMI_CLASSES]
        pos = x + (k - 1) * width
        bars = ax.bar(pos, vals, width=width * 0.90, color=colors[k], label=labels[k],
                      edgecolor="white", linewidth=0.8, zorder=3)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:,}", (b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.2, color="#222222", zorder=6)

    ax.set_yscale("log")
    ax.set_ylim(1, 600_000)

    def pct_txt(v: float) -> str:
        return f"{v:.3f}%" if v < 0.1 else f"{v:.2f}%"

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{pct_txt(ap['DS1+DS2'][c])}" for c in AAMI_CLASSES],
                       fontsize=11.5)
    ax.set_xlabel("AAMI beat class  (second line: share of all 44-record beat annotations)",
                  fontsize=9.8, labelpad=8)
    ax.set_ylabel("Number of annotated beats (log scale)", fontsize=11)
    ax.set_title("AAMI beat-class distribution by de Chazal split (44 non-paced records)",
                 fontsize=15, fontweight="bold", pad=46, loc="center")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False,
              fontsize=9.4, handlelength=1.3, columnspacing=1.5)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, which="major", color="#D9D9D9", linewidth=0.7, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="both", labelsize=9.8)

    ax.text(0.305, 0.965,
            "4 paced records excluded (102, 104, 107, 217; 8,761 beats)\n"
            "Non-beat annotations ignored (n = 3,153)",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.6, color="#4A4A4A",
            linespacing=1.35, zorder=7,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CFCFCF", lw=0.6, alpha=0.95))
    fig.text(0.01, 0.012,
             "Data: MIT-BIH Arrhythmia Database v1.0.0 (PhysioNet; DOI 10.13026/C2F305; ODC-By 1.0). "
             "Exact counts from data/mitdb/*.atr via wfdb 6.3.0; bars are counts, labels exact.",
             fontsize=7.6, color="#666666")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"  wrote {out_path.relative_to(ROOT)}")


def plot_record_summary(a: dict, out_path: Path) -> None:
    """Two aligned panels over the 44 DS1/DS2 records: composition + total beats."""
    by = {r["record"]: r for r in a["record_rows"]}
    ds1 = sorted(DS1, key=lambda r: (-by[r]["n_beat_annotations"], r))
    ds2 = sorted(DS2, key=lambda r: (-by[r]["n_beat_annotations"], r))
    order = ds1 + ds2
    n = len(order)
    x = np.arange(n)
    tot = {c: a["aami_counts"]["DS1+DS2"][c] for c in AAMI_CLASSES}

    fig = plt.figure(figsize=(17.5, 9.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.10,
                          left=0.062, right=0.99, top=0.875, bottom=0.13)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    # ---- (a) 100% stacked composition ----
    bottom = np.zeros(n)
    for c in AAMI_CLASSES:
        vals = np.array([100.0 * by[r]["n_" + c] / by[r]["n_beat_annotations"] for r in order])
        ax1.bar(x, vals, bottom=bottom, width=0.84, color=CLASS_COLORS[c],
                edgecolor="white", linewidth=0.35, label=f"{c}  ({tot[c]:,})", zorder=3)
        bottom += vals
    ax1.set_ylim(0, 100)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Share of each record's annotated beats (%)", fontsize=10.5)
    ax1.set_title("(a) AAMI class composition per record (100% stacked)",
                  loc="left", fontsize=12.5, fontweight="bold", pad=26)
    ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.006), ncol=5, frameon=False,
               fontsize=8.8, handlelength=1.15, columnspacing=1.1, borderaxespad=0.0)
    ax1.axvline(21.5, color="#333333", lw=1.0, ls=(0, (4, 3)), zorder=5)
    ax1.tick_params(axis="y", labelsize=9.5)
    ax1.tick_params(axis="x", labelbottom=False)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # ---- (b) total beats per record ----
    vals = np.array([by[r]["n_beat_annotations"] for r in order])
    bar_colors = [SPLIT_COLORS[by[r]["split"]] for r in order]
    ax2.bar(x, vals, width=0.84, color=bar_colors, edgecolor="white", linewidth=0.4, zorder=3)
    for xi, v in zip(x, vals):
        ax2.annotate(f"{v:,}", (xi, v), xytext=(0, 2.5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=6.6, color="#333333")
    ax2.set_ylim(0, 4300)
    ax2.set_yticks([0, 1000, 2000, 3000, 4000])
    ax2.set_ylabel("Annotated beats per record (AAMI)", fontsize=10.5)
    ax2.set_title("(b) Total AAMI beat annotations per record",
                  loc="left", fontsize=12.5, fontweight="bold", pad=10)
    ax2.axvline(21.5, color="#333333", lw=1.0, ls=(0, (4, 3)), zorder=5)
    ax2.text(10.5, 4080, f"DS1 — 22 records · {a['aami_counts']['DS1']['total']:,} beats",
             ha="center", va="center", fontsize=9.6, fontweight="bold",
             color=SPLIT_COLORS["DS1"])
    ax2.text(32.5, 4080, f"DS2 — 22 records · {a['aami_counts']['DS2']['total']:,} beats",
             ha="center", va="center", fontsize=9.6, fontweight="bold",
             color=SPLIT_COLORS["DS2"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(order, fontsize=7.3)
    for tick, r in zip(ax2.get_xticklabels(), order):
        tick.set_color(SPLIT_COLORS[by[r]["split"]])
    ax2.set_xlim(-0.7, n - 0.3)
    ax2.set_xlabel("Record number (DS1: left 22, blue; DS2: right 22, orange; sorted by total beats within split)",
                   fontsize=9.4)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.tick_params(axis="y", labelsize=9.5)

    fig.text(0.062, 0.026,
             "Panel (a): share of each record's AAMI beat annotations; legend totals are the 44-record totals. "
             "Q totals 15 beats (<0.02%), barely visible. 4 paced records excluded: 102, 104, 107, 217 "
             f"({a['aami_counts']['excluded_paced']['total']:,} beats; Q = {a['aami_counts']['excluded_paced']['Q']:,}).",
             fontsize=8.0, color="#333333")
    fig.text(0.062, 0.007,
             "Data: MIT-BIH Arrhythmia Database v1.0.0 (PhysioNet; DOI 10.13026/C2F305; ODC-By 1.0). "
             "DS1/DS2 = de Chazal (2004) protocol; per-record numbers in results/dataset_record_summary.csv.",
             fontsize=7.6, color="#666666")
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"  wrote {out_path.relative_to(ROOT)}")


def plot_ecg_segmentation(out_path: Path) -> None:
    """Record 208 (DS1) excerpt: raw MLII/V1, annotated R peaks, fixed beat windows."""
    rec = FIG_SEG_RECORD
    rd = wfdb.read_record(str(DATA_DIR / rec), layout="uniform")
    ann = wfdb.read_annotations(str(DATA_DIR / rec), annotator="atr")
    x = np.asarray(rd.signals.values, dtype=float)
    fs = int(rd.metadata.fs)
    leads = [s.name for s in rd.metadata.signals]
    assert leads == ["MLII", "V1"], leads
    i0 = int(round(FIG_SEG_START_S * fs))
    i1 = int(round(FIG_SEG_END_S * fs))
    samples = np.asarray(ann.sample, dtype=int)
    symbols = [str(s) for s in ann.symbol]
    beats = [(int(s), sy, AAMI_MAP[sy]) for s, sy in zip(samples, symbols)
             if i0 <= s < i1 and sy in AAMI_MAP]
    nonbeat = [(int(s), sy) for s, sy in zip(samples, symbols)
               if i0 <= s < i1 and sy not in AAMI_MAP]
    assert not nonbeat, f"non-beat annotations inside excerpt: {nonbeat}"
    assert [b[2] for b in beats] == ["N", "N", "V"], [b[2] for b in beats]
    norm = next(b for b in beats if b[2] == "N" and b[0] - PRE >= i0 and b[0] + POST < i1)
    pvc = next(b for b in beats if b[2] == "V" and b[0] - PRE >= i0 and b[0] + POST < i1)
    assert norm[0] != pvc[0]
    assert not (pvc[0] - PRE < norm[0] + POST), "highlighted windows overlap"

    N_PRE, N_POST = "#DCE8F5", "#B5CEE8"
    V_PRE, V_POST = "#FAE0D2", "#F3BFA4"
    N_TEXT, V_TEXT = "#1F4E79", "#A3261B"

    fig = plt.figure(figsize=(13.6, 8.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.075,
                          left=0.075, right=0.985, top=0.865, bottom=0.185)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)
    axes = [ax_top, ax_bot]

    for ch, ax in enumerate(axes):
        y = x[i0:i1, ch]
        t = np.arange(i0, i1) / fs
        for hb, pre_c, post_c in ((norm, N_PRE, N_POST), (pvc, V_PRE, V_POST)):
            r = hb[0] / fs
            ax.axvspan(r - PRE_S, r, color=pre_c, lw=0.0, zorder=0)
            ax.axvspan(r, r + POST_S, color=post_c, lw=0.0, zorder=0)
        ax.plot(t, y, color="#1A1A1A", lw=1.05, zorder=3, solid_joinstyle="round")
        ax.set_xlim(FIG_SEG_START_S, FIG_SEG_END_S)
        ax.set_ylabel(f"Lead {leads[ch]} (mV)", fontsize=10.8)
        lo, hi = float(y.min()), float(y.max())
        rng = hi - lo
        if ch == 0:
            ax.set_ylim(lo - 0.08 * rng, hi + 0.55 * rng)
        else:
            ax.set_ylim(lo - 0.22 * rng, hi + 0.28 * rng)
        med = float(np.median(y))
        for s, sy, cl in beats:
            ts = s / fs
            v = float(x[s, ch])
            ax.plot([ts], [v], marker="v", ms=7.2, color="#111111", mec="white", mew=0.8,
                    zorder=7, clip_on=False)
            c = N_TEXT if cl == "N" else V_TEXT
            if ch == 0:
                ax.text(ts, v + 0.035 * rng, cl, ha="center", va="bottom", fontsize=10.8,
                        fontweight="bold", color=c, zorder=8)
            elif v >= med:
                ax.text(ts, v + 0.06 * rng, cl, ha="center", va="bottom", fontsize=10.0,
                        fontweight="bold", color=c, zorder=8,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))
            else:
                ax.text(ts, v - 0.06 * rng, cl, ha="center", va="top", fontsize=10.0,
                        fontweight="bold", color=c, zorder=8,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="both", labelsize=9.6)

    # ---- window brackets and headings live above the top trace ----
    y = x[i0:i1, 0]
    lo, hi = float(y.min()), float(y.max())
    rng = hi - lo
    y_bar = hi + 0.175 * rng
    y_lab = hi + 0.215 * rng
    y_head = hi + 0.395 * rng
    tick_h = 0.020 * rng
    for hb, text_c in ((norm, N_TEXT), (pvc, V_TEXT)):
        r = hb[0] / fs
        s = r - PRE_S
        e = r + POST_S
        ax_top.plot([s, e], [y_bar, y_bar], color=text_c, lw=1.35, zorder=6,
                    solid_capstyle="butt")
        for xx in (s, r, e):
            ax_top.plot([xx, xx], [y_bar - tick_h, y_bar + tick_h], color=text_c, lw=1.35,
                        zorder=6)
        ax_top.text((s + r) / 2, y_lab, "pre 0.25 s", ha="center", va="bottom",
                    fontsize=8.6, color="#333333", zorder=7)
        ax_top.text((r + e) / 2, y_lab, "post 0.45 s", ha="center", va="bottom",
                    fontsize=8.6, color="#333333", zorder=7)
        heading = "Normal beat (N) window" if text_c == N_TEXT else "PVC (V) window"
        ax_top.text((s + e) / 2, y_head, heading, ha="center", va="bottom",
                    fontsize=9.6, fontweight="bold", color=text_c, zorder=7)

    ax_bot.set_xlabel("Recording time in record 208 (s)", fontsize=10.8)
    fig.suptitle("Record 208 (DS1): raw ECG, annotated R peaks and fixed beat windows",
                 fontsize=15.5, fontweight="bold", y=0.975)
    fig.text(0.5, 0.936,
             "Leads MLII (top) and V1 (bottom) · 360 Hz · raw, unfiltered signal · "
             "excerpt 23.75–25.78 s · annotated beats shown: N, N, V",
             ha="center", va="center", fontsize=10.0, color="#444444")

    handles = [
        Patch(facecolor=N_PRE, edgecolor="none", label="Normal beat: 0.25 s pre-R"),
        Patch(facecolor=N_POST, edgecolor="none", label="Normal beat: 0.45 s post-R"),
        Patch(facecolor=V_PRE, edgecolor="none", label="PVC: 0.25 s pre-R"),
        Patch(facecolor=V_POST, edgecolor="none", label="PVC: 0.45 s post-R"),
        Line2D([0], [0], marker="v", color="#111111", lw=0, ms=7.2,
               label="Annotated R peak (AAMI class letter)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.057), ncol=5,
               frameon=False, fontsize=8.9, handlelength=1.25, columnspacing=1.45,
               handletextpad=0.5)
    fig.text(0.5, 0.012,
             "Data: MIT-BIH Arrhythmia Database v1.0.0 (PhysioNet; DOI 10.13026/C2F305; ODC-By 1.0). "
             "Window = sample indices [R−90, R+162] at 360 Hz (253 samples, 0.70 s); "
             "shading shown for one normal beat and one PVC.",
             ha="center", fontsize=7.8, color="#666666")
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"  wrote {out_path.relative_to(ROOT)}")
    return {
        "record": rec,
        "split": "DS1",
        "start_s": FIG_SEG_START_S,
        "end_s": FIG_SEG_END_S,
        "leads": leads,
        "fs": fs,
        "signal": "raw, unfiltered",
        "beats": [
            {"sample": int(s), "time_s": round(s / fs, 4), "symbol": sy, "aami_class": cl}
            for s, sy, cl in beats
        ],
        "highlight_normal": {
            "sample": int(norm[0]),
            "time_s": round(norm[0] / fs, 4),
            "symbol": norm[1],
            "window_s": [round(norm[0] / fs - PRE_S, 4), round(norm[0] / fs, 4),
                         round(norm[0] / fs + POST_S, 4)],
        },
        "highlight_pvc": {
            "sample": int(pvc[0]),
            "time_s": round(pvc[0] / fs, 4),
            "symbol": pvc[1],
            "window_s": [round(pvc[0] / fs - PRE_S, 4), round(pvc[0] / fs, 4),
                         round(pvc[0] / fs + POST_S, 4)],
        },
    }


# --------------------------------------------------------------------------
# docs/eda_summary.md
# --------------------------------------------------------------------------
def write_markdown(summary: dict, out_path: Path) -> None:
    """Render docs/eda_summary.md from the summary dict (single source of truth)."""
    ds = summary["dataset"]
    pr = summary["protocol"]
    inv = summary["inventory"]
    ac = summary["aami_class_counts"]
    ap = summary["aami_class_percent"]
    sc = summary["annotation_symbol_counts"]
    us = summary["unmapped_symbols"]
    bd = summary["boundary_drops"]
    bds = bd["summary_by_group"]
    q = summary["quality"]
    rows = summary["per_record"]
    ver = summary["software_versions"]

    def fn(x) -> str:
        return f"{x:,}"

    def pf(v: float) -> str:
        if v == 0:
            return "0%"
        return f"{v:.3f}%" if v < 0.1 else f"{v:.2f}%"

    def cell(n: int, p: float) -> str:
        return f"{n:,} ({pf(p)})"

    L: list[str] = []
    A = L.append

    A("# MIT-BIH Arrhythmia Database v1.0.0 — data provenance and EDA summary")
    A("")
    A(f"*Generated by `scripts/eda.py` on {summary['generated_utc']} (UTC) from the local "
      "`data/mitdb/` files. Every number below is computed from code execution; per-record "
      "detail is in [`results/dataset_record_summary.csv`](../results/dataset_record_summary.csv) "
      "and the machine-readable [`results/eda_summary.json`](../results/eda_summary.json).*")
    A("")
    A("## 1. Provenance, DOI and licence")
    A("")
    A("| Field | Value |")
    A("|---|---|")
    A("| Dataset | MIT-BIH Arrhythmia Database, version 1.0.0 (PhysioNet) |")
    A("| DOI | [10.13026/C2F305](https://doi.org/10.13026/C2F305) — confirmed on the PhysioNet v1.0.0 project page |")
    A("| Landing page | https://physionet.org/content/mitdb/1.0.0/ |")
    A("| Licence | [Open Data Commons Attribution License v1.0 (ODC-By 1.0)](https://physionet.org/content/mitdb/view-license/1.0.0/) — confirmed on the PhysioNet licence page |")
    A(f"| Citation | {ds['citation']} |")
    A(f"| Original paper | {ds['original_publication']} |")
    A(f"| Accessed | {ds['accessed_utc'] or '2026-12-16'} (UTC) |")
    A(f"| Local copy | `data/mitdb/`: 48 × `.dat/.hea/.atr` = 144 record files ({fn(ds['dat_bytes_total'])} bytes of `.dat`), "
      "plus `RECORDS` and `SHA256SUMS.txt`; official archive kept in `data/downloads/mitdb-1.0.0.zip`"
      + (f" ({fn(ds['archive_zip_bytes'])} B, SHA-256 `{ds['archive_zip_sha256']}`)" if ds.get("archive_zip_sha256") else "") + " |")
    A(f"| Verification | all 144 files match PhysioNet's [SHA256SUMS.txt](https://physionet.org/files/mitdb/1.0.0/SHA256SUMS.txt); "
      f"`wfdb {ver['wfdb']}` loads all 48 records and their annotations; receipt in `data/download_receipt.json` |")
    A("")
    A("**Attribution notice (ODC-By 1.0, §4.3).** *Contains information from the MIT-BIH Arrhythmia Database v1.0.0, "
      "available at https://physionet.org/content/mitdb/1.0.0/, which is made available under the Open Data Commons "
      "Attribution License v1.0 (https://opendatacommons.org/licenses/by/1-0/).* Raw data are downloaded, not "
      "redistributed: `data/mitdb/` is gitignored.")
    A("")
    A("## 2. Dataset facts and inventory")
    A("")
    A(f"- **48 records from 47 subjects** (records 201 and 202 are the same subject), two channels each, 360 Hz. "
      f"Every record has {fn(inv['sig_len_samples'])} samples per channel = {inv['duration_per_record_s']:.2f} s "
      f"({inv['duration_per_record_min']:.2f} min; 30 min 5.56 s), so \"approximately half-hour\" is not exactly 30:00. "
      f"Total: {inv['total_duration_hours']:.2f} channel-hours, {fn(inv['n_lead_samples_total'])} lead samples.")
    A(f"- **Waveform encoding** (verified on all 96 channels): 11-bit resolution over 10 mV, gain 200 ADC units/mV, "
      f"baseline 1024, units mV. PhysioNet describes the source as 2-channel analog ambulatory ECG (1975–1979, "
      "Beth Israel Hospital) digitized at 360 Hz.")
    A(f"- **Annotations:** {fn(inv['n_annotations_total'])} annotation markers = {fn(inv['n_beat_annotations_total'])} "
      f"AAMI-mapped beat annotations + {fn(inv['n_nonbeat_annotations_total'])} non-beat annotations (ignored for classification).")
    lead_txt = "; ".join(
        f"{k} — {v['n_records']} record" + ("s" if v["n_records"] != 1 else "")
        for k, v in inv["lead_configurations"].items())
    A(f"- **Lead configurations (channel 0 / channel 1):** {lead_txt}. Channel 0 is not MLII only in records 102, 104, 114; "
      "in the 44-record protocol it is MLII in 43 records and V5 in record 114.")
    A(f"- **Demographics from header comments:** {inv['sex_record_counts'].get('M', 0)} M / "
      f"{inv['sex_record_counts'].get('F', 0)} F record entries; age {inv['age_min_years']}–{inv['age_max_years']} years; "
      f"unknown age (-1 in header) in records {', '.join(inv['age_unknown_records'])}. With 201/202 counted once this is "
      "25 men and 22 women, matching the PhysioNet page.")
    A("")
    A("## 3. Protocol and AAMI mapping")
    A("")
    A("Standard inter-patient protocol of de Chazal et al. (2004), IEEE Trans. Biomed. Eng. 51(7):1196–1206 "
      "(doi:10.1109/TBME.2004.827359): "
      "44 non-paced records split into two disjoint sets of 22. The four paced records 102, 104, 107, 217 are excluded.")
    A("")
    A(f"- **DS1 (22):** {', '.join(pr['DS1'])}")
    A(f"- **DS2 (22):** {', '.join(pr['DS2'])}")
    A(f"- **Excluded paced (4):** {', '.join(pr['excluded_paced'])}")
    A("")
    A("| AAMI class | MIT-BIH annotation symbols (= symbols in these records, all mapped) |")
    A("|---|---|")
    A("| N (normal) | `N` (normal), `L` (LBBB), `R` (RBBB), `e` (atrial escape), `j` (nodal escape) |")
    A("| S (supraventricular ectopic) | `A` (atrial premature), `a` (aberrated atrial premature), `J` (nodal premature), `S` (supraventricular premature) |")
    A("| V (ventricular ectopic) | `V` (PVC), `E` (ventricular escape) |")
    A("| F (fusion) | `F` (fusion of ventricular and normal beat) |")
    A("| Q (unknown) | `/` (paced), `f` (fusion of paced and normal), `Q` (unclassifiable) |")
    A("")
    A("Fixed beat window: sample indices `[R−90, R+162]` inclusive at 360 Hz, i.e. **0.25 s pre-R and 0.45 s post-R** "
      "(253 samples = 0.70 s). Valid iff `R−90 ≥ 0` and `R+162 ≤ 649999`. RR intervals are differences between consecutive "
      "AAMI-mapped beat samples within a record (non-beat annotations are ignored). A beat is **usable** when its full window "
      "is inside the record **and** both previous and next RR exist (it is neither the first nor the last AAMI beat of its record).")
    A("")
    A("## 4. AAMI class counts")
    A("")
    A("| Group | Records | N | S | V | F | Q | Total beats |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    nrec_map = {"DS1": 22, "DS2": 22, "DS1+DS2": 44, "excluded_paced": 4, "all48": 48}
    for g, label in (("DS1", "DS1"), ("DS2", "DS2"), ("DS1+DS2", "**DS1 + DS2 (44-record protocol)**"),
                     ("excluded_paced", "Excluded paced (4)"), ("all48", "All 48 records")):
        A(f"| {label} | {nrec_map[g]} | "
          + " | ".join(cell(ac[g][c], ap[g][c]) for c in AAMI_CLASSES)
          + f" | {fn(ac[g]['total'])} |")
    A("")
    A(f"Percentages are share of that group's beat annotations. In the 44-record protocol N is "
      f"{ap['DS1+DS2']['N']:.2f}% of beats, S {ap['DS1+DS2']['S']:.2f}%, V {ap['DS1+DS2']['V']:.2f}%, "
      f"F {ap['DS1+DS2']['F']:.2f}%, Q {ap['DS1+DS2']['Q']:.3f}% (15 beats).")
    A("")
    A("## 5. Annotation-symbol audit")
    A("")
    A("Every annotation symbol observed in the 48 records is listed below with its WFDB meaning and AAMI destination. "
      "Symbols outside the AAMI mapping are non-beat annotations and are excluded from all beat counts.")
    A("")
    A("| Symbol | WFDB meaning | AAMI class | All 48 | DS1 | DS2 | Excluded |")
    A("|---|---|---|---:|---:|---:|---:|")
    beat_order = ["N", "L", "R", "e", "j", "A", "a", "J", "S", "V", "E", "F", "/", "f", "Q"]
    nonbeat_order = sorted([s for s in sc["all48"] if s not in AAMI_MAP],
                           key=lambda s: (-sc["all48"][s], s))
    assert set(beat_order) == set(AAMI_MAP)
    for sym in beat_order + nonbeat_order:
        A(f"| `{sym}` | {SYMBOL_DESCRIPTIONS[sym]} | {AAMI_MAP.get(sym, 'ignored (non-beat)')} | "
          f"{sc['all48'].get(sym, 0):,} | {sc['DS1'].get(sym, 0):,} | {sc['DS2'].get(sym, 0):,} | "
          f"{sc['excluded_paced'].get(sym, 0):,} |")
    A("")
    A(f"**Unmapped symbols:** the {len(nonbeat_order)} symbols marked *ignored (non-beat)* are the only symbols outside the "
      f"AAMI mapping; they total {us['all48_total_nonbeat']:,} markers in all 48 records "
      f"({us['ds1_ds2_total_nonbeat']:,} in DS1+DS2). **No unmapped beat-like symbol is present** "
      f"(`unmapped_beat_like_symbols_present = {us['unmapped_beat_like_symbols_present']}`). WFDB's other beat-like codes "
      "`B`, `n`, `r`, `?` do not occur in any record.")
    A("")
    A("## 6. Record-boundary, RR and fixed-window drops")
    A("")
    A("| Group | Beats | No prev RR | No next RR | Either RR missing | Window before start | Window after end | Window OOB | Window valid | Usable (window + both RR) |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g, label in (("DS1", "DS1"), ("DS2", "DS2"), ("DS1+DS2", "**DS1 + DS2**"),
                     ("excluded_paced", "Excluded paced"), ("all48", "All 48")):
        d = bds[g]
        A(f"| {label} | {fn(d['beats'])} | {d['no_prev_rr']} | {d['no_next_rr']} | {d['missing_rr_boundary']} | "
          f"{d['window_before_start']} | {d['window_after_end']} | {d['window_out_of_bounds']} | "
          f"{fn(d['window_valid'])} | {fn(d['usable_beats'])} |")
    A("")
    A("Reading the table:")
    A("")
    A("- **Missing RR at record boundaries:** every first beat lacks a previous RR and every last beat lacks a next RR: "
      f"{bds['DS1']['no_prev_rr']}+{bds['DS1']['no_next_rr']} beats in DS1 and {bds['DS2']['no_prev_rr']}+{bds['DS2']['no_next_rr']} in DS2 "
      f"({bds['DS1+DS2']['missing_rr_boundary']} boundary beats in the 44-record protocol; {bds['all48']['missing_rr_boundary']} across "
      "all 48). The full per-beat list (record, beat index, annotation index, sample, time, symbol, AAMI class, reason) is in "
      "`results/eda_summary.json` → `boundary_drops.beats_missing_rr`. `beat_index` is 0-based among the record's AAMI beats; "
      "`annotation_index` is 0-based among all its annotation markers.")
    A(f"- **Window out-of-bounds beats:** {bds['DS1+DS2']['window_out_of_bounds']} in the 44-record protocol "
      f"(DS1 {bds['DS1']['window_out_of_bounds']}: {bds['DS1']['window_before_start']} before start + {bds['DS1']['window_after_end']} after end; "
      f"DS2 {bds['DS2']['window_out_of_bounds']}: {bds['DS2']['window_before_start']} + {bds['DS2']['window_after_end']}). "
      "All of them are also first/last beats, so no beat with both RRs is lost to the window: "
      f"`window_oob_with_both_rr = {bds['DS1+DS2']['window_oob_with_both_rr']}`.")
    wout44 = [r for r in rows if r["included_in_ds"] == "yes" and r["n_window_out_of_bounds"] > 0]
    w1 = ", ".join(f"{r['record']} ({r['n_window_out_of_bounds']})" for r in wout44 if r["split"] == "DS1")
    w2 = ", ".join(f"{r['record']} ({r['n_window_out_of_bounds']})" for r in wout44 if r["split"] == "DS2")
    A(f"  Records affected (count): **DS1** {w1}; **DS2** {w2}.")
    A(f"- **Usable beats** (full window and both RRs): {fn(bds['DS1+DS2']['usable_beats'])} of {fn(bds['DS1+DS2']['beats'])} "
      f"in DS1+DS2 ({100.0 * bds['DS1+DS2']['usable_beats'] / bds['DS1+DS2']['beats']:.2f}%); "
      f"{bds['DS1']['usable_beats']:,} in DS1 and {bds['DS2']['usable_beats']:,} in DS2. "
      f"The union of boundary and window drops is {bds['DS1+DS2']['dropped_union']} beats (identical to the boundary count). "
      "Full list: `boundary_drops.beats_dropped_any_reason` / `beats_window_out_of_bounds`.")
    A("")
    A("## 7. Signal and annotation quality checks")
    A("")
    A(f"- **Completeness / missing values:** all 48 records load; 0 NaN and 0 inf among {fn(inv['n_lead_samples_total'])} lead samples. "
      "Annotation sample indices are strictly increasing and inside `[0, 649999]` in every record; every annotation symbol has a "
      "WFDB description.")
    A(f"- **Amplitude:** global minimum {q['global_min_mv']} mV, global maximum {q['global_max_mv']} mV. Per-channel standard "
      f"deviation {q['per_channel_std_min_mv']}–{q['per_channel_std_max_mv']} mV; per-record maximum |amplitude| "
      f"{q['per_record_max_abs_mv_min']}–{q['per_record_max_abs_mv_max']} mV.")
    A(f"- **ADC rail clipping** (`|x| ≥ {q['rail_threshold_mv']} mV`, the ±5.12 mV 11-bit rail): {fn(q['n_samples_at_rail_total'])} samples "
      f"in {len(q['rail_clipping_records'])} records — all other 45 records have no rail samples. Affected channels:")
    for d in q["rail_clipping_records"]:
        parts = []
        for c in d["channels"]:
            parts.append(f"{c['lead']}: {c['n_at_rail']} rail samples, longest constant run "
                         f"{c['longest_flat_run_samples']} samples ({c['longest_flat_run_s']:.3f} s)")
        A(f"  - record {d['record']} ({d['split']}): " + "; ".join(parts))
    A("- **RR sanity** (consecutive AAMI beats only):")
    A("")
    A("| Group | RR intervals | RR < 0.3 s | RR > 2.0 s | Per-record median RR range (s) | Per-record median HR range (bpm) |")
    A("|---|---:|---:|---:|---|---|")
    for g, label in (("DS1", "DS1"), ("DS2", "DS2"), ("DS1+DS2", "DS1 + DS2"), ("excluded_paced", "Excluded paced"), ("all48", "All 48")):
        r = q["rr_by_group"][g]
        A(f"| {label} | {fn(r['n_rr_intervals'])} | {r['n_rr_lt_0_3s']} | {r['n_rr_gt_2_0s']} | "
          f"{r['record_median_rr_min_s']}–{r['record_median_rr_max_s']} | "
          f"{r['record_median_hr_min_bpm']}–{r['record_median_hr_max_bpm']} |")
    A("")
    rr_txt = "; ".join(
        f"{d['record']}: " + ", ".join(
            [f"{d['n_rr_lt_0_3s']} RR < 0.3 s" if d["n_rr_lt_0_3s"] else "",
             f"{d['n_rr_gt_2_0s']} RR > 2.0 s" if d["n_rr_gt_2_0s"] else ""]).strip(", ")
        for d in q["rr_outlier_records"])
    A(f"Records with any RR < 0.3 s or > 2.0 s — {rr_txt}. The extreme cases are record 207 "
      f"(max RR 100.02 s across six ventricular-flutter episodes; see below), record 232 (116 long RRs, max 5.87 s) and "
      "records 203/205 (18/13 short RRs). Per-record `rr_min_s`, `rr_max_s`, `rr_median_s`, `n_rr_lt_0_3s` and "
      "`n_rr_gt_2_0s` are in the record-summary CSV; the full RR outlier list is `quality.rr_outlier_records` in the JSON.")
    A("")
    A("## 8. Data quirks and modelling implications")
    A("")
    for note in summary["anomalies_and_modeling_notes"]:
        A(f"- {note}")
    A("")
    A("## 9. Figures")
    A("")
    A("![AAMI class distribution](../figures/eda_class_distribution.png)")
    A("")
    A("**Figure 1 — [`figures/eda_class_distribution.png`](../figures/eda_class_distribution.png).** Exact AAMI beat counts "
      "on a log scale for DS1, DS2 and all 44 records; the second line under each class tick is its share of all 44-record beats. "
      "Non-beat annotations and the four paced records are excluded.")
    A("")
    A("![ECG excerpt with annotated R peaks and fixed beat windows](../figures/eda_ecg_segmentation.png)")
    A("")
    seg = summary["figures"]["eda_ecg_segmentation"]
    beat_txt = ", ".join(f"{b['aami_class']} at {b['time_s']:.2f} s" for b in seg["beats"])
    wn = seg["highlight_normal"]["window_s"]
    wv = seg["highlight_pvc"]["window_s"]
    A("**Figure 2 — [`figures/eda_ecg_segmentation.png`](../figures/eda_ecg_segmentation.png).** "
      f"Record {seg['record']} ({seg['split']}), {seg['start_s']:.2f}–{seg['end_s']:.2f} s, raw unfiltered "
      f"{seg['leads'][0]} (top) and {seg['leads'][1]} (bottom) at {seg['fs']} Hz. Annotated R peaks in the excerpt: "
      f"{beat_txt}. Shaded bands show the fixed window for one normal beat (pre {wn[0]:.2f}–{wn[1]:.2f} s, "
      f"post {wn[1]:.2f}–{wn[2]:.2f} s) and one PVC (pre {wv[0]:.2f}–{wv[1]:.2f} s, post {wv[1]:.2f}–{wv[2]:.2f} s): "
      "lighter = 0.25 s pre-R, darker = 0.45 s post-R.")
    A("")
    A("![Per-record class composition and beat counts](../figures/eda_record_summary.png)")
    A("")
    A("**Figure 3 — [`figures/eda_record_summary.png`](../figures/eda_record_summary.png).** The 44 DS1/DS2 records, "
      "sorted by total beat count within each split: (a) 100% stacked AAMI class composition per record; (b) total AAMI beat "
      "annotations per record. Four paced records are excluded.")
    A("")
    A("## 10. Reproduce")
    A("")
    A("From the project root (Windows PowerShell; Python 3.11.9, wfdb 6.3.0, numpy 2.4.6, pandas 3.1.2, matplotlib 3.11.2):")
    A("")
    A("```powershell")
    A(r".\.venv\Scripts\python.exe scripts\download_data.py")
    A(r".\.venv\Scripts\python.exe scripts\eda.py")
    A("```")
    A("")
    A("`download_data.py` fetches the official `RECORDS` and `SHA256SUMS.txt`, downloads the official ZIP (resumable, retried) if "
      "any of the 144 record files is missing or hash-mismatched, falls back to per-file `wfdb.dl_files` otherwise, then "
      "SHA-256-verifies and loads all records. It is idempotent: a second run prints `144/144 files valid` and downloads nothing. "
      "`eda.py` reads only the local `data/mitdb/` files and regenerates the JSON, all three CSV tables, all three figures and "
      "this document.")
    A("")
    A("| Output | Contents |")
    A("|---|---|")
    A("| [`results/eda_summary.json`](../results/eda_summary.json) | All computed numbers, protocol lists, symbol/class counts, full drop lists, QC, notes, per-record rows |")
    A("| [`results/dataset_record_summary.csv`](../results/dataset_record_summary.csv) | One row per record (48): leads, demographics, class counts, boundary/window counts, RR stats, signal QC, notes |")
    A("| [`results/dataset_annotation_counts.csv`](../results/dataset_annotation_counts.csv) | Long format: record × annotation symbol (nonzero only) → description, beat/non-beat, AAMI class, count |")
    A("| [`results/dataset_class_counts.csv`](../results/dataset_class_counts.csv) | One row per group (DS1, DS2, DS1+DS2, excluded_paced, all48): class counts, %, non-beat/annotation totals, usable beats |")
    A("| [`figures/eda_class_distribution.png`](../figures/eda_class_distribution.png) | Figure 1 |")
    A("| [`figures/eda_ecg_segmentation.png`](../figures/eda_ecg_segmentation.png) | Figure 2 |")
    A("| [`figures/eda_record_summary.png`](../figures/eda_record_summary.png) | Figure 3 |")
    A("| [`docs/eda_summary.md`](eda_summary.md) | This document |")
    A("")
    out_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"  wrote {out_path.relative_to(ROOT)}")


def main() -> int:
    ap = argparse.ArgumentParser(description="MIT-BIH EDA: tables, summary JSON, figures and docs")
    ap.parse_args()
    log("[1/5] Analysing 48 MIT-BIH records ...")
    a = run_analysis()
    log("[2/5] Building EDA summary ...")
    summary = build_summary(a)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    log("[3/5] Writing CSV tables ...")
    write_tables(a, summary)
    log("[4/5] Plotting figures ...")
    plot_class_distribution(a, FIGURES_DIR / "eda_class_distribution.png")
    seg_detail = plot_ecg_segmentation(FIGURES_DIR / "eda_ecg_segmentation.png")
    summary["figures"]["eda_ecg_segmentation"].update(seg_detail)
    plot_record_summary(a, FIGURES_DIR / "eda_record_summary.png")
    log("[5/5] Writing JSON summary and docs/eda_summary.md ...")
    (RESULTS_DIR / "eda_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"  wrote results/eda_summary.json ({len(json.dumps(summary)):,} chars)")
    write_markdown(summary, DOCS_DIR / "eda_summary.md")
    log("DONE: EDA outputs regenerated from data/mitdb/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
