"""Beat segmentation and interpretable RR / morphology feature extraction.

Each eligible beat is represented by (i) ten RR-interval features and (ii) two
leads of time-aligned, down-sampled waveform morphology (raw amplitude and
per-beat peak-normalised shape), plus compact amplitude/QRS descriptors.  All
time-domain features are computed on the 0.5-40 Hz zero-phase filtered signal.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import (
    AAMI_CLASSES,
    AAMI_SYMBOL_TO_CLASS,
    DATA_DIR,
    FS,
    N_WAVEFORM_POINTS,
    POST_R_S,
    POST_SAMPLES,
    PRE_R_S,
    PRE_SAMPLES,
    QRS_POST_S,
    QRS_PRE_S,
    WINDOW_SAMPLES,
)
from .data import RecordData, load_record, map_symbols_to_aami

RR_FEATURE_NAMES = [
    "rr_pre_s",
    "rr_post_s",
    "rr_local_median_s",
    "rr_prematurity",
    "rr_pause_ratio",
    "rr_sum_ratio",
    "rr_diff_s",
    "rr_pre_post_ratio",
    "rr_prev_ratio",
    "rr_next_ratio",
]

MORPH_DESCRIPTOR_NAMES = [
    "scale_abs_max",
    "p2p_mv",
    "rms_mv",
    "qrs_p2p_mv",
    "qrs_energy",
    "qrs_energy_fraction",
    "qrs_max_abs_slope_mv_per_s",
    "zero_crossings",
]


def morphology_feature_names(n_points: int = N_WAVEFORM_POINTS) -> list[str]:
    names: list[str] = []
    for lead in range(2):
        names.extend(f"abs_ch{lead}_{k:02d}" for k in range(n_points))
        names.extend(f"shape_ch{lead}_{k:02d}" for k in range(n_points))
        names.extend(f"ch{lead}_{d}" for d in MORPH_DESCRIPTOR_NAMES)
    return names


def all_feature_names(n_points: int = N_WAVEFORM_POINTS) -> list[str]:
    return list(RR_FEATURE_NAMES) + morphology_feature_names(n_points)


FEATURE_NAMES = all_feature_names()


def feature_view_indices(view: str) -> np.ndarray:
    """Return column indices for 'rr_only', 'morph_only' or 'rr_morph'."""
    names = FEATURE_NAMES
    rr_idx = [i for i, n in enumerate(names) if n.startswith("rr_")]
    morph_idx = [i for i, n in enumerate(names) if not n.startswith("rr_")]
    if view == "rr_only":
        return np.asarray(rr_idx, dtype=int)
    if view == "morph_only":
        return np.asarray(morph_idx, dtype=int)
    if view == "rr_morph":
        return np.arange(len(names), dtype=int)
    raise ValueError(f"Unknown feature view: {view}")


def _interp_weights(n_window: int, n_out: int):
    grid = np.linspace(0.0, n_window - 1.0, n_out)
    lo = np.floor(grid).astype(int)
    hi = np.minimum(lo + 1, n_window - 1)
    w = grid - lo
    return lo, hi, w


def resample_windows(windows: np.ndarray, n_out: int = N_WAVEFORM_POINTS) -> np.ndarray:
    """Linearly resample equal-length windows from (m, W) to (m, n_out)."""
    lo, hi, w = _interp_weights(windows.shape[1], n_out)
    return windows[:, lo] * (1.0 - w)[None, :] + windows[:, hi] * w[None, :]


@dataclass
class RecordStats:
    record: str
    n_samples: int
    n_leads: int
    lead_names: list[str]
    lead_units: list[str]
    n_annotation_events: int
    n_unmapped_annotation_events: int
    unmapped_symbol_counts: dict[str, int]
    n_mapped_beats: int
    n_included_beats: int
    n_boundary_beats_dropped: int
    n_window_beats_dropped: int
    class_counts_included: dict[str, int]
    signal_min_mv: float
    signal_max_mv: float
    filtered_min_mv: float
    filtered_max_mv: float


def extract_record_features(
    rd: RecordData,
    n_waveform_points: int = N_WAVEFORM_POINTS,
    fs: float = FS,
) -> tuple[np.ndarray, pd.DataFrame, RecordStats]:
    """Extract features for every eligible annotated beat in one record.

    A beat is eligible when it has a mapped AAMI symbol, has both a previous and
    a next mapped beat for RR context, and its fixed window lies inside the
    record.  The first/last mapped beats are therefore excluded from supervised
    evaluation but remain in the RR context of their neighbours.
    """
    symbols = np.asarray(rd.ann_symbols, dtype=str)
    samples_all = np.asarray(rd.ann_samples, dtype=np.int64)
    mapped_mask = np.asarray([s in AAMI_SYMBOL_TO_CLASS for s in symbols], dtype=bool)
    beat_samples = samples_all[mapped_mask]
    beat_symbols = symbols[mapped_mask]
    beat_classes = map_symbols_to_aami(beat_symbols)
    ann_indices = np.flatnonzero(mapped_mask)
    if len(beat_samples) < 3:
        raise ValueError(f"{rd.record}: fewer than 3 mapped beats")
    if np.any(np.diff(beat_samples) <= 0):
        raise ValueError(f"{rd.record}: mapped beat samples are not strictly increasing")

    n = len(beat_samples)
    candidates = np.arange(1, n - 1, dtype=int)
    in_bounds = (
        (beat_samples[candidates] - PRE_SAMPLES >= 0)
        & (beat_samples[candidates] + POST_SAMPLES < rd.n_samples)
    )
    sel = candidates[in_bounds]
    m = len(sel)
    if m == 0:
        raise ValueError(f"{rd.record}: no eligible beats")

    # ---- RR-interval features (computed from the mapped beat sequence) ----
    dt = np.diff(beat_samples.astype(np.float64)) / fs  # length n-1
    rr = np.empty((m, len(RR_FEATURE_NAMES)), dtype=np.float64)
    eps = 1e-9
    for j, i in enumerate(sel):
        pre = dt[i - 1]
        post = dt[i]
        neigh = dt[max(0, i - 2):min(len(dt), i + 2)]
        med = float(np.median(neigh))
        prev2 = dt[i - 2] if i >= 2 else med
        next2 = dt[i + 1] if i + 1 < len(dt) else med
        rr[j] = [
            pre,
            post,
            med,
            pre / (med + eps),
            post / (med + eps),
            (pre + post) / (2.0 * med + eps),
            post - pre,
            pre / (post + eps),
            pre / (prev2 + eps),
            post / (next2 + eps),
        ]

    # ---- Fixed windows around annotated R peaks (both leads) ----
    offsets = np.arange(-PRE_SAMPLES, POST_SAMPLES + 1, dtype=int)
    if len(offsets) != WINDOW_SAMPLES:
        raise AssertionError("Beat window length mismatch")
    windows = rd.filtered[beat_samples[sel, None] + offsets[None, :], :]
    # shape (m, W, 2)
    qrs_lo = PRE_SAMPLES - int(round(QRS_PRE_S * fs))
    qrs_hi = PRE_SAMPLES + int(round(QRS_POST_S * fs))
    qrs = windows[:, qrs_lo:qrs_hi + 1, :]

    parts: list[np.ndarray] = []
    for lead in range(2):
        x = windows[:, :, lead]                    # (m, W)
        scale = np.max(np.abs(x), axis=1)
        scale_safe = np.maximum(scale, 1e-6)
        shape = x / scale_safe[:, None]
        abs_samp = resample_windows(x, n_waveform_points)
        shape_samp = resample_windows(shape, n_waveform_points)
        p2p = np.ptp(x, axis=1)
        rms = np.sqrt(np.mean(x * x, axis=1))
        q = qrs[:, :, lead]
        qrs_p2p = np.ptp(q, axis=1)
        qrs_energy = np.sum(q * q, axis=1)
        full_energy = np.sum(x * x, axis=1)
        qrs_energy_fraction = qrs_energy / (full_energy + eps)
        qrs_max_slope = np.max(np.abs(np.diff(q, axis=1)), axis=1) * fs
        zero_crossings = np.sum(
            np.diff(np.signbit(x - np.mean(x, axis=1, keepdims=True)), axis=1), axis=1
        ).astype(np.float64)
        descriptors = np.column_stack([
            scale,
            p2p,
            rms,
            qrs_p2p,
            qrs_energy,
            qrs_energy_fraction,
            qrs_max_slope,
            zero_crossings,
        ])
        parts.extend([abs_samp, shape_samp, descriptors])

    X = np.column_stack([rr] + parts).astype(np.float32)
    if X.shape[1] != len(FEATURE_NAMES):
        # Rebuild names for a non-default waveform length if ever requested.
        if n_waveform_points != N_WAVEFORM_POINTS:
            raise ValueError("Feature-name ordering mismatch for custom n_waveform_points")
        raise AssertionError(f"Feature count mismatch: {X.shape[1]} != {len(FEATURE_NAMES)}")
    if not np.isfinite(X).all():
        raise ValueError(f"{rd.record}: non-finite features produced")

    meta = pd.DataFrame({
        "record": rd.record,
        "ann_index": ann_indices[sel].astype(int),
        "beat_seq_index": sel.astype(int),
        "sample": beat_samples[sel].astype(int),
        "time_s": beat_samples[sel].astype(np.float64) / fs,
        "symbol": beat_symbols[sel].astype(str),
        "aami": beat_classes[sel].astype(str),
    })

    raw_symbols, raw_counts = np.unique(symbols, return_counts=True)
    unmapped = {
        str(s): int(c) for s, c in zip(raw_symbols, raw_counts)
        if str(s) not in AAMI_SYMBOL_TO_CLASS
    }
    included_classes = {c: int(np.sum(beat_classes[sel] == c)) for c in AAMI_CLASSES}
    n_boundary_dropped = n - len(candidates)  # first and last mapped beats
    n_window_dropped = int(len(candidates) - len(sel))
    stats = RecordStats(
        record=rd.record,
        n_samples=rd.n_samples,
        n_leads=rd.n_leads,
        lead_names=list(rd.sig_names),
        lead_units=list(rd.units),
        n_annotation_events=int(len(symbols)),
        n_unmapped_annotation_events=int(len(symbols) - int(mapped_mask.sum())),
        unmapped_symbol_counts=unmapped,
        n_mapped_beats=int(n),
        n_included_beats=int(m),
        n_boundary_beats_dropped=int(n_boundary_dropped),
        n_window_beats_dropped=int(n_window_dropped),
        class_counts_included=included_classes,
        signal_min_mv=float(np.min(rd.signal)),
        signal_max_mv=float(np.max(rd.signal)),
        filtered_min_mv=float(np.min(rd.filtered)),
        filtered_max_mv=float(np.max(rd.filtered)),
    )
    return X, meta.reset_index(drop=True), stats


def build_split(
    records: Iterable[str],
    data_dir: str | Path = DATA_DIR,
    n_waveform_points: int = N_WAVEFORM_POINTS,
) -> tuple[np.ndarray, pd.DataFrame, list[RecordStats]]:
    """Extract features for all records in a split (DS1 or DS2)."""
    xs: list[np.ndarray] = []
    metas: list[pd.DataFrame] = []
    stats: list[RecordStats] = []
    for record in records:
        rd = load_record(record, data_dir=data_dir)
        X, meta, st = extract_record_features(rd, n_waveform_points=n_waveform_points)
        xs.append(X)
        metas.append(meta)
        stats.append(st)
    X_all = np.vstack(xs).astype(np.float32)
    meta_all = pd.concat(metas, ignore_index=True)
    if not np.isfinite(X_all).all():
        raise ValueError("Non-finite values in concatenated feature matrix")
    return X_all, meta_all, stats
