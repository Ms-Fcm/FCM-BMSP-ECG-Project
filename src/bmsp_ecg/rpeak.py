"""Self-contained Pan-Tompkins-style R-peak detector (independent study).

This module implements the R-peak detection part of the BMSP ECG course
project.  It is deliberately self-contained: it reads only a raw ECG
waveform, never reference annotations, and every decision is a deterministic
function of the signal and one fixed parameter set (:class:`DetectorConfig`).
No per-record parameters are learned or tuned.

Algorithm (one lead)
--------------------
1.  Zero-phase 5-15 Hz Butterworth band-pass (order 3), which removes baseline
    wander and high-frequency muscle noise while preserving QRS energy
    (Pan & Tompkins, 1985).
2.  Five-point derivative, squaring and a 150 ms moving-window average ->
    a smooth "QRS energy" envelope.
3.  Every local maximum of the envelope (at least 120 ms apart) is a
    candidate event, with its envelope height and its maximum |derivative|.
4.  Adaptive thresholding in the spirit of Pan & Tompkins: running signal-peak
    level ``SPKI`` and noise-peak level ``NPKI`` (exponential update,
    beta = 0.125), ``threshold = NPKI + 0.25 * (SPKI - NPKI)``, a 200 ms
    refractory period and a T-wave gate (within 360 ms of the previous QRS a
    candidate whose maximum |derivative| is less than half of the previous
    QRS slope is rejected).
5.  Amplitude-aware refractory resolution: a candidate that lands inside the
    refractory period but is taller than the event that blocked it replaces
    that event.  This protects the true R peak against a preceding P/T wave
    or a partial QRS deflection that crossed the adaptive threshold.
6.  Search-back: when no QRS has been accepted for more than 1.66 x the median
    of the last eight RR intervals (and the gap is at most 3.5 x that median),
    the tallest pending noise candidate above 0.5 x the threshold is promoted.

Two-lead signals
----------------
The detector is run independently on every lead.  The "primary" lead is the
one whose accepted peaks have the larger median envelope height (a simple
signal-quality proxy); a secondary lead has to exceed that height by the
``lead_preference_margin`` factor to become primary.  All primary-lead
detections are kept.  A secondary-lead detection is added only when it is
not within the cross-lead refractory window of a primary detection and the
primary lead's envelope, within +/-30 ms of the candidate, reaches at least
20 % of the primary lead's median accepted peak height.  The fusion rule is
identical for every record; it uses no labels and no record identifiers.

The public entry point is :func:`detect_rpeaks`::

    from bmsp_ecg.rpeak import detect_rpeaks
    peaks = detect_rpeaks(signal, fs=360)   # signal: (n,) or (n, 2)

References
----------
Pan J, Tompkins WJ. A real-time QRS detection algorithm. IEEE Transactions on
Biomedical Engineering 1985;32(3):230-236. doi:10.1109/TBME.1985.325532
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

__all__ = [
    "DetectorConfig",
    "LeadDetection",
    "DetectionDetails",
    "detect_rpeaks",
    "detect_rpeaks_with_details",
    "qrs_envelope",
]

#: Pan & Tompkins (1985) five-point derivative kernel, scaled by 1/8.
_DERIVATIVE_KERNEL = np.array([2.0, 1.0, 0.0, -1.0, -2.0], dtype=np.float64) / 8.0


@dataclass(frozen=True)
class DetectorConfig:
    """Fixed detector parameters (identical for every record).

    Parameters marked "PT" follow Pan & Tompkins (1985); the remaining ones
    are fixed design choices of this implementation (see
    ``docs/rpeak_methods.md`` for how the small lead-fusion grid was chosen
    on DS1 only).
    """

    # --- preprocessing / envelope -------------------------------------
    low_hz: float = 5.0                  # PT band-pass lower cut-off
    high_hz: float = 15.0                # PT band-pass upper cut-off
    filter_order: int = 3                # Butterworth order (zero-phase)
    integration_s: float = 0.150         # PT moving-window integration (~150 ms)
    candidate_distance_s: float = 0.120  # minimum distance between candidate maxima
    slope_window_s: float = 0.060        # half width for the per-candidate slope
    # --- adaptive threshold / state machine ---------------------------
    refractory_s: float = 0.200          # PT refractory period (200 ms)
    init_s: float = 2.0                  # initialisation window for SPKI/NPKI
    threshold_alpha: float = 0.25        # PT: threshold = NPKI + alpha*(SPKI-NPKI)
    signal_level_beta: float = 0.125     # PT: SPKI <- beta*peak + (1-beta)*SPKI
    noise_level_beta: float = 0.125      # PT: NPKI <- beta*peak + (1-beta)*NPKI
    searchback_rr_frac: float = 1.66     # PT: RR_MISSED = 1.66 * RR average
    searchback_threshold_frac: float = 0.50  # PT: threshold2 = 0.5 * threshold1
    searchback_max_gap_rr: float = 3.5   # no search-back in gaps longer than this
    twave_window_s: float = 0.360        # PT: T-wave discrimination window
    twave_slope_frac: float = 0.50       # PT: slope < 0.5 * previous QRS slope
    replace_ratio: float = 1.00          # taller candidate replaces a refractory blocker
    # --- two-lead fusion ----------------------------------------------
    merge_tolerance_s: float = 0.100     # deduplication of secondary-only additions
    cross_lead_refractory_s: float = 0.200  # secondary detection guard vs primary
    lead_support_window_s: float = 0.030    # +/- window for primary-envelope support
    lead_support_frac: float = 0.20         # support >= frac * median primary height
    lead_preference_margin: float = 1.25    # secondary lead must be clearly taller


@dataclass
class LeadDetection:
    """Result of the single-lead detector."""

    peaks: np.ndarray        # (n_det,) int64 R-peak sample indices
    heights: np.ndarray      # envelope height at each accepted peak
    slopes: np.ndarray       # maximum |derivative| around each accepted peak
    searchback: np.ndarray   # bool, True if the peak was promoted by search-back
    integrated: np.ndarray   # the full moving-window-integrated envelope


@dataclass
class DetectionDetails:
    """Full output of :func:`detect_rpeaks_with_details`."""

    peaks: np.ndarray
    lead_detections: list
    lead_quality: list
    primary_lead: int
    n_leads: int
    config: DetectorConfig
    fs: float

    def as_summary(self) -> dict:
        """Small JSON-serialisable summary (without the large envelopes)."""
        return {
            "n_leads": int(self.n_leads),
            "primary_lead": int(self.primary_lead),
            "lead_quality_median_height": [float(q) for q in self.lead_quality],
            "n_lead_peaks": [int(len(ld.peaks)) for ld in self.lead_detections],
            "n_searchback": [int(np.sum(ld.searchback)) for ld in self.lead_detections],
            "n_peaks": int(len(self.peaks)),
            "fs": float(self.fs),
            "config": asdict(self.config),
        }


def _validate_config(cfg: DetectorConfig, fs: float) -> None:
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"fs must be a positive finite number, got {fs!r}")
    if not (0.0 < cfg.low_hz < cfg.high_hz < fs / 2.0):
        raise ValueError(
            "DetectorConfig requires 0 < low_hz < high_hz < fs/2; got "
            f"low_hz={cfg.low_hz}, high_hz={cfg.high_hz}, fs={fs}"
        )
    if cfg.filter_order < 1:
        raise ValueError("filter_order must be >= 1")
    for name in (
        "integration_s", "candidate_distance_s", "slope_window_s", "refractory_s",
        "init_s", "twave_window_s", "merge_tolerance_s",
        "cross_lead_refractory_s", "lead_support_window_s",
    ):
        if float(getattr(cfg, name)) <= 0:
            raise ValueError(f"{name} must be positive")
    for name in (
        "threshold_alpha", "signal_level_beta", "noise_level_beta",
        "twave_slope_frac", "lead_support_frac",
    ):
        value = float(getattr(cfg, name))
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must lie in [0, 1]")
    if cfg.searchback_rr_frac <= 1.0 or cfg.searchback_max_gap_rr <= 1.0:
        raise ValueError("search-back fractions must be > 1")
    if cfg.searchback_threshold_frac <= 0 or cfg.replace_ratio <= 0:
        raise ValueError("search-back threshold fraction and replace_ratio must be > 0")
    if cfg.lead_preference_margin < 1.0:
        raise ValueError("lead_preference_margin must be >= 1")


def _as_signal_2d(signal, fs) -> tuple:
    """Validate input and return a float64 (n_samples, n_leads) view."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    elif x.ndim != 2:
        raise ValueError(
            f"signal must have shape (n_samples,) or (n_samples, n_leads); got {x.shape}"
        )
    if x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"signal is empty: shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("signal contains non-finite samples (NaN or inf)")
    try:
        fs_value = float(fs)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ValueError(f"fs must be a positive finite number, got {fs!r}") from exc
    return x, fs_value


def qrs_envelope(signal, fs: float = 360, config: Optional[DetectorConfig] = None) -> tuple:
    """Return ``(bandpassed, derivative, integrated)`` for a single-lead signal.

    This exposes the Pan & Tompkins preprocessing stage for diagnostics and
    figures; it is not needed for ordinary detection.  ``signal`` must be a
    1-D array containing raw (unfiltered) ECG samples.
    """
    cfg = config or DetectorConfig()
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"qrs_envelope expects a 1-D single-lead signal, got shape {x.shape}")
    x = x[:, None]
    x, fs_value = _as_signal_2d(x, fs)
    _validate_config(cfg, fs_value)
    n = x.shape[0]
    if n < int(round(fs_value)):
        raise ValueError(
            f"signal too short: {n} samples, need at least one second ({int(round(fs_value))} samples)"
        )
    lead = _qrs_envelope_1d(x[:, 0], fs_value, cfg)
    filtered, derivative, squared, integrated = lead
    return filtered, derivative, integrated


def _qrs_envelope_1d(x: np.ndarray, fs: float, cfg: DetectorConfig) -> tuple:
    """Band-pass, differentiate, square and integrate one lead."""
    sos = butter(
        cfg.filter_order, [cfg.low_hz, cfg.high_hz], btype="bandpass", fs=fs, output="sos"
    )
    filtered = sosfiltfilt(sos, x)
    # Align the five-point derivative to the classic Pan & Tompkins stencil:
    # y[n] = (2x[n+2] + x[n+1] - x[n-1] - 2x[n-2]) / 8.
    full = np.convolve(filtered, _DERIVATIVE_KERNEL, mode="full")
    derivative = full[2:2 + filtered.size]
    squared = derivative * derivative
    window = max(1, int(round(cfg.integration_s * fs)))
    integrated = uniform_filter1d(squared, size=window, mode="nearest")
    return filtered, derivative, squared, integrated


def _lead_detect(x: np.ndarray, fs: float, cfg: DetectorConfig) -> LeadDetection:
    """Run the single-lead Pan-Tompkins-style detector on a 1-D signal."""
    _, derivative, _, integrated = _qrs_envelope_1d(x, fs, cfg)
    n = integrated.size
    if n < int(round(fs)):
        raise ValueError(
            f"signal too short: {n} samples, need at least one second ({int(round(fs))} samples)"
        )

    min_distance = max(1, int(round(cfg.candidate_distance_s * fs)))
    cand_idx, _ = find_peaks(integrated, distance=min_distance)

    slope_half = max(1, int(round(cfg.slope_window_s * fs)))
    max_abs_derivative = maximum_filter1d(
        np.abs(derivative), size=2 * slope_half + 1, mode="nearest"
    )
    cand_heights = integrated[cand_idx]
    cand_slopes = max_abs_derivative[cand_idx]

    refr = int(round(cfg.refractory_s * fs))
    init_len = min(n, int(round(cfg.init_s * fs)))
    spki = float(np.max(integrated[:init_len])) / 3.0
    npki = float(np.mean(integrated[:init_len])) / 2.0

    acc_t: list = []
    acc_h: list = []
    acc_s: list = []
    acc_sb: list = []
    rr: list = []
    pending: list = []  # noise/T-wave candidates (t, h, slope) since last QRS
    last_t = None
    last_s = 0.0

    def rr_reference():
        if not rr:
            return None
        return float(np.median(rr[-8:]))

    def add_qrs(t: int, h: float, sl: float, searchback: bool) -> None:
        nonlocal last_t, last_s, spki
        if last_t is not None:
            rr.append(t - last_t)
        spki = cfg.signal_level_beta * h + (1.0 - cfg.signal_level_beta) * spki
        acc_t.append(int(t))
        acc_h.append(float(h))
        acc_s.append(float(sl))
        acc_sb.append(bool(searchback))
        last_t = int(t)
        last_s = float(sl)

    for k in range(cand_idx.size):
        t = int(cand_idx[k])
        h = float(cand_heights[k])
        sl = float(cand_slopes[k])
        threshold1 = npki + cfg.threshold_alpha * (spki - npki)

        # ---- search-back for a missed beat --------------------------------
        if last_t is not None and len(rr) >= 2:
            rr_ref = rr_reference()
            while rr_ref is not None and (t - last_t) > cfg.searchback_rr_frac * rr_ref:
                gap = t - last_t
                if gap > cfg.searchback_max_gap_rr * rr_ref:
                    break
                threshold2 = cfg.searchback_threshold_frac * threshold1
                best = None
                for j in range(len(pending) - 1, -1, -1):
                    pt, ph, psl = pending[j]
                    if pt <= last_t + refr or pt >= t - refr:
                        continue
                    if ph > threshold2 and (best is None or ph > best[1]):
                        best = (pt, ph, psl)
                if best is None:
                    break
                pt, ph, psl = best
                pending = [p for p in pending if p[0] > pt]
                add_qrs(pt, ph, psl, True)
                rr_ref = rr_reference()

        # ---- refractory period with amplitude-aware replacement -----------
        if last_t is not None and (t - last_t) < refr:
            if h > cfg.replace_ratio * acc_h[-1]:
                if rr:
                    rr.pop()
                acc_t.pop()
                acc_h.pop()
                acc_s.pop()
                acc_sb.pop()
                last_t = acc_t[-1] if acc_t else None
                last_s = acc_s[-1] if acc_s else 0.0
                add_qrs(t, h, sl, False)
                pending = []
            else:
                npki = cfg.noise_level_beta * h + (1.0 - cfg.noise_level_beta) * npki
            continue

        # ---- threshold classification and T-wave rejection -----------------
        is_qrs = h > threshold1
        if (
            is_qrs
            and last_t is not None
            and (t - last_t) < cfg.twave_window_s * fs
            and sl < cfg.twave_slope_frac * last_s
        ):
            is_qrs = False

        if is_qrs:
            add_qrs(t, h, sl, False)
            pending = []
        else:
            npki = cfg.noise_level_beta * h + (1.0 - cfg.noise_level_beta) * npki
            pending.append((t, h, sl))
            if len(pending) > 400:  # memory guard; far longer than any RR gap
                pending = pending[-400:]

    peaks = np.asarray(acc_t, dtype=np.int64)
    return LeadDetection(
        peaks=peaks,
        heights=np.asarray(acc_h, dtype=np.float64),
        slopes=np.asarray(acc_s, dtype=np.float64),
        searchback=np.asarray(acc_sb, dtype=bool),
        integrated=integrated,
    )


def _fuse_leads(leads: list, fs: float, cfg: DetectorConfig) -> tuple:
    """Return ``(peaks, primary_lead, qualities, n_added)`` for 1..n leads."""
    n_leads = len(leads)
    qualities = [
        float(np.median(ld.heights)) if ld.heights.size else 0.0 for ld in leads
    ]

    # Primary lead: channel 0 is kept unless another channel is clearly stronger
    # (median accepted envelope height above the preference margin).
    primary = 0
    for j in range(1, n_leads):
        if qualities[j] > cfg.lead_preference_margin * qualities[primary]:
            primary = j

    base = np.asarray(leads[primary].peaks, dtype=np.int64)
    if n_leads == 1:
        return base.copy(), primary, qualities, 0

    q_primary = qualities[primary]
    guard = int(round(max(cfg.merge_tolerance_s, cfg.cross_lead_refractory_s) * fs))
    half = int(round(cfg.lead_support_window_s * fs))
    primary_env = leads[primary].integrated

    additions: list = []
    for j, other in enumerate(leads):
        if j == primary:
            continue
        for t in other.peaks:
            t = int(t)
            pos = int(np.searchsorted(base, t))
            near = False
            for kk in (pos - 1, pos):
                if 0 <= kk < base.size and abs(int(base[kk]) - t) <= guard:
                    near = True
            if near:
                continue
            if q_primary <= 0.0:
                continue
            a = max(0, t - half)
            b = min(primary_env.size, t + half + 1)
            support = float(np.max(primary_env[a:b])) / q_primary
            if support >= cfg.lead_support_frac:
                additions.append(t)

    if additions:
        additions = np.sort(np.asarray(additions, dtype=np.int64))
        merge_guard = int(round(cfg.merge_tolerance_s * fs))
        dedup = [int(additions[0])]
        for t in additions[1:]:
            if int(t) - dedup[-1] > merge_guard:
                dedup.append(int(t))
        peaks = np.sort(np.concatenate([base, np.asarray(dedup, dtype=np.int64)]))
        n_added = len(dedup)
    else:
        peaks = base.copy()
        n_added = 0
    return peaks, primary, qualities, n_added


def detect_rpeaks_with_details(
    signal, fs: float = 360, config: Optional[DetectorConfig] = None
) -> DetectionDetails:
    """Detect R peaks and return the full per-lead diagnostics.

    Parameters
    ----------
    signal : array-like, shape (n_samples,) or (n_samples, n_leads)
        Raw, unfiltered ECG in mV.  With two columns the detector runs on each
        column independently and fuses the two peak lists (see module notes).
        For MIT-BIH the first column is the primary channel (MLII in the 44
        protocol records except 114, where it is V5).
    fs : float
        Sampling frequency in Hz (default 360, the MIT-BIH rate).
    config : DetectorConfig, optional
        Parameter set; defaults to the fixed :class:`DetectorConfig` values.

    Returns
    -------
    DetectionDetails
        ``peaks`` holds the final sorted int64 R-peak sample indices;
        ``lead_detections`` holds the per-lead results.
    """
    cfg = config or DetectorConfig()
    x, fs_value = _as_signal_2d(signal, fs)
    _validate_config(cfg, fs_value)
    n_leads = x.shape[1]
    leads = [_lead_detect(x[:, j], fs_value, cfg) for j in range(n_leads)]
    peaks, primary, qualities, _ = _fuse_leads(leads, fs_value, cfg)
    return DetectionDetails(
        peaks=np.asarray(peaks, dtype=np.int64),
        lead_detections=leads,
        lead_quality=qualities,
        primary_lead=int(primary),
        n_leads=int(n_leads),
        config=cfg,
        fs=fs_value,
    )


def detect_rpeaks(signal, fs: float = 360, config: Optional[DetectorConfig] = None) -> np.ndarray:
    """Detect R-peak sample indices in a raw ECG signal.

    Parameters
    ----------
    signal : array-like, shape (n_samples,) or (n_samples, n_leads)
        Raw (unfiltered) ECG samples in mV.  A 2-D array is treated as
        ``(n_samples, n_leads)``; each lead is processed independently and
        the detection lists are fused as described in the module docstring.
        For MIT-BIH, pass the two channels as ``(650000, 2)``.
    fs : float
        Sampling frequency in Hz.  Default 360 (MIT-BIH).
    config : DetectorConfig, optional
        Fixed parameter set.  The default is the configuration evaluated in
        ``scripts/evaluate_rpeaks.py``.

    Returns
    -------
    numpy.ndarray
        One-dimensional, strictly increasing ``int64`` array of R-peak sample
        indices (``0 <= index < n_samples``).  Empty if no QRS is detected.

    Notes
    -----
    * The function never sees or uses the reference annotations: detection
      depends only on ``signal``, ``fs`` and the fixed configuration.
    * The signal must contain at least one second of data and at least one
      finite sample; non-finite values raise ``ValueError``.
    * The detector is deterministic: repeated calls on the same input return
      byte-identical arrays (no random numbers are used anywhere).
    """
    return detect_rpeaks_with_details(signal, fs=fs, config=config).peaks
