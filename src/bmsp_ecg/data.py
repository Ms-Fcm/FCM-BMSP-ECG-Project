"""Raw MIT-BIH I/O, filtering and AAMI annotation utilities."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt

from .config import (
    AAMI_CLASSES,
    AAMI_SYMBOL_TO_CLASS,
    BANDPASS_HIGH_HZ,
    BANDPASS_LOW_HZ,
    DATA_DIR,
    FILTER_ORDER,
    FS,
)


def bandpass_filter(
    signal: np.ndarray,
    fs: float = FS,
    low_hz: float = BANDPASS_LOW_HZ,
    high_hz: float = BANDPASS_HIGH_HZ,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter along the time axis.

    Parameters
    ----------
    signal : array, shape (n_samples,) or (n_samples, n_leads)
    """
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError(f"Expected 1-D or 2-D signal, got shape {x.shape}")
    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, x, axis=0)
    return y


@dataclass
class RecordData:
    record: str
    signal: np.ndarray            # raw digital signal converted to mV by wfdb
    filtered: np.ndarray          # zero-phase 0.5-40 Hz band-pass output
    fs: int
    sig_names: list[str]
    units: list[str]
    ann_samples: np.ndarray
    ann_symbols: np.ndarray
    comments: list[str]

    @property
    def n_samples(self) -> int:
        return int(self.signal.shape[0])

    @property
    def n_leads(self) -> int:
        return int(self.signal.shape[1])


def load_record(
    record: str,
    data_dir: str | Path = DATA_DIR,
    filter_signal: bool = True,
) -> RecordData:
    """Read one local MIT-BIH record and its expert annotations."""
    data_dir = Path(data_dir)
    wfdb.rdheader(str(data_dir / record))  # clear error message if missing
    rec = wfdb.rdrecord(str(data_dir / record))
    ann = wfdb.read_annotations(str(data_dir / f"{record}.atr"))
    signal = np.asarray(rec.p_signal, dtype=np.float64)
    if signal.ndim != 2 or signal.shape[1] != 2:
        raise ValueError(f"{record}: expected two leads, got {signal.shape}")
    if not np.isfinite(signal).all():
        raise ValueError(f"{record}: non-finite samples in signal")
    if int(rec.fs) != FS:
        raise ValueError(f"{record}: expected fs={FS}, got {rec.fs}")
    if signal.shape[0] != 650000:
        raise ValueError(f"{record}: expected 650000 samples, got {signal.shape[0]}")
    filtered = bandpass_filter(signal, fs=rec.fs) if filter_signal else signal.copy()
    return RecordData(
        record=record,
        signal=signal,
        filtered=filtered,
        fs=int(rec.fs),
        sig_names=list(rec.sig_name),
        units=list(rec.units),
        ann_samples=np.asarray(ann.sample, dtype=np.int64),
        ann_symbols=np.asarray(ann.symbol, dtype=object),
        comments=list(ann.aux_note),
    )


def map_symbols_to_aami(symbols: Iterable[str]) -> np.ndarray:
    """Map annotation symbols to AAMI classes, using an empty string if unmapped."""
    return np.asarray([AAMI_SYMBOL_TO_CLASS.get(str(s), "") for s in symbols], dtype=object)


def annotation_symbol_counts(record: str, data_dir: str | Path = DATA_DIR) -> dict[str, int]:
    """Count raw annotation symbols without loading the waveform."""
    ann = wfdb.read_annotations(str(Path(data_dir) / f"{record}.atr"))
    symbols, counts = np.unique(np.asarray(ann.symbol, dtype=str), return_counts=True)
    return {str(s): int(c) for s, c in zip(symbols, counts)}


def aami_counts(record: str, data_dir: str | Path = DATA_DIR) -> dict[str, int]:
    """Count AAMI-mapped beat annotations for one record."""
    ann = wfdb.read_annotations(str(Path(data_dir) / f"{record}.atr"))
    mapped = map_symbols_to_aami(ann.symbol)
    return {c: int(np.sum(mapped == c)) for c in AAMI_CLASSES}
