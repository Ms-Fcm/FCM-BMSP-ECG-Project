#!/usr/bin/env python
"""Fast acquisition and project integrity check (no model training).

Run after scripts/download_data.py:
    .\\.venv\\Scripts\\python.exe scripts/smoke_check.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import wfdb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bmsp_ecg.config import (  # noqa: E402
    ALL_RECORDS,
    DATA_DIR,
    DS1_RECORDS,
    DS2_RECORDS,
    FS,
    PACED_RECORDS_EXCLUDED,
)

REQUIRED_MODULES = ["wfdb", "numpy", "scipy", "pandas", "sklearn", "matplotlib", "joblib", ]


def main() -> int:
    print("SMOKE CHECK: MIT-BIH ECG project")
    print(f"Project root: {ROOT}")
    print(f"Data directory: {DATA_DIR}")
    errors: list[str] = []

    for mod in REQUIRED_MODULES:
        try:
            m = __import__(mod)
            print(f"[ok] import {mod} {getattr(m, '__version__', '')}".rstrip())
        except Exception as exc:  # noqa: BLE001
            errors.append(f"import {mod}: {exc}")

    manifest = DATA_DIR / "RECORDS"
    if not manifest.exists():
        print(f"[FAIL] missing {manifest}; run scripts/download_data.py")
        return 1
    records = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[ok] RECORDS manifest: {len(records)} records")
    if sorted(records) != sorted(ALL_RECORDS):
        errors.append("RECORDS manifest does not contain the expected 48 records")
    if len(DS1_RECORDS) != 22 or len(DS2_RECORDS) != 22 or set(DS1_RECORDS) & set(DS2_RECORDS):
        errors.append("DS1/DS2 record lists malformed or overlapping")
    if sorted(DS1_RECORDS + DS2_RECORDS + PACED_RECORDS_EXCLUDED) != sorted(records):
        errors.append("DS1 + DS2 + paced records do not partition the 48 records")

    missing_files = []
    bad_headers = []
    n_ann = 0
    for rec in records:
        for ext in (".dat", ".hea", ".atr"):
            p = DATA_DIR / f"{rec}{ext}"
            if not p.exists() or p.stat().st_size == 0:
                missing_files.append(p.name)
        try:
            h = wfdb.rdheader(str(DATA_DIR / rec))
            if int(h.fs) != FS or h.n_sig != 2 or int(h.sig_len) != 650000:
                bad_headers.append(rec)
            a = wfdb.read_annotations(str(DATA_DIR / f"{rec}.atr"))
            n_ann += len(a.sample)
        except Exception as exc:  # noqa: BLE001
            bad_headers.append(f"{rec}: {exc}")
    if missing_files:
        errors.append(f"missing record files: {missing_files[:5]}")
    if bad_headers:
        errors.append(f"bad headers/annotations: {bad_headers[:5]}")
    print(f"[ok] record files present: {len(records) * 3 - len(missing_files)}/144")
    print(f"[ok] headers/annotations load: {len(records) - len(bad_headers)}/48; annotation markers={n_ann}")
    if n_ann != 112647:
        errors.append(f"unexpected annotation marker count: {n_ann} (expected 112647)")

    sha_manifest = DATA_DIR / "SHA256SUMS.txt"
    if sha_manifest.exists():
        expected = {}
        for line in sha_manifest.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if (len(parts) == 2 and parts[1].endswith((".dat", ".hea", ".atr"))
                    and Path(parts[1]).stem in records):
                expected[parts[1]] = parts[0]
        checked, mismatched = 0, []
        for name, expected_hash in expected.items():
            p = DATA_DIR / name
            if not p.exists():
                continue
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            checked += 1
            if h != expected_hash:
                mismatched.append(name)
        print(f"[ok] SHA-256 verified {checked}/{len(expected)} record files; mismatches={len(mismatched)}")
        if checked != 144 or mismatched:
            errors.append(f"SHA-256 verification issue: checked={checked}, mismatched={mismatched[:5]}")
    else:
        print("[warn] SHA256SUMS.txt not present; skipping hash verification")

    # Tiny in-memory feature sanity check (does not rely on the dataset).
    from bmsp_ecg.data import bandpass_filter
    fs = FS
    t = np.arange(fs * 12) / fs
    x = np.sin(2 * np.pi * 5 * t)[:, None]
    y = bandpass_filter(x, fs=fs)
    if y.shape != x.shape or not np.isfinite(y).all() or float(np.std(y)) < 0.2:
        errors.append("bandpass filter sanity check failed")
    else:
        print("[ok] bandpass filter sanity check")

    if errors:
        print("\nSMOKE CHECK FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print("\nSMOKE CHECK PASSED (dataset ready for scripts/run_pipeline.py)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
