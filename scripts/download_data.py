#!/usr/bin/env python3
"""Download and verify the complete MIT-BIH Arrhythmia Database v1.0.0.

Source : https://physionet.org/content/mitdb/1.0.0/
DOI    : 10.13026/C2F305
Files  : data/mitdb/{record}.{dat,hea,atr} for all 48 records (144 files),
         plus the official RECORDS and SHA256SUMS.txt manifests.

The script is idempotent and safe to re-run:
  * it downloads the official SHA256SUMS.txt and RECORDS manifest,
  * keeps any local record file whose SHA-256 already matches the manifest,
  * otherwise downloads the official 77 MB zip archive once (resumable
    ``.part`` file, retries with backoff) and extracts the missing files,
  * falls back to per-record ``wfdb.dl_files`` downloads if the zip fails,
  * verifies every SHA-256 and loads every record + annotation with wfdb
    (2 channels, 360 Hz, 650000 samples -> 30 min 5.56 s each),
  * writes data/download_receipt.json with the verification results.

Run from the project root:
    .\\.venv\\Scripts\\python.exe scripts\\download_data.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "mitdb"
DOWNLOAD_DIR = ROOT / "data" / "downloads"
RECEIPT_PATH = ROOT / "data" / "download_receipt.json"
BASE_URL = "https://physionet.org/files/mitdb/1.0.0"
ZIP_URL = "https://physionet.org/content/mitdb/get-zip/1.0.0/"
ZIP_PATH = DOWNLOAD_DIR / "mitdb-1.0.0.zip"
USER_AGENT = "bmsp-ecg-project/1.0 (MIT-BIH download script)"

# Exactly the 48 records listed in the official RECORDS manifest.
EXPECTED_RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107",
    "108", "109", "111", "112", "113", "114", "115", "116",
    "117", "118", "119", "121", "122", "123", "124", "200",
    "201", "202", "203", "205", "207", "208", "209", "210",
    "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]
EXTS = (".dat", ".hea", ".atr")

# Official record format (checked after download; see verify_with_wfdb).
EXPECTED_FS = 360
EXPECTED_N_SIG = 2
EXPECTED_SIG_LEN = 650000


def log(msg: str) -> None:
    print(msg, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _request(url: str, method: str = "GET", headers: dict | None = None):
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    return urllib.request.Request(url, method=method, headers=req_headers)


def fetch_text(url: str, retries: int = 5, timeout: int = 60) -> str:
    """GET a small text resource with retries and exponential backoff."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(_request(url), timeout=timeout) as r:
                return r.read().decode("utf-8")
        except Exception as exc:  # noqa: BLE001 - network errors are retried
            last_err = exc
            wait = min(2 ** attempt, 20)
            log(f"  [warn] GET {url} failed (attempt {attempt}/{retries}): {exc!r}; retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Could not fetch {url}: {last_err!r}")


def download_file(url: str, dest: Path, retries: int = 5, timeout: int = 120,
                  min_bytes: int = 1) -> str | None:
    """Streaming, resumable download to ``dest``; returns SHA-256 of content."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={have}-"} if have > 0 else {}
            with urllib.request.urlopen(_request(url, headers=headers), timeout=timeout) as r:
                status = getattr(r, "status", 200)
                total = r.headers.get("Content-Length")
                total = int(total) + have if (total and status == 206) else (int(total) if total else None)
                if have > 0 and status != 206:
                    have = 0  # server ignored Range: restart cleanly
                mode = "ab" if have > 0 else "wb"
                n = have
                t0 = time.time()
                last_report = t0
                with open(part, mode) as fh:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        n += len(chunk)
                        now = time.time()
                        if now - last_report >= 10:
                            speed = n / max(now - t0, 1e-9) / 1e6
                            if total:
                                log(f"  {dest.name}: {n / 1e6:.1f}/{total / 1e6:.1f} MB "
                                    f"({100 * n / total:.0f}%) at {speed:.1f} MB/s")
                            else:
                                log(f"  {dest.name}: {n / 1e6:.1f} MB at {speed:.1f} MB/s")
                            last_report = now
            size = part.stat().st_size
            if size < min_bytes:
                raise IOError(f"downloaded only {size} bytes (< {min_bytes})")
            if total is not None and size != total:
                raise IOError(f"incomplete download: {size} of {total} bytes")
            part.replace(dest)
            log(f"  saved {dest.relative_to(ROOT)} ({size / 1e6:.1f} MB)")
            return sha256_file(dest)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            wait = min(2 ** attempt, 20)
            log(f"  [warn] download attempt {attempt}/{retries} failed: {exc!r}; retrying in {wait}s")
            time.sleep(wait)
    log(f"  [error] could not download {url}: {last_err!r}")
    return None


def load_manifests(refresh: bool = False) -> tuple[list[str], dict[str, str]]:
    """Fetch official RECORDS + SHA256SUMS.txt (cached under data/mitdb/)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cached_records = DATA_DIR / "RECORDS"
    cached_sums = DATA_DIR / "SHA256SUMS.txt"
    for name, cache in (("RECORDS", cached_records), ("SHA256SUMS.txt", cached_sums)):
        try:
            text = fetch_text(f"{BASE_URL}/{name}")
            cache.write_text(text, encoding="utf-8")
            log(f"  fetched manifest {name} ({len(text.splitlines())} lines)")
        except Exception as exc:  # noqa: BLE001
            if cache.exists() and not refresh:
                log(f"  [warn] could not refresh {name} ({exc!r}); using cached copy")
            else:
                raise
    records = [ln.strip() for ln in (DATA_DIR / "RECORDS").read_text(encoding="utf-8").splitlines()
               if ln.strip() and not ln.startswith("#")]
    sums: dict[str, str] = {}
    for ln in (DATA_DIR / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) == 2 and len(parts[0]) == 64:
            sums[parts[1].lstrip("*")] = parts[0]
    return records, sums


def needed_names(records: list[str]) -> list[str]:
    return [rec + ext for rec in records for ext in EXTS]


def check_local(records: list[str], sums: dict[str, str]) -> tuple[list[str], list[str]]:
    """Return (ok_files, problem_files) against the official hash manifest."""
    ok, bad = [], []
    for name in needed_names(records):
        p = DATA_DIR / name
        expected = sums.get(name)
        if expected is None:
            bad.append(f"{name} (not in SHA256SUMS.txt)")
        elif not p.exists():
            bad.append(f"{name} (missing)")
        elif sha256_file(p) != expected:
            bad.append(f"{name} (sha256 mismatch)")
        else:
            ok.append(name)
    return ok, bad


def extract_zip(records: list[str]) -> None:
    """Download the official zip and extract only the 144 required members."""
    wanted = set(needed_names(records))
    if not ZIP_PATH.exists():
        log(f"Downloading official archive {ZIP_URL} ...")
        digest = download_file(ZIP_URL, ZIP_PATH, retries=6, timeout=180, min_bytes=50_000_000)
        if digest is None:
            raise RuntimeError("zip download failed")
        log(f"  zip sha256 = {digest}")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        members = zf.namelist()
        log(f"  zip contains {len(members)} entries; extracting required {len(wanted)} files")
        found = 0
        for info in zf.infolist():
            if info.is_dir():
                continue
            base = posixpath.basename(info.filename.replace("\\", "/"))
            if base in wanted:
                target = DATA_DIR / base
                tmp = target.with_name(target.name + ".tmp")
                with zf.open(info) as src, open(tmp, "wb") as dst:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        dst.write(chunk)
                tmp.replace(target)
                found += 1
        if found != len(wanted):
            log(f"  [warn] zip supplied {found}/{len(wanted)} required files; will fall back per file")


def wfdb_fallback(records: list[str], names: list[str]) -> None:
    """Per-record download via wfdb as a fallback when the zip is unavailable."""
    import wfdb  # imported lazily so manifest checks work without wfdb

    log(f"Falling back to wfdb.dl_files for {len(names)} files ...")
    for i, name in enumerate(names, 1):
        rec: list[str] = []
        for attempt in range(1, 4):
            try:
                wfdb.dl_files("mitdb", str(DATA_DIR), [name], keep_subdirs=False, overwrite=True)
                break
            except Exception as exc:  # noqa: BLE001
                log(f"  [warn] wfdb.dl_files {name} attempt {attempt} failed: {exc!r}")
                time.sleep(2 ** attempt)
        if i % 12 == 0 or i == len(names):
            log(f"  wfdb fallback progress: {i}/{len(names)}")


def verify_with_wfdb(records: list[str]) -> list[dict]:
    """Load every record + annotation with wfdb and record format facts."""
    import numpy as np
    import wfdb

    facts = []
    for i, rec in enumerate(records, 1):
        # wfdb 6.3 API: read_record(layout="uniform") -> RecordData; annotations via
        # read_annotations(annotator="atr").
        record = wfdb.read_record(str(DATA_DIR / rec), layout="uniform")
        ann = wfdb.read_annotations(str(DATA_DIR / rec), annotator="atr")
        meta = record.metadata
        sig = np.asarray(record.signals.values, dtype=float)
        assert meta.n_signals == EXPECTED_N_SIG, f"{rec}: n_sig={meta.n_signals}"
        assert float(meta.fs) == EXPECTED_FS, f"{rec}: fs={meta.fs}"
        assert meta.n_frames == EXPECTED_SIG_LEN, f"{rec}: sig_len={meta.n_frames}"
        assert sig.shape == (meta.n_frames, meta.n_signals), f"{rec}: signal shape {sig.shape}"
        assert np.isfinite(sig).all(), f"{rec}: non-finite samples"
        assert len(ann.sample) > 0 and len(ann.symbol) == len(ann.sample), f"{rec}: bad annotations"
        assert np.all(np.diff(ann.sample) > 0), f"{rec}: annotation samples not strictly increasing"
        facts.append({
            "record": rec,
            "n_sig": int(meta.n_signals),
            "fs": float(meta.fs),
            "sig_len": int(meta.n_frames),
            "duration_s": float(meta.n_frames / meta.fs),
            "sig_name": [s.name for s in meta.signals],
            "units": [s.units for s in meta.signals],
            "n_annotations": int(len(ann.sample)),
            "n_ann_symbol_types": int(len(set(ann.symbol))),
        })
        if i == 1 or i % 8 == 0 or i == len(records):
            log(f"  wfdb verified {i}/{len(records)} records")
    return facts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true",
                    help="ignore local record files and re-extract all of them from the archive")
    ap.add_argument("--skip-wfdb-verify", action="store_true",
                    help="skip the slow full wfdb load verification")
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    log("[1/4] Loading official manifests ...")
    records, sums = load_manifests(refresh=args.force)
    if sorted(records) != sorted(EXPECTED_RECORDS) or len(records) != 48:
        raise SystemExit(f"Unexpected RECORDS manifest: {len(records)} records"
                         f" (expected the canonical 48)")
    log(f"  RECORDS lists {len(records)} records (matches canonical list)")

    if args.force:
        for name in needed_names(records):
            p = DATA_DIR / name
            if p.exists():
                p.unlink()

    ok, bad = check_local(records, sums)
    log(f"[2/4] Local hash check: {len(ok)}/144 files valid, {len(bad)} missing/corrupt")
    if bad:
        for b in bad[:10]:
            log(f"  needs download: {b}")
        if len(bad) > 10:
            log(f"  ... and {len(bad) - 10} more")

    if bad:
        try:
            log("[3/4] Fetching missing files from the official zip archive ...")
            extract_zip(records)
        except Exception as exc:  # noqa: BLE001
            log(f"  [warn] archive route failed: {exc!r}")
        ok, bad = check_local(records, sums)
        if bad:
            # Try wfdb per file for whatever remains missing or mismatched.
            still = [b.split(" ")[0] for b in bad]
            wfdb_fallback(records, still)
            ok, bad = check_local(records, sums)
        if bad:
            raise SystemExit("Verification failed for: " + ", ".join(bad))
    else:
        log("[3/4] All record files already present and hash-verified; nothing to download")

    log(f"[4/4] SHA-256 verified all {len(ok)} record files against PhysioNet SHA256SUMS.txt")
    for name in needed_names(records):
        assert sha256_file(DATA_DIR / name) == sums[name]

    facts = []
    if not args.skip_wfdb_verify:
        facts = verify_with_wfdb(records)
        total_ann = sum(f["n_annotations"] for f in facts)
        log(f"  wfdb loaded all {len(facts)} records: {total_ann} annotations total; "
            f"fs=360, n_sig=2, sig_len=650000 (30 min 5.56 s) in every record")
        lead_sets: dict[str, int] = {}
        for f in facts:
            key = " / ".join(f["sig_name"])
            lead_sets[key] = lead_sets.get(key, 0) + 1
        log("  lead name combinations: " + "; ".join(f"{k} x{v}" for k, v in sorted(lead_sets.items())))

    receipt = {
        "dataset": "MIT-BIH Arrhythmia Database",
        "version": "1.0.0",
        "doi": "10.13026/C2F305",
        "physionet_url": "https://physionet.org/content/mitdb/1.0.0/",
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "records": records,
        "n_records": len(records),
        "record_files": needed_names(records),
        "n_record_files": len(needed_names(records)),
        "manifest_files": ["RECORDS", "SHA256SUMS.txt"],
        "sha256_verified_against": f"{BASE_URL}/SHA256SUMS.txt",
        "all_sha256_verified": True,
        "archive": {
            "url": ZIP_URL,
            "path": str(ZIP_PATH.relative_to(ROOT)),
            "bytes": ZIP_PATH.stat().st_size if ZIP_PATH.exists() else None,
            "sha256": sha256_file(ZIP_PATH) if ZIP_PATH.exists() else None,
        },
        "record_facts": facts,
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {RECEIPT_PATH.relative_to(ROOT)}")
    log("DONE: MIT-BIH Arrhythmia Database v1.0.0 is complete and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
