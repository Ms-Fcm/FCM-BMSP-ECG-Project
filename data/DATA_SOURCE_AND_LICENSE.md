# MIT-BIH Arrhythmia Database v1.0.0 — source, licence and local verification

## Source

| Field | Value |
|---|---|
| Dataset | MIT-BIH Arrhythmia Database, version 1.0.0 (PhysioNet) |
| Project page | https://physionet.org/content/mitdb/1.0.0/ (accessed 2026-12-16) |
| DOI | [10.13026/C2F305](https://doi.org/10.13026/C2F305) — resolved to the v1.0.0 project page and confirmed there |
| Creators | George Moody, Roger Mark |
| Recommended citation | Moody, G., & Mark, R. (2005). *MIT-BIH Arrhythmia Database* (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2F305 (RRID:SCR_007345) |
| Original publication | Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng Med Biol Mag.* 2001 May–Jun;20(3):45–50. doi:10.1109/51.932724 (PMID 11446209), as listed on the PhysioNet page |
| Files source | https://physionet.org/files/mitdb/1.0.0/ (manifests) and the official ZIP https://physionet.org/content/mitdb/get-zip/1.0.0/ (served from `physionet-open.s3.amazonaws.com/mitdb/mitdb-1.0.0.zip`) |
| Downloaded (UTC) | 2026-12-16T03:35:58+00:00 — see `data/download_receipt.json` |
| Official archive | `data/downloads/mitdb-1.0.0.zip` — 77,030,320 bytes, SHA-256 `47b26926927c11bd9174154d367c811afc1b186f650f8a205931ca8c520f0a87` |

## Licence (verified on PhysioNet)

The PhysioNet v1.0.0 project page and its licence page list this dataset under the
**Open Data Commons Attribution License v1.0 (ODC-By 1.0)**:

- Licence page: https://physionet.org/content/mitdb/view-license/1.0.0/
- Licence text: https://opendatacommons.org/licenses/by/1-0/

ODC-By 1.0 permits sharing, modification and commercial use subject to attribution
(see the licence text for the full terms). It covers the database; individual
contents may carry other rights (§2.4 of the licence).

**Attribution notice for produced works (ODC-By 1.0, §4.3):**

> Contains information from the MIT-BIH Arrhythmia Database v1.0.0, available at
> https://physionet.org/content/mitdb/1.0.0/, which is made available under the
> Open Data Commons Attribution License v1.0
> (https://opendatacommons.org/licenses/by/1-0/).

Raw data are **not** redistributed in this repository: `data/mitdb/` and
`data/downloads/` are gitignored. Use `scripts/download_data.py` to obtain the data
from PhysioNet, and cite the dataset (above) in any publication or report.

## What was downloaded

- `data/mitdb/{record}.dat`, `.hea`, `.atr` for all 48 records in the official
  `RECORDS` manifest = **144 record files** (`93,600,000` bytes of `.dat`).
- `data/mitdb/RECORDS` and `data/mitdb/SHA256SUMS.txt` — the official manifests
  fetched from https://physionet.org/files/mitdb/1.0.0/.
- `data/downloads/mitdb-1.0.0.zip` — the official archive (kept for provenance;
  can be deleted after extraction).
- `data/download_receipt.json` — per-record verification facts and archive hash.

## Local verification

- All 144 record files match the SHA-256 hashes in PhysioNet's
  https://physionet.org/files/mitdb/1.0.0/SHA256SUMS.txt.
- `wfdb 6.3.0` loads every record and its `atr` annotations: 2 channels, 360 Hz,
  650,000 samples per channel (1,805.56 s = 30 min 5.56 s), no non-finite samples;
  112,647 annotation markers in total.
- Leads: MLII/V1 in 40 records; MLII/V2 in 103 and 117; MLII/V4 in 124;
  MLII/V5 in 100 and 123; V5/MLII in 114; V5/V2 in 102 and 104.
- All 96 channels: gain 200 ADC units/mV, baseline 1024, units mV; 11-bit resolution
  over a 10 mV range per the PhysioNet description.
- Re-running `scripts/download_data.py` is idempotent: it re-verifies hashes and
  downloads nothing when the 144 files are already valid.

## Notes from the PhysioNet page

- 48 records from 47 subjects (records 201 and 202 are the same subject); the
  recordings were collected at Beth Israel Hospital between 1975 and 1979 and
  digitized at 360 samples/s per channel (11-bit, 10 mV range).
- The current `102.atr` includes a 2018 correction (annotation index 1991 moved to
  sample 590262; the old copy is retained on PhysioNet as `102-0.atr`). The local
  v1.0.0 files are the current, SHA-256-verified versions.
- The de Chazal (2004) DS1/DS2 protocol excludes the four paced records
  102, 104, 107, 217; see `docs/eda_summary.md` for the exact record lists and counts.

## Reproduce the download

```powershell
.\.venv\Scripts\python.exe scripts\download_data.py
```
