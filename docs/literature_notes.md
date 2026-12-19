# Literature, protocol and citation verification notes

**Task:** task-2 (owner: lit-protocol) · **Verification / access date: 16 December 2026**
**Companion files:** [`docs/references_verified.md`](references_verified.md) (IEEE-style list + BibTeX), [`results/reference_check.json`](../results/reference_check.json) (machine-readable checks).

> These notes record **what was actually verified, from where, and with what caveats**. Evidence is ranked:
> (1) publisher/PhysioNet/DOI/Crossref/DataCite/PubMed records and the local WFDB files; (2) peer-reviewed open-access
> summaries; (3) implementation code. Where a paywalled primary text could not be read, that is stated explicitly.
> Nothing in this file should be turned into a stronger claim than the wording below supports.

---

## 1. One-page summary for the report

| Item | Verified value | Citation key |
|---|---|---|
| MIT-BIH original paper | *The impact of the MIT-BIH Arrhythmia Database*, IEEE Eng. Med. Biol. Mag. **20**(3):45–50, May–Jun 2001, DOI 10.1109/51.932724, PMID 11446209 | `moody2001mitdb` |
| Dataset (v1.0.0) | MIT-BIH Arrhythmia Database, version 1.0.0, PhysioNet, 2005, DOI **10.13026/C2F305**, licence **ODC-By 1.0**; 48 records / 47 subjects / 2 leads / 360 Hz / ~30 min / 11-bit over 10 mV | `mitdb2005` |
| PhysioNet platform | *PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals*, Circulation **101**(23):e215–e220, 2000, DOI 10.1161/01.CIR.101.23.e215 | `goldberger2000` |
| Inter-patient split | de Chazal, O'Dwyer & Reilly, IEEE Trans. Biomed. Eng. **51**(7):1196–1206, Jul. 2004, DOI 10.1109/TBME.2004.827359; 44 non-paced records → DS1 (22) / DS2 (22); exclude **102, 104, 107, 217** | `dechazal2004` |
| Follow-up (not Physiol. Meas.) | de Chazal & Reilly, *A patient-adapting heartbeat classifier…*, IEEE Trans. Biomed. Eng. **53**(12):2535–2543, Dec. 2006, DOI 10.1109/TBME.2006.883802 | `dechazal2006` |
| QRS detection | Pan & Tompkins, IEEE Trans. Biomed. Eng. **BME-32**(3):**230–236**, Mar. 1985, DOI 10.1109/TBME.1985.325532 (**not** 230–237) | `pantompkins1985` |
| Standard | ANSI/AAMI EC57:2012/(R)2020, *Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms*, AAMI, approved 18 Dec 2012, reaffirmed 9 Oct 2020, DOI 10.2345/9781570204784 | `aamiEC57` |
| Recent review | Silva et al., Res. Biomed. Eng. **42**(3), Art. no. 42, 2026, DOI 10.1007/s42600-026-00485-z (preprint arXiv:2503.07276) | `silva2026` |
| EC57 metrics in practice | Sadrawi et al., Sensors **17**(11):2445, 2017, DOI 10.3390/s17112445 — uses Se, +P, FPR for SVEB and VEB per EC57:2012; footnote excludes 102/104/107/217 | `sadrawi2017` |
| Survey | Luz, Schwartz, Cámara-Chávez & Menotti, Comput. Methods Programs Biomed. **127**:144–164, 2016, DOI 10.1016/j.cmpb.2015.12.008 | `luz2016` |

**Bottom line for the Methods section**

- Dataset: MIT-BIH Arrhythmia Database v1.0.0; 48 records from 47 subjects (201 and 202 are the same subject), 2 channels,
  360 Hz, 650,000 samples (30.09 min), 11-bit ADC over a 10 mV span, stored with gain 200 ADC units/mV. Licence ODC-By 1.0.
  Cite `mitdb2005` and `moody2001mitdb` (and `goldberger2000` for PhysioNet).
- Protocol: follow the de Chazal (2004) inter-patient split over 44 non-paced records; do **not** use 102, 104, 107, 217.
  DS1 is for training/model selection, DS2 is held out for testing.
- Mapping: `N = {N,L,R,e,j}`, `S = {A,a,J,S}`, `V = {V,E}`, `F = {F}`, `Q = {/,f,Q}`. In the 44-record protocol
  `Q` contains only 15 unclassifiable beats (the paced beats live solely in the four excluded records).
- Do **not** call this split strictly "patient-independent": records 201 and 202 come from one subject and sit on opposite
  sides of the standard DS1/DS2 split. The PhysioNet page recommends putting 201 and 202 in the same partition for
  subject-independent evaluation. Best wording: *"the standard de Chazal inter-patient (record-disjoint) split"*, with a
  one-sentence caveat, or a sensitivity analysis that keeps 201/202 together if space allows.
- Reporting: per-class Se, PPV (+P), FPR (EC57 style, especially SVEB and VEB), plus per-class F1 and support counts.
  F1 is a common machine-learning summary metric, **not** an EC57 metric; do not attribute F1 to AAMI.
- Avoid any SOTA/ranking claim. Only one external comparator was verified numerically: the de Chazal 2004 abstract
  (SVEB Se 75.9 %, +P 38.5 %, FPR 4.7 %; VEB Se 77.7 %, +P 81.9 %, FPR 1.2 %).

---

## 2. Bibliographic checks, entry by entry

All DOIs were resolved through the Crossref REST API (`https://api.crossref.org/works/<DOI>`) on 2026-12-16; PubMed
records were checked through NCBI E-utilities (`esummary`/`efetch`) on the same date. The full verified reference list is
in [`docs/references_verified.md`](references_verified.md).

### 2.1 Moody & Mark (2001) — `moody2001mitdb`
- **Authors:** G. B. Moody and R. G. Mark.
- **Title (Crossref):** "The impact of the MIT-BIH Arrhythmia Database".
- **Venue:** *IEEE Engineering in Medicine and Biology Magazine* (IEEE Eng. Med. Biol. Mag.), vol. **20**, no. **3**,
  pp. **45–50**, May–Jun 2001.
- **DOI:** 10.1109/51.932724 · **PMID:** 11446209.
- **Checked:** Crossref, PubMed, PhysioNet page (lists it as the original publication). All agree.
- Note: IEEE's own page styles the journal name "IEEE Engineering in Medicine and Biology Magazine"; "IEEE Eng. Med. Biol. Mag." is fine.

### 2.2 MIT-BIH Arrhythmia Database v1.0.0 — `mitdb2005`
- **PhysioNet citation (as displayed on the page / BibTeX):** Moody, G., & Mark, R. (2005). *MIT-BIH Arrhythmia Database*
  (version 1.0.0). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/C2F305.
- **DataCite record** (`https://api.datacite.org/dois/10.13026/C2F305`): title "MIT-BIH Arrhythmia Database"; creators
  George Moody, Roger Mark; publisher PhysioNet; publicationYear **2005**; version **1.0.0**; URL
  `https://physionet.org/content/mitdb/1.0.0/`; dates: Created 1992, Updated 1999, Updated 2001/2010, Issued 1992.
  Use **2005** for this version (the page says "Published Feb. 24, 2005 · Version 1.0.0"); 1992/1980 are historical dates.
- **DOI (v1.0.0):** 10.13026/C2F305 (displayed on the page under "Discovery → DOI (v1.0.0)").
  The page also shows a separate "DOI (latest)" 10.13026/dwn9-vt73 — cite the version DOI for v1.0.0.
- **RRID:** SCR_007345 (page citation).
- **Licence:** "Open Data Commons Attribution License v1.0" (ODC-By 1.0) — shown on the project page and on
  `https://physionet.org/content/mitdb/view-license/1.0.0/`. Attribution is required; the licence text says users may
  "freely share, modify, and use this Database subject only to the attribution requirements set out in Section 4".
- **What the page also asks you to cite:** (i) the original paper `moody2001mitdb`; (ii) the current PhysioNet platform
  paper — Pollard et al. 2026, *Nature Health* 1(8):792–795, DOI 10.1038/s44360-026-00096-z (optional `pollard2026`);
  and (iii) for the platform historically, Goldberger et al. 2000 (`goldberger2000`). For a course report,
  `mitdb2005` + `moody2001mitdb` (+ `goldberger2000`) is the conventional citation set.

### 2.3 Goldberger et al. (2000) — `goldberger2000`
- **Authors:** A. L. Goldberger, L. A. N. Amaral, L. Glass, J. M. Hausdorff, P. Ch. Ivanov, R. G. Mark, J. E. Mietus,
  G. B. Moody, C.-K. Peng, H. E. Stanley.
- **Title (PubMed, full):** "PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex
  physiologic signals". (Crossref stores only the main title "PhysioBank, PhysioToolkit, and PhysioNet" and no pages.)
- **Venue:** *Circulation*, vol. **101**, no. **23**, pp. **e215–e220**, 13 Jun 2000.
- **DOI:** 10.1161/01.CIR.101.23.e215 · **PMID:** 10851218.
- **Checked:** Crossref, PubMed. Use the full title and e215–e220 (PubMed gives "E215-20").

### 2.4 de Chazal, O'Dwyer & Reilly (2004) — `dechazal2004`
- **Authors:** P. de Chazal, M. O'Dwyer, R. B. Reilly (Crossref renders the first family name "deChazal";
  IEEE/PubMed use "de Chazal").
- **Title:** "Automatic classification of heartbeats using ECG morphology and heartbeat interval features".
- **Venue:** *IEEE Transactions on Biomedical Engineering*, vol. **51**, no. **7**, pp. **1196–1206**, Jul 2004.
- **DOI:** 10.1109/TBME.2004.827359 · **PMID:** 15248536.
- **Checked:** Crossref, PubMed, OpenAlex/Semantic Scholar (green OA record at TARA, handle 2262/17623).
- **PubMed abstract (read in full):** confirms the five AAMI EC57:1998 beat classes (normal, VEB, SVEB, fusion of normal
  and a VEB, unknown), 44 non-pacemaker recordings, split into two datasets of ~50,000 beats from 22 recordings each.
  Reported DS2 results in the abstract: SVEB Se 75.9 %, +P 38.5 %, FPR 4.7 %; VEB Se 77.7 %, +P 81.9 %, FPR 1.2 %.
- **Full text access:** the IEEE version is paywalled. The TARA green-OA record/PDF
  (`http://hdl.handle.net/2262/17623`, `https://www.tara.tcd.ie/bitstream/handle/2262/17623/automatic.pdf?sequence=1`)
  returned HTTP 403 (Cloudflare) during this session, so the paper's own Table I/II were **not** read directly.
  See §4 for how the DS1/DS2 lists were corroborated.

### 2.5 de Chazal & Reilly (2006) — `dechazal2006`
- **Authors:** P. de Chazal, R. B. Reilly.
- **Title:** "A patient-adapting heartbeat classifier using ECG morphology and heartbeat interval features".
- **Venue:** *IEEE Transactions on Biomedical Engineering*, vol. **53**, no. **12** (PubMed: "12 Pt 1"), pp. **2535–2543**, Dec 2006.
- **DOI:** 10.1109/TBME.2006.883802 · **PMID:** 17153211.
- **Checked:** Crossref, PubMed, OpenAlex.
- **The brief's "2006 Physiol Meas follow-up": no such paper was found.** PubMed (`de Chazal P[au] AND Physiol Meas[ta]`)
  returns 8 papers (2004, 2014, 2016, 2018×3, 2019, 2020), none from 2006 and none about MIT-BIH heartbeat classification;
  PubMed `de Chazal P[au] AND 2006[dp]` and a Crossref author/date query likewise show this 2006 IEEE TBME paper as the
  relevant follow-up. **Do not cite a "Physiol. Meas. 2006" version.** If the report cites a follow-up, cite the IEEE TBME paper
  and describe it correctly: it is a *patient-adapting* classifier (global classifier + local adaptation from expert-corrected beats),
  not the original 2004 fixed-classifier protocol.

### 2.6 Pan & Tompkins (1985) — `pantompkins1985`
- **Authors:** J. Pan and W. J. Tompkins.
- **Title:** "A Real-Time QRS Detection Algorithm".
- **Venue:** *IEEE Transactions on Biomedical Engineering*, vol. **BME-32**, no. **3**, pp. **230–236**, Mar 1985.
- **DOI:** 10.1109/TBME.1985.325532 · **PMID:** 3997178.
- **Correction to the brief:** pages are **230–236**, not 230–237. Both Crossref and PubMed agree on 230–236.
  (Some secondary sources say 230–237; do not copy that.)

### 2.7 ANSI/AAMI EC57:2012/(R)2020 — `aamiEC57`
- **Designation / title (as in AAMI's own Crossref record):**
  "ANSI/AAMI EC57:2012/(R)2020; Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms".
  The cover page (ANSI preview snippet) gives the title as "Testing and reporting performance results of cardiac rhythm
  and ST segment measurement algorithms" and "(Revision of ANSI/AAMI EC57:1998/(R)2008)".
- **Approval:** "Approved 18 December 2012 and reaffirmed 9 October 2020 by American National Standards Institute, Inc."
  (ANSI preview cover text, indexed by the search engine).
- **Publisher:** Association for the Advancement of Medical Instrumentation (AAMI). **Pages:** 46 (AAMI product page snippet).
  **DOI:** 10.2345/9781570204784 · **ISBN:** 9781570204784.
- **Crossref record:** type "book", publisher AAMI, issued 2013-01 (AAMI's copyright year is 2013; the designation year is 2012).
  Cite as **ANSI/AAMI EC57:2012/(R)2020**, 2012 (reaffirmed 2020); mentioning "AAMI, 2012" is standard practice.
- **Access:** the full standard is paywalled. The AAMI product page and the ANSI preview PDF both returned HTTP 403
  (Cloudflare) here. What **was** verified from metadata / indexed preview snippets: title, designation, approval dates,
  publisher, page count, and that its Table 3 (p. 9) is "Beat label classifications". The wording of Table 3 itself
  could not be read — see §5 for how the mapping was verified.

### 2.8 Silva et al. (2026) review — `silva2026`
- **Authors:** G. A. L. Silva, P. H. L. Silva, G. J. P. Moreira, V. L. de S. Freitas, J. C. Gertrudes, E. J. da S. Luz.
- **Title (Crossref, published version):** "A systematic review of ECG arrhythmia classification: embedded feasibility,
  adherence to standards, and fair evaluation".
- **Venue:** *Research on Biomedical Engineering*, vol. **42**, no. **3**, **Art. no. 42**, 2026 (online 17 Jul 2026;
  print issue Sep 2026). **DOI:** 10.1007/s42600-026-00485-z. Open access (CC BY 4.0). 33 pp. PDF, 166 references.
- **Preprint:** arXiv:2503.07276v1 [cs.CV], 10 Mar 2025, same title/authors (CC BY 4.0).
- **Checked:** Crossref (`article-number = 42`), OpenAlex (`first_page 42`), Springer PDF (downloaded and read), arXiv HTML.
- We quote its §4 for the DS1/DS2 lists and its §3 for AAMI classes/metrics, always labelling it as a **secondary**
  source that cites de Chazal et al. (2004).

### 2.9 Sadrawi et al. (2017) — `sadrawi2017`
- **Authors:** M. Sadrawi, C.-H. Lin, Y.-T. Lin, Y. Hsieh, C.-C. Kuo, J. C. Chien, K. Haraikawa, M. F. Abbod, J.-S. Shieh.
- **Title:** "Arrhythmia Evaluation in Wearable ECG Devices".
- **Venue:** *Sensors*, vol. **17**, no. **11**, Art. no. **2445**, published 25 Oct 2017.
- **DOI:** 10.3390/s17112445 · **PMID:** 29068369 · **PMCID:** PMC5712868.
- **Checked:** Crossref, PubMed, PMC full text. Useful for (i) an explicit statement that Se, +P, FPR are the EC57:2012
  metrics for SVEB and VEB, and (ii) an explicit footnote excluding records 102, 104, 107, 217.

### 2.10 Luz et al. (2016) — `luz2016`
- **Authors:** E. J. da S. Luz, W. R. Schwartz, G. Cámara-Chávez, D. Menotti.
- **Title:** "ECG-based heartbeat classification for arrhythmia detection: A survey".
- **Venue:** *Computer Methods and Programs in Biomedicine*, vol. **127**, pp. **144–164**, Apr 2016.
- **DOI:** 10.1016/j.cmpb.2015.12.008 · **PMID:** 26775139.
- **Checked:** Crossref, PubMed. Cited by the 2026 review for the patient-specific vs. patient-independent distinction.

### 2.11 Optional / supplementary
- **Pollard et al. (2026)** — `pollard2026`: "PhysioNet as a global platform for biomedical research",
  *Nature Health* **1**(8):792–795, Aug 2026, DOI 10.1038/s44360-026-00096-z. This is the platform citation now requested
  on PhysioNet pages. Metadata: Crossref. Optional for the report (Goldberger 2000 is the classic PhysioNet citation).
- **Al-Mousa et al. (2023)** — `almousa2023`: "Enhanced electrocardiogram machine learning-based classification with emphasis
  on fusion and unknown heartbeat classes", *Digital Health* **9**, Art. no. 20552076231187608, 2023, DOI
  10.1177/20552076231187608, PMID 37469959, open access (CC BY-NC 4.0). Its Table 1 is another open-access reproduction of
  the five AAMI superclasses; optional as a citation for the mapping only.
- **Clifford et al. (2017)** — *caution, not a MIT-BIH reference*: "AF Classification from a Short Single Lead ECG Recording:
  the PhysioNet Computing in Cardiology Challenge 2017", *Computing in Cardiology (CinC)* 2017, pp. 1–4, DOI
  10.22489/CinC.2017.065-469. The Challenge used **AliveCor single-lead recordings (8,528 training, 3,658 test, 9–61 s,
  300 Hz)** labelled into 4 AF-oriented categories (PhysioNet Challenge-2017 page) — **not** MIT-BIH and **not** beat-level
  AAMI classification. Do not confuse the two PhysioNet resources.

---

## 3. MIT-BIH Arrhythmia Database v1.0.0 — verified dataset facts

### 3.1 Claims → evidence

| Claim | Verified value | Source |
|---|---|---|
| Number of records | **48** | PhysioNet page; DataCite; local files (48 `.hea`/`.atr`/`.dat` triplets) |
| Subjects | **47** subjects; records **201 and 202** are the same subject | PhysioNet page (Data Description); page says 25 men (32–89 y) and 22 women (23–89 y) |
| Sampling | **360 samples/second/channel** | PhysioNet abstract; DataCite; all 48 headers `fs=360` |
| Channels | **2 ECG leads** per record | PhysioNet page; all 48 headers `n_sig=2` |
| Duration | "approximately half-hour"; **650,000 samples = 1,805.56 s = 30.09 min** per record | PhysioNet page; all 48 headers |
| Amplitude resolution | **11-bit** over a **10 mV** range | PhysioNet abstract; directory intro (unipolar, ±5 mV range, 0…2047, 1024 = 0 V); all 48 headers (`adc_res=11`) |
| Digital gain / baseline | **200 ADC units/mV**, baseline 1024, format 212 | all 48 headers (`adc_gain=200`, `baseline=1024`); this is the concrete check of "200 ADC units per mV" |
| Collection | Beth Israel Hospital, **1975–1979**; from ≈4,000 24-h Holter recordings; 23 random + 25 selected for uncommon arrhythmias | PhysioNet page (Background/Methods) |
| First distribution | completed and first distributed **1980**; 25 records on PhysioNet Sep 1999; remaining 23 in Feb 2005 | PhysioNet page |
| Beat annotations | **≈110,000** beat annotations (expert-reviewed, two cardiologists) | PhysioNet abstract; our scan: **109,494** beat annotations |
| DOI (v1.0.0) | **10.13026/C2F305** | PhysioNet page "Discovery"; DataCite API |
| Licence | **Open Data Commons Attribution License v1.0 (ODC-By 1.0)** | PhysioNet page "Access"; `…/view-license/1.0.0/` |
| Version | **1.0.0**, published **24 Feb 2005** | PhysioNet page; DataCite `version=1.0.0`, `publicationYear=2005` |

### 3.2 Quotations (PhysioNet page, accessed 2026-12-16)

> "The MIT-BIH Arrhythmia Database contains 48 approximately half-hour, two-channel ambulatory electrocardiogram (ECG)
> recordings from 47 subjects. The recordings were collected at Boston's Beth Israel Hospital between 1975 and 1979 and
> include both randomly selected excerpts and recordings selected to represent less common, clinically significant
> arrhythmias. Signals were digitized at 360 samples per second per channel with 11-bit resolution over a 10 mV range.
> Each recording includes expert-reviewed reference annotations, comprising approximately 110,000 beat annotations across
> the database. First distributed in 1980, the database provides a shared resource for developing and evaluating
> arrhythmia detection algorithms and investigating cardiac dynamics."

> "For subject-independent evaluation, records 201 and 202 should be assigned to the same partition because they originate
> from the same subject."

> "Because 25 recordings were deliberately selected to include uncommon arrhythmias, pooled results should not be
> interpreted as estimates of arrhythmia prevalence in a general clinical population."

> "Analog tape artifacts may affect heart-rate variability analysis, and interchannel timing skew may affect analyses that
> combine both signals."

### 3.3 Original analog tape and digitisation (directory + page)

The MIT-BIH Database Directory (Introduction; <https://archive.physionet.org/physiobank/database/html/mitdbdir/intro.htm>)
has a section "Analog recording and playback":

- "The original analog recordings were made using nine Del Mar Avionics model 445 two-channel recorders…"
- "During the digitization process, the analog recordings were played back on a Del Mar Avionics model 660 unit."
  Some tapes were played back at twice real time. "Skew between the two signals was found to be as great as 40 milliseconds
  for some of the analog recorders."
- "The analog outputs of the playback unit were filtered … using a passband from 0.1 to 100 Hz relative to real time …
  The bandpass-filtered signals were digitized at 360 Hz per signal relative to real time…"
- "The ADCs were unipolar, with 11-bit resolution over a ±5 mV range. Sample values thus range from 0 to 2047 inclusive,
  with a value of 1024 corresponding to zero volts. The 11-bit samples were originally recorded in 8-bit first difference
  format…"

So all of the following are supported:
1. the source signals were **analog tape recordings** (1975–1979), digitised later;
2. digitisation used **360 Hz**, **11-bit** unipolar ADC, 0–2047 with 1024 = 0 V;
3. the stored signal gain is **200 ADC units/mV** (verified on all 48 WFDB headers), i.e. 200 ADC units per mV;
4. "10 mV range" (PhysioNet) = ±5 mV span (directory) — consistent.

### 3.4 Local file audit performed for this task (read-only; does not replace `results/eda_summary.json`)

Using `wfdb 6.3.0` on `data/mitdb/` (48 records):

- all records: `fs = 360`, `n_sig = 2`, `sig_len = 650000`, `adc_gain = 200`, `adc_res = 11`, `baseline = 1024`, format 212;
- lead labels across both channels: MLII ×46, V1 ×40, V5 ×5, V2 ×4, V4 ×1 (lead configuration varies; don't say "always MLII + V1");
- 109,494 beat annotations and 3,153 non-beat annotations (112,647 annotation markers total). This agrees with
  `docs/eda_summary.md` / `results/dataset_class_counts.csv`.

**Number for the modelling section:** `results/dataset_class_counts.csv` further reports **100,645 "usable" beats**
(DS1 50,977; DS2 49,668) after applying the fixed-window and previous/next-RR validity rules. The literature-level
counts quoted in these notes (100,733) are *annotation-level* counts; the modelling team should quote its own
usable-beat counts, not 100,733, when describing the data actually fed to a classifier.

---

## 4. de Chazal DS1/DS2 protocol and the paced-record exclusion

### 4.1 The lists (exactly as in task-1, verified)

**DS1 (22 records):**
101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230

**DS2 (22 records):**
100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234

**Excluded (paced, 4 records):** 102, 104, 107, 217

These match the lists in task-1 **element for element**. (Union of DS1+DS2+excluded = all 48 records; no duplicates.)

### 4.2 Provenance of the lists — honest statement

The de Chazal et al. (2004) paper itself is paywalled and its TARA green-OA PDF returned HTTP 403 (Cloudflare) in this
session, so **the lists below are quoted from a peer-reviewed open-access secondary source, not from de Chazal's own
Table**. The source is Silva et al. 2026, §4 "Inter-patient paradigm for data partitioning" (p. 6 of the Springer PDF),
which attributes the split to de Chazal et al. (2004):

> "De Chazal et al. (2004) split MIT-BIH into two non-overlapping patient sets. DS1 includes records 101, 106, 108,
> 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, and 230. DS2 includes records
> 100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, and 234."

On the exclusion of paced records, the same review states:

> "To follow ANSI/AAMI recommendations, records containing paced beats (102, 104, 107, and 217) should be excluded."

An independent open-access source, Sadrawi et al. 2017 (Table 2 footnote), writes "** = exclude records 102, 104, 107, 217".
Another open-access article (Biomedical Engineering Online 2014, PMC4085082) also says "Four recordings (102, 104, 107
and 217) containing paced beats were not included", but its inline DS lists contain obvious typographical errors
(e.g. ending DS1 with "220" and duplicates in DS2) — **do not use that article for the record lists**. It is mentioned
only to show the exclusion is independently corroborated.

### 4.3 Independent data-based cross-check (strong validation)

Scanning the 48 local `.atr` files (wfdb `rdann`) gives:

| Record | `/` (paced) | `f` (fusion paced+normal) | `Q` (unclassifiable) | `N` | `V` |
|---|---:|---:|---:|---:|---:|
| 102 | 2,028 | 56 | 0 | 99 | 4 |
| 104 | 1,380 | 666 | 18 | 163 | 2 |
| 107 | 2,078 | 0 | 0 | 0 | 59 |
| 217 | 1,542 | 260 | 0 | 244 | 162 |

- The `/` and `f` symbols occur **only** in records 102, 104, 107, 217 (and nowhere else in the 48 records).
  This directly confirms that these four are the paced records in the v1.0.0 data.
- Applying the AAMI mapping in §5 to the exact DS1/DS2 lists gives:

| Set | N | S | V | F | Q | Total |
|---|---:|---:|---:|---:|---:|---:|
| DS1 (22) | 45,866 | 944 | 3,788 | 415 | 8 | 51,021 |
| DS2 (22) | 44,259 | 1,837 | 3,221 | 388 | 7 | 49,712 |
| DS1 + DS2 (44) | 90,125 | 2,781 | 7,009 | 803 | 15 | 100,733 |
| Excluded paced (4) | 506 | 0 | 227 | 0 | 8,028 | 8,761 |
| All 48 | 90,631 | 2,781 | 7,236 | 803 | 8,043 | 109,494 |

These DS1/DS2 numbers are **exactly** the class counts that Silva et al. 2026 reproduce from de Chazal et al. 2004
(their Table 3: DS1 45,866 / 944 / 3,788 / 415 / 8 = 51,021; DS2 44,259 / 1,837 / 3,221 / 388 / 7 = 49,712;
total 100,733). They also agree with `results/dataset_class_counts.csv` and `docs/eda_summary.md` (data-eda).
Because an error in any record of the lists or in the mapping would almost certainly change these totals, this is a
strong consistency check on both the record lists and the mapping.

### 4.4 Caveats about the split (important for the report's wording)

1. **201 and 202 are from the same subject, but de Chazal's split puts 201 in DS1 and 202 in DS2.** Silva et al. 2026
   note: "A special case is records 201 and 202, which come from the same subject but are placed in different sets; the
   remaining records correspond to distinct patients." PhysioNet's own usage note says: "For subject-independent
   evaluation, records 201 and 202 should be assigned to the same partition because they originate from the same subject."
   → The standard split is **record-disjoint** and is conventionally called inter-patient / patient-independent, but it
   is not strictly subject-disjoint. State this caveat once; do not call it "strictly patient-independent without leakage".
2. **The split was not random.** Review: "The original split started from an odd/even record separation and then exchanged
   a small number of records to improve class balance." So it is a fixed, balanced benchmark split—not a random split.
3. **Q in the 44-record protocol is only 15 unclassifiable beats** (all paced symbols `/` and `f` were removed with the
   four records). Any macro-average over five classes including Q will be unstable/noisy (DS2 has 7 Q beats); report
   per-class counts and treat Q/F cautiously.
4. de Chazal 2004 followed **ANSI/AAMI EC57:1998**, while the current standard is **EC57:2012**. Cite 2012 for the
   five-class convention (same five classes), and note the 1998 edition was the one used in the original 2004 paper.

---

## 5. AAMI EC57 beat mapping and annotation symbols

### 5.1 The five-class mapping used for MIT-BIH

| AAMI class | MIT-BIH annotation symbols | WFDB meanings (PhysioNet annotation dictionary) |
|---|---|---|
| **N** (normal) | `N`, `L`, `R`, `e`, `j` | normal; left bundle branch block; right bundle branch block; atrial escape; nodal (junctional) escape |
| **S** (supraventricular ectopic, SVEB) | `A`, `a`, `J`, `S` | atrial premature; aberrated atrial premature; nodal (junctional) premature; supraventricular premature/ectopic |
| **V** (ventricular ectopic, VEB) | `V`, `E` | premature ventricular contraction; ventricular escape |
| **F** (fusion) | `F` | fusion of ventricular and normal beat |
| **Q** (unknown) | `/`, `f`, `Q` | paced beat; fusion of paced and normal beat; unclassifiable beat |

This is exactly the mapping stated in the task brief. It is the mapping used by the project (and by the EDA code).

### 5.2 What could and could not be verified about it

- **The standard text could not be read.** ANSI/AAMI EC57:2012 is paywalled; the ANSI preview PDF and AAMI product page
  returned HTTP 403 here. From the ANSI preview index we verified only that Table 3 (p. 9) is "Beat label
  classifications". **We cannot quote the standard's own Table 3 or its exact wording.**
- **Mapping confirmation comes from open sources that implement or tabulate EC57:**
  1. **PhysioNet ECG-Kit 1.0, `AnnotationFilterConvert.m`** (<https://www.physionet.org/content/ecgkit/1.0/common/AnnotationFilterConvert.m>):
     header "Convert heartbeat type of annotation from valid ECG formats to EC57 AAMI"; its MIT-format translation matrix maps
     `N, ., L, R, B, e, j, n → N`; `A, a, J, S → S`; `V, E, r → V`; `F → F`; `/`, `f`, `Q → Q` (clean/NoAAMI otherwise).
     (`.` is the display alias of N; there is no literal '.' beat symbol in MIT-BIH `.atr` files.)
  2. **Silva et al. 2026, Table 1** lists N = {N or ., L, R, e, j}, SVEB = {A, a, J, S}, VEB = {V, E}, F = {F}, Q = {P or /, f, U}
     — i.e. the same five groups, with two nonstandard bits of notation (see below).
  3. **Al-Mousa et al. 2023, Table 1** (Digital Health, open access): N = N, L, R, e, j; SVEB = A, a, J, S; VEB = V, E;
     F = F; Q = Q, paced beat, f. (Optional reference.)
  4. **de Chazal et al. 2004 abstract** confirms the five EC57:1998 classes (normal, VEB, SVEB, fusion, unknown)
     and the 44 non-paced recordings. We could not read its Table I mapping directly.
  5. **Data consistency:** applying the mapping to the DS lists reproduces the de Chazal class totals exactly (§4.3).
- **Bottom line:** the mapping in §5.1 is the standard operationalisation used by PhysioNet's own ECG-Kit and by the
  reviewed literature. For the report, cite `aamiEC57` for the class convention (and optionally `silva2026` /
  `sadrawi2017`), and phrase it as "the AAMI EC57 five-class grouping used for MIT-BIH", not as a verbatim quote of the
  paywalled table. **Do not claim to have quoted EC57:2012 directly.**

### 5.3 Annotation-symbol details (checked against the data and PhysioNet dictionary)

**Every annotation symbol that actually occurs in the 48 MIT-BIH records** (wfdb scan, 2026-12-16):

- Beat symbols (15) and counts across all 48:
  `N` 75,052; `L` 8,075; `R` 7,259; `V` 7,130; `/` 7,028; `A` 2,546; `f` 982; `F` 803; `j` 229; `a` 150; `E` 106; `J` 83;
  `Q` 33; `e` 16; `S` 2. **Total 109,494.**
- Non-beat symbols (8) and counts: `+` 1,291; `~` 616; `!` 472; `"` 437; `x` 193; `|` 132; `[` 6; `]` 6. **Total 3,153.**
  These are rhythm/signal-quality/comment/VF markers, **not** beats; filter them out (AAMI beat classification counts only
  the 15 beat symbols above).

**Symbols in the WFDB dictionary that do NOT occur in MIT-BIH**:

| Symbol | WFDB meaning | In any of the 48 MIT-BIH records? | EC57-AAMI handling (per PhysioNet ECG-Kit code) |
|---|---|---|---|
| `r` | R-on-T premature ventricular contraction | **No (0)** | → **V** |
| `B` | Bundle branch block beat (unspecified) | **No (0)** | → **N** |
| `n` | Supraventricular escape beat (atrial or nodal) | **No (0)** | → **N** |
| `?` | Beat not classified during learning | **No (0)** | NoAAMI (not counted as a beat) |
| `P` | Not a WFDB beat annotation code (PhysioNet lists `/` for paced beat; `p` is P-wave peak, non-beat; `(P` is a paced-rhythm annotation) | **No (0)** | n/a |

Consequences:
- The task's mapping is complete **for these data**: `r`, `B`, `n`, `?` never occur, so "how to map them" does not affect
  any count in this project. If one ever extended the code to other databases, the ECG-Kit convention above is the
  documented one (`r→V`, `B→N`, `n→N`), but we could not confirm those extra rows against EC57:2012 itself.
- **Do not write "P or /" or "U"** as MIT-BIH symbols. The PhysioNet annotation dictionary uses `/` for paced beat and `Q`
  for unclassifiable beat; it has no beat codes `P` or `U`. The review's Table 1 is imprecise on this point (it writes
  "P or /" and "U Unclassifiable beat"); the data contain `/` (7,028) but no `P`, and `Q` (33) but no `U`.
- **`x` and `!` are non-beat annotations** in the PhysioNet dictionary (`x` = non-conducted P-wave / blocked APC; `!` = ventricular
  flutter wave). Some papers fold them into a beat class (e.g. one table put `x` under S and `!` under V); that is not the
  ECG-Kit AAMI mapping and would add 193 + 472 = 665 non-beat markers. Our project should exclude all non-beat symbols.
- **`AAMI2` variant:** the ECG-Kit also has an "AAMI2" mode that merges F (fusion) into V. The project uses the five-class
  AAMI scheme (N, S, V, F, Q); do not silently switch variants. If F is merged because it is rare, say so explicitly.

---

## 6. Claims the report may make — evidence and suggested wording

| # | Candidate claim | Verdict & evidence | Suggested wording / caveat |
|---|---|---|---|
| 1 | "MIT-BIH has 48 records from 47 subjects, 2 leads, 360 Hz, ~30 min each." | **Supported.** PhysioNet page, DataCite, all headers. | "MIT-BIH v1.0.0 contains 48 two-lead recordings (360 Hz, 650,000 samples ≈ 30.1 min) from 47 subjects." (201 and 202 are one subject.) |
| 2 | "The database was digitised from analog tape; ADC 11-bit; gain 200 ADC units/mV." | **Supported.** Directory intro (analog recorders/playback, 360 Hz, 11-bit ±5 mV, 1024=0 V); PhysioNet page; all 48 headers gain 200. | "Original two-channel analog recordings (1975–1979) were digitised at 360 Hz with an 11-bit ADC (0–2047, 1024 = 0 V; ±5 mV range); the WFDB headers store 200 ADC units/mV with baseline 1024." |
| 3 | "The AAMI classes are severely imbalanced; F and Q are very rare." | **Supported.** DS1+DS2: N 90,125 (89.47 %), S 2,781 (2.76 %), V 7,009 (6.96 %), F 803 (0.80 %), Q 15 (0.015 %). Review also says accuracy is biased by the majority class. | "N accounts for 89.5 % of the 100,733 annotation-level beats; F (803, 0.80 %) and Q (15, 0.015 %) are rare; therefore report per-class Se/PPV/F1 and support rather than accuracy alone." |
| 4 | "Patient-independent (inter-patient) evaluation avoids identity leakage." | **Supported in substance, with caveats.** de Chazal 2004 introduced the split; Silva 2026: mixing patients "inflates performance because the classifier can memorize subject-dependent characteristics"; Luz 2016 survey. **But** 201/202 are the same subject across DS1/DS2 (PhysioNet). | "We use the de Chazal inter-patient (record-disjoint) split to reduce patient-specific leakage; as a known limitation, records 201 and 202 come from one subject and lie on opposite sides of that split (PhysioNet recommends grouping them for strictly subject-independent evaluation)." |
| 5 | "Standard metrics are Se, PPV and F1." | **Partly.** Se, +P (PPV), FPR are the EC57 metrics (Sadrawi 2017; review). F1 = harmonic mean of precision and recall is common in ML but is **not** an EC57 metric and we found no source attributing F1 to AAMI. | "Following EC57-style reporting, we report per-class sensitivity (Se), positive predictive value (PPV/+P), false-positive rate (FPR), and F1 (the harmonic mean of precision and recall, a common ML summary not specified by EC57), with support counts." |
| 6 | "AAMI recommends reporting Se/PPV for VEB." | **Supported by secondary sources.** Sadrawi 2017: "Evaluation of sensitivity (Se), positive predictivity (+P), and false positive rate (FPR) are defined for the evaluation performance of SVEB (i.e., APC) and VEB (i.e., VPC) … All of the evaluations are performed according to ANSI/AAMI EC57:2012." Review lists Se, +P, FPR, Acc as AAMI metrics. | "We follow the EC57-style practice of reporting Se, +P and FPR for the SVEB and VEB classes (cf. Sadrawi et al., 2017), alongside per-class F1 and support." Do not claim the exact wording of EC57:2012 (not read). |
| 7 | "de Chazal 2004 achieved SVEB Se 75.9 %, +P 38.5 %, FPR 4.7 % and VEB Se 77.7 %, +P 81.9 %, FPR 1.2 % on DS2." | **Supported verbatim by the PubMed abstract** of de Chazal 2004. Use only with the model/protocol attribution. | "For reference, the original de Chazal et al. (2004) configuration reported … on the second dataset (their abstract)." Do not add ranking words. |
| 8 | Any "state-of-the-art"/"outperforms SOTA"/"best method" statement. | **Not verified by us.** No benchmark experiment was run in task-2, and the review reports heterogeneous protocols. | Avoid. If a comparator is needed, use only the verified de Chazal 2004 numbers, clearly labelled as a 2004 result under this protocol. |
| 9 | "Pooled class prevalence estimates real-world arrhythmia prevalence." | **Not supported.** PhysioNet: 25 recordings were selected for uncommon arrhythmias; "pooled results should not be interpreted as estimates of arrhythmia prevalence in a general clinical population." | Add as a limitation if prevalence is discussed. |
| 10 | "Our evaluation is fully compliant with ANSI/AAMI EC57:2012." | **Not established.** EC57's formal protocol includes a 5-minute learning period ignored in evaluation and a 150 ms beat-matching window (WFDB guide: "Any annotations that appear in the first five minutes … are not used in the evaluation"; bxb implements EC57 §4.3.2). A beat-classification ML split on DS1/DS2 does not by itself implement all of EC57. | Say "we adopt the AAMI EC57 five-class grouping and the de Chazal inter-patient protocol", not "EC57-compliant/certified". |
| 11 | "The four paced records are excluded because they contain pacemaker beats." | **Supported.** Review + Sadrawi footnote + our scan (the only occurrences of `/`, `f` are in 102/104/107/217). | "Following the de Chazal/AAMI protocol, records 102, 104, 107 and 217 were excluded because they contain paced beats." |

### 6.1 What not to cite (pitfalls)

- **PhysioNet/CinC Challenge 2017 is not MIT-BIH.** It used 8,528 single-lead AliveCor recordings (9–61 s, 300 Hz) for a
  4-class AF-oriented task; do not cite Clifford et al. 2017 or the Challenge-2017 dataset as a MIT-BIH source.
- **No 2006 *Physiological Measurement* de Chazal & Reilly heartbeat paper exists in our searches.** The 2006 follow-up
  is *IEEE TBME* 53(12):2535–2543 (`dechazal2006`).
- **Pan & Tompkins pages are 230–236** (not 230–237).
- **Goldberger et al. title** has the subtitle ": components of a new research resource for complex physiologic signals"
  (Crossref omits it); pages e215–e220 (not a regular article page range printed by Crossref).
- **Dataset year:** cite the v1.0.0 PhysioNet record as 2005 (not 1992, not 1980).
- **Review Table 1 symbols:** its "P or /" and "U" are not WFDB annotation codes; use `/` and `Q` from the PhysioNet
  annotation dictionary. Its Table 2 labels `/`+`f` as "P (pacemaker) 8,010" (7,028 + 982), separate from Q = 33.

---

## 7. What was NOT directly accessible (limits of this verification)

- **de Chazal et al. 2004 full text** (IEEE Xplore paywall; TARA green-OA landing page and PDF returned HTTP 403
  Cloudflare). Its abstract is verified through PubMed; its DS lists are taken from Silva et al. 2026 and validated by
  exact count reproduction. We did not read de Chazal's Table I or II directly.
- **ANSI/AAMI EC57:2012 full text** (paywall; ANSI preview PDF and AAMI product page returned HTTP 403). Bibliographic
  data were verified via Crossref, the AAMI Crossref record, and search-engine-indexed cover/TOC snippets of the official
  ANSI preview. Its Table 3 wording was not read; the mapping was verified through PhysioNet ECG-Kit and peer-reviewed
  open sources plus the count check.
- **IEEE Xplore pages** were not browsed directly; Crossref + PubMed were used for metadata.
- **PhysioNet page and MIT-BIH directory** were fetched directly (HTTP 200), as were Crossref, DataCite, PubMed
  E-utilities, Europe PMC and the Springer/arXiv full text of the review.
- Web Search / publisher pages sometimes returned Cloudflare 403; no attempt was made to bypass paywalls.

---

## 8. Sources consulted (all accessed 2026-12-16)

**Metadata APIs**

- Crossref: `https://api.crossref.org/works/<DOI>` for each DOI in the reference list (JSON read into this session).
- DataCite: `https://api.datacite.org/dois/10.13026/C2F305`.
- NCBI E-utilities: `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi`, `esummary.fcgi`, `efetch.fcgi`
  (PubMed records 11446209, 15248536, 17153211, 3997178, 10851218, 26775139, 29068369, 37469959).
- OpenAlex / Semantic Scholar APIs used only to locate green-OA records (TARA; not required evidence).

**Dataset / PhysioNet / WFDB**

- Dataset page: <https://physionet.org/content/mitdb/1.0.0/>
- Licence: <https://physionet.org/content/mitdb/view-license/1.0.0/>
- MIT-BIH Database Directory: <https://archive.physionet.org/physiobank/database/html/mitdbdir/mitdbdir.htm>
  (Introduction: `…/intro.htm`; beat tables: `…/tables.htm`; records: `…/records.htm`)
- PhysioNet annotation dictionary: <https://archive.physionet.org/physiobank/annotations.shtml>
- ECG-Kit AAMI mapping code: <https://www.physionet.org/content/ecgkit/1.0/common/AnnotationFilterConvert.m>
- WFDB Programmer's Guide, Evaluation of ECG Analyzers: <https://physionet.org/physiotools/wpg/wpg_67.htm>
- PhysioNet Challenge 2017 (only for the "do not confuse" note): <https://physionet.org/content/challenge-2017/1.0.0/>

**Papers / standard**

- Review PDF (publisher, open access): <https://link.springer.com/content/pdf/10.1007/s42600-026-00485-z.pdf>
- Review HTML (arXiv): <https://arxiv.org/html/2503.07276v1> · <https://arxiv.org/abs/2503.07276>
- Sadrawi et al. (PMC): <https://pmc.ncbi.nlm.nih.gov/articles/PMC5712868/>
- BMC hierarchical-method article via Europe PMC (secondary, list contains typos):
  `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4085082/fullTextXML`
- Al-Mousa et al. (mapping table): <https://doi.org/10.1177/20552076231187608>
- ANSI preview (indexed snippet only; direct fetch 403):
  `https://webstore.ansi.org/preview-pages/aami/preview_ansi+aami+ec57-2012+%28r2020%29.pdf`
- AAMI product record (via DOI): <https://doi.org/10.2345/9781570204784>
- TARA green-OA record for de Chazal 2004 (record indexed; fetch 403): <http://hdl.handle.net/2262/17623>

---

*Prepared by lit-protocol for task-2. The verified reference list and BibTeX are in
[`docs/references_verified.md`](references_verified.md); machine-readable checks are in
[`results/reference_check.json`](../results/reference_check.json).*
