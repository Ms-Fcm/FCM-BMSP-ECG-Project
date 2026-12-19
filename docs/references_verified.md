# Verified references for the BMSP ECG report

**Verification and access date: 16 December 2026.**
Every DOI below was checked against the Crossref REST API (`https://api.crossref.org/works/<DOI>`) on 2026-12-16;
journal articles were also checked against PubMed via NCBI E-utilities (PMID given where available). The dataset was
checked against DataCite (`https://api.datacite.org/dois/10.13026/C2F305`) and the PhysioNet project page. The standard
was checked against its AAMI Crossref record and the indexed ANSI preview cover/TOC. Full evidence, quotations and
caveats are in [`docs/literature_notes.md`](literature_notes.md).

**Use the 10 core references below in the report.** The optional ones are extra; the "do-not-confuse" item is a warning,
not a recommended citation.

---

## A. Verified core references (10)

### [1] `moody2001mitdb`
G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," *IEEE Engineering in Medicine and Biology Magazine*, vol. 20, no. 3, pp. 45–50, May–Jun. 2001, doi: 10.1109/51.932724.

- Verified: Crossref (title, authors, vol. 20, no. 3, pp. 45–50, 2001) + PubMed PMID 11446209 + PhysioNet page's "original publication".

### [2] `mitdb2005`
G. Moody and R. Mark, "MIT-BIH Arrhythmia Database," *PhysioNet*, version 1.0.0, Feb. 2005, doi: 10.13026/C2F305. [Online]. Available: https://physionet.org/content/mitdb/1.0.0/

- Verified: PhysioNet page (published 24 Feb 2005, v1.0.0, DOI 10.13026/C2F305, RRID:SCR_007345) + DataCite record + page citation. Licence: Open Data Commons Attribution License v1.0 (ODC-By 1.0).
- Note: the page also displays a "latest" DOI 10.13026/dwn9-vt73; cite **10.13026/C2F305** for version 1.0.0.
- Also cite [1] alongside it, as the page requests.

### [3] `goldberger2000`
A. L. Goldberger, L. A. N. Amaral, L. Glass, J. M. Hausdorff, P. Ch. Ivanov, R. G. Mark, J. E. Mietus, G. B. Moody, C.-K. Peng, and H. E. Stanley, "PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals," *Circulation*, vol. 101, no. 23, pp. e215–e220, Jun. 2000, doi: 10.1161/01.CIR.101.23.e215.

- Verified: Crossref + PubMed PMID 10851218 (full title and pages; Crossref lacks subtitle/pages).

### [4] `dechazal2004`
P. de Chazal, M. O'Dwyer, and R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features," *IEEE Transactions on Biomedical Engineering*, vol. 51, no. 7, pp. 1196–1206, Jul. 2004, doi: 10.1109/TBME.2004.827359.

- Verified: Crossref + PubMed PMID 15248536 + OpenAlex/Semantic Scholar.
- This is the source of the 44-record DS1/DS2 inter-patient protocol and the exclusion of 102, 104, 107, 217.

### [5] `dechazal2006`
P. de Chazal and R. B. Reilly, "A patient-adapting heartbeat classifier using ECG morphology and heartbeat interval features," *IEEE Transactions on Biomedical Engineering*, vol. 53, no. 12, pp. 2535–2543, Dec. 2006, doi: 10.1109/TBME.2006.883802.

- Verified: Crossref + PubMed PMID 17153211. PubMed lists issue "12 Pt 1".
- **This is the real 2006 follow-up.** No 2006 *Physiological Measurement* de Chazal–Reilly heartbeat paper was found (see literature notes §2.5).

### [6] `pantompkins1985`
J. Pan and W. J. Tompkins, "A real-time QRS detection algorithm," *IEEE Transactions on Biomedical Engineering*, vol. BME-32, no. 3, pp. 230–236, Mar. 1985, doi: 10.1109/TBME.1985.325532.

- Verified: Crossref + PubMed PMID 3997178. **Pages are 230–236, not 230–237.**

### [7] `aamiEC57`
*Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms*, ANSI/AAMI EC57:2012/(R)2020, Association for the Advancement of Medical Instrumentation, 2012 (approved 18 Dec. 2012; reaffirmed 9 Oct. 2020), doi: 10.2345/9781570204784.

- Verified: AAMI Crossref record (title with designation prefix, publisher AAMI, ISBN 9781570204784, copyright/issued 2013) + indexed ANSI preview cover ("Approved 18 December 2012 and reaffirmed 9 October 2020") + AAMI product page (46 pp.).
- The standard itself is paywalled and its full text was not read; phrase the mapping as the AAMI EC57 five-class grouping used for MIT-BIH (see notes §5). No page numbers needed.

### [8] `silva2026`
G. A. L. Silva, P. H. L. Silva, G. J. P. Moreira, V. L. de S. Freitas, J. C. Gertrudes, and E. J. da S. Luz, "A systematic review of ECG arrhythmia classification: embedded feasibility, adherence to standards, and fair evaluation," *Research on Biomedical Engineering*, vol. 42, no. 3, Art. no. 42, 2026, doi: 10.1007/s42600-026-00485-z.

- Verified: Crossref (`volume 42`, `issue 3`, `article-number 42`; online 17 Jul 2026) + OpenAlex + Springer PDF (33 pp., CC BY 4.0) + arXiv preprint arXiv:2503.07276 (10 Mar 2025).
- Open-access review; secondary source for DS1/DS2 lists, imbalance, AAMI classes and intra- vs inter-patient arguments.

### [9] `sadrawi2017`
M. Sadrawi, C.-H. Lin, Y.-T. Lin, Y. Hsieh, C.-C. Kuo, J. C. Chien, K. Haraikawa, M. F. Abbod, and J.-S. Shieh, "Arrhythmia evaluation in wearable ECG devices," *Sensors*, vol. 17, no. 11, Art. no. 2445, 2017, doi: 10.3390/s17112445.

- Verified: Crossref + PubMed PMID 29068369 + PMC5712868 full text. Useful for EC57:2012 metric practice (Se, +P, FPR for SVEB/VEB) and the explicit exclusion footnote "102, 104, 107, 217".

### [10] `luz2016`
E. J. da S. Luz, W. R. Schwartz, G. Cámara-Chávez, and D. Menotti, "ECG-based heartbeat classification for arrhythmia detection: A survey," *Computer Methods and Programs in Biomedicine*, vol. 127, pp. 144–164, Apr. 2016, doi: 10.1016/j.cmpb.2015.12.008.

- Verified: Crossref + PubMed PMID 26775139.

---

## B. Optional verified references (2)

### [11] `pollard2026`
T. Pollard, B. E. Moody, L. H. Lehman, B. J. Gow, C. Fernandes, C. Xie, A. Johnson, R. G. Mark, and T. Heldt, "PhysioNet as a global platform for biomedical research," *Nature Health*, vol. 1, no. 8, pp. 792–795, Aug. 2026, doi: 10.1038/s44360-026-00096-z.

- Current PhysioNet platform citation requested on PhysioNet pages (metadata checked via Crossref; Nature Health ISSN 3005-0693).
- Optional: [3] Goldberger et al. 2000 is the classical PhysioNet citation; [11] is what PhysioNet currently asks for in addition.

### [12] `almousa2023`
A. Al-Mousa, J. Baniissa, T. Hashem, and T. Ibraheem, "Enhanced electrocardiogram machine learning-based classification with emphasis on fusion and unknown heartbeat classes," *Digital Health*, vol. 9, Art. no. 20552076231187608, 2023, doi: 10.1177/20552076231187608.

- Verified: Crossref + Europe PMC/PubMed PMID 37469959 (PMC10353025), open access CC BY-NC 4.0. Its Table 1 is an explicit open-access reproduction of the five AAMI superclasses. Optional: cite only as an example of the AAMI grouping in use.

---

## C. Do-not-confuse (not a recommended report reference)

- **Clifford et al. 2017 (PhysioNet/CinC Challenge 2017) is not MIT-BIH.** G. D. Clifford, C. Liu, B. Moody, L. Lehman, I. Silva, Q. Li, A. Johnson, and R. Mark, "AF classification from a short single lead ECG recording: the PhysioNet/Computing in Cardiology Challenge 2017," in *Proc. Computing in Cardiology (CinC)*, 2017, pp. 1–4, doi: 10.22489/CinC.2017.065-469. The Challenge data were 8,528 training / 3,658 test single-lead AliveCor recordings (9–61 s, 300 Hz) labelled as Normal / AF / Other rhythm / Noisy — a different dataset and task (verified on the PhysioNet Challenge-2017 page). Do not cite it as a source of MIT-BIH facts.

---

## D. Corrections to the metadata in the task brief

| Brief said | Verified value | Evidence |
|---|---|---|
| Pan & Tompkins 1985, "32(3):230–237" | **BME-32(3):230–236** | Crossref + PubMed PMID 3997178 |
| "de Chazal & Reilly 2006 Physiol Meas follow-up (if real)" | **No 2006 Physiol. Meas. paper found.** The real 2006 follow-up is *IEEE TBME* 53(12):2535–2543, DOI 10.1109/TBME.2006.883802 | Crossref, PubMed, OpenAlex; list of de Chazal's Physiol. Meas. papers contains none from 2006 |
| ANSI/AAMI EC57:2012 "exact title, year, publisher" | Official designation **ANSI/AAMI EC57:2012/(R)2020**; title *Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms*; approved 18 Dec 2012, reaffirmed 9 Oct 2020; publisher AAMI; DOI 10.2345/9781570204784; AAMI copyright year 2013 | Crossref AAMI record + ANSI preview cover + AAMI page |
| "MIT-BIH … 1.0.0 DOI 10.13026/C2F305" | Correct; cite as 2005, v1.0.0, PhysioNet; licence ODC-By 1.0 | PhysioNet page + DataCite |
| Goldberger 2000 title | Full title has the subtitle ": components of a new research resource for complex physiologic signals"; pages e215–e220 | PubMed PMID 10851218 |
| Review metadata | Res. Biomed. Eng. 42(3), Art. no. 42, 2026, DOI 10.1007/s42600-026-00485-z; preprint arXiv:2503.07276 | Crossref + OpenAlex + Springer PDF |

## E. BibTeX

```bibtex
@article{moody2001mitdb,
  author  = {Moody, George B. and Mark, Roger G.},
  title   = {The impact of the {MIT-BIH} Arrhythmia Database},
  journal = {IEEE Engineering in Medicine and Biology Magazine},
  volume  = {20},
  number  = {3},
  pages   = {45--50},
  year    = {2001},
  month   = {May-Jun},
  doi     = {10.1109/51.932724},
  note    = {PMID: 11446209}
}

@misc{mitdb2005,
  author       = {Moody, George and Mark, Roger},
  title        = {{MIT-BIH} Arrhythmia Database},
  howpublished = {PhysioNet},
  year         = {2005},
  month        = {Feb},
  note         = {Version 1.0.0; RRID:SCR\_007345},
  doi          = {10.13026/C2F305},
  url          = {https://physionet.org/content/mitdb/1.0.0/}
}

@article{goldberger2000,
  author  = {Goldberger, Ary L. and Amaral, Luis A. N. and Glass, Leon and Hausdorff, Jeffrey M. and Ivanov, Plamen Ch. and Mark, Roger G. and Mietus, Joseph E. and Moody, George B. and Peng, Chung-Kang and Stanley, H. Eugene},
  title   = {{PhysioBank, PhysioToolkit, and PhysioNet}: Components of a new research resource for complex physiologic signals},
  journal = {Circulation},
  volume  = {101},
  number  = {23},
  pages   = {e215--e220},
  year    = {2000},
  doi     = {10.1161/01.CIR.101.23.e215},
  note    = {PMID: 10851218}
}

@article{dechazal2004,
  author  = {de Chazal, Philip and O'Dwyer, M. and Reilly, Richard B.},
  title   = {Automatic classification of heartbeats using {ECG} morphology and heartbeat interval features},
  journal = {IEEE Transactions on Biomedical Engineering},
  volume  = {51},
  number  = {7},
  pages   = {1196--1206},
  year    = {2004},
  month   = {Jul},
  doi     = {10.1109/TBME.2004.827359}
}

@article{dechazal2006,
  author  = {de Chazal, Philip and Reilly, Richard B.},
  title   = {A patient-adapting heartbeat classifier using {ECG} morphology and heartbeat interval features},
  journal = {IEEE Transactions on Biomedical Engineering},
  volume  = {53},
  number  = {12},
  pages   = {2535--2543},
  year    = {2006},
  month   = {Dec},
  doi     = {10.1109/TBME.2006.883802},
  note    = {PMID: 17153211}
}

@article{pantompkins1985,
  author  = {Pan, Jiapu and Tompkins, Willis J.},
  title   = {A real-time {QRS} detection algorithm},
  journal = {IEEE Transactions on Biomedical Engineering},
  volume  = {BME-32},
  number  = {3},
  pages   = {230--236},
  year    = {1985},
  month   = {Mar},
  doi     = {10.1109/TBME.1985.325532}
}

@book{aamiEC57,
  author    = {{Association for the Advancement of Medical Instrumentation}},
  title     = {Testing and reporting performance results of cardiac rhythm and {ST} segment measurement algorithms},
  publisher = {AAMI},
  year      = {2012},
  note      = {ANSI/AAMI EC57:2012/(R)2020; approved 18 Dec 2012, reaffirmed 9 Oct 2020},
  doi       = {10.2345/9781570204784},
  isbn      = {9781570204784}
}

@article{silva2026,
  author  = {Silva, Guilherme A. L. and Silva, Pedro H. L. and Moreira, Gladston J. P. and Freitas, Vander L. de S. and Gertrudes, Jadson C. and Luz, Eduardo J. da S.},
  title   = {A systematic review of {ECG} arrhythmia classification: Embedded feasibility, adherence to standards, and fair evaluation},
  journal = {Research on Biomedical Engineering},
  volume  = {42},
  number  = {3},
  pages   = {42},
  year    = {2026},
  doi     = {10.1007/s42600-026-00485-z},
  note    = {Art. no. 42; open access CC BY 4.0; preprint arXiv:2503.07276}
}

@article{sadrawi2017,
  author  = {Sadrawi, Muammar and Lin, Chien-Hung and Lin, Yin-Tsong and Hsieh, Yita and Kuo, Chia-Chun and Chien, Jen Chien and Haraikawa, Koichi and Abbod, Maysam F. and Shieh, Jiann-Shing},
  title   = {Arrhythmia evaluation in wearable {ECG} devices},
  journal = {Sensors},
  volume  = {17},
  number  = {11},
  pages   = {2445},
  year    = {2017},
  doi     = {10.3390/s17112445},
  note    = {PMID: 29068369; PMCID: PMC5712868}
}

@article{luz2016,
  author  = {Luz, Eduardo Jos{\'e} da S. and Schwartz, William Robson and C{\'a}mara-Ch{\'a}vez, Guillermo and Menotti, David},
  title   = {{ECG}-based heartbeat classification for arrhythmia detection: A survey},
  journal = {Computer Methods and Programs in Biomedicine},
  volume  = {127},
  pages   = {144--164},
  year    = {2016},
  doi     = {10.1016/j.cmpb.2015.12.008},
  note    = {PMID: 26775139}
}

@article{pollard2026,
  author  = {Pollard, Tom and Moody, Benjamin E. and Lehman, Li-wei H. and Gow, Brian J. and Fernandes, Chrystinne and Xie, Chen and Johnson, Alistair and Mark, Roger G. and Heldt, Thomas},
  title   = {{PhysioNet} as a global platform for biomedical research},
  journal = {Nature Health},
  volume  = {1},
  number  = {8},
  pages   = {792--795},
  year    = {2026},
  doi     = {10.1038/s44360-026-00096-z}
}

@article{almousa2023,
  author  = {Al-Mousa, Amjed and Baniissa, Joud and Hashem, Tala and Ibraheem, Tala},
  title   = {Enhanced electrocardiogram machine learning-based classification with emphasis on fusion and unknown heartbeat classes},
  journal = {Digital Health},
  volume  = {9},
  pages   = {20552076231187608},
  year    = {2023},
  doi     = {10.1177/20552076231187608},
  note    = {PMID: 37469959; PMCID: PMC10353025}
}

@inproceedings{clifford2017,
  author    = {Clifford, Gari D. and Liu, Chengyu and Moody, Benjamin and Lehman, Li-wei and Silva, Ikaro and Li, Qiao and Johnson, Alistair and Mark, Roger},
  title     = {{AF} classification from a short single lead {ECG} recording: The {PhysioNet/Computing in Cardiology Challenge 2017}},
  booktitle = {2017 Computing in Cardiology (CinC)},
  pages     = {1--4},
  year      = {2017},
  doi       = {10.22489/CinC.2017.065-469},
  note      = {Not a MIT-BIH reference; different dataset (AliveCor single-lead AF recordings)}
}
```

---

## F. Suggested use map

| Report location | Cite |
|---|---|
| Introduction / ECG background / QRS detection | `pantompkins1985`; optionally `luz2016` |
| Dataset and licence | `mitdb2005`, `moody2001mitdb`, `goldberger2000` |
| Preprocessing / QRS reference | `pantompkins1985` |
| Inter-patient protocol and DS1/DS2 | `dechazal2004` (protocol), `silva2026` (secondary summary), optionally `dechazal2006` |
| Class definitions / AAMI mapping | `aamiEC57`; `silva2026`, `sadrawi2017` (supporting secondary sources) |
| Metrics (Se/PPV/FPR per class) | `aamiEC57`, `sadrawi2017`, `silva2026`; `dechazal2004` comparator numbers |
| Imbalance / leakage discussion | `silva2026`, `luz2016`, `dechazal2004` |
| Limitations / dataset caveats | PhysioNet page (`mitdb2005`) quotes; `silva2026` |
