"""Fast unit tests for the core preprocessing, feature and metric logic.

Run from the repository root with:
    .\.venv\Scripts\python.exe -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bmsp_ecg.config import (  # noqa: E402
    AAMI_CLASSES,
    AAMI_SYMBOL_TO_CLASS,
    POST_SAMPLES,
    PRE_SAMPLES,
    WINDOW_SAMPLES,
)
from bmsp_ecg.data import RecordData, bandpass_filter, map_symbols_to_aami  # noqa: E402
from bmsp_ecg.evaluation import compute_metrics, task_targets  # noqa: E402
from bmsp_ecg.features import (  # noqa: E402
    FEATURE_NAMES,
    extract_record_features,
    feature_view_indices,
)
from bmsp_ecg.models import balanced_sample_weights  # noqa: E402


def make_synthetic_record(fs: int = 360, seconds: int = 24) -> RecordData:
    """Two-lead pseudo-ECG with alternating normal and ventricular-like beats."""
    n = fs * seconds
    t = np.arange(n) / fs
    signal = np.zeros((n, 2), dtype=np.float64)
    symbols: list[str] = []
    samples: list[int] = []
    for j, s in enumerate(np.arange(1.0, seconds - 1.0, 0.8)):
        idx = int(round(s * fs))
        is_v = (j % 5 == 2)
        width = 0.09 if is_v else 0.045
        amp = 1.6 if is_v else 1.0
        # Simple biphasic QRS-like Gaussian pulse; opposite T-wave polarity for V.
        qrs = amp * np.exp(-0.5 * ((t - s) / width) ** 2)
        t_wave = (0.25 if is_v else 0.20) * np.exp(-0.5 * ((t - s - 0.27) / 0.07) ** 2)
        if is_v:
            t_wave *= -1
        baseline = 0.15 * np.sin(2 * np.pi * 0.18 * t + 0.2)
        signal[:, 0] += qrs + t_wave + baseline
        signal[:, 1] += 0.6 * qrs - 0.4 * t_wave + 0.05 * np.sin(2 * np.pi * 0.3 * t)
        samples.append(idx)
        symbols.append("V" if is_v else "N")
    # Insert a non-beat rhythm-change annotation and a beat annotation with L.
    samples.append(samples[2] + 5)
    symbols.append("+")
    # Keep annotation sample order strictly increasing.
    order = np.argsort(np.asarray(samples))
    samples_arr = np.asarray(samples, dtype=np.int64)[order]
    symbols_arr = np.asarray(symbols, dtype=object)[order]
    filtered = bandpass_filter(signal, fs=fs)
    return RecordData(
        record="999",
        signal=signal,
        filtered=filtered,
        fs=fs,
        sig_names=["MLII", "V1"],
        units=["mV", "mV"],
        ann_samples=samples_arr,
        ann_symbols=symbols_arr,
        comments=[],
    )


class TestSignalAndMapping(unittest.TestCase):
    def test_bandpass_removes_dc_and_high_frequency(self):
        fs = 360
        t = np.arange(fs * 20) / fs
        x = 4.0 + 0.5 * np.sin(2 * np.pi * 5 * t) + 0.1 * np.sin(2 * np.pi * 55 * t)
        y = bandpass_filter(x, fs=fs)
        self.assertEqual(y.shape, x.shape)
        # Zero-phase filtering removes the DC offset and strongly attenuates 55 Hz.
        self.assertLess(abs(float(np.mean(y[500:-500]))), 0.08)
        # 5 Hz component amplitude should remain close to 0.5 after the band-pass.
        self.assertGreater(np.std(y[500:-500]), 0.25)
        self.assertLess(np.std(y[500:-500]), 0.5)

    def test_aami_symbol_mapping(self):
        syms = ["N", "L", "R", "e", "j", "A", "a", "J", "S", "V", "E", "F", "/", "f", "Q", "+", "~"]
        mapped = map_symbols_to_aami(syms)
        self.assertEqual(list(mapped[:5]), ["N"] * 5)
        self.assertEqual(list(mapped[5:9]), ["S"] * 4)
        self.assertEqual(list(mapped[9:11]), ["V"] * 2)
        self.assertEqual(list(mapped[11:15]), ["F", "Q", "Q", "Q"])
        self.assertEqual(list(mapped[15:]), ["", ""])

    def test_feature_groups_and_names(self):
        self.assertEqual(len(FEATURE_NAMES), 10 + 2 * (48 + 48 + 8))
        self.assertEqual(len(feature_view_indices("rr_only")), 10)
        self.assertEqual(len(feature_view_indices("morph_only")), 208)
        self.assertEqual(len(feature_view_indices("rr_morph")), len(FEATURE_NAMES))
        self.assertEqual(len(set(FEATURE_NAMES)), len(FEATURE_NAMES))


class TestFeatureExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rd = make_synthetic_record()
        cls.X, cls.meta, cls.stats = extract_record_features(cls.rd)

    def test_window_constants(self):
        self.assertEqual(WINDOW_SAMPLES, PRE_SAMPLES + POST_SAMPLES + 1)
        self.assertEqual(WINDOW_SAMPLES, 253)

    def test_shapes_and_finite_values(self):
        self.assertEqual(self.X.shape[1], len(FEATURE_NAMES))
        self.assertEqual(len(self.X), len(self.meta))
        self.assertTrue(np.isfinite(self.X).all())
        self.assertGreater(len(self.X), 0)

    def test_boundary_beats_are_dropped_but_nonbeat_ignored(self):
        # First and last mapped beats lack both neighbours; non-beat '+' is ignored.
        self.assertEqual(self.stats.n_mapped_beats, len(self.meta) + 2)
        self.assertEqual(self.stats.n_boundary_beats_dropped, 2)
        self.assertEqual(self.stats.n_window_beats_dropped, 0)
        self.assertNotIn("+", set(self.meta["symbol"]))
        self.assertEqual(set(self.meta["aami"]), {"N", "V"})
        self.assertEqual(self.stats.n_unmapped_annotation_events, 1)

    def test_rr_features_are_physiologically_plausible(self):
        name_to_idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
        rr_pre = self.X[:, name_to_idx["rr_pre_s"]]
        rr_post = self.X[:, name_to_idx["rr_post_s"]]
        self.assertTrue(np.allclose(rr_pre, 0.8, atol=0.02))
        self.assertTrue(np.allclose(rr_post, 0.8, atol=0.02))
        # The synthetic V beats have a wider, larger QRS and inverted T wave.
        p2p0 = self.X[:, name_to_idx["ch0_p2p_mv"]]
        v_mask = self.meta["aami"].to_numpy() == "V"
        self.assertGreater(float(p2p0[v_mask].mean()), float(p2p0[~v_mask].mean()))

    def test_metadata_consistency(self):
        self.assertTrue((self.meta["record"] == "999").all())
        # R-peak annotation index should be inside the eligible beat range.
        for _, row in self.meta.head(3).iterrows():
            i = int(row["ann_index"])
            self.assertEqual(self.rd.ann_symbols[i], row["symbol"])
            self.assertEqual(int(self.rd.ann_samples[i]), int(row["sample"]))
            self.assertTrue(0 <= int(row["sample"]) - PRE_SAMPLES)
            self.assertLess(int(row["sample"]) + POST_SAMPLES, len(self.rd.signal))


class TestMetricsAndWeights(unittest.TestCase):
    def test_balanced_weights(self):
        y = np.array([0, 0, 0, 1])
        w = balanced_sample_weights(y)
        self.assertEqual(w.shape, y.shape)
        self.assertAlmostEqual(float(w[y == 1].sum()), float(w[y == 0].sum()), places=8)

    def test_binary_metrics_perfect_and_imperfect(self):
        y = np.array([0, 0, 1, 1])
        proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
        res = compute_metrics("veb_binary", y, proba, [0, 1])
        self.assertAlmostEqual(res["veb_f1"], 1.0)
        self.assertEqual(res["tp"], 2)
        self.assertEqual(res["fn"], 0)
        self.assertAlmostEqual(res["veb_auroc"], 1.0)
        # Force one false negative using a threshold above all predicted scores.
        res2 = compute_metrics("veb_binary", y, proba, [0, 1], threshold=0.95)
        self.assertEqual(res2["tp"], 0)
        self.assertEqual(res2["fn"], 2)
        self.assertAlmostEqual(res2["veb_recall"], 0.0)

    def test_multiclass_metrics_include_support_classes(self):
        y = np.array(["N", "N", "V", "V", "S"])
        proba = np.zeros((5, 5))
        proba[0, 0] = 0.9; proba[1, 0] = 0.8
        proba[2, 2] = 0.7; proba[3, 2] = 0.9; proba[4, 1] = 0.8
        res = compute_metrics("aami5", y, proba, AAMI_CLASSES)
        self.assertEqual(res["n"], 5)
        self.assertAlmostEqual(res["veb_recall"], 1.0)
        self.assertEqual(res["per_class"][0]["support"], 2)
        self.assertEqual(len(res["confusion_matrix"]["matrix"]), 5)
        self.assertEqual(sum(sum(r) for r in res["confusion_matrix"]["matrix"]), 5)

    def test_task_targets(self):
        import pandas as pd
        meta = pd.DataFrame({"aami": ["N", "V", "S", "F", "Q"]})
        self.assertEqual(list(task_targets(meta, "aami5")), ["N", "V", "S", "F", "Q"])
        self.assertEqual(list(task_targets(meta, "veb_binary")), [0, 1, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
