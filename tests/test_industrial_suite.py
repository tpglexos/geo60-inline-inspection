#!/usr/bin/env python3
"""
tests/test_industrial_suite.py
==============================
Standalone unit tests for `geo60-inline-inspection` (v0.1.0).

Run with:
    python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from geo60_runtime import AlignedBank, Geo60Runtime, PruneMode, alloc_aligned_bank
from inline_qa.laser_line_sim import SKU_NAMES, SKU_SPECS, simulate_laser_scan
from inline_qa.rotary_60bin_bench import (
    ROTARY_CLASSES,
    encode_rotary_base60_q15,
    run_rotary_benchmark,
    synthesize_rotary_60bin,
)
from inline_qa.temporal_gate import TemporalGateTracker, compute_label_shannon_entropy
from run_benchmark import run_laser_conveyor_benchmark, run_temporal_conveyor_benchmark

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestGeo60InlineInspection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cv2.setNumThreads(1)
        cls.engine = Geo60Runtime()

    def test_01_runtime_alignment_and_unaligned_input_safety(self) -> None:
        self.assertTrue((ROOT_DIR / "bin" / "linux-x86_64" / "libgeo60.so").is_file())
        bank = AlignedBank(4)
        self.assertEqual(bank.data.ctypes.data % 64, 0)

        rng = np.random.default_rng(7)
        s = simulate_laser_scan("bracket_2hole", rng, defect=None)
        # Deliberately pass an unaligned slice view as `out` and query
        unaligned_buf = np.zeros(200, dtype=np.uint8)
        off = 1 if (unaligned_buf.ctypes.data % 64 == 0) else 0
        out_unaligned = unaligned_buf[off : off + 128]
        v = self.engine.encode_128(s.mask, out=out_unaligned)
        self.assertEqual(v.shape, (128,))
        self.assertEqual(int(v[0]), 1)
        self.assertEqual(int(v[1]) + int(v[2]) + int(v[3]), 16)
        self.assertEqual(int(v[5]), 2)

        # Unaligned distance & search must also work safely
        d_self = self.engine.distance_128(out_unaligned, out_unaligned, prune_mode=PruneMode.OFF)
        self.assertEqual(d_self, 0)
        bank.data[0] = out_unaligned
        idx, dist = self.engine.search_top1_128(out_unaligned, bank, prune_mode=PruneMode.CONSERVATIVE)
        self.assertEqual(idx, 0)
        self.assertEqual(dist, 0)

    def test_02_slot0_byte5_detects_obstructed_bores(self) -> None:
        rng = np.random.default_rng(42)
        _r1, q_ok = alloc_aligned_bank(1)
        _r2, q_def = alloc_aligned_bank(1)

        for sku in SKU_NAMES:
            expected = SKU_SPECS[sku]["expected_holes"]
            s_ok = simulate_laser_scan(sku, rng, defect=None, jitter_px=1)
            s_def = simulate_laser_scan(sku, rng, defect="obstructed_hole", jitter_px=1)
            self.engine.encode_128(s_ok.mask, out=q_ok[0])
            self.engine.encode_128(s_def.mask, out=q_def[0])
            self.assertEqual(int(q_ok[0, 5]), expected)
            self.assertNotEqual(int(q_def[0, 5]), expected)

    def test_03_conveyor_benchmark_outperforms_classical_baselines(self) -> None:
        res = run_laser_conveyor_benchmark(self.engine, seed=202604)
        m_geo = res["methods"]["geo60_128B"]
        m_ft = res["methods"]["fourier_contour_128B"]
        m_hu = res["methods"]["hu_moments_28B"]

        self.assertGreaterEqual(m_geo["sku_accuracy_ok_pct"], 98.0)
        self.assertGreaterEqual(m_geo["f1_pct"], 95.0)
        self.assertLessEqual(m_geo["frr_pct"], 2.5)
        self.assertEqual(m_geo["per_defect_recall_pct"]["obstructed_hole"], 100.0)
        self.assertGreater(m_geo["f1_pct"], m_ft["f1_pct"] + 10.0)
        self.assertGreater(m_geo["f1_pct"], m_hu["f1_pct"] + 40.0)

    def test_04_temporal_gate_class_lock_and_entropy_hold(self) -> None:
        # Unit check entropy spike trigger
        self.assertEqual(compute_label_shannon_entropy(["A", "A", "A"]), 0.0)
        self.assertGreater(compute_label_shannon_entropy(["A", "B", "C", "A"]), 0.70)

        tracker = TemporalGateTracker(lock_votes=3, recheck_interval=10)
        # 3 clean frames lock the class
        for f in range(3):
            out = tracker.update(f, [{"bbox": (0.2 + 0.05 * f, 0.3, 0.2, 0.3), "label": "OK:cam_gear", "dist_l1": 40, "confidence": 0.9}])
            self.assertEqual(out[0]["stable_label"], "OK:cam_gear")
        needs, _tr = tracker.should_classify_bbox(3, (0.35, 0.3, 0.2, 0.3))
        self.assertFalse(needs)

        # Full 60-transit occlusion benchmark
        res = run_laser_conveyor_benchmark(self.engine, seed=202604)
        temp = run_temporal_conveyor_benchmark(self.engine, res["_artifacts"], seed=202699)
        raw = temp["raw_single_frame_at_ejector"]
        trk = temp["temporal_gate_locked"]
        self.assertGreater(trk["f1_pct"], raw["f1_pct"])
        self.assertLess(trk["frr_pct"], raw["frr_pct"])
        self.assertLessEqual(trk["frr_pct"], 5.0)
        self.assertGreaterEqual(trk["geo60_calls_saved_pct"], 40.0)

    def test_05_rotary_60bin_phase_invariance_and_accuracy(self) -> None:
        rng = np.random.default_rng(123)
        w = synthesize_rotary_60bin("midband_resonance", rng)
        v_orig = encode_rotary_base60_q15(w)
        for shift in (1, 10, 23, 47):
            v_shift = encode_rotary_base60_q15(np.roll(w, shift))
            max_diff = int(np.max(np.abs(v_orig.astype(np.int16) - v_shift.astype(np.int16))))
            self.assertLessEqual(max_diff, 1)

        rot = run_rotary_benchmark(engine=self.engine, seed=2026)
        self.assertGreaterEqual(rot["base60_1d_32B"]["regime_accuracy_pct"], 98.0)
        self.assertGreaterEqual(rot["polar_libgeo60_128B"]["regime_accuracy_pct"], 98.0)
        self.assertLessEqual(rot["base60_1d_32B"]["false_alarm_rate_pct"], 2.0)

    def test_06_benchmark_results_and_media_artifacts(self) -> None:
        json_path = ROOT_DIR / "benchmark_results.json"
        if json_path.is_file():
            data = json.loads(json_path.read_text(encoding="utf-8"))
            for key in ("hardware", "conveyor_2d_laser", "temporal_gate", "rotary_1d_60bin"):
                self.assertIn(key, data)
            self.assertEqual(set(data["rotary_1d_60bin"]["regimes"]), set(ROTARY_CLASSES))


if __name__ == "__main__":
    unittest.main()
