#!/usr/bin/env python3
"""
tests/test_industrial_suite.py
==============================
Standalone unit tests for `geo60-inline-inspection` (v0.1.0).

Run with:
    python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v
"""
from __future__ import annotations

import ctypes
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from geo60_runtime import AlignedBank, Geo60EvalResult, Geo60Runtime, PruneMode, alloc_aligned_bank
from inline_qa.laser_line_sim import DEFECT_TYPES, SKU_NAMES, SKU_SPECS, simulate_laser_scan
from inline_qa.rotary_60bin_bench import (
    ROTARY_CLASSES,
    encode_fft_1d_32b,
    encode_rotary_base60_q15,
    run_rotary_benchmark,
    synthesize_rotary_60bin,
)
from inline_qa.temporal_gate import TemporalGateTracker, compute_label_shannon_entropy
from run_benchmark import (
    encode_opencv_ccomp_hybrid,
    run_laser_conveyor_benchmark,
    run_temporal_conveyor_benchmark,
    strip_border_intruders,
)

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
        unaligned_buf = np.zeros(200, dtype=np.uint8)
        off = 1 if (unaligned_buf.ctypes.data % 64 == 0) else 0
        out_unaligned = unaligned_buf[off : off + 128]
        v = self.engine.encode_128(s.mask, out=out_unaligned)
        self.assertEqual(v.shape, (128,))
        self.assertEqual(int(v[0]), 1)
        self.assertEqual(int(v[1]) + int(v[2]) + int(v[3]), 16)
        self.assertEqual(int(v[5]), 2)

        d_self = self.engine.distance_128(out_unaligned, out_unaligned, prune_mode=PruneMode.OFF)
        self.assertEqual(d_self, 0)
        bank.data[0] = out_unaligned
        idx, dist = self.engine.search_top1_128(out_unaligned, bank, prune_mode=PruneMode.CONSERVATIVE)
        self.assertEqual(idx, 0)
        self.assertEqual(dist, 0)

    def test_02_slot0_byte5_and_ccomp_detect_obstructed_bores(self) -> None:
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

            nh_ok, vec_ok = encode_opencv_ccomp_hybrid(s_ok.mask)
            nh_def, _vec_def = encode_opencv_ccomp_hybrid(s_def.mask)
            self.assertEqual(vec_ok.shape, (36,))
            self.assertEqual(nh_ok, expected)
            self.assertNotEqual(nh_def, expected)

    def test_03_hardened_simulator_edge_cases_and_border_guard(self) -> None:
        self.assertIn("subtle_micro_burr", DEFECT_TYPES)
        rng = np.random.default_rng(314)
        _r, q_clean = alloc_aligned_bank(1)
        _r2, q_cleaned = alloc_aligned_bank(1)

        # Adjacent border intrusion must be stripped cleanly while keeping subtle burrs intact
        s_nom = simulate_laser_scan("bracket_2hole", rng, defect=None, rotation_deg=0.0, scale=1.0, jitter_px=0)
        s_intr = simulate_laser_scan(
            "bracket_2hole",
            np.random.default_rng(314),
            defect=None,
            rotation_deg=0.0,
            scale=1.0,
            jitter_px=0,
            adjacent_intrusion=True,
        )
        self.engine.encode_128(s_nom.mask, out=q_clean[0])
        self.engine.encode_128(strip_border_intruders(s_intr.mask), out=q_cleaned[0])
        d_intr = self.engine.distance_128(q_clean[0], q_cleaned[0], prune_mode=PruneMode.OFF)
        self.assertEqual(d_intr, 0)

        # Asymmetric occlusion and subtle micro-burr produce valid non-empty masks
        s_asym = simulate_laser_scan(
            "hinge_plate", rng, defect=None, occlusion_ratio=0.18, asymmetric_occlusion=True
        )
        s_uburr = simulate_laser_scan("cam_gear", rng, defect="subtle_micro_burr")
        self.assertGreater(int(np.count_nonzero(s_asym.mask)), 1000)
        self.assertGreater(int(np.count_nonzero(s_uburr.mask)), 1000)

    def test_04_conveyor_benchmark_outperforms_ccomp_fourier_and_hu(self) -> None:
        res = run_laser_conveyor_benchmark(self.engine, seed=202604)
        m_geo = res["methods"]["geo60_128B"]
        m_cc = res["methods"]["opencv_ccomp_hybrid"]
        m_ft = res["methods"]["fourier_contour_128B"]
        m_hu = res["methods"]["hu_moments_28B"]

        self.assertGreaterEqual(m_geo["sku_accuracy_ok_pct"], 98.0)
        self.assertGreaterEqual(m_geo["f1_pct"], 92.0)
        self.assertLessEqual(m_geo["frr_pct"], 2.5)
        self.assertEqual(m_geo["per_defect_recall_pct"]["obstructed_hole"], 100.0)
        self.assertEqual(m_cc["per_defect_recall_pct"]["obstructed_hole"], 100.0)

        # Fair 4-way comparison: geo60 beats CCOMP+Fourier hybrid, plain Fourier, and Hu
        self.assertGreater(m_geo["f1_pct"], m_cc["f1_pct"] + 4.0)
        self.assertLess(m_geo["frr_pct"], m_cc["frr_pct"])
        self.assertGreater(m_geo["f1_pct"], m_ft["f1_pct"] + 12.0)
        self.assertGreater(m_geo["f1_pct"], m_hu["f1_pct"] + 40.0)

    def test_05_temporal_gate_class_lock_and_entropy_hold(self) -> None:
        self.assertEqual(compute_label_shannon_entropy(["A", "A", "A"]), 0.0)
        self.assertGreater(compute_label_shannon_entropy(["A", "B", "C", "A"]), 0.70)

        tracker = TemporalGateTracker(lock_votes=3, recheck_interval=10)
        for f in range(3):
            out = tracker.update(
                f,
                [{"bbox": (0.2 + 0.05 * f, 0.3, 0.2, 0.3), "label": "OK:cam_gear", "dist_l1": 40, "confidence": 0.9}],
            )
            self.assertEqual(out[0]["stable_label"], "OK:cam_gear")
        needs, _tr = tracker.should_classify_bbox(3, (0.35, 0.3, 0.2, 0.3))
        self.assertFalse(needs)

        res = run_laser_conveyor_benchmark(self.engine, seed=202604)
        temp = run_temporal_conveyor_benchmark(self.engine, res["_artifacts"], seed=202699)
        raw = temp["raw_single_frame_at_ejector"]
        trk = temp["temporal_gate_locked"]
        self.assertGreater(trk["f1_pct"], raw["f1_pct"])
        self.assertGreaterEqual(trk["recall_pct"], 96.0)
        self.assertLess(trk["frr_pct"], raw["frr_pct"])
        self.assertLessEqual(trk["frr_pct"], 1.0)
        self.assertGreaterEqual(trk["geo60_calls_saved_pct"], 40.0)

    def test_08_eval_unified_cartridge_and_firm_reject_override(self) -> None:
        self.assertEqual(ctypes.sizeof(Geo60EvalResult), 64)
        self.assertTrue(self.engine.has_eval_unified)
        rng = np.random.default_rng(99)
        for class_idx, sku in enumerate(SKU_NAMES, start=1):
            s = simulate_laser_scan(sku, rng, defect=None, jitter_px=1)
            res, code = self.engine.eval_unified(s.mask, bank=None)
            self.assertEqual(code.shape, (128,))
            self.assertEqual(int(res.top1_class_id), class_idx)
            self.assertEqual(int(res.hole_count), SKU_SPECS[sku]["expected_holes"])
            self.assertGreater(int(res.raw_area), 1000)
            self.assertGreater(int(res.hull_solidity_q8), 0)
            self.assertLess(int(res.structural_dist), 250)
            self.assertGreaterEqual(int(res.perim_hull_ratio_q8), 256)
            self.assertGreater(int(res.turning_excess_q8), 0)

        # Prior OK lock must ignore an occluded wedge glitch, but break on an unoccluded firm defect
        tracker = TemporalGateTracker(lock_votes=3, recheck_interval=12, ok_recheck_interval=3)
        for f in range(3):
            out = tracker.update(
                f,
                [{
                    "bbox": (0.2 + 0.05 * f, 0.3, 0.2, 0.3),
                    "label": "OK:bracket_2hole",
                    "dist_l1": 60,
                    "confidence": 0.90,
                    "raw_area": 10000,
                }],
            )
            self.assertEqual(out[0]["stable_label"], "OK:bracket_2hole")
        self.assertTrue(out[0]["locked"])

        # Occluded glitch (low confidence + area drop) must NOT break OK lock
        out_occ = tracker.update(
            3,
            [{
                "bbox": (0.35, 0.3, 0.2, 0.3),
                "label": "REJECT",
                "dist_l1": 350,
                "confidence": 0.70,
                "raw_area": 8100,
                "hole_mismatch": True,
                "firm_defect": True,
            }],
        )
        self.assertEqual(out_occ[0]["stable_label"], "OK:bracket_2hole")

        # Centered, unoccluded firm defect overrides OK lock -> REJECT
        out_firm = tracker.update(
            4,
            [{
                "bbox": (0.40, 0.3, 0.2, 0.3),
                "label": "REJECT",
                "dist_l1": 240,
                "confidence": 0.90,
                "raw_area": 10150,
                "hole_mismatch": True,
                "firm_defect": True,
            }],
        )
        self.assertEqual(out_firm[0]["stable_label"], "REJECT")

    def test_06_rotary_60bin_base60_q15_vs_fft_1d(self) -> None:
        rng = np.random.default_rng(123)
        w = synthesize_rotary_60bin("midband_resonance", rng)
        v_b60 = encode_rotary_base60_q15(w)
        v_fft = encode_fft_1d_32b(w)
        self.assertEqual(v_b60.nbytes, 32)
        self.assertEqual(v_fft.nbytes, 32)

        for shift in (1, 10, 23, 47):
            v_shift = encode_rotary_base60_q15(np.roll(w, shift))
            max_diff = int(np.max(np.abs(v_b60.astype(np.int16) - v_shift.astype(np.int16))))
            self.assertLessEqual(max_diff, 1)

        rot = run_rotary_benchmark(seed=2026)
        self.assertIn("base60_1d_32B", rot)
        self.assertIn("fft_1d_32B", rot)
        self.assertEqual(set(rot.keys()), {"n_test_revolutions", "regimes", "base60_1d_32B", "fft_1d_32B"})
        self.assertGreaterEqual(rot["base60_1d_32B"]["regime_accuracy_pct"], 98.0)
        self.assertGreaterEqual(rot["fft_1d_32B"]["regime_accuracy_pct"], 98.0)
        self.assertLessEqual(rot["base60_1d_32B"]["false_alarm_rate_pct"], 2.0)

    def test_07_benchmark_results_json_and_media_files(self) -> None:
        json_path = ROOT_DIR / "benchmark_results.json"
        self.assertTrue(json_path.is_file())
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for key in ("hardware", "conveyor_2d_laser", "temporal_gate", "rotary_1d_60bin"):
            self.assertIn(key, data)
        self.assertIn("opencv_ccomp_hybrid", data["conveyor_2d_laser"]["methods"])
        self.assertEqual(set(data["rotary_1d_60bin"]["regimes"]), set(ROTARY_CLASSES))
        self.assertIn("fft_1d_32B", data["rotary_1d_60bin"])


if __name__ == "__main__":
    unittest.main()
