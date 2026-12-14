#!/usr/bin/env python3
"""
run_benchmark.py
================
Standalone 1-CPU-core benchmark suite for `geo60-inline-inspection` (v0.1.0).

Benchmarks:
  [A] 2D Laser Line Profiler / Optical Light Curtain Conveyor Inspection:
        - 6 industrial SKUs, 72 nominal prototypes (9.0 KiB RAM in L1d)
        - Strictly held-out nominal-only calibration split (zero defect leakage)
        - 240 OK (25% with adjacent-part curtain border intrusion) + 300 defective scans
          (`obstructed_hole`, `edge_burr`, `subtle_micro_burr`, `chipped_corner`, `bent_deformed`)
        - Head-to-head on 1 CPU thread:
            1. `geo60_128B` (`libgeo60.so` AVX2 + Slot-0 Byte 5 hole gate + border guard)
            2. `opencv_ccomp_hybrid` (`cv2.RETR_CCOMP` hole count/area ratio + Fourier + invariants)
            3. `fourier_contour_128B` (outer-contour 1D complex FFT magnitudes, float32)
            4. `hu_moments_28B` (7 log-stabilized Hu moments, float32)
  [B] Multi-Scan Conveyor Transit (`TemporalGateTracker` Class Lock + Entropy Hold)
      under 18% transient asymmetric dust/clamp occlusion before pneumatic ejection.
  [C] 1D Rotary Actuator Telemetry (`base60_1d_32B` Q15 vs. `fft_1d_32B` float32,
      60 bins/rev, arbitrary shaft phase, 400 revolutions).

Usage:
    python3 run_benchmark.py
"""
from __future__ import annotations

import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from geo60_runtime import AlignedBank, Geo60EvalResult, Geo60Runtime, PruneMode, alloc_aligned_bank
from inline_qa.laser_line_sim import (
    DEFECT_TYPES,
    SKU_NAMES,
    LaserScanSample,
    simulate_laser_scan,
)
from inline_qa.rotary_60bin_bench import run_rotary_benchmark
from inline_qa.temporal_gate import TemporalGateTracker

ROOT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Feature Extractors & Curtain Border Guard
# ---------------------------------------------------------------------------

def strip_border_intruders(mask: np.ndarray) -> np.ndarray:
    """
    Lightweight curtain-border guard: checks if any 2-px outer border contains
    foreground pixels and, only when touched, removes disconnected smaller external
    blobs entering from an adjacent conveyor part while keeping all connected
    burrs and internal holes intact.
    """
    if not (mask[:, :2].any() or mask[:, -2:].any() or mask[:2, :].any() or mask[-2:, :].any()):
        return mask
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(cnts) <= 1:
        return mask
    main_idx = max(range(len(cnts)), key=lambda i: cv2.contourArea(cnts[i]))
    out = mask.copy()
    for i, c in enumerate(cnts):
        if i != main_idx:
            cv2.drawContours(out, [c], -1, 0, -1)
    return out


def encode_hu_moments(mask: np.ndarray) -> np.ndarray:
    """7 log-stabilized Hu moments (float32, 28 bytes)."""
    m = cv2.moments((mask > 127).astype(np.uint8), binaryImage=True)
    hu = cv2.HuMoments(m).reshape(7)
    out = np.zeros(7, dtype=np.float32)
    for i in range(7):
        v = float(hu[i])
        if abs(v) > 1e-12:
            out[i] = float(-math.copysign(1.0, v) * math.log10(abs(v)))
    return out


def _fourier_from_pts(outer_pts: np.ndarray, n_pts: int = 128) -> np.ndarray:
    if len(outer_pts) < 8:
        return np.zeros(32, dtype=np.float32)
    closed = np.vstack([outer_pts, outer_pts[0:1]])
    segs = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    total_len = float(cum[-1])
    if total_len < 1e-6:
        return np.zeros(32, dtype=np.float32)

    sample_s = np.linspace(0.0, total_len, n_pts, endpoint=False)
    xs = np.interp(sample_s, cum, closed[:, 0])
    ys = np.interp(sample_s, cum, closed[:, 1])
    z = (xs - np.mean(xs)) + 1j * (ys - np.mean(ys))

    fft_z = np.fft.fft(z)
    norm = max(1e-6, float(np.abs(fft_z[1])))
    pos = np.abs(fft_z[2:18]) / norm
    neg = np.abs(fft_z[-16:]) / norm
    return np.concatenate([pos, neg]).astype(np.float32)


def encode_fourier_contour_128b(mask: np.ndarray, n_pts: int = 128) -> np.ndarray:
    """Classical outer-contour Complex Fourier Descriptor (32 float32 = 128 B)."""
    cnts, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros(32, dtype=np.float32)
    outer_pts = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    return _fourier_from_pts(outer_pts, n_pts=n_pts)


def encode_opencv_ccomp_hybrid(mask: np.ndarray, n_pts: int = 128) -> Tuple[int, np.ndarray]:
    """
    Fair classical OpenCV hybrid baseline using two-level contour hierarchy (`RETR_CCOMP`):
      - Extracts the primary outer silhouette + counts true child internal holes (area >= 12 px)
      - Computes `hole_area_ratio`, `solidity`, `circularity`, and scaled hole count
      - Combines them with the 32-dim normalized outer-contour FFT descriptor (`36 float32 = 144 B`)
    Returns `(n_holes, feature_vector_f32)`.
    """
    bin_m = (mask > 127).astype(np.uint8)
    cnts, hier = cv2.findContours(bin_m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cnts or hier is None:
        return 0, np.zeros(36, dtype=np.float32)

    h0 = hier[0]
    outer_idxs = [i for i in range(len(cnts)) if h0[i][3] == -1]
    if not outer_idxs:
        return 0, np.zeros(36, dtype=np.float32)

    main_i = max(outer_idxs, key=lambda idx: cv2.contourArea(cnts[idx]))
    outer_cnt = cnts[main_i]
    outer_pts = outer_cnt.reshape(-1, 2).astype(np.float64)
    outer_area = max(1.0, float(cv2.contourArea(outer_cnt)))
    outer_perim = max(1.0, float(cv2.arcLength(outer_cnt, True)))

    n_holes = 0
    hole_area = 0.0
    child = int(h0[main_i][2])
    while child != -1:
        ha = float(cv2.contourArea(cnts[child]))
        if ha >= 12.0:
            n_holes += 1
            hole_area += ha
        child = int(h0[child][0])

    hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(outer_cnt))))
    solidity = (outer_area - hole_area) / hull_area
    circularity = (4.0 * math.pi * outer_area) / (outer_perim * outer_perim)
    hole_ratio = hole_area / outer_area

    ft = _fourier_from_pts(outer_pts, n_pts=n_pts)
    extras = np.array(
        [hole_ratio * 2.5, solidity * 1.5, circularity * 1.5, float(n_holes) * 0.1],
        dtype=np.float32,
    )
    return n_holes, np.concatenate([ft, extras]).astype(np.float32)


def _compute_binary_metrics(tp: int, fp: int, tn: int, fn: int) -> Dict[str, float]:
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
    frr = fp / max(1, fp + tn)
    return {
        "precision_pct": round(100.0 * prec, 2),
        "recall_pct": round(100.0 * rec, 2),
        "f1_pct": round(100.0 * f1, 2),
        "frr_pct": round(100.0 * frr, 2),
    }


# ---------------------------------------------------------------------------
# Reference Bank & Strict Nominal-Only Calibration
# ---------------------------------------------------------------------------

def build_reference_and_thresholds(
    engine: Geo60Runtime,
    seed: int = 202604,
) -> Dict[str, Any]:
    """Build nominal-only SKU reference bank and held-out calibrated OK/REJECT thresholds."""
    rng_bank = np.random.default_rng(seed)
    rng_cal = np.random.default_rng(seed + 101)

    n_bank_per_sku = 12
    n_cal_per_sku = 25
    n_protos = len(SKU_NAMES) * n_bank_per_sku

    bank_geo60 = AlignedBank(n_protos)
    bank_ccomp = np.zeros((n_protos, 36), dtype=np.float32)
    bank_ccomp_holes: List[int] = []
    bank_fourier = np.zeros((n_protos, 32), dtype=np.float32)
    bank_hu = np.zeros((n_protos, 7), dtype=np.float32)
    bank_skus: List[str] = []

    p_idx = 0
    bank_holes: List[int] = []
    bank_areas: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    bank_rgs: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    for sku in SKU_NAMES:
        for k in range(n_bank_per_sku):
            rot = (360.0 * k / n_bank_per_sku) + float(rng_bank.uniform(-5.0, 5.0))
            sample = simulate_laser_scan(sku, rng_bank, defect=None, rotation_deg=rot, jitter_px=1)
            res_b, _ = engine.eval_unified(sample.mask, bank=None, out_code=bank_geo60.data[p_idx])
            bank_holes.append(int(res_b.hole_count))
            bank_areas[sku].append(float(res_b.raw_area))
            bank_rgs[sku].append(float(res_b.raw_rg_q8))
            nh, vc = encode_opencv_ccomp_hybrid(sample.mask)
            bank_ccomp[p_idx] = vc
            bank_ccomp_holes.append(nh)
            bank_fourier[p_idx] = encode_fourier_contour_128b(sample.mask)
            bank_hu[p_idx] = encode_hu_moments(sample.mask)
            bank_skus.append(sku)
            p_idx += 1

    geo_hole_buckets: Dict[str, List[int]] = {s: [] for s in SKU_NAMES}
    ccomp_hole_buckets: Dict[str, List[int]] = {s: [] for s in SKU_NAMES}
    for i, sku in enumerate(bank_skus):
        geo_hole_buckets[sku].append(int(bank_holes[i]))
        ccomp_hole_buckets[sku].append(int(bank_ccomp_holes[i]))
    sku_expected_holes = {
        sku: int(round(statistics.median(vals))) for sku, vals in geo_hole_buckets.items()
    }
    sku_expected_ccomp_holes = {
        sku: int(round(statistics.median(vals))) for sku, vals in ccomp_hole_buckets.items()
    }

    cal_dists_geo: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    cal_struct_geo: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    cal_sol_geo: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    cal_hf_geo: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    cal_ph_geo: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    cal_te_geo: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    cal_area_geo: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    cal_rg_geo: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    cal_dists_cc: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    cal_dists_ft: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    cal_dists_hu: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    _rq, q_buf = alloc_aligned_bank(1)

    for sku in SKU_NAMES:
        for _ in range(n_cal_per_sku):
            s = simulate_laser_scan(sku, rng_cal, defect=None, jitter_px=1)
            res_c, _ = engine.eval_unified(s.mask, bank=bank_geo60, out_code=q_buf[0])
            psku = bank_skus[int(res_c.top1_proto_id)]
            cal_dists_geo[psku].append(float(res_c.dist_l1))
            cal_struct_geo[psku].append(float(res_c.structural_dist))
            cal_sol_geo[psku].append(float(res_c.hull_solidity_q8))
            cal_hf_geo[psku].append(float(res_c.hf_spike_energy_q8))
            cal_ph_geo[psku].append(float(res_c.perim_hull_ratio_q8))
            cal_te_geo[psku].append(float(res_c.turning_excess_q8))
            cal_area_geo[psku].append(float(res_c.raw_area))
            cal_rg_geo[psku].append(float(res_c.raw_rg_q8))

            _nh, vc = encode_opencv_ccomp_hybrid(s.mask)
            dc = np.linalg.norm(bank_ccomp - vc[None, :], axis=1)
            ic = int(np.argmin(dc))
            cal_dists_cc[bank_skus[ic]].append(float(dc[ic]))

            vf = encode_fourier_contour_128b(s.mask)
            df = np.linalg.norm(bank_fourier - vf[None, :], axis=1)
            if_ = int(np.argmin(df))
            cal_dists_ft[bank_skus[if_]].append(float(df[if_]))

            vh = encode_hu_moments(s.mask)
            dh = np.linalg.norm(bank_hu - vh[None, :], axis=1)
            ih = int(np.argmin(dh))
            cal_dists_hu[bank_skus[ih]].append(float(dh[ih]))

    def _cal_thresh(vals: List[float], margin_p95: float = 1.18, margin_max: float = 1.04) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        return float(max(np.percentile(arr, 95) * margin_p95, float(arr.max()) * margin_max))

    thresh_geo = {s: _cal_thresh(cal_dists_geo[s]) for s in SKU_NAMES}
    thresh_struct = {s: _cal_thresh(cal_struct_geo[s], margin_p95=1.20, margin_max=1.06) for s in SKU_NAMES}
    sol_med = {s: float(statistics.median(cal_sol_geo[s])) for s in SKU_NAMES}
    thresh_sol_dev = {
        s: max(8.0, _cal_thresh([abs(v - sol_med[s]) for v in cal_sol_geo[s]], margin_p95=1.28, margin_max=1.12))
        for s in SKU_NAMES
    }
    thresh_hf = {
        s: max(12.0, _cal_thresh(cal_hf_geo[s], margin_p95=1.35, margin_max=1.18))
        for s in SKU_NAMES
    }
    ph_med = {s: float(statistics.median(cal_ph_geo[s])) for s in SKU_NAMES}
    thresh_ph_dev = {
        s: max(14.0, _cal_thresh([abs(v - ph_med[s]) for v in cal_ph_geo[s]], margin_p95=1.30, margin_max=1.18))
        for s in SKU_NAMES
    }
    thresh_te = {
        s: max(256.0, _cal_thresh(cal_te_geo[s], margin_p95=1.22, margin_max=1.10))
        for s in SKU_NAMES
    }

    # Nominal +-8% stand-off scale + 1-2 px morphology jitter bounds on raw_area and raw_rg_q8
    area_bounds: Dict[str, Tuple[float, float]] = {}
    rg_bounds: Dict[str, Tuple[float, float]] = {}
    thresh_comp: Dict[str, float] = {}
    for s in SKU_NAMES:
        base_area = float(statistics.median(bank_areas[s]))
        base_rg = float(statistics.median(bank_rgs[s]))
        min_a = min(min(cal_area_geo[s]) * 0.90, base_area * (0.92 ** 2) * 0.88)
        max_a = max(max(cal_area_geo[s]) * 1.10, base_area * (1.08 ** 2) * 1.12)
        min_r = min(min(cal_rg_geo[s]) * 0.94, base_rg * 0.92 * 0.92)
        max_r = max(max(cal_rg_geo[s]) * 1.06, base_rg * 1.08 * 1.08)
        area_bounds[s] = (min_a, max_a)
        rg_bounds[s] = (min_r, max_r)

        comp_vals = [
            (d / thresh_geo[s])
            + 0.50 * (sd / thresh_struct[s])
            + 0.45 * (abs(sol - sol_med[s]) / thresh_sol_dev[s])
            + 0.60 * (hf / thresh_hf[s])
            + 0.30 * (abs(ph - ph_med[s]) / thresh_ph_dev[s])
            + 0.35 * (te / thresh_te[s])
            for d, sd, sol, hf, ph, te in zip(
                cal_dists_geo[s],
                cal_struct_geo[s],
                cal_sol_geo[s],
                cal_hf_geo[s],
                cal_ph_geo[s],
                cal_te_geo[s],
            )
        ]
        thresh_comp[s] = _cal_thresh(comp_vals, margin_p95=1.22, margin_max=1.08)

    return {
        "n_protos": n_protos,
        "n_cal_scans": len(SKU_NAMES) * n_cal_per_sku,
        "bank_geo60": bank_geo60,
        "bank_ccomp": bank_ccomp,
        "bank_fourier": bank_fourier,
        "bank_hu": bank_hu,
        "bank_skus": bank_skus,
        "sku_expected_holes": sku_expected_holes,
        "sku_expected_ccomp_holes": sku_expected_ccomp_holes,
        "thresh_geo": thresh_geo,
        "thresh_struct": thresh_struct,
        "sol_med": sol_med,
        "thresh_sol_dev": thresh_sol_dev,
        "thresh_hf": thresh_hf,
        "ph_med": ph_med,
        "thresh_ph_dev": thresh_ph_dev,
        "thresh_te": thresh_te,
        "area_bounds": area_bounds,
        "rg_bounds": rg_bounds,
        "thresh_comp": thresh_comp,
        "thresh_cc": {s: _cal_thresh(cal_dists_cc[s]) for s in SKU_NAMES},
        "thresh_ft": {s: _cal_thresh(cal_dists_ft[s]) for s in SKU_NAMES},
        "thresh_hu": {s: _cal_thresh(cal_dists_hu[s]) for s in SKU_NAMES},
    }


def evaluate_geo60_composite_gate(
    res: Geo60EvalResult,
    pred_sku: str,
    ref: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate strictly nominal-only composite inspection gate from single-pass Geo60EvalResult."""
    expected_holes = int(ref["sku_expected_holes"][pred_sku])
    hole_mismatch = int(res.hole_count) != expected_holes

    d_ratio = float(res.dist_l1) / float(ref["thresh_geo"][pred_sku])
    sd_ratio = float(res.structural_dist) / float(ref["thresh_struct"][pred_sku])
    sol_ratio = abs(float(res.hull_solidity_q8) - float(ref["sol_med"][pred_sku])) / float(ref["thresh_sol_dev"][pred_sku])
    hf_ratio = float(res.hf_spike_energy_q8) / float(ref["thresh_hf"][pred_sku])
    ph_ratio = abs(float(res.perim_hull_ratio_q8) - float(ref["ph_med"][pred_sku])) / float(ref["thresh_ph_dev"][pred_sku])
    te_ratio = float(res.turning_excess_q8) / float(ref["thresh_te"][pred_sku])
    comp_score = (
        d_ratio
        + 0.50 * sd_ratio
        + 0.45 * sol_ratio
        + 0.60 * hf_ratio
        + 0.30 * ph_ratio
        + 0.35 * te_ratio
    )
    comp_ratio = comp_score / float(ref["thresh_comp"][pred_sku])

    a_lo, a_hi = ref["area_bounds"][pred_sku]
    r_lo, r_hi = ref["rg_bounds"][pred_sku]
    scale_out = (
        float(res.raw_area) < a_lo
        or float(res.raw_area) > a_hi
        or float(res.raw_rg_q8) < r_lo
        or float(res.raw_rg_q8) > r_hi
    )

    is_def = bool(
        hole_mismatch
        or d_ratio > 1.0
        or sd_ratio > 1.0
        or sol_ratio > 1.0
        or hf_ratio > 1.08
        or ph_ratio > 1.12
        or te_ratio > 1.08
        or comp_ratio > 1.0
        or scale_out
    )
    firm_defect = bool(
        hole_mismatch
        or max(d_ratio, sd_ratio, sol_ratio, hf_ratio, ph_ratio, te_ratio, comp_ratio) >= 1.22
        or scale_out
    )
    return {
        "is_def": is_def,
        "hole_mismatch": hole_mismatch,
        "firm_defect": firm_defect,
        "d_ratio": d_ratio,
        "sd_ratio": sd_ratio,
        "sol_ratio": sol_ratio,
        "hf_ratio": hf_ratio,
        "ph_ratio": ph_ratio,
        "te_ratio": te_ratio,
        "comp_ratio": comp_ratio,
        "scale_out": scale_out,
    }


# ---------------------------------------------------------------------------
# Benchmark A: 2D Laser Line Profiler Conveyor Inspection
# ---------------------------------------------------------------------------

def run_laser_conveyor_benchmark(
    engine: Geo60Runtime,
    seed: int = 202604,
) -> Dict[str, Any]:
    ref = build_reference_and_thresholds(engine, seed=seed)
    bank_geo60: AlignedBank = ref["bank_geo60"]
    bank_ccomp: np.ndarray = ref["bank_ccomp"]
    bank_fourier: np.ndarray = ref["bank_fourier"]
    bank_hu: np.ndarray = ref["bank_hu"]
    bank_skus: List[str] = ref["bank_skus"]
    sku_expected_holes: Dict[str, int] = ref["sku_expected_holes"]
    sku_expected_ccomp_holes: Dict[str, int] = ref["sku_expected_ccomp_holes"]
    thresh_geo: Dict[str, float] = ref["thresh_geo"]
    thresh_cc: Dict[str, float] = ref["thresh_cc"]
    thresh_ft: Dict[str, float] = ref["thresh_ft"]
    thresh_hu: Dict[str, float] = ref["thresh_hu"]

    rng_test = np.random.default_rng(seed + 202)
    n_test_ok_per_sku = 40
    n_test_def_per_sku_type = 10

    test_samples: List[LaserScanSample] = []
    n_adjacent_intrusion_ok = 0
    for sku in SKU_NAMES:
        for k in range(n_test_ok_per_sku):
            # 25% of blind OK parts have an adjacent neighbor entering the curtain edge
            adj = (k % 4) == 0
            if adj:
                n_adjacent_intrusion_ok += 1
            test_samples.append(
                simulate_laser_scan(sku, rng_test, defect=None, jitter_px=1, adjacent_intrusion=adj)
            )
        for d_type in DEFECT_TYPES:
            for _ in range(n_test_def_per_sku_type):
                test_samples.append(simulate_laser_scan(sku, rng_test, defect=d_type, jitter_px=1))

    methods = ("geo60_128B", "opencv_ccomp_hybrid", "fourier_contour_128B", "hu_moments_28B")
    stats_m: Dict[str, Dict[str, Any]] = {
        name: {
            "enc_us": [],
            "match_us": [],
            "ok_sku_hits": 0,
            "ok_total": 0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "per_defect_hits": {d: 0 for d in DEFECT_TYPES},
            "per_defect_total": {d: 0 for d in DEFECT_TYPES},
            "hole_gate_catches": 0,
        }
        for name in methods
    }

    _rq, q_buf = alloc_aligned_bank(1)
    for s in test_samples[:10]:
        engine.eval_unified(strip_border_intruders(s.mask), bank=bank_geo60, out_code=q_buf[0])
        encode_opencv_ccomp_hybrid(s.mask)
        encode_fourier_contour_128b(s.mask)
        encode_hu_moments(s.mask)

    for sample in test_samples:
        is_def = sample.defect is not None

        # 1. geo60 128 B Unified (border intruder guard + geo60_eval_unified AVX2 + .g60b)
        t0 = time.perf_counter()
        cleaned_mask = strip_border_intruders(sample.mask)
        res_g, _ = engine.eval_unified(cleaned_mask, bank=bank_geo60, out_code=q_buf[0])
        t1 = time.perf_counter()
        pred_sku_g = bank_skus[int(res_g.top1_proto_id)]
        gate_g = evaluate_geo60_composite_gate(res_g, pred_sku_g, ref)
        hole_mismatch = bool(gate_g["hole_mismatch"])
        pred_def_g = bool(gate_g["is_def"])

        sg = stats_m["geo60_128B"]
        # Single-pass unified call combines encoding + matching + structural gate
        sg["enc_us"].append((t1 - t0) * 1e6)
        sg["match_us"].append(0.0)
        if not is_def:
            sg["ok_total"] += 1
            if pred_sku_g == sample.sku:
                sg["ok_sku_hits"] += 1
            sg["fp" if pred_def_g else "tn"] += 1
        else:
            sg["per_defect_total"][sample.defect] += 1
            if pred_def_g:
                sg["tp"] += 1
                sg["per_defect_hits"][sample.defect] += 1
                if hole_mismatch and sample.defect == "obstructed_hole":
                    sg["hole_gate_catches"] += 1
            else:
                sg["fn"] += 1

        # 2. Fair OpenCV CCOMP + Fourier Hybrid (144 B float32 + hole count hierarchy)
        t0 = time.perf_counter()
        nh, vc = encode_opencv_ccomp_hybrid(sample.mask)
        t1 = time.perf_counter()
        dc = np.linalg.norm(bank_ccomp - vc[None, :], axis=1)
        ic = int(np.argmin(dc))
        dist_c = float(dc[ic])
        t2 = time.perf_counter()
        pred_sku_c = bank_skus[ic]
        ccomp_hole_err = nh != sku_expected_ccomp_holes[pred_sku_c]
        pred_def_c = ccomp_hole_err or (dist_c > thresh_cc[pred_sku_c])

        sc = stats_m["opencv_ccomp_hybrid"]
        sc["enc_us"].append((t1 - t0) * 1e6)
        sc["match_us"].append((t2 - t1) * 1e6)
        if not is_def:
            sc["ok_total"] += 1
            if pred_sku_c == sample.sku:
                sc["ok_sku_hits"] += 1
            sc["fp" if pred_def_c else "tn"] += 1
        else:
            sc["per_defect_total"][sample.defect] += 1
            if pred_def_c:
                sc["tp"] += 1
                sc["per_defect_hits"][sample.defect] += 1
                if ccomp_hole_err and sample.defect == "obstructed_hole":
                    sc["hole_gate_catches"] += 1
            else:
                sc["fn"] += 1

        # 3. Classical Fourier Outer Contour (128 B float32)
        t0 = time.perf_counter()
        vf = encode_fourier_contour_128b(sample.mask)
        t1 = time.perf_counter()
        df = np.linalg.norm(bank_fourier - vf[None, :], axis=1)
        if_ = int(np.argmin(df))
        dist_f = float(df[if_])
        t2 = time.perf_counter()
        pred_sku_f = bank_skus[if_]
        pred_def_f = dist_f > thresh_ft[pred_sku_f]

        sf = stats_m["fourier_contour_128B"]
        sf["enc_us"].append((t1 - t0) * 1e6)
        sf["match_us"].append((t2 - t1) * 1e6)
        if not is_def:
            sf["ok_total"] += 1
            if pred_sku_f == sample.sku:
                sf["ok_sku_hits"] += 1
            sf["fp" if pred_def_f else "tn"] += 1
        else:
            sf["per_defect_total"][sample.defect] += 1
            if pred_def_f:
                sf["tp"] += 1
                sf["per_defect_hits"][sample.defect] += 1
            else:
                sf["fn"] += 1

        # 4. Hu Moments (28 B float32)
        t0 = time.perf_counter()
        vh = encode_hu_moments(sample.mask)
        t1 = time.perf_counter()
        dh = np.linalg.norm(bank_hu - vh[None, :], axis=1)
        ih = int(np.argmin(dh))
        dist_h = float(dh[ih])
        t2 = time.perf_counter()
        pred_sku_h = bank_skus[ih]
        pred_def_h = dist_h > thresh_hu[pred_sku_h]

        sh = stats_m["hu_moments_28B"]
        sh["enc_us"].append((t1 - t0) * 1e6)
        sh["match_us"].append((t2 - t1) * 1e6)
        if not is_def:
            sh["ok_total"] += 1
            if pred_sku_h == sample.sku:
                sh["ok_sku_hits"] += 1
            sh["fp" if pred_def_h else "tn"] += 1
        else:
            sh["per_defect_total"][sample.defect] += 1
            if pred_def_h:
                sh["tp"] += 1
                sh["per_defect_hits"][sample.defect] += 1
            else:
                sh["fn"] += 1

    method_bytes = {
        "geo60_128B": 128,
        "opencv_ccomp_hybrid": 144,
        "fourier_contour_128B": 128,
        "hu_moments_28B": 28,
    }
    n_protos = ref["n_protos"]
    summary: Dict[str, Any] = {}
    for name in methods:
        st = stats_m[name]
        enc_med = statistics.median(st["enc_us"])
        match_med = statistics.median(st["match_us"])
        tot_med = statistics.median([e + m for e, m in zip(st["enc_us"], st["match_us"])])
        bin_m = _compute_binary_metrics(st["tp"], st["fp"], st["tn"], st["fn"])
        per_def = {
            d: round(100.0 * st["per_defect_hits"][d] / max(1, st["per_defect_total"][d]), 2)
            for d in DEFECT_TYPES
        }
        summary[name] = {
            "descriptor_bytes": method_bytes[name],
            "bank_ram_bytes": method_bytes[name] * n_protos,
            "encode_median_us": round(enc_med, 2),
            "match_median_us": round(match_med, 2),
            "total_median_us": round(tot_med, 2),
            "parts_per_sec_1core": round(1e6 / max(1e-3, tot_med), 1),
            "sku_accuracy_ok_pct": round(100.0 * st["ok_sku_hits"] / max(1, st["ok_total"]), 2),
            **bin_m,
            "per_defect_recall_pct": per_def,
        }
        if name in ("geo60_128B", "opencv_ccomp_hybrid"):
            summary[name]["hole_gate_catches"] = st["hole_gate_catches"]
            summary[name]["hole_gate_total"] = st["per_defect_total"]["obstructed_hole"]

    return {
        "n_skus": len(SKU_NAMES),
        "skus": list(SKU_NAMES),
        "defect_types": list(DEFECT_TYPES),
        "n_bank_prototypes": n_protos,
        "n_calibration_scans": ref["n_cal_scans"],
        "n_test_ok": len(SKU_NAMES) * n_test_ok_per_sku,
        "n_test_ok_with_adjacent_intrusion": n_adjacent_intrusion_ok,
        "n_test_defective": len(SKU_NAMES) * len(DEFECT_TYPES) * n_test_def_per_sku_type,
        "slot0_expected_hole_buckets": sku_expected_holes,
        "geo60_sku_thresholds_l1": {k: round(v, 1) for k, v in thresh_geo.items()},
        "geo60_sku_thresholds_struct": {k: round(v, 1) for k, v in ref["thresh_struct"].items()},
        "geo60_sku_solidity_median_q8": {k: round(v, 1) for k, v in ref["sol_med"].items()},
        "geo60_sku_thresholds_comp": {k: round(v, 3) for k, v in ref["thresh_comp"].items()},
        "methods": summary,
        "_artifacts": ref,
    }


# ---------------------------------------------------------------------------
# Benchmark B: Multi-Scan Temporal Gate Under Asymmetric Occlusion
# ---------------------------------------------------------------------------

def run_temporal_conveyor_benchmark(
    engine: Geo60Runtime,
    ref: Dict[str, Any],
    seed: int = 202699,
) -> Dict[str, Any]:
    bank_geo60: AlignedBank = ref["bank_geo60"]
    bank_skus: List[str] = ref["bank_skus"]

    rng = np.random.default_rng(seed)
    _rq, q_buf = alloc_aligned_bank(1)

    n_ok_transits = 30
    n_def_transits = 30
    scans_per_transit = 7

    raw_tp = raw_fp = raw_tn = raw_fn = 0
    trk_tp = trk_fp = trk_tn = trk_fn = 0
    raw_switches_total = 0
    stable_switches_total = 0
    total_scans = 0
    encoded_scans = 0
    skipped_scans = 0
    locked_transits = 0

    transit_specs: List[Tuple[str, Optional[str]]] = []
    for i in range(n_ok_transits):
        transit_specs.append((SKU_NAMES[i % len(SKU_NAMES)], None))
    for i in range(n_def_transits):
        transit_specs.append((SKU_NAMES[i % len(SKU_NAMES)], DEFECT_TYPES[i % len(DEFECT_TYPES)]))

    for sku, defect in transit_specs:
        is_def = defect is not None
        tracker = TemporalGateTracker(
            window_size=7,
            max_missed=3,
            lock_votes=3,
            recheck_interval=12,
            ok_recheck_interval=3,
            min_confidence=0.20,
        )
        base_rot = float(rng.uniform(0.0, 360.0))
        base_scale = float(rng.uniform(0.94, 1.06))
        occl_frames = {int(rng.integers(3, scans_per_transit))}
        if rng.random() < 0.45:
            occl_frames.add(scans_per_transit - 1)

        last_raw_is_def = False
        last_stable_label = "UNKNOWN"
        prev_raw_lbl: Optional[str] = None
        prev_stable_lbl: Optional[str] = None

        for f_idx in range(scans_per_transit):
            total_scans += 1
            bbox = (0.12 + 0.08 * f_idx, 0.35, 0.18, 0.30)
            needs_encode, _matched = tracker.should_classify_bbox(f_idx, bbox)
            has_occl = f_idx in occl_frames

            scan = simulate_laser_scan(
                sku,
                rng,
                defect=defect,
                rotation_deg=base_rot + float(rng.uniform(-1.5, 1.5)),
                scale=base_scale + float(rng.uniform(-0.01, 0.01)),
                jitter_px=1,
                occlusion_ratio=0.18 if has_occl else 0.0,
                asymmetric_occlusion=has_occl,
            )

            res_g, _ = engine.eval_unified(strip_border_intruders(scan.mask), bank=bank_geo60, out_code=q_buf[0])
            pred_sku = bank_skus[int(res_g.top1_proto_id)]
            gate_g = evaluate_geo60_composite_gate(res_g, pred_sku, ref)
            frame_is_def = bool(gate_g["is_def"])
            raw_label = "REJECT" if frame_is_def else f"OK:{pred_sku}"

            if needs_encode:
                encoded_scans += 1
                obs = {
                    "bbox": bbox,
                    "label": raw_label,
                    "dist_l1": int(res_g.dist_l1),
                    "confidence": 0.90 if not has_occl else 0.70,
                    "raw_area": int(res_g.raw_area),
                    "hole_mismatch": bool(gate_g["hole_mismatch"]),
                    "firm_defect": bool(gate_g["firm_defect"]),
                }
            else:
                skipped_scans += 1
                obs = {"bbox": bbox, "classification_skipped": True}

            outs = tracker.update(f_idx, [obs])
            stable_lbl = str(outs[0]["stable_label"]) if outs else raw_label

            if prev_raw_lbl is not None and raw_label != prev_raw_lbl:
                raw_switches_total += 1
            if prev_stable_lbl is not None and stable_lbl != prev_stable_lbl:
                stable_switches_total += 1
            prev_raw_lbl = raw_label
            prev_stable_lbl = stable_lbl
            last_raw_is_def = frame_is_def
            last_stable_label = stable_lbl

        active_tr = next(iter(tracker.active_tracks.values()), None)
        if active_tr is not None and active_tr.locked_label is not None:
            locked_transits += 1
            final_trk_is_def = active_tr.locked_label == "REJECT"
        else:
            final_trk_is_def = last_stable_label == "REJECT"

        if is_def:
            raw_tp += int(last_raw_is_def)
            raw_fn += int(not last_raw_is_def)
            trk_tp += int(final_trk_is_def)
            trk_fn += int(not final_trk_is_def)
        else:
            raw_fp += int(last_raw_is_def)
            raw_tn += int(not last_raw_is_def)
            trk_fp += int(final_trk_is_def)
            trk_tn += int(not final_trk_is_def)

    n_transits = n_ok_transits + n_def_transits
    return {
        "n_transits": n_transits,
        "scans_per_transit": scans_per_transit,
        "transient_occlusion_width_pct": 18.0,
        "occlusion_mode": "asymmetric_wedge",
        "raw_single_frame_at_ejector": {
            **_compute_binary_metrics(raw_tp, raw_fp, raw_tn, raw_fn),
            "label_switches_total": raw_switches_total,
        },
        "temporal_gate_locked": {
            **_compute_binary_metrics(trk_tp, trk_fp, trk_tn, trk_fn),
            "label_switches_total": stable_switches_total,
            "transits_locked_pct": round(100.0 * locked_transits / n_transits, 2),
            "geo60_calls_encoded": encoded_scans,
            "geo60_calls_skipped": skipped_scans,
            "geo60_calls_saved_pct": round(100.0 * skipped_scans / max(1, total_scans), 2),
        },
    }


def run_all_benchmarks(save_json: bool = True) -> Dict[str, Any]:
    cv2.setNumThreads(1)
    engine = Geo60Runtime()

    conveyor = run_laser_conveyor_benchmark(engine)
    ref = conveyor.pop("_artifacts")
    temporal = run_temporal_conveyor_benchmark(engine, ref)
    rotary = run_rotary_benchmark()

    results = {
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cv2_threads": 1,
            "geo60_avx2": bool(engine.has_avx2),
            "libgeo60_path": "bin/linux-x86_64/libgeo60.so",
        },
        "conveyor_2d_laser": conveyor,
        "temporal_gate": temporal,
        "rotary_1d_60bin": rotary,
    }

    if save_json:
        out_path = ROOT_DIR / "benchmark_results.json"
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    return results


def _print_summary(res: Dict[str, Any]) -> None:
    print("=" * 98)
    print(f"GEO60 INLINE INSPECTION BENCHMARK (v0.1.0, 1 CPU CORE, AVX2={res['hardware']['geo60_avx2']})")
    print("=" * 98)

    c = res["conveyor_2d_laser"]
    print(
        f"\n[A] 2D Laser Line Profiler ({c['n_skus']} SKUs, {c['n_bank_prototypes']} protos, "
        f"{c['n_test_ok']} OK [{c['n_test_ok_with_adjacent_intrusion']} border intrusion] + "
        f"{c['n_test_defective']} Defective scans)"
    )
    hdr = (
        f"{'Method':<22} {'Bytes':>5} {'Total us':>9} {'Parts/s':>8} {'SKU Acc':>8} "
        f"{'Def F1':>8} {'FRR':>7} {'Hole':>7} {'Burr':>7} {'uBurr':>7} {'Chip':>7} {'Bent':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for mname, m in c["methods"].items():
        pd = m["per_defect_recall_pct"]
        print(
            f"{mname:<22} {m['descriptor_bytes']:>5} {m['total_median_us']:>9.1f} "
            f"{m['parts_per_sec_1core']:>8.0f} {m['sku_accuracy_ok_pct']:>7.2f}% "
            f"{m['f1_pct']:>7.2f}% {m['frr_pct']:>6.2f}% "
            f"{pd['obstructed_hole']:>6.1f}% {pd['edge_burr']:>6.1f}% {pd['subtle_micro_burr']:>6.1f}% "
            f"{pd['chipped_corner']:>6.1f}% {pd['bent_deformed']:>6.1f}%"
        )

    t = res["temporal_gate"]
    raw_t = t["raw_single_frame_at_ejector"]
    trk_t = t["temporal_gate_locked"]
    print(f"\n[B] Multi-Scan Conveyor Transit + 18% Asymmetric Occlusion ({t['n_transits']} transits x {t['scans_per_transit']} scans)")
    print(f"  Raw Single-Frame @ Ejector : F1={raw_t['f1_pct']:5.2f}%  FRR={raw_t['frr_pct']:5.2f}%  Switches={raw_t['label_switches_total']}")
    print(f"  TemporalGate Locked        : F1={trk_t['f1_pct']:5.2f}%  FRR={trk_t['frr_pct']:5.2f}%  Switches={trk_t['label_switches_total']}  "
          f"Geo60 Calls Saved={trk_t['geo60_calls_saved_pct']:.1f}%")

    r = res["rotary_1d_60bin"]
    print(f"\n[C] 1D Rotary Actuator Telemetry ({r['n_test_revolutions']} revolutions, 60 bins/rev, arbitrary shaft phase)")
    for k in ("base60_1d_32B", "fft_1d_32B"):
        rm = r[k]
        print(f"  {k:<22}: Acc={rm['regime_accuracy_pct']:6.2f}%  AnomF1={rm['anomaly_f1_pct']:6.2f}%  "
              f"FAR={rm['false_alarm_rate_pct']:5.2f}%  {rm['median_us_per_rev']:7.1f} us/rev ({rm['revs_per_sec_1core']:.0f} rev/s)")
    print("=" * 98)


if __name__ == "__main__":
    results = run_all_benchmarks(save_json=True)
    _print_summary(results)
