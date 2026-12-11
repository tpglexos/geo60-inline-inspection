#!/usr/bin/env python3
"""
run_benchmark.py
================
Standalone 1-CPU-core benchmark suite for `geo60-inline-inspection` (v0.1.0).

Benchmarks:
  [A] 2D Laser Line Profiler / Optical Light Curtain Conveyor Inspection:
        - 6 industrial SKUs, 72 nominal prototypes (9.0 KiB RAM in L1d)
        - Strictly held-out calibration split (zero data leakage)
        - 240 OK + 240 defective scans (`obstructed_hole`, `edge_burr`,
          `chipped_corner`, `bent_deformed`)
        - Head-to-head: `geo60` 128 B (AVX2 + Slot-0 Byte 5) vs.
          Classical Fourier Contour (128 B float32) vs. Hu Moments (28 B float32)
  [B] Multi-Scan Conveyor Transit (`TemporalGateTracker` Class Lock + Entropy Hold)
      under 18% transient dust/clamp partial occlusion before pneumatic ejection.
  [C] 1D Rotary Actuator Telemetry (60 bins/rev, arbitrary shaft phase, 400 revolutions).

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

from geo60_runtime import AlignedBank, Geo60Runtime, PruneMode, alloc_aligned_bank
from inline_qa.laser_line_sim import (
    DEFECT_TYPES,
    SKU_NAMES,
    LaserScanSample,
    simulate_laser_scan,
)
from inline_qa.rotary_60bin_bench import run_rotary_benchmark
from inline_qa.temporal_gate import TemporalGateTracker

ROOT_DIR = Path(__file__).resolve().parent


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


def encode_fourier_contour_128b(mask: np.ndarray, n_pts: int = 128) -> np.ndarray:
    """
    Classical outer-contour Complex Fourier Descriptor (32 float32 = 128 bytes):
    arc-length resampled 1D complex FFT normalized by |F[1]|, keeping 32 rotation-
    and start-point-invariant harmonic magnitudes matching geo60's 128 B budget.
    """
    cnts, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros(32, dtype=np.float32)
    pts = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    if len(pts) < 8:
        return np.zeros(32, dtype=np.float32)

    closed = np.vstack([pts, pts[0:1]])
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
    bank_hu = np.zeros((n_protos, 7), dtype=np.float32)
    bank_fourier = np.zeros((n_protos, 32), dtype=np.float32)
    bank_skus: List[str] = []

    p_idx = 0
    for sku in SKU_NAMES:
        for k in range(n_bank_per_sku):
            rot = (360.0 * k / n_bank_per_sku) + float(rng_bank.uniform(-5.0, 5.0))
            sample = simulate_laser_scan(sku, rng_bank, defect=None, rotation_deg=rot, jitter_px=1)
            engine.encode_128(sample.mask, out=bank_geo60.data[p_idx])
            bank_hu[p_idx] = encode_hu_moments(sample.mask)
            bank_fourier[p_idx] = encode_fourier_contour_128b(sample.mask)
            bank_skus.append(sku)
            p_idx += 1

    slot0_hole_buckets: Dict[str, List[int]] = {s: [] for s in SKU_NAMES}
    for i, sku in enumerate(bank_skus):
        slot0_hole_buckets[sku].append(int(bank_geo60.data[i, 5]))
    sku_expected_bucket = {
        sku: int(round(statistics.median(vals))) for sku, vals in slot0_hole_buckets.items()
    }

    cal_dists_geo: Dict[str, List[int]] = {s: [] for s in SKU_NAMES}
    cal_dists_hu: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    cal_dists_ft: Dict[str, List[float]] = {s: [] for s in SKU_NAMES}
    _rq, q_buf = alloc_aligned_bank(1)

    for sku in SKU_NAMES:
        for _ in range(n_cal_per_sku):
            s = simulate_laser_scan(sku, rng_cal, defect=None, jitter_px=1)
            engine.encode_128(s.mask, out=q_buf[0])
            idx_g, dist_g = engine.search_top1_128(q_buf[0], bank_geo60, prune_mode=PruneMode.CONSERVATIVE)
            cal_dists_geo[bank_skus[idx_g]].append(int(dist_g))

            vh = encode_hu_moments(s.mask)
            dh = np.linalg.norm(bank_hu - vh[None, :], axis=1)
            ih = int(np.argmin(dh))
            cal_dists_hu[bank_skus[ih]].append(float(dh[ih]))

            vf = encode_fourier_contour_128b(s.mask)
            df = np.linalg.norm(bank_fourier - vf[None, :], axis=1)
            if_ = int(np.argmin(df))
            cal_dists_ft[bank_skus[if_]].append(float(df[if_]))

    def _cal_thresh(vals: List[float], margin_p95: float = 1.18, margin_max: float = 1.04) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        return float(max(np.percentile(arr, 95) * margin_p95, float(arr.max()) * margin_max))

    return {
        "n_protos": n_protos,
        "n_cal_scans": len(SKU_NAMES) * n_cal_per_sku,
        "bank_geo60": bank_geo60,
        "bank_hu": bank_hu,
        "bank_fourier": bank_fourier,
        "bank_skus": bank_skus,
        "sku_expected_bucket": sku_expected_bucket,
        "thresh_geo": {s: _cal_thresh(cal_dists_geo[s]) for s in SKU_NAMES},
        "thresh_hu": {s: _cal_thresh(cal_dists_hu[s]) for s in SKU_NAMES},
        "thresh_ft": {s: _cal_thresh(cal_dists_ft[s]) for s in SKU_NAMES},
    }


def run_laser_conveyor_benchmark(
    engine: Geo60Runtime,
    seed: int = 202604,
) -> Dict[str, Any]:
    ref = build_reference_and_thresholds(engine, seed=seed)
    bank_geo60: AlignedBank = ref["bank_geo60"]
    bank_hu: np.ndarray = ref["bank_hu"]
    bank_fourier: np.ndarray = ref["bank_fourier"]
    bank_skus: List[str] = ref["bank_skus"]
    sku_expected_bucket: Dict[str, int] = ref["sku_expected_bucket"]
    thresh_geo: Dict[str, float] = ref["thresh_geo"]
    thresh_hu: Dict[str, float] = ref["thresh_hu"]
    thresh_ft: Dict[str, float] = ref["thresh_ft"]

    rng_test = np.random.default_rng(seed + 202)
    n_test_ok_per_sku = 40
    n_test_def_per_sku_type = 10

    test_samples: List[LaserScanSample] = []
    for sku in SKU_NAMES:
        for _ in range(n_test_ok_per_sku):
            test_samples.append(simulate_laser_scan(sku, rng_test, defect=None, jitter_px=1))
        for d_type in DEFECT_TYPES:
            for _ in range(n_test_def_per_sku_type):
                test_samples.append(simulate_laser_scan(sku, rng_test, defect=d_type, jitter_px=1))

    methods = ("geo60_128B", "fourier_contour_128B", "hu_moments_28B")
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
        engine.encode_128(s.mask, out=q_buf[0])
        engine.search_top1_128(q_buf[0], bank_geo60, prune_mode=PruneMode.CONSERVATIVE)
        encode_fourier_contour_128b(s.mask)
        encode_hu_moments(s.mask)

    for sample in test_samples:
        is_def = sample.defect is not None

        t0 = time.perf_counter()
        engine.encode_128(sample.mask, out=q_buf[0])
        t1 = time.perf_counter()
        idx_g, dist_g = engine.search_top1_128(q_buf[0], bank_geo60, prune_mode=PruneMode.CONSERVATIVE)
        t2 = time.perf_counter()
        pred_sku_g = bank_skus[idx_g]
        hole_mismatch = int(q_buf[0, 5]) != sku_expected_bucket[pred_sku_g]
        pred_def_g = hole_mismatch or (float(dist_g) > thresh_geo[pred_sku_g])

        sg = stats_m["geo60_128B"]
        sg["enc_us"].append((t1 - t0) * 1e6)
        sg["match_us"].append((t2 - t1) * 1e6)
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

    method_bytes = {"geo60_128B": 128, "fourier_contour_128B": 128, "hu_moments_28B": 28}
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
        if name == "geo60_128B":
            summary[name]["slot0_byte5_hole_gate_catches"] = st["hole_gate_catches"]
            summary[name]["slot0_byte5_hole_total"] = st["per_defect_total"]["obstructed_hole"]

    return {
        "n_skus": len(SKU_NAMES),
        "skus": list(SKU_NAMES),
        "n_bank_prototypes": n_protos,
        "n_calibration_scans": ref["n_cal_scans"],
        "n_test_ok": len(SKU_NAMES) * n_test_ok_per_sku,
        "n_test_defective": len(SKU_NAMES) * len(DEFECT_TYPES) * n_test_def_per_sku_type,
        "slot0_expected_hole_buckets": sku_expected_bucket,
        "geo60_sku_thresholds_l1": {k: round(v, 1) for k, v in thresh_geo.items()},
        "methods": summary,
        "_artifacts": ref,
    }


def run_temporal_conveyor_benchmark(
    engine: Geo60Runtime,
    ref: Dict[str, Any],
    seed: int = 202699,
) -> Dict[str, Any]:
    bank_geo60: AlignedBank = ref["bank_geo60"]
    bank_skus: List[str] = ref["bank_skus"]
    sku_expected_bucket: Dict[str, int] = ref["sku_expected_bucket"]
    thresh_geo: Dict[str, float] = ref["thresh_geo"]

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
            min_confidence=0.20,
        )
        base_rot = float(rng.uniform(0.0, 360.0))
        base_scale = float(rng.uniform(0.94, 1.06))
        occl_frames = {int(rng.integers(2, scans_per_transit))}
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
            occl = 0.18 if (f_idx in occl_frames) else 0.0

            scan = simulate_laser_scan(
                sku,
                rng,
                defect=defect,
                rotation_deg=base_rot + float(rng.uniform(-1.5, 1.5)),
                scale=base_scale + float(rng.uniform(-0.01, 0.01)),
                jitter_px=1,
                occlusion_ratio=occl,
            )

            engine.encode_128(scan.mask, out=q_buf[0])
            idx_g, dist_g = engine.search_top1_128(q_buf[0], bank_geo60, prune_mode=PruneMode.CONSERVATIVE)
            pred_sku = bank_skus[idx_g]
            hole_mismatch = int(q_buf[0, 5]) != sku_expected_bucket[pred_sku]
            frame_is_def = hole_mismatch or (float(dist_g) > thresh_geo[pred_sku])
            raw_label = "REJECT" if frame_is_def else f"OK:{pred_sku}"

            if needs_encode:
                encoded_scans += 1
                obs = {
                    "bbox": bbox,
                    "label": raw_label,
                    "dist_l1": int(dist_g),
                    "confidence": 0.90 if not occl else 0.70,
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
    rotary = run_rotary_benchmark(engine=engine)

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
    print("=" * 88)
    print(f"GEO60 INLINE INSPECTION BENCHMARK (v0.1.0, 1 CPU CORE, AVX2={res['hardware']['geo60_avx2']})")
    print("=" * 88)

    c = res["conveyor_2d_laser"]
    print(f"\n[A] 2D Laser Line Profiler ({c['n_skus']} SKUs, {c['n_bank_prototypes']} protos, "
          f"{c['n_test_ok']} OK + {c['n_test_defective']} Defective scans)")
    hdr = f"{'Method':<22} {'Bytes':>5} {'Total us':>9} {'Parts/s':>8} {'SKU Acc':>8} {'Def F1':>8} {'FRR':>7} {'HoleRec':>8} {'Burr':>7} {'Chip':>7} {'Bent':>7}"
    print(hdr)
    print("-" * len(hdr))
    for mname, m in c["methods"].items():
        pd = m["per_defect_recall_pct"]
        print(
            f"{mname:<22} {m['descriptor_bytes']:>5} {m['total_median_us']:>9.1f} "
            f"{m['parts_per_sec_1core']:>8.0f} {m['sku_accuracy_ok_pct']:>7.2f}% "
            f"{m['f1_pct']:>7.2f}% {m['frr_pct']:>6.2f}% "
            f"{pd['obstructed_hole']:>7.1f}% {pd['edge_burr']:>6.1f}% "
            f"{pd['chipped_corner']:>6.1f}% {pd['bent_deformed']:>6.1f}%"
        )

    t = res["temporal_gate"]
    raw_t = t["raw_single_frame_at_ejector"]
    trk_t = t["temporal_gate_locked"]
    print(f"\n[B] Multi-Scan Conveyor Transit + 18% Dust Occlusion ({t['n_transits']} transits x {t['scans_per_transit']} scans)")
    print(f"  Raw Single-Frame @ Ejector : F1={raw_t['f1_pct']:5.2f}%  FRR={raw_t['frr_pct']:5.2f}%  Switches={raw_t['label_switches_total']}")
    print(f"  TemporalGate Locked        : F1={trk_t['f1_pct']:5.2f}%  FRR={trk_t['frr_pct']:5.2f}%  Switches={trk_t['label_switches_total']}  "
          f"Geo60 Calls Saved={trk_t['geo60_calls_saved_pct']:.1f}%")

    r = res["rotary_1d_60bin"]
    print(f"\n[C] 1D Rotary Actuator Telemetry ({r['n_test_revolutions']} revolutions, 60 bins/rev, arbitrary shaft phase)")
    for k in ("base60_1d_32B", "polar_libgeo60_128B"):
        rm = r[k]
        print(f"  {k:<22}: Acc={rm['regime_accuracy_pct']:6.2f}%  AnomF1={rm['anomaly_f1_pct']:6.2f}%  "
              f"FAR={rm['false_alarm_rate_pct']:5.2f}%  {rm['median_us_per_rev']:7.1f} us/rev ({rm['revs_per_sec_1core']:.0f} rev/s)")
    print("=" * 88)


if __name__ == "__main__":
    results = run_all_benchmarks(save_json=True)
    _print_summary(results)
