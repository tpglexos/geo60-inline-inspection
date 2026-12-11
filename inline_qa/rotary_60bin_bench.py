#!/usr/bin/env python3
"""
inline_qa.rotary_60bin_bench
============================
1D Rotary Actuator Telemetry Benchmark (60 samples per mechanical revolution).

Exploits Base-60 exact integer divisibility (60 = 2^2 * 3 * 5; 6 deg/bin) on periodic
stepper / BLDC motor phase-current & encoder-error waveforms across 4 physical regimes:
  - `nominal`               : smooth sinusoidal drive + clean detent ripple
  - `midband_resonance`     : strong 5th/6th/12th-order mechanical oscillation
  - `torque_drop_incipient` : asymmetric 1st+3rd harmonic load droop & phase lag
  - `bearing_eccentricity`  : 2nd+4th harmonic radial-runout modulation

Evaluates BOTH:
  1. Pure-integer Base-60 Q15 1D harmonic signature (32 B uint8, flat L1, shift-invariant).
  2. Closed polar-curve projection `r(theta_i)` -> native `libgeo60.so` (128 B AVX2).
"""
from __future__ import annotations

import math
import statistics
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from geo60_runtime import AlignedBank, Geo60Runtime, PruneMode, alloc_aligned_bank

ROTARY_CLASSES: Tuple[str, ...] = (
    "nominal",
    "midband_resonance",
    "torque_drop_incipient",
    "bearing_eccentricity",
)

_N60 = 60
_THETA60 = np.arange(_N60, dtype=np.float64) * (2.0 * math.pi / _N60)
_COS60_Q15 = np.rint(np.stack([np.cos(k * _THETA60) for k in range(1, 16)], axis=0) * 32767.0).astype(np.int64)
_SIN60_Q15 = np.rint(np.stack([np.sin(k * _THETA60) for k in range(1, 16)], axis=0) * 32767.0).astype(np.int64)


def synthesize_rotary_60bin(regime: str, rng: np.random.Generator) -> np.ndarray:
    """
    Generate one 60-bin periodic waveform (1 full shaft revolution, 6 deg/bin)
    with arbitrary starting shaft phase offset [0..59] and ADC noise.
    """
    phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
    th = _THETA60 + phi0
    sig = 1.0 + 0.14 * np.cos(th) + 0.06 * np.cos(4.0 * th + 0.3)

    if regime == "nominal":
        sig += float(rng.uniform(-0.02, 0.02)) * np.cos(2.0 * th)
    elif regime == "midband_resonance":
        a5 = float(rng.uniform(0.18, 0.28))
        a6 = float(rng.uniform(0.22, 0.34))
        a12 = float(rng.uniform(0.12, 0.20))
        sig += a5 * np.cos(5.0 * th + 0.4) + a6 * np.sin(6.0 * th - 0.2) + a12 * np.cos(12.0 * th)
    elif regime == "torque_drop_incipient":
        a1 = float(rng.uniform(0.26, 0.38))
        a3 = float(rng.uniform(0.20, 0.30))
        sig += a1 * np.sin(th - 0.5) - a3 * np.cos(3.0 * th + 0.2)
    elif regime == "bearing_eccentricity":
        a2 = float(rng.uniform(0.28, 0.40))
        a4 = float(rng.uniform(0.14, 0.22))
        sig += a2 * np.cos(2.0 * th + 0.7) + a4 * np.sin(4.0 * th - 0.4)
    else:
        raise ValueError(f"Unknown rotary regime: {regime!r}")

    sig += rng.normal(0.0, 0.028, size=_N60)
    shift = int(rng.integers(0, _N60))
    return np.roll(sig, shift)


def encode_rotary_base60_q15(sig60: np.ndarray) -> np.ndarray:
    """
    Pure-integer Base-60 Q15 shift-invariant 1D signature (32 B uint8):
      - Bytes 0..14 : DFT harmonic magnitudes k=1..15 (exact Base-60 divisors)
      - Bytes 15..29: First-difference (slew-rate / resonance) harmonic magnitudes k=1..15
      - Byte  30    : Peak-to-peak crest ratio
      - Byte  31    : RMS ripple ratio
    """
    mean_v = float(np.mean(sig60))
    ac_q8 = np.rint((sig60 - mean_v) * 256.0).astype(np.int64)
    dc_q8 = max(64, int(round(abs(mean_v) * 256.0)))

    re = _COS60_Q15 @ ac_q8
    im = _SIN60_Q15 @ ac_q8
    mag = np.hypot(re.astype(np.float64), im.astype(np.float64)) / (dc_q8 * 12.0 * 32768.0)
    h15 = np.clip(np.rint(np.sqrt(np.clip(mag, 0.0, 1.0)) * 255.0), 0, 255).astype(np.uint8)

    diff_q8 = np.roll(ac_q8, -1) - ac_q8
    dre = _COS60_Q15 @ diff_q8
    dim = _SIN60_Q15 @ diff_q8
    dmag = np.hypot(dre.astype(np.float64), dim.astype(np.float64)) / (dc_q8 * 10.0 * 32768.0)
    dh15 = np.clip(np.rint(np.sqrt(np.clip(dmag, 0.0, 1.0)) * 255.0), 0, 255).astype(np.uint8)

    p2p = min(255, int(round(((float(ac_q8.max() - ac_q8.min())) / (dc_q8 * 1.5)) * 255.0)))
    rms = min(255, int(round((math.sqrt(float(np.mean(ac_q8.astype(np.float64) ** 2))) / (dc_q8 * 0.6)) * 255.0)))

    out = np.empty(32, dtype=np.uint8)
    out[0:15] = h15
    out[15:30] = dh15
    out[30] = p2p
    out[31] = rms
    return out


def rotary_60bin_to_polar_mask(sig60: np.ndarray, size: int = 256) -> np.ndarray:
    """Project a 60-bin periodic revolution waveform into a closed 2D polar silhouette for `libgeo60.so`."""
    c = size * 0.5
    s_norm = sig60 / max(1e-6, float(np.mean(sig60)))
    radii = np.clip(s_norm * 72.0, 18.0, 112.0)
    xs = np.rint(c + radii * np.cos(_THETA60)).astype(np.int32)
    ys = np.rint(c + radii * np.sin(_THETA60)).astype(np.int32)
    pts = np.stack([xs, ys], axis=1)
    m = np.zeros((size, size), dtype=np.uint8)
    cv2.fillPoly(m, [pts], 255)
    return m


def run_rotary_benchmark(
    engine: Optional[Geo60Runtime] = None,
    seed: int = 2026,
) -> Dict[str, object]:
    """Evaluate 1D Base-60 Q15 (32 B) and Polar->libgeo60 (128 B AVX2) on 400 test revolutions."""
    rng = np.random.default_rng(seed)
    eng = engine if engine is not None else Geo60Runtime()

    ref_labels: List[int] = []
    ref_1d: List[np.ndarray] = []
    ref_128 = AlignedBank(len(ROTARY_CLASSES) * 10)
    idx_b = 0
    for cid, cname in enumerate(ROTARY_CLASSES):
        for _ in range(10):
            w = synthesize_rotary_60bin(cname, rng)
            ref_labels.append(cid)
            ref_1d.append(encode_rotary_base60_q15(w))
            pmask = rotary_60bin_to_polar_mask(w)
            eng.encode_128(pmask, out=ref_128.data[idx_b])
            idx_b += 1

    ref_1d_i16 = np.vstack(ref_1d).astype(np.int16)
    ref_labels_arr = np.asarray(ref_labels, dtype=np.int32)

    n_per_cls = 100
    hits_1d = 0
    hits_128 = 0
    anom_tp_1d = anom_fp_1d = anom_fn_1d = 0
    anom_tp_128 = anom_fp_128 = anom_fn_128 = 0
    lat_1d_us: List[float] = []
    lat_128_us: List[float] = []
    _rq, q128 = alloc_aligned_bank(1)

    for cid, cname in enumerate(ROTARY_CLASSES):
        is_anom = cid != 0
        for _ in range(n_per_cls):
            w = synthesize_rotary_60bin(cname, rng)

            t0 = time.perf_counter()
            v1d = encode_rotary_base60_q15(w).astype(np.int16)
            d1d = np.abs(ref_1d_i16 - v1d[None, :]).sum(axis=1, dtype=np.int32)
            pred_1d = int(ref_labels_arr[int(np.argmin(d1d))])
            lat_1d_us.append((time.perf_counter() - t0) * 1e6)
            if pred_1d == cid:
                hits_1d += 1
            pred_anom_1d = pred_1d != 0
            if is_anom and pred_anom_1d:
                anom_tp_1d += 1
            elif (not is_anom) and pred_anom_1d:
                anom_fp_1d += 1
            elif is_anom and (not pred_anom_1d):
                anom_fn_1d += 1

            t0 = time.perf_counter()
            pmask = rotary_60bin_to_polar_mask(w)
            eng.encode_128(pmask, out=q128[0])
            bidx, _bdist = eng.search_top1_128(q128[0], ref_128, prune_mode=PruneMode.CONSERVATIVE)
            pred_128 = int(ref_labels_arr[bidx])
            lat_128_us.append((time.perf_counter() - t0) * 1e6)
            if pred_128 == cid:
                hits_128 += 1
            pred_anom_128 = pred_128 != 0
            if is_anom and pred_anom_128:
                anom_tp_128 += 1
            elif (not is_anom) and pred_anom_128:
                anom_fp_128 += 1
            elif is_anom and (not pred_anom_128):
                anom_fn_128 += 1

    total = len(ROTARY_CLASSES) * n_per_cls
    f1_1d = (2.0 * anom_tp_1d) / max(1.0, 2.0 * anom_tp_1d + anom_fp_1d + anom_fn_1d)
    f1_128 = (2.0 * anom_tp_128) / max(1.0, 2.0 * anom_tp_128 + anom_fp_128 + anom_fn_128)

    return {
        "n_test_revolutions": total,
        "regimes": list(ROTARY_CLASSES),
        "base60_1d_32B": {
            "bytes": 32,
            "regime_accuracy_pct": round(100.0 * hits_1d / total, 2),
            "anomaly_f1_pct": round(100.0 * f1_1d, 2),
            "false_alarm_rate_pct": round(100.0 * anom_fp_1d / n_per_cls, 2),
            "median_us_per_rev": round(statistics.median(lat_1d_us), 2),
            "revs_per_sec_1core": round(1e6 / max(1e-3, statistics.median(lat_1d_us)), 1),
        },
        "polar_libgeo60_128B": {
            "bytes": 128,
            "regime_accuracy_pct": round(100.0 * hits_128 / total, 2),
            "anomaly_f1_pct": round(100.0 * f1_128, 2),
            "false_alarm_rate_pct": round(100.0 * anom_fp_128 / n_per_cls, 2),
            "median_us_per_rev": round(statistics.median(lat_128_us), 2),
            "revs_per_sec_1core": round(1e6 / max(1e-3, statistics.median(lat_128_us)), 1),
        },
    }
