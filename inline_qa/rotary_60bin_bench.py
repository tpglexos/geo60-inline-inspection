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

Compares two 32-byte shift-invariant 1D extractors directly on 1D waveforms:
  1. `base60_1d_32B`: Pure-integer Base-60 Q15 harmonic + slew signature (32 B uint8, L1).
  2. `fft_1d_32B`   : Classical `np.fft.rfft` float32 baseline matched to 32 B (8 x float32, L2).
"""
from __future__ import annotations

import math
import statistics
import time
from typing import Dict, List, Tuple

import numpy as np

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


def encode_fft_1d_32b(sig60: np.ndarray) -> np.ndarray:
    """
    Classical 1D real-FFT baseline in float32 matched to the 32-byte budget (8 x float32 = 32 B):
      - [0..5]: normalized rfft magnitudes for harmonics k=1..6
      - [6]   : RMS band energy across harmonics k=7..15
      - [7]   : overall AC RMS / DC ratio
    """
    s = np.asarray(sig60, dtype=np.float32)
    mean_v = float(np.mean(s))
    dc = max(1e-4, abs(mean_v))
    ac = s - np.float32(mean_v)
    spec = np.abs(np.fft.rfft(ac)) / (np.float32(dc) * np.float32(len(s)))

    out = np.empty(8, dtype=np.float32)
    out[0:6] = spec[1:7]
    out[6] = np.float32(math.sqrt(float(np.mean(spec[7:16] ** 2))))
    out[7] = np.float32(math.sqrt(float(np.mean(ac ** 2))) / dc)
    return out


def run_rotary_benchmark(seed: int = 2026) -> Dict[str, object]:
    """Evaluate 1D Base-60 Q15 (32 B uint8 L1) vs float32 rfft (32 B L2) on 400 test revolutions."""
    rng = np.random.default_rng(seed)

    ref_labels: List[int] = []
    ref_b60: List[np.ndarray] = []
    ref_fft: List[np.ndarray] = []
    for cid, cname in enumerate(ROTARY_CLASSES):
        for _ in range(10):
            w = synthesize_rotary_60bin(cname, rng)
            ref_labels.append(cid)
            ref_b60.append(encode_rotary_base60_q15(w))
            ref_fft.append(encode_fft_1d_32b(w))

    ref_b60_i16 = np.vstack(ref_b60).astype(np.int16)
    ref_fft_f32 = np.vstack(ref_fft).astype(np.float32)
    ref_labels_arr = np.asarray(ref_labels, dtype=np.int32)

    # Warmup
    for _ in range(10):
        w0 = synthesize_rotary_60bin("nominal", rng)
        encode_rotary_base60_q15(w0)
        encode_fft_1d_32b(w0)

    n_per_cls = 100
    hits_b60 = 0
    hits_fft = 0
    anom_tp_b60 = anom_fp_b60 = anom_fn_b60 = 0
    anom_tp_fft = anom_fp_fft = anom_fn_fft = 0
    lat_b60_us: List[float] = []
    lat_fft_us: List[float] = []

    for cid, cname in enumerate(ROTARY_CLASSES):
        is_anom = cid != 0
        for _ in range(n_per_cls):
            w = synthesize_rotary_60bin(cname, rng)

            # Method 1: Pure-integer Base-60 Q15 1D (32 B uint8, flat L1)
            t0 = time.perf_counter()
            vb = encode_rotary_base60_q15(w).astype(np.int16)
            db = np.abs(ref_b60_i16 - vb[None, :]).sum(axis=1, dtype=np.int32)
            pred_b60 = int(ref_labels_arr[int(np.argmin(db))])
            lat_b60_us.append((time.perf_counter() - t0) * 1e6)
            if pred_b60 == cid:
                hits_b60 += 1
            pred_anom_b60 = pred_b60 != 0
            if is_anom and pred_anom_b60:
                anom_tp_b60 += 1
            elif (not is_anom) and pred_anom_b60:
                anom_fp_b60 += 1
            elif is_anom and (not pred_anom_b60):
                anom_fn_b60 += 1

            # Method 2: Classical float32 rfft 1D (32 B float32, L2)
            t0 = time.perf_counter()
            vf = encode_fft_1d_32b(w)
            df = np.linalg.norm(ref_fft_f32 - vf[None, :], axis=1)
            pred_fft = int(ref_labels_arr[int(np.argmin(df))])
            lat_fft_us.append((time.perf_counter() - t0) * 1e6)
            if pred_fft == cid:
                hits_fft += 1
            pred_anom_fft = pred_fft != 0
            if is_anom and pred_anom_fft:
                anom_tp_fft += 1
            elif (not is_anom) and pred_anom_fft:
                anom_fp_fft += 1
            elif is_anom and (not pred_anom_fft):
                anom_fn_fft += 1

    total = len(ROTARY_CLASSES) * n_per_cls
    f1_b60 = (2.0 * anom_tp_b60) / max(1.0, 2.0 * anom_tp_b60 + anom_fp_b60 + anom_fn_b60)
    f1_fft = (2.0 * anom_tp_fft) / max(1.0, 2.0 * anom_tp_fft + anom_fp_fft + anom_fn_fft)

    return {
        "n_test_revolutions": total,
        "regimes": list(ROTARY_CLASSES),
        "base60_1d_32B": {
            "bytes": 32,
            "dtype": "uint8",
            "metric": "L1_integer",
            "regime_accuracy_pct": round(100.0 * hits_b60 / total, 2),
            "anomaly_f1_pct": round(100.0 * f1_b60, 2),
            "false_alarm_rate_pct": round(100.0 * anom_fp_b60 / n_per_cls, 2),
            "median_us_per_rev": round(statistics.median(lat_b60_us), 2),
            "revs_per_sec_1core": round(1e6 / max(1e-3, statistics.median(lat_b60_us)), 1),
        },
        "fft_1d_32B": {
            "bytes": 32,
            "dtype": "float32",
            "metric": "L2_euclidean",
            "regime_accuracy_pct": round(100.0 * hits_fft / total, 2),
            "anomaly_f1_pct": round(100.0 * f1_fft, 2),
            "false_alarm_rate_pct": round(100.0 * anom_fp_fft / n_per_cls, 2),
            "median_us_per_rev": round(statistics.median(lat_fft_us), 2),
            "revs_per_sec_1core": round(1e6 / max(1e-3, statistics.median(lat_fft_us)), 1),
        },
    }
