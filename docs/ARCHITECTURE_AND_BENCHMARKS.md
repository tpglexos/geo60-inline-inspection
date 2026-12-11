# Architecture and Benchmarks

Technical reference for `geo60-inline-inspection` v0.1.0: station architecture, `libgeo60.so` 2D descriptor and Slot-0 layout, border-intrusion guard, temporal gate, 1D Base-60 rotary sampling, benchmark methodology, and measured results.

---

## 1. Station Architecture

```text
[Belt Encoder] --> [2D Laser Line Profiler / Optical Light Curtain]
                             |  binary part profile
                             v
             +------------------------------------------------+
             |  x86_64 CPU with AVX2, no GPU                  |
             |  - Curtain border guard + libgeo60.so (128 B)  |
             |  - Slot-0 hole gate + AVX2 L1 matching         |
             |  - TemporalGateTracker (class lock + entropy)  |
             +-----------------------+------------------------+
                                     | digital I/O / fieldbus
                                     v
                          [Pneumatic Air-Jet Ejector]
```

- **Sensor:** a 2D laser line profiler or a backlit optical curtain, synchronized to the belt encoder. It yields a binary silhouette of each part, independent of ambient light and surface finish.
- **Compute:** one CPU core on an x86_64 machine with AVX2. No GPU and no network access are used. The reference bank for 6 SKUs (72 prototypes x 128 B) is 9.0 KiB and fits in L1d cache.
- **Domain split (2D vs. 1D):** `libgeo60.so` (`128 B` AVX2) targets **2D geometric inspection** (laser/optical part silhouettes with holes, burrs, chips, and warpage), whereas **1D periodic telemetry** (`60` samples per shaft revolution) runs directly in 1D via `base60_1d_32B` (`32 B` integer Q15) without rendering synthetic 2D polar images.

---

## 2. 2D Descriptor, Curtain Border Guard, and Slot-0

`libgeo60.so` encodes a 2D binary mask into a 128-byte, 64-byte-aligned descriptor and compares descriptors with an AVX2 L1-style distance. The Python runtime (`geo60_runtime.py`) guarantees 64-byte alignment before every FFI call.

### Border-Intruder Guard (`strip_border_intruders`)

When parts run close together on a conveyor, the edge of a neighboring part can peek into the outer frame border (`adjacent_intrusion`). Because `libgeo60.so` indexes the full foreground bounding box, `run_benchmark.py` checks the outer 2-pixel border strips first (~20 us on clean frames) and removes disconnected smaller border fragments via `cv2.RETR_EXTERNAL` only when a border edge is touched, preserving all connected burrs and internal holes.

### Slot-0 Header (Bytes 0..7)

| Byte | Field | Meaning |
| :---: | :--- | :--- |
| 0 | opcode | Descriptor layout selector |
| 1..3 | `w1, w2, w3` | Q4 weights (contour, radial, topology), always summing to 16 |
| 4 | `rot_sym_order` | Estimated rotational symmetry order |
| 5 | `hole_bucket` | Number of internal holes (topology) |
| 6 | `elongation_q8` | Elongation in Q8 |
| 7 | `solidity_q8` | Solidity (area / convex hull area) in Q8 |

- **Hole gate:** `hole_bucket` (Byte 5) is compared with the hole count expected for the predicted SKU. A mismatch rejects clogged or unpunched bores immediately (`60/60`, `100.0%`).
- **Shape gate:** if topology matches, the part is rejected when the AVX2 L1 distance to the nearest nominal prototype exceeds a per-SKU calibrated threshold.

---

## 3. Temporal Gate (Multi-Scan)

A part crosses the laser curtain over several scans, and individual scans can be hit by airborne dust or clamp occlusion. `inline_qa/temporal_gate.py` stabilizes the ejector verdict without external dependencies:

- **Track association:** centroid distance and bounding-box IoU between consecutive scans.
- **Class lock:** after `lock_votes` (default 3) agreeing observations the label is locked, skipping redundant `libgeo60.so` calls for `recheck_interval` scans (default 12).
- **Entropy hold:** normalized Shannon entropy `H_track` over the last 7 labels. When `H_track > 0.70`, the last stable label is held until `H_track < 0.45`.

---

## 4. Native 1D Rotary Sampling (60 Bins / Revolution)

`inline_qa/rotary_60bin_bench.py` evaluates periodic motor phase-current / encoder-error signals sampled at `60` bins per mechanical revolution (`6 deg/bin`). Because `60 = 2^2 x 3 x 5`, harmonics `k = 1, 2, 3, 4, 5, 6, 10, 12, 15` are exact integer divisors of the period, preventing spectral leakage.

Two phase-invariant 32-byte extractors operate directly on the 1D waveform:

1. **`base60_1d_32B` (`32 B` `uint8`, integer L1):** integer Q15 DFT magnitudes for `k = 1..15` (`15 B`), first-difference slew-rate magnitudes for `k = 1..15` (`15 B`), plus peak-to-peak crest ratio and RMS ripple (`2 B`).
2. **`fft_1d_32B` (`32 B` `float32`, Euclidean L2):** normalized `np.fft.rfft` magnitudes for `k = 1..6`, high-band `k = 7..15` RMS energy, and overall AC RMS/DC (`8 x float32 = 32 B`). Because each `float32` takes 4 bytes, harmonics `k = 7..15` must be pooled into a single scalar to fit inside 32 B, whereas `uint8` Base-60 preserves every harmonic individually.

Regimes evaluated: `nominal`, `midband_resonance`, `torque_drop_incipient`, `bearing_eccentricity`.

---

## 5. Benchmark Methodology

Run with `python3 run_benchmark.py`. Results are saved to `benchmark_results.json`. Everything runs on one CPU thread (`cv2.setNumThreads(1)`).

**2D Laser Conveyor (Benchmark A):**
- `6` SKUs rendered at `256x256`: `bracket_2hole`, `notched_washer`, `connector_fork`, `extruded_t_profile`, `hinge_plate`, `cam_gear`.
- Perturbations: `0..360 deg` rotation, `+-8%` scale drift, `1-2 px` laser scanline jitter, and adjacent-part curtain border intrusion (`adjacent_intrusion=True`) on `25%` (`60/240`) of blind OK test scans.
- `5` Defect types: `obstructed_hole`, `edge_burr` (`22-32 px`), `subtle_micro_burr` (`12-17 px` near the `1-2 px` noise floor), `chipped_corner`, `bent_deformed`.
- Disjoint splits: `72` nominal reference prototypes (`12`/SKU), `150` nominal calibration scans (`25`/SKU) used strictly to calibrate per-SKU thresholds (`max(p95 x 1.18, max_cal x 1.04)`), and `540` blind test scans (`240` OK + `300` defective). Zero defective samples enter reference or calibration.
- Baselines:
  - **`opencv_ccomp_hybrid` (`144 B`):** `cv2.findContours(..., cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)` hierarchy hole count & area ratio + solidity + circularity + `32 float32` outer-contour Fourier descriptor.
  - **`fourier_contour_128B` (`128 B`):** normalized outer-contour complex FFT magnitudes (`32 float32`).
  - **`hu_moments_28B` (`28 B`):** `7` log-stabilized OpenCV Hu moments (`7 float32`).

**Temporal Gate (Benchmark B):** `60` transits (`30` OK, `30` defective across all `5` defects), `7` scans each, with `18%` width asymmetric wedge occlusion (`asymmetric_occlusion=True`) on `1-2` scans per transit (`45%` hitting the final scan before the ejector).

**Rotary 1D (Benchmark C):** `400` shaft revolutions (`100`/regime) with random `0..360 deg` phase offset and ADC noise (`sigma = 0.028`), matched against `10` reference revolutions per regime.

---

## 6. Measured Results

Linux `x86_64`, AVX2 enabled, 1 CPU thread (`cv2.setNumThreads(1)`). Latency/throughput vary with host CPU load; accuracy counts are deterministic for the fixed seeds.

### A. 2D Laser Conveyor Inspection (`540` Blind Scans)

| Method | Vector | Bank RAM | Median Latency | Throughput | SKU Acc (OK) | Defect F1 | FRR | `obstructed_hole` | `edge_burr` | `subtle_micro_burr` | `chipped_corner` | `bent_deformed` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `geo60_128B` | 128 B | 9.0 KiB | 1,152.3 us | 868 /s | 100.00% | **96.04%** | **0.83%** | **100.0%** (60/60) | **91.7%** | **73.3%** | **100.0%** | **100.0%** |
| `opencv_ccomp_hybrid` | 144 B | 10.1 KiB | 882.3 us | 1,133 /s | 100.00% | 87.73% | 4.58% | **100.0%** (60/60) | 66.7% | 53.3% | 85.0% | 100.0% |
| `fourier_contour_128B` | 128 B | 9.0 KiB | 630.2 us | 1,587 /s | 100.00% | 77.95% | 4.17% | 25.0% | 68.3% | 51.7% | 85.0% | 100.0% |
| `hu_moments_28B` | 28 B | 2.0 KiB | 581.3 us | 1,720 /s | 74.17% | 32.97% | 1.67% | 28.3% | 23.3% | 10.0% | 23.3% | 15.0% |

Note on `match` latency: single-scan matching measured from Python (`~64 us`) reflects `ctypes` FFI call overhead. Inside a native C/C++/Rust loop scanning `72` L1d-resident prototypes, `geo60_search_top1_128` (`Geo60Runtime.bench_search_us`) executes in sub-microsecond time.

### B. Temporal Gate Under `18%` Asymmetric Occlusion

| Policy at the Ejector | Precision | Recall | F1 | FRR | Label Switches | Encoder Calls Skipped |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw single scan | 63.83% | 100.00% | 77.92% | 56.67% | 65 | 0.0% |
| `TemporalGateTracker` (`lock_votes=3`) | **100.00%** | 90.00% | **94.74%** | **0.00%** | **1** | **51.43%** (216/420) |

### C. Rotary 1D Telemetry (`400` Revolutions, `60` Bins/Rev)

| Method | Signature | Type / Metric | 4-Regime Acc | Anomaly F1 | False Alarm (FAR) | Median Latency | Rate (1 Core) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base60_1d_32B` | 32 B | `uint8` / integer L1 | 100.00% | 100.00% | 0.00% | 253.1 us | 3,952 rev/s |
| `fft_1d_32B` | 32 B | `float32` / L2 | 100.00% | 100.00% | 0.00% | 168.3 us | 5,941 rev/s |

---

## 7. Limitations

- **Synthetic testbench:** all scans and waveforms come from `inline_qa/` simulators. They validate geometric and spectral separation under rotation, scale drift, scanline jitter, border intrusion, and asymmetric occlusion, not optical physics on a live factory line. Qualify thresholds with real shadow-mode samples (including bare-metal specular reflections and gantry vibration) before production deployment.
- **Scale invariance:** `libgeo60.so` is invariant to `+-8%` stand-off scale drift by design. Uniform isotropic sizing errors (e.g. `0.2%` oversized part with identical shape) require pairing with a calibrated bounding-box dimensional check in mm.
- **Single-part border assumption:** `strip_border_intruders` assumes the inspected part is larger than any neighboring part edge intruding on the curtain window and separated from it by at least 1 background pixel.
- **Micro-burr trade-off:** defects near the `1-2 px` scanline jitter floor (`subtle_micro_burr`) yield `73.3%` single-scan recall at `0.83%` FRR (`90.0%` transit recall in Benchmark B) under a *nominal-only* threshold without increasing false rejects on OK parts.
