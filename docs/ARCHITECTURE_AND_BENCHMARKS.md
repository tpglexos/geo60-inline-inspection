# Architecture and Benchmarks

Technical reference for `geo60-inline-inspection` v0.1.0: station architecture, descriptor layout, temporal gate, rotary sampling, benchmark methodology and measured results.

---

## 1. Station Architecture

```text
[Belt Encoder] --> [2D Laser Line Profiler / Optical Light Curtain]
                             |  binary part profile
                             v
             +------------------------------------------------+
             |  x86_64 CPU with AVX2, no GPU                  |
             |  - libgeo60.so (128 B descriptor, AVX2 search) |
             |  - Slot-0 hole gate + L1 matching              |
             |  - TemporalGateTracker (class lock + entropy)  |
             +-----------------------+------------------------+
                                     | digital I/O / fieldbus
                                     v
                          [Pneumatic Air-Jet Ejector]
```

- **Sensor:** a 2D laser line profiler or a backlit optical curtain, synchronized to the belt encoder. It yields a binary silhouette of each part, independent of ambient light and surface finish.
- **Compute:** one CPU core on an x86_64 machine with AVX2. No GPU and no network access are used. The reference bank for 6 SKUs (72 prototypes x 128 B) is 9.0 KiB and fits in L1d cache.
- **Actuation:** the PASS/REJECT verdict drives a digital output or fieldbus signal to the ejector.

---

## 2. Descriptor and Slot-0

`libgeo60.so` encodes a 2D binary mask into a 128-byte, 64-byte-aligned descriptor and compares descriptors with an AVX2 L1-style distance. The Python runtime (`geo60_runtime.py`) guarantees alignment before every FFI call.

The first 8 bytes (Slot-0) are a header that describes how the rest of the descriptor is weighted:

| Byte | Field | Meaning |
| :---: | :--- | :--- |
| 0 | opcode | Descriptor layout selector |
| 1..3 | `w1, w2, w3` | Q4 weights (contour, radial, topology), always summing to 16 |
| 4 | `rot_sym_order` | Estimated rotational symmetry order |
| 5 | `hole_bucket` | Number of internal holes (topology) |
| 6 | `elongation_q8` | Elongation in Q8 |
| 7 | `solidity_q8` | Solidity (area / convex hull area) in Q8 |

**Hole gate.** `hole_bucket` is compared with the hole count expected for the predicted SKU. A mismatch rejects the part immediately, before any distance threshold is evaluated. This is what catches clogged or unpunched bores. Outer-contour descriptors do not see internal holes.

**Shape gate.** If the topology matches, the part is rejected when the L1 distance to the nearest reference prototype exceeds a per-SKU threshold. This catches burrs, chipped corners and bent parts.

---

## 3. Temporal Gate (multi-scan)

A part crosses the laser curtain over several scans, and a single scan can be corrupted by dust or a clamp. `inline_qa/temporal_gate.py` is a dependency-free tracker that stabilizes the verdict before the ejector fires:

- **Track association:** centroid distance and bounding-box IoU between consecutive scans.
- **Class lock:** after `lock_votes` (default 3) agreeing observations the label is locked. While locked, the encoder is skipped for `recheck_interval` scans (default 12).
- **Entropy hold:** normalized Shannon entropy `H_track` over the last 7 labels. When `H_track > 0.70` the last stable label is held until `H_track < 0.45`.

---

## 4. Rotary Sampling (60 bins per revolution)

`inline_qa/rotary_60bin_bench.py` evaluates periodic actuator signals (phase current or encoder error) sampled at 60 bins per revolution (6 degrees per bin). Because 60 = 2^2 x 3 x 5, harmonics k = 1, 2, 3, 4, 5, 6, 10, 12, 15 divide the period exactly, which avoids spectral leakage.

Two signatures are compared:

1. **Base-60 Q15 1D (32 B):** integer DFT magnitudes for k = 1..15, magnitudes of the first difference for k = 1..15, plus peak-to-peak and RMS ratios. It is invariant to the shaft phase offset.
2. **Polar projection (128 B):** the 60 samples are drawn as a closed polar silhouette and encoded with `libgeo60.so`.

Regimes: `nominal`, `midband_resonance`, `torque_drop_incipient`, `bearing_eccentricity`.

---

## 5. Benchmark Methodology

Run with `python3 run_benchmark.py`. Results are written to `benchmark_results.json`. Everything runs on one CPU thread (`cv2.setNumThreads(1)`).

**Laser conveyor (A).**
- 6 SKUs, each rendered as a 256x256 silhouette: `bracket_2hole`, `notched_washer`, `connector_fork`, `extruded_t_profile`, `hinge_plate`, `cam_gear`.
- Perturbations: rotation 0..360 degrees, scale drift +-8%, laser scanline jitter of 1-2 px, optional partial occlusion.
- Defects: `obstructed_hole`, `edge_burr`, `chipped_corner`, `bent_deformed`.
- Splits, all disjoint: 72 nominal reference prototypes (12 per SKU), 150 nominal calibration scans (25 per SKU) used only to set per-SKU thresholds, and 480 blind test scans (240 OK and 240 defective).
- Thresholds for every method use the same rule: `max(p95 x 1.18, max_calibration x 1.04)`. No defective part is used for training or calibration.
- Baselines: outer-contour Fourier descriptor (32 float32 = 128 B) and 7 log-scaled Hu moments (28 B).

**Temporal gate (B).** 60 transits (30 OK, 30 defective), 7 scans each, with 18% width occlusion injected on 1-2 scans per transit, in 45% of transits including the last scan before the ejector. The raw policy uses the last single-scan verdict. The gated policy uses `TemporalGateTracker`.

**Rotary (C).** 400 revolutions (100 per regime) with random shaft phase and ADC noise, classified against 10 reference revolutions per regime.

---

## 6. Measured Results

Linux x86_64, AVX2 enabled, 1 CPU thread. Latency and throughput vary with machine load; accuracy figures are deterministic for the fixed seeds.

### A. 2D laser conveyor inspection

| Method | Vector | Bank RAM | Median latency | Throughput | SKU acc. (OK) | Defect F1 | FRR | `obstructed_hole` | `edge_burr` | `chipped_corner` | `bent_deformed` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `geo60` 128 B | 128 B | 9.0 KiB | 1,002.6 us | 997 /s | 100.00% | 99.37% | 0.42% | 100.0% | 96.7% | 100.0% | 100.0% |
| Fourier contour | 128 B | 9.0 KiB | 644.8 us | 1,551 /s | 100.00% | 81.22% | 5.42% | 20.0% | 86.7% | 81.7% | 100.0% |
| Hu moments | 28 B | 2.0 KiB | 547.0 us | 1,828 /s | 95.00% | 35.57% | 2.08% | 31.7% | 20.0% | 26.7% | 10.0% |

The Slot-0 hole gate flagged 60 of 60 obstructed-hole parts.

Latency note: the `match` step measured from Python (about 50 us) is dominated by `ctypes` call overhead. A native loop calling the C ABI over 72 resident prototypes is much faster; see `geo60_bench_search_ns` exposed by the runtime (`Geo60Runtime.bench_search_us`).

### B. Temporal gate under 18% occlusion

| Policy at the ejector | Precision | Recall | F1 | FRR | Label switches | Encoder calls skipped |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw single scan | 66.67% | 100.00% | 80.00% | 50.00% | 57 | 0.0% |
| `TemporalGateTracker` | 100.00% | 100.00% | 100.00% | 0.00% | 0 | 52.38% (220/420) |

### C. Rotary telemetry (400 revolutions)

| Method | Signature | 4-regime accuracy | Anomaly F1 | False alarm rate | Median latency | Rate (1 core) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base-60 Q15 1D | 32 B | 100.00% | 100.00% | 0.00% | 554.3 us | 1,804 rev/s |
| Polar -> `libgeo60.so` | 128 B | 100.00% | 100.00% | 0.00% | 1,736.6 us | 576 rev/s |

---

## 7. Limitations

- **Synthetic data.** All results come from the simulator in `inline_qa/`. They validate the method under rotation, scale drift, scanline jitter and partial occlusion, but not real sensors. Before setting reject limits on a physical line, qualify the system with real parts in shadow mode, including specular materials and gantry vibration.
- **Scale invariance.** The descriptor tolerates +-8% stand-off scale drift by design. It detects shape and topology defects, not uniform dimensional errors. Absolute dimensional checks need a separate calibrated measurement.
- **Thresholds are per SKU** and must be calibrated from nominal parts of that SKU. One folder or bank per geometry is recommended.
- **Temporal gate inputs.** In the benchmark the gate receives synthetic bounding boxes that advance smoothly along the belt; a real deployment must supply boxes from the sensor and encoder.
