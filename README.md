# `geo60-inline-inspection` — Zero-GPU Industrial Laser QA & 60-Bin Rotary Telemetry (`v0.1.0`)

[![Zero GPU](https://img.shields.io/badge/Compute-1%20CPU%20Core%20(AVX2)-00E5FF?style=flat-square)](#measured-1-core-cpu-benchmarks)
[![Descriptor](https://img.shields.io/badge/Descriptor-128%20Bytes%20(L1d)-00E676?style=flat-square)](#architecture-laser-curtain--cpu-no-gpu)
[![Defect F1](https://img.shields.io/badge/Defect%20F1-99.37%25%20%7C%200.42%25%20FRR-FFB300?style=flat-square)](#a-2d-laser-line-profiler-conveyor-inspection)
[![License](https://img.shields.io/badge/License-MIT%20%2B%20Eval%20Binary-A584F5?style=flat-square)](#license)

**Deterministic 2D laser-profiler part inspection and 60-bin rotary actuator diagnostics on a single x86 CPU core — no GPU, no deep-learning retraining, and `9.0 KiB` total model RAM.**

<p align="center">
  <img src="docs/media/laser_conveyor_preview.gif" alt="Geo60 Inline Laser Conveyor Inspection Preview" width="900"/>
</p>

> **What you are seeing above (driven live by `bin/linux-x86_64/libgeo60.so`):**
> 1. **Part #1 (`bracket_2hole`, Nominal + 18% Dust Cloud):** Locks `PASS` in 3 scans and skips redundant encoder calls (`CPU SAVED`). When airborne dust sweeps across the laser curtain, raw single-frame logic triggers a false reject — while the **Temporal Gate** stays `LOCKED · EJECTOR SAFE`.
> 2. **Part #2 (`hinge_plate`, Obstructed Bore):** **Slot-0 Byte 5** (`hole_bucket`) flags `2/3 holes` in 1 CPU cycle and fires the pneumatic air-jet into the reject bin.
> 3. **Part #3 (`cam_gear`, Stamping Edge Burr):** Hole topology passes (`1/1`), but the `128 B` AVX2 L1 distance spikes (`d1 > threshold`) and triggers ejection.

---

## Why `geo60` for Inline Inspection?

Pairing a **2D laser line profiler / optical curtain** with **`libgeo60.so` (`128 B` AVX2)** gives a CPU-only inspection pipeline:

- **128-byte descriptor (64-byte aligned):** a `72`-prototype, `6`-SKU reference bank is **`9.0 KiB`**, small enough for L1d cache.
- **Topological hole gate (`Slot-0 Byte 5`):** catches clogged or unpunched internal bores (`100.0%` recall) where an outer-contour Fourier descriptor is blind (`20.0%`).
- **Nominal-only calibration:** thresholds are set from nominal OK scans; no defective samples are used.
- **One CPU core, no GPU:** about `1,000 parts/sec` in the benchmark below.

---

## Architecture: Laser Curtain + CPU (No GPU)

```text
[Belt Encoder] ──► [2D Laser Line Profiler / Optical Light Curtain]
                             │  Clean binary profile (immune to ambient light)
                             ▼
             ┌────────────────────────────────────────────────┐
             │  x86_64 CPU with AVX2 (no GPU)                 │
             │  • libgeo60.so (128 B bytecode, 9 KiB in L1d)  │
             │  • Slot-0 Byte 5 hole gate + AVX2 L1 matching  │
             │  • TemporalGateTracker (Class Lock + Entropy)  │
             └───────────────────────┬────────────────────────┘
                                     │ 24 V Digital I/O / Modbus TCP / OPC-UA
                                     ▼
                       [Pneumatic Air-Jet Ejector]
```

<p align="center">
  <img src="docs/media/laser_conveyor_inspection.png" alt="Geo60 128-Byte Laser Inspection Dashboard" width="900"/>
</p>

---

## Quick Start (3 Commands)

> **Platform:** Linux `x86_64` (AVX2 recommended; scalar fallback included inside `libgeo60.so`), Python `3.10+`.

```bash
# 1. Install minimal CPU dependencies (NumPy + headless OpenCV)
pip install -r requirements.txt

# 2. Run the full 1-CPU-core benchmark (2D laser conveyor + temporal gate + 60-bin rotary)
python3 run_benchmark.py

# 3. Verify the standalone unit test suite (zero warnings)
python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v
```

To regenerate all SCADA visual assets and animated GIF directly from `libgeo60.so` (requires `ffmpeg` for GIF palette encoding):

```bash
python3 render_media.py
```

---

## Measured 1-Core CPU Benchmarks

All figures below are reproducible directly via `python3 run_benchmark.py` (stored in `benchmark_results.json`), locked to **1 CPU thread** (`cv2.setNumThreads(1)`, `AVX2 = True`) with a **strictly held-out nominal calibration split** (zero data leakage).

### [A] 2D Laser Line Profiler Conveyor Inspection

- **Test setup:** `6` industrial SKUs (`bracket_2hole`, `notched_washer`, `connector_fork`, `extruded_t_profile`, `hinge_plate`, `cam_gear`), `72` nominal prototypes (`9.0 KiB`), `150` held-out calibration scans, `240` blind OK scans + `240` blind defective scans (`0°..360°` rotation, `±8%` stand-off scale drift, `1–2 px` laser scanline jitter).

| Method (1 CPU Core) | Vector Size | Bank RAM | Median Latency | Throughput | SKU Acc (OK) | **Defect F1** | **FRR (False Reject)** | `obstructed_hole` | `edge_burr` | `chipped_corner` | `bent_deformed` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`geo60` 128 B (`libgeo60.so`)** | **128 B** | **9.0 KiB** | `1,002.6 µs` | **997 /s** | **100.00%** | **99.37%** | **0.42%** | **100.0%** *(60/60)* | **96.7%** | **100.0%** | **100.0%** |
| **Fourier Contour (`float32` FFT)** | 128 B | 9.0 KiB | `644.8 µs` | 1,551 /s | 100.00% | 81.22% | 5.42% | 20.0% | 86.7% | 81.7% | 100.0% |
| **Hu Moments (`float32` OpenCV)** | 28 B | 2.0 KiB | `547.0 µs` | 1,828 /s | 95.00% | 35.57% | 2.08% | 31.7% | 20.0% | 26.7% | 10.0% |

### [B] Multi-Scan Temporal Gate Under Transient Dust Occlusion

`60` conveyor transits (`7` scans/part) with **18% width transient dust/clamp occlusion** on `1–2` scans per transit (including the final scan before the air-jet in `45%` of transits):

| Decision Policy at Pneumatic Ejector | Precision | Recall | **Final F1** | **FRR** | Label Switches | `libgeo60.so` Calls Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw Single-Frame @ Ejector** | 66.67% | 100.00% | 80.00% | 50.00% | 57 | 0.0% |
| **`TemporalGateTracker` (`lock_votes=3`)** | **100.00%** | **100.00%** | **100.00%** | **0.00%** | **0** | **52.38%** *(220/420 skipped)* |

### [C] 1D Rotary Actuator Telemetry (`60` Bins / Revolution)

Exploiting Base-60 exact integer divisors (`60 = 2² × 3 × 5`, `6°/bin`) on `400` periodic shaft revolutions (`nominal`, `midband_resonance`, `torque_drop_incipient`, `bearing_eccentricity`) under arbitrary `0°..360°` shaft phase offset and ADC noise:

<p align="center">
  <img src="docs/media/rotary_60bin_telemetry.png" alt="Base-60 Cyclotomic Rotary Actuator Telemetry" width="900"/>
</p>

| Method (60 bins/rev, arbitrary phase) | Signature | 4-Regime Acc | **Anomaly F1** | **False Alarm (FAR)** | Median Latency | 1-Core Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base60_1d_32B` (Integer Q15 Base-60)** | **32 B** | **100.00%** | **100.00%** | **0.00%** | `554.3 µs/rev` | **1,804 rev/s** (`~108k RPM`) |
| **`polar_libgeo60_128B` (Polar → `libgeo60.so`)** | 128 B | **100.00%** | **100.00%** | **0.00%** | `1,736.6 µs/rev` | **576 rev/s** (`~34.5k RPM`) |

---

## Repository Structure

```text
geo60-inline-inspection/
├── bin/linux-x86_64/libgeo60.so          # Precompiled 128 B AVX2 blackbox binary (Proprietary Eval)
├── geo60_runtime.py                      # Self-contained ctypes runtime (guaranteed 64 B alignment)
├── inline_qa/
│   ├── laser_line_sim.py                 # 6-SKU 2D laser profiler & 4-defect factory simulator
│   ├── temporal_gate.py                  # Standalone Class-Lock + Shannon Entropy Hold tracker
│   └── rotary_60bin_bench.py             # 60-bin/rev Base-60 Q15 & polar libgeo60 benchmark
├── run_benchmark.py                      # Reproducible 1-core benchmark suite -> benchmark_results.json
├── render_media.py                       # Live libgeo60.so SCADA visual & GIF generator
├── tests/test_industrial_suite.py        # Standalone unit test suite (6/6 passing)
├── docs/
│   ├── ARCHITECTURE_AND_BENCHMARKS.md    # Architecture, Slot-0, methodology, results, limitations
│   └── media/                            # Generated PNG dashboards & animated conveyor GIF
├── requirements.txt
└── LICENSE                               # MIT (code) + evaluation license (binary)
```

---

## License

Python code, benchmarks, tests, documentation and media are MIT. `bin/linux-x86_64/libgeo60.so` is distributed as a closed binary for evaluation, as in `geo60` and `optic-nerve`. See [`LICENSE`](LICENSE).

Details on the architecture, methodology and limitations: [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md).
