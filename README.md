# `geo60-inline-inspection` — Zero-GPU Industrial Laser QA & 60-Bin Rotary Telemetry (`v0.2.0`)

[![Zero GPU](https://img.shields.io/badge/Compute-1%20CPU%20Core%20(AVX2)-00E5FF?style=flat-square)](#measured-1-core-cpu-benchmarks)
[![Descriptor](https://img.shields.io/badge/Descriptor-128%20Bytes%20(L1d)-00E676?style=flat-square)](#architecture-laser-curtain--cpu-no-gpu)
[![Defect F1](https://img.shields.io/badge/Defect%20F1-97.12%25%20%7C%201.67%25%20FRR-FFB300?style=flat-square)](#a-2d-laser-line-profiler-conveyor-inspection)
[![License](https://img.shields.io/badge/License-MIT%20%2B%20Eval%20Binary-A584F5?style=flat-square)](#license)

**Deterministic 2D laser-profiler part inspection (`libgeo60.so`, 128 B AVX2 + `64 B` single-pass `Geo60EvalResult` with native HF contour metrics) and 1D 60-bin rotary actuator diagnostics (`base60_1d_32B`, 32 B integer Q15) on a single x86 CPU core — `478.1 µs/part` (`2,092 parts/s`), no GPU, and `9.0 KiB` reference RAM.**

## What's New in `v0.2.0`

- **Unified `64-byte` evaluation core (`Geo60EvalResult`) with native HF contour metrics:** computes `hf_spike_energy_q8`, `perim_hull_ratio_q8`, and `turning_excess_q8` directly on the native ROI outer contour before downsampling, without heap allocation.
- **Single-core inspection gains & rotary throughput:** **`478.1 µs/part`** (`2,092 parts/s` on 1 CPU core), **`97.12%` single-scan Defect F1** (`83.3%` `subtle_micro_burr` recall, `95.0%` `edge_burr` recall, `100.0%` `obstructed_hole` / `chipped_corner` / `bent_deformed`), **`100.00%` F1 / `0.00%` FRR** multi-scan `TemporalGateTracker`, and **`68.1 µs/rev`** (`14,694 rev/s`) 60-bin 1D rotary telemetry.

<p align="center">
  <img src="docs/media/laser_conveyor_preview.gif" alt="Geo60 Inline Laser Conveyor Inspection Preview" width="900"/>
</p>

> **What you are seeing above (driven live by `bin/linux-x86_64/libgeo60.so`):**
> 1. **Part #1 (`bracket_2hole`, Nominal + 18% Asymmetric Dust):** Locks `PASS` in 3 scans and skips redundant encoder calls (`CPU SAVED`). When an asymmetric dust wedge crosses the laser curtain, raw single-frame logic triggers a false reject — while the **Temporal Gate** stays `LOCKED | EJECTOR SAFE`.
> 2. **Part #2 (`hinge_plate`, Obstructed Bore):** **Slot-0 Byte 5** (`hole_bucket`) flags `2/3 holes` in 1 CPU cycle and fires the pneumatic air-jet into the reject bin.
> 3. **Part #3 (`cam_gear`, Stamping Edge Burr):** Hole topology passes (`1/1`), but the `128 B` AVX2 L1 distance spikes (`d1 > threshold`) and triggers ejection.

---

## Why `geo60` + Base-60 Fixed-Point for Inline Inspection?

Pairing a **2D laser line profiler / optical curtain** with **`libgeo60.so` (`128 B` AVX2)** provides a deterministic CPU-only 2D inspection pipeline, while **1D periodic shaft signals (`60` bins/rev)** use the native integer **`base60_1d_32B` (`32 B` Q15)** kernel directly without artificial 2D polar image rendering:

- **128-byte 2D descriptor (64-byte aligned):** a `72`-prototype, `6`-SKU reference bank takes **`9.0 KiB`**, resident in L1d cache.
- **Direct topological hole gate (`Slot-0 Byte 5`):** catches clogged or unpunched internal bores (`100.0%` recall) alongside contour burrs, micro-burrs near the `1–2 px` scanline jitter floor, chips, and bends.
- **Nominal-only calibration:** per-SKU thresholds are fitted solely on nominal OK parts with zero defect data leakage.
- **Fair classical vision comparison (`opencv_ccomp_hybrid`):** evaluated head-to-head against a two-level `cv2.RETR_CCOMP` contour-hierarchy + hole-area + Fourier hybrid that also inspects internal cavities (`+9.39` pts F1 and `2.7×` lower FRR for `geo60` under edge burrs, micro-burrs, and `25%` curtain-border neighbor intrusions).
- **Native HF contour metrics in `Geo60EvalResult` (`64 B`, `v0.2.0`):** extracts `hf_spike_energy_q8`, `perim_hull_ratio_q8`, and `turning_excess_q8` directly on the ROI outer contour before downsampling, pushing `subtle_micro_burr` recall to `83.3%` and `edge_burr` to `95.0%` at `478.1 µs` median total latency.

---

## Architecture: Laser Curtain + CPU (No GPU)

```text
[Belt Encoder] ──► [2D Laser Line Profiler / Optical Light Curtain]
                             │  Clean binary profile (immune to ambient light)
                             ▼
             ┌────────────────────────────────────────────────┐
             │  x86_64 CPU with AVX2 (no GPU)                 │
             │  • Border-intruder guard + libgeo60.so (128 B) │
             │  • Slot-0 Byte 5 hole gate + AVX2 L1 matching  │
             │  • TemporalGateTracker (Class Lock + Entropy)  │
             └───────────────────────┬────────────────────────┘
                                     │ 24 V Digital I/O / fieldbus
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

All figures below are reproducible directly via `python3 run_benchmark.py` (stored in `benchmark_results.json`), locked to **1 CPU thread** (`cv2.setNumThreads(1)`, `AVX2 = True`) with a **strictly held-out nominal-only calibration split** (zero defect leakage).

### [A] 2D Laser Line Profiler Conveyor Inspection

- **Test setup:** `6` industrial SKUs (`bracket_2hole`, `notched_washer`, `connector_fork`, `extruded_t_profile`, `hinge_plate`, `cam_gear`), `72` nominal prototypes (`9.0 KiB`), `150` held-out nominal calibration scans, `240` blind OK scans (**`60`** with adjacent-part curtain border intrusion) + `300` blind defective scans across `5` fault types (`obstructed_hole`, `edge_burr`, `subtle_micro_burr` `12–17 px`, `chipped_corner`, `bent_deformed`), under `0°..360°` rotation, `±8%` scale drift, and `1–2 px` laser scanline jitter.

| Method (1 CPU Core) | Vector | Bank RAM | Median Latency | Throughput | SKU Acc (OK) | **Defect F1** | **FRR** | `obstructed_hole` | `edge_burr` | `subtle_micro_burr` | `chipped_corner` | `bent_deformed` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`geo60` 128 B (`libgeo60.so`)** | **128 B** | **9.0 KiB** | **`478.1 µs`** | **`2,092 /s`** | **100.00%** | **97.12%** | **1.67%** | **100.0%** *(60/60)* | **95.0%** | **83.3%** | **100.0%** | **100.0%** |
| **`opencv_ccomp_hybrid` (`RETR_CCOMP` + FFT)** | 144 B | 10.1 KiB | `180.8 µs` | `5,532 /s` | 100.00% | 87.73% | 4.58% | **100.0%** *(60/60)* | 66.7% | 53.3% | 85.0% | 100.0% |
| **Fourier Contour (`float32` FFT)** | 128 B | 9.0 KiB | `126.1 µs` | `7,930 /s` | 100.00% | 77.95% | 4.17% | 25.0% | 68.3% | 51.7% | 85.0% | 100.0% |
| **Hu Moments (`float32` OpenCV)** | 28 B | 2.0 KiB | `118.3 µs` | `8,453 /s` | 74.17% | 32.97% | 1.67% | 28.3% | 23.3% | 10.0% | 23.3% | 15.0% |

### [B] Multi-Scan Temporal Gate Under Asymmetric Occlusion

`60` conveyor transits (`7` scans/part) with **18% width asymmetric wedge occlusion** on `1–2` scans per transit (including the final scan before the air-jet in `45%` of transits):

| Decision Policy at Pneumatic Ejector | Precision | Recall | **Final F1** | **FRR** | Label Switches | `libgeo60.so` Calls Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw Single-Frame @ Ejector** | 66.67% | 100.00% | 80.00% | 50.00% | 60 | 0.0% |
| **`TemporalGateTracker` (`lock_votes=3`)** | **100.00%** | **100.00%** | **100.00%** | **0.00%** | **7** | **47.14%** *(198/420 skipped)* |

### [C] 1D Rotary Actuator Telemetry (`60` Bins / Revolution)

1D periodic motor phase-current / encoder-error waveforms (`400` test revolutions across `nominal`, `midband_resonance`, `torque_drop_incipient`, `bearing_eccentricity` under arbitrary `0°..360°` shaft phase offset and ADC noise) are processed directly in 1D without polar image rasterization:

<p align="center">
  <img src="docs/media/rotary_60bin_telemetry.png" alt="Base-60 1D Rotary Actuator Telemetry" width="900"/>
</p>

| Method (60 bins/rev, arbitrary phase) | Signature | Format / Metric | 4-Regime Acc | **Anomaly F1** | **False Alarm (FAR)** | Median Latency | 1-Core Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base60_1d_32B` (Integer Q15 Base-60)** | **32 B** | `uint8` / integer L1 | **100.00%** | **100.00%** | **0.00%** | `68.1 µs/rev` | **14,694 rev/s** |
| **`fft_1d_32B` (`rfft` float32)** | 32 B | `float32` / L2 | **100.00%** | **100.00%** | **0.00%** | `44.6 µs/rev` | **22,419 rev/s** |

*Note: Within the same 32-byte budget, `float32` FFT fits only 8 scalars (requiring pooling harmonics `k=7..15` into one band energy value), whereas `uint8` `base60_1d_32B` packs all 15 individual Base-60 harmonics (`k=1..15`) plus 15 slew-rate harmonics (`k=1..15`) and crest/RMS ratios using deterministic integer Q15 arithmetic.*

---

## Repository Structure

```text
geo60-inline-inspection/
├── bin/linux-x86_64/libgeo60.so          # Precompiled 128 B AVX2 blackbox binary
├── geo60_runtime.py                      # Self-contained ctypes runtime (guaranteed 64 B alignment)
├── inline_qa/
│   ├── laser_line_sim.py                 # 6-SKU, 5-defect 2D laser profiler & edge-case simulator
│   ├── temporal_gate.py                  # Standalone Class-Lock + Shannon Entropy Hold tracker
│   └── rotary_60bin_bench.py             # 60-bin/rev native 1D Base-60 Q15 vs float32 FFT benchmark
├── run_benchmark.py                      # Reproducible 1-core benchmark suite -> benchmark_results.json
├── render_media.py                       # Live SCADA visual & GIF generator
├── tests/test_industrial_suite.py        # Standalone unit test suite
├── docs/
│   ├── ARCHITECTURE_AND_BENCHMARKS.md    # Architecture, Slot-0, methodology, results, limitations
│   └── media/                            # Generated PNG dashboards & animated conveyor GIF
├── requirements.txt
└── LICENSE                               # MIT (code) + evaluation license (binary)
```

---

## License

Open-Core dual license — see [`LICENSE`](LICENSE):
- **Python harness, simulators, benchmarks, tests & docs:** MIT License (`Copyright (c) 2026 Tomás Perez Gorojovsky`).
- **Evaluation binary (`bin/linux-x86_64/libgeo60.so`):** Proprietary Evaluation License restricted to non-commercial technical benchmarking over the 6 synthetic demonstration SKUs. Custom domain cartridge compilation from customer CAD drawings or master silhouettes, as well as OEM commercial licenses, are available upon request.

Details on the architecture, methodology and limitations: [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md).
