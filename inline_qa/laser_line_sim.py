#!/usr/bin/env python3
"""
inline_qa.laser_line_sim
========================
Industrial 2D Laser Line Profiler / Optical Light Curtain Simulator.

Generates 6 realistic industrial mechanical SKUs (rigid, perforated, articulated) under
factory-floor perturbations:
  - Arbitrary conveyor belt rotation (0..360 deg)
  - Sensor stand-off / scale drift (+-8%)
  - Laser scanline quantization & row-trigger jitter (1-2 px)
  - Optional adjacent-part border intrusion at the optical curtain edge
  - Optional symmetric or asymmetric transient clamp / dust partial occlusion

Injects 5 realistic manufacturing defects:
  - `obstructed_hole`  : clogged or unpunched internal bore
  - `edge_burr`        : pronounced stamping flash / burr protrusion
  - `subtle_micro_burr`: small sharp burr near 1-2 px scanline quantization noise floor
  - `chipped_corner`   : fractured / missing outer corner chunk
  - `bent_deformed`    : warped / sheared part geometry
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

SKU_SPECS: Dict[str, Dict[str, int]] = {
    "bracket_2hole": {"expected_holes": 2},
    "notched_washer": {"expected_holes": 1},
    "connector_fork": {"expected_holes": 0},
    "extruded_t_profile": {"expected_holes": 1},
    "hinge_plate": {"expected_holes": 3},
    "cam_gear": {"expected_holes": 1},
}

SKU_NAMES: Tuple[str, ...] = tuple(SKU_SPECS.keys())
DEFECT_TYPES: Tuple[str, ...] = (
    "obstructed_hole",
    "edge_burr",
    "subtle_micro_burr",
    "chipped_corner",
    "bent_deformed",
)


@dataclass(frozen=True)
class LaserScanSample:
    sku: str
    defect: Optional[str]  # None => nominal OK part
    mask: np.ndarray       # 256x256 uint8 ({0, 255})
    rotation_deg: float
    scale: float
    expected_holes: int
    adjacent_intrusion: bool = False
    asymmetric_occlusion: bool = False


def _draw_nominal_sku(sku: str, size: int = 256) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
    """
    Render canonical centered binary silhouette (`256x256`, `{0, 255}`) and return
    `(mask, holes_xyr)` where `holes_xyr` lists `(cx, cy, radius)` of punched holes.
    """
    m = np.zeros((size, size), dtype=np.uint8)
    c = size // 2
    holes: List[Tuple[int, int, int]] = []

    if sku == "bracket_2hole":
        cv2.rectangle(m, (c - 64, c - 72), (c - 12, c + 68), 255, -1)
        cv2.rectangle(m, (c - 64, c + 16), (c + 72, c + 68), 255, -1)
        holes = [(c - 38, c - 42, 13), (c + 36, c + 42, 13)]
        for hx, hy, hr in holes:
            cv2.circle(m, (hx, hy), hr, 0, -1)

    elif sku == "notched_washer":
        cv2.circle(m, (c, c), 74, 255, -1)
        cv2.rectangle(m, (c - 16, c - 80), (c + 16, c - 50), 0, -1)
        cv2.rectangle(m, (c - 22, c + 58), (c + 22, c + 84), 255, -1)
        holes = [(c, c, 28)]
        cv2.circle(m, (c, c), 28, 0, -1)

    elif sku == "connector_fork":
        cv2.rectangle(m, (c - 66, c + 10), (c + 66, c + 56), 255, -1)
        cv2.rectangle(m, (c - 20, c + 52), (c + 20, c + 86), 255, -1)
        cv2.rectangle(m, (c - 64, c - 78), (c - 40, c + 14), 255, -1)
        cv2.rectangle(m, (c - 13, c - 60), (c + 13, c + 14), 255, -1)
        cv2.rectangle(m, (c + 40, c - 78), (c + 64, c + 14), 255, -1)
        holes = []

    elif sku == "extruded_t_profile":
        cv2.rectangle(m, (c - 76, c - 64), (c + 76, c - 24), 255, -1)
        cv2.rectangle(m, (c - 28, c - 24), (c + 28, c + 76), 255, -1)
        cv2.rectangle(m, (c - 76, c - 26), (c - 54, c - 4), 255, -1)
        cv2.rectangle(m, (c + 54, c - 26), (c + 76, c - 4), 255, -1)
        holes = [(c, c + 24, 15)]
        cv2.circle(m, (c, c + 24), 15, 0, -1)

    elif sku == "hinge_plate":
        pts = np.array([
            [c - 72, c - 54],
            [c + 68, c - 36],
            [c + 68, c + 36],
            [c - 72, c + 54],
        ], dtype=np.int32)
        cv2.fillPoly(m, [pts], 255)
        cv2.rectangle(m, (c - 86, c - 48), (c - 70, c - 14), 255, -1)
        cv2.rectangle(m, (c - 86, c + 14), (c - 70, c + 48), 255, -1)
        holes = [(c - 42, c - 24, 11), (c - 42, c + 24, 11), (c + 34, c, 12)]
        for hx, hy, hr in holes:
            cv2.circle(m, (hx, hy), hr, 0, -1)

    elif sku == "cam_gear":
        pts = []
        for k in range(120):
            ang = 2.0 * math.pi * k / 120.0
            r = 64.0 + 14.0 * math.cos(6.0 * ang) + 6.0 * math.cos(2.0 * ang)
            pts.append([int(round(c + r * math.cos(ang))), int(round(c + r * math.sin(ang)))])
        cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 255)
        holes = [(c, c, 22)]
        cv2.circle(m, (c, c), 22, 0, -1)

    else:
        raise ValueError(f"Unknown SKU: {sku!r}")

    return m, holes


def _inject_burr(
    out: np.ndarray,
    rng: np.random.Generator,
    len_range: Tuple[float, float],
    half_w_range: Tuple[float, float],
) -> None:
    """Attach a triangular stamping burr spur along an outward normal of the outer contour."""
    h, w = out.shape
    cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return
    outer = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    idx = int(rng.integers(0, len(outer)))
    px, py = int(outer[idx, 0]), int(outer[idx, 1])
    cx, cy = w * 0.5, h * 0.5
    dx, dy = px - cx, py - cy
    norm = max(1.0, math.hypot(dx, dy))
    ux, uy = dx / norm, dy / norm
    nx, ny = -uy, ux
    burr_len = float(rng.uniform(*len_range))
    burr_half_w = float(rng.uniform(*half_w_range))
    tip = (int(round(px + ux * burr_len)), int(round(py + uy * burr_len)))
    b1 = (int(round(px - ux * 5.0 + nx * burr_half_w)), int(round(py - uy * 5.0 + ny * burr_half_w)))
    b2 = (int(round(px - ux * 5.0 - nx * burr_half_w)), int(round(py - uy * 5.0 - ny * burr_half_w)))
    cv2.fillPoly(out, [np.array([b1, b2, tip], dtype=np.int32)], 255)


def _inject_defect(
    mask: np.ndarray,
    holes: List[Tuple[int, int, int]],
    defect: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply a realistic physical manufacturing defect in canonical object coordinates."""
    out = mask.copy()
    h, w = out.shape

    if defect == "obstructed_hole":
        if holes:
            hx, hy, hr = holes[int(rng.integers(0, len(holes)))]
            cv2.circle(out, (hx, hy), hr + 3, 255, -1)
        else:
            c = w // 2
            cv2.rectangle(out, (c - 44, c - 54), (c - 10, c - 36), 255, -1)
            cv2.rectangle(out, (c - 44, c - 16), (c - 10, c + 4), 255, -1)

    elif defect == "edge_burr":
        _inject_burr(out, rng, (22.0, 32.0), (8.0, 12.0))

    elif defect == "subtle_micro_burr":
        _inject_burr(out, rng, (12.0, 17.0), (5.0, 7.0))

    elif defect == "chipped_corner":
        cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            outer = max(cnts, key=cv2.contourArea).reshape(-1, 2)
            cx, cy = w * 0.5, h * 0.5
            radii = np.hypot(outer[:, 0] - cx, outer[:, 1] - cy)
            top_pts = np.where(radii >= np.percentile(radii, 82))[0]
            idx = int(top_pts[int(rng.integers(0, len(top_pts)))])
            px, py = int(outer[idx, 0]), int(outer[idx, 1])
            rad = int(rng.integers(24, 34))
            cv2.circle(out, (px, py), rad, 0, -1)

    elif defect == "bent_deformed":
        shear_x = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.24, 0.34))
        aniso = float(rng.uniform(0.76, 0.84))
        c = w * 0.5
        M = np.array([
            [1.0, shear_x, -shear_x * c],
            [0.0, aniso, (1.0 - aniso) * c],
        ], dtype=np.float32)
        out = (cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0) > 127).astype(np.uint8) * 255

    else:
        raise ValueError(f"Unknown defect type: {defect!r}")

    return out


def _apply_adjacent_intrusion(scanned: np.ndarray, rng: np.random.Generator) -> None:
    """
    Simulate the edge of an adjacent conveyor part peeking cleanly into one outer
    border of the 256x256 curtain window without touching the centered target part.
    """
    h, w = scanned.shape
    ys, xs = np.nonzero(scanned > 127)
    if ys.size == 0:
        return
    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())
    # Prefer the side with the widest clear gap so the intruder remains a separate border body
    gaps = [
        ("left", min_x),
        ("right", (w - 1) - max_x),
        ("top", min_y),
        ("bottom", (h - 1) - max_y),
    ]
    side, gap = max(gaps, key=lambda kv: kv[1])
    if gap < 14:
        return
    intr_depth = min(int(rng.integers(8, 16)), gap - 6)
    span_lo = int(rng.integers(36, 92))
    span_hi = span_lo + int(rng.integers(48, 84))
    if side == "left":
        cv2.rectangle(scanned, (0, span_lo), (intr_depth, min(h - 1, span_hi)), 255, -1)
    elif side == "right":
        cv2.rectangle(scanned, (w - 1 - intr_depth, span_lo), (w - 1, min(h - 1, span_hi)), 255, -1)
    elif side == "top":
        cv2.rectangle(scanned, (span_lo, 0), (min(w - 1, span_hi), intr_depth), 255, -1)
    else:
        cv2.rectangle(scanned, (span_lo, h - 1 - intr_depth), (min(w - 1, span_hi), h - 1), 255, -1)


def simulate_laser_scan(
    sku: str,
    rng: np.random.Generator,
    *,
    defect: Optional[str] = None,
    rotation_deg: Optional[float] = None,
    scale: Optional[float] = None,
    jitter_px: int = 1,
    occlusion_ratio: float = 0.0,
    asymmetric_occlusion: bool = False,
    adjacent_intrusion: bool = False,
) -> LaserScanSample:
    """
    Simulate one 2D laser line profiler / light curtain scan of a conveyor part:
      1. Canonical SKU geometry (+ optional manufacturing defect).
      2. Arbitrary belt rotation [0..360) and stand-off scale drift (+-8%).
      3. Laser scanline row-trigger jitter (1-2 px) + discrete morphology quantization.
      4. Optional adjacent neighbor part peeking into the outer frame border.
      5. Optional partial edge dust / clamp occlusion (band or asymmetric wedge).
    """
    m, holes = _draw_nominal_sku(sku, size=256)
    if defect is not None:
        m = _inject_defect(m, holes, defect, rng)

    deg = float(rng.uniform(0.0, 360.0)) if rotation_deg is None else float(rotation_deg)
    sc = float(rng.uniform(0.92, 1.08)) if scale is None else float(scale)

    M = cv2.getRotationMatrix2D((128.0, 128.0), deg, sc)
    M[0, 2] += float(rng.uniform(-10.0, 10.0))
    M[1, 2] += float(rng.uniform(-10.0, 10.0))
    scanned = (cv2.warpAffine(m, M, (256, 256), flags=cv2.INTER_LINEAR, borderValue=0) > 127).astype(np.uint8) * 255

    if jitter_px > 0:
        row_shifts = rng.integers(-jitter_px, jitter_px + 1, size=256)
        wobbled = np.zeros_like(scanned)
        for y in range(256):
            sh = int(row_shifts[y // 4 * 4])
            if sh == 0:
                wobbled[y] = scanned[y]
            elif sh > 0:
                wobbled[y, sh:] = scanned[y, :-sh]
            else:
                wobbled[y, :sh] = scanned[y, -sh:]
        scanned = wobbled
        if rng.random() < 0.5:
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            if rng.random() < 0.5:
                scanned = cv2.erode(scanned, k3, iterations=1)
            else:
                scanned = cv2.dilate(scanned, k3, iterations=1)

    if adjacent_intrusion:
        _apply_adjacent_intrusion(scanned, rng)

    if occlusion_ratio > 0.0:
        ys, xs = np.nonzero(scanned > 127)
        if ys.size > 100:
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            w_span = max(1, x1 - x0)
            h_span = max(1, y1 - y0)
            band = max(4, int(round(w_span * occlusion_ratio)))
            if asymmetric_occlusion:
                # Asymmetric angled clamp/dust wedge biting one corner/edge non-uniformly
                ymid = y0 + int(round(h_span * float(rng.uniform(0.55, 0.78))))
                if rng.random() < 0.5:
                    pts = np.array([
                        [x0, y0],
                        [x0 + band + 8, y0],
                        [x0 + max(3, band // 2), ymid],
                        [x0, ymid],
                    ], dtype=np.int32)
                else:
                    pts = np.array([
                        [x1 + 1, y0],
                        [max(x0, x1 - band - 8), y0],
                        [max(x0, x1 - max(3, band // 2)), ymid],
                        [x1 + 1, ymid],
                    ], dtype=np.int32)
                cv2.fillPoly(scanned, [pts], 0)
            else:
                if rng.random() < 0.5:
                    scanned[y0 : y1 + 1, x0 : x0 + band] = 0
                else:
                    scanned[y0 : y1 + 1, max(x0, x1 - band) : x1 + 1] = 0

    return LaserScanSample(
        sku=sku,
        defect=defect,
        mask=np.ascontiguousarray(scanned, dtype=np.uint8),
        rotation_deg=deg,
        scale=sc,
        expected_holes=SKU_SPECS[sku]["expected_holes"],
        adjacent_intrusion=adjacent_intrusion,
        asymmetric_occlusion=asymmetric_occlusion,
    )
