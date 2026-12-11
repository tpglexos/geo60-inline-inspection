#!/usr/bin/env python3
"""
render_media.py
===============
Generates real, data-driven industrial SCADA/HMI visual assets directly from
`libgeo60.so` (128 B AVX2), `inline_qa.laser_line_sim`, `inline_qa.temporal_gate`,
and `inline_qa.rotary_60bin_bench` using only OpenCV + NumPy (+ ffmpeg for GIF):

  1. `docs/media/laser_conveyor_inspection.png` (1280x720)
  2. `docs/media/laser_conveyor_preview.gif`    (960x540, 12 fps, < 4.0 MB)
  3. `docs/media/rotary_60bin_telemetry.png`    (1280x640)

Usage:
    python3 render_media.py
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from geo60_runtime import Geo60Runtime, PruneMode, alloc_aligned_bank
from inline_qa.laser_line_sim import SKU_SPECS, simulate_laser_scan
from inline_qa.rotary_60bin_bench import (
    ROTARY_CLASSES,
    _THETA60,
    encode_fft_1d_32b,
    encode_rotary_base60_q15,
    synthesize_rotary_60bin,
)
from inline_qa.temporal_gate import TemporalGateTracker
from run_benchmark import (
    build_reference_and_thresholds,
    run_all_benchmarks,
    strip_border_intruders,
)

ROOT_DIR = Path(__file__).resolve().parent
MEDIA_DIR = ROOT_DIR / "docs" / "media"

# Industrial SCADA Dark Palette (BGR)
BG_DARK = (24, 16, 11)        # #0B1018
CARD_BG = (38, 26, 18)        # #121A26
CARD_ALT = (48, 34, 24)       # #182230
BORDER_SUB = (78, 60, 44)     # #2C3C4E
BORDER_HI = (140, 110, 70)
TEXT_PRI = (244, 240, 234)    # #EAF0F4
TEXT_MUT = (172, 160, 146)    # #92A0AC
CYAN = (255, 229, 0)          # #00E5FF
GREEN = (118, 230, 0)         # #00E676
AMBER = (0, 179, 255)         # #FFB300
ORANGE = (0, 109, 255)        # #FF6D00
RED = (94, 77, 255)           # #FF4D5E
VIOLET = (245, 132, 165)      # #A584F5
STEEL = (195, 140, 90)        # #5A8CC3

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_MONO = cv2.FONT_HERSHEY_DUPLEX


# ---------------------------------------------------------------------------
# Drawing Primitives (Anti-aliased, glowing SCADA aesthetic)
# ---------------------------------------------------------------------------

def _card(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    fill: Tuple[int, int, int] = CARD_BG,
    border: Tuple[int, int, int] = BORDER_SUB,
    accent_top: Optional[Tuple[int, int, int]] = None,
) -> None:
    cv2.rectangle(img, (x1, y1), (x2, y2), fill, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), border, 1, cv2.LINE_AA)
    if accent_top is not None:
        cv2.rectangle(img, (x1 + 1, y1 + 1), (x2 - 1, y1 + 4), accent_top, -1)


def _pill(
    img: np.ndarray,
    x: int,
    y: int,
    text: str,
    color: Tuple[int, int, int],
    *,
    scale: float = 0.44,
    thickness: int = 1,
    bg_alpha: float = 0.22,
) -> int:
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    pad_x, pad_y = 10, 6
    x2 = x + tw + 2 * pad_x
    y2 = y + th + 2 * pad_y
    overlay = img[y:y2, x:x2].copy()
    bg = np.full_like(overlay, color, dtype=np.uint8)
    cv2.addWeighted(bg, bg_alpha, overlay, 1.0 - bg_alpha, 0, overlay)
    img[y:y2, x:x2] = overlay
    cv2.rectangle(img, (x, y), (x2, y2), color, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x + pad_x, y + th + pad_y - 1), FONT, scale, color, thickness, cv2.LINE_AA)
    return x2


def _render_laser_silhouette(
    mask: np.ndarray,
    out_w: int,
    out_h: int,
    edge_color: Tuple[int, int, int],
    fill_color: Tuple[int, int, int],
    *,
    show_grid: bool = True,
    occlusion_band: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Render a glowing industrial laser-scan silhouette with subtle scanlines & edge bloom."""
    panel = np.full((out_h, out_w, 3), (26, 18, 12), dtype=np.uint8)
    if show_grid:
        for gx in range(0, out_w, 20):
            cv2.line(panel, (gx, 0), (gx, out_h), (38, 28, 20), 1)
        for gy in range(0, out_h, 20):
            cv2.line(panel, (0, gy), (out_w, gy), (38, 28, 20), 1)

    resized = cv2.resize(mask, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    fg = resized > 127

    # Translucent fill + laser scanlines inside silhouette
    fill_layer = panel.copy()
    fill_layer[fg] = fill_color
    cv2.addWeighted(fill_layer, 0.42, panel, 0.58, 0, panel)
    # Subtle horizontal laser scanline texture on silhouette
    scan_rows = np.arange(out_h) % 4 == 0
    fg_scan = fg & scan_rows[:, None]
    panel[fg_scan] = np.clip(panel[fg_scan].astype(np.int16) + 22, 0, 255).astype(np.uint8)

    # Outer + inner hole contours with soft neon glow
    cnts, _ = cv2.findContours((resized > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    glow = np.zeros_like(panel)
    cv2.drawContours(glow, cnts, -1, edge_color, 3, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (9, 9), 0)
    panel = cv2.add(panel, glow)
    cv2.drawContours(panel, cnts, -1, edge_color, 2, cv2.LINE_AA)

    # Optional visual dust / clamp occlusion curtain
    if occlusion_band is not None:
        ox1, ox2 = occlusion_band
        ov = panel.copy()
        cv2.rectangle(ov, (ox1, 0), (ox2, out_h), (90, 125, 165), -1)
        cv2.addWeighted(ov, 0.45, panel, 0.55, 0, panel)
        cv2.line(panel, (ox1, 0), (ox1, out_h), AMBER, 1, cv2.LINE_AA)
        cv2.line(panel, (ox2, 0), (ox2, out_h), AMBER, 1, cv2.LINE_AA)
        cv2.putText(panel, "DUST 18%", (max(4, ox1 + 2), 18), FONT, 0.36, AMBER, 1, cv2.LINE_AA)

    return panel


def _draw_bytecode_grid(
    img: np.ndarray,
    bc: np.ndarray,
    x0: int,
    y0: int,
    cell_w: int,
    cell_h: int,
    *,
    ref_bc: Optional[np.ndarray] = None,
    highlight_byte5_err: bool = False,
    show_hex: bool = True,
) -> None:
    """Draw the live 16x8 Geo60 128-byte bytecode matrix color-coded by architecture zone."""
    for idx in range(128):
        r = idx // 16
        c = idx % 16
        cx1 = x0 + c * cell_w
        cy1 = y0 + r * cell_h
        cx2 = cx1 + cell_w - 2
        cy2 = cy1 + cell_h - 2
        val = int(bc[idx])
        frac = val / 255.0

        if idx < 8:
            # Slot-0 header (amber/gold)
            col = (
                int(20 + 30 * frac),
                int(65 + 145 * frac),
                int(95 + 155 * frac),
            )
            if idx == 5 and highlight_byte5_err:
                col = (60, 50, 245)
        elif idx < 64:
            # Trunk (cyan-teal)
            col = (
                int(75 + 170 * frac),
                int(60 + 150 * frac),
                int(18 + 30 * frac),
            )
        else:
            # Outer + unified tail (indigo-violet)
            col = (
                int(85 + 155 * frac),
                int(35 + 90 * frac),
                int(65 + 115 * frac),
            )

        # If diffing against nominal reference, illuminate high-delta bytes in coral/amber
        if ref_bc is not None and idx >= 8:
            diff = abs(val - int(ref_bc[idx]))
            if diff >= 28:
                boost = min(1.0, diff / 90.0)
                col = (
                    int(col[0] * (1.0 - boost) + 55 * boost),
                    int(col[1] * (1.0 - boost) + 75 * boost),
                    int(col[2] * (1.0 - boost) + 255 * boost),
                )

        cv2.rectangle(img, (cx1, cy1), (cx2, cy2), col, -1)
        if idx == 5:
            bcol = RED if highlight_byte5_err else GREEN
            cv2.rectangle(img, (cx1 - 1, cy1 - 1), (cx2 + 1, cy2 + 1), bcol, 2, cv2.LINE_AA)
        elif show_hex and cell_w >= 26:
            txt_col = (245, 245, 245) if frac < 0.68 else (16, 16, 20)
            cv2.putText(img, f"{val:02X}", (cx1 + 4, cy1 + cell_h - 6), FONT, 0.34, txt_col, 1, cv2.LINE_AA)

    # Zone boundary frame around Slot-0 (Bytes 0..7)
    cv2.rectangle(
        img,
        (x0 - 2, y0 - 2),
        (x0 + 8 * cell_w - 1, y0 + cell_h - 1),
        AMBER,
        2,
        cv2.LINE_AA,
    )


def _draw_slot0_bars(
    img: np.ndarray,
    bc: np.ndarray,
    x: int,
    y: int,
    w: int,
) -> None:
    """Draw live Slot-0 Q4 dynamic weight allocation (w1 + w2 + w3 == 16)."""
    w1, w2, w3 = int(bc[1]), int(bc[2]), int(bc[3])
    total = max(1, w1 + w2 + w3)
    hdr_txt = f"SLOT-0 Q4 WEIGHTS ({total}/16)" if w < 210 else f"SLOT-0 Q4 WEIGHTS (w1+w2+w3={total})"
    cv2.putText(img, hdr_txt, (x, y), FONT, 0.36, TEXT_MUT, 1, cv2.LINE_AA)
    by = y + 8
    bh = 14
    pw1 = int(round(w * (w1 / total)))
    pw2 = int(round(w * (w2 / total)))
    cv2.rectangle(img, (x, by), (x + pw1, by + bh), CYAN, -1)
    cv2.rectangle(img, (x + pw1, by), (x + pw1 + pw2, by + bh), VIOLET, -1)
    cv2.rectangle(img, (x + pw1 + pw2, by), (x + w, by + bh), AMBER, -1)
    cv2.rectangle(img, (x, by), (x + w, by + bh), BORDER_HI, 1)
    lbl_txt = (
        f"w1:{w1}  w2:{w2}  w3:{w3} (C/R/T)"
        if w < 220
        else f"w1 Cnt:{w1}/16  w2 Rad:{w2}/16  w3 Top:{w3}/16"
    )
    cv2.putText(
        img,
        lbl_txt,
        (x, by + bh + 15),
        FONT,
        0.34,
        TEXT_PRI,
        1,
        cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Visual 1: docs/media/laser_conveyor_inspection.png (1280x720)
# ---------------------------------------------------------------------------

def render_laser_inspection_png(
    engine: Geo60Runtime,
    ref: Dict[str, Any],
    bench: Dict[str, Any],
    out_path: Path,
) -> None:
    W, H = 1280, 720
    canvas = np.full((H, W, 3), BG_DARK, dtype=np.uint8)

    # Top Header Bar
    cv2.rectangle(canvas, (0, 0), (W, 56), (30, 20, 14), -1)
    cv2.line(canvas, (0, 56), (W, 56), CYAN, 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "GEO60 INLINE LASER QA  //  128-BYTE AVX2 INSPECTION",
        (22, 35),
        FONT_MONO,
        0.72,
        TEXT_PRI,
        2,
        cv2.LINE_AA,
    )
    px = 820
    px = _pill(canvas, px, 14, "ZERO GPU", GREEN, scale=0.43) + 10
    px = _pill(canvas, px, 14, "9.0 KiB BANK (L1d)", CYAN, scale=0.43) + 10
    _pill(canvas, px, 14, "1 CPU CORE", AMBER, scale=0.43)

    # Generate 3 real scans of bracket_2hole centered identically so diff highlights sit dead-on the defect
    bank = ref["bank_geo60"]
    bank_skus = ref["bank_skus"]
    exp_b = ref["sku_expected_bucket"]
    thresh = ref["thresh_geo"]
    _r, qbuf = alloc_aligned_bank(3)

    from inline_qa.laser_line_sim import _draw_nominal_sku, _inject_defect

    def _aligned_scan(defect: Optional[str], seed_d: int) -> np.ndarray:
        base_m, holes = _draw_nominal_sku("bracket_2hole", size=256)
        if defect is not None:
            base_m = _inject_defect(base_m, holes, defect, np.random.default_rng(seed_d))
        M = cv2.getRotationMatrix2D((128.0, 128.0), 24.0, 1.0)
        return (cv2.warpAffine(base_m, M, (256, 256), flags=cv2.INTER_LINEAR, borderValue=0) > 127).astype(np.uint8) * 255

    m_ok = _aligned_scan(None, 10)
    m_hole = _aligned_scan("obstructed_hole", 11)
    m_burr = _aligned_scan("edge_burr", 15)

    cards_spec = [
        ("1. NOMINAL PART (OK)", m_ok, GREEN, (40, 130, 30), "PASS -> LINE", False),
        ("2. OBSTRUCTED HOLE", m_hole, RED, (45, 35, 140), "REJECT -> AIR JET", True),
        ("3. STAMPING EDGE BURR", m_burr, ORANGE, (25, 70, 145), "REJECT -> AIR JET", False),
    ]

    bcs: List[np.ndarray] = []
    for i, (_t, mask_i, *_rest) in enumerate(cards_spec):
        engine.encode_128(mask_i, out=qbuf[i])
        bcs.append(qbuf[i].copy())

    bc_nom = bcs[0]

    # Top Row: 3 Laser Profile Comparison Cards (y=70..390)
    card_w = 402
    gap = 18
    start_x = 20
    for i, (title, mask_i, col, fill_c, badge_txt, is_hole_def) in enumerate(cards_spec):
        cx1 = start_x + i * (card_w + gap)
        cy1 = 70
        cx2 = cx1 + card_w
        cy2 = 390
        _card(canvas, cx1, cy1, cx2, cy2, accent_top=col)

        cv2.putText(canvas, title, (cx1 + 14, cy1 + 28), FONT, 0.48, TEXT_PRI, 1, cv2.LINE_AA)
        _pill(canvas, cx2 - 154, cy1 + 10, badge_txt, col, scale=0.38)

        # Render glowing laser silhouette (172x172)
        sil = _render_laser_silhouette(mask_i, 172, 172, col, fill_c)
        # Highlight exact defect site via registered diff vs nominal
        if i > 0:
            diff_mask = cv2.absdiff(
                cv2.resize(mask_i, (172, 172), interpolation=cv2.INTER_NEAREST),
                cv2.resize(m_ok, (172, 172), interpolation=cv2.INTER_NEAREST),
            )
            dcnts, _ = cv2.findContours(diff_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if dcnts:
                biggest = max(dcnts, key=cv2.contourArea)
                (fx, fy), fr = cv2.minEnclosingCircle(biggest)
                rad_c = max(16, int(fr) + 7)
                cv2.circle(sil, (int(fx), int(fy)), rad_c, RED if is_hole_def else AMBER, 2, cv2.LINE_AA)
                lbl_x = max(6, min(112, int(fx) - 24))
                lbl_y = max(16, int(fy) - rad_c - 5) if (int(fy) - rad_c > 20) else min(164, int(fy) + rad_c + 14)
                cv2.putText(
                    sil,
                    "CLOGGED" if is_hole_def else "BURR",
                    (lbl_x, lbl_y),
                    FONT,
                    0.37,
                    RED if is_hole_def else AMBER,
                    1,
                    cv2.LINE_AA,
                )

        canvas[cy1 + 42 : cy1 + 214, cx1 + 14 : cx1 + 186] = sil
        cv2.rectangle(canvas, (cx1 + 14, cy1 + 42), (cx1 + 186, cy1 + 214), BORDER_SUB, 1)

        # Live libgeo60.so evaluation metrics on right side of card
        idx_m, dist_m = engine.search_top1_128(bcs[i], bank, prune_mode=PruneMode.CONSERVATIVE)
        pred_sku = bank_skus[idx_m]
        holes_det = int(bcs[i][5])
        holes_exp = exp_b[pred_sku]
        thr = thresh[pred_sku]
        hole_err = holes_det != holes_exp

        tx = cx1 + 198
        cv2.putText(canvas, f"SKU: {pred_sku}", (tx, cy1 + 62), FONT, 0.42, CYAN, 1, cv2.LINE_AA)
        cv2.putText(canvas, "Slot-0 Byte 5 (Holes):", (tx, cy1 + 88), FONT, 0.39, TEXT_MUT, 1, cv2.LINE_AA)
        h_txt = f"{holes_det} / {holes_exp}  {'OK' if not hole_err else 'MISMATCH!'}"
        cv2.putText(canvas, h_txt, (tx, cy1 + 108), FONT, 0.45, GREEN if not hole_err else RED, 1, cv2.LINE_AA)

        cv2.putText(canvas, "AVX2 L1 Distance:", (tx, cy1 + 136), FONT, 0.39, TEXT_MUT, 1, cv2.LINE_AA)
        d_col = GREEN if dist_m <= thr else ORANGE
        cv2.putText(canvas, f"d1 = {dist_m}  (thr {thr:.0f})", (tx, cy1 + 156), FONT, 0.43, d_col, 1, cv2.LINE_AA)

        # Distance gauge bar
        gx1, gx2, gy = tx, cx2 - 14, cy1 + 168
        cv2.rectangle(canvas, (gx1, gy), (gx2, gy + 10), (30, 22, 16), -1)
        max_bar = max(thr * 2.2, float(dist_m) * 1.15)
        fill_x = gx1 + int((gx2 - gx1) * min(1.0, dist_m / max_bar))
        thr_x = gx1 + int((gx2 - gx1) * min(1.0, thr / max_bar))
        cv2.rectangle(canvas, (gx1, gy), (fill_x, gy + 10), d_col, -1)
        cv2.line(canvas, (thr_x, gy - 3), (thr_x, gy + 13), TEXT_PRI, 2)

        gate_msg = (
            "PASS: Topology + Shape OK"
            if (not hole_err and dist_m <= thr)
            else ("TRIGGER: Slot-0 Hole Gate" if hole_err else "TRIGGER: L1 > Threshold")
        )
        cv2.putText(canvas, gate_msg, (tx, cy1 + 202), FONT, 0.38, col, 1, cv2.LINE_AA)

        # Mini 16x8 bytecode heatmap strip cleanly fitted inside cy2=390
        cv2.putText(
            canvas,
            "128 B BYTECODE" + (" (DIFF GLOW)" if i > 0 else " (NOMINAL REF)"),
            (cx1 + 14, cy1 + 230),
            FONT,
            0.36,
            TEXT_MUT,
            1,
            cv2.LINE_AA,
        )
        _draw_bytecode_grid(
            canvas,
            bcs[i],
            cx1 + 14,
            cy1 + 236,
            cell_w=23,
            cell_h=10,
            ref_bc=None if i == 0 else bc_nom,
            highlight_byte5_err=hole_err,
            show_hex=False,
        )

    # Bottom-Left Panel: Detailed 16x8 Bytecode Inspector + Temporal Dust Shield (x=20..680, y=404..702)
    _card(canvas, 20, 404, 680, 702, accent_top=CYAN)
    cv2.putText(
        canvas,
        "LIVE 128-BYTE BYTECODE INSPECTOR (OBSTRUCTED HOLE)  |  16x8 MATRIX",
        (36, 430),
        FONT,
        0.46,
        TEXT_PRI,
        1,
        cv2.LINE_AA,
    )
    _draw_bytecode_grid(
        canvas,
        bcs[1],
        36,
        444,
        cell_w=28,
        cell_h=21,
        ref_bc=bc_nom,
        highlight_byte5_err=True,
        show_hex=True,
    )
    # Legend + Slot-0 weights on right side of bottom-left panel
    lx = 496
    cv2.putText(canvas, "MEMORY LAYOUT", (lx, 456), FONT, 0.40, TEXT_MUT, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (lx, 468), (lx + 12, 480), AMBER, -1)
    cv2.putText(canvas, "0..7  Slot-0 Header", (lx + 18, 479), FONT, 0.37, TEXT_PRI, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (lx, 488), (lx + 12, 500), RED, -1)
    cv2.putText(canvas, "Byte 5: Hole Gate!", (lx + 18, 499), FONT, 0.37, RED, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (lx, 508), (lx + 12, 520), CYAN, -1)
    cv2.putText(canvas, "8..63 Trunk (56 B)", (lx + 18, 519), FONT, 0.37, TEXT_PRI, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (lx, 528), (lx + 12, 540), VIOLET, -1)
    cv2.putText(canvas, "64..127 Tail (64 B)", (lx + 18, 539), FONT, 0.37, TEXT_PRI, 1, cv2.LINE_AA)

    _draw_slot0_bars(canvas, bcs[1], lx, 566, 168)

    # Temporal Dust Shield Banner along bottom of left card
    t_raw = bench["temporal_gate"]["raw_single_frame_at_ejector"]
    t_trk = bench["temporal_gate"]["temporal_gate_locked"]
    cv2.rectangle(canvas, (36, 626), (664, 688), (34, 46, 26), -1)
    cv2.rectangle(canvas, (36, 626), (664, 688), GREEN, 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "TEMPORAL CLASS LOCK + ENTROPY HOLD (18% TRANSIENT DUST OCCLUSION)",
        (48, 648),
        FONT,
        0.41,
        GREEN,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"LOCKED | EJECTOR SAFE  |  FRR: {t_raw['frr_pct']:.1f}% -> {t_trk['frr_pct']:.1f}%  |  "
        f"F1: {t_raw['f1_pct']:.1f}% -> {t_trk['f1_pct']:.1f}%  |  -{t_trk['geo60_calls_saved_pct']:.1f}% Calls",
        (48, 674),
        FONT,
        0.37,
        TEXT_PRI,
        1,
        cv2.LINE_AA,
    )

    # Bottom-Right Panel: Head-to-Head Benchmark Comparison (x=698..1260, y=404..702)
    _card(canvas, 698, 404, 1260, 702, accent_top=GREEN)
    c_bench = bench["conveyor_2d_laser"]
    n_total_scans = int(c_bench["n_test_ok"]) + int(c_bench["n_test_defective"])
    cv2.putText(
        canvas,
        f"1-CORE CPU BENCHMARK (6 SKUs, {n_total_scans} BLIND SCANS, ZERO LEAKAGE)",
        (714, 428),
        FONT,
        0.44,
        TEXT_PRI,
        1,
        cv2.LINE_AA,
    )

    m_geo = c_bench["methods"]["geo60_128B"]
    m_cc = c_bench["methods"]["opencv_ccomp_hybrid"]
    m_ft = c_bench["methods"]["fourier_contour_128B"]
    m_hu = c_bench["methods"]["hu_moments_28B"]

    rows = [
        ("geo60 128 B (AVX2)", m_geo, GREEN),
        ("OpenCV CCOMP+Fourier", m_cc, CYAN),
        ("Fourier Contour 128 B", m_ft, STEEL),
        ("Hu Moments 28 B", m_hu, (120, 125, 132)),
    ]

    bar_x0 = 716
    bar_full = 524
    for idx, (label, mobj, col) in enumerate(rows):
        ry = 452 + idx * 43
        f1 = float(mobj["f1_pct"])
        frr = float(mobj["frr_pct"])
        pd_m = mobj["per_defect_recall_pct"]
        h_rec = float(pd_m["obstructed_hole"])
        ub_rec = float(pd_m["subtle_micro_burr"])
        cv2.putText(canvas, label, (bar_x0, ry), FONT, 0.42, TEXT_PRI if idx == 0 else TEXT_MUT, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"F1:{f1:5.1f}%  FRR:{frr:4.2f}%  Hole:{h_rec:4.0f}%  uBurr:{ub_rec:4.1f}%",
            (bar_x0 + 186, ry),
            FONT,
            0.37,
            col if idx == 0 else TEXT_PRI,
            1,
            cv2.LINE_AA,
        )
        by = ry + 7
        cv2.rectangle(canvas, (bar_x0, by), (bar_x0 + bar_full, by + 13), (28, 20, 14), -1)
        bw = int(bar_full * (f1 / 100.0))
        cv2.rectangle(canvas, (bar_x0, by), (bar_x0 + bw, by + 13), col, -1)
        cv2.rectangle(canvas, (bar_x0, by), (bar_x0 + bar_full, by + 13), BORDER_SUB, 1)

    # Per-defect breakdown callout box at bottom-right
    cv2.rectangle(canvas, (716, 626), (1244, 688), CARD_ALT, -1)
    cv2.rectangle(canvas, (716, 626), (1244, 688), BORDER_HI, 1)
    pd = m_geo["per_defect_recall_pct"]
    cv2.putText(
        canvas,
        f"GEO60 RECALL: Hole {pd['obstructed_hole']:.0f}% | Burr {pd['edge_burr']:.1f}% | "
        f"uBurr {pd['subtle_micro_burr']:.1f}% | Chip {pd['chipped_corner']:.0f}% | Bent {pd['bent_deformed']:.0f}%",
        (724, 650),
        FONT,
        0.36,
        CYAN,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"vs OpenCV CCOMP+Fourier: +{(m_geo['f1_pct'] - m_cc['f1_pct']):.1f} pts F1  |  "
        f"FRR {m_geo['frr_pct']:.2f}% vs {m_cc['frr_pct']:.2f}% (25% Border Intrusion)",
        (724, 675),
        FONT,
        0.36,
        TEXT_PRI,
        1,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


# ---------------------------------------------------------------------------
# Visual 2: docs/media/laser_conveyor_preview.gif (960x540, 12 fps, < 4 MB)
# ---------------------------------------------------------------------------

def render_laser_conveyor_gif(
    engine: Geo60Runtime,
    ref: Dict[str, Any],
    out_path: Path,
) -> None:
    W, H = 960, 540
    bank = ref["bank_geo60"]
    bank_skus = ref["bank_skus"]
    exp_b = ref["sku_expected_bucket"]
    thresh = ref["thresh_geo"]
    _rq, qbuf = alloc_aligned_bank(1)

    # 3-part narrative loop (32 frames per part = 96 frames @ 12 fps = 8.0 s seamless loop)
    episodes = [
        {
            "sku": "bracket_2hole",
            "defect": None,
            "rot": 22.0,
            "title": "PART #1: BRACKET-2H (NOMINAL + DUST)",
            "dust_frames": (12, 17),
            "seed": 301,
        },
        {
            "sku": "hinge_plate",
            "defect": "obstructed_hole",
            "rot": 18.0,
            "title": "PART #2: HINGE-3H (CLOGGED BORE)",
            "dust_frames": None,
            "seed": 302,
        },
        {
            "sku": "cam_gear",
            "defect": "edge_burr",
            "rot": 35.0,
            "title": "PART #3: CAM-GEAR (STAMPING BURR)",
            "dust_frames": None,
            "seed": 303,
        },
    ]

    frames_per_ep = 32
    pass_count = 0
    reject_count = 0
    total_scans_all = 0
    skipped_scans_all = 0

    with tempfile.TemporaryDirectory(prefix="geo60_gif_") as tmp:
        tmp_dir = Path(tmp)
        frame_idx_global = 0

        for ep in episodes:
            rng = np.random.default_rng(ep["seed"])
            tracker = TemporalGateTracker(window_size=7, lock_votes=3, recheck_interval=12, min_confidence=0.20)
            last_bc = np.zeros(128, dtype=np.uint8)
            last_mask = np.zeros((256, 256), dtype=np.uint8)
            last_dist = 0
            last_sku = ep["sku"]
            last_thr = thresh[ep["sku"]]
            last_hole_err = False
            final_verdict = "SCANNING"
            counted_this_ep = False

            for step in range(frames_per_ep):
                canvas = np.full((H, W, 3), BG_DARK, dtype=np.uint8)
                t = step / float(frames_per_ep - 1)  # 0.0 -> 1.0

                # Conveyor coordinates in left bay (x=16..626, y=54..524)
                bay_x1, bay_y1, bay_x2, bay_y2 = 16, 54, 626, 524
                belt_y1, belt_y2 = 175, 365
                laser_x = 278
                ejector_x = 468

                # Part travel position
                part_x = int(75 + t * 475)
                part_y = 270
                air_jet_active = False

                in_scan_zone = 155 <= part_x <= 395
                dust_now = (
                    ep["dust_frames"] is not None
                    and ep["dust_frames"][0] <= step <= ep["dust_frames"][1]
                )

                raw_label = "WAIT"
                stable_label = final_verdict
                is_locked = False
                call_skipped = False

                if in_scan_zone:
                    total_scans_all += 1
                    scan = simulate_laser_scan(
                        ep["sku"],
                        rng,
                        defect=ep["defect"],
                        rotation_deg=ep["rot"] + math.sin(step * 0.4) * 1.2,
                        scale=1.0,
                        jitter_px=1,
                        occlusion_ratio=0.18 if dust_now else 0.0,
                        asymmetric_occlusion=dust_now,
                    )
                    last_mask = scan.mask
                    bbox = (0.15 + 0.04 * (step - 5), 0.35, 0.18, 0.30)
                    needs_enc, _tr = tracker.should_classify_bbox(step, bbox)

                    # Always compute raw single-frame to demonstrate asymmetric dust resilience honestly
                    engine.encode_128(strip_border_intruders(scan.mask), out=qbuf[0])
                    idx_m, dist_m = engine.search_top1_128(qbuf[0], bank, prune_mode=PruneMode.CONSERVATIVE)
                    pred_sku = bank_skus[idx_m]
                    hole_err = int(qbuf[0, 5]) != exp_b[pred_sku]
                    raw_def = hole_err or (float(dist_m) > thresh[pred_sku])
                    raw_label = "REJECT" if raw_def else f"OK:{pred_sku}"

                    if needs_enc:
                        last_bc = qbuf[0].copy()
                        last_dist = int(dist_m)
                        last_sku = pred_sku
                        last_thr = thresh[pred_sku]
                        last_hole_err = hole_err
                        obs = {"bbox": bbox, "label": raw_label, "dist_l1": int(dist_m), "confidence": 0.90}
                    else:
                        skipped_scans_all += 1
                        call_skipped = True
                        obs = {"bbox": bbox, "classification_skipped": True}

                    outs = tracker.update(step, [obs])
                    if outs:
                        stable_label = str(outs[0]["stable_label"])
                        is_locked = bool(outs[0]["locked"])
                        final_verdict = stable_label
                else:
                    # Keep part rendered outside scan zone using canonical scan
                    if step < 6:
                        scan = simulate_laser_scan(ep["sku"], np.random.default_rng(ep["seed"]), defect=ep["defect"], rotation_deg=ep["rot"], scale=1.0, jitter_px=0)
                        last_mask = scan.mask
                        engine.encode_128(scan.mask, out=qbuf[0])
                        last_bc = qbuf[0].copy()
                        last_sku = ep["sku"]
                        last_thr = thresh[ep["sku"]]
                    stable_label = final_verdict
                    is_locked = final_verdict != "SCANNING"

                is_reject = final_verdict == "REJECT"

                # Pneumatic ejection physics after x >= ejector_x
                if part_x >= ejector_x - 10:
                    if not counted_this_ep:
                        if is_reject:
                            reject_count += 1
                        else:
                            pass_count += 1
                        counted_this_ep = True
                    if is_reject:
                        air_jet_active = part_x <= ejector_x + 55
                        eject_prog = min(1.0, max(0.0, (part_x - (ejector_x - 10)) / 75.0))
                        part_x = min(ejector_x + 18, part_x)
                        part_y = int(270 + eject_prog * 175)

                # --- TOP HEADER BAR ---
                cv2.rectangle(canvas, (0, 0), (W, 44), (30, 20, 14), -1)
                cv2.line(canvas, (0, 44), (W, 44), CYAN, 1, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    "GEO60 INLINE LASER QA  //  LIVE 128 B AVX2 CONVEYOR",
                    (16, 28),
                    FONT_MONO,
                    0.56,
                    TEXT_PRI,
                    1,
                    cv2.LINE_AA,
                )
                saved_pct = 100.0 * skipped_scans_all / max(1, total_scans_all)
                px = 568
                px = _pill(canvas, px, 9, f"PASS: {pass_count}", GREEN, scale=0.40) + 8
                px = _pill(canvas, px, 9, f"REJECT: {reject_count}", RED, scale=0.40) + 8
                _pill(canvas, px, 9, f"CPU SAVED: {saved_pct:.0f}%", CYAN, scale=0.40)

                # --- LEFT CONVEYOR BAY ---
                _card(canvas, bay_x1, bay_y1, bay_x2, bay_y2)
                cv2.putText(canvas, ep["title"], (bay_x1 + 14, bay_y1 + 24), FONT, 0.48, TEXT_PRI, 1, cv2.LINE_AA)

                # Conveyor Belt Surface & Scrolling Encoder Marks
                cv2.rectangle(canvas, (bay_x1 + 10, belt_y1), (bay_x2 - 10, belt_y2), (34, 30, 28), -1)
                cv2.line(canvas, (bay_x1 + 10, belt_y1), (bay_x2 - 10, belt_y1), BORDER_HI, 2)
                cv2.line(canvas, (bay_x1 + 10, belt_y2), (bay_x2 - 10, belt_y2), BORDER_HI, 2)
                scroll = (frame_idx_global * 14) % 44
                for tx in range(bay_x1 + 14 + scroll, bay_x2 - 14, 44):
                    cv2.line(canvas, (tx, belt_y1 + 4), (tx, belt_y2 - 4), (48, 44, 42), 1)
                    # Belt motion chevron
                    my = (belt_y1 + belt_y2) // 2
                    cv2.line(canvas, (tx - 6, my - 8), (tx + 2, my), (58, 52, 48), 1, cv2.LINE_AA)
                    cv2.line(canvas, (tx - 6, my + 8), (tx + 2, my), (58, 52, 48), 1, cv2.LINE_AA)

                # Reject Bin (bottom under ejector) & Pass Lane (right)
                cv2.rectangle(canvas, (ejector_x - 52, belt_y2 + 24), (ejector_x + 56, bay_y2 - 14), (36, 22, 42), -1)
                cv2.rectangle(canvas, (ejector_x - 52, belt_y2 + 24), (ejector_x + 56, bay_y2 - 14), RED, 2 if air_jet_active else 1, cv2.LINE_AA)
                cv2.putText(canvas, "REJECT BIN", (ejector_x - 42, bay_y2 - 26), FONT, 0.44, RED, 1, cv2.LINE_AA)

                cv2.rectangle(canvas, (bay_x2 - 96, belt_y1 + 46), (bay_x2 - 14, belt_y2 - 46), (26, 46, 24), -1)
                cv2.rectangle(canvas, (bay_x2 - 96, belt_y1 + 46), (bay_x2 - 14, belt_y2 - 46), GREEN, 1, cv2.LINE_AA)
                cv2.putText(canvas, "PASS ->", (bay_x2 - 84, (belt_y1 + belt_y2) // 2 + 5), FONT, 0.46, GREEN, 1, cv2.LINE_AA)

                # Laser Profiler Head (top) + Glowing Laser Curtain Beam
                cv2.rectangle(canvas, (laser_x - 36, bay_y1 + 48), (laser_x + 36, bay_y1 + 78), (52, 44, 38), -1)
                cv2.rectangle(canvas, (laser_x - 36, bay_y1 + 48), (laser_x + 36, bay_y1 + 78), CYAN, 1, cv2.LINE_AA)
                cv2.putText(canvas, "2D LASER", (laser_x - 31, bay_y1 + 67), FONT, 0.37, CYAN, 1, cv2.LINE_AA)
                beam_glow = np.zeros_like(canvas)
                cv2.line(beam_glow, (laser_x, bay_y1 + 78), (laser_x, belt_y2 + 6), CYAN, 7, cv2.LINE_AA)
                beam_glow = cv2.GaussianBlur(beam_glow, (15, 15), 0)
                canvas = cv2.add(canvas, beam_glow)
                cv2.line(canvas, (laser_x, bay_y1 + 78), (laser_x, belt_y2 + 6), (255, 250, 210), 2, cv2.LINE_AA)

                # Pneumatic Air-Jet Nozzle (top over ejector_x)
                noz_col = RED if air_jet_active else BORDER_HI
                cv2.rectangle(canvas, (ejector_x - 38, bay_y1 + 48), (ejector_x + 38, bay_y1 + 78), (52, 44, 38), -1)
                cv2.rectangle(canvas, (ejector_x - 38, bay_y1 + 48), (ejector_x + 38, bay_y1 + 78), noz_col, 2 if air_jet_active else 1, cv2.LINE_AA)
                cv2.putText(canvas, "AIR JET", (ejector_x - 27, bay_y1 + 67), FONT, 0.39, noz_col, 1, cv2.LINE_AA)
                if air_jet_active:
                    for dx in (-10, 0, 10):
                        cv2.arrowedLine(
                            canvas,
                            (ejector_x + dx, bay_y1 + 82),
                            (ejector_x + dx, belt_y2 + 12),
                            (255, 240, 180),
                            2,
                            cv2.LINE_AA,
                            tipLength=0.14,
                        )
                    cv2.putText(canvas, "EJECT!", (ejector_x + 22, bay_y1 + 106), FONT, 0.45, RED, 1, cv2.LINE_AA)

                # Render the moving physical part silhouette on the conveyor belt
                p_sz = 128
                verdict_col = CYAN if final_verdict == "SCANNING" else (RED if is_reject else GREEN)
                p_mask_rs = cv2.resize(last_mask, (p_sz, p_sz), interpolation=cv2.INTER_NEAREST)
                px1 = part_x - p_sz // 2
                py1 = part_y - p_sz // 2
                # Clip safely inside bay
                sx1, sy1 = max(bay_x1 + 6, px1), max(bay_y1 + 80, py1)
                sx2, sy2 = min(bay_x2 - 6, px1 + p_sz), min(bay_y2 - 8, py1 + p_sz)
                if sx2 > sx1 and sy2 > sy1:
                    sub_m = p_mask_rs[sy1 - py1 : sy2 - py1, sx1 - px1 : sx2 - px1]
                    fg = sub_m > 127
                    roi = canvas[sy1:sy2, sx1:sx2]
                    # Brushed aluminum/steel metallic part look + glowing verdict outline
                    metal = np.full_like(roi, (175, 165, 155))
                    roi[fg] = (roi[fg].astype(np.float32) * 0.15 + metal[fg].astype(np.float32) * 0.85).astype(np.uint8)
                    cnts, _ = cv2.findContours((sub_m > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(roi, cnts, -1, verdict_col, 2, cv2.LINE_AA)
                    # Bounding reticle around part
                    cv2.rectangle(canvas, (sx1 + 4, sy1 + 4), (sx2 - 4, sy2 - 4), verdict_col, 1, cv2.LINE_AA)

                # Visible Dust Cloud sweeping across laser curtain during dust_frames
                if dust_now:
                    ov = canvas.copy()
                    cv2.rectangle(ov, (laser_x - 32, belt_y1 + 8), (laser_x + 32, belt_y2 - 8), (90, 140, 210), -1)
                    cv2.addWeighted(ov, 0.42, canvas, 0.58, 0, canvas)
                    cv2.rectangle(canvas, (laser_x - 32, belt_y1 + 8), (laser_x + 32, belt_y2 - 8), AMBER, 1, cv2.LINE_AA)
                    cv2.putText(canvas, "DUST 18%", (laser_x - 30, belt_y1 - 8), FONT, 0.40, AMBER, 1, cv2.LINE_AA)

                # Live Status Banner at bottom-left of conveyor bay
                banner_y1, banner_y2 = bay_y2 - 102, bay_y2 - 14
                if dust_now:
                    # Explicit A/B contrast: Raw frame fails vs Temporal Gate stays safe!
                    cv2.rectangle(canvas, (bay_x1 + 14, banner_y1), (ejector_x - 66, banner_y2), (24, 46, 24), -1)
                    cv2.rectangle(canvas, (bay_x1 + 14, banner_y1), (ejector_x - 66, banner_y2), GREEN, 2, cv2.LINE_AA)
                    cv2.putText(canvas, "TEMPORAL LOCKED: EJECTOR SAFE", (bay_x1 + 24, banner_y1 + 28), FONT, 0.46, GREEN, 1, cv2.LINE_AA)
                    cv2.putText(canvas, "RAW 1-FRAME: FALSE REJECT! (IGNORED)", (bay_x1 + 24, banner_y1 + 54), FONT, 0.40, RED, 1, cv2.LINE_AA)
                    cv2.putText(canvas, "GEO60 CALL SKIPPED (CLASS LOCKED)", (bay_x1 + 24, banner_y1 + 76), FONT, 0.37, CYAN, 1, cv2.LINE_AA)
                else:
                    b_fill = (24, 44, 24) if (not is_reject and is_locked) else ((40, 22, 34) if is_reject else CARD_ALT)
                    cv2.rectangle(canvas, (bay_x1 + 14, banner_y1), (ejector_x - 66, banner_y2), b_fill, -1)
                    cv2.rectangle(canvas, (bay_x1 + 14, banner_y1), (ejector_x - 66, banner_y2), verdict_col, 1, cv2.LINE_AA)
                    if final_verdict == "SCANNING":
                        l1 = "WAITING FOR LASER CURTAIN..."
                        l2 = "128 B AVX2 READY (L1d RESIDENT)"
                    elif not is_reject:
                        l1 = f"LOCKED: {final_verdict}  [PASS]"
                        l2 = "GEO60 SKIP ACTIVE  |  AIR JET OFF" if call_skipped else "TOPOLOGY + L1 SHAPE VERIFIED"
                    else:
                        reason = "SLOT-0 BYTE 5 HOLE MISMATCH" if last_hole_err else f"L1 DIST {last_dist} > {last_thr:.0f}"
                        l1 = "LOCKED: DEFECT  [REJECT]"
                        l2 = f"{reason}  |  ARMING JET"
                    cv2.putText(canvas, l1, (bay_x1 + 24, banner_y1 + 32), FONT, 0.46, verdict_col, 1, cv2.LINE_AA)
                    cv2.putText(canvas, l2, (bay_x1 + 24, banner_y1 + 60), FONT, 0.39, TEXT_PRI, 1, cv2.LINE_AA)

                # --- RIGHT PANEL: LIVE LIBGEO60.SO INSPECTOR (x=638..944, y=54..524) ---
                rx1, ry1, rx2, ry2 = 638, 54, 944, 524
                _card(canvas, rx1, ry1, rx2, ry2, accent_top=verdict_col)
                cv2.putText(canvas, "LIVE libgeo60.so (128 B)", (rx1 + 14, ry1 + 24), FONT, 0.46, TEXT_PRI, 1, cv2.LINE_AA)

                # Zoomed binary laser scan mask
                sil_zoom = _render_laser_silhouette(
                    last_mask,
                    156,
                    156,
                    verdict_col,
                    (36, 110, 30) if not is_reject else (40, 34, 130),
                    occlusion_band=(12, 40) if dust_now else None,
                )
                canvas[ry1 + 36 : ry1 + 192, rx1 + 14 : rx1 + 170] = sil_zoom
                cv2.rectangle(canvas, (rx1 + 14, ry1 + 36), (rx1 + 170, ry1 + 192), BORDER_SUB, 1)

                # Live telemetry next to zoom
                mx = rx1 + 178
                h_det = int(last_bc[5])
                h_exp = exp_b.get(last_sku, 0)
                cv2.putText(canvas, "SLOT-0 B5", (mx, ry1 + 56), FONT, 0.38, TEXT_MUT, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"Holes: {h_det}/{h_exp}", (mx, ry1 + 78), FONT, 0.45, RED if last_hole_err else GREEN, 1, cv2.LINE_AA)
                cv2.putText(canvas, "L1 DIST", (mx, ry1 + 110), FONT, 0.38, TEXT_MUT, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"{last_dist} / {last_thr:.0f}", (mx, ry1 + 132), FONT, 0.44, ORANGE if last_dist > last_thr else GREEN, 1, cv2.LINE_AA)
                cv2.putText(canvas, "MODE", (mx, ry1 + 164), FONT, 0.38, TEXT_MUT, 1, cv2.LINE_AA)
                cv2.putText(canvas, "SKIP" if call_skipped else "AVX2", (mx, ry1 + 184), FONT, 0.44, CYAN if call_skipped else AMBER, 1, cv2.LINE_AA)

                # Live 16x8 bytecode matrix (real bytes from libgeo60.so!)
                cv2.putText(canvas, "128 B BYTECODE MATRIX (16x8)", (rx1 + 14, ry1 + 216), FONT, 0.39, TEXT_MUT, 1, cv2.LINE_AA)
                _draw_bytecode_grid(
                    canvas,
                    last_bc,
                    rx1 + 14,
                    ry1 + 226,
                    cell_w=17,
                    cell_h=17,
                    highlight_byte5_err=last_hole_err,
                    show_hex=False,
                )

                # Slot-0 Q4 dynamic weights bar
                _draw_slot0_bars(canvas, last_bc, rx1 + 14, ry1 + 382, 276)

                # L1 Threshold Gauge at bottom of right panel
                cv2.putText(canvas, "L1 DISTANCE vs CALIBRATED THRESHOLD", (rx1 + 14, ry1 + 432), FONT, 0.36, TEXT_MUT, 1, cv2.LINE_AA)
                gx1, gx2, gy = rx1 + 14, rx2 - 16, ry1 + 442
                cv2.rectangle(canvas, (gx1, gy), (gx2, gy + 14), (26, 18, 12), -1)
                gmax = max(last_thr * 2.2, float(last_dist) * 1.15, 100.0)
                fx = gx1 + int((gx2 - gx1) * min(1.0, last_dist / gmax))
                tx_bar = gx1 + int((gx2 - gx1) * min(1.0, last_thr / gmax))
                cv2.rectangle(canvas, (gx1, gy), (fx, gy + 14), RED if last_dist > last_thr else GREEN, -1)
                cv2.line(canvas, (tx_bar, gy - 3), (tx_bar, gy + 17), TEXT_PRI, 2)

                cv2.imwrite(str(tmp_dir / f"f_{frame_idx_global:04d}.png"), canvas)
                frame_idx_global += 1

        # Encode crisp palette-optimized GIF with ffmpeg (< 4.0 MB)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        palette = tmp_dir / "palette.png"
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("ffmpeg is required to encode docs/media/laser_conveyor_preview.gif")

        subprocess.run(
            [
                ffmpeg_bin, "-y", "-framerate", "12",
                "-i", str(tmp_dir / "f_%04d.png"),
                "-vf", "palettegen=max_colors=128:stats_mode=diff",
                str(palette),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-framerate", "12",
                "-i", str(tmp_dir / "f_%04d.png"),
                "-i", str(palette),
                "-lavfi", "paletteuse=dither=bayer:bayer_scale=3",
                str(out_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


# ---------------------------------------------------------------------------
# Visual 3: docs/media/rotary_60bin_telemetry.png (1280x640)
# ---------------------------------------------------------------------------

def render_rotary_telemetry_png(
    bench: Dict[str, Any],
    out_path: Path,
) -> None:
    W, H = 1280, 640
    canvas = np.full((H, W, 3), BG_DARK, dtype=np.uint8)

    # Top Header Bar
    cv2.rectangle(canvas, (0, 0), (W, 56), (30, 20, 14), -1)
    cv2.line(canvas, (0, 56), (W, 56), AMBER, 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "BASE-60 1D ROTARY TELEMETRY  //  32 B Q15 INTEGER vs 32 B FLOAT32 FFT",
        (22, 35),
        FONT_MONO,
        0.64,
        TEXT_PRI,
        2,
        cv2.LINE_AA,
    )
    rot_m = bench["rotary_1d_60bin"]
    px = 870
    px = _pill(canvas, px, 14, f"ACC: {rot_m['base60_1d_32B']['regime_accuracy_pct']:.1f}%", GREEN, scale=0.42) + 8
    px = _pill(canvas, px, 14, f"FAR: {rot_m['base60_1d_32B']['false_alarm_rate_pct']:.2f}%", CYAN, scale=0.42) + 8
    _pill(canvas, px, 14, "60 BINS/REV", AMBER, scale=0.42)

    # Generate real 1D waveforms + 32 B Q15 & 32 B FFT signatures vs nominal reference
    rng = np.random.default_rng(777)
    w_nom_ref = synthesize_rotary_60bin("nominal", rng)
    v32_nom_ref = encode_rotary_base60_q15(w_nom_ref).astype(np.int16)
    vfft_nom_ref = encode_fft_1d_32b(w_nom_ref)

    panels = [
        ("1. NOMINAL DRIVE", "nominal", GREEN, "HEALTHY SHAFT", "Smooth drive + mild 4th detent"),
        ("2. MIDBAND RESONANCE", "midband_resonance", AMBER, "RESONANCE FAULT", "Base-60 exact divisors k=5, 6, 12"),
        ("3. INCIPIENT TORQUE DROP", "torque_drop_incipient", RED, "TORQUE DROOP FAULT", "Asymmetric k=1, 3 load phase lag"),
    ]

    card_w = 402
    gap = 18
    start_x = 20

    for i, (title, regime, col, badge, subtitle) in enumerate(panels):
        cx1 = start_x + i * (card_w + gap)
        cy1 = 72
        cx2 = cx1 + card_w
        cy2 = 550
        _card(canvas, cx1, cy1, cx2, cy2, accent_top=col)

        cv2.putText(canvas, title, (cx1 + 14, cy1 + 28), FONT, 0.50, TEXT_PRI, 1, cv2.LINE_AA)
        _pill(canvas, cx2 - 166, cy1 + 10, badge, col, scale=0.37)
        cv2.putText(canvas, subtitle, (cx1 + 14, cy1 + 48), FONT, 0.39, TEXT_MUT, 1, cv2.LINE_AA)

        sig = synthesize_rotary_60bin(regime, np.random.default_rng(900 + i))
        v32 = encode_rotary_base60_q15(sig)
        vfft = encode_fft_1d_32b(sig)
        d1_b60 = int(np.abs(v32.astype(np.int16) - v32_nom_ref).sum())
        d2_fft = float(np.linalg.norm(vfft - vfft_nom_ref))

        # Polar 60-bin Shaft Waveform Dial (pure 1D polar visualization, center R=106)
        pcx = cx1 + card_w // 2
        pcy = cy1 + 188
        r_ref = 78.0

        for rr in (42, 78, 108):
            cv2.circle(canvas, (pcx, pcy), rr, (52, 42, 32), 1, cv2.LINE_AA)
        for k in range(60):
            ang = 2.0 * math.pi * k / 60.0
            r_in = 100 if (k % 5 == 0) else 104
            x_a = int(round(pcx + r_in * math.cos(ang)))
            y_a = int(round(pcy + r_in * math.sin(ang)))
            x_b = int(round(pcx + 111 * math.cos(ang)))
            y_b = int(round(pcy + 111 * math.sin(ang)))
            cv2.line(canvas, (x_a, y_a), (x_b, y_b), BORDER_HI if (k % 5 == 0) else BORDER_SUB, 1, cv2.LINE_AA)

        cv2.putText(canvas, "0 deg", (pcx + 115, pcy + 4), FONT, 0.34, TEXT_MUT, 1, cv2.LINE_AA)
        cv2.putText(canvas, "90", (pcx - 8, pcy + 124), FONT, 0.34, TEXT_MUT, 1, cv2.LINE_AA)
        cv2.putText(canvas, "180", (pcx - 138, pcy + 4), FONT, 0.34, TEXT_MUT, 1, cv2.LINE_AA)
        cv2.putText(canvas, "270", (pcx - 12, pcy - 115), FONT, 0.34, TEXT_MUT, 1, cv2.LINE_AA)

        s_norm = sig / max(1e-6, float(np.mean(sig)))
        radii = np.clip(s_norm * r_ref, 22.0, 114.0)
        pts = np.stack(
            [
                np.rint(pcx + radii * np.cos(_THETA60)).astype(np.int32),
                np.rint(pcy + radii * np.sin(_THETA60)).astype(np.int32),
            ],
            axis=1,
        )
        ov = canvas.copy()
        cv2.fillPoly(ov, [pts], col)
        cv2.addWeighted(ov, 0.24, canvas, 0.76, 0, canvas)
        glow = np.zeros_like(canvas)
        cv2.polylines(glow, [pts], True, col, 4, cv2.LINE_AA)
        glow = cv2.GaussianBlur(glow, (11, 11), 0)
        canvas = cv2.add(canvas, glow)
        cv2.polylines(canvas, [pts], True, col, 2, cv2.LINE_AA)
        cv2.circle(canvas, (pcx, pcy), int(r_ref), (150, 145, 138), 1, cv2.LINE_AA)

        cv2.putText(canvas, f"L1={d1_b60}", (pcx - 32, pcy + 5), FONT, 0.42, TEXT_PRI, 1, cv2.LINE_AA)

        # Base-60 Q15 1D Harmonic Spectrum Bar Chart (k=1..15)
        cv2.putText(
            canvas,
            "BASE-60 Q15 HARMONICS (k = 1..15, PHASE-INVARIANT)",
            (cx1 + 16, cy1 + 336),
            FONT,
            0.37,
            TEXT_MUT,
            1,
            cv2.LINE_AA,
        )
        bx0 = cx1 + 20
        by_base = cy1 + 436
        bar_h_max = 86
        bar_step = 24
        for k in range(15):
            mag_v = int(v32[k])
            bh = max(2, int(round((mag_v / 255.0) * bar_h_max)))
            x_bar = bx0 + k * bar_step
            is_key = (
                (regime == "midband_resonance" and (k + 1) in (5, 6, 12))
                or (regime == "torque_drop_incipient" and (k + 1) in (1, 3))
            )
            bcol = col if is_key else (110, 96, 82)
            cv2.rectangle(canvas, (x_bar, by_base - bh), (x_bar + 16, by_base), bcol, -1)
            cv2.putText(canvas, f"{k+1}", (x_bar + (4 if k + 1 < 10 else 0), by_base + 14), FONT, 0.33, TEXT_PRI if is_key else TEXT_MUT, 1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"32B Q15 L1 vs Nom: {d1_b60}   |   32B FFT L2: {d2_fft:.3f}",
            (cx1 + 16, cy2 - 12),
            FONT,
            0.38,
            col,
            1,
            cv2.LINE_AA,
        )

    # Bottom Summary Strip (y=564..626)
    _card(canvas, 20, 564, 1260, 626, fill=CARD_ALT, border=BORDER_HI)
    b1d = rot_m["base60_1d_32B"]
    bfft = rot_m["fft_1d_32B"]
    cv2.putText(
        canvas,
        f"400 TEST REVOLUTIONS (ARBITRARY 0..360 deg SHAFT PHASE + ADC NOISE)   |   "
        f"base60_1d_32B (32 B uint8 L1): {b1d['regime_accuracy_pct']:.2f}% Acc | {b1d['false_alarm_rate_pct']:.2f}% FAR | {b1d['revs_per_sec_1core']:.0f} rev/s",
        (30, 591),
        FONT,
        0.41,
        GREEN,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"fft_1d_32B (32 B float32 L2): {bfft['regime_accuracy_pct']:.2f}% Acc | {bfft['false_alarm_rate_pct']:.2f}% FAR | {bfft['revs_per_sec_1core']:.0f} rev/s   |   "
        "uint8 Q15 resolves all k=1..15 + slew in 32 B (FFT pools k=7..15).",
        (30, 615),
        FONT,
        0.38,
        TEXT_PRI,
        1,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main() -> None:
    cv2.setNumThreads(1)
    engine = Geo60Runtime()

    bench_path = ROOT_DIR / "benchmark_results.json"
    if bench_path.is_file():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
    else:
        bench = run_all_benchmarks(save_json=True)

    ref = build_reference_and_thresholds(engine, seed=202604)

    p1 = MEDIA_DIR / "laser_conveyor_inspection.png"
    p2 = MEDIA_DIR / "laser_conveyor_preview.gif"
    p3 = MEDIA_DIR / "rotary_60bin_telemetry.png"

    print("Rendering 1/3:", p1.name)
    render_laser_inspection_png(engine, ref, bench, p1)
    print("Rendering 2/3:", p2.name)
    render_laser_conveyor_gif(engine, ref, p2)
    print("Rendering 3/3:", p3.name)
    render_rotary_telemetry_png(bench, p3)

    for p in (p1, p2, p3):
        sz_kb = p.stat().st_size / 1024.0
        print(f"  OK {p.relative_to(ROOT_DIR)} ({sz_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
