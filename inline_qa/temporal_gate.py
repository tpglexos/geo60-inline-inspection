#!/usr/bin/env python3
"""
inline_qa.temporal_gate
=======================
Standalone multi-scan temporal decision stabilizer for inline conveyor inspection.

Implements the same deterministic Class-Lock + Shannon Entropy Hold + Adaptive Cadence
gating logic used in Optic Nerve v0.9.0, with zero external dependencies:
  - Centroid / IoU track association across consecutive belt scans
  - Inverse-distance weighted majority voting (window N=7)
  - Track-level Class Lock after `lock_votes` agreeing observations (skips redundant
    encoder calls for `recheck_interval` scans)
  - Shannon Entropy Hold (`H_track > 0.70` freezes last stable verdict until `< 0.45`)
    so transient airborne dust or clamp occlusions do not trip pneumatic air-jets.
"""
from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

ENTROPY_SPIKE_ENTER: float = 0.70
ENTROPY_SPIKE_EXIT: float = 0.45
UNKNOWN_LABEL: str = "UNKNOWN"


def compute_label_shannon_entropy(labels: List[str] | Deque[str]) -> float:
    """
    Normalized Shannon entropy H_track in [0.0, 1.0] over a sliding window of labels:
      H = -sum(p_k * ln(p_k)) / ln(K)
    Returns 0.0 when all labels agree (K <= 1).
    """
    n = len(labels)
    if n <= 1:
        return 0.0
    counts: Dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    k = len(counts)
    if k <= 1:
        return 0.0
    h = 0.0
    inv_n = 1.0 / float(n)
    for c in counts.values():
        p = c * inv_n
        if p > 1e-12:
            h -= p * math.log(p)
    return round(max(0.0, min(1.0, h / math.log(float(k)))), 4)


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return (inter / union) if union > 1e-9 else 0.0


def _centroid_dist(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    return math.hypot(
        (a[0] + 0.5 * a[2]) - (b[0] + 0.5 * b[2]),
        (a[1] + 0.5 * a[3]) - (b[1] + 0.5 * b[3]),
    )


@dataclass
class TrackState:
    track_id: int
    bbox: Tuple[float, float, float, float]
    first_frame: int
    last_frame: int
    window_size: int = 7
    age: int = 1
    missed: int = 0
    history: Deque[Dict[str, Any]] = field(default_factory=deque)
    raw_label_window: Deque[str] = field(default_factory=deque)
    vote_counts: Dict[str, int] = field(default_factory=dict)
    locked_label: Optional[str] = None
    last_raw_label: Optional[str] = None
    last_stable_label: Optional[str] = None
    last_encoded_frame: int = -(10**9)
    last_dist_l1: int = -1
    last_confidence: float = 0.0
    track_entropy: float = 0.0
    entropy_hold: bool = False
    held_label: Optional[str] = None
    raw_switches: int = 0
    stable_switches: int = 0
    area_window: Deque[int] = field(default_factory=deque)
    reject_votes_post_lock: int = 0

    def compute_stable_label(self) -> str:
        if self.locked_label is not None:
            return self.locked_label
        weights: Dict[str, float] = {}
        for h in self.history:
            lbl = str(h.get("label", UNKNOWN_LABEL))
            if lbl in (UNKNOWN_LABEL, ""):
                continue
            d1 = max(25.0, float(h.get("dist_l1", 100)))
            weights[lbl] = weights.get(lbl, 0.0) + (250.0 / d1)
        return max(weights.items(), key=lambda kv: kv[1])[0] if weights else UNKNOWN_LABEL

    def _is_occluded_observation(self, obs: Dict[str, Any], conf: float) -> bool:
        if bool(obs.get("occluded", False)):
            return True
        if conf < 0.80:
            return True
        raw_area = int(obs.get("raw_area", 0) or 0)
        if raw_area > 0 and len(self.area_window) >= 2:
            med_area = statistics.median(self.area_window)
            if med_area > 0 and raw_area < (0.88 * med_area):
                return True
        return False

    def add_observation(
        self,
        frame_idx: int,
        obs: Dict[str, Any],
        *,
        lock_votes: int = 3,
        min_confidence: float = 0.20,
    ) -> Tuple[str, str]:
        self.bbox = tuple(obs["bbox"])  # type: ignore[assignment]
        self.last_frame = frame_idx
        self.missed = 0

        if bool(obs.get("classification_skipped", False)) and self.locked_label is not None:
            return self.locked_label, self.locked_label

        self.last_encoded_frame = frame_idx
        d1 = int(obs.get("dist_l1", -1))
        conf = float(obs.get("confidence", 1.0))
        self.last_dist_l1 = d1
        self.last_confidence = conf

        raw_lbl = str(obs.get("label", UNKNOWN_LABEL))
        below_gate = (conf < float(min_confidence)) or (raw_lbl in (UNKNOWN_LABEL, ""))
        if below_gate:
            raw_lbl = UNKNOWN_LABEL

        occluded_obs = self._is_occluded_observation(obs, conf)
        raw_area = int(obs.get("raw_area", 0) or 0)
        if raw_area > 0 and not occluded_obs:
            self.area_window.append(raw_area)
            while len(self.area_window) > self.window_size:
                self.area_window.popleft()

        hole_mismatch = bool(obs.get("hole_mismatch", False))
        firm_defect = bool(obs.get("firm_defect", False))
        unoccluded_firm_reject = (
            raw_lbl == "REJECT"
            and not occluded_obs
            and (hole_mismatch or firm_defect)
        )

        self.raw_label_window.append(raw_lbl)
        while len(self.raw_label_window) > self.window_size:
            self.raw_label_window.popleft()
        self.track_entropy = compute_label_shannon_entropy(self.raw_label_window)

        if unoccluded_firm_reject:
            # Clear unoccluded defect overrides any prior OK lock or entropy hold
            self.entropy_hold = False
            self.held_label = None
            if self.locked_label is not None and self.locked_label != "REJECT":
                self.locked_label = "REJECT"
                self.reject_votes_post_lock += 1
        elif not self.entropy_hold:
            if len(self.raw_label_window) >= 3 and self.track_entropy > ENTROPY_SPIKE_ENTER:
                self.entropy_hold = True
                self.held_label = self.locked_label or self.compute_stable_label() or self.last_stable_label
        else:
            if self.track_entropy < ENTROPY_SPIKE_EXIT:
                self.entropy_hold = False
                self.held_label = None

        if not below_gate:
            # Do not let occluded outlier frames pollute weighted history or lock counts
            if not occluded_obs:
                self.history.append({"label": raw_lbl, "dist_l1": d1, "confidence": conf})
                while len(self.history) > self.window_size:
                    self.history.popleft()
                if self.locked_label is None:
                    self.vote_counts[raw_lbl] = self.vote_counts.get(raw_lbl, 0) + 1
                    other_votes = sum(v for k, v in self.vote_counts.items() if k != raw_lbl)
                    if lock_votes > 0 and self.vote_counts[raw_lbl] >= lock_votes and self.vote_counts[raw_lbl] > other_votes:
                        self.locked_label = raw_lbl
                        self.entropy_hold = False
                        self.held_label = None
                elif self.locked_label != "REJECT" and raw_lbl == "REJECT":
                    self.reject_votes_post_lock += 1
                    if self.reject_votes_post_lock >= 2:
                        self.locked_label = "REJECT"

        if unoccluded_firm_reject:
            stable_lbl = "REJECT"
        elif self.entropy_hold and self.held_label is not None:
            stable_lbl = self.held_label
        elif self.locked_label is not None:
            stable_lbl = self.locked_label
        else:
            stable_lbl = self.compute_stable_label()

        if self.last_raw_label is not None and raw_lbl != self.last_raw_label:
            self.raw_switches += 1
        self.last_raw_label = raw_lbl

        if self.last_stable_label is not None and stable_lbl != self.last_stable_label:
            self.stable_switches += 1
        self.last_stable_label = stable_lbl
        return raw_lbl, stable_lbl


class TemporalGateTracker:
    """Multi-scan conveyor transit tracker with Class Lock and Entropy Hold."""

    def __init__(
        self,
        *,
        window_size: int = 7,
        max_missed: int = 3,
        max_centroid_dist: float = 0.14,
        min_iou: float = 0.05,
        lock_votes: int = 3,
        recheck_interval: int = 12,
        ok_recheck_interval: Optional[int] = None,
        min_confidence: float = 0.20,
    ) -> None:
        self.window_size = int(window_size)
        self.max_missed = int(max_missed)
        self.max_centroid_dist = float(max_centroid_dist)
        self.min_iou = float(min_iou)
        self.lock_votes = max(0, int(lock_votes))
        self.recheck_interval = max(1, int(recheck_interval))
        self.ok_recheck_interval = (
            max(1, int(ok_recheck_interval))
            if ok_recheck_interval is not None
            else max(1, min(self.recheck_interval, 3))
        )
        self.min_confidence = float(min_confidence)
        self._next_id = 1
        self.active_tracks: Dict[int, TrackState] = {}
        self.finished_tracks: List[TrackState] = []

    def should_classify_bbox(
        self,
        frame_idx: int,
        bbox: Tuple[float, float, float, float],
    ) -> Tuple[bool, Optional[TrackState]]:
        """
        Pre-check before invoking `libgeo60.so`.
        Returns `(False, track)` when a locked track does not yet require periodic recheck.
        """
        best_score = -1.0
        best_tr: Optional[TrackState] = None
        for tr in self.active_tracks.values():
            cdist = _centroid_dist(tr.bbox, bbox)
            iou = _bbox_iou(tr.bbox, bbox)
            if cdist <= self.max_centroid_dist or iou >= self.min_iou:
                score = (2.0 * iou) + max(0.0, 1.0 - cdist / self.max_centroid_dist)
                if score > best_score:
                    best_score = score
                    best_tr = tr

        if best_tr is not None and best_tr.locked_label is not None:
            cadence = self.recheck_interval if best_tr.locked_label == "REJECT" else self.ok_recheck_interval
            if (frame_idx - best_tr.last_encoded_frame) < cadence:
                return False, best_tr
        return True, best_tr

    def update(self, frame_idx: int, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        pairs: List[Tuple[float, int, int]] = []

        for tid, tr in self.active_tracks.items():
            for di, det in enumerate(detections):
                dbbox = tuple(det["bbox"])
                cdist = _centroid_dist(tr.bbox, dbbox)  # type: ignore[arg-type]
                iou = _bbox_iou(tr.bbox, dbbox)  # type: ignore[arg-type]
                if cdist <= self.max_centroid_dist or iou >= self.min_iou:
                    pairs.append(((2.0 * iou) + max(0.0, 1.0 - cdist / self.max_centroid_dist), tid, di))

        pairs.sort(key=lambda t: t[0], reverse=True)
        assignments: List[Tuple[int, int]] = []
        for _score, tid, di in pairs:
            if tid not in matched_tracks and di not in matched_dets:
                matched_tracks.add(tid)
                matched_dets.add(di)
                assignments.append((tid, di))

        outputs: List[Dict[str, Any]] = []
        for tid, di in assignments:
            tr = self.active_tracks[tid]
            tr.age += 1
            raw_lbl, stable_lbl = tr.add_observation(
                frame_idx,
                detections[di],
                lock_votes=self.lock_votes,
                min_confidence=self.min_confidence,
            )
            outputs.append({
                "track_id": tid,
                "bbox": tr.bbox,
                "raw_label": raw_lbl,
                "stable_label": stable_lbl,
                "locked": tr.locked_label is not None,
                "entropy_hold": tr.entropy_hold,
                "track_entropy": tr.track_entropy,
                "classification_skipped": bool(detections[di].get("classification_skipped", False)),
            })

        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            tr = TrackState(
                track_id=tid,
                bbox=tuple(det["bbox"]),  # type: ignore[arg-type]
                first_frame=frame_idx,
                last_frame=frame_idx,
                window_size=self.window_size,
            )
            raw_lbl, stable_lbl = tr.add_observation(
                frame_idx,
                det,
                lock_votes=self.lock_votes,
                min_confidence=self.min_confidence,
            )
            self.active_tracks[tid] = tr
            outputs.append({
                "track_id": tid,
                "bbox": tr.bbox,
                "raw_label": raw_lbl,
                "stable_label": stable_lbl,
                "locked": tr.locked_label is not None,
                "entropy_hold": tr.entropy_hold,
                "track_entropy": tr.track_entropy,
                "classification_skipped": False,
            })

        to_expire: List[int] = []
        for tid, tr in self.active_tracks.items():
            if tid not in matched_tracks and tr.first_frame != frame_idx:
                tr.missed += 1
                if tr.missed > self.max_missed:
                    to_expire.append(tid)
        for tid in to_expire:
            self.finished_tracks.append(self.active_tracks.pop(tid))

        return outputs
