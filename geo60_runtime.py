"""
geo60_runtime.py
================
Standalone ctypes runtime for `libgeo60.so` (128-byte deterministic geometric bytecode,
AVX2 SIMD, guaranteed 64-byte cache-line alignment).

Resolves `bin/linux-x86_64/libgeo60.so` automatically relative to this file, or honors
the `GEO60_LIB_PATH` environment variable.
"""
from __future__ import annotations

import ctypes
import os
from enum import IntEnum
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

GEO60_BYTECODE_LEN: int = 128
GEO60_BYTECODE_ALIGN: int = 64
PRUNED_DISTANCE: int = 1_000_000


class PruneMode(IntEnum):
    OFF = 0
    CONSERVATIVE = 1
    MODERATE = 2
    AGGRESSIVE = 3


class Geo60EvalResult(ctypes.Structure):
    """64-byte cache-line-aligned output from single-pass `geo60_eval_unified`."""

    _fields_ = [
        ("top1_proto_id", ctypes.c_uint16),
        ("top1_class_id", ctypes.c_uint16),
        ("dist_l1", ctypes.c_uint16),
        ("margin_1_2", ctypes.c_uint16),
        ("structural_dist", ctypes.c_uint16),
        ("orientation_sector", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("raw_area", ctypes.c_uint32),
        ("raw_rg_q8", ctypes.c_uint32),
        ("hull_solidity_q8", ctypes.c_uint8),
        ("hole_count", ctypes.c_uint8),
        ("hf_spike_energy_q8", ctypes.c_uint16),
        ("perim_hull_ratio_q8", ctypes.c_uint16),
        ("turning_excess_q8", ctypes.c_uint16),
        ("_reserved", ctypes.c_uint8 * 36),
    ]


assert ctypes.sizeof(Geo60EvalResult) == 64


def _resolve_default_lib_path() -> Path:
    env_lib = os.environ.get("GEO60_LIB_PATH")
    if env_lib:
        return Path(env_lib)
    return Path(__file__).resolve().parent / "bin" / "linux-x86_64" / "libgeo60.so"


def alloc_aligned_bank(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Allocate a 64-byte-aligned contiguous `(n, 128)` `uint8` bank.

    Returns `(backing_buffer, aligned_view)`. Keep `backing_buffer` alive for the
    lifetime of `aligned_view`, or wrap with `AlignedBank`.
    """
    if n <= 0:
        raise ValueError("Bank size n must be positive")
    raw = np.empty(n * GEO60_BYTECODE_LEN + GEO60_BYTECODE_ALIGN, dtype=np.uint8)
    offset = (GEO60_BYTECODE_ALIGN - (raw.ctypes.data % GEO60_BYTECODE_ALIGN)) % GEO60_BYTECODE_ALIGN
    view = raw[offset : offset + n * GEO60_BYTECODE_LEN].reshape(n, GEO60_BYTECODE_LEN)
    return raw, view


class AlignedBank:
    """Contiguous 64-byte cache-line-aligned array of `N x 128 B` descriptors."""

    def __init__(self, n: int) -> None:
        self._raw, self.data = alloc_aligned_bank(n)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx):
        return self.data[idx]


def _ensure_aligned_vec(arr: np.ndarray) -> Tuple[Optional[np.ndarray], np.ndarray]:
    v = np.ascontiguousarray(arr, dtype=np.uint8)
    if v.shape != (GEO60_BYTECODE_LEN,):
        raise ValueError(f"Expected (128,) uint8 descriptor, got {v.shape}")
    if (v.ctypes.data % GEO60_BYTECODE_ALIGN) == 0:
        return None, v
    raw, buf = alloc_aligned_bank(1)
    buf[0] = v
    return raw, buf[0]


def _ensure_aligned_bank(bank: np.ndarray | AlignedBank) -> Tuple[Optional[np.ndarray], np.ndarray]:
    if isinstance(bank, AlignedBank):
        return None, bank.data
    b = np.ascontiguousarray(bank, dtype=np.uint8)
    if b.ndim != 2 or b.shape[1] != GEO60_BYTECODE_LEN:
        raise ValueError(f"Expected (N, 128) uint8 bank, got {b.shape}")
    if (b.ctypes.data % GEO60_BYTECODE_ALIGN) == 0:
        return None, b
    raw, buf = alloc_aligned_bank(b.shape[0])
    buf[:] = b
    return raw, buf


class Geo60Runtime:
    """Thread-safe Python FFI handle for the precompiled `libgeo60.so` blackbox binary."""

    def __init__(self, lib_path: Optional[str | Path] = None) -> None:
        self.lib_path = Path(lib_path) if lib_path is not None else _resolve_default_lib_path()
        if not self.lib_path.is_file():
            raise FileNotFoundError(
                f"libgeo60 shared library not found at {self.lib_path}. "
                "Place libgeo60.so under bin/linux-x86_64/ or set GEO60_LIB_PATH."
            )

        self._lib = ctypes.CDLL(str(self.lib_path))
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u32p = ctypes.POINTER(ctypes.c_uint32)

        self._lib.geo60_has_avx2.argtypes = []
        self._lib.geo60_has_avx2.restype = ctypes.c_int

        self._lib.geo60_encode_128.argtypes = [u8p, ctypes.c_size_t, ctypes.c_size_t, u8p]
        self._lib.geo60_encode_128.restype = ctypes.c_int

        self._lib.geo60_distance_128.argtypes = [u8p, u8p, ctypes.c_uint8]
        self._lib.geo60_distance_128.restype = ctypes.c_uint32

        self._lib.geo60_search_top1_128.argtypes = [
            u8p,
            u8p,
            ctypes.c_size_t,
            ctypes.c_uint8,
            u32p,
        ]
        self._lib.geo60_search_top1_128.restype = ctypes.c_int64

        self._lib.geo60_search_batch_128.argtypes = [
            u8p,
            ctypes.c_size_t,
            u8p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint8,
            u32p,
            u32p,
        ]
        self._lib.geo60_search_batch_128.restype = ctypes.c_uint64

        self._lib.geo60_pairwise_matrix_128.argtypes = [
            u8p,
            ctypes.c_size_t,
            ctypes.c_uint8,
            u32p,
        ]
        self._lib.geo60_pairwise_matrix_128.restype = ctypes.c_uint64

        self._lib.geo60_bench_encode_ns.argtypes = [
            u8p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint32,
            u8p,
        ]
        self._lib.geo60_bench_encode_ns.restype = ctypes.c_uint64

        self._lib.geo60_bench_search_ns.argtypes = [
            u8p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint8,
            ctypes.c_uint32,
        ]
        self._lib.geo60_bench_search_ns.restype = ctypes.c_uint64

        self._morph_gate_fn = getattr(self._lib, "geo60_morph_gate_score", None)
        if self._morph_gate_fn is not None:
            self._morph_gate_fn.argtypes = [u8p, ctypes.c_int32, ctypes.c_int32]
            self._morph_gate_fn.restype = ctypes.c_uint16

        self._eval_unified_fn = getattr(self._lib, "geo60_eval_unified", None)
        if self._eval_unified_fn is not None:
            self._eval_unified_fn.argtypes = [
                u8p,
                ctypes.c_int32,
                ctypes.c_int32,
                u8p,
                ctypes.c_size_t,
                ctypes.POINTER(Geo60EvalResult),
                u8p,
            ]
            self._eval_unified_fn.restype = ctypes.c_int32

        self._enc_raw, self._enc_view = alloc_aligned_bank(1)

    @property
    def has_avx2(self) -> bool:
        return bool(self._lib.geo60_has_avx2())

    @property
    def has_eval_unified(self) -> bool:
        return self._eval_unified_fn is not None

    def morph_gate_score(self, mask: np.ndarray) -> int:
        """Compute structural morphological gate distance in [0..1000] (lower = closer)."""
        if self._morph_gate_fn is None or mask is None:
            return 1000
        arr = np.ascontiguousarray(mask, dtype=np.uint8)
        if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            return 1000
        h, w = arr.shape
        u8p = ctypes.POINTER(ctypes.c_uint8)
        return int(self._morph_gate_fn(arr.ctypes.data_as(u8p), ctypes.c_int32(w), ctypes.c_int32(h)))

    def eval_unified(
        self,
        mask: np.ndarray,
        bank: Optional[np.ndarray | AlignedBank] = None,
        out_code: Optional[np.ndarray] = None,
    ) -> Tuple[Geo60EvalResult, np.ndarray]:
        """Execute single-pass unified geometry, 128 B bytecode, and structural evaluation."""
        arr = np.ascontiguousarray(mask, dtype=np.uint8)
        if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"Expected positive 2D mask, got shape {arr.shape}")
        h, w = arr.shape
        u8p = ctypes.POINTER(ctypes.c_uint8)

        res = Geo60EvalResult()
        if out_code is None:
            code_view = self._enc_view[0]
            ret_copy = True
        else:
            if out_code.shape != (GEO60_BYTECODE_LEN,) or out_code.dtype != np.uint8 or not out_code.flags.c_contiguous:
                raise ValueError("`out_code` must be a contiguous (128,) uint8 array")
            if (out_code.ctypes.data % GEO60_BYTECODE_ALIGN) == 0:
                code_view = out_code
                ret_copy = False
            else:
                code_view = self._enc_view[0]
                ret_copy = False

        if self._eval_unified_fn is None:
            code = self.encode_128(arr, out=code_view)
            res.structural_dist = self.morph_gate_score(arr)
            if out_code is not None and code_view is not out_code:
                out_code[:] = code_view
            return res, (code.copy() if ret_copy else (out_code if out_code is not None else code))

        if bank is not None:
            _rb, b_arr = _ensure_aligned_bank(bank)
            bank_ptr = b_arr.ctypes.data_as(u8p)
            bank_len = int(b_arr.shape[0])
        else:
            bank_ptr = u8p()
            bank_len = 0

        rc = self._eval_unified_fn(
            arr.ctypes.data_as(u8p),
            ctypes.c_int32(w),
            ctypes.c_int32(h),
            bank_ptr,
            ctypes.c_size_t(bank_len),
            ctypes.byref(res),
            code_view.ctypes.data_as(u8p),
        )
        if rc != 0:
            raise RuntimeError(f"geo60_eval_unified failed with error code {rc}")
        if out_code is not None and code_view is not out_code:
            out_code[:] = code_view
            return res, out_code
        return res, (code_view.copy() if ret_copy else code_view)

    def encode_128(self, mask: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
        """Encode a 2D binary `uint8` mask (`> 0` foreground) into a 128-byte descriptor."""
        arr = np.ascontiguousarray(mask, dtype=np.uint8)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D mask, got shape {arr.shape}")
        h, w = arr.shape
        u8p = ctypes.POINTER(ctypes.c_uint8)

        if out is not None:
            if out.shape != (GEO60_BYTECODE_LEN,) or out.dtype != np.uint8 or not out.flags.c_contiguous:
                raise ValueError("`out` must be a contiguous (128,) uint8 array")
            if (out.ctypes.data % GEO60_BYTECODE_ALIGN) == 0:
                rc = self._lib.geo60_encode_128(arr.ctypes.data_as(u8p), w, h, out.ctypes.data_as(u8p))
                if rc != 0:
                    raise RuntimeError(f"geo60_encode_128 failed with error code {rc}")
                return out
            _raw, aligned = alloc_aligned_bank(1)
            rc = self._lib.geo60_encode_128(arr.ctypes.data_as(u8p), w, h, aligned[0].ctypes.data_as(u8p))
            if rc != 0:
                raise RuntimeError(f"geo60_encode_128 failed with error code {rc}")
            out[:] = aligned[0]
            return out

        _raw, aligned = alloc_aligned_bank(1)
        rc = self._lib.geo60_encode_128(arr.ctypes.data_as(u8p), w, h, aligned[0].ctypes.data_as(u8p))
        if rc != 0:
            raise RuntimeError(f"geo60_encode_128 failed with error code {rc}")
        return aligned[0].copy()

    def encode_bank(self, masks: Sequence[np.ndarray]) -> AlignedBank:
        """Encode a sequence of 2D binary masks into a 64-byte-aligned `AlignedBank`."""
        bank = AlignedBank(len(masks))
        for i, m in enumerate(masks):
            self.encode_128(m, out=bank.data[i])
        return bank

    def distance_128(
        self, a: np.ndarray, b: np.ndarray, prune_mode: PruneMode = PruneMode.OFF
    ) -> int:
        """Compute symmetric Micro-VM distance between two 128-byte descriptors."""
        _ra, aa = _ensure_aligned_vec(a)
        _rb, bb = _ensure_aligned_vec(b)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        return int(
            self._lib.geo60_distance_128(
                aa.ctypes.data_as(u8p), bb.ctypes.data_as(u8p), int(prune_mode)
            )
        )

    def search_top1_128(
        self,
        query: np.ndarray,
        bank: np.ndarray | AlignedBank,
        prune_mode: PruneMode = PruneMode.CONSERVATIVE,
    ) -> Tuple[int, int]:
        """Search Top-1 nearest descriptor in `bank`, returning `(best_index, best_distance)`."""
        _rq, q_arr = _ensure_aligned_vec(query)
        _rb, b_arr = _ensure_aligned_bank(bank)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        best_dist = ctypes.c_uint32(0)
        idx = self._lib.geo60_search_top1_128(
            q_arr.ctypes.data_as(u8p),
            b_arr.ctypes.data_as(u8p),
            b_arr.shape[0],
            int(prune_mode),
            ctypes.byref(best_dist),
        )
        return int(idx), int(best_dist.value)

    def search_batch_128(
        self,
        queries: np.ndarray | AlignedBank,
        bank: np.ndarray | AlignedBank,
        k: int = 1,
        prune_mode: PruneMode = PruneMode.CONSERVATIVE,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Batch Top-K search returning `(indices [Q, k], dists [Q, k], pruned_comparisons)`."""
        _rq, q_arr = _ensure_aligned_bank(queries)
        _rb, b_arr = _ensure_aligned_bank(bank)
        keff = min(int(k), b_arr.shape[0])
        out_idx = np.empty((q_arr.shape[0], keff), dtype=np.uint32)
        out_dist = np.empty((q_arr.shape[0], keff), dtype=np.uint32)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        pruned = self._lib.geo60_search_batch_128(
            q_arr.ctypes.data_as(u8p),
            q_arr.shape[0],
            b_arr.ctypes.data_as(u8p),
            b_arr.shape[0],
            keff,
            int(prune_mode),
            out_idx.ctypes.data_as(u32p),
            out_dist.ctypes.data_as(u32p),
        )
        return out_idx, out_dist, int(pruned)

    def pairwise_matrix_128(
        self,
        bank: np.ndarray | AlignedBank,
        prune_mode: PruneMode = PruneMode.OFF,
    ) -> Tuple[np.ndarray, int]:
        """Compute full `(N, N)` symmetric `uint32` distance matrix, returning `(dmat, pruned_pairs)`."""
        _rb, b_arr = _ensure_aligned_bank(bank)
        n = b_arr.shape[0]
        dmat = np.empty((n, n), dtype=np.uint32)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        pruned = self._lib.geo60_pairwise_matrix_128(
            b_arr.ctypes.data_as(u8p), n, int(prune_mode), dmat.ctypes.data_as(u32p)
        )
        return dmat, int(pruned)

    def bench_encode_us(self, mask: np.ndarray, reps: int = 20) -> float:
        """Measure native in-library encoding latency (us/mask)."""
        arr = np.ascontiguousarray(mask, dtype=np.uint8)
        h, w = arr.shape
        _r, out = alloc_aligned_bank(1)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        ns = self._lib.geo60_bench_encode_ns(
            arr.ctypes.data_as(u8p), w, h, int(reps), out[0].ctypes.data_as(u8p)
        )
        return float(ns) / 1000.0

    def bench_search_us(
        self,
        bank: np.ndarray | AlignedBank,
        n_queries: int = 100,
        prune_mode: PruneMode = PruneMode.CONSERVATIVE,
        reps: int = 10,
    ) -> float:
        """Measure native in-library Top-1 scan latency (us/query) over `bank`."""
        _rb, b_arr = _ensure_aligned_bank(bank)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        ns = self._lib.geo60_bench_search_ns(
            b_arr.ctypes.data_as(u8p), b_arr.shape[0], int(n_queries), int(prune_mode), int(reps)
        )
        return float(ns) / 1000.0


# Convenience alias matching geo60 SDK naming
Geo60 = Geo60Runtime
