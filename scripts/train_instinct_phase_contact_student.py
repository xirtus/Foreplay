#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Instinct FLOW Single-Pass PhaseFlow + Contact + Pose Student Trainer (FPINST04).

Extends Suite 5 Clean QAT (``scripts/train_instinct_suite5_qat.py``) with a
single-pass fused auxiliary head designed to collapse ``DeepPhase PAE`` +
``Matcher`` + ``Instinct MLP`` into one inference call with zero extra Metal 4
``mpp::tensor_ops`` DRAM pass or barrier:

  - Same ``[18 -> 512 -> 512]`` FiLM-conditioned QAT backbone.
  - Layer 2 outputs ``132`` (``22 x 6D`` ortho6d pose) + ``4`` auxiliary channels:
      ``[sin_phase, cos_phase, left_foot_contact_logit, right_foot_contact_logit]``
    = ``136`` floats (padded to ``144`` inside Metal 4 16-row tensor tiles).
  - Self-supervised auxiliary labels derived directly from Heap-1 open BVH/NPZ
    frames:
      * ``foot_contact`` from ankle/toe vertical height above take floor + speed.
      * ``phase`` defaults to ``pose_clearance`` — root-relative leg swing
        ``local_z = (L - R)_z`` paired with vertical clearance
        ``local_y = (L - R)_y`` — so ``(sin_phase, cos_phase)`` is observable
        from the stateless 18-channel pose input ``X[t]`` without conflicting
        under forward vs reversed traversal (``angle_velocity`` and ``hilbert``
        remain available as explicit opt-in modes for temporal callers).
  - Dual export:
      * ``FPINST04`` (distinct magic, ``136``-dim fused contract,
        ``phase_contact_aux=true`` JSON metadata, FiLM adapters, per-row ``i8``
        QAT scales & clip limits).
      * Backward-compatible ``FPINST03`` (``132``-dim pose slice of Layer 2,
        plus optional ``FPINST01`` ``.bin``).
  - Strict Heap-1 commercial-safe allowlist:
      100STYLE (CC BY 4.0), CMU MoCap (Unrestricted), BEAT2 (Apache-2.0),
      ACCAD (CC BY 3.0), exptech/g1-moves (CC BY 4.0), AIST++ v1.0 (CC BY 4.0).
      Zero NC / ND / Blu-ray / celebrity / gated datasets.
  - Deterministic SHA-256 whole-subject + whole-take holdout split and Tesla T4
    (``sm_75``) precision guard (``fp16 + GradScaler`` vs ``bf16`` on ``sm_80+``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import random
import re
import struct
import sys
import tempfile
import time
from typing import Any
import zipfile

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import train_instinct_suite5_qat as s5  # noqa: E402

try:
    import numpy as np
except ImportError:  # Allows stdlib-only local verification of --dry-run-unit-test
    np = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Fused FPINST04 contract & Heap-1 allowlist constants
# ---------------------------------------------------------------------------

SEED = s5.SEED
INSTINCT_IN = s5.INSTINCT_IN          # 18
INSTINCT_POSE_OUT = s5.INSTINCT_OUT   # 132 (22 x 6D ortho6d)
PHASE_CONTACT_AUX_DIM = 4
AUX_NAMES = (
    "sin_phase",
    "cos_phase",
    "left_foot_contact_logit",
    "right_foot_contact_logit",
)
INSTINCT_FUSED_OUT = INSTINCT_POSE_OUT + PHASE_CONTACT_AUX_DIM  # 136
METAL4_TILE_ALIGN = 16
METAL4_PADDED_OUT = ((INSTINCT_FUSED_OUT + METAL4_TILE_ALIGN - 1) // METAL4_TILE_ALIGN) * METAL4_TILE_ALIGN  # 144

MASTER_HIDDEN = s5.MASTER_HIDDEN      # 512
STYLE_RANK = s5.STYLE_RANK            # 4
STYLE_DIM = s5.STYLE_DIM              # 12
TARGET_FPS = s5.TARGET_FPS            # 30.0

FPINST04_MAGIC = b"FPINST04"
FPINST04_VERSION = 1
FPINST04_FLAG_HAS_ADAPTERS = 1 << 0
FPINST04_FLAG_PHASE_CONTACT_AUX = 1 << 1
FPINST04_FLAG_HAS_ROW_I8_STATS = 1 << 2
FPINST04_KNOWN_FLAGS = (
    FPINST04_FLAG_HAS_ADAPTERS
    | FPINST04_FLAG_PHASE_CONTACT_AUX
    | FPINST04_FLAG_HAS_ROW_I8_STATS
)
FPINST04_MAX_SOURCES_BYTES = s5.FPINST03_MAX_SOURCES_BYTES
FPINST04_MAX_METADATA_BYTES = 1_048_576

HEAP1_ALLOWED_DATASETS = frozenset({
    "100STYLE",
    "CMU",
    "BEAT2",
    "ACCAD",
    "ACCAD_F1",
    "ACCAD_M1",
    "g1-moves",
    "AIST++",
})
_FORBIDDEN_DATASET_RE = re.compile(
    r"(core4d|lafan|sfu|interhuman|trumans|humoto|s[-_]?lab|"
    r"blu[-_]?ray|celeb|celebrity|youtube|tiktok|by[-_]?nc|nc[-_]?nd|non[-_]?commercial)",
    re.I,
)


def validate_heap1_dataset(name: str) -> str:
    """Fail-closed gate restricting training inputs to Heap-1 open corpora."""
    if _FORBIDDEN_DATASET_RE.search(name):
        raise ValueError(f"Forbidden dataset rejected by commercial-safe gate: {name!r}")
    if name not in HEAP1_ALLOWED_DATASETS:
        raise ValueError(
            f"Dataset {name!r} is not in HEAP1_ALLOWED_DATASETS={sorted(HEAP1_ALLOWED_DATASETS)}"
        )
    return name


def _check_fpinst04_sizes(sizes: list[int]) -> None:
    if not (2 <= len(sizes) <= 16):
        raise ValueError(f"Bad FPINST04 layer count: {len(sizes)}")
    if sizes[0] != INSTINCT_IN:
        raise ValueError(f"Bad FPINST04 input dim: {sizes[0]} != {INSTINCT_IN}")
    if sizes[-1] != INSTINCT_FUSED_OUT:
        raise ValueError(f"Bad FPINST04 fused output dim: {sizes[-1]} != {INSTINCT_FUSED_OUT}")
    for dim in sizes[:-1]:
        if dim <= 0 or s5.pad_lane(dim) > s5.FLAT_MLP_SCRATCH_CAP:
            raise ValueError(f"FPINST04 dim {dim} exceeds SCRATCH_CAP={s5.FLAT_MLP_SCRATCH_CAP}")
    if s5.pad_lane(sizes[-1]) > s5.FLAT_MLP_SCRATCH_CAP:
        raise ValueError(
            f"FPINST04 output dim {sizes[-1]} exceeds SCRATCH_CAP={s5.FLAT_MLP_SCRATCH_CAP}"
        )
    hidden_cache = sum(s5.pad_lane(s) for s in sizes[1:-1])
    if hidden_cache > s5.FLAT_MLP_STYLE_CACHE_CAP:
        raise ValueError(
            f"FPINST04 hidden cache {hidden_cache} exceeds STYLE_CACHE_CAP={s5.FLAT_MLP_STYLE_CACHE_CAP}"
        )


def _flatten_matrix(mat: Any, rows: int, cols: int) -> list[float]:
    if np is not None and isinstance(mat, np.ndarray):
        arr = np.asarray(mat, dtype=np.float32).reshape(rows, cols)
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite value in FPINST04 matrix")
        return arr.reshape(-1).tolist()
    if mat and isinstance(mat[0], (list, tuple)):
        flat = [float(x) for row in mat for x in row]
    else:
        flat = [float(x) for x in mat]
    if len(flat) != rows * cols:
        raise ValueError(f"Matrix length mismatch: got {len(flat)}, expected {rows * cols}")
    if not all(math.isfinite(v) for v in flat):
        raise ValueError("Non-finite value in FPINST04 matrix")
    return flat


def _flatten_vec(vec: Any, length: int, positive: bool = False) -> list[float]:
    if np is not None and isinstance(vec, np.ndarray):
        arr = np.asarray(vec, dtype=np.float32).reshape(length)
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite value in FPINST04 vector")
        if positive and not (arr > 0.0).all():
            raise ValueError("Expected strictly positive values in FPINST04 stats vector")
        return arr.tolist()
    vals = [float(x) for x in vec]
    if len(vals) != length:
        raise ValueError(f"Vector length mismatch: got {len(vals)}, expected {length}")
    for v in vals:
        if not math.isfinite(v):
            raise ValueError("Non-finite value in FPINST04 vector")
        if positive and v <= 0.0:
            raise ValueError("Expected strictly positive values in FPINST04 stats vector")
    return vals


def _pack_f32_seq(out: bytearray, values: list[float]) -> None:
    out += struct.pack(f"<{len(values)}f", *values)


def _take_bytes(blob: bytes, off: int, n: int) -> tuple[bytes, int]:
    if n < 0 or off + n > len(blob):
        raise ValueError(f"Truncated FPINST04 buffer at offset {off} (need {n}, have {len(blob) - off})")
    return blob[off:off + n], off + n


def _take_u32(blob: bytes, off: int) -> tuple[int, int]:
    raw, off = _take_bytes(blob, off, 4)
    return struct.unpack("<I", raw)[0], off


def _take_f32_list(blob: bytes, off: int, count: int, positive: bool = False) -> tuple[list[float], int]:
    raw, off = _take_bytes(blob, off, count * 4)
    vals = list(struct.unpack(f"<{count}f", raw))
    for v in vals:
        if not math.isfinite(v):
            raise ValueError("Non-finite f32 in FPINST04 payload")
        if positive and v <= 0.0:
            raise ValueError("Expected strictly positive f32 in FPINST04 stats")
    return vals, off


# ---------------------------------------------------------------------------
# Per-row i8 QAT stats (pure-stdlib + NumPy fast path)
# ---------------------------------------------------------------------------


def compute_row_i8_stats(matrix_2d: Any, clip_pct: float | None = 0.995) -> tuple[list[float], list[float], dict[str, float]]:
    """Compute per-row symmetric int8 scales and percentile clip limits."""
    if np is not None:
        wf = np.asarray(matrix_2d, dtype=np.float32)
        if wf.ndim != 2 or wf.shape[0] == 0 or wf.shape[1] == 0:
            raise ValueError(f"Expected non-empty 2D weight matrix, got shape {wf.shape}")
        max_before = float(np.max(np.abs(wf)))
        if clip_pct is not None and 0.5 < clip_pct < 1.0:
            lims = s5._row_clip_limits_np(wf, clip_pct).reshape(-1)
            clipped_frac = float(np.mean(np.abs(wf) > lims[:, None]))
            wc = np.clip(wf, -lims[:, None], lims[:, None])
        else:
            lims = np.maximum(np.max(np.abs(wf), axis=1), 1e-8)
            clipped_frac = 0.0
            wc = wf
        scales = np.maximum(np.max(np.abs(wc), axis=1), 1e-8) / 127.0
        q = np.clip(np.rint(wc / scales[:, None]), -127.0, 127.0)
        qerr = float(np.max(np.abs(q * scales[:, None] - wf)))
        summary = {
            "max_abs_before": round(max_before, 6),
            "max_abs_after": round(float(np.max(np.abs(wc))), 6),
            "clipped_frac": round(clipped_frac, 6),
            "scale_min": round(float(np.min(scales)), 8),
            "scale_p50": round(float(np.median(scales)), 8),
            "scale_max": round(float(np.max(scales)), 8),
            "max_abs_qerr_vs_raw": round(qerr, 6),
        }
        return [float(x) for x in scales.tolist()], [float(x) for x in lims.tolist()], summary

    rows = [list(r) for r in matrix_2d]
    if not rows or not rows[0]:
        raise ValueError("Expected non-empty 2D weight matrix")
    scales: list[float] = []
    lims: list[float] = []
    clipped_count = 0
    total_count = 0
    max_before = 0.0
    max_after = 0.0
    max_qerr = 0.0
    for row in rows:
        total_count += len(row)
        r_abs_max = max(abs(float(v)) for v in row)
        max_before = max(max_before, r_abs_max)
        if clip_pct is not None and 0.5 < clip_pct < 1.0:
            lim = s5._percentile_row_limit_py(row, clip_pct)
            eff = []
            for v in row:
                fv = float(v)
                if fv > lim:
                    clipped_count += 1
                    eff.append(lim)
                elif fv < -lim:
                    clipped_count += 1
                    eff.append(-lim)
                else:
                    eff.append(fv)
        else:
            lim = max(r_abs_max, 1e-8)
            eff = [float(v) for v in row]
        eff_max = max(abs(v) for v in eff)
        max_after = max(max_after, eff_max)
        sc = max(eff_max, 1e-8) / 127.0
        scales.append(sc)
        lims.append(lim)
        for raw_v, eff_v in zip(row, eff):
            q = max(-127.0, min(127.0, math.floor(eff_v / sc + 0.5) if eff_v >= 0.0 else math.ceil(eff_v / sc - 0.5)))
            max_qerr = max(max_qerr, abs(q * sc - float(raw_v)))
    sorted_sc = sorted(scales)
    mid = len(sorted_sc) // 2
    p50 = sorted_sc[mid] if (len(sorted_sc) % 2 == 1) else 0.5 * (sorted_sc[mid - 1] + sorted_sc[mid])
    summary = {
        "max_abs_before": round(max_before, 6),
        "max_abs_after": round(max_after, 6),
        "clipped_frac": round(clipped_count / max(total_count, 1), 6),
        "scale_min": round(sorted_sc[0], 8),
        "scale_p50": round(p50, 8),
        "scale_max": round(sorted_sc[-1], 8),
        "max_abs_qerr_vs_raw": round(max_qerr, 6),
    }
    return scales, lims, summary


# ---------------------------------------------------------------------------
# FPINST04 serializer / validator + FPINST03 backward-compatible slicer
# ---------------------------------------------------------------------------


def build_fpinst04_metadata(
    clip_pct: float | None = 0.995,
    phase_method: str = "pose_clearance",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "phase_contact_aux": True,
        "phase_method": phase_method,
        "aux_layout": list(AUX_NAMES),
        "pose_out_dim": INSTINCT_POSE_OUT,
        "aux_out_dim": PHASE_CONTACT_AUX_DIM,
        "fused_out_dim": INSTINCT_FUSED_OUT,
        "metal4_tile_pad_out_dim": METAL4_PADDED_OUT,
        "fpinst03_compatible_slice": [0, INSTINCT_POSE_OUT],
        "clip_pct": clip_pct,
        "datasets_allowlist": sorted(HEAP1_ALLOWED_DATASETS),
        "licenses": s5.OPEN_LICENSES,
    }
    if extra:
        meta.update(extra)
    return meta


def pack_fpinst04(
    sizes: list[int],
    mean: Any,
    scale: Any,
    layers: list[tuple[Any, Any]],
    adapters: list[tuple[Any, Any, Any]] | None,
    sources: str,
    metadata: dict[str, Any] | None = None,
    row_i8_stats: list[tuple[Any, Any]] | None = None,
) -> bytes:
    """Pack exact FPINST04 binary carrying the 136-dim fused pose+phase+contact contract."""
    _check_fpinst04_sizes(sizes)
    if len(layers) != len(sizes) - 1:
        raise ValueError(f"Expected {len(sizes) - 1} layers, got {len(layers)}")

    meta = build_fpinst04_metadata() if metadata is None else dict(metadata)
    if meta.get("phase_contact_aux") is not True:
        raise ValueError("FPINST04 metadata must set phase_contact_aux=True")
    meta_bytes = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
    src_bytes = sources.encode("utf-8")
    if len(src_bytes) > FPINST04_MAX_SOURCES_BYTES:
        raise ValueError(f"sources exceeds {FPINST04_MAX_SOURCES_BYTES} bytes")
    if len(meta_bytes) > FPINST04_MAX_METADATA_BYTES:
        raise ValueError(f"metadata exceeds {FPINST04_MAX_METADATA_BYTES} bytes")

    flags = FPINST04_FLAG_PHASE_CONTACT_AUX
    if adapters is not None:
        flags |= FPINST04_FLAG_HAS_ADAPTERS
    if row_i8_stats is not None:
        if len(row_i8_stats) != len(layers):
            raise ValueError(f"Expected {len(layers)} row_i8_stats entries, got {len(row_i8_stats)}")
        flags |= FPINST04_FLAG_HAS_ROW_I8_STATS

    out = bytearray(FPINST04_MAGIC)
    out += struct.pack("<III", FPINST04_VERSION, flags, len(sizes))
    out += struct.pack(f"<{len(sizes)}I", *sizes)
    out += struct.pack("<III", INSTINCT_POSE_OUT, PHASE_CONTACT_AUX_DIM, METAL4_PADDED_OUT)
    out += struct.pack("<I", len(src_bytes)) + src_bytes
    out += struct.pack("<I", len(meta_bytes)) + meta_bytes

    _pack_f32_seq(out, _flatten_vec(mean, INSTINCT_IN))
    _pack_f32_seq(out, _flatten_vec(scale, INSTINCT_IN))

    for (li, lo), (w, b) in zip(zip(sizes[:-1], sizes[1:]), layers):
        _pack_f32_seq(out, _flatten_matrix(w, lo, li))
        _pack_f32_seq(out, _flatten_vec(b, lo))

    if adapters is not None:
        hidden_dims = sizes[1:-1]
        if len(adapters) != len(hidden_dims):
            raise ValueError(f"Expected {len(hidden_dims)} FiLM adapters, got {len(adapters)}")
        out += struct.pack("<II", STYLE_RANK, STYLE_DIM)
        for h_out, (p, g, bb) in zip(hidden_dims, adapters):
            _pack_f32_seq(out, _flatten_matrix(p, STYLE_RANK, STYLE_DIM))
            _pack_f32_seq(out, _flatten_matrix(g, STYLE_RANK, h_out))
            _pack_f32_seq(out, _flatten_matrix(bb, STYLE_RANK, h_out))

    if row_i8_stats is not None:
        out += struct.pack("<I", len(layers))
        for (_, lo), (r_scales, r_clips) in zip(zip(sizes[:-1], sizes[1:]), row_i8_stats):
            out += struct.pack("<I", lo)
            _pack_f32_seq(out, _flatten_vec(r_scales, lo, positive=True))
            _pack_f32_seq(out, _flatten_vec(r_clips, lo, positive=True))

    return bytes(out)


def unpack_fpinst04(blob: bytes, decode_tensors: bool = False) -> dict[str, Any]:
    """Strictly validate and unpack an FPINST04 byte buffer."""
    if len(blob) < 32 or blob[:8] != FPINST04_MAGIC:
        raise ValueError("Invalid FPINST04 magic header or truncated buffer")
    off = 8
    version, off = _take_u32(blob, off)
    if version != FPINST04_VERSION:
        raise ValueError(f"Unsupported FPINST04 version: {version}")
    flags, off = _take_u32(blob, off)
    if flags & ~FPINST04_KNOWN_FLAGS:
        raise ValueError(f"Unsupported FPINST04 flags: 0x{flags:x}")
    if not (flags & FPINST04_FLAG_PHASE_CONTACT_AUX):
        raise ValueError("FPINST04 buffer missing FLAG_PHASE_CONTACT_AUX")
    n_layers, off = _take_u32(blob, off)
    if not (2 <= n_layers <= 16):
        raise ValueError(f"Invalid FPINST04 layer count: {n_layers}")
    sizes = []
    for _ in range(n_layers):
        dim, off = _take_u32(blob, off)
        sizes.append(dim)
    _check_fpinst04_sizes(sizes)

    pose_out, off = _take_u32(blob, off)
    aux_out, off = _take_u32(blob, off)
    tile_pad_out, off = _take_u32(blob, off)
    if pose_out != INSTINCT_POSE_OUT or aux_out != PHASE_CONTACT_AUX_DIM:
        raise ValueError(f"Invalid FPINST04 head contract: pose={pose_out}, aux={aux_out}")
    if pose_out + aux_out != sizes[-1]:
        raise ValueError("FPINST04 head dimensions do not sum to output layer size")
    if tile_pad_out < sizes[-1] or (tile_pad_out % METAL4_TILE_ALIGN) != 0:
        raise ValueError(f"Invalid FPINST04 Metal 4 tile pad dim: {tile_pad_out}")

    src_len, off = _take_u32(blob, off)
    if src_len > FPINST04_MAX_SOURCES_BYTES:
        raise ValueError(f"FPINST04 sources length {src_len} exceeds limit")
    src_raw, off = _take_bytes(blob, off, src_len)
    sources = src_raw.decode("utf-8")

    meta_len, off = _take_u32(blob, off)
    if meta_len > FPINST04_MAX_METADATA_BYTES:
        raise ValueError(f"FPINST04 metadata length {meta_len} exceeds limit")
    meta_raw, off = _take_bytes(blob, off, meta_len)
    metadata = json.loads(meta_raw.decode("utf-8"))
    if metadata.get("phase_contact_aux") is not True:
        raise ValueError("FPINST04 metadata missing phase_contact_aux=true")

    mean, off = _take_f32_list(blob, off, sizes[0])
    scale, off = _take_f32_list(blob, off, sizes[0])

    layers: list[tuple[list[list[float]], list[float]]] = []
    for li, lo in zip(sizes[:-1], sizes[1:]):
        w_flat, off = _take_f32_list(blob, off, lo * li)
        b_flat, off = _take_f32_list(blob, off, lo)
        if decode_tensors:
            w_rows = [w_flat[r * li:(r + 1) * li] for r in range(lo)]
            layers.append((w_rows, b_flat))

    style_rank = style_dim = 0
    adapters: list[tuple[list[list[float]], list[list[float]], list[list[float]]]] | None = None
    if flags & FPINST04_FLAG_HAS_ADAPTERS:
        style_rank, off = _take_u32(blob, off)
        style_dim, off = _take_u32(blob, off)
        if style_rank != STYLE_RANK or style_dim != STYLE_DIM:
            raise ValueError(f"Invalid FPINST04 adapter schema: rank={style_rank} dim={style_dim}")
        adapters = [] if decode_tensors else None
        for h_out in sizes[1:-1]:
            p_flat, off = _take_f32_list(blob, off, style_rank * style_dim)
            g_flat, off = _take_f32_list(blob, off, style_rank * h_out)
            bb_flat, off = _take_f32_list(blob, off, style_rank * h_out)
            if adapters is not None:
                adapters.append((
                    [p_flat[r * style_dim:(r + 1) * style_dim] for r in range(style_rank)],
                    [g_flat[r * h_out:(r + 1) * h_out] for r in range(style_rank)],
                    [bb_flat[r * h_out:(r + 1) * h_out] for r in range(style_rank)],
                ))

    row_i8_stats: list[tuple[list[float], list[float]]] | None = None
    if flags & FPINST04_FLAG_HAS_ROW_I8_STATS:
        n_stat_layers, off = _take_u32(blob, off)
        if n_stat_layers != len(sizes) - 1:
            raise ValueError(f"FPINST04 row_i8_stats count mismatch: {n_stat_layers} != {len(sizes) - 1}")
        row_i8_stats = [] if decode_tensors else None
        for _, lo in zip(sizes[:-1], sizes[1:]):
            stat_out, off = _take_u32(blob, off)
            if stat_out != lo:
                raise ValueError(f"FPINST04 row_i8_stats out_dim mismatch: {stat_out} != {lo}")
            r_scales, off = _take_f32_list(blob, off, lo, positive=True)
            r_clips, off = _take_f32_list(blob, off, lo, positive=True)
            if row_i8_stats is not None:
                row_i8_stats.append((r_scales, r_clips))

    if off != len(blob):
        raise ValueError(f"FPINST04 trailing bytes: parsed={off} actual={len(blob)}")

    result: dict[str, Any] = {
        "version": version,
        "flags": flags,
        "sizes": sizes,
        "pose_out_dim": pose_out,
        "aux_out_dim": aux_out,
        "tile_pad_out_dim": tile_pad_out,
        "sources": sources,
        "metadata": metadata,
        "style_rank": style_rank,
        "style_dim": style_dim,
        "has_row_i8_stats": bool(flags & FPINST04_FLAG_HAS_ROW_I8_STATS),
        "bytes": len(blob),
    }
    if decode_tensors:
        result["mean"] = mean
        result["scale"] = scale
        result["layers"] = layers
        result["adapters"] = adapters
        result["row_i8_stats"] = row_i8_stats
    return result


def slice_fused_layers_to_pose(layers: list[tuple[Any, Any]]) -> list[tuple[Any, Any]]:
    """Slice Layer 2 (output head) from 136 fused dims down to 132 pose dims."""
    if not layers:
        raise ValueError("Empty layer list")
    out: list[tuple[Any, Any]] = list(layers[:-1])
    w_last, b_last = layers[-1]
    if np is not None and isinstance(w_last, np.ndarray):
        out.append((
            np.asarray(w_last[:INSTINCT_POSE_OUT], dtype=np.float32),
            np.asarray(b_last[:INSTINCT_POSE_OUT], dtype=np.float32),
        ))
    else:
        out.append((list(w_last[:INSTINCT_POSE_OUT]), list(b_last[:INSTINCT_POSE_OUT])))
    return out


def slice_fpinst04_bytes_to_fpinst03(blob: bytes) -> bytes:
    """Convert an FPINST04 binary directly into a backward-compatible 132-dim FPINST03."""
    parsed = unpack_fpinst04(blob, decode_tensors=True)
    pose_sizes = list(parsed["sizes"][:-1]) + [INSTINCT_POSE_OUT]
    pose_layers = slice_fused_layers_to_pose(parsed["layers"])
    f3 = s5.pack_fpinst03(
        pose_sizes,
        parsed["mean"],
        parsed["scale"],
        pose_layers,
        parsed["adapters"],
        parsed["sources"],
    )
    s5.unpack_fpinst03_summary(f3)
    return f3


# ---------------------------------------------------------------------------
# Self-supervised foot-contact + phase extractor (stdlib + NumPy)
# ---------------------------------------------------------------------------


def _median3_list(vals: list[float]) -> list[float]:
    n = len(vals)
    if n < 3:
        return list(vals)
    out = [vals[0]]
    for i in range(1, n - 1):
        a, b, c = vals[i - 1], vals[i], vals[i + 1]
        out.append(sorted((a, b, c))[1])
    out.append(vals[-1])
    return out


def _percentile_py(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(max(0, int(math.floor(pct * (len(s) - 1)))), len(s) - 1)
    return s[idx]


def _point_speeds_py(pts: list[tuple[float, float, float]], fps: float) -> list[float]:
    n = len(pts)
    if n < 2:
        return [0.0] * n
    speeds: list[float] = []
    for i in range(n):
        if i == 0:
            dx = pts[1][0] - pts[0][0]
            dy = pts[1][1] - pts[0][1]
            dz = pts[1][2] - pts[0][2]
            dt = 1.0 / fps
        elif i == n - 1:
            dx = pts[-1][0] - pts[-2][0]
            dy = pts[-1][1] - pts[-2][1]
            dz = pts[-1][2] - pts[-2][2]
            dt = 1.0 / fps
        else:
            dx = pts[i + 1][0] - pts[i - 1][0]
            dy = pts[i + 1][1] - pts[i - 1][1]
            dz = pts[i + 1][2] - pts[i - 1][2]
            dt = 2.0 / fps
        speeds.append(math.sqrt(dx * dx + dy * dy + dz * dz) / dt)
    return speeds


def _deriv_1d_py(vals: list[float], fps: float) -> list[float]:
    n = len(vals)
    if n < 2:
        return [0.0] * n
    out: list[float] = []
    for i in range(n):
        if i == 0:
            out.append((vals[1] - vals[0]) * fps)
        elif i == n - 1:
            out.append((vals[-1] - vals[-2]) * fps)
        else:
            out.append((vals[i + 1] - vals[i - 1]) * (0.5 * fps))
    return out


def extract_phase_and_contact_py(
    left_ankle: list[tuple[float, float, float]],
    left_toe: list[tuple[float, float, float]],
    right_ankle: list[tuple[float, float, float]],
    right_toe: list[tuple[float, float, float]],
    hips_pos: list[tuple[float, float, float]],
    hips_rot: list[tuple[tuple[float, float, float], ...]],
    fps: float = TARGET_FPS,
    leg_len: float = 0.84,
    height_ratio: float = 0.06,
    speed_ratio: float = 99.0,  # floor-relative height-only; cuts AIST++ contact skew 53.8x -> 4.2x
    smooth_contact: bool = True,
    phase_method: str = "pose_clearance",
) -> tuple[list[tuple[float, float, float, float]], list[float]]:
    """Pure-Python self-supervised (sin_p, cos_p, left_c, right_c) + phase_conf extractor.

    Defaults to ``phase_method="pose_clearance"`` (hip-local swing ``L_z - R_z``
    vs vertical foot clearance ``L_y - R_y``), which is observable from the
    stateless 18-channel instantaneous pose input ``X[t]`` and invariant under
    sequence reversal. ``"angle_velocity"`` remains available for temporal callers.
    """
    n = len(hips_pos)
    if not (len(left_ankle) == len(left_toe) == len(right_ankle) == len(right_toe) == len(hips_rot) == n):
        raise ValueError("Mismatched sequence lengths in extract_phase_and_contact_py")
    if n == 0:
        return [], []
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")
    eff_leg = max(float(leg_len), 0.30)

    # 1. Foot contact: robust per-take floor + height & speed of lower contact point.
    all_low_y = [min(left_ankle[i][1], left_toe[i][1]) for i in range(n)] + [
        min(right_ankle[i][1], right_toe[i][1]) for i in range(n)
    ]
    y_floor = _percentile_py(all_low_y, 0.05)
    h_thresh = height_ratio * eff_leg
    v_thresh = speed_ratio * eff_leg

    la_v = _point_speeds_py(left_ankle, fps)
    lt_v = _point_speeds_py(left_toe, fps)
    ra_v = _point_speeds_py(right_ankle, fps)
    rt_v = _point_speeds_py(right_toe, fps)

    left_c: list[float] = []
    right_c: list[float] = []
    for i in range(n):
        lh = min(left_ankle[i][1], left_toe[i][1]) - y_floor
        lv = lt_v[i] if left_toe[i][1] <= left_ankle[i][1] else la_v[i]
        rh = min(right_ankle[i][1], right_toe[i][1]) - y_floor
        rv = rt_v[i] if right_toe[i][1] <= right_ankle[i][1] else ra_v[i]
        left_c.append(1.0 if (lh <= h_thresh and lv <= v_thresh) else 0.0)
        right_c.append(1.0 if (rh <= h_thresh and rv <= v_thresh) else 0.0)
    if smooth_contact and n >= 3:
        left_c = _median3_list(left_c)
        right_c = _median3_list(right_c)

    # 2. Root-relative hip-local leg phase plane.
    swing: list[float] = []
    clearance: list[float] = []
    for i in range(n):
        # Local axes = R_hip^T @ (p_L - p_R): col 1 = +Y (clearance), col 2 = +Z (swing).
        r = hips_rot[i]
        dx = 0.5 * ((left_ankle[i][0] + left_toe[i][0]) - (right_ankle[i][0] + right_toe[i][0]))
        dy = 0.5 * ((left_ankle[i][1] + left_toe[i][1]) - (right_ankle[i][1] + right_toe[i][1]))
        dz = 0.5 * ((left_ankle[i][2] + left_toe[i][2]) - (right_ankle[i][2] + right_toe[i][2]))
        swing.append(r[0][2] * dx + r[1][2] * dy + r[2][2] * dz)
        clearance.append(r[0][1] * dx + r[1][1] * dy + r[2][1] * dz)

    mean_s = sum(swing) / n
    s0 = [v - mean_s for v in swing]
    rms_s = math.sqrt(sum(v * v for v in s0) / n)
    if phase_method == "pose_clearance":
        mean_c = sum(clearance) / n
        comp_b = [v - mean_c for v in clearance]
    elif phase_method == "angle_velocity":
        comp_b = _deriv_1d_py(s0, fps)
    else:
        raise ValueError(f"Unknown phase_method: {phase_method!r}")
    rms_b = math.sqrt(sum(v * v for v in comp_b) / n)

    aux: list[tuple[float, float, float, float]] = []
    confs: list[float] = []
    active = n >= 4 and rms_s > 1e-3 * eff_leg and rms_b > 1e-3 * eff_leg
    if not active:
        for i in range(n):
            aux.append((0.0, 1.0, left_c[i], right_c[i]))
            confs.append(0.0)
    else:
        for i in range(n):
            us = s0[i] / rms_s
            ub = comp_b[i] / rms_b
            mag = math.hypot(us, ub)
            if mag > 1e-6:
                sp = us / mag
                cp = ub / mag
                conf = min(1.0, mag / 0.5)
            else:
                sp, cp, conf = 0.0, 1.0, 0.0
            aux.append((sp, cp, left_c[i], right_c[i]))
            confs.append(conf)
    return aux, confs


def extract_phase_and_contact_np(
    left_ankle: Any,
    left_toe: Any,
    right_ankle: Any,
    right_toe: Any,
    hips_pos: Any,
    hips_rot: Any,
    fps: float = TARGET_FPS,
    leg_len: float = 0.84,
    height_ratio: float = 0.06,
    speed_ratio: float = 99.0,  # matches extract_phase_and_contact_py; cuts AIST++ skew 53.8x -> 4.2x
    smooth_contact: bool = True,
    phase_method: str = "pose_clearance",
) -> tuple[Any, Any]:
    """Vectorized NumPy self-supervised (T, 4) aux + (T,) phase_conf extractor.

    Defaults to ``phase_method="pose_clearance"`` (hip-local swing ``L_z - R_z``
    vs vertical foot clearance ``L_y - R_y``) so targets are observable from the
    stateless 18-channel pose input ``X[t]`` and invariant under reversal.
    """
    la = np.asarray(left_ankle, dtype=np.float32)
    lt = np.asarray(left_toe, dtype=np.float32)
    ra = np.asarray(right_ankle, dtype=np.float32)
    rt = np.asarray(right_toe, dtype=np.float32)
    hp = np.asarray(hips_pos, dtype=np.float32)
    hr = np.asarray(hips_rot, dtype=np.float32)
    n = hp.shape[0]
    if n == 0:
        return np.zeros((0, PHASE_CONTACT_AUX_DIM), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    eff_leg = max(float(leg_len), 0.30)

    def _speeds(p: Any) -> Any:
        if n < 2:
            return np.zeros((n,), dtype=np.float32)
        dp = np.gradient(p, 1.0 / fps, axis=0)
        return np.linalg.norm(dp, axis=-1).astype(np.float32)

    all_y = np.concatenate([np.minimum(la[:, 1], lt[:, 1]), np.minimum(ra[:, 1], rt[:, 1])], axis=0)
    y_floor = float(np.percentile(all_y, 5.0))
    h_thresh = height_ratio * eff_leg
    v_thresh = speed_ratio * eff_leg

    la_v, lt_v = _speeds(la), _speeds(lt)
    ra_v, rt_v = _speeds(ra), _speeds(rt)
    lh = np.minimum(la[:, 1], lt[:, 1]) - y_floor
    lv = np.where(lt[:, 1] <= la[:, 1], lt_v, la_v)
    rh = np.minimum(ra[:, 1], rt[:, 1]) - y_floor
    rv = np.where(rt[:, 1] <= ra[:, 1], rt_v, ra_v)
    left_c = ((lh <= h_thresh) & (lv <= v_thresh)).astype(np.float32)
    right_c = ((rh <= h_thresh) & (rv <= v_thresh)).astype(np.float32)
    if smooth_contact and n >= 3:
        left_c[1:-1] = np.median(np.stack([left_c[:-2], left_c[1:-1], left_c[2:]], axis=0), axis=0)
        right_c[1:-1] = np.median(np.stack([right_c[:-2], right_c[1:-1], right_c[2:]], axis=0), axis=0)

    diff = 0.5 * ((la + lt) - (ra + rt))
    swing = np.einsum("ti,ti->t", hr[:, :, 2], diff).astype(np.float32)
    s0 = swing - float(np.mean(swing))
    rms_s = float(np.sqrt(np.mean(s0 * s0)))

    if phase_method == "pose_clearance":
        clearance = np.einsum("ti,ti->t", hr[:, :, 1], diff).astype(np.float32)
        comp_a = s0
        comp_b = clearance - float(np.mean(clearance))
        rms_b = float(np.sqrt(np.mean(comp_b * comp_b)))
    elif phase_method == "hilbert":
        # Exact FFT-based discrete Hilbert transform for analytic signal s0 + i*H{s0}.
        spec = np.fft.fft(s0.astype(np.float64))
        h_mult = np.zeros(n, dtype=np.float64)
        if n % 2 == 0:
            h_mult[0] = 1.0
            h_mult[n // 2] = 1.0
            h_mult[1:n // 2] = 2.0
        else:
            h_mult[0] = 1.0
            h_mult[1:(n + 1) // 2] = 2.0
        analytic = np.fft.ifft(spec * h_mult)
        # Note: sin = real, cos = -imag aligns with derivative polarity for sin(wt).
        comp_a = analytic.real.astype(np.float32)
        comp_b = (-analytic.imag).astype(np.float32)
        rms_b = float(np.sqrt(np.mean(comp_b * comp_b)))
    elif phase_method == "angle_velocity":
        comp_a = s0
        comp_b = np.gradient(s0, 1.0 / fps).astype(np.float32) if n >= 2 else np.zeros((n,), dtype=np.float32)
        rms_b = float(np.sqrt(np.mean(comp_b * comp_b)))
    else:
        raise ValueError(f"Unknown phase_method: {phase_method!r}")

    aux = np.zeros((n, PHASE_CONTACT_AUX_DIM), dtype=np.float32)
    aux[:, 1] = 1.0
    aux[:, 2] = left_c
    aux[:, 3] = right_c
    confs = np.zeros((n,), dtype=np.float32)

    if n >= 4 and rms_s > 1e-3 * eff_leg and rms_b > 1e-3 * eff_leg:
        us = comp_a / rms_s
        ub = comp_b / rms_b
        mag = np.hypot(us, ub)
        valid = mag > 1e-6
        aux[valid, 0] = us[valid] / mag[valid]
        aux[valid, 1] = ub[valid] / mag[valid]
        confs[valid] = np.minimum(1.0, mag[valid] / 0.5)
    return aux, confs


# ---------------------------------------------------------------------------
# Heap-1 Open Corpus Loaders (with auxiliary foot contact + phase labels)
# ---------------------------------------------------------------------------


@dataclass
class TakeAuxRecord:
    dataset: str
    subject_id: str
    take_id: str
    X: Any
    Y: Any      # (T, 132) pose ortho6d
    AUX: Any    # (T, 4) [sin_phase, cos_phase, left_contact, right_contact]
    CONF: Any   # (T,) phase confidence in [0, 1]
    S: Any      # (T, 12) style conditioning
    pose_valid: bool = True  # False for non-uniform baked-bone rigs (e.g. ACCAD_M1)


def smpl_poses_to_instinct_aux(poses_66: Any, trans: Any = None) -> tuple[Any, Any, Any, Any]:
    offsets = np.asarray(s5.SMPLX_OFFSETS_LIST, dtype=np.float32)
    n = poses_66.shape[0]
    bp = poses_66.astype(np.float32).reshape(n, 22, 3)
    bt = np.zeros((n, 3), dtype=np.float32) if trans is None else trans.astype(np.float32).reshape(n, 3)
    lr = s5.rodrigues(bp)
    wr = np.empty_like(lr)
    wp = np.empty((n, 22, 3), dtype=np.float32)
    for j in range(22):
        par = s5.SMPLX_PARENTS[j]
        if par < 0:
            wr[:, j] = lr[:, j]
            wp[:, j] = bt
        else:
            wr[:, j] = wr[:, par] @ lr[:, j]
            wp[:, j] = wp[:, par] + (wr[:, par] @ offsets[j])
    hRi = np.transpose(wr[:, 0], (0, 2, 1))
    hP = wp[:, 0]
    X = np.empty((n, INSTINCT_IN), dtype=np.float32)
    for tk, sj in enumerate((20, 21, 7, 8, 15)):
        X[:, tk * 3:tk * 3 + 3] = np.einsum("tij,tj->ti", hRi, wp[:, sj] - hP) / s5.INSTINCT_REACH
    X[:, 15:18] = np.einsum("tij,j->ti", hRi, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    Y = np.empty((n, INSTINCT_POSE_OUT), dtype=np.float32)
    for jk, sj in enumerate(s5.SMPLX_TO_INST):
        if sj is None:
            Y[:, jk * 6:jk * 6 + 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        else:
            mat = lr[:, sj]
            Y[:, jk * 6:jk * 6 + 3] = mat[:, :, 0]
            Y[:, jk * 6 + 3:jk * 6 + 6] = mat[:, :, 1]
    aux, conf = extract_phase_and_contact_np(
        wp[:, 7], wp[:, 10], wp[:, 8], wp[:, 11], hP, wr[:, 0],
        fps=TARGET_FPS, leg_len=0.80,
    )
    return X, Y, aux, conf


def canonicalize_hips_rest_frame(
    parents: list[int], offsets: Any, jmap: dict[str, int]
) -> tuple[Any, bool]:
    """Build a right-handed basis aligning non-upright rest Hips frames to +Y spine-up.

    Fixes corpora such as ACCAD_M1 (69/69 takes) where rest Hips local +X points world +Y
    (hip-local foot_y ~ -0.21 instead of ~ -0.89). Upright rigs (spine_y >= 0.70) return
    identity unchanged.
    """
    rest_p = np.zeros((len(parents), 3), dtype=np.float32)
    for j, p in enumerate(parents):
        rest_p[j] = offsets[j] if p < 0 else (rest_p[p] + offsets[j])
    hi, hd, lf, rf = jmap["Hips"], jmap.get("Head"), jmap.get("LeftFoot"), jmap.get("RightFoot")
    if hd is None or lf is None or rf is None:
        return np.eye(3, dtype=np.float32), False
    sp_v = rest_p[hd] - rest_p[hi]
    sn = float(np.linalg.norm(sp_v))
    if sn < 1e-5:
        return np.eye(3, dtype=np.float32), False
    sp_u = sp_v / sn
    if float(sp_u[1]) >= 0.70:
        return np.eye(3, dtype=np.float32), False
    y_ax = sp_u
    lr_v = rest_p[lf] - rest_p[rf]
    x_ax = lr_v - float(np.dot(lr_v, y_ax)) * y_ax
    xn = float(np.linalg.norm(x_ax))
    if xn < 1e-5:
        cand = (
            np.array([1.0, 0.0, 0.0], np.float32)
            if abs(y_ax[0]) < 0.8
            else np.array([0.0, 0.0, 1.0], np.float32)
        )
        x_ax = cand - float(np.dot(cand, y_ax)) * y_ax
        x_ax = x_ax / float(np.linalg.norm(x_ax))
    else:
        x_ax = x_ax / xn
    z_ax = np.cross(x_ax, y_ax)
    z_ax = z_ax / max(float(np.linalg.norm(z_ax)), 1e-6)
    return np.stack([x_ax, y_ax, z_ax], axis=1).astype(np.float32), True


def bvh_item_to_xy_aux(
    text: str, tag: str, cap: int = 900, skip_frame0: bool = False, return_hips_fx: bool = False
):
    parsed = s5.parse_bvh(text, target_fps=TARGET_FPS, cap=cap, skip_frame0=skip_frame0)
    if parsed is None:
        return None
    names, parents, offsets, chs, data = parsed
    jmap = s5.map_joints_exact(names, tag)
    if any(jmap.get(t) is None for t in ["Hips"] + s5.INSTINCT_TIPS):
        return None
    n, n_joints = data.shape[0], len(names)
    ls, lf = jmap.get("LeftShin"), jmap.get("LeftFoot")
    leg_rest = (
        float(np.linalg.norm(offsets[ls]) + np.linalg.norm(offsets[lf]))
        if (ls is not None and lf is not None)
        else 84.0
    )
    unit = 0.01 if leg_rest > 50.0 else (0.0254 if leg_rest > 10.0 else 1.0)
    local_r = np.broadcast_to(np.eye(3, dtype=np.float32), (n, n_joints, 3, 3)).copy()
    root_pos = np.zeros((n, 3), dtype=np.float32)
    col, bad = 0, False
    for j, c_list in enumerate(chs):
        if col + len(c_list) > data.shape[1]:
            bad = True
            break
        p_cols = [col + k for k, c in enumerate(c_list) if c.lower().endswith("position")]
        r_cols = [col + k for k, c in enumerate(c_list) if c.lower().endswith("rotation")]
        if j == jmap["Hips"] and len(p_cols) == 3:
            root_pos = data[:, p_cols] * unit
        if len(r_cols) == 3:
            order_ax = "".join(c_list[k - col][0].upper() for k in r_cols)
            local_r[:, j] = s5.euler_to_mats(data[:, r_cols], order_ax)
        col += len(c_list)
    if bad or not np.isfinite(local_r).all():
        return None
    world_r = np.empty_like(local_r)
    world_p = np.empty((n, n_joints, 3), dtype=np.float32)
    for j in range(n_joints):
        p = parents[j]
        if p < 0:
            world_r[:, j] = local_r[:, j]
            world_p[:, j] = root_pos
        else:
            world_r[:, j] = world_r[:, p] @ local_r[:, j]
            world_p[:, j] = world_p[:, p] + (world_r[:, p] @ (offsets[j] * unit))
    if not np.isfinite(world_p).all():
        return None

    hi = jmap["Hips"]
    r_fix, hips_fx = canonicalize_hips_rest_frame(parents, offsets, jmap)
    hr_c = (world_r[:, hi] @ r_fix) if hips_fx else world_r[:, hi]
    hr_inv = np.transpose(hr_c, (0, 2, 1))
    hp = world_p[:, hi]
    leg_scale = max(float(leg_rest * unit), 0.30)
    X = np.empty((n, INSTINCT_IN), dtype=np.float32)
    for tk, tn in enumerate(s5.INSTINCT_TIPS):
        X[:, tk * 3:tk * 3 + 3] = np.einsum("tij,tj->ti", hr_inv, world_p[:, jmap[tn]] - hp) / leg_scale
    X[:, 15:18] = np.einsum("tij,j->ti", hr_inv, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    Y = np.empty((n, INSTINCT_POSE_OUT), dtype=np.float32)
    for jk, jn in enumerate(s5.INSTINCT_JOINTS):
        idx = jmap.get(jn)
        if idx is None:
            Y[:, jk * 6:jk * 6 + 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        else:
            # Keep raw local_r here; non-upright corpora (e.g. ACCAD_M1) have non-uniform per-bone
            # baked rest axes (legs canonical -Y/+Z, spine +X, arms +-Z), so a single global r_fix
            # similarity transform would break canonical legs. Callers mask pose loss via hips_fx.
            mat = local_r[:, idx]
            Y[:, jk * 6:jk * 6 + 3] = mat[:, :, 0]
            Y[:, jk * 6 + 3:jk * 6 + 6] = mat[:, :, 1]

    la_idx = jmap["LeftFoot"]
    lt_idx = jmap["LeftToeBase"] if jmap.get("LeftToeBase") is not None else la_idx
    ra_idx = jmap["RightFoot"]
    rt_idx = jmap["RightToeBase"] if jmap.get("RightToeBase") is not None else ra_idx
    aux, conf = extract_phase_and_contact_np(
        world_p[:, la_idx], world_p[:, lt_idx], world_p[:, ra_idx], world_p[:, rt_idx],
        hp, hr_c, fps=TARGET_FPS, leg_len=leg_scale,
    )
    if not (np.isfinite(X).all() and np.isfinite(Y).all() and np.isfinite(aux).all()):
        return None
    if return_hips_fx:
        return X, Y, aux, conf, hips_fx
    return X, Y, aux, conf


def mirror_aux_batch(aux_v: Any, conf_v: Any) -> tuple[Any, Any]:
    """Reflect phase and foot contacts across the X=0 sagittal mirror plane."""
    aux_m = aux_v.copy()
    # L<->R swap flips (L_z - R_z) -> phase shifts by pi -> negate (sin, cos).
    aux_m[:, 0] = -aux_v[:, 0]
    aux_m[:, 1] = -aux_v[:, 1]
    aux_m[:, 2] = aux_v[:, 3]
    aux_m[:, 3] = aux_v[:, 2]
    return aux_m, conf_v.copy()


def build_whole_subject_aux_splits(
    records: list[TakeAuxRecord],
    val_subject_frac: float = 0.08,
    val_take_frac: float = 0.04,
    seed: int = SEED,
    pose_valid_out: dict[str, Any] | None = None,
):
    """Whole-subject + whole-take SHA-256 split with mirror twins kept strictly inside split."""
    tr_X, tr_Y, tr_A, tr_C, tr_S, tr_hn = [], [], [], [], [], []
    va_X, va_Y, va_A, va_C, va_S, va_hn = [], [], [], [], [], []
    tr_takes: set[tuple[str, str, str]] = set()
    va_takes: set[tuple[str, str, str]] = set()
    tr_subjs: set[tuple[str, str]] = set()
    va_subjs: set[tuple[str, str]] = set()
    va_subj_holdout: set[tuple[str, str]] = set()
    reason_counts = {"train": 0, "subject_holdout": 0, "take_holdout": 0}
    per_ds: dict[str, dict[str, int]] = {}

    assigned: list[tuple[TakeAuxRecord, str, str]] = []
    for rec in records:
        validate_heap1_dataset(rec.dataset)
        if len(rec.X) < 2:
            continue
        split, reason = s5.assign_split_key(
            rec.dataset, rec.subject_id, rec.take_id,
            val_subject_frac=val_subject_frac,
            val_take_frac=val_take_frac,
            seed=seed,
        )
        assigned.append((rec, split, reason))

    if assigned and not any(sp == "val" for _, sp, _ in assigned):
        rec0, _, _ = assigned[-1]
        assigned[-1] = (rec0, "val", "take_holdout")
    if assigned and not any(sp == "train" for _, sp, _ in assigned):
        rec0, _, _ = assigned[0]
        assigned[0] = (rec0, "train", "train")

    va_spans: list[dict[str, Any]] = []
    va_cursor = 0
    tr_pw: list[Any] = []
    va_pw: list[Any] = []
    pose_masked_takes = 0
    for rec, split, reason in assigned:
        take_key = (rec.dataset, rec.subject_id, rec.take_id)
        subj_key = (rec.dataset, rec.subject_id)
        xm, ym, sm = s5.mirror_batch_inplace(rec.X, rec.Y, rec.S)
        am, cm = mirror_aux_batch(rec.AUX, rec.CONF)
        hn = np.ones(len(rec.X), dtype=bool)
        hn[-1] = False
        pw = np.full(len(rec.X), 1.0 if rec.pose_valid else 0.0, dtype=np.float32)
        if not rec.pose_valid:
            pose_masked_takes += 1
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        ds_stat = per_ds.setdefault(rec.dataset, {"train_takes": 0, "val_takes": 0, "train_frames": 0, "val_frames": 0})
        if split == "val":
            va_X.extend((rec.X, xm)); va_Y.extend((rec.Y, ym))
            va_A.extend((rec.AUX, am)); va_C.extend((rec.CONF, cm))
            va_S.extend((rec.S, sm)); va_hn.extend((hn, hn)); va_pw.extend((pw, pw))
            n_added = int(len(rec.X) * 2)
            va_spans.append({
                "dataset": rec.dataset,
                "subject_id": rec.subject_id,
                "take_id": rec.take_id,
                "start": va_cursor,
                "end": va_cursor + n_added,
            })
            va_cursor += n_added
            va_takes.add(take_key); va_subjs.add(subj_key)
            if reason == "subject_holdout":
                va_subj_holdout.add(subj_key)
            ds_stat["val_takes"] += 1
            ds_stat["val_frames"] += n_added
        else:
            tr_X.extend((rec.X, xm)); tr_Y.extend((rec.Y, ym))
            tr_A.extend((rec.AUX, am)); tr_C.extend((rec.CONF, cm))
            tr_S.extend((rec.S, sm)); tr_hn.extend((hn, hn)); tr_pw.extend((pw, pw))
            tr_takes.add(take_key); tr_subjs.add(subj_key)
            ds_stat["train_takes"] += 1
            ds_stat["train_frames"] += int(len(rec.X) * 2)

    assert tr_takes.isdisjoint(va_takes), "LEAKAGE: take appears in both train and val"
    assert va_subj_holdout.isdisjoint(tr_subjs), "LEAKAGE: held-out subject leaked into train"

    if pose_valid_out is not None:
        pose_valid_out["tr"] = np.concatenate(tr_pw, axis=0)
        pose_valid_out["va"] = np.concatenate(va_pw, axis=0)

    split_meta = {
        "mode": "whole_subject_and_whole_take_sha256",
        "seed": seed,
        "val_subject_frac": val_subject_frac,
        "val_take_frac": val_take_frac,
        "train_takes": len(tr_takes),
        "val_takes": len(va_takes),
        "train_subjects": len(tr_subjs),
        "val_subjects": len(va_subjs),
        "val_subject_holdout_count": len(va_subj_holdout),
        "reasons": reason_counts,
        "zero_take_overlap": True,
        "zero_heldout_subject_overlap": True,
        "pose_masked_takes": pose_masked_takes,
        "per_dataset": per_ds,
        "val_spans": va_spans,
    }
    return (
        (
            np.concatenate(tr_X, axis=0), np.concatenate(tr_Y, axis=0),
            np.concatenate(tr_A, axis=0), np.concatenate(tr_C, axis=0),
            np.concatenate(tr_S, axis=0), np.concatenate(tr_hn, axis=0),
        ),
        (
            np.concatenate(va_X, axis=0), np.concatenate(va_Y, axis=0),
            np.concatenate(va_A, axis=0), np.concatenate(va_C, axis=0),
            np.concatenate(va_S, axis=0), np.concatenate(va_hn, axis=0),
        ),
        split_meta,
    )


def parse_zip_corpus_aux(
    zip_path: Path, tag: str, cmu_index: dict[str, str] | None = None, cap: int = 750,
) -> tuple[list[TakeAuxRecord], int]:
    validate_heap1_dataset(tag)
    recs: list[TakeAuxRecord] = []
    ok = skip = 0
    if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        print(f"[{tag}] skipped (missing/invalid zip)", flush=True)
        return recs, 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            m for m in zf.infolist()
            if not m.is_dir() and m.filename.lower().endswith(".bvh")
            and "__MACOSX" not in m.filename and not m.filename.lower().endswith(".fbx")
        ]
        for m in sorted(members, key=lambda x: x.filename):
            try:
                txt = zf.read(m).decode("utf-8", errors="ignore")
                res = bvh_item_to_xy_aux(txt, tag, cap=cap, skip_frame0=(tag == "CMU"), return_hips_fx=True)
            except Exception:
                skip += 1
                continue
            if res is None:
                skip += 1
                continue
            X, Y, aux, conf, hips_fx = res
            label_text = (
                f"{m.filename} {s5.lookup_cmu_description(m.filename, cmu_index)[0]}"
                if (tag == "CMU" and cmu_index) else m.filename
            )
            sv = s5.infer_style(label_text)
            subj, take = s5.extract_take_identity(tag, m.filename)
            recs.append(TakeAuxRecord(
                tag, subj, take,
                X.astype(np.float16), Y.astype(np.float16),
                aux.astype(np.float16), conf.astype(np.float16),
                np.broadcast_to(sv[None, :], (len(X), STYLE_DIM)).copy().astype(np.float16),
                pose_valid=(not hips_fx),
            ))
            ok += 1
    print(f"[{tag}] {ok} OK / {skip} skip | frames={sum(len(r.X) for r in recs):,}", flush=True)
    return recs, ok


def parse_bvh_file_list_aux(bvh_paths: list[Path], tag: str, cap: int = 900) -> tuple[list[TakeAuxRecord], int]:
    validate_heap1_dataset(tag)
    recs: list[TakeAuxRecord] = []
    ok = skip = 0
    for p in sorted(bvh_paths):
        try:
            res = bvh_item_to_xy_aux(p.read_text(encoding="utf-8", errors="ignore"), tag, cap=cap, return_hips_fx=True)
        except Exception:
            skip += 1
            continue
        if res is None:
            skip += 1
            continue
        X, Y, aux, conf, hips_fx = res
        label_text = f"{p.parent.name} {p.stem}"
        sv = s5.infer_style(label_text)
        if any(k in label_text.lower() for k in ("karate", "martial", "kata")):
            sv[11] = max(sv[11], 0.90)
        if "dance" in label_text.lower():
            sv[5] = max(sv[5], 0.85)
        subj, take = s5.extract_take_identity(tag, str(p))
        recs.append(TakeAuxRecord(
            tag, subj, take,
            X.astype(np.float16), Y.astype(np.float16),
            aux.astype(np.float16), conf.astype(np.float16),
            np.broadcast_to(sv[None, :], (len(X), STYLE_DIM)).copy().astype(np.float16),
            pose_valid=(not hips_fx),
        ))
        ok += 1
    print(f"[{tag}] {ok} OK / {skip} skip | frames={sum(len(r.X) for r in recs):,}", flush=True)
    return recs, ok


def parse_aistpp_motions_zip_aux(motions_zip: Path, cap: int = 450) -> tuple[list[TakeAuxRecord], int]:
    import pickle
    validate_heap1_dataset("AIST++")
    recs: list[TakeAuxRecord] = []
    ok = skip = 0
    if not motions_zip.exists() or not zipfile.is_zipfile(motions_zip):
        print("[AIST++] motions.zip unavailable, skipping", flush=True)
        return recs, 0
    with zipfile.ZipFile(motions_zip, "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir() and m.filename.endswith(".pkl") and "__MACOSX" not in m.filename]
        for m in sorted(members, key=lambda x: x.filename):
            try:
                raw = zf.read(m)
                try:
                    data = pickle.loads(raw)
                except Exception:
                    data = pickle.loads(raw, encoding="latin1")
                if not isinstance(data, dict):
                    skip += 1
                    continue
                poses = np.asarray(data.get("smpl_poses"), dtype=np.float32)
                if poses.ndim != 2 or poses.shape[1] < 66 or poses.shape[0] < 8:
                    skip += 1
                    continue
                idx_s = np.arange(0, poses.shape[0], 2)[:cap]
                t_sub = None
                trans = data.get("smpl_trans")
                if trans is not None:
                    ta = np.asarray(trans, dtype=np.float32)
                    if ta.ndim == 2 and ta.shape[0] == poses.shape[0] and ta.shape[1] == 3:
                        sc_raw = data.get("smpl_scaling")
                        sc_val = float(np.asarray(sc_raw).reshape(-1)[0]) if sc_raw is not None else 1.0
                        t_sub = ta[idx_s] / max(sc_val, 1e-4) if sc_val > 10.0 else ta[idx_s]
                X, Y, aux, conf = smpl_poses_to_instinct_aux(poses[idx_s, :66], t_sub)
                if not (np.isfinite(X).all() and np.isfinite(Y).all() and np.isfinite(aux).all()):
                    skip += 1
                    continue
                stem = Path(m.filename).stem
                genre_code = stem.split("_", 1)[0]
                sv = s5.infer_style(f"aist dance {stem} {s5.AIST_GENRE_MAP.get(genre_code, '')}")
                sv[5] = max(sv[5], 0.85)
                if genre_code == "gBR":
                    sv[10] = max(sv[10], 0.85)
                if genre_code == "gKR":
                    sv[3] = max(sv[3], 0.80)
                subj, take = s5.extract_take_identity("AIST++", m.filename)
                recs.append(TakeAuxRecord(
                    "AIST++", subj, take,
                    X.astype(np.float16), Y.astype(np.float16),
                    aux.astype(np.float16), conf.astype(np.float16),
                    np.broadcast_to(sv[None, :], (len(X), STYLE_DIM)).copy().astype(np.float16),
                ))
                ok += 1
            except Exception:
                skip += 1
    print(f"[AIST++] {ok} OK / {skip} skip | frames={sum(len(r.X) for r in recs):,}", flush=True)
    return recs, ok


def parse_beat2_all_aux(
    beat_dir: Path,
    body_cap: int = 300,
    *,
    style_coverage_out: dict[str, Any] | None = None,
) -> tuple[list[TakeAuxRecord], int]:
    validate_heap1_dataset("BEAT2")
    recs: list[TakeAuxRecord] = []
    ok = fail = clips_with_style = 0
    detected_keys: set[str] = set()
    sample_keys: set[str] = set()
    for p in sorted(beat_dir.glob("*.npz")):
        try:
            with np.load(p, allow_pickle=True) as d:
                keys_here = list(getattr(d, "files", ()))
                if len(sample_keys) < 32:
                    sample_keys.update(keys_here)
                meta_hits = [k for k in keys_here if k.lower() in s5.BEAT2_STYLE_META_KEYS]
                if meta_hits:
                    clips_with_style += 1
                    detected_keys.update(meta_hits)
                poses = d["poses"].astype(np.float32)
                trans = d["trans"].astype(np.float32)
        except Exception:
            fail += 1
            continue
        t_raw = min(poses.shape[0], trans.shape[0])
        if t_raw < 4 or poses.shape[1] < 66:
            fail += 1
            continue
        bi = np.arange(0, min(t_raw, body_cap))
        X, Y, aux, conf = smpl_poses_to_instinct_aux(poses[bi, :66], trans[bi])
        if np.isfinite(X).all() and np.isfinite(Y).all() and np.isfinite(aux).all():
            subj, take = s5.extract_take_identity("BEAT2", p.name)
            recs.append(TakeAuxRecord(
                "BEAT2", subj, take,
                X.astype(np.float16), Y.astype(np.float16),
                aux.astype(np.float16), conf.astype(np.float16),
                np.zeros((len(X), STYLE_DIM), dtype=np.float16),
            ))
            ok += 1
        else:
            fail += 1
    cov = s5.summarize_beat2_style_coverage(ok, clips_with_style, detected_keys, sample_keys)
    cov["clips_failed"] = fail
    if style_coverage_out is not None:
        style_coverage_out.update(cov)
    print(f"[BEAT2] {ok} body takes / {fail} skip | frames={sum(len(r.X) for r in recs):,}", flush=True)
    return recs, ok


# ---------------------------------------------------------------------------
# Single-Pass Fused PyTorch Model + Dual Export
# ---------------------------------------------------------------------------


def build_phase_contact_qat_classes(torch_mod: Any):
    """Build [18 -> H -> H -> 136] single-pass FiLM QAT student reusing Suite 5 layers."""
    QuantLinear, _, ModelEMA = s5.build_film_qat_classes(torch_mod)
    nn = torch_mod.nn
    F = torch_mod.nn.functional

    class PhaseContactFilmQATNet(nn.Module):
        def __init__(self, hidden: int = MASTER_HIDDEN, clip_pct: float = 0.995):
            super().__init__()
            self.hidden = hidden
            self.clip_pct = clip_pct
            self.fc1 = QuantLinear(INSTINCT_IN, hidden, clip_pct=clip_pct)
            self.fc2 = QuantLinear(hidden, hidden, clip_pct=clip_pct)
            # Single-pass fused output head: 132 pose + 4 aux (padded to 144 in Metal 4 tiles).
            self.fc3 = QuantLinear(hidden, INSTINCT_FUSED_OUT, clip_pct=clip_pct)
            self.p1 = nn.Parameter(torch_mod.randn(STYLE_RANK, STYLE_DIM) * 0.08)
            self.g1 = nn.Parameter(torch_mod.zeros(STYLE_RANK, hidden))
            self.b1 = nn.Parameter(torch_mod.zeros(STYLE_RANK, hidden))
            self.p2 = nn.Parameter(torch_mod.randn(STYLE_RANK, STYLE_DIM) * 0.08)
            self.g2 = nn.Parameter(torch_mod.zeros(STYLE_RANK, hidden))
            self.b2 = nn.Parameter(torch_mod.zeros(STYLE_RANK, hidden))

        def set_qat(self, enabled: bool) -> None:
            self.fc1.qat_enabled = enabled
            self.fc2.qat_enabled = enabled
            self.fc3.qat_enabled = enabled

        def apply_percentile_clip_(self) -> dict[str, float]:
            return {
                "fc1": self.fc1.apply_clip_(),
                "fc2": self.fc2.apply_clip_(),
                "fc3": self.fc3.apply_clip_(),
            }

        def forward(self, x: Any, s: Any = None) -> Any:
            h = self.fc1(x)
            if s is not None:
                z = s @ self.p1.t()
                h = h * (1.0 + z @ self.g1) + (z @ self.b1)
            h = F.silu(h)
            h = self.fc2(h)
            if s is not None:
                z = s @ self.p2.t()
                h = h * (1.0 + z @ self.g2) + (z @ self.b2)
            return self.fc3(F.silu(h))

    return PhaseContactFilmQATNet, ModelEMA


def evaluate_aux_metrics_np(
    x_norm_val: Any,
    aux_val: Any,
    conf_val: Any,
    layers_f32: list[tuple[Any, Any]],
    adapters_f32: list[tuple[Any, Any, Any]],
    max_samples: int = 4096,
    val_sources: Any = None,
    val_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Measure phase angle error and foot-contact accuracy/F1 on the fused 136-dim head."""
    if val_indices is None:
        val_indices, cov = s5.build_stratified_val_indices(len(x_norm_val), val_sources, max_samples=max_samples)
    else:
        cov = None
    idx_arr = np.asarray(val_indices, dtype=np.int64)
    n = int(len(idx_arr))
    xs = np.asarray(x_norm_val[idx_arr], dtype=np.float32)
    at = np.asarray(aux_val[idx_arr], dtype=np.float32)
    cf = np.asarray(conf_val[idx_arr], dtype=np.float32)
    sb = np.zeros((n, STYLE_DIM), dtype=np.float32)
    pred = s5.forward_film_np(xs, sb, layers_f32, adapters_f32)[:, INSTINCT_POSE_OUT:]

    p_sc = pred[:, :2]
    p_norm = np.linalg.norm(p_sc, axis=-1)
    p_unit = p_sc / np.maximum(p_norm[:, None], 1e-6)
    cos_sim = np.clip(np.sum(p_unit * at[:, :2], axis=-1), -1.0, 1.0)
    phase_deg = np.degrees(np.arccos(cos_sim))
    active = cf > 0.25
    phase_mean_deg = float(np.mean(phase_deg[active])) if np.any(active) else 0.0

    c_prob = 1.0 / (1.0 + np.exp(-np.clip(pred[:, 2:4], -40.0, 40.0)))
    c_hat = (c_prob >= 0.5).astype(np.float32)
    c_tgt = (at[:, 2:4] >= 0.5).astype(np.float32)
    acc = float(np.mean(c_hat == c_tgt))
    tp = float(np.sum((c_hat == 1.0) & (c_tgt == 1.0)))
    fp = float(np.sum((c_hat == 1.0) & (c_tgt == 0.0)))
    fn = float(np.sum((c_hat == 0.0) & (c_tgt == 1.0)))
    f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-6)
    out = {
        "n_samples": n,
        "phase_active_frames": int(np.sum(active)),
        "phase_mean_deg": round(phase_mean_deg, 4),
        "phase_raw_norm_mean": round(float(np.mean(p_norm)), 4),
        "contact_accuracy": round(acc, 4),
        "contact_f1": round(f1, 4),
    }
    if cov is not None:
        out["n_sources_covered"] = cov["n_sources_covered"]
        out["source_counts"] = cov["source_counts"]
    return out


def export_dual_fpinst04_and_fpinst03(
    out_dir: Path,
    stem: str,
    sizes_fused: list[int],
    mean_np: Any,
    scale_np: Any,
    layers_fused_f32: list[tuple[Any, Any]],
    adapters_f32: list[tuple[Any, Any, Any]],
    xva_norm_np: Any,
    yva_pose_np: Any,
    ava_np: Any,
    cva_np: Any,
    report: dict[str, Any],
    sources_prefix: str,
    write_fpinst01: bool = True,
    clip_pct: float | None = 0.995,
    val_sources: Any = None,
    max_eval_samples: int = 4096,
) -> tuple[Path, Path, Path, Path | None]:
    """Export FPINST04 (136-dim fused) + backward-compatible FPINST03 (132-dim pose) + JSON report.

    Applies percentile clipping (`clip_pct`, default `0.995`) once as the single export
    authority so stored weights, `row_i8_stats`, and `i8_qat_vs_f32` metrics stay exact.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pose_sizes = list(sizes_fused[:-1]) + [INSTINCT_POSE_OUT]

    if val_sources is None and isinstance(report.get("split"), dict) and report["split"].get("val_spans"):
        val_sources = s5.expand_val_spans_labels(report["split"]["val_spans"], len(xva_norm_np))
    val_idx, val_cov = s5.build_stratified_val_indices(
        len(xva_norm_np), val_sources, max_samples=max_eval_samples,
    )
    print(
        f"[VAL-EVAL] strategy={val_cov['strategy']} n_samples={val_cov['n_samples']}/{val_cov['n_total']} "
        f"n_sources_covered={val_cov['n_sources_covered']}/{val_cov['n_sources_total']} "
        f"counts={val_cov['source_counts']}",
        flush=True,
    )

    row_i8_stats_pairs: list[tuple[list[float], list[float]]] = []
    quant_summary: dict[str, Any] = {}
    layers_fused_eff: list[tuple[Any, Any]] = []
    for li, (w, b) in enumerate(layers_fused_f32):
        r_sc, r_cl, st = compute_row_i8_stats(w, clip_pct=clip_pct)
        row_i8_stats_pairs.append((r_sc, r_cl))
        quant_summary[f"fc{li + 1}"] = st
        if np is not None:
            lims = np.asarray(r_cl, dtype=np.float32)[:, None]
            wc = np.clip(np.asarray(w, dtype=np.float32), -lims, lims)
            layers_fused_eff.append((wc, np.asarray(b, dtype=np.float32)))
        else:
            wc = [
                [max(-lim, min(lim, float(v))) for v in row]
                for row, lim in zip(w, r_cl)
            ]
            layers_fused_eff.append((wc, list(b)))

    layers_pose_f32 = slice_fused_layers_to_pose(layers_fused_eff)

    # Weights in `layers_fused_eff` are already clipped to `clip_pct`; pass `None` here
    # so evaluation measures the exact stored weights without double-clipping rows.
    preset_metrics, _ = s5.evaluate_preset_precision_matrix_np(
        xva_norm_np, yva_pose_np, layers_pose_f32, adapters_f32, clip_pct=None, val_indices=val_idx,
    )
    aux_metrics = evaluate_aux_metrics_np(
        xva_norm_np, ava_np, cva_np, layers_fused_eff, adapters_f32, val_indices=val_idx,
    )
    aux_metrics["n_sources_covered"] = val_cov["n_sources_covered"]
    aux_metrics["source_counts"] = val_cov["source_counts"]

    compact_summary = {
        p: {
            "i8_vs_f32_max": m["i8_qat_vs_f32"]["max_deg"],
            "i8_vs_fp16_max": m["i8_qat_vs_fp16"]["max_deg"],
        }
        for p, m in preset_metrics.items()
    }
    eff_clip_meta = clip_pct if clip_pct is not None else report.get("clip_pct")
    sources = (
        f"{sources_prefix} | fused=136(132+4,m4pad={METAL4_PADDED_OUT}) "
        f"| qat_clip={eff_clip_meta} | preset_err={json.dumps(compact_summary, separators=(',', ':'))}"
    )
    if len(sources.encode("utf-8")) > FPINST04_MAX_SOURCES_BYTES:
        sources = sources_prefix

    meta = build_fpinst04_metadata(
        clip_pct=eff_clip_meta,
        extra={
            "aux_metrics": aux_metrics,
            "quant_summary": quant_summary,
            "split_mode": report.get("split", {}).get("mode", "unknown"),
        },
    )
    f4_bytes = pack_fpinst04(
        sizes_fused, mean_np, scale_np, layers_fused_eff, adapters_f32,
        sources, metadata=meta, row_i8_stats=row_i8_stats_pairs,
    )
    unpack_fpinst04(f4_bytes, decode_tensors=False)
    f4_path = out_dir / f"{stem}.fpinst04"
    f4_path.write_bytes(f4_bytes)

    f3_bytes = slice_fpinst04_bytes_to_fpinst03(f4_bytes)
    f3_path = out_dir / f"{stem}.fpinst03"
    f3_path.write_bytes(f3_bytes)

    f1_path: Path | None = None
    f1_sha = None
    f1_bytes_len = 0
    if write_fpinst01:
        f1_bytes = s5.pack_fpinst01(pose_sizes, mean_np, scale_np, layers_pose_f32, sources)
        f1_path = out_dir / f"{stem}.bin"
        f1_path.write_bytes(f1_bytes)
        f1_bytes_len = len(f1_bytes)
        f1_sha = s5.sha256_bytes(f1_bytes)

    report.update({
        "fpinst04_path": str(f4_path),
        "fpinst04_bytes": len(f4_bytes),
        "fpinst04_sha256": s5.sha256_bytes(f4_bytes),
        "fpinst03_path": str(f3_path),
        "fpinst03_bytes": len(f3_bytes),
        "fpinst03_sha256": s5.sha256_bytes(f3_bytes),
        "fpinst01_bytes": f1_bytes_len,
        "fpinst01_sha256": f1_sha,
        "aux_metrics": aux_metrics,
        "val_eval_coverage": val_cov,
        "quant_weight_stats_fused": quant_summary,
        "preset_precision_errors_deg": preset_metrics,
        "worst_i8_vs_f32_max_deg": round(max(m["i8_qat_vs_f32"]["max_deg"] for m in preset_metrics.values()), 4),
        "worst_i8_vs_fp16_max_deg": round(max(m["i8_qat_vs_fp16"]["max_deg"] for m in preset_metrics.values()), 4),
    })
    rep_path = out_dir / f"{stem}_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return f4_path, f3_path, rep_path, f1_path


# ---------------------------------------------------------------------------
# Fast stdlib-only (+ optional numpy/torch) self-test (--dry-run-unit-test)
# ---------------------------------------------------------------------------


def _synthetic_walk_sequence(n_frames: int = 120, fps: float = TARGET_FPS, freq_hz: float = 1.0):
    """Build deterministic bipedal walking foot + hip trajectories for self-testing."""
    eye3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    la, lt, ra, rt, hp, hr = [], [], [], [], [], []
    gt_left_c, gt_right_c = [], []
    # Keep foot planted during [0, pi) and swinging forward during [pi, 2*pi).
    left_z = 0.0
    right_z = 0.30
    stride_step = 0.60
    dt = 1.0 / fps
    for i in range(n_frames):
        t = i * dt
        ph = (2.0 * math.pi * freq_hz * t) % (2.0 * math.pi)
        # Left leg stance: [0, pi); Right leg stance: [pi, 2*pi).
        if ph < math.pi:
            l_stance, r_stance = 1.0, 0.0
            l_y = 0.0
            u_r = (ph / math.pi)
            r_y = 0.14 * math.sin(math.pi * u_r)
            l_z_cur = left_z
            r_z_cur = right_z - 0.30 + stride_step * u_r
            if i + 1 < n_frames and ((2.0 * math.pi * freq_hz * (t + dt)) % (2.0 * math.pi)) >= math.pi:
                right_z = r_z_cur
        else:
            l_stance, r_stance = 0.0, 1.0
            u_l = ((ph - math.pi) / math.pi)
            l_y = 0.14 * math.sin(math.pi * u_l)
            r_y = 0.0
            l_z_cur = left_z + stride_step * u_l
            r_z_cur = right_z
            if i + 1 < n_frames and ((2.0 * math.pi * freq_hz * (t + dt)) % (2.0 * math.pi)) < math.pi:
                left_z = l_z_cur
        hip_z = 0.5 * (l_z_cur + r_z_cur)
        la.append((0.10, l_y + 0.02, l_z_cur))
        lt.append((0.10, l_y, l_z_cur + 0.12))
        ra.append((-0.10, r_y + 0.02, r_z_cur))
        rt.append((-0.10, r_y, r_z_cur + 0.12))
        hp.append((0.0, 0.90, hip_z))
        hr.append(eye3)
        gt_left_c.append(l_stance)
        gt_right_c.append(r_stance)
    return la, lt, ra, rt, hp, hr, gt_left_c, gt_right_c


def _assert_raises(exc_type: type[Exception], fn: Any, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} for {label}")


def run_dry_run_unit_test(clip_pct: float = 0.995, hidden: int = 32) -> int:
    t0 = time.time()
    rng = random.Random(SEED)
    print(f"[dry-run] PhaseFlow+Contact+Pose student tests (clip_pct={clip_pct}, numpy={np is not None})", flush=True)

    # 1. Synthetic leg-swing contact + phase extractor (pure stdlib).
    la, lt, ra, rt, hp, hr, gt_lc, gt_rc = _synthetic_walk_sequence(n_frames=120, fps=30.0, freq_hz=1.0)
    aux, conf = extract_phase_and_contact_py(la, lt, ra, rt, hp, hr, fps=30.0, leg_len=0.84)
    assert len(aux) == 120 and len(conf) == 120
    norms = [math.hypot(a[0], a[1]) for a in aux]
    assert max(abs(nm - 1.0) for nm in norms) < 1e-5, f"Phase unit-circle drift: {max(norms)}"
    correct_l = sum(1 for a, g in zip(aux, gt_lc) if a[2] == g)
    correct_r = sum(1 for a, g in zip(aux, gt_rc) if a[3] == g)
    acc_l, acc_r = correct_l / len(aux), correct_r / len(aux)
    assert acc_l >= 0.85 and acc_r >= 0.85, f"Contact mismatch: acc_l={acc_l:.3f}, acc_r={acc_r:.3f}"
    # Verify phase spans multiple quadrants (monotonic progression, no collapse).
    angles = [math.atan2(a[0], a[1]) for a in aux[10:110]]
    assert min(angles) < -1.5 and max(angles) > 1.5, "Phase failed to traverse unit circle"
    # Verify L<->R sagittal mirror symmetry: (sin, cos) negates, contacts swap.
    la_m = [(-x, y, z) for x, y, z in ra]
    lt_m = [(-x, y, z) for x, y, z in rt]
    ra_m = [(-x, y, z) for x, y, z in la]
    rt_m = [(-x, y, z) for x, y, z in lt]
    aux_m, _ = extract_phase_and_contact_py(la_m, lt_m, ra_m, rt_m, hp, hr, fps=30.0, leg_len=0.84)
    max_sym_err = max(
        max(abs(am[0] + a[0]), abs(am[1] + a[1]), abs(am[2] - a[3]), abs(am[3] - a[2]))
        for a, am in zip(aux, aux_m)
    )
    assert max_sym_err < 1e-5, f"Mirror phase/contact symmetry violation: {max_sym_err}"
    # Verify forward vs reversed traversal invariance for stateless FPINST04 pose inputs.
    aux_rev, conf_rev = extract_phase_and_contact_py(
        la[::-1], lt[::-1], ra[::-1], rt[::-1], hp[::-1], hr[::-1], fps=30.0, leg_len=0.84,
    )
    max_rev_err = max(
        max(
            abs(ar[0] - af[0]), abs(ar[1] - af[1]),
            abs(ar[2] - af[2]), abs(ar[3] - af[3]),
            abs(cr - cf),
        )
        for af, ar, cf, cr in zip(aux, aux_rev[::-1], conf, conf_rev[::-1])
    )
    assert max_rev_err < 1e-5, f"Reversal invariance violated under pose_clearance: {max_rev_err}"
    # Confirm legacy opt-in angle_velocity flips cos sign on the same pose when reversed.
    aux_av_fwd, conf_av_fwd = extract_phase_and_contact_py(
        la, lt, ra, rt, hp, hr, fps=30.0, leg_len=0.84, phase_method="angle_velocity",
    )
    aux_av_rev, _ = extract_phase_and_contact_py(
        la[::-1], lt[::-1], ra[::-1], rt[::-1], hp[::-1], hr[::-1],
        fps=30.0, leg_len=0.84, phase_method="angle_velocity",
    )
    mid_idx = min(range(10, 110), key=lambda k: abs(aux_av_fwd[k][0]))
    assert conf_av_fwd[mid_idx] > 0.9 and aux_av_fwd[mid_idx][1] * aux_av_rev[::-1][mid_idx][1] < -0.9
    # Flat 1D sliding (zero vertical clearance) must deactivate cleanly instead of lying.
    la_flat = [(x, 0.02, z) for x, _, z in la]
    lt_flat = [(x, 0.0, z) for x, _, z in lt]
    ra_flat = [(x, 0.02, z) for x, _, z in ra]
    rt_flat = [(x, 0.0, z) for x, _, z in rt]
    aux_flat, conf_flat = extract_phase_and_contact_py(la_flat, lt_flat, ra_flat, rt_flat, hp, hr, fps=30.0, leg_len=0.84)
    assert all(a[0] == 0.0 and a[1] == 1.0 and c == 0.0 for a, c in zip(aux_flat, conf_flat))
    # Idle / standing sequence -> finite unit norm (0, 1) and zero confidence.
    n_idle = 16
    aux_idle, conf_idle = extract_phase_and_contact_py(
        [(0.1, 0.02, 0.0)] * n_idle, [(0.1, 0.0, 0.12)] * n_idle,
        [(-0.1, 0.02, 0.0)] * n_idle, [(-0.1, 0.0, 0.12)] * n_idle,
        [(0.0, 0.9, 0.0)] * n_idle, [hr[0]] * n_idle, fps=30.0, leg_len=0.84,
    )
    assert all(a[0] == 0.0 and a[1] == 1.0 and c == 0.0 for a, c in zip(aux_idle, conf_idle))
    print(
        f"[PASS] contact+phase extractor (acc_L={acc_l:.3f}, acc_R={acc_r:.3f}, "
        f"max|r-1|={max(abs(nm - 1.0) for nm in norms):.2e}, mirror_err={max_sym_err:.2e}, "
        f"rev_err={max_rev_err:.2e})",
        flush=True,
    )

    # 2. Whole-subject holdout zero-leakage split + Heap-1 commercial-safe allowlist.
    for good_ds in ("100STYLE", "CMU", "BEAT2", "ACCAD", "g1-moves", "AIST++"):
        validate_heap1_dataset(good_ds)
    for bad_ds in ("CORE4D", "LaFAN1", "SFU", "InterHuman", "TRUMANS", "HUMOTO", "S-Lab", "bluray_rip", "celebrity_scrape"):
        _assert_raises(ValueError, lambda d=bad_ds: validate_heap1_dataset(d), f"allowlist({bad_ds})")
    keys = [
        ("100STYLE", f"Style{s:02d}", f"Style{s:02d}_T{t}") for s in range(16) for t in range(3)
    ] + [
        ("CMU", f"{s:02d}", f"{s:02d}_{t:02d}") for s in range(1, 13) for t in range(3)
    ] + [
        ("AIST++", f"d{d:02d}", f"gBR_sBM_cAll_d{d:02d}_mBR0_ch0{c}") for d in range(1, 11) for c in range(2)
    ]
    sp_a = {k: s5.assign_split_key(*k, val_subject_frac=0.2, val_take_frac=0.1, seed=SEED) for k in keys}
    sp_b = {k: s5.assign_split_key(*k, val_subject_frac=0.2, val_take_frac=0.1, seed=SEED) for k in keys}
    assert sp_a == sp_b, "Split assignment not deterministic"
    held_subjs = {(k[0], k[1]) for k, (_, rs) in sp_a.items() if rs == "subject_holdout"}
    train_subjs = {(k[0], k[1]) for k, (sp, _) in sp_a.items() if sp == "train"}
    val_takes = {k for k, (sp, _) in sp_a.items() if sp == "val"}
    train_takes = {k for k, (sp, _) in sp_a.items() if sp == "train"}
    assert held_subjs and train_subjs and held_subjs.isdisjoint(train_subjs)
    assert val_takes.isdisjoint(train_takes)
    print(f"[PASS] Heap-1 allowlist + whole-subject holdout (held_subjs={len(held_subjs)}, train_subjs={len(train_subjs)})", flush=True)

    # 3. FPINST04 (136-dim) & backward-compatible FPINST03 (132-dim) binary round-trip.
    sizes_fused = [INSTINCT_IN, hidden, hidden, INSTINCT_FUSED_OUT]
    mean_py = [rng.gauss(0.0, 0.1) for _ in range(INSTINCT_IN)]
    scale_py = [1.0 + abs(rng.gauss(0.0, 0.1)) for _ in range(INSTINCT_IN)]
    layers_py = [
        ([[rng.gauss(0.0, 0.08) for _ in range(li)] for _ in range(lo)], [rng.gauss(0.0, 0.02) for _ in range(lo)])
        for li, lo in zip(sizes_fused[:-1], sizes_fused[1:])
    ]
    layers_py[0][0][0][0] = 42.0  # Inject outlier spike to confirm per-row clip stats catch it.
    adapters_py = [
        (
            [[rng.gauss(0.0, 0.05) for _ in range(STYLE_DIM)] for _ in range(STYLE_RANK)],
            [[rng.gauss(0.0, 0.01) for _ in range(h)] for _ in range(STYLE_RANK)],
            [[rng.gauss(0.0, 0.01) for _ in range(h)] for _ in range(STYLE_RANK)],
        )
        for h in sizes_fused[1:-1]
    ]
    stats_py = []
    for w, _ in layers_py:
        r_sc, r_cl, st = compute_row_i8_stats(w, clip_pct=clip_pct)
        stats_py.append((r_sc, r_cl))
    assert stats_py[0][1][0] < 1.0, f"Per-row clip limit failed to suppress spike: {stats_py[0][1][0]}"

    meta_in = build_fpinst04_metadata(clip_pct=clip_pct, extra={"dry_run": True})
    src_tag = "dry-run-unit-test: single-pass phase+contact+pose student"
    f4_bytes = pack_fpinst04(
        sizes_fused, mean_py, scale_py, layers_py, adapters_py,
        src_tag, metadata=meta_in, row_i8_stats=stats_py,
    )
    assert f4_bytes[:8] == b"FPINST04"
    f4_parsed = unpack_fpinst04(f4_bytes, decode_tensors=True)
    assert f4_parsed["sizes"] == sizes_fused
    assert f4_parsed["pose_out_dim"] == 132 and f4_parsed["aux_out_dim"] == 4
    assert f4_parsed["tile_pad_out_dim"] == 144
    assert f4_parsed["metadata"]["phase_contact_aux"] is True
    assert f4_parsed["metadata"]["phase_method"] == "pose_clearance"
    assert f4_parsed["has_row_i8_stats"] is True
    assert f4_parsed["sources"] == src_tag
    assert abs(f4_parsed["layers"][2][1][135] - layers_py[2][1][135]) < 1e-6
    assert abs(f4_parsed["row_i8_stats"][0][0][0] - stats_py[0][0][0]) < 1e-6

    f3_bytes = slice_fpinst04_bytes_to_fpinst03(f4_bytes)
    assert f3_bytes[:8] == b"FPINST03"
    f3_meta = s5.unpack_fpinst03_summary(f3_bytes)
    assert f3_meta["sizes"] == [INSTINCT_IN, hidden, hidden, 132]
    assert f3_meta["style_rank"] == STYLE_RANK and f3_meta["style_dim"] == STYLE_DIM
    # Confirm exact truncated fc3 weight/bias parity inside raw FPINST03 payload.
    f3_direct = s5.pack_fpinst03(
        [INSTINCT_IN, hidden, hidden, 132], mean_py, scale_py,
        slice_fused_layers_to_pose(layers_py), adapters_py, src_tag,
    )
    assert f3_bytes == f3_direct, "FPINST04 -> FPINST03 slice mismatch vs direct pack!"

    # Negative validation guards on FPINST04 parser.
    _assert_raises(ValueError, lambda: unpack_fpinst04(b"FPINST03" + f4_bytes[8:]), "bad magic")
    _assert_raises(ValueError, lambda: unpack_fpinst04(f4_bytes[:-5]), "truncated buffer")
    _assert_raises(ValueError, lambda: unpack_fpinst04(f4_bytes + b"\x00"), "trailing byte")
    bad_mean = list(mean_py); bad_mean[0] = float("nan")
    _assert_raises(
        ValueError,
        lambda: pack_fpinst04(sizes_fused, bad_mean, scale_py, layers_py, adapters_py, src_tag),
        "NaN rejection",
    )
    print(f"[PASS] FPINST04/FPINST03 round-trip+slice (fpinst04={len(f4_bytes)} B, fpinst03={len(f3_bytes)} B)", flush=True)

    # 4. sm_75 (Tesla T4) vs sm_80+ precision guard mock.
    class _MockCuda:
        def __init__(self, cc: tuple[int, int], bf16_ok: bool):
            self._cc = cc
            self._bf16 = bf16_ok
        def get_device_capability(self, idx: int) -> tuple[int, int]:
            assert idx == 0
            return self._cc
        def is_bf16_supported(self) -> bool:
            return self._bf16

    class _MockTorch:
        float32 = "f32"
        float16 = "f16"
        bfloat16 = "bf16"
        def __init__(self, cc: tuple[int, int], bf16_ok: bool):
            self.cuda = _MockCuda(cc, bf16_ok)

    assert s5.select_amp_config(_MockTorch((7, 5), True), "cuda") == ("f16", True, (7, 5))
    assert s5.select_amp_config(_MockTorch((8, 0), True), "cuda") == ("bf16", False, (8, 0))
    assert s5.select_amp_config(_MockTorch((8, 9), False), "cuda") == ("f16", True, (8, 9))
    assert s5.select_amp_config(_MockTorch((7, 5), False), "cpu") == ("f32", False, (0, 0))
    print("[PASS] sm_75 precision guard (T4->fp16+GradScaler, A100->bf16, CPU->f32)", flush=True)

    # 4b. Stratified multi-corpus val sampling, checkpoint save/resume, & fail-loud corpus guard.
    import pickle
    mock_labels = ["100STYLE"] * 800 + ["BEAT2"] * 400 + ["AIST++"] * 20
    assert set(mock_labels[:60]) == {"100STYLE"}
    s_idx, s_cov = s5.build_stratified_val_indices(len(mock_labels), mock_labels, max_samples=60)
    assert len(s_idx) == 60 and s_cov["n_sources_covered"] == 3
    assert s_cov["source_counts"] == {"100STYLE": 20, "AIST++": 20, "BEAT2": 20}
    with tempfile.TemporaryDirectory(prefix="instinct_fp04_ckpt_") as ctd:
        cp = Path(ctd) / "student_latest_state.pt"
        bp = Path(ctd) / "student_best_state.pt"
        s5.atomic_save_checkpoint(
            bp,
            {"epoch": 1, "state_dict": {"fc3": [1.0]}, "best_val_loss": 0.55, "best_epoch": 1},
            save_fn=lambda obj, p: p.write_bytes(pickle.dumps(obj)),
        )
        s5.atomic_save_checkpoint(
            cp,
            {"epoch": 1, "state_dict": {"fc3": [1.0]}, "optimizer_state": {"step": 1}, "best_val_loss": 0.55, "best_epoch": 1},
            save_fn=lambda obj, p: p.write_bytes(pickle.dumps(obj)),
        )
        loaded = s5.load_checkpoint_for_resume(cp, load_fn=lambda p: pickle.loads(p.read_bytes()))
        assert int(loaded["epoch"]) + 1 == 2 and abs(float(loaded["best_val_loss"]) - 0.55) < 1e-9
        assert not cp.with_name(cp.name + ".tmp").exists()
        s5.atomic_save_checkpoint(
            cp,
            {"epoch": 2, "state_dict": {"fc3": [2.0]}, "optimizer_state": {"step": 2}, "best_val_loss": 0.41, "best_epoch": 2},
            save_fn=lambda obj, p: p.write_bytes(pickle.dumps(obj)),
        )
        loaded2 = s5.load_checkpoint_for_resume(cp, load_fn=lambda p: pickle.loads(p.read_bytes()))
        assert loaded2["epoch"] == 2 and abs(float(loaded2["best_val_loss"]) - 0.41) < 1e-9
    _assert_raises(
        RuntimeError,
        lambda: s5.validate_corpus_manifest({"100STYLE": {"takes": 0, "frames": 0}, "CMU": {"takes": 0, "frames": 0}}),
        "empty total frames",
    )
    _assert_raises(
        RuntimeError,
        lambda: s5.validate_corpus_manifest({"100STYLE": {"takes": 0, "frames": 0}, "CMU": {"takes": 3, "frames": 300}}),
        "missing required corpus",
    )
    beat_cov = s5.summarize_beat2_style_coverage(5, 0, set(), {"poses", "trans"})
    assert beat_cov["has_real_style_labels"] is False
    # G3/G4 checks: QAT-gated best tracker + resume fallback + norm-stat mismatch guard.
    tracker = s5.BestCheckpointTracker()
    assert tracker.update(1, 0.10, qat_active=False) == (True, False)
    assert tracker.update(2, 0.15, qat_active=True) == (True, True)
    assert tracker.best_epoch == 2 and tracker.best_qat_active is True and abs(tracker.best_val_loss - 0.15) < 1e-9
    assert tracker.best_fp32_epoch == 1 and abs(tracker.best_fp32_val_loss - 0.10) < 1e-9
    with tempfile.TemporaryDirectory(prefix="instinct_fp04_g4_") as gtd:
        prev = Path(gtd) / "prev"
        prev.mkdir()
        sib = prev / "stu_best_state.pt"
        sib.write_bytes(b"ok")
        assert s5.resolve_best_checkpoint_path(Path(gtd) / "cur" / "stu_best_state.pt", prev / "stu_latest_state.pt") == sib
        assert s5.resolve_best_checkpoint_path(Path(gtd) / "cur" / "nope_best.pt", prev / "stu_latest_state.pt") is None
    _assert_raises(
        RuntimeError,
        lambda: s5.verify_resume_norm_stats_values([0.0, 1.0], [1.0, 1.0], {"mean": [0.0, 1.0], "scale": [1.0, 2.0]}),
        "resume scale mismatch",
    )
    print(f"[PASS] stratified val ({s_cov['n_sources_covered']}/3 corpora) + checkpoint ep1->ep2 + QAT-gated best + fail-loud corpus/BEAT2/norm guards", flush=True)

    # 5. Optional NumPy / PyTorch checks when installed.
    mode = "stdlib"
    if np is not None:
        mode = "numpy"
        la_np = np.asarray(la, dtype=np.float32)
        lt_np = np.asarray(lt, dtype=np.float32)
        ra_np = np.asarray(ra, dtype=np.float32)
        rt_np = np.asarray(rt, dtype=np.float32)
        hp_np = np.asarray(hp, dtype=np.float32)
        hr_np = np.asarray(hr, dtype=np.float32)
        aux_np, conf_np = extract_phase_and_contact_np(la_np, lt_np, ra_np, rt_np, hp_np, hr_np, fps=30.0)
        assert aux_np.shape == (120, 4) and np.allclose(np.hypot(aux_np[:, 0], aux_np[:, 1]), 1.0, atol=1e-5)
        aux_np_rev, conf_np_rev = extract_phase_and_contact_np(
            la_np[::-1], lt_np[::-1], ra_np[::-1], rt_np[::-1], hp_np[::-1], hr_np[::-1], fps=30.0,
        )
        np_rev_err = float(np.max(np.abs(aux_np_rev[::-1] - aux_np)))
        np_conf_rev_err = float(np.max(np.abs(conf_np_rev[::-1] - conf_np)))
        assert np_rev_err < 1e-5 and np_conf_rev_err < 1e-5, f"NumPy reversal mismatch: {np_rev_err}, {np_conf_rev_err}"
        np_py_err = float(np.max(np.abs(aux_np - np.asarray(aux, dtype=np.float32))))
        assert np_py_err < 1e-5, f"NumPy vs pure-Python pose_clearance mismatch: {np_py_err}"
        aux_h, _ = extract_phase_and_contact_np(
            la_np, lt_np, ra_np, rt_np, hp_np, hr_np, fps=30.0, phase_method="hilbert",
        )
        assert np.allclose(np.hypot(aux_h[:, 0], aux_h[:, 1]), 1.0, atol=1e-5)

        # Canonical rest Hips frame: upright rig stays identity; rotated rig (+X up) aligns to +Y spine-up.
        jm = {"Hips": 0, "Head": 1, "LeftFoot": 2, "RightFoot": 3}
        r_id, fx_id = canonicalize_hips_rest_frame(
            [-1, 0, 0, 0],
            np.array([[0.0, 0.0, 0.0], [0.0, 0.6, 0.0], [0.1, -0.9, 0.0], [-0.1, -0.9, 0.0]], dtype=np.float32),
            jm,
        )
        assert not fx_id and np.allclose(r_id, np.eye(3, dtype=np.float32))
        r_rot, fx_rot = canonicalize_hips_rest_frame(
            [-1, 0, 0, 0],
            np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [-0.9, 0.1, 0.0], [-0.9, -0.1, 0.0]], dtype=np.float32),
            jm,
        )
        assert fx_rot and np.allclose(np.linalg.det(r_rot), 1.0, atol=1e-5)
        assert np.allclose(r_rot[:, 1], np.array([1.0, 0.0, 0.0], dtype=np.float32), atol=1e-5)
        # Equivalent upright vs rotated-rest (+X up) rigs must produce identical canonical X and Y
        # (including 90-degree X-axis bend on a mapped non-Hips joint like Spine1).
        bvh_upright = (
            "HIERARCHY\n"
            "ROOT Hips\n{\n  OFFSET 0 0 0\n  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
            "  JOINT Spine1\n  {\n    OFFSET 0 0.2 0\n    CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "    JOINT Head\n    {\n      OFFSET 0 0.4 0\n      CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "      End Site\n      {\n        OFFSET 0 0.1 0\n      }\n    }\n"
            "    JOINT LeftArm\n    {\n      OFFSET 0.2 0.3 0\n      CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "      JOINT LeftHand\n      {\n        OFFSET 0.3 0 0\n        CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "        End Site\n        {\n          OFFSET 0.05 0 0\n        }\n      }\n    }\n"
            "    JOINT RightArm\n    {\n      OFFSET -0.2 0.3 0\n      CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "      JOINT RightHand\n      {\n        OFFSET -0.3 0 0\n        CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "        End Site\n        {\n          OFFSET -0.05 0 0\n        }\n      }\n    }\n"
            "  }\n"
            "  JOINT LeftLeg\n  {\n    OFFSET 0.1 0 0\n    CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "    JOINT LeftShin\n    {\n      OFFSET 0 -0.45 0\n      CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "      JOINT LeftFoot\n      {\n        OFFSET 0 -0.45 0\n        CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "        End Site\n        {\n          OFFSET 0 0 0.1\n        }\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  JOINT RightLeg\n  {\n    OFFSET -0.1 0 0\n    CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "    JOINT RightShin\n    {\n      OFFSET 0 -0.45 0\n      CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "      JOINT RightFoot\n      {\n        OFFSET 0 -0.45 0\n        CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "        End Site\n        {\n          OFFSET 0 0 0.1\n        }\n"
            "      }\n"
            "    }\n"
            "  }\n}\n"
            "MOTION\nFrames: 2\nFrame Time: 0.033333\n"
            "0 1 0 0 0 0  0 90 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0\n"
            "0 1 0 0 0 0  0 90 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0\n"
        )
        # Same physical skeleton with rest basis rotated by r_rot (columns: x=[0,1,0], y=[1,0,0], z=[0,0,-1]):
        # Hips Euler (Z=-90, X=0, Y=180) equals r_rot.T (= r_rot), putting Head at world +Y and
        # making Spine1 raw Y-rotation (0, 0, 90) identical to canonical X-rotation (0, 90, 0).
        bvh_rot = (
            "HIERARCHY\n"
            "ROOT Hips\n{\n  OFFSET 0 0 0\n  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
            "  JOINT Spine1\n  {\n    OFFSET 0.2 0 0\n    CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "    JOINT Head\n    {\n      OFFSET 0.4 0 0\n      CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "      End Site\n      {\n        OFFSET 0.1 0 0\n      }\n    }\n"
            "    JOINT LeftArm\n    {\n      OFFSET 0.3 0.2 0\n      CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "      JOINT LeftHand\n      {\n        OFFSET 0 0.3 0\n        CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "        End Site\n        {\n          OFFSET 0 0.05 0\n        }\n      }\n    }\n"
            "    JOINT RightArm\n    {\n      OFFSET 0.3 -0.2 0\n      CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "      JOINT RightHand\n      {\n        OFFSET 0 -0.3 0\n        CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "        End Site\n        {\n          OFFSET 0 -0.05 0\n        }\n      }\n    }\n"
            "  }\n"
            "  JOINT LeftLeg\n  {\n    OFFSET 0 0.1 0\n    CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "    JOINT LeftShin\n    {\n      OFFSET -0.45 0 0\n      CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "      JOINT LeftFoot\n      {\n        OFFSET -0.45 0 0\n        CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "        End Site\n        {\n          OFFSET 0 0 -0.1\n        }\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  JOINT RightLeg\n  {\n    OFFSET 0 -0.1 0\n    CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "    JOINT RightShin\n    {\n      OFFSET -0.45 0 0\n      CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "      JOINT RightFoot\n      {\n        OFFSET -0.45 0 0\n        CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "        End Site\n        {\n          OFFSET 0 0 -0.1\n        }\n"
            "      }\n"
            "    }\n"
            "  }\n}\n"
            "MOTION\nFrames: 2\nFrame Time: 0.033333\n"
            "0 1 0 -90 0 180  0 0 90  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0\n"
            "0 1 0 -90 0 180  0 0 90  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0\n"
        )
        res_up = bvh_item_to_xy_aux(bvh_upright, "CMU", cap=10, return_hips_fx=True)
        res_rt = bvh_item_to_xy_aux(bvh_rot, "ACCAD_M1", cap=10, return_hips_fx=True)
        assert res_up is not None and res_rt is not None
        x_up, _, _, _, fx_up = res_up
        x_rt, _, _, _, fx_rt = res_rt
        assert (not fx_up) and fx_rt, "upright must skip Hips canon; rotated rig must flag hips_fx=True"
        assert np.allclose(x_up, x_rt, atol=1e-4), f"canonical X mismatch: {np.max(np.abs(x_up - x_rt))}"

        nrng = np.random.default_rng(SEED)
        recs = []
        for s_idx in range(6):
            xs = nrng.normal(0.0, 0.5, size=(16, INSTINCT_IN)).astype(np.float32)
            ys = np.tile(np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32), (16, 22))
            sv = np.zeros((16, STYLE_DIM), dtype=np.float32)
            sv[:, s_idx % STYLE_DIM] = 0.85
            recs.append(TakeAuxRecord("CMU", f"{s_idx:02d}", f"{s_idx:02d}_01", xs, ys, aux_np[:16], conf_np[:16], sv))
        (xtr, ytr, atr, ctr, str_, _), (xva, yva, ava, cva, _, _), smeta = build_whole_subject_aux_splits(
            recs, val_subject_frac=0.25, val_take_frac=0.1, seed=SEED,
        )
        assert smeta["zero_take_overlap"] and smeta["zero_heldout_subject_overlap"]
        mean_np = np.asarray(mean_py, dtype=np.float32)
        scale_np = np.asarray(scale_py, dtype=np.float32)
        layers_np = [(np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)) for w, b in layers_py]
        adapters_np = [
            (np.asarray(p, dtype=np.float32), np.asarray(g, dtype=np.float32), np.asarray(b, dtype=np.float32))
            for p, g, b in adapters_py
        ]
        with tempfile.TemporaryDirectory(prefix="instinct_fp04_test_") as td:
            rep: dict[str, Any] = {"suite": "phase_contact_student_dry_run", "clip_pct": clip_pct, "split": smeta}
            f4p, f3p, rp, _ = export_dual_fpinst04_and_fpinst03(
                Path(td), "dry_run_s4", sizes_fused, mean_np, scale_np, layers_np, adapters_np,
                xva, yva, ava, cva, rep, "dry-run-np", clip_pct=clip_pct,
            )
            assert f4p.exists() and f3p.exists() and rp.exists()
            fc1_st = rep["quant_weight_stats_fused"]["fc1"]
            assert fc1_st["clipped_frac"] > 0.0, f"Export failed to apply clip_pct={clip_pct}: {fc1_st}"
            assert fc1_st["max_abs_after"] < 1.0, f"Export failed to clip outlier spike: {fc1_st}"
            exported_parsed = unpack_fpinst04(f4p.read_bytes(), decode_tensors=True)
            assert abs(exported_parsed["layers"][0][0][0][0]) < 1.0, "Stored FPINST04 weight still contains raw outlier spike!"
            assert exported_parsed["row_i8_stats"][0][1][0] < 1.0, "Stored row_i8_stats clip limit still unclipped!"
        print(f"[PASS] NumPy extractor (pose_clearance+hilbert, rev_err={np_rev_err:.2e}, py_err={np_py_err:.2e}) + split + dual export", flush=True)

    try:
        import torch
    except ImportError:
        print("[SKIP] torch not installed locally — PhaseContactFilmQATNet training loop ready for Colab GPU", flush=True)
    else:
        mode = f"{mode}+torch"
        PhaseContactFilmQATNet, ModelEMA = build_phase_contact_qat_classes(torch)
        torch.manual_seed(SEED)
        net = PhaseContactFilmQATNet(hidden=hidden, clip_pct=clip_pct)
        net.set_qat(True)
        ema = ModelEMA(net, decay=0.9)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        xt = torch.from_numpy(xtr[:32].astype(np.float32))
        yt = torch.from_numpy(ytr[:32].astype(np.float32))
        at = torch.from_numpy(atr[:32].astype(np.float32))
        st = torch.from_numpy(str_[:32].astype(np.float32))
        out_t = net(xt, st)
        assert tuple(out_t.shape) == (32, INSTINCT_FUSED_OUT)
        loss = (
            torch.nn.functional.mse_loss(out_t[:, :132], yt)
            + 0.15 * torch.nn.functional.mse_loss(out_t[:, 132:134], at[:, :2])
            + 0.15 * torch.nn.functional.binary_cross_entropy_with_logits(out_t[:, 134:136], at[:, 2:4])
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        net.apply_percentile_clip_()
        ema.update(net)
        print(f"[PASS] PyTorch PhaseContactFilmQATNet fused step (out={tuple(out_t.shape)}, loss={float(loss.item()):.5f})", flush=True)

    elapsed = time.time() - t0
    limit_s = 30.0 if "torch" in mode else 3.0
    assert elapsed < limit_s, f"Dry-run unit test took too long: {elapsed:.2f}s (limit={limit_s:.1f}s)"
    print(f"[DRY-RUN OK] mode={mode} elapsed={elapsed:.3f}s", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Main GPU Training Pipeline (Colab T4 / A100 / L4)
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Instinct FLOW Single-Pass PhaseFlow+Contact+Pose Student Trainer (FPINST04 + FPINST03)"
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/content/instinct_suite_work"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/instinct_out_phase_contact_student"))
    parser.add_argument("--stem", type=str, default="instinct_phase_contact_student_w16")
    parser.add_argument("--max-per-speaker", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--qat-start-epoch", type=int, default=20)
    parser.add_argument("--clip-pct", type=float, default=0.995)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--hidden", type=int, default=MASTER_HIDDEN)
    parser.add_argument("--phase-weight", type=float, default=0.15)
    parser.add_argument("--phase-unit-weight", type=float, default=0.05)
    parser.add_argument("--contact-weight", type=float, default=0.15)
    parser.add_argument("--val-subject-frac", type=float, default=0.08)
    parser.add_argument("--val-take-frac", type=float, default=0.04)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--val-every", type=int, default=1, help="Evaluate validation loss every N epochs (always evals ep 1, qat_start, final)")
    parser.add_argument("--resume", type=Path, default=None, help="Resume training from a saved *_latest_state.pt checkpoint")
    parser.add_argument("--allow-partial-corpora", action="store_true", help="Allow missing required corpora/BEAT2 below min_clips with warning banner")
    parser.add_argument("--dry-run-unit-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run_unit_test:
        return run_dry_run_unit_test(clip_pct=args.clip_pct)

    if np is None:
        raise RuntimeError("numpy is required for training (use --dry-run-unit-test for stdlib self-test)")
    import torch
    import torch.nn.functional as F

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0
    amp_dtype, use_scaler, cc = s5.select_amp_config(torch, device)
    bs_pairs = 8192 if vram_gb >= 35 else (4096 if vram_gb >= 18 else (2048 if device == "cuda" else 256))

    print(
        f"=== INSTINCT PHASE+CONTACT+POSE STUDENT (FPINST04) === device={device} gpu={gpu_name} cc={cc} "
        f"vram={vram_gb:.1f}GB amp={amp_dtype} scaler={use_scaler} fused_out={INSTINCT_FUSED_OUT} "
        f"(m4_pad={METAL4_PADDED_OUT}) clip_pct={args.clip_pct}",
        flush=True,
    )

    work: Path = args.work_dir
    out: Path = args.out_dir
    beat_dir, accad_dir, g1_dir, aist_dir = work / "beat2", work / "accad", work / "g1_moves", work / "aistpp"
    for d in (work, out, beat_dir, accad_dir, g1_dir, aist_dir):
        d.mkdir(parents=True, exist_ok=True)

    if args.val_every < 1:
        raise ValueError(f"--val-every must be >= 1, got {args.val_every}")

    f4_out = out / f"{args.stem}.fpinst04"
    f3_out = out / f"{args.stem}.fpinst03"
    rep_out = out / f"{args.stem}_report.json"
    if (not args.force) and (args.resume is None) and f4_out.exists() and f3_out.exists() and rep_out.exists():
        print(f"[cached] {f4_out} ({f4_out.stat().st_size / 1e6:.2f} MB)", flush=True)
        return 0

    # 1. Heap-1 Open Downloads (strict commercial-safe allowlist).
    style_zip = work / "100STYLE.zip"
    cmu_zip = work / "cmu-mocap.zip"
    s5.download_file_resumable("https://zenodo.org/records/8127870/files/100STYLE.zip", style_zip, "100STYLE (CC BY 4.0)", min_bytes=10_000_000, expect_zip=True)
    s5.download_file_resumable("https://github.com/una-dinosauria/cmu-mocap/archive/refs/heads/master.zip", cmu_zip, "CMU MoCap (Unrestricted)", min_bytes=10_000_000, expect_zip=True)
    cmu_index, cmu_index_src = s5.load_cmu_index(cmu_zip)
    beat_dl_stats: dict[str, Any] = {}
    beat_min_clips = 0 if args.allow_partial_corpora else 10
    _, beat_lang_counts = s5.download_beat2_all_langs(
        beat_dir, max_per_speaker=args.max_per_speaker, min_clips=beat_min_clips, stats_out=beat_dl_stats,
    )
    accad_f_zip = accad_dir / "Female1_bvh.zip"
    accad_m_zip = accad_dir / "Male1_bvh.zip"
    s5.download_file_resumable("https://accad.osu.edu/sites/accad.osu.edu/files/Female1_bvh.zip", accad_f_zip, "ACCAD Female1", min_bytes=100_000, expect_zip=True, required=False)
    s5.download_file_resumable("https://accad.osu.edu/sites/accad.osu.edu/files/Male1_bvh.zip", accad_m_zip, "ACCAD Male1", min_bytes=100_000, expect_zip=True, required=False)
    g1_bvhs = s5.download_hf_repo_files("exptech/g1-moves", g1_dir, ["*.bvh", "**/*.bvh"], "exptech/g1-moves")
    aist_motions_zip = aist_dir / "motions.zip"
    s5.download_file_resumable("https://github.com/google/aistplusplus_dataset/releases/download/v1.0/motions.zip", aist_motions_zip, "AIST++ motions.zip", min_bytes=1_000_000, expect_zip=True, required=False)

    # 2. Parse corpora with self-supervised foot contact + leg-swing phase labels.
    r1, ok1 = parse_zip_corpus_aux(style_zip, "100STYLE", cap=750)
    r2, ok2 = parse_zip_corpus_aux(cmu_zip, "CMU", cmu_index=cmu_index, cap=750)
    beat_style_cov: dict[str, Any] = {}
    r3, ok3 = parse_beat2_all_aux(beat_dir, body_cap=300, style_coverage_out=beat_style_cov)
    r4f, ok4f = parse_zip_corpus_aux(accad_f_zip, "ACCAD_F1", cap=750)
    r4m, ok4m = parse_zip_corpus_aux(accad_m_zip, "ACCAD_M1", cap=750)
    r5, ok5 = parse_bvh_file_list_aux(g1_bvhs, "g1-moves", cap=900)
    r6, ok6 = parse_aistpp_motions_zip_aux(aist_motions_zip, cap=450)
    corpus_manifest = s5.validate_corpus_manifest(
        {
            "100STYLE": {"takes": ok1, "frames": sum(len(r.X) for r in r1)},
            "CMU": {"takes": ok2, "frames": sum(len(r.X) for r in r2)},
            "BEAT2": {"takes": ok3, "frames": sum(len(r.X) for r in r3)},
            "ACCAD_F1": {"takes": ok4f, "frames": sum(len(r.X) for r in r4f)},
            "ACCAD_M1": {"takes": ok4m, "frames": sum(len(r.X) for r in r4m)},
            "g1-moves": {"takes": ok5, "frames": sum(len(r.X) for r in r5)},
            "AIST++": {"takes": ok6, "frames": sum(len(r.X) for r in r6)},
        },
        required_corpora=("100STYLE", "CMU"),
        allow_partial=args.allow_partial_corpora,
    )
    print(f"[CORPUS-MANIFEST] total_takes={corpus_manifest['total_takes']} total_frames={corpus_manifest['total_frames']:,} partial_warn={corpus_manifest['partial_corpora_warning']}", flush=True)
    all_recs = r1 + r2 + r3 + r4f + r4m + r5 + r6
    del r1, r2, r3, r4f, r4m, r5, r6
    gc.collect()

    # 3. Deterministic whole-subject + whole-take split.
    pose_valid_buf: dict[str, Any] = {}
    (Xtr_np, Ytr_np, Atr_np, Ctr_np, Str_np, hn_tr), (Xva_np, Yva_np, Ava_np, Cva_np, Sva_np, hn_va), split_meta = (
        build_whole_subject_aux_splits(
            all_recs,
            val_subject_frac=args.val_subject_frac,
            val_take_frac=args.val_take_frac,
            seed=SEED,
            pose_valid_out=pose_valid_buf,
        )
    )
    del all_recs
    gc.collect()

    pair_tr_np = np.flatnonzero(hn_tr)
    pair_va_np = np.flatnonzero(hn_va)
    n_tr, n_va = len(Xtr_np), len(Xva_np)
    val_sources_list = s5.expand_val_spans_labels(split_meta["val_spans"], n_va)
    val_pair_sources = [val_sources_list[int(i)] for i in pair_va_np]
    val_pair_sel, val_pair_cov = s5.build_stratified_val_indices(len(pair_va_np), val_pair_sources, max_samples=4096)
    pair_va_eval_np = pair_va_np[np.asarray(val_pair_sel, dtype=np.int64)] if val_pair_sel else pair_va_np
    est_gb = ((n_tr + n_va) * (INSTINCT_IN + INSTINCT_FUSED_OUT + 1 + STYLE_DIM) * 4) / 1e9
    data_dev = device if (device == "cuda" and est_gb < max(2.0, vram_gb * 0.42)) else "cpu"
    print(
        f"[SPLIT] zero-leak whole-subject/take: tr={n_tr:,} va={n_va:,} "
        f"val_eval_pairs={len(pair_va_eval_np):,} sources={val_pair_cov['n_sources_covered']}/{val_pair_cov['n_sources_total']} "
        f"est={est_gb:.2f}GB -> {data_dev}",
        flush=True,
    )

    Xtr = torch.from_numpy(Xtr_np.astype(np.float32)).to(data_dev)
    Ytr = torch.from_numpy(Ytr_np.astype(np.float32)).to(data_dev)
    Atr = torch.from_numpy(Atr_np.astype(np.float32)).to(data_dev)
    Ctr = torch.from_numpy(Ctr_np.astype(np.float32)).to(data_dev)
    Str = torch.from_numpy(Str_np.astype(np.float32)).to(data_dev)
    PWtr = torch.from_numpy(pose_valid_buf["tr"].astype(np.float32)).to(data_dev)
    Xva = torch.from_numpy(Xva_np.astype(np.float32)).to(data_dev)
    Yva = torch.from_numpy(Yva_np.astype(np.float32)).to(data_dev)
    Ava = torch.from_numpy(Ava_np.astype(np.float32)).to(data_dev)
    Cva = torch.from_numpy(Cva_np.astype(np.float32)).to(data_dev)
    Sva = torch.from_numpy(Sva_np.astype(np.float32)).to(data_dev)
    PWva = torch.from_numpy(pose_valid_buf["va"].astype(np.float32)).to(data_dev)
    pair_tr = torch.from_numpy(pair_tr_np.astype(np.int64)).to(data_dev)
    pair_va_eval = torch.from_numpy(pair_va_eval_np.astype(np.int64)).to(data_dev)
    del Xtr_np, Ytr_np, Atr_np, Ctr_np, Str_np, hn_tr, Xva_np, Sva_np, hn_va, pose_valid_buf
    gc.collect()

    mean_t = Xtr.mean(0)
    raw_std = Xtr.std(0)
    std_t = torch.where(raw_std < 1e-3, torch.ones_like(raw_std), raw_std)
    scale_t = 1.0 / std_t
    Xtr = (Xtr - mean_t) * scale_t
    Xva = (Xva - mean_t) * scale_t

    # 4. Train single-pass fused student with STE per-row i8 QAT + percentile clipping.
    PhaseContactFilmQATNet, ModelEMA = build_phase_contact_qat_classes(torch)
    net = PhaseContactFilmQATNet(hidden=args.hidden, clip_pct=args.clip_pct).to(device)
    ema = ModelEMA(net, decay=args.ema_decay)
    ema_net = PhaseContactFilmQATNet(hidden=args.hidden, clip_pct=args.clip_pct).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=5e-5)
    warmup_ep = min(5, max(1, args.epochs // 20))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    eye_styles = torch.eye(STYLE_DIM, device=device)

    def fused_pose_aux_loss(pred: Any, y_pose: Any, a_tgt: Any, c_tgt: Any, p_valid: Any = None):
        p = pred.float()
        pp = p[:, :INSTINCT_POSE_OUT]
        pa = p[:, INSTINCT_POSE_OUT:]
        y = y_pose.float()
        pw = torch.ones(pp.shape[0], device=pp.device, dtype=torch.float32) if p_valid is None else p_valid.float().clamp(0.0, 1.0)
        pw_sum = pw.sum().clamp(min=1.0)
        mse_s = ((pp - y) ** 2).mean(dim=-1)
        mse = (mse_s * pw).sum() / pw_sum
        p6 = pp.view(-1, 22, 6)
        y6 = y.view(-1, 22, 6)
        px_raw, py_raw = p6[:, :, :3], p6[:, :, 3:6]
        px = F.normalize(px_raw, dim=-1, eps=1e-5)
        py = F.normalize(py_raw, dim=-1, eps=1e-5)
        cx_s = (1.0 - (px * y6[:, :, :3]).sum(-1)).mean(dim=-1)
        cy_s = (1.0 - (py * y6[:, :, 3:6]).sum(-1)).mean(dim=-1)
        cx = (cx_s * pw).sum() / pw_sum
        cy = (cy_s * pw).sum() / pw_sum
        dot_sq = (px * py).sum(-1) ** 2
        dot_mean = (dot_sq.mean(dim=-1) * pw).sum() / pw_sum
        dot_max = (dot_sq.max(dim=-1).values * pw).sum() / pw_sum
        unit_s = ((px_raw.norm(dim=-1) - 1.0) ** 2).mean(dim=-1) + ((py_raw.norm(dim=-1) - 1.0) ** 2).mean(dim=-1)
        unit_pen = (unit_s * pw).sum() / pw_sum
        pose_loss = mse + 0.08 * (cx + cy) + 0.05 * dot_mean + 0.02 * dot_max + 0.01 * unit_pen

        at = a_tgt.float()
        cf = c_tgt.float().clamp(0.0, 1.0)
        denom = cf.sum().clamp(min=1.0)
        phase_err = ((pa[:, :2] - at[:, :2]) ** 2).mean(dim=-1)
        phase_loss = (phase_err * cf).sum() / denom
        phase_unit_loss = (((pa[:, :2].norm(dim=-1) - 1.0) ** 2) * cf).sum() / denom
        contact_loss = F.binary_cross_entropy_with_logits(pa[:, 2:4], at[:, 2:4])
        total = (
            pose_loss
            + args.phase_weight * phase_loss
            + args.phase_unit_weight * phase_unit_loss
            + args.contact_weight * contact_loss
        )
        return total, mse, phase_loss, contact_loss

    best_ckpt_path = out / f"{args.stem}_best_state.pt"
    latest_ckpt_path = out / f"{args.stem}_latest_state.pt"
    start_epoch = 1
    tracker = s5.BestCheckpointTracker()
    val_history: list[dict[str, Any]] = []

    if args.resume is not None:
        ckpt = s5.load_checkpoint_for_resume(args.resume)
        s5.verify_resume_norm_stats_values(mean_t, scale_t, ckpt, atol=1e-5)
        net.load_state_dict(ckpt["state_dict"])
        if "ema_shadow" in ckpt:
            ema.shadow = {k: v.to(device).float() for k, v in ckpt["ema_shadow"].items()}
            ema.step = int(ckpt.get("ema_step", 0))
        if "optimizer_state" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state"])
        if use_scaler and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        tracker = s5.BestCheckpointTracker.from_checkpoint(ckpt)
        val_history = list(ckpt.get("val_history", []))
        print(
            f"[RESUME] loaded {args.resume}: start_epoch={start_epoch}/{args.epochs} "
            f"best_val_loss={tracker.best_val_loss:.6f} (ep {tracker.best_epoch}, qat={tracker.best_qat_active})",
            flush=True,
        )

    def eval_val_loss(model_eval: Any) -> tuple[float, float, float, float]:
        model_eval.eval()
        tot_l = tot_m = tot_p = tot_c = 0.0
        n_val_b = 0
        with torch.no_grad():
            for vi in range(0, len(pair_va_eval), bs_pairs):
                pv = pair_va_eval[vi:vi + bs_pairs]
                if len(pv) == 0:
                    continue
                xv = Xva[pv].to(device, non_blocking=True)
                xv1 = Xva[pv + 1].to(device, non_blocking=True)
                yv = Yva[pv].to(device, non_blocking=True)
                yv1 = Yva[pv + 1].to(device, non_blocking=True)
                av = Ava[pv].to(device, non_blocking=True)
                av1 = Ava[pv + 1].to(device, non_blocking=True)
                cv = Cva[pv].to(device, non_blocking=True)
                cv1 = Cva[pv + 1].to(device, non_blocking=True)
                sv = Sva[pv].to(device, non_blocking=True)
                pwv = PWva[pv].to(device, non_blocking=True)
                pwv1 = PWva[pv + 1].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=amp_dtype):
                    pr_v = model_eval(torch.cat([xv, xv1], dim=0), torch.cat([sv, sv], dim=0))
                    vl, vm, vp, vc = fused_pose_aux_loss(
                        pr_v,
                        torch.cat([yv, yv1], dim=0),
                        torch.cat([av, av1], dim=0),
                        torch.cat([cv, cv1], dim=0),
                        torch.cat([pwv, pwv1], dim=0),
                    )
                w_b = float(len(pv))
                tot_l += float(vl.item()) * w_b
                tot_m += float(vm.item()) * w_b
                tot_p += float(vp.item()) * w_b
                tot_c += float(vc.item()) * w_b
                n_val_b += len(pv)
        denom = max(n_val_b, 1)
        return tot_l / denom, tot_m / denom, tot_p / denom, tot_c / denom

    t0 = time.time()
    for ep in range(start_epoch, args.epochs + 1):
        qat_active = ep >= args.qat_start_epoch
        net.set_qat(qat_active)
        if ep <= warmup_ep:
            lr_cur = args.lr * (ep / warmup_ep)
        else:
            prog = (ep - warmup_ep) / max(1, args.epochs - warmup_ep)
            lr_cur = 1.5e-5 + 0.5 * (args.lr - 1.5e-5) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        net.train()
        ord_p = pair_tr[torch.randperm(len(pair_tr), device=data_dev)]
        tot_mse = tot_ph = tot_ct = 0.0
        nb = 0
        for i in range(0, len(ord_p), bs_pairs):
            pi = ord_p[i:i + bs_pairs]
            if len(pi) < 8:
                continue
            xt = Xtr[pi].to(device, non_blocking=True)
            xt1 = Xtr[pi + 1].to(device, non_blocking=True)
            yt = Ytr[pi].to(device, non_blocking=True)
            yt1 = Ytr[pi + 1].to(device, non_blocking=True)
            at = Atr[pi].to(device, non_blocking=True)
            at1 = Atr[pi + 1].to(device, non_blocking=True)
            ct = Ctr[pi].to(device, non_blocking=True)
            ct1 = Ctr[pi + 1].to(device, non_blocking=True)
            st = Str[pi].to(device, non_blocking=True)
            pwt = PWtr[pi].to(device, non_blocking=True)
            pwt1 = PWtr[pi + 1].to(device, non_blocking=True)
            use_s = st if (nb % 5 != 0) else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=amp_dtype):
                xb_cat = torch.cat([xt, xt1], dim=0)
                sb_cat = torch.cat([use_s, use_s], dim=0) if use_s is not None else None
                pr_cat = net(xb_cat, sb_cat)
                bsz = len(pi)
                base_loss, mse_t, ph_t, ct_t = fused_pose_aux_loss(
                    pr_cat,
                    torch.cat([yt, yt1], dim=0),
                    torch.cat([at, at1], dim=0),
                    torch.cat([ct, ct1], dim=0),
                    torch.cat([pwt, pwt1], dim=0),
                )
                dtgt = (yt1 - yt).float()
                good_v = (dtgt.norm(dim=-1) < 1.5) & (pwt > 0.5) & (pwt1 > 0.5)
                pr_p0 = pr_cat[:bsz, :INSTINCT_POSE_OUT]
                pr_p1 = pr_cat[bsz:, :INSTINCT_POSE_OUT]
                vel_loss = (
                    F.smooth_l1_loss((pr_p1 - pr_p0).float()[good_v], dtgt[good_v], beta=0.05)
                    if good_v.any() else base_loss * 0.0
                )
                loss = base_loss + 0.25 * vel_loss

                if nb % 4 == 0:
                    ns = min(192, bsz)
                    xa = xt[:ns]
                    p_neu_x = F.normalize(
                        net(xa, torch.zeros(ns, STYLE_DIM, device=device))[:, :INSTINCT_POSE_OUT].float().view(ns, 22, 6)[:, :, :3],
                        dim=-1, eps=1e-5,
                    )
                    k1 = int((ep * 7 + nb * 3) % STYLE_DIM)
                    k2 = int((k1 + 1 + (nb % (STYLE_DIM - 1))) % STYLE_DIM)
                    p1 = net(xa, eye_styles[k1].unsqueeze(0).expand(ns, -1))[:, :INSTINCT_POSE_OUT].float().view(ns, 22, 6)
                    p2 = net(xa, eye_styles[k2].unsqueeze(0).expand(ns, -1))[:, :INSTINCT_POSE_OUT].float().view(ns, 22, 6)
                    ang1 = torch.rad2deg(torch.acos((F.normalize(p1[:, :, :3], dim=-1, eps=1e-5) * p_neu_x).sum(-1).clamp(-0.9999, 0.9999))).mean()
                    ang2 = torch.rad2deg(torch.acos((F.normalize(p2[:, :, :3], dim=-1, eps=1e-5) * p_neu_x).sum(-1).clamp(-0.9999, 0.9999))).mean()
                    loss = loss + 0.015 * (F.relu(4.3 - ang1).pow(2) + F.relu(4.3 - ang2).pow(2))
                    loss = loss + 0.008 * (F.relu(ang1 - 9.7).pow(2) + F.relu(ang2 - 9.7).pow(2))
                    loss = loss + 0.08 * F.relu(0.005 - (p1 - p2).pow(2).mean())

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            if qat_active:
                net.apply_percentile_clip_()
            ema.update(net)
            tot_mse += mse_t.item()
            tot_ph += ph_t.item()
            tot_ct += ct_t.item()
            nb += 1

        val_msg = ""
        if s5.should_run_val_epoch(ep, args.epochs, args.val_every, qat_start_epoch=args.qat_start_epoch):
            ema.copy_into(ema_net)
            ema_net.set_qat(qat_active)
            val_loss, val_mse, val_ph, val_ct = eval_val_loss(ema_net)
            is_best, did_reset_qat = tracker.update(ep, val_loss, qat_active=qat_active)
            if did_reset_qat:
                print(
                    f"[FPINST04] Entered QAT at ep {ep}: reset best_val_loss "
                    f"(prev FP32 best={tracker.best_fp32_val_loss:.5f} @ ep {tracker.best_fp32_epoch})",
                    flush=True,
                )
            if is_best:
                s5.atomic_save_checkpoint(
                    best_ckpt_path,
                    {
                        "epoch": ep,
                        "qat_active": qat_active,
                        "state_dict": {k: v.detach().cpu() for k, v in ema_net.state_dict().items()},
                        "mean": mean_t.detach().cpu(),
                        "scale": scale_t.detach().cpu(),
                        "val_mse": val_mse,
                        "val_phase": val_ph,
                        "val_contact": val_ct,
                        **tracker.to_meta(),
                    },
                )
            val_history.append({
                "epoch": ep,
                "qat_active": qat_active,
                "val_loss": round(val_loss, 6),
                "val_mse": round(val_mse, 6),
                "val_phase": round(val_ph, 6),
                "val_contact": round(val_ct, 6),
                "best": is_best,
            })
            val_msg = f" | val={val_loss:.5f} val_mse={val_mse:.5f} v_ph={val_ph:.5f} v_ct={val_ct:.5f}{'*' if is_best else ''}"

        s5.atomic_save_checkpoint(
            latest_ckpt_path,
            {
                "epoch": ep,
                "qat_active": qat_active,
                "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "ema_shadow": {k: v.detach().cpu() for k, v in ema.shadow.items()},
                "ema_step": ema.step,
                "optimizer_state": opt.state_dict(),
                "scaler_state": scaler.state_dict() if use_scaler else None,
                "mean": mean_t.detach().cpu(),
                "scale": scale_t.detach().cpu(),
                "val_history": val_history,
                **tracker.to_meta(),
            },
        )

        if ep in (1, args.qat_start_epoch, 50, 100, args.epochs) or val_msg.endswith("*"):
            print(
                f"[FPINST04] Ep {ep:03d}/{args.epochs} | qat={qat_active} | lr={lr_cur:.2e} | "
                f"t={time.time() - t0:6.1f}s | pose_mse={tot_mse / max(nb, 1):.5f} "
                f"phase={tot_ph / max(nb, 1):.5f} contact={tot_ct / max(nb, 1):.5f}{val_msg}",
                flush=True,
            )

    # 5. Dual Export: FPINST04 (136) + backward-compatible FPINST03 (132) + JSON report.
    # Export applies `args.clip_pct` once so stored weights, `row_i8_stats`, and metrics agree.
    chosen_best_path = s5.resolve_best_checkpoint_path(best_ckpt_path, args.resume)
    if chosen_best_path is not None:
        best_ckpt = s5.load_checkpoint_for_resume(chosen_best_path)
        ema_net.load_state_dict(best_ckpt["state_dict"])
        exported_from = str(chosen_best_path)
        export_best_epoch: int | None = int(best_ckpt.get("best_epoch", best_ckpt.get("epoch", 0)))
        export_best_val_loss: float | None = float(best_ckpt.get("best_val_loss", float("inf")))
        export_best_qat_active = bool(best_ckpt.get("best_qat_active", best_ckpt.get("qat_active", False)))
        print(
            f"[EXPORT] loaded best checkpoint {chosen_best_path} ep={export_best_epoch} "
            f"val_loss={export_best_val_loss:.6f} qat={export_best_qat_active}",
            flush=True,
        )
    else:
        print(
            f"[WARN][EXPORT] best checkpoint not found ({best_ckpt_path}); "
            "falling back to latest EMA weights!",
            flush=True,
        )
        ema.copy_into(ema_net)
        exported_from = "latest_ema_fallback"
        export_best_epoch = None
        export_best_val_loss = None
        export_best_qat_active = bool(args.epochs >= args.qat_start_epoch)
    ema_net.eval()
    mc = ema_net.cpu()

    sizes_fused = [INSTINCT_IN, args.hidden, args.hidden, INSTINCT_FUSED_OUT]
    mean_np = mean_t.detach().cpu().numpy().astype(np.float32)
    scale_np = scale_t.detach().cpu().numpy().astype(np.float32)
    layers_fused_f32 = [
        (mc.fc1.weight.detach().numpy().astype(np.float32), mc.fc1.bias.detach().numpy().astype(np.float32)),
        (mc.fc2.weight.detach().numpy().astype(np.float32), mc.fc2.bias.detach().numpy().astype(np.float32)),
        (mc.fc3.weight.detach().numpy().astype(np.float32), mc.fc3.bias.detach().numpy().astype(np.float32)),
    ]
    adapters_f32 = [
        (mc.p1.detach().numpy().astype(np.float32), mc.g1.detach().numpy().astype(np.float32), mc.b1.detach().numpy().astype(np.float32)),
        (mc.p2.detach().numpy().astype(np.float32), mc.g2.detach().numpy().astype(np.float32), mc.b2.detach().numpy().astype(np.float32)),
    ]
    report: dict[str, Any] = {
        "suite": "instinct_phase_contact_student_w16",
        "license": "MPL-2.0",
        "gpu": gpu_name,
        "device_capability": list(cc),
        "vram_gb": round(vram_gb, 1),
        "amp_dtype": str(amp_dtype),
        "use_grad_scaler": use_scaler,
        "epochs": args.epochs,
        "val_every": args.val_every,
        "exported_from": exported_from,
        "best_epoch": export_best_epoch,
        "best_val_loss": round(export_best_val_loss, 6) if (export_best_val_loss is not None and math.isfinite(export_best_val_loss)) else None,
        "best_qat_active": export_best_qat_active,
        "best_fp32_epoch": tracker.best_fp32_epoch or None,
        "best_fp32_val_loss": round(tracker.best_fp32_val_loss, 6) if math.isfinite(tracker.best_fp32_val_loss) else None,
        "val_history": val_history,
        "qat_start_epoch": args.qat_start_epoch,
        "clip_pct": args.clip_pct,
        "ema_decay": args.ema_decay,
        "fused_out_dim": INSTINCT_FUSED_OUT,
        "pose_out_dim": INSTINCT_POSE_OUT,
        "aux_out_dim": PHASE_CONTACT_AUX_DIM,
        "metal4_tile_pad_out_dim": METAL4_PADDED_OUT,
        "train_frames": n_tr,
        "val_frames": n_va,
        "train_pairs": int(len(pair_tr)),
        "val_pairs": int(len(pair_va_np)),
        "split": split_meta,
        "corpus_manifest": corpus_manifest,
        "beat2_download": beat_dl_stats,
        "beat2_style_coverage": beat_style_cov,
        "allowlist": sorted(HEAP1_ALLOWED_DATASETS),
        "licenses": s5.OPEN_LICENSES,
        "excluded_datasets": s5.EXCLUDED_DATASETS,
        "datasets": {
            "100STYLE": ok1, "CMU": ok2, "cmu_index_src": cmu_index_src,
            "BEAT2": ok3, "beat2_lang_clips": beat_lang_counts,
            "ACCAD_F1": ok4f, "ACCAD_M1": ok4m, "g1-moves": ok5, "AIST++": ok6,
        },
    }
    sources_prefix = (
        f"phase-contact-student-w16: 100STYLE({ok1})+CMU({ok2})+BEAT2({ok3})+ACCAD({ok4f + ok4m})"
        f"+g1({ok5})+AIST++({ok6}), {n_tr + n_va}f, {args.epochs}ep STE-i8-QAT(start={args.qat_start_epoch})"
    )
    f4_path, f3_path, rep_path, f1_path = export_dual_fpinst04_and_fpinst03(
        out, args.stem, sizes_fused, mean_np, scale_np, layers_fused_f32, adapters_f32,
        Xva.detach().cpu().numpy(), Yva_np.astype(np.float32), Ava_np.astype(np.float32), Cva_np.astype(np.float32),
        report, sources_prefix, clip_pct=args.clip_pct, val_sources=val_sources_list,
    )
    s5.atomic_save_checkpoint(
        out / f"{args.stem}_state.pt",
        {
            "state_dict": mc.state_dict(),
            "mean": mean_t.detach().cpu(),
            "scale": scale_t.detach().cpu(),
            "qat_active": export_best_qat_active,
            "exported_from": exported_from,
            "best_epoch": export_best_epoch,
            "best_val_loss": export_best_val_loss,
            "best_qat_active": export_best_qat_active,
            "best_fp32_val_loss": tracker.best_fp32_val_loss,
            "best_fp32_epoch": tracker.best_fp32_epoch,
        },
    )
    print(
        f"[DONE] fpinst04={f4_path} fpinst03={f3_path} fpinst01={f1_path} report={rep_path} | "
        f"phase_deg={report['aux_metrics']['phase_mean_deg']:.2f}° "
        f"contact_f1={report['aux_metrics']['contact_f1']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
