# SPDX-License-Identifier: MPL-2.0
"""Train and export a residual LIPM capture-point balance policy (FPBAL001).

Uses a vectorized differentiable PyTorch rollout over randomized shoves,
ground friction (including slick ice), slopes, and step heights to optimize
a compact 14 -> 64 -> 64 -> 5 SiLU residual MLP atop the analytical LIPM
capture-point controller from ``crates/foreplay-motion/src/capture_balance.rs``.

The ``pack_fpbal001`` / ``unpack_fpbal001`` / ``predict_stdlib`` helpers rely
solely on the Python standard library so binary-format and math verification
run offline without PyTorch or a GPU.

Usage on Colab T4::

    python3 scripts/instinct/colab_train_balance_policy.py \
        --envs 4096 --epochs 120 --gpu --out-dir ./out_balance
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# FPBAL001 binary contract (mirrors crates/foreplay-motion/src/balance_policy.rs)
# ---------------------------------------------------------------------------

FPBAL_MAGIC = b"FPBAL001"
FPBAL_VERSION = 1
IN_DIM = 14
H1_DIM = 64
H2_DIM = 64
OUT_DIM = 5
ZERO_VAR_EPS = 1e-3
NORM_CLAMP = 10.0

OUT_STEP_RESIDUAL_MAX_M = 0.25
OUT_HIP_RESIDUAL_MAX_MPS2 = 2.0
OUT_STEP_DUR_HALF_SPAN = 0.5

FEATURE_NAMES: tuple[str, ...] = (
    "com_rel_x_m",
    "com_rel_z_m",
    "vel_x_mps",
    "vel_z_mps",
    "xi_rel_x_m",
    "xi_rel_z_m",
    "support_margin_m",
    "friction_mu",
    "ang_pos_x_rad",
    "ang_pos_z_rad",
    "ang_vel_x_rps",
    "ang_vel_z_rps",
    "slope_rad_x",
    "slope_rad_z",
)

HEADER_STRUCT = struct.Struct("<5I")
LEN_STRUCT = struct.Struct("<I")

# ---------------------------------------------------------------------------
# Physics constants (aligned with crates/foreplay-motion/src/capture_balance.rs)
# ---------------------------------------------------------------------------

GRAVITY = 9.81
COM_HEIGHT_M = 0.96
BODY_MASS_KG = 72.0
BODY_INERTIA_KG_M2 = BODY_MASS_KG * 0.18
FOOT_HALF_LENGTH_M = 0.13
FOOT_HALF_WIDTH_M = 0.055
STANCE_HALF_WIDTH_M = 0.12
STANCE_LANE_LATERAL_RATIO = 0.55
MAX_LATERAL_LEAD_FRAC = 0.65
MIN_FOOT_SEPARATION_M = 0.14
MAX_STEP_REACH_M = 0.72
BRACE_MARGIN_M = 0.04
BASE_STEP_DURATION_S = 0.28

CP_GAIN_BRACE = 1.6
CP_GAIN_RECOVER = 1.8
HIP_BRACE_VEL_GAIN = 2.2
HIP_BRACE_POS_GAIN = 1.2
HIP_BRACE_ACCEL_MAX = 2.2
HIP_RECOVER_VEL_GAIN = 1.8
HIP_RECOVER_POS_GAIN = 3.2
HIP_RECOVER_ACCEL_MAX = 2.6
SWING_LIPM_SCALE = 0.40
SWING_BRAKE_VEL_GAIN = 1.6
SWING_BRAKE_FRICTION_FRAC = 0.35

STEP_OVERSHOOT_BASE_M = 0.05
STEP_OVERSHOOT_VEL_GAIN_S = 0.08
STEP_OVERSHOOT_FRICTION_REF = 0.85
STEP_OVERSHOOT_SLIP_GAIN_M = 0.14

SETTLE_SPEED_MPS = 0.08
BRACE_SPEED_MPS = 0.15
FALL_SPEED_MPS = 4.6
FALL_TILT_RAD = 0.95
FALL_CAPTURE_DIST_M = 1.65
RECOVER_TILT_SETTLE_RAD = 0.08
RECOVER_ANG_VEL_SETTLE_RAD = 0.25

ANGULAR_STIFFNESS = 18.0
ANGULAR_DAMPING = 6.5
MAX_INTERNAL_TILT_RAD = 1.6
MAX_ANG_VEL_RPS = 25.0

ICE_MU_THRESHOLD = 0.22
TRAIN_SEED = 20270102
EVAL_SEED = 20270999
ROLLOUT_STEPS = 80
ROLLOUT_DT_S = 0.02
ARTIFACT_FILENAME = "balance_policy_w5.fpbal001"
METRICS_FILENAME = "balance_metrics.json"


# ---------------------------------------------------------------------------
# Pure-stdlib FPBAL001 packing, unpacking, and reference inference
# ---------------------------------------------------------------------------


def expected_weight_counts(
    in_dim: int = IN_DIM,
    h1: int = H1_DIM,
    h2: int = H2_DIM,
    out_dim: int = OUT_DIM,
) -> dict[str, int]:
    """Return expected flat float counts for each FPBAL001 tensor."""
    return {
        "mean": in_dim,
        "scale": in_dim,
        "w1": h1 * in_dim,
        "b1": h1,
        "w2": h2 * h1,
        "b2": h2,
        "w3": out_dim * h2,
        "b3": out_dim,
    }


def expected_fpbal001_bytes(
    sources_len: int,
    metadata_len: int,
    in_dim: int = IN_DIM,
    h1: int = H1_DIM,
    h2: int = H2_DIM,
    out_dim: int = OUT_DIM,
) -> int:
    """Return the exact serialized byte length of an FPBAL001 payload."""
    counts = expected_weight_counts(in_dim, h1, h2, out_dim)
    total_floats = sum(counts.values())
    return (
        len(FPBAL_MAGIC)
        + HEADER_STRUCT.size
        + LEN_STRUCT.size
        + sources_len
        + LEN_STRUCT.size
        + metadata_len
        + total_floats * 4
    )


def _to_flat_floats(values: Sequence[float] | Any, name: str, expected_len: int) -> list[float]:
    """Flatten a 1-D/2-D sequence or tensor-like object and reject NaN/Inf."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().reshape(-1).tolist()
    elif hasattr(values, "tolist") and not isinstance(values, (list, tuple)):
        raw = values.tolist()
        if raw and isinstance(raw[0], (list, tuple)):
            flat: list[Any] = []
            for row in raw:
                flat.extend(row)
            values = flat
        else:
            values = raw
    else:
        flat_list: list[Any] = []
        for item in values:
            if isinstance(item, (list, tuple)):
                flat_list.extend(item)
            else:
                flat_list.append(item)
        values = flat_list

    if len(values) != expected_len:
        raise ValueError(f"{name}: expected {expected_len} floats, got {len(values)}")

    out: list[float] = []
    for idx, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{name}[{idx}] is non-finite: {fv!r}")
        out.append(fv)
    return out


def sanitize_norm_scale(raw_std: Sequence[float] | Any, eps: float = ZERO_VAR_EPS) -> list[float]:
    """Validate feature standard deviations and guard near-zero variance."""
    stds = _to_flat_floats(raw_std, "scale", IN_DIM)
    guarded: list[float] = []
    for idx, s in enumerate(stds):
        if s < 0.0:
            raise ValueError(f"scale[{idx}] must be non-negative, got {s!r}")
        guarded.append(1.0 if s < eps else s)
    return guarded


def pack_fpbal001(
    *,
    mean: Sequence[float] | Any,
    scale: Sequence[float] | Any,
    w1: Sequence[float] | Any,
    b1: Sequence[float] | Any,
    w2: Sequence[float] | Any,
    b2: Sequence[float] | Any,
    w3: Sequence[float] | Any,
    b3: Sequence[float] | Any,
    sources: str = "synthetic:differentiable_lipm_torture_v1",
    metadata: str | Mapping[str, Any] = "",
    version: int = FPBAL_VERSION,
    in_dim: int = IN_DIM,
    h1: int = H1_DIM,
    h2: int = H2_DIM,
    out_dim: int = OUT_DIM,
) -> bytes:
    """Serialize a balance residual MLP into exact little-endian FPBAL001 bytes.

    Weight matrices must be row-major ``[out, in]``:
      - ``w1``: ``[h1, in_dim]``
      - ``w2``: ``[h2, h1]``
      - ``w3``: ``[out_dim, h2]``
    Applies the zero-variance guard (``scale < 1e-3 -> 1.0``) and rejects any
    NaN/Inf values or negative scales.
    """
    if version != FPBAL_VERSION:
        raise ValueError(f"unsupported FPBAL001 version: {version}")
    if min(in_dim, h1, h2, out_dim) <= 0:
        raise ValueError("network dimensions must be strictly positive")

    counts = expected_weight_counts(in_dim, h1, h2, out_dim)
    mean_f = _to_flat_floats(mean, "mean", counts["mean"])
    raw_scale_f = _to_flat_floats(scale, "scale", counts["scale"])
    scale_f: list[float] = []
    for idx, s in enumerate(raw_scale_f):
        if s < 0.0:
            raise ValueError(f"scale[{idx}] must be non-negative, got {s!r}")
        scale_f.append(1.0 if s < ZERO_VAR_EPS else s)

    w1_f = _to_flat_floats(w1, "w1", counts["w1"])
    b1_f = _to_flat_floats(b1, "b1", counts["b1"])
    w2_f = _to_flat_floats(w2, "w2", counts["w2"])
    b2_f = _to_flat_floats(b2, "b2", counts["b2"])
    w3_f = _to_flat_floats(w3, "w3", counts["w3"])
    b3_f = _to_flat_floats(b3, "b3", counts["b3"])

    sources_b = sources.encode("utf-8")
    if isinstance(metadata, Mapping):
        metadata_b = json.dumps(dict(metadata), sort_keys=True, separators=(",", ":")).encode("utf-8")
    else:
        metadata_b = str(metadata).encode("utf-8")

    chunks = [
        FPBAL_MAGIC,
        HEADER_STRUCT.pack(version, in_dim, h1, h2, out_dim),
        LEN_STRUCT.pack(len(sources_b)),
        sources_b,
        LEN_STRUCT.pack(len(metadata_b)),
        metadata_b,
    ]
    for arr in (mean_f, scale_f, w1_f, b1_f, w2_f, b2_f, w3_f, b3_f):
        chunks.append(struct.pack(f"<{len(arr)}f", *arr))

    blob = b"".join(chunks)
    expected = expected_fpbal001_bytes(len(sources_b), len(metadata_b), in_dim, h1, h2, out_dim)
    if len(blob) != expected:
        raise RuntimeError(f"FPBAL001 length mismatch: packed {len(blob)} != expected {expected}")
    return blob


def unpack_fpbal001(blob: bytes) -> dict[str, Any]:
    """Parse and strictly validate an FPBAL001 binary buffer."""
    min_hdr = len(FPBAL_MAGIC) + HEADER_STRUCT.size + 2 * LEN_STRUCT.size
    if len(blob) < min_hdr:
        raise ValueError(f"FPBAL001 buffer too short: {len(blob)} bytes")

    offset = 0
    magic = blob[offset : offset + 8]
    offset += 8
    if magic != FPBAL_MAGIC:
        raise ValueError(f"bad FPBAL001 magic: {magic!r}")

    version, in_dim, h1, h2, out_dim = HEADER_STRUCT.unpack_from(blob, offset)
    offset += HEADER_STRUCT.size
    if version != FPBAL_VERSION:
        raise ValueError(f"unsupported FPBAL001 version: {version}")
    if min(in_dim, h1, h2, out_dim) <= 0:
        raise ValueError("invalid FPBAL001 layer dimensions")

    (sources_len,) = LEN_STRUCT.unpack_from(blob, offset)
    offset += LEN_STRUCT.size
    if offset + sources_len + LEN_STRUCT.size > len(blob):
        raise ValueError("FPBAL001 truncated inside sources payload")
    sources = blob[offset : offset + sources_len].decode("utf-8")
    offset += sources_len

    (metadata_len,) = LEN_STRUCT.unpack_from(blob, offset)
    offset += LEN_STRUCT.size
    if offset + metadata_len > len(blob):
        raise ValueError("FPBAL001 truncated inside metadata payload")
    metadata = blob[offset : offset + metadata_len].decode("utf-8")
    offset += metadata_len

    expected_len = expected_fpbal001_bytes(sources_len, metadata_len, in_dim, h1, h2, out_dim)
    if len(blob) != expected_len:
        raise ValueError(f"FPBAL001 exact byte length mismatch: got {len(blob)}, expected {expected_len}")

    counts = expected_weight_counts(in_dim, h1, h2, out_dim)
    parsed: dict[str, Any] = {
        "version": version,
        "in_dim": in_dim,
        "h1": h1,
        "h2": h2,
        "out_dim": out_dim,
        "sources": sources,
        "metadata": metadata,
    }
    for name in ("mean", "scale", "w1", "b1", "w2", "b2", "w3", "b3"):
        n = counts[name]
        vals = list(struct.unpack_from(f"<{n}f", blob, offset))
        offset += n * 4
        for idx, v in enumerate(vals):
            if not math.isfinite(v):
                raise ValueError(f"FPBAL001 {name}[{idx}] is non-finite")
        if name == "scale":
            for idx, v in enumerate(vals):
                if v < ZERO_VAR_EPS:
                    raise ValueError(f"FPBAL001 scale[{idx}] violates zero-variance guard: {v!r}")
        parsed[name] = vals

    if offset != len(blob):
        raise ValueError("FPBAL001 has unexpected trailing bytes")
    return parsed


def _silu_scalar(x: float) -> float:
    if x >= 0.0:
        sig = 1.0 / (1.0 + math.exp(-x))
    else:
        e = math.exp(x)
        sig = e / (1.0 + e)
    return x * sig


def predict_stdlib(model: Mapping[str, Any], x: Sequence[float]) -> list[float]:
    """Pure-Python reference forward pass matching Rust BalancePolicy::predict."""
    in_dim = int(model["in_dim"])
    h1_dim = int(model["h1"])
    h2_dim = int(model["h2"])
    out_dim = int(model["out_dim"])
    if len(x) != in_dim:
        raise ValueError(f"expected input length {in_dim}, got {len(x)}")

    mean = model["mean"]
    scale = model["scale"]
    w1, b1 = model["w1"], model["b1"]
    w2, b2 = model["w2"], model["b2"]
    w3, b3 = model["w3"], model["b3"]

    x_norm = [
        max(-NORM_CLAMP, min(NORM_CLAMP, (float(x[j]) - mean[j]) / scale[j]))
        for j in range(in_dim)
    ]

    h1 = [0.0] * h1_dim
    for i in range(h1_dim):
        row = i * in_dim
        acc = b1[i]
        for j in range(in_dim):
            acc += w1[row + j] * x_norm[j]
        h1[i] = _silu_scalar(acc)

    h2 = [0.0] * h2_dim
    for i in range(h2_dim):
        row = i * h1_dim
        acc = b2[i]
        for j in range(h1_dim):
            acc += w2[row + j] * h1[j]
        h2[i] = _silu_scalar(acc)

    o = [0.0] * out_dim
    for i in range(out_dim):
        row = i * h2_dim
        acc = b3[i]
        for j in range(h2_dim):
            acc += w3[row + j] * h2[j]
        o[i] = acc

    return [
        math.tanh(o[0]) * OUT_STEP_RESIDUAL_MAX_M,
        math.tanh(o[1]) * OUT_STEP_RESIDUAL_MAX_M,
        math.tanh(o[2]) * OUT_HIP_RESIDUAL_MAX_MPS2,
        math.tanh(o[3]) * OUT_HIP_RESIDUAL_MAX_MPS2,
        1.0 + OUT_STEP_DUR_HALF_SPAN * math.tanh(o[4]),
    ]


def compute_norm_stats_stdlib(samples: Sequence[Sequence[float]]) -> tuple[list[float], list[float]]:
    """Compute per-feature mean and guarded std from row samples (stdlib only)."""
    if not samples:
        raise ValueError("cannot compute normalization stats from empty sample set")
    n = len(samples)
    mean = [0.0] * IN_DIM
    for row in samples:
        if len(row) != IN_DIM:
            raise ValueError(f"expected sample width {IN_DIM}, got {len(row)}")
        for j in range(IN_DIM):
            mean[j] += float(row[j])
    mean = [m / n for m in mean]

    var = [0.0] * IN_DIM
    for row in samples:
        for j in range(IN_DIM):
            d = float(row[j]) - mean[j]
            var[j] += d * d
    raw_std = [math.sqrt(v / n) for v in var]
    return mean, sanitize_norm_scale(raw_std)


# ---------------------------------------------------------------------------
# PyTorch differentiable LIPM rollout & training pipeline
# ---------------------------------------------------------------------------


def _import_torch() -> Any:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    return torch, nn, F


def build_policy_module(nn: Any, in_dim: int = IN_DIM, h1: int = H1_DIM, h2: int = H2_DIM, out_dim: int = OUT_DIM) -> Any:
    """Build the 14 -> 64 -> 64 -> 5 residual SiLU MLP with zero-init head."""

    class BalanceResidualMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(in_dim, h1)
            self.fc2 = nn.Linear(h1, h2)
            self.fc3 = nn.Linear(h2, out_dim)
            # Kaiming-like small init for hidden layers, exact zero output head
            # so epoch 0 matches the analytical LIPM baseline identically.
            nn.init.xavier_uniform_(self.fc1.weight, gain=1.0)
            nn.init.zeros_(self.fc1.bias)
            nn.init.xavier_uniform_(self.fc2.weight, gain=1.0)
            nn.init.zeros_(self.fc2.bias)
            nn.init.zeros_(self.fc3.weight)
            nn.init.zeros_(self.fc3.bias)

        def forward(self, x: Any, mean: Any, scale: Any) -> Any:
            import torch  # type: ignore[import-not-found]
            import torch.nn.functional as F  # type: ignore[import-not-found]

            x_norm = torch.clamp((x - mean) / scale, -NORM_CLAMP, NORM_CLAMP)
            h_1 = F.silu(self.fc1(x_norm))
            h_2 = F.silu(self.fc2(h_1))
            o = self.fc3(h_2)
            out01 = torch.tanh(o[:, 0:2]) * OUT_STEP_RESIDUAL_MAX_M
            out23 = torch.tanh(o[:, 2:4]) * OUT_HIP_RESIDUAL_MAX_MPS2
            out4 = 1.0 + OUT_STEP_DUR_HALF_SPAN * torch.tanh(o[:, 4:5])
            return torch.cat([out01, out23, out4], dim=1)

    return BalanceResidualMLP()


def _sample_scenarios(torch: Any, n_envs: int, seed: int, device: Any) -> dict[str, Any]:
    """Sample randomized shoves, friction (with slick ice), slopes, and step heights."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Shove impulse magnitude 40..280 N*s in 360 deg XZ.
    imp_mag = 40.0 + 240.0 * torch.rand(n_envs, generator=gen)
    imp_angle = 2.0 * math.pi * torch.rand(n_envs, generator=gen)
    imp_x = imp_mag * torch.cos(imp_angle)
    imp_z = imp_mag * torch.sin(imp_angle)
    contact_h = 0.55 + 0.90 * torch.rand(n_envs, generator=gen)

    # Stratified friction: 25% slick ice [0.12, 0.22], 75% general [0.22, 0.95].
    n_ice = n_envs // 4
    mu_ice = 0.12 + (ICE_MU_THRESHOLD - 0.12) * torch.rand(n_ice, generator=gen)
    mu_other = ICE_MU_THRESHOLD + (0.95 - ICE_MU_THRESHOLD) * torch.rand(n_envs - n_ice, generator=gen)
    mu = torch.cat([mu_ice, mu_other], dim=0)
    perm = torch.randperm(n_envs, generator=gen)
    mu = mu[perm]

    # Terrain slope angles within +/-15 deg.
    max_slope_rad = math.radians(15.0)
    slope_x = (2.0 * torch.rand(n_envs, generator=gen) - 1.0) * max_slope_rad
    slope_z = (2.0 * torch.rand(n_envs, generator=gen) - 1.0) * max_slope_rad
    slope_norm = torch.sqrt(slope_x * slope_x + slope_z * slope_z + 1e-12)
    slope_scale = torch.clamp(max_slope_rad / slope_norm, max=1.0)
    slope_x = slope_x * slope_scale
    slope_z = slope_z * slope_scale

    # Step heights +/-0.22 m.
    step_h = (2.0 * torch.rand(n_envs, generator=gen) - 1.0) * 0.22

    # Initial COM velocity and angular velocity from lever arm r x J.
    vx = imp_x / BODY_MASS_KG
    vz = imp_z / BODY_MASS_KG
    lever_y = torch.clamp(contact_h - COM_HEIGHT_M, -1.5, 1.5)
    ang_vx = torch.clamp((lever_y * imp_z) / BODY_INERTIA_KG_M2, -MAX_ANG_VEL_RPS, MAX_ANG_VEL_RPS)
    ang_vz = torch.clamp((-lever_y * imp_x) / BODY_INERTIA_KG_M2, -MAX_ANG_VEL_RPS, MAX_ANG_VEL_RPS)

    return {
        "vx0": vx.to(device),
        "vz0": vz.to(device),
        "ang_vx0": ang_vx.to(device),
        "ang_vz0": ang_vz.to(device),
        "mu": mu.to(device),
        "slope_x": slope_x.to(device),
        "slope_z": slope_z.to(device),
        "step_h": step_h.to(device),
    }


def _support_polygon_vertices(
    torch: Any,
    lx: Any,
    lz: Any,
    rx: Any,
    rz: Any,
    hw: float = FOOT_HALF_WIDTH_M,
    hl: float = FOOT_HALF_LENGTH_M,
) -> list[tuple[Any, Any]]:
    """Return the 6 CCW vertices of the convex hull of two stance footprints.

    The convex hull of two congruent axis-aligned rectangles centered at L and R
    is the Minkowski sum of segment LR and [-hw, hw] x [-hl, hl], matching
    ``SupportPolygon::from_feet`` in ``crates/foreplay-motion/src/capture_balance.rs``.
    When L and R share X or Z (or coincide), degenerate edges (length <= 1e-6)
    are skipped by ``_support_polygon_query``.
    """
    p_is_l = lx <= rx
    px = torch.where(p_is_l, lx, rx)
    pz = torch.where(p_is_l, lz, rz)
    qx = torch.where(p_is_l, rx, lx)
    qz = torch.where(p_is_l, rz, lz)
    neg_diag = pz > qz
    return [
        (torch.where(neg_diag, qx - hw, px - hw), torch.where(neg_diag, qz - hl, pz - hl)),
        (torch.where(neg_diag, qx + hw, px + hw), torch.where(neg_diag, qz - hl, pz - hl)),
        (qx + hw, torch.where(neg_diag, qz + hl, qz - hl)),
        (torch.where(neg_diag, px + hw, qx + hw), torch.where(neg_diag, pz + hl, qz + hl)),
        (torch.where(neg_diag, px - hw, qx - hw), torch.where(neg_diag, pz + hl, qz + hl)),
        (px - hw, torch.where(neg_diag, pz - hl, pz + hl)),
    ]


def _support_polygon_stats(
    torch: Any,
    lx: Any,
    lz: Any,
    rx: Any,
    rz: Any,
) -> tuple[Any, Any, list[tuple[Any, Any]]]:
    """Compute midpoint center and convex hull vertices for two stance feet."""
    cx = 0.5 * (lx + rx)
    cz = 0.5 * (lz + rz)
    verts = _support_polygon_vertices(torch, lx, lz, rx, rz)
    return cx, cz, verts


def _support_polygon_query(
    torch: Any,
    px: Any,
    pz: Any,
    verts: Sequence[tuple[Any, Any]],
) -> tuple[Any, Any, Any]:
    """Exact signed distance (positive inside) and nearest point on a CCW hull.

    Mirrors ``SupportPolygon::signed_distance_xz`` and ``nearest_point_xz`` in
    ``crates/foreplay-motion/src/capture_balance.rs``.
    """
    big = torch.full_like(px, 1e9)
    ones = torch.ones_like(px)
    min_signed = big
    min_dist_sq = big
    best_x = px
    best_z = pz
    n = len(verts)

    for i in range(n):
        ax, az = verts[i]
        bx, bz = verts[(i + 1) % n]
        ex = bx - ax
        ez = bz - az
        denom = ex * ex + ez * ez
        valid = denom > 1e-12
        safe_denom = torch.where(valid, denom, ones)
        safe_len = torch.sqrt(safe_denom)
        nx = -ez / safe_len
        nz = ex / safe_len
        signed = (px - ax) * nx + (pz - az) * nz
        min_signed = torch.minimum(min_signed, torch.where(valid, signed, big))

        t = torch.clamp(((px - ax) * ex + (pz - az) * ez) / safe_denom, 0.0, 1.0)
        qx = ax + ex * t
        qz = az + ez * t
        dx = px - qx
        dz = pz - qz
        d_sq = torch.where(valid, dx * dx + dz * dz, big)
        closer = d_sq < min_dist_sq
        min_dist_sq = torch.minimum(min_dist_sq, d_sq)
        best_x = torch.where(closer, qx, best_x)
        best_z = torch.where(closer, qz, best_z)

    inside = min_signed >= 0.0
    safe_min_d_sq = torch.where(inside, ones, torch.clamp(min_dist_sq, min=0.0))
    signed_dist = torch.where(inside, min_signed, -torch.sqrt(safe_min_d_sq + 1e-12))
    nearest_x = torch.where(inside, px, best_x)
    nearest_z = torch.where(inside, pz, best_z)
    return signed_dist, nearest_x, nearest_z


def _support_polygon_signed_distance(
    torch: Any,
    px: Any,
    pz: Any,
    verts: Sequence[tuple[Any, Any]],
) -> Any:
    """Exact signed distance to the convex support polygon (positive inside)."""
    signed_dist, _, _ = _support_polygon_query(torch, px, pz, verts)
    return signed_dist


def _support_polygon_nearest_point(
    torch: Any,
    px: Any,
    pz: Any,
    verts: Sequence[tuple[Any, Any]],
) -> tuple[Any, Any]:
    """Return (px, pz) when inside the hull, else the closest boundary point."""
    _, nearest_x, nearest_z = _support_polygon_query(torch, px, pz, verts)
    return nearest_x, nearest_z


def _clamp_vec2_norm(torch: Any, vx: Any, vz: Any, max_norm: Any) -> tuple[Any, Any]:
    """Clamp 2-D vector magnitude preserving direction and interior gradients."""
    norm = torch.sqrt(vx * vx + vz * vz + 1e-12)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return vx * scale, vz * scale


def _select_swing_foot(
    torch: Any,
    lx: Any,
    lz: Any,
    rx: Any,
    rz: Any,
    xi_x: Any,
    xi_z: Any,
    dir_x: Any,
    dir_z: Any,
    *,
    soft_forward: bool,
    max_step_reach_m: float = MAX_STEP_REACH_M,
) -> tuple[Any, Any]:
    """Select swing foot matching ``CaptureBalanceController::start_recovery_step``.

    Returns ``(swing_left, is_lateral)`` where:
    - For lateral steps (``|dir_x| > 0.55 * (|dir_x| + |dir_z|)``), swings the
      fall-side foot unless it already leads the stance foot by more than
      ``0.65 * max_step_reach_m`` along the fall direction, in which case the
      trailing foot is pulled up.
    - For forward/backward steps, swings the trailing foot farther from ``xi``
      (smooth sigmoid when ``soft_forward=True`` for differentiable training,
      exact ``dl_sq >= dr_sq`` comparison when ``soft_forward=False``).
    """
    lateral = torch.abs(dir_x)
    forward = torch.abs(dir_z)
    is_lateral = lateral > STANCE_LANE_LATERAL_RATIO * (lateral + forward)

    max_lead = MAX_LATERAL_LEAD_FRAC * max_step_reach_m
    left_lead = lx - rx
    right_lead = (-rx) - (-lx)
    lat_swing_left = torch.where(dir_x > 0.0, left_lead <= max_lead, right_lead > max_lead)

    dl_sq = (lx - xi_x) ** 2 + (lz - xi_z) ** 2
    dr_sq = (rx - xi_x) ** 2 + (rz - xi_z) ** 2
    if soft_forward:
        fwd_swing_left = torch.sigmoid((dl_sq - dr_sq) / 0.02)
        lat_swing_left_w = torch.where(
            lat_swing_left,
            torch.ones_like(fwd_swing_left),
            torch.zeros_like(fwd_swing_left),
        )
        swing_left = torch.where(is_lateral, lat_swing_left_w, fwd_swing_left)
    else:
        fwd_swing_left = dl_sq >= dr_sq
        swing_left = torch.where(is_lateral, lat_swing_left, fwd_swing_left)
    return swing_left, is_lateral


def _build_features(
    torch: Any,
    com_x: Any,
    com_z: Any,
    vx: Any,
    vz: Any,
    xi_x: Any,
    xi_z: Any,
    cx: Any,
    cz: Any,
    margin: Any,
    ang_x: Any,
    ang_z: Any,
    ang_vx: Any,
    ang_vz: Any,
    mu: Any,
    slope_x: Any,
    slope_z: Any,
) -> Any:
    """Assemble the exact 14-D policy input vector matching BalancePolicyInput."""
    return torch.stack(
        [
            com_x - cx,
            com_z - cz,
            vx,
            vz,
            xi_x - cx,
            xi_z - cz,
            margin,
            mu,
            ang_x,
            ang_z,
            ang_vx,
            ang_vz,
            slope_x,
            slope_z,
        ],
        dim=1,
    )


def _rollout_differentiable(
    torch: Any,
    scenarios: dict[str, Any],
    model: Any | None,
    mean: Any,
    scale: Any,
    steps: int = ROLLOUT_STEPS,
    dt: float = ROLLOUT_DT_S,
    collect_features: bool = False,
) -> tuple[Any, list[Any]]:
    """Differentiable vectorized LIPM + friction-cone + protective-step rollout."""
    mu = scenarios["mu"]
    slope_x = scenarios["slope_x"]
    slope_z = scenarios["slope_z"]
    step_h = scenarios["step_h"]
    n_envs = mu.shape[0]
    device = mu.device

    com_x = torch.zeros(n_envs, device=device)
    com_z = torch.zeros(n_envs, device=device)
    vx = scenarios["vx0"].clone()
    vz = scenarios["vz0"].clone()
    ang_x = torch.zeros(n_envs, device=device)
    ang_z = torch.zeros(n_envs, device=device)
    ang_vx = scenarios["ang_vx0"].clone()
    ang_vz = scenarios["ang_vz0"].clone()

    lx = torch.full((n_envs,), STANCE_HALF_WIDTH_M, device=device)
    lz = torch.zeros(n_envs, device=device)
    rx = torch.full((n_envs,), -STANCE_HALF_WIDTH_M, device=device)
    rz = torch.zeros(n_envs, device=device)

    swing_active = torch.zeros(n_envs, device=device)
    swing_u = torch.zeros(n_envs, device=device)
    swing_left_w = torch.full((n_envs,), 0.5, device=device)
    start_x = torch.zeros(n_envs, device=device)
    start_z = torch.zeros(n_envs, device=device)
    target_x = torch.zeros(n_envs, device=device)
    target_z = torch.zeros(n_envs, device=device)
    dur_state = torch.full((n_envs,), BASE_STEP_DURATION_S, device=device)

    a_max = mu * GRAVITY
    a_slope_x = -GRAVITY * torch.sin(slope_x)
    a_slope_z = -GRAVITY * torch.sin(slope_z)
    h_eff = torch.clamp(COM_HEIGHT_M - 0.5 * step_h, 0.55, 1.35)
    omega0 = torch.sqrt(GRAVITY / h_eff)
    omega0_sq = omega0 * omega0
    step_height_dur_factor = 1.0 + 0.6 * torch.abs(step_h)

    fall_loss = torch.zeros((), device=device)
    vel_loss = torch.zeros((), device=device)
    tilt_loss = torch.zeros((), device=device)
    effort_loss = torch.zeros((), device=device)
    margin_loss = torch.zeros((), device=device)
    feat_snapshots: list[Any] = []

    for step_idx in range(steps):
        cx, cz, hull = _support_polygon_stats(torch, lx, lz, rx, rz)
        xi_x = com_x + vx / omega0
        xi_z = com_z + vz / omega0
        margin = _support_polygon_signed_distance(torch, xi_x, xi_z, hull)

        feats = _build_features(
            torch,
            com_x,
            com_z,
            vx,
            vz,
            xi_x,
            xi_z,
            cx,
            cz,
            margin,
            ang_x,
            ang_z,
            ang_vx,
            ang_vz,
            mu,
            slope_x,
            slope_z,
        )
        if collect_features and (step_idx % 8 == 0):
            feat_snapshots.append(feats.detach())

        if model is not None:
            res = model(feats, mean, scale)
            res_dx = res[:, 0]
            res_dz = res[:, 1]
            res_ax = res[:, 2]
            res_az = res[:, 3]
            dur_scale = res[:, 4]
        else:
            res_dx = torch.zeros(n_envs, device=device)
            res_dz = torch.zeros(n_envs, device=device)
            res_ax = torch.zeros(n_envs, device=device)
            res_az = torch.zeros(n_envs, device=device)
            dur_scale = torch.ones(n_envs, device=device)

        # Smooth protective step trigger gate when capture point exits brace margin.
        trigger = torch.sigmoid((-margin - BRACE_MARGIN_M) / 0.04)
        begin_gate = (1.0 - swing_active) * trigger

        to_xi_x = xi_x - cx
        to_xi_z = xi_z - cz
        dist_xi = torch.sqrt(to_xi_x * to_xi_x + to_xi_z * to_xi_z + 1e-8)
        dir_x = to_xi_x / dist_xi
        dir_z = to_xi_z / dist_xi

        new_swing_left, is_lateral = _select_swing_foot(
            torch, lx, lz, rx, rz, xi_x, xi_z, dir_x, dir_z, soft_forward=True
        )

        slip_extra = torch.clamp(STEP_OVERSHOOT_FRICTION_REF - mu, min=0.0) * STEP_OVERSHOOT_SLIP_GAIN_M
        vel_proj = torch.clamp(vx * dir_x + vz * dir_z, min=0.0)
        overshoot = STEP_OVERSHOOT_BASE_M + vel_proj * STEP_OVERSHOOT_VEL_GAIN_S + slip_extra
        desired_x = xi_x + dir_x * overshoot + res_dx
        desired_z = xi_z + dir_z * overshoot + res_dz

        # Keep a natural lateral foot lane on mostly forward/backward steps
        # (matching crates/foreplay-motion/src/capture_balance.rs) to avoid a
        # 12 cm sim-to-runtime shift.
        side = 2.0 * new_swing_left - 1.0  # +1 left, -1 right
        desired_x = torch.where(is_lateral, desired_x, desired_x + side * STANCE_HALF_WIDTH_M)

        cand_start_x = new_swing_left * lx + (1.0 - new_swing_left) * rx
        cand_start_z = new_swing_left * lz + (1.0 - new_swing_left) * rz
        reach_x, reach_z = _clamp_vec2_norm(torch, desired_x - cand_start_x, desired_z - cand_start_z, MAX_STEP_REACH_M)
        cand_target_x = cand_start_x + reach_x
        cand_target_z = cand_start_z + reach_z
        cand_dur = torch.clamp(BASE_STEP_DURATION_S * dur_scale * step_height_dur_factor, 0.14, 0.56)

        start_x = begin_gate * cand_start_x + (1.0 - begin_gate) * start_x
        start_z = begin_gate * cand_start_z + (1.0 - begin_gate) * start_z
        target_x = begin_gate * cand_target_x + (1.0 - begin_gate) * target_x
        target_z = begin_gate * cand_target_z + (1.0 - begin_gate) * target_z
        swing_left_w = begin_gate * new_swing_left + (1.0 - begin_gate) * swing_left_w
        dur_state = begin_gate * cand_dur + (1.0 - begin_gate) * dur_state
        swing_active = torch.clamp(swing_active + begin_gate * (1.0 - swing_active), 0.0, 1.0)

        # Advance swing phase and softly land when swing_u crosses 1.0.
        swing_u_next = swing_u + swing_active * (dt / torch.clamp(dur_state, min=0.12))
        land_gate = swing_active * torch.sigmoid((swing_u_next - 1.0) / 0.08)

        lx = lx + land_gate * swing_left_w * (target_x - lx)
        lz = lz + land_gate * swing_left_w * (target_z - lz)
        rx = rx + land_gate * (1.0 - swing_left_w) * (target_x - rx)
        rz = rz + land_gate * (1.0 - swing_left_w) * (target_z - rz)

        # Vertical step height landing perturbation on angular rate.
        ang_vx = ang_vx + land_gate * (step_h * 0.65)
        ang_vz = ang_vz + land_gate * (step_h * 0.35)

        swing_u = swing_u_next * (1.0 - land_gate)
        swing_active = torch.clamp(swing_active * (1.0 - land_gate), 0.0, 1.0)

        # Analytical double-support COP + hip/CMP feedback blended with single-support swing.
        cx2, cz2, hull2 = _support_polygon_stats(torch, lx, lz, rx, rz)
        p_des_x = xi_x + (xi_x - cx2) * CP_GAIN_BRACE
        p_des_z = xi_z + (xi_z - cz2) * CP_GAIN_BRACE
        cop_x, cop_z = _support_polygon_nearest_point(torch, p_des_x, p_des_z, hull2)

        a_lipm_ds_x = (com_x - cop_x) * omega0_sq
        a_lipm_ds_z = (com_z - cop_z) * omega0_sq
        a_hip_ds_x, a_hip_ds_z = _clamp_vec2_norm(
            torch,
            -vx * HIP_RECOVER_VEL_GAIN - (com_x - cx2) * HIP_RECOVER_POS_GAIN,
            -vz * HIP_RECOVER_VEL_GAIN - (com_z - cz2) * HIP_RECOVER_POS_GAIN,
            HIP_RECOVER_ACCEL_MAX,
        )
        a_ds_x = a_lipm_ds_x + a_hip_ds_x
        a_ds_z = a_lipm_ds_z + a_hip_ds_z

        stance_x = swing_left_w * rx + (1.0 - swing_left_w) * lx
        stance_z = swing_left_w * rz + (1.0 - swing_left_w) * lz
        s_cop_x = torch.clamp(xi_x + (xi_x - stance_x) * CP_GAIN_BRACE, stance_x - FOOT_HALF_WIDTH_M, stance_x + FOOT_HALF_WIDTH_M)
        s_cop_z = torch.clamp(xi_z + (xi_z - stance_z) * CP_GAIN_BRACE, stance_z - FOOT_HALF_LENGTH_M, stance_z + FOOT_HALF_LENGTH_M)
        a_lipm_sw_x = (com_x - s_cop_x) * (omega0_sq * SWING_LIPM_SCALE)
        a_lipm_sw_z = (com_z - s_cop_z) * (omega0_sq * SWING_LIPM_SCALE)
        a_brk_x, a_brk_z = _clamp_vec2_norm(
            torch,
            -vx * SWING_BRAKE_VEL_GAIN,
            -vz * SWING_BRAKE_VEL_GAIN,
            SWING_BRAKE_FRICTION_FRAC * a_max,
        )
        a_sw_x = a_lipm_sw_x + a_brk_x
        a_sw_z = a_lipm_sw_z + a_brk_z

        a_ctrl_x = (1.0 - swing_active) * a_ds_x + swing_active * a_sw_x + res_ax
        a_ctrl_z = (1.0 - swing_active) * a_ds_z + swing_active * a_sw_z + res_az
        a_ctrl_x, a_ctrl_z = _clamp_vec2_norm(torch, a_ctrl_x, a_ctrl_z, a_max)

        ax = a_ctrl_x + a_slope_x
        az = a_ctrl_z + a_slope_z

        # Symplectic Euler / Velocity-Verlet-like update.
        vx = vx + ax * dt
        vz = vz + az * dt
        com_x = com_x + vx * dt
        com_z = com_z + vz * dt

        # Angular spring-damper dynamics with deliberate angular-coupling domain
        # randomization (+/-0.10 * az/ax) absent from the decoupled spring-damper
        # in crates/foreplay-motion/src/capture_balance.rs, training robustness to
        # unmodeled torso pitch/roll induced by horizontal braking acceleration.
        ang_ax = -ang_x * ANGULAR_STIFFNESS - ang_vx * ANGULAR_DAMPING - 0.10 * az
        ang_az = -ang_z * ANGULAR_STIFFNESS - ang_vz * ANGULAR_DAMPING + 0.10 * ax
        ang_vx = torch.clamp(ang_vx + ang_ax * dt, -MAX_ANG_VEL_RPS, MAX_ANG_VEL_RPS)
        ang_vz = torch.clamp(ang_vz + ang_az * dt, -MAX_ANG_VEL_RPS, MAX_ANG_VEL_RPS)
        ang_x = torch.clamp(ang_x + ang_vx * dt, -MAX_INTERNAL_TILT_RAD, MAX_INTERNAL_TILT_RAD)
        ang_z = torch.clamp(ang_z + ang_vz * dt, -MAX_INTERNAL_TILT_RAD, MAX_INTERNAL_TILT_RAD)

        # Accumulate trajectory losses.
        speed = torch.sqrt(vx * vx + vz * vz + 1e-8)
        tilt = torch.sqrt(ang_x * ang_x + ang_z * ang_z + 1e-8)
        xi_x_n = com_x + vx / omega0
        xi_z_n = com_z + vz / omega0
        cp_dist = torch.sqrt((xi_x_n - cx2) ** 2 + (xi_z_n - cz2) ** 2 + 1e-8)

        fall_ind = (
            torch.sigmoid((cp_dist - FALL_CAPTURE_DIST_M) / 0.18)
            + torch.sigmoid((speed - FALL_SPEED_MPS) / 0.45)
            + torch.sigmoid((tilt - FALL_TILT_RAD) / 0.12)
        )
        time_w = 0.5 + 1.5 * (step_idx + 1) / steps
        fall_loss = fall_loss + fall_ind.mean() / steps
        vel_loss = vel_loss + (time_w * (vx * vx + vz * vz)).mean() / steps
        tilt_loss = tilt_loss + (ang_x * ang_x + ang_z * ang_z).mean() / steps
        margin_loss = margin_loss + torch.relu(-margin).mean() / steps
        effort_loss = effort_loss + (
            0.002 * (res_dx * res_dx + res_dz * res_dz).mean()
            + 0.001 * (res_ax * res_ax + res_az * res_az).mean()
            + 0.005 * ((dur_scale - 1.0) ** 2).mean()
        ) / steps

    cx_f, cz_f = 0.5 * (lx + rx), 0.5 * (lz + rz)
    xi_fx = com_x + vx / omega0
    xi_fz = com_z + vz / omega0
    final_xi_err_sq = ((xi_fx - cx_f) ** 2 + (xi_fz - cz_f) ** 2).mean()

    total_loss = (
        6.0 * fall_loss
        + 2.5 * final_xi_err_sq
        + 0.6 * vel_loss
        + 0.4 * tilt_loss
        + 0.8 * margin_loss
        + effort_loss
    )
    return total_loss, feat_snapshots


def _evaluate_discrete(
    torch: Any,
    scenarios: dict[str, Any],
    model: Any | None,
    mean: Any,
    scale: Any,
    steps: int = ROLLOUT_STEPS,
    dt: float = ROLLOUT_DT_S,
) -> dict[str, float]:
    """Evaluate baseline or policy on hard discrete state-machine physics."""
    with torch.no_grad():
        mu = scenarios["mu"]
        slope_x = scenarios["slope_x"]
        slope_z = scenarios["slope_z"]
        step_h = scenarios["step_h"]
        n_envs = mu.shape[0]
        device = mu.device

        com_x = torch.zeros(n_envs, device=device)
        com_z = torch.zeros(n_envs, device=device)
        vx = scenarios["vx0"].clone()
        vz = scenarios["vz0"].clone()
        ang_x = torch.zeros(n_envs, device=device)
        ang_z = torch.zeros(n_envs, device=device)
        ang_vx = scenarios["ang_vx0"].clone()
        ang_vz = scenarios["ang_vz0"].clone()

        lx = torch.full((n_envs,), STANCE_HALF_WIDTH_M, device=device)
        lz = torch.zeros(n_envs, device=device)
        rx = torch.full((n_envs,), -STANCE_HALF_WIDTH_M, device=device)
        rz = torch.zeros(n_envs, device=device)

        # Phases: 0=Balanced, 1=Bracing, 2=Stepping, 3=Recovering, 4=Fallen.
        phase = torch.zeros(n_envs, dtype=torch.int64, device=device)
        swing_left = torch.ones(n_envs, dtype=torch.bool, device=device)
        step_elapsed = torch.zeros(n_envs, device=device)
        step_dur = torch.full((n_envs,), BASE_STEP_DURATION_S, device=device)
        target_x = torch.zeros(n_envs, device=device)
        target_z = torch.zeros(n_envs, device=device)
        ever_fallen = torch.zeros(n_envs, dtype=torch.bool, device=device)
        recovered_time = torch.full((n_envs,), steps * dt, device=device)
        recovered_flag = torch.zeros(n_envs, dtype=torch.bool, device=device)

        a_max = mu * GRAVITY
        a_slope_x = -GRAVITY * torch.sin(slope_x)
        a_slope_z = -GRAVITY * torch.sin(slope_z)
        h_eff = torch.clamp(COM_HEIGHT_M - 0.5 * step_h, 0.55, 1.35)
        omega0 = torch.sqrt(GRAVITY / h_eff)
        omega0_sq = omega0 * omega0
        step_height_dur_factor = 1.0 + 0.6 * torch.abs(step_h)

        for step_idx in range(steps):
            cx, cz, hull = _support_polygon_stats(torch, lx, lz, rx, rz)
            xi_x = com_x + vx / omega0
            xi_z = com_z + vz / omega0
            margin = _support_polygon_signed_distance(torch, xi_x, xi_z, hull)
            speed = torch.sqrt(vx * vx + vz * vz + 1e-12)
            tilt = torch.sqrt(ang_x * ang_x + ang_z * ang_z + 1e-12)
            ang_speed = torch.sqrt(ang_vx * ang_vx + ang_vz * ang_vz + 1e-12)
            cp_dist = torch.sqrt((xi_x - cx) ** 2 + (xi_z - cz) ** 2 + 1e-12)

            if model is not None:
                feats = _build_features(
                    torch,
                    com_x,
                    com_z,
                    vx,
                    vz,
                    xi_x,
                    xi_z,
                    cx,
                    cz,
                    margin,
                    ang_x,
                    ang_z,
                    ang_vx,
                    ang_vz,
                    mu,
                    slope_x,
                    slope_z,
                )
                res = model(feats, mean, scale)
                res_dx, res_dz, res_ax, res_az, dur_scale = (
                    res[:, 0],
                    res[:, 1],
                    res[:, 2],
                    res[:, 3],
                    res[:, 4],
                )
            else:
                res_dx = torch.zeros(n_envs, device=device)
                res_dz = torch.zeros(n_envs, device=device)
                res_ax = torch.zeros(n_envs, device=device)
                res_az = torch.zeros(n_envs, device=device)
                dur_scale = torch.ones(n_envs, device=device)

            # Hard fall thresholds matching capture_balance.rs.
            fall_now = (phase != 4) & (
                (speed > FALL_SPEED_MPS) | (tilt > FALL_TILT_RAD) | (cp_dist > FALL_CAPTURE_DIST_M)
            )
            phase = torch.where(fall_now, torch.full_like(phase, 4), phase)
            ever_fallen = ever_fallen | fall_now

            # Advance active stepping timers and land feet on touchdown.
            stepping = phase == 2
            step_elapsed = torch.where(stepping, step_elapsed + dt, step_elapsed)
            touchdown = stepping & (step_elapsed >= step_dur)
            lx = torch.where(touchdown & swing_left, target_x, lx)
            lz = torch.where(touchdown & swing_left, target_z, lz)
            rx = torch.where(touchdown & (~swing_left), target_x, rx)
            rz = torch.where(touchdown & (~swing_left), target_z, rz)
            ang_vx = torch.where(touchdown, ang_vx + step_h * 0.65, ang_vx)
            ang_vz = torch.where(touchdown, ang_vz + step_h * 0.35, ang_vz)
            phase = torch.where(touchdown, torch.full_like(phase, 3), phase)
            step_elapsed = torch.where(touchdown, torch.zeros_like(step_elapsed), step_elapsed)

            # Recompute support after touchdown.
            cx, cz, hull = _support_polygon_stats(torch, lx, lz, rx, rz)
            xi_x = com_x + vx / omega0
            xi_z = com_z + vz / omega0
            margin = _support_polygon_signed_distance(torch, xi_x, xi_z, hull)

            # Trigger new protective recovery steps when margin < -brace_margin_m.
            need_step = (phase != 2) & (phase != 4) & (margin < -BRACE_MARGIN_M)
            if bool(need_step.any()):
                to_xi_x = xi_x - cx
                to_xi_z = xi_z - cz
                dist_xi = torch.sqrt(to_xi_x * to_xi_x + to_xi_z * to_xi_z + 1e-12)
                dir_x = torch.where(dist_xi > 1e-4, to_xi_x / dist_xi, vx / torch.clamp(speed, min=1e-4))
                dir_z = torch.where(dist_xi > 1e-4, to_xi_z / dist_xi, vz / torch.clamp(speed, min=1e-4))

                pick_left, is_lateral = _select_swing_foot(
                    torch, lx, lz, rx, rz, xi_x, xi_z, dir_x, dir_z, soft_forward=False
                )
                sx = torch.where(pick_left, lx, rx)
                sz = torch.where(pick_left, lz, rz)
                stx = torch.where(pick_left, rx, lx)
                stz = torch.where(pick_left, rz, lz)

                slip_extra = torch.clamp(STEP_OVERSHOOT_FRICTION_REF - mu, min=0.0) * STEP_OVERSHOOT_SLIP_GAIN_M
                vel_proj = torch.clamp(vx * dir_x + vz * dir_z, min=0.0)
                overshoot = STEP_OVERSHOOT_BASE_M + vel_proj * STEP_OVERSHOOT_VEL_GAIN_S + slip_extra
                des_x = xi_x + dir_x * overshoot + res_dx
                des_z = xi_z + dir_z * overshoot + res_dz

                # Keep a natural lateral foot lane on mostly forward/backward steps
                # (matching crates/foreplay-motion/src/capture_balance.rs) to avoid a
                # 12 cm sim-to-runtime shift.
                side = torch.where(pick_left, torch.ones_like(des_x), -torch.ones_like(des_x))
                des_x = torch.where(is_lateral, des_x, des_x + side * STANCE_HALF_WIDTH_M)

                # Minimum foot separation check.
                sep_x = des_x - stx
                sep_z = des_z - stz
                sep_len = torch.sqrt(sep_x * sep_x + sep_z * sep_z + 1e-12)
                too_close = sep_len < MIN_FOOT_SEPARATION_M
                sep_dx = torch.where(sep_len > 1e-4, sep_x / sep_len, side)
                sep_dz = torch.where(sep_len > 1e-4, sep_z / sep_len, torch.zeros_like(sep_z))
                des_x = torch.where(too_close, stx + sep_dx * MIN_FOOT_SEPARATION_M, des_x)
                des_z = torch.where(too_close, stz + sep_dz * MIN_FOOT_SEPARATION_M, des_z)

                reach_x, reach_z = _clamp_vec2_norm(torch, des_x - sx, des_z - sz, MAX_STEP_REACH_M)
                cand_tx = sx + reach_x
                cand_tz = sz + reach_z
                cand_dur = torch.clamp(BASE_STEP_DURATION_S * dur_scale * step_height_dur_factor, 0.14, 0.56)

                swing_left = torch.where(need_step, pick_left, swing_left)
                target_x = torch.where(need_step, cand_tx, target_x)
                target_z = torch.where(need_step, cand_tz, target_z)
                step_dur = torch.where(need_step, cand_dur, step_dur)
                step_elapsed = torch.where(need_step, torch.zeros_like(step_elapsed), step_elapsed)
                phase = torch.where(need_step, torch.full_like(phase, 2), phase)

            # Balanced / Bracing / Recovering hysteresis.
            phase = torch.where(
                (phase == 0) & ((margin < BRACE_MARGIN_M) | (speed > BRACE_SPEED_MPS)),
                torch.full_like(phase, 1),
                phase,
            )
            settle_brace = (phase == 1) & (margin >= BRACE_MARGIN_M) & (speed <= SETTLE_SPEED_MPS)
            settle_rec = (
                (phase == 3)
                & (margin >= BRACE_MARGIN_M)
                & (speed <= SETTLE_SPEED_MPS)
                & (tilt < RECOVER_TILT_SETTLE_RAD)
                & (ang_speed < RECOVER_ANG_VEL_SETTLE_RAD)
            )
            settled_now = (~ever_fallen) & (settle_brace | settle_rec | ((phase == 0) & (speed <= SETTLE_SPEED_MPS)))
            phase = torch.where(settle_brace | settle_rec, torch.zeros_like(phase), phase)
            newly_recovered = settled_now & (~recovered_flag) & (step_idx >= 3)
            recovered_time = torch.where(newly_recovered, torch.full_like(recovered_time, (step_idx + 1) * dt), recovered_time)
            recovered_flag = recovered_flag | newly_recovered

            # Horizontal acceleration per phase.
            cop_x, cop_z = _support_polygon_nearest_point(
                torch,
                xi_x + (xi_x - cx) * CP_GAIN_BRACE,
                xi_z + (xi_z - cz) * CP_GAIN_BRACE,
                hull,
            )
            a_ds_lipm_x = (com_x - cop_x) * omega0_sq
            a_ds_lipm_z = (com_z - cop_z) * omega0_sq

            a_hip_b_x, a_hip_b_z = _clamp_vec2_norm(
                torch,
                -vx * HIP_BRACE_VEL_GAIN - (com_x - cx) * HIP_BRACE_POS_GAIN,
                -vz * HIP_BRACE_VEL_GAIN - (com_z - cz) * HIP_BRACE_POS_GAIN,
                HIP_BRACE_ACCEL_MAX,
            )
            a_hip_r_x, a_hip_r_z = _clamp_vec2_norm(
                torch,
                -vx * HIP_RECOVER_VEL_GAIN - (com_x - cx) * HIP_RECOVER_POS_GAIN,
                -vz * HIP_RECOVER_VEL_GAIN - (com_z - cz) * HIP_RECOVER_POS_GAIN,
                HIP_RECOVER_ACCEL_MAX,
            )

            anchor_x = torch.where(swing_left, rx, lx)
            anchor_z = torch.where(swing_left, rz, lz)
            s_cop_x = torch.clamp(xi_x + (xi_x - anchor_x) * CP_GAIN_BRACE, anchor_x - FOOT_HALF_WIDTH_M, anchor_x + FOOT_HALF_WIDTH_M)
            s_cop_z = torch.clamp(xi_z + (xi_z - anchor_z) * CP_GAIN_BRACE, anchor_z - FOOT_HALF_LENGTH_M, anchor_z + FOOT_HALF_LENGTH_M)
            a_sw_lipm_x = (com_x - s_cop_x) * (omega0_sq * SWING_LIPM_SCALE)
            a_sw_lipm_z = (com_z - s_cop_z) * (omega0_sq * SWING_LIPM_SCALE)
            a_brk_x, a_brk_z = _clamp_vec2_norm(
                torch,
                -vx * SWING_BRAKE_VEL_GAIN,
                -vz * SWING_BRAKE_VEL_GAIN,
                SWING_BRAKE_FRICTION_FRAC * a_max,
            )

            raw_x = torch.where(phase == 1, a_ds_lipm_x + a_hip_b_x, a_ds_lipm_x)
            raw_z = torch.where(phase == 1, a_ds_lipm_z + a_hip_b_z, a_ds_lipm_z)
            raw_x = torch.where(phase == 2, a_sw_lipm_x + a_brk_x, raw_x)
            raw_z = torch.where(phase == 2, a_sw_lipm_z + a_brk_z, raw_z)
            raw_x = torch.where(phase == 3, a_ds_lipm_x + a_hip_r_x, raw_x)
            raw_z = torch.where(phase == 3, a_ds_lipm_z + a_hip_r_z, raw_z)
            raw_x = torch.where(phase == 4, -vx * 4.5, raw_x + res_ax)
            raw_z = torch.where(phase == 4, -vz * 4.5, raw_z + res_az)

            a_ctrl_x, a_ctrl_z = _clamp_vec2_norm(torch, raw_x, raw_z, a_max)
            active_slope = (phase != 4).to(a_ctrl_x.dtype)
            ax = a_ctrl_x + active_slope * a_slope_x
            az = a_ctrl_z + active_slope * a_slope_z

            # Symplectic integration.
            vx = vx + ax * dt
            vz = vz + az * dt
            com_x = com_x + vx * dt
            com_z = com_z + vz * dt

            # Deliberate angular-coupling domain randomization (+/-0.10 * az/ax),
            # absent from the decoupled spring-damper in capture_balance.rs, so
            # evaluation exercises torso pitch/roll under horizontal acceleration.
            ang_ax = -ang_x * ANGULAR_STIFFNESS - ang_vx * ANGULAR_DAMPING - 0.10 * az
            ang_az = -ang_z * ANGULAR_STIFFNESS - ang_vz * ANGULAR_DAMPING + 0.10 * ax
            ang_vx = torch.clamp(ang_vx + ang_ax * dt, -MAX_ANG_VEL_RPS, MAX_ANG_VEL_RPS)
            ang_vz = torch.clamp(ang_vz + ang_az * dt, -MAX_ANG_VEL_RPS, MAX_ANG_VEL_RPS)
            ang_x = torch.clamp(ang_x + ang_vx * dt, -MAX_INTERNAL_TILT_RAD, MAX_INTERNAL_TILT_RAD)
            ang_z = torch.clamp(ang_z + ang_vz * dt, -MAX_INTERNAL_TILT_RAD, MAX_INTERNAL_TILT_RAD)

        cx_f, cz_f = 0.5 * (lx + rx), 0.5 * (lz + rz)
        xi_fx = com_x + vx / omega0
        xi_fz = com_z + vz / omega0
        xi_err = torch.sqrt((xi_fx - cx_f) ** 2 + (xi_fz - cz_f) ** 2 + 1e-12)

        ice_mask = mu <= ICE_MU_THRESHOLD
        ice_fall_rate = (
            float(ever_fallen[ice_mask].float().mean().item()) if bool(ice_mask.any()) else 0.0
        )

        return {
            "overall_fall_rate": float(ever_fallen.float().mean().item()),
            "ice_fall_rate": ice_fall_rate,
            "mean_recovery_time_s": float(recovered_time.mean().item()),
            "mean_final_xi_err_m": float(xi_err.mean().item()),
        }


def train_and_export(
    *,
    envs: int,
    eval_envs: int,
    epochs: int,
    lr: float,
    out_dir: Path,
    use_gpu: bool,
    seed: int = TRAIN_SEED,
    eval_seed: int = EVAL_SEED,
) -> dict[str, Any]:
    """Run differentiable training, held-out evaluation, and FPBAL001 export."""
    torch, nn, _ = _import_torch()
    torch.manual_seed(seed)

    if use_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
    elif use_gpu and not torch.cuda.is_available():
        print("warning: --gpu requested but CUDA is unavailable; falling back to CPU", file=sys.stderr)
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    train_scenarios = _sample_scenarios(torch, envs, seed, device)
    eval_scenarios = _sample_scenarios(torch, eval_envs, eval_seed, device)

    # Compute operational normalization stats from baseline analytical rollouts.
    zero_mean = torch.zeros(IN_DIM, device=device)
    unit_scale = torch.ones(IN_DIM, device=device)
    with torch.no_grad():
        _, snapshots = _rollout_differentiable(
            torch,
            train_scenarios,
            model=None,
            mean=zero_mean,
            scale=unit_scale,
            collect_features=True,
        )
        feat_mat = torch.cat(snapshots, dim=0)
        mean_t = feat_mat.mean(dim=0)
        raw_std_t = feat_mat.std(dim=0, unbiased=False)
        guarded_scale_list = sanitize_norm_scale(raw_std_t.cpu().tolist(), eps=ZERO_VAR_EPS)
        scale_t = torch.tensor(guarded_scale_list, dtype=torch.float32, device=device)

    model = build_policy_module(nn).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    # Evaluate exact zero-residual baseline before training.
    baseline_metrics = _evaluate_discrete(torch, eval_scenarios, None, mean_t, scale_t)

    loss_curve: list[float] = []
    for epoch in range(epochs):
        # Resample training torture batch each epoch for generalization across seeds.
        batch_scenarios = (
            train_scenarios
            if epoch == 0
            else _sample_scenarios(torch, envs, seed + epoch * 1009, device)
        )
        optimizer.zero_grad(set_to_none=True)
        loss, _ = _rollout_differentiable(
            torch,
            batch_scenarios,
            model=model,
            mean=mean_t,
            scale=scale_t,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()
        loss_val = float(loss.detach().cpu().item())
        loss_curve.append(loss_val)

        if epoch == 0 or (epoch + 1) % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            print(f"epoch {epoch + 1:4d}/{epochs} | loss={loss_val:.5f} | lr={scheduler.get_last_lr()[0]:.6f}")

    policy_metrics = _evaluate_discrete(torch, eval_scenarios, model, mean_t, scale_t)
    elapsed_s = time.perf_counter() - t0

    metadata_obj: dict[str, Any] = {
        "format": "FPBAL001",
        "version": FPBAL_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "outputs": [
            "dx_step_m",
            "dz_step_m",
            "ax_hip_mps2",
            "az_hip_mps2",
            "step_dur_scale",
        ],
        "envs": envs,
        "eval_envs": eval_envs,
        "epochs": epochs,
        "train_seed": seed,
        "eval_seed": eval_seed,
        "device": str(device),
        "baseline": baseline_metrics,
        "policy": policy_metrics,
    }
    blob = pack_fpbal001(
        mean=mean_t,
        scale=scale_t,
        w1=model.fc1.weight,
        b1=model.fc1.bias,
        w2=model.fc2.weight,
        b2=model.fc2.bias,
        w3=model.fc3.weight,
        b3=model.fc3.bias,
        sources="synthetic:differentiable_lipm_torture_v1",
        metadata=metadata_obj,
    )
    sha256_hex = hashlib.sha256(blob).hexdigest()

    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / ARTIFACT_FILENAME
    metrics_path = out_dir / METRICS_FILENAME
    artifact_path.write_bytes(blob)

    metrics: dict[str, Any] = {
        "format": "FPBAL001",
        "artifact": ARTIFACT_FILENAME,
        "sha256": sha256_hex,
        "bytes": len(blob),
        "loss_curve": loss_curve,
        "baseline": baseline_metrics,
        "policy": policy_metrics,
        "device": str(device),
        "elapsed_s": elapsed_s,
        "envs": envs,
        "eval_envs": eval_envs,
        "epochs": epochs,
        "feature_names": list(FEATURE_NAMES),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    # Sanity round-trip verification against stdlib unpacker.
    roundtrip = unpack_fpbal001(artifact_path.read_bytes())
    assert roundtrip["in_dim"] == IN_DIM and roundtrip["out_dim"] == OUT_DIM
    print(f"saved {artifact_path} ({len(blob)} B, sha256={sha256_hex[:16]}...)")
    print(f"baseline: {baseline_metrics}")
    print(f"policy:   {policy_metrics}")
    return metrics


def _run_dry_run_unit_test(out_dir: Path | None) -> int:
    """Run a tiny CPU rollout when PyTorch is available, else stdlib self-check."""
    try:
        _import_torch()
        has_torch = True
    except ModuleNotFoundError:
        has_torch = False

    if has_torch:
        target = out_dir if out_dir is not None else Path(tempfile.mkdtemp(prefix="fpbal_dryrun_"))
        metrics = train_and_export(
            envs=64,
            eval_envs=64,
            epochs=2,
            lr=3e-3,
            out_dir=target,
            use_gpu=False,
        )
        print(f"dry-run torch rollout ok: sha256={metrics['sha256'][:16]}...")
        return 0

    # Stdlib-only verification when running on a CPU host without PyTorch.
    mean = [0.0] * IN_DIM
    raw_scale = [0.0, 1e-4, 0.5] + [1.0] * (IN_DIM - 3)
    zeros_w1 = [0.0] * (H1_DIM * IN_DIM)
    zeros_b1 = [0.0] * H1_DIM
    zeros_w2 = [0.0] * (H2_DIM * H1_DIM)
    zeros_b2 = [0.0] * H2_DIM
    zeros_w3 = [0.0] * (OUT_DIM * H2_DIM)
    zeros_b3 = [0.0] * OUT_DIM
    blob = pack_fpbal001(
        mean=mean,
        scale=raw_scale,
        w1=zeros_w1,
        b1=zeros_b1,
        w2=zeros_w2,
        b2=zeros_b2,
        w3=zeros_w3,
        b3=zeros_b3,
        metadata={"dry_run": True},
    )
    unpacked = unpack_fpbal001(blob)
    out = predict_stdlib(unpacked, [0.2] * IN_DIM)
    assert out == [0.0, 0.0, 0.0, 0.0, 1.0], f"unexpected zero-init output: {out}"
    print(f"dry-run stdlib self-check ok (torch not installed): {len(blob)} B")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train residual LIPM balance policy (FPBAL001).")
    parser.add_argument("--envs", type=int, default=4096, help="Parallel training environments.")
    parser.add_argument("--eval-envs", type=int, default=1024, help="Held-out evaluation environments.")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs.")
    parser.add_argument("--lr", type=float, default=3e-3, help="AdamW learning rate.")
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="Directory for output artifacts.")
    parser.add_argument("--gpu", action="store_true", help="Prefer CUDA GPU execution.")
    parser.add_argument(
        "--dry-run-unit-test",
        action="store_true",
        help="Run a tiny CPU rollout (or stdlib self-check if torch is missing).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run_unit_test:
        out_dir = args.out_dir if args.out_dir != Path(".") else None
        return _run_dry_run_unit_test(out_dir)

    train_and_export(
        envs=args.envs,
        eval_envs=args.eval_envs,
        epochs=args.epochs,
        lr=args.lr,
        out_dir=args.out_dir,
        use_gpu=args.gpu,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
