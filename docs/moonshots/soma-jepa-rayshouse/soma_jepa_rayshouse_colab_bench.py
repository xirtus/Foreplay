#!/usr/bin/env python3
"""
Pre-Registered Colab T4 Benchmark Suite: Soma-JEPA x RaysHouse (xirtus/soma#70)
================================================================================
Protocol compliance:
- Stratified 80/20 spatial holdout within each room, NOT unseen rooms (deterministic SHA-256 suite hash)
- Equal-parameter / equal-byte (16 KiB) baseline controls
- Built-in J0 falsification controls (full vs shuffled_frames vs untrained_random)
- <= 300s T4 wall-clock cap + JSONL experiment_ledger output (KEEP / KILL)
- Optional Colab AUTO_UNASSIGN guard when running on Google Colab

Experiments:
  Exp A: 16 KiB Multi-Res Trilinear f16x2 Holographic Hash Grid (Instant-NGP style
         4-level spatial + 3-level dense octahedral normal + hashed room tint)
         vs Equal-Byte (16 KiB) Tiny MLP Baseline (strict 80/20 split + .handbook zero-leak)
  Exp B: Epps-Pulley SIGReg + Welford Epistemic Surprise + 4-Frame Causal JEPA
         vs J0 Controls (shuffled_frames, untrained_random) + Shadow-Void E_sv Loss
  Exp C: Zero-Step 16 B ProtoJepaLightRig SLERP + Zero-Backprop Hadamard-8 ZO
         + Silent-DOF Null-Space Sleep Folding vs Naive Overwrite
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

SEED = 20261224
MAX_WALL_S = 300.0
AUTO_UNASSIGN = True


def mix_u32(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32, copy=True)
    x ^= x >> np.uint32(16)
    x = (x * np.uint32(0x7FEB352D)) & np.uint32(0xFFFFFFFF)
    x ^= x >> np.uint32(15)
    x = (x * np.uint32(0x846CA68B)) & np.uint32(0xFFFFFFFF)
    x ^= x >> np.uint32(16)
    return x


def make_synthetic_lightfield_suite(seed: int = SEED) -> Tuple[Dict[str, np.ndarray], str]:
    """Generate deterministic dev + held-out multi-room light-field dataset + SHA-256 hash."""
    rng = np.random.default_rng(seed)
    n_rooms = 6
    samples_per_room = 160
    n_total = n_rooms * samples_per_room

    room_ids = np.repeat(np.arange(n_rooms, dtype=np.int32), samples_per_room)
    pos = rng.uniform(-4.0, 4.0, size=(n_total, 3)).astype(np.float32)
    normal = rng.normal(size=(n_total, 3)).astype(np.float32)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-6)
    sun_dir = np.array([0.45, 0.82, 0.35], dtype=np.float32)
    sun_dir /= np.linalg.norm(sun_dir)

    # Hard .handbook roof slab occludes x < 0.0 -> strictly 0.0 visibility.
    occluded = (pos[:, 0] < 0.0).astype(np.float32)
    ndotl = np.maximum(0.0, normal @ sun_dir)
    vis = (1.0 - occluded) * (0.25 + 0.75 * (ndotl > 0.1).astype(np.float32))

    # Indirect RGB depends on room tint + position cavity eigenmode + sun visibility.
    room_tints = np.array(
        [
            [0.32, 0.28, 0.24],
            [0.22, 0.30, 0.34],
            [0.35, 0.24, 0.20],
            [0.26, 0.32, 0.26],
            [0.30, 0.26, 0.34],
            [0.28, 0.28, 0.22],
        ],
        dtype=np.float32,
    )
    cavity = 0.5 + 0.5 * np.cos(pos[:, 0] * 0.7) * np.cos(pos[:, 2] * 0.7)
    indirect = room_tints[room_ids] * (0.25 + 0.75 * cavity[:, None]) * (0.35 + 0.65 * vis[:, None])

    targets = np.concatenate([vis[:, None], indirect], axis=1).astype(np.float32)
    # Stratified 80% dev / 20% strictly held-out spatial split within each room.
    # Zero held-out samples are ever seen by lobe baking, Hopfield centroids, MLP, or linear fallback.
    idx_local = np.arange(n_total) % samples_per_room
    dev_mask = idx_local < int(samples_per_room * 0.8)
    held_mask = ~dev_mask

    suite = {
        "room_ids": room_ids,
        "pos": pos,
        "normal": normal,
        "occluded": occluded,
        "targets": targets,
        "dev_mask": dev_mask,
        "held_mask": held_mask,
    }
    h = hashlib.sha256()
    for k in sorted(suite.keys()):
        h.update(suite[k].tobytes())
    return suite, h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Exp A: 16 KiB Multi-Res Trilinear f16x2 Holographic Hash Grid vs 16 KiB MLP
# ---------------------------------------------------------------------------

# Exact 8,192 x f16 = 16,384 B (16 KiB) layout matching Rust MultiResHoloGrid16K (v2):
#   VIS_SPATIAL : 128 + 512 + 1024 + 2048 = 3,712 f16 (4-level trilinear hash pyramid)
#   VIS_OCT_DIR : 4x4 + 8x8 + 16x16       =   336 f16 (3-level dense bilinear oct normal)
#   GI_Y        : 128 + 256 + 512 + 1024  = 1,920 f16 (4-level trilinear GI luma pyramid)
#   GI_CO       : 128 + 256 + 512         =   896 f16 (3-level R-B intra-room chroma residual)
#   GI_CG       : 128 + 256 + 512         =   896 f16 (3-level G-0.5*(R+B) chroma residual)
#   ROOM_TINT   : 128 x 3                 =   384 f16 (hashed room RGB tint table)
#   META        : c_vis[2] + cell_sz[8] + vis_k + vis_lo + vis_hi + chroma_en + reserved[34] = 48 f16
MULTI_RES_VIS_CFGS = (
    (8.0, 128, 0x1011A1),
    (4.0, 512, 0x2022B2),
    (2.0, 1024, 0x3033C3),
    (1.0, 2048, 0x4044D4),
)
MULTI_RES_OCT_RES = (4, 8, 16)
MULTI_RES_GI_Y_CFGS = (
    (8.0, 128, 0x7077E7),
    (4.0, 256, 0x8088F8),
    (2.0, 512, 0x909909),
    (1.0, 1024, 0xA0AA1A),
)
MULTI_RES_CHROMA_CFGS = (
    (8.0, 128, 0xB0BB2B),
    (4.0, 256, 0xC0CC3C),
    (2.0, 512, 0xD0DD4D),
)
MULTI_RES_ROOM_SLOTS = 128
MULTI_RES_META_SLOTS = 48
MULTI_RES_TOTAL_F16_SLOTS = 8192


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _scatter_add(idx_flat: np.ndarray, vals_flat: np.ndarray, n_params: int) -> np.ndarray:
    return np.bincount(idx_flat, weights=vals_flat, minlength=n_params).astype(np.float32, copy=False)


def _cg_sparse_ridge(
    idx: np.ndarray,
    w: np.ndarray,
    scale: np.ndarray,
    y: np.ndarray,
    n_params: int,
    lam: float,
    iters: int = 14,
) -> np.ndarray:
    """Matrix-free primal CG on (Phi_s^T Phi_s + lam I) x = Phi_s^T y (bincount accelerated)."""
    ws = w * scale[:, None]
    idx_flat = idx.ravel()
    b_vec = _scatter_add(idx_flat, (ws * y[:, None]).ravel(), n_params)
    x = np.zeros(n_params, dtype=np.float32)
    r = b_vec.copy()
    p = r.copy()
    rs_old = float(np.dot(r, r))
    if rs_old < 1e-12:
        return x
    for _ in range(iters):
        pred = (p[idx] * ws).sum(axis=1)
        ap = _scatter_add(idx_flat, (ws * pred[:, None]).ravel(), n_params)
        ap += lam * p
        denom = float(np.dot(p, ap))
        if denom < 1e-12:
            break
        alpha = rs_old / denom
        x += alpha * p
        r -= alpha * ap
        rs_new = float(np.dot(r, r))
        if rs_new < 1e-8:
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x


def _fit_logistic_sparse(
    idx: np.ndarray,
    w: np.ndarray,
    y_bin: np.ndarray,
    n_params: int,
    lam: float = 0.05,
    steps: int = 10,
    inner_cg: int = 12,
) -> np.ndarray:
    """Matrix-free damped Newton/IRLS logistic regression in logit space (bincount accelerated)."""
    x = np.zeros(n_params, dtype=np.float32)
    idx_flat = idx.ravel()

    def obj(xv: np.ndarray) -> float:
        zv = np.clip((xv[idx] * w).sum(axis=1), -30.0, 30.0)
        bce = float(np.sum(np.log1p(np.exp(zv)) - y_bin * zv))
        return bce + 0.5 * lam * float(np.dot(xv, xv))

    for _ in range(steps):
        z = (x[idx] * w).sum(axis=1)
        p = _sigmoid(z)
        g = _scatter_add(idx_flat, (w * (p - y_bin)[:, None]).ravel(), n_params) + lam * x
        hw = np.maximum(p * (1.0 - p), 1e-4)
        r = -g
        d_vec = np.zeros(n_params, dtype=np.float32)
        pv = r.copy()
        rs_old = float(np.dot(r, r))
        if rs_old < 1e-10:
            break
        for _ in range(inner_cg):
            pred = (pv[idx] * w).sum(axis=1)
            ap = _scatter_add(idx_flat, (w * (hw * pred)[:, None]).ravel(), n_params) + lam * pv
            denom = float(np.dot(pv, ap))
            if denom < 1e-12:
                break
            alpha = rs_old / denom
            d_vec += alpha * pv
            r -= alpha * ap
            rs_new = float(np.dot(r, r))
            if rs_new < 1e-8:
                break
            pv = r + (rs_new / rs_old) * pv
            rs_old = rs_new
        f0 = obj(x)
        step = 1.0
        while step > 0.05:
            xn = x + step * d_vec
            if obj(xn) <= f0:
                x = xn
                break
            step *= 0.5
        else:
            x = x + step * d_vec
    return x


def _grid_hash3(
    ix: np.ndarray,
    iy: np.ndarray,
    iz: np.ndarray,
    mask: int,
    salt: int,
) -> np.ndarray:
    h = mix_u32(
        (ix.astype(np.uint32) * np.uint32(73856093))
        ^ (iy.astype(np.uint32) * np.uint32(19349663))
        ^ (iz.astype(np.uint32) * np.uint32(83492791))
        ^ np.uint32(salt)
    )
    return (h & np.uint32(mask)).astype(np.int32)


def _room_hash(room_ids: np.ndarray, mask: int = MULTI_RES_ROOM_SLOTS - 1) -> np.ndarray:
    return (
        mix_u32(room_ids.astype(np.uint32) * np.uint32(0x9E3779B9) ^ np.uint32(0xA1B2C3D4))
        & np.uint32(mask)
    ).astype(np.int32)


def _trilinear_idx_w(
    pos: np.ndarray,
    cell_size: float,
    table_size: int,
    salt: int,
) -> Tuple[np.ndarray, np.ndarray]:
    g = np.clip(pos / max(cell_size, 0.05), -1.0e6, 1.0e6)
    base = np.floor(g).astype(np.int32)
    f = (g - base).astype(np.float32)
    mask = table_size - 1
    fx0, fx1 = 1.0 - f[:, 0], f[:, 0]
    fy0, fy1 = 1.0 - f[:, 1], f[:, 1]
    fz0, fz1 = 1.0 - f[:, 2], f[:, 2]
    bx, by, bz = base[:, 0], base[:, 1], base[:, 2]
    idx = np.empty((len(pos), 8), dtype=np.int32)
    w = np.empty((len(pos), 8), dtype=np.float32)
    k = 0
    for dz, wz in ((0, fz0), (1, fz1)):
        for dy, wy in ((0, fy0), (1, fy1)):
            wyz = wy * wz
            for dx, wx in ((0, fx0), (1, fx1)):
                idx[:, k] = _grid_hash3(bx + dx, by + dy, bz + dz, mask, salt)
                w[:, k] = wx * wyz
                k += 1
    return idx, w


def _oct_bilinear_idx_w(normal: np.ndarray, res: int) -> Tuple[np.ndarray, np.ndarray]:
    n = np.nan_to_num(normal, nan=0.0, posinf=0.0, neginf=0.0)
    l1 = np.maximum(np.abs(n[:, 0]) + np.abs(n[:, 1]) + np.abs(n[:, 2]), 1e-6)
    ox = n[:, 0] / l1
    oy = n[:, 1] / l1
    neg = n[:, 2] < 0.0
    tx = (1.0 - np.abs(oy)) * np.where(ox >= 0.0, 1.0, -1.0)
    ty = (1.0 - np.abs(ox)) * np.where(oy >= 0.0, 1.0, -1.0)
    u = np.clip(np.where(neg, tx, ox) * 0.5 + 0.5, 0.0, 1.0)
    v = np.clip(np.where(neg, ty, oy) * 0.5 + 0.5, 0.0, 1.0)
    max_coord = float(res - 1) - 1e-4
    gx = np.clip(u * float(res - 1), 0.0, max_coord)
    gy = np.clip(v * float(res - 1), 0.0, max_coord)
    x0 = np.floor(gx).astype(np.int32)
    y0 = np.floor(gy).astype(np.int32)
    fx = (gx - x0).astype(np.float32)
    fy = (gy - y0).astype(np.float32)
    x1 = np.minimum(x0 + 1, res - 1)
    y1 = np.minimum(y0 + 1, res - 1)
    idx = np.stack([y0 * res + x0, y0 * res + x1, y1 * res + x0, y1 * res + x1], axis=1)
    w = np.stack(
        [(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy],
        axis=1,
    ).astype(np.float32)
    return idx, w


def _build_spatial_sparse(
    pos: np.ndarray,
    cfgs: Tuple[Tuple[float, int, int], ...],
) -> Tuple[np.ndarray, np.ndarray, int]:
    pos_clean = np.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)
    off = 0
    ai, aw = [], []
    for cell, table_sz, salt in cfgs:
        i, w = _trilinear_idx_w(pos_clean, cell, table_sz, salt)
        ai.append(i + off)
        aw.append(w)
        off += table_sz
    return np.concatenate(ai, axis=1), np.concatenate(aw, axis=1), off


def _build_oct_sparse(
    normal: np.ndarray,
    resolutions: Tuple[int, ...],
) -> Tuple[np.ndarray, np.ndarray, int]:
    off = 0
    ai, aw = [], []
    for res in resolutions:
        i, w = _oct_bilinear_idx_w(normal, res)
        ai.append(i + off)
        aw.append(w)
        off += res * res
    return np.concatenate(ai, axis=1), np.concatenate(aw, axis=1), off


def _eval_sparse(idx: np.ndarray, w: np.ndarray, table: np.ndarray) -> np.ndarray:
    return (table[idx] * w).sum(axis=1)


def _eval_chromatic_2wall_probe() -> Dict[str, float]:
    """2-wall intra-room chromatic bounce probe (warm red wall at x=-4 vs cool blue at x=+4, same room_id=0)."""
    rng = np.random.default_rng(2026)
    n_tot = 960
    rids = np.zeros(n_tot, dtype=np.int32)
    pos = rng.uniform(-4.0, 4.0, size=(n_tot, 3)).astype(np.float32)
    nrm = rng.normal(size=(n_tot, 3)).astype(np.float32)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-6)
    sun = np.array([0.45, 0.82, 0.35], dtype=np.float32)
    sun /= np.linalg.norm(sun)
    occ = (pos[:, 0] < 0.0).astype(np.float32)
    vis = (1.0 - occ) * (0.25 + 0.75 * (np.maximum(0.0, nrm @ sun) > 0.1).astype(np.float32))
    w_red = np.exp(-((pos[:, 0] + 4.0) / 3.0) ** 2)
    w_blue = np.exp(-((pos[:, 0] - 4.0) / 3.0) ** 2)
    rgb = (
        w_red[:, None] * np.array([0.62, 0.16, 0.08], dtype=np.float32)[None, :]
        + w_blue[:, None] * np.array([0.08, 0.22, 0.64], dtype=np.float32)[None, :]
        + 0.08
    ) * (0.45 + 0.55 * vis[:, None])
    dev = (np.arange(n_tot) % 160) < 128
    held = ~dev

    pos_d, pos_h = pos[dev], pos[held]
    vis_d, vis_h = vis[dev], vis[held]
    y_d, y_h = rgb[dev], rgb[held]
    rd, rh = _room_hash(rids[dev]), _room_hash(rids[held])

    # Baseline scalar GI (v1: single room tint + scalar GI_Y)
    iy_d, wy_d, n_y = _build_spatial_sparse(pos_d, MULTI_RES_GI_Y_CFGS)
    iy_h, wy_h, _ = _build_spatial_sparse(pos_h, MULTI_RES_GI_Y_CFGS)
    ic_d, wc_d, n_c = _build_spatial_sparse(pos_d, MULTI_RES_CHROMA_CFGS)
    ic_h, wc_h, _ = _build_spatial_sparse(pos_h, MULTI_RES_CHROMA_CFGS)
    t_rm = np.zeros((MULTI_RES_ROOM_SLOTS, 3), dtype=np.float32)
    rs0 = int(rd[0])
    t_rm[rs0] = y_d.mean(axis=0)
    c_vis = np.array([0.5, 0.5], dtype=np.float32)
    for _ in range(3):
        tr_lum = t_rm[rd].mean(axis=1)
        vm = c_vis[0] + c_vis[1] * vis_d
        g_y = _cg_sparse_ridge(iy_d, wy_d, vm * tr_lum, y_d.mean(axis=1), n_y, lam=0.20, iters=12)
        gv = np.maximum(_eval_sparse(iy_d, wy_d, g_y), 0.01)
        ta = t_rm[rd]
        bm = np.vstack([np.stack([gv * ta[:, c], gv * vis_d * ta[:, c]], axis=1) for c in range(3)])
        c_vis, *_ = np.linalg.lstsq(bm, np.concatenate([y_d[:, c] for c in range(3)]), rcond=None)
        vm = np.maximum(c_vis[0] + c_vis[1] * vis_d, 0.01)
        sc = gv * vm
        t_rm[rs0] = (sc[:, None] * y_d).sum(axis=0) / (float(np.dot(sc, sc)) + 0.01)

    g_y_q = np.clip(g_y, -16.0, 16.0).astype(np.float16).astype(np.float32)
    t_rm_q = np.clip(t_rm, -16.0, 16.0).astype(np.float16).astype(np.float32)
    base_d = t_rm_q[rd] * (_eval_sparse(iy_d, wy_d, g_y_q) * (c_vis[0] + c_vis[1] * vis_d))[:, None]
    base_h = np.maximum(t_rm_q[rh] * (_eval_sparse(iy_h, wy_h, g_y_q) * (c_vis[0] + c_vis[1] * vis_h))[:, None], 0.0)

    # v2 Co/Cg intra-room chroma residual
    res_d = y_d - base_d
    vm_d = np.maximum(c_vis[0] + c_vis[1] * vis_d, 0.05)
    vm_h = np.maximum(c_vis[0] + c_vis[1] * vis_h, 0.05)
    g_co = np.clip(_cg_sparse_ridge(ic_d, wc_d, vm_d, res_d[:, 0] - res_d[:, 2], n_c, lam=0.25, iters=16), -16.0, 16.0).astype(np.float16).astype(np.float32)
    g_cg = np.clip(_cg_sparse_ridge(ic_d, wc_d, vm_d, res_d[:, 1] - 0.5 * (res_d[:, 0] + res_d[:, 2]), n_c, lam=0.25, iters=16), -16.0, 16.0).astype(np.float16).astype(np.float32)
    co_h = _eval_sparse(ic_h, wc_h, g_co) * vm_h
    cg_h = _eval_sparse(ic_h, wc_h, g_cg) * vm_h
    pred_v2 = np.maximum(
        base_h + np.stack([0.5 * co_h - (1.0 / 3.0) * cg_h, (2.0 / 3.0) * cg_h, -0.5 * co_h - (1.0 / 3.0) * cg_h], axis=1),
        0.0,
    )
    gi_v1 = float(np.sqrt(np.mean((base_h - y_h) ** 2)))
    gi_v2 = float(np.sqrt(np.mean((pred_v2 - y_h) ** 2)))
    rb_v1 = float(np.sqrt(np.mean(((base_h[:, 0] - base_h[:, 2]) - (y_h[:, 0] - y_h[:, 2])) ** 2)))
    rb_v2 = float(np.sqrt(np.mean(((pred_v2[:, 0] - pred_v2[:, 2]) - (y_h[:, 0] - y_h[:, 2])) ** 2)))
    return {
        "chromatic_2wall_gi_v1": round(gi_v1, 5),
        "chromatic_2wall_gi_v2": round(gi_v2, 5),
        "chromatic_2wall_rb_v1": round(rb_v1, 5),
        "chromatic_2wall_rb_v2": round(rb_v2, 5),
    }


def run_exp_a(suite: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Compare 16 KiB Multi-Res Trilinear f16x2 Hash Grid v2 vs equal-byte 16 KiB MLP."""
    n_vis_sp = sum(t for _, t, _ in MULTI_RES_VIS_CFGS)
    n_vis_oct = sum(r * r for r in MULTI_RES_OCT_RES)
    n_gi_y = sum(t for _, t, _ in MULTI_RES_GI_Y_CFGS)
    n_chroma = sum(t for _, t, _ in MULTI_RES_CHROMA_CFGS)
    n_room_f16 = MULTI_RES_ROOM_SLOTS * 3
    total_f16 = n_vis_sp + n_vis_oct + n_gi_y + 2 * n_chroma + n_room_f16 + MULTI_RES_META_SLOTS
    assert total_f16 == MULTI_RES_TOTAL_F16_SLOTS, f"Expected 8192 f16 slots, got {total_f16}"

    pos = suite["pos"]
    normal = suite["normal"]
    rooms = suite["room_ids"]
    targets = suite["targets"]
    occluded = suite["occluded"]
    dev = suite["dev_mask"]
    held = suite["held_mask"]

    pos_dev, n_dev, r_dev, y_dev = pos[dev], normal[dev], rooms[dev], targets[dev]
    pos_held, n_held, r_held, y_held = pos[held], normal[held], rooms[held], targets[held]
    occ_dev, occ_held = occluded[dev], occluded[held]

    # Bake exact 16 KiB Multi-Res Trilinear f16x2 Grid v2 strictly on dev split.
    t0 = time.perf_counter()
    isp_dev, wsp_dev, _ = _build_spatial_sparse(pos_dev, MULTI_RES_VIS_CFGS)
    inr_dev, wnr_dev, _ = _build_oct_sparse(n_dev, MULTI_RES_OCT_RES)
    igi_dev, wgi_dev, _ = _build_spatial_sparse(pos_dev, MULTI_RES_GI_Y_CFGS)
    ich_dev, wch_dev, _ = _build_spatial_sparse(pos_dev, MULTI_RES_CHROMA_CFGS)
    r_idx_dev = _room_hash(r_dev)

    # 1. Auto-select linear vs dual-logistic sharp-edge visibility strictly on internal 80/20 dev split.
    nd = len(pos_dev)
    ival = (np.arange(nd) % 5) == 0
    itr = ~ival
    g_nr_c = np.full(n_vis_oct, 1.0 / len(MULTI_RES_OCT_RES), dtype=np.float32)
    for _ in range(3):
        dn = np.clip(_eval_sparse(inr_dev[itr], wnr_dev[itr], g_nr_c), 0.05, 1.5)
        g_sp_c = _cg_sparse_ridge(isp_dev[itr], wsp_dev[itr], dn, y_dev[itr, 0], n_vis_sp, lam=0.12, iters=12)
        sp = np.clip(_eval_sparse(isp_dev[itr], wsp_dev[itr], g_sp_c), 0.0, 1.5)
        g_nr_c = _cg_sparse_ridge(inr_dev[itr], wnr_dev[itr], sp, y_dev[itr, 0], n_vis_oct, lam=0.08, iters=12)
        sc = max(float(np.percentile(np.abs(_eval_sparse(inr_dev[itr], wnr_dev[itr], g_nr_c)), 95)), 1e-4)
        g_nr_c /= sc
        g_sp_c *= sc
    lin_val = np.clip(_eval_sparse(isp_dev[ival], wsp_dev[ival], g_sp_c) * _eval_sparse(inr_dev[ival], wnr_dev[ival], g_nr_c), 0.0, 1.0)
    best_val_rmse = float(np.sqrt(np.mean((lin_val - y_dev[ival, 0]) ** 2)))
    best_k = 0.0

    y_sp_bin = (y_dev[:, 0] > 0.05).astype(np.float32)
    lit_tr = itr & (y_sp_bin > 0.5)
    lo_tr = float(np.percentile(y_dev[lit_tr, 0], 5))
    hi_tr = float(np.percentile(y_dev[lit_tr, 0], 95))
    span_tr = hi_tr - lo_tr
    z_sp_tr = _fit_logistic_sparse(isp_dev[itr], wsp_dev[itr], y_sp_bin[itr], n_vis_sp, lam=0.05, steps=8, inner_cg=10)
    if span_tr >= 0.05:
        y_dir_tr = np.clip((y_dev[lit_tr, 0] - lo_tr) / span_tr, 0.0, 1.0)
        z_nr_tr = _fit_logistic_sparse(inr_dev[lit_tr], wnr_dev[lit_tr], y_dir_tr, n_vis_oct, lam=0.02, steps=8, inner_cg=10)
        dir_val = lo_tr + span_tr * _sigmoid(_eval_sparse(inr_dev[ival], wnr_dev[ival], z_nr_tr))
    else:
        dir_val = np.full(int(ival.sum()), hi_tr, dtype=np.float32)
    zsp_val = _eval_sparse(isp_dev[ival], wsp_dev[ival], z_sp_tr)
    for k in (1.0, 1.5, 2.0, 2.5, 3.0):
        pv = np.clip(_sigmoid(k * zsp_val) * dir_val, 0.0, 1.0)
        rm = float(np.sqrt(np.mean((pv - y_dev[ival, 0]) ** 2)))
        if rm < best_val_rmse:
            best_val_rmse = rm
            best_k = k

    # Fit winning visibility model on FULL dev split.
    vis_lo, vis_hi = 0.0, 1.0
    if best_k > 0.0:
        lit_all = y_sp_bin > 0.5
        vis_lo = float(np.percentile(y_dev[lit_all, 0], 5))
        vis_hi = float(np.percentile(y_dev[lit_all, 0], 95))
        span = vis_hi - vis_lo
        g_sp = _fit_logistic_sparse(isp_dev, wsp_dev, y_sp_bin, n_vis_sp, lam=0.05, steps=10, inner_cg=12)
        if span >= 0.05:
            y_dir = np.clip((y_dev[lit_all, 0] - vis_lo) / span, 0.0, 1.0)
            g_nr = _fit_logistic_sparse(inr_dev[lit_all], wnr_dev[lit_all], y_dir, n_vis_oct, lam=0.02, steps=10, inner_cg=12)
        else:
            vis_lo = vis_hi
            g_nr = np.zeros(n_vis_oct, dtype=np.float32)
    else:
        g_nr = np.full(n_vis_oct, 1.0 / len(MULTI_RES_OCT_RES), dtype=np.float32)
        for _ in range(4):
            dn = np.clip(_eval_sparse(inr_dev, wnr_dev, g_nr), 0.05, 1.5)
            g_sp = _cg_sparse_ridge(isp_dev, wsp_dev, dn, y_dev[:, 0], n_vis_sp, lam=0.12, iters=14)
            sp = np.clip(_eval_sparse(isp_dev, wsp_dev, g_sp), 0.0, 1.5)
            g_nr = _cg_sparse_ridge(inr_dev, wnr_dev, sp, y_dev[:, 0], n_vis_oct, lam=0.08, iters=14)
            sc = max(float(np.percentile(np.abs(_eval_sparse(inr_dev, wnr_dev, g_nr)), 95)), 1e-4)
            g_nr /= sc
            g_sp *= sc

    g_sp_q = np.clip(g_sp, -16.0, 16.0).astype(np.float16)
    g_nr_q = np.clip(g_nr, -16.0, 16.0).astype(np.float16)
    if best_k > 0.0:
        p_sp_d = _sigmoid(best_k * _eval_sparse(isp_dev, wsp_dev, g_sp_q.astype(np.float32)))
        dir_d = (
            vis_lo + (vis_hi - vis_lo) * _sigmoid(_eval_sparse(inr_dev, wnr_dev, g_nr_q.astype(np.float32)))
            if (vis_hi - vis_lo) >= 0.05
            else vis_hi
        )
        vis_dev_pred = np.clip(p_sp_d * dir_d, 0.0, 1.0)
    else:
        vis_dev_pred = np.clip(
            _eval_sparse(isp_dev, wsp_dev, g_sp_q.astype(np.float32))
            * _eval_sparse(inr_dev, wnr_dev, g_nr_q.astype(np.float32)),
            0.0,
            1.0,
        )

    # 2. Alternating sparse ridge CG for GI_Y: RGB_base = T_room(r) * G_y(p) * (c0 + c1 * vis).
    y_rgb = y_dev[:, 1:]
    y_lum = y_rgb.mean(axis=1)
    t_rm = np.zeros((MULTI_RES_ROOM_SLOTS, 3), dtype=np.float32)
    uniq_r = np.unique(r_idx_dev)
    for rs in uniq_r:
        t_rm[rs] = y_rgb[r_idx_dev == rs].mean(axis=0)
    c_vis = np.array([0.5, 0.5], dtype=np.float32)
    g_gi = np.full(n_gi_y, 0.3 / len(MULTI_RES_GI_Y_CFGS), dtype=np.float32)
    for _ in range(3):
        tr_lum = t_rm[r_idx_dev].mean(axis=1)
        vm = c_vis[0] + c_vis[1] * vis_dev_pred
        g_gi = _cg_sparse_ridge(igi_dev, wgi_dev, vm * tr_lum, y_lum, n_gi_y, lam=0.20, iters=12)
        gi_val = np.maximum(_eval_sparse(igi_dev, wgi_dev, g_gi), 0.01)
        tr_all = t_rm[r_idx_dev]
        b_mat = np.vstack(
            [
                np.stack([gi_val * tr_all[:, c], gi_val * vis_dev_pred * tr_all[:, c]], axis=1)
                for c in range(3)
            ]
        )
        yt = np.concatenate([y_rgb[:, c] for c in range(3)])
        c_vis, *_ = np.linalg.lstsq(b_mat, yt, rcond=None)
        vm = np.maximum(c_vis[0] + c_vis[1] * vis_dev_pred, 0.01)
        scale = gi_val * vm
        for rs in uniq_r:
            m = r_idx_dev == rs
            sm = scale[m]
            t_rm[rs] = (sm[:, None] * y_rgb[m]).sum(axis=0) / (float(np.dot(sm, sm)) + 0.01)

    # 3. Optional intra-room Co/Cg chroma residual (gated by internal 80/20 dev-val >10% gain).
    g_gi_q = np.clip(g_gi, -16.0, 16.0).astype(np.float16)
    t_rm_q = np.clip(t_rm, -16.0, 16.0).astype(np.float16)
    c_vis_q = np.clip(c_vis, -16.0, 16.0).astype(np.float16)
    base_d = t_rm_q.astype(np.float32)[r_idx_dev] * (
        _eval_sparse(igi_dev, wgi_dev, g_gi_q.astype(np.float32))
        * (float(c_vis_q[0]) + float(c_vis_q[1]) * vis_dev_pred)
    )[:, None]
    res_d = y_rgb - base_d
    co_tgt = res_d[:, 0] - res_d[:, 2]
    cg_tgt = res_d[:, 1] - 0.5 * (res_d[:, 0] + res_d[:, 2])
    vm_d = np.maximum(float(c_vis_q[0]) + float(c_vis_q[1]) * vis_dev_pred, 0.05)
    co_tr = _cg_sparse_ridge(ich_dev[itr], wch_dev[itr], vm_d[itr], co_tgt[itr], n_chroma, lam=0.25, iters=14)
    cg_tr = _cg_sparse_ridge(ich_dev[itr], wch_dev[itr], vm_d[itr], cg_tgt[itr], n_chroma, lam=0.25, iters=14)
    co_val = _eval_sparse(ich_dev[ival], wch_dev[ival], co_tr) * vm_d[ival]
    cg_val = _eval_sparse(ich_dev[ival], wch_dev[ival], cg_tr) * vm_d[ival]
    pred_ch_val = np.maximum(
        base_d[ival]
        + np.stack([0.5 * co_val - (1.0 / 3.0) * cg_val, (2.0 / 3.0) * cg_val, -0.5 * co_val - (1.0 / 3.0) * cg_val], axis=1),
        0.0,
    )
    sq_base = float(np.sum((np.maximum(base_d[ival], 0.0) - y_rgb[ival]) ** 2))
    sq_chroma = float(np.sum((pred_ch_val - y_rgb[ival]) ** 2))
    chroma_en = 0.0
    g_co_q = np.zeros(n_chroma, dtype=np.float16)
    g_cg_q = np.zeros(n_chroma, dtype=np.float16)
    if sq_chroma < sq_base * 0.90:
        chroma_en = 1.0
        g_co_q = np.clip(_cg_sparse_ridge(ich_dev, wch_dev, vm_d, co_tgt, n_chroma, lam=0.25, iters=16), -16.0, 16.0).astype(np.float16)
        g_cg_q = np.clip(_cg_sparse_ridge(ich_dev, wch_dev, vm_d, cg_tgt, n_chroma, lam=0.25, iters=16), -16.0, 16.0).astype(np.float16)

    # Pack EVERYTHING into a single exact 8,192 x f16 buffer (16,384 B).
    grid_f16 = np.zeros(MULTI_RES_TOTAL_F16_SLOTS, dtype=np.float16)
    off = 0
    grid_f16[off : off + n_vis_sp] = g_sp_q
    off += n_vis_sp
    grid_f16[off : off + n_vis_oct] = g_nr_q
    off += n_vis_oct
    grid_f16[off : off + n_gi_y] = g_gi_q
    off += n_gi_y
    grid_f16[off : off + n_chroma] = g_co_q
    off += n_chroma
    grid_f16[off : off + n_chroma] = g_cg_q
    off += n_chroma
    grid_f16[off : off + n_room_f16] = t_rm_q.reshape(-1)
    off += n_room_f16
    meta_vals = np.zeros(MULTI_RES_META_SLOTS, dtype=np.float32)
    meta_vals[0:2] = np.clip(c_vis, -16.0, 16.0)
    meta_vals[2:6] = [c for c, _, _ in MULTI_RES_VIS_CFGS]
    meta_vals[6:10] = [c for c, _, _ in MULTI_RES_GI_Y_CFGS]
    meta_vals[10] = best_k
    meta_vals[11] = vis_lo
    meta_vals[12] = vis_hi
    meta_vals[13] = chroma_en
    grid_f16[off : off + MULTI_RES_META_SLOTS] = meta_vals.astype(np.float16)
    grid_bake_ms = (time.perf_counter() - t0) * 1000.0

    # Decode strictly from the packed 16 KiB f16 buffer (zero extra side arrays).
    grid_f32 = grid_f16.astype(np.float32)
    o1 = n_vis_sp
    o2 = o1 + n_vis_oct
    o3 = o2 + n_gi_y
    o4 = o3 + n_chroma
    o5 = o4 + n_chroma
    o6 = o5 + n_room_f16
    dec_vis_sp = grid_f32[0:o1]
    dec_vis_oct = grid_f32[o1:o2]
    dec_gi_y = grid_f32[o2:o3]
    dec_gi_co = grid_f32[o3:o4]
    dec_gi_cg = grid_f32[o4:o5]
    dec_room = grid_f32[o5:o6].reshape(MULTI_RES_ROOM_SLOTS, 3)
    dec_c_vis = grid_f32[o6 : o6 + 2]
    dec_vis_k = float(grid_f32[o6 + 10])
    dec_vis_lo = float(grid_f32[o6 + 11])
    dec_vis_hi = float(grid_f32[o6 + 12])
    dec_chroma_en = float(grid_f32[o6 + 13])

    def eval_grid_prehashed(
        isp: np.ndarray,
        wsp: np.ndarray,
        inr: np.ndarray,
        wnr: np.ndarray,
        igi: np.ndarray,
        wgi: np.ndarray,
        ich: np.ndarray,
        wch: np.ndarray,
        r_idx: np.ndarray,
        occ: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        v_sp = _eval_sparse(isp, wsp, dec_vis_sp)
        v_nr = _eval_sparse(inr, wnr, dec_vis_oct)
        if dec_vis_k > 0.0:
            p_sp = _sigmoid(dec_vis_k * v_sp)
            dir_v = (
                dec_vis_lo + (dec_vis_hi - dec_vis_lo) * _sigmoid(v_nr)
                if (dec_vis_hi - dec_vis_lo) >= 0.05
                else dec_vis_hi
            )
            vis_unc = np.clip(p_sp * dir_v, 0.0, 1.0)
            vis_raw = vis_unc
        else:
            vis_raw = v_sp * v_nr
            vis_unc = np.clip(vis_raw, 0.0, 1.0)
        vis_hb = np.where(occ > 0.5, 0.0, vis_unc)
        gi_base = _eval_sparse(igi, wgi, dec_gi_y)
        vm_unc = dec_c_vis[0] + dec_c_vis[1] * vis_unc
        vm_hb = dec_c_vis[0] + dec_c_vis[1] * vis_hb
        gi_unc = dec_room[r_idx] * (gi_base * vm_unc)[:, None]
        gi_hb = dec_room[r_idx] * (gi_base * vm_hb)[:, None]
        if dec_chroma_en > 0.5:
            co_r = _eval_sparse(ich, wch, dec_gi_co)
            cg_r = _eval_sparse(ich, wch, dec_gi_cg)
            for gi_arr, vm_arr in ((gi_unc, vm_unc), (gi_hb, vm_hb)):
                vm_c = np.maximum(vm_arr, 0.05)
                co = co_r * vm_c
                cg = cg_r * vm_c
                gi_arr[:, 0] += 0.5 * co - (1.0 / 3.0) * cg
                gi_arr[:, 1] += (2.0 / 3.0) * cg
                gi_arr[:, 2] += -0.5 * co - (1.0 / 3.0) * cg
        gi_unc = np.maximum(gi_unc, 0.0)
        gi_hb = np.maximum(gi_hb, 0.0)
        raw_leaks = int(np.sum((occ > 0.5) & (vis_raw > 0.05)))
        pred_unc = np.concatenate([vis_unc[:, None], gi_unc], axis=1)
        pred_hb = np.concatenate([vis_hb[:, None], gi_hb], axis=1)
        return pred_unc, pred_hb, raw_leaks

    isp_held, wsp_held, _ = _build_spatial_sparse(pos_held, MULTI_RES_VIS_CFGS)
    inr_held, wnr_held, _ = _build_oct_sparse(n_held, MULTI_RES_OCT_RES)
    igi_held, wgi_held, _ = _build_spatial_sparse(pos_held, MULTI_RES_GI_Y_CFGS)
    ich_held, wch_held, _ = _build_spatial_sparse(pos_held, MULTI_RES_CHROMA_CFGS)
    r_idx_held = _room_hash(r_held)

    for _ in range(3):
        _ = eval_grid_prehashed(isp_held, wsp_held, inr_held, wnr_held, igi_held, wgi_held, ich_held, wch_held, r_idx_held, occ_held)
    grid_times = []
    for _ in range(20):
        t_inf0 = time.perf_counter()
        preds_held_unc, preds_held, lobe_leaks_unclamped = eval_grid_prehashed(
            isp_held, wsp_held, inr_held, wnr_held, igi_held, wgi_held, ich_held, wch_held, r_idx_held, occ_held
        )
        grid_times.append((time.perf_counter() - t_inf0) * 1000.0)
    lobe_inf_ms = float(np.median(grid_times))

    e2e_times = []
    for _ in range(10):
        t_e0 = time.perf_counter()
        isp_q, wsp_q, _ = _build_spatial_sparse(pos_held, MULTI_RES_VIS_CFGS)
        inr_q, wnr_q, _ = _build_oct_sparse(n_held, MULTI_RES_OCT_RES)
        igi_q, wgi_q, _ = _build_spatial_sparse(pos_held, MULTI_RES_GI_Y_CFGS)
        ich_q, wch_q, _ = _build_spatial_sparse(pos_held, MULTI_RES_CHROMA_CFGS)
        rq = _room_hash(r_held)
        _ = eval_grid_prehashed(isp_q, wsp_q, inr_q, wnr_q, igi_q, wgi_q, ich_q, wch_q, rq, occ_held)
        e2e_times.append((time.perf_counter() - t_e0) * 1000.0)
    lobe_inf_e2e_ms = float(np.median(e2e_times))

    _, preds_dev, _ = eval_grid_prehashed(isp_dev, wsp_dev, inr_dev, wnr_dev, igi_dev, wgi_dev, ich_dev, wch_dev, r_idx_dev, occ_dev)
    lobe_rmse_fit = float(np.sqrt(np.mean((preds_dev - y_dev) ** 2)))
    lobe_rmse_held_unc = float(np.sqrt(np.mean((preds_held_unc - y_held) ** 2)))
    lobe_rmse_held = float(np.sqrt(np.mean((preds_held - y_held) ** 2)))
    vis_rmse_held_unc = float(np.sqrt(np.mean((preds_held_unc[:, 0] - y_held[:, 0]) ** 2)))
    gi_rmse_held = float(np.sqrt(np.mean((preds_held[:, 1:] - y_held[:, 1:]) ** 2)))
    handbook_leaks = int(np.sum((occ_held > 0.5) & (preds_held[:, 0] > 0.0)))
    chroma_probe = _eval_chromatic_2wall_probe()

    # Equal-byte (16 KiB = 4,096 FP32 params) Tiny MLP baseline: 7 -> 60 -> 56 -> 4 (4,124 params)
    feats = np.concatenate([suite["pos"] / 4.0, suite["normal"], suite["room_ids"][:, None] / 6.0], axis=1).astype(np.float32)
    x_dev, x_held = feats[dev], feats[held]
    if HAS_TORCH:
        baseline_kind = "torch-mlp-16k"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(SEED)
        mlp = nn.Sequential(
            nn.Linear(7, 60),
            nn.SiLU(),
            nn.Linear(60, 56),
            nn.SiLU(),
            nn.Linear(56, 4),
        ).to(device)
        mlp_params = sum(p.numel() for p in mlp.parameters())
        opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3)
        xd_t = torch.from_numpy(x_dev).to(device)
        yd_t = torch.from_numpy(y_dev).to(device)
        xh_t = torch.from_numpy(x_held).to(device)
        t_m0 = time.perf_counter()
        for _ in range(180):
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((mlp(xd_t) - yd_t) ** 2)
            loss.backward()
            opt.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        mlp_train_ms = (time.perf_counter() - t_m0) * 1000.0
        with torch.no_grad():
            for _ in range(3):
                _ = mlp(xh_t)
            mlp_times = []
            for _ in range(20):
                t_mi0 = time.perf_counter()
                mlp_pred_held = mlp(xh_t).cpu().numpy()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                mlp_times.append((time.perf_counter() - t_mi0) * 1000.0)
            mlp_pred_dev = mlp(xd_t).cpu().numpy()
        mlp_inf_ms = float(np.median(mlp_times))
        mlp_rmse_fit = float(np.sqrt(np.mean((mlp_pred_dev - y_dev) ** 2)))
        mlp_rmse_held = float(np.sqrt(np.mean((mlp_pred_held - y_held) ** 2)))
        mlp_leaks = int(np.sum((occ_held > 0.5) & (mlp_pred_held[:, 0] > 0.05)))
        speedup = mlp_inf_ms / max(lobe_inf_ms, 1e-4)
        speedup_e2e = mlp_inf_ms / max(lobe_inf_e2e_ms, 1e-4)
        # Strict apples-to-apples gate: must beat MLP by >=10% even WITHOUT .handbook clamp!
        keep = (
            handbook_leaks == 0
            and lobe_rmse_held_unc <= 0.90 * mlp_rmse_held
            and lobe_rmse_held <= 0.90 * mlp_rmse_held
        )
        verdict = "KEEP" if keep else "KILL"
    else:
        baseline_kind = "numpy-linear-fallback-not-16k-mlp"
        mlp_params = x_dev.shape[1] * y_dev.shape[1]
        t_m0 = time.perf_counter()
        w_lin, *_ = np.linalg.lstsq(x_dev, y_dev, rcond=None)
        mlp_train_ms = (time.perf_counter() - t_m0) * 1000.0
        for _ in range(3):
            _ = x_held @ w_lin
        lin_times = []
        for _ in range(20):
            t_mi0 = time.perf_counter()
            mlp_pred_held = x_held @ w_lin
            lin_times.append((time.perf_counter() - t_mi0) * 1000.0)
        mlp_inf_ms = float(np.median(lin_times))
        mlp_pred_dev = x_dev @ w_lin
        mlp_rmse_fit = float(np.sqrt(np.mean((mlp_pred_dev - y_dev) ** 2)))
        mlp_rmse_held = float(np.sqrt(np.mean((mlp_pred_held - y_held) ** 2)))
        mlp_leaks = int(np.sum((occ_held > 0.5) & (mlp_pred_held[:, 0] > 0.05)))
        speedup = mlp_inf_ms / max(lobe_inf_ms, 1e-4)
        speedup_e2e = mlp_inf_ms / max(lobe_inf_e2e_ms, 1e-4)
        verdict = "PENDING_TORCH_MLP"

    return {
        "exp": "ExpA_MultiResHoloGrid16K_vs_MLP16K",
        "architecture": "multi-res-trilinear-v2-dual-logit-chroma-cocg-f16",
        "baseline_kind": baseline_kind,
        "lobe_bytes": int(grid_f16.nbytes),
        "hopfield_extra_bytes": 0,
        "baseline_bytes": mlp_params * 4,
        "vis_sharpness_k": round(dec_vis_k, 2),
        "chroma_enabled": int(dec_chroma_en > 0.5),
        "lobe_rmse_fit": round(lobe_rmse_fit, 5),
        "baseline_rmse_fit": round(mlp_rmse_fit, 5),
        "lobe_rmse_held": round(lobe_rmse_held, 5),
        "lobe_rmse_held_unclamped": round(lobe_rmse_held_unc, 5),
        "baseline_rmse_held": round(mlp_rmse_held, 5),
        "vis_rmse_held_unclamped": round(vis_rmse_held_unc, 5),
        "gi_rmse_held": round(gi_rmse_held, 5),
        **chroma_probe,
        "lobe_bake_ms": round(grid_bake_ms, 2),
        "baseline_train_ms": round(mlp_train_ms, 2),
        "bake_speedup": round(mlp_train_ms / max(grid_bake_ms, 1e-4), 2),
        "lobe_inf_ms": round(lobe_inf_ms, 3),
        "lobe_inf_e2e_ms": round(lobe_inf_e2e_ms, 3),
        "baseline_inf_ms": round(mlp_inf_ms, 3),
        "inf_speedup": round(speedup, 2),
        "inf_speedup_e2e": round(speedup_e2e, 2),
        "handbook_leaks": handbook_leaks,
        "lobe_leaks_unclamped": lobe_leaks_unclamped,
        "baseline_leaks_unclamped": mlp_leaks,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Exp B: Epps-Pulley SIGReg + Welford Surprise + Causal JEPA + J0 Controls
# ---------------------------------------------------------------------------

def epps_pulley_sigreg(z: np.ndarray, num_slices: int = 16, seed: int = SEED) -> float:
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(z.shape[1], num_slices)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True).clip(1e-6)
    proj = z @ dirs  # [B, K]
    t_nodes = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32)
    err = 0.0
    for t in t_nodes:
        emp_re = np.cos(t * proj).mean(axis=0)
        emp_im = np.sin(t * proj).mean(axis=0)
        tgt_re = math.exp(-0.5 * float(t) * float(t))
        err += float(np.mean((emp_re - tgt_re) ** 2 + emp_im ** 2))
    return err / len(t_nodes)


def shadow_void_negative_space_loss(
    pred_luma: np.ndarray,
    ref_luma: np.ndarray,
    direct_lit_mask: np.ndarray,
) -> float:
    """Negative-space shadow-void loss (E_sv) mirroring Rust shadow_void_negative_space_loss."""
    eps = 1e-4
    void_w = np.maximum(1.0 - np.clip(direct_lit_mask, 0.0, 1.0), 0.0)
    mask = void_w > 1e-4
    if not np.any(mask):
        return 0.0
    w = void_w[mask]
    p = np.maximum(pred_luma[mask], eps)
    r = np.maximum(ref_luma[mask], eps)
    lp = np.log(p)
    lr = np.log(r)
    w_sum = float(np.sum(w))
    mean_log_l1 = float(np.sum(w * np.abs(lp - lr)) / w_sum)
    pred_flat = math.exp(
        float(np.clip(np.sum(w * lp) / w_sum - math.log(max(float(np.sum(w * p) / w_sum), eps)), -30.0, 0.0))
    )
    ref_flat = math.exp(
        float(np.clip(np.sum(w * lr) / w_sum - math.log(max(float(np.sum(w * r) / w_sum), eps)), -30.0, 0.0))
    )
    return mean_log_l1 + 0.5 * abs(pred_flat - ref_flat)


def run_exp_b() -> Dict[str, object]:
    """Verify Epps-Pulley SIGReg, Welford epistemic gating, J0 controls, and E_sv loss."""
    rng = np.random.default_rng(SEED + 1)
    dim = 8
    iso = rng.normal(size=(128, dim)).astype(np.float32)
    collapsed = np.full((128, dim), 0.1, dtype=np.float32)
    sigreg_iso = epps_pulley_sigreg(iso)
    sigreg_col = epps_pulley_sigreg(collapsed)

    # Smooth 120-frame camera/sun latent trajectory with realistic foliage/sensor jitter (sigma=0.03)
    # and 3 injected sudden disocclusion anomalies on held-out frames.
    # Disjoint 3-way temporal split: fit=0..40, welford_cal=40..60, held=60..120.
    t = np.arange(120, dtype=np.float32)[:, None] * 0.12
    freqs = (1.0 + 0.2 * np.arange(dim, dtype=np.float32))[None, :]
    traj = np.sin(t * freqs) + rng.normal(scale=0.03, size=(120, dim)).astype(np.float32)
    # Fit per-dim 4-frame causal residual AR(4) predictor strictly on frames 0..40.
    w_pred = np.zeros((4, dim), dtype=np.float32)
    for d in range(dim):
        xd = np.stack([traj[i - 4 : i, d] for i in range(4, 40)], axis=0)
        yd = traj[4:40, d] - traj[3:39, d]
        w_pred[:, d], *_ = np.linalg.lstsq(xd, yd, rcond=None)

    # Held-out frames 60..120
    held = traj[60:].copy()
    anomaly_idx = {20, 35, 48}

    def seq_surprise(seq: np.ndarray, weights: np.ndarray, inject: set[int] | None = None) -> np.ndarray:
        out = []
        for i in range(4, len(seq)):
            ctx = seq[i - 4 : i]  # [4, D]
            pred = seq[i - 1] + np.sum(ctx * weights, axis=0)
            obs = seq[i].copy()
            if inject and i in inject:
                obs += 1.8
            out.append(float(np.linalg.norm(pred - obs)))
        return np.array(out, dtype=np.float32)

    # Calibrate Welford on disjoint frames 40..60 (with causal context 36..40).
    s_cal = seq_surprise(traj[36:60], w_pred)
    s_full = seq_surprise(held, w_pred)
    perm = rng.permutation(len(held))
    s_shuf = seq_surprise(held[perm], w_pred)
    w_rand = rng.normal(scale=0.5, size=w_pred.shape).astype(np.float32)
    s_rand = seq_surprise(held, w_rand)
    j0_ratio = float(min(s_shuf.mean(), s_rand.mean()) / max(s_full.mean(), 1e-6))

    # Calibrate Welford running stats on the separate calibration slice (40..60),
    # then gate held-out sequence (60..120) with injected sudden disocclusion anomalies.
    count = len(s_cal)
    mean = float(s_cal.mean())
    m2 = float(np.sum((s_cal - mean) ** 2))
    s_anom = seq_surprise(held, w_pred, inject=anomaly_idx)
    steady_triggers, steady_total = 0, 0
    anom_caught = 0
    for step, s in enumerate(s_anom):
        frame_idx = step + 4
        std = math.sqrt(m2 / max(count - 1, 1)) if count >= 2 else 0.0
        z = (float(s) - mean) / max(std, 0.02)
        trig = float(s) > 0.02 and z > 2.5
        if frame_idx in anomaly_idx:
            if trig:
                anom_caught += 1
        else:
            steady_total += 1
            if trig:
                steady_triggers += 1
        if not trig:
            count += 1
            d = float(s) - mean
            mean += d / count
            m2 += d * (float(s) - mean)

    steady_rate = steady_triggers / max(steady_total, 1)
    anom_recall = anom_caught / max(len(anomaly_idx), 1)

    # Shadow-void negative-space loss (E_sv) check matching Rust.
    ref_luma = np.array([2.0, 2.0, 0.12, 0.11, 0.13, 0.12], dtype=np.float32)
    direct_mask = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vacuum_void = np.array([2.0, 2.0, 0.001, 0.001, 0.001, 0.001], dtype=np.float32)
    esv_good = shadow_void_negative_space_loss(ref_luma, ref_luma, direct_mask)
    esv_void = shadow_void_negative_space_loss(vacuum_void, ref_luma, direct_mask)

    keep = (
        sigreg_col > 5.0 * sigreg_iso
        and steady_rate <= 0.10
        and anom_recall >= 0.95
        and j0_ratio >= 2.0
        and esv_good < 1e-4
        and esv_void > 3.0
    )
    return {
        "exp": "ExpB_SIGReg_Welford_J0",
        "sigreg_iso": round(sigreg_iso, 5),
        "sigreg_collapsed": round(sigreg_col, 5),
        "welford_split": "fit_0_40__cal_40_60__held_60_120",
        "j0_full_surprise": round(float(s_full.mean()), 5),
        "j0_shuffled_surprise": round(float(s_shuf.mean()), 5),
        "j0_random_surprise": round(float(s_rand.mean()), 5),
        "j0_ratio": round(j0_ratio, 2),
        "steady_fallback_rate": round(steady_rate, 4),
        "anomaly_recall": round(anom_recall, 4),
        "esv_good": round(esv_good, 6),
        "esv_void": round(esv_void, 5),
        "verdict": "KEEP" if keep else "KILL",
    }


# ---------------------------------------------------------------------------
# Exp C: Hadamard-8 ZO Fast-Weights + Silent-DOF Null-Space Sleep Folding
# ---------------------------------------------------------------------------

def hadamard8_matrix() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(3):
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(8.0)


def proto_rig_slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Geodesic SLERP for 16 B ProtoJepaLightRig16B unit quaternions."""
    qa = a / max(float(np.linalg.norm(a)), 1e-8)
    qb = b / max(float(np.linalg.norm(b)), 1e-8)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    t_c = float(np.clip(t, 0.0, 1.0))
    if dot > 0.9995:
        out = qa + t_c * (qb - qa)
        return out / max(float(np.linalg.norm(out)), 1e-8)
    theta = math.acos(min(dot, 1.0))
    sin_t = math.sin(theta)
    wa = math.sin((1.0 - t_c) * theta) / sin_t
    wb = math.sin(t_c * theta) / sin_t
    return wa * qa + wb * qb


def run_exp_c() -> Dict[str, object]:
    """Verify ProtoJepaLightRig16B SLERP, Hadamard-8 ZO, and Silent-DOF Null-Space Sleep."""
    # Zero-step 16 B ProtoJepaLightRig16B SLERP check matching Rust.
    rig_noon = np.array([0.15, 0.25, 0.10, 0.95], dtype=np.float32)
    rig_noon /= np.linalg.norm(rig_noon)
    rig_hearth = np.array([0.65, -0.20, 0.35, 0.64], dtype=np.float32)
    rig_hearth /= np.linalg.norm(rig_hearth)
    rig_mid = proto_rig_slerp(rig_noon, rig_hearth, 0.5)
    slerp_norm_err = float(abs(np.linalg.norm(rig_mid) - 1.0))
    slerp_mid_gain = float(np.clip(0.35 + 1.15 * abs(float(rig_mid[3])), 0.2, 2.0))
    slerp_end_err = float(
        max(
            np.linalg.norm(proto_rig_slerp(rig_noon, rig_hearth, 0.0) - rig_noon),
            np.linalg.norm(proto_rig_slerp(rig_noon, rig_hearth, 1.0) - rig_hearth),
        )
    )

    rng = np.random.default_rng(SEED + 2)
    raw = rng.uniform(0.05, 0.9, size=(64, 4)).astype(np.float32)
    true_gain = np.array([1.15, 1.30, 1.18, 0.92], dtype=np.float32)
    true_bias = np.array([0.04, 0.08, 0.05, 0.02], dtype=np.float32)
    tgt = np.clip(raw * true_gain + true_bias, 0.0, 2.0)

    def apply_p(p: np.ndarray) -> np.ndarray:
        return np.clip(raw * p[4:] + p[:4], 0.0, 2.0)

    p0 = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    init_mse = float(np.mean((apply_p(p0) - tgt) ** 2))

    # Forward-only Hadamard-8 ZO with Titans momentum (0 backward passes)
    h8 = hadamard8_matrix()
    p_zo = p0.copy()
    mom = np.zeros_like(p_zo)
    eps = 1e-2
    for _ in range(50):
        g = np.zeros_like(p_zo)
        for r in range(8):
            lp = float(np.mean((apply_p(p_zo + eps * h8[r]) - tgt) ** 2))
            lm = float(np.mean((apply_p(p_zo - eps * h8[r]) - tgt) ** 2))
            g += ((lp - lm) / (2.0 * eps)) * h8[r]
        mom = 0.8 * mom + 0.2 * g
        p_zo -= 0.35 * mom
    zo_mse = float(np.mean((apply_p(p_zo) - tgt) ** 2))

    # Exact analytic gradient baseline (same 50 steps)
    p_gd = p0.copy()
    mom_gd = np.zeros_like(p_gd)
    for _ in range(50):
        err = apply_p(p_gd) - tgt
        g = np.concatenate([2.0 * err.mean(axis=0), 2.0 * (err * raw).mean(axis=0)]) / 4.0
        mom_gd = 0.8 * mom_gd + 0.2 * g
        p_gd -= 0.35 * mom_gd
    gd_mse = float(np.mean((apply_p(p_gd) - tgt) ** 2))
    zo_gain_ratio = (init_mse - zo_mse) / max(init_mse - gd_mse, 1e-8)

    # Silent-DOF Null-Space Sleep Folding over 8,192-slot lobe.
    base = rng.normal(scale=0.3, size=8192).astype(np.float32)
    # 16 orthonormal protected core-room basis vectors
    prot_raw = rng.normal(size=(16, 8192)).astype(np.float32)
    q_prot, _ = np.linalg.qr(prot_raw.T)  # [8192, 16]
    delta = rng.normal(scale=0.25, size=8192).astype(np.float32)

    naive = base + delta
    naive_core_drift = float(np.linalg.norm(q_prot.T @ (naive - base)) / math.sqrt(16.0))

    # Time the FULL null-space projection + f16 fold together.
    t_fold0 = time.perf_counter()
    proj_delta = delta - q_prot @ (q_prot.T @ delta)
    folded = (base + proj_delta).astype(np.float16).astype(np.float32)
    fold_ms = (time.perf_counter() - t_fold0) * 1000.0
    ns_core_drift = float(np.linalg.norm(q_prot.T @ (folded - base)) / math.sqrt(16.0))

    keep = (
        slerp_norm_err < 1e-5
        and slerp_end_err < 1e-5
        and zo_gain_ratio >= 0.80
        and ns_core_drift <= 0.015
        and ns_core_drift < 0.25 * naive_core_drift
    )
    return {
        "exp": "ExpC_Hadamard8ZO_NullSpaceSleep",
        "slerp_norm_err": round(slerp_norm_err, 7),
        "slerp_end_err": round(slerp_end_err, 7),
        "slerp_mid_gain": round(slerp_mid_gain, 4),
        "init_mse": round(init_mse, 6),
        "zo_mse": round(zo_mse, 6),
        "gd_mse": round(gd_mse, 6),
        "zo_gain_ratio": round(zo_gain_ratio, 4),
        "naive_core_drift": round(naive_core_drift, 5),
        "nullspace_core_drift": round(ns_core_drift, 5),
        "fold_ms": round(fold_ms, 3),
        "verdict": "KEEP" if keep else "KILL",
    }


def main() -> None:
    t_start = time.perf_counter()
    suite, suite_hash = make_synthetic_lightfield_suite(SEED)
    device_name = (
        torch.cuda.get_device_name(0)
        if (HAS_TORCH and torch.cuda.is_available())
        else "cpu-numpy"
    )

    res_a = run_exp_a(suite)
    res_b = run_exp_b()
    res_c = run_exp_c()
    elapsed_s = round(time.perf_counter() - t_start, 2)
    assert elapsed_s <= MAX_WALL_S, f"Exceeded {MAX_WALL_S}s cap: {elapsed_s}s"

    if all(r["verdict"] == "KEEP" for r in (res_a, res_b, res_c)):
        overall = "KEEP"
    elif any(r["verdict"] == "KILL" for r in (res_a, res_b, res_c)):
        overall = "KILL"
    else:
        overall = "PENDING_TORCH_MLP"
    record = {
        "suite_hash": suite_hash,
        "seed": SEED,
        "device": device_name,
        "elapsed_s": elapsed_s,
        "overall_verdict": overall,
        "experiments": [res_a, res_b, res_c],
    }
    print(json.dumps(record, indent=2))

    ledger_path = os.environ.get("SOMA_LEDGER_PATH", "experiment_ledger.jsonl")
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    if AUTO_UNASSIGN and "COLAB_RELEASE_TAG" in os.environ:
        try:
            from google.colab import runtime  # type: ignore

            runtime.unassign()
        except Exception:
            pass


if __name__ == "__main__":
    main()
