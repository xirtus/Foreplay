#!/usr/bin/env python3
"""MatSynth trim dense-truth T3 v1: own displaced-relief silhouette + depth truth.

This is the T3 counterpart of the T1 readouts in
`scripts/matsynth_trim_dense_truth.py` (v1) and
`scripts/matsynth_trim_dense_truth_v2.py` (v2).  It does NOT re-use the POM
UV-shift model as truth.  It builds a real displaced height-field solid over
one owned MatSynth trim region:

    top:    z = H(x, y) = dense(x, y) - min(dense)     [metres above the datum]
    solid:  0 <= z <= H(x, y),  (x, y) in [0, W] x [0, H]

where `dense` is the T1 4x Catmull-Rom upsample (a = -0.5, edge clamp) of the
region's metric 16-bit height.  The geometry therefore inherits the T1 height
INTERPOLATION (no T2 surface exists), but the rendering is a true displaced
solid / ray-height intersection, labelled T3.

Two orthographic cameras (polar 35 deg and 60 deg from the surface normal,
azimuth 90 deg: tilt along +V), 768 px/m at the image scale, 4x supersampling.
Screen x = world X and, with image y increasing down,

    y_down = -Y cos(theta) + z sin(theta)            (orthographic projection)
    a surface at height z shifts by z sin(theta) px along y_down.

The truth renderer is a vectorised column sweep.  For a fixed image column the
height field is a 1-D profile h(s) over the base row s = -Y cos(theta).  A ray
at image row y hits the solid iff there is an s with s + lambda*h(s) >= y
(lambda = sin(theta)); the first hit from the camera is the smallest such s,
giving depth z = (y - s) / lambda.  This is exact for the piecewise-linear
profile used (profile samples every half supersample pixel), no z steps.

Candidates, all rendered with the same sweep, camera and supersampling:
  * authored_flat             - the authored level-0 trim face: zero relief,
                                z = 0 over the 1.0 x 0.5 m rectangle;
  * grid_<k>tex               - sampled displaced displacements on a regular
                                (Nu x Nv) vertex grid (spacing k texels, i.e.
                                k/768 m), heights sampled from the dense T1
                                field, bilinear reconstruction; plus
  * control_constant_mean     - negative control: constant mean height slab;
  * control_v_flipped         - negative control: height field V-flipped.

Metrics: silhouette mask (alpha >= 0.5 after 4x4 downsample of the 4x
supersampled mask), symmetric boundary pixel distance (Euclidean, both
directions pooled), IoU, changed silhouette pixel count (XOR), truth-only
pixels (uncovered truth) and candidate-only area; depth error on commonly
covered pixels (p95 <= 1 mm, RMS <= 1% PTV, max <= 5% PTV; zero depth holes =
no non-finite depth inside the candidate mask) and, separately, on a stated
border subset (drop pixels within 1 output pixel of a silhouette boundary or
of a truth depth jump > 1 mm).  Truth-only pixels are reported as silhouette
mismatch, not gated at zero.  Height error of the sampled displacement grid
against the dense field (RMS <= 1% PTV, max <= 5% PTV).  Thresholds are the
plan's (§4.3 of matsynth-trim-external-reference-review.md), applied at the
stated 768 px/m scale; PTV for the % denominators is the region H0 PTV
(20.3699 mm).

No renderer crate or runtime file is touched.  numpy + Pillow only (no scipy).

Usage:
    python3.14 scripts/matsynth_trim_dense_truth_t3.py \
        --fixture docs/design/matsynth-trim-baseline-fixture \
        --out docs/design/matsynth-trim-dense-truth-t3-v1 \
        --region trim_mid_medieval_blocks_05
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

try:
    import numpy as np
    from PIL import Image, ImageDraw
except ImportError as exc:  # pragma: no cover - environment guard
    sys.stderr.write(
        "matsynth_trim_dense_truth_t3.py needs numpy and Pillow.\n"
        "On this host use: python3.14 scripts/matsynth_trim_dense_truth_t3.py ...\n"
        f"Import error: {exc}\n"
    )
    raise SystemExit(2)

SCHEMA = "foreplay.matsynth_trim_dense_truth_t3_readout"
SCHEMA_VERSION = 1
DEFAULT_REGION = "trim_mid_medieval_blocks_05"
DENSE_SCALE = 4

# Plan thresholds (matsynth-trim-external-reference-review.md §4.3).
SIL_P95_MAX_PX = 1.0
SIL_AREA_MISMATCH_MAX = 0.005       # XOR area / truth mask area
DEPTH_P95_MAX_MM = 1.0
DEPTH_RMS_MAX_FRACTION_PTV = 0.01
DEPTH_MAX_MAX_FRACTION_PTV = 0.05
HEIGHT_RMS_MAX_FRACTION_PTV = 0.01
HEIGHT_MAX_MAX_FRACTION_PTV = 0.05

DEFAULT_PX_PER_M = 768.0            # = fixture texel density
DEFAULT_SUPERSAMPLE = 4
DEFAULT_VIEWS = "35,60"
DEFAULT_PROFILE_SUB = 1               # 1 = exact kink profile; 2 = convergence refinement
MARGIN_PX = 16                      # output pixels on every side
GRID_DIVISIONS = (                  # (label, Nu, Nv) with Nu = 768 / k
    ("grid_8tex", 96, 48),
    ("grid_4tex", 192, 96),
    ("grid_2tex", 384, 192),
    ("grid_1tex", 768, 384),
    ("grid_half_tex", 1536, 768),
)
SELECTED_VISUAL_CANDIDATES = ("flat", "grid_1tex")


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _catmull_rom_weights(t):
    # a = -0.5, standard Catmull-Rom cardinal spline (identical to v1).
    return (
        -0.5 * t**3 + t**2 - 0.5 * t,
        1.5 * t**3 - 2.5 * t**2 + 1.0,
        -1.5 * t**3 + 2.0 * t**2 + 0.5 * t,
        0.5 * t**3 - 0.5 * t**2,
    )


def upsample_axis(a, scale: int, axis: int):
    """Separable Catmull-Rom upsample with edge-clamped samples (v1 helper)."""
    a = np.moveaxis(a, axis, 0)
    n = a.shape[0]
    out_n = n * scale
    s = (np.arange(out_n, dtype=np.float64) + 0.5) / scale - 0.5
    i0 = np.floor(s).astype(np.int64)
    t = s - i0
    out = np.zeros((out_n,) + a.shape[1:], dtype=np.float64)
    for j, w in enumerate(_catmull_rom_weights(t)):
        idx = np.clip(i0 - 1 + j, 0, n - 1)
        out += w.reshape((-1,) + (1,) * (a.ndim - 1)) * a[idx]
    return np.moveaxis(out, 0, axis)


def describe(values) -> dict:
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return {"count": 0, "mean": None, "median": None, "p95": None,
                "p99": None, "max": None}
    return {
        "count": int(v.size),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
        "p99": float(np.percentile(v, 99)),
        "max": float(v.max()),
    }


def verdict_le(value, threshold) -> str:
    return "pass" if float(value) <= float(threshold) else "fail"


# --------------------------------------------------------------------------- #
# height field samplers
# --------------------------------------------------------------------------- #
def make_dense_sampler(z_dense, W, H):
    """Bilinear sampler of the T1-dense height above datum [metres].

    Dense sample (row r, col c) sits at world X = (c+0.5)/Wd*W and
    Y = H - (r+0.5)/Hd*H.  Edge-clamped bilinear (matches the T1 edge clamp).
    """
    z_dense = np.ascontiguousarray(z_dense, dtype=np.float64)
    Hd, Wd = z_dense.shape

    def sampler(X, Y):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        fx = np.clip(X / W * Wd - 0.5, 0.0, Wd - 1.0)
        fy = np.clip((1.0 - Y / H) * Hd - 0.5, 0.0, Hd - 1.0)
        x0 = np.floor(fx).astype(np.int64)
        y0 = np.floor(fy).astype(np.int64)
        x1 = np.minimum(x0 + 1, Wd - 1)
        y1 = np.minimum(y0 + 1, Hd - 1)
        tx = fx - x0
        ty = fy - y0
        a = z_dense[y0, x0]
        b = z_dense[y0, x1]
        c = z_dense[y1, x0]
        d = z_dense[y1, x1]
        return (a + (b - a) * tx) * (1.0 - ty) + (c + (d - c) * tx) * ty

    return sampler


def build_grid_sampler(dense_sampler, W, H, Nu, Nv):
    """Regular (Nu x Nv) vertex grid, heights sampled from the dense field.

    Vertices at X = W*i/Nu, Y = H*j/Nv (Nu+1, Nv+1); piecewise-bilinear
    (tensor-product linear) reconstruction over the cells.  This is the
    "sampled displaced geometry" candidate.
    """
    us = np.linspace(0.0, 1.0, Nu + 1)
    vs = np.linspace(0.0, 1.0, Nv + 1)
    Xg = us[None, :] * W
    Yg = vs[:, None] * H
    grid = dense_sampler(np.broadcast_to(Xg, (Nv + 1, Nu + 1)),
                         np.broadcast_to(Yg, (Nv + 1, Nu + 1)))

    def sampler(X, Y):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        fx = np.clip(X / W * Nu, 0.0, float(Nu))
        fy = np.clip(Y / H * Nv, 0.0, float(Nv))
        x0 = np.minimum(np.floor(fx).astype(np.int64), Nu - 1)
        y0 = np.minimum(np.floor(fy).astype(np.int64), Nv - 1)
        tx = fx - x0
        ty = fy - y0
        a = grid[y0, x0]
        b = grid[y0, x0 + 1]
        c = grid[y0 + 1, x0]
        d = grid[y0 + 1, x0 + 1]
        return (a + (b - a) * tx) * (1.0 - ty) + (c + (d - c) * tx) * ty

    return grid, sampler


def flat_sampler(X, Y):
    return np.zeros(np.broadcast_shapes(np.shape(X), np.shape(Y)), dtype=np.float64)


# --------------------------------------------------------------------------- #
# T3 column-sweep renderer
# --------------------------------------------------------------------------- #
def profile_kinks_s(s_min, cos_t, dense_rows, kinks_Y=None, subdivide=1):
    """Exact kink positions (in s = -Y cos(theta)) for a piecewise-bilinear field.

    Along a fixed image column, h(Y) of a bilinear height grid is piecewise
    linear in Y with kinks at its row boundaries.  The dense field therefore
    has kinks at its row centres (plus the clamped half-cell ends), and a
    sampled grid at its vertex rows.  Sampling at the union gives the exact
    piecewise-linear profile g(s) = s + sin(theta) h(s) - no z steps and no
    missed peaks.
    """
    parts = [np.array([s_min, 0.0], dtype=np.float64)]
    if dense_rows:
        parts.append(s_min + (np.arange(dense_rows, dtype=np.float64) + 0.5) *
                     (-s_min / float(dense_rows)))
    if kinks_Y is not None:
        parts.append(-cos_t * np.asarray(kinks_Y, dtype=np.float64))
    s = np.sort(np.clip(np.concatenate(parts), s_min, 0.0))
    # drop numerical duplicates (tolerance 1e-12 m)
    keep = np.concatenate(([True], np.diff(s) > 1e-12))
    s = s[keep]
    if s[-1] < 0.0:
        s = np.concatenate([s, [0.0]])
    if subdivide > 1:
        left = s[:-1]; right = s[1:]
        fr = np.arange(1, subdivide, dtype=np.float64) / float(subdivide)
        mids = (left[:, None] + (right - left)[:, None] * fr[None, :]).ravel()
        s = np.sort(np.concatenate([s, mids]))
    return s


def render_sweep(sampler, xs, ys, *, W, H, cos_t, sin_t, s_min, dense_rows,
                 kinks_Y=None, subdivide=1, chunk_cols=64):
    """Render the solid height field for one orthographic view.

    xs: supersampled pixel-centre x coordinates (world metres)  [nx_sup]
    ys: supersampled pixel-centre y_down coordinates [ny_sup]
    Image row coordinate y_down = -Y cos(theta) + z sin(theta); base rows
    s = -Y cos(theta) run from s_min = -H cos(theta) (top, Y=H) to 0 (Y=0).

    Returns (mask_sup bool [ny_sup, nx_sup], depth_sup float32 [ny_sup, nx_sup]).
    """
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    nx_sup, ny_sup = xs.size, ys.size
    lam = sin_t
    s = profile_kinks_s(s_min, cos_t, dense_rows, kinks_Y, subdivide)
    n_s = int(s.size)

    mask = np.zeros((ny_sup, nx_sup), dtype=bool)
    depth = np.zeros((ny_sup, nx_sup), dtype=np.float32)
    col_inside = (xs >= 0.0) & (xs <= W)

    for c0 in range(0, nx_sup, chunk_cols):
        cols = slice(c0, min(c0 + chunk_cols, nx_sup))
        Xc = xs[cols]
        C = Xc.size
        X = Xc[:, None]
        Y = -s[None, :] / cos_t
        Yc = np.clip(Y, 0.0, H)
        h = sampler(np.broadcast_to(X, (C, n_s)), np.broadcast_to(Yc, (C, n_s)))
        g = s[None, :] + lam * h
        P = np.maximum.accumulate(g, axis=1)
        for ci in range(C):
            if not col_inside[c0 + ci]:
                continue
            idx = np.searchsorted(P[ci], ys, side="left")
            valid = (ys >= s_min) & (idx < n_s)
            if not valid.any():
                continue
            i = idx[valid]
            yv = ys[valid]
            zv = np.empty(i.size, dtype=np.float64)
            i0 = i == 0
            zv[i0] = (yv[i0] - s_min) / lam
            ii = i[~i0]
            if ii.size:
                q = ~i0
                gprev = g[ci, ii - 1]
                gcur = g[ci, ii]
                s_star = s[ii - 1] + (s[ii] - s[ii - 1]) * (yv[q] - gprev) / (gcur - gprev)
                zv[q] = (yv[q] - s_star) / lam
            zv = np.maximum(zv, 0.0)
            depth[valid, c0 + ci] = zv.astype(np.float32)
            mask[valid, c0 + ci] = True
    return mask, depth


def downsample(mask_sup, depth_sup, ss):
    """4x4 box downsample: alpha coverage, mean depth over covered subpixels."""
    ny, nx = mask_sup.shape
    nyo, nxo = ny // ss, nx // ss
    m = mask_sup[: nyo * ss, : nxo * ss].reshape(nyo, ss, nxo, ss)
    cnt = m.sum(axis=(1, 3)).astype(np.float64)
    alpha = cnt / float(ss * ss)
    d = np.where(m, depth_sup[: nyo * ss, : nxo * ss].reshape(nyo, ss, nxo, ss), 0.0)
    dsum = d.sum(axis=(1, 3)).astype(np.float64)
    depth = np.full((nyo, nxo), np.nan, dtype=np.float64)
    nz = cnt > 0
    depth[nz] = dsum[nz] / cnt[nz]
    return alpha, depth


# --------------------------------------------------------------------------- #
# silhouette metrics
# --------------------------------------------------------------------------- #
def mask_boundary(mask):
    p = np.pad(mask, 1, constant_values=False)
    eroded = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask & ~eroded


def dilate_bool(mask, iterations=1):
    """8-neighbour binary dilation (used for the stated depth-border exclusion)."""
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(int(iterations)):
        p = np.pad(out, 1, constant_values=False)
        out = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] |
               p[1:-1, 2:] | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])
    return out


def depth_jump_mask(depth, common, threshold_m=0.001):
    """Pixels whose truth depth jumps > threshold_m to a 4-neighbour (occlusion fold)."""
    jump = np.zeros(depth.shape, dtype=bool)
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = np.roll(depth, (dr, dc), (0, 1))
        nbc = np.roll(common, (dr, dc), (0, 1))
        jump |= common & nbc & (np.abs(depth - nb) > threshold_m)
    # np.roll wraps; the masks never touch the image edge (margin), so wrap terms are False.
    return jump


def _nearest_dist(a, b, chunk=256):
    """Exact Euclidean distance from every point in a to nearest point in b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    out = np.empty(len(a), dtype=np.float64)
    for s in range(0, len(a), chunk):
        aa = a[s:s + chunk]
        d2 = (aa[:, None, 0] - b[None, :, 0]) ** 2 + (aa[:, None, 1] - b[None, :, 1]) ** 2
        out[s:s + chunk] = np.sqrt(d2.min(axis=1))
    return out


def silhouette_metrics(truth_mask, cand_mask):
    tb = mask_boundary(truth_mask)
    cb = mask_boundary(cand_mask)
    tp = np.argwhere(tb).astype(np.float64)
    cp = np.argwhere(cb).astype(np.float64)
    m = {"truth_boundary_pixels": int(len(tp)),
         "candidate_boundary_pixels": int(len(cp))}
    if len(tp) and len(cp):
        d_ct = _nearest_dist(cp, tp)   # candidate contour -> truth contour
        d_tc = _nearest_dist(tp, cp)   # truth contour -> candidate contour
        sym = np.concatenate([d_ct, d_tc])
        m["contour_distance_px"] = describe(sym)
        m["contour_candidate_to_truth_px"] = describe(d_ct)
        m["contour_truth_to_candidate_px"] = describe(d_tc)
        m["contour_p95_pooled_px"] = float(np.percentile(sym, 95))
        m["contour_p95_worst_direction_px"] = float(max(np.percentile(d_ct, 95),
                                                        np.percentile(d_tc, 95)))
    else:
        m["contour_distance_px"] = {"count": 0, "mean": None, "median": None,
                                    "p95": None, "p99": None, "max": None}
        m["contour_p95_pooled_px"] = None
        m["contour_p95_worst_direction_px"] = None
    inter = int(np.count_nonzero(truth_mask & cand_mask))
    union = int(np.count_nonzero(truth_mask | cand_mask))
    truth_only = int(np.count_nonzero(truth_mask & ~cand_mask))
    cand_only = int(np.count_nonzero(cand_mask & ~truth_mask))
    truth_area = int(np.count_nonzero(truth_mask))
    xor = truth_only + cand_only
    m.update({
        "truth_mask_pixels": truth_area,
        "candidate_mask_pixels": int(np.count_nonzero(cand_mask)),
        "intersection_pixels": inter,
        "union_pixels": union,
        "iou": float(inter / union) if union else None,
        "changed_silhouette_pixels": int(xor),
        "truth_only_pixels_missing_in_candidate": truth_only,
        "candidate_only_pixels_extra": cand_only,
        "mismatch_fraction_of_truth_area": float(xor / truth_area) if truth_area else None,
        "mismatch_fraction_of_image": float(xor / truth_mask.size),
        "iou_pass_equivalent": (float(inter / union) if union else None),
    })
    return m


# --------------------------------------------------------------------------- #
# depth metrics
# --------------------------------------------------------------------------- #
def depth_metrics(truth_depth, cand_depth, common):
    dt = truth_depth[common]
    dc = cand_depth[common]
    diff = dc - dt
    ad = np.abs(diff) * 1000.0  # mm
    if ad.size == 0:
        return {"count": 0}
    return {
        "count": int(ad.size),
        "mean_abs_mm": float(ad.mean()),
        "mean_signed_mm": float(diff.mean() * 1000.0),
        "median_abs_mm": float(np.median(ad)),
        "p95_abs_mm": float(np.percentile(ad, 95)),
        "p99_abs_mm": float(np.percentile(ad, 99)),
        "max_abs_mm": float(ad.max()),
        "rms_mm": float(np.sqrt((diff ** 2).mean()) * 1000.0),
        "count_gt_1mm": int(np.count_nonzero(ad > 1.0)),
        "fraction_gt_1mm": float(np.mean(ad > 1.0)),
    }


def height_metrics(sampler, z_dense, W, H):
    """Height error of a candidate sampler against the dense T1 field (mm)."""
    Hd, Wd = z_dense.shape
    xs = (np.arange(Wd, dtype=np.float64) + 0.5) / Wd * W
    ys = H - (np.arange(Hd, dtype=np.float64) + 0.5) / Hd * H
    X = xs[None, :]
    Y = ys[:, None]
    hc = sampler(np.broadcast_to(X, (Hd, Wd)), np.broadcast_to(Y, (Hd, Wd)))
    diff = hc - z_dense
    ad = np.abs(diff) * 1000.0
    return {
        "sample_count": int(ad.size),
        "mean_signed_mm": float(diff.mean() * 1000.0),
        "mean_abs_mm": float(ad.mean()),
        "rms_mm": float(np.sqrt((diff ** 2).mean()) * 1000.0),
        "p95_abs_mm": float(np.percentile(ad, 95)),
        "p99_abs_mm": float(np.percentile(ad, 99)),
        "max_abs_mm": float(ad.max()),
    }


# --------------------------------------------------------------------------- #
# independent brute-force cross-check of the column sweep
# --------------------------------------------------------------------------- #
def brute_force_check(z_dense_sampler, W, H, cos_t, sin_t, xs, ys, truth_mask,
                      truth_depth, rng, n_rays=400, steps=512, bisect_iters=40):
    """Ray-march along z per selected ray; independent of the sweep algebra.

    For a ray at (x, y_down): at height z the base point is
        Y = (z sin(theta) - y_down) / cos(theta)   [Y up, world metres]
    and the ray is inside the solid iff 0<=Y<=H and z <= h(x, Y).  We scan z
    down from the top (outside), find the first inside level and bisect the
    boundary between the last outside and first inside level.
    """
    ny, nx = truth_depth.shape
    cand = np.argwhere(truth_mask)  # (row, col) of covered pixels
    pick = rng.choice(len(cand), size=min(n_rays, len(cand)), replace=False)
    zmax = float(getattr(brute_force_check, "max_z"))
    zs = np.linspace(zmax, 0.0, steps + 1)
    dmax = 0.0
    mask_mismatch = 0
    outside_wrong = 0
    for k in pick:
        r, c = int(cand[k][0]), int(cand[k][1])
        x = float(xs[c])
        y = float(ys[r])
        Y = (zs * sin_t - y) / cos_t
        inside_dom = (Y >= 0.0) & (Y <= H)
        Yc = np.clip(Y, 0.0, H)
        h = z_dense_sampler(np.full_like(Yc, x), Yc)
        inside = inside_dom & (h >= zs) & (0.0 <= x <= W)
        # first inside scanning from zmax down (index increasing)
        hits = np.nonzero(inside)[0]
        if hits.size == 0:
            mask_mismatch += 1
            continue
        i = int(hits[0])
        lo, hi = zs[i - 1], zs[i]  # lo outside, hi inside (i>=1 since zmax outside)
        if i == 0:
            zstar = float(zs[0])
        else:
            for _ in range(bisect_iters):
                mid = 0.5 * (lo + hi)
                Ym = (mid * sin_t - y) / cos_t
                inm = ((0.0 <= Ym <= H) and (0.0 <= x <= W) and
                       (float(z_dense_sampler(np.array([x]), np.array([Ym]))[0]) >= mid))
                if inm:
                    hi = mid
                else:
                    lo = mid
            zstar = hi
        dmax = max(dmax, abs(zstar - float(truth_depth[r, c])) * 1000.0)
    # Also test a handful of background rays just outside the truth mask.
    bg = np.argwhere(~truth_mask)
    if len(bg):
        pickb = rng.choice(len(bg), size=min(100, len(bg)), replace=False)
        for k in pickb:
            r, c = int(bg[k][0]), int(bg[k][1])
            x = float(xs[c])
            y = float(ys[r])
            Y = (zs * sin_t - y) / cos_t
            inside_dom = (Y >= 0.0) & (Y <= H)
            h = z_dense_sampler(np.full_like(Y, x), np.clip(Y, 0.0, H))
            if np.any(inside_dom & (h >= zs) & (0.0 <= x <= W)):
                outside_wrong += 1
    return {
        "rays_checked_inside": int(min(n_rays, len(cand))),
        "random_seed": int(getattr(brute_force_check, "seed", 0)),
        "z_scan_steps": int(steps),
        "bisection_iterations": int(bisect_iters),
        "max_abs_depth_delta_mm": float(dmax),
        "inside_mask_disagreements": int(mask_mismatch),
        "outside_rays_disagreeing": int(outside_wrong),
    }


# --------------------------------------------------------------------------- #
# visualisation helpers
# --------------------------------------------------------------------------- #
def _to_u16(depth, zmax):
    out = np.zeros(depth.shape, dtype=np.uint16)
    ok = np.isfinite(depth)
    out[ok] = np.clip(np.round(depth[ok] / zmax * 65535.0), 0, 65535).astype(np.uint16)
    return out


def _color_ramp(t):
    """simple 5-stop heat ramp for error maps, t in [0,1]."""
    stops = np.array([[8, 8, 30], [30, 80, 180], [0, 190, 200],
                      [250, 220, 30], [240, 40, 40]], dtype=np.float64)
    x = np.clip(t, 0.0, 1.0) * (len(stops) - 1)
    i = np.minimum(np.floor(x).astype(np.int64), len(stops) - 2)
    f = (x - i)[..., None]
    return (stops[i] * (1 - f) + stops[i + 1] * f).astype(np.uint8)


def silhouette_diff_image(truth_mask, cand_mask):
    img = np.zeros(truth_mask.shape + (3,), dtype=np.uint8)
    img[...] = (10, 10, 12)
    both = truth_mask & cand_mask
    img[both] = (78, 78, 78)
    img[truth_mask & ~cand_mask] = (255, 64, 64)      # truth only / hole
    img[cand_mask & ~truth_mask] = (64, 150, 255)     # candidate only / extra
    return img


def depth_error_image(truth_depth, cand_depth, common, vmax_mm=5.0):
    ad = np.abs(cand_depth - truth_depth) * 1000.0
    img = np.zeros(truth_depth.shape + (3,), dtype=np.uint8)
    t = np.zeros(truth_depth.shape, dtype=np.float64)
    t[common] = np.clip(ad[common] / vmax_mm, 0.0, 1.0)
    img[...] = _color_ramp(t)
    img[~common] = (0, 0, 0)
    return img


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixture", default="docs/design/matsynth-trim-baseline-fixture")
    parser.add_argument("--out", default="docs/design/matsynth-trim-dense-truth-t3-v1")
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--px-per-m", type=float, default=DEFAULT_PX_PER_M,
                        help="output pixels per metre of the orthographic image plane")
    parser.add_argument("--supersample", type=int, default=DEFAULT_SUPERSAMPLE)
    parser.add_argument("--views", default=DEFAULT_VIEWS,
                        help="comma-separated polar angles in degrees")
    parser.add_argument("--profile-sub", type=float, default=DEFAULT_PROFILE_SUB,
                        help="profile samples per supersample pixel along the base row")
    args = parser.parse_args()

    t_start = time.time()
    fixture = Path(args.fixture)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = fixture / "trim_sheet_manifest.json"
    spec_path = fixture / "trim_sheet_spec.json"
    manifest = json.loads(manifest_path.read_text())
    spec = json.loads(spec_path.read_text())

    region = next((r for r in spec["regions"] if r["id"] == args.region), None)
    stat = next((r for r in manifest["regions"] if r["id"] == args.region), None)
    if region is None or stat is None:
        raise SystemExit(f"region {args.region!r} not found in fixture")

    px = region["pixel_rect"]
    x0, y0, rw, rh = px["x"], px["y"], px["width"], px["height"]
    phys = region["physical_rect"]
    W, H = float(phys["width"]), float(phys["height"])
    px_per_m_fixture = rw / W
    texel_m = 1.0 / px_per_m_fixture
    if abs(rh / H - px_per_m_fixture) > 1e-3:
        raise SystemExit("region pixel/physical rectangles disagree about density")

    height_raw = np.asarray(Image.open(fixture / "height16.png"))
    if height_raw.ndim != 2:
        raise SystemExit("height16.png is not a single-channel 16-bit image")
    hmin_g = float(manifest["height"]["min_m"])
    hrange_g = float(manifest["height"]["range_m"])
    height_m = hmin_g + (height_raw.astype(np.float64) / 65535.0) * hrange_g
    h0 = height_m[y0:y0 + rh, x0:x0 + rw].copy()
    ptv_h0 = float(h0.max() - h0.min())

    dense_m = upsample_axis(upsample_axis(h0, DENSE_SCALE, 1), DENSE_SCALE, 0)
    dense_datum = float(dense_m.min())
    z_dense = dense_m - dense_datum
    z_max = float(z_dense.max())
    ptv_geom = z_max
    dense_texel_x = W / z_dense.shape[1]
    dense_texel_y = H / z_dense.shape[0]
    dense_sampler = make_dense_sampler(z_dense, W, H)

    albedo = np.asarray(Image.open(fixture / "albedo_srgb.png").convert("RGB"))
    albedo = albedo[y0:y0 + rh, x0:x0 + rw].astype(np.float64) / 255.0

    # normals of the T1-dense height field for the truth shaded image.
    gt, gx = np.gradient(z_dense)
    gx = gx / dense_texel_x
    gt = gt / dense_texel_y          # height change per metre of image row (down)
    nrm = np.stack([-gx, gt, np.ones_like(z_dense)], axis=2)
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)

    def sample_rgb(img, X, Y):
        Hd, Wd = img.shape[:2]
        fx = np.clip(X / W * Wd - 0.5, 0.0, Wd - 1.0)
        fy = np.clip((1.0 - Y / H) * Hd - 0.5, 0.0, Hd - 1.0)
        x0i = np.floor(fx).astype(np.int64)
        y0i = np.floor(fy).astype(np.int64)
        x1i = np.minimum(x0i + 1, Wd - 1)
        y1i = np.minimum(y0i + 1, Hd - 1)
        tx = fx - x0i
        ty = fy - y0i
        if img.ndim == 2:
            tx = np.broadcast_to(tx, fx.shape)
            ty = np.broadcast_to(ty, fy.shape)
            a = img[y0i, x0i]; b = img[y0i, x1i]; c = img[y1i, x0i]; d = img[y1i, x1i]
            return (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty
        tx = tx[..., None]; ty = ty[..., None]
        a = img[y0i, x0i]; b = img[y0i, x1i]; c = img[y1i, x0i]; d = img[y1i, x1i]
        return (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty

    # Candidate definitions: name -> (sampler, height grid divisions or None,
    #                                    kind, description)
    candidates = {}
    candidates["flat"] = {
        "sampler": flat_sampler, "kind": "authored_flat",
        "description": "authored level-0 trim face, zero relief (z=0); no displacement",
        "grid_divisions": None, "kinks_Y": None,
    }
    for label, Nu, Nv in GRID_DIVISIONS:
        grid, samp = build_grid_sampler(dense_sampler, W, H, Nu, Nv)
        candidates[label] = {
            "sampler": samp, "kind": "sampled_displaced_grid",
            "description": (f"displaced regular grid {Nu}x{Nv} cells (step "
                            f"{W / Nu * 1000:.4g} mm x {H / Nv * 1000:.4g} mm "
                            f"= {768 * W / Nu:.3g} x {384 * H / Nv:.3g} texels), "
                            "heights sampled from the dense T1 field, bilinear"),
            "grid_divisions": [int(Nu), int(Nv)],
            "kinks_Y": np.linspace(0.0, H, Nv + 1),
        }
    mean_h = float(z_dense.mean())
    candidates["control_constant_mean"] = {
        "sampler": (lambda X, Y, c=mean_h: np.full(np.broadcast_shapes(np.shape(X), np.shape(Y)), c)),
        "kind": "negative_control",
        "description": "negative control: constant height at the dense-field mean (no relief)",
        "grid_divisions": None, "kinks_Y": None,
    }
    candidates["control_v_flipped"] = {
        "sampler": (lambda X, Y: dense_sampler(X, H - np.asarray(Y, dtype=np.float64))),
        "kind": "negative_control",
        "description": "negative control: dense height sampled with V flipped",
        "grid_divisions": None, "kinks_Y": None,
    }

    # Height-field errors (view independent), sampled at the dense sample centres.
    for name, c in candidates.items():
        c["height_error"] = height_metrics(c["sampler"], z_dense, W, H)

    view_angles = [float(v) for v in args.views.split(",") if v.strip()]
    ss = int(args.supersample)
    R = float(args.px_per_m)
    margin_m = MARGIN_PX / R
    rng_seed = 20261221

    report = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "date": "2026-12-21",
        "mode": "ENGINE R&D / Wave E G7b",
        "status": "T3 own-asset displaced relief truth - executed, one region, two cameras",
        "truth_class": "T3-displaced-mesh-ray-height",
        "geometry_height_source": "T1-interpolation-defined (4x Catmull-Rom, a=-0.5, edge clamp)",
        "t2_status": "NOT_AVAILABLE (MatSynth grow(n) is resolution-dependent; no analytic evaluator)",
        "aaa_comparison": "NOT_MEASURED: owned procedural fixture, not an AAA asset or capture",
        "command": (
            "python3.14 scripts/matsynth_trim_dense_truth_t3.py "
            f"--fixture {args.fixture} --out {args.out} --region {args.region} "
            f"--px-per-m {args.px_per_m:g} --supersample {ss} --views {args.views} "
            f"--profile-sub {args.profile_sub:g}"
        ),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "pillow": Image.__version__ if hasattr(Image, "__version__") else None,
        },
        "inputs": {
            "fixture_dir": str(fixture),
            "region": args.region,
            "recipe": region.get("material_recipe") or region.get("recipe"),
            "seed": region.get("seed"),
            "pixel_rect": px,
            "physical_rect": phys,
            "px_per_m_fixture": float(px_per_m_fixture),
            "texel_m": float(texel_m),
            "ptv_h0_m": ptv_h0,
            "ptv_h0_mm": ptv_h0 * 1000.0,
            "dense_datum_min_m": dense_datum,
            "dense_geometry_ptv_mm": ptv_geom * 1000.0,
            "dense_overshoot_below_h0_min_mm": (float(h0.min()) - dense_datum) * 1000.0,
            "quantisation_step_mm": hrange_g / 65535.0 * 1000.0,
            "height_decode": "height_m = manifest.height.min_m + u16/65535 * manifest.height.range_m",
            "sha256": {
                "height16.png": sha256_file(fixture / "height16.png"),
                "albedo_srgb.png": sha256_file(fixture / "albedo_srgb.png"),
                "normal_gl.png": sha256_file(fixture / "normal_gl.png"),
                "trim_sheet_manifest.json": sha256_file(manifest_path),
                "trim_sheet_spec.json": sha256_file(spec_path),
            },
        },
        "render_setup": {
            "camera": ("orthographic; polar theta from +Z surface normal; azimuth 90 deg "
                       "(tilt along +V / world +Y); image x = world X; image y_down = "
                       "-Y cos(theta) + z sin(theta)"),
            "polar_degrees": view_angles,
            "px_per_m_output": R,
            "supersample": ss,
            "supersample_px_per_m": R * ss,
            "margin_output_px": MARGIN_PX,
            "profile_sampling": ("exact kink positions of the piecewise-bilinear field "
                                 "along each column (dense row centres + candidate grid rows "
                                 "+ endpoints); no z stepping"),
            "profile_subdivision": int(args.profile_sub),
            "mask_threshold_alpha": 0.5,
            "depth_definition": ("vertical height z (metres) above the geometry datum at "
                                 "the first surface hit along the orthographic view ray; "
                                 "view-ray length = z / cos(theta)"),
            "ptv_for_percent_gates_mm": ptv_h0 * 1000.0,
            "ptv_note": ("plan PTV = max(H0)-min(H0) (20.3699 mm) used for every % gate; "
                         "dense T1 Catmull-Rom overshoot makes the dense geometry range "
                         f"{ptv_geom * 1000:.4f} mm (reported separately)"),
            "boundary_definition": ("mask XOR 4-neighbour erosion (8-connected boundary), "
                                    "Euclidean distance between boundary pixel centres, both "
                                    "directions pooled as one symmetric distribution"),
            "silhouette_mismatch_definition": ("changed (XOR) output mask pixels / truth mask "
                                               "pixels; the 0.5%-of-area-at-0.5-m gate is "
                                               "applied to this fraction"),
            "solid_definition": ("z in [0, H(x,y)] over the rectangle; top is the dense field, "
                                 "side walls are implicit where the datum slices the solid"),
        },
        "thresholds": {
            "silhouette_p95_px": {"value": SIL_P95_MAX_PX,
                                  "source": "external review 4.3 / completion report 6.5"},
            "silhouette_area_mismatch_fraction": {"value": SIL_AREA_MISMATCH_MAX,
                                                   "source": "external review 4.3: mismatch <= 0.5% area at 0.5 m (interpreted as XOR / truth-mask area)"},
            "depth_p95_mm": {"value": DEPTH_P95_MAX_MM, "source": "4.3 M-09 + 6.5"},
            "depth_rms_fraction_of_ptv": {"value": DEPTH_RMS_MAX_FRACTION_PTV, "source": "4.3 6.5"},
            "depth_max_fraction_of_ptv": {"value": DEPTH_MAX_MAX_FRACTION_PTV, "source": "4.3 6.5"},
            "height_rms_fraction_of_ptv": {"value": HEIGHT_RMS_MAX_FRACTION_PTV, "source": "4.3 6.5"},
            "height_max_fraction_of_ptv": {"value": HEIGHT_MAX_MAX_FRACTION_PTV, "source": "4.3 6.5"},
            "coverage_zero_depth_holes": {"value": 0, "source": "4.3 M-09 zero holes: candidate mask pixels with non-finite depth"},
            "truth_pixels_not_covered": {"value": "reported, not a gate", "source": "part of the silhouette mismatch metrics above"},
            "pom_silhouette": {"value": "NOT_MEASURED by policy",
                               "source": "4.3 / 6.5: POM is not a silhouette-capable path"},
        },
        "candidate_definitions": {},
        "views": {},
        "ao": {
            "status": "NOT_MEASURED",
            "reason": ("not built in this readout; no T3 dense AO reference was produced "
                       "(closure-board 'AO if feasible'). The T1 fixture AO map was not "
                       "compared against a T3 AO reference.")
        },
        "not_measured": [
            "normal-angle gate vs T3 geometry (v1/v2 T1 normal readouts remain separate)",
            "AO, GI/shadow, POM self-shadow, performance, temporal",
            "second independent verifier run",
            "external matched-peer / AAA asset or capture (T4)",
            "T2 resolution-invariant procedural surface",
        ],
    }
    for name, c in candidates.items():
        report["candidate_definitions"][name] = {
            "kind": c["kind"], "description": c["description"],
            "grid_divisions": c["grid_divisions"],
            "height_error_vs_dense": c["height_error"],
        }

    xs_global = None
    for theta_deg in view_angles:
        t_view = time.time()
        th = math.radians(theta_deg)
        cth, sth = math.cos(th), math.sin(th)
        s_min = -H * cth
        y_lo = s_min - margin_m
        y_hi = sth * z_max + margin_m
        nx_out = int(math.ceil((W + 2 * margin_m) * R))
        ny_out = int(math.ceil((y_hi - y_lo) * R))
        nx_sup, ny_sup = nx_out * ss, ny_out * ss
        pitch = 1.0 / (R * ss)
        xs = -margin_m + (np.arange(nx_sup, dtype=np.float64) + 0.5) * pitch
        ys = y_lo + (np.arange(ny_sup, dtype=np.float64) + 0.5) * pitch
        view_id = f"view_{int(round(theta_deg))}deg"

        # ---------------- truth -----------------
        dense_rows = z_dense.shape[0]
        tm_sup, td_sup = render_sweep(dense_sampler, xs, ys, W=W, H=H, cos_t=cth,
                                      sin_t=sth, s_min=s_min, dense_rows=dense_rows,
                                      subdivide=int(args.profile_sub))
        t_alpha, t_depth = downsample(tm_sup, td_sup, ss)
        truth_mask = t_alpha >= 0.5

        truth_img = _to_u16(t_depth, z_max)
        Image.fromarray(truth_img).save(out_dir / f"truth_depth_{view_id}.png")
        Image.fromarray((truth_mask.astype(np.uint8) * 255)).save(
            out_dir / f"truth_mask_{view_id}.png")

        # shaded truth image (albedo x N.L) at supersample level, then box mean.
        Xsup = xs[None, :]
        sbase_sup = ys[:, None] - sth * td_sup
        Ybase_sup = -sbase_sup / cth
        ns = sample_rgb(nrm, np.broadcast_to(Xsup, td_sup.shape),
                        np.broadcast_to(Ybase_sup, td_sup.shape))
        alb = sample_rgb(albedo, np.broadcast_to(Xsup, td_sup.shape),
                         np.broadcast_to(Ybase_sup, td_sup.shape))
        light = np.array([-0.32, 0.38, 0.87], dtype=np.float64)
        light /= np.linalg.norm(light)
        ndl = np.clip(ns[..., 0] * light[0] + ns[..., 1] * light[1] + ns[..., 2] * light[2],
                      0.0, 1.0)
        shade = 0.18 + 0.82 * ndl
        rgb_sup = alb * shade[..., None]
        rgb_sup[~tm_sup] = 0.0
        rgb_out = (rgb_sup.reshape(ny_out, ss, nx_out, ss, 3).mean(axis=(1, 3)) * 255.0)
        Image.fromarray(np.clip(np.round(rgb_out), 0, 255).astype(np.uint8)).save(
            out_dir / f"truth_shaded_{view_id}.png")

        # solver convergence: rerun truth at a finer profile step.
        fm_sup, fd_sup = render_sweep(dense_sampler, xs, ys, W=W, H=H, cos_t=cth,
                                      sin_t=sth, s_min=s_min, dense_rows=dense_rows,
                                      subdivide=int(args.profile_sub) * 2)
        conv = {
            "coarser_profile_subdivision": int(args.profile_sub),
            "finer_profile_subdivision": int(args.profile_sub) * 2,
            "supersample_mask_diff_pixels": int(np.count_nonzero(fm_sup != tm_sup)),
            "supersample_depth_max_abs_diff_mm": float(
                np.max(np.abs(fd_sup[fm_sup & tm_sup].astype(np.float64) - td_sup[fm_sup & tm_sup])) * 1000.0
                if np.any(fm_sup & tm_sup) else 0.0),
            "supersample_depth_diff_gt_001mm_pixels": int(
                np.count_nonzero(fm_sup & tm_sup &
                                 (np.abs(fd_sup.astype(np.float64) - td_sup.astype(np.float64)) > 1e-5))),
        }
        # free the finer render buffers after the check
        del fm_sup, fd_sup

        # independent brute-force ray scan on random covered + background pixels
        brute_force_check.max_z = z_max
        brute_force_check.seed = rng_seed + int(round(theta_deg))
        rng = np.random.default_rng(brute_force_check.seed)
        bf = brute_force_check(dense_sampler, W, H, cth, sth, xs, ys,
                               tm_sup, td_sup.astype(np.float64), rng, n_rays=400)
        del rng

        # area sanity: the flat mask area must equal W*H*cos(theta) at this scale
        flat_sil_area_expected = W * H * cth * R * R

        view = {
            "polar_deg": theta_deg,
            "image_size_output_px": [int(nx_out), int(ny_out)],
            "image_size_supersample_px": [int(nx_sup), int(ny_sup)],
            "image_bbox_world_x_m": [float(xs[0] - pitch / 2), float(xs[-1] + pitch / 2)],
            "image_bbox_y_down_m": [float(ys[0] - pitch / 2), float(ys[-1] + pitch / 2)],
            "shift_per_mm_height_px": float(sth * R),
            "height_shift_m_at_max_height_mm": float(sth * z_max * 1000.0),
            "truth_mask_pixels": int(truth_mask.sum()),
            "truth_mask_fraction_of_image": float(truth_mask.mean()),
            "truth_mask_area_m2": float(truth_mask.sum() / (R * R)),
            "base_rectangle_projected_area_m2": float(W * H * cth),
            "silhouette_area_added_by_relief_m2": float(truth_mask.sum() / (R * R) - W * H * cth),
            "truth_zero_coverage_pixels": int(np.count_nonzero(truth_mask & ~np.isfinite(t_depth))),
            "solver_convergence": conv,
            "brute_force_crosscheck": bf,
            "truth_depth_mm": {
                "mean": float(np.nanmean(t_depth[truth_mask]) * 1000.0),
                "p95": float(np.nanpercentile(t_depth[truth_mask], 95) * 1000.0),
                "max": float(np.nanmax(t_depth[truth_mask]) * 1000.0),
            },
            "candidates": {},
        }

        # ---------------- candidates ---------------
        for name, c in candidates.items():
            t0 = time.time()
            cm_sup, cd_sup = render_sweep(c["sampler"], xs, ys, W=W, H=H, cos_t=cth,
                                          sin_t=sth, s_min=s_min, dense_rows=dense_rows,
                                          kinks_Y=c.get("kinks_Y"),
                                          subdivide=int(args.profile_sub))
            c_alpha, c_depth = downsample(cm_sup, cd_sup, ss)
            cand_mask = c_alpha >= 0.5

            sil = silhouette_metrics(truth_mask, cand_mask)
            common = truth_mask & cand_mask
            full = (t_alpha == 1.0) & (c_alpha == 1.0)
            dm = depth_metrics(t_depth, c_depth, common)
            dm_full = depth_metrics(t_depth, c_depth, full)

            ptv_mm = ptv_h0 * 1000.0
            depth_rms_pct_ptv = dm.get("rms_mm", 0.0) / ptv_mm * 100.0
            depth_max_pct_ptv = dm.get("max_abs_mm", 0.0) / ptv_mm * 100.0

            gates = {
                "silhouette_p95_px": {
                    "value": sil["contour_p95_pooled_px"], "threshold": SIL_P95_MAX_PX,
                    "verdict": (verdict_le(sil["contour_p95_pooled_px"], SIL_P95_MAX_PX)
                                if sil["contour_p95_pooled_px"] is not None else "fail"),
                },
                "silhouette_area_mismatch_fraction": {
                    "value": sil["mismatch_fraction_of_truth_area"],
                    "threshold": SIL_AREA_MISMATCH_MAX,
                    "verdict": verdict_le(sil["mismatch_fraction_of_truth_area"],
                                          SIL_AREA_MISMATCH_MAX),
                },
                "depth_p95_mm": {"value": dm.get("p95_abs_mm"), "threshold": DEPTH_P95_MAX_MM,
                                 "verdict": verdict_le(dm.get("p95_abs_mm", 1e9),
                                                       DEPTH_P95_MAX_MM)},
                "depth_rms_fraction_of_ptv": {
                    "value": depth_rms_pct_ptv / 100.0, "threshold": DEPTH_RMS_MAX_FRACTION_PTV,
                    "verdict": verdict_le(depth_rms_pct_ptv / 100.0, DEPTH_RMS_MAX_FRACTION_PTV)},
                "depth_max_fraction_of_ptv": {
                    "value": depth_max_pct_ptv / 100.0, "threshold": DEPTH_MAX_MAX_FRACTION_PTV,
                    "verdict": verdict_le(depth_max_pct_ptv / 100.0, DEPTH_MAX_MAX_FRACTION_PTV)},
                "coverage_zero_depth_holes": {
                    "value": int(np.count_nonzero(cand_mask & ~np.isfinite(c_depth))),
                    "threshold": 0,
                    "verdict": ("pass" if not np.any(cand_mask & ~np.isfinite(c_depth))
                                else "fail")},
            }
            all_pass = all(g["verdict"] == "pass" for g in gates.values())

            # stated-border diagnostic: drop pixels within 1 output pixel of the
            # silhouette boundary of either mask or of a truth depth jump > 1 mm.
            jump = depth_jump_mask(t_depth, common, 0.001)
            border = dilate_bool(mask_boundary(truth_mask) | mask_boundary(cand_mask) | jump, 1)
            stable = common & ~border
            dm_stable = depth_metrics(t_depth, c_depth, stable)
            stable_rms_pct = dm_stable.get("rms_mm", 0.0) / ptv_mm * 100.0
            stable_max_pct = dm_stable.get("max_abs_mm", 0.0) / ptv_mm * 100.0
            gates_stable = {
                "depth_p95_mm": {"value": dm_stable.get("p95_abs_mm"),
                                 "threshold": DEPTH_P95_MAX_MM,
                                 "verdict": verdict_le(dm_stable.get("p95_abs_mm", 1e9),
                                                       DEPTH_P95_MAX_MM)},
                "depth_rms_fraction_of_ptv": {
                    "value": stable_rms_pct / 100.0,
                    "threshold": DEPTH_RMS_MAX_FRACTION_PTV,
                    "verdict": verdict_le(stable_rms_pct / 100.0, DEPTH_RMS_MAX_FRACTION_PTV)},
                "depth_max_fraction_of_ptv": {
                    "value": stable_max_pct / 100.0,
                    "threshold": DEPTH_MAX_MAX_FRACTION_PTV,
                    "verdict": verdict_le(stable_max_pct / 100.0, DEPTH_MAX_MAX_FRACTION_PTV)},
            }
            stable_pass = all(g["verdict"] == "pass" for g in gates_stable.values())
            view["candidates"][name] = {
                "kind": c["kind"],
                "silhouette": sil,
                "depth_error_common": dm,
                "depth_error_full_coverage_subset": dm_full,
                "depth_error_stated_border_subset": dm_stable,
                "stated_border_subset": {
                    "definition": ("common mask minus pixels within 1 output pixel (8-neighbour "
                                   "dilation) of: either mask's outer boundary, or a truth depth "
                                   "jump > 1 mm between 4-neighbours (occlusion fold)"),
                    "excluded_pixels": int(common.sum() - stable.sum()),
                    "kept_pixels": int(stable.sum()),
                    "truth_depth_jump_pixels": int(jump.sum()),
                },
                "depth_rms_fraction_of_ptv": depth_rms_pct_ptv / 100.0,
                "depth_max_fraction_of_ptv": depth_max_pct_ptv / 100.0,
                "depth_holes_pixels": int(np.count_nonzero(cand_mask & ~np.isfinite(c_depth))),
                "truth_pixels_not_covered": sil["truth_only_pixels_missing_in_candidate"],
                "gates": gates,
                "gates_stated_border_subset": gates_stable,
                "all_listed_gates_pass": bool(all_pass),
                "all_depth_gates_pass_stated_border_subset": bool(stable_pass),
                "seconds": round(time.time() - t0, 3),
            }

            if name in SELECTED_VISUAL_CANDIDATES:
                Image.fromarray(silhouette_diff_image(truth_mask, cand_mask)).save(
                    out_dir / f"silhouette_diff_{view_id}_{name}.png")
                Image.fromarray(depth_error_image(t_depth, c_depth, common)).save(
                    out_dir / f"depth_error_{view_id}_{name}.png")

            del cm_sup, cd_sup

        view["seconds"] = round(time.time() - t_view, 3)
        report["views"][view_id] = view
        print(f"[{view_id}] {nx_out}x{ny_out} px, truth mask {int(truth_mask.sum())} px, "
              f"truth bytes ok; {view['seconds']}s")

    # ------------------------------------------------------------------ #
    # whole-set summary + gate tables
    # ------------------------------------------------------------------ #
    cand_names = list(candidates.keys())
    summary = {"candidates": {}}
    ptv_mm = ptv_h0 * 1000.0
    for name in cand_names:
        entry = {"kind": candidates[name]["kind"],
                 "height_error_vs_dense": candidates[name]["height_error"],
                 "height_rms_fraction_of_ptv": candidates[name]["height_error"]["rms_mm"] / ptv_mm,
                 "height_max_fraction_of_ptv": candidates[name]["height_error"]["max_abs_mm"] / ptv_mm,
                 "height_gates": {
                     "rms_fraction_of_ptv": {
                         "value": candidates[name]["height_error"]["rms_mm"] / ptv_mm,
                         "threshold": HEIGHT_RMS_MAX_FRACTION_PTV,
                         "verdict": verdict_le(candidates[name]["height_error"]["rms_mm"] / ptv_mm,
                                               HEIGHT_RMS_MAX_FRACTION_PTV)},
                     "max_fraction_of_ptv": {
                         "value": candidates[name]["height_error"]["max_abs_mm"] / ptv_mm,
                         "threshold": HEIGHT_MAX_MAX_FRACTION_PTV,
                         "verdict": verdict_le(candidates[name]["height_error"]["max_abs_mm"] / ptv_mm,
                                               HEIGHT_MAX_MAX_FRACTION_PTV)},
                 },
                 "views": {}}
        for vid, v in report["views"].items():
            vc = v["candidates"][name]
            entry["views"][vid] = {
                "silhouette_p95_px": vc["gates"]["silhouette_p95_px"]["value"],
                "silhouette_mismatch_fraction": vc["gates"]["silhouette_area_mismatch_fraction"]["value"],
                "changed_silhouette_pixels": vc["silhouette"]["changed_silhouette_pixels"],
                "truth_only_pixels": vc["silhouette"]["truth_only_pixels_missing_in_candidate"],
                "candidate_only_pixels": vc["silhouette"]["candidate_only_pixels_extra"],
                "iou": vc["silhouette"]["iou"],
                "depth_p95_mm": vc["gates"]["depth_p95_mm"]["value"],
                "depth_rms_fraction_of_ptv": vc["depth_rms_fraction_of_ptv"],
                "depth_max_fraction_of_ptv": vc["depth_max_fraction_of_ptv"],
                "gates_failed": [k for k, g in vc["gates"].items()
                                 if g["verdict"] != "pass"],
                "depth_stated_border_p95_mm": vc["depth_error_stated_border_subset"].get("p95_abs_mm"),
                "depth_stated_border_rms_fraction_of_ptv":
                    vc["depth_error_stated_border_subset"].get("rms_mm", 0.0) / ptv_mm,
                "depth_stated_border_max_fraction_of_ptv":
                    vc["depth_error_stated_border_subset"].get("max_abs_mm", 0.0) / ptv_mm,
                "stated_border_kept_pixels": vc["stated_border_subset"]["kept_pixels"],
                "all_listed_gates_pass": vc["all_listed_gates_pass"],
                "all_depth_gates_pass_stated_border_subset":
                    vc["all_depth_gates_pass_stated_border_subset"],
            }
        # worst view by silhouette p95 and by all-gates
        worst_sil = max((e["silhouette_p95_px"] for e in entry["views"].values()
                         if e["silhouette_p95_px"] is not None), default=None)
        entry["worst_view_silhouette_p95_px"] = worst_sil
        entry["all_views_all_listed_gates_pass"] = all(
            e["all_listed_gates_pass"] for e in entry["views"].values())
        summary["candidates"][name] = entry
    report["summary"] = summary
    report["gate_answer"] = {
        "status": ("T3 reference executed on ONE owned fixture region, two cameras; "
                   "silhouette + depth measured at 768 px/m and 4x supersampling."),
        "t3_label_vs_t1_t2": (
            "Rendering is T3 (displaced solid + ray-height intersection, 4x SS). The height "
            "geometry it displaces is the T1 4x Catmull-Rom upsample of H0, so it inherits "
            "T1's interpolation ambiguity; no T2 (resolution-invariant) surface exists."),
        "silhouette_gate": ("measured for every candidate/view above; see summary; "
                            "POM silhouette remains NOT_MEASURED by policy"),
        "not_a_full_gate_closure": (
            "one owned procedural region, two views, one camera azimuth, no second independent "
            "verifier, no T4/AAA comparison, AO not measured; do not report as AAA or as a "
            "complete product gate closure"),
    }

    # ------------------------------------------------------------------ #
    # images: overview contact sheet
    # ------------------------------------------------------------------ #
    try:
        panels = []
        for vid in report["views"]:
            row = []
            for fn in (f"truth_shaded_{vid}.png",
                       f"silhouette_diff_{vid}_flat.png",
                       f"silhouette_diff_{vid}_grid_1tex.png",
                       f"depth_error_{vid}_flat.png",
                       f"depth_error_{vid}_grid_1tex.png"):
                im = Image.open(out_dir / fn).convert("RGB")
                row.append((fn, im))
            panels.append((vid, row))
        if panels:
            pad = 8
            label_h = 18
            pw = max(im.width for _, row in panels for _, im in row)
            ph = max(im.height for _, row in panels for _, im in row)
            sheet = Image.new("RGB", (pw * 5 + pad * 6, (ph + label_h) * 2 + pad * 3),
                              (24, 24, 28))
            d = ImageDraw.Draw(sheet)
            for r, (vid, row) in enumerate(panels):
                y = pad + r * (ph + label_h + pad)
                for c, (fn, im) in enumerate(row):
                    x = pad + c * (pw + pad)
                    sheet.paste(im, (x, y + label_h))
                    d.text((x + 2, y + 3), f"{vid}  {fn.replace('_' + vid, '')}",
                           fill=(230, 230, 230))
            sheet.save(out_dir / "t3_overview.png")
    except Exception as exc:  # visual-only; never fail the measurement for it
        print(f"overview sheet skipped: {exc}")

    # outputs + hashes
    out_files = sorted(p.name for p in out_dir.iterdir()
                       if p.is_file() and p.suffix.lower() in (".png", ".md"))
    report["outputs"] = {
        "json": "dense_truth_t3_report_v1.json",
        "images": {f: sha256_file(out_dir / f) for f in out_files if f.endswith(".png")},
    }
    report["runtime_seconds"] = round(time.time() - t_start, 2)
    # write deterministic JSON last
    (out_dir / "dense_truth_t3_report_v1.json").write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n")
    print(f"wrote {out_dir / 'dense_truth_t3_report_v1.json'}  ({report['runtime_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
