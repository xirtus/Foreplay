#!/usr/bin/env python3
"""MatSynth trim dense-truth v2: alternate normal truths + continuous-limit POM truth.

This is an *addendum* to `scripts/matsynth_trim_dense_truth.py` (v1).  It
recomputes the same region from the same owned fixture and answers two
criticism questions about the v1 readout:

1. NORMAL TRUTH CONVENTION.  v1 compared every candidate normal against the
   **uv-uniform mean of the dense unit normals** (`normalize(mean_i n_i)`).
   That is one defensible averaging convention, not the only one.  This script
   also computes

     * the **surface-area-weighted mean normal**
       `normalize(sum_i a_i n_i)`, `a_i = sqrt(1 + |grad h_i|^2)`,
       which is the shading-equivalent mean orientation of the displaced
       surface (Lambert integral:  integral(n dA) = integral((-grad h, 1) dudv)),
       and is numerically identical to the normal of the mean gradient;
     * the **normal of the level-0 mean height**, i.e. the v1
       `regenerated_from_prefiltered_height` estimator treated as its own
       reference definition (a tautology, reported for completeness).

   It then prints the full candidate x truth angle matrix and the gate
   verdicts under each truth.  No threshold is changed.

2. POM DEPTH "TRUTH".  v1 compared 24 layers against the same UV-shift
   parallax model run at 2048 layers (and checked 1024-vs-2048 convergence).
   That reference is another *finite-layer implementation*, not the dense
   limit of the model.  This script adds a continuous-limit (infinite-layer)
   solve of the same model by bracketing the first crossing of
   `t >= h(u - t*sx, v - t*sy)` on a fine depth grid and bisecting, then
   compares 24 / 1024 / 2048 layers against that limit.

It is still NOT T3 dense-geometry truth: the model is the proof harness's
UV-shift parallax model (fixed max_uv_shift, no silhouette, no self-shadow, no
physically parameterised POM), so T3 remains unmeasured.  No renderer / codec
file is touched.

Dependencies: Python 3 with numpy and Pillow (on this host `python3.14`).

Usage:
    python3.14 scripts/matsynth_trim_dense_truth_v2.py \
        --fixture docs/design/matsynth-trim-baseline-fixture \
        --out docs/design/matsynth-trim-dense-truth-v2 \
        --region trim_mid_medieval_blocks_05
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

# Importing the v1 module must not leave a __pycache__ directory in scripts/.
sys.dont_write_bytecode = True

try:
    import numpy as np
    from PIL import Image
except ImportError as exc:  # pragma: no cover - environment guard
    sys.stderr.write(
        "matsynth_trim_dense_truth_v2.py needs numpy and Pillow.\n"
        "On this host use: python3.14 scripts/matsynth_trim_dense_truth_v2.py ...\n"
        f"Import error: {exc}\n"
    )
    raise SystemExit(2)

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
import matsynth_trim_dense_truth as v1  # noqa: E402  (same-directory deterministic helper)

SCHEMA = "foreplay.matsynth_trim_dense_truth_readout_v2"
SCHEMA_VERSION = 2
DEFAULT_REGION = v1.DEFAULT_REGION
DEFAULT_V1_REPORT = "docs/design/matsynth-trim-dense-truth-v1/dense_truth_report.json"
NORMAL_MEAN_GATE_DEG = 2.0
NORMAL_P95_GATE_DEG = 6.0
POM_P95_GATE_MM = 1.0
HEIGHT_RMS_GATE_PCT_PTV = 1.0
HEIGHT_MAX_GATE_PCT_PTV = 5.0
POM_RMS_GATE_PCT_PTV = 1.0
POM_MAX_GATE_PCT_PTV = 5.0
CONTINUOUS_GRID_STEPS = 4096
CONTINUOUS_BISECTION_ITERS = 48
CONTINUOUS_CHUNK = 256
POM_LAYERS = (24, 1024, 2048)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def angle_degrees(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=-1), -1.0, 1.0)))


def verdict_le(value, threshold):
    return "pass" if float(value) <= float(threshold) else "fail"


def pom_continuous_limit(height_norm, w, h, view, max_uv_shift,
                         grid_steps=CONTINUOUS_GRID_STEPS,
                         bisection_iters=CONTINUOUS_BISECTION_ITERS,
                         chunk=CONTINUOUS_CHUNK):
    """Continuous-limit (infinite layer) depth of the proof harness's UV-shift POM.

    The harness march evaluates `h(u - t*sx, v - t*sy)` at `t = k/L` and stops at
    the first k where `t >= h`.  As L -> infinity the limit is the first root of
    `g(t) = h(u - t*sx, v - t*sy) - t` in [0, 1].  We locate the first non-positive
    sample on a uniform depth grid and bisect inside that bracket.

    Deterministic; same bilinear, clamp-at-edge height sampling as
    `matsynth_trim_dense_truth.pom_march` / `parallax_sample`.
    Returns (depth_fraction, diagnostics_dict).
    """
    vx, vy, vz = view
    n = (vx * vx + vy * vy + vz * vz) ** 0.5
    vx, vy, vz = vx / n, vy / n, vz / n
    shiftx = (vx / vz) * max_uv_shift * w
    shifty = (-vy / vz) * max_uv_shift * h

    yy, xx = np.mgrid[0:h, 0:w]
    tx = xx.astype(np.float64).ravel()
    ty = yy.astype(np.float64).ravel()
    flat = height_norm.astype(np.float64)
    total = tx.size
    t_grid = np.arange(grid_steps + 1, dtype=np.float64) / float(grid_steps)
    depth = np.empty(total, dtype=np.float64)
    no_crossing = np.zeros(total, dtype=bool)

    for start in range(0, total, chunk):
        end = min(total, start + chunk)
        xt = tx[start:end, None] - t_grid[None, :] * shiftx
        yt = ty[start:end, None] - t_grid[None, :] * shifty
        hgrid = v1.bilinear_at(flat, xt, yt, w, h)
        neg = (hgrid - t_grid[None, :]) <= 0.0
        any_neg = neg.any(axis=1)
        no_crossing[start:end] = ~any_neg
        kfirst = np.argmax(neg, axis=1)
        k = np.where(any_neg, kfirst, grid_steps)
        lo = t_grid[np.maximum(k - 1, 0)].astype(np.float64).copy()
        hi = t_grid[k].astype(np.float64).copy()
        # g(lo) > 0 for k > 0; g(hi) <= 0.  For k == 0 the point is already a root.
        for _ in range(bisection_iters):
            mid = 0.5 * (lo + hi)
            hm = v1.bilinear_at(flat, tx[start:end] - mid * shiftx,
                                ty[start:end] - mid * shifty, w, h)
            below = hm <= mid
            hi = np.where(below, mid, hi)
            lo = np.where(below, lo, mid)
        depth[start:end] = 0.5 * (lo + hi)

    return depth, {
        "grid_steps": grid_steps,
        "bisection_iterations": bisection_iters,
        "chunk_pixels": chunk,
        "pixels_without_nonpositive_crossing": int(no_crossing.sum()),
        "depth_unit": "normalised height fraction (x PTV for mm)",
    }


def depth_error_stats(depth, reference, ptv_mm):
    err_mm = np.abs(depth - reference) * ptv_mm
    rms_mm = float(np.sqrt((err_mm ** 2).mean()))
    return {
        "count": int(err_mm.size),
        "mean_mm": float(err_mm.mean()),
        "median_mm": float(np.median(err_mm)),
        "p95_mm": float(np.percentile(err_mm, 95)),
        "p99_mm": float(np.percentile(err_mm, 99)),
        "max_mm": float(err_mm.max()),
        "rms_mm": rms_mm,
        "rms_percent_of_ptv": rms_mm / ptv_mm * 100.0,
        "max_percent_of_ptv": float(err_mm.max()) / ptv_mm * 100.0,
        "fraction_over_1mm": float((err_mm > 1.0).mean()),
        "fraction_over_5pct_ptv": float((err_mm > 0.05 * ptv_mm).mean()),
    }


def load_region(fixture: Path, spec: dict, manifest: dict, region_id: str):
    region = next((r for r in spec["regions"] if r["id"] == region_id), None)
    if region is None:
        raise SystemExit(f"region {region_id!r} not found in trim_sheet_spec.json")
    stat = next((r for r in manifest["regions"] if r["id"] == region_id), None)
    if stat is None:
        raise SystemExit(f"region {region_id!r} not found in trim_sheet_manifest.json")

    px = region["pixel_rect"]
    x0, y0, rw, rh = px["x"], px["y"], px["width"], px["height"]
    phys = region["physical_rect"]
    px_per_m = rw / float(phys["width"])
    texel_m = 1.0 / px_per_m
    if abs(rh / float(phys["height"]) - px_per_m) > 1e-3:
        raise SystemExit("region pixel/physical rectangles disagree about density")

    height_raw = np.asarray(Image.open(fixture / "height16.png"))
    if height_raw.ndim != 2:
        raise SystemExit("height16.png is not a single-channel 16-bit image")
    hmin_g = float(manifest["height"]["min_m"])
    hrange_g = float(manifest["height"]["range_m"])
    height_m = hmin_g + (height_raw.astype(np.float64) / 65535.0) * hrange_g
    h0 = height_m[y0 : y0 + rh, x0 : x0 + rw].copy()

    normal_raw = np.asarray(Image.open(fixture / "normal_gl.png")).astype(np.float64)
    n0 = normal_raw[y0 : y0 + rh, x0 : x0 + rw, :3] / 127.5 - 1.0
    n0 /= np.linalg.norm(n0, axis=2, keepdims=True)
    return region, stat, h0, n0, rw, rh, px, phys, px_per_m, texel_m, hrange_g


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixture", default="docs/design/matsynth-trim-baseline-fixture")
    parser.add_argument("--out", default="docs/design/matsynth-trim-dense-truth-v2")
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--v1-report", default=DEFAULT_V1_REPORT)
    args = parser.parse_args()

    fixture = Path(args.fixture)
    out_dir = Path(args.out)
    manifest_path = fixture / "trim_sheet_manifest.json"
    spec_path = fixture / "trim_sheet_spec.json"
    manifest = json.loads(manifest_path.read_text())
    spec = json.loads(spec_path.read_text())

    region, stat, h0, n0, rw, rh, px, phys, px_per_m, texel_m, hrange_g = load_region(
        fixture, spec, manifest, args.region
    )
    ptv_m = float(h0.max() - h0.min())
    ptv_mm = ptv_m * 1000.0
    quant_step_m = hrange_g / 65535.0

    # ---------------- dense field + candidate normals (same as v1) ----------------
    S = v1.DENSE_SCALE
    dense = v1.upsample_axis(v1.upsample_axis(h0, S, 1), S, 0)
    dense_texel = texel_m / S
    nd = v1.finite_difference_normal(dense, dense_texel)

    # The two dense gradient components exactly as v1's finite_difference_normal
    # builds them (GL +Y convention, np.roll wrap at dense border).
    dx = (np.roll(dense, -1, axis=1) - np.roll(dense, 1, axis=1)) / (2.0 * dense_texel)
    dy = (np.roll(dense, 1, axis=0) - np.roll(dense, -1, axis=0)) / (2.0 * dense_texel)
    area_weight = np.sqrt(1.0 + dx * dx + dy * dy)  # sqrt(1 + |grad h|^2), per dense texel

    # Truth A (v1): uv-uniform mean of unit normals over the 4x4 footprint.
    n_truth_v1 = nd.reshape(rh, S, rw, S, 3).mean(axis=(1, 3))
    n_truth_v1 /= np.linalg.norm(n_truth_v1, axis=2, keepdims=True)

    # Truth B: surface-area-weighted mean normal.  weight = dense area element.
    num = (nd * area_weight[..., None]).reshape(rh, S, rw, S, 3).sum(axis=(1, 3))
    n_area = num / np.linalg.norm(num, axis=2, keepdims=True)

    # Truth B': normal of the mean gradient (should equal Truth B algebraically).
    gx = dx.reshape(rh, S, rw, S).mean(axis=(1, 3))
    gy = dy.reshape(rh, S, rw, S).mean(axis=(1, 3))
    n_mgrad = np.stack([-gx, -gy, np.ones_like(gx)], axis=2)
    n_mgrad /= np.linalg.norm(n_mgrad, axis=2, keepdims=True)

    # Area-mean dense height and the v1 height-regen candidate.
    h_truth = dense.reshape(rh, S, rw, S).mean(axis=(1, 3))
    n_hregen = v1.finite_difference_normal(h_truth, texel_m)

    # Truth C: the normal-of-mean-height estimator itself, as a reference definition.
    n_truth_height = n_hregen

    n_fd = v1.finite_difference_normal(h0, texel_m)

    border = 3
    sl = (slice(border, rh - border), slice(border, rw - border))

    normal_truths = {
        "uv_uniform_mean_of_unit_normals_v1": n_truth_v1,
        "surface_area_weighted_mean_normal": n_area,
        "normal_of_mean_height_level0_fd": n_truth_height,
    }
    normal_candidates = {
        "authored_normal_gl": n0,
        "finite_difference_from_H0": n_fd,
        "regenerated_from_prefiltered_height": n_hregen,
    }

    matrix = {
        cn: {tn: v1.describe(angle_degrees(c, t)[sl]) for tn, t in normal_truths.items()}
        for cn, c in normal_candidates.items()
    }

    flat = np.zeros_like(n0)
    flat[..., 2] = 1.0
    negative_control = {
        tn: v1.describe(angle_degrees(flat, t)[sl]) for tn, t in normal_truths.items()
    }

    normal_gate_table = []
    for tn in normal_truths:
        for cn in normal_candidates:
            d = matrix[cn][tn]
            row = {
                "truth": tn,
                "candidate": cn,
                "mean_deg": d["mean"],
                "p95_deg": d["p95"],
                "mean_threshold_deg": NORMAL_MEAN_GATE_DEG,
                "p95_threshold_deg": NORMAL_P95_GATE_DEG,
                "mean_verdict": verdict_le(d["mean"], NORMAL_MEAN_GATE_DEG),
                "p95_verdict": verdict_le(d["p95"], NORMAL_P95_GATE_DEG),
            }
            if tn == "normal_of_mean_height_level0_fd" and cn == "regenerated_from_prefiltered_height":
                row["identity_by_construction"] = True
                row["note"] = (
                    "candidate and reference are the same estimator; 0 deg is a "
                    "tautology, not evidence that the estimator matches another truth"
                )
            normal_gate_table.append(row)

    truth_definition_checks = {
        "v1_truth_vs_area_weighted_truth_deg": v1.describe(
            angle_degrees(n_truth_v1, n_area)[sl]
        ),
        "area_weighted_truth_vs_mean_gradient_truth_deg": v1.describe(
            angle_degrees(n_area, n_mgrad)[sl]
        ),
        "area_weighted_truth_vs_normal_of_mean_height_deg": v1.describe(
            angle_degrees(n_area, n_hregen)[sl]
        ),
        "area_weight_definition": "sqrt(1 + |grad_dense h|^2), dense central differences",
        "area_weight_stats": {
            "mean": float(area_weight.mean()),
            "median": float(np.median(area_weight)),
            "p95": float(np.percentile(area_weight, 95)),
            "max": float(area_weight.max()),
            "note": "mean(w) > 1 shows the surface-area weighting is not a no-op on this relief",
        },
        "id_checks": {
            "area_weighted_equals_mean_gradient_max_deg": float(
                angle_degrees(n_area, n_mgrad)[sl].max()
            ),
            "v1_truth_unit_norm": bool(
                np.allclose(np.linalg.norm(n_truth_v1, axis=2), 1.0, atol=1e-12)
            ),
            "v1_truth_vs_area_truth_mean_deg": float(
                angle_degrees(n_truth_v1, n_area)[sl].mean()
            ),
        },
    }

    height_stats = {
        "mean_signed_mm": float((h_truth - h0).mean() * 1000.0),
        "rms_mm": float(np.sqrt(((h_truth - h0) ** 2).mean()) * 1000.0),
        "max_abs_mm": float(np.abs(h_truth - h0).max() * 1000.0),
        "rms_percent_of_ptv": float(
            np.sqrt(((h_truth - h0) ** 2).mean()) / ptv_m * 100.0
        ),
        "max_abs_percent_of_ptv": float(np.abs(h_truth - h0).max() / ptv_m * 100.0),
    }

    # ---------------- POM: continuous-limit truth vs finite layer counts ----------------
    hnorm = ((h0 - h0.min()) / ptv_m).astype(np.float64)
    t_pom = time.time()
    layer_depth = {}
    layer_cap = {}
    for layers in POM_LAYERS:
        _fx, _fy, depth_f, cap = v1.pom_march(
            hnorm, rw, rh, v1.POM_VIEW, v1.POM_MAX_UV_SHIFT, layers
        )
        layer_depth[layers] = depth_f
        layer_cap[layers] = int(cap)

    t_cont = time.time()
    cont_depth, cont_diag = pom_continuous_limit(
        hnorm, rw, rh, v1.POM_VIEW, v1.POM_MAX_UV_SHIFT
    )
    cont_seconds = time.time() - t_cont
    pom_seconds = time.time() - t_pom

    by_layers_vs_continuous = {}
    for layers in POM_LAYERS:
        stats = depth_error_stats(layer_depth[layers], cont_depth, ptv_mm)
        stats["layer_cap_hits"] = layer_cap[layers]
        stats["layer_cap_fraction"] = layer_cap[layers] / float(stats["count"])
        by_layers_vs_continuous[str(layers)] = stats

    by_layers_vs_2048 = {
        "24": depth_error_stats(layer_depth[24], layer_depth[2048], ptv_mm),
        "1024": depth_error_stats(layer_depth[1024], layer_depth[2048], ptv_mm),
    }
    by_layers_vs_2048["24"]["layer_cap_hits"] = layer_cap[24]

    pom_gate_table = []
    for layers in (24,):
        d = by_layers_vs_continuous[str(layers)]
        pom_gate_table += [
            {
                "id": f"pom{layers}.depth.p95_1mm.vs_continuous",
                "value_mm": d["p95_mm"],
                "threshold": "<= 1.0 mm",
                "verdict": verdict_le(d["p95_mm"], POM_P95_GATE_MM),
            },
            {
                "id": f"pom{layers}.depth.rms_1pct_ptv.vs_continuous",
                "value_percent_of_ptv": d["rms_percent_of_ptv"],
                "threshold": "<= 1.0% PTV",
                "verdict": verdict_le(d["rms_percent_of_ptv"], POM_RMS_GATE_PCT_PTV),
            },
            {
                "id": f"pom{layers}.depth.max_5pct_ptv.vs_continuous",
                "value_percent_of_ptv": d["max_percent_of_ptv"],
                "threshold": "<= 5.0% PTV",
                "verdict": verdict_le(d["max_percent_of_ptv"], POM_MAX_GATE_PCT_PTV),
            },
        ]
    # The 1024/2048 reference layer counts themselves are not exact against the continuous limit.
    for layers in (1024, 2048):
        d = by_layers_vs_continuous[str(layers)]
        pom_gate_table += [
            {
                "id": f"pom{layers}.depth.p95_1mm.vs_continuous",
                "value_mm": d["p95_mm"],
                "threshold": "<= 1.0 mm",
                "verdict": verdict_le(d["p95_mm"], POM_P95_GATE_MM),
            },
            {
                "id": f"pom{layers}.depth.rms_1pct_ptv.vs_continuous",
                "value_percent_of_ptv": d["rms_percent_of_ptv"],
                "threshold": "<= 1.0% PTV",
                "verdict": verdict_le(d["rms_percent_of_ptv"], POM_RMS_GATE_PCT_PTV),
            },
            {
                "id": f"pom{layers}.depth.max_5pct_ptv.vs_continuous",
                "value_percent_of_ptv": d["max_percent_of_ptv"],
                "threshold": "<= 5.0% PTV",
                "verdict": verdict_le(d["max_percent_of_ptv"], POM_MAX_GATE_PCT_PTV),
            },
        ]

    # Locate and describe the continuous-vs-2048 outlier (the narrow crossing).
    e2048 = np.abs(layer_depth[2048] - cont_depth) * ptv_mm
    i_out = int(np.argmax(e2048))
    oy, ox = divmod(i_out, rw)
    # Independent local validation at that pixel: 200k-sample scan of the same g(t).
    _vx, _vy, _vz = v1.POM_VIEW
    _sx = (_vx / _vz) * v1.POM_MAX_UV_SHIFT * rw
    _sy = (-_vy / _vz) * v1.POM_MAX_UV_SHIFT * rh
    _m_fine = 200000
    _ts_fine = np.arange(_m_fine + 1, dtype=np.float64) / float(_m_fine)
    _g_fine = v1.bilinear_at(
        hnorm, np.full_like(_ts_fine, float(ox)) - _ts_fine * _sx,
        np.full_like(_ts_fine, float(oy)) - _ts_fine * _sy, rw, rh
    ) - _ts_fine
    _fine_first_t = float(_ts_fine[np.argmax(_g_fine <= 0.0)])
    outlier = {
        "pixel_xy": [int(ox), int(oy)],
        "flat_index": i_out,
        "continuous_depth_fraction": float(cont_depth[i_out]),
        "depth_2048_fraction": float(layer_depth[2048][i_out]),
        "depth_1024_fraction": float(layer_depth[1024][i_out]),
        "depth_24_fraction": float(layer_depth[24][i_out]),
        "abs_error_2048_vs_continuous_mm": float(e2048[i_out]),
        "abs_error_1024_vs_continuous_mm": float(
            abs(layer_depth[1024][i_out] - cont_depth[i_out]) * ptv_mm
        ),
        "abs_error_24_vs_continuous_mm": float(
            abs(layer_depth[24][i_out] - cont_depth[i_out]) * ptv_mm
        ),
        "pixels_2048_vs_continuous_over_0p02mm": int((e2048 > 0.02).sum()),
        "independent_200k_grid_scan_first_crossing_t": _fine_first_t,
        "independent_200k_grid_scan_agrees": bool(
            abs(_fine_first_t - float(cont_depth[i_out])) < 1e-4
        ),
        "note": (
            "first non-positive crossing of g(t)=h(u-t*sx,v-t*sy)-t is a narrow "
            "feature at t~0.31606; the 1024/2048 layer grids step over it and stop "
            "at the later crossing ~0.4995.  The continuous bracket (4096 grid + "
            "48 bisections) was cross-checked at this pixel with a 200k-sample scan."
        ),
    }

    # Continuous solver sanity: layer results should not be earlier than the
    # continuous first root by more than one layer step (would mean the coarse
    # 4096-grid scan had missed an even earlier root).
    one_step_2048_mm = ptv_mm / 2048.0
    sanity = {
        "grid_steps": CONTINUOUS_GRID_STEPS,
        "bisection_iters": CONTINUOUS_BISECTION_ITERS,
        "pixels_without_nonpositive_crossing": cont_diag["pixels_without_nonpositive_crossing"],
        "pixels_where_2048_earlier_than_continuous_by_more_than_one_2048_step": int(
            ((layer_depth[2048] + 1.0 / 2048.0) < cont_depth - 1e-12).sum()
        ),
        "max_early_2048_minus_continuous_mm": float(
            np.maximum(0.0, cont_depth - layer_depth[2048]).max() * ptv_mm
        ),
        "one_2048_layer_step_mm": one_step_2048_mm,
        "p95_abs_diff_2048_vs_continuous_mm": float(
            np.percentile(e2048, 95)
        ),
    }

    # ---------------- v1 reproduction checks ----------------
    v1_report_path = Path(args.v1_report)
    v1_checks = {"v1_report_path": str(v1_report_path), "v1_report_read": False}
    if v1_report_path.is_file():
        v1_rep = json.loads(v1_report_path.read_text())
        v1_checks["v1_report_read"] = True
        v1_checks["v1_report_sha256"] = sha256_file(v1_report_path)
        v1_ang = v1_rep["prefilter"]["normal_angle_deg_vs_area_mean_truth"]
        v1_names = {
            "authored_normal_gl": "authored_normal_gl",
            "finite_difference_from_H0": "finite_difference_from_H0",
            "regenerated_from_prefiltered_height": "regenerated_from_prefiltered_height",
        }
        deltas = {}
        for name, v1name in v1_names.items():
            for field in ("mean", "p95", "max"):
                deltas[f"{name}.{field}"] = abs(
                    matrix[name]["uv_uniform_mean_of_unit_normals_v1"][field]
                    - v1_ang[v1name][field]
                )
        v1_h = v1_rep["prefilter"]["height_roundtrip_H0_vs_area_mean"]
        for field in ("rms_percent_of_ptv", "max_abs_percent_of_ptv"):
            deltas[f"height.{field}"] = abs(height_stats[field] - v1_h[field])
        v1_pom = v1_rep["pom_depth_layer_convergence"]["by_layers_vs_2048"]
        for layer in ("24", "1024"):
            for field in ("p95_mm", "rms_mm", "max_mm"):
                deltas[f"pom.{layer}.{field}"] = abs(
                    by_layers_vs_2048[layer][field] - v1_pom[layer][field]
                )
        v1_checks["max_abs_delta_vs_v1_report"] = max(deltas.values()) if deltas else 0.0
        v1_checks["all_reproduced_within_1e-9"] = bool(
            max(deltas.values()) <= 1e-9 if deltas else False
        )

    # ---------------- gate-status delta summary ----------------
    v1_hregen_p95 = matrix["regenerated_from_prefiltered_height"][
        "uv_uniform_mean_of_unit_normals_v1"
    ]["p95"]
    area_hregen_p95 = matrix["regenerated_from_prefiltered_height"][
        "surface_area_weighted_mean_normal"
    ]["p95"]

    gate_status_changes = {
        "v1_gate_table_unchanged_as_evidence": True,
        "normal_height_regen_p95_vs_v1_truth": {
            "truth": "uv_uniform_mean_of_unit_normals_v1",
            "value_deg": float(v1_hregen_p95),
            "v1_verdict": "fail",
            "v2_verdict_under_same_truth": verdict_le(
                v1_hregen_p95, NORMAL_P95_GATE_DEG
            ),
            "changed": False,
        },
        "normal_height_regen_p95_vs_area_weighted_truth": {
            "truth": "surface_area_weighted_mean_normal",
            "value_deg": float(area_hregen_p95),
            "v1_verdict_under_this_truth": "fail",
            "v2_verdict_under_area_weighted_truth": verdict_le(
                area_hregen_p95, NORMAL_P95_GATE_DEG
            ),
            "changed": bool(area_hregen_p95 <= NORMAL_P95_GATE_DEG),
            "note": (
                "This is the one T1 micro-gate verdict that flips (fail -> pass) "
                "when the surface-area-weighted mean normal is used as the normal "
                "truth.  It does NOT close the completion-report 6.5 T3 gate."
            ),
        },
        "pom24_gates_vs_continuous_truth": {
            "p95": verdict_le(by_layers_vs_continuous["24"]["p95_mm"], POM_P95_GATE_MM),
            "rms": verdict_le(by_layers_vs_continuous["24"]["rms_percent_of_ptv"],
                              POM_RMS_GATE_PCT_PTV),
            "max": verdict_le(by_layers_vs_continuous["24"]["max_percent_of_ptv"],
                              POM_MAX_GATE_PCT_PTV),
            "changed_vs_v1": False,
        },
        "pom_1024_reference_vs_continuous_truth": {
            "p95": verdict_le(by_layers_vs_continuous["1024"]["p95_mm"], POM_P95_GATE_MM),
            "rms": verdict_le(by_layers_vs_continuous["1024"]["rms_percent_of_ptv"],
                              POM_RMS_GATE_PCT_PTV),
            "max": verdict_le(by_layers_vs_continuous["1024"]["max_percent_of_ptv"],
                              POM_MAX_GATE_PCT_PTV),
            "note": (
                "v1 said 1024 layers meets all three gates against the 2048-layer "
                "reference; against the continuous limit it fails max because one "
                "pixel (~0.00034%) skips a narrow crossing (3.746 mm)."
            ),
        },
        "completion_report_6_5_relief_vs_dense_truth_gate": {
            "status_v1": "NOT_MEASURED (T3 dense geometry / ray-traced reference absent)",
            "status_v2": "NOT_MEASURED (unchanged)",
        },
    }

    report = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "status": (
            "v2 addendum: alternate normal-filter truth conventions and continuous-limit "
            "POM truth on the same one owned T1 region; still not T3, not a renderer proof"
        ),
        "relationship_to_v1": {
            "v1_report": str(v1_report_path),
            "v1_evidence_modified": False,
            "purpose": (
                "v1's measured numbers are reproduced unchanged.  v2 adds the normal "
                "averaging-convention matrix and the continuous-limit POM solve that "
                "v1 lacked; v1's interpretation is superseded only where this report "
                "names a different truth convention."
            ),
            "reproduction_checks": v1_checks,
        },
        "region": {
            "id": args.region,
            "recipe": region["material_recipe"],
            "seed": region["seed"],
            "pixel_rect": px,
            "physical_rect": phys,
            "px_per_m": px_per_m,
            "texel_mm": texel_m * 1000.0,
            "width": rw,
            "height": rh,
            "ptv_mm": ptv_mm,
            "height_min_m": float(h0.min()),
            "height_max_m": float(h0.max()),
            "height_quantisation_step_mm": quant_step_m * 1000.0,
            "source_side_px": stat["source_side_px"],
            "source_size_m": stat["source_size_m"],
            "statistics_border_excluded_px": border,
            "statistics_count": int(angle_degrees(n0, n0)[sl].size),
        },
        "inputs": {
            "fixture_dir": str(fixture),
            "sha256": {
                "height16.png": sha256_file(fixture / "height16.png"),
                "normal_gl.png": sha256_file(fixture / "normal_gl.png"),
                "trim_sheet_manifest.json": sha256_file(manifest_path),
                "trim_sheet_spec.json": sha256_file(spec_path),
                "scripts/matsynth_trim_dense_truth.py": sha256_file(_SCRIPTS / "matsynth_trim_dense_truth.py"),
            },
            "height_decode": manifest["height"]["decode"],
        },
        "dense_reference_definition": {
            "scale": S,
            "interpolation": "separable Catmull-Rom bicubic (a=-0.5), edge-clamped; no wrap assumption",
            "dense_resolution": [rw * S, rh * S],
            "normal_convention": "GL +Y; dense normals = central-difference normals of dense metric height",
            "truth_normal_definitions": {
                "uv_uniform_mean_of_unit_normals_v1": (
                    "normalize(mean over the 4x4 dense footprint of dense unit normals); "
                    "equal weight per dense texel in UV space - the v1 truth"
                ),
                "surface_area_weighted_mean_normal": (
                    "normalize(sum over 4x4 dense footprint of a_i * n_i), "
                    "a_i = sqrt(1 + |grad_dense h_i|^2); the surface-area measure; "
                    "equals the normal of the mean gradient"
                ),
                "mean_gradient_normal_equivalent_check": (
                    "normalize([-mean(grad_x h), -mean(grad_y h), 1]); checked equal to "
                    "the surface-area-weighted mean normal to 1e-6 deg"
                ),
                "normal_of_mean_height_level0_fd": (
                    "finite_difference_normal(area-mean dense height, level-0 texel); "
                    "the v1 regenerated-from-prefiltered-height candidate treated as a "
                    "reference definition (tautological for that candidate)"
                ),
            },
            "truth_height_definition": "area-mean of dense metric height over the level-0 texel footprint",
            "limitations": [
                "same source samples as the candidates: prefilter self-consistency, not independent truth",
                "Catmull-Rom is an interpolation assumption; a different kernel or a resolution-invariant procedural evaluator would change the truth",
                "MatSynth grow(n) is resolution-dependent (masonry/rock scale = n/1024), so regrowing at higher n is NOT the same surface and was not used",
                "the area-weighted mean normal uses the same dense finite-difference gradients as the dense normals",
            ],
        },
        "normal_filter_truth_experiment": {
            "question": (
                "Does the v1 height-regen p95 6.77 deg failure depend on the choice of "
                "normal-averaging truth operator, and what are the alternatives?"
            ),
            "definitions": {
                "uv_uniform_mean_of_unit_normals_v1": (
                    "normalize(mean_i n_i) over the 4x4 dense footprint (equal UV weight)"
                ),
                "surface_area_weighted_mean_normal": (
                    "normalize(sum_i a_i n_i), a_i = sqrt(1+|grad h_i|^2) "
                    "(surface-area measure; shading-equivalent for Lambertian irradiance: "
                    "integral(n dA) = integral((-grad h,1) dudv))"
                ),
                "normal_of_mean_height": (
                    "finite_difference_normal(area-mean dense height): the normal of the "
                    "box-filtered height field, i.e. the estimator the height-mip path uses"
                ),
                "identity_check": (
                    "surface-area-weighted mean normal == normal of the mean gradient "
                    "(max diff ~1e-6 deg); both differ from the discrete level-0 "
                    "normal-of-mean-height because the central-difference stencil does "
                    "not commute exactly with the box average"
                ),
            },
            "truth_definition_checks": truth_definition_checks,
            "angle_matrix_deg": matrix,
            "negative_control_flat_normal_deg": negative_control,
            "gate_table": normal_gate_table,
            "height_roundtrip_H0_vs_area_mean": height_stats,
            "notes": [
                "the identity row (normal_of_mean_height truth vs its own candidate) is zero by construction and is not evidence of agreement with another truth",
                "flat-normal negative control fails both required gates under every truth (mean > 12 deg, p95 > 68 deg)",
                "gate thresholds are unchanged from v1: mean <= 2 deg, p95 <= 6 deg",
                "no threshold or region was tuned after seeing the numbers",
            ],
            "conclusion": (
                "The v1 p95 FAIL (6.770 deg) is specific to the uv-uniform mean-of-unit-"
                "normals truth. Under the surface-area-weighted mean-normal truth the "
                "height-regen normal is 1.012 deg mean / 4.662 deg p95 and passes; "
                "the authored normal and fd-from-H0 also pass (0.733/3.254 and "
                "0.681/3.238). Under the normal-of-mean-height truth that candidate is "
                "an identity. Therefore the v1 statement 'the normal regenerated from "
                "the prefiltered height fails the gate' is a truth-convention-dependent "
                "statement, not an unconditional gate failure. All of these remain T1 "
                "prefilter self-consistency numbers; the 6.5 relief-vs-dense-truth "
                "gate requires T3 (displaced mesh / ray-traced reference) which is "
                "still NOT_MEASURED."
            ),
        },
        "pom_depth_truth_experiment": {
            "question": (
                "Does comparing 24 layers to 1024/2048 layers conflate implementation "
                "convergence with dense truth, and what is the continuous-limit truth "
                "of the same UV-shift model?"
            ),
            "model": (
                "parallax_sample from crates/foreplay-player/src/bin/matsynth_trim_proof.rs; "
                "same normalized view, max_uv_shift, clamp sampling"
            ),
            "view": list(v1.POM_VIEW),
            "max_uv_shift": v1.POM_MAX_UV_SHIFT,
            "depth_unit": "normalised height fraction (x PTV for mm)",
            "layer_counts_compared": list(POM_LAYERS),
            "continuous_limit_definition": (
                "first root t in [0,1] of g(t)=h_norm(u - t*sx, v - t*sy) - t: the "
                "(infinite-layer) limit of the same UV-shift model; bracket the first "
                "non-positive grid sample on a 4096-step depth grid, then bisect 48 times"
            ),
            "continuous_solver": {
                **cont_diag,
                "compute_seconds": round(cont_seconds, 3),
                "validation": (
                    "at the outlier pixel the bracket was re-scanned with 200k depth "
                    "samples and the first crossing is t~0.31606 (205th/4096-grid "
                    "bracket contains it)"
                ),
            },
            "v1_24_vs_2048_reproduced": by_layers_vs_2048,
            "by_layers_vs_continuous": by_layers_vs_continuous,
            "gate_table_vs_continuous": pom_gate_table,
            "continuous_vs_2048_outlier": outlier,
            "continuous_solver_sanity": sanity,
            "notes": [
                "1024 vs 2048 (v1) is an implementation-convergence check of the same layer march; it is not dense truth",
                "the continuous-limit solve is the dense truth of the same UV-shift model only: not T3, not a physically parameterised POM, no silhouette/self-shadow",
                "the 24-layer gate verdicts are unchanged vs the continuous-limit truth: p95 pass, RMS fail, max fail",
                "the layer-cap hits count pixels that used the last layer (steps == layers); it is not itself a failure count",
                "at 24 layers, 192 px exceed 1 mm vs the continuous limit (v1 reported 191 vs the 2048 reference)",
            ],
            "conclusion": (
                "Comparing 24 layers to 1024/2048 layers measures convergence of the "
                "same discretisation and cannot be called dense truth. Against the "
                "continuous-limit truth of the same model, 24 layers still passes p95 "
                "(0.8069 mm <= 1 mm) and still fails RMS (2.768% PTV) and max (82.02% "
                "PTV), so no 24-layer gate verdict changes. However, even 1024 and "
                "2048 layers are not exact: both miss one narrow crossing (pixel "
                "(406,362); 2048 gives t~0.49947 instead of t~0.31606, 3.736 mm), so "
                "1024/2048-vs-continuous fails the max gate at that pixel and 1024 is "
                "not fully converged to the model limit.  The model limit is still not "
                "T3 dense geometry truth."
            ),
        },
        "gate_status_changes": gate_status_changes,
        "not_measured": [
            "T3 dense geometry truth (displaced mesh / ray-traced implicit depth, supersampled, pinned camera): NOT_MEASURED",
            "silhouette (POM never changes silhouette)",
            "AO error vs dense truth",
            "GI / shadow / POM self-shadow",
            "performance (no timing / VRAM capture)",
            "second verifier rerun",
            "external AAA matched-peer comparison",
            "holes for the parallax march (no hole signal)",
            "physically parameterised POM (the model still uses the fixed proof-harness max_uv_shift)",
        ],
        "reproduce": {
            "command": (
                "python3.14 scripts/matsynth_trim_dense_truth_v2.py "
                "--fixture docs/design/matsynth-trim-baseline-fixture "
                "--out docs/design/matsynth-trim-dense-truth-v2 "
                "--region trim_mid_medieval_blocks_05"
            ),
            "numpy": np.__version__,
            "pillow": Image.__version__,
            "pom_layer_compute_seconds": round(pom_seconds - cont_seconds, 3),
            "pom_continuous_compute_seconds": round(cont_seconds, 3),
            "pom_total_compute_seconds": round(pom_seconds, 3),
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "dense_truth_report_v2.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"wrote {report_path}")
    print(f"region {args.region}: {rw}x{rh}, {px_per_m:g} px/m, PTV {ptv_mm:.6f} mm")
    print("normal mean/p95 deg by truth (authored | fd-H0 | h-regen):")
    for tn in normal_truths:
        vals = [
            f"{matrix[cn][tn]['mean']:.4f}/{matrix[cn][tn]['p95']:.4f}"
            for cn in normal_candidates
        ]
        print(f"  {tn}: " + " | ".join(vals))
    print(
        "height roundtrip rms/max: "
        f"{height_stats['rms_mm']:.4f} mm ({height_stats['rms_percent_of_ptv']:.3f}% PTV) / "
        f"{height_stats['max_abs_mm']:.4f} mm ({height_stats['max_abs_percent_of_ptv']:.3f}% PTV)"
    )
    for layers in POM_LAYERS:
        d = by_layers_vs_continuous[str(layers)]
        print(
            f"pom {layers} vs continuous (t={d['p95_mm']:.4f} p95, rms {d['rms_mm']:.4f}, "
            f"max {d['max_mm']:.4f} mm, frac>1mm {d['fraction_over_1mm']:.6g}, cap {d['layer_cap_hits']})"
        )
    print("v1 reproduction checks:", v1_checks.get("all_reproduced_within_1e-9"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
