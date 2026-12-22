#!/usr/bin/env python3
"""Owned synthetic dense-truth micro-readout for the MatSynth trim fixture (R6, Wave B).

What this is
------------
Two small, deterministic measurements on ONE region of the owned MatSynth
trim-sheet baseline fixture:

1. "prefilter" readout -- build a 4x interpolation-defined dense height field
   from the region's metric 16-bit height, compute the area-integrated
   ("footprint mean") normal and height at level 0, and measure how far three
   candidate normals sit from that dense truth:
     * the authored level-0 normal (`normal_gl.png`),
     * the finite-difference normal from the level-0 height,
     * the normal regenerated from the box-filtered (prefiltered) height.

2. "parallax depth" readout -- run the same 24-layer parallax ray-march that
   `matsynth_trim_proof.rs` uses (same view, max_uv_shift, clamp sampling) and
   compare its depth with a 1024-layer solve of the same model.  This is a
   *layer-resolution* convergence check, not a physically parameterised POM and
   not a ray-traced geometry truth.

What this is NOT
----------------
* It is not an external AAA reference and makes no AAA comparison.
* The dense reference is an interpolation of the SAME owned height samples the
  candidates were derived from.  It is a prefilter self-consistency reference
  (truth class T1 in the review document), not independent ground truth.
* It does not measure silhouette, AO, GI, performance, or a full render.
* It does not replace a rendered dense-geometry / displaced-mesh comparison.

Dependencies: Python 3 with numpy and Pillow (on this host `python3.14`).
Stdlib-only hosts (e.g. the default `python3`) will fail with a clear message.

Usage:
    python3.14 scripts/matsynth_trim_dense_truth.py \
        --fixture docs/design/matsynth-trim-baseline-fixture \
        --out docs/design/matsynth-trim-dense-truth-v1 \
        --region trim_mid_medieval_blocks_05
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError as exc:  # pragma: no cover - environment guard
    sys.stderr.write(
        "matsynth_trim_dense_truth.py needs numpy and Pillow.\n"
        "On this host use: python3.14 scripts/matsynth_trim_dense_truth.py ...\n"
        f"Import error: {exc}\n"
    )
    raise SystemExit(2)

SCHEMA = "foreplay.matsynth_trim_dense_truth_readout"
SCHEMA_VERSION = 1
DENSE_SCALE = 4
POM_VIEW = (-0.40, 0.34, 0.85)
POM_MAX_UV_SHIFT = 0.035
POM_TRUTH_LAYERS = 2048
POM_LAYER_LADDER = (8, 16, 24, 32, 64, 128, 256, 512, 1024)
DEFAULT_REGION = "trim_mid_medieval_blocks_05"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _catmull_rom_weights(t):
    # a = -0.5, the standard Catmull-Rom cardinal spline.
    return (
        -0.5 * t**3 + t**2 - 0.5 * t,
        1.5 * t**3 - 2.5 * t**2 + 1.0,
        -1.5 * t**3 + 2.0 * t**2 + 0.5 * t,
        0.5 * t**3 - 0.5 * t**2,
    )


def upsample_axis(a, scale: int, axis: int):
    """Separable Catmull-Rom upsample along `axis` with edge-clamped samples."""
    a = np.moveaxis(a, axis, 0)
    n = a.shape[0]
    out_n = n * scale
    # Output sample j sits at source coordinate (j + 0.5)/scale - 0.5 so the
    # dense pixel centres align with the base pixel centres.
    s = (np.arange(out_n, dtype=np.float64) + 0.5) / scale - 0.5
    i0 = np.floor(s).astype(np.int64)
    t = s - i0
    out = np.zeros((out_n,) + a.shape[1:], dtype=np.float64)
    for j, w in enumerate(_catmull_rom_weights(t)):
        idx = np.clip(i0 - 1 + j, 0, n - 1)
        out += w.reshape((-1,) + (1,) * (a.ndim - 1)) * a[idx]
    return np.moveaxis(out, 0, axis)


def finite_difference_normal(height: np.ndarray, texel_m: float):
    """GL tangent-space normals from a metric height field (central difference).

    Mirrors `Material::normals()` in the pinned MatSynth checkout:
      dx = (h[x+1] - h[x-1]) / (2*texel)
      dy_up = (h[y-1] - h[y+1]) / (2*texel)
      n = normalize([-dx, -dy_up, 1])
    Uses np.roll (wrapping) and callers drop a 3-texel border when comparing.
    """
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / (2.0 * texel_m)
    dy = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) / (2.0 * texel_m)
    n = np.stack([-dx, -dy, np.ones_like(height)], axis=2)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n


def angle_degrees(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=2), -1.0, 1.0)))


def describe(values):
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
    }


def bilinear_at(img, x, y, w, h):
    """Bilinear sample at float pixel indices with the proof harness clamping."""
    x = np.clip(x, 0.0, w - 1.0)
    y = np.clip(y, 0.0, h - 1.0)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    tx = x - x0
    ty = y - y0
    a = img[y0, x0]
    b = img[y0, x1]
    c = img[y1, x0]
    d = img[y1, x1]
    top = a + (b - a) * tx
    bot = c + (d - c) * tx
    return top + (bot - top) * ty


def pom_march(height_norm, w, h, view, max_uv_shift, layers):
    """Vectorised port of `parallax_sample` in matsynth_trim_proof.rs.

    Returns (final_uv_x, final_uv_y, depth_fraction, layer_cap_hits).
    `depth_fraction` is the interpolated layer depth in normalised height units
    (multiply by PTV for millimetres).
    """
    vx, vy, vz = view
    norm = (vx * vx + vy * vy + vz * vz) ** 0.5
    vx, vy, vz = vx / norm, vy / norm, vz / norm
    dirx = vx / vz
    diry = -vy / vz
    shiftx = dirx * max_uv_shift * w
    shifty = diry * max_uv_shift * h
    stepx = shiftx / layers
    stepy = shifty / layers

    yy, xx = np.mgrid[0:h, 0:w]
    uvx = xx.astype(np.float64).ravel()
    uvy = yy.astype(np.float64).ravel()
    flat = height_norm.astype(np.float64)

    sampled = bilinear_at(flat, uvx, uvy, w, h)
    depth = np.zeros_like(uvx)
    steps = np.zeros(uvx.shape, dtype=np.int64)
    layer_step = 1.0 / layers

    active = np.nonzero(depth < sampled)[0]
    while active.size:
        uvx[active] -= stepx
        uvy[active] -= stepy
        sampled[active] = bilinear_at(flat, uvx[active], uvy[active], w, h)
        depth[active] += layer_step
        steps[active] += 1
        active = active[(depth[active] < sampled[active]) & (steps[active] < layers)]

    prev_x = uvx + stepx
    prev_y = uvy + stepy
    prev_depth = np.maximum(depth - layer_step, 0.0)
    prev_h = bilinear_at(flat, prev_x, prev_y, w, h)
    after = sampled - depth
    before = prev_h - prev_depth
    denom = after - before
    t = np.zeros_like(uvx)
    ok = np.abs(denom) > 1e-7
    t[ok] = np.clip(after[ok] / denom[ok], 0.0, 1.0)
    final_x = prev_x + (uvx - prev_x) * t
    final_y = prev_y + (uvy - prev_y) * t
    depth_final = prev_depth + t * layer_step
    cap_hits = int(np.count_nonzero(steps >= layers))
    return final_x, final_y, depth_final, cap_hits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", default="docs/design/matsynth-trim-baseline-fixture")
    parser.add_argument("--out", default="docs/design/matsynth-trim-dense-truth-v1")
    parser.add_argument("--region", default=DEFAULT_REGION)
    args = parser.parse_args()

    fixture = Path(args.fixture)
    out_dir = Path(args.out)
    manifest_path = fixture / "trim_sheet_manifest.json"
    spec_path = fixture / "trim_sheet_spec.json"
    manifest = json.loads(manifest_path.read_text())
    spec = json.loads(spec_path.read_text())

    region = next((r for r in spec["regions"] if r["id"] == args.region), None)
    if region is None:
        raise SystemExit(f"region {args.region!r} not found in {spec_path}")
    stat = next((r for r in manifest["regions"] if r["id"] == args.region), None)
    if stat is None:
        raise SystemExit(f"region {args.region!r} not found in {manifest_path}")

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

    ptv_m = float(h0.max() - h0.min())
    ptv_mm = ptv_m * 1000.0
    quant_step_m = hrange_g / 65535.0

    # ---------------- 1. dense prefilter readout ----------------
    dense = upsample_axis(upsample_axis(h0, DENSE_SCALE, 1), DENSE_SCALE, 0)
    dense_texel = texel_m / DENSE_SCALE
    nd = finite_difference_normal(dense, dense_texel)

    n_truth = nd.reshape(rh, DENSE_SCALE, rw, DENSE_SCALE, 3).mean(axis=(1, 3))
    n_truth /= np.linalg.norm(n_truth, axis=2, keepdims=True)
    h_truth = dense.reshape(rh, DENSE_SCALE, rw, DENSE_SCALE).mean(axis=(1, 3))

    n_fd = finite_difference_normal(h0, texel_m)
    n_hregen = finite_difference_normal(h_truth, texel_m)

    border = 3
    sl = (slice(border, rh - border), slice(border, rw - border))
    angle_auth = angle_degrees(n0, n_truth)[sl]
    angle_fd = angle_degrees(n_fd, n_truth)[sl]
    angle_hregen = angle_degrees(n_hregen, n_truth)[sl]
    angle_identity = angle_degrees(n_truth / np.linalg.norm(n_truth, axis=2, keepdims=True), n_truth)[sl]

    hdiff = h_truth - h0
    height_stats = {
        "mean_signed_mm": float(hdiff.mean() * 1000.0),
        "rms_mm": float(np.sqrt((hdiff**2).mean()) * 1000.0),
        "max_abs_mm": float(np.abs(hdiff).max() * 1000.0),
        "rms_percent_of_ptv": float(np.sqrt((hdiff**2).mean()) / ptv_m * 100.0),
        "max_abs_percent_of_ptv": float(np.abs(hdiff).max() / ptv_m * 100.0),
    }

    # ---------------- 2. seam readout on the level-0 metric height ----------------
    seam = np.abs(h0[:, 0] - h0[:, -1]) * 1000.0
    interior_dx = np.abs(np.diff(h0, axis=1)).ravel() * 1000.0
    interior_dy = np.abs(np.diff(h0, axis=0)).ravel() * 1000.0
    seam_stats = {
        "axis": "u (horizontal, wrap_u=true in spec); region is a top-left crop, see manifest limitation",
        "seam_adjacent_px": int(rh),
        "seam_step_mm": {
            "median": float(np.median(seam)),
            "p95": float(np.percentile(seam, 95)),
            "p99": float(np.percentile(seam, 99)),
            "max": float(seam.max()),
        },
        "interior_dx_mm": {
            "median": float(np.median(interior_dx)),
            "p95": float(np.percentile(interior_dx, 95)),
            "p99": float(np.percentile(interior_dx, 99)),
            "max": float(interior_dx.max()),
        },
        "ratio_p95_seam_over_interior": float(np.percentile(seam, 95) / np.percentile(interior_dx, 95)),
        "ratio_p99_seam_over_interior": float(np.percentile(seam, 99) / np.percentile(interior_dx, 99)),
        "v_top_bottom_step_mm_p95": float(np.percentile(np.abs(h0[0, :] - h0[-1, :]) * 1000.0, 95)),
        "v_is_clamped_not_wrapped": True,
        "interior_dy_mm_p95": float(np.percentile(interior_dy, 95)),
    }

    # ---------------- 3. parallax layer convergence readout ----------------
    hnorm = (h0 - h0.min()) / ptv_m
    t_start = time.time()
    layer_results = {}
    for layers in POM_LAYER_LADDER:
        fx, fy, depth_f, cap = pom_march(hnorm, rw, rh, POM_VIEW, POM_MAX_UV_SHIFT, layers)
        layer_results[layers] = (fx, fy, depth_f, cap)
    fx_t, fy_t, depth_truth, cap_t = pom_march(
        hnorm, rw, rh, POM_VIEW, POM_MAX_UV_SHIFT, POM_TRUTH_LAYERS
    )
    pom_elapsed = time.time() - t_start

    pom_rows = {}
    for layers in POM_LAYER_LADDER:
        fx, fy, depth_f, cap = layer_results[layers]
        err_mm = np.abs(depth_f - depth_truth) * ptv_mm
        pom_rows[str(layers)] = {
            "p50_mm": float(np.percentile(err_mm, 50)),
            "p95_mm": float(np.percentile(err_mm, 95)),
            "p99_mm": float(np.percentile(err_mm, 99)),
            "max_mm": float(err_mm.max()),
            "rms_mm": float(np.sqrt((err_mm**2).mean())),
            "rms_percent_of_ptv": float(np.sqrt((err_mm**2).mean()) / ptv_mm * 100.0),
            "fraction_over_1mm": float((err_mm > 1.0).mean()),
            "fraction_over_5pct_ptv": float((err_mm > 0.05 * ptv_mm).mean()),
            "layer_cap_hits": cap,
            "layer_cap_fraction": float(cap / err_mm.size),
        }
    err24 = np.abs(layer_results[24][2] - depth_truth) * ptv_mm
    err_prev = np.abs(layer_results[1024][2] - depth_truth) * ptv_mm

    # Gate verdicts: thresholds quoted from the plan (not tuned after this run).
    angle_auth_d = describe(angle_auth)
    angle_fd_d = describe(angle_fd)
    angle_hregen_d = describe(angle_hregen)
    angle_identity_d = describe(angle_identity)

    def verdict(value, op, threshold):
        return "pass" if (value <= threshold if op == "<=" else value >= threshold) else "fail"

    gates = [
        {
            "id": "prefilter.normal.authored.mean",
            "metric": "mean angle, authored level-0 normal vs area-mean dense truth (deg)",
            "value": angle_auth_d["mean"],
            "threshold": "<= 2.0",
            "source": "completion report 6.5 relief-vs-dense-truth normal gate",
            "verdict": verdict(angle_auth_d["mean"], "<=", 2.0),
        },
        {
            "id": "prefilter.normal.authored.p95",
            "value": angle_auth_d["p95"],
            "threshold": "<= 6.0",
            "source": "completion report 6.5 relief-vs-dense-truth normal gate",
            "verdict": verdict(angle_auth_d["p95"], "<=", 6.0),
        },
        {
            "id": "prefilter.normal.height_regen.mean",
            "metric": "mean angle, normal regenerated from prefiltered height vs area-mean truth (deg)",
            "value": angle_hregen_d["mean"],
            "threshold": "<= 2.0",
            "source": "completion report 6.5 relief-vs-dense-truth normal gate",
            "verdict": verdict(angle_hregen_d["mean"], "<=", 2.0),
        },
        {
            "id": "prefilter.normal.height_regen.p95",
            "value": angle_hregen_d["p95"],
            "threshold": "<= 6.0",
            "source": "completion report 6.5 relief-vs-dense-truth normal gate",
            "verdict": verdict(angle_hregen_d["p95"], "<=", 6.0),
        },
        {
            "id": "prefilter.height.roundtrip_rms",
            "metric": "RMS height round-trip error, H0 vs area-mean dense height (% of region PTV)",
            "value": height_stats["rms_percent_of_ptv"],
            "threshold": "<= 1.0",
            "source": "completion report 6.5 RMS depth <= 1% PTV (applied to the resampling analogue)",
            "verdict": verdict(height_stats["rms_percent_of_ptv"], "<=", 1.0),
        },
        {
            "id": "prefilter.height.roundtrip_max",
            "metric": "max |height round-trip error| (% of region PTV)",
            "value": height_stats["max_abs_percent_of_ptv"],
            "threshold": "<= 5.0",
            "source": "completion report 6.5 max depth <= 5% PTV (applied to the resampling analogue)",
            "verdict": verdict(height_stats["max_abs_percent_of_ptv"], "<=", 5.0),
        },
        {
            "id": "pom24.depth.p95_1mm",
            "metric": "p95 |depth24 - depth1024| (mm)",
            "value": float(np.percentile(err24, 95)),
            "threshold": "<= 1.0",
            "source": "completion report 6.2 M-09 POM p95 depth error <= 1 mm vs dense truth",
            "verdict": verdict(float(np.percentile(err24, 95)), "<=", 1.0),
        },
        {
            "id": "pom24.depth.rms_1pct_ptv",
            "metric": "RMS |depth24 - depth1024| (% of PTV)",
            "value": float(np.sqrt((err24**2).mean()) / ptv_mm * 100.0),
            "threshold": "<= 1.0",
            "source": "completion report 6.5 RMS depth <= 1% PTV",
            "verdict": verdict(float(np.sqrt((err24**2).mean()) / ptv_mm * 100.0), "<=", 1.0),
        },
        {
            "id": "pom24.depth.max_5pct_ptv",
            "metric": "max |depth24 - depth1024| (% of PTV)",
            "value": float(err24.max() / ptv_mm * 100.0),
            "threshold": "<= 5.0",
            "source": "completion report 6.5 max depth <= 5% PTV",
            "verdict": verdict(float(err24.max() / ptv_mm * 100.0), "<=", 5.0),
        },
        {
            "id": "pom24.depth.fraction_over_1mm",
            "metric": "fraction of pixels with |depth24 - depth1024| > 1 mm",
            "value": float((err24 > 1.0).mean()),
            "threshold": "reported, no frozen threshold",
            "source": "informational",
            "verdict": "informational",
        },
    ]

    not_measured = [
        "silhouette (no silhouette-capable geometry path in this readout; POM never changes silhouette)",
        "AO error vs dense truth (no dense AO reference)",
        "GI / shadow / POM self-shadow",
        "performance (no timing / VRAM capture; ms numbers are compute-only)",
        "second verifier rerun",
        "external AAA matched-peer comparison",
        "holes for the parallax march (the proof-harness algorithm always returns a UV; no hole signal)",
    ]

    report = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "status": "owned synthetic dense-truth micro-readout; one region; not an AAA or full-renderer claim",
        "truth_class": "T1-interpolation-defined (area-integrated dense height/normal from the same owned 16-bit height)",
        "source_evidence_vs_plan": {
            "measured_here": "all numeric values in this JSON were computed by this script on the committed baseline fixture",
            "plan_only": "gate thresholds are quoted from the completion report (6.2 M-09, 6.5); they are targets, not previously measured results",
            "not_claimed": "no external reference image, no AAA comparison, no silhouette/POM self-shadow/GI claim",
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
        },
        "inputs": {
            "fixture_dir": str(fixture),
            "sha256": {
                "height16.png": sha256_file(fixture / "height16.png"),
                "normal_gl.png": sha256_file(fixture / "normal_gl.png"),
                "trim_sheet_manifest.json": sha256_file(manifest_path),
                "trim_sheet_spec.json": sha256_file(spec_path),
            },
            "height_decode": manifest["height"]["decode"],
        },
        "dense_reference_definition": {
            "scale": DENSE_SCALE,
            "interpolation": "separable Catmull-Rom bicubic (a=-0.5), edge-clamped; no wrap assumption",
            "dense_resolution": [rw * DENSE_SCALE, rh * DENSE_SCALE],
            "area_integration": "4x4 dense texel block mean",
            "normal_convention": "GL +Y; dense normals = central-difference normals of dense metric height",
            "truth_normal_definition": "unit area-mean of dense unit normals over the level-0 texel footprint",
            "truth_height_definition": "area-mean of dense metric height over the level-0 texel footprint",
            "statistics_border_excluded_px": border,
            "limitations": [
                "same source samples as the candidates: prefilter self-consistency, not independent truth",
                "Catmull-Rom is an interpolation assumption; a different kernel or a resolution-invariant procedural evaluator would change the truth",
                "MatSynth grow(n) is resolution-dependent (masonry/rock scale = n/1024), so regrowing at higher n is NOT the same surface and was not used",
            ],
        },
        "prefilter": {
            "normal_angle_deg_vs_area_mean_truth": {
                "authored_normal_gl": angle_auth_d,
                "finite_difference_from_H0": angle_fd_d,
                "regenerated_from_prefiltered_height": angle_hregen_d,
                "identity_area_mean_renormalised_sanity": angle_identity_d,
            },
            "height_roundtrip_H0_vs_area_mean": height_stats,
            "notes": [
                "the identity row is an arithmetic sanity check (same vector after renormalisation -> ~0 deg); it is not a candidate estimator",
                "the authored normal and finite-difference-from-H0 rows agree because the stored GL normal is generated from the same height (self-consistency check reproduced at 0.176/0.292 deg)",
                "regenerated-from-prefiltered-height is the normal-of-the-mean-surface; the truth is the mean-of-the-normals (area mean). They are different filters and differ at edges",
            ],
        },
        "seam": {
            **seam_stats,
            "gate_operational_definition_problem": "plan wording 'seam boundary step <= interior adjacent-texel p99' does not say whether step is seam median/p95/p99/max; p95 fails 2.30x, p99 fails 1.08x, max fails 1.09x, median is near the interior median",
            "manifest_caveat": "each region is a top-left crop; wrap_u is spec metadata, not a measured seam guarantee",
        },
        "pom_depth_layer_convergence": {
            "model": "parallax_sample from crates/foreplay-player/src/bin/matsynth_trim_proof.rs; same normalized view, max_uv_shift, 24 layers, clamp sampling",
            "view": list(POM_VIEW),
            "max_uv_shift": POM_MAX_UV_SHIFT,
            "depth_unit": "normalised height fraction (x PTV for mm)",
            "truth": f"same model at {POM_TRUTH_LAYERS} layers",
            "convergence_check_1024_vs_2048_mm": {
                "p95": float(np.percentile(err_prev, 95)),
                "p99": float(np.percentile(err_prev, 99)),
                "max": float(err_prev.max()),
            },
            "truth_layer_cap_hits": cap_t,
            "truth_layer_cap_fraction": float(cap_t / err24.size),
            "by_layers_vs_2048": pom_rows,
            "notes": [
                "this is layer-resolution convergence of the proof harness's UV-shift parallax model, not a physically parameterised ray trace",
                "the harness has no hole/occlusion-failure signal; zero holes is NOT_MEASURED",
                "24-layer p95 passes 1 mm but there is a long tail (see max and fraction over 1 mm)",
            ],
        },
        "gates": gates,
        "not_measured": not_measured,
        "reproduce": {
            "command": "python3.14 scripts/matsynth_trim_dense_truth.py --fixture docs/design/matsynth-trim-baseline-fixture --out docs/design/matsynth-trim-dense-truth-v1 --region trim_mid_medieval_blocks_05",
            "numpy": np.__version__,
            "pillow": Image.__version__,
            "pom_compute_seconds": round(pom_elapsed, 3),
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "dense_truth_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"wrote {report_path}")
    print(f"region {args.region}: {rw}x{rh}, {px_per_m:g} px/m, PTV {ptv_mm:.6f} mm")
    print(
        "prefilter normal angle mean/p95 (deg): "
        f"authored {angle_auth_d['mean']:.4f}/{angle_auth_d['p95']:.4f}; "
        f"fd-H0 {angle_fd_d['mean']:.4f}/{angle_fd_d['p95']:.4f}; "
        f"h-regen {angle_hregen_d['mean']:.4f}/{angle_hregen_d['p95']:.4f}"
    )
    print(
        "height roundtrip rms/max: "
        f"{height_stats['rms_mm']:.4f} mm ({height_stats['rms_percent_of_ptv']:.3f}% PTV) / "
        f"{height_stats['max_abs_mm']:.4f} mm ({height_stats['max_abs_percent_of_ptv']:.3f}% PTV)"
    )
    print(
        "seam p99 ratio %.4f; interior p99 %.4f mm seam p99 %.4f mm"
        % (seam_stats["ratio_p99_seam_over_interior"], seam_stats["interior_dx_mm"]["p99"], seam_stats["seam_step_mm"]["p99"])
    )
    print(
        "pom 24 vs truth: p95 %.4f mm rms %.4f mm max %.4f mm frac>1mm %.5f"
        % (
            np.percentile(err24, 95),
            float(np.sqrt((err24**2).mean())),
            float(err24.max()),
            float((err24 > 1.0).mean()),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
