#!/usr/bin/env python3.14
"""MatSynth trim dense-truth T3 AO v1: own-asset hemisphere ambient-occlusion readout.

Follow-up to `scripts/matsynth_trim_dense_truth_t3.py` (Wave E, G7b).  The T3
geometry is rebuilt exactly as in that script:

    top:    z = H(x, y) = dense(x, y) - min(dense)          [metres, datum 0]
    solid:  0 <= z <= H(x, y),  (x, y) in [0, W] x [0, H]

with `dense` the T1 4x Catmull-Rom upsample (a = -0.5, edge clamp) of the
region's 16-bit height.  Two orthographic cameras (35 deg, 60 deg from +Z,
azimuth 90 deg) at 768 px/m, 4x supersampling, 16 px margin -- the SAME
image sizes / sample positions / T3 ray-height hit points as the G7b script.

AO DEFINITION (this readout's named truth operator, not a plan-mandated one)

    AO(p) = (1 / pi) * integral over the hemisphere around n(p) of
                V(p, w) * (n(p) . w) d omega

with AO in [0, 1], 1 = fully unoccluded.  n(p) is the T1 dense height-field
normal (same central-difference normal used by the T3 truth-shaded image).
V(p, w) = 1 unless the ray p + t*w enters the displaced solid at one of the
fixed geometric march steps (t in [0.5 mm, 0.30 m]); rays that leave the
solid's rectangle, go below z = 0, or exceed the field are unoccluded.

The integral is estimated with a fixed deterministic cosine-weighted
hemisphere set: 16 Hammersley points mapped by Malley's method, shifted by a
per-sample pair from a fixed 64-bit integer hash (Cranley-Patterson rotation)
so neighbours do not share the same directions, then rotated into the surface
tangent frame.  The AO
field is evaluated at all 3072 x 1536 dense surface samples = 4x the
fixture's 768 px/m texel density.  Each camera then supersamples it at the
4x4 subpixel hit points (the T3 supersample grid) and averages over the
covered subpixels of each output pixel.  No randomness beyond fixed integer
arithmetic; numpy + Pillow only, CPU only, no GPU, no external images.

CANDIDATES (same cameras, same T3 visible hit points, same 4x supersampling)

  cheap_h0_hemisphere      - the SAME operator with a visibly cheaper budget:
                             the authored 768 x 384 H0 height map (no T1
                             densification), normals from H0 finite
                             differences, 8 hemisphere samples, 12 march steps.
                             ~16x fewer lattice samples and 4x cheaper per
                             sample than the reference (64x fewer height evals).
  shipped_matsynth_ao      - the fixture's own ao.png (MatSynth Material.ao(),
                             "local height AO over 8 directions and 3 radii"),
                             decoded gray8/255, bilinear, same 4x SS.  This is
                             what the asset today ships, not a recomputation.
  control_constant_unoccluded - negative control: AO = 1 everywhere.

Metrics over all truth-mask output pixels: mean abs error, p95 abs error,
occluded fraction (two readings: mean hemisphere occlusion 1-AO and the
fraction of pixels with AO < 0.5), gates.

Gate: the plan's only AO gate is MAE <= 0.05 in AO units (external reference
review 4.3, completion report 6.5).  No plan p95 / occluded-fraction threshold
exists; this readout adds its own, clearly labelled supplementary thresholds
(p95 <= 0.15, |delta occluded fraction| <= 0.02, all AO finite).

Truth label: T3 own-procedural, own-asset displaced height field with a
named AO operator.  NOT AAA / T4, NOT T2 (no resolution-invariant surface),
NOT a complete plan-gate closure.  No feature crate or renderer file touched.

Usage (from the repository root):
    python3.14 scripts/matsynth_trim_dense_truth_t3_ao.py \
        --fixture docs/design/matsynth-trim-baseline-fixture \
        --out docs/design/matsynth-trim-dense-truth-t3-ao-v1 \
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
        "matsynth_trim_dense_truth_t3_ao.py needs numpy and Pillow.\n"
        "On this host use: python3.14 scripts/matsynth_trim_dense_truth_t3_ao.py ...\n"
        f"Import error: {exc}\n"
    )
    raise SystemExit(2)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import matsynth_trim_dense_truth_t3 as t3  # noqa: E402  (same-repo helper module)

SCHEMA = "foreplay.matsynth_trim_dense_truth_t3_ao_readout"
SCHEMA_VERSION = 1
DEFAULT_REGION = "trim_mid_medieval_blocks_05"
DENSE_SCALE = t3.DENSE_SCALE                        # 4

# ---- reference AO budget (fixed, deterministic) --------------------------- #
TRUTH_SAMPLES = 16
TRUTH_MARCH_STEPS = 24
TRUTH_T0 = 0.0005                                    # m, first march radius
TRUTH_T1 = 0.30                                      # m, finite horizon distance
TRUTH_SHIFT = 0.0
TRUTH_CHUNK = 16384
# ---- cheap height-map candidate budget ----------------------------------- #
CHEAP_SAMPLES = 8
CHEAP_MARCH_STEPS = 12
CHEAP_SHIFT = 0.0
# ---- convergence-check budget (subset of dense points) ------------------- #
CONVERGENCE_POINTS = 3000
CONVERGENCE_SEED = 20261222
CONVERGENCE_SAMPLES = 64
CONVERGENCE_STEPS = 48

AO_OCCLUDED_THRESHOLD = 0.5        # pixel called occluded when AO < this
AO_UNOCCLUDED_THRESHOLD = 0.95

# plan gate (external reference review 4.3, completion report 6.5) and this readout's
# own supplementary thresholds (NOT from the plan).
AO_PLAN_MAE_MAX = 0.05
AO_READOUT_P95_MAX = 0.15
AO_READOUT_OCCLUDED_FRACTION_TOL = 0.02

SELECTED_ERROR_VMAX = 0.25          # abs-error colour ramp clamp (AO units)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _van_der_corput(n: int) -> np.ndarray:
    """Radical inverse base 2 for i = 0..n-1 (float64)."""
    i = np.arange(n, dtype=np.int64)
    v = np.zeros(n, dtype=np.float64)
    for k in range(16):
        v += ((i >> k) & 1).astype(np.float64) * (0.5 ** (k + 1))
    return v


def _hash_unit(ids, salt) -> np.ndarray:
    """Deterministic 64-bit integer hash -> uniform float64 in [0, 1).

    Fixed integer arithmetic only (SplitMix64 finalizer); no RNG object and no
    state. Used for the per-point Cranley-Patterson rotation of the hemisphere
    sample set so that neighbouring surface points do not share directions.
    """
    with np.errstate(over="ignore"):
        x = np.asarray(ids, dtype=np.uint64) + np.uint64(salt & 0xFFFFFFFFFFFFFFFF)
        x = x * np.uint64(0x9E3779B97F4A7C15)
        x ^= x >> np.uint64(30)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / 9007199254740992.0


def ao_points(px, py, pz, nx, ny, nz, height_flat, Wd, Hd, W, H, *,
              n_samples, n_steps, t0, t1, shift_seed, chunk=TRUTH_CHUNK,
              shift_ids=None):
    """Deterministic cosine-weighted hemisphere ray-march AO at surface points.

    px,py,pz  point on the surface (metres; z is height above datum)
    nx,ny,nz  unit normal (oriented +z)
    height_flat: float array (Hd*Wd,) of heights on a regular grid whose sample
        centres are at X=(i+0.5)/Wd*W, Y=H-(j+0.5)/Hd*H; bilinear lookup, edge
        clamp (same convention as matsynth_trim_dense_truth_t3.make_dense_sampler)
    """
    px = np.asarray(px, dtype=np.float64).ravel()
    py = np.asarray(py, dtype=np.float64).ravel()
    pz = np.asarray(pz, dtype=np.float64).ravel()
    nx = np.asarray(nx, dtype=np.float64).ravel()
    ny = np.asarray(ny, dtype=np.float64).ravel()
    nz = np.asarray(nz, dtype=np.float64).ravel()
    npts = px.size
    out = np.empty(npts, dtype=np.float32)
    zf = np.asarray(height_flat, dtype=np.float32).ravel()

    i = np.arange(n_samples, dtype=np.float64)
    u0 = (i + 0.5) / float(n_samples)
    v0 = _van_der_corput(n_samples)
    ts = (t0 * (t1 / t0) ** ((np.arange(n_steps, dtype=np.float64) + 0.5) / n_steps))
    dts = np.diff(np.concatenate(([0.0], ts))).astype(np.float32)

    for c0 in range(0, npts, chunk):
        sl = slice(c0, min(c0 + chunk, npts))
        m = int(sl.stop - sl.start)
        P = np.stack((px[sl], py[sl], pz[sl]), axis=1).astype(np.float32)
        N = np.stack((nx[sl], ny[sl], nz[sl]), axis=1).astype(np.float32)
        if shift_ids is None:
            ids = np.arange(c0, c0 + m, dtype=np.uint64)
        else:
            ids = np.asarray(shift_ids, dtype=np.uint64)[sl]
        su = ((_hash_unit(ids, 0xC0FFEE01).astype(np.float32) + np.float32(shift_seed))
              % np.float32(1.0))
        sv = ((_hash_unit(ids, 0x5EEDBEEF).astype(np.float32)
               + np.float32(shift_seed * 0.7)) % np.float32(1.0))
        uu = (u0.astype(np.float32)[None, :] + su[:, None]) % 1.0
        vv = (v0.astype(np.float32)[None, :] + sv[:, None]) % 1.0
        r = np.sqrt(uu)
        phi = (2.0 * math.pi * vv).astype(np.float32)
        lx = r * np.cos(phi)
        ly = r * np.sin(phi)
        lz = np.sqrt(np.maximum(0.0, 1.0 - uu))

        # tangent frame: t = normalize(cross((0,1,0), n)); b = n x t
        T = np.stack((N[:, 2], np.zeros(m, np.float32), -N[:, 0]), axis=1)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-20)
        B = np.cross(N, T)
        dx = lx * T[:, 0, None] + ly * B[:, 0, None] + lz * N[:, 0, None]
        dy = lx * T[:, 1, None] + ly * B[:, 1, None] + lz * N[:, 1, None]
        dz = lx * T[:, 2, None] + ly * B[:, 2, None] + lz * N[:, 2, None]

        blocked = np.zeros((m, n_samples), dtype=bool)
        qx = np.repeat(P[:, 0, None], n_samples, axis=1)
        qy = np.repeat(P[:, 1, None], n_samples, axis=1)
        qz = np.repeat(P[:, 2, None], n_samples, axis=1)
        sx = np.float32(Wd / W)          # column index = X * (Wd/W) - 0.5
        sy = np.float32(Hd)              # row index = (1 - Y/H) * Hd - 0.5
        for k in range(n_steps):
            dt = dts[k]
            qx += dt * dx
            qy += dt * dy
            qz += dt * dz
            fx = qx * sx - np.float32(0.5)
            fy = (np.float32(1.0) - qy / np.float32(H)) * sy - np.float32(0.5)
            np.clip(fx, 0.0, float(Wd - 1), out=fx)
            np.clip(fy, 0.0, float(Hd - 1), out=fy)
            x0 = fx.astype(np.int32)
            y0 = fy.astype(np.int32)
            tx = fx - x0
            ty = fy - y0
            x1 = np.minimum(x0 + 1, Wd - 1)
            y1 = np.minimum(y0 + 1, Hd - 1)
            i00 = y0 * Wd + x0
            i01 = y0 * Wd + x1
            i10 = y1 * Wd + x0
            i11 = y1 * Wd + x1
            htop = zf[i00] + (zf[i01] - zf[i00]) * tx
            hbot = zf[i10] + (zf[i11] - zf[i10]) * tx
            h = htop + (hbot - htop) * ty
            hit = ((qx >= 0.0) & (qx <= W) & (qy >= 0.0) & (qy <= H) &
                   (qz >= 0.0) & (qz <= h))
            blocked |= hit
        out[sl] = 1.0 - blocked.mean(axis=1)
    return out


# --------------------------------------------------------------------------- #
# small stat helpers
# --------------------------------------------------------------------------- #
def ao_distribution(values) -> dict:
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return {"count": 0}
    return {
        "count": int(v.size),
        "min": float(v.min()),
        "p01": float(np.percentile(v, 1)),
        "p05": float(np.percentile(v, 5)),
        "p25": float(np.percentile(v, 25)),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p75": float(np.percentile(v, 75)),
        "p95": float(np.percentile(v, 95)),
        "max": float(v.max()),
    }


def ao_error_metrics(truth, cand, mask) -> dict:
    """Absolute-error + occlusion metrics over the truth-mask output pixels."""
    t = np.asarray(truth, dtype=np.float64)[mask]
    c = np.asarray(cand, dtype=np.float64)[mask]
    if t.size == 0:
        return {"count": 0}
    d = c - t
    ad = np.abs(d)
    t_occ = t < AO_OCCLUDED_THRESHOLD
    c_occ = c < AO_OCCLUDED_THRESHOLD
    union = int(np.count_nonzero(t_occ | c_occ))
    inter = int(np.count_nonzero(t_occ & c_occ))
    return {
        "count": int(t.size),
        "truth_mean_ao": float(t.mean()),
        "candidate_mean_ao": float(c.mean()),
        "mean_abs_error": float(ad.mean()),
        "mean_signed_error": float(d.mean()),
        "median_abs_error": float(np.median(ad)),
        "p95_abs_error": float(np.percentile(ad, 95)),
        "p99_abs_error": float(np.percentile(ad, 99)),
        "max_abs_error": float(ad.max()),
        "rms_error": float(np.sqrt(np.mean(d ** 2))),
        "fraction_abs_error_gt_0.05": float(np.mean(ad > 0.05)),
        "fraction_abs_error_gt_0.10": float(np.mean(ad > 0.10)),
        "truth_mean_hemisphere_occlusion": float(1.0 - t.mean()),
        "candidate_mean_hemisphere_occlusion": float(1.0 - c.mean()),
        "truth_occluded_fraction_ao_lt_0.5": float(t_occ.mean()),
        "candidate_occluded_fraction_ao_lt_0.5": float(c_occ.mean()),
        "occluded_fraction_abs_delta": float(abs(t_occ.mean() - c_occ.mean())),
        "occluded_mask_iou": float(inter / union) if union else 1.0,
        "truth_unoccluded_fraction_ao_ge_0.95": float(np.mean(t >= AO_UNOCCLUDED_THRESHOLD)),
        "candidate_unoccluded_fraction_ao_ge_0.95": float(np.mean(c >= AO_UNOCCLUDED_THRESHOLD)),
        "ao_finite_all_truth_mask_pixels": bool(np.isfinite(t).all() and np.isfinite(c).all()),
    }


def ao_gates(metrics: dict) -> dict:
    """Plan AO gate (MAE <= 0.05) + this readout's own supplementary thresholds."""
    return {
        "plan_ao_mae_le_0.05": {
            "value": metrics.get("mean_abs_error"),
            "threshold": AO_PLAN_MAE_MAX,
            "source": "plan: external reference review 4.3 / completion report 6.5 "
                      "(AO | MAE vs dense AO reference | <= 0.05)",
            "verdict": ("pass" if metrics.get("mean_abs_error", 1e9) <= AO_PLAN_MAE_MAX
                        else "fail"),
        },
        "readout_ao_p95_le_0.15": {
            "value": metrics.get("p95_abs_error"),
            "threshold": AO_READOUT_P95_MAX,
            "source": "THIS READOUT ONLY (no plan p95 AO threshold exists)",
            "verdict": ("pass" if metrics.get("p95_abs_error", 1e9) <= AO_READOUT_P95_MAX
                        else "fail"),
        },
        "readout_occluded_fraction_delta_le_0.02": {
            "value": metrics.get("occluded_fraction_abs_delta"),
            "threshold": AO_READOUT_OCCLUDED_FRACTION_TOL,
            "source": "THIS READOUT ONLY; |truth - candidate| fraction of pixels "
                      "with AO < 0.5 (no plan occluded-fraction threshold exists)",
            "verdict": ("pass" if metrics.get("occluded_fraction_abs_delta", 1e9)
                        <= AO_READOUT_OCCLUDED_FRACTION_TOL else "fail"),
        },
        "readout_ao_finite": {
            "value": 0 if metrics.get("ao_finite_all_truth_mask_pixels") else 1,
            "threshold": 0,
            "source": "THIS READOUT ONLY: non-finite AO pixels inside the truth mask",
            "verdict": "pass" if metrics.get("ao_finite_all_truth_mask_pixels") else "fail",
        },
    }


# --------------------------------------------------------------------------- #
# images
# --------------------------------------------------------------------------- #
def ao_image(ao, mask):
    img = np.zeros(ao.shape + (3,), dtype=np.uint8)
    v = np.clip(np.where(mask, ao, 0.0), 0.0, 1.0)
    g = np.round(v * 255.0).astype(np.uint8)
    img[...] = g[..., None]
    return img


def ao_error_image(abs_err, mask, vmax=SELECTED_ERROR_VMAX):
    t = np.zeros(abs_err.shape, dtype=np.float64)
    t[mask] = np.clip(abs_err[mask] / vmax, 0.0, 1.0)
    img = t3._color_ramp(t)
    img[~mask] = (0, 0, 0)
    return img


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixture", default="docs/design/matsynth-trim-baseline-fixture")
    parser.add_argument("--out", default="docs/design/matsynth-trim-dense-truth-t3-ao-v1")
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--px-per-m", type=float, default=t3.DEFAULT_PX_PER_M)
    parser.add_argument("--supersample", type=int, default=t3.DEFAULT_SUPERSAMPLE)
    parser.add_argument("--views", default=t3.DEFAULT_VIEWS)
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

    height_raw = np.asarray(Image.open(fixture / "height16.png"))
    if height_raw.ndim != 2:
        raise SystemExit("height16.png is not a single-channel 16-bit image")
    hmin_g = float(manifest["height"]["min_m"])
    hrange_g = float(manifest["height"]["range_m"])
    height_m = hmin_g + (height_raw.astype(np.float64) / 65535.0) * hrange_g
    h0 = height_m[y0:y0 + rh, x0:x0 + rw].copy()
    ptv_h0 = float(h0.max() - h0.min())

    dense_m = t3.upsample_axis(t3.upsample_axis(h0, DENSE_SCALE, 1), DENSE_SCALE, 0)
    dense_datum = float(dense_m.min())
    z_dense = dense_m - dense_datum
    z_max = float(z_dense.max())
    Hd, Wd = z_dense.shape
    dense_texel_x = W / Wd
    dense_texel_y = H / Hd
    dense_sampler = t3.make_dense_sampler(z_dense, W, H)

    # T1 dense surface normal, identical to the T3 truth shaded image convention.
    gt, gx = np.gradient(z_dense)
    gx = gx / dense_texel_x
    gt = gt / dense_texel_y
    nrm = np.stack([-gx, gt, np.ones_like(z_dense)], axis=2)
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)

    # H0 (un-densified) height above the same datum, its own finite-diff normal.
    z_h0 = h0 - dense_datum
    Hd0, Wd0 = z_h0.shape
    gt0, gx0 = np.gradient(z_h0)
    gx0 = gx0 / (W / Wd0)
    gt0 = gt0 / (H / Hd0)
    nrm0 = np.stack([-gx0, gt0, np.ones_like(z_h0)], axis=2)
    nrm0 /= np.linalg.norm(nrm0, axis=2, keepdims=True)

    # fixture AO map (already cropped to the region, gray8_unorm).
    ao_png = np.asarray(Image.open(fixture / "ao.png"))
    if ao_png.ndim == 3:
        ao_png = ao_png[..., 0]
    shipped_ao = ao_png[y0:y0 + rh, x0:x0 + rw].astype(np.float64) / 255.0

    view_angles = [float(v) for v in args.views.split(",") if v.strip()]
    ss = int(args.supersample)
    R = float(args.px_per_m)
    margin_m = t3.MARGIN_PX / R

    report = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "date": "2026-12-21",
        "mode": "ENGINE R&D / Wave F G7c - T3 AO follow-up to Wave E G7b",
        "status": "T3 own-procedural displaced-height AO reference executed; one region, two cameras",
        "truth_class": "T3-own-procedural displaced height field (same geometry/cameras as G7b T3)",
        "ao_truth_operator": ("cosine-weighted hemisphere AO around the T1 dense height-field normal, "
                              "fixed deterministic Hammersley ray-march (16 samples x 24 steps), "
                              "evaluated on all 3072x1536 dense surface samples (4x the 768 px/m "
                              "texel density) and supersampled per camera at the T3 4x4 subpixel grid"),
        "t3_label": "T3 own procedural (own MatSynth trim fixture); NOT AAA/T4",
        "aaa_comparison": "NOT_MEASURED: owned procedural fixture, not an AAA asset or capture",
        "t2_status": "NOT_AVAILABLE (MatSynth grow(n) resolution-dependent; no analytic evaluator)",
        "no_feature_crate_changes": True,
        "no_external_images": True,
        "command": (
            "python3.14 scripts/matsynth_trim_dense_truth_t3_ao.py "
            f"--fixture {args.fixture} --out {args.out} --region {args.region} "
            f"--px-per-m {args.px_per_m:g} --supersample {ss} --views {args.views}"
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
            "dense_geometry_ptv_mm": z_max * 1000.0,
            "dense_grid": [int(Wd), int(Hd)],
            "h0_grid": [int(Wd0), int(Hd0)],
            "dense_texel_mm": [dense_texel_x * 1000.0, dense_texel_y * 1000.0],
            "height_decode": "height_m = manifest.height.min_m + u16/65535 * manifest.height.range_m",
            "sha256": {
                "height16.png": sha256_file(fixture / "height16.png"),
                "ao.png": sha256_file(fixture / "ao.png"),
                "trim_sheet_manifest.json": sha256_file(manifest_path),
                "trim_sheet_spec.json": sha256_file(spec_path),
                "scripts/matsynth_trim_dense_truth_t3.py":
                    sha256_file(SCRIPT_DIR / "matsynth_trim_dense_truth_t3.py"),
                "scripts/matsynth_trim_dense_truth_t3_ao.py": sha256_file(Path(__file__)),
            },
        },
        "reference_definition": {
            "ao_integral": "AO(p) = (1/pi) * INT over hemisphere about n(p) of V(p,w)*(n.w) dw; AO in [0,1]",
            "ao_scale": "dimensionless, 1 = fully unoccluded, 0 = fully occluded",
            "solid": "z in [0, H(x,y)] over the 1.0 x 0.5 m rectangle; the same T3 displaced solid; "
                     "implicit vertical side walls; outside the rectangle is empty",
            "normal": "T1 dense height-field central-difference normal (same as T3 truth shaded image), +z oriented",
            "hemisphere_samples": int(TRUTH_SAMPLES),
            "hemisphere_sampling": "Hammersley (u=(i+0.5)/N, v=radical_inverse_2(i)) mapped by Malley's "
                                   "method to a cosine-weighted hemisphere, then rotated per point by a "
                                   "fixed 64-bit integer-hash Cranley-Patterson shift, then into the "
                                   "surface tangent frame",
            "march_steps": int(TRUTH_MARCH_STEPS),
            "march_radii_m": [TRUTH_T0, TRUTH_T1],
            "march_radius_spacing": "geometric, t_k = t0*(t1/t0)^((k+0.5)/steps)",
            "occlusion_test": "ray at a march step is blocked iff inside the rectangle, 0 <= z <= H(x,y)",
            "ao_field": "evaluated at all 3072x1536 dense surface samples (4x the 768 px/m fixture texel density)",
            "supersampling": "each camera pixel = mean AO over the covered 4x4 T3 supersample hit points "
                             "(visible surface points from the G7b column-sweep depth)",
            "pixel_ao_for_mask": "mean over covered subpixels only; truth mask = T3 4x4 coverage alpha >= 0.5",
            "det_shift": "per-point shift pair = SplitMix64-finalizer hash of the dense lattice index "
                         "(salts 0xC0FFEE01, 0x5EEDBEEF) plus seed offset; no RNG state is used",
            "ground_truth_limits": "one own-procedural region, two orthographic cameras (35, 60 deg), "
                                   "one azimuth; finite horizon 0.30 m; T1-interpolated height (not T2); "
                                   "not AAA/T4; no GI, no temporal, no second verifier",
        },
        "candidate_definitions": {
            "cheap_h0_hemisphere": {
                "kind": "cheap_height_map_candidate",
                "height_field": "authored H0 at 768x384 (no T1 densification); bilinear",
                "normal": "finite differences of H0",
                "samples": int(CHEAP_SAMPLES),
                "march_steps": int(CHEAP_MARCH_STEPS),
                "march_radii_m": [TRUTH_T0, TRUTH_T1],
                "description": "same cosine-weighted hemisphere operator, cheaper budget: H0 height map, "
                               "8 samples, 12 march steps; evaluated at the same T3 visible hit points, 4x SS",
                "relative_cost": "16x fewer AO lattice samples and 4x fewer sample-steps = ~64x fewer "
                                 "height evaluations than the reference",
            },
            "shipped_matsynth_ao": {
                "kind": "authored_asset_ao_map",
                "source": "fixture ao.png (gray8_unorm) cropped to the region, value = gray/255",
                "description": "MatSynth Material.ao(): local height AO over 8 directions and 3 radii "
                               "(manifest channels[ao]); what the T1 asset ships today; same 4x SS sampling",
            },
            "control_constant_unoccluded": {
                "kind": "negative_control",
                "description": "negative control: AO = 1 everywhere (fully unoccluded); error = mean occlusion",
            },
        },
        "thresholds": {
            "plan_ao_mae_max": {
                "value": AO_PLAN_MAE_MAX,
                "source": "external reference review 4.3 / completion report 6.5: AO | MAE vs dense AO reference | <= 0.05",
                "units": "AO units (0..1)",
            },
            "readout_ao_p95_max": {
                "value": AO_READOUT_P95_MAX,
                "source": "THIS READOUT ONLY: no plan p95 AO threshold exists",
            },
            "readout_occluded_fraction_delta_max": {
                "value": AO_READOUT_OCCLUDED_FRACTION_TOL,
                "source": "THIS READOUT ONLY: |truth - candidate| fraction of truth-mask pixels with AO < 0.5",
            },
            "occluded_pixel_threshold": {"value": AO_OCCLUDED_THRESHOLD,
                                          "definition": "pixel is called occluded when AO < 0.5"},
            "unoccluded_pixel_threshold": {"value": AO_UNOCCLUDED_THRESHOLD},
        },
        "views": {},
        "convergence_checks": {},
        "not_measured": [
            "T3 normal-angle gate (separate T1 normal readouts exist)",
            "GI / shadows / POM self-shadow / temporal / performance",
            "second independent verifier run",
            "external matched-peer / AAA asset or capture (T4)",
            "T2 resolution-invariant procedural surface",
            "any engine-renderer AO implementation (this is a script-only own-asset reference)",
        ],
    }

    # ------------------------------------------------------------------ #
    # build the T3 truth views (same geometry/cameras/supersample grid)
    # ------------------------------------------------------------------ #
    view_geom = {}
    for theta_deg in view_angles:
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
        t0v = time.time()
        tm_sup, td_sup = t3.render_sweep(dense_sampler, xs, ys, W=W, H=H, cos_t=cth,
                                         sin_t=sth, s_min=s_min, dense_rows=Hd,
                                         subdivide=1)
        alpha, depth_px = t3.downsample(tm_sup, td_sup, ss)
        truth_mask = alpha >= 0.5
        # visible surface hit point (base Y) for every supersample
        Ybase = -(ys[:, None] - sth * td_sup) / cth
        view_geom[view_id] = {
            "theta_deg": theta_deg, "cth": cth, "sth": sth,
            "xs": xs, "ys": ys, "nx_out": nx_out, "ny_out": ny_out,
            "tm_sup": tm_sup, "td_sup": td_sup, "alpha": alpha,
            "truth_mask": truth_mask, "Ybase": Ybase,
            "render_seconds": time.time() - t0v,
        }
        print(f"[{view_id}] T3 sweep {nx_out}x{ny_out}px, truth mask "
              f"{int(truth_mask.sum())} px, covered subsamples {int(tm_sup.sum())} "
              f"({view_geom[view_id]['render_seconds']:.1f}s)", flush=True)

    # ------------------------------------------------------------------ #
    # truth AO field on the dense surface lattice
    # ------------------------------------------------------------------ #
    ty, tx = np.meshgrid((H - (np.arange(Hd, dtype=np.float64) + 0.5) / Hd * H),
                         (np.arange(Wd, dtype=np.float64) + 0.5) / Wd * W, indexing="ij")
    t_x = tx.reshape(-1)
    t_y = ty.reshape(-1)
    t_z = z_dense.reshape(-1)
    t_nx = nrm[..., 0].reshape(-1)
    t_ny = nrm[..., 1].reshape(-1)
    t_nz = nrm[..., 2].reshape(-1)

    t_ao0 = time.time()
    ao_dense = ao_points(t_x, t_y, t_z, t_nx, t_ny, t_nz, z_dense.ravel(), Wd, Hd, W, H,
                         n_samples=TRUTH_SAMPLES, n_steps=TRUTH_MARCH_STEPS,
                         t0=TRUTH_T0, t1=TRUTH_T1, shift_seed=TRUTH_SHIFT,
                         chunk=TRUTH_CHUNK).reshape(Hd, Wd).astype(np.float64)
    truth_ao_seconds = time.time() - t_ao0
    print(f"[truth-ao] dense lattice {Wd}x{Hd} ({Wd * Hd} samples, "
          f"{TRUTH_SAMPLES} samples x {TRUTH_MARCH_STEPS} steps): "
          f"mean {ao_dense.mean():.4f} ({truth_ao_seconds:.1f}s)", flush=True)

    # ------------------------------------------------------------------ #
    # candidate AO fields (evaluated on their own cheap lattices)
    # ------------------------------------------------------------------ #
    c_ao0 = time.time()
    rows0, cols0 = np.meshgrid(np.arange(Hd0), np.arange(Wd0), indexing="ij")
    Xh = ((cols0 + 0.5) / Wd0 * W).reshape(-1)
    Yh = (H - (rows0 + 0.5) / Hd0 * H).reshape(-1)
    Zh = z_h0.reshape(-1)
    cheap_ao_h0 = ao_points(Xh, Yh, Zh, nrm0[..., 0].reshape(-1), nrm0[..., 1].reshape(-1),
                            nrm0[..., 2].reshape(-1), z_h0.ravel(), Wd0, Hd0, W, H,
                            n_samples=CHEAP_SAMPLES, n_steps=CHEAP_MARCH_STEPS,
                            t0=TRUTH_T0, t1=TRUTH_T1, shift_seed=CHEAP_SHIFT,
                            chunk=TRUTH_CHUNK).reshape(Hd0, Wd0).astype(np.float64)
    cheap_ao_seconds = time.time() - c_ao0
    print(f"[cheap-ao] H0 lattice {Wd0}x{Hd0} ({Wd0 * Hd0} samples, "
          f"{CHEAP_SAMPLES} samples x {CHEAP_MARCH_STEPS} steps): "
          f"mean {cheap_ao_h0.mean():.4f} ({cheap_ao_seconds:.1f}s)", flush=True)

    ao_dense_sampler = t3.make_dense_sampler(ao_dense, W, H)
    cheap_ao_sampler = t3.make_dense_sampler(cheap_ao_h0, W, H)
    shipped_ao_sampler = t3.make_dense_sampler(shipped_ao, W, H)

    # ------------------------------------------------------------------ #
    # per-view supersample + metrics
    # ------------------------------------------------------------------ #
    for view_id, vg in view_geom.items():
        t_v = time.time()
        tm_sup = vg["tm_sup"]
        truth_mask = vg["truth_mask"]
        xs = vg["xs"]
        Ybase = vg["Ybase"]
        ny_out, nx_out = vg["ny_out"], vg["nx_out"]
        Xin = np.broadcast_to(xs[None, :], tm_sup.shape)

        m = tm_sup.reshape(ny_out, ss, nx_out, ss)
        count = m.sum(axis=(1, 3)).astype(np.float64)

        def accumulate(field_sampler):
            sup = np.zeros(tm_sup.shape, dtype=np.float64)
            sup[tm_sup] = field_sampler(Xin[tm_sup], Ybase[tm_sup])
            s = sup.reshape(ny_out, ss, nx_out, ss).sum(axis=(1, 3))
            px = np.full((ny_out, nx_out), np.nan, dtype=np.float64)
            nz = count > 0
            px[nz] = s[nz] / count[nz]
            return px

        truth_ao_px = accumulate(ao_dense_sampler)
        cheap_ao_px = accumulate(cheap_ao_sampler)
        shipped_ao_px = accumulate(shipped_ao_sampler)
        const_ao_px = np.ones((ny_out, nx_out), dtype=np.float64)

        candidates_px = {
            "cheap_h0_hemisphere": cheap_ao_px,
            "shipped_matsynth_ao": shipped_ao_px,
            "control_constant_unoccluded": const_ao_px,
        }

        vout = {
            "polar_deg": vg["theta_deg"],
            "image_size_output_px": [int(nx_out), int(ny_out)],
            "image_size_supersample_px": [int(vg["xs"].size), int(vg["ys"].size)],
            "truth_mask_pixels": int(truth_mask.sum()),
            "truth_mask_fraction_of_image": float(truth_mask.mean()),
            "covered_subsamples": int(tm_sup.sum()),
            "mean_covered_subsamples_per_truth_pixel": float(tm_sup.sum() / max(1, truth_mask.sum())),
            "truth_ao_distribution_over_truth_mask": ao_distribution(truth_ao_px[truth_mask]),
            "truth_mean_hemisphere_occlusion": float(1.0 - np.nanmean(truth_ao_px[truth_mask])),
            "truth_occluded_fraction_ao_lt_0.5": float(np.mean(truth_ao_px[truth_mask] < 0.5)),
            "truth_unoccluded_fraction_ao_ge_0.95":
                float(np.mean(truth_ao_px[truth_mask] >= 0.95)),
            "truth_ao_finite_in_truth_mask": bool(np.isfinite(truth_ao_px[truth_mask]).all()),
            "candidates": {},
            "seconds": 0.0,
        }

        # write truth AO view image before candidates
        Image.fromarray(ao_image(truth_ao_px, truth_mask)).save(
            out_dir / f"truth_ao_{view_id}.png")

        for name, cpx in candidates_px.items():
            met = ao_error_metrics(truth_ao_px, cpx, truth_mask)
            gates = ao_gates(met)
            vout["candidates"][name] = {
                "metrics": met,
                "gates": gates,
                "plan_ao_gate_pass": gates["plan_ao_mae_le_0.05"]["verdict"] == "pass",
                "readout_supplementary_gate_pass":
                    all(gates[k]["verdict"] == "pass" for k in
                        ("readout_ao_p95_le_0.15",
                         "readout_occluded_fraction_delta_le_0.02",
                         "readout_ao_finite")),
                "candidate_ao_distribution_over_truth_mask": ao_distribution(cpx[truth_mask]),
            }
            abs_err = np.abs(cpx - truth_ao_px)
            if name != "control_constant_unoccluded":
                Image.fromarray(ao_image(cpx, truth_mask)).save(
                    out_dir / f"{name}_ao_{view_id}.png")
                Image.fromarray(ao_error_image(abs_err, truth_mask)).save(
                    out_dir / f"ao_error_{name}_{view_id}.png")
            print(f"[{view_id}] {name}: MAE {met['mean_abs_error']:.4f}  "
                  f"p95 {met['p95_abs_error']:.4f}  max {met['max_abs_error']:.4f}  "
                  f"occl {met['truth_occluded_fraction_ao_lt_0.5']:.4f} -> "
                  f"{met['candidate_occluded_fraction_ao_lt_0.5']:.4f}  "
                  f"plan_gate {vout['candidates'][name]['plan_ao_gate_pass']}", flush=True)

        vout["seconds"] = round(time.time() - t_v, 3)
        report["views"][view_id] = vout
        del truth_ao_px, cheap_ao_px, shipped_ao_px

    # truth AO field image (dense lattice)
    Image.fromarray(np.clip(np.round(ao_dense * 255.0), 0, 255).astype(np.uint8)).save(
        out_dir / "truth_ao_field_4x.png")

    # ------------------------------------------------------------------ #
    # convergence / determinism checks on a deterministic dense subset
    # ------------------------------------------------------------------ #
    rng = np.random.default_rng(CONVERGENCE_SEED)
    npts = Wd * Hd
    sel = rng.choice(npts, size=min(CONVERGENCE_POINTS, npts), replace=False)
    sx_, sy_, sz_ = t_x[sel], t_y[sel], t_z[sel]
    snx, sny, snz = t_nx[sel], t_ny[sel], t_nz[sel]
    t_c = time.time()
    hq = ao_points(sx_, sy_, sz_, snx, sny, snz, z_dense.ravel(), Wd, Hd, W, H,
                   n_samples=CONVERGENCE_SAMPLES, n_steps=CONVERGENCE_STEPS,
                   t0=TRUTH_T0, t1=TRUTH_T1, shift_seed=0.31,
                   chunk=TRUTH_CHUNK, shift_ids=sel).astype(np.float64)
    base_sub = ao_dense.reshape(-1)[sel].astype(np.float64)
    d_conv = hq - base_sub
    # re-run the reference budget on the same subset: deterministic repeat
    ref_rep = ao_points(sx_, sy_, sz_, snx, sny, snz, z_dense.ravel(), Wd, Hd, W, H,
                        n_samples=TRUTH_SAMPLES, n_steps=TRUTH_MARCH_STEPS,
                        t0=TRUTH_T0, t1=TRUTH_T1, shift_seed=TRUTH_SHIFT,
                        chunk=TRUTH_CHUNK, shift_ids=sel).astype(np.float64)
    # march-range sensitivity: same sample budget but 0.15 m horizon
    short = ao_points(sx_, sy_, sz_, snx, sny, snz, z_dense.ravel(), Wd, Hd, W, H,
                      n_samples=TRUTH_SAMPLES, n_steps=TRUTH_MARCH_STEPS,
                      t0=TRUTH_T0, t1=0.15, shift_seed=TRUTH_SHIFT,
                      chunk=TRUTH_CHUNK, shift_ids=sel).astype(np.float64)
    report["convergence_checks"] = {
        "subset_points": int(sel.size),
        "subset_rng_seed": int(CONVERGENCE_SEED),
        "reference_budget": {"samples": int(TRUTH_SAMPLES), "steps": int(TRUTH_MARCH_STEPS),
                             "t_max_m": TRUTH_T1},
        "high_quality_budget": {"samples": int(CONVERGENCE_SAMPLES),
                                "steps": int(CONVERGENCE_STEPS), "t_max_m": TRUTH_T1,
                                "shift_seed": 0.31, "independent_direction_set": True},
        "high_quality_vs_reference": {
            "mean_abs_delta_ao": float(np.abs(d_conv).mean()),
            "p95_abs_delta_ao": float(np.percentile(np.abs(d_conv), 95)),
            "max_abs_delta_ao": float(np.abs(d_conv).max()),
            "mean_signed_delta_ao": float(d_conv.mean()),
            "pearson_r": float(np.corrcoef(hq, base_sub)[0, 1]),
            "note": "per dense-lattice-sample Monte-Carlo difference. The output pixel AO is a "
                    "4x4-subpixel mean, which averages ~16 such samples; this is a per-sample "
                    "statistic, not a per-pixel error bound.",
        },
        "bitwise_repeat_identical": bool(np.array_equal(ref_rep, base_sub)),
        "march_range_check_t_max_0.15_vs_0.30": {
            "mean_abs_delta_ao": float(np.abs(short - base_sub).mean()),
            "p95_abs_delta_ao": float(np.percentile(np.abs(short - base_sub), 95)),
            "max_abs_delta_ao": float(np.abs(short - base_sub).max()),
        },
        "seconds": round(time.time() - t_c, 2),
    }
    print(f"[convergence] hq-vs-ref mean|d| {np.abs(d_conv).mean():.4f} "
          f"p95 {np.percentile(np.abs(d_conv), 95):.4f}; repeat bitwise identical: "
          f"{np.array_equal(ref_rep, base_sub)}; t_max delta mean|d| "
          f"{np.abs(short - base_sub).mean():.4f}", flush=True)

    # ------------------------------------------------------------------ #
    # summary tables
    # ------------------------------------------------------------------ #
    cand_names = ["cheap_h0_hemisphere", "shipped_matsynth_ao", "control_constant_unoccluded"]
    summary = {"candidates": {}}
    for name in cand_names:
        entry = {"views": {}}
        for vid, v in report["views"].items():
            cm = v["candidates"][name]
            met = cm["metrics"]
            entry["views"][vid] = {
                "mean_abs_error": met["mean_abs_error"],
                "p95_abs_error": met["p95_abs_error"],
                "max_abs_error": met["max_abs_error"],
                "rms_error": met["rms_error"],
                "mean_signed_error": met["mean_signed_error"],
                "truth_occluded_fraction_ao_lt_0.5": met["truth_occluded_fraction_ao_lt_0.5"],
                "candidate_occluded_fraction_ao_lt_0.5":
                    met["candidate_occluded_fraction_ao_lt_0.5"],
                "occluded_fraction_abs_delta": met["occluded_fraction_abs_delta"],
                "truth_mean_hemisphere_occlusion": met["truth_mean_hemisphere_occlusion"],
                "candidate_mean_hemisphere_occlusion": met["candidate_mean_hemisphere_occlusion"],
                "plan_ao_gate_pass": cm["plan_ao_gate_pass"],
                "readout_supplementary_gate_pass": cm["readout_supplementary_gate_pass"],
            }
        entry["all_views_plan_ao_gate_pass"] = all(
            e["plan_ao_gate_pass"] for e in entry["views"].values())
        entry["all_views_readout_supplementary_gate_pass"] = all(
            e["readout_supplementary_gate_pass"] for e in entry["views"].values())
        entry["worst_view_mean_abs_error"] = max(
            e["mean_abs_error"] for e in entry["views"].values())
        entry["worst_view_p95_abs_error"] = max(
            e["p95_abs_error"] for e in entry["views"].values())
        entry["worst_view_max_abs_error"] = max(
            e["max_abs_error"] for e in entry["views"].values())
        summary["candidates"][name] = entry
    report["summary"] = summary
    report["ao_truth_summary"] = {
        vid: {
            "truth_mean_ao": v["truth_ao_distribution_over_truth_mask"]["mean"],
            "truth_mean_hemisphere_occlusion": v["truth_mean_hemisphere_occlusion"],
            "truth_occluded_fraction_ao_lt_0.5": v["truth_occluded_fraction_ao_lt_0.5"],
            "truth_unoccluded_fraction_ao_ge_0.95":
                v["truth_unoccluded_fraction_ao_ge_0.95"],
        } for vid, v in report["views"].items()
    }
    report["gate_answer"] = {
        "status": "T3 own-asset AO measured for ONE owned procedural region, TWO cameras",
        "plan_ao_gate": ("external review 4.3: AO MAE <= 0.05 vs the dense AO reference. "
                         "Applied to cheap_h0_hemisphere: " +
                         ("PASS at both views" if summary["candidates"]["cheap_h0_hemisphere"]
                          ["all_views_plan_ao_gate_pass"] else "FAIL at >=1 view") + "."),
        "supplementary_gate": ("THIS READOUT ONLY (no plan p95 / occluded-fraction AO threshold): "
                               "p95 <= 0.15, |occluded-fraction delta| <= 0.02, all AO finite. "
                               "cheap_h0_hemisphere: " +
                               ("PASS at both views" if summary["candidates"]["cheap_h0_hemisphere"]
                                ["all_views_readout_supplementary_gate_pass"]
                                else "FAIL at >=1 view") + "."),
        "truth_label": "T3 own procedural own-asset reference; NOT AAA/T4, NOT T2.",
        "not_a_full_gate_closure": (
            "one region, two orthographic cameras, one azimuth; own height field only; no "
            "independent second verifier; no T4/AAA comparison; no engine-renderer AO comparison; "
            "the plan's other gates (normal angle, GI, temporal, performance) are not measured here"),
    }

    # ------------------------------------------------------------------ #
    # images: overview contact sheet (rows = views, columns = truth/candidate/error)
    # ------------------------------------------------------------------ #
    try:
        cols = [("truth_ao_{vid}.png", "truth AO"),
                ("cheap_h0_hemisphere_ao_{vid}.png", "cheap H0 AO"),
                ("ao_error_cheap_h0_hemisphere_{vid}.png", "|err| cheap (0-0.25)"),
                ("shipped_matsynth_ao_ao_{vid}.png", "shipped AO"),
                ("ao_error_shipped_matsynth_ao_{vid}.png", "|err| shipped (0-0.25)")]
        rows = []
        for vid in report["views"]:
            row = []
            for pat, lab in cols:
                fn = pat.format(vid=vid)
                im = Image.open(out_dir / fn).convert("RGB")
                row.append((lab, im))
            rows.append((vid, row))
        pad, label_h = 8, 18
        pw = max(im.width for _, row in rows for _, im in row)
        ph = max(im.height for _, row in rows for _, im in row)
        sheet = Image.new("RGB", (pw * len(cols) + pad * (len(cols) + 1),
                                  (ph + label_h) * len(rows) + pad * (len(rows) + 1)),
                          (24, 24, 28))
        d = ImageDraw.Draw(sheet)
        for r, (vid, row) in enumerate(rows):
            y = pad + r * (ph + label_h + pad)
            for c, (lab, im) in enumerate(row):
                x = pad + c * (pw + pad)
                sheet.paste(im, (x, y + label_h))
                d.text((x + 2, y + 3), f"{vid}  {lab}", fill=(230, 230, 230))
        sheet.save(out_dir / "t3_ao_overview.png")
    except Exception as exc:  # visual only; don't fail the measurement
        print(f"overview sheet skipped: {exc}")

    # ------------------------------------------------------------------ #
    # outputs + hashes + JSON last
    # ------------------------------------------------------------------ #
    out_files = sorted(p.name for p in out_dir.iterdir()
                       if p.is_file() and p.suffix.lower() == ".png")
    report["outputs"] = {
        "json": "dense_truth_t3_ao_report_v1.json",
        "images": {f: sha256_file(out_dir / f) for f in out_files},
    }
    report["runtime_seconds"] = round(time.time() - t_start, 2)
    report["runtime_breakdown"] = {
        "truth_ao_seconds": round(truth_ao_seconds, 2),
        "cheap_ao_seconds": round(cheap_ao_seconds, 2),
        "view_geometry_seconds": round(sum(v["render_seconds"] for v in view_geom.values()), 2),
        "total_seconds": report["runtime_seconds"],
    }
    (out_dir / "dense_truth_t3_ao_report_v1.json").write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n")
    print(f"wrote {out_dir / 'dense_truth_t3_ao_report_v1.json'}  "
          f"({report['runtime_seconds']}s total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
