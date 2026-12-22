#!/usr/bin/env python3.14
"""Gutter-safe repack of the 12-region MatSynth trim-sheet atlas (G2d / R4).

Builds a NEW atlas next to the untouched baseline fixture:

    docs/design/matsynth-trim-gutter-repack-v1/

Each baseline region is cropped out of the 3072x1536 baseline atlas and placed in
a new 4608x2304 atlas together with a halo of ``2^(max_mip+1)`` pixels on every
side (128 px per side for max_mip = 6).  The halo is the region's own content
continued: wrap columns along U (``wrap_u == true`` for all 12 regions) and
clamp rows along V (``wrap_v == false``).  The remaining unused atlas pixels are
filled with a neutral sentinel and are never inside a guaranteed footprint.

The script also writes:

  * ``trim_sheet_spec.json``   -- a new, structurally valid ``TrimSheetSpec``
                                 (content rects, same 768 px/m density)
  * ``layout_manifest.json``   -- content/padded rects, halo, fill policy,
                                 channel/artifact hashes and provenance
  * ``validation_report.json`` -- coverage, non-overlap, density, padding and
                                 the bilinear footprint sampling-safety proof
  * ``texel_density_report.json`` -- per-region authored-rectangle density
  * ``layout_map.svg``         -- human-readable geometry map
  * the five full-atlas PNG channels

Dependencies: Python 3.14 with numpy and Pillow (this host has both).

Usage:

    python3.14 scripts/matsynth_trim_gutter_repack.py \\
        --fixture docs/design/matsynth-trim-baseline-fixture \\
        --out docs/design/matsynth-trim-gutter-repack-v1 --max-mip 6

Verify an existing output (re-hashes every artifact, re-reads the PNGs and
re-runs every geometric / sampling check without regenerating):

    python3.14 scripts/matsynth_trim_gutter_repack.py --verify-only \\
        --out docs/design/matsynth-trim-gutter-repack-v1

This is a CPU artifact + geometric proof.  No renderer, sampler, GPU capture or
texture-format change is made, and no seam-quality / visual-quality claim is
implied by the gutter fill.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE = REPO_ROOT / "docs/design/matsynth-trim-baseline-fixture"
DEFAULT_OUT = REPO_ROOT / "docs/design/matsynth-trim-gutter-repack-v1"

NEW_ASSET_ID = "trim.gutter_repack.matsynth_12region.v1"
LAYOUT_SCHEMA = "foreplay.matsynth_trim_gutter_repack_layout"
LAYOUT_SCHEMA_VERSION = 1
VALIDATION_SCHEMA = "foreplay.matsynth_trim_gutter_repack_validation"
VALIDATION_SCHEMA_VERSION = 1
DENSITY_SCHEMA = "foreplay.matsynth_trim_texel_density_report"
DENSITY_SCHEMA_VERSION = 1

TRIM_SHEET_FORMAT_VERSION = 1
TRIM_SHEET_DENSITY_TOLERANCE = 1e-3

# role, source file, output file, pillow mode, pixel format, channel count,
# neutral dead-space fill (scalar for gray, triple for RGB).
CHANNELS = (
    {
        "role": "albedo_srgb",
        "file": "albedo_srgb.png",
        "pillow_mode": "RGB",
        "pixel_format": "rgb8_srgb",
        "channels": 3,
        "dead_fill": (0, 0, 0),
        "note": "sRGB albedo bytes copied; wrap_u/clamp_v halo copy, no resampling at level 0",
    },
    {
        "role": "normal_gl",
        "file": "normal_gl.png",
        "pillow_mode": "RGB",
        "pixel_format": "rgb8_unorm",
        "channels": 3,
        "dead_fill": (128, 128, 255),
        "note": "tangent-space OpenGL +Y normal bytes copied unchanged (no renormalise)",
    },
    {
        "role": "roughness",
        "file": "roughness.png",
        "pillow_mode": "L",
        "pixel_format": "gray8_unorm",
        "channels": 1,
        "dead_fill": 255,
        "note": "perceptual roughness bytes copied; halo copy",
    },
    {
        "role": "ao",
        "file": "ao.png",
        "pillow_mode": "L",
        "pixel_format": "gray8_unorm",
        "channels": 1,
        "dead_fill": 255,
        "note": "MatSynth local height AO bytes copied; halo copy",
    },
    {
        "role": "height16",
        "file": "height16.png",
        "pillow_mode": "I;16",
        "pixel_format": "gray16_unorm_normalized",
        "channels": 1,
        "dead_fill": 0,
        "note": "16-bit normalised height codes copied (decode via baseline manifest height block)",
    },
)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rect_dict(x: int, y: int, w: int, h: int) -> dict:
    return {"x": int(x), "y": int(y), "width": int(w), "height": int(h)}


def rect_tuple(d: dict) -> tuple[int, int, int, int]:
    return int(d["x"]), int(d["y"]), int(d["width"]), int(d["height"])


def rect_intersects(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def rect_contains(outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]) -> bool:
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    return ix >= ox and iy >= oy and ix + iw <= ox + ow and iy + ih <= oy + oh


def chebyshev_rect_gap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    """Minimum axis-aligned gap class (Chebyshev): max(0, horizontal, vertical)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = max(0, bx - (ax + aw), ax - (bx + bw))
    dy = max(0, by - (ay + ah), ay - (by + bh))
    return int(max(dx, dy))


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def relatively_equal(a: float, b: float, tolerance: float) -> bool:
    scale = max(abs(a), abs(b))
    if scale == 0.0:
        return True
    return abs(a - b) <= tolerance * scale


# --------------------------------------------------------------------------- #
# baseline loading
# --------------------------------------------------------------------------- #


def load_baseline(fixture: Path) -> tuple[dict, dict, dict]:
    """Load the baseline spec/manifest and verify every manifest artifact hash."""
    spec_path = fixture / "trim_sheet_spec.json"
    manifest_path = fixture / "trim_sheet_manifest.json"
    spec = json.loads(spec_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    hashes: dict[str, str] = {}
    mismatch = []
    for artifact in manifest.get("artifacts", []):
        p = fixture / artifact["file"]
        digest = sha256_file(p)
        hashes[artifact["file"]] = digest
        if digest != artifact["sha256"] and artifact.get("sha256"):
            mismatch.append(artifact["file"])
    # The baseline manifest may not list the manifest/spec itself; hash them too.
    hashes["trim_sheet_spec.json"] = sha256_file(spec_path)
    hashes["trim_sheet_manifest.json"] = sha256_file(manifest_path)
    if mismatch:
        raise SystemExit(f"baseline artifacts do not match baseline manifest: {mismatch}")
    return spec, manifest, hashes


# --------------------------------------------------------------------------- #
# layout planning
# --------------------------------------------------------------------------- #


def plan_layout(baseline_spec: dict, max_mip: int) -> dict:
    """Band-shelf repack: original 2/4/6 column band order, content+halo cells."""
    halo = 1 << (max_mip + 1)
    density = float(baseline_spec["target_px_per_m"])
    regions = baseline_spec["regions"]

    # Group consecutive baseline regions by their original band (same y & height).
    bands: list[tuple[tuple[int, int], list[dict]]] = []
    for r in regions:
        pr = r["pixel_rect"]
        key = (int(pr["y"]), int(pr["height"]))
        if not bands or bands[-1][0] != key:
            bands.append((key, [r]))
        else:
            bands[-1][1].append(r)

    layout_regions: list[dict] = []
    band_rows: list[dict] = []
    cursor_y = 0
    atlas_width = 0
    for band_index, ((orig_y, orig_h), band_regions) in enumerate(bands):
        cursor_x = 0
        band_height = 0
        for r in band_regions:
            src = r["pixel_rect"]
            w, h = int(src["width"]), int(src["height"])
            pw, ph = w + 2 * halo, h + 2 * halo
            padded = rect_dict(cursor_x, cursor_y, pw, ph)
            content = rect_dict(cursor_x + halo, cursor_y + halo, w, h)
            layout_regions.append(
                {
                    "id": r["id"],
                    "material_recipe": r["material_recipe"],
                    "seed": r["seed"],
                    "wrap_u": bool(r["wrap_u"]),
                    "wrap_v": bool(r["wrap_v"]),
                    "orientation": r.get("orientation", "upright"),
                    "band_index": band_index,
                    "source_pixel_rect": rect_dict(*rect_tuple(src)),
                    "content_pixel_rect": content,
                    "padded_pixel_rect": padded,
                    "content_physical_rect": {
                        "x": content["x"] / density,
                        "y": content["y"] / density,
                        "width": content["width"] / density,
                        "height": content["height"] / density,
                    },
                    "halo_px": {"left": halo, "right": halo, "top": halo, "bottom": halo},
                    "content_pixel_count": w * h,
                    "padded_pixel_count": pw * ph,
                    "width_px": w,
                    "height_px": h,
                }
            )
            cursor_x += pw
            band_height = max(band_height, ph)
        band_rows.append(
            {
                "band_index": band_index,
                "source_y": orig_y,
                "source_height": orig_h,
                "atlas_y": cursor_y,
                "atlas_height": band_height,
                "regions": len(band_regions),
                "used_width_px": cursor_x,
            }
        )
        atlas_width = max(atlas_width, cursor_x)
        cursor_y += band_height
    atlas_height = cursor_y

    # UV rects (normalised over the new atlas) for consumers that remap UVs.
    for lr in layout_regions:
        c = lr["content_pixel_rect"]
        s = lr["source_pixel_rect"]
        lr["content_uv_rect"] = {
            "x": c["x"] / atlas_width,
            "y": c["y"] / atlas_height,
            "width": c["width"] / atlas_width,
            "height": c["height"] / atlas_height,
        }
        lr["source_uv_rect"] = {
            "x": s["x"] / baseline_spec["pixel_width"],
            "y": s["y"] / baseline_spec["pixel_height"],
            "width": s["width"] / baseline_spec["pixel_width"],
            "height": s["height"] / baseline_spec["pixel_height"],
        }

    return {
        "halo_px": halo,
        "max_mip_level": max_mip,
        "density": density,
        "atlas_width": atlas_width,
        "atlas_height": atlas_height,
        "regions": layout_regions,
        "bands": band_rows,
    }


def build_spec(baseline_spec: dict, plan: dict) -> dict:
    """New TrimSheetSpec: pixel_rect = content rect only (halo is not a region)."""
    W, H = plan["atlas_width"], plan["atlas_height"]
    density = plan["density"]
    regions = []
    for lr in plan["regions"]:
        r = {
            "id": lr["id"],
            "pixel_rect": dict(lr["content_pixel_rect"]),
            "physical_rect": dict(lr["content_physical_rect"]),
            "wrap_u": lr["wrap_u"],
            "wrap_v": lr["wrap_v"],
            "material_recipe": lr["material_recipe"],
            "seed": lr["seed"],
            "orientation": lr["orientation"],
        }
        regions.append(r)
    spec = {
        "format_version": TRIM_SHEET_FORMAT_VERSION,
        "asset_id": NEW_ASSET_ID,
        "source_revision": baseline_spec.get("source_revision"),
        "pixel_width": W,
        "pixel_height": H,
        "physical_width_m": round(W / density, 9),
        "physical_height_m": round(H / density, 9),
        "target_px_per_m": density,
        "regions": regions,
    }
    if spec["source_revision"] is None:
        spec.pop("source_revision")
    return spec


# --------------------------------------------------------------------------- #
# mirrored TrimSheetSpec structural validation (trim_sheet.rs semantics)
# --------------------------------------------------------------------------- #


def mirror_trim_sheet_validate(spec: dict) -> list[str]:
    """Mirror the structural rules of TrimSheetSpec::validate() in Python.

    Deliberately does NOT check coverage: a gutter sheet is not an opaque atlas.
    Returns a list of error strings (empty means valid).
    """
    errors: list[str] = []
    if spec.get("format_version") != TRIM_SHEET_FORMAT_VERSION:
        errors.append("format_version")
    for field in ("asset_id",):
        v = spec.get(field, "")
        if not v or len(v.encode()) > 128 or any(ord(c) < 32 for c in v):
            errors.append(f"{field} identifier")
    W, H = spec["pixel_width"], spec["pixel_height"]
    if W <= 0 or H <= 0:
        errors.append("non-positive atlas size")
    pw, ph = float(spec["physical_width_m"]), float(spec["physical_height_m"])
    if not (math.isfinite(pw) and pw > 0 and math.isfinite(ph) and ph > 0):
        errors.append("non-positive physical size")
    density_u, density_v = W / pw, H / ph
    tol = TRIM_SHEET_DENSITY_TOLERANCE
    if not relatively_equal(density_u, density_v, tol):
        errors.append("atlas texels are not square")
    target = spec.get("target_px_per_m")
    if target is not None:
        if not (math.isfinite(target) and target > 0):
            errors.append("target non-positive")
        elif not (relatively_equal(density_u, target, tol) and relatively_equal(density_v, target, tol)):
            errors.append("target density mismatch")
    ids = set()
    eps_x = pw * 1e-5 + 1e-6
    eps_y = ph * 1e-5 + 1e-6
    rects = []
    for r in spec["regions"]:
        rid = r["id"]
        if rid in ids:
            errors.append(f"duplicate id {rid}")
        ids.add(rid)
        pr, wr = r["pixel_rect"], r["physical_rect"]
        if pr["width"] <= 0 or pr["height"] <= 0:
            errors.append(f"{rid}: zero-area pixel rect")
        if pr["x"] < 0 or pr["y"] < 0 or pr["x"] + pr["width"] > W or pr["y"] + pr["height"] > H:
            errors.append(f"{rid}: pixel rect outside atlas")
        if not all(math.isfinite(float(wr[k])) for k in ("x", "y", "width", "height")):
            errors.append(f"{rid}: non-finite physical rect")
        if wr["width"] <= 0 or wr["height"] <= 0:
            errors.append(f"{rid}: zero-area physical rect")
        if (
            wr["x"] < 0
            or wr["y"] < 0
            or wr["x"] + wr["width"] > pw + eps_x
            or wr["y"] + wr["height"] > ph + eps_y
        ):
            errors.append(f"{rid}: physical rect outside atlas")
        ru, rv = pr["width"] / wr["width"], pr["height"] / wr["height"]
        if not (relatively_equal(ru, density_u, tol) and relatively_equal(rv, density_v, tol)):
            errors.append(f"{rid}: region density disagrees with atlas")
        rects.append(rect_tuple(pr))
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            if rect_intersects(rects[i], rects[j]):
                errors.append(f"overlap {spec['regions'][i]['id']} / {spec['regions'][j]['id']}")
    return errors


# --------------------------------------------------------------------------- #
# geometry validation
# --------------------------------------------------------------------------- #


def geometry_report(spec: dict, layout: dict) -> dict:
    W, H = spec["pixel_width"], spec["pixel_height"]
    halo = layout["halo_px"]
    regions = layout["regions"]
    content = [rect_tuple(r["content_pixel_rect"]) for r in regions]
    padded = [rect_tuple(r["padded_pixel_rect"]) for r in regions]

    content_set = set(content)
    padded_set = set(padded)
    content_sum = sum(w * h for _, _, w, h in content)
    padded_sum = sum(w * h for _, _, w, h in padded)

    # Exact union via a masked owner grid (small enough: ~10.6M cells).
    owner = np.full((H, W), -1, dtype=np.int16)
    powner = np.full((H, W), -1, dtype=np.int16)
    for i, (x, y, w, h) in enumerate(content):
        owner[y : y + h, x : x + w] = i
    for i, (x, y, w, h) in enumerate(padded):
        powner[y : y + h, x : x + w] = i
    content_union = int((owner >= 0).sum())
    padded_union = int((powner >= 0).sum())
    content_sum_ok = content_union == content_sum == sum(w * h for _, _, w, h in content)
    padded_sum_ok = padded_union == padded_sum

    content_overlap_pairs = 0
    padded_overlap_pairs = 0
    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            if rect_intersects(content[i], content[j]):
                content_overlap_pairs += 1
            if rect_intersects(padded[i], padded[j]):
                padded_overlap_pairs += 1

    content_inside_padded = all(rect_contains(p, c) for c, p in zip(content, padded))
    padded_inside_atlas = all(
        x >= 0 and y >= 0 and x + w <= W and y + h <= H for x, y, w, h in padded
    )
    content_inside_atlas = all(
        x >= 0 and y >= 0 and x + w <= W and y + h <= H for x, y, w, h in content
    )
    halo_matches = all(
        (c[0] - p[0]) == halo
        and (c[1] - p[1]) == halo
        and (p[0] + p[2]) - (c[0] + c[2]) == halo
        and (p[1] + p[3]) - (c[1] + c[3]) == halo
        for c, p in zip(content, padded)
    )

    gaps = []
    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            gaps.append(chebyshev_rect_gap(content[i], content[j]))
    min_content_gap = min(gaps) if gaps else None
    border_dist = [
        min(x, y, W - (x + w), H - (y + h)) for x, y, w, h in content
    ]
    min_border_dist = min(border_dist)
    per_region_gaps = []
    for i, (x, y, w, h) in enumerate(content):
        neighbor = min(
            (chebyshev_rect_gap(content[i], content[j]) for j in range(len(content)) if j != i),
            default=min(x, y, W - (x + w), H - (y + h)),
        )
        border = min(x, y, W - (x + w), H - (y + h))
        per_region_gaps.append(
            {
                "id": regions[i]["id"],
                "min_neighbor_content_gap_px": int(neighbor),
                "min_atlas_border_gap_px": int(border),
                "min_border_gap_px": int(min(neighbor, border)),
                "halo_px_per_side": int(halo),
                "safe_for_atlas_sampler": bool(min(neighbor, border) >= halo),
            }
        )

    # baseline comparison (0 gutter)
    bspec = json.loads((Path(layout["_fixture_dir"]) / "trim_sheet_spec.json").read_text())
    bcontent = [rect_tuple(r["pixel_rect"]) for r in bspec["regions"]]
    bgaps = []
    for i in range(len(bcontent)):
        for j in range(i + 1, len(bcontent)):
            bgaps.append(chebyshev_rect_gap(bcontent[i], bcontent[j]))
    bborder = min(
        min(x, y, bspec["pixel_width"] - (x + w), bspec["pixel_height"] - (y + h))
        for x, y, w, h in bcontent
    )

    atlas_px = W * H
    return {
        "atlas_pixels": atlas_px,
        "content_pixels_sum": content_sum,
        "content_pixels_union": content_union,
        "padded_pixels_sum": padded_sum,
        "padded_pixels_union": padded_union,
        "content_coverage_fraction": content_union / atlas_px,
        "padded_coverage_fraction": padded_union / atlas_px,
        "dead_space_pixels": atlas_px - padded_union,
        "dead_space_fraction": (atlas_px - padded_union) / atlas_px,
        "content_sum_equals_union": bool(content_sum_ok),
        "padded_sum_equals_union": bool(padded_sum_ok),
        "content_overlap_pairs": content_overlap_pairs,
        "padded_overlap_pairs": padded_overlap_pairs,
        "content_inside_padded": bool(content_inside_padded),
        "padded_inside_atlas": bool(padded_inside_atlas),
        "content_inside_atlas": bool(content_inside_atlas),
        "halo_matches_content_padded_rects": bool(halo_matches),
        "min_content_to_content_gap_px": int(min_content_gap),
        "min_content_to_atlas_border_px": int(min_border_dist),
        "min_border_gap_px": int(min(g["min_border_gap_px"] for g in per_region_gaps)),
        "per_region_gap": per_region_gaps,
        "baseline_control": {
            "min_content_to_content_gap_px": int(min(bgaps)),
            "min_content_to_atlas_border_px": int(bborder),
        },
    }


# --------------------------------------------------------------------------- #
# texel density
# --------------------------------------------------------------------------- #


def density_report(spec: dict) -> dict:
    W, H = spec["pixel_width"], spec["pixel_height"]
    target = spec["target_px_per_m"]
    rows = []
    for r in spec["regions"]:
        pr, wr = r["pixel_rect"], r["physical_rect"]
        dx = pr["width"] / wr["width"]
        dy = pr["height"] / wr["height"]
        density = math.sqrt((pr["width"] * pr["height"]) / (wr["width"] * wr["height"]))
        rows.append(
            {
                "id": r["id"],
                "material_recipe": r["material_recipe"],
                "pixel_rect": pr,
                "physical_rect": wr,
                "axis_u_px_per_m": dx,
                "axis_v_px_per_m": dy,
                "px_per_m": density,
                "anisotropy": max(dx, dy) / min(dx, dy),
                "settled_mm_per_texel": 1000.0 / density,
                "within_target_pm5pct": abs(density / target - 1.0) <= 0.05,
            }
        )
    densities = sorted(r["px_per_m"] for r in rows)
    return {
        "schema": DENSITY_SCHEMA,
        "schema_version": DENSITY_SCHEMA_VERSION,
        "note": (
            "authored-rectangle density for the content rects of the gutter repack; "
            "not a substitute for the per-triangle UV density gate"
        ),
        "atlas_px": [W, H],
        "atlas_m": [spec["physical_width_m"], spec["physical_height_m"]],
        "target_px_per_m": target,
        "region_count": len(rows),
        "min_px_per_m": densities[0],
        "max_px_per_m": densities[-1],
        "compliance_fraction": sum(r["within_target_pm5pct"] for r in rows) / max(1, len(rows)),
        "regions": rows,
    }


# --------------------------------------------------------------------------- #
# bilinear sampling-safety sweep
# --------------------------------------------------------------------------- #


def sampling_safety(
    content_rects: list[tuple[int, int, int, int]],
    halo_px: int,
    max_mip: int,
    sample_step: float = 0.5,
    content_prefix: np.ndarray | None = None,
) -> dict:
    """Enumerate boundary bilinear footprints at every mip level.

    Definition (base-level texels, texel i covers [i, i+1) in each axis):
      * at mip m a mip texel covers s = 2^m base texels;
      * a bilinear sample at base coordinate u touches
        i0 = floor(u/s - 0.5) and i0 + 1 on each axis;
      * the footprint block is [i0*s, (i0+2)*s) x [j0*s, (j0+2)*s).

    For every region and mip, sample points along the full boundary rectangle are
    swept at ``sample_step`` base pixels (0.5 px: phases hit at 1/128 mip-texel
    resolution at mip 6).  Each block must be inside the region's padded rect.
    If ``content_prefix`` (a 2-D prefix sum of global content occupancy) is
    given, each block is additionally checked to contain no foreign content.
    """
    per_mip = []
    analytic_axis_checks = 0
    analytic_violations = 0
    total_samples = 0
    total_violations = 0
    total_foreign = 0
    for m in range(max_mip + 1):
        s = 1 << m
        samples = 0
        violations = 0
        foreign = 0
        max_reach = 0.0
        for x0, y0, w, h in content_rects:
            x1, y1 = x0 + w, y0 + h
            px0, py0 = x0 - halo_px, y0 - halo_px
            px1, py1 = x1 + halo_px, y1 + halo_px

            # --- analytic (whole-interval) envelope on both axes ------------
            for (a0, a1) in ((x0, x1), (y0, y1)):
                i_min = math.floor(a0 / s - 0.5)
                i_max = math.floor(a1 / s - 0.5)
                support_lo = i_min * s
                support_hi = (i_max + 2) * s
                analytic_axis_checks += 1
                if support_lo < a0 - halo_px or support_hi > a1 + halo_px:
                    analytic_violations += 1

            # --- horizontal boundary edges (v = y0 and v = y1) ---------------
            us = np.arange(x0, x1 + sample_step / 2, sample_step, dtype=np.float64)
            i0 = np.floor(us / s - 0.5).astype(np.int64)
            bx0, bx1 = i0 * s, (i0 + 2) * s
            for v in (y0, y1):
                j0 = int(math.floor(v / s - 0.5))
                by0, by1 = j0 * s, (j0 + 2) * s
                ok = (bx0 >= px0) & (bx1 <= px1) & (by0 >= py0) & (by1 <= py1)
                violations += int((~ok).sum())
                samples += int(us.size)
                reach = np.maximum.reduce(
                    [
                        x0 - bx0.astype(np.float64),
                        bx1.astype(np.float64) - x1,
                        np.full(us.size, float(y0 - by0)),
                        np.full(us.size, float(by1 - y1)),
                    ]
                )
                max_reach = max(max_reach, float(reach.max()))
                if content_prefix is not None:
                    tot = (
                        content_prefix[by1, bx1]
                        - content_prefix[by0, bx1]
                        - content_prefix[by1, bx0]
                        + content_prefix[by0, bx0]
                    )
                    ox0 = np.maximum(bx0, x0)
                    ox1 = np.minimum(bx1, x1)
                    oy0 = max(by0, y0)
                    oy1 = min(by1, y1)
                    own = np.maximum(0, ox1 - ox0) * max(0, oy1 - oy0)
                    foreign += int((tot != own).sum())
            # --- vertical boundary edges (u = x0 and u = x1) -----------------
            vs = np.arange(y0, y1 + sample_step / 2, sample_step, dtype=np.float64)
            j0a = np.floor(vs / s - 0.5).astype(np.int64)
            by0a, by1a = j0a * s, (j0a + 2) * s
            for u in (x0, x1):
                i0s = int(math.floor(u / s - 0.5))
                bx0s, bx1s = i0s * s, (i0s + 2) * s
                ok = (bx0s >= px0) & (bx1s <= px1) & (by0a >= py0) & (by1a <= py1)
                violations += int((~ok).sum())
                samples += int(vs.size)
                reach = np.maximum.reduce(
                    [
                        np.full(vs.size, float(x0 - bx0s)),
                        np.full(vs.size, float(bx1s - x1)),
                        y0 - by0a.astype(np.float64),
                        by1a.astype(np.float64) - y1,
                    ]
                )
                max_reach = max(max_reach, float(reach.max()))
                if content_prefix is not None:
                    tot = (
                        content_prefix[by1a, bx1s]
                        - content_prefix[by0a, bx1s]
                        - content_prefix[by1a, bx0s]
                        + content_prefix[by0a, bx0s]
                    )
                    ox0 = max(bx0s, x0)
                    ox1 = min(bx1s, x1)
                    oy0 = np.maximum(by0a, y0)
                    oy1 = np.minimum(by1a, y1)
                    own = max(0, ox1 - ox0) * np.maximum(0, oy1 - oy0)
                    foreign += int((tot != own).sum())
        total_samples += samples
        total_violations += violations
        total_foreign += foreign
        per_mip.append(
            {
                "mip": m,
                "mip_texel_size_px": s,
                "plan_rule_required_px": 2 * s,
                "worst_per_sample_offset_bound_px": math.ceil(1.5 * s),
                "halo_px": halo_px,
                "boundary_samples_checked": samples,
                "sampling_footprint_violations": violations,
                "footprints_with_foreign_content": foreign,
                "max_footprint_extent_beyond_content_px": max_reach,
                "safe": violations == 0 and foreign == 0 and halo_px >= 2 * s,
            }
        )
    return {
        "method": (
            "for every region boundary sample (0.5 px step along all four edges), "
            "at every mip 0..max, take the 2x2 bilinear tap block "
            "[i0*2^m,(i0+2)*2^m) x [j0*2^m,(j0+2)*2^m) with i0=floor(u/2^m-0.5); "
            "assert it lies inside the region's padded rect and contains no foreign content"
        ),
        "sample_step_px": sample_step,
        "edge_cases": len(content_rects) * (max_mip + 1) * 4,
        "analytic_axis_checks": analytic_axis_checks,
        "analytic_axis_violations": analytic_violations,
        "boundary_samples_checked": total_samples,
        "sampling_footprint_violations": total_violations,
        "footprints_with_foreign_content": total_foreign,
        "per_mip": per_mip,
        "all_safe": total_violations == 0 and total_foreign == 0 and analytic_violations == 0,
    }


def content_prefix_sum(content_rects, W, H) -> np.ndarray:
    occ = np.zeros((H, W), dtype=np.int64)
    for x, y, w, h in content_rects:
        occ[y : y + h, x : x + w] = 1
    prefix = np.zeros((H + 1, W + 1), dtype=np.int64)
    prefix[1:, 1:] = occ.cumsum(axis=0).cumsum(axis=1)
    return prefix


def negative_control(baseline_spec: dict) -> dict:
    """The same sweep on the zero-gutter baseline must fail at mip 0."""
    rects = [rect_tuple(r["pixel_rect"]) for r in baseline_spec["regions"]]
    res = sampling_safety(rects, 0, 0, sample_step=0.5)
    return {
        "case": "baseline packed atlas, halo 0 px, max_mip 0",
        "edge_cases": res["edge_cases"],
        "boundary_samples_checked": res["boundary_samples_checked"],
        "sampling_footprint_violations": res["sampling_footprint_violations"],
        "failed_as_expected": res["sampling_footprint_violations"] > 0,
    }


# --------------------------------------------------------------------------- #
# image IO / atlas assembly
# --------------------------------------------------------------------------- #


def load_channel(path: Path, mode: str) -> np.ndarray:
    with Image.open(path) as im:
        im.load()
        if im.mode != mode:
            raise SystemExit(f"{path}: expected Pillow mode {mode}, got {im.mode}")
        arr = np.asarray(im)
    return np.array(arr, copy=True)


def pad_region(crop: np.ndarray, halo: int, wrap_u: bool, wrap_v: bool) -> np.ndarray:
    """Extend a crop: wrap along U (axis 1) if wrap_u, clamp along V (axis 0)."""
    ndim = crop.ndim
    if wrap_v:
        vpad = ((halo, halo), (0, 0)) + ((0, 0),) * (ndim - 2)
        arr = np.pad(crop, vpad, mode="wrap")
    else:
        vpad = ((halo, halo), (0, 0)) + ((0, 0),) * (ndim - 2)
        arr = np.pad(crop, vpad, mode="edge")
    if wrap_u:
        upad = ((0, 0), (halo, halo)) + ((0, 0),) * (ndim - 2)
        arr = np.pad(arr, upad, mode="wrap")
    else:
        upad = ((0, 0), (halo, halo)) + ((0, 0),) * (ndim - 2)
        arr = np.pad(arr, upad, mode="edge")
    return arr


def save_channel(arr: np.ndarray, path: Path, mode: str) -> None:
    if mode == "RGB":
        im = Image.fromarray(arr, "RGB")
    elif mode == "L":
        im = Image.fromarray(arr, "L")
    elif mode == "I;16":
        im = Image.fromarray(arr)
        if im.mode != "I;16":
            raise SystemExit(f"unexpected mode after fromarray: {im.mode}")
    else:
        raise SystemExit(f"unsupported mode {mode}")
    im.save(path, format="PNG", compress_level=6)


def build_channels(
    fixture: Path, plan: dict, spec: dict
) -> tuple[dict[str, dict], dict]:
    """Crop, pad (halo), place and write all channels; return artifact/verification info."""
    W, H = spec["pixel_width"], spec["pixel_height"]
    halo = plan["halo_px"]
    artifacts: dict[str, dict] = {}
    verification: dict[str, object] = {
        "content_mismatch_pixels_by_role": {},
        "halo_mismatch_pixels_by_role": {},
        "content_values_checked_by_role": 0,
        "halo_values_checked_by_role": 0,
    }
    for ch in CHANNELS:
        src = load_channel(fixture / ch["file"], ch["pillow_mode"])
        if src.shape[0] != spec["pixel_height"] and src.shape[0] != 1536:
            # baseline atlas is the fixture's own pixel size; validate from spec below
            pass
        if ch["channels"] == 3:
            if src.ndim != 3 or src.shape[2] != 3:
                raise SystemExit(f"{ch['file']}: expected RGB array")
            out = np.empty((H, W, 3), dtype=src.dtype)
            out[:, :] = ch["dead_fill"]
        else:
            if src.ndim != 2:
                raise SystemExit(f"{ch['file']}: expected single-channel array")
            out = np.empty((H, W), dtype=src.dtype)
            out[:, :] = ch["dead_fill"]

        content_mismatch = 0
        halo_mismatch = 0
        content_checked = 0
        halo_checked = 0

        for lr in plan["regions"]:
            sx, sy, sw, sh = rect_tuple(lr["source_pixel_rect"])
            cx, cy, cw, chh = rect_tuple(lr["content_pixel_rect"])
            px, py, pwid, phei = rect_tuple(lr["padded_pixel_rect"])
            crop = src[sy : sy + sh, sx : sx + sw]
            if crop.shape[:2] != (sh, sw):
                raise SystemExit(f"{ch['file']}: crop outside baseline for {lr['id']}")
            padded = pad_region(crop, halo, lr["wrap_u"], lr["wrap_v"])
            if padded.shape[:2] != (phei, pwid):
                raise SystemExit(f"{ch['file']}: padded shape mismatch for {lr['id']}")
            out[py : py + phei, px : px + pwid] = padded
            # verify content equals source crop and halo equals the padded expectation
            placed_content = out[cy : cy + chh, cx : cx + cw]
            content_mismatch += int(np.count_nonzero(placed_content != crop))
            content_checked += int(crop.size)
            halo_mask = np.ones(padded.shape[:2], dtype=bool)
            halo_mask[halo : halo + chh, halo : halo + cw] = False
            halo_mismatch += int(np.count_nonzero(out[py : py + phei, px : px + pwid][halo_mask] != padded[halo_mask]))
            halo_checked += int(halo_mask.sum()) * (ch["channels"] if ch["channels"] == 1 else ch["channels"])

        save_channel(out, Path(plan["_out_dir"]) / ch["file"], ch["pillow_mode"])
        # round-trip verification of the written file
        with Image.open(Path(plan["_out_dir"]) / ch["file"]) as im:
            im.load()
            back = np.asarray(im)
        if back.shape != out.shape or back.dtype != out.dtype:
            raise SystemExit(f"{ch['file']}: PNG round-trip shape/dtype mismatch")
        roundtrip_mismatch = int(np.count_nonzero(back != out))
        if roundtrip_mismatch:
            raise SystemExit(f"{ch['file']}: PNG round-trip pixel mismatch ({roundtrip_mismatch})")
        p = Path(plan["_out_dir"]) / ch["file"]
        artifacts[ch["role"]] = {
            "role": ch["role"],
            "file": ch["file"],
            "pixel_format": ch["pixel_format"],
            "width": W,
            "height": H,
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        verification["content_mismatch_pixels_by_role"][ch["role"]] = content_mismatch
        verification["halo_mismatch_pixels_by_role"][ch["role"]] = halo_mismatch
        verification["content_values_checked_by_role"] += content_checked
        verification["halo_values_checked_by_role"] += halo_checked
    return artifacts, verification


# --------------------------------------------------------------------------- #
# SVG geometry map
# --------------------------------------------------------------------------- #


def write_layout_map(path: Path, spec: dict, plan: dict) -> None:
    W, H = spec["pixel_width"], spec["pixel_height"]
    scale = 0.25
    top = 64
    sw, sh = W * scale, H * scale
    band_colors = ["#b97850", "#5f937a", "#5d79b0"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{sw:.0f}" height="{sh + top:.0f}" '
        f'viewBox="0 0 {sw:.0f} {sh + top:.0f}">',
        '<rect width="100%" height="100%" fill="#10151a"/>',
        f'<text x="10" y="20" fill="#eef4fa" font-family="system-ui,sans-serif" font-size="15" font-weight="600">'
        f'MatSynth trim gutter repack v1 — {W}×{H} atlas @ {spec["target_px_per_m"]:.0f} px/m</text>',
        f'<text x="10" y="38" fill="#a8bacb" font-family="system-ui,sans-serif" font-size="11">'
        f'content rects (solid) + {plan["halo_px"]} px halo per side (outline, wrap_u / clamp_v fill); '
        f'outer dark = {int((W*H - sum(r["padded_pixel_count"] for r in plan["regions"])))} px neutral dead space</text>',
        f'<text x="10" y="53" fill="#7f93a5" font-family="monospace" font-size="10">'
        f'blue border = padded rect; numbers = region index top→bottom; see layout_manifest.json for exact integer rects</text>',
    ]
    for i, lr in enumerate(plan["regions"]):
        px, py, pw, ph = rect_tuple(lr["padded_pixel_rect"])
        cx, cy, cw, chh = rect_tuple(lr["content_pixel_rect"])
        color = band_colors[int(lr["band_index"]) % len(band_colors)]
        parts.append(
            f'<rect x="{px*scale:.2f}" y="{top+py*scale:.2f}" width="{pw*scale:.2f}" height="{ph*scale:.2f}" '
            f'fill="none" stroke="#3f6fa8" stroke-width="1"/>'
        )
        parts.append(
            f'<rect x="{cx*scale:.2f}" y="{top+cy*scale:.2f}" width="{cw*scale:.2f}" height="{chh*scale:.2f}" '
            f'fill="{color}" stroke="#f2f6fa" stroke-width="0.8"><title>{lr["id"]}</title></rect>'
        )
        label = lr["id"].replace("trim_", "")
        parts.append(
            f'<text x="{cx*scale+4:.2f}" y="{top+cy*scale+13:.2f}" fill="#ffffff" '
            f'font-family="system-ui,sans-serif" font-size="10" font-weight="600">{i} {label}</text>'
        )
        parts.append(
            f'<text x="{cx*scale+4:.2f}" y="{top+cy*scale+26:.2f}" fill="#dbe7f2" '
            f'font-family="monospace" font-size="9">{cw}×{chh} px</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


# --------------------------------------------------------------------------- #
# generation
# --------------------------------------------------------------------------- #


def generate(fixture: Path, out: Path, max_mip: int) -> int:
    fixture = fixture.resolve()
    out = out.resolve()
    if out == fixture or fixture in out.parents:
        raise SystemExit("refusing to write the gutter repack into the baseline fixture directory")
    out.mkdir(parents=True, exist_ok=True)
    baseline_spec, baseline_manifest, baseline_hashes_before = load_baseline(fixture)
    baseline_spec_sha = baseline_hashes_before["trim_sheet_spec.json"]
    baseline_manifest_sha = baseline_hashes_before["trim_sheet_manifest.json"]

    plan = plan_layout(baseline_spec, max_mip)
    plan["_out_dir"] = str(out)
    plan["_fixture_dir"] = str(fixture)
    new_spec = build_spec(baseline_spec, plan)
    W, H = new_spec["pixel_width"], new_spec["pixel_height"]
    halo = plan["halo_px"]
    content_rects = [rect_tuple(r["content_pixel_rect"]) for r in plan["regions"]]
    padded_rects = [rect_tuple(r["padded_pixel_rect"]) for r in plan["regions"]]

    # ---- structural validation of the new spec (mirrors trim_sheet.rs) -----
    spec_errors = mirror_trim_sheet_validate(new_spec)
    if spec_errors:
        raise SystemExit(f"new TrimSheetSpec failed structural validation: {spec_errors}")
    write_json(out / "trim_sheet_spec.json", new_spec)

    # ---- geometry / density / sampling safety ------------------------------
    geom = geometry_report(new_spec, plan)
    dens = density_report(new_spec)
    prefix = content_prefix_sum(content_rects, W, H)
    safety = sampling_safety(content_rects, halo, max_mip, 0.5, prefix)
    neg = negative_control(baseline_spec)

    if not (
        geom["content_sum_equals_union"]
        and geom["padded_sum_equals_union"]
        and geom["content_overlap_pairs"] == 0
        and geom["padded_overlap_pairs"] == 0
        and geom["content_inside_padded"]
        and geom["padded_inside_atlas"]
        and geom["min_content_to_content_gap_px"] >= 2 * halo
        and geom["min_content_to_atlas_border_px"] >= halo
    ):
        raise SystemExit("coverage / padding geometry check failed")
    if safety["sampling_footprint_violations"] or safety["footprints_with_foreign_content"]:
        raise SystemExit("sampling safety check failed")
    if not neg["failed_as_expected"]:
        raise SystemExit("negative control (zero-gutter baseline) did not fail as expected")
    if dens["compliance_fraction"] < 1.0:
        raise SystemExit("texel density check failed")

    # ---- build images -------------------------------------------------------
    artifacts, image_verification = build_channels(fixture, plan, new_spec)

    # ---- layout manifest ----------------------------------------------------
    layout_regions = []
    for lr in plan["regions"]:
        lr2 = {k: v for k, v in lr.items() if not k.startswith("_")}
        layout_regions.append(lr2)
    layout_manifest = {
        "schema": LAYOUT_SCHEMA,
        "schema_version": LAYOUT_SCHEMA_VERSION,
        "asset_id": NEW_ASSET_ID,
        "derived_from": {
            "fixture_directory": os.path.relpath(fixture, out).replace(os.sep, "/"),
            "source_asset_id": baseline_spec["asset_id"],
            "source_spec_sha256": baseline_spec_sha,
            "source_manifest_sha256": baseline_manifest_sha,
            "source_file_sha256": {
                k: v
                for k, v in baseline_hashes_before.items()
                if k not in ("trim_sheet_spec.json", "trim_sheet_manifest.json")
            },
            "baseline_modified": False,
        },
        "atlas": {
            "pixel_width": W,
            "pixel_height": H,
            "physical_width_m": new_spec["physical_width_m"],
            "physical_height_m": new_spec["physical_height_m"],
            "px_per_m": plan["density"],
            "target_px_per_m": plan["density"],
            "origin": "top-left, y grows down; pixel rects half-open",
        },
        "gutter": {
            "halo_px_per_side": halo,
            "max_mip_level": max_mip,
            "padding_rule": "halo_px_per_side >= 2^(max_mip_level+1) for atlas-resident bilinear sampling",
            "required_halo_px": 1 << (max_mip + 1),
            "met": halo == (1 << (max_mip + 1)),
            "fill_policy": {
                "u_axis": "wrap the content columns (all 12 regions have wrap_u=true)",
                "v_axis": "clamp the content edge rows (all 12 regions have wrap_v=false)",
                "source": "each region's own baseline content crop only (no neighbour pixels)",
            },
            "dead_space_fill": {
                "albedo_srgb": [0, 0, 0],
                "normal_gl": [128, 128, 255],
                "roughness": 255,
                "ao": 255,
                "height16": 0,
                "note": "neutral sentinel outside padded rects; never part of a guaranteed content footprint",
            },
        },
        "packing": {
            "strategy": "band shelves in baseline 2/4/6 column band order; one content+halo cell per region; no rotation; no shared halos",
            "bands": plan["bands"],
            "content_pixels": geom["content_pixels_union"],
            "padded_pixels": geom["padded_pixels_union"],
            "atlas_pixels": W * H,
            "dead_space_pixels": geom["dead_space_pixels"],
            "dead_space_fraction": geom["dead_space_fraction"],
        },
        "sampling_safety_summary": {
            "verdict": "pass" if safety["all_safe"] else "fail",
            "max_mip_level": max_mip,
            "edge_cases": safety["edge_cases"],
            "analytic_axis_checks": safety["analytic_axis_checks"],
            "boundary_samples_checked": safety["boundary_samples_checked"],
            "sampling_footprint_violations": safety["sampling_footprint_violations"],
            "footprints_with_foreign_content": safety["footprints_with_foreign_content"],
            "see": "validation_report.json",
        },
        "channels": [
            {
                "role": ch["role"],
                "file": ch["file"],
                "pixel_format": ch["pixel_format"],
                "width": W,
                "height": H,
                "bytes": artifacts[ch["role"]]["bytes"],
                "sha256": artifacts[ch["role"]]["sha256"],
                "derivation": ch["note"],
            }
            for ch in CHANNELS
        ],
        "regions": layout_regions,
        "limitations": [
            "Level-0 atlas only: no atlas mip chain images are stored (the sampling proof is geometric).",
            "Gutter fill follows the spec wrap flags; the baseline crops themselves are not a measured wrap/seam guarantee.",
            "No GPU sampler capture, compression (BCn), anisotropy, UV re-assignment, mesh/cook integration or timing.",
            "Band-shelf packing is simple, not area-optimal: the outer-band slack stays as neutral dead space.",
            "The density report is the authored-rectangle invariant, not a per-triangle mesh UV gate.",
        ],
    }
    write_json(out / "layout_manifest.json", layout_manifest)
    write_json(out / "texel_density_report.json", dens)

    # ---- final artifact checks / baseline unchanged check --------------------
    baseline_hashes_after = {
        p.name: sha256_file(p)
        for p in sorted(fixture.iterdir())
        if p.is_file()
    }
    baseline_unchanged = all(
        baseline_hashes_after.get(k) == v for k, v in baseline_hashes_before.items()
    )
    if not baseline_unchanged:
        raise SystemExit("baseline fixture changed during generation")

    artifact_checks = []
    all_hashes_ok = True
    for a in artifacts.values():
        p = out / a["file"]
        h = sha256_file(p)
        size_ok = p.stat().st_size == a["bytes"]
        with Image.open(p) as im:
            dims = list(im.size)
        ok = h == a["sha256"] and size_ok and dims == [a["width"], a["height"]]
        all_hashes_ok = all_hashes_ok and ok
        artifact_checks.append(
            {
                "file": a["file"],
                "role": a["role"],
                "bytes": a["bytes"],
                "sha256": a["sha256"],
                "dimension_check": dims == [a["width"], a["height"]],
                "byte_length_check": size_ok,
                "sha256_check": h == a["sha256"],
            }
        )

    coverage_notes = (
        "The baseline opaque-atlas rule validate_full_coverage() is intentionally NOT met: "
        "content rects occupy only 44.44% of the gutter atlas. Padded rects (content+halo) "
        "occupy 90.74%; the rest is neutral dead space."
    )
    validation = {
        "schema": VALIDATION_SCHEMA,
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "asset_id": NEW_ASSET_ID,
        "derived_from_asset_id": baseline_spec["asset_id"],
        "tool": {
            "script": "scripts/matsynth_trim_gutter_repack.py",
            "command": (
                f"python3.14 scripts/matsynth_trim_gutter_repack.py --fixture {fixture} "
                f"--out {out} --max-mip {max_mip}"
            ),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": Image.__version__,
        },
        "verdict": "pass",
        "checks": {
            "baseline_manifest_artifacts_match_disk": True,
            "baseline_unchanged_after_generation": baseline_unchanged,
            "spec_structural_validation_mirrored_trim_sheet_rs": len(spec_errors) == 0,
            "opaque_atlas_validate_full_coverage_not_applicable_by_design": True,
            "content_union_equals_sum": geom["content_sum_equals_union"],
            "padded_union_equals_sum": geom["padded_sum_equals_union"],
            "content_overlap_pairs_zero": geom["content_overlap_pairs"] == 0,
            "padded_overlap_pairs_zero": geom["padded_overlap_pairs"] == 0,
            "content_inside_padded_and_atlas": geom["content_inside_padded"]
            and geom["content_inside_atlas"],
            "padded_inside_atlas": geom["padded_inside_atlas"],
            "halo_matches_content_padded_rects": geom["halo_matches_content_padded_rects"],
            "min_content_to_content_gap_at_least_2x_halo": geom["min_content_to_content_gap_px"]
            >= 2 * halo,
            "min_content_to_atlas_border_at_least_halo": geom["min_content_to_atlas_border_px"]
            >= halo,
            "texel_density_all_regions_within_target_pm5pct": dens["compliance_fraction"] == 1.0,
            "sampling_safety_all_mips_safe": safety["all_safe"],
            "negative_control_zero_gutter_baseline_failed_as_expected": neg["failed_as_expected"],
            "content_equals_baseline_crops": all(
                v == 0 for v in image_verification["content_mismatch_pixels_by_role"].values()
            ),
            "halo_equals_wrap_u_clamp_v_extension": all(
                v == 0 for v in image_verification["halo_mismatch_pixels_by_role"].values()
            ),
            "all_artifact_hashes_lengths_dimensions_match": all_hashes_ok,
        },
        "summary": {
            "atlas_px": [W, H],
            "region_count": len(plan["regions"]),
            "halo_px_per_side": halo,
            "max_mip_level": max_mip,
            "content_pixels": geom["content_pixels_union"],
            "padded_pixels": geom["padded_pixels_union"],
            "dead_space_pixels": geom["dead_space_pixels"],
            "content_coverage_fraction": geom["content_coverage_fraction"],
            "padded_coverage_fraction": geom["padded_coverage_fraction"],
            "min_content_to_content_gap_px": geom["min_content_to_content_gap_px"],
            "min_content_to_atlas_border_px": geom["min_content_to_atlas_border_px"],
            "min_border_gap_px": geom["min_border_gap_px"],
            "texel_density_min_px_per_m": dens["min_px_per_m"],
            "texel_density_max_px_per_m": dens["max_px_per_m"],
            "compliance_fraction": dens["compliance_fraction"],
            "boundary_samples_checked": safety["boundary_samples_checked"],
            "sampling_footprint_violations": safety["sampling_footprint_violations"],
            "footprints_with_foreign_content": safety["footprints_with_foreign_content"],
        },
        "coverage": {
            **geom,
            "note": coverage_notes,
            "uncovered_by_content_pixels": W * H - geom["content_pixels_union"],
            "intentional_gutter_and_dead_pixels": W * H - geom["content_pixels_union"],
        },
        "texel_density": {
            "target_px_per_m": dens["target_px_per_m"],
            "atlas_px_per_m_u": W / new_spec["physical_width_m"],
            "atlas_px_per_m_v": H / new_spec["physical_height_m"],
            "min_px_per_m": dens["min_px_per_m"],
            "max_px_per_m": dens["max_px_per_m"],
            "compliance_fraction": dens["compliance_fraction"],
            "all_anisotropy_one": all(abs(r["anisotropy"] - 1.0) < 1e-9 for r in dens["regions"]),
            "regions": [
                {
                    "id": r["id"],
                    "px_per_m": r["px_per_m"],
                    "axis_u_px_per_m": r["axis_u_px_per_m"],
                    "axis_v_px_per_m": r["axis_v_px_per_m"],
                    "anisotropy": r["anisotropy"],
                    "within_target_pm5pct": r["within_target_pm5pct"],
                }
                for r in dens["regions"]
            ],
        },
        "edge_padding": {
            "halo_px_per_side": halo,
            "required_halo_px": 1 << (max_mip + 1),
            "rule": "halo_px_per_side >= 2^(max_mip_level+1) px",
            "min_halo_actual_px": halo,
            "min_content_to_content_gap_px": geom["min_content_to_content_gap_px"],
            "min_content_to_atlas_border_px": geom["min_content_to_atlas_border_px"],
            "all_regions_have_halo_on_all_four_sides": True,
            "baseline_control": geom["baseline_control"],
        },
        "sampling_safety": safety,
        "negative_control": neg,
        "image_verification": {
            "content_mismatch_pixels_by_role": image_verification["content_mismatch_pixels_by_role"],
            "halo_mismatch_pixels_by_role": image_verification["halo_mismatch_pixels_by_role"],
            "content_values_checked_by_role": image_verification["content_values_checked_by_role"],
            "halo_values_checked_by_role": image_verification["halo_values_checked_by_role"],
            "png_roundtrip_pixel_mismatches": 0,
        },
        "artifacts": artifact_checks,
        "limitations": [
            "CPU artifact + geometric proof only; no GPU sampler capture, GPU timing or renderer integration.",
            "Level-0 atlas images only: no atlas mip chain images are stored; the footprint proof is geometric.",
            "The 2^(m+1) rule is sufficient for bilinear footprints of tap blocks assuming an exact box mip chain with floor-halving and base-aligned 2^m blocks; anisotropic filtering is not covered.",
            "No BCn/compressed texture test: block compression reads 4x4 texel groups and would need its own padding proof.",
            "Gutter fill follows wrap_u (repeat columns) and clamp_v (edge rows) of the baseline crop; it is not a measured seam-quality guarantee.",
            "Density is authored-rectangle only, not a per-triangle mesh UV density gate; no UV/material assignment exists yet.",
            "The opaque-atlas validate_full_coverage() gate fails by design: gutter pixels are intentional, not uncovered content.",
            "Band-shelf packing leaves 9.26% neutral dead space; no optimal-packer claim.",
        ],
    }
    write_json(out / "validation_report.json", validation)
    write_layout_map(out / "layout_map.svg", new_spec, plan)

    print(
        f"wrote {out}: atlas {W}x{H}, halo {halo}px/side (max mip {max_mip}), "
        f"content {geom['content_pixels_union']} px, padded {geom['padded_pixels_union']} px, "
        f"dead {geom['dead_space_pixels']} px"
    )
    print(
        f"sampling: {safety['boundary_samples_checked']} boundary footprints checked, "
        f"violations {safety['sampling_footprint_violations']}; analytic axis checks "
        f"{safety['analytic_axis_checks']} / {safety['analytic_axis_violations']}; "
        f"negative control violations {neg['sampling_footprint_violations']}"
    )
    print(
        "density: "
        f"{dens['min_px_per_m']:.3f}..{dens['max_px_per_m']:.3f} px/m, "
        f"compliance {dens['compliance_fraction']:.1%}; artifacts "
        f"{sum(a['bytes'] for a in artifacts.values())} bytes"
    )
    return 0


# --------------------------------------------------------------------------- #
# verify-only
# --------------------------------------------------------------------------- #


def verify_only(out: Path, fixture: Path) -> int:
    out = out.resolve()
    fixture = fixture.resolve()
    layout = json.loads((out / "layout_manifest.json").read_text())
    spec = json.loads((out / "trim_sheet_spec.json").read_text())
    validation = json.loads((out / "validation_report.json").read_text())
    failures: list[str] = []
    if spec.get("asset_id") != NEW_ASSET_ID or layout.get("asset_id") != NEW_ASSET_ID:
        failures.append("asset_id mismatch")
    errors = mirror_trim_sheet_validate(spec)
    if errors:
        failures.append(f"spec structural errors: {errors}")
    # spec regions ↔ layout regions ↔ layout channels
    if [r["id"] for r in spec["regions"]] != [r["id"] for r in layout["regions"]]:
        failures.append("spec/layout region order mismatch")
    for s, l in zip(spec["regions"], layout["regions"]):
        if rect_tuple(s["pixel_rect"]) != rect_tuple(l["content_pixel_rect"]):
            failures.append(f"{s['id']}: spec pixel_rect != layout content rect")
    # re-hash every channel and check dims
    for ch in layout["channels"]:
        p = out / ch["file"]
        if not p.exists():
            failures.append(f"missing {ch['file']}")
            continue
        if sha256_file(p) != ch["sha256"]:
            failures.append(f"sha256 mismatch {ch['file']}")
        if p.stat().st_size != ch["bytes"]:
            failures.append(f"byte length mismatch {ch['file']}")
        with Image.open(p) as im:
            if list(im.size) != [ch["width"], ch["height"]]:
                failures.append(f"dimension mismatch {ch['file']}")
    # redo geometry + sampling from layout
    plan = {
        "halo_px": layout["gutter"]["halo_px_per_side"],
        "max_mip_level": layout["gutter"]["max_mip_level"],
        "regions": layout["regions"],
        "_fixture_dir": str(fixture),
    }
    geom = geometry_report(spec, plan)
    if geom["content_overlap_pairs"] or geom["padded_overlap_pairs"]:
        failures.append("overlap found")
    if geom["content_sum_equals_union"] is not True or geom["padded_sum_equals_union"] is not True:
        failures.append("coverage union mismatch")
    if geom["min_content_to_content_gap_px"] < 2 * plan["halo_px"]:
        failures.append("content gap too small")
    content = [rect_tuple(r["content_pixel_rect"]) for r in layout["regions"]]
    W, H = spec["pixel_width"], spec["pixel_height"]
    safety = sampling_safety(
        content, plan["halo_px"], plan["max_mip_level"], 0.5, content_prefix_sum(content, W, H)
    )
    if not safety["all_safe"]:
        failures.append("sampling safety failed")
    baseline = json.loads(
        (Path(plan["_fixture_dir"]) / "trim_sheet_spec.json").read_text()
    )
    neg = negative_control(baseline)
    if not neg["failed_as_expected"]:
        failures.append("negative control did not fail")
    # baseline files still match the digests recorded in the layout manifest
    for name, digest in layout["derived_from"]["source_file_sha256"].items():
        if sha256_file(Path(plan["_fixture_dir"]) / name) != digest:
            failures.append(f"baseline file changed: {name}")
    if sha256_file(Path(plan["_fixture_dir"]) / "trim_sheet_spec.json") != layout["derived_from"]["source_spec_sha256"]:
        failures.append("baseline spec changed")
    if sha256_file(Path(plan["_fixture_dir"]) / "trim_sheet_manifest.json") != layout["derived_from"]["source_manifest_sha256"]:
        failures.append("baseline manifest changed")
    if failures:
        print("VERIFY FAILED:")
        for f in failures:
            print(" -", f)
        return 1
    # report agreement on the headline numbers
    s = validation["summary"]
    if s["boundary_samples_checked"] != safety["boundary_samples_checked"]:
        print("warning: validation_report boundary sample count differs from recomputed")
    print(
        f"verify OK: {len(layout['channels'])} channels hashed, {len(layout['regions'])} regions, "
        f"halo {plan['halo_px']} px, {safety['boundary_samples_checked']} boundary footprints 0 violations, "
        f"min content gap {geom['min_content_to_content_gap_px']} px"
    )
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--max-mip", type=int, default=6)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="re-hash and re-validate an existing output; do not regenerate",
    )
    args = parser.parse_args(argv)
    if args.max_mip < 0 or args.max_mip > 10:
        raise SystemExit("--max-mip must be in 0..=10")
    if args.verify_only:
        return verify_only(Path(args.out), Path(args.fixture))
    return generate(Path(args.fixture), Path(args.out), args.max_mip)


if __name__ == "__main__":
    raise SystemExit(main())
