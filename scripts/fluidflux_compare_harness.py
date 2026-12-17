#!/usr/bin/env python3
"""FluidFlux Visual Comparison & Perceptual Metric Harness.

Compares rendered Foreplay FluidFlux showcase PNGs against:
  1. UE 5.9 macOS High-Quality Oracle captures (`oracle_mac_hq/`)
  2. Windows FluidFlux 3.0 reference video frames (`windows_video_refs/`)

Computes quantitative perceptual & temporal metrics (pure NumPy + Pillow):
  - Mean luminance, std luminance, p95 luminance (white foam highlight energy)
  - Mean HSV saturation, RGB channel means
  - Sobel edge density (mean gradient magnitude + % pixels > 0.10)
  - Global SSIM & 8x8 sliding-window mean SSIM (Wang et al., 2004)
  - PSNR (dB)
  - Temporal motion delta (`t0` vs `t050`: mean |Δ| & % pixels moving > 3/255)

Generates:
  - Labeled per-map side-by-side PNGs (`side_by_side/<map>.png`)
  - 3-way triptych PNGs where both Mac HQ & Windows refs exist (`triptych/<map>_triptych.png`)
  - Master contact sheet PNG (`contact_sheet.png`)
  - Structured JSON report (`report.json`)
  - GitHub-ready Markdown report (`report.md`)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _ensure_deps_or_reexec() -> None:
    """Ensure Pillow and NumPy are importable; re-exec into another local python3.x if needed."""
    try:
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
        return
    except ImportError:
        if os.environ.get("_FLUIDFLUX_HARNESS_REEXEC") == "1":
            raise

    candidates: List[str] = []
    for name in ("python3.14", "python3.13", "python3.12", "python3.11"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    for fixed in (
        "/opt/homebrew/bin/python3.14",
        "/opt/homebrew/bin/python3.13",
        "/opt/homebrew/bin/python3.12",
        "/usr/local/bin/python3.14",
        "/usr/local/bin/python3.13",
        "/usr/local/bin/python3.12",
    ):
        if os.path.isfile(fixed) and os.access(fixed, os.X_OK) and fixed not in candidates:
            candidates.append(fixed)

    cur_real = os.path.realpath(sys.executable)
    for cand in candidates:
        if os.path.realpath(cand) == cur_real:
            continue
        probe = subprocess.run(
            [cand, "-c", "import PIL, numpy"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if probe.returncode == 0:
            env = dict(os.environ)
            env["_FLUIDFLUX_HARNESS_REEXEC"] = "1"
            os.execve(cand, [cand, *sys.argv], env)

    sys.stderr.write(
        "ERROR: fluidflux_compare_harness.py requires Pillow (PIL) and NumPy.\n"
        f"Active interpreter: {sys.executable}\n"
        "Install with `pip install pillow numpy` or run with a Python that has both.\n"
    )
    sys.exit(2)


_ensure_deps_or_reexec()

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ORACLE_MAC_DIR = REPO_ROOT / "port_mounts" / "oracle-runs" / "ue59-fluidflux" / "oracle_mac_hq"
DEFAULT_WIN_REFS_DIR = REPO_ROOT / "port_mounts" / "oracle-runs" / "ue59-fluidflux" / "windows_video_refs"


@dataclass(frozen=True)
class MapSpec:
    name: str
    oracle_mac_hq: Optional[str]
    win_ref: Optional[str] = None
    prefer_win_primary: bool = False
    notes: str = ""


# Canonical FluidFlux showcase map registry (14 camera views)
MAP_SPECS: Tuple[MapSpec, ...] = (
    MapSpec(
        name="FluxWaterfallMap",
        oracle_mac_hq="ue59_mac_hq_FluxWaterfallMap_cascade.png",
        win_ref="win_waterfall_110s.png",
        notes="Main waterfall cascade camera (exact UE 5.9 cascade pose)",
    ),
    MapSpec(
        name="FluxWaterfallMap_cliff_lip",
        oracle_mac_hq="ue59_mac_hq_FluxWaterfallMap_cliff_lip.png",
        win_ref="win_waterfall_15s.png",
        notes="Upper river & cliff lip overlook (exact UE 5.9 cliff_lip pose)",
    ),
    MapSpec(
        name="FluxWaterfallMap_plunge_pool",
        oracle_mac_hq="ue59_mac_hq_FluxWaterfallMap_cascade.png",
        win_ref="win_waterfall_140s.png",
        prefer_win_primary=True,
        notes="Low-angle glassy plunge-pool reflection (matches win_waterfall_140s)",
    ),
    MapSpec(
        name="FluxCoastlineMap",
        oracle_mac_hq="ue59_mac_hq_FluxCoastlineMap.png",
    ),
    MapSpec(
        name="FluxBeachMap",
        oracle_mac_hq="ue59_mac_hq_FluxBeachMap_shore.png",
        notes="Shallow lagoon shore pose (exact UE 5.9 shore pose)",
    ),
    MapSpec(
        name="FluxRiverDynamicMap",
        oracle_mac_hq="ue59_mac_hq_FluxRiverDynamicMap.png",
    ),
    MapSpec(
        name="FluxIslandMap",
        oracle_mac_hq="ue59_mac_hq_FluxIslandMap.png",
        win_ref="win_tunnel_130s.png",
    ),
    MapSpec(
        name="FluxIslandMap_tunnel",
        oracle_mac_hq="ue59_mac_hq_FluxIslandMap_tunnel.png",
        win_ref="win_tunnel_70s.png",
        notes="Dry underwater glass tunnel interior (exact UE 5.9 tunnel pose)",
    ),
    MapSpec(
        name="FluxOceanMap",
        oracle_mac_hq="ue59_mac_hq_FluxOceanMap.png",
    ),
    MapSpec(
        name="FluxRiverStaticMeshMap",
        oracle_mac_hq=None,
        notes="Static-mesh river variant (no separate UE 5.9 oracle capture)",
    ),
    MapSpec(
        name="FluxSectionMap",
        oracle_mac_hq="ue59_mac_hq_FluxSectionMap.png",
    ),
    MapSpec(
        name="FluxUnderwaterMap",
        oracle_mac_hq=None,
        win_ref="win_tunnel_190s.png",
        prefer_win_primary=True,
        notes="Submerged Snell's window & caustics view (paired with win_tunnel_190s)",
    ),
    MapSpec(
        name="UseCase_01_Buoyancy",
        oracle_mac_hq="ue59_mac_hq_UseCase_01_Buoyancy.png",
    ),
    MapSpec(
        name="UseCase_02_InverseTube",
        oracle_mac_hq="ue59_mac_hq_UseCase_02_InverseTube.png",
    ),
)

MAP_SPEC_BY_NAME: Dict[str, MapSpec] = {spec.name: spec for spec in MAP_SPECS}


# ---------------------------------------------------------------------------
# Quantitative Image Metrics (pure NumPy + Pillow)
# ---------------------------------------------------------------------------

def load_rgb_float(path: Path, target_size: Optional[Tuple[int, int]] = None) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Load an image as float64 RGB in [0, 1], optionally resizing to target_size (W, H)."""
    with Image.open(path) as img:
        orig_size = img.size
        rgb_img = img.convert("RGB")
        if target_size is not None and rgb_img.size != target_size:
            rgb_img = rgb_img.resize(target_size, Image.Resampling.LANCZOS)
        arr = np.asarray(rgb_img, dtype=np.float64) / 255.0
    return arr, orig_size


def rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 luminance in [0, 1]."""
    return 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]


def compute_image_metrics(rgb: np.ndarray) -> Dict[str, Any]:
    """Compute self-contained perceptual statistics on an RGB float64 image in [0, 1]."""
    luma = rgb_to_luma(rgb)
    luma_mean = float(luma.mean())
    luma_std = float(luma.std())
    luma_p95 = float(np.percentile(luma, 95))

    # HSV saturation: (max - min) / max when max > 0
    c_max = rgb.max(axis=2)
    c_min = rgb.min(axis=2)
    sat = np.divide(c_max - c_min, c_max, out=np.zeros_like(c_max), where=c_max > 1e-8)
    sat_mean = float(sat.mean())

    rgb_mean = [float(rgb[:, :, c].mean()) for c in range(3)]

    # 3x3 Sobel gradient magnitude on luminance (normalized by 4.0 so unit step = 1.0)
    gx = (
        -luma[:-2, :-2]
        + luma[:-2, 2:]
        - 2.0 * luma[1:-1, :-2]
        + 2.0 * luma[1:-1, 2:]
        - luma[2:, :-2]
        + luma[2:, 2:]
    )
    gy = (
        -luma[:-2, :-2]
        - 2.0 * luma[:-2, 1:-1]
        - luma[:-2, 2:]
        + luma[2:, :-2]
        + 2.0 * luma[2:, 1:-1]
        + luma[2:, 2:]
    )
    grad = np.hypot(gx, gy) * 0.25
    sobel_edge_density = float(grad.mean())
    sobel_strong_edge_pct = float((grad > 0.10).mean() * 100.0)

    return {
        "luma_mean": round(luma_mean, 5),
        "luma_std": round(luma_std, 5),
        "luma_p95": round(luma_p95, 5),
        "sat_mean": round(sat_mean, 5),
        "rgb_mean": [round(v, 5) for v in rgb_mean],
        "sobel_edge_density": round(sobel_edge_density, 5),
        "sobel_strong_edge_pct": round(sobel_strong_edge_pct, 3),
    }


def _box_mean_2d(img: np.ndarray, k: int = 8) -> np.ndarray:
    """Exact O(N) sliding k x k box mean via 2D integral image (valid region)."""
    h, w = img.shape
    if h < k or w < k:
        return np.array([[float(img.mean())]], dtype=np.float64)
    cs = np.zeros((h + 1, w + 1), dtype=np.float64)
    cs[1:, 1:] = img.cumsum(axis=0).cumsum(axis=1)
    sums = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    return sums / float(k * k)


def compute_ssim(luma_a: np.ndarray, luma_b: np.ndarray, win_size: int = 8) -> Tuple[float, float]:
    """Compute (global_ssim, windowed_mean_ssim) on Rec. 709 luminance in [0, 1]."""
    c1 = (0.01) ** 2  # 1e-4
    c2 = (0.03) ** 2  # 9e-4

    # Global SSIM
    mu_a = float(luma_a.mean())
    mu_b = float(luma_b.mean())
    var_a = float(luma_a.var())
    var_b = float(luma_b.var())
    cov_ab = float(np.mean((luma_a - mu_a) * (luma_b - mu_b)))
    num_g = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
    den_g = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    ssim_global = num_g / den_g if den_g > 0.0 else 1.0

    # 8x8 sliding-window mean SSIM
    w_mu_a = _box_mean_2d(luma_a, win_size)
    w_mu_b = _box_mean_2d(luma_b, win_size)
    w_var_a = np.maximum(_box_mean_2d(luma_a * luma_a, win_size) - w_mu_a * w_mu_a, 0.0)
    w_var_b = np.maximum(_box_mean_2d(luma_b * luma_b, win_size) - w_mu_b * w_mu_b, 0.0)
    w_cov_ab = _box_mean_2d(luma_a * luma_b, win_size) - w_mu_a * w_mu_b

    w_num = (2.0 * w_mu_a * w_mu_b + c1) * (2.0 * w_cov_ab + c2)
    w_den = (w_mu_a * w_mu_a + w_mu_b * w_mu_b + c1) * (w_var_a + w_var_b + c2)
    ssim_map = np.divide(w_num, w_den, out=np.ones_like(w_num), where=w_den > 0.0)
    ssim_win = float(ssim_map.mean())
    return ssim_global, ssim_win


def compute_pair_metrics(ours_rgb: np.ndarray, ref_rgb: np.ndarray) -> Dict[str, Any]:
    """Compute similarity & delta metrics comparing ours_rgb against ref_rgb (same HxW)."""
    diff = ours_rgb - ref_rgb
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))
    psnr_db = 99.99 if mse <= 1e-12 else float(min(99.99, 10.0 * math.log10(1.0 / mse)))

    luma_ours = rgb_to_luma(ours_rgb)
    luma_ref = rgb_to_luma(ref_rgb)
    ssim_global, ssim_win8 = compute_ssim(luma_ours, luma_ref, win_size=8)

    m_ours = compute_image_metrics(ours_rgb)
    m_ref = compute_image_metrics(ref_rgb)

    return {
        "psnr_db": round(psnr_db, 3),
        "mae": round(mae, 5),
        "ssim_global": round(ssim_global, 5),
        "ssim_win8": round(ssim_win8, 5),
        "delta_luma_mean": round(m_ours["luma_mean"] - m_ref["luma_mean"], 5),
        "delta_luma_std": round(m_ours["luma_std"] - m_ref["luma_std"], 5),
        "delta_luma_p95": round(m_ours["luma_p95"] - m_ref["luma_p95"], 5),
        "delta_sat_mean": round(m_ours["sat_mean"] - m_ref["sat_mean"], 5),
        "delta_sobel_edge_density": round(
            m_ours["sobel_edge_density"] - m_ref["sobel_edge_density"], 5
        ),
        "ref_metrics": m_ref,
    }


def compute_motion_metrics(t0_rgb: np.ndarray, t050_rgb: np.ndarray) -> Dict[str, Any]:
    """Compute temporal motion delta between t0 and t050 frames."""
    abs_diff = np.abs(t050_rgb - t0_rgb)
    mean_abs_delta = float(abs_diff.mean())
    px_mean_delta = abs_diff.mean(axis=2)
    px_max_delta = abs_diff.max(axis=2)
    thresh = 3.0 / 255.0
    pct_moving_gt3 = float((px_mean_delta > thresh).mean() * 100.0)
    pct_moving_maxch_gt3 = float((px_max_delta > thresh).mean() * 100.0)
    p95_delta = float(np.percentile(px_mean_delta, 95))
    return {
        "mean_abs_delta": round(mean_abs_delta, 5),
        "mean_abs_delta_255": round(mean_abs_delta * 255.0, 3),
        "pct_pixels_moving_gt3": round(pct_moving_gt3, 2),
        "pct_pixels_maxch_gt3": round(pct_moving_maxch_gt3, 2),
        "p95_pixel_delta": round(p95_delta, 5),
    }


# ---------------------------------------------------------------------------
# Timings Loader (JSON or fluid_flux_v2 stdout log)
# ---------------------------------------------------------------------------

def _normalize_timing_entry(val: Any) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if isinstance(val, (int, float)):
        ms = float(val)
        out["gpu_ms"] = round(ms, 3)
        if ms > 0:
            out["fps"] = round(1000.0 / ms, 1)
        return out
    if isinstance(val, dict):
        for key in ("gpu_ms", "frame_ms", "ours_ms", "ms"):
            if key in val and val[key] is not None:
                out["gpu_ms"] = round(float(val[key]), 3)
                break
        if "fps" in val and val["fps"] is not None:
            out["fps"] = round(float(val["fps"]), 1)
        elif "gpu_ms" in out and out["gpu_ms"] > 0:
            out["fps"] = round(1000.0 / out["gpu_ms"], 1)
        for key in ("oracle_ms", "oracle_frame_ms"):
            if key in val and val[key] is not None:
                out["oracle_ms"] = round(float(val[key]), 3)
                break
        if "oracle_fps" in val and val["oracle_fps"] is not None:
            out["oracle_fps"] = round(float(val["oracle_fps"]), 1)
        elif "oracle_ms" in out and out["oracle_ms"] > 0:
            out["oracle_fps"] = round(1000.0 / out["oracle_ms"], 1)
    return out


def load_timings_json(path: Path) -> Dict[str, Dict[str, float]]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    timings: Dict[str, Dict[str, float]] = {}
    if isinstance(raw, dict):
        source = raw.get("maps") or raw.get("timings") or raw
        if isinstance(source, dict):
            for k, v in source.items():
                entry = _normalize_timing_entry(v)
                if entry:
                    timings[str(k)] = entry
        elif isinstance(source, list):
            for item in source:
                if isinstance(item, dict) and "map" in item:
                    entry = _normalize_timing_entry(item)
                    if entry:
                        timings[str(item["map"])] = entry
    return timings


_CAPTURE_LOG_RE = re.compile(
    r"\[CAPTURE[^\]]*\]\s+\S*?(?:[\\/])?(?:v\d+_)?([A-Za-z0-9_]+)\.png\s+\([^)]*?gpu=([0-9.]+)\s*ms(?:\s*/\s*([0-9.]+)\s*FPS)?",
    re.IGNORECASE,
)


def load_timings_log(path: Path) -> Dict[str, Dict[str, float]]:
    timings: Dict[str, Dict[str, float]] = {}
    text = path.read_text(encoding="utf-8", errors="replace")
    for m in _CAPTURE_LOG_RE.finditer(text):
        map_name = m.group(1)
        gpu_ms = float(m.group(2))
        fps = float(m.group(3)) if m.group(3) else (1000.0 / gpu_ms if gpu_ms > 0 else 0.0)
        timings[map_name] = {"gpu_ms": round(gpu_ms, 3), "fps": round(fps, 1)}
    return timings


# ---------------------------------------------------------------------------
# Typography & Rendering Helpers (Pillow)
# ---------------------------------------------------------------------------

def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.ImageFont:
    if mono:
        candidates = (
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "C:/Windows/Fonts/consola.ttf",
        )
    elif bold:
        candidates = (
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        )
    else:
        candidates = (
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/arial.ttf",
        )
    for fp in candidates:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _fit_panel(img_path: Optional[Path], panel_w: int, panel_h: int, placeholder_text: str) -> Image.Image:
    if img_path is not None and img_path.is_file():
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            if rgb.size != (panel_w, panel_h):
                rgb = rgb.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
            return rgb
    canvas = Image.new("RGB", (panel_w, panel_h), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    # Subtle diagonal cross-hatch border
    draw.rectangle([2, 2, panel_w - 3, panel_h - 3], outline=(58, 66, 82), width=2)
    font = _load_font(max(16, panel_w // 36), bold=True)
    bbox = draw.textbbox((0, 0), placeholder_text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((panel_w - tw) // 2, (panel_h - th) // 2), placeholder_text, fill=(140, 152, 172), font=font)
    return canvas


def _fmt_timing_badge(timing: Optional[Dict[str, float]]) -> str:
    if not timing or "gpu_ms" not in timing:
        return ""
    s = f"GPU: {timing['gpu_ms']:.2f} ms ({timing.get('fps', 0.0):.0f} FPS)"
    if "oracle_ms" in timing:
        s += f" | Oracle: {timing['oracle_ms']:.2f} ms"
    return s


def render_side_by_side(
    map_name: str,
    prefix: str,
    ref_label: str,
    ref_path: Optional[Path],
    ours_path: Path,
    ours_metrics: Dict[str, Any],
    pair_metrics: Optional[Dict[str, Any]],
    motion_metrics: Optional[Dict[str, Any]],
    timing: Optional[Dict[str, float]],
    out_path: Path,
    panel_w: int = 960,
) -> Tuple[int, int]:
    """Render a crisp 2-panel [REF] | [OURS] comparison PNG with header & metrics footer."""
    panel_h = int(round(panel_w * 9.0 / 16.0))
    gap = 6
    pad = 12
    title_h = 48
    sub_h = 28
    footer_h = 56

    total_w = pad * 2 + panel_w * 2 + gap
    total_h = title_h + sub_h + panel_h + footer_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (16, 19, 26))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(22, bold=True)
    f_badge = _load_font(15, bold=True, mono=True)
    f_sub = _load_font(14, bold=True, mono=True)
    f_foot = _load_font(13, mono=True)

    # Top title bar
    draw.rectangle([0, 0, total_w, title_h], fill=(22, 27, 37))
    draw.line([(0, title_h - 1), (total_w, title_h - 1)], fill=(48, 58, 76), width=1)
    title_txt = f"{map_name}  [{prefix or 'raw'}]"
    draw.text((pad, 11), title_txt, fill=(238, 244, 252), font=f_title)

    # Right badges (timing + motion)
    badges: List[Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]] = []
    t_str = _fmt_timing_badge(timing)
    if t_str:
        badges.append((t_str, (32, 74, 58), (162, 245, 206)))
    if motion_metrics:
        m_str = (
            f"MOTION t0->t050: d={motion_metrics['mean_abs_delta']:.4f} "
            f"({motion_metrics['pct_pixels_moving_gt3']:.1f}% > 3/255)"
        )
        badges.append((m_str, (36, 58, 92), (170, 214, 255)))

    bx = total_w - pad
    for b_txt, bg_col, fg_col in reversed(badges):
        bbox = draw.textbbox((0, 0), b_txt, font=f_badge)
        bw = (bbox[2] - bbox[0]) + 18
        bh = 28
        bx -= bw
        draw.rounded_rectangle([bx, 10, bx + bw, 10 + bh], radius=5, fill=bg_col)
        draw.text((bx + 9, 15), b_txt, fill=fg_col, font=f_badge)
        bx -= 10

    # Sub-headers
    y_sub = title_h
    left_x = pad
    right_x = pad + panel_w + gap
    draw.rectangle([left_x, y_sub + 2, left_x + panel_w, y_sub + sub_h], fill=(28, 34, 46))
    draw.rectangle([right_x, y_sub + 2, right_x + panel_w, y_sub + sub_h], fill=(28, 40, 48))
    draw.text((left_x + 10, y_sub + 7), ref_label, fill=(255, 214, 138), font=f_sub)
    draw.text(
        (right_x + 10, y_sub + 7),
        f"[OURS] {ours_path.name}",
        fill=(136, 232, 255),
        font=f_sub,
    )

    # Image panels
    y_img = title_h + sub_h
    left_im = _fit_panel(ref_path, panel_w, panel_h, "NO EXACT ORACLE CAPTURE")
    right_im = _fit_panel(ours_path, panel_w, panel_h, "MISSING OURS CAPTURE")
    canvas.paste(left_im, (left_x, y_img))
    canvas.paste(right_im, (right_x, y_img))

    # Footer bar with metrics
    y_foot = y_img + panel_h + 4
    draw.rectangle([pad, y_foot, total_w - pad, total_h - pad], fill=(22, 27, 37))
    draw.rectangle([pad, y_foot, total_w - pad, total_h - pad], outline=(46, 56, 74), width=1)

    if pair_metrics is not None:
        rm = pair_metrics["ref_metrics"]
        line1 = (
            f"SSIM(8x8): {pair_metrics['ssim_win8']:.4f}   |   "
            f"SSIM(glob): {pair_metrics['ssim_global']:.4f}   |   "
            f"PSNR: {pair_metrics['psnr_db']:.2f} dB   |   "
            f"dLuma: {pair_metrics['delta_luma_mean']:+.3f}   |   "
            f"dP95: {pair_metrics['delta_luma_p95']:+.3f}   |   "
            f"dSat: {pair_metrics['delta_sat_mean']:+.3f}   |   "
            f"dEdge: {pair_metrics['delta_sobel_edge_density']:+.4f}"
        )
        line2 = (
            f"REF:  Y={rm['luma_mean']:.3f} (s={rm['luma_std']:.3f}, p95={rm['luma_p95']:.3f}) "
            f"Sat={rm['sat_mean']:.3f} Edge={rm['sobel_edge_density']:.4f} "
            f"RGB=({rm['rgb_mean'][0]:.2f},{rm['rgb_mean'][1]:.2f},{rm['rgb_mean'][2]:.2f})   ||   "
            f"OURS: Y={ours_metrics['luma_mean']:.3f} (s={ours_metrics['luma_std']:.3f}, p95={ours_metrics['luma_p95']:.3f}) "
            f"Sat={ours_metrics['sat_mean']:.3f} Edge={ours_metrics['sobel_edge_density']:.4f} "
            f"RGB=({ours_metrics['rgb_mean'][0]:.2f},{ours_metrics['rgb_mean'][1]:.2f},{ours_metrics['rgb_mean'][2]:.2f})"
        )
    else:
        line1 = "SELF-METRICS ONLY (no matched oracle reference capture for this map)"
        line2 = (
            f"OURS: Y={ours_metrics['luma_mean']:.3f} (std={ours_metrics['luma_std']:.3f}, "
            f"p95={ours_metrics['luma_p95']:.3f})   Sat={ours_metrics['sat_mean']:.3f}   "
            f"SobelEdge={ours_metrics['sobel_edge_density']:.4f} ({ours_metrics['sobel_strong_edge_pct']:.1f}% > 0.10)   "
            f"RGB=({ours_metrics['rgb_mean'][0]:.3f}, {ours_metrics['rgb_mean'][1]:.3f}, {ours_metrics['rgb_mean'][2]:.3f})"
        )

    draw.text((pad + 12, y_foot + 8), line1, fill=(230, 238, 248), font=f_foot)
    draw.text((pad + 12, y_foot + 29), line2, fill=(162, 178, 200), font=f_foot)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return canvas.size


def render_triptych(
    map_name: str,
    prefix: str,
    mac_path: Path,
    ours_path: Path,
    win_path: Path,
    mac_pair: Dict[str, Any],
    win_pair: Dict[str, Any],
    motion_metrics: Optional[Dict[str, Any]],
    timing: Optional[Dict[str, float]],
    out_path: Path,
    panel_w: int = 640,
) -> Tuple[int, int]:
    """Render a 3-panel [ORACLE MAC HQ] | [OURS] | [WIN VIDEO REF] comparison PNG."""
    panel_h = int(round(panel_w * 9.0 / 16.0))
    gap = 6
    pad = 12
    title_h = 44
    sub_h = 26
    footer_h = 52

    total_w = pad * 2 + panel_w * 3 + gap * 2
    total_h = title_h + sub_h + panel_h + footer_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (16, 19, 26))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(20, bold=True)
    f_sub = _load_font(13, bold=True, mono=True)
    f_foot = _load_font(13, mono=True)

    draw.rectangle([0, 0, total_w, title_h], fill=(22, 27, 37))
    extra = ""
    t_str = _fmt_timing_badge(timing)
    if t_str:
        extra += f"   |   {t_str}"
    if motion_metrics:
        extra += f"   |   MOTION d={motion_metrics['mean_abs_delta']:.4f} ({motion_metrics['pct_pixels_moving_gt3']:.1f}% > 3/255)"
    draw.text((pad, 10), f"{map_name} [{prefix or 'raw'}] — 3-Way Oracle Triptych{extra}", fill=(238, 244, 252), font=f_title)

    y_sub = title_h
    xs = [pad, pad + panel_w + gap, pad + (panel_w + gap) * 2]
    headers = [
        (f"[ORACLE MAC HQ] {mac_path.name}", (28, 34, 46), (255, 214, 138)),
        (f"[OURS] {ours_path.name}", (28, 40, 48), (136, 232, 255)),
        (f"[WIN VIDEO REF] {win_path.name}", (38, 32, 46), (222, 178, 255)),
    ]
    for x, (lbl, bg, fg) in zip(xs, headers):
        draw.rectangle([x, y_sub + 2, x + panel_w, y_sub + sub_h], fill=bg)
        draw.text((x + 8, y_sub + 6), lbl, fill=fg, font=f_sub)

    y_img = title_h + sub_h
    for x, p in zip(xs, (mac_path, ours_path, win_path)):
        canvas.paste(_fit_panel(p, panel_w, panel_h, "MISSING"), (x, y_img))

    y_foot = y_img + panel_h + 4
    draw.rectangle([pad, y_foot, total_w - pad, total_h - pad], fill=(22, 27, 37))
    draw.rectangle([pad, y_foot, total_w - pad, total_h - pad], outline=(46, 56, 74), width=1)
    l1 = (
        f"vs MAC HQ:  SSIM(8x8)={mac_pair['ssim_win8']:.4f}  SSIM(glob)={mac_pair['ssim_global']:.4f}  "
        f"PSNR={mac_pair['psnr_db']:.2f} dB  dLuma={mac_pair['delta_luma_mean']:+.3f}  "
        f"dSat={mac_pair['delta_sat_mean']:+.3f}  dEdge={mac_pair['delta_sobel_edge_density']:+.4f}"
    )
    l2 = (
        f"vs WIN REF: SSIM(8x8)={win_pair['ssim_win8']:.4f}  SSIM(glob)={win_pair['ssim_global']:.4f}  "
        f"PSNR={win_pair['psnr_db']:.2f} dB  dLuma={win_pair['delta_luma_mean']:+.3f}  "
        f"dSat={win_pair['delta_sat_mean']:+.3f}  dEdge={win_pair['delta_sobel_edge_density']:+.4f}"
    )
    draw.text((pad + 12, y_foot + 7), l1, fill=(255, 224, 164), font=f_foot)
    draw.text((pad + 12, y_foot + 27), l2, fill=(224, 194, 255), font=f_foot)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return canvas.size


def render_contact_sheet(
    rows: List[Dict[str, Any]],
    summary: Dict[str, Any],
    prefix: str,
    out_path: Path,
    sub_panel_w: int = 460,
) -> Tuple[int, int]:
    """Render a master contact sheet with 2 columns of [ORACLE | OURS] pairs."""
    if not rows:
        return (0, 0)

    sub_h = int(round(sub_panel_w * 9.0 / 16.0))
    pair_gap = 4
    pair_w = sub_panel_w * 2 + pair_gap
    cell_hdr = 24
    cell_ftr = 22
    cell_h = cell_hdr + sub_h + cell_ftr

    cols = 2 if len(rows) > 1 else 1
    grid_rows = (len(rows) + cols - 1) // cols

    col_gap = 14
    row_gap = 12
    pad = 16
    top_hdr = 64

    total_w = pad * 2 + cols * pair_w + (cols - 1) * col_gap
    total_h = top_hdr + pad + grid_rows * cell_h + (grid_rows - 1) * row_gap + pad

    canvas = Image.new("RGB", (total_w, total_h), (12, 15, 21))
    draw = ImageDraw.Draw(canvas)

    f_h1 = _load_font(22, bold=True)
    f_h2 = _load_font(14, mono=True)
    f_cell = _load_font(13, bold=True, mono=True)
    f_meta = _load_font(12, mono=True)

    # Master banner
    draw.rectangle([0, 0, total_w, top_hdr], fill=(20, 25, 35))
    draw.line([(0, top_hdr - 1), (total_w, top_hdr - 1)], fill=(52, 64, 84), width=1)
    draw.text(
        (pad, 9),
        f"FluidFlux Visual Verification Contact Sheet — [{prefix or 'raw'}] ({len(rows)} views)",
        fill=(242, 246, 252),
        font=f_h1,
    )
    kpi_parts: List[str] = []
    if summary.get("avg_mac_ssim_win8") is not None:
        kpi_parts.append(f"MacHQ avg SSIM(8x8)={summary['avg_mac_ssim_win8']:.4f}")
    else:
        kpi_parts.append("MacHQ avg SSIM(8x8)=N/A")
    if summary.get("avg_mac_psnr_db") is not None:
        kpi_parts.append(f"PSNR={summary['avg_mac_psnr_db']:.2f} dB")
    if summary.get("avg_win_ssim_win8") is not None:
        kpi_parts.append(f"WinRef avg SSIM(8x8)={summary['avg_win_ssim_win8']:.4f}")
    if summary.get("avg_gpu_ms") is not None:
        kpi_parts.append(f"Avg GPU={summary['avg_gpu_ms']:.2f} ms ({summary['avg_fps']:.0f} FPS)")
    kpi_parts.append(f"Motion proofs={summary.get('motion_pairs_count', 0)}")
    draw.text((pad, 39), "   |   ".join(kpi_parts), fill=(156, 206, 252), font=f_h2)

    for idx, entry in enumerate(rows):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (pair_w + col_gap)
        y0 = top_hdr + pad + r * (cell_h + row_gap)

        # Cell background
        draw.rectangle([x0 - 2, y0 - 2, x0 + pair_w + 2, y0 + cell_h + 2], fill=(22, 27, 37))
        draw.rectangle([x0 - 2, y0 - 2, x0 + pair_w + 2, y0 + cell_h + 2], outline=(44, 54, 72), width=1)

        # Cell header
        ref_tag = entry["primary_ref_kind"]
        t_txt = ""
        if entry.get("timing") and "gpu_ms" in entry["timing"]:
            t_txt = f"  [{entry['timing']['gpu_ms']:.2f}ms]"
        draw.text((x0 + 6, y0 + 4), f"{entry['map']} ({ref_tag} | OURS){t_txt}", fill=(232, 240, 250), font=f_cell)

        # Panels
        ref_p = Path(entry["primary_ref_path"]) if entry.get("primary_ref_path") else None
        ours_p = Path(entry["ours_path"])
        left_im = _fit_panel(ref_p, sub_panel_w, sub_h, "NO ORACLE")
        right_im = _fit_panel(ours_p, sub_panel_w, sub_h, "MISSING")
        canvas.paste(left_im, (x0, y0 + cell_hdr))
        canvas.paste(right_im, (x0 + sub_panel_w + pair_gap, y0 + cell_hdr))

        # Cell footer
        pm = entry.get("primary_comparison")
        mot = entry.get("motion")
        om = entry["ours_metrics"]
        if pm:
            ft = (
                f"SSIM8={pm['ssim_win8']:.3f}  PSNR={pm['psnr_db']:.1f}dB  "
                f"Y={om['luma_mean']:.2f}({pm['delta_luma_mean']:+.2f})  "
                f"Sat={om['sat_mean']:.2f}  Edge={om['sobel_edge_density']:.3f}"
            )
        else:
            ft = (
                f"SELF: Y={om['luma_mean']:.2f} (p95={om['luma_p95']:.2f})  "
                f"Sat={om['sat_mean']:.2f}  Edge={om['sobel_edge_density']:.3f}"
            )
        if mot:
            ft += f"  |  dT={mot['mean_abs_delta']:.3f} ({mot['pct_pixels_moving_gt3']:.0f}%)"
        draw.text((x0 + 6, y0 + cell_hdr + sub_h + 4), ft, fill=(176, 194, 218), font=f_meta)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return canvas.size


# ---------------------------------------------------------------------------
# Report Generation (JSON + GitHub-ready Markdown)
# ---------------------------------------------------------------------------

def build_markdown_report(report: Dict[str, Any]) -> str:
    meta = report["meta"]
    summary = report["summary"]
    rows = report["maps"]

    lines: List[str] = []
    lines.append(f"## FluidFlux Visual Comparison & Perceptual Metrics (`{meta['prefix'] or 'raw'}`)")
    lines.append("")
    lines.append(
        f"- **Generated:** `{meta['generated_utc']}`  \n"
        f"- **Ours dir:** `{meta['ours_dir']}` (`{summary['maps_processed']}` maps processed, `{summary['maps_missing']}` missing)  \n"
        f"- **Oracle Mac HQ:** `{meta['oracle_mac_dir']}`  \n"
        f"- **Windows Video Refs:** `{meta['win_refs_dir']}`"
    )
    if summary.get("avg_mac_ssim_win8") is not None:
        lines.append(
            f"- **Aggregate vs UE 5.9 Mac HQ (`{summary['mac_pairs_count']}` views):** "
            f"Mean SSIM(8x8) = **`{summary['avg_mac_ssim_win8']:.4f}`**, "
            f"Mean SSIM(global) = **`{summary['avg_mac_ssim_global']:.4f}`**, "
            f"Mean PSNR = **`{summary['avg_mac_psnr_db']:.2f} dB`**"
        )
    if summary.get("avg_win_ssim_win8") is not None:
        lines.append(
            f"- **Aggregate vs Windows FluidFlux Video Refs (`{summary['win_pairs_count']}` views):** "
            f"Mean SSIM(8x8) = **`{summary['avg_win_ssim_win8']:.4f}`**, "
            f"Mean PSNR = **`{summary['avg_win_psnr_db']:.2f} dB`**"
        )
    if summary.get("avg_gpu_ms") is not None:
        lines.append(
            f"- **Frame Time Summary (`{summary['timed_maps_count']}` maps):** "
            f"Mean GPU = **`{summary['avg_gpu_ms']:.2f} ms`** (**`{summary['avg_fps']:.0f} FPS`**)"
        )
    else:
        lines.append(
            "- **Frame Times:** not supplied (pass `--timings-json <file>` or `--timings-log <stdout.log>` to populate GPU ms / FPS)"
        )
    lines.append("")

    # Table 1: Primary Oracle | Ours parity table
    lines.append("### 1. Primary Reference (`oracle | ours`) Perceptual Parity & Frame Times")
    lines.append("")
    lines.append(
        "| Map | Primary Ref | GPU ms (FPS) | SSIM (8x8) | SSIM (glob) | PSNR (dB) | "
        "Luma μ (Ours / Ref) | Luma p95 (Ours / Ref) | Sat (Ours / Ref) | Sobel Edge (Ours / Ref) | Motion `t0→t050` |"
    )
    lines.append(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    )

    for r in rows:
        om = r["ours_metrics"]
        pm = r.get("primary_comparison")
        timing = r.get("timing")
        t_col = f"{timing['gpu_ms']:.2f} ms ({timing['fps']:.0f})" if timing and "gpu_ms" in timing else "—"
        if pm:
            rm = pm["ref_metrics"]
            ssim8 = f"{pm['ssim_win8']:.4f}"
            ssimg = f"{pm['ssim_global']:.4f}"
            psnr = f"{pm['psnr_db']:.2f}"
            luma_col = f"{om['luma_mean']:.3f} / {rm['luma_mean']:.3f}"
            p95_col = f"{om['luma_p95']:.3f} / {rm['luma_p95']:.3f}"
            sat_col = f"{om['sat_mean']:.3f} / {rm['sat_mean']:.3f}"
            edge_col = f"{om['sobel_edge_density']:.4f} / {rm['sobel_edge_density']:.4f}"
        else:
            ssim8 = "—"
            ssimg = "—"
            psnr = "—"
            luma_col = f"{om['luma_mean']:.3f} / —"
            p95_col = f"{om['luma_p95']:.3f} / —"
            sat_col = f"{om['sat_mean']:.3f} / —"
            edge_col = f"{om['sobel_edge_density']:.4f} / —"

        mot = r.get("motion")
        mot_col = (
            f"Δ={mot['mean_abs_delta']:.4f} ({mot['pct_pixels_moving_gt3']:.1f}% > 3/255)"
            if mot
            else "—"
        )
        ref_disp = r["primary_ref_name"] or "*(none)*"
        lines.append(
            f"| `{r['map']}` | `{ref_disp}` | {t_col} | {ssim8} | {ssimg} | {psnr} | "
            f"{luma_col} | {p95_col} | {sat_col} | {edge_col} | {mot_col} |"
        )
    lines.append("")

    # Table 2: Windows Video Refs (win_waterfall_* & win_tunnel_*)
    win_rows = [r for r in rows if r.get("win_ref_comparison")]
    if win_rows:
        lines.append("### 2. Windows FluidFlux Video Reference Comparisons (`win_waterfall_*` & `win_tunnel_*`)")
        lines.append("")
        lines.append(
            "| Map | Win Video Frame | SSIM (8x8) | SSIM (glob) | PSNR (dB) | "
            "ΔLuma μ | ΔLuma p95 | ΔSat | ΔSobel Edge |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in win_rows:
            wc = r["win_ref_comparison"]
            lines.append(
                f"| `{r['map']}` | `{r['win_ref_name']}` | {wc['ssim_win8']:.4f} | {wc['ssim_global']:.4f} | "
                f"{wc['psnr_db']:.2f} | {wc['delta_luma_mean']:+.3f} | {wc['delta_luma_p95']:+.3f} | "
                f"{wc['delta_sat_mean']:+.3f} | {wc['delta_sobel_edge_density']:+.4f} |"
            )
        lines.append("")

    # Table 3: Detailed Ours Color/Contrast & Temporal Motion Proof
    lines.append("### 3. Ours Color Balance, Contrast & Temporal Motion Details")
    lines.append("")
    lines.append(
        "| Map | Resolution | Luma μ | Luma σ | Luma p95 | Sat μ | RGB Means (R, G, B) | Sobel Edge (>0.10) | Motion Δ/255 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---|---:|---:|")
    for r in rows:
        om = r["ours_metrics"]
        rgb_s = f"({om['rgb_mean'][0]:.3f}, {om['rgb_mean'][1]:.3f}, {om['rgb_mean'][2]:.3f})"
        mot = r.get("motion")
        mot_s = f"{mot['mean_abs_delta_255']:.2f} ({mot['pct_pixels_moving_gt3']:.1f}%)" if mot else "—"
        lines.append(
            f"| `{r['map']}` | {r['ours_size'][0]}×{r['ours_size'][1]} | {om['luma_mean']:.3f} | "
            f"{om['luma_std']:.3f} | {om['luma_p95']:.3f} | {om['sat_mean']:.3f} | `{rgb_s}` | "
            f"{om['sobel_edge_density']:.4f} ({om['sobel_strong_edge_pct']:.1f}%) | {mot_s} |"
        )
    lines.append("")

    # Generated Artifacts
    lines.append("### 4. Generated Artifacts")
    lines.append("")
    lines.append(f"- Contact sheet: `{report['artifacts']['contact_sheet']}`")
    lines.append(f"- Side-by-side PNGs (`{len(report['artifacts']['side_by_side'])}`): `{meta['out_dir']}/side_by_side/`")
    if report["artifacts"]["triptych"]:
        lines.append(f"- 3-way triptych PNGs (`{len(report['artifacts']['triptych'])}`): `{meta['out_dir']}/triptych/`")
    lines.append(f"- Machine-readable metrics: `{report['artifacts']['report_json']}`")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------

def resolve_ours_path(ours_dir: Path, prefix: str, map_name: str, suffix: str = "") -> Optional[Path]:
    """Find our capture PNG supporting prefix with or without trailing underscore."""
    candidates: List[Path] = []
    clean_prefix = prefix.rstrip("_") if prefix else ""
    if clean_prefix:
        candidates.append(ours_dir / f"{clean_prefix}_{map_name}{suffix}.png")
    candidates.append(ours_dir / f"{map_name}{suffix}.png")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def parse_map_filter(raw_maps: Optional[Sequence[str]]) -> List[MapSpec]:
    if not raw_maps:
        return list(MAP_SPECS)
    requested: List[str] = []
    for item in raw_maps:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                requested.append(tok)
    selected: List[MapSpec] = []
    for name in requested:
        if name in MAP_SPEC_BY_NAME:
            selected.append(MAP_SPEC_BY_NAME[name])
        else:
            # Allow ad-hoc map names not in the default list
            selected.append(MapSpec(name=name, oracle_mac_hq=f"ue59_mac_hq_{name}.png"))
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="FluidFlux side-by-side visual comparison & perceptual metric harness (oracle | ours)."
    )
    p.add_argument(
        "--ours-dir",
        type=Path,
        required=True,
        help="Directory containing our rendered showcase PNGs (e.g., captures/ or captures_v30/).",
    )
    p.add_argument(
        "--prefix",
        type=str,
        default="v2",
        help="Filename prefix for our captures (e.g. 'v30', 'v31', 'v2', or '' for unprefixed). Default: v2.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for side_by_side/, triptych/, contact_sheet.png, report.json, and report.md.",
    )
    p.add_argument(
        "--oracle-mac-dir",
        type=Path,
        default=DEFAULT_ORACLE_MAC_DIR,
        help=f"UE 5.9 macOS HQ oracle PNG directory. Default: {DEFAULT_ORACLE_MAC_DIR}",
    )
    p.add_argument(
        "--win-refs-dir",
        type=Path,
        default=DEFAULT_WIN_REFS_DIR,
        help=f"Windows FluidFlux video reference frames directory. Default: {DEFAULT_WIN_REFS_DIR}",
    )
    p.add_argument(
        "--timings-json",
        type=Path,
        default=None,
        help="Optional JSON file mapping map names to frame times (ms float or {gpu_ms, fps, oracle_ms}).",
    )
    p.add_argument(
        "--timings-log",
        type=Path,
        default=None,
        help="Optional fluid_flux_v2 capture stdout log file to auto-parse `gpu=X.XX ms / YYY FPS`.",
    )
    p.add_argument(
        "--maps",
        nargs="+",
        default=None,
        help="Optional subset of map names (space or comma separated).",
    )
    p.add_argument(
        "--panel-width",
        type=int,
        default=960,
        help="Width in pixels of each side-by-side panel (16:9 height derived automatically). Default: 960.",
    )
    p.add_argument(
        "--contact-panel-width",
        type=int,
        default=460,
        help="Width in pixels of each sub-panel in contact_sheet.png. Default: 460.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    ours_dir = args.ours_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    oracle_mac_dir = args.oracle_mac_dir.expanduser().resolve()
    win_refs_dir = args.win_refs_dir.expanduser().resolve()

    if not ours_dir.is_dir():
        sys.stderr.write(f"ERROR: --ours-dir does not exist: {ours_dir}\n")
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    sbs_dir = out_dir / "side_by_side"
    trip_dir = out_dir / "triptych"

    timings: Dict[str, Dict[str, float]] = {}
    if args.timings_log is not None:
        if not args.timings_log.is_file():
            sys.stderr.write(f"WARNING: --timings-log not found: {args.timings_log}\n")
        else:
            timings.update(load_timings_log(args.timings_log))
    if args.timings_json is not None:
        if not args.timings_json.is_file():
            sys.stderr.write(f"WARNING: --timings-json not found: {args.timings_json}\n")
        else:
            timings.update(load_timings_json(args.timings_json))

    specs = parse_map_filter(args.maps)
    rows: List[Dict[str, Any]] = []
    missing_maps: List[str] = []
    sbs_artifacts: List[str] = []
    trip_artifacts: List[str] = []

    for spec in specs:
        ours_path = resolve_ours_path(ours_dir, args.prefix, spec.name)
        if ours_path is None:
            missing_maps.append(spec.name)
            continue

        ours_rgb, ours_size = load_rgb_float(ours_path)
        ours_metrics = compute_image_metrics(ours_rgb)

        # Resolve oracle_mac_hq reference
        mac_path: Optional[Path] = None
        mac_pair: Optional[Dict[str, Any]] = None
        if spec.oracle_mac_hq:
            cand = oracle_mac_dir / spec.oracle_mac_hq
            if cand.is_file():
                mac_path = cand
                mac_rgb, _ = load_rgb_float(mac_path, target_size=ours_size)
                mac_pair = compute_pair_metrics(ours_rgb, mac_rgb)

        # Resolve Windows video reference
        win_path: Optional[Path] = None
        win_pair: Optional[Dict[str, Any]] = None
        if spec.win_ref:
            cand = win_refs_dir / spec.win_ref
            if not cand.is_file():
                # Also check ours_dir as fallback if win_*.png frames were copied alongside captures
                alt = ours_dir / spec.win_ref
                if alt.is_file():
                    cand = alt
            if cand.is_file():
                win_path = cand
                win_rgb, _ = load_rgb_float(win_path, target_size=ours_size)
                win_pair = compute_pair_metrics(ours_rgb, win_rgb)

        # Temporal motion proof (t0 vs t050)
        t050_path = resolve_ours_path(ours_dir, args.prefix, spec.name, suffix="_t050")
        motion_metrics: Optional[Dict[str, Any]] = None
        if t050_path is not None:
            t050_rgb, _ = load_rgb_float(t050_path, target_size=ours_size)
            motion_metrics = compute_motion_metrics(ours_rgb, t050_rgb)

        # Choose primary reference for 2-panel side-by-side
        if spec.prefer_win_primary and win_path is not None and win_pair is not None:
            primary_ref_kind = "WIN REF"
            primary_ref_path: Optional[Path] = win_path
            primary_ref_name: Optional[str] = win_path.name
            primary_pair: Optional[Dict[str, Any]] = win_pair
            primary_label = f"[WIN VIDEO REF] {win_path.name}"
        elif mac_path is not None and mac_pair is not None:
            primary_ref_kind = "ORACLE MAC HQ"
            primary_ref_path = mac_path
            primary_ref_name = mac_path.name
            primary_pair = mac_pair
            primary_label = f"[ORACLE MAC HQ] {mac_path.name}"
        elif win_path is not None and win_pair is not None:
            primary_ref_kind = "WIN REF"
            primary_ref_path = win_path
            primary_ref_name = win_path.name
            primary_pair = win_pair
            primary_label = f"[WIN VIDEO REF] {win_path.name}"
        else:
            primary_ref_kind = "NO ORACLE"
            primary_ref_path = None
            primary_ref_name = None
            primary_pair = None
            primary_label = "[NO EXACT ORACLE CAPTURE]"

        timing = timings.get(spec.name)

        # Render 2-panel side-by-side
        sbs_path = sbs_dir / f"{spec.name}.png"
        render_side_by_side(
            map_name=spec.name,
            prefix=args.prefix,
            ref_label=primary_label,
            ref_path=primary_ref_path,
            ours_path=ours_path,
            ours_metrics=ours_metrics,
            pair_metrics=primary_pair,
            motion_metrics=motion_metrics,
            timing=timing,
            out_path=sbs_path,
            panel_w=args.panel_width,
        )
        sbs_artifacts.append(str(sbs_path))

        # Render 3-way triptych when both Mac HQ and Windows refs exist
        trip_path_str: Optional[str] = None
        if mac_path is not None and win_path is not None and mac_pair is not None and win_pair is not None:
            trip_path = trip_dir / f"{spec.name}_triptych.png"
            render_triptych(
                map_name=spec.name,
                prefix=args.prefix,
                mac_path=mac_path,
                ours_path=ours_path,
                win_path=win_path,
                mac_pair=mac_pair,
                win_pair=win_pair,
                motion_metrics=motion_metrics,
                timing=timing,
                out_path=trip_path,
                panel_w=max(480, int(round(args.panel_width * 2.0 / 3.0))),
            )
            trip_path_str = str(trip_path)
            trip_artifacts.append(trip_path_str)

        rows.append(
            {
                "map": spec.name,
                "notes": spec.notes,
                "ours_path": str(ours_path),
                "ours_size": [ours_size[0], ours_size[1]],
                "ours_metrics": ours_metrics,
                "primary_ref_kind": primary_ref_kind,
                "primary_ref_name": primary_ref_name,
                "primary_ref_path": str(primary_ref_path) if primary_ref_path else None,
                "primary_comparison": primary_pair,
                "oracle_mac_hq_name": mac_path.name if mac_path else None,
                "oracle_mac_hq_path": str(mac_path) if mac_path else None,
                "oracle_mac_hq_comparison": mac_pair,
                "win_ref_name": win_path.name if win_path else None,
                "win_ref_path": str(win_path) if win_path else None,
                "win_ref_comparison": win_pair,
                "t050_path": str(t050_path) if t050_path else None,
                "motion": motion_metrics,
                "timing": timing,
                "side_by_side_png": str(sbs_path),
                "triptych_png": trip_path_str,
            }
        )

    if not rows:
        sys.stderr.write(
            f"ERROR: No matching captures found in {ours_dir} with prefix '{args.prefix}'.\n"
            f"Missing maps: {', '.join(missing_maps)}\n"
        )
        return 1

    # Compute aggregate summary KPIs
    mac_pairs = [r["oracle_mac_hq_comparison"] for r in rows if r.get("oracle_mac_hq_comparison")]
    win_pairs = [r["win_ref_comparison"] for r in rows if r.get("win_ref_comparison")]
    timed_ms = [r["timing"]["gpu_ms"] for r in rows if r.get("timing") and "gpu_ms" in r["timing"]]
    motion_rows = [r for r in rows if r.get("motion")]

    avg_gpu_ms = round(float(np.mean(timed_ms)), 3) if timed_ms else None
    summary: Dict[str, Any] = {
        "maps_requested": len(specs),
        "maps_processed": len(rows),
        "maps_missing": len(missing_maps),
        "missing_maps": missing_maps,
        "mac_pairs_count": len(mac_pairs),
        "avg_mac_ssim_win8": round(float(np.mean([p["ssim_win8"] for p in mac_pairs])), 5) if mac_pairs else None,
        "avg_mac_ssim_global": round(float(np.mean([p["ssim_global"] for p in mac_pairs])), 5) if mac_pairs else None,
        "avg_mac_psnr_db": round(float(np.mean([p["psnr_db"] for p in mac_pairs])), 3) if mac_pairs else None,
        "win_pairs_count": len(win_pairs),
        "avg_win_ssim_win8": round(float(np.mean([p["ssim_win8"] for p in win_pairs])), 5) if win_pairs else None,
        "avg_win_ssim_global": round(float(np.mean([p["ssim_global"] for p in win_pairs])), 5) if win_pairs else None,
        "avg_win_psnr_db": round(float(np.mean([p["psnr_db"] for p in win_pairs])), 3) if win_pairs else None,
        "motion_pairs_count": len(motion_rows),
        "timed_maps_count": len(timed_ms),
        "avg_gpu_ms": avg_gpu_ms,
        "avg_fps": round(1000.0 / avg_gpu_ms, 1) if avg_gpu_ms and avg_gpu_ms > 0 else None,
    }

    # Master contact sheet
    contact_path = out_dir / "contact_sheet.png"
    render_contact_sheet(
        rows=rows,
        summary=summary,
        prefix=args.prefix,
        out_path=contact_path,
        sub_panel_w=args.contact_panel_width,
    )

    report_json_path = out_dir / "report.json"
    report_md_path = out_dir / "report.md"

    report: Dict[str, Any] = {
        "schema": "foreplay.fluidflux_compare/1.0",
        "meta": {
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "prefix": args.prefix,
            "ours_dir": str(ours_dir),
            "oracle_mac_dir": str(oracle_mac_dir),
            "win_refs_dir": str(win_refs_dir),
            "out_dir": str(out_dir),
            "timings_json": str(args.timings_json) if args.timings_json else None,
            "timings_log": str(args.timings_log) if args.timings_log else None,
        },
        "summary": summary,
        "maps": rows,
        "artifacts": {
            "contact_sheet": str(contact_path),
            "side_by_side": sbs_artifacts,
            "triptych": trip_artifacts,
            "report_json": str(report_json_path),
            "report_md": str(report_md_path),
        },
    }

    report_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = build_markdown_report(report)
    report_md_path.write_text(md_text, encoding="utf-8")

    # Concise CLI summary
    print(f"[FluidFlux Compare] Processed {len(rows)}/{len(specs)} maps (prefix='{args.prefix}') -> {out_dir}")
    if summary["avg_mac_ssim_win8"] is not None:
        print(
            f"  vs UE5.9 Mac HQ ({summary['mac_pairs_count']} maps): "
            f"avg SSIM(8x8)={summary['avg_mac_ssim_win8']:.4f}, "
            f"SSIM(glob)={summary['avg_mac_ssim_global']:.4f}, "
            f"PSNR={summary['avg_mac_psnr_db']:.2f} dB"
        )
    if summary["avg_win_ssim_win8"] is not None:
        print(
            f"  vs Win Video Refs ({summary['win_pairs_count']} maps): "
            f"avg SSIM(8x8)={summary['avg_win_ssim_win8']:.4f}, "
            f"PSNR={summary['avg_win_psnr_db']:.2f} dB"
        )
    if motion_rows:
        for mr in motion_rows:
            mm = mr["motion"]
            print(
                f"  Motion {mr['map']} (t0->t050): "
                f"mean|d|={mm['mean_abs_delta']:.4f} ({mm['mean_abs_delta_255']:.2f}/255), "
                f"{mm['pct_pixels_moving_gt3']:.2f}% px > 3/255"
            )
    if summary["avg_gpu_ms"] is not None:
        print(f"  Frame times ({summary['timed_maps_count']} maps): avg {summary['avg_gpu_ms']:.2f} ms ({summary['avg_fps']:.0f} FPS)")
    print(f"  Artifacts: {contact_path.name}, {len(sbs_artifacts)} side_by_side, {len(trip_artifacts)} triptych, report.json, report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
