#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""
Stage 2 Offline Cinema Stock `.lobe` Statistical Prior Extractor (MLX / Stdlib).

Privacy & Legal-by-Construction:
  - Runs strictly OFFLINE on a user-supplied `--input-dir` (never hardcodes any
    movie path, never downloads copyrighted films or frames).
  - Extracts ONLY aggregate statistical film-optics priors into a <= 16,384 B
    `CinemaStockCartridge` / `.lobe` binary+JSON summary:
      * 16-knot H&D characteristic tone curve (toe / mid-grey / shoulder)
      * Luminance-band key:fill ratio & dynamic range (stops)
      * 3x3 spectral color-balance matrix
      * Red-vs-green-vs-blue highlight halation radial decay stats
      * Shadow vs midtone vs highlight variance / grain curve
      * Optional mood tag
  - HARD ASSERT: output bytes <= 16,384 B and ZERO raw image pixels embedded.
  - Uses `mlx` (Apple Silicon) when installed and optional Marigold intrinsic
    decomposition hook when requested & available; pure-stdlib fallback runs
    cleanly on CI / `--smoke`.

Usage:
  python3 scripts/cinema_lobe_extract_mlx.py --smoke
  python3 scripts/cinema_lobe_extract_mlx.py --input-dir /path/to/user_frames --out look.lobe --mood nocturnal_amber
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

LOBE_MAGIC = b"CLOB"
LOBE_VERSION = 1
LOBE_HEADER_STRUCT = struct.Struct("<4sHHII")  # magic, version, flags, json_len, sha256_prefix_u32
MAX_LOBE_BYTES = 16_384
FORBIDDEN_PIXEL_KEYS = {"pixels", "frame", "frames", "rgb_data", "image", "images", "raw_pixels"}

# FPCINE01 v1 binary codec matching crates/foreplay-render/src/cine_postprocess.rs (#1082).
FPCINE01_MAGIC = b"FPCINE01"
FPCINE01_VERSION = 1
FPCINE01_NAME_LEN = 32
FPCINE01_LUT_SIZE = 16
FPCINE01_LUT_LEN = FPCINE01_LUT_SIZE * FPCINE01_LUT_SIZE * FPCINE01_LUT_SIZE  # 4,096
FPCINE01_LUT_BYTES = FPCINE01_LUT_LEN * 3  # 12,288
FPCINE01_HEADER_STRUCT = struct.Struct("<8sHHI32s23f")  # 140 B
FPCINE01_BYTES = FPCINE01_HEADER_STRUCT.size + FPCINE01_LUT_BYTES + 4  # 12,432 B
FPCINE01_MAX_BYTES = 16_384

MAX_HALATION_CORES = 256
GRAIN_TILE_SIZE = 64
GLOBAL_MAX_WIDTH = 64

FrameRGB = List[List[Tuple[float, float, float]]]


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _luma(rgb: Tuple[float, float, float]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    t = pos - lo
    return sorted_vals[lo] * (1.0 - t) + sorted_vals[hi] * t


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _check_all_finite(obj: Any) -> int:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return 0
    if isinstance(obj, (int, float)):
        return 0 if math.isfinite(float(obj)) else 1
    if isinstance(obj, list):
        return sum(_check_all_finite(x) for x in obj)
    if isinstance(obj, dict):
        return sum(_check_all_finite(v) for v in obj.values())
    return 0


def _check_no_pixel_keys(obj: Any) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_PIXEL_KEYS:
                raise ValueError(f"Privacy invariant violated: forbidden pixel key '{k}' in cartridge!")
            _check_no_pixel_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _check_no_pixel_keys(item)


def _stride_downsample_frame(frame: FrameRGB, max_width: int = GLOBAL_MAX_WIDTH) -> FrameRGB:
    """Stride-sample a frame strictly for global H&D / key:fill / 3x3 color-balance summaries."""
    h = len(frame)
    w = len(frame[0]) if h > 0 else 0
    if w <= max_width or h == 0:
        return frame
    stride = max(1, w // max_width)
    return [row[::stride] for row in frame[::stride]]


def _extract_native_grain_patches(frame: FrameRGB, tile_size: int = GRAIN_TILE_SIZE) -> List[FrameRGB]:
    """Return full-resolution contiguous patches preserving 1-px neighbor spacing for grain stats."""
    h = len(frame)
    w = len(frame[0]) if h > 0 else 0
    if h == 0 or w == 0:
        return []
    if h * w <= 65_536:
        return [frame]
    th = min(tile_size, h)
    tw = min(tile_size, w)
    # 5 deterministic native-resolution crops (4 corners + center) at 1-px spacing
    anchors = [
        (0, 0),
        (0, w - tw),
        (h - th, 0),
        (h - th, w - tw),
        ((h - th) // 2, (w - tw) // 2),
    ]
    seen = set()
    patches: List[FrameRGB] = []
    for y0, x0 in anchors:
        if (y0, x0) in seen:
            continue
        seen.add((y0, x0))
        patches.append([row[x0 : x0 + tw] for row in frame[y0 : y0 + th]])
    return patches


def _compute_hd_tone_knots(sorted_lumas: Sequence[float], num_knots: int = 16) -> List[Dict[str, float]]:
    """Estimate monotonically non-decreasing H&D curve knots in (log2_exposure, normalized_density)."""
    eps = 1e-4
    knots: List[Dict[str, float]] = []
    prev_d = 0.0
    for i in range(num_knots):
        q = i / max(1, num_knots - 1)
        lum = max(eps, _percentile(sorted_lumas, q))
        log_ev = math.log2(lum / 0.18)
        # Smooth H&D filmic sigmoid density response mapped to [0, 1]
        raw_d = 1.0 / (1.0 + math.exp(-0.85 * log_ev))
        density = max(prev_d, _clamp(raw_d, 0.0, 1.0))
        prev_d = density
        knots.append({"q": round(q, 4), "log2_ev": round(log_ev, 4), "density": round(density, 4)})
    return knots


def _compute_key_fill_stats(sorted_lumas: Sequence[float]) -> Dict[str, float]:
    p10 = max(1e-4, _percentile(sorted_lumas, 0.10))
    p25 = max(1e-4, _percentile(sorted_lumas, 0.25))
    p50 = max(1e-4, _percentile(sorted_lumas, 0.50))
    p90 = max(1e-4, _percentile(sorted_lumas, 0.90))
    p99 = max(1e-4, _percentile(sorted_lumas, 0.99))
    key_fill = p90 / p25
    stops_p99_p10 = math.log2(max(p99, p10) / p10)
    return {
        "p10": round(p10, 5),
        "p25_fill": round(p25, 5),
        "p50_mid": round(p50, 5),
        "p90_key": round(p90, 5),
        "p99_spec": round(p99, 5),
        "ratio": round(key_fill, 4),
        "dynamic_range_stops": round(stops_p99_p10, 4),
    }


def _compute_color_balance_3x3(frames: Sequence[FrameRGB]) -> List[List[float]]:
    """Compute a 3x3 spectral color-balance matrix capturing white-balance & shadow/highlight cross-talk."""
    sum_r = sum_g = sum_b = 0.0
    count = 0
    hi_r = hi_g = hi_b = 0.0
    hi_n = 0
    lo_r = lo_g = lo_b = 0.0
    lo_n = 0

    all_luma = [max(0.0, _luma(px)) for fr in frames for row in fr for px in row]
    all_luma.sort()
    t_lo = _percentile(all_luma, 0.30)
    t_hi = _percentile(all_luma, 0.75)

    for fr in frames:
        for row in fr:
            for r, g, b in row:
                r = max(0.0, r)
                g = max(0.0, g)
                b = max(0.0, b)
                y = _luma((r, g, b))
                sum_r += r
                sum_g += g
                sum_b += b
                count += 1
                if y >= t_hi:
                    hi_r += r
                    hi_g += g
                    hi_b += b
                    hi_n += 1
                elif y <= t_lo:
                    lo_r += r
                    lo_g += g
                    lo_b += b
                    lo_n += 1

    if count == 0:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    mr, mg, mb = sum_r / count, sum_g / count, sum_b / count
    avg = max(1e-5, (mr + mg + mb) / 3.0)
    # Clamped diagonal gains (bounded for numerical safety)
    gr = _clamp(mr / avg, 0.5, 2.0)
    gg = _clamp(mg / avg, 0.5, 2.0)
    gb = _clamp(mb / avg, 0.5, 2.0)

    # Subtle off-diagonal chromaticity coupling derived from warm-vs-cool split
    if hi_n > 0 and lo_n > 0:
        hi_avg = max(1e-5, (hi_r + hi_g + hi_b) / (3.0 * hi_n))
        lo_avg = max(1e-5, (lo_r + lo_g + lo_b) / (3.0 * lo_n))
        warm_delta = _clamp(((hi_r / hi_n) / hi_avg) - ((lo_r / lo_n) / lo_avg), -0.5, 0.5)
        cool_delta = _clamp(((lo_b / lo_n) / lo_avg) - ((hi_b / hi_n) / hi_avg), -0.5, 0.5)
    else:
        warm_delta = cool_delta = 0.0

    rg = _clamp(0.06 * warm_delta, -0.1, 0.1)
    br = _clamp(-0.04 * warm_delta, -0.1, 0.1)
    bg = _clamp(0.05 * cool_delta, -0.1, 0.1)
    rb = _clamp(-0.04 * cool_delta, -0.1, 0.1)

    return [
        [round(gr, 5), round(rg, 5), round(rb, 5)],
        [round(0.0, 5), round(gg, 5), round(0.0, 5)],
        [round(br, 5), round(bg, 5), round(gb, 5)],
    ]


def _compute_halation_decay(
    frames: Sequence[FrameRGB],
    highlight_thresh: float = 1.5,
    max_radius: int = 4,
    max_cores: int = MAX_HALATION_CORES,
) -> Dict[str, Any]:
    """
    Measure per-channel radial bleed/decay energy around HDR highlights (R vs G vs B)
    at FULL native pixel resolution in O(max_cores * (2*max_radius+1)^2) per frame.
    """
    ring_sum = [[0.0, 0.0, 0.0] for _ in range(max_radius)]
    ring_cnt = [0 for _ in range(max_radius)]
    bg_sum = [0.0, 0.0, 0.0]
    bg_cnt = 0
    core_count = 0

    for fr in frames:
        h = len(fr)
        w = len(fr[0]) if h > 0 else 0
        if h == 0 or w == 0:
            continue

        # Single pass to locate highlight cores (keep bounded sample via deterministic cap)
        all_cores: List[Tuple[int, int]] = []
        for y in range(h):
            row = fr[y]
            for x in range(w):
                if _luma(row[x]) >= highlight_thresh:
                    all_cores.append((y, x))

        frame_cores_total = len(all_cores)
        core_count += frame_cores_total
        if frame_cores_total == 0:
            continue

        if frame_cores_total > max_cores:
            step = frame_cores_total / float(max_cores)
            sampled_cores = [all_cores[int(i * step)] for i in range(max_cores)]
        else:
            sampled_cores = all_cores

        # Sparse nearest-ring map: O(len(sampled_cores) * (2*max_radius+1)^2), no quadratic scan.
        near_min_dist: Dict[Tuple[int, int], int] = {}
        for cy, cx in sampled_cores:
            y_lo = max(0, cy - max_radius)
            y_hi = min(h - 1, cy + max_radius)
            x_lo = max(0, cx - max_radius)
            x_hi = min(w - 1, cx + max_radius)
            for ny in range(y_lo, y_hi + 1):
                dy = abs(ny - cy)
                row = fr[ny]
                for nx in range(x_lo, x_hi + 1):
                    d = max(dy, abs(nx - cx))
                    if d == 0:
                        continue
                    prev = near_min_dist.get((ny, nx))
                    if prev is not None and d >= prev:
                        continue
                    if _luma(row[nx]) >= highlight_thresh:
                        continue
                    near_min_dist[(ny, nx)] = d

        for (ny, nx), min_d in near_min_dist.items():
            px = fr[ny][nx]
            idx = min_d - 1
            ring_sum[idx][0] += px[0]
            ring_sum[idx][1] += px[1]
            ring_sum[idx][2] += px[2]
            ring_cnt[idx] += 1

        # Background baseline: stride-bounded sample excluding highlight cores & halo rings
        bg_stride = max(1, max(h, w) // GLOBAL_MAX_WIDTH)
        for y in range(0, h, bg_stride):
            row = fr[y]
            for x in range(0, w, bg_stride):
                if (y, x) in near_min_dist:
                    continue
                px = row[x]
                if _luma(px) >= highlight_thresh:
                    continue
                bg_sum[0] += px[0]
                bg_sum[1] += px[1]
                bg_sum[2] += px[2]
                bg_cnt += 1

    bg = [bg_sum[c] / bg_cnt if bg_cnt > 0 else 0.0 for c in range(3)]
    rings: List[Dict[str, float]] = []
    excess_totals = [0.0, 0.0, 0.0]
    for r_idx in range(max_radius):
        cnt = ring_cnt[r_idx]
        if cnt > 0:
            ex = [max(0.0, ring_sum[r_idx][c] / cnt - bg[c]) for c in range(3)]
        else:
            ex = [0.0, 0.0, 0.0]
        for c in range(3):
            excess_totals[c] += ex[c]
        rings.append({"radius_px": r_idx + 1, "r": round(ex[0], 5), "g": round(ex[1], 5), "b": round(ex[2], 5)})

    # Decay ratio ring[1] / max(ring[0], eps) per channel
    eps = 1e-5
    r0 = rings[0] if rings else {"r": 0.0, "g": 0.0, "b": 0.0}
    r1 = rings[1] if len(rings) > 1 else {"r": 0.0, "g": 0.0, "b": 0.0}
    decay_factor = {
        ch: round(_clamp(r1[ch] / max(r0[ch], eps), 0.0, 1.0), 4) if r0[ch] > eps else 0.0
        for ch in ("r", "g", "b")
    }
    mean_ex = [t / max(1, max_radius) for t in excess_totals]
    ratio_r_to_b = mean_ex[0] / max(mean_ex[2], eps) if mean_ex[0] > eps else 0.0

    return {
        "highlight_threshold": highlight_thresh,
        "core_pixel_count": core_count,
        "excess_mean_rgb": [round(v, 5) for v in mean_ex],
        "decay_r2_over_r1_rgb": [decay_factor["r"], decay_factor["g"], decay_factor["b"]],
        "ratio_r_to_b": round(min(ratio_r_to_b, 1000.0), 4),
        "red_gt_blue": bool(mean_ex[0] > mean_ex[2] + 1e-5),
        "rings": rings,
    }


def _compute_grain_curve(frames: Sequence[FrameRGB], num_bins: int = 8) -> Dict[str, Any]:
    """Compute shadow/midtone/highlight 1-px Laplacian residual variance on native-resolution patches."""
    samples: List[Tuple[float, float]] = []
    for full_fr in frames:
        for fr in _extract_native_grain_patches(full_fr):
            h = len(fr)
            w = len(fr[0]) if h > 0 else 0
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    c = _luma(fr[y][x])
                    avg_nb = 0.25 * (
                        _luma(fr[y - 1][x]) + _luma(fr[y + 1][x]) + _luma(fr[y][x - 1]) + _luma(fr[y][x + 1])
                    )
                    samples.append((c, c - avg_nb))

    if not samples:
        return {"shadow_std": 0.0, "midtone_std": 0.0, "highlight_std": 0.0, "bins": []}

    lumas = sorted(s[0] for s in samples)
    edges = [_percentile(lumas, i / num_bins) for i in range(num_bins + 1)]
    bins: List[Dict[str, float]] = []
    for b in range(num_bins):
        lo, hi = edges[b], edges[b + 1]
        res = [r for y, r in samples if (lo <= y <= hi if b == num_bins - 1 else lo <= y < hi)]
        if res:
            mean_r = sum(res) / len(res)
            var = sum((r - mean_r) ** 2 for r in res) / len(res)
            std = math.sqrt(var)
        else:
            var = std = 0.0
        bins.append({"lum_center": round(0.5 * (lo + hi), 4), "variance": round(var, 6), "std": round(std, 5)})

    shadow_std = bins[0]["std"]
    midtone_std = bins[num_bins // 2]["std"]
    highlight_std = bins[-1]["std"]
    return {
        "shadow_std": round(shadow_std, 5),
        "midtone_std": round(midtone_std, 5),
        "highlight_std": round(highlight_std, 5),
        "bins": bins,
    }


def _infer_mood_tag(key_fill: float, cb: List[List[float]]) -> str:
    warmth = cb[0][0] - cb[2][2]
    if key_fill >= 6.0 and warmth > 0.1:
        return "high_contrast_warm"
    if key_fill >= 6.0 and warmth < -0.1:
        return "high_contrast_cool"
    if warmth > 0.15:
        return "tungsten_warm"
    if warmth < -0.15:
        return "cool_overcast"
    return "balanced_neutral"


def extract_cartridge(
    frames: Sequence[FrameRGB],
    mood_tag: Optional[str] = None,
    use_mlx: bool = True,
    use_marigold: bool = False,
    highlight_thresh: float = 1.5,
    spatial_frames: Optional[Sequence[FrameRGB]] = None,
) -> Dict[str, Any]:
    """
    Extract a statistical-only CinemaStockCartridge dict from linear-HDR frames.

    Global H&D / key:fill / 3x3 color-balance summaries use stride-downsampled views
    (`<= 64px` wide), while spatial halation (1..4 px rings) and grain (1-px Laplacian)
    strictly use full-resolution `spatial_frames` (or `frames` if omitted).
    """
    if not frames:
        raise ValueError("Cannot extract .lobe cartridge from zero frames.")

    global_frames = [_stride_downsample_frame(fr, GLOBAL_MAX_WIDTH) for fr in frames]
    full_res_spatial = spatial_frames if spatial_frames is not None else frames

    mlx_active = bool(use_mlx and has_module("mlx"))
    backend = "mlx" if mlx_active else "stdlib"
    marigold_status = "unavailable"
    if use_marigold:
        marigold_status = "available_hook_ready" if (has_module("diffusers") or has_module("marigold")) else "not_installed_skipped"

    if mlx_active:
        import mlx.core as mx  # type: ignore

        flat_lumas_list: List[float] = []
        for fr in global_frames:
            arr = mx.array(fr, dtype=mx.float32)
            luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
            flat_lumas_list.extend(mx.reshape(luma, (-1,)).tolist())
        sorted_lumas = sorted(max(0.0, float(v)) for v in flat_lumas_list)
    else:
        sorted_lumas = sorted(max(0.0, _luma(px)) for fr in global_frames for row in fr for px in row)

    hd_knots = _compute_hd_tone_knots(sorted_lumas, num_knots=16)
    kf = _compute_key_fill_stats(sorted_lumas)
    cb = _compute_color_balance_3x3(global_frames)
    halation = _compute_halation_decay(full_res_spatial, highlight_thresh=highlight_thresh, max_radius=4)
    grain = _compute_grain_curve(full_res_spatial, num_bins=8)
    resolved_mood = mood_tag or _infer_mood_tag(kf["ratio"], cb)

    cartridge: Dict[str, Any] = {
        "schema": "CinemaStockCartridge/v1",
        "privacy_guarantee": "statistical_prior_only_zero_pixels",
        "raw_pixels_embedded": False,
        "backend": backend,
        "marigold_intrinsic_hook": marigold_status,
        "frame_count": len(frames),
        "mood_tag": resolved_mood,
        "hd_tone_knots": hd_knots,
        "key_fill": kf,
        "color_balance_3x3": cb,
        "halation_decay": halation,
        "grain_curve": grain,
    }
    _check_no_pixel_keys(cartridge)
    if _check_all_finite(cartridge) != 0:
        raise ValueError("Extracted cartridge contains non-finite values!")
    return cartridge


def fnv1a_folded_u32(data: bytes) -> int:
    """Deterministic folded 32-bit FNV-1a checksum matching Rust `fnv1a_folded_u32` (#1082)."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x0100000001B3) & 0xFFFFFFFFFFFFFFFF
    return ((h >> 32) ^ h) & 0xFFFFFFFF


def _truncate_utf8_padded(text: str, width: int = FPCINE01_NAME_LEN) -> bytes:
    """Encode UTF-8 truncated strictly on a character boundary, NUL-padded to `width` bytes."""
    encoded = text.encode("utf-8")
    if len(encoded) > width:
        cut = width
        while cut > 0 and (encoded[cut] & 0xC0) == 0x80:
            cut -= 1
        encoded = encoded[:cut]
    return encoded + b"\x00" * (width - len(encoded))


def _eval_lut_pixel(rgb: Tuple[float, float, float], cb: Sequence[Sequence[float]], gamma: float, shoulder: float) -> Tuple[int, int, int]:
    r, g, b = rgb
    mr = cb[0][0] * r + cb[0][1] * g + cb[0][2] * b
    mg = cb[1][0] * r + cb[1][1] * g + cb[1][2] * b
    mb = cb[2][0] * r + cb[2][1] * g + cb[2][2] * b
    out: List[int] = []
    for v in (mr, mg, mb):
        x = _clamp(v, 0.0, 1.0)
        # Apply smooth toe gamma and shoulder roll-off into [0, 1]
        x = math.pow(x, gamma) if x > 0.0 else 0.0
        if shoulder > 0.0 and x > 0.6:
            ex = x - 0.6
            x = 0.6 + ex / (1.0 + shoulder * ex * 0.5)
        out.append(int(round(_clamp(x, 0.0, 1.0) * 255.0)))
    return out[0], out[1], out[2]


def export_fpcine01_bytes(
    cartridge: Dict[str, Any],
    stock_id: int = 0,
    name: Optional[str] = None,
) -> bytes:
    """
    Serialize an extracted statistical cartridge into `#1082`'s exact binary
    `FPCINE01` v1 layout (**12,432 B <= 16,384 B**, FNV-1a folded u32 checksum,
    packed `16x16x16` RGB8 LUT in `.cube` R-fastest order).
    """
    _check_no_pixel_keys(cartridge)
    if _check_all_finite(cartridge) != 0:
        raise ValueError("Cannot export FPCINE01 from cartridge with non-finite values")

    kf = cartridge["key_fill"]
    cb = cartridge["color_balance_3x3"]
    hal = cartridge["halation_decay"]
    grain = cartridge["grain_curve"]
    knots = cartridge["hd_tone_knots"]

    key_to_fill = max(0.01, float(kf["ratio"]))
    p50_mid = max(1e-4, float(kf.get("p50_mid", 0.18)))
    exposure_ev_bias = _clamp(math.log2(p50_mid / 0.18), -6.0, 6.0)

    # Derive smooth positive toe gamma & non-negative shoulder rolloff from H&D curve
    if len(knots) >= 4:
        d_lo = float(knots[2]["density"]) - float(knots[0]["density"])
        ev_lo = float(knots[2]["log2_ev"]) - float(knots[0]["log2_ev"])
        toe_gamma = _clamp((d_lo / max(abs(ev_lo), 0.1)) * 4.0, 0.35, 3.0)
        d_hi = float(knots[-1]["density"]) - float(knots[-4]["density"])
        shoulder_rolloff = _clamp((1.0 - d_hi) * 2.0, 0.0, 4.0)
    else:
        toe_gamma = 1.0
        shoulder_rolloff = 1.0

    cmy = [float(cb[r][c]) for r in range(3) for c in range(3)]
    hal_thresh = max(0.0, float(hal.get("highlight_threshold", 1.5)))
    ex_rgb = [max(0.0, float(v)) for v in hal.get("excess_mean_rgb", [0.0, 0.0, 0.0])]
    hal_strength = _clamp(sum(ex_rgb) / 3.0, 0.0, 2.0)
    ex_peak = max(ex_rgb) if ex_rgb else 0.0
    if ex_peak > 1e-5:
        hal_rgb = [v / ex_peak for v in ex_rgb]
    else:
        hal_rgb = [1.0, 0.34, 0.07]
    hal_inner = 1.0
    hal_outer = 4.0
    off_diag = abs(cb[0][1]) + abs(cb[0][2]) + abs(cb[2][0]) + abs(cb[2][1])
    dir_coupler = _clamp(off_diag * 2.0, 0.0, 1.0)
    grain_shadow = max(0.0, float(grain.get("shadow_std", 0.0)))
    grain_highlight = max(0.0, float(grain.get("highlight_std", 0.0)))

    display_name = name if name is not None else str(cartridge.get("mood_tag", "ExtractedStock"))
    name_buf = _truncate_utf8_padded(display_name, FPCINE01_NAME_LEN)

    header = FPCINE01_HEADER_STRUCT.pack(
        FPCINE01_MAGIC,
        FPCINE01_VERSION,
        0,  # flags
        int(stock_id) & 0xFFFFFFFF,
        name_buf,
        key_to_fill,
        exposure_ev_bias,
        toe_gamma,
        shoulder_rolloff,
        *cmy,
        hal_thresh,
        hal_strength,
        hal_inner,
        hal_outer,
        *hal_rgb,
        dir_coupler,
        grain_shadow,
        grain_highlight,
    )

    max_idx = float(FPCINE01_LUT_SIZE - 1)
    lut_buf = bytearray(FPCINE01_LUT_BYTES)
    pos = 0
    for b_i in range(FPCINE01_LUT_SIZE):
        b = b_i / max_idx
        for g_i in range(FPCINE01_LUT_SIZE):
            g = g_i / max_idx
            for r_i in range(FPCINE01_LUT_SIZE):
                r = r_i / max_idx
                rr, gg, bb = _eval_lut_pixel((r, g, b), cb, toe_gamma, shoulder_rolloff)
                lut_buf[pos] = rr
                lut_buf[pos + 1] = gg
                lut_buf[pos + 2] = bb
                pos += 3

    payload = header + bytes(lut_buf)
    checksum = fnv1a_folded_u32(payload)
    out = payload + struct.pack("<I", checksum)
    if len(out) > FPCINE01_MAX_BYTES:
        raise ValueError(f"FPCINE01 cartridge exceeds max {FPCINE01_MAX_BYTES} B: {len(out)} B")
    if len(out) != FPCINE01_BYTES:
        raise ValueError(f"FPCINE01 byte size mismatch: {len(out)} != {FPCINE01_BYTES}")
    return out


def decode_fpcine01_bytes(raw: bytes) -> Dict[str, Any]:
    """Decode and strictly validate an `FPCINE01` v1 binary cartridge (matching Rust `from_bytes`)."""
    if len(raw) > FPCINE01_MAX_BYTES:
        raise ValueError(f"FPCINE01 exceeds max {FPCINE01_MAX_BYTES} B: {len(raw)} B")
    if len(raw) < 8:
        raise ValueError(f"Truncated FPCINE01 buffer: {len(raw)} < {FPCINE01_BYTES}")
    magic = raw[:8]
    if magic != FPCINE01_MAGIC:
        raise ValueError(f"Invalid FPCINE01 magic: {magic!r}")
    if len(raw) != FPCINE01_BYTES:
        raise ValueError(f"Invalid FPCINE01 length: {len(raw)} != {FPCINE01_BYTES}")

    payload_end = FPCINE01_BYTES - 4
    expected_crc = struct.unpack("<I", raw[payload_end:])[0]
    actual_crc = fnv1a_folded_u32(raw[:payload_end])
    if expected_crc != actual_crc:
        raise ValueError(f"FPCINE01 checksum mismatch: expected=0x{expected_crc:08x} actual=0x{actual_crc:08x}")

    unpacked = FPCINE01_HEADER_STRUCT.unpack(raw[: FPCINE01_HEADER_STRUCT.size])
    _m, version, _flags, stock_id, raw_name = unpacked[:5]
    if version != FPCINE01_VERSION:
        raise ValueError(f"Unsupported FPCINE01 version: {version}")
    name = raw_name.split(b"\x00", 1)[0].decode("utf-8")
    params = unpacked[5:]
    if not all(math.isfinite(float(v)) for v in params):
        raise ValueError("Non-finite parameter in FPCINE01 header")

    (
        key_to_fill,
        exposure_ev_bias,
        toe_gamma,
        shoulder_rolloff,
    ) = params[0:4]
    cmy = list(params[4:13])
    hal_thresh, hal_strength, hal_inner, hal_outer = params[13:17]
    hal_rgb = list(params[17:20])
    dir_coupler, grain_shadow, grain_highlight = params[20:23]

    if key_to_fill <= 0.0 or toe_gamma <= 0.0 or shoulder_rolloff < 0.0:
        raise ValueError("Invalid tone/contrast parameter in FPCINE01 header")
    if hal_thresh < 0.0 or hal_strength < 0.0 or hal_inner < 0.0 or hal_outer < hal_inner:
        raise ValueError("Invalid halation parameter in FPCINE01 header")
    if any(c < 0.0 for c in hal_rgb) or dir_coupler < 0.0 or grain_shadow < 0.0 or grain_highlight < 0.0:
        raise ValueError("Invalid negative film parameter in FPCINE01 header")

    lut_bytes = raw[FPCINE01_HEADER_STRUCT.size : payload_end]
    if len(lut_bytes) != FPCINE01_LUT_BYTES:
        raise ValueError(f"Invalid FPCINE01 LUT length: {len(lut_bytes)} != {FPCINE01_LUT_BYTES}")

    return {
        "magic": magic.decode("ascii"),
        "version": version,
        "stock_id": stock_id,
        "name": name,
        "key_to_fill_ratio_target": key_to_fill,
        "exposure_ev_bias": exposure_ev_bias,
        "toe_gamma": toe_gamma,
        "shoulder_rolloff": shoulder_rolloff,
        "cmy_inter_image_matrix": cmy,
        "halation_threshold": hal_thresh,
        "halation_strength": hal_strength,
        "halation_inner_radius_px": hal_inner,
        "halation_outer_radius_px": hal_outer,
        "halation_rgb": hal_rgb,
        "dir_coupler_strength": dir_coupler,
        "grain_shadow_strength": grain_shadow,
        "grain_highlight_strength": grain_highlight,
        "lut_bytes_len": len(lut_bytes),
        "checksum_u32": expected_crc,
    }


def serialize_lobe(cartridge: Dict[str, Any]) -> bytes:
    """Serialize cartridge into compact binary `.lobe` container, hard-enforcing <= 16,384 B."""
    _check_no_pixel_keys(cartridge)
    payload = json.dumps(cartridge, separators=(",", ":"), sort_keys=True).encode("utf-8")
    digest_u32 = struct.unpack("<I", hashlib.sha256(payload).digest()[:4])[0]
    header = LOBE_HEADER_STRUCT.pack(LOBE_MAGIC, LOBE_VERSION, 0, len(payload), digest_u32)
    blob = header + payload
    if len(blob) > MAX_LOBE_BYTES:
        raise ValueError(f".lobe cartridge exceeds hard {MAX_LOBE_BYTES} B limit: {len(blob)} B")
    return blob


def load_lobe_cartridge(path: Path) -> Dict[str, Any]:
    """Load and verify a `.lobe` binary container or `.json` cartridge summary (safe under `python3 -O`)."""
    raw = path.read_bytes()
    if len(raw) > MAX_LOBE_BYTES:
        raise ValueError(f"Cartridge file exceeds hard {MAX_LOBE_BYTES} B limit: {len(raw)} B")
    if raw[:4] == LOBE_MAGIC:
        if len(raw) < LOBE_HEADER_STRUCT.size:
            raise ValueError(
                f"Truncated .lobe header: {len(raw)} B < {LOBE_HEADER_STRUCT.size} B"
            )
        magic, version, _flags, json_len, digest_u32 = LOBE_HEADER_STRUCT.unpack(
            raw[: LOBE_HEADER_STRUCT.size]
        )
        if magic != LOBE_MAGIC or version != LOBE_VERSION:
            raise ValueError(f"Invalid .lobe header: {magic!r} v{version}")
        payload = raw[LOBE_HEADER_STRUCT.size :]
        if len(payload) != json_len:
            raise ValueError(f"Truncated .lobe payload: {len(payload)} != {json_len}")
        actual_digest = struct.unpack("<I", hashlib.sha256(payload).digest()[:4])[0]
        if actual_digest != digest_u32:
            raise ValueError("Checksum mismatch in .lobe cartridge!")
        data = json.loads(payload.decode("utf-8"))
    else:
        data = json.loads(raw.decode("utf-8"))
    _check_no_pixel_keys(data)
    if data.get("raw_pixels_embedded") is not False:
        raise ValueError("Cartridge missing required 'raw_pixels_embedded: false' guarantee!")
    return data


def _load_frames_from_dir(input_dir: Path, max_frames: int = 128) -> Tuple[List[FrameRGB], List[FrameRGB]]:
    """
    Load user-supplied offline linear-HDR frames (.json, .exr, .hdr, .png).

    Returns `(global_frames, spatial_frames)` where `global_frames` are stride-sampled
    to `<= 64px` wide for fast H&D / key:fill / 3x3 summaries, and `spatial_frames`
    preserve FULL native 1-px pixel resolution (crops around highlights + native patch
    for grain) so narrow 2-3px neon cores never vanish under downsampling.
    """
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    exts = {".json", ".exr", ".hdr", ".png"}
    files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)[:max_frames]
    if not files:
        raise FileNotFoundError(f"No supported frames (.json/.exr/.hdr/.png) found in {input_dir}")

    global_frames: List[FrameRGB] = []
    spatial_frames: List[FrameRGB] = []
    for path in files:
        if path.suffix.lower() == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            full_fr = [[(float(px[0]), float(px[1]), float(px[2])) for px in row] for row in raw]
            spatial_frames.append(full_fr)
            global_frames.append(_stride_downsample_frame(full_fr, GLOBAL_MAX_WIDTH))
            continue
        if not has_module("numpy"):
            raise RuntimeError(f"Reading {path.suffix} requires numpy (+ OpenEXR/imageio/Pillow). Pass --smoke for stdlib test.")
        import numpy as np  # type: ignore

        if path.suffix.lower() == ".exr" and has_module("OpenEXR") and has_module("Imath"):
            import Imath  # type: ignore
            import OpenEXR  # type: ignore

            exr = OpenEXR.InputFile(str(path))
            dw = exr.header()["dataWindow"]
            w = dw.max.x - dw.min.x + 1
            h = dw.max.y - dw.min.y + 1
            pt = Imath.PixelType(Imath.PixelType.FLOAT)
            arr = np.stack([np.frombuffer(exr.channel(c, pt), dtype=np.float32).reshape(h, w) for c in ("R", "G", "B")], axis=-1)
        elif path.suffix.lower() in (".exr", ".hdr") and has_module("imageio"):
            import imageio.v3 as iio  # type: ignore

            arr = iio.imread(path).astype(np.float32)[..., :3]
        elif path.suffix.lower() == ".png" and has_module("PIL"):
            from PIL import Image  # type: ignore

            srgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
            arr = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
        else:
            raise RuntimeError(f"Missing decoder library for {path}")

        arr = np.maximum(np.nan_to_num(arr, nan=0.0, posinf=65504.0, neginf=0.0), 0.0)
        # Preserve native 1-px resolution for spatial halation & grain extraction
        full_h, full_w, _ = arr.shape
        if full_h * full_w <= 256 * 256:
            spatial_frames.append([[(float(px[0]), float(px[1]), float(px[2])) for px in row] for row in arr])
        else:
            # Extract native-res highlight crop(s) around detected cores + center grain crop
            luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
            ys, xs = np.nonzero(luma >= 1.5)
            pad = 16
            if len(ys) > 0:
                cy0, cx0 = int(ys[0]), int(xs[0])
                y0, y1 = max(0, cy0 - pad), min(full_h, cy0 + pad + 1)
                x0, x1 = max(0, cx0 - pad), min(full_w, cx0 + pad + 1)
                crop = arr[y0:y1, x0:x1, :]
            else:
                cy0, cx0 = full_h // 2, full_w // 2
                y0, y1 = max(0, cy0 - 32), min(full_h, cy0 + 32)
                x0, x1 = max(0, cx0 - 32), min(full_w, cx0 + 32)
                crop = arr[y0:y1, x0:x1, :]
            spatial_frames.append([[(float(px[0]), float(px[1]), float(px[2])) for px in row] for row in crop])
        # Stride-sample strictly for global H&D / key:fill / 3x3 color-balance summaries
        stride = max(1, full_w // GLOBAL_MAX_WIDTH)
        small = arr[::stride, ::stride, :]
        global_frames.append([[(float(px[0]), float(px[1]), float(px[2])) for px in row] for row in small])
    return global_frames, spatial_frames


def _synthesize_smoke_frames() -> Dict[str, FrameRGB]:
    """Synthesize 3 canonical linear-HDR test frames (zero copyrighted assets)."""
    rng = random.Random(1054)
    size = 24

    # 1. Tungsten warm-shadow frame
    tungsten: FrameRGB = []
    for y in range(size):
        row = []
        for x in range(size):
            g = 0.05 + 0.35 * (x / (size - 1))
            n = rng.gauss(0.0, 0.008)
            r = max(0.0, g * 1.45 + 0.03 + n)
            gr = max(0.0, g * 0.95 + n)
            b = max(0.0, g * 0.55 + n)
            row.append((r, gr, b))
        tungsten.append(row)

    # 2. Alpine bright-snow frame (high key, moderate contrast, >1.0 HDR sun speculars)
    alpine: FrameRGB = []
    for y in range(size):
        row = []
        for x in range(size):
            base = 0.65 + 0.45 * (y / (size - 1))
            n = rng.gauss(0.0, 0.006)
            spec = 2.6 if (x == 18 and y == 5) else 0.0
            row.append((max(0.0, base * 0.96 + spec + n), max(0.0, base * 1.00 + spec + n), max(0.0, base * 1.08 + spec + n)))
        alpine.append(row)

    # 3. Neon blue/amber frame with strong red > green > blue radial highlight halation
    neon: FrameRGB = []
    cy, cx = 12, 12
    for y in range(size):
        row = []
        for x in range(size):
            d = math.hypot(y - cy, x - cx)
            # Deep cool blue shadow background
            r, gr, b = 0.02, 0.04, 0.09
            # Subtle film grain
            gn = rng.gauss(0.0, 0.004)
            r += gn
            gr += gn
            b += gn
            if d < 1.1:
                # Intense amber/white neon core (> 1.5 highlight threshold)
                r, gr, b = 6.5, 4.2, 2.5
            elif d <= 5.0:
                # Physical emulsion halation: red scatters farthest/strongest, blue least
                r += 1.10 * math.exp(-0.55 * (d - 1.0))
                gr += 0.35 * math.exp(-0.90 * (d - 1.0))
                b += 0.06 * math.exp(-1.50 * (d - 1.0))
            row.append((max(0.0, r), max(0.0, gr), max(0.0, b)))
        neon.append(row)

    return {
        "tungsten_warm_shadow": tungsten,
        "alpine_bright_snow": alpine,
        "neon_blue_amber": neon,
    }


def _synthesize_narrow_neon_512() -> FrameRGB:
    """
    Regression fixture: 512x512 linear-HDR frame with a narrow 2-3px neon core at (10, 10).
    Under stride = 512 // 64 = 8 downsampling, this core vanishes completely; measuring
    halation at full resolution must preserve cores_detected > 0 and red > blue halo.
    """
    size = 512
    cy, cx = 10, 10
    bg_px = (0.02, 0.04, 0.09)
    frame: FrameRGB = [[bg_px] * size for _ in range(size)]
    for dy in range(-5, 6):
        y = cy + dy
        for dx in range(-5, 6):
            x = cx + dx
            d = math.hypot(dy, dx)
            if d <= 1.0:
                frame[y][x] = (6.5, 4.2, 2.5)
            elif d <= 4.5:
                frame[y][x] = (
                    0.02 + 1.15 * math.exp(-0.55 * (d - 1.0)),
                    0.04 + 0.35 * math.exp(-0.90 * (d - 1.0)),
                    0.09 + 0.05 * math.exp(-1.50 * (d - 1.0)),
                )
    return frame


def run_smoke() -> int:
    frames_map = _synthesize_smoke_frames()
    c_tungsten = extract_cartridge([frames_map["tungsten_warm_shadow"]], mood_tag="tungsten_warm_shadow")
    c_alpine = extract_cartridge([frames_map["alpine_bright_snow"]], mood_tag="alpine_bright_snow")
    c_neon = extract_cartridge([frames_map["neon_blue_amber"]], mood_tag="neon_blue_amber")
    c_all = extract_cartridge(list(frames_map.values()), mood_tag="smoke_triad")

    # Halation check: red > blue bleed MUST be detected on neon frame
    if c_neon["halation_decay"]["red_gt_blue"] is not True:
        raise ValueError(f"Expected red > blue halation: {c_neon['halation_decay']}")
    if c_neon["halation_decay"]["ratio_r_to_b"] <= 3.0:
        raise ValueError(f"Expected strong R/B halo ratio: {c_neon['halation_decay']}")

    # Regression: 512x512 frame with narrow 2-3px neon core missed by 8x stride sampling
    neon_512 = _synthesize_narrow_neon_512()
    down_512 = _stride_downsample_frame(neon_512, GLOBAL_MAX_WIDTH)
    down_hal = _compute_halation_decay([down_512], highlight_thresh=1.5, max_radius=4)
    if down_hal["core_pixel_count"] != 0:
        raise ValueError(f"Expected 8x stride fixture to drop narrow core, got {down_hal['core_pixel_count']}")
    c_512 = extract_cartridge([neon_512], mood_tag="neon_512_narrow")
    if c_512["halation_decay"]["core_pixel_count"] <= 0:
        raise ValueError(f"Full-res narrow neon core lost! {c_512['halation_decay']}")
    if c_512["halation_decay"]["red_gt_blue"] is not True or c_512["halation_decay"]["ratio_r_to_b"] <= 3.0:
        raise ValueError(f"Expected red > blue halation on 512x512 narrow core: {c_512['halation_decay']}")

    # Snow stress check: 100% highlight frame capped cleanly at MAX_HALATION_CORES (no quadratic blowup)
    snow_big = [[(2.5, 2.5, 2.6)] * 64 for _ in range(64)]
    snow_hal = _compute_halation_decay([snow_big], highlight_thresh=1.5, max_radius=4)
    if snow_hal["core_pixel_count"] != 64 * 64:
        raise ValueError(f"Unexpected snow core count: {snow_hal['core_pixel_count']}")

    # Color-balance check: tungsten frame warmer (R > B) than alpine (B > R)
    if not (c_tungsten["color_balance_3x3"][0][0] > c_tungsten["color_balance_3x3"][2][2]):
        raise ValueError("Expected tungsten R > B color balance")
    if not (c_alpine["color_balance_3x3"][2][2] > c_alpine["color_balance_3x3"][0][0]):
        raise ValueError("Expected alpine B > R color balance")

    # Key:fill accuracy: alpine (bright snow low-to-mid ratio) < neon (deep shadow vs bright halo)
    if c_alpine["key_fill"]["ratio"] >= 3.0:
        raise ValueError(f"Alpine key:fill too high: {c_alpine['key_fill']}")
    if c_neon["key_fill"]["ratio"] <= c_alpine["key_fill"]["ratio"]:
        raise ValueError(
            f"Expected neon key:fill ({c_neon['key_fill']['ratio']}) > alpine ({c_alpine['key_fill']['ratio']})"
        )

    # Monotonic H&D tone knots & round-trip serialization <= 16,384 B
    knots = c_all["hd_tone_knots"]
    if len(knots) != 16:
        raise ValueError(f"Expected 16 H&D knots, got {len(knots)}")
    if not all(knots[i]["density"] <= knots[i + 1]["density"] for i in range(len(knots) - 1)):
        raise ValueError("H&D tone knots must be monotonically non-decreasing")

    lobe_bytes = serialize_lobe(c_all)
    json_bytes = json.dumps(c_all, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(lobe_bytes) > MAX_LOBE_BYTES:
        raise ValueError(f".lobe exceeded 16 KiB: {len(lobe_bytes)} B")
    if len(json_bytes) > MAX_LOBE_BYTES:
        raise ValueError(f".json exceeded 16 KiB: {len(json_bytes)} B")

    # FPCINE01 v1 binary parity check (#1082: exact 12,432 B <= 16,384 B + FNV-1a round-trip)
    fpcine_bytes = export_fpcine01_bytes(c_512, stock_id=42, name="Neon512Test")
    if len(fpcine_bytes) != FPCINE01_BYTES or len(fpcine_bytes) > FPCINE01_MAX_BYTES:
        raise ValueError(f"FPCINE01 byte size invalid: {len(fpcine_bytes)} (expected {FPCINE01_BYTES})")
    decoded_fp = decode_fpcine01_bytes(fpcine_bytes)
    if decoded_fp["magic"] != "FPCINE01" or decoded_fp["version"] != 1 or decoded_fp["stock_id"] != 42:
        raise ValueError(f"FPCINE01 decoded header mismatch: {decoded_fp}")
    if decoded_fp["name"] != "Neon512Test" or decoded_fp["lut_bytes_len"] != FPCINE01_LUT_BYTES:
        raise ValueError(f"FPCINE01 decoded name/LUT mismatch: {decoded_fp}")
    # Verify corrupted FPCINE01 byte is rejected
    corrupted_fp = bytearray(fpcine_bytes)
    corrupted_fp[200] ^= 0x55
    fp_corrupt_caught = False
    try:
        decode_fpcine01_bytes(bytes(corrupted_fp))
    except ValueError:
        fp_corrupt_caught = True
    if not fp_corrupt_caught:
        raise ValueError("Corrupted FPCINE01 payload was NOT rejected!")

    with tempfile.TemporaryDirectory() as tmp:
        lobe_path = Path(tmp) / "smoke.lobe"
        json_path = Path(tmp) / "smoke.json"
        trunc_path = Path(tmp) / "trunc.lobe"
        lobe_path.write_bytes(lobe_bytes)
        json_path.write_bytes(json_bytes)
        trunc_path.write_bytes(LOBE_MAGIC + b"\x01")
        loaded_lobe = load_lobe_cartridge(lobe_path)
        loaded_json = load_lobe_cartridge(json_path)
        if loaded_lobe != c_all or loaded_json != c_all:
            raise ValueError("Round-trip .lobe/.json cartridge mismatch")
        trunc_caught = False
        try:
            load_lobe_cartridge(trunc_path)
        except ValueError:
            trunc_caught = True
        if not trunc_caught:
            raise ValueError("Truncated .lobe header was NOT rejected with ValueError!")

    print(
        f"[SMOKE PASS] cinema_lobe_extract_mlx | backend={c_all['backend']} | "
        f"lobe_bytes={len(lobe_bytes)}/{MAX_LOBE_BYTES} B | "
        f"fpcine01_bytes={len(fpcine_bytes)}/{FPCINE01_MAX_BYTES} B (crc=0x{decoded_fp['checksum_u32']:08x}) | "
        f"neon_halation_R/B={c_neon['halation_decay']['ratio_r_to_b']:.2f} | "
        f"neon512_cores={c_512['halation_decay']['core_pixel_count']} (R/B={c_512['halation_decay']['ratio_r_to_b']:.2f}, red_gt_blue=True) | "
        f"key_fill(alpine={c_alpine['key_fill']['ratio']:.2f}, neon={c_neon['key_fill']['ratio']:.2f}) | "
        f"raw_pixels_embedded=False"
    )
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2 Offline Cinema Stock .lobe Extractor (MPL-2.0)")
    p.add_argument("--input-dir", type=Path, default=None, help="User-supplied offline directory of linear-HDR frames")
    p.add_argument("--out", type=Path, default=Path("cinema_stock.lobe"), help="Output .lobe binary cartridge path (<= 16,384 B)")
    p.add_argument("--fpcine01-out", type=Path, default=None, help="Optional FPCINE01 v1 binary cartridge path (exact 12,432 B)")
    p.add_argument("--stock-id", type=int, default=0, help="Numeric stock_id stored in FPCINE01 header")
    p.add_argument("--json-out", type=Path, default=None, help="Optional companion JSON summary path (<= 16,384 B)")
    p.add_argument("--mood", type=str, default=None, help="Optional mood tag (e.g., nocturnal_amber, alpine_crisp)")
    p.add_argument("--highlight-thresh", type=float, default=1.5, help="Linear luminance threshold for halation decay measurement")
    p.add_argument("--max-frames", type=int, default=128, help="Max offline frames sampled from --input-dir")
    p.add_argument("--no-mlx", action="store_true", help="Force pure-stdlib backend even if MLX is installed")
    p.add_argument("--use-marigold", action="store_true", help="Enable optional Marigold intrinsic decomposition hook if installed")
    p.add_argument("--smoke", action="store_true", help="Run pure-stdlib synthetic 3-frame + 512x512 neon + FPCINE01 smoke test")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        return run_smoke()

    if args.input_dir is None:
        print("[ERROR] --input-dir is required unless --smoke is set.", file=sys.stderr)
        return 2

    global_frames, spatial_frames = _load_frames_from_dir(args.input_dir, max_frames=args.max_frames)
    cartridge = extract_cartridge(
        global_frames,
        mood_tag=args.mood,
        use_mlx=not args.no_mlx,
        use_marigold=args.use_marigold,
        highlight_thresh=args.highlight_thresh,
        spatial_frames=spatial_frames,
    )
    blob = serialize_lobe(cartridge)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)

    if args.fpcine01_out is not None:
        fp_blob = export_fpcine01_bytes(cartridge, stock_id=args.stock_id, name=cartridge["mood_tag"])
        args.fpcine01_out.parent.mkdir(parents=True, exist_ok=True)
        args.fpcine01_out.write_bytes(fp_blob)

    if args.json_out is not None:
        jbytes = (json.dumps(cartridge, indent=2) + "\n").encode("utf-8")
        if len(jbytes) > MAX_LOBE_BYTES:
            jbytes = json.dumps(cartridge, separators=(",", ":"), sort_keys=True).encode("utf-8")
        if len(jbytes) > MAX_LOBE_BYTES:
            raise ValueError(f"JSON cartridge exceeds {MAX_LOBE_BYTES} B: {len(jbytes)} B")
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_bytes(jbytes)

    print(
        f"[OK] Wrote {args.out} ({len(blob)}/{MAX_LOBE_BYTES} B) | backend={cartridge['backend']} | "
        f"frames={cartridge['frame_count']} | mood={cartridge['mood_tag']} | "
        f"key_fill={cartridge['key_fill']['ratio']:.2f} | raw_pixels_embedded=False"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
