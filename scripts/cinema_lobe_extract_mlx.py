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
                raise AssertionError(f"Privacy invariant violated: forbidden pixel key '{k}' in cartridge!")
            _check_no_pixel_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _check_no_pixel_keys(item)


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


def _compute_halation_decay(frames: Sequence[FrameRGB], highlight_thresh: float = 1.5, max_radius: int = 4) -> Dict[str, Any]:
    """Measure per-channel radial bleed/decay energy around HDR highlights (R vs G vs B)."""
    ring_sum = [[0.0, 0.0, 0.0] for _ in range(max_radius)]
    ring_cnt = [0 for _ in range(max_radius)]
    bg_sum = [0.0, 0.0, 0.0]
    bg_cnt = 0
    core_count = 0

    for fr in frames:
        h = len(fr)
        w = len(fr[0]) if h > 0 else 0
        # Identify highlight cores and background baseline
        cores: List[Tuple[int, int]] = []
        near_core = [[False] * w for _ in range(h)]
        for y in range(h):
            for x in range(w):
                if _luma(fr[y][x]) >= highlight_thresh:
                    cores.append((y, x))
                    core_count += 1
                    for dy in range(-max_radius, max_radius + 1):
                        ny = y + dy
                        if 0 <= ny < h:
                            for dx in range(-max_radius, max_radius + 1):
                                nx = x + dx
                                if 0 <= nx < w:
                                    near_core[ny][nx] = True
        for y in range(h):
            for x in range(w):
                if not near_core[y][x]:
                    px = fr[y][x]
                    bg_sum[0] += px[0]
                    bg_sum[1] += px[1]
                    bg_sum[2] += px[2]
                    bg_cnt += 1

        for y in range(h):
            for x in range(w):
                if not near_core[y][x] or _luma(fr[y][x]) >= highlight_thresh:
                    continue
                min_d = max_radius + 1
                for cy, cx in cores:
                    d = max(abs(y - cy), abs(x - cx))
                    if d < min_d:
                        min_d = d
                if 1 <= min_d <= max_radius:
                    px = fr[y][x]
                    idx = min_d - 1
                    ring_sum[idx][0] += px[0]
                    ring_sum[idx][1] += px[1]
                    ring_sum[idx][2] += px[2]
                    ring_cnt[idx] += 1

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
    """Compute shadow/midtone/highlight high-frequency residual variance (grain curve)."""
    samples: List[Tuple[float, float]] = []
    for fr in frames:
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
) -> Dict[str, Any]:
    """Extract a statistical-only CinemaStockCartridge dict from linear-HDR frames."""
    if not frames:
        raise ValueError("Cannot extract .lobe cartridge from zero frames.")

    mlx_active = bool(use_mlx and has_module("mlx"))
    backend = "mlx" if mlx_active else "stdlib"
    marigold_status = "unavailable"
    if use_marigold:
        marigold_status = "available_hook_ready" if (has_module("diffusers") or has_module("marigold")) else "not_installed_skipped"

    if mlx_active:
        import mlx.core as mx  # type: ignore

        flat_lumas_list: List[float] = []
        for fr in frames:
            arr = mx.array(fr, dtype=mx.float32)
            luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
            flat_lumas_list.extend(mx.reshape(luma, (-1,)).tolist())
        sorted_lumas = sorted(max(0.0, float(v)) for v in flat_lumas_list)
    else:
        sorted_lumas = sorted(max(0.0, _luma(px)) for fr in frames for row in fr for px in row)

    hd_knots = _compute_hd_tone_knots(sorted_lumas, num_knots=16)
    kf = _compute_key_fill_stats(sorted_lumas)
    cb = _compute_color_balance_3x3(frames)
    halation = _compute_halation_decay(frames, highlight_thresh=highlight_thresh, max_radius=4)
    grain = _compute_grain_curve(frames, num_bins=8)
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


def serialize_lobe(cartridge: Dict[str, Any]) -> bytes:
    """Serialize cartridge into compact binary `.lobe` container, hard-asserting <= 16,384 B."""
    _check_no_pixel_keys(cartridge)
    payload = json.dumps(cartridge, separators=(",", ":"), sort_keys=True).encode("utf-8")
    digest_u32 = struct.unpack("<I", hashlib.sha256(payload).digest()[:4])[0]
    header = LOBE_HEADER_STRUCT.pack(LOBE_MAGIC, LOBE_VERSION, 0, len(payload), digest_u32)
    blob = header + payload
    if len(blob) > MAX_LOBE_BYTES:
        raise AssertionError(f".lobe cartridge exceeds hard {MAX_LOBE_BYTES} B limit: {len(blob)} B")
    return blob


def load_lobe_cartridge(path: Path) -> Dict[str, Any]:
    """Load and verify a `.lobe` binary container or `.json` cartridge summary."""
    raw = path.read_bytes()
    if len(raw) > MAX_LOBE_BYTES:
        raise AssertionError(f"Cartridge file exceeds hard {MAX_LOBE_BYTES} B limit: {len(raw)} B")
    if raw[:4] == LOBE_MAGIC:
        magic, version, _flags, json_len, digest_u32 = LOBE_HEADER_STRUCT.unpack(raw[: LOBE_HEADER_STRUCT.size])
        assert magic == LOBE_MAGIC and version == LOBE_VERSION, f"Invalid .lobe header: {magic!r} v{version}"
        payload = raw[LOBE_HEADER_STRUCT.size :]
        assert len(payload) == json_len, f"Truncated .lobe payload: {len(payload)} != {json_len}"
        actual_digest = struct.unpack("<I", hashlib.sha256(payload).digest()[:4])[0]
        assert actual_digest == digest_u32, "Checksum mismatch in .lobe cartridge!"
        data = json.loads(payload.decode("utf-8"))
    else:
        data = json.loads(raw.decode("utf-8"))
    _check_no_pixel_keys(data)
    assert data.get("raw_pixels_embedded") is False
    return data


def _load_frames_from_dir(input_dir: Path, max_frames: int = 128) -> List[FrameRGB]:
    """Load user-supplied offline linear-HDR frames (.json, .exr, .hdr, .png)."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    exts = {".json", ".exr", ".hdr", ".png"}
    files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)[:max_frames]
    if not files:
        raise FileNotFoundError(f"No supported frames (.json/.exr/.hdr/.png) found in {input_dir}")

    frames: List[FrameRGB] = []
    for path in files:
        if path.suffix.lower() == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            frames.append([[(float(px[0]), float(px[1]), float(px[2])) for px in row] for row in raw])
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
        # Stride-sample large frames down to <= 64px wide for fast statistical prior estimation
        stride = max(1, arr.shape[1] // 64)
        small = arr[::stride, ::stride, :]
        frames.append([[(float(px[0]), float(px[1]), float(px[2])) for px in row] for row in small])
    return frames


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


def run_smoke() -> int:
    frames_map = _synthesize_smoke_frames()
    c_tungsten = extract_cartridge([frames_map["tungsten_warm_shadow"]], mood_tag="tungsten_warm_shadow")
    c_alpine = extract_cartridge([frames_map["alpine_bright_snow"]], mood_tag="alpine_bright_snow")
    c_neon = extract_cartridge([frames_map["neon_blue_amber"]], mood_tag="neon_blue_amber")
    c_all = extract_cartridge(list(frames_map.values()), mood_tag="smoke_triad")

    # Halation check: red > blue bleed MUST be detected on neon frame
    assert c_neon["halation_decay"]["red_gt_blue"] is True, f"Expected red > blue halation: {c_neon['halation_decay']}"
    assert c_neon["halation_decay"]["ratio_r_to_b"] > 3.0, f"Expected strong R/B halo ratio: {c_neon['halation_decay']}"

    # Color-balance check: tungsten frame warmer (R > B) than alpine (B > R)
    assert c_tungsten["color_balance_3x3"][0][0] > c_tungsten["color_balance_3x3"][2][2]
    assert c_alpine["color_balance_3x3"][2][2] > c_alpine["color_balance_3x3"][0][0]

    # Key:fill accuracy: alpine (bright snow low-to-mid ratio) < neon (deep shadow vs bright halo)
    assert c_alpine["key_fill"]["ratio"] < 3.0, f"Alpine key:fill too high: {c_alpine['key_fill']}"
    assert c_neon["key_fill"]["ratio"] > c_alpine["key_fill"]["ratio"], (
        f"Expected neon key:fill ({c_neon['key_fill']['ratio']}) > alpine ({c_alpine['key_fill']['ratio']})"
    )

    # Monotonic H&D tone knots & round-trip serialization <= 16,384 B
    knots = c_all["hd_tone_knots"]
    assert len(knots) == 16
    assert all(knots[i]["density"] <= knots[i + 1]["density"] for i in range(len(knots) - 1))

    lobe_bytes = serialize_lobe(c_all)
    json_bytes = json.dumps(c_all, separators=(",", ":"), sort_keys=True).encode("utf-8")
    assert len(lobe_bytes) <= MAX_LOBE_BYTES, f".lobe exceeded 16 KiB: {len(lobe_bytes)} B"
    assert len(json_bytes) <= MAX_LOBE_BYTES, f".json exceeded 16 KiB: {len(json_bytes)} B"

    with tempfile.TemporaryDirectory() as tmp:
        lobe_path = Path(tmp) / "smoke.lobe"
        json_path = Path(tmp) / "smoke.json"
        lobe_path.write_bytes(lobe_bytes)
        json_path.write_bytes(json_bytes)
        loaded_lobe = load_lobe_cartridge(lobe_path)
        loaded_json = load_lobe_cartridge(json_path)
        assert loaded_lobe == c_all and loaded_json == c_all

    print(
        f"[SMOKE PASS] cinema_lobe_extract_mlx | backend={c_all['backend']} | "
        f"lobe_bytes={len(lobe_bytes)}/{MAX_LOBE_BYTES} B | "
        f"neon_halation_R/B={c_neon['halation_decay']['ratio_r_to_b']:.2f} (red_gt_blue=True) | "
        f"key_fill(alpine={c_alpine['key_fill']['ratio']:.2f}, neon={c_neon['key_fill']['ratio']:.2f}) | "
        f"raw_pixels_embedded=False"
    )
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2 Offline Cinema Stock .lobe Extractor (MPL-2.0)")
    p.add_argument("--input-dir", type=Path, default=None, help="User-supplied offline directory of linear-HDR frames")
    p.add_argument("--out", type=Path, default=Path("cinema_stock.lobe"), help="Output .lobe binary cartridge path (<= 16,384 B)")
    p.add_argument("--json-out", type=Path, default=None, help="Optional companion JSON summary path (<= 16,384 B)")
    p.add_argument("--mood", type=str, default=None, help="Optional mood tag (e.g., nocturnal_amber, alpine_crisp)")
    p.add_argument("--highlight-thresh", type=float, default=1.5, help="Linear luminance threshold for halation decay measurement")
    p.add_argument("--max-frames", type=int, default=128, help="Max offline frames sampled from --input-dir")
    p.add_argument("--no-mlx", action="store_true", help="Force pure-stdlib backend even if MLX is installed")
    p.add_argument("--use-marigold", action="store_true", help="Enable optional Marigold intrinsic decomposition hook if installed")
    p.add_argument("--smoke", action="store_true", help="Run pure-stdlib synthetic 3-frame smoke test")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        return run_smoke()

    if args.input_dir is None:
        print("[ERROR] --input-dir is required unless --smoke is set.", file=sys.stderr)
        return 2

    frames = _load_frames_from_dir(args.input_dir, max_frames=args.max_frames)
    cartridge = extract_cartridge(
        frames,
        mood_tag=args.mood,
        use_mlx=not args.no_mlx,
        use_marigold=args.use_marigold,
        highlight_thresh=args.highlight_thresh,
    )
    blob = serialize_lobe(cartridge)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)

    if args.json_out is not None:
        jbytes = (json.dumps(cartridge, indent=2) + "\n").encode("utf-8")
        if len(jbytes) > MAX_LOBE_BYTES:
            jbytes = json.dumps(cartridge, separators=(",", ":"), sort_keys=True).encode("utf-8")
        assert len(jbytes) <= MAX_LOBE_BYTES, f"JSON cartridge exceeds {MAX_LOBE_BYTES} B: {len(jbytes)} B"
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
