#!/usr/bin/env python3
"""Unified real-video quality, performance & oracle comparison scorecard CLI.

Measures 10 real-video gates on any capture pair (--before, --after) or frame
sequence (--seq-dir / --frames ...), with optional --ref, --ui-mask,
--timings-json, --compare-oracle, and --report-md inputs.

Dependencies: Python stdlib, numpy, Pillow (PIL). OpenEXR/imageio/cv2 are
optional and used only when reading .exr files.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
ARRAY_EXTS = {".npy", ".pfm", ".exr"}
SUPPORTED_EXTS = IMAGE_EXTS | ARRAY_EXTS

EPS = 1e-6
BUDGET_60FPS_MS = 16.67
DEFAULT_DIFFUSE_WHITE_NITS = 100.0

# SMPTE ST.2084 (ITU-R BT.2100) Perceptual Quantizer OETF constants.
PQ_M1 = 2610.0 / 16384.0
PQ_M2 = 2523.0 / 32.0
PQ_C1 = 3424.0 / 4096.0
PQ_C2 = 2413.0 / 128.0
PQ_C3 = 2392.0 / 128.0
PQ_PEAK_NITS = 10000.0

DEFAULT_THRESHOLDS: dict[str, Any] = {
    "max_flicker_rms": 0.05,
    "max_flicker_ratio": 1.0,
    "max_ghost_err_p99": 0.08,
    "max_ghost_err_max": 0.35,
    "max_luma_cv": 0.15,
    "max_exposure_reversals": 2,
    "max_halo_score": 0.08,
    "max_starburst_energy": 0.50,
    "min_cobalt_shadow_br": 1.0,
    "max_sunlit_br": 1.10,
    "max_ui_drift_lsb": 0.0,
    "max_non_finite_count": 0,
    "max_gpu_ms_p99": BUDGET_60FPS_MS,
    "min_hdr_peak_nits": 150.0,
    "max_hdr_peak_nits": PQ_PEAK_NITS,
}

ORACLE_METRIC_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("frame_time_p50_ms", "Frame Time p50 (ms)", "lower", "ms"),
    ("frame_time_p99_ms", "Frame Time p99 (ms)", "lower", "ms"),
    ("vram_mib", "VRAM (MiB)", "lower", "MiB"),
    ("psnr_db", "PSNR (dB)", "higher", "dB"),
    ("ssim", "SSIM", "higher", ""),
    ("halo_score", "Halo Score", "lower", ""),
    ("flicker_rms", "Flicker RMS", "lower", ""),
    ("ui_drift_lsb", "Locked-UI Drift (LSB)", "lower", "LSB"),
    ("hdr_pq_headroom_stops", "Gate 10 HDR PQ Headroom (EV)", "higher", "EV"),
)


@dataclass(frozen=True)
class LoadedFrame:
    path: Path
    rgb: np.ndarray  # float32 (H, W, 3); [0, 1] for integer sources, raw for float HDR
    raw: np.ndarray  # original channel layout for bit-exact UI diff / non-finite checks
    source_dtype: str
    is_float: bool
    non_finite_count: int
    non_finite_mode: str


def _natural_key(path: Path) -> list[Any]:
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(
        np.float32, copy=False
    )


def _read_pfm(path: Path) -> np.ndarray:
    data = path.read_bytes()
    pos = 0

    def _next_line() -> bytes:
        nonlocal pos
        nl = data.find(b"\n", pos)
        if nl < 0:
            raise ValueError(f"Truncated PFM header in {path}")
        line = data[pos:nl].strip()
        pos = nl + 1
        return line

    header = _next_line()
    if header == b"PF":
        channels = 3
    elif header == b"Pf":
        channels = 1
    else:
        raise ValueError(f"Unsupported PFM magic {header!r} in {path}")

    dims_line = _next_line()
    while dims_line.startswith(b"#"):
        dims_line = _next_line()
    parts = dims_line.split()
    if len(parts) != 2:
        raise ValueError(f"Invalid PFM dimensions {dims_line!r} in {path}")
    width, height = int(parts[0]), int(parts[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid PFM size ({width}, {height}) in {path}")

    scale = float(_next_line().decode("ascii"))
    if scale == 0.0 or not math.isfinite(scale):
        raise ValueError(f"Invalid PFM scale {scale} in {path}")
    endian = "<" if scale < 0 else ">"
    dtype = np.dtype(f"{endian}f4")

    expected = width * height * channels
    raw = np.frombuffer(data, dtype=dtype, offset=pos, count=expected)
    if raw.size != expected:
        raise ValueError(
            f"Truncated PFM payload in {path}: expected {expected} floats, got {raw.size}"
        )
    arr = raw.reshape((height, width, channels) if channels == 3 else (height, width))
    arr = np.flipud(arr).astype(np.float32, copy=True)
    return arr


def _read_exr(path: Path) -> np.ndarray:
    try:
        import OpenEXR  # type: ignore
        import Imath  # type: ignore

        exr = OpenEXR.InputFile(str(path))
        dw = exr.header()["dataWindow"]
        width = dw.max.x - dw.min.x + 1
        height = dw.max.y - dw.min.y + 1
        pt = Imath.PixelType(Imath.PixelType.FLOAT)
        channels = exr.header()["channels"].keys()
        names = [c for c in ("R", "G", "B") if c in channels]
        if len(names) == 3:
            planes = [
                np.frombuffer(exr.channel(c, pt), dtype=np.float32).reshape(height, width)
                for c in names
            ]
            return np.stack(planes, axis=-1).copy()
        first = next(iter(channels))
        plane = np.frombuffer(exr.channel(first, pt), dtype=np.float32).reshape(height, width)
        return np.repeat(plane[..., None], 3, axis=-1).copy()
    except ImportError:
        pass

    try:
        import imageio.v3 as iio  # type: ignore

        arr = np.asarray(iio.imread(path), dtype=np.float32)
        return arr
    except ImportError:
        pass

    try:
        import cv2  # type: ignore

        arr = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        if arr is None:
            raise ValueError(f"OpenCV failed to read EXR: {path}")
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[..., [2, 1, 0]]
        return arr.astype(np.float32)
    except ImportError as exc:
        raise ValueError(
            f"Cannot read EXR {path}: install optional OpenEXR, imageio, or opencv-python"
        ) from exc


def _to_rgb_float(raw: np.ndarray) -> tuple[np.ndarray, int, bool, str]:
    is_float = bool(np.issubdtype(raw.dtype, np.floating))
    if is_float:
        nf = int(np.count_nonzero(~np.isfinite(raw)))
        mode = "ieee_float"
        clean = np.nan_to_num(raw.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    else:
        nf = 0
        mode = "int_sentinel"
        if np.issubdtype(raw.dtype, np.integer):
            max_val = float(np.iinfo(raw.dtype).max)
        elif raw.dtype == np.bool_:
            max_val = 1.0
        else:
            max_val = 255.0
        clean = raw.astype(np.float32) / max(max_val, 1.0)

    if clean.ndim == 2:
        rgb = np.repeat(clean[..., None], 3, axis=-1)
    elif clean.ndim == 3 and clean.shape[2] == 1:
        rgb = np.repeat(clean, 3, axis=-1)
    elif clean.ndim == 3 and clean.shape[2] >= 3:
        rgb = clean[..., :3]
    else:
        raise ValueError(f"Unsupported frame array shape: {raw.shape}")

    return np.ascontiguousarray(rgb, dtype=np.float32), nf, is_float, mode


def load_frame(path: Path) -> LoadedFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Frame not found: {path}")
    ext = path.suffix.lower()
    if ext == ".npy":
        raw = np.load(path, allow_pickle=False)
    elif ext == ".pfm":
        raw = _read_pfm(path)
    elif ext == ".exr":
        raw = _read_exr(path)
    elif ext in IMAGE_EXTS:
        with Image.open(path) as im:
            if im.mode in ("P", "PA", "CMYK", "YCbCr", "LAB", "HSV"):
                im = im.convert("RGBA" if "A" in im.mode else "RGB")
            elif im.mode == "1":
                im = im.convert("L")
            raw = np.asarray(im).copy()
    else:
        raise ValueError(f"Unsupported file format '{ext}': {path}")

    rgb, nf, is_float, nf_mode = _to_rgb_float(raw)
    if rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError(f"Empty frame dimensions {rgb.shape[:2]} in {path}")
    return LoadedFrame(
        path=path,
        rgb=rgb,
        raw=raw,
        source_dtype=str(raw.dtype),
        is_float=is_float,
        non_finite_count=nf,
        non_finite_mode=nf_mode,
    )


def load_mask(path: Path, expected_hw: tuple[int, int]) -> np.ndarray:
    ext = path.suffix.lower()
    if ext == ".npy":
        arr = np.load(path, allow_pickle=False)
    elif ext in IMAGE_EXTS:
        with Image.open(path) as im:
            if im.mode == "RGBA":
                rgba = np.asarray(im)
                alpha = rgba[..., 3]
                if np.any(alpha < 255) and np.any(alpha > 0):
                    arr = alpha
                else:
                    arr = np.max(rgba[..., :3], axis=-1)
            else:
                arr = np.asarray(im.convert("L"))
    else:
        raise ValueError(f"Unsupported UI mask format '{ext}': {path}")

    if arr.ndim == 3:
        arr = np.max(arr, axis=-1)
    if arr.shape != expected_hw:
        raise ValueError(
            f"UI mask dimensions {arr.shape} do not match frame dimensions {expected_hw}"
        )
    if np.issubdtype(arr.dtype, np.floating):
        return np.isfinite(arr) & (arr > 0)
    return arr > 0


def collect_paths(path: Path) -> list[Path]:
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")
    if path.is_file():
        return [path]
    items = sorted(
        (p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS),
        key=_natural_key,
    )
    if not items:
        raise ValueError(f"No supported frames found in directory: {path}")
    return items


def _ensure_matching_hw(frames: Sequence[LoadedFrame], label: str) -> tuple[int, int]:
    if not frames:
        raise ValueError(f"Empty frame sequence for {label}")
    hw = frames[0].rgb.shape[:2]
    for f in frames[1:]:
        if f.rgb.shape[:2] != hw:
            raise ValueError(
                f"Mismatched frame dimensions in {label}: "
                f"{frames[0].path.name} is {hw}, {f.path.name} is {f.rgb.shape[:2]}"
            )
    return hw


def _box_mean_2d(img: np.ndarray, radius: int) -> np.ndarray:
    h, w = img.shape
    if radius <= 0 or h < 2 or w < 2:
        return img.copy()
    r = min(radius, max(h, w) - 1)
    padded = np.pad(img.astype(np.float64, copy=False), r, mode="edge")
    # Separable integral image box average.
    cs_y = np.cumsum(padded, axis=0)
    cs_y = np.pad(cs_y, ((1, 0), (0, 0)), mode="constant")
    win = 2 * r + 1
    sum_y = cs_y[win:, :] - cs_y[:-win, :]
    cs_x = np.cumsum(sum_y, axis=1)
    cs_x = np.pad(cs_x, ((0, 0), (1, 0)), mode="constant")
    sum_xy = cs_x[:, win:] - cs_x[:, :-win]
    return (sum_xy / float(win * win)).astype(np.float32)


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not np.any(mask):
        return mask.copy()
    h, w = mask.shape
    r = min(radius, max(h, w) - 1)
    padded = np.pad(mask.astype(np.int32), r, mode="constant", constant_values=0)
    cs_y = np.cumsum(padded, axis=0)
    cs_y = np.pad(cs_y, ((1, 0), (0, 0)), mode="constant")
    win = 2 * r + 1
    sum_y = cs_y[win:, :] - cs_y[:-win, :]
    cs_x = np.cumsum(sum_y, axis=1)
    cs_x = np.pad(cs_x, ((0, 0), (1, 0)), mode="constant")
    sum_xy = cs_x[:, win:] - cs_x[:, :-win]
    return sum_xy > 0


def compute_flicker(
    target_frames: Sequence[LoadedFrame],
    before_frames: Sequence[LoadedFrame] | None = None,
) -> dict[str, Any]:
    def _seq_stats(seq: Sequence[LoadedFrame]) -> tuple[float, float]:
        sq_sum = 0.0
        abs_sum = 0.0
        count = 0
        for i in range(len(seq) - 1):
            d = (seq[i + 1].rgb - seq[i].rgb).astype(np.float64)
            sq_sum += float(np.sum(d * d))
            abs_sum += float(np.sum(np.abs(d)))
            count += d.size
        rms = math.sqrt(sq_sum / count) if count > 0 else 0.0
        mad = abs_sum / count if count > 0 else 0.0
        return rms, mad

    if len(target_frames) >= 2:
        rms_after, mad_after = _seq_stats(target_frames)
        rms_before: float | None = None
        mad_before: float | None = None
        ratio: float | None = None
        if before_frames and len(before_frames) >= 2:
            rms_before, mad_before = _seq_stats(before_frames)
            if rms_before > EPS:
                ratio = rms_after / rms_before
            elif rms_after <= EPS:
                ratio = 1.0
            else:
                ratio = float("inf")
        return {
            "mode": "sequence",
            "frame_pairs": len(target_frames) - 1,
            "flicker_rms": rms_after,
            "flicker_rms_255": rms_after * 255.0,
            "temporal_mad": mad_after,
            "temporal_mad_255": mad_after * 255.0,
            "flicker_rms_before": rms_before,
            "temporal_mad_before": mad_before,
            "flicker_ratio": ratio,
        }

    if before_frames and len(before_frames) == 1 and len(target_frames) == 1:
        d = target_frames[0].rgb.astype(np.float64) - before_frames[0].rgb.astype(np.float64)
        rms = float(np.sqrt(np.mean(d ** 2)))
        mad = float(np.mean(np.abs(d)))
        return {
            "mode": "pair_delta",
            "frame_pairs": 1,
            "flicker_rms": rms,
            "flicker_rms_255": rms * 255.0,
            "temporal_mad": mad,
            "temporal_mad_255": mad * 255.0,
            "flicker_rms_before": None,
            "temporal_mad_before": None,
            "flicker_ratio": None,
        }

    return {
        "mode": "single_frame",
        "frame_pairs": 0,
        "flicker_rms": 0.0,
        "flicker_rms_255": 0.0,
        "temporal_mad": 0.0,
        "temporal_mad_255": 0.0,
        "flicker_rms_before": None,
        "temporal_mad_before": None,
        "flicker_ratio": None,
    }


def compute_ghost_err(
    target_frames: Sequence[LoadedFrame],
    ref_frame: LoadedFrame | None = None,
    before_frames: Sequence[LoadedFrame] | None = None,
) -> dict[str, Any]:
    if ref_frame is not None:
        max_err = 0.0
        p99_err = 0.0
        for f in target_frames:
            diff = np.mean(np.abs(f.rgb - ref_frame.rgb), axis=-1)
            max_err = max(max_err, float(np.max(diff)))
            p99_err = max(p99_err, float(np.percentile(diff, 99)))
        return {
            "mode": "ref",
            "max": max_err,
            "p99": p99_err,
            "max_255": max_err * 255.0,
            "p99_255": p99_err * 255.0,
        }

    if len(target_frames) >= 3:
        # Static-region ghosting: pixels where F_{i-1} and F_{i+1} agree should
        # match their midpoint in F_i; residual spike indicates trailing ghost.
        max_err = 0.0
        p99_vals: list[float] = []
        static_count = 0
        for i in range(1, len(target_frames) - 1):
            prev_f = target_frames[i - 1].rgb
            curr_f = target_frames[i].rgb
            next_f = target_frames[i + 1].rgb
            endpoint_diff = np.max(np.abs(next_f - prev_f), axis=-1)
            static_mask = endpoint_diff <= 0.02
            if not np.any(static_mask):
                continue
            mid = 0.5 * (prev_f + next_f)
            resid = np.mean(np.abs(curr_f - mid), axis=-1)[static_mask]
            static_count += int(resid.size)
            max_err = max(max_err, float(np.max(resid)))
            p99_vals.append(float(np.percentile(resid, 99)))
        if static_count == 0:
            return {
                "mode": "static_region_na",
                "static_pixels": 0,
                "max": 0.0,
                "p99": 0.0,
                "max_255": 0.0,
                "p99_255": 0.0,
            }
        p99_err = max(p99_vals)
        return {
            "mode": "static_region",
            "static_pixels": static_count,
            "max": max_err,
            "p99": p99_err,
            "max_255": max_err * 255.0,
            "p99_255": p99_err * 255.0,
        }

    if before_frames and len(before_frames) == len(target_frames):
        max_err = 0.0
        p99_err = 0.0
        for b, a in zip(before_frames, target_frames):
            diff = np.mean(np.abs(a.rgb - b.rgb), axis=-1)
            max_err = max(max_err, float(np.max(diff)))
            p99_err = max(p99_err, float(np.percentile(diff, 99)))
        return {
            "mode": "vs_before",
            "max": max_err,
            "p99": p99_err,
            "max_255": max_err * 255.0,
            "p99_255": p99_err * 255.0,
        }

    if len(target_frames) == 2:
        diff = np.mean(np.abs(target_frames[1].rgb - target_frames[0].rgb), axis=-1)
        q25 = float(np.quantile(diff, 0.25))
        static_vals = diff[diff <= max(q25, 0.02)]
        if static_vals.size == 0:
            static_vals = diff.ravel()
        max_err = float(np.max(static_vals))
        p99_err = float(np.percentile(static_vals, 99))
        return {
            "mode": "pair_static_q25",
            "max": max_err,
            "p99": p99_err,
            "max_255": max_err * 255.0,
            "p99_255": p99_err * 255.0,
        }

    return {
        "mode": "single_frame_na",
        "max": 0.0,
        "p99": 0.0,
        "max_255": 0.0,
        "p99_255": 0.0,
    }


def compute_luma_stability(
    target_frames: Sequence[LoadedFrame],
    before_frames: Sequence[LoadedFrame] | None = None,
) -> dict[str, Any]:
    if len(target_frames) >= 2:
        series = [float(np.mean(_luminance(f.rgb))) for f in target_frames]
        mode = "sequence"
    elif before_frames and len(before_frames) == 1 and len(target_frames) == 1:
        series = [
            float(np.mean(_luminance(before_frames[0].rgb))),
            float(np.mean(_luminance(target_frames[0].rgb))),
        ]
        mode = "pair"
    else:
        series = [float(np.mean(_luminance(target_frames[0].rgb)))]
        mode = "single_frame"

    arr = np.asarray(series, dtype=np.float64)
    mean_l = float(np.mean(arr))
    std_l = float(np.std(arr))
    cv = std_l / max(abs(mean_l), EPS) if std_l > 0.0 else 0.0

    reversals = 0
    if arr.size >= 3:
        deltas = np.diff(arr)
        signs = [1 if d > 1e-4 else (-1 if d < -1e-4 else 0) for d in deltas]
        last_sign = 0
        for s in signs:
            if s == 0:
                continue
            if last_sign != 0 and s != last_sign:
                reversals += 1
            last_sign = s

    return {
        "mode": mode,
        "mean": mean_l,
        "std": std_l,
        "cv": cv,
        "exposure_reversals": reversals,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "series": series,
    }


def _frame_halo_score(rgb: np.ndarray) -> tuple[float, float, int]:
    luma = _luminance(rgb)
    h, w = luma.shape
    if h < 5 or w < 5:
        return 0.0, 0.0, 0

    gx = np.zeros_like(luma)
    gy = np.zeros_like(luma)
    gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
    gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
    grad = np.hypot(gx, gy)

    edge_floor = 0.05
    grad_p95 = float(np.percentile(grad, 95))
    thresh = max(edge_floor, grad_p95)
    edge_mask = grad >= thresh
    edge_count = int(np.count_nonzero(edge_mask))
    if edge_count == 0:
        return 0.0, 0.0, 0

    # Far-field 4 opposite-pair axes at distance d. Choosing the axis with the
    # largest opposite-pair contrast naturally aligns perpendicular to the edge
    # (so flanking plateaus are sampled, never points running along the edge),
    # giving exact 0.0 overshoot on clean step edges at any angle.
    d = min(4, max(2, min(h, w) // 4))
    padded = np.pad(luma, d, mode="edge")
    pairs = [
        (padded[d : d + h, :w], padded[d : d + h, 2 * d : 2 * d + w]),  # horizontal
        (padded[:h, d : d + w], padded[2 * d : 2 * d + h, d : d + w]),  # vertical
        (padded[:h, :w], padded[2 * d : 2 * d + h, 2 * d : 2 * d + w]),  # diag \
        (padded[:h, 2 * d : 2 * d + w], padded[2 * d : 2 * d + h, :w]),  # diag /
    ]
    p_lo = np.stack([np.minimum(a, b) for a, b in pairs], axis=0)
    p_hi = np.stack([np.maximum(a, b) for a, b in pairs], axis=0)
    p_span = p_hi - p_lo
    best_axis = np.argmax(p_span, axis=0)
    far_min = np.take_along_axis(p_lo, best_axis[None, ...], axis=0)[0]
    far_max = np.take_along_axis(p_hi, best_axis[None, ...], axis=0)[0]

    near_edge = _dilate_mask(edge_mask, radius=min(3, d))
    overshoot = np.maximum(0.0, luma - far_max) + np.maximum(0.0, far_min - luma)
    vals = overshoot[near_edge]
    if vals.size == 0:
        return 0.0, 0.0, edge_count
    return float(np.percentile(vals, 95)), float(np.max(vals)), edge_count


def compute_halo(frames: Sequence[LoadedFrame]) -> dict[str, Any]:
    p95_scores: list[float] = []
    max_scores: list[float] = []
    edge_counts: list[int] = []
    for f in frames:
        p95, mx, ec = _frame_halo_score(f.rgb)
        p95_scores.append(p95)
        max_scores.append(mx)
        edge_counts.append(ec)
    return {
        "halo_score": float(np.mean(p95_scores)),
        "halo_score_worst": float(np.max(p95_scores)),
        "halo_max_overshoot": float(np.max(max_scores)),
        "strong_edge_pixels_mean": float(np.mean(edge_counts)),
    }


def st2084_pq_oetf(nits: float) -> float:
    """SMPTE ST.2084 / ITU-R BT.2100 PQ OETF mapping absolute luminance [0, 10000] nits -> [0, 1]."""
    if not math.isfinite(nits) or nits <= 0.0:
        return 0.0
    y = min(nits, PQ_PEAK_NITS) / PQ_PEAK_NITS
    ym1 = y ** PQ_M1
    return float(((PQ_C1 + PQ_C2 * ym1) / (1.0 + PQ_C3 * ym1)) ** PQ_M2)


def _frame_starburst_energy(
    rgb: np.ndarray,
    *,
    is_float: bool = False,
    diffuse_white_nits: float = DEFAULT_DIFFUSE_WHITE_NITS,
) -> tuple[float, float, int, bool, float, float]:
    luma = _luminance(rgb)
    max_rgb = np.max(rgb, axis=-1)
    h, w = luma.shape
    max_l = float(np.max(luma))
    max_c = float(np.max(max_rgb))
    is_hdr = (is_float and max_c > 1.05) or (max_l > 1.05)
    diffuse_floor = max(float(np.median(luma)), 1e-4)

    if is_hdr:
        super_white_mask = (luma > 1.05) | (max_rgb > 1.05)
        core = super_white_mask
    else:
        super_white_mask = luma >= 0.92
        if h >= 5 and w >= 5:
            local_mean = _box_mean_2d(luma, radius=5)
            core = super_white_mask & ((luma - local_mean) >= 0.05)
        else:
            core = super_white_mask if float(np.mean(super_white_mask)) < 0.5 else np.zeros_like(
                super_white_mask
            )

    sw_frac = float(np.mean(super_white_mask))
    core_count = int(np.count_nonzero(core))
    sw_peak = float(np.max(max_rgb[super_white_mask])) if core_count > 0 else 0.0
    if core_count == 0 or core_count >= int(0.5 * luma.size):
        return 0.0, sw_frac, core_count, is_hdr, sw_peak, 0.0

    tail_outer = _dilate_mask(core, radius=min(8, max(2, min(h, w) // 3)))
    tail_inner = _dilate_mask(core, radius=1)
    tail_ring = tail_outer & (~tail_inner)
    if not np.any(tail_ring):
        return 0.0, sw_frac, core_count, is_hdr, sw_peak, 0.0

    excess = np.maximum(0.0, luma[tail_ring] - diffuse_floor)
    # p95 preserves sparse directional diffraction spikes that area-mean dilutes.
    p95_excess = float(np.percentile(excess, 95))
    energy = float(p95_excess / diffuse_floor)
    tail_nits = p95_excess * diffuse_white_nits if is_hdr else 0.0
    return energy, sw_frac, core_count, is_hdr, sw_peak, tail_nits


def compute_starburst(
    frames: Sequence[LoadedFrame],
    *,
    diffuse_white_nits: float = DEFAULT_DIFFUSE_WHITE_NITS,
) -> dict[str, Any]:
    energies: list[float] = []
    sw_fracs: list[float] = []
    cores: list[int] = []
    hdr_flags: list[bool] = []
    sw_peaks: list[float] = []
    tail_nits_vals: list[float] = []
    for f in frames:
        e, sw, cc, is_hdr, sw_pk, t_nits = _frame_starburst_energy(
            f.rgb, is_float=f.is_float, diffuse_white_nits=diffuse_white_nits
        )
        energies.append(e)
        sw_fracs.append(sw)
        cores.append(cc)
        hdr_flags.append(is_hdr)
        sw_peaks.append(sw_pk)
        tail_nits_vals.append(t_nits)
    any_linear_hdr = any(hdr_flags)
    return {
        "mode": "linear_hdr" if any_linear_hdr else "sdr_tonemapped",
        "hdr_linear_measured": any_linear_hdr,
        "starburst_energy": float(np.mean(energies)),
        "starburst_energy_max": float(np.max(energies)),
        "super_white_frac": float(np.mean(sw_fracs)),
        "glint_core_pixels_mean": float(np.mean(cores)),
        "linear_super_white_peak": float(np.max(sw_peaks)),
        "linear_tail_p95_nits": float(np.mean(tail_nits_vals)),
    }


def compute_hdr_headroom(
    frames: Sequence[LoadedFrame],
    *,
    diffuse_white_nits: float = DEFAULT_DIFFUSE_WHITE_NITS,
) -> dict[str, Any]:
    """Compute linear HDR peak_nits and SMPTE ST.2084 PQ headroom above diffuse white."""
    float_frames = [f for f in frames if f.is_float]
    pq_diffuse = st2084_pq_oetf(diffuse_white_nits)
    if not float_frames:
        peak_lin = max(float(np.max(np.maximum(f.rgb, 0.0))) for f in frames)
        peak_nits = peak_lin * diffuse_white_nits
        pq_peak = st2084_pq_oetf(peak_nits)
        return {
            "status": "SKIP",
            "is_linear_hdr": False,
            "diffuse_white_nits": float(diffuse_white_nits),
            "peak_linear": peak_lin,
            "peak_nits": peak_nits,
            "p999_nits": peak_nits,
            "pq_diffuse": pq_diffuse,
            "pq_peak": pq_peak,
            "pq_headroom_above_diffuse": max(0.0, pq_peak - pq_diffuse),
            "pq_headroom_stops": math.log2(max(peak_nits, diffuse_white_nits) / diffuse_white_nits),
            "super_white_frac": 0.0,
            "clipped_above_10000_nits_frac": 0.0,
            "note": "sdr_tonemapped_input",
        }

    peak_lins: list[float] = []
    p999_nits_vals: list[float] = []
    sw_fracs: list[float] = []
    clip_fracs: list[float] = []
    for f in float_frames:
        pos = np.maximum(f.rgb, 0.0)
        max_rgb = np.max(pos, axis=-1)
        peak_lins.append(float(np.max(max_rgb)))
        p999_nits_vals.append(float(np.percentile(max_rgb, 99.9)) * diffuse_white_nits)
        sw_fracs.append(float(np.mean(max_rgb > 1.05)))
        clip_fracs.append(float(np.mean((max_rgb * diffuse_white_nits) > PQ_PEAK_NITS)))

    peak_linear = max(peak_lins)
    peak_nits = peak_linear * diffuse_white_nits
    pq_peak = st2084_pq_oetf(peak_nits)
    stops = math.log2(max(peak_nits, diffuse_white_nits) / diffuse_white_nits)
    return {
        "status": "OK",
        "is_linear_hdr": True,
        "diffuse_white_nits": float(diffuse_white_nits),
        "peak_linear": peak_linear,
        "peak_nits": peak_nits,
        "p999_nits": float(np.mean(p999_nits_vals)),
        "pq_diffuse": pq_diffuse,
        "pq_peak": pq_peak,
        "pq_headroom_above_diffuse": max(0.0, pq_peak - pq_diffuse),
        "pq_headroom_stops": stops,
        "super_white_frac": float(np.mean(sw_fracs)),
        "clipped_above_10000_nits_frac": max(clip_fracs),
        "note": "linear_float_hdr",
    }


def _frame_br_ratios(rgb: np.ndarray) -> tuple[float, float]:
    luma = _luminance(rgb)
    q15, q85 = np.quantile(luma, [0.15, 0.85])
    q99 = float(np.quantile(luma, 0.99))

    shadow_mask = (luma <= q15) & (luma > 0.01)
    if not np.any(shadow_mask):
        shadow_mask = luma <= q15

    sunlit_mask = (luma >= q85) & (luma <= q99)
    if not np.any(sunlit_mask):
        sunlit_mask = luma >= q85

    r_sh = float(np.sum(rgb[..., 0][shadow_mask]))
    b_sh = float(np.sum(rgb[..., 2][shadow_mask]))
    cobalt_shadow_br = b_sh / max(r_sh, EPS) if r_sh > EPS else (1.0 if b_sh <= EPS else float("inf"))

    r_su = float(np.sum(rgb[..., 0][sunlit_mask]))
    b_su = float(np.sum(rgb[..., 2][sunlit_mask]))
    sunlit_br = b_su / max(r_su, EPS) if r_su > EPS else (1.0 if b_su <= EPS else float("inf"))

    return cobalt_shadow_br, sunlit_br


def compute_br_ratios(frames: Sequence[LoadedFrame]) -> dict[str, Any]:
    sh_vals: list[float] = []
    su_vals: list[float] = []
    for f in frames:
        sh, su = _frame_br_ratios(f.rgb)
        sh_vals.append(sh)
        su_vals.append(su)
    cobalt = float(np.mean(sh_vals))
    sunlit = float(np.mean(su_vals))
    return {
        "cobalt_shadow_br": cobalt,
        "sunlit_br": sunlit,
        "br_split": cobalt - sunlit,
    }


def _pair_ui_drift_lsb(a: LoadedFrame, b: LoadedFrame, mask: np.ndarray) -> tuple[float, int]:
    if (
        not a.is_float
        and not b.is_float
        and a.raw.shape == b.raw.shape
        and a.raw.dtype == b.raw.dtype
        and np.issubdtype(a.raw.dtype, np.integer)
    ):
        diff = np.abs(a.raw.astype(np.int64) - b.raw.astype(np.int64))
        masked = diff[mask]
        if masked.ndim >= 2:
            per_px = np.max(masked, axis=-1)
        else:
            per_px = masked
        return float(np.max(per_px)), int(np.count_nonzero(per_px > 0))

    diff = np.abs(a.rgb - b.rgb) * 255.0
    per_px = np.max(diff[mask], axis=-1)
    return float(np.max(per_px)), int(np.count_nonzero(per_px > 0.0))


def compute_ui_drift(
    target_frames: Sequence[LoadedFrame],
    ui_mask: np.ndarray | None,
    ref_frame: LoadedFrame | None = None,
    before_frames: Sequence[LoadedFrame] | None = None,
) -> dict[str, Any]:
    if ui_mask is None:
        return {"status": "SKIP", "ui_drift_lsb": None, "drift_pixels": 0, "mask_pixels": 0}
    mask_pixels = int(np.count_nonzero(ui_mask))
    if mask_pixels == 0:
        return {"status": "SKIP", "ui_drift_lsb": 0.0, "drift_pixels": 0, "mask_pixels": 0}

    pairs: list[tuple[LoadedFrame, LoadedFrame]] = []
    if ref_frame is not None:
        pairs = [(ref_frame, f) for f in target_frames]
        mode = "vs_ref"
    elif before_frames:
        if len(before_frames) == len(target_frames):
            pairs = list(zip(before_frames, target_frames))
        else:
            pairs = [(before_frames[0], f) for f in target_frames]
        mode = "vs_before"
    elif len(target_frames) >= 2:
        pairs = [(target_frames[0], f) for f in target_frames[1:]]
        mode = "vs_frame0"
    else:
        return {
            "status": "SKIP",
            "mode": "single_frame",
            "ui_drift_lsb": None,
            "drift_pixels": 0,
            "mask_pixels": mask_pixels,
        }

    max_lsb = 0.0
    max_px = 0
    for a, b in pairs:
        lsb, px = _pair_ui_drift_lsb(a, b, ui_mask)
        max_lsb = max(max_lsb, lsb)
        max_px = max(max_px, px)
    return {
        "status": "OK",
        "mode": mode,
        "ui_drift_lsb": max_lsb,
        "drift_pixels": max_px,
        "mask_pixels": mask_pixels,
    }


def compute_non_finite(all_frames: Sequence[LoadedFrame]) -> dict[str, Any]:
    total = sum(f.non_finite_count for f in all_frames)
    per_file = {f.path.name: f.non_finite_count for f in all_frames if f.non_finite_count > 0}
    modes = sorted({f.non_finite_mode for f in all_frames})
    return {
        "non_finite_count": int(total),
        "modes": modes,
        "frames_checked": len(all_frames),
        "bad_frames": per_file,
    }


def compute_gpu_timings(timings_json: Path | None) -> dict[str, Any]:
    if timings_json is None:
        return {"status": "SKIP", "budget_ms": BUDGET_60FPS_MS}
    data = json.loads(timings_json.read_text(encoding="utf-8"))
    values: list[float] = []
    scale = 1.0
    vram_mib: float | None = None

    if isinstance(data, list):
        raw_list = data
    elif isinstance(data, dict):
        vram_mib = _extract_vram_mib(data)
        for key, key_scale in (
            ("gpu_ms", 1.0),
            ("frame_ms", 1.0),
            ("timings_ms", 1.0),
            ("frames_ms", 1.0),
            ("samples_ms", 1.0),
            ("gpu_us", 1e-3),
            ("gpu_ns", 1e-6),
        ):
            if key in data and isinstance(data[key], list):
                raw_list = data[key]
                scale = key_scale
                break
        else:
            if "frames" in data and isinstance(data["frames"], list):
                raw_list = []
                for item in data["frames"]:
                    if isinstance(item, dict) and "gpu_ms" in item:
                        raw_list.append(item["gpu_ms"])
                    elif isinstance(item, (int, float)):
                        raw_list.append(item)
            else:
                raise ValueError(
                    f"Unsupported timings JSON schema in {timings_json}; "
                    "expected a list of ms values or dict with gpu_ms/frame_ms/timings_ms/frames"
                )
    else:
        raise ValueError(f"Unsupported timings JSON root type in {timings_json}")

    if not raw_list:
        raise ValueError(f"Empty timings list in {timings_json}")

    bad_count = 0
    for item in raw_list:
        if not isinstance(item, (int, float)):
            raise ValueError(f"Non-numeric timing entry {item!r} in {timings_json}")
        v = float(item) * scale
        if math.isfinite(v) and v >= 0.0:
            values.append(v)
        else:
            bad_count += 1

    if not values:
        raise ValueError(f"No valid finite non-negative timings in {timings_json}")

    arr = np.asarray(values, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean = float(np.mean(arr))
    res: dict[str, Any] = {
        "status": "OK",
        "samples": int(arr.size),
        "non_finite_or_negative": bad_count,
        "mean_ms": mean,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "fps_mean": (1000.0 / mean) if mean > 0.0 else float("inf"),
        "fps_p50": (1000.0 / p50) if p50 > 0.0 else float("inf"),
        "fps_p99": (1000.0 / p99) if p99 > 0.0 else float("inf"),
        "budget_ms": BUDGET_60FPS_MS,
        "over_budget_frac": float(np.mean(arr > BUDGET_60FPS_MS)),
    }
    if vram_mib is not None:
        res["vram_mib"] = vram_mib
    return res


def _pair_psnr_ssim(target: LoadedFrame, ref: LoadedFrame) -> tuple[float, float]:
    t_rgb = target.rgb.astype(np.float64, copy=False)
    r_rgb = ref.rgb.astype(np.float64, copy=False)
    data_range = max(1.0, float(np.max(r_rgb)) - float(np.min(r_rgb))) if (target.is_float or ref.is_float) else 1.0
    mse = float(np.mean((t_rgb - r_rgb) ** 2))
    psnr = float("inf") if mse <= 0.0 else float(10.0 * math.log10((data_range * data_range) / mse))

    t_l = _luminance(target.rgb).astype(np.float32, copy=False)
    r_l = _luminance(ref.rgb).astype(np.float32, copy=False)
    h, w = t_l.shape
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    if h >= 7 and w >= 7:
        radius = min(5, max(1, min(h, w) // 4))
        mu_x = _box_mean_2d(t_l, radius).astype(np.float64)
        mu_y = _box_mean_2d(r_l, radius).astype(np.float64)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sig_x2 = np.maximum(0.0, _box_mean_2d((t_l * t_l).astype(np.float32), radius).astype(np.float64) - mu_x2)
        sig_y2 = np.maximum(0.0, _box_mean_2d((r_l * r_l).astype(np.float32), radius).astype(np.float64) - mu_y2)
        sig_xy = _box_mean_2d((t_l * r_l).astype(np.float32), radius).astype(np.float64) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
        ssim = float(np.mean(num / np.maximum(den, 1e-12)))
    else:
        mu_x = float(np.mean(t_l))
        mu_y = float(np.mean(r_l))
        sig_x2 = float(np.var(t_l))
        sig_y2 = float(np.var(r_l))
        sig_xy = float(np.mean((t_l - mu_x) * (r_l - mu_y)))
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
        ssim = float(num / max(den, 1e-12))
    return psnr, float(max(-1.0, min(1.0, ssim)))


def compute_psnr_ssim(
    target_frames: Sequence[LoadedFrame],
    ref_frame: LoadedFrame | None = None,
    before_frames: Sequence[LoadedFrame] | None = None,
) -> dict[str, Any]:
    pairs: list[tuple[LoadedFrame, LoadedFrame]] = []
    mode = "na"
    if ref_frame is not None:
        pairs = [(f, ref_frame) for f in target_frames]
        mode = "ref"
    elif before_frames and len(before_frames) == len(target_frames):
        pairs = list(zip(target_frames, before_frames))
        mode = "vs_before"
    if not pairs:
        return {"status": "SKIP", "mode": mode, "psnr_db": None, "ssim": None}

    psnr_vals: list[float] = []
    ssim_vals: list[float] = []
    for target, ref in pairs:
        p, s = _pair_psnr_ssim(target, ref)
        psnr_vals.append(p)
        ssim_vals.append(s)

    if any(math.isinf(v) for v in psnr_vals) and all(math.isinf(v) for v in psnr_vals):
        mean_psnr = float("inf")
    else:
        finite = [v for v in psnr_vals if math.isfinite(v)]
        mean_psnr = float(np.mean(finite)) if finite else float("inf")
    return {
        "status": "OK",
        "mode": mode,
        "psnr_db": mean_psnr,
        "ssim": float(np.mean(ssim_vals)),
    }


def _finite_number(val: Any, name: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected numeric value for '{name}', got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite value for '{name}': {val!r}")
    return f


def _extract_vram_mib(data: Mapping[str, Any]) -> float | None:
    for key in ("vram_mib", "chain_vram_mib", "resident_vram_mib", "gpu_vram_mib"):
        if key in data and data[key] is not None:
            return _finite_number(data[key], key)
    if "vram_bytes" in data and data["vram_bytes"] is not None:
        b = _finite_number(data["vram_bytes"], "vram_bytes")
        return None if b is None else b / (1024.0 * 1024.0)
    return None


def _extract_oracle_metrics(data: Mapping[str, Any]) -> dict[str, float | None]:
    """Normalize flat benchmark JSON, carve_live scorecard JSON, or scorecard report JSON."""
    metrics_obj = data.get("metrics") if isinstance(data.get("metrics"), Mapping) else {}
    gpu_obj = metrics_obj.get("gpu_ms") if isinstance(metrics_obj.get("gpu_ms"), Mapping) else {}
    iq_obj = (
        metrics_obj.get("image_quality")
        if isinstance(metrics_obj.get("image_quality"), Mapping)
        else {}
    )
    halo_obj = metrics_obj.get("halo") if isinstance(metrics_obj.get("halo"), Mapping) else {}
    fl_obj = metrics_obj.get("flicker") if isinstance(metrics_obj.get("flicker"), Mapping) else {}
    ui_obj = metrics_obj.get("ui_drift") if isinstance(metrics_obj.get("ui_drift"), Mapping) else {}
    hdr_obj = (
        metrics_obj.get("hdr_headroom")
        if isinstance(metrics_obj.get("hdr_headroom"), Mapping)
        else {}
    )

    def _first(
        candidates: Sequence[tuple[str, Any]], *, allow_pos_inf: bool = False
    ) -> float | None:
        for name, val in candidates:
            if val is not None:
                if allow_pos_inf and (
                    val == "Infinity"
                    or (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isinf(val) and val > 0)
                ):
                    return float("inf")
                return _finite_number(val, name)
        return None

    gpu_ok = gpu_obj.get("status") == "OK"
    iq_ok = iq_obj.get("status") == "OK"
    ui_ok = ui_obj.get("status") == "OK"
    hdr_ok = hdr_obj.get("status") == "OK"

    vram_mib = _extract_vram_mib(data)
    if vram_mib is None and isinstance(gpu_obj, Mapping):
        vram_mib = _extract_vram_mib(gpu_obj)

    p50_ms = _first([
        ("frame_time_p50_ms", data.get("frame_time_p50_ms")),
        ("gpu_ms_p50", data.get("gpu_ms_p50")),
        ("p50_ms", data.get("p50_ms")),
        ("metrics.gpu_ms.p50_ms", gpu_obj.get("p50_ms") if gpu_ok else None),
    ])
    p99_ms = _first([
        ("frame_time_p99_ms", data.get("frame_time_p99_ms")),
        ("gpu_ms_p99", data.get("gpu_ms_p99")),
        ("p99_ms", data.get("p99_ms")),
        ("metrics.gpu_ms.p99_ms", gpu_obj.get("p99_ms") if gpu_ok else None),
    ])
    psnr_db = _first(
        [
            ("psnr_db", data.get("psnr_db")),
            ("psnr", data.get("psnr")),
            ("metrics.image_quality.psnr_db", iq_obj.get("psnr_db") if iq_ok else None),
        ],
        allow_pos_inf=True,
    )
    ssim = _first([
        ("ssim", data.get("ssim")),
        ("metrics.image_quality.ssim", iq_obj.get("ssim") if iq_ok else None),
    ])
    halo_score = _first([
        ("halo_score", data.get("halo_score")),
        ("metrics.halo.halo_score", halo_obj.get("halo_score")),
    ])
    flicker_rms = _first([
        ("flicker_rms", data.get("flicker_rms")),
        ("flicker_rms_mean", data.get("flicker_rms_mean")),
        (
            "metrics.flicker.flicker_rms",
            fl_obj.get("flicker_rms") if fl_obj.get("mode") in ("sequence", "pair_delta") else None,
        ),
    ])
    ui_drift_lsb = _first([
        ("ui_drift_lsb", data.get("ui_drift_lsb")),
        ("metrics.ui_drift.ui_drift_lsb", ui_obj.get("ui_drift_lsb") if ui_ok else None),
    ])
    hdr_stops = _first([
        ("hdr_pq_headroom_stops", data.get("hdr_pq_headroom_stops")),
        ("pq_headroom_stops", data.get("pq_headroom_stops")),
        ("metrics.hdr_headroom.pq_headroom_stops", hdr_obj.get("pq_headroom_stops") if hdr_ok else None),
    ])
    return {
        "frame_time_p50_ms": p50_ms,
        "frame_time_p99_ms": p99_ms,
        "vram_mib": vram_mib,
        "psnr_db": psnr_db,
        "ssim": ssim,
        "halo_score": halo_score,
        "flicker_rms": flicker_rms,
        "ui_drift_lsb": ui_drift_lsb,
        "hdr_pq_headroom_stops": hdr_stops,
    }


def load_oracle_baseline(oracle_path: Path) -> dict[str, Any]:
    if not oracle_path.is_file():
        raise FileNotFoundError(f"Oracle JSON not found: {oracle_path}")
    data = json.loads(oracle_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Oracle JSON must be a JSON object: {oracle_path}")
    label = str(
        data.get("label")
        or data.get("name")
        or data.get("reference")
        or oracle_path.stem
    )
    hardware = str(data.get("hardware") or data.get("adapter") or "")
    tolerances_raw = data.get("tolerances") or {}
    if not isinstance(tolerances_raw, dict):
        raise ValueError(f"Oracle 'tolerances' must be a JSON object in {oracle_path}")
    tolerances: dict[str, float] = {}
    for k, v in tolerances_raw.items():
        fv = _finite_number(v, f"tolerances.{k}")
        if fv is None or fv < 0.0:
            raise ValueError(f"Oracle tolerance '{k}' must be >= 0, got {v!r}")
        tolerances[str(k)] = fv
    return {
        "path": str(oracle_path),
        "label": label,
        "hardware": hardware,
        "metrics": _extract_oracle_metrics(data),
        "tolerances": tolerances,
    }


def _fmt_metric_val(key: str, val: float | None, unit: str) -> str:
    if val is None:
        return "N/A"
    if math.isinf(val):
        return f"inf{' ' + unit if unit else ''}"
    if key in ("frame_time_p50_ms", "frame_time_p99_ms", "vram_mib", "psnr_db", "hdr_pq_headroom_stops"):
        return f"{val:.2f}{' ' + unit if unit else ''}"
    if key == "ssim":
        return f"{val:.4f}"
    if key == "ui_drift_lsb":
        return f"{val:.3f} LSB"
    return f"{val:.5f}"


def compare_against_oracle(
    foreplay_report: Mapping[str, Any],
    oracle: Mapping[str, Any],
    *,
    vram_mib_override: float | None = None,
) -> dict[str, Any]:
    fp_metrics = _extract_oracle_metrics(foreplay_report)
    if vram_mib_override is not None:
        fp_metrics["vram_mib"] = _finite_number(vram_mib_override, "vram_mib")
    oracle_metrics = oracle["metrics"]
    tolerances = oracle.get("tolerances") or {}

    rows: list[dict[str, Any]] = []
    failed_metrics: list[str] = []
    compared = 0

    for key, label, direction, unit in ORACLE_METRIC_SPECS:
        fp_val = fp_metrics.get(key)
        or_val = oracle_metrics.get(key)
        tol = float(tolerances.get(key, 0.0))

        if fp_val is None or or_val is None:
            rows.append(
                {
                    "metric": key,
                    "label": label,
                    "direction": direction,
                    "unit": unit,
                    "foreplay": fp_val,
                    "oracle": or_val,
                    "foreplay_str": _fmt_metric_val(key, fp_val, unit),
                    "oracle_str": _fmt_metric_val(key, or_val, unit),
                    "delta": None,
                    "ratio": None,
                    "delta_str": "N/A",
                    "tolerance": tol,
                    "status": "SKIP",
                }
            )
            continue

        compared += 1
        delta = (
            0.0
            if (math.isinf(fp_val) and math.isinf(or_val) and (fp_val > 0) == (or_val > 0))
            else (fp_val - or_val)
        )
        ratio: float | None = None
        if direction == "lower":
            passed = fp_val <= (or_val + tol)
            if key in ("frame_time_p50_ms", "frame_time_p99_ms", "vram_mib"):
                if fp_val > EPS and or_val > 0.0:
                    ratio = or_val / fp_val
                elif fp_val <= EPS and or_val <= EPS:
                    ratio = 1.0
                if ratio is not None:
                    tag = "faster" if "frame_time" in key else "less"
                    delta_str = f"{delta:+.2f} {unit} ({ratio:.2f}x {tag})"
                else:
                    delta_str = f"{delta:+.2f} {unit}".strip()
            elif key == "ui_drift_lsb":
                delta_str = f"{delta:+.3f} LSB"
            else:
                delta_str = f"{delta:+.5f}"
        else:
            passed = fp_val >= (or_val - tol)
            if math.isinf(fp_val) and not math.isinf(or_val):
                delta_str = f"+inf {unit}".strip()
            elif key == "ssim":
                delta_str = f"{delta:+.4f}"
            else:
                delta_str = f"{delta:+.2f} {unit}".strip()

        status = "PASS" if passed else "FAIL"
        if not passed:
            failed_metrics.append(key)

        rows.append(
            {
                "metric": key,
                "label": label,
                "direction": direction,
                "unit": unit,
                "foreplay": fp_val,
                "oracle": or_val,
                "foreplay_str": _fmt_metric_val(key, fp_val, unit),
                "oracle_str": _fmt_metric_val(key, or_val, unit),
                "delta": delta,
                "ratio": ratio,
                "delta_str": delta_str,
                "tolerance": tol,
                "status": status,
            }
        )

    if compared == 0:
        verdict = "INCONCLUSIVE"
        passed_all = False
    elif not failed_metrics:
        verdict = "PASS"
        passed_all = True
    else:
        verdict = "FAIL"
        passed_all = False

    return {
        "oracle_label": oracle["label"],
        "oracle_hardware": oracle.get("hardware", ""),
        "oracle_path": oracle.get("path", ""),
        "compared_metrics": compared,
        "passed_metrics": compared - len(failed_metrics),
        "failed_metrics": failed_metrics,
        "passed": passed_all,
        "verdict": verdict,
        "rows": rows,
    }


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def _evaluate_gates(metrics: dict[str, Any], thresholds: Mapping[str, Any]) -> list[dict[str, Any]]:
    gates: list[dict[str, Any]] = []

    def _add(
        gate_id: int,
        name: str,
        value_str: str,
        limit_str: str,
        passed: bool | None,
        note: str = "",
    ) -> None:
        status = "SKIP" if passed is None else ("PASS" if passed else "FAIL")
        gates.append(
            {
                "id": gate_id,
                "name": name,
                "value": value_str,
                "threshold": limit_str,
                "status": status,
                "note": note,
            }
        )

    fl = metrics["flicker"]
    if fl["mode"] == "sequence":
        ok = fl["flicker_rms"] <= thresholds["max_flicker_rms"]
        note = f"mad={fl['temporal_mad']:.5f}"
        if fl["flicker_ratio"] is not None:
            ok = ok and (fl["flicker_ratio"] <= thresholds["max_flicker_ratio"])
            note = f"ratio={fl['flicker_ratio']:.3f}x ({note})"
            lim = f"rms<={thresholds['max_flicker_rms']}, ratio<={thresholds['max_flicker_ratio']}"
        else:
            lim = f"rms<={thresholds['max_flicker_rms']}"
        _add(1, "flicker_rms / ratio", f"{fl['flicker_rms']:.5f}", lim, ok, note)
    elif fl["mode"] == "pair_delta":
        _add(
            1,
            "flicker_rms / ratio",
            f"{fl['flicker_rms']:.5f} (delta)",
            "seq>=2 for ratio",
            None,
            f"mad={fl['temporal_mad']:.5f}",
        )
    else:
        _add(1, "flicker_rms / ratio", "N/A", "seq>=2", None, "single frame")

    gh = metrics["ghost_err"]
    if gh["mode"] == "single_frame_na":
        _add(2, "ghost_err", "N/A", "ref or seq>=2", None, "single frame")
    elif gh["mode"] == "static_region_na":
        _add(2, "ghost_err", "N/A", "static_pixels>0", None, "no static pixels measured")
    else:
        ok = (gh["p99"] <= thresholds["max_ghost_err_p99"]) and (
            gh["max"] <= thresholds["max_ghost_err_max"]
        )
        _add(
            2,
            "ghost_err",
            f"p99={gh['p99']:.5f} max={gh['max']:.5f}",
            f"p99<={thresholds['max_ghost_err_p99']}, max<={thresholds['max_ghost_err_max']}",
            ok,
            f"mode={gh['mode']}",
        )

    ls = metrics["luma_stability"]
    if ls["mode"] == "single_frame":
        _add(3, "luma_stability", f"mean={ls['mean']:.4f}", "seq>=2", None, "single frame")
    else:
        ok = (ls["cv"] <= thresholds["max_luma_cv"]) and (
            ls["exposure_reversals"] <= thresholds["max_exposure_reversals"]
        )
        _add(
            3,
            "luma_stability",
            f"cv={ls['cv']:.4f} rev={ls['exposure_reversals']}",
            f"cv<={thresholds['max_luma_cv']}, rev<={thresholds['max_exposure_reversals']}",
            ok,
            f"std={ls['std']:.4f}",
        )

    hl = metrics["halo"]
    _add(
        4,
        "halo_score",
        f"{hl['halo_score']:.5f}",
        f"<={thresholds['max_halo_score']}",
        hl["halo_score"] <= thresholds["max_halo_score"],
        f"max={hl['halo_max_overshoot']:.4f}",
    )

    sb = metrics["starburst"]
    sb_note = f"sw={sb['super_white_frac']:.4f} mode={sb['mode']}"
    if sb.get("hdr_linear_measured"):
        sb_note += f" pk={sb['linear_super_white_peak']:.2f}x"
    _add(
        5,
        "starburst_energy",
        f"{sb['starburst_energy']:.4f}",
        f"<={thresholds['max_starburst_energy']}",
        sb["starburst_energy"] <= thresholds["max_starburst_energy"],
        sb_note,
    )

    br = metrics["color_br"]
    ok_br = (br["cobalt_shadow_br"] >= thresholds["min_cobalt_shadow_br"]) and (
        br["sunlit_br"] <= thresholds["max_sunlit_br"]
    )
    _add(
        6,
        "cobalt_shadow / sunlit B/R",
        f"{br['cobalt_shadow_br']:.3f} / {br['sunlit_br']:.3f}",
        f"sh>={thresholds['min_cobalt_shadow_br']}, su<={thresholds['max_sunlit_br']}",
        ok_br,
        f"split={br['br_split']:+.3f}",
    )

    ui = metrics["ui_drift"]
    if ui["status"] == "SKIP":
        _add(7, "ui_drift_lsb", "N/A", f"<={thresholds['max_ui_drift_lsb']}", None, "no mask/pair")
    else:
        _add(
            7,
            "ui_drift_lsb",
            f"{ui['ui_drift_lsb']:.3f} LSB",
            f"<={thresholds['max_ui_drift_lsb']}",
            ui["ui_drift_lsb"] <= thresholds["max_ui_drift_lsb"],
            f"px={ui['drift_pixels']}/{ui['mask_pixels']}",
        )

    nf = metrics["non_finite"]
    _add(
        8,
        "non_finite_count",
        str(nf["non_finite_count"]),
        f"<={thresholds['max_non_finite_count']}",
        nf["non_finite_count"] <= thresholds["max_non_finite_count"],
        ",".join(nf["modes"]),
    )

    gp = metrics["gpu_ms"]
    if gp["status"] == "SKIP":
        _add(
            9,
            "gpu_ms (p50/p99/fps)",
            "N/A",
            f"p99<={thresholds['max_gpu_ms_p99']}",
            None,
            "no timings",
        )
    else:
        ok_gpu = (gp["p99_ms"] <= thresholds["max_gpu_ms_p99"]) and (
            gp["non_finite_or_negative"] == 0
        )
        _add(
            9,
            "gpu_ms (p50/p99/fps)",
            f"{gp['p50_ms']:.2f}/{gp['p99_ms']:.2f}ms ({gp['fps_p50']:.1f}fps)",
            f"p99<={thresholds['max_gpu_ms_p99']}ms",
            ok_gpu,
            f"n={gp['samples']}",
        )

    hdr = metrics.get("hdr_headroom")
    if hdr is None or hdr["status"] == "SKIP":
        _add(
            10,
            "hdr_pq_headroom",
            "N/A",
            f"[{thresholds['min_hdr_peak_nits']:.0f}, {thresholds['max_hdr_peak_nits']:.0f}]nits",
            None,
            "sdr_tonemapped_input",
        )
    else:
        ok_hdr = (
            thresholds["min_hdr_peak_nits"] <= hdr["peak_nits"] <= thresholds["max_hdr_peak_nits"]
            and hdr["peak_nits"] > hdr["diffuse_white_nits"]
            and hdr["pq_headroom_stops"] > 0.0
        )
        _add(
            10,
            "hdr_pq_headroom",
            f"{hdr['peak_nits']:.1f}nits (PQ={hdr['pq_peak']:.3f}, +{hdr['pq_headroom_stops']:.2f}EV)",
            f"[{thresholds['min_hdr_peak_nits']:.0f}, {thresholds['max_hdr_peak_nits']:.0f}]nits & >dw",
            ok_hdr,
            f"sw={hdr['super_white_frac']:.4f} dw={hdr['diffuse_white_nits']:.0f}nit",
        )

    return gates


def evaluate_scorecard(
    *,
    before_paths: Sequence[Path] | None = None,
    after_paths: Sequence[Path] | None = None,
    seq_paths: Sequence[Path] | None = None,
    ref_path: Path | None = None,
    ui_mask_path: Path | None = None,
    timings_json: Path | None = None,
    thresholds: Mapping[str, Any] | None = None,
    diffuse_white_nits: float = DEFAULT_DIFFUSE_WHITE_NITS,
) -> dict[str, Any]:
    if not math.isfinite(diffuse_white_nits) or diffuse_white_nits <= 0.0:
        raise ValueError(f"--diffuse-white-nits must be finite and > 0, got {diffuse_white_nits!r}")
    merged_thresholds = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        merged_thresholds.update(thresholds)

    before_frames = [load_frame(p) for p in before_paths] if before_paths else None
    after_frames = [load_frame(p) for p in after_paths] if after_paths else None
    seq_frames = [load_frame(p) for p in seq_paths] if seq_paths else None

    if seq_frames is not None:
        target_frames = seq_frames
        target_label = "sequence"
    elif after_frames is not None:
        target_frames = after_frames
        target_label = "after"
    elif before_frames is not None:
        target_frames = before_frames
        target_label = "before"
    else:
        raise ValueError("Provide --seq-dir/--frames or --before/--after")

    hw = _ensure_matching_hw(target_frames, target_label)
    all_frames = list(target_frames)

    if before_frames is not None and before_frames is not target_frames:
        b_hw = _ensure_matching_hw(before_frames, "before")
        if b_hw != hw:
            raise ValueError(
                f"Mismatched dimensions between before {b_hw} and {target_label} {hw}"
            )
        all_frames.extend(before_frames)

    ref_frame: LoadedFrame | None = None
    if ref_path is not None:
        ref_frame = load_frame(ref_path)
        if ref_frame.rgb.shape[:2] != hw:
            raise ValueError(
                f"Mismatched dimensions between ref {ref_frame.rgb.shape[:2]} and {target_label} {hw}"
            )
        all_frames.append(ref_frame)

    ui_mask = load_mask(ui_mask_path, hw) if ui_mask_path is not None else None

    compare_before = before_frames if before_frames is not target_frames else None
    metrics: dict[str, Any] = {
        "flicker": compute_flicker(target_frames, compare_before),
        "ghost_err": compute_ghost_err(target_frames, ref_frame=ref_frame, before_frames=compare_before),
        "luma_stability": compute_luma_stability(target_frames, compare_before),
        "halo": compute_halo(target_frames),
        "starburst": compute_starburst(target_frames, diffuse_white_nits=diffuse_white_nits),
        "color_br": compute_br_ratios(target_frames),
        "ui_drift": compute_ui_drift(
            target_frames, ui_mask=ui_mask, ref_frame=ref_frame, before_frames=compare_before
        ),
        "non_finite": compute_non_finite(all_frames),
        "gpu_ms": compute_gpu_timings(timings_json),
        "hdr_headroom": compute_hdr_headroom(target_frames, diffuse_white_nits=diffuse_white_nits),
        "image_quality": compute_psnr_ssim(
            target_frames, ref_frame=ref_frame, before_frames=compare_before
        ),
    }

    before_summary: dict[str, Any] | None = None
    if compare_before is not None:
        before_summary = {
            "halo": compute_halo(compare_before),
            "starburst": compute_starburst(compare_before, diffuse_white_nits=diffuse_white_nits),
            "color_br": compute_br_ratios(compare_before),
            "luma_mean": float(np.mean([float(np.mean(_luminance(f.rgb))) for f in compare_before])),
            "hdr_headroom": compute_hdr_headroom(compare_before, diffuse_white_nits=diffuse_white_nits),
        }

    gates = _evaluate_gates(metrics, merged_thresholds)
    failed = [g for g in gates if g["status"] == "FAIL"]
    return {
        "schema_version": 1,
        "resolution": [hw[1], hw[0]],
        "frame_count": len(target_frames),
        "before_frame_count": len(compare_before) if compare_before is not None else 0,
        "has_ref": ref_frame is not None,
        "has_ui_mask": ui_mask is not None,
        "has_timings": timings_json is not None,
        "thresholds": merged_thresholds,
        "metrics": metrics,
        "before_summary": before_summary,
        "gates": gates,
        "passed": len(failed) == 0,
        "failed_gates": [g["name"] for g in failed],
    }


def format_table(report: Mapping[str, Any]) -> str:
    w, h = report["resolution"]
    lines = [
        f"Real-Video Scorecard | {w}x{h} | frames={report['frame_count']}"
        + (f" (before={report['before_frame_count']})" if report["before_frame_count"] else ""),
        "-" * 104,
        f"{'#':>2}  {'Gate':<28} {'Value':<28} {'Threshold':<26} {'Status':<6} Note",
        "-" * 104,
    ]
    for g in report["gates"]:
        lines.append(
            f"{g['id']:>2}  {g['name']:<28} {g['value']:<28} {g['threshold']:<26} "
            f"{g['status']:<6} {g['note']}"
        )
    lines.append("-" * 104)
    bs = report.get("before_summary")
    if bs is not None:
        am = report["metrics"]
        lines.append(
            "Before -> After: "
            f"halo {bs['halo']['halo_score']:.5f}->{am['halo']['halo_score']:.5f} | "
            f"starburst {bs['starburst']['starburst_energy']:.4f}->{am['starburst']['starburst_energy']:.4f} | "
            f"sh B/R {bs['color_br']['cobalt_shadow_br']:.3f}->{am['color_br']['cobalt_shadow_br']:.3f} | "
            f"su B/R {bs['color_br']['sunlit_br']:.3f}->{am['color_br']['sunlit_br']:.3f}"
        )
    verdict = "PASS" if report["passed"] else f"FAIL ({len(report['failed_gates'])} gate(s))"
    lines.append(f"Result: {verdict}")
    oc = report.get("oracle_comparison")
    if oc is not None:
        lines.append("")
        lines.append(f"Oracle Comparison vs {oc['oracle_label']}")
        lines.append("-" * 104)
        lines.append(
            f"{'Metric':<30} {'Foreplay':<18} {'Oracle':<18} {'Delta / Speedup':<28} Status"
        )
        lines.append("-" * 104)
        for row in oc["rows"]:
            lines.append(
                f"{row['label']:<30} {row['foreplay_str']:<18} {row['oracle_str']:<18} "
                f"{row['delta_str']:<28} {row['status']}"
            )
        lines.append("-" * 104)
        lines.append(
            f"Oracle Verdict: {oc['verdict']} "
            f"({oc['passed_metrics']}/{oc['compared_metrics']} compared metric(s) passed)"
        )
    return "\n".join(lines)


def format_oracle_markdown(oc: Mapping[str, Any]) -> str:
    hw = f" ({oc['oracle_hardware']})" if oc.get("oracle_hardware") else ""
    lines = [
        f"## Oracle Comparison: Foreplay vs {oc['oracle_label']}{hw}",
        "",
        "| Metric | Goal | Foreplay | Oracle | Delta / Speedup | Verdict |",
        "|---|:---:|---:|---:|---|:---:|",
    ]
    for row in oc["rows"]:
        goal = "Lower" if row["direction"] == "lower" else "Higher"
        lines.append(
            f"| {row['label']} | {goal} | `{row['foreplay_str']}` | `{row['oracle_str']}` "
            f"| `{row['delta_str']}` | **{row['status']}** |"
        )
    lines.append("")
    if oc["verdict"] == "PASS":
        lines.append(
            f"**Oracle Verdict:** PASS ({oc['passed_metrics']}/{oc['compared_metrics']} metrics)"
        )
    elif oc["verdict"] == "INCONCLUSIVE":
        lines.append("**Oracle Verdict:** INCONCLUSIVE (0 overlapping metrics)")
    else:
        lines.append(
            "**Oracle Verdict:** FAIL (" + ", ".join(oc["failed_metrics"]) + ")"
        )
    return "\n".join(lines) + "\n"


def format_markdown(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    if report.get("gates"):
        w, h = report["resolution"]
        lines.extend(
            [
                f"# Real-Video Scorecard ({w}x{h}, {report['frame_count']} frame(s))",
                "",
                "| # | Gate | Value | Threshold | Status | Note |",
                "|---:|---|---|---|:---:|---|",
            ]
        )
        for g in report["gates"]:
            lines.append(
                f"| {g['id']} | `{g['name']}` | `{g['value']}` | `{g['threshold']}` "
                f"| **{g['status']}** | {g['note']} |"
            )
        lines.append("")
        if report["passed"]:
            lines.append("**Overall:** PASS")
        else:
            lines.append("**Overall:** FAIL (" + ", ".join(report["failed_gates"]) + ")")
    oc = report.get("oracle_comparison")
    if oc is not None:
        if lines:
            lines.append("")
        lines.append(format_oracle_markdown(oc).rstrip("\n"))
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unified 10-gate real-video quality, performance, and oracle comparison scorecard."
    )
    p.add_argument("--before", type=Path, help="Before frame file or directory of frames")
    p.add_argument("--after", type=Path, help="After frame file or directory of frames")
    p.add_argument("--seq-dir", type=Path, help="Directory of ordered frames to score")
    p.add_argument("--frames", type=Path, nargs="+", help="Explicit ordered list of frame paths")
    p.add_argument("--ref", type=Path, help="Optional reference frame for ghost_err/ui_drift_lsb/PSNR/SSIM")
    p.add_argument("--ui-mask", type=Path, help="Optional mask image or .npy marking UI pixels")
    p.add_argument("--timings-json", type=Path, help="Optional JSON file with GPU frame timings")
    p.add_argument("--thresholds-json", type=Path, help="Optional JSON overrides for gate thresholds")
    p.add_argument(
        "--diffuse-white-nits",
        type=float,
        default=DEFAULT_DIFFUSE_WHITE_NITS,
        help=f"Absolute luminance (nits) of linear 1.0 diffuse white for HDR10 ST.2084 PQ metrics (default: {DEFAULT_DIFFUSE_WHITE_NITS:.0f})",
    )
    p.add_argument(
        "--foreplay-json",
        type=Path,
        help="Optional precomputed Foreplay scorecard JSON to compare against --compare-oracle without reloading frames",
    )
    p.add_argument(
        "--compare-oracle",
        type=Path,
        help="Optional oracle benchmark JSON (e.g., x17 RTX 3070 / UE 5.8 Lumen+DLSS) for side-by-side pass/fail comparison",
    )
    p.add_argument(
        "--vram-mib",
        type=float,
        default=None,
        help="Optional Foreplay resident VRAM (MiB) override for oracle comparison",
    )
    p.add_argument("--json-out", type=Path, help="Write JSON report to path")
    p.add_argument("--md-out", type=Path, help="Write Markdown report to path")
    p.add_argument(
        "--report-md",
        type=Path,
        help="Write GitHub-ready Markdown benchmark report (including oracle comparison table when --compare-oracle is set)",
    )
    p.add_argument(
        "--enforce-gates",
        action="store_true",
        help="Exit non-zero (1) if any evaluated gate or oracle comparison metric fails",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    has_frames = any([args.before, args.after, args.seq_dir, args.frames])
    if args.seq_dir and args.frames:
        parser.error("Use either --seq-dir or --frames, not both.")
    if args.foreplay_json and has_frames:
        parser.error("Use either --foreplay-json or frame inputs (--before/--after/--seq-dir/--frames), not both.")
    if not has_frames and not args.foreplay_json:
        parser.error("Provide --before/--after, --seq-dir, --frames, or --foreplay-json.")
    if args.foreplay_json and not args.compare_oracle:
        parser.error("--foreplay-json requires --compare-oracle.")

    try:
        if args.vram_mib is not None and (not math.isfinite(args.vram_mib) or args.vram_mib < 0.0):
            raise ValueError(f"--vram-mib must be finite and >= 0, got {args.vram_mib!r}")

        if args.foreplay_json:
            if not args.foreplay_json.is_file():
                raise FileNotFoundError(f"Foreplay JSON not found: {args.foreplay_json}")
            loaded = json.loads(args.foreplay_json.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("--foreplay-json must contain a JSON object")
            report: dict[str, Any] = dict(loaded)
            report.setdefault("schema_version", 1)
            report.setdefault("resolution", [0, 0])
            report.setdefault("frame_count", 0)
            report.setdefault("before_frame_count", 0)
            report.setdefault("gates", [])
            report.setdefault("failed_gates", [])
            report.setdefault("passed", True)
        else:
            before_paths = collect_paths(args.before) if args.before else None
            after_paths = collect_paths(args.after) if args.after else None
            seq_paths = None
            if args.seq_dir:
                seq_paths = collect_paths(args.seq_dir)
            elif args.frames:
                seq_paths = list(args.frames)
                if not seq_paths:
                    raise ValueError("Empty --frames list")

            thresholds = None
            if args.thresholds_json:
                thresholds = json.loads(args.thresholds_json.read_text(encoding="utf-8"))
                if not isinstance(thresholds, dict):
                    raise ValueError("--thresholds-json must contain a JSON object")

            report = evaluate_scorecard(
                before_paths=before_paths,
                after_paths=after_paths,
                seq_paths=seq_paths,
                ref_path=args.ref,
                ui_mask_path=args.ui_mask,
                timings_json=args.timings_json,
                thresholds=thresholds,
                diffuse_white_nits=args.diffuse_white_nits,
            )

        if args.compare_oracle:
            oracle = load_oracle_baseline(args.compare_oracle)
            report["oracle_comparison"] = compare_against_oracle(
                report,
                oracle,
                vram_mib_override=args.vram_mib,
            )
    except (FileNotFoundError, ValueError, json.JSONDecodeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(format_table(report))

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(_json_safe(report), indent=2) + "\n", encoding="utf-8"
        )
    md_text: str | None = None
    if args.md_out:
        md_text = format_markdown(report)
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")
    if args.report_md:
        if md_text is None:
            md_text = format_markdown(report)
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(md_text, encoding="utf-8")

    oracle_failed = bool(
        report.get("oracle_comparison") and not report["oracle_comparison"]["passed"]
    )
    if args.enforce_gates and (not report["passed"] or oracle_failed):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
