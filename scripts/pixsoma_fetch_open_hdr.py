#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""
Stage 1 Open-Data HDR Fetcher & Schema Converter for PixSoma-Cine.

Enforces docs/moonshots/pixsoma-dlss5/OPEN_SOURCE_LICENSE_LEDGER.json before
touching any remote dataset:
  - REFUSES any dataset where `allowed_for_training != true` (e.g., hdm-hdr-2014,
    aces-odt-sample-frames until provenance confirmed, NC/ND datasets, or
    per-asset/per-title unchecked archives).
  - Uses `huggingface_hub` if installed; otherwise prints the exact install and
    download plan cleanly.
  - Converts `.exr`/`.hdr`/`.png` folders (when numpy/torch/OpenEXR/PIL are
    installed) into normalized linear-HDR `.pt` sequence dicts matching
    `pixsoma_colab_train.py`'s `--data-dir` contract, with `non_finite == 0`.
  - Pure-stdlib `--smoke` mode validates ledger enforcement, rejection of
    `hdm-hdr-2014`, `aces-odt-sample-frames`, and NC/ND datasets, and schema checks.

Usage:
  python3 scripts/pixsoma_fetch_open_hdr.py --smoke
  python3 scripts/pixsoma_fetch_open_hdr.py --dry-run --dataset krea2-scene-linear-hdr
  python3 scripts/pixsoma_fetch_open_hdr.py --dataset wildrelight --out-dir /content/pixsoma_hdr --manifest /content/manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER_PATH = REPO_ROOT / "docs" / "moonshots" / "pixsoma-dlss5" / "OPEN_SOURCE_LICENSE_LEDGER.json"

REQUIRED_FRAME_KEYS = ("gbuf", "raw_hdr", "target_hdr", "biome")
GBUFFER_CHANNELS = 16


class LicenseRejectedError(RuntimeError):
    """Raised when a requested dataset is absent from the ledger or disallowed for training."""


class NonFiniteDataError(ValueError):
    """Raised when converted linear-HDR frames contain NaN or Inf values."""


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def load_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> Dict[str, Any]:
    if not ledger_path.exists():
        raise FileNotFoundError(f"License ledger not found: {ledger_path}")
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    if "datasets" not in data or not isinstance(data["datasets"], dict):
        raise ValueError(f"Malformed license ledger (missing 'datasets' object): {ledger_path}")
    return data


def _normalize_dataset_id(raw_id: str, datasets: Dict[str, Dict[str, Any]]) -> str:
    """Resolve exact key or case-insensitive match against ledger id/source."""
    if raw_id in datasets:
        return raw_id
    lowered = raw_id.strip().lower()
    for key, entry in datasets.items():
        if key.lower() == lowered or str(entry.get("source", "")).lower() == lowered:
            return key
    raise LicenseRejectedError(
        f"Dataset '{raw_id}' is NOT listed in OPEN_SOURCE_LICENSE_LEDGER.json. "
        "Add and audit its license before attempting any download."
    )


def assert_dataset_allowed(dataset_id: str, ledger: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    datasets = ledger["datasets"]
    canonical = _normalize_dataset_id(dataset_id, datasets)
    entry = datasets[canonical]
    if entry.get("allowed_for_training") is not True:
        reason = entry.get("license_status", "disallowed")
        lic = entry.get("license", "unknown")
        raise LicenseRejectedError(
            f"REFUSED dataset '{canonical}' (source={entry.get('source')}): "
            f"allowed_for_training={entry.get('allowed_for_training')} "
            f"(status={reason}, license={lic}). "
            "Inspect and clear OPEN_SOURCE_LICENSE_LEDGER.json before downloading."
        )
    return canonical, entry


def select_datasets(
    ledger: Dict[str, Any],
    requested: Optional[Sequence[str]],
) -> List[Tuple[str, Dict[str, Any]]]:
    datasets = ledger["datasets"]
    if requested:
        items: List[str] = []
        for raw in requested:
            items.extend([part.strip() for part in raw.split(",") if part.strip()])
        return [assert_dataset_allowed(item, ledger) for item in items]
    return [
        (key, entry)
        for key, entry in sorted(datasets.items())
        if entry.get("allowed_for_training") is True
    ]


def build_download_plan(
    selected: Sequence[Tuple[str, Dict[str, Any]]],
    out_dir: Path,
) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    for key, entry in selected:
        platform = str(entry.get("platform", ""))
        source = str(entry.get("source", ""))
        url = str(entry.get("url", ""))
        dest = out_dir / key
        if platform.lower() == "hugging face":
            method = "huggingface_hub.snapshot_download"
            cmd = (
                f"python3 -c \"from huggingface_hub import snapshot_download; "
                f"snapshot_download(repo_id='{source}', repo_type='dataset', local_dir='{dest}')\""
            )
        elif key == "fp-engine-hdr":
            method = "local_engine_export"
            cmd = f"# Drop self-exported reference_pt .pt sequence dicts into {dest}"
        else:
            method = "manual_verified_open_archive"
            cmd = f"# Review per-title credit/README at {url} and place cleared assets in {dest}"
        plan.append(
            {
                "id": key,
                "source": source,
                "platform": platform,
                "url": url,
                "license": entry.get("license"),
                "credit_line": entry.get("credit_line"),
                "caveats": entry.get("caveats", []),
                "allowed_for_training": True,
                "provenance_confirmed": bool(entry.get("provenance_confirmed")),
                "local_dir": str(dest),
                "method": method,
                "command": cmd,
            }
        )
    return plan


def _cap_repo_files(files: Sequence[str], max_files: Optional[int]) -> List[str]:
    """Filter temp files and deterministically cap repo file list to `max_files`."""
    clean = sorted(f for f in files if not f.endswith((".tmp", ".part")))
    if max_files is None:
        return clean
    if max_files <= 0:
        raise ValueError(f"max_files must be a positive integer, got {max_files}")
    return clean[:max_files]


def download_hf_dataset(repo_id: str, dest: Path, max_files: Optional[int] = None) -> Dict[str, Any]:
    if max_files is not None and max_files <= 0:
        raise ValueError(f"max_files must be a positive integer, got {max_files}")
    if not has_module("huggingface_hub"):
        return {
            "status": "skipped_missing_dependency",
            "install_hint": "pip install huggingface_hub",
            "max_files": max_files,
            "command": (
                f"python3 -c \"from huggingface_hub import snapshot_download; "
                f"snapshot_download(repo_id='{repo_id}', repo_type='dataset', local_dir='{dest}')\""
            ),
        }
    from huggingface_hub import HfApi, snapshot_download  # type: ignore

    dest.mkdir(parents=True, exist_ok=True)
    kwargs: Dict[str, Any] = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "local_dir": str(dest),
        "ignore_patterns": ["*.tmp", "*.part"],
    }
    capped_files: Optional[List[str]] = None
    if max_files is not None:
        repo_files = HfApi().list_repo_files(repo_id=repo_id, repo_type="dataset")
        capped_files = _cap_repo_files(repo_files, max_files)
        kwargs["allow_patterns"] = capped_files
    local_path = snapshot_download(**kwargs)
    return {
        "status": "downloaded",
        "local_path": str(local_path),
        "max_files": max_files,
        "downloaded_pattern_count": len(capped_files) if capped_files is not None else None,
    }


def count_non_finite_nested(value: Any) -> int:
    """Count NaN/Inf values in nested Python lists/tuples/scalars (pure stdlib)."""
    if isinstance(value, (int, float)):
        return 0 if math.isfinite(float(value)) else 1
    if isinstance(value, (list, tuple)):
        return sum(count_non_finite_nested(v) for v in value)
    return 0


def validate_sequence_dict(frame: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a single frame dict against pixsoma_colab_train.py's --data-dir schema."""
    missing = [k for k in REQUIRED_FRAME_KEYS if k not in frame]
    if missing:
        raise ValueError(f"Frame dict missing required keys: {missing}")

    gbuf = frame["gbuf"]
    raw_hdr = frame["raw_hdr"]
    target_hdr = frame["target_hdr"]

    for name, field in (("gbuf", gbuf), ("raw_hdr", raw_hdr), ("target_hdr", target_hdr)):
        if not isinstance(field, list):
            raise TypeError(f"Expected '{name}' to be nested Python list, got {type(field).__name__}")

    h = len(target_hdr)
    w = len(target_hdr[0]) if h > 0 else 0
    if h == 0 or w == 0:
        raise ValueError("Empty frame dimensions")
    if len(gbuf) != h or len(gbuf[0]) != w or len(gbuf[0][0]) != GBUFFER_CHANNELS:
        raise ValueError(f"Expected gbuf shape [{h}, {w}, {GBUFFER_CHANNELS}]")
    if len(raw_hdr) != h or len(raw_hdr[0]) != w or len(raw_hdr[0][0]) != 3:
        raise ValueError(f"Expected raw_hdr shape [{h}, {w}, 3]")
    if len(target_hdr[0][0]) != 3:
        raise ValueError(f"Expected target_hdr shape [{h}, {w}, 3]")

    nf = (
        count_non_finite_nested(gbuf)
        + count_non_finite_nested(raw_hdr)
        + count_non_finite_nested(target_hdr)
    )
    for mask_key in ("text_mask", "landmark_mask"):
        if mask_key not in frame:
            raise ValueError(f"Frame dict missing required mask key: '{mask_key}'")
        mask = frame[mask_key]
        if not isinstance(mask, list) or len(mask) != h or len(mask[0]) != w:
            raise ValueError(f"Expected '{mask_key}' to be nested list with shape [{h}, {w}]")
        nf += count_non_finite_nested(mask)
    if nf > 0:
        raise NonFiniteDataError(f"Detected {nf} non-finite values in frame dict (must be 0)")

    return {
        "height": h,
        "width": w,
        "gbuf_channels": GBUFFER_CHANNELS,
        "has_text_mask": True,
        "has_landmark_mask": True,
        "non_finite": 0,
    }


def _srgb_to_linear_channel(x: float) -> float:
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def _load_linear_image_numpy(img_path: Path) -> Any:
    """Load .exr/.hdr/.png as float32 [H,W,3] linear RGB using installed optional libs."""
    import numpy as np  # type: ignore

    suffix = img_path.suffix.lower()
    if suffix == ".exr":
        if has_module("OpenEXR") and has_module("Imath"):
            import Imath  # type: ignore
            import OpenEXR  # type: ignore

            exr = OpenEXR.InputFile(str(img_path))
            dw = exr.header()["dataWindow"]
            w = dw.max.x - dw.min.x + 1
            h = dw.max.y - dw.min.y + 1
            pt = Imath.PixelType(Imath.PixelType.FLOAT)
            channels = [np.frombuffer(exr.channel(c, pt), dtype=np.float32).reshape(h, w) for c in ("R", "G", "B")]
            return np.stack(channels, axis=-1)
        if has_module("imageio"):
            import imageio.v3 as iio  # type: ignore

            arr = iio.imread(img_path).astype(np.float32)
            return arr[..., :3]
        raise RuntimeError(f"Cannot read {img_path}: install OpenEXR+Imath or imageio.")

    if suffix == ".hdr":
        if has_module("imageio"):
            import imageio.v3 as iio  # type: ignore

            arr = iio.imread(img_path).astype(np.float32)
            return arr[..., :3]
        raise RuntimeError(f"Cannot read Radiance HDR {img_path}: install imageio.")

    if suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        if has_module("PIL"):
            from PIL import Image  # type: ignore

            arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
            return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4).astype(np.float32)
        raise RuntimeError(f"Cannot read {img_path}: install Pillow.")

    raise ValueError(f"Unsupported image extension: {suffix}")


def _synthesize_zero_bias_noisy_rows(
    rgb_rows: List[List[List[float]]],
    seed_key: str,
    noise_scale: float = 0.015,
) -> List[List[List[float]]]:
    """
    Synthesize zero-bias heteroscedastic sensor noise around `rgb_rows` when no
    paired low-spp render is supplied (`--input-dir`).

    Guarantees:
      - returns `[]` for empty input rows
      - rejects non-finite inputs with `NonFiniteDataError` (no silent NaN/Inf coercion)
      - deterministic output per `seed_key` (SHA-256 seeded PRNG)
      - leaves pure-black pixels (`val <= 1e-9`) and all-black channels at exact `0.0`
        so bright HDR highlights cannot bleed noise into black neighbors
      - subtracts noise mean and renormalizes per channel strictly across active
        (`val > 1e-9`) pixels so `mean(raw_hdr_c) / mean(target_c) == 1.0`
        (strictly inside [0.99, 1.01]) while preserving non-negative finite outputs
    """
    h = len(rgb_rows)
    if h == 0:
        return []
    w = len(rgb_rows[0])
    if w == 0:
        return [[] for _ in range(h)]

    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = random.Random(seed)

    # Validate finiteness and generate heteroscedastic perturbations only on active pixels.
    clean: List[List[List[float]]] = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]
    noise: List[List[List[float]]] = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]
    active_count = [0, 0, 0]
    noise_sum = [0.0, 0.0, 0.0]
    tgt_sum = [0.0, 0.0, 0.0]
    for y in range(h):
        row = rgb_rows[y]
        for x in range(w):
            px = row[x]
            for c in range(3):
                raw_v = float(px[c])
                if not math.isfinite(raw_v):
                    raise NonFiniteDataError(f"Non-finite pixel detected at ({y}, {x}, {c}): {raw_v}")
                val = max(0.0, raw_v)
                clean[y][x][c] = val
                if val > 1e-9:
                    tgt_sum[c] += val
                    active_count[c] += 1
                    sigma = noise_scale * math.sqrt(max(val, 0.01))
                    eps = rng.gauss(0.0, sigma)
                    noise[y][x][c] = eps
                    noise_sum[c] += eps

    noise_mean = [
        (noise_sum[c] / active_count[c]) if active_count[c] > 0 else 0.0
        for c in range(3)
    ]
    raw: List[List[List[float]]] = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]
    raw_sum = [0.0, 0.0, 0.0]
    for y in range(h):
        for x in range(w):
            for c in range(3):
                val = clean[y][x][c]
                if val <= 1e-9:
                    raw[y][x][c] = 0.0
                else:
                    noisy = max(0.0, val + noise[y][x][c] - noise_mean[c])
                    raw[y][x][c] = noisy
                    raw_sum[c] += noisy

    # Re-center per-channel mean strictly over active pixels after clamping at 0.0.
    scales = [1.0, 1.0, 1.0]
    for c in range(3):
        if active_count[c] > 0 and tgt_sum[c] > 1e-9 and raw_sum[c] > 1e-9:
            scales[c] = tgt_sum[c] / raw_sum[c]
    for y in range(h):
        for x in range(w):
            for c in range(3):
                if clean[y][x][c] > 1e-9:
                    v = raw[y][x][c] * scales[c]
                    if not math.isfinite(v) or v < 0.0:
                        raise NonFiniteDataError(f"Invalid synthesized value at ({y}, {x}, {c}): {v}")
                    raw[y][x][c] = v
    return raw


def build_converted_frame_dict(
    rgb_rows: List[List[List[float]]],
    dataset_key: str,
    entry: Dict[str, Any],
    source_file: str,
    raw_hdr_rows: Optional[List[List[List[float]]]] = None,
) -> Dict[str, Any]:
    """
    Build a schema-compliant frame dict using nested Python lists and zero-filled masks.

    FALLBACK STUB NOTICE: When no paired low-spp render is supplied via `raw_hdr_rows`
    (`--input-dir`), `raw_hdr` is synthesized as zero-bias heteroscedastic sensor noise
    `(rgb + zero_mean_sensor_noise).clamp(min=0.0)` with exact per-channel mean preservation
    (`mean(raw_hdr_c) / mean(rgb_c) == 1.0`) to avoid baking exposure bias into denoiser
    weights. Replace with real paired low-spp renders before final denoising evaluation.
    """
    h = len(rgb_rows)
    w = len(rgb_rows[0]) if h > 0 else 0
    if h == 0 or w == 0:
        raise ValueError("Empty image rows")
    gbuf: List[List[List[float]]] = []
    target_hdr: List[List[List[float]]] = []
    used_fallback_stub = raw_hdr_rows is None
    synth_raw = (
        _synthesize_zero_bias_noisy_rows(rgb_rows, seed_key=f"{dataset_key}:{source_file}")
        if used_fallback_stub
        else None
    )
    raw_hdr: List[List[List[float]]] = []
    for y in range(h):
        g_row: List[List[float]] = []
        r_row: List[List[float]] = []
        t_row: List[List[float]] = []
        for x in range(w):
            r, g, b = (max(0.0, float(v)) for v in rgb_rows[y][x])
            peak = max(r, g, b, 1e-4)
            alb_r = min(1.0, max(0.0, r / peak))
            alb_g = min(1.0, max(0.0, g / peak))
            alb_b = min(1.0, max(0.0, b / peak))
            g_row.append(
                [
                    r * 0.85, g * 0.85, b * 0.85,  # direct(3)
                    r * 0.15, g * 0.15, b * 0.15,  # soma_gi(3)
                    alb_r, alb_g, alb_b,           # albedo(3)
                    0.0, 0.0, 1.0,                 # normal(3)
                    0.5, 0.5, 0.0, 0.0,            # depth(1), roughness/metallic(2), flag(1)
                ]
            )
            if used_fallback_stub:
                assert synth_raw is not None
                sr, sg, sb = synth_raw[y][x]
                r_row.append([sr, sg, sb])
            else:
                rr, rg, rb = (max(0.0, float(v)) for v in raw_hdr_rows[y][x])  # type: ignore[index]
                r_row.append([rr, rg, rb])
            t_row.append([r, g, b])
        gbuf.append(g_row)
        raw_hdr.append(r_row)
        target_hdr.append(t_row)

    zero_mask = [[0.0] * w for _ in range(h)]
    item: Dict[str, Any] = {
        "gbuf": gbuf,
        "raw_hdr": raw_hdr,
        "target_hdr": target_hdr,
        "text_mask": [row[:] for row in zero_mask],
        "landmark_mask": zero_mask,
        "raw_hdr_is_fallback_stub": used_fallback_stub,
        "biome": f"open:{dataset_key}",
        "dataset": dataset_key,
        "license": entry.get("license"),
        "credit_line": entry.get("credit_line"),
        "source_file": source_file,
    }
    validate_sequence_dict(item)
    return item


def convert_folder_to_pt(
    src_dir: Path,
    out_dir: Path,
    dataset_key: str,
    entry: Dict[str, Any],
    max_items: int = 200,
    input_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Convert .exr/.hdr/.png frames into normalized linear-HDR .pt dicts matching
    `pixsoma_colab_train.py`'s nested-list schema (including zero-filled `text_mask`
    and `landmark_mask`).

    FALLBACK STUB NOTICE: If `input_dir` (paired low-spp renders sharing filenames)
    is omitted, `raw_hdr` falls back to zero-bias noisy input with exact per-channel
    mean preservation (`raw_hdr_is_fallback_stub=True`).
    """
    if max_items < 0:
        raise ValueError(f"max_items must be non-negative, got {max_items}")
    if not (has_module("numpy") and has_module("torch")):
        return {
            "status": "skipped_missing_dependency",
            "install_hint": "pip install numpy torch OpenEXR Imath imageio Pillow",
            "src_dir": str(src_dir),
            "converted": 0,
            "max_items": max_items,
            "raw_hdr_is_fallback_stub": input_dir is None,
        }

    import numpy as np  # type: ignore
    import torch  # type: ignore

    exts = {".exr", ".hdr", ".png"}
    files = sorted(p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)[:max_items]
    out_dir.mkdir(parents=True, exist_ok=True)
    converted = 0
    used_stub_count = 0
    for idx, img_path in enumerate(files):
        rgb = _load_linear_image_numpy(img_path)
        if not bool(np.isfinite(rgb).all()):
            raise NonFiniteDataError(f"Non-finite pixel detected in {img_path}")
        rgb = np.maximum(rgb, 0.0).astype(np.float32)

        raw_rows: Optional[List[List[List[float]]]] = None
        if input_dir is not None:
            paired_path = input_dir / img_path.name
            if paired_path.is_file():
                paired_rgb = _load_linear_image_numpy(paired_path)
                if not bool(np.isfinite(paired_rgb).all()):
                    raise NonFiniteDataError(f"Non-finite pixel detected in {paired_path}")
                raw_rows = np.maximum(paired_rgb, 0.0).astype(np.float32).tolist()

        # Emit nested Python lists + zero-filled [H][W] masks for strict evaluator parity.
        item = build_converted_frame_dict(
            rgb.tolist(),
            dataset_key=dataset_key,
            entry=entry,
            source_file=img_path.name,
            raw_hdr_rows=raw_rows,
        )
        if item["raw_hdr_is_fallback_stub"]:
            used_stub_count += 1
        torch.save(item, out_dir / f"{dataset_key}_{idx:04d}.pt")
        converted += 1

    return {
        "status": "converted",
        "converted": converted,
        "max_items": max_items,
        "non_finite": 0,
        "fallback_stub_frames": used_stub_count,
        "out_dir": str(out_dir),
    }


def run_zero_bias_self_test() -> Dict[str, Any]:
    """Verify zero-bias synthetic fallback preserves per-channel means within [0.99, 1.01]."""
    h, w = 32, 32
    cases = [
        ("dark_0.02", 0.02),
        ("mid_grey_0.18", 0.18),
        ("bright_1.50", 1.50),
    ]
    ratios: Dict[str, List[float]] = {}
    for label, level in cases:
        target = [[[level, level, level] for _ in range(w)] for _ in range(h)]
        raw_a = _synthesize_zero_bias_noisy_rows(target, seed_key=f"selftest:{label}")
        raw_b = _synthesize_zero_bias_noisy_rows(target, seed_key=f"selftest:{label}")
        if raw_a != raw_b:
            raise ValueError(f"SELF-TEST FAIL: non-deterministic noise for {label}")
        n_px = h * w
        ch_ratios: List[float] = []
        ch_vars: List[float] = []
        for c in range(3):
            vals = [raw_a[y][x][c] for y in range(h) for x in range(w)]
            if any((not math.isfinite(v)) or v < 0.0 for v in vals):
                raise ValueError(f"SELF-TEST FAIL: invalid pixel value in {label} ch={c}")
            mean_v = sum(vals) / n_px
            ratio = mean_v / level
            if not (0.99 <= ratio <= 1.01):
                raise ValueError(
                    f"SELF-TEST FAIL: {label} ch={c} mean(raw)/mean(rgb)={ratio:.6f} outside [0.99, 1.01]"
                )
            var_v = sum((v - mean_v) ** 2 for v in vals) / n_px
            ch_ratios.append(round(ratio, 6))
            ch_vars.append(var_v)
        if max(ch_vars) <= 1e-8:
            raise ValueError(f"SELF-TEST FAIL: noise variance collapsed to zero for {label}")
        ratios[label] = ch_ratios
    # Empty input must return empty list cleanly.
    if _synthesize_zero_bias_noisy_rows([], seed_key="selftest:empty") != []:
        raise ValueError("SELF-TEST FAIL: empty input did not return []")

    # Non-finite input must be rejected instead of silently coerced to 0.0.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_target = [[[bad_val, 0.18, 0.18]]]
        caught = False
        try:
            _synthesize_zero_bias_noisy_rows(bad_target, seed_key="selftest:nonfinite")
        except NonFiniteDataError:
            caught = True
        if not caught:
            raise ValueError(f"SELF-TEST FAIL: non-finite input {bad_val} was not rejected")

    # Pure black edge case must remain strictly exact 0.0 on every pixel/channel.
    zero_target = [[[0.0, 0.0, 0.0] for _ in range(8)] for _ in range(8)]
    zero_raw = _synthesize_zero_bias_noisy_rows(zero_target, seed_key="selftest:black")
    if count_non_finite_nested(zero_raw) != 0:
        raise ValueError("SELF-TEST FAIL: non-finite values on black target")
    if not all(v == 0.0 for row in zero_raw for px in row for v in px):
        raise ValueError("SELF-TEST FAIL: pure black target did not stay strictly 0.0")

    # Huge HDR highlight on black: bright pixel at (0,0) must not bleed noise into black neighbors.
    spike_target = [[[0.0, 0.0, 0.0] for _ in range(8)] for _ in range(8)]
    spike_target[0][0] = [1.0e6, 1.0e6, 1.0e6]
    spike_raw = _synthesize_zero_bias_noisy_rows(spike_target, seed_key="selftest:hdr_spike")
    for y in range(8):
        for x in range(8):
            for c in range(3):
                v = spike_raw[y][x][c]
                if not math.isfinite(v) or v < 0.0:
                    raise ValueError(f"SELF-TEST FAIL: invalid hdr_spike value at ({y},{x},{c}): {v}")
                if (y, x) != (0, 0) and v != 0.0:
                    raise ValueError(f"SELF-TEST FAIL: HDR highlight bled into black neighbor ({y},{x},{c}): {v}")

    print(f"[SELF-TEST PASS] zero_bias_mean_ratios={ratios} | black_exact_zero=True | hdr_spike_isolated=True | non_finite_rejected=True")
    return ratios


def run_smoke(ledger_path: Path) -> int:
    """Pure-stdlib verification of ledger enforcement, blocked datasets, and schema validation."""
    ledger = load_ledger(ledger_path)
    datasets = ledger["datasets"]

    # 1. Must refuse banned / unconfirmed / NC-ND / unchecked datasets
    must_refuse = [
        "hdm-hdr-2014",
        "HdM-HDR-2014",
        "aces-odt-sample-frames",
        "netflix-sparks",
        "cinetechbench",
        "cinematika",
        "blender-studio-open-movies",
        "loc-national-screening-room",
        "unknown-pirated-dataset",
    ]
    refused_ok: List[str] = []
    for bad in must_refuse:
        try:
            assert_dataset_allowed(bad, ledger)
        except LicenseRejectedError:
            refused_ok.append(bad)
        else:
            raise ValueError(f"SMOKE FAIL: disallowed dataset '{bad}' was NOT refused!")

    # 2. Must accept verified open datasets and build dry-run plan
    selected = select_datasets(ledger, ["krea2-scene-linear-hdr", "wildrelight", "s2r-hdr", "fp-engine-hdr"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        plan = build_download_plan(selected, tmp_path / "open_hdr")
        if len(plan) != 4:
            raise ValueError(f"Expected 4 plan entries, got {len(plan)}")
        if not all(p["allowed_for_training"] is True for p in plan):
            raise ValueError("Plan contained non-allowed dataset")
        manifest_path = tmp_path / "fetch_manifest.json"
        manifest_path.write_text(json.dumps({"verified_date": ledger.get("verified_date"), "plan": plan}, indent=2) + "\n", encoding="utf-8")
        if not manifest_path.exists():
            raise ValueError("Manifest file was not written")

    # 3. Validate sequence schema, nested list types, masks & non_finite == 0 guard
    h, w = 4, 4
    rgb_rows = [[[0.20, 0.19, 0.18] for _ in range(w)] for _ in range(h)]
    valid_frame = build_converted_frame_dict(
        rgb_rows,
        dataset_key="krea2-scene-linear-hdr",
        entry=datasets["krea2-scene-linear-hdr"],
        source_file="smoke.exr",
    )
    if not (isinstance(valid_frame["gbuf"], list) and isinstance(valid_frame["raw_hdr"], list) and isinstance(valid_frame["target_hdr"], list)):
        raise ValueError("Converted frame fields must be nested Python lists")
    if valid_frame["raw_hdr_is_fallback_stub"] is not True:
        raise ValueError("Expected fallback stub marker when raw_hdr_rows is omitted")
    if len(valid_frame["text_mask"]) != h or len(valid_frame["text_mask"][0]) != w:
        raise ValueError("Invalid text_mask dimensions")
    if len(valid_frame["landmark_mask"]) != h or len(valid_frame["landmark_mask"][0]) != w:
        raise ValueError("Invalid landmark_mask dimensions")
    schema_stats = validate_sequence_dict(valid_frame)
    if schema_stats["non_finite"] != 0 or schema_stats["gbuf_channels"] != 16:
        raise ValueError(f"Unexpected schema stats: {schema_stats}")
    run_zero_bias_self_test()

    # Missing masks must be rejected by validator
    no_mask_frame = {k: v for k, v in valid_frame.items() if k not in ("text_mask", "landmark_mask")}
    mask_err_caught = False
    try:
        validate_sequence_dict(no_mask_frame)
    except ValueError:
        mask_err_caught = True
    if not mask_err_caught:
        raise ValueError("SMOKE FAIL: missing masks were not rejected!")

    # max_files capping helper check
    capped = _cap_repo_files(["z.exr", "a.exr", "b.tmp", "c.exr", "d.part", "e.exr"], 2)
    if capped != ["a.exr", "c.exr"]:
        raise ValueError(f"SMOKE FAIL: _cap_repo_files mismatch: {capped}")

    bad_frame = {
        **valid_frame,
        "target_hdr": [[[float("nan"), 0.1, 0.1] for _ in range(w)] for _ in range(h)],
    }
    nan_caught = False
    try:
        validate_sequence_dict(bad_frame)
    except NonFiniteDataError:
        nan_caught = True
    if not nan_caught:
        raise ValueError("SMOKE FAIL: non-finite guard did not reject NaN frame!")

    print(
        f"[SMOKE PASS] pixsoma_fetch_open_hdr | ledger_entries={len(datasets)} | "
        f"refused={len(refused_ok)}/{len(must_refuse)} (incl. HdM-HDR-2014, aces-odt & netflix-sparks) | "
        f"allowed_plan={len(plan)} | schema_ok=True | masks_ok=True | max_files_cap_ok=True | non_finite_guard=True"
    )
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 Open-Data HDR Fetcher for PixSoma-Cine (MPL-2.0)")
    p.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH, help="Path to OPEN_SOURCE_LICENSE_LEDGER.json")
    p.add_argument("--dataset", action="append", default=None, help="Dataset ID(s) to fetch/plan (repeatable or comma-separated)")
    p.add_argument("--out-dir", type=Path, default=Path("pixsoma_open_hdr"), help="Destination directory for downloads / .pt outputs")
    p.add_argument("--manifest", type=Path, default=None, help="Write JSON manifest here (default: <out-dir>/fetch_manifest.json)")
    p.add_argument("--convert-dir", type=Path, default=None, help="Optional folder of .exr/.hdr/.png target frames to convert to .pt")
    p.add_argument("--input-dir", type=Path, default=None, help="Optional paired low-spp raw_hdr folder (if omitted, raw_hdr uses zero-bias noisy stub)")
    p.add_argument("--max-files", type=int, default=None, help="Maximum repository files to download from Hugging Face (enforced via allow_patterns)")
    p.add_argument("--max-items", type=int, default=200, help="Maximum images to convert when --convert-dir is given")
    p.add_argument("--dry-run", action="store_true", help="Print install + download plan without downloading")
    p.add_argument("--self-test", action="store_true", help="Run zero-bias fallback mean-preservation self-test")
    p.add_argument("--smoke", action="store_true", help="Run pure-stdlib license/schema smoke verification")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_zero_bias_self_test()
        return 0
    if args.smoke:
        return run_smoke(args.ledger)

    ledger = load_ledger(args.ledger)
    try:
        selected = select_datasets(ledger, args.dataset)
    except LicenseRejectedError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    plan = build_download_plan(selected, args.out_dir)
    results: List[Dict[str, Any]] = []
    hf_installed = has_module("huggingface_hub")

    for item in plan:
        print(f"[ALLOW] {item['id']} ({item['license']}) -> {item['local_dir']}")
        if item["caveats"]:
            for caveat in item["caveats"]:
                print(f"        caveat: {caveat}")
        if args.dry_run or item["method"] != "huggingface_hub.snapshot_download":
            print(f"        plan: {item['command']}")
            results.append({"id": item["id"], "status": "planned_dry_run" if args.dry_run else "manual_or_local"})
        elif not hf_installed:
            print("        install: pip install huggingface_hub")
            print(f"        plan: {item['command']}")
            results.append({"id": item["id"], "status": "skipped_missing_huggingface_hub"})
        else:
            dl = download_hf_dataset(item["source"], Path(item["local_dir"]), max_files=args.max_files)
            results.append({"id": item["id"], **dl})

    conversion: Optional[Dict[str, Any]] = None
    if args.convert_dir is not None:
        ds_key, ds_entry = selected[0]
        conversion = convert_folder_to_pt(
            args.convert_dir,
            args.out_dir / "pt_pairs",
            ds_key,
            ds_entry,
            max_items=args.max_items,
            input_dir=args.input_dir,
        )
        print(f"[CONVERT] {conversion}")

    manifest_path = args.manifest or (args.out_dir / "fetch_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "ledger_path": str(args.ledger),
        "verified_date": ledger.get("verified_date"),
        "dry_run": bool(args.dry_run),
        "max_files": args.max_files,
        "max_items": args.max_items,
        "huggingface_hub_installed": hf_installed,
        "plan": plan,
        "results": results,
        "conversion": conversion,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
