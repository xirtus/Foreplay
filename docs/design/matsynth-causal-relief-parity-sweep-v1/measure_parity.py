#!/usr/bin/env python3
"""Measure LDR SSIM/PSNR between fernbank_holoprism.png and fernbank_gaussian.png.

Protocol is the same ffmpeg filter chain used for the corrected after-height-fix baseline:

  full frame:  ffmpeg -i holoprism.png -i gaussian.png -lavfi ssim -f null -
  central crop: [0:v]crop=200:140:60:50[a];[1:v]crop=200:140:60:50[b];[a][b]ssim

Usage: python3 measure_parity.py <sweep-dir>

Writes <sweep-dir>/sweep_metrics.json and prints a Markdown table. Only the Python standard
library and ffmpeg are required. Non-finite PSNR (identical images) is serialized as the string
"inf".
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

CROP = "200:140:60:50"
FILTER_CROP = f"[0:v]crop={CROP}[a];[1:v]crop={CROP}[b];[a][b]"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_ffmpeg(a: Path, b: Path, filter_name: str, crop: bool) -> tuple[float, str]:
    graph = f"{FILTER_CROP}{filter_name}" if crop else filter_name
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(a),
        "-i",
        str(b),
        "-lavfi",
        graph,
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = result.stderr
    if filter_name == "ssim":
        match = re.search(r"All:([0-9.]+)", output)
    else:
        match = re.search(r"average:([0-9.]+|inf)", output)
    if not match:
        raise RuntimeError(f"could not parse ffmpeg {filter_name} output:\n{output}")
    value = match.group(1)
    return (float(value) if value != "inf" else float("inf")), " ".join(command)


def central_crop_mean_luma(path: Path) -> tuple[float, list[int]]:
    """Mean sRGB-encoded RGB and BT.709 luma over the central tile crop (0-255 scale)."""
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        f"crop={CROP},scale=1:1:flags=area",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    result = subprocess.run(command, capture_output=True, check=True)
    rgb = list(result.stdout[:3])
    luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return round(luma, 3), rgb


def measure_dir(directory: Path) -> dict:
    holoprism = directory / "fernbank_holoprism.png"
    gaussian = directory / "fernbank_gaussian.png"
    if not (holoprism.is_file() and gaussian.is_file()):
        raise FileNotFoundError(f"missing PNG pair in {directory}")
    full_ssim, full_ssim_command = run_ffmpeg(holoprism, gaussian, "ssim", crop=False)
    full_psnr, full_psnr_command = run_ffmpeg(holoprism, gaussian, "psnr", crop=False)
    crop_ssim, crop_ssim_command = run_ffmpeg(holoprism, gaussian, "ssim", crop=True)
    crop_psnr, crop_psnr_command = run_ffmpeg(holoprism, gaussian, "psnr", crop=True)
    holo_luma, holo_rgb = central_crop_mean_luma(holoprism)
    gauss_luma, gauss_rgb = central_crop_mean_luma(gaussian)
    entry = {
        "label": directory.name,
        "directory": directory.name,
        "full_frame_ssim": full_ssim,
        "full_frame_psnr_db": full_psnr if full_psnr != float("inf") else "inf",
        "central_200x140_at_60_50_ssim": crop_ssim,
        "central_200x140_at_60_50_psnr_db": crop_psnr if crop_psnr != float("inf") else "inf",
        "central_crop_mean_luma_8bit": {"holoprism": holo_luma, "gaussian": gauss_luma},
        "central_crop_mean_rgb_8bit": {"holoprism": holo_rgb, "gaussian": gauss_rgb},
        "artifacts": {
            name: sha256(directory / name)
            for name in (
                "fernbank_holoprism.png",
                "fernbank_gaussian.png",
                "fernbank_holoprism.hdr",
                "fernbank_gaussian.hdr",
                "fernbank_gaussian_depth_delta.png",
                "gaussian_relief_receipt.json",
            )
            if (directory / name).is_file()
        },
        "ffmpeg_commands": {
            "full_frame_ssim": full_ssim_command,
            "full_frame_psnr": full_psnr_command,
            "central_crop_ssim": crop_ssim_command,
            "central_crop_psnr": crop_psnr_command,
        },
    }
    receipt_path = directory / "gaussian_relief_receipt.json"
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        for key in (
            "requested_lobe_budget",
            "effective_lobe_budget",
            "lobe_budget_cap",
            "lobe_budget_clamped",
            "height_amplitude_m",
            "accepted_pixels",
            "accepted_pixels_hdr_delta_over_0_002",
            "shared_depth_changed_pixels",
            "shared_depth_max_ndc_error",
            "gaussian_minus_macro_ray_distance_rms_m",
            "gaussian_minus_macro_ray_distance_max_abs_m",
            "authored_height_bounds_m",
            "fit_diagnostics",
        ):
            if key in receipt:
                entry[key] = receipt[key]
    return entry


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    sweep_dir = Path(sys.argv[1]).resolve()
    directories = sorted(
        (entry for entry in sweep_dir.iterdir() if entry.is_dir() and entry.name.startswith(("lobes-", "amp-"))),
        key=lambda entry: entry.name,
    )
    entries = [measure_dir(directory) for directory in directories]
    payload = {
        "schema": "foreplay.matsynth-causal-relief-parity-sweep-metrics.v1",
        "protocol": "ffmpeg ssim/psnr on the sRGB PNG pair; central crop 200x140 at offset (60,50)",
        "measurements": entries,
    }
    (sweep_dir / "sweep_metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        "| dir | requested lobes | effective lobes | fitted | height amp (m) | SSIM full | PSNR full (dB) | SSIM crop | PSNR crop (dB) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for entry in entries:
        requested = entry.get("requested_lobe_budget", "?")
        effective = entry.get("effective_lobe_budget", "?")
        fitted = entry.get("fit_diagnostics", {}).get("fitted_lobe_count", "?")
        amp = entry.get("height_amplitude_m", "?")
        print(
            f"| {entry['label']} | {requested} | {effective} | {fitted} | {amp} | "
            f"{entry['full_frame_ssim']:.6f} | {entry['full_frame_psnr_db']} | "
            f"{entry['central_200x140_at_60_50_ssim']:.6f} | "
            f"{entry['central_200x140_at_60_50_psnr_db']} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
