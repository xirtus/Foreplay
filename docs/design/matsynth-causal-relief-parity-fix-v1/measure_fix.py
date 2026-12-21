#!/usr/bin/env python3
"""Measure the MatSynth causal-relief slope-heuristic fix against the stored baseline.

Protocol is the same ffmpeg filter chain used by the after-height-fix baseline and the
parity sweep:

  full frame:  ffmpeg -i holoprism.png -i gaussian.png -lavfi ssim -f null -
  central crop: [0:v]crop=200:140:60:50[a];[1:v]crop=200:140:60:50[b];[a][b]ssim

Usage: python3 measure_fix.py [fix-dir]

Writes <fix-dir>/fix_metrics.json and prints a Markdown table. Only the Python standard
library and ffmpeg are required. Non-finite PSNR (identical images) is serialized as "inf".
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
BASELINE_NAME = "matsynth-causal-relief-parity-sweep-v1"
FIXED_CAPTURE = "lobes-24"
RECEIPT_KEYS = (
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
)
ARTIFACT_NAMES = (
    "fernbank_holoprism.png",
    "fernbank_gaussian.png",
    "fernbank_holoprism.hdr",
    "fernbank_gaussian.hdr",
    "fernbank_gaussian_depth_delta.png",
    "gaussian_relief_receipt.json",
)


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


def pair_metrics(holoprism: Path, gaussian: Path) -> dict:
    full_ssim, full_ssim_command = run_ffmpeg(holoprism, gaussian, "ssim", crop=False)
    full_psnr, full_psnr_command = run_ffmpeg(holoprism, gaussian, "psnr", crop=False)
    crop_ssim, crop_ssim_command = run_ffmpeg(holoprism, gaussian, "ssim", crop=True)
    crop_psnr, crop_psnr_command = run_ffmpeg(holoprism, gaussian, "psnr", crop=True)
    holo_luma, holo_rgb = central_crop_mean_luma(holoprism)
    gauss_luma, gauss_rgb = central_crop_mean_luma(gaussian)
    return {
        "full_frame_ssim": full_ssim,
        "full_frame_psnr_db": full_psnr if full_psnr != float("inf") else "inf",
        "central_200x140_at_60_50_ssim": crop_ssim,
        "central_200x140_at_60_50_psnr_db": crop_psnr if crop_psnr != float("inf") else "inf",
        "central_crop_mean_luma_8bit": {"holoprism": holo_luma, "gaussian": gauss_luma},
        "central_crop_mean_rgb_8bit": {"holoprism": holo_rgb, "gaussian": gauss_rgb},
        "ffmpeg_commands": {
            "full_frame_ssim": full_ssim_command,
            "full_frame_psnr": full_psnr_command,
            "central_crop_ssim": crop_ssim_command,
            "central_crop_psnr": crop_psnr_command,
        },
    }


def receipt_fields(directory: Path) -> dict:
    receipt_path = directory / "gaussian_relief_receipt.json"
    if not receipt_path.is_file():
        return {}
    receipt = json.loads(receipt_path.read_text())
    return {key: receipt[key] for key in RECEIPT_KEYS if key in receipt}


def artifact_hashes(directory: Path) -> dict:
    return {
        name: sha256(directory / name)
        for name in ARTIFACT_NAMES
        if (directory / name).is_file()
    }


def delta(after: dict, before: dict) -> dict:
    def diff(key: str):
        a, b = after.get(key), before.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return round(float(a) - float(b), 6)
        return None

    return {
        "full_frame_ssim": diff("full_frame_ssim"),
        "full_frame_psnr_db": diff("full_frame_psnr_db"),
        "central_200x140_at_60_50_ssim": diff("central_200x140_at_60_50_ssim"),
        "central_200x140_at_60_50_psnr_db": diff("central_200x140_at_60_50_psnr_db"),
    }


def main() -> int:
    here = Path(__file__).resolve().parent
    if len(sys.argv) == 2:
        here = Path(sys.argv[1]).resolve()
    fixed = here / FIXED_CAPTURE
    baseline = here.parent / BASELINE_NAME / "lobes-24"
    for directory in (fixed, baseline):
        if not (directory / "fernbank_holoprism.png").is_file():
            raise FileNotFoundError(f"missing capture PNGs in {directory}")

    baseline_pair = pair_metrics(
        baseline / "fernbank_holoprism.png", baseline / "fernbank_gaussian.png"
    )
    fixed_pair = pair_metrics(fixed / "fernbank_holoprism.png", fixed / "fernbank_gaussian.png")
    fixed_vs_stored_holo = pair_metrics(
        baseline / "fernbank_holoprism.png", fixed / "fernbank_gaussian.png"
    )
    holo_drift = pair_metrics(
        baseline / "fernbank_holoprism.png", fixed / "fernbank_holoprism.png"
    )
    gaussian_drift = pair_metrics(
        baseline / "fernbank_gaussian.png", fixed / "fernbank_gaussian.png"
    )

    budget_check = {}
    for directory in sorted(here.glob("lobes-*")):
        if not (directory / "fernbank_holoprism.png").is_file():
            continue
        budget_check[directory.name] = {
            "pair": pair_metrics(
                directory / "fernbank_holoprism.png", directory / "fernbank_gaussian.png"
            ),
            "receipt": receipt_fields(directory),
            "artifacts": artifact_hashes(directory),
        }

    payload = {
        "schema": "foreplay.matsynth-causal-relief-parity-fix-metrics.v1",
        "protocol": (
            "ffmpeg ssim/psnr on the sRGB PNG pair; full 320x240; central crop "
            "200x140 at offset (60,50); mean luma over that crop"
        ),
        "stored_baseline": {
            "directory": str(baseline.relative_to(here.parent)),
            "pair": baseline_pair,
            "artifacts": artifact_hashes(baseline),
            "receipt": receipt_fields(baseline),
        },
        "fixed_capture": {
            "directory": FIXED_CAPTURE,
            "pair": fixed_pair,
            "artifacts": artifact_hashes(fixed),
            "receipt": receipt_fields(fixed),
        },
        "fixed_gaussian_vs_stored_baseline_holoprism": fixed_vs_stored_holo,
        "fixed_holoprism_drift_vs_stored_baseline_holoprism": holo_drift,
        "fixed_gaussian_drift_vs_stored_baseline_gaussian": gaussian_drift,
        "delta_fixed_pair_minus_stored_baseline_pair": delta(fixed_pair, baseline_pair),
        "delta_fixed_gaussian_vs_stored_holoprism": delta(
            fixed_vs_stored_holo, baseline_pair
        ),
        "fixed_lobe_budget_check": budget_check,
    }
    (here / "fix_metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    print(
        "| pair | SSIM full | PSNR full (dB) | SSIM crop | PSNR crop (dB) | crop mean luma Holo / Gauss |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for label, pair in (
        ("stored baseline (old shader)", baseline_pair),
        ("fixed (new shader, same capture)", fixed_pair),
        ("fixed Gaussian vs stored Holo", fixed_vs_stored_holo),
        ("fixed Holo vs stored Holo (drift)", holo_drift),
        ("fixed Gaussian vs stored Gauss (drift)", gaussian_drift),
    ):
        luma = pair["central_crop_mean_luma_8bit"]
        print(
            f"| {label} | {pair['full_frame_ssim']:.6f} | {pair['full_frame_psnr_db']} | "
            f"{pair['central_200x140_at_60_50_ssim']:.6f} | "
            f"{pair['central_200x140_at_60_50_psnr_db']} | "
            f"{luma['holoprism']} / {luma['gaussian']} |"
        )
    for key in ("accepted_pixels", "shared_depth_max_ndc_error"):
        print(f"{key}: baseline={baseline_pair and receipt_fields(baseline).get(key)} "
              f"fixed={receipt_fields(fixed).get(key)}")
    if budget_check:
        print()
        print("| fixed-shader lobes | accepted px | SSIM full | PSNR full (dB) | SSIM crop | PSNR crop (dB) | crop mean luma Holo / Gauss |")
        print("|---:|---:|---:|---:|---:|---:|---:|")
        for name, entry in budget_check.items():
            pair = entry["pair"]
            luma = pair["central_crop_mean_luma_8bit"]
            print(
                f"| {name} | {entry['receipt'].get('accepted_pixels')} | "
                f"{pair['full_frame_ssim']:.6f} | {pair['full_frame_psnr_db']} | "
                f"{pair['central_200x140_at_60_50_ssim']:.6f} | "
                f"{pair['central_200x140_at_60_50_psnr_db']} | "
                f"{luma['holoprism']} / {luma['gaussian']} |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
