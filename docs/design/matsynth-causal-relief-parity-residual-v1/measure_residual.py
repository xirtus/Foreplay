#!/usr/bin/env python3
"""Measure the MatSynth causal-relief residual parity captures.

Same protocol as the Wave C fix (measure_fix.py): ffmpeg 9.0.2 ssim/psnr on the sRGB
PNG pair, full 320x240 and central crop 200x140 at offset (60,50), plus mean luma over
the crop.

Each `<name>/` capture directory under this document is measured as a pair (new Holo
vs new Gaussian). The new Gaussian is also compared against the stored pre-fix Holo
baseline (parity-sweep-v1/lobes-24) and against the Wave C fixed Holo reference
(parity-fix-v1/lobes-24) so reference drift is explicit.

Usage: python3 measure_residual.py [residual-dir]
Writes <residual-dir>/residual_metrics.json.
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
    "accepted_max_abs_local_height_m",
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
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", str(a), "-i", str(b),
        "-lavfi", graph, "-f", "null", "-",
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
    return (
        float(value) if value != "inf" else float("inf"),
        " ".join(command),
    )


def central_crop_mean_luma(path: Path) -> tuple[float, list[int]]:
    command = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", f"crop={CROP},scale=1:1:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    result = subprocess.run(command, capture_output=True, check=True)
    rgb = list(result.stdout[:3])
    luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return round(luma, 3), rgb


def pair_metrics(holoprism: Path, gaussian: Path) -> dict:
    full_ssim, full_ssim_cmd = run_ffmpeg(holoprism, gaussian, "ssim", False)
    full_psnr, full_psnr_cmd = run_ffmpeg(holoprism, gaussian, "psnr", False)
    crop_ssim, crop_ssim_cmd = run_ffmpeg(holoprism, gaussian, "ssim", True)
    crop_psnr, crop_psnr_cmd = run_ffmpeg(holoprism, gaussian, "psnr", True)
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
            "full_frame_ssim": full_ssim_cmd,
            "full_frame_psnr": full_psnr_cmd,
            "central_crop_ssim": crop_ssim_cmd,
            "central_crop_psnr": crop_psnr_cmd,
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


def main() -> int:
    here = Path(__file__).resolve().parent
    if len(sys.argv) == 2:
        here = Path(sys.argv[1]).resolve()
    stored = here.parent / "matsynth-causal-relief-parity-sweep-v1" / "lobes-24"
    wave_c = here.parent / "matsynth-causal-relief-parity-fix-v1" / "lobes-24"
    stored_holo = stored / "fernbank_holoprism.png"
    wave_c_holo = wave_c / "fernbank_holoprism.png"

    captures = {}
    for directory in sorted(p for p in here.iterdir() if p.is_dir()):
        if not (directory / "fernbank_holoprism.png").is_file():
            continue
        if not (directory / "fernbank_gaussian.png").is_file():
            continue
        pair = pair_metrics(
            directory / "fernbank_holoprism.png", directory / "fernbank_gaussian.png"
        )
        entry = {
            "pair": pair,
            "receipt": receipt_fields(directory),
            "artifacts": artifact_hashes(directory),
        }
        if stored_holo.is_file():
            entry["gaussian_vs_stored_baseline_holoprism"] = pair_metrics(
                stored_holo, directory / "fernbank_gaussian.png"
            )
        if wave_c_holo.is_file():
            entry["gaussian_vs_wave_c_holoprism"] = pair_metrics(
                wave_c_holo, directory / "fernbank_gaussian.png"
            )
        captures[directory.name] = entry

    payload = {
        "schema": "foreplay.matsynth-causal-relief-parity-residual-metrics.v1",
        "protocol": (
            "ffmpeg ssim/psnr on the sRGB PNG pair; full 320x240; central crop "
            "200x140 at offset (60,50); mean luma over that crop"
        ),
        "stored_baseline": {
            "directory": str(stored.relative_to(here.parent)),
            "pair": pair_metrics(stored / "fernbank_holoprism.png", stored / "fernbank_gaussian.png"),
            "artifacts": artifact_hashes(stored),
            "receipt": receipt_fields(stored),
        },
        "wave_c_reference": {
            "directory": str(wave_c.relative_to(here.parent)),
            "pair": pair_metrics(wave_c / "fernbank_holoprism.png", wave_c / "fernbank_gaussian.png"),
            "artifacts": artifact_hashes(wave_c),
            "receipt": receipt_fields(wave_c),
        },
        "captures": captures,
    }
    (here / "residual_metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    print("| capture | accepted px | SSIM full | PSNR full | SSIM crop | PSNR crop | luma Holo/Gauss |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, entry in captures.items():
        pair = entry["pair"]
        luma = pair["central_crop_mean_luma_8bit"]
        print(
            f"| {name} | {entry['receipt'].get('accepted_pixels')} | "
            f"{pair['full_frame_ssim']:.6f} | {pair['full_frame_psnr_db']:.6f} | "
            f"{pair['central_200x140_at_60_50_ssim']:.6f} | "
            f"{pair['central_200x140_at_60_50_psnr_db']:.6f} | "
            f"{luma['holoprism']} / {luma['gaussian']} |"
        )
        for key in ("gaussian_vs_stored_baseline_holoprism", "gaussian_vs_wave_c_holoprism"):
            if key in entry:
                p = entry[key]
                print(
                    f"| {name} {key.split('_vs_')[1]} | | {p['full_frame_ssim']:.6f} | "
                    f"{p['full_frame_psnr_db']:.6f} | {p['central_200x140_at_60_50_ssim']:.6f} | "
                    f"{p['central_200x140_at_60_50_psnr_db']:.6f} | "
                    f"{p['central_crop_mean_luma_8bit']['holoprism']} / "
                    f"{p['central_crop_mean_luma_8bit']['gaussian']} |"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
