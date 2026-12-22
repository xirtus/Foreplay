#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure the current stateless precipitation primitive against physical scale.

This is a camera-projection and density probe, not a screenshot or a benchmark.
It reads the snow squall and rain storm preset constants from Rust source so
that the report and the engine cannot silently drift apart.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ATMOSPHERE = ROOT / "crates/foreplay-render/src/atmosphere.rs"

WIDTH = 1920
HEIGHT = 1080
VERTICAL_FOV_DEG = 58.0
ASPECT = WIDTH / HEIGHT
RAINLINE_VIEWPORTS = (1440, 900)


def read_preset(name: str) -> dict[str, float]:
    source = ATMOSPHERE.read_text()
    block = re.search(rf"WeatherPreset::{name} => Self \{{(.*?)\n            \}}," , source, re.S)
    if not block:
        raise SystemExit(f"cannot locate WeatherPreset::{name} in {ATMOSPHERE}")
    text = block.group(1)
    precip = re.search(r"precipitation: PrecipitationParams \{(.*?)\n                \},", text, re.S)
    if not precip:
        raise SystemExit(f"cannot locate {name} precipitation preset")
    body = precip.group(1)

    def number(key: str) -> float:
        match = re.search(rf"{key}: ([-+]?[0-9_]+(?:\.[0-9_]+)?)", body)
        if not match:
            raise SystemExit(f"cannot read {name}.{key}")
        return float(match.group(1).replace("_", ""))

    def numbers(key: str) -> list[float]:
        match = re.search(rf"{key}: \[([0-9_.,\- ]+)\]", body)
        if not match:
            raise SystemExit(f"cannot read {name}.{key}")
        return [float(part.strip().replace("_", "")) for part in match.group(1).split(",")]

    count = re.search(r"particle_count: ([0-9_]+|MAX_STATELESS_PRECIP_PARTICLES)", body)
    if not count:
        raise SystemExit(f"cannot read {name}.particle_count")
    particle_count = 100000 if count.group(1).endswith("MAX_STATELESS_PRECIP_PARTICLES") else int(count.group(1).replace("_", ""))
    return {
        "particle_count": particle_count,
        "cell_extent_m": number("cell_extent_m"),
        "density": number("density"),
        "fall_speed_mps": number("fall_speed_mps"),
        "streak_length_m": number("streak_length_m"),
        "wind": numbers("wind_drift_mps"),
    }


def px_per_m(distance_m: float, height: int = HEIGHT, vfov_deg: float = VERTICAL_FOV_DEG) -> float:
    return height / (2.0 * distance_m * math.tan(math.radians(vfov_deg) * 0.5))


def projected_px(size_m: float, distance_m: float, height: int = HEIGHT, vfov_deg: float = VERTICAL_FOV_DEG) -> float:
    return size_m * px_per_m(distance_m, height, vfov_deg)


def view_cone_volume(distance_m: float, vfov_deg: float = VERTICAL_FOV_DEG, aspect: float = ASPECT) -> float:
    half_v = math.tan(math.radians(vfov_deg) * 0.5)
    half_h = half_v * aspect
    return math.pi * distance_m ** 3 * half_h * half_v / 3.0


def build_probe() -> dict:
    snow = read_preset("SnowSquall")
    rain = read_preset("RainStorm")
    distances = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 16.0]
    sizes_mm = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
    thresholds_px = [1.0, 2.0, 3.0, 4.0, 8.0]
    box_m = snow["cell_extent_m"]
    density_per_m3 = snow["particle_count"] / (box_m ** 3)
    snow_wind = math.hypot(snow["wind"][0], snow["wind"][2])
    rain_wind = math.hypot(rain["wind"][0], rain["wind"][2])

    visibility = []
    for distance in [1.0, 2.0, 5.0, 10.0, 16.0]:
        volume = view_cone_volume(distance)
        visibility.append({
            "range_m": distance,
            "cone_volume_m3": volume,
            "expected_uniform_particles": volume * density_per_m3,
        })

    resolved = []
    for diameter_mm in sizes_mm:
        diameter_m = diameter_mm / 1000.0
        row = {"diameter_mm": diameter_mm}
        for pixels in thresholds_px:
            distance = diameter_m * HEIGHT / (2.0 * math.tan(math.radians(VERTICAL_FOV_DEG) * 0.5) * pixels)
            row[f"distance_for_{int(pixels)}px_m"] = distance
        resolved.append(row)

    ribbon = []
    for distance in distances:
        ribbon.append({
            "distance_m": distance,
            "current_width_px": projected_px(0.035, distance),
            "current_height_px": projected_px(snow["streak_length_m"], distance),
            "physical_4mm_width_1080p_px": projected_px(0.004, distance),
        })

    return {
        "method": "Analytic pinhole projection at 16:9, 1920x1080, 58 degree vertical FOV; presets read from foreplay-render/src/atmosphere.rs.",
        "assumptions": [
            "The 80,000 snow particles are uniformly distributed in the 32 m cube; real render visibility also depends on the actual camera.",
            "The sample diameter is the maximum crystal/aggregate width; it is not a claim that every flake is 4 mm.",
            "No depth, occlusion, near clipping, or alpha coverage is included in the expected particle count.",
        ],
        "current_snow_preset": snow,
        "current_rain_preset": rain,
        "pixels_per_meter_1080p_58deg": {str(d): px_per_m(d) for d in distances},
        "projected_diameter_px": {
            f"{size:g}mm": {str(d): projected_px(size / 1000.0, d) for d in distances}
            for size in sizes_mm
        },
        "distance_to_pixel_threshold": resolved,
        "uniform_snow_visibility": {
            "cell_m": box_m,
            "particles_per_m3": density_per_m3,
            "view_cone": visibility,
        },
        "current_snow_ribbon_px": ribbon,
        "motion_angles": {
            "snow_horizontal_wind_mps": snow_wind,
            "snow_air_speed_mps": math.hypot(snow_wind, snow["fall_speed_mps"]),
            "snow_slant_from_vertical_deg": math.degrees(math.atan2(snow_wind, snow["fall_speed_mps"])),
            "rain_horizontal_wind_mps": rain_wind,
            "rain_air_speed_mps": math.hypot(rain_wind, rain["fall_speed_mps"]),
            "rain_slant_from_vertical_deg": math.degrees(math.atan2(rain_wind, rain["fall_speed_mps"])),
        },
        "rainline_1440x900_40deg_reference": {
            "pixels_per_meter_at_1m": 900 / (2.0 * math.tan(math.radians(20.0))),
            "note": "Rainline's own capture cameras use varied lenses; this is a reference, not all of them.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    probe = build_probe()
    text = json.dumps(probe, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
