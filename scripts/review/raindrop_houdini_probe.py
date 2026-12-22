#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Sizing and optics probe for the raindrop perfection design.

This is a pure camera/impact/optics calculation. It does not render a frame,
run a fluid solver, or claim that a lens tier exists. It reads the current
rain constants from precipitation.rs so the report cannot drift away from the
live field. The lens mapping is the exact Snell trace for a sphere in air at
the stated IOR; the screen-space shader it motivates is an approximation.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRECIPITATION = ROOT / "crates/foreplay-render/src/precipitation.rs"

WIDTH = 1440
HEIGHT = 900
VERTICAL_FOV_DEG = 58.0
ASPECT = WIDTH / HEIGHT
WATER_DENSITY = 1000.0
WATER_SIGMA = 0.072
WATER_VISCOSITY = 0.001
WATER_IOR = 1.333


def rust_number(source: str, pattern: str, label: str) -> float:
    match = re.search(pattern, source, re.S)
    if not match:
        raise SystemExit(f"cannot read {label} from {PRECIPITATION}")
    text = match.group(1).replace("_", "")
    return float(text)


def read_constants() -> dict[str, float]:
    source = PRECIPITATION.read_text()
    shutter_match = re.search(r"shutter_s: ([0-9.]+) / ([0-9.]+),", source)
    if not shutter_match:
        raise SystemExit("cannot read PrecipitationWeather::default().shutter_s")
    return {
        "rain_min_mm": rust_number(
            source,
            r"pub const RAIN_MIN_DIAMETER_MM: f32 = ([0-9_.]+);",
            "RAIN_MIN_DIAMETER_MM",
        ),
        "rain_max_mm": rust_number(
            source,
            r"pub const RAIN_MAX_DIAMETER_MM: f32 = ([0-9_.]+);",
            "RAIN_MAX_DIAMETER_MM",
        ),
        "rain_lambda_per_mm": rust_number(
            source,
            r"pub const RAIN_SIZE_LAMBDA_PER_MM: f32 = ([0-9_.]+);",
            "RAIN_SIZE_LAMBDA_PER_MM",
        ),
        "max_rain_particles": int(
            rust_number(
                source,
                r"max_rain_particles: ([0-9_]+),",
                "PrecipitationWeather::default().max_rain_particles",
            )
        ),
        "rain_extent_m": rust_number(
            source,
            r"rain_extent_m: ([0-9_.]+),",
            "PrecipitationWeather::default().rain_extent_m",
        ),
        "shutter_s": float(shutter_match.group(1)) / float(shutter_match.group(2)),
    }


def terminal_speed_mps(diameter_mm: float) -> float:
    """The Atlas/Gunn-Kinzer fit used by the live precipitation module."""
    return max(1.5, min(9.6, 9.65 - 10.3 * math.exp(-0.6 * max(0.0, diameter_mm))))


def focal_px(height: int = HEIGHT, vfov_deg: float = VERTICAL_FOV_DEG) -> float:
    return height / (2.0 * math.tan(math.radians(vfov_deg) * 0.5))


def projected_diameter_px(
    diameter_mm: float,
    distance_m: float,
    vfov_deg: float = VERTICAL_FOV_DEG,
) -> float:
    return (diameter_mm * 0.001) * focal_px(HEIGHT, vfov_deg) / distance_m


def refraction(
    incident: tuple[float, float, float],
    normal: tuple[float, float, float],
    eta: float,
) -> tuple[float, float, float]:
    """Vector Snell refraction; normal faces the incoming side, eta = n1/n2."""
    cosine = -sum(a * b for a, b in zip(incident, normal))
    k = 1.0 - eta * eta * (1.0 - cosine * cosine)
    if k < 0.0:
        raise ValueError("total internal reflection in a sphere trace")
    scale = eta * cosine - math.sqrt(k)
    return tuple(eta * incident[i] + scale * normal[i] for i in range(3))


def spherical_lens_mapping(ior: float = WATER_IOR) -> list[dict[str, float]]:
    """Map normalized impact parameter b to the departing environment ray.

    Camera is at +z, looking through a unit sphere; b is the transverse hit
    coordinate / radius. A positive b maps to an environment ray on the
    opposite side: the image is radially inverted. The ratio is not a local
    screen-space magnification because the environment is at a different depth.
    """
    rows: list[dict[str, float]] = []
    for b in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 0.999):
        z = math.sqrt(1.0 - b * b)
        incoming = (0.0, 0.0, -1.0)
        front_normal = (b, 0.0, z)
        inside = refraction(incoming, front_normal, 1.0 / ior)
        front = (b, 0.0, z)
        travel = -2.0 * sum(front[i] * inside[i] for i in range(3))
        back = tuple(front[i] + travel * inside[i] for i in range(3))
        outside = refraction(inside, tuple(-value for value in back), ior)
        environment_angle_deg = math.degrees(
            math.atan2(-outside[0], -outside[2])
        )
        rows.append(
            {
                "normalized_impact_parameter": b,
                "environment_ray_angle_deg": round(environment_angle_deg, 2),
            }
        )
    return rows


def frustum_volume_m3(
    near_m: float,
    far_m: float,
    vfov_deg: float = VERTICAL_FOV_DEG,
    aspect: float = ASPECT,
) -> float:
    tangent_y = math.tan(math.radians(vfov_deg) * 0.5)
    tangent_x = tangent_y * aspect
    return (2.0 / 3.0) * tangent_x * tangent_y * (far_m**3 - near_m**3)


def rain_size_fraction_at_least(diameter_mm: float, lam: float, dmin: float, dmax: float) -> float:
    """Count fraction of a truncated exponential size distribution >= diameter."""
    if diameter_mm <= dmin:
        return 1.0
    if diameter_mm >= dmax:
        return 0.0
    numerator = math.exp(-lam * diameter_mm) - math.exp(-lam * dmax)
    denominator = math.exp(-lam * dmin) - math.exp(-lam * dmax)
    return numerator / denominator


def build_probe() -> dict:
    constants = read_constants()
    f_px = focal_px()
    speeds = []
    for diameter_mm in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0):
        speed = terminal_speed_mps(diameter_mm)
        diameter_m = diameter_mm * 0.001
        reynolds = WATER_DENSITY * diameter_m * speed / WATER_VISCOSITY
        weber = WATER_DENSITY * diameter_m * speed**2 / WATER_SIGMA
        ohnesorge = WATER_VISCOSITY / math.sqrt(
            WATER_DENSITY * WATER_SIGMA * diameter_m
        )
        speeds.append(
            {
                "diameter_mm": diameter_mm,
                "terminal_speed_mps": round(speed, 2),
                "reynolds": round(reynolds),
                "weber": round(weber, 1),
                "ohnesorge": round(ohnesorge, 4),
                "k_yarin_we_oh_minus_0_4": round(weber * ohnesorge**-0.4),
                "k_josserand_we_sqrt_re": round(weber * math.sqrt(reynolds)),
            }
        )

    diameters = []
    for diameter_mm in (1.0, 2.0, 4.0):
        diameters.append(
            {
                "diameter_mm": diameter_mm,
                "projected_px": {
                    str(distance): round(projected_diameter_px(diameter_mm, distance), 2)
                    for distance in (0.3, 0.5, 1.0, 2.0, 4.0, 10.0)
                },
            }
        )

    motion_smear = []
    for diameter_mm in (1.0, 2.0, 4.0):
        diameter_m = diameter_mm * 0.001
        speed = terminal_speed_mps(diameter_mm)
        for distance in (0.3, 0.5, 1.0, 2.0):
            smear_at_shutter = speed * constants["shutter_s"]
            motion_smear.append(
                {
                    "diameter_mm": diameter_mm,
                    "distance_m": distance,
                    "terminal_speed_mps": round(speed, 2),
                    "projected_diameter_px": round(
                        projected_diameter_px(diameter_mm, distance), 2
                    ),
                    "smear_px_at_default_shutter": round(
                        smear_at_shutter * f_px / distance, 1
                    ),
                    "smear_ratio_to_diameter_at_default_shutter": round(
                        smear_at_shutter / diameter_m, 1
                    ),
                    "shutter_s_for_one_diameter_smear": round(
                        diameter_m / speed, 6
                    ),
                    "one_over_shutter_s_for_one_diameter_smear": round(
                        speed / diameter_m, 1
                    ),
                    "smear_px_at_1_1000s": round(
                        speed * 0.001 * f_px / distance, 1
                    ),
                }
            )

    lens_volume = frustum_volume_m3(0.3, 2.0)
    near_volume = frustum_volume_m3(0.3, 1.0)
    density = constants["max_rain_particles"] / constants["rain_extent_m"] ** 3
    active_092 = math.floor(constants["max_rain_particles"] * 0.92) / constants[
        "rain_extent_m"
    ] ** 3
    near_lod_population = 512
    lens_tier = []
    for distance in (0.3, 0.5, 1.0, 2.0):
        threshold_mm = 3000.0 * distance / f_px
        if threshold_mm > constants["rain_max_mm"]:
            count_fraction = 0.0
        else:
            count_fraction = rain_size_fraction_at_least(
                max(threshold_mm, constants["rain_min_mm"]),
                constants["rain_lambda_per_mm"],
                constants["rain_min_mm"],
                constants["rain_max_mm"],
            )
        lens_tier.append(
            {
                "distance_m": distance,
                "three_px_diameter_mm": round(threshold_mm, 2),
                "fraction_of_drops_resolved": round(count_fraction, 5),
            }
        )

    # The live 1440x900 capture uses a 53 degree vertical FOV; the earlier
    # sizing convention (and the 1080p plan gate) used 58 degrees. Keep both
    # so the report can quote the capture numbers without hiding the reference.
    alt_vfov = 53.0
    alt_f_px = focal_px(HEIGHT, alt_vfov)
    alt_lens_volume = frustum_volume_m3(0.3, 2.0, alt_vfov)
    alt_near_volume = frustum_volume_m3(0.3, 1.0, alt_vfov)
    alt_lens_tier = []
    for distance in (0.3, 0.5, 1.0, 2.0):
        threshold_mm = 3000.0 * distance / alt_f_px
        if threshold_mm > constants["rain_max_mm"]:
            count_fraction = 0.0
        else:
            count_fraction = rain_size_fraction_at_least(
                max(threshold_mm, constants["rain_min_mm"]),
                constants["rain_lambda_per_mm"],
                constants["rain_min_mm"],
                constants["rain_max_mm"],
            )
        alt_lens_tier.append(
            {
                "distance_m": distance,
                "three_px_diameter_mm": round(threshold_mm, 2),
                "fraction_of_drops_resolved": round(count_fraction, 5),
            }
        )
    capture_fov_53 = {
        "vertical_fov_deg": alt_vfov,
        "focal_px": round(alt_f_px, 1),
        "projected_diameter_px": {
            str(diameter_mm): {
                str(distance): round(
                    projected_diameter_px(diameter_mm, distance, alt_vfov), 2
                )
                for distance in (0.25, 0.3, 0.5, 1.0, 2.0)
            }
            for diameter_mm in (1.0, 2.0, 4.0)
        },
        "lens_tier_at_three_px_threshold": alt_lens_tier,
        "frustum_volume_m3": {
            "0_3_to_2_0_m": round(alt_lens_volume, 3),
            "0_3_to_1_0_m": round(alt_near_volume, 3),
        },
        "expected_drops_0_3_to_2_0m_at_0_92": round(
            active_092 * alt_lens_volume, 2
        ),
        "expected_drops_0_3_to_1_0m_at_0_92": round(
            active_092 * alt_near_volume, 2
        ),
        "four_mm_at_0_5m_smear_px_at_default_shutter": round(
            terminal_speed_mps(4.0) * constants["shutter_s"] * alt_f_px / 0.5, 1
        ),
        "four_mm_at_0_5m_smear_px_at_1_1000s": round(
            terminal_speed_mps(4.0) * 0.001 * alt_f_px / 0.5, 1
        ),
    }

    return {
        "inputs": {
            "width_px": WIDTH,
            "height_px": HEIGHT,
            "vertical_fov_deg": VERTICAL_FOV_DEG,
            "focal_px": round(f_px, 2),
            "water_density_kg_m3": WATER_DENSITY,
            "water_surface_tension_n_m": WATER_SIGMA,
            "water_dynamic_viscosity_pa_s": WATER_VISCOSITY,
            "water_ior": WATER_IOR,
            "rain_min_mm": constants["rain_min_mm"],
            "rain_max_mm": constants["rain_max_mm"],
            "rain_lambda_per_mm": constants["rain_lambda_per_mm"],
            "max_rain_particles": constants["max_rain_particles"],
            "rain_extent_m": constants["rain_extent_m"],
            "shutter_s": constants["shutter_s"],
            "capture_vertical_fov_deg": alt_vfov,
        },
        "terminal_speed_and_impact": speeds,
        "projected_diameter": diameters,
        "motion_smear_vs_lens_diameter": motion_smear,
        "capture_fov_53_reference": capture_fov_53,
        "spherical_lens_mapping": spherical_lens_mapping(),
        "paraxial_ball_lens_efl_mm": {
            str(diameter_mm): round(
                WATER_IOR * diameter_mm / (4.0 * (WATER_IOR - 1.0)), 2
            )
            for diameter_mm in (1.0, 2.0, 4.0)
        },
        "lens_tier_at_three_px_threshold": lens_tier,
        "frustum_volume_m3": {
            "0_3_to_2_0_m": round(lens_volume, 3),
            "0_3_to_1_0_m": round(near_volume, 3),
        },
        "uniform_rain_density_and_candidates": {
            "density_at_full_capacity_per_m3": round(density, 3),
            "density_at_0_92_intensity_per_m3": round(active_092, 3),
            "expected_drops_0_3_to_2_0m_at_0_92": round(active_092 * lens_volume, 2),
            "expected_drops_0_3_to_1_0m_at_0_92": round(active_092 * near_volume, 2),
            "near_lod_example_population": near_lod_population,
            "near_lod_example_density_in_0_3_to_2_0m": round(
                near_lod_population / lens_volume, 1
            ),
            "near_lod_bias_vs_physical_density": round(
                (near_lod_population / lens_volume) / active_092, 0
            ),
        },
        "notes": [
            "Speed/impact numbers are calculations from the live Atlas/Gunn-Kinzer fit, not measurements.",
            "K values are engineering regime guides; reviewed thresholds and film/roughness conditions vary.",
            "The spherical mapping is an exact Snell trace of a smooth sphere in air, not a screen-space shader.",
            "The 512 near-lens candidates are an illustrative LOD population, not a weather concentration.",
            "No lens tier, splash simulation, or fluid solve exists yet; this is a design probe.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    probe = build_probe()
    text = json.dumps(probe, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
