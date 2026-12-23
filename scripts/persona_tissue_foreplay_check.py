"""Measure contact and rollback failures in a native Foreplay tissue capture."""

import argparse
import json
import math
from pathlib import Path

from persona_tissue_reference import (
    FREE_FACE,
    metrics,
    percentile,
    read_fixture,
    validate_capture,
    write_json,
)


def measure(fixture, capture):
    """Measure a tilted plane in anchor space with an independent scalar dot product."""
    observed = metrics(fixture, capture)
    provenance = capture["provenance"]
    normal = provenance["indenter_outward_anchor_space"]
    if len(normal) != 3:
        raise ValueError("native capture needs a three-dimensional contact-plane normal")
    size = math.hypot(*normal)
    if not 0.999 <= size <= 1.001:
        raise ValueError("native capture needs a finite unit contact-plane normal")
    normal = [axis / size for axis in normal]

    def clearance(point, plane_x):
        return math.fsum(
            axis * displacement
            for axis, displacement in zip(normal, (plane_x - point[0], -point[1], -point[2]))
        )

    penetration_mm = []
    dwell_clearance_mm = []
    for sample, driver in zip(capture["samples"], fixture["driver"], strict=True):
        if not 240 <= driver["tick"] <= 420:
            continue
        gaps = [clearance(point, driver["indenter_x_m"]) for point in sample["points_m"]]
        penetration_mm.append(max(0.0, -min(gaps)) * 1000)
        if 300 <= driver["tick"] <= 360:
            dwell_clearance_mm.append(max(0.0, min(gaps[index] for index in FREE_FACE)) * 1000)
    observed["contact_penetration_p99_mm"] = percentile(penetration_mm, 0.99)
    observed["dwell_plane_clearance_max_mm"] = max(dwell_clearance_mm)

    inverted = provenance["inversion_rollbacks"]
    displaced = provenance["displacement_rollbacks"]
    rollback_ticks = provenance["rollback_ticks"]
    if (
        type(inverted) is not int or inverted < 0
        or type(displaced) is not int or displaced < 0
        or len(rollback_ticks) != inverted + displaced
        or rollback_ticks != sorted(set(rollback_ticks))
        or any(type(tick) is not int or not 0 < tick < len(fixture["driver"]) for tick in rollback_ticks)
    ):
        raise ValueError("native capture has inconsistent rollback accounting")

    checks = {
        "no_solver_rollback": not rollback_ticks,
        "no_inversion": observed["inverted_tet_samples"] == 0,
        "volume_drift_p95_under_3_percent": observed["volume_drift_p95_percent"] < 3,
        "pin_error_max_under_0_5_mm": observed["pin_error_max_mm"] < 0.5,
        "penetration_p99_under_2_mm": observed["contact_penetration_p99_mm"] < 2,
        "contact_induces_bulge": observed["peak_contact_bulge_mm"] > 1,
        "contact_remains_engaged_at_dwell": observed["dwell_plane_clearance_max_mm"] < 2,
    }
    return {
        "schema": "foreplay.persona.tissue-native-check/1",
        "fixture_sha256": capture["fixture_sha256"],
        "capture": observed,
        "fixture_checks": checks,
        "passed": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        fixture, digest = read_fixture(args.fixture)
        capture = validate_capture(json.loads(args.capture.read_bytes()), digest, fixture)
        if capture["method"] != "foreplay":
            raise ValueError("expected a native Foreplay tissue capture")
        write_json(args.output, measure(fixture, capture))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
