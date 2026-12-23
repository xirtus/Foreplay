"""Generate and compare a matched soft-tissue cage calibration."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from time import perf_counter


RATE = 120
TICKS = 4 * RATE
DEPTH = 0.12
HALF_WIDTH = 0.09
FREE_FACE = (4, 5, 6, 7)
FIXTURE_SCHEMA = "foreplay.persona.tissue-fixture/1"
CAPTURE_SCHEMA = "foreplay.persona.tissue-capture/1"
SPACE = "anchor-local XYZ metres"
METHODS = ("analytic", "vellum", "otis-fused", "otis-sliding", "foreplay")


def signed_volume(points, tet):
    a, b, c, d = (points[i] for i in tet)
    u, v, w = ([p[i] - a[i] for i in range(3)] for p in (b, c, d))
    return (
        u[0] * (v[1] * w[2] - v[2] * w[1])
        + u[1] * (v[2] * w[0] - v[0] * w[2])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
    ) / 6


def ramp(tick, start, end):
    """Quintic transition and its second derivative per second squared."""
    if tick <= start:
        return 0.0, 0.0
    if tick >= end:
        return 1.0, 0.0
    u = (tick - start) / (end - start)
    return (
        u**3 * (10 + u * (-15 + 6 * u)),
        60 * u * (1 - u) * (1 - 2 * u) * (RATE / (end - start)) ** 2,
    )


def fixture():
    points = [
        [x, y, z]
        for x in (0, DEPTH)
        for y in (-HALF_WIDTH, HALF_WIDTH)
        for z in (-HALF_WIDTH, HALF_WIDTH)
    ] + [[DEPTH / 2, 0, 0]]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tets = []
    for a, b, c, d in faces:
        for face in ((a, b, c), (a, c, d)):
            tet = [8, *face]
            if signed_volume(points, tet) < 0:
                tet[2], tet[3] = tet[3], tet[2]
            tets.append(tet)
    frames = []
    for tick in range(TICKS + 1):
        travel, acceleration = ramp(tick, 30, 96)
        return_travel, return_acceleration = ramp(tick, 120, 180)
        press, _ = ramp(tick, 240, 300)
        retract, _ = ramp(tick, 360, 420)
        frames.append({
            "tick": tick,
            "anchor_y_m": 0.08 * (travel - return_travel),
            "anchor_y_acceleration_m_s2": 0.08 * (acceleration - return_acceleration),
            "indenter_x_m": DEPTH + 0.03 - (0.03 + 0.2 * DEPTH) * (press - retract),
        })
    return {
        "schema": FIXTURE_SCHEMA, "sample_hz": RATE, "space": SPACE,
        "rest_points_m": points, "tetrahedra": tets, "pinned_ids": [0, 1, 2, 3],
        "driver": frames,
    }


def read_fixture(path):
    payload = path.read_bytes()
    data = json.loads(payload)
    expected = fixture()
    if not isinstance(data, dict) or data.keys() != expected.keys():
        raise ValueError("fixture does not match the generated calibration geometry or driver")
    driver = data.get("driver")
    expected_driver = expected.pop("driver")
    if (
        any(data[key] != value for key, value in expected.items())
        or not isinstance(driver, list) or len(driver) != len(expected_driver)
        or any(not matches_driver_frame(actual, target) for actual, target in zip(driver, expected_driver))
    ):
        raise ValueError("fixture does not match the generated calibration geometry or driver")
    return data, hashlib.sha256(payload).hexdigest()


def matches_driver_frame(actual, target):
    if (
        not isinstance(actual, dict) or actual.keys() != target.keys()
        or type(actual["tick"]) is not int or actual["tick"] != target["tick"]
    ):
        return False
    return all(
        type(actual[key]) in (int, float) and abs(actual[key]) <= TICKS
        and math.isclose(actual[key], value, abs_tol=1e-12, rel_tol=0)
        for key, value in target.items()
    )


def write_json(path, value):
    payload = json.dumps(value, allow_nan=False, separators=(",", ":"))
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def make_capture(fixture_digest, method, provenance, samples):
    return {
        "schema": CAPTURE_SCHEMA, "fixture_sha256": fixture_digest, "method": method,
        "sample_hz": RATE, "space": SPACE, "provenance": provenance, "samples": samples,
    }


def analytic_capture(data, digest):
    omega = 2 * math.pi * 6
    rate = 0.24 * omega
    damped_frequency = math.sqrt(omega**2 - rate**2)
    decay = math.exp(-rate / RATE)
    sine = math.sin(damped_frequency / RATE) / damped_frequency
    cosine = math.cos(damped_frequency / RATE)
    previous_acceleration = 0
    offset = velocity = 0.0
    samples = []
    for driver in data["driver"]:
        acceleration = driver["anchor_y_acceleration_m_s2"]
        if driver["tick"]:
            equilibrium = -(acceleration + previous_acceleration) / (2 * omega**2)
            residual = offset - equilibrium
            offset = equilibrium + decay * (residual * cosine + (velocity + rate * residual) * sine)
            velocity = decay * (velocity * cosine - (omega**2 * residual + rate * velocity) * sine)
        previous_acceleration = acceleration
        compression = min(1.0, driver["indenter_x_m"] / DEPTH)
        # Volume of a square frustum is depth * base_area * (1 + s + s²) / 3.
        rim_scale = (math.sqrt(12.0 / compression - 3.0) - 1.0) / 2.0
        positions = []
        for x, y, z in data["rest_points_m"]:
            influence = x / DEPTH
            scale = 1.0 + influence * (rim_scale - 1.0)
            positions.append([x * compression, y * scale + influence * offset, z * scale])
        samples.append({"tick": driver["tick"], "points_m": positions})
    return make_capture(digest, "analytic", {
        "software": "python analytic reference", "natural_frequency_hz": 6,
        "damping_ratio": 0.24, "contact_model": "imposed volume-preserving square frustum",
    }, samples)


def validate_capture(value, digest, data):
    if (
        not isinstance(value, dict) or value.get("schema") != CAPTURE_SCHEMA
        or value.get("fixture_sha256") != digest or value.get("sample_hz") != RATE
        or value.get("space") != SPACE or value.get("method") not in METHODS
    ):
        raise ValueError("capture schema, fixture digest, coordinate space, rate or method mismatch")
    method = value["method"]
    provenance = value.get("provenance")
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("capture provenance is required")
    if method in ("vellum", "otis-fused", "otis-sliding"):
        needed = ("version", "license", "hip_sha256", "solver_type", "output_node")
        if any(not isinstance(provenance.get(key), str) or not provenance[key] for key in needed):
            raise ValueError("Houdini capture must identify build, license, HIP, nodes and settings")
        version = re.fullmatch(r"(\d{1,3})\.\d{1,3}\.\d{1,6}", provenance["version"])
        if version is None or re.fullmatch(r"[0-9a-f]{64}", provenance["hip_sha256"]) is None:
            raise ValueError("Houdini build or HIP digest is invalid")
        if not isinstance(provenance.get("settings"), dict) or not provenance["settings"]:
            raise ValueError("Houdini solver settings are required")
        if method == "otis-sliding" and int(version[1]) < 22:
            raise ValueError("Otis sliding requires Houdini 22 or newer")
    samples = value.get("samples")
    if not isinstance(samples, list) or len(samples) != len(data["driver"]):
        raise ValueError("capture must contain every fixture tick")
    point_count = len(data["rest_points_m"])
    for tick, sample in enumerate(samples):
        if not isinstance(sample, dict) or type(sample.get("tick")) is not int or sample["tick"] != tick:
            raise ValueError(f"capture tick {tick} missing or out of sequence")
        points = sample.get("points_m")
        if not isinstance(points, list) or len(points) != point_count:
            raise ValueError(f"capture tick {tick} missing fixture points")
        for point in points:
            if (
                not isinstance(point, list) or len(point) != 3
                or any(type(axis) not in (int, float) or abs(axis) > 10 or not math.isfinite(axis) for axis in point)
            ):
                raise ValueError(f"capture tick {tick} contains an invalid position")
    return value


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def metrics(data, capture):
    rest = data["rest_points_m"]
    tets = data["tetrahedra"]
    rest_volume = sum(signed_volume(rest, tet) for tet in tets)
    drifts, relative_tets, pins, penetration, shifts, bulges = [], [], [], [], [], []
    rest_tet_volumes = [signed_volume(rest, tet) for tet in tets]
    for sample, driver in zip(capture["samples"], data["driver"]):
        points = sample["points_m"]
        volumes = [signed_volume(points, tet) for tet in tets]
        drifts.append(abs(sum(volumes) / rest_volume - 1))
        relative_tets.extend(value / expected for value, expected in zip(volumes, rest_tet_volumes))
        pins.extend(math.dist(points[index], rest[index]) for index in data["pinned_ids"])
        penetration.append(max(0.0, max(point[0] for point in points) - driver["indenter_x_m"]))
        shifts.append(sum(points[index][1] for index in FREE_FACE) / len(FREE_FACE))
        bulges.append((max(points[i][2] for i in FREE_FACE) - min(points[i][2] for i in FREE_FACE)) / 2 - HALF_WIDTH)
    peak_tick = max(range(len(shifts)), key=lambda tick: abs(shifts[tick]))
    pulse_peak_tick = max(range(30, 240), key=lambda tick: abs(shifts[tick]))
    last_motion = max((tick for tick in range(180, 240) if abs(shifts[tick]) > 0.0001), default=179)
    return {
        "method": capture["method"],
        "provenance": capture["provenance"],
        "peak_vertical_mm": abs(shifts[peak_tick]) * 1000,
        "peak_vertical_tick": peak_tick,
        "pulse_peak_vertical_mm": abs(shifts[pulse_peak_tick]) * 1000,
        "pulse_peak_vertical_tick": pulse_peak_tick,
        "vertical_settling_after_anchor_stop_ms": (
            1000 * (last_motion + 1 - 180) / RATE if last_motion < 239 else None
        ),
        "peak_lateral_bulge_mm": max(bulges) * 1000,
        "peak_contact_bulge_mm": max(bulges[240:421]) * 1000,
        "dwell_plane_clearance_max_mm": max(
            max(0.0, data["driver"][tick]["indenter_x_m"] -
                max(capture["samples"][tick]["points_m"][index][0] for index in FREE_FACE))
            for tick in range(300, 361)
        ) * 1000,
        "volume_drift_p95_percent": percentile(drifts, 0.95) * 100,
        "min_tet_volume_ratio": min(relative_tets),
        "inverted_tet_samples": sum(ratio <= 0 for ratio in relative_tets),
        "pin_error_max_mm": max(pins) * 1000,
        "contact_penetration_p99_mm": percentile(penetration[240:421], 0.99) * 1000,
        "final_max_residual_mm": max(math.dist(point, initial) for point, initial in zip(points, rest)) * 1000,
    }


def compare(data, capture, reference):
    current = metrics(data, capture)
    report = {"schema": "foreplay.persona.tissue-comparison/1",
              "fixture_sha256": capture["fixture_sha256"], "capture": current}
    report["fixture_checks"] = {
        "no_inversion": current["inverted_tet_samples"] == 0,
        "volume_drift_p95_under_3_percent": current["volume_drift_p95_percent"] < 3,
        "pin_error_max_under_0_5_mm": current["pin_error_max_mm"] < 0.5,
        "penetration_p99_under_2_mm": current["contact_penetration_p99_mm"] < 2,
        "contact_induces_bulge": current["peak_contact_bulge_mm"] > 1,
        "contact_remains_engaged_at_dwell": current["dwell_plane_clearance_max_mm"] < 2,
    }
    if reference is not None:
        expected = metrics(data, reference)
        tick_errors = [
            [math.dist(point, target) * 1000
             for point, target in zip(actual["points_m"], baseline["points_m"])]
            for actual, baseline in zip(capture["samples"], reference["samples"])
        ]
        errors = [error for frame in tick_errors for error in frame]
        report["reference"] = expected
        report["point_error_p95_mm"] = percentile(errors, 0.95)
        report["point_error_max_mm"] = max(errors)
        report["free_face_pulse_error_p95_mm"] = percentile(
            [frame[index] for frame in tick_errors[30:240] for index in FREE_FACE], 0.95
        )
        report["free_face_contact_error_p95_mm"] = percentile(
            [frame[index] for frame in tick_errors[240:421] for index in FREE_FACE], 0.95
        )
        report["peak_vertical_time_delta_ms"] = 1000 * (current["peak_vertical_tick"] - expected["peak_vertical_tick"]) / RATE
        report["pulse_peak_vertical_time_delta_ms"] = (
            1000 * (current["pulse_peak_vertical_tick"] - expected["pulse_peak_vertical_tick"]) / RATE
        )
    return report


def houdini_capture(data, digest, args):
    try:
        import hou
    except ImportError as error:
        raise ValueError("a licensed hython session is required") from error
    settings = json.loads(args.settings.read_bytes())
    if not isinstance(settings, dict) or not settings:
        raise ValueError("settings must be a nonempty JSON object")
    hou.hipFile.load(str(args.hip))
    if hou.fps() != RATE:
        raise ValueError(f"HIP must use the fixture rate of {RATE} FPS")
    version = hou.applicationVersionString()
    if args.method == "otis-sliding" and hou.applicationVersion()[0] < 22:
        raise ValueError("Otis sliding requires Houdini 22 or newer")
    output = hou.node(args.output_node)
    solver = hou.node(args.solver_node)
    expected_type = "vellumsolver" if args.method == "vellum" else "otissolver"
    if (
        not isinstance(output, hou.SopNode) or not isinstance(solver, hou.SopNode)
        or solver.type().nameComponents()[2] != expected_type
        or (output != solver and solver not in output.inputAncestors(follow_subnets=True))
    ):
        raise ValueError(f"expected a solved SOP output and a {expected_type} SOP")
    point_count = len(data["rest_points_m"])
    samples = []
    started = perf_counter()
    for driver in data["driver"]:
        tick = driver["tick"]
        hou.setFrame(1 + tick)
        points = [None] * point_count
        geometry = output.geometry()
        if geometry.attribValue("fixture_sha256") != digest:
            raise ValueError(f"frame {1 + tick} output does not carry the matched fixture digest")
        for point in geometry.points():
            source_id = point.attribValue("source_id")
            if type(source_id) is not int or not 0 <= source_id < point_count or points[source_id] is not None:
                raise ValueError(f"frame {1 + tick} contains an invalid or duplicate fixture source_id")
            # Output is in fixture world space with parent transforms baked.
            x, y, z = point.position()
            points[source_id] = [x, y - driver["anchor_y_m"], z]
        samples.append({"tick": tick, "points_m": points})
    provenance = {"version": version, "license": hou.licenseCategory().name(),
                  "hip_sha256": hashlib.sha256(args.hip.read_bytes()).hexdigest(),
                  "solver_type": solver.type().name(), "output_node": args.output_node,
                  "capture_wall_seconds": perf_counter() - started, "settings": settings}
    return validate_capture(make_capture(digest, args.method, provenance, samples), digest, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("fixture", help="write the canonical fixture and matched driver")
    generate.add_argument("output", type=Path)
    for command in ("analytic", "houdini", "compare"):
        sub = commands.add_parser(command)
        sub.add_argument("fixture", type=Path)
        if command == "compare":
            sub.add_argument("capture", type=Path)
            sub.add_argument("--reference", type=Path)
            sub.add_argument("--require-fixture-gates", action="store_true",
                             help="write metrics and exit nonzero if any fixture gate fails")
        sub.add_argument("output", type=Path)
        if command == "houdini":
            sub.add_argument("hip", type=Path)
            sub.add_argument("solver_node")
            sub.add_argument("output_node")
            sub.add_argument("settings", type=Path)
            sub.add_argument("--method", required=True, choices=("vellum", "otis-fused", "otis-sliding"))
    args = parser.parse_args()
    try:
        if args.command == "fixture":
            result = fixture()
        else:
            data, digest = read_fixture(args.fixture)
            if args.command == "analytic":
                result = analytic_capture(data, digest)
            elif args.command == "houdini":
                result = houdini_capture(data, digest, args)
            else:
                capture = validate_capture(json.loads(args.capture.read_bytes()), digest, data)
                reference = (
                    validate_capture(json.loads(args.reference.read_bytes()), digest, data)
                    if args.reference else None
                )
                result = compare(data, capture, reference)
        write_json(args.output, result)
        if args.command == "compare" and args.require_fixture_gates:
            failed = [name for name, passed in result["fixture_checks"].items() if not passed]
            if failed:
                raise ValueError("failed fixture gates: " + ", ".join(failed))
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
