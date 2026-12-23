#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify paired native terrain receipts and the independent road control fixtures.

Every CSV schema is declared at its reader below. Use one row per probe, path,
loaded wheel contact or capture. The JSON output distinguishes unavailable data
from a failed gate. Use --require-paired when all island receipts are expected.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import struct
import sys
import zlib


EVIDENCE = Path(__file__).resolve().parents[1] / "docs/design/foreplay-road-tool-evidence"
PAIR = {"baseline", "variant"}
SUPPORT_TOLERANCE_M = 0.001
WATER_TOLERANCE_M3 = 0.000001


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def rows(path, fields):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        require(set(fields).issubset(reader.fieldnames or ()), f"{path.name}: missing columns")
        result = list(reader)
    require(result, f"{path.name}: no measurement rows")
    require(all(all(row.get(field) not in (None, "") for field in fields) for row in result),
            f"{path.name}: blank measurement")
    return result


def numeric(row, field):
    raw = row.get(field)
    require(raw not in (None, ""), f"{field}: missing measurement")
    value = float(raw)
    require(math.isfinite(value), f"{field}: expected a finite number")
    return value


def unique(records, *fields):
    keys = {tuple(row[field] for field in fields) for row in records}
    require(len(keys) == len(records), f"duplicate {'/'.join(fields)}")
    return records


def grouped_runs(records):
    require({row["run"] for row in records} == PAIR, "expected baseline and variant")
    return {run: [row for row in records if row["run"] == run] for run in sorted(PAIR)}


def terrain(path):
    regions = {"editable": [], "protected": [], "outside": []}
    records = unique(rows(path, (
        "sample_id", "x_m", "z_m", "region", "baseline_height_m", "variant_height_m",
    )), "sample_id")
    for row in records:
        numeric(row, "x_m")
        numeric(row, "z_m")
        require(row["region"] in regions, f"unknown terrain region {row['region']}")
        delta = numeric(row, "variant_height_m") - numeric(row, "baseline_height_m")
        regions[row["region"]].append(delta)
    require(all(regions.values()), "include editable, protected and outside probes")
    stats = {
        key: {
            "samples": len(values),
            "changed_samples": sum(value != 0 for value in values),
            "min_delta_m": min(values),
            "max_delta_m": max(values),
            "rms_delta_m": math.sqrt(math.fsum(value**2 for value in values) / len(values)),
        }
        for key, values in regions.items()
    }
    require(stats["protected"]["changed_samples"] == stats["outside"]["changed_samples"] == 0,
            "protected or outside terrain moved")
    displaced = max(abs(stats["editable"][field]) for field in ("min_delta_m", "max_delta_m"))
    require(displaced > SUPPORT_TOLERANCE_M, "editable terrain did not move by over 1 mm")
    return stats


def plot_terrain(path, destination):
    """Draw the measured grid without interpolating between sample colors."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    records = rows(path, ("x_m", "z_m", "region", "baseline_height_m", "variant_height_m"))
    grid = {}
    protected = []
    for row in records:
        point = (numeric(row, "x_m"), numeric(row, "z_m"))
        if row["region"] == "protected":
            protected.append(point)
        else:
            require(point not in grid, f"duplicate terrain grid coordinate {point}")
            grid[point] = 100 * (numeric(row, "variant_height_m") - numeric(row, "baseline_height_m"))
    x_values = sorted({x for x, _ in grid})
    z_values = sorted({z for _, z in grid})
    require(len(x_values) > 1 and len(z_values) > 1
            and len(grid) == len(x_values) * len(z_values), "expected a complete 2D terrain grid")
    x_min, x_max = x_values[0], x_values[-1]
    z_min, z_max = z_values[0], z_values[-1]
    protected = [(x, z) for x, z in protected if x_min <= x <= x_max and z_min <= z <= z_max]
    x_pitch = (x_max - x_min) / (len(x_values) - 1)
    z_pitch = (z_max - z_min) / (len(z_values) - 1)
    for axis, pitch in ((x_values, x_pitch), (z_values, z_pitch)):
        require(all(math.isclose(b - a, pitch, abs_tol=1e-6) for a, b in zip(axis, axis[1:])),
                "height-delta plot requires regularly spaced samples")
    changes = [[grid[x, z] for x in x_values] for z in z_values]
    limit = max(abs(change) for change in grid.values())
    colors = LinearSegmentedColormap.from_list("cut_and_fill", ("#175571", "#f5f4eb", "#9a3c24"))
    figure = Figure(figsize=(9, 6), dpi=144, layout="constrained", facecolor="#f5f4eb")
    axes = figure.subplots()
    heatmap = axes.imshow(changes, origin="lower", interpolation="nearest", cmap=colors,
                          vmin=-limit, vmax=limit,
                          extent=(x_min - x_pitch / 2, x_max + x_pitch / 2,
                                  z_min - z_pitch / 2, z_max + z_pitch / 2))
    if protected:
        axes.scatter(*zip(*protected), s=6, color="#294e3d", alpha=0.42,
                     label="Protected samples inside tile")
        axes.legend(loc="upper left")
    axes.set(xlabel="World X (m)", ylabel="World Z (m)", title="Fernbank terrain height change")
    figure.colorbar(heatmap, ax=axes, shrink=0.88, label="Variant − baseline (cm)")
    FigureCanvasAgg(figure).print_png(destination)


def runoff(path):
    records = unique(rows(path, (
        "source_id", "expected_outlet_id", "baseline_outlet_id", "variant_outlet_id",
    )), "source_id")
    for row in records:
        for field in ("baseline_outlet_id", "variant_outlet_id"):
            require(row[field] == row["expected_outlet_id"],
                    f"{row['source_id']}: {field} terminates at {row[field]}")
    return {"connected_sources": len(records), "receivers": sorted(
        {row["expected_outlet_id"] for row in records}
    )}


def wheels(path):
    records = unique(rows(path, (
        "run", "contact_id", "contact_height_m", "support_height_m",
    )), "run", "contact_id")
    has_load_measurements = "load_n" in records[0]
    result = {}
    for run, measurements in grouped_runs(records).items():
        errors = [abs(numeric(row, "contact_height_m") - numeric(row, "support_height_m"))
                  for row in measurements]
        require(max(errors) <= SUPPORT_TOLERANCE_M, f"{run}: wheel support differs by over 1 mm")
        metrics = {"grounded_contacts": len(errors), "max_support_error_m": max(errors)}
        if has_load_measurements:
            loads = [numeric(row, "load_n") for row in measurements]
            require(min(loads) >= 0 and max(loads) > 0, f"{run}: expected recorded wheel loads")
            metrics["loaded_contacts"] = sum(load > 0 for load in loads)
        result[run] = metrics
    return result


def rain(path):
    fields = ("initial_m3", "rain_m3", "infiltrated_m3", "evaporated_m3", "outflow_m3", "final_m3")
    records = unique(rows(path, ("run", *fields)), "run")
    result = {}
    for run, (row,) in grouped_runs(records).items():
        initial, rainfall, infiltration, evaporation, outflow, final = (
            numeric(row, field) for field in fields
        )
        require(min(initial, rainfall, infiltration, evaporation, outflow, final) >= 0 and rainfall > 0,
                f"{run}: expected a nonzero rain pulse and nonnegative volumes")
        error = math.fsum((initial, rainfall, -infiltration, -evaporation, -outflow, -final))
        require(abs(error) <= WATER_TOLERANCE_M3, f"{run}: rain ledger does not close")
        result[run] = {"rain_m3": rainfall, "outflow_m3": outflow, "balance_error_m3": error}
    require(result["baseline"]["rain_m3"] == result["variant"]["rain_m3"],
            "baseline and variant must receive the same rain input")
    return result


def png_extent(path):
    data = memoryview(path.read_bytes())
    require(len(data) >= 33 and data[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR",
            f"{path.name}: expected PNG header")
    offset = 8
    image_data = 0
    while offset + 12 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, offset)
        crc_offset = offset + 8 + length
        require(crc_offset + 4 <= len(data), f"{path.name}: truncated PNG chunk")
        crc, = struct.unpack_from(">I", data, crc_offset)
        require(zlib.crc32(data[offset + 4:crc_offset]) == crc, f"{path.name}: PNG chunk CRC differs")
        if kind == b"IDAT":
            image_data += length
        if kind == b"IEND":
            require(length == 0 and image_data > 0 and crc_offset + 4 == len(data),
                    f"{path.name}: incomplete PNG image")
            return struct.unpack_from(">II", data, 16)
        offset = crc_offset + 4
    raise ValueError(f"{path.name}: missing PNG end chunk")


def captures(path):
    columns = ("station", "baseline_image", "variant_image", "width", "height",
               "baseline_view_id", "variant_view_id")
    measurements = unique(rows(path, columns), "station")
    result = []
    for row in measurements:
        extent = (int(row["width"]), int(row["height"]))
        require(min(extent) > 0, "expected positive image dimensions")
        station = row["station"]
        require(row["baseline_view_id"] == row["variant_view_id"], f"{station}: view ID differs")
        images = [(path.parent / row[field]).resolve()
                  for field in ("baseline_image", "variant_image")]
        require(images[0] != images[1], f"{station}: baseline and variant use the same file")
        for image in images:
            require(image.is_relative_to(path.parent.resolve()), f"{station}: image is outside bundle")
            require(png_extent(image) == extent, f"{station}: image size differs from receipt")
        result.append({"station": station, "resolution": list(extent), "view_id": row["baseline_view_id"]})
    return result


def native_timing(path):
    counts = ("solid_triangles", "translucent_triangles")
    fields = ("cook_ms", "capture_readback_ms", *counts)
    records = unique(rows(path, ("run", "backend", *fields)), "run")
    require(len({row["backend"] for row in records}) == 1, "native capture backends differ")
    result = {}
    for run, (row,) in grouped_runs(records).items():
        stats = {field: numeric(row, field) for field in fields}
        require(stats["cook_ms"] > 0 and stats["capture_readback_ms"] > 0,
                f"{run}: expected positive native timings")
        require(int(row["solid_triangles"]) > 0 and int(row["translucent_triangles"]) >= 0,
                f"{run}: invalid triangle count")
        result[run] = {**stats, "backend": row["backend"]}
    return result


def performance(path):
    fields = ("frames", "p95_cpu_ms", "p95_gpu_ms", "peak_resident_bytes", "local_cook_ms")
    records = unique(rows(path, ("run", "hardware_id", "quality_id", *fields)), "run")
    for field in ("hardware_id", "quality_id"):
        require(len({row[field] for row in records}) == 1, f"benchmark {field} differs")
    result = {}
    for run, (row,) in grouped_runs(records).items():
        stats = {field: numeric(row, field) for field in fields}
        require(all(value > 0 for value in stats.values()), f"{run}: nonpositive performance metric")
        require(int(row["frames"]) > 0 and int(row["peak_resident_bytes"]) > 0,
                f"{run}: expected integer frame and byte counts")
        result[run] = stats
    require(result["baseline"]["frames"] == result["variant"]["frames"], "frame counts differ")
    return result


def road_controls(root):
    path = root / "road-state/support-profiles.csv"
    fields = tuple(f"{sampler}_{phase}_y_m" for sampler in ("cook", "rapier")
                   for phase in ("before", "after"))
    probes = rows(path, fields)
    errors = [
        abs(numeric(row, f"cook_{phase}_y_m") - numeric(row, f"rapier_{phase}_y_m"))
        for row in probes for phase in ("before", "after")
    ]
    changes = [numeric(row, "cook_after_y_m") - numeric(row, "cook_before_y_m") for row in probes]
    require(max(errors) <= SUPPORT_TOLERANCE_M, "Road State Rapier does not match cooked support")

    path = root / "road-state/neptune-outlet.csv"
    names = ("queued_before_m3", "received_m3", "queued_after_m3", "depth_before_m",
             "depth_after_m", "native_reloaded_depth_m")
    (transfer,) = rows(path, names)
    queued, accepted, after, initial_depth, depth, reloaded = (numeric(transfer, key) for key in names)
    error = math.fsum((queued, -accepted, -after))
    require(accepted > 0 and after >= 0 and initial_depth < depth == reloaded
            and abs(error) <= WATER_TOLERANCE_M3, "Neptune outlet transfer or saved depth differs")
    dry = png_extent(root / "road-state/dry-before.png")
    wet = png_extent(root / "road-state/wet-worn-after.png")
    require(dry == wet, "Road State capture resolutions differ")

    path = root / "timber-camp-601/diagonal-wheels.csv"
    # Airborne rows have no support measurement. Validate the numeric values
    # only after filtering to wheel contacts that actually carried load.
    loads = [row for row in rows(path, ("contact",))
             if row["contact"] == "1" and numeric(row, "load_n") > 0]
    require(loads, "Timber Camp loaded no wheels")
    wheel_error = max(abs(numeric(row, "support_query_error_m")) for row in loads)
    require(wheel_error <= SUPPORT_TOLERANCE_M, "Timber Camp wheel support differs by over 1 mm")
    return {
        "gravel_state": {"probes": len(probes), "max_support_error_m": max(errors),
                         "min_height_change_m": min(changes), "max_height_change_m": max(changes),
                         "outlet_received_m3": accepted, "outlet_balance_error_m3": error,
                         "capture_resolution": list(dry)},
        "timber_camp_diagonal": {"loaded_contacts": len(loads), "max_support_query_error_m": wheel_error},
    }


def check(function, path):
    try:
        return {"status": "passed", "metrics": function(path)}
    except (ArithmeticError, ValueError, OSError) as error:
        return {"status": "failed", "reason": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-dir", type=Path, default=EVIDENCE / "terrain-benchmark")
    parser.add_argument("--require-paired", action="store_true",
                        help="fail if required paired island receipts are absent")
    parser.add_argument("--plot", type=Path, metavar="PNG",
                        help="render the verified terrain height deltas with Matplotlib")
    options = parser.parse_args()
    controls = check(road_controls, EVIDENCE)
    paired = {}
    for name, filename, function in (
        ("terrain", "terrain-samples.csv", terrain),
        ("runoff", "runoff-paths.csv", runoff),
        ("wheels", "wheel-support.csv", wheels),
        ("rain", "rain-ledger.csv", rain),
        ("captures", "captures.csv", captures),
        ("performance", "performance.csv", performance),
    ):
        path = options.paired_dir / filename
        paired[name] = check(function, path) if path.exists() else {
            "status": "pending",
            "missing_file": filename,
        }
    timing_path = options.paired_dir / "native-timing.csv"
    timing = check(native_timing, timing_path) if timing_path.exists() else {
        "status": "pending",
        "missing_file": timing_path.name,
    }
    print(json.dumps({"road_controls": controls, "paired_island": paired, "native_timing": timing},
                     indent=2, allow_nan=False))
    if options.plot:
        if paired["terrain"]["status"] != "passed":
            parser.error("--plot needs a verified terrain-samples.csv")
        try:
            plot_terrain(options.paired_dir / "terrain-samples.csv", options.plot)
        except (ImportError, ValueError, OSError) as error:
            parser.error(f"terrain plot: {error}")
    statuses = {controls["status"], *(result["status"] for result in paired.values())}
    if timing["status"] == "failed":
        statuses.add("failed")
    return int("failed" in statuses or (options.require_paired and "pending" in statuses))


if __name__ == "__main__":
    sys.exit(main())
