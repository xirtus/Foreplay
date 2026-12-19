#!/usr/bin/env python3
"""Run standalone Triton water A/B separately per variant and summarize results."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import os
import re
import shutil
from statistics import median
import struct
import subprocess


TRITON_RT = ("triton-rt", "neptune")
OCEAN_MODES = [("triton", "triton"), ("neptune", "triton"), ("neptune-rt", "triton"), TRITON_RT]
CASES = {
    "ocean": ("Open ocean", OCEAN_MODES),
    "breakers": ("Breakers", OCEAN_MODES),
    "pier": ("Pier dive", OCEAN_MODES),
    "falls": ("Waterfall", [("triton", "triton"), ("triton", "neptune"), TRITON_RT]),
    "ride": ("Jet ski chase", [("triton", "triton"), TRITON_RT]),
}
MIB = 1024**2


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="compiled ultra_water executable")
    parser.add_argument("--out", type=Path, required=True, help="empty/new results directory")
    parser.add_argument("--workdir", type=Path, default=Path.cwd(), help="benchmark repository")
    parser.add_argument("--case", choices=CASES, action="append", help="repeat to select cases; default ocean and falls")
    parser.add_argument("--variant", choices=("triton", "triton-rt", "neptune", "neptune-rt"), action="append", help="repeat to select modes")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--quality", choices=("desktop", "ultra", "mobile", "speed"), default="desktop")
    parser.add_argument("--warmup", type=int, default=45)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--report-only", action="store_true", help="regenerate outputs from a completed manifest")
    args = parser.parse_args()
    if not args.report_only and (args.binary is None or not args.binary.is_file()):
        parser.error("--binary must be an existing ultra_water executable")
    if min(args.repeats, args.width, args.height, args.frames, args.warmup) <= 0:
        parser.error("dimensions, repetitions, measured frames and warmup frames must be positive")
    return args


def command_text(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def label_for(case, ocean, falls):
    return falls if case == "falls" and ocean == "triton" else ocean


def run_one(args, root, case, view, repeat, ocean, falls, match_live_coast):
    label = label_for(case, ocean, falls)
    folder = root / "runs" / case / f"{repeat:02d}-{label}"
    folder.mkdir(parents=True)
    bench = folder / "bench.json"
    time_log = folder / "time.txt"
    capture = folder / "capture"
    log = folder / "renderer.log"
    cmd = [
        "/usr/bin/time", "-l", "-o", str(time_log), str(args.binary.resolve()),
        "--capture", str(capture), "--view", view,
        "--width", str(args.width), "--height", str(args.height),
        "--quality", args.quality, "--ocean", ocean, "--falls", falls,
        "--warmup", str(args.warmup), "--frames", str(args.frames),
        "--bench-json", str(bench),
    ]
    if match_live_coast:
        cmd.append("--live-coast")
    if case == "ride":
        cmd.append("--jet-ski-replay")
    env_overrides = {
        "WGPU_BACKEND": "metal",
        # Force the same optional-material fallback even if the user's environment has the pack.
        "ULTRA_WATER_MATERIALS": str(folder / "absent-photo-materials.bin"),
    }
    write_json(folder / "command.json", {"argv": cmd, "env": env_overrides})
    print(f"{case} repetition {repeat}/{args.repeats}, {label}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(cmd, cwd=args.workdir, env={**os.environ, **env_overrides},
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"renderer exited {result.returncode}; see {log}")

    shot = capture / (view.lower().replace(" ", "-") + ".png")
    with shot.open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:24]) != (args.width, args.height):
        raise RuntimeError(f"unexpected capture format or dimensions: {shot}")
    profile = time_log.read_text()
    peak_rss = parse_bytes(profile, "maximum resident set size")
    if peak_rss is None:
        raise RuntimeError(f"maximum resident set size unavailable in {time_log}")
    return {
        "case": case, "view": view, "variant": label, "repeat": repeat,
        "ocean": ocean, "falls": falls,
        "bench_json": str(bench.relative_to(root)),
        "capture_png": str(shot.relative_to(root)),
        "log": str(log.relative_to(root)),
        "time_log": str(time_log.relative_to(root)),
        "peak_rss_bytes": peak_rss,
        "peak_footprint_bytes": parse_bytes(profile, "peak memory footprint"),
    }


def parse_bytes(profile, label):
    match = re.search(rf"^\s*(\d+)\s+{re.escape(label)}\s*$", profile, re.MULTILINE)
    return int(match[1]) if match else None


def run_matrix(args, root):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"benchmark output must be empty: {root}")
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": command_text("/usr/sbin/sysctl", "-n", "hw.model"),
        "macos": command_text("/usr/bin/sw_vers", "-productVersion"),
        "macos_build": command_text("/usr/bin/sw_vers", "-buildVersion"),
        "architecture": command_text("/usr/bin/uname", "-m"),
        "system_memory_bytes": int(command_text("/usr/sbin/sysctl", "-n", "hw.memsize")),
        "git_head": command_text("git", "rev-parse", "HEAD", cwd=args.workdir),
        "git_dirty": bool(command_text("git", "status", "--porcelain", cwd=args.workdir)),
        "binary": str(args.binary.resolve()),
        "binary_bytes": args.binary.stat().st_size,
        "binary_mtime_ns": args.binary.stat().st_mtime_ns,
        "settings": {"width": args.width, "height": args.height, "quality": args.quality,
                     "warmup_frames": args.warmup, "measured_frames": args.frames},
        "runs": [],
    }
    manifest_path = root / "manifest.json"
    write_json(manifest_path, manifest)
    for case in dict.fromkeys(args.case or ["ocean", "falls"]):
        view, configurations = CASES[case]
        if args.variant:
            configurations = [pair for pair in configurations if label_for(case, *pair) in args.variant]
        if not configurations:
            raise RuntimeError(f"no selected variants are valid for {case}")
        match_live_coast = any(ocean == "triton-rt" for ocean, _ in configurations)
        for repeat in range(1, args.repeats + 1):
            order = configurations if repeat % 2 else reversed(configurations)
            for ocean, falls in order:
                record = run_one(args, root, case, view, repeat, ocean, falls, match_live_coast)
                manifest["runs"].append(record)
                write_json(manifest_path, manifest)
    return manifest


def view_metrics(root, run, settings):
    data = json.loads((root / run["bench_json"]).read_text())
    expected = {key: settings[key] for key in ("width", "height", "quality", "warmup_frames")}
    expected.update(ocean=run["ocean"], falls=run["falls"])
    for key, value in expected.items():
        if data.get(key) != value:
            raise RuntimeError(f"{run['bench_json']} expected {key}={value!r}, found {data.get(key)!r}")
    for mode, triangles in (("neptune-rt", "neptune_rt_triangles"), ("triton-rt", "triton_rt_triangles")):
        if data["ocean"] == mode and not data.get(triangles):
            raise RuntimeError(f"{run['bench_json']} did not confirm a populated {mode} ray scene")
    if data["ocean"] == "triton-rt" and not data.get("live_coast_waves"):
        raise RuntimeError(f"{run['bench_json']} did not confirm Live coastal waves")
    views = data["views"]
    if isinstance(views, dict):
        view = views[run["view"]]
    elif len(views) == 1:
        view = views[0]
    else:
        raise RuntimeError(f"expected one view in {run['bench_json']}")
    if view.get("name", view.get("view", run["view"])) != run["view"]:
        raise RuntimeError(f"unexpected view in {run['bench_json']}")
    samples = settings["measured_frames"]
    final_time = (settings["warmup_frames"] + samples - 1) / 60
    if view.get("samples") != samples or not math.isclose(view.get("final_time_s", -1), final_time, abs_tol=1e-6):
        raise RuntimeError(f"unmatched samples or simulation time in {run['bench_json']}")
    if run["case"] == "ride" and not view.get("jet_ski_replay"):
        raise RuntimeError(f"{run['bench_json']} did not report the scripted ride telemetry")
    return data, view


def summarize_stats(samples, name):
    values = [sample.get(name) for sample in samples]
    if not all(values):
        return None
    for item in values:
        ordered = [item[key] for key in ("min", "median", "p95", "max")]
        if any(not math.isfinite(value) or value < 0 for value in ordered) or ordered != sorted(ordered):
            raise RuntimeError(f"invalid timing statistics for {name}: {item}")
    return {"median": median(item["median"] for item in values),
            "p95": median(item["p95"] for item in values),
            "min": min(item["min"] for item in values),
            "max": max(item["max"] for item in values)}


def verify_ride_pairing(pairs):
    matched = [variants for variants in pairs.values() if variants.keys() >= {"triton", "triton-rt"}]
    for variants in matched:
        raster, hybrid = variants["triton"], variants["triton-rt"]
        a, b = raster["end_position_m"], hybrid["end_position_m"]
        if (math.hypot(a[0] - b[0], a[2] - b[2]) > 1e-7
                or abs(a[1] - b[1]) > 0.005
                or abs(raster["wet_wake_steps"] - hybrid["wet_wake_steps"]) > 1
                or abs(raster["hull_water_range_m"] - hybrid["hull_water_range_m"]) > 0.005):
            raise RuntimeError(f"optics changed the scripted jet-ski trajectory or wake: {variants}")
    return {
        "matched_pairs": len(matched),
        "identical_telemetry_pairs": sum(p["triton"] == p["triton-rt"] for p in matched),
    }


def summarize(root, manifest):
    groups = {}
    hardware = None
    render_settings = None
    ride_pairs = {}
    for run in manifest["runs"]:
        data, view = view_metrics(root, run, manifest["settings"])
        this_hardware = (data["adapter"], data["backend"])
        if hardware is not None and hardware != this_hardware:
            raise RuntimeError("benchmark runs used different adapters or backends")
        hardware = this_hardware
        current_settings = {key: data.get(key) for key in ("build", "render_width", "render_height", "msaa")}
        if render_settings is not None and render_settings != current_settings:
            raise RuntimeError("benchmark runs used different build, internal dimensions or antialiasing")
        render_settings = current_settings
        key = (run["case"], run["variant"])
        groups.setdefault(key, []).append((run, data, view))
        if run["case"] == "ride":
            ride_pairs.setdefault(run["repeat"], {})[run["variant"]] = view["jet_ski_replay"]
    if hardware is None:
        raise RuntimeError("manifest has no completed benchmark runs")
    rows = []
    for (case, variant), pairs in groups.items():
        runs, profiles, samples = zip(*pairs)
        rss_values = [run["peak_rss_bytes"] for run in runs]
        rows.append({
            "case": case, "variant": variant, "view": runs[0]["view"], "runs": len(runs),
            "latency_ms": summarize_stats(samples, "latency_ms"),
            "encode_ms": summarize_stats(samples, "encode_ms"),
            "gpu_ms": summarize_stats(samples, "gpu_ms"),
            "peak_rss_bytes": {"median": median(rss_values), "min": min(rss_values), "max": max(rss_values)},
            "representative_capture": runs[0]["capture_png"],
            "neptune_rt_triangles": profiles[0].get("neptune_rt_triangles"),
            "triton_rt_triangles": profiles[0].get("triton_rt_triangles"),
            "jet_ski_replay": samples[0].get("jet_ski_replay"),
            "live_coast_waves": profiles[0].get("live_coast_waves"),
            "procedural_live_coast": profiles[0].get("procedural_live_coast"),
            "gpu_allocated_bytes": profiles[0].get("gpu_allocated_bytes"),
            "gpu_reserved_bytes": profiles[0].get("gpu_reserved_bytes"),
            "neptune_ocean_bytes": profiles[0].get("neptune_ocean_bytes"),
            "neptune_falls_simulation_bytes": profiles[0].get("neptune_falls_simulation_bytes"),
        })
    return {"adapter": hardware[0], "backend": hardware[1],
            "settings": {**manifest["settings"], **render_settings}, "variants": rows,
            "jet_ski_parity": verify_ride_pairing(ride_pairs)}


def generate_sheet(root, case, rows):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or len(rows) < 2:
        return None
    path = root / f"{case}-contact-sheet.png"
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    for row in rows:
        command.extend(["-i", str(root / row["representative_capture"])])
    command.extend(["-filter_complex", f"hstack=inputs={len(rows)}", "-frames:v", "1",
                    "-threads", "1", str(path)])
    subprocess.run(command, check=True)
    return path.name


def format_ms(stats):
    return f"{stats['median']:.2f} / {stats['p95']:.2f}" if stats else "unavailable"


def format_rss(stats):
    values = [stats[key] / MIB for key in ("median", "min", "max")]
    return f"{values[0]:,.1f} ({values[1]:,.1f}–{values[2]:,.1f})"


def write_report(root, manifest, summary):
    settings = summary["settings"]
    adapter = summary["adapter"]
    if isinstance(adapter, dict):
        adapter = adapter.get("name", adapter)
    render_details = ""
    if settings["render_width"] is not None:
        render_details = (f" Internal targets {settings['render_width']}×{settings['render_height']}, "
                          f"{settings['msaa']}× MSAA, `{settings['build']}` build.")
    dirty = " with local edits" if manifest.get("git_dirty") else ""
    lines = [
        "# Standalone Triton water comparison", "",
        f"{adapter} via {summary['backend']} on {manifest['host']}, macOS {manifest['macos']} ({manifest['macos_build']}).",
        f"Foreplay `{manifest['git_head']}`{dirty}. Output {settings['width']}×{settings['height']}, {settings['quality']} quality, "
        f"{settings['warmup_frames']} warmup frames and {settings['measured_frames']} timed frames per fresh process." + render_details, "",
        "Whole-frame latency includes CPU encoding, submission and waiting for the completed frame. GPU time covers the timed command buffer using device timestamps. "
        "Neptune ocean modes run both FFTs in the integrated frame. Triton drives shared water queries, caustics and coastal effects while Neptune supplies the rendered ocean. "
        "All figures include the shared scene. Timings are medians across runs of each run’s p50 and p95.", "",
        "Peak RSS is the child process’s macOS high-water mark in MiB, including scene setup and image output. "
        "The contact sheets use the first repetition and the common material fallback.", "",
        "| View | Variant | Runs | Whole frame p50 / p95 (ms) | GPU p50 / p95 (ms) | Encode/submit p50 / p95 (ms) | Peak RSS MiB, median (range) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["variants"]:
        lines.append(f"| {row['view']} | {row['variant']} | {row['runs']} | {format_ms(row['latency_ms'])} | "
                     f"{format_ms(row['gpu_ms'])} | {format_ms(row['encode_ms'])} | {format_rss(row['peak_rss_bytes'])} |")
    sized_rows = [row for row in summary["variants"] if row["neptune_ocean_bytes"] or row["neptune_falls_simulation_bytes"]]
    if sized_rows:
        lines += ["", "## Logged Neptune GPU resources", "",
                  "The table covers explicit Neptune allocations. Full Triton and driver allocation totals are unavailable here. "
                  "The ray-scene acceleration structures and waterfall depth bridge are outside these byte counters.", "",
                  "| View | Variant | Solver | Renderer | Ocean depth bridge | Falls simulation and ribbons | Reported total |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for row in sized_rows:
            sizes = row["neptune_ocean_bytes"] or {}
            cells = [sizes.get("solver"), sizes.get("renderer"), sizes.get("forward_depth"),
                     row["neptune_falls_simulation_bytes"]]
            total = sum(value for value in cells if value is not None)
            sizes_text = " | ".join(f"{value:,} B" if value is not None else "—" for value in cells)
            lines.append(f"| {row['view']} | {row['variant']} | {sizes_text} | {total:,} B ({total / MIB:.2f} MiB) |")

    parity = summary["jet_ski_parity"]
    if parity["matched_pairs"]:
        lines += ["", "## Scripted ride parity", "",
                  f"All {parity['matched_pairs']} pairs matched within the trajectory and wake tolerances. "
                  f"{parity['identical_telemetry_pairs']} pairs matched every telemetry field exactly."]

    for case in dict.fromkeys(row["case"] for row in summary["variants"]):
        rows = [row for row in summary["variants"] if row["case"] == case]
        lines += ["", f"## {rows[0]['view']}", ""]
        for name, count in (("Neptune RT", "neptune_rt_triangles"), ("Triton RT", "triton_rt_triangles")):
            rt = next((row[count] for row in rows if row[count]), None)
            if rt:
                lines += [f"{name} used a static ray scene with {rt:,} opaque triangles.", ""]
        sheet = generate_sheet(root, case, rows)
        if sheet:
            labels = ", ".join(row["variant"] for row in rows)
            lines += [f"Left to right, {labels}.", "", f"![{rows[0]['view']} comparison]({sheet})", ""]
        lines.append(" · ".join(f"[{row['variant']} PNG]({row['representative_capture']})" for row in rows))
    lines += ["", "[Run manifest](manifest.json) · [Aggregated metrics](summary.json)", ""]
    (root / "report.md").write_text("\n".join(lines))


def main():
    args = parse_args()
    root = args.out.resolve()
    if args.report_only:
        manifest = json.loads((root / "manifest.json").read_text())
    else:
        manifest = run_matrix(args, root)
    summary = summarize(root, manifest)
    write_json(root / "summary.json", summary)
    write_report(root, manifest, summary)
    print(root / "report.md", flush=True)


if __name__ == "__main__":
    main()
