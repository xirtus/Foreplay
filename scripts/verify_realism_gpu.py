#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Capture native player evidence into a fresh private directory.

Build foreplay-player and the rockforge_cave_walk example in the same profile.
Supply its debug or release directory as --bin-dir. The default suite uses
the mounted Fernbank walk. --public-only explicitly omits mounted play.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def png(path):
    with path.open("rb") as stream:
        check(stream.read(8) == b"\x89PNG\r\n\x1a\n", f"bad PNG {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(log, schema):
    for line in log.splitlines():
        if line.startswith("{"):
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict) and candidate.get("schema") == schema:
                return candidate
    raise ValueError(f"Missing {schema} in player output")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--mounts", type=Path, default=ROOT / "port_mounts")
    parser.add_argument("--public-only", action="store_true")
    parser.add_argument("--winter", type=Path, help="Local winter_crossing output")
    parser.add_argument("--present", action="store_true",
                        help="Also open a muted, 12-frame trial on the desktop")
    parser.add_argument("--frames", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.frames <= 240:
        parser.error("Use 1 to 240 frames per trial")
    out = args.output.resolve()
    if out.exists():
        parser.error("The output directory must be new")
    out.mkdir(mode=0o700, parents=True)
    exe = ".exe" if os.name == "nt" else ""
    player = args.bin_dir.resolve() / ("foreplay-player" + exe)
    cave = player.parent / "examples" / ("rockforge_cave_walk" + exe)
    mounts = args.mounts.resolve()
    env = os.environ.copy()
    style = ["--style", "moan"] if args.public_only else []
    if not args.public_only:
        env["FOREPLAY_TRIAL_MODELS"] = str(mounts / "coastal-trials")
    receipt = {"schema": "foreplay.native-realism/1", "profile": player.parent.name,
               "mounted": not args.public_only, "winter": args.winter is not None,
               "runs": {}, "failures": {}}

    def run(name, binary, flags, adapter=True):
        print(f"Running {name}", flush=True)
        log = out / f"{name}.log"
        with log.open("wb") as f:
            status = subprocess.run([binary, *flags], cwd=ROOT, env=env,
                                    stdout=f, stderr=subprocess.STDOUT, timeout=900)
        text = log.read_text(errors="replace")
        check(status.returncode == 0, f"exit {status.returncode}, see {log.name}")
        check("Validation Error" not in text, f"wgpu validation, see {log.name}")
        if adapter:
            device = record(text, "foreplay.player.adapter/1")
            check(device["deviceType"] in {"IntegratedGpu", "DiscreteGpu"},
                  f"hardware unconfirmed {device}")
            if "gpu" in receipt:
                check(receipt["gpu"] == device, "GPU changed between captures")
            receipt["gpu"] = device
        return text

    def validate(name):
        folder = out / name
        data = {}
        if name == "present":
            text = run(name, player, ["--showcase", "adventure", "--replay",
                                     "--mute", "--frames", "12", *style])
            check("Presented 12 frames" in text, "no bounded swapchain receipt")
            return {"frames": 12}
        if name == "boot":
            text = run(name, player, ["--self-test"], False)
            check("ALL SELF-TESTS PASSED" in text, "incomplete self-test")
            return {"hardware": next(line.strip() for line in text.splitlines()
                                     if "Hardware render output" in line)}
        if name == "cave":
            run(name, cave, [folder, "--capture"], False)
            report = (folder / "verification.txt").read_text()
            check("covered_depth_pixels=" in report and "ticks=432" in report,
                  "missing terrain support proof")
            for key in ("repeat_changed_pixels", "aged_bark_changed_pixels"):
                data[key] = int(next(line.split("=")[1] for line in report.splitlines()
                                     if line.startswith(key + "=")))
            check(data["aged_bark_changed_pixels"] > data["repeat_changed_pixels"] + 10,
                  "age effect indistinguishable from repeat noise")
            frames = ["cave-seam", "cave-portal-flora", "cave-portal-aged"]
        elif name == "terrain":
            run(name, player, ["--terrain-gallery", folder])
            stages = json.loads((folder / "terrain.json").read_text())
            frames = [f"{site}-{stage}" for site in ("highland", "canyon", "badlands", "alpine")
                      for stage in ("initial", "storm", "recovery")]
            check([s["name"] for s in stages] == frames, "missing terrain stages")
        elif name == "trials":
            text = run(name, player, ["--verify-gameplay", "--gallery", folder, *style])
            data["procedural_fallbacks"] = [line.strip() for line in text.splitlines()
                                            if "unmounted, using procedural actor" in line]
            trials = json.loads((folder / "results.json").read_text())
            check(len(trials) == 5, "expected five deterministic trial results")
            games = ["beacon", "adventure", "drive", "skate", "fly"]
            frames = ["trials", *games, *(g + "-finish" for g in games)]
        elif name == "fernbank":
            run(name, player, ["--fernbank", "--delivery", "--mute", "--record-inputs",
                               "--mount", mounts / "port-archives/hyper-gamedev-suite",
                               "--fernbank-overrides", mounts / "fernbank",
                               "--gallery", folder])
            captures = json.loads((folder / "results.json").read_text())["frames"]
            frames = [c["frame"] for c in captures]
            check(len({c["pixel_hash"] for c in captures}) > 1, "static gallery")
            check(all(c["paint_through_gpu_ms"] > 0 for c in captures), "missing timings")
            data["missing_max"] = max(c["missing"] for c in captures)
            data["count"] = len(captures)
        elif name == "winter":
            run(name, player, ["--winter-gallery", args.winter.resolve(), "--gallery", folder])
            winter = json.loads((folder / "receipt.json").read_text())
            frames = ["land", "powder", "branch", "ice", "river", "swim", "face"]
            check(winter["renderer"] == "foreplay-snow/fine" and 0 < winter["cell_m"] <= 0.02001,
                  "expected the Fine Snowfield renderer")
            check(winter["cabin_groups"] == 6, "regenerate the crossing with Polyamour materials")
            poses = winter["frames"]
            check(sorted(p["view"] for p in poses) == sorted(frames), "incomplete winter poses")
            check(all(p["firs"] > 0 and p["actor_triangles"] > 0 for p in poses),
                  "missing Snowfield grove or cast")
            data.update({k: winter[k] for k in ("renderer", "cell_m", "cabin_groups")})
        elif name == "benchmark":
            text = run(name, player, ["--benchmark-showcase", "--frames", str(args.frames), *style])
            bench = record(text, "foreplay.trial.bench/1")
            check(bench["frames"] == args.frames and len(bench["trials"]) == 4,
                  "incomplete benchmark")
            for t in bench["trials"]:
                check(0 < t["medianMs"] <= t["p95Ms"] and math.isfinite(t["p95Ms"]),
                      "invalid frame times")
            return bench
        else:
            raise ValueError(f"Unknown test {name}")
        data["png_sha256"] = {frame: png(folder / f"{frame}.png") for frame in frames}
        check(len(set(data["png_sha256"].values())) > 1, "all frames identical")
        return data

    tests = ["boot", "cave", "terrain", "trials", "benchmark"]
    if not args.public_only:
        tests.append("fernbank")
    if args.winter:
        tests.append("winter")
    if args.present:
        tests.append("present")
    receipt["requested"] = tests
    for name in tests:
        try:
            receipt["runs"][name] = validate(name)
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, StopIteration) as err:
            receipt["failures"][name] = str(err)
            print(f"{name} failed: {err}", file=sys.stderr)
        receipt["passed"] = len(receipt["runs"]) == len(tests)
        pending = out / "native.json.tmp"
        pending.write_text(json.dumps(receipt, indent=2) + "\n")
        pending.replace(out / "native.json")
    print(out / "native.json")
    return int(bool(receipt["failures"]))


if __name__ == "__main__":
    sys.exit(main())
