#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure fresh-process Trail Island starts on hardware with an isolated player cache.

Cold means no Foreplay cooked files; OS, filesystem and driver caches are not
flushed. Process launch to the first logged PNG includes render, readback and
PNG encoding. Later shots exercise streaming and are not part of startup time.
Use --window only with a probe-enabled build to measure the actual window's
first GPU completion. Window measurements have a separate endpoint.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

if __package__:
    from .verify_realism_gpu import check, png, record
else:
    from verify_realism_gpu import check, png, record

ROOT = Path(__file__).resolve().parents[1]
# Clear developer switches which change scene density, settings, cache paths
# and renderer selection. The manifest is the only source of game settings.
OVERRIDES = {"GRASS_OFF", "GC_OFF", "GRASS_STATS", "FALLS_DRY", "FALLS_NO_SPRAY",
             "FALLS_DROPLETS", "POST_NO_NEAR", "POST_NO_AO", "PLAY_PROFILE", "FOREPLAY_INSTINCT"}
SCENE = re.compile(r"^\[scene\] opaque (\d+) tris, glass (\d+) tris, roads (\d+) tris, (\d+) instanced sets \((\d+) tris\)")
MILESTONES = {
    "[scene] layout ": "layout", "[scene] all parts ": "parts",
    "[scene] opaque ": "scene", "[render] device open": "device",
    "[render] material arrays submitted": "materials",
    "[render] textures ready": "textures", "[render] pipelines ready": "pipelines",
    "[render] ray-traced water:": "reflections",
    "[play] shot ": "first_capture",
}
START = "foreplay.island.start/1"
GRAPHICS = "foreplay.island.graphics/1"
PRESENT = "foreplay.island.first-frame/1"


def cache_bytes(directory):
    return sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())


def timed_run(cmd, env, log_file):
    if sys.platform == "darwin":
        cmd = ["/usr/bin/time", "-l", *cmd]
    at = {}
    with log_file.open("xb") as log:
        start = time.monotonic_ns()

        def elapsed():
            return round((time.monotonic_ns() - start) / 1e6, 3)

        with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as p:
            for raw in p.stdout:
                ms = elapsed()
                log.write(raw)
                log.flush()
                line = raw.decode(errors="replace")
                for prefix, key in MILESTONES.items():
                    if key not in at and line.startswith(prefix):
                        at[key] = ms
                        print(f"  {key} at {ms / 1000:.3f}s", flush=True)
                if line.startswith("{"):
                    for schema, key in ((START, "game"), (GRAPHICS, "renderer"), (PRESENT, "present")):
                        if schema in line and key not in at:
                            at[key] = ms
                            print(f"  {key} at {ms / 1000:.3f}s", flush=True)
            result = p.wait()
        at["exit"] = elapsed()
    check(result == 0, f"player exited {result}, see {log_file}")
    return at, log_file.read_text(errors="replace")


def verify_run(log, dest, launch, shots, at):
    gpu = record(log, "foreplay.player.adapter/1")
    check(gpu["deviceType"] in ("IntegratedGpu", "DiscreteGpu"), "hardware GPU required")
    scene, graphics = record(log, START), record(log, GRAPHICS)
    check(scene["level"] == launch["level"] and scene["spawn"] == launch["spawn"],
          "unexpected player start")
    check(scene["clothed"] and scene["genny"] and scene["trails"] > 0, "missing hero or trails")
    check(all(graphics[k] for k in ("tessera", "grass", "neptune_falls")), "missing graphics")
    check(all(graphics["graphics"][k] == v for k, v in launch["graphics"].items()),
          "settings changed")
    mesh = next((m.groups() for line in log.splitlines() if (m := SCENE.match(line))), None)
    check(mesh and all(int(n) > 0 for n in mesh), "missing scene totals")
    records = [json.loads(s) for s in log.splitlines() if s.startswith("{") and '"schema"' in s]
    frames = [r for r in records if r.get("schema") == "foreplay.player.shot/1"]
    if shots is None:
        first = record(log, PRESENT)
        check(first["kind"] == "present" and first["triangles"][0] > 0, "no presented scene")
        check(first["width"] == launch["width"] and first["height"] == launch["height"]
              and first["scale"] == launch["render_scale"], "unexpected window resolution")
        check(0 < at["present"] <= at["exit"], "invalid first present")
    else:
        check([f["name"] for f in frames] == shots, "missing shot or wrong order")
        check(0 < at["first_capture"] < at["exit"] and frames[0]["t"] == 0, "invalid opening")
    for frame in frames:
        check(frame["graphics"] == graphics["graphics"] and frame["triangles"][0] > 0,
              "settings or geometry changed")
        file = dest / (frame["name"] + ".png")
        frame["sha256"] = png(file)
        with file.open("rb") as stream:
            header = stream.read(24)
        check([int.from_bytes(header[i:i+4], "big") for i in (16, 20)] ==
              [launch["width"], launch["height"]], "wrong resolution")
    if shots is not None:
        check(len({r["sha256"] for r in frames}) > 1, "no movement")
    reflection = re.search(r"^\[render\] ray-traced water: (\d+) triangles", log, re.M)
    if "ray_traced_water" in graphics:
        check(bool(reflection) == graphics["ray_traced_water"], "missing reflection geometry")
    if reflection:
        check(int(reflection[1]) > 0, "empty reflection geometry")
    run = {"gpu": gpu, "scene": scene, "graphics": graphics, "mesh": list(map(int, mesh)),
           "at_ms": at, "frames": frames, "ray_tracing": "reflections" in at,
           "reflection_triangles": int(reflection[1]) if reflection else 0,
           "startup": [r for r in records if r.get("schema") in
                       ("foreplay.island.cache/1", "foreplay.island.hero/1",
                        "foreplay.island.upload/1", "foreplay.island.first-frame/1")]}
    if times := re.search(r"([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys", log):
        run["cpu_s"] = float(times[2]) + float(times[3])
    for k, label in (("page_faults", "page faults"), ("page_reclaims", "page reclaims"),
                     ("instructions", "instructions retired"), ("cycles", "cycles elapsed"),
                     ("max_rss_bytes", "maximum resident set size"),
                     ("peak_footprint_bytes", "peak memory footprint")):
        if m := re.search(r"(\d+)\s+" + label, log):
            run[k] = int(m.group(1))
    return run


def compare(previous, current):
    # A new binary can expose additional hardware capabilities. Every
    # previously reported setting and enabled system must still match.
    for k, v in previous["graphics"].items():
        check(current["graphics"].get(k) == v, f"unmatched graphics {k}")
    for k in ("gpu", "scene", "mesh", "ray_tracing"):
        check(previous[k] == current[k], f"unmatched {k}")
    if "reflection_triangles" in previous:
        check(previous["reflection_triangles"] == current["reflection_triangles"],
              "unmatched reflection geometry")


def verify_reuse(cold, warm):
    """Check actual reuse within a build. Older players may lack cache traces."""
    def products(run, action):
        return {r["part"]: r["bytes"] for r in run["startup"]
                if r.get("schema") == "foreplay.island.cache/1" and r["action"] == action}

    stored = products(cold, "stored")
    hits = products(warm, "hit")
    rebuilt = products(warm, "stored")
    # A probe may exit while asynchronous animal builders are still running.
    # If an animal was ready on the cold start and is requested again, it
    # must also hit. Static products must always be present at this point.
    for name, size in stored.items():
        check(name not in rebuilt, f"warm run recooked {name}")
        if not name.startswith("island-animal-") or name in hits:
            check(hits.get(name) == size, f"missing or mismatched warm hit for {name}")
    if any(r.get("outfit_cache") == "cooked" for r in cold["startup"]):
        check(any(r.get("outfit_cache") == "hit" for r in warm["startup"]),
              "warm run missed the player outfit")
    return {"stored_cold": len(stored), "warm_hits": len(hits),
            "hit_bytes": sum(hits.values()), "stored_warm": len(rebuilt)}


def series(args, out, player, base):
    """Yield the initial receipt and each completed trial. Finalize on exhaustion."""
    game = args.project.resolve()
    manifest = game / "Game.fpproject" if game.is_dir() else game
    launch = json.loads(manifest.read_bytes())["launch"]
    check(launch["level"] == "trail-island" and launch["spawn"] == "trail", "use the sandbox")
    check(player.is_file() and args.warm >= 1, "supply a release player and at least one warm run")
    script = [{"t": 0, "shot": "opening"}, *json.loads((manifest.parent / "play-scripts/smoke.json").read_text())]
    shots = [s["shot"] for s in script if "shot" in s]
    check(all(re.fullmatch("[A-Za-z0-9_-]+", name) for name in shots), "invalid shot name")
    check(len(set(shots)) == len(shots), "duplicate shot")
    binary = player.read_bytes()
    if args.window:
        check(b"FP_STARTUP_PROBE" in binary, "window probe requires a supported player build")
    player_hash = hashlib.sha256(binary).hexdigest()
    del binary
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    cache = out / "cache"
    cache.mkdir()
    playback = out / "play.json"
    playback.write_text(json.dumps(script))
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("FP_") and key not in OVERRIDES}
    env.update(FP_CACHE_DIR=str(cache), FP_SETTINGS=str(out / "settings.json"))
    endpoint = "present" if args.window else "first_capture"
    if args.window:
        env["FP_STARTUP_PROBE"] = "1"
    report = {"schema": "foreplay.startup/1", "endpoint": endpoint, "passed": False, "runs": {},
              "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(playback.read_bytes()).hexdigest(),
              "player_sha256": player_hash}
    if base:
        check(base["endpoint"] == endpoint and base["manifest_sha256"] == report["manifest_sha256"] and
              base["script_sha256"] == report["script_sha256"], "different project or script")

    def save():
        (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")

    save()
    yield report
    for i in range(args.warm + 1):
        label = "cold" if i == 0 else f"warm-{i}"
        print(out.name, label, flush=True)
        before = cache_bytes(cache)
        check((before == 0) == (i == 0), "expected a cold start followed by warm starts")
        dest = out / label
        cmd = [player, "--project", manifest]
        if not args.window:
            cmd.extend(["--play-script", playback, "--capture", dest])
        load = os.getloadavg() if hasattr(os, "getloadavg") else None
        at, log = timed_run(cmd, env, out / (label + ".log"))
        run = verify_run(log, dest, launch, None if args.window else shots, at)
        run.update(cache_before=before, cache_after=cache_bytes(cache), load_before=load)
        report["runs"][label] = run
        save()
        if i:
            compare(report["runs"]["cold"], run)
            run["reuse"] = verify_reuse(report["runs"]["cold"], run)
        if base and base["passed"]:
            compare(base["runs"]["cold"], run)
        yield report
    times = [run["at_ms"][endpoint] for run in report["runs"].values()]
    report[endpoint + "_ms"] = {"cold": times[0], "warm_median": statistics.median(times[1:])}
    if base:
        check(base["passed"], "baseline did not finish")
        report["baseline_sha256"] = base["player_sha256"]
        report["speedup"] = {k: base[endpoint + "_ms"][k] / v
                             for k, v in report[endpoint + "_ms"].items()}
    report["passed"] = True
    save()
    print(out / "receipt.json", report[endpoint + "_ms"], report.get("speedup", {}))


def benchmark(args):
    out = args.output.resolve()
    if not args.reference_player:
        check(not args.candidate_first, "--candidate-first requires --reference-player")
        base = json.loads(args.baseline.read_text()) if args.baseline else None
        if base:
            check(base["passed"], "baseline did not finish")
        for _ in series(args, out, args.player.resolve(), base):
            pass
        return

    # A B, B A, A B, ... keeps the two builds close together in time
    # without overlapping their GPU work or sharing a game cache.
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    reference = series(args, out / "reference", args.reference_player.resolve(), None)
    base = next(reference)
    candidate = series(args, out / "candidate", args.player.resolve(), base)
    current = next(candidate)
    for report in (base, current):
        report["cold_order"] = ["candidate", "reference"] if args.candidate_first else ["reference", "candidate"]
    for i in range(args.warm + 1):
        reverse = args.candidate_first != bool(i % 2)
        first, second = (candidate, reference) if reverse else (reference, candidate)
        next(first)
        next(second)
        label = "cold" if i == 0 else f"warm-{i}"
        compare(base["runs"][label], current["runs"][label])
    # Finalize the reference before calculating speedups for the candidate.
    for runs in (reference, candidate):
        for _ in runs:
            pass


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--project", required=True, type=Path)
    cli.add_argument("--player", required=True, type=Path)
    cli.add_argument("--window", action="store_true", help="Open and exit after the first native present")
    cli.add_argument("--warm", type=int, default=2)
    cli.add_argument("--candidate-first", action="store_true", help="Reverse the order for a second paired series")
    control = cli.add_mutually_exclusive_group()
    control.add_argument("--reference-player", type=Path, help="Alternate two builds with isolated caches")
    control.add_argument("--baseline", type=Path, help="Matching receipt.json from an earlier build")
    benchmark(cli.parse_args())
