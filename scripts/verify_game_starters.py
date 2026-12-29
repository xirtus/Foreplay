#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Create real games through each frontend, reopen them and render actual play.

Use an unused output directory under assets-local or outside the checkout. Run the built native
executables from one profile. See docs/FOREPLAY_GAME_STARTER.md.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from realism_gallery import write_gallery
from verify_realism_gpu import check, png, record

ROOT = Path(__file__).resolve().parents[1]
NAME = "First Light"


def verify(args):
    out = args.output.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    bins = args.bin_dir.resolve()
    env = os.environ.copy()
    # Isolate generated and cooked assets. Use ordinary player settings.
    env["FP_CACHE_DIR"] = str(args.cache_dir.resolve() if args.cache_dir else out / "cache")
    for key in ("FP_NEAR", "FP_LOD", "FP_TRYST"):
        env.pop(key, None)
    receipt = {"schema": "foreplay.starter-check/1", "passed": False,
               "games": {}, "scenes": {}, "profile": bins.name}

    def save():
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def run(label, program, *flags):
        print(label, flush=True)
        log = out / (label + ".log")
        cmd = [bins / (program + (".exe" if os.name == "nt" else "")), *flags]
        if sys.platform == "darwin":
            cmd = ["/usr/bin/time", "-l", *cmd]
        with log.open("wb") as f:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        check(proc.returncode == 0, f"{label} failed ({proc.returncode}), see {log}")
        return log.read_text(errors="replace")

    games = {key: out / key / NAME for key in ("fpkit", "harness", "studio")}
    run("create-kit", "fpkit", "new", NAME, "--dir", games["fpkit"])
    run("create-harness", "foreplay-harness", "template", "new", games["harness"])
    run("create-studio", "foreplay-editor", "--headless", "--new-game", games["studio"], NAME)
    reference = None
    for source, path in games.items():
        manifest = path / "Game.fpproject"
        before = manifest.read_bytes()
        run("open-" + source, "foreplay-editor", "--headless", manifest)
        check(before == manifest.read_bytes(), f"Studio changed {source} on open")
        files = {str(f.relative_to(path)): hashlib.sha256(f.read_bytes()).hexdigest()
                 for f in path.rglob("*") if f.is_file()}
        if reference is None:
            reference = files
        check(files == reference, f"generated files differ in {source}")
        project = json.loads(before)
        launch = project["launch"]
        check(project["name"] == NAME and project["template"] == "sandbox", source)
        check(launch["level"] == "trail-island" and launch["spawn"] == "trail", source)
        check("tessera-scatter" in project["plugins"], "missing foliage plugin")
        receipt["games"][source] = {"manifest": files["Game.fpproject"], "launch": launch,
                                    "plugins": len(project["plugins"])}
    save()

    for scene in ("coastal-sandbox", "combat-arena"):
        directory = out / scene
        run("create-" + scene, "foreplay-harness", "template", "new", directory, scene)
        project = directory / "project.foreplay"
        run("open-" + scene, "foreplay-editor", "--headless", project)
        text = run("simulate-" + scene, "foreplay-player", "--run-fscn-headless", project, "240")
        check("ticks=240" in text, "scene tick count")
        receipt["scenes"][scene] = {"ticks": 240}
        save()

    for source, path in games.items():
        game = receipt["games"][source]
        launch = game["launch"]
        script = json.loads((path / "play-scripts/smoke.json").read_text())
        shots = [{"t": 0, "shot": "opening"}, *script]
        playback = out / (source + "-play.json")
        playback.write_text(json.dumps(shots))
        captures = out / (source + "-captures")
        start = time.monotonic()
        target = path if source == "studio" else path / "Game.fpproject"
        log = run("play-" + source, "foreplay-player", "--project", target,
                  "--play-script", playback, "--capture", captures)
        game["elapsed_s"] = time.monotonic() - start
        mem = re.search(r"(\d+)\s+maximum resident set size", log)
        if mem:
            game["max_rss_bytes"] = int(mem.group(1))
        adapter = record(log, "foreplay.player.adapter/1")
        check(adapter["deviceType"] in ("IntegratedGpu", "DiscreteGpu"), "hardware GPU required")
        check(adapter == receipt.setdefault("gpu", adapter), "different adapters")
        scene = record(log, "foreplay.island.start/1")
        check(scene["level"] == launch["level"] and scene["spawn"] == launch["spawn"],
              "player did not honor game launch")
        check(scene["genny"] and scene["clothed"] and scene["trails"] > 0, "missing cast, outfit or trails")
        graphics = record(log, "foreplay.island.graphics/1")
        check(all(graphics[key] for key in ("tessera", "grass", "neptune_falls")),
              "missing render systems")
        check(all(graphics["graphics"].get(k) == v for k, v in launch["graphics"].items()),
              "player did not apply the template settings")
        game.update(scene=scene, graphics=graphics)
        rows = [json.loads(line) for line in log.splitlines()
                if line.startswith("{") and "foreplay.player.shot/1" in line]
        check([r["name"] for r in rows] == [s["shot"] for s in shots if "shot" in s],
              "incomplete native shots")
        hashes = {}
        for row in rows:
            check(re.fullmatch(r"[A-Za-z0-9_-]+", row["name"]), "invalid frame name")
            file = captures / (row["name"] + ".png")
            hashes[file.name] = png(file)
            with file.open("rb") as stream:
                header = stream.read(24)
            dimensions = [int.from_bytes(header[i:i+4], "big") for i in (16, 20)]
            check(dimensions == [launch["width"], launch["height"]], "wrong resolution")
            check(row["frame_ms"] > 0 and math.isfinite(row["frame_ms"]), "invalid timing")
        check(len(set(hashes.values())) > 1, "static gameplay")
        game.update(shots=rows, sha256=hashes)
        save()
    receipt["passed"] = True
    save()
    gpu = receipt["gpu"]
    settings = " · ".join([gpu["adapter"], gpu["backend"], bins.name, "Trail Island"])
    groups = {}
    for source, game in receipt["games"].items():
        items = []
        for shot in game["shots"]:
            name = shot["name"]
            items.append([name.replace("_", " ").title(), f"{source}-captures/{name}.png"])
        groups[source.title() if source != "fpkit" else source] = items
    checks = "".join(f"<li>{label} <span>Passed</span></li>" for label in (
        "Identical starter files", "Studio reopen", "Trail spawn", "Genny and outfit",
        "Tessera forest floor", "Grass", "Neptune falls", "Graphics settings",
        "Coastal scene · 240 ticks", "Arena · 240 ticks"))
    write_gallery(out, groups, checks, settings, receipt="receipt.json")
    print(out / "review.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="Reuse an existing local player cache")
    verify(parser.parse_args())
