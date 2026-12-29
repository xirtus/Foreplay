#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the real island build script against isolated edits to each recipe."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SHOWCASE = ROOT / "crates/foreplay-showcase"
WATCH = "cargo:rerun-if-changed="
ENV = "cargo:rustc-env="
ATLASES = {"ROCK_MATERIAL", "GROUND_MATERIAL", "WALL_MATERIAL"}
CASES = {
    "../foreplay-fauna/src/batray.rs": {"SEA_LIFE", "ANIMAL"},
    "../foreplay-fauna/src/hammerhead.rs": {"SEA_LIFE", "ANIMAL"},
    "../foreplay-reef/src/settle.rs": {"SEA_LIFE"},
    "data/sea_life.json": {"SEA_LIFE"},
    "src/sea_life.rs": {"SEA_LIFE"},
    "src/play/beasts.rs": {"ANIMAL"},
    "src/play/train/cache.rs": {"TRAIN"},
    "src/rocktex.rs": {"ROCK_MATERIAL"},
    "src/groundtex.rs": {"GROUND_MATERIAL"},
    "src/walltex.rs": {"WALL_MATERIAL"},
    "src/rocktex/mipmaps.rs": ATLASES,
    "src/material_stream.rs": ATLASES,
    "../foreplay-render/src/pbr_material_atlas.rs": {"GROUND_MATERIAL"},
    "../../templates/coastal-materials/rock_07_diff_1k.jpg": {"ROCK_MATERIAL"},
    "../../templates/coastal-materials/bark_willow_diff_1k.jpg": {"GROUND_MATERIAL"},
    "src/town.rs": {"CITY", "VEGETATION"},
    "../foreplay-riviera/src/bake/wide.rs": {"CITY", "VEGETATION"},
    "data/sea_plants.json": {"VEGETATION"},
    "src/railway.rs": {"TRAIN", "CITY", "VEGETATION"},
    "src/play/app.rs": set(),
}


def keys(rows):
    return dict(line[len(ENV):].split("=", 1) for line in rows if line.startswith(ENV))


def verify(tmp):
    work = tmp / SHOWCASE.relative_to(ROOT)
    probe = tmp / ("recipes.exe" if os.name == "nt" else "recipes")
    subprocess.run(["rustc", "--edition=2024", SHOWCASE / "build.rs", "-o", probe], check=True)

    def run(cwd):
        return subprocess.check_output([probe], cwd=cwd, text=True).splitlines()

    # Reconstruct the watched source tree so every mutation stays in scratch.
    production = run(SHOWCASE)
    inputs = set()
    for row in production:
        if row.startswith(WATCH):
            source = (SHOWCASE / row[len(WATCH):]).resolve()
            dest = tmp / source.relative_to(ROOT)
            if source.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                inputs.update(source.glob("*.rs"))
            else:
                inputs.add(source)
    for source in inputs | {(SHOWCASE / f).resolve() for f in CASES}:
        dest = tmp / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    before = keys(run(work))
    if not before or keys(production) != before:
        raise RuntimeError("scratch source tree did not reproduce the build fingerprints")
    results = {}
    for name, affected in CASES.items():
        file = work / name
        original = file.read_bytes()
        file.write_bytes(original + b"\n ")
        after = keys(run(work))
        changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
        expected = {f"FP_{part}_COOK_ID" for part in affected}
        if changed != expected:
            raise RuntimeError(f"{name} invalidated {sorted(changed)}, expected {sorted(expected)}")
        results[name] = sorted(changed)
        file.write_bytes(original)
    if keys(run(work)) != before:
        raise RuntimeError("restoring the inputs did not restore the original keys")
    return {"passed": True, "inputs": len(inputs), "keys": before, "cases": results}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="fp-recipes-") as folder:
        print(json.dumps(verify(Path(folder)), indent=2))
