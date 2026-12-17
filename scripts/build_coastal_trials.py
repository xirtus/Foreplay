#!/usr/bin/env python3
"""Package a local Mac player. The original GLBs stay in the user's project mount."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE = "coastal-trials"


def run(*cmd, cwd=None):
    subprocess.run(cmd, check=True, cwd=cwd)


def package(player: Path, out: Path, smoke: bool, *, traffic: Path | None = None,
            hyper_archive: Path | None = None, offscreen: bool = False, wayfarer: bool = False) -> None:
    hyper = hyper_archive is not None
    executable = "fernbank" if hyper else EXECUTABLE
    title = "Fernbank" if hyper else "Coastal Trials"
    artwork = "Fernbank" if hyper else "Coastal"
    if wayfarer:
        if not hyper or not (hyper_archive / "wayfarer.json").is_file():
            raise ValueError("Wayfarer requires a local class binding file")
        title = "Fernbank Wayfarer"
        artwork = "Wayfarer"
    mounts = {}
    if hyper:
        archive = hyper_archive.expanduser().resolve(strict=True)
        for name in ("motion/native/manifest.json", "scene/world.json", "motion/actor.fpa",
                     "scene/audio/voices/index.json", "scene/climate.json"):
            if not (archive / name).is_file():
                raise ValueError(f"Missing required local file {name}")
        mounts["archive"] = str(archive)
        if wayfarer:
            mounts["wayfarer"] = True
    else:
        models = ROOT / "port_mounts/coastal-trials"
        if models.is_dir():
            mounts["models"] = str(models.resolve())
        if traffic:
            from check_coastal_traffic import validate
            mounts["traffic"] = str(validate(traffic))

    def validate_app(binary,stage):
        env = {k: v for k, v in os.environ.items() if not k.startswith("FOREPLAY_")}
        if not offscreen:
            subprocess.run([binary, "--frames", "12", "--mute"], cwd=stage,
                           check=True, env=env, timeout=45)
        if wayfarer:
            subprocess.run([binary, "--gallery", stage / "book"], cwd=stage,
                           check=True, env=env, timeout=120)
            frames = json.loads((stage / "book/results.json").read_text())["frames"]
            if not {"paths", "spells", "recharge", "restored", "renewed"}.issubset({f["frame"] for f in frames}):
                raise ValueError("Spellbook test failed")
        elif hyper:
            # Exercise production renderer, menus and in-world triggers independently
            # of shell mount overrides and the developer working directory.
            subprocess.run([binary, "--gallery", stage / "menu"],
                           cwd=stage, check=True, env=env, timeout=120)
            subprocess.run([binary, "--appearance", "--gallery", stage / "walk"],
                           cwd=stage, check=True, env=env, timeout=90)
            frames = json.loads((stage / "walk/results.json").read_text())["frames"]
            if [f["secondary"] for f in frames if f["frame"] in ("primary","secondary","reset")] != [False,True,False]:
                raise ValueError("Appearance pad test failed")
        else:
            subprocess.run([binary, "--verify-gameplay", "--gallery", stage / "games"],
                           cwd=stage, check=True, env=env, timeout=120)

    identifier = "dev.foreplay.wayfarer" if wayfarer else f"dev.foreplay.{executable}"
    assemble(player,out,executable,title,artwork,identifier,mounts,validate_app if smoke else None)


def assemble(player,out,executable,title,artwork,identifier,mounts,verify=None):
    """Build in a sibling folder and publish only after signature and smoke checks."""
    if out.suffix != ".app" or out.exists() or out.is_symlink():
        raise ValueError("Choose a new .app destination")
    if not player.is_file() or not os.access(player, os.X_OK):
        raise ValueError("Build the requested release binary first")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp).resolve()
        bundle = stage / out.name
        contents = bundle / "Contents"
        mac = contents / "MacOS"
        res = contents / "Resources"
        icons = stage / f"{artwork}.iconset"
        for folder in (mac, res, icons):
            folder.mkdir(parents=True)
        binary = mac / executable
        shutil.copyfile(player, binary)
        binary.chmod(0o755)
        (res / "Foreplay.json").write_text(json.dumps(mounts, sort_keys=True))
        run("swift", ROOT / "scripts/coastal_icon.swift", icons, artwork)
        run("iconutil", "-c", "icns", icons, "-o", res / f"{artwork}.icns")
        info = {
            "CFBundleDevelopmentRegion": "en",
            "CFBundleDisplayName": title,
            "CFBundleExecutable": executable,
            "CFBundleIconFile": f"{artwork}.icns",
            "CFBundleIdentifier": identifier,
            "CFBundleInfoDictionaryVersion": "6.0",
            "CFBundleName": title,
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": "1.1.0",
            "CFBundleVersion": "1",
            "LSApplicationCategoryType": "public.app-category.games",
            "NSHighResolutionCapable": True,
            "NSSupportsAutomaticGraphicsSwitching": True,
        }
        plist = contents / "Info.plist"
        plist.write_bytes(plistlib.dumps(info))
        run("plutil", "-lint", plist)
        run("codesign", "--force", "--sign", "-", "--timestamp=none", bundle)
        run("codesign", "--verify", "--strict", "--verbose=2", bundle)
        if verify is not None:
            verify(binary,stage)
        bundle.rename(out)
    run("codesign", "--verify", "--strict", out)
    print(out.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--player", type=Path, default=ROOT / "target/release/foreplay-player")
    p.add_argument("--smoke", action="store_true", help="present twelve frames and check all replays")
    p.add_argument("--offscreen", action="store_true", help="skip visible presentation during --smoke")
    p.add_argument("--traffic", type=Path, help="optional directory of locally authored RainGame cars")
    args = p.parse_args()
    package(args.player.resolve(), args.out, args.smoke, traffic=args.traffic, offscreen=args.offscreen)
