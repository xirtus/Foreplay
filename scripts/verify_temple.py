#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Run the Coastal Temple Metal, Vulkan and hardware WebGPU sweep on a fresh export."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from temple_schedule import check_pairs

ROOT = Path(__file__).resolve().parents[1]


def main():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("directory", type=Path, help="new directory for raw readbacks and report")
    command.add_argument("--size", default="256x144", help="WIDTHxHEIGHT, e.g. 640x360")
    command.add_argument("--temple", type=Path, default=ROOT / "target/release/examples/temple",
                         help="release binary built with --features vulkan-portability")
    command.add_argument("--cpu-python", type=Path, help="also run the ARM64 / emulated x86-64 test")
    command.add_argument("--browser", type=Path, help="Chromium executable for WebGPU")
    args = command.parse_args()
    if not args.temple.is_file():
        command.error(f"missing {args.temple}, build the temple example first")
    if args.directory.exists():
        command.error(f"choose an unused capture directory, {args.directory} already exists")
    directory = args.directory.absolute()
    directory.mkdir(parents=True)
    temple = args.temple.absolute()

    def run(*argv, env=None):
        print("+", *argv, flush=True)
        subprocess.run(argv, check=True, env=env, cwd=ROOT)

    run(temple, "export", directory, args.size)
    run(temple, "metal", directory)
    run(temple, "vulkan", directory, env=vulkan_env())
    browser = ["--browser", args.browser.absolute()] if args.browser else []
    run(sys.executable, "-B", "scripts/temple_webgpu/run.py", directory, "--require-32", *browser)
    if args.cpu_python:
        run(args.cpu_python.absolute(), "-B", "scripts/temple_lockstep/check.py", directory)
    run(temple, "verify", directory)
    path = directory / "verification.json"
    report = json.loads(path.read_bytes())
    if report["passed"] is not True or (
        args.cpu_python and report["walk"]["cpu"]["passed"] is not True
    ):
        raise SystemExit("Verification evidence is incomplete")
    check_pairs(report)
    probes = 0
    for backend in ("metal", "vulkan", "webgpu"):
        for profile in ("16", "32", "Ref"):
            evidence = report["hardware"][backend]["measurements"][profile].get("bankProbes", [])
            if len(evidence) != (19 if profile == "Ref" else 18):
                raise SystemExit(f"Incomplete bank/component probes on {backend} {profile}")
            probes += len(evidence)
    print(f"Verified {report['frames']} frames, {probes} probes, {len(report['comparisons'])} pairs, "
          f"{len(report['fidelity'])} reference comparisons. See {path}")


def vulkan_env():
    """Allow explicit Vulkan SDK settings, or find a Homebrew MoltenVK install."""
    env = os.environ.copy()
    if sys.platform == "darwin" and not (env.get("VK_DRIVER_FILES") or env.get("VK_ICD_FILENAMES")):
        for prefix in (Path("/opt/homebrew"), Path("/usr/local")):
            icd = prefix / "etc/vulkan/icd.d/MoltenVK_icd.json"
            if icd.is_file():
                env["VK_DRIVER_FILES"] = str(icd)
                env["VK_ICD_FILENAMES"] = str(icd)
                env["DYLD_LIBRARY_PATH"] = os.pathsep.join(
                    filter(None, (str(prefix / "lib"), env.get("DYLD_LIBRARY_PATH")))
                )
                break
    return env


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Temple sweep failed: {error}")
