#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Package a Mac player for the supplied project. Mount data stays private and external."""
import argparse
from pathlib import Path
import subprocess
import sys
from build_coastal_trials import package, ROOT

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--player", type=Path, default=ROOT / "target/release/foreplay-player")
    p.add_argument("--smoke", action="store_true", help="open the menu and compare the profile walk")
    p.add_argument("--offscreen", action="store_true", help="skip visible presentation during --smoke")
    p.add_argument("--wayfarer",action="store_true",help="Build the separate local Wayfarer variant")
    args = p.parse_args()
    subprocess.run([sys.executable, "-B", ROOT / "scripts/ue_cook_motion.py", "--verify"], check=True)
    package(args.player.resolve(), args.out, args.smoke,
            hyper_archive=ROOT / "port_mounts/port-archives/hyper-gamedev-suite", offscreen=args.offscreen, wayfarer=args.wayfarer)
