#!/usr/bin/env python3
"""Link known, locally owned GLBs into the ignored trial mount without copying."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

MOUNT = Path(__file__).resolve().parents[1] / "port_mounts" / "coastal-trials"
# File digests identify the versions tested for skeleton orientation, materials
# and LOD layout. This list does not grant a license to distribute the models.
ASSETS = {
    "caiman.glb": (
        "j3games/raingame/lluvia-negra/public/models/caiman_4x4.glb",
        "52487d737e6b4439c22c569a6e89d9a6570aaa446ccdf0fc75c8dee8cf9d8ed4",
    ),
    "orchard-keeper.glb": (
        "suprasurfer/meshy/Traditional Robed Character Rigged.glb",
        "81603cdc95fade0f84a7750791d1dbf8b05b92cd0f27f715e543a21da194f2a0",
    ),
    "rider.glb": (
        "Meshy_AI_Andreas_Xirtus_Rigged_20261111_animated_mixamo_All_animation.glb",
        "2c10ff514d2f6989292f077b035824252e6b937888c960c7cb29740225593bfd",
    ),
    "skylane-taxi.glb": (
        "jem+tekkaman movie/tekkajem game/public/assets/vehicles/rt/skylane-taxi.glb",
        "e9af12a7ed2803e3b1d995efc20472df173faf6759bad0416d9e2df156f95490",
    ),
    "alpine-aircraft.glb": (
        "j3games/xmetaspace/metaspace/assets/models/alpine-aircraft.glb",
        "0973692a8815a32aaaaf600fd5d165fac7edb586782932a9009832e0d50f6d58",
    ),
}


def mount(projects: Path, target: Path, *, check: bool = False) -> None:
    links = []
    for name, (path, expected) in ASSETS.items():
        source = (projects / path).resolve(strict=True)
        with source.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Different GLB version for {name}. Verify the source before mounting.")
        link = target / name
        if link.is_symlink() and link.resolve() == source:
            print(f"Verified {name}  {expected[:12]}")
            continue
        if link.is_symlink() or link.exists():
            raise FileExistsError(f"Will not replace {link}")
        if check:
            raise FileNotFoundError(link)
        links.append((link, source))
    if links:
        target.mkdir(parents=True, exist_ok=True)
        for link, source in links:
            link.symlink_to(source)
            print(f"Mounted {link.name}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--projects", type=Path, default=Path.home() / "Projects")
    cli.add_argument("--check", action="store_true", help="verify without creating links")
    args = cli.parse_args()
    mount(args.projects, MOUNT, check=args.check)
