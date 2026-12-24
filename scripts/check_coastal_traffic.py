#!/usr/bin/env python3
"""Validate the two user-mounted RainGame cars without installing or changing assets."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

# Local authored exports of tools/blender/build_vehicles.py in lluvia-negra.
MODELS = {
    "caiman_4x4.glb": (1828408, "52487d737e6b4439c22c569a6e89d9a6570aaa446ccdf0fc75c8dee8cf9d8ed4"),
    "condor_sedan.glb": (923564, "6d2e13134f7c62be1a11f37ac189d6bf2393a8c52828d14710e481a8009a2a4c"),
}


def validate(root):
    folder = Path(root).expanduser().resolve(strict=True)
    for name, (size, sha) in MODELS.items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"missing or unexpected size for {path}")
        with path.open("rb") as source:
            if hashlib.sha256(source.read(size + 1)).hexdigest() != sha:
                raise ValueError(f"unexpected SHA-256 for {path}")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=os.getenv("FOREPLAY_TRAFFIC_MODELS")
                        or "~/Projects/j3games/raingame/lluvia-negra/public/models")
    try:
        print(validate(parser.parse_args().root))
    except (OSError, ValueError) as error:
        sys.exit(str(error))
