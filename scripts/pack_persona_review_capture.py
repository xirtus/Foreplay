#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Pack exact Foreplay draw coordinates for the HTML tissue replay."""

import argparse
from base64 import b64encode
import gzip
import json
from pathlib import Path
import struct


def layout_for(patch):
    return {
        "triangles": patch["triangles"],
        "skin_triangles": patch["skin_triangles"],
        "garment_count": len(patch["garment_world_m"]),
        "skin_count": len(patch["skin_world_m"]),
        "sample_count": len(patch["skin_samples"]),
    }


def pack(source, clip_name):
    modes = source["review_capture"]["modes"]
    layouts = [layout_for(patch) for patch in modes["spring"][0]["patches"]]
    if not layouts or any(not patch["skin_triangles"] for patch in layouts):
        raise ValueError("replay requires captured tissue triangles")
    geometry = bytearray()
    timeline = {}
    for mode in ("spring", "auto"):
        frames = modes[mode]
        if [frame["tick"] for frame in frames] != [frame["tick"] for frame in modes["spring"]]:
            raise ValueError("spring and reciprocal timestamps differ")
        timeline[mode] = []
        for frame in frames:
            if [layout_for(patch) for patch in frame["patches"]] != layouts:
                raise ValueError("capture topology or vertex count changed during playback")
            for patch in frame["patches"]:
                for point in patch["garment_world_m"] + patch["skin_world_m"]:
                    geometry.extend(struct.pack("<3f", *point))
                for sample in patch["skin_samples"]:
                    gap = sample["gap_m"] if sample["gap_m"] is not None else float("nan")
                    geometry.extend(struct.pack("<4f", *sample["world_m"], gap))
            timeline[mode].append([frame["tick"], frame["active_contact"]])
    return {
        "schema": "foreplay.persona.tissue-review/1",
        "clip_name": clip_name,
        "source_sha256": source["source_sha256"],
        "sample_hz": source["sample_hz"],
        "tick_stride": source["review_capture"]["tick_stride"],
        "layouts": layouts,
        "timeline": timeline,
        "geometry_gzip_b64": b64encode(gzip.compress(geometry, mtime=0)).decode("ascii"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    replay = pack(json.loads(args.receipt.read_text()), args.title)
    args.output.write_text(json.dumps(replay, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
