#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare two independently verified Temple schedules, including the raw readbacks."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import argparse
import json
import math
import struct

BACKENDS = ("metal", "vulkan", "webgpu")
PROFILES = ("32", "16", "Ref")
KERNELS = {"full.wgsl", "geometry.wgsl", "shade.wgsl", "reference.wgsl"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_pairs(report):
    """All 15 unordered packed pairs and all 3 reference pairs."""
    names = [b + p for b in BACKENDS for p in ("32", "16")]
    expected = {frozenset(pair) for group in (names, [b + "Ref" for b in BACKENDS])
                for pair in combinations(group, 2)}
    pairs = report["comparisons"]
    require(len(pairs) == 18 and {frozenset(k.split("-")) for k in pairs} == expected,
            "missing mixed-profile comparison")
    require(all(v["passed"] is True and v["channelsOver2"] == 0 and v["maxChannelLsb"] <= 2
                for v in pairs.values()), "bad pixel comparison")
    require(set(report["fidelity"]) == set(names)
            and all(v["passed"] is True for v in report["fidelity"].values()), "missing fidelity")


def read(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f"{path.name} hash mismatch")
    return data


def delta(a, b, pixels):
    require(len(a) == len(b) == 4 * pixels, "incomplete RGBA readback")
    require(a[3::4] == b[3::4] == b"\xff" * pixels, "invalid alpha")
    # Scheduling may change a few rounded channels. Compare equal spans in C.
    peak = count = 0
    for i in range(0, len(a), 1024):
        x, y = a[i:i+1024], b[i:i+1024]
        if x != y:
            for p, q in zip(x, y):
                if p != q:
                    count += 1
                    peak = max(peak, abs(p - q))
    require(peak <= 2, f"schedule changed a channel by {peak} LSB")
    return dict(maxChannelLsb=peak, changedChannels=count)


def compare(old, new):
    dirs = (old, new)
    blobs = [(d / "verification.json").read_bytes() for d in dirs]
    reports = [json.loads(b) for b in blobs]
    check_pairs(reports[1])
    require(all(r["passed"] is True and r["frames"] == 40 for r in reports), "unverified sweep")
    r = reports[1]
    require(r["workgroupInvocations"] == 256 and r["tileSize"] == 16, "unexpected candidate")
    for k in ("ticks", "width", "height", "limits", "bankBytes", "workgroupBytes", "textureBindings"):
        require(r[k] == reports[0][k], f"different {k}")
    pixels = r["width"] * r["height"] * r["frames"]
    inputs = [report["hardware"]["metal"]["inputs"] for report in reports]
    require(inputs[0].keys() == inputs[1].keys() and
            {k for k in inputs[0] if inputs[0][k] != inputs[1][k]} == KERNELS,
            "only the four render shaders may change")
    for d, table, signature in zip(dirs, inputs, (b"@workgroup_size(8,8)", b"@workgroup_size(TILE_SIZE,TILE_SIZE)")):
        for k in KERNELS:
            require(signature in read(d / k, table[k]), "unexpected kernel schedule")
    result = {}
    for name in BACKENDS:
        groups = [report["hardware"][name] for report in reports]
        require(all(g["inputs"] == expected for g, expected in zip(groups, inputs)), "mixed inputs")
        for k in ("adapter", "deviceLimits", "userAgent"):
            require(groups[0].get(k) == groups[1].get(k), f"different {name} {k}")
        for profile in PROFILES:
            stem = name + profile
            rows = [g["measurements"][profile] for g in groups]
            for k in ("sceneBytes", "transientBytes"):
                require(rows[0][k] == rows[1][k], f"different {stem} {k}")
            def samples(ext):
                file = stem + ext
                return [read(d / file, g["outputs"][file]) for d, g in zip(dirs, groups)]
            row = delta(*samples(".rgba"), pixels)
            a, b = samples(".f32")
            require(len(a) == len(b) == 1024 * r["frames"], "incomplete PCM readback")
            diff = [abs(x - y) for (x,), (y,) in zip(struct.iter_unpack("<f", a), struct.iter_unpack("<f", b))]
            require(all(math.isfinite(v) and v <= 0.001 for v in diff), "schedule changed PCM")
            row["maxPcmDelta"] = max(diff)
            # The same clock on all three interfaces, even if GPU timestamps are available.
            ns = [m["medianSubmitToMapNs"] for m in rows]
            require(all(type(t) is int and t > 0 for t in ns), "missing paired timing")
            row["medianSubmitToMapNs"] = ns
            result[stem] = row
    return dict(width=r["width"], height=r["height"], frames=r["frames"], lanes=[64, 256],
                reports=[sha256(b).hexdigest() for b in blobs], comparisons=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.previous, args.current), indent=2))
