#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare original-engine position observations with a Fernbank gallery.

The original observer is responsible for recording actual clock and world
positions. This gate covers movement only. It never infers gameplay parity
from a successful position comparison.
"""

import argparse
import json
import math
from pathlib import Path
import sys


def frames(rows, *, original):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 256:
        raise ValueError("Expected 1 to 256 checkpoints")
    out = {}
    for row in rows:
        name = row["frame"]
        tick = row["tick"]
        map_id = row["map"]
        position = row["position_cm" if original else "position"]
        if (
            not isinstance(name, str)
            or not name
            or name in out
            or type(tick) is not int
            or tick < 0
            or type(map_id) is not int
            or len(position) != 3
            or any(
                type(v) not in (int, float) or not math.isfinite(v) for v in position
            )
        ):
            raise ValueError(f"Invalid checkpoint {name}")
        if original:
            x, y, z = position
            position = [y / 100.0, z / 100.0, -x / 100.0]
        out[name] = (tick, map_id, position)
    return out


def compare(native, original, names, position_tol, tick_tol):
    if native["schema"] != "foreplay.hyper_gallery/1":
        raise ValueError("Unsupported native gallery")
    if original["schema"] != "foreplay.unreal_position_trace/1":
        raise ValueError("Expected a separate original Unreal position capture")
    if not original.get("engine_version") or original.get("ticks_per_second") != 120:
        raise ValueError("Supply the engine version and fixed 120 Hz capture")
    a = frames(native["frames"], original=False)
    b = frames(original["frames"], original=True)
    if (
        len(set(names)) != len(names)
        or set(names) != set(b)
        or not set(names) <= set(a)
    ):
        raise ValueError("Every requested frame must exist once in both captures")
    results = []
    for name in names:
        at, am, ap = a[name]
        bt, bm, bp = b[name]
        metres = math.dist(ap, bp)
        ticks = abs(at - bt)
        results.append(
            {
                "frame": name,
                "same_map": am == bm,
                "position_error_m": metres,
                "tick_error": ticks,
                "passed": am == bm and metres <= position_tol and ticks <= tick_tol,
            }
        )
    return {
        "scope": "world position, level identity and sample timing",
        "engine_version": original["engine_version"],
        "position_tolerance_m": position_tol,
        "tick_tolerance": tick_tol,
        "passed": all(r["passed"] for r in results),
        "frames": results,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--frame", action="append", required=True)
    p.add_argument("--position-tolerance-m", type=float, required=True)
    p.add_argument("--tick-tolerance", type=int, required=True)
    args = p.parse_args()
    if (
        not math.isfinite(args.position_tolerance_m)
        or args.position_tolerance_m < 0
        or args.tick_tolerance < 0
    ):
        p.error("Tolerances must be finite and nonnegative")
    try:
        result = compare(
            json.loads(args.native.read_bytes()),
            json.loads(args.original.read_bytes()),
            args.frame,
            args.position_tolerance_m,
            args.tick_tolerance,
        )
    except (KeyError, ValueError, TypeError, OSError) as e:
        print(f"Invalid comparison input: {e}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
