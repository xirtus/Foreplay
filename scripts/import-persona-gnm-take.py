#!/usr/bin/env python3
"""Convert named GNM OpenXR face weights into a local Persona control take."""

import argparse
import json
import math
from pathlib import Path

from persona_houdini_live import MAX_SAMPLES, TAKE_SCHEMA


def available_pairs(controls, channels):
    pairs = {
        "face/jaw_open": ("jaw_drop",),
        "face/blink_left": ("eyes_closed_l",),
        "face/blink_right": ("eyes_closed_r",),
    }
    if not {"face/blink_left", "face/blink_right"} & controls:
        pairs["face/blink_both"] = ("eyes_closed_l", "eyes_closed_r")
    return {name: origins for name, origins in pairs.items() if name in controls and set(origins) <= channels}


def convert(data, control_names):
    if data.get("schema") != "persona.gnm.openxr-capture/1":
        raise ValueError("Expected a named GNM OpenXR capture.")
    fps = data["fps"]
    samples = data["samples"]
    first = data.get("first_frame", 0)
    if type(fps) not in (int, float) or not 0.01 <= fps <= 1000:
        raise ValueError("Expected a frame rate between 0.01 and 1000 FPS.")
    if type(first) is not int or not isinstance(samples, list) or not 1 <= len(samples) <= MAX_SAMPLES:
        raise ValueError("Invalid capture frame range.")
    if first < -(2**31) or first + len(samples) - 1 >= 2**31:
        raise ValueError("Capture frame range exceeds Persona's bounds.")
    if not isinstance(samples[0], dict):
        raise ValueError("Every sample must contain named OpenXR weights.")
    channels = set(samples[0])
    if len(channels) > 68 or not channels:
        raise ValueError("Use up to 68 named OpenXR weights.")
    pairs = available_pairs(set(control_names), channels)
    if not pairs:
        raise ValueError("This capture has no compatible jaw or blink controls for the selected character.")
    frames = []
    for sample in samples:
        if not isinstance(sample, dict) or set(sample) != channels or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in sample.values()
        ):
            raise ValueError("Every sample needs the same finite named OpenXR weights.")
        frames.append({
            name: min(1.0, max(0.0, min(sample[origin] for origin in origins)))
            for name, origins in pairs.items()
        })
    used_channels = {name for origins in pairs.values() for name in origins}
    return {"schema": TAKE_SCHEMA, "first_frame": first, "fps": fps, "samples": frames}, sorted(channels - used_channels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("take", type=Path)
    parser.add_argument("--controls", nargs="+", required=True, help="Exact Persona control names from persona_inspect.")
    args = parser.parse_args()
    try:
        with args.capture.open("rb") as source:
            raw = source.read(32 * 1024 * 1024 + 1)
        if len(raw) > 32 * 1024 * 1024:
            raise ValueError("Capture exceeds 32 MiB.")
        output, skipped = convert(json.loads(raw), args.controls)
        with args.take.open("x", encoding="utf-8") as destination:
            json.dump(output, destination, allow_nan=False, separators=(",", ":"))
            destination.write("\n")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"take": str(args.take), "frames": len(output["samples"]), "unmapped_channels": skipped}))


if __name__ == "__main__":
    main()
