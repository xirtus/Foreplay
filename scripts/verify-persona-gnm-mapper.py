#!/usr/bin/env python3
"""Verify the official GNM v4 LiteRT mapper and the Persona take conversion."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


MODEL_REVISION = "90363294a9c1d3cefc2e983c6ab9e75ae34d178f"
FILE_RECEIPTS = {
    "metadata.json": (12159, "d331bceff88edda9d328d1fc5cb475f98cbacd958048ee989dd0df0cfb95f367"),
    "model.tflite": (2707332, "3ad858ea7c74dc6f01af3a76f442717d99de555d19616254a2271d0b5df97ea1"),
}
FIXTURES = {
    "neutral": {},
    "jaw": {"lower_face_region_000": -3.0},
    "bilateral_eye_closure": {"left_eye_region_001": -3.0, "right_eye_region_001": -3.0},
}
REVIEWED_CHANNELS = ("jaw_drop", "eyes_closed_l", "eyes_closed_r")


def verify_checkpoint(directory):
    for name, (size, digest) in FILE_RECEIPTS.items():
        path = directory / name
        with path.open("rb") as file:
            data = file.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{name} differs from the pinned GNM v4 release.")
    return json.loads((directory / "metadata.json").read_text(encoding="utf-8"))


def run_mapper(directory):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter

    metadata = verify_checkpoint(directory)
    inputs = metadata["input_expression_names"]
    outputs = metadata["output_expression_names"]
    if (
        metadata["gnm_shape_version"] != "V4_0"
        or metadata["gnm_shape_variant"] != "HEAD"
        or metadata["input_dimension"] != 383
        or metadata["output_dimension"] != 68
        or len(set(inputs)) != 383
        or len(set(outputs)) != 68
    ):
        raise ValueError("Unexpected GNM expression metadata.")

    interpreter = Interpreter(model_path=str(directory / "model.tflite"), num_threads=1)
    interpreter.allocate_tensors()
    source, = interpreter.get_input_details()
    target, = interpreter.get_output_details()
    if (
        (source["name"], tuple(source["shape"]), source["dtype"]) != ("input_expression", (1, 383), np.float32)
        or (target["name"], tuple(target["shape"]), target["dtype"]) != ("Identity", (1, 68), np.float32)
    ):
        raise ValueError("Unexpected mapper tensor contract.")

    samples = {}
    gaze = [name for name in outputs if name.startswith("eyes_look_")]
    if len(gaze) != 8:
        raise ValueError("Expected eight OpenXR gaze channels.")
    for key, coefficients in FIXTURES.items():
        expression = np.zeros((1, 383), dtype=np.float32)
        for name, weight in coefficients.items():
            expression[0, inputs.index(name)] = weight
        interpreter.set_tensor(source["index"], expression)
        interpreter.invoke()
        weights = interpreter.get_tensor(target["index"])[0]
        if not np.isfinite(weights).all() or np.any(weights < 0.0) or np.any(weights > 1.0):
            raise ValueError("Mapper produced invalid OpenXR weights.")
        samples[key] = dict(zip(outputs, map(float, weights), strict=True))
        if any(samples[key][name] != 0.0 for name in gaze):
            raise ValueError("This checkpoint should mask OpenXR gaze weights.")

    neutral = samples["neutral"]
    if samples["jaw"]["jaw_drop"] - neutral["jaw_drop"] <= 0.6 or any(
        samples["bilateral_eye_closure"][name] - neutral[name] <= 0.45
        for name in ("eyes_closed_l", "eyes_closed_r")
    ):
        raise ValueError("Synthetic jaw or bilateral eye closure failed to produce the expected motion.")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Folder containing the pinned metadata.json and model.tflite.")
    parser.add_argument("output", type=Path, help="New directory for the capture and converted Persona take.")
    args = parser.parse_args()
    samples = run_mapper(args.checkpoint)
    args.output.mkdir()
    capture = args.output / "synthetic-openxr.json"
    take_path = args.output / "persona-take.json"
    capture.write_text(json.dumps({
        "schema": "persona.gnm.openxr-capture/1",
        "fps": 24,
        "first_frame": 0,
        "samples": list(samples.values()),
    }, indent=2) + "\n", encoding="utf-8")
    bridge = Path(__file__).with_name("import-persona-gnm-take.py")
    subprocess.run([
        sys.executable, "-B", str(bridge), str(capture), str(take_path),
        "--controls", "face/jaw_open", "face/blink_both",
    ], check=True, capture_output=True, text=True)
    expected = [
        {"face/jaw_open": frame["jaw_drop"], "face/blink_both": min(frame["eyes_closed_l"], frame["eyes_closed_r"])}
        for frame in samples.values()
    ]
    take = json.loads(take_path.read_text(encoding="utf-8"))
    if take != {"schema": "persona.houdini.control-take/1", "first_frame": 0, "fps": 24, "samples": expected}:
        raise ValueError("Persona output differs from the reviewed OpenXR fixture.")
    print(json.dumps({
        "checkpoint_revision": MODEL_REVISION,
        "verified_frames": {
            key: {channel: values[channel] for channel in REVIEWED_CHANNELS}
            for key, values in samples.items()
        },
        "take": str(take_path),
    }, indent=2))


if __name__ == "__main__":
    main()
