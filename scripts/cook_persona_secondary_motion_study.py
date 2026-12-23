"""Cook a fixed-rate motion calibration clip for the clothed Persona MHR starter."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import sys

from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_persona_mhr_motion_studies import Rig, UP
from cook_persona_mhr_studio_shorts import append_accessor, glb_read


RATE = 120
END_SECONDS = 4
CLIP = "Secondary motion calibration"
ANCHORS = ("root", "c_spine2")


def transition(time, begin, end):
    amount = max(0.0, min(1.0, (time - begin) / (end - begin)))
    return amount * amount * (3.0 - 2.0 * amount)


def drive(time):
    travel = transition(time, 0.25, 0.85) - transition(time, 2.85, 3.7)
    turn = transition(time, 1.10, 1.65) - transition(time, 2.85, 3.7)
    airborne = max(0.0, (time - 1.85) * (2.25 - time))
    return Vector((0, 4.905 * airborne, 0.35 * travel)), math.radians(40) * turn


def write_study(source, folder, document, original, rig):
    output = folder / "Character.glb"
    binary = bytearray(original)
    sample_count = RATE * END_SECONDS + 1
    times = [(frame / RATE,) for frame in range(sample_count)]
    input_index = append_accessor(document, binary, times, 5126, "SCALAR", bounds=True)
    root = rig.named["root"]
    translations, rotations = [], []
    matrix_headers = [f"m{row}{column}" for row in range(4) for column in range(4)]
    with (folder / "driver.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "seconds", "source_joint", *matrix_headers])
        for frame, (time,) in enumerate(times):
            rig.reset()
            offset, angle = drive(time)
            if offset.length_squared > 0.0:
                rig.move("root", offset)
            if angle != 0.0:
                rig.orient("root", Quaternion(UP, angle) @ rig.rest_world[root].to_quaternion())
            translations.append(rig.local_value("root", "translation"))
            rotation = rig.local_value("root", "rotation")
            if rotations and sum(a * b for a, b in zip(rotations[-1], rotation)) < 0:
                rotation = tuple(-component for component in rotation)
            rotations.append(rotation)
            for anchor in ANCHORS:
                matrix = rig.world(rig.named[anchor])
                writer.writerow([frame, time, anchor, *(value for row in matrix for value in row)])

    appended = {"name": CLIP, "channels": [], "samplers": []}
    for channel, samples, kind in [("translation", translations, "VEC3"), ("rotation", rotations, "VEC4")]:
        output_index = append_accessor(document, binary, samples, 5126, kind)
        appended["channels"].append({"sampler": len(appended["samplers"]), "target": {"node": root, "path": channel}})
        appended["samplers"].append({"input": input_index, "output": output_index, "interpolation": "LINEAR"})
    document["animations"].append(appended)
    document["buffers"][0]["byteLength"] = len(binary)
    encoded = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 4)
    with output.open("xb") as stream:
        stream.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(encoded) + len(binary), len(encoded), b"JSON"))
        stream.write(encoded)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        stream.write(binary)
    with (folder / "motion.json").open("x", encoding="utf-8") as stream:
        json.dump({"clip": CLIP, "sample_rate_hz": RATE, "sample_count": sample_count,
                   "matrix_layout": "row-major", "space": "glTF scene, metres",
                   "joints": {name: rig.named[name] for name in ANCHORS},
                   "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                   "animated_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}, stream, indent=2)
        stream.write("\n")


def cook(source, folder):
    document, original = glb_read(source)
    rig = Rig(document)
    if "Original studio training shorts" not in rig.named or any(name not in rig.named for name in ANCHORS):
        raise ValueError("Use the clothed Persona MHR starter with its original named rig.")
    if any(clip.get("name") == CLIP for clip in document["animations"]):
        raise ValueError("Use a source before the calibration clip was added.")
    folder.mkdir()
    try:
        write_study(source, folder, document, original, rig)
    except Exception:
        shutil.rmtree(folder)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("new_folder", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    cook(args.source, args.new_folder)
