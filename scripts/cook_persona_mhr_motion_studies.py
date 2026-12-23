"""Append planted squat and reach motion studies to the clothed Persona MHR starter."""

import argparse
import hashlib
import json
from pathlib import Path
import math
import struct
import sys

from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_persona_mhr_studio_shorts import append_accessor, glb_read


FPS = 24
FRAME_COUNT = 61
UP, FORWARD = Vector((0, 1, 0)), Vector((0, 0, 1))
SQUAT, REACH = "Planted squat", "Right reach"


def quaternion(value):
    x, y, z, w = value
    return Quaternion((w, x, y, z))


class Rig:
    def __init__(self, document):
        self.nodes = document["nodes"]
        self.named = {node["name"]: index for index, node in enumerate(self.nodes)}
        self.parent = {child: index for index, node in enumerate(self.nodes)
                       for child in node.get("children", [])}
        if len(self.named) != len(self.nodes) or any("matrix" in node for node in self.nodes):
            raise ValueError("Expected named TRS rig nodes.")
        self.base_positions = [Vector(node.get("translation", (0, 0, 0))) for node in self.nodes]
        self.base_rotations = [quaternion(node.get("rotation", (0, 0, 0, 1))) for node in self.nodes]
        self.scales = [Vector(node.get("scale", (1, 1, 1))) for node in self.nodes]
        self.reset()
        self.rest_world = [self.world(index) for index in range(len(self.nodes))]

    def reset(self):
        self.positions = list(self.base_positions)
        self.rotations = list(self.base_rotations)
        self.changed = set()

    def world(self, index):
        matrix = Matrix.LocRotScale(
            self.positions[index], self.rotations[index], self.scales[index],
        )
        return self.world(self.parent[index]) @ matrix if index in self.parent else matrix

    def point(self, name, rest=False):
        index = self.named[name]
        return (self.rest_world[index] if rest else self.world(index)).translation

    def move(self, name, world_offset):
        index = self.named[name]
        parent = self.world(self.parent[index])
        self.positions[index] = parent.inverted() @ (self.point(name, rest=True) + world_offset)
        self.changed.add((name, "translation"))

    def orient(self, name, world_rotation):
        index = self.named[name]
        parent = self.world(self.parent[index]).to_quaternion()
        self.rotations[index] = (parent.inverted() @ world_rotation).normalized()
        self.changed.add((name, "rotation"))

    def rotate(self, name, axis, angle):
        index = self.named[name]
        self.orient(name, Quaternion(axis, angle) @ self.world(index).to_quaternion())

    def aim(self, name, child, target):
        index = self.named[name]
        source = self.point(child) - self.point(name)
        direction = target - self.point(name)
        self.orient(name, source.rotation_difference(direction) @ self.world(index).to_quaternion())

    def local_value(self, name, channel):
        index = self.named[name]
        if channel == "translation":
            return tuple(self.positions[index])
        q = self.rotations[index]
        return (q.x, q.y, q.z, q.w)


def hinge(rig, upper, lower, end, goal, direction):
    """Solve a fixed-length two-link chain with a world-space bend direction."""
    origin = rig.point(upper)
    a = (rig.point(lower, rest=True) - rig.point(upper, rest=True)).length
    b = (rig.point(end, rest=True) - rig.point(lower, rest=True)).length
    travel = goal - origin
    distance = travel.length
    if not abs(a - b) + 1e-6 < distance < a + b:
        raise ValueError(f"Target for {end} exceeds the chain's physical reach.")
    axis = travel / distance
    pole = direction - axis * direction.dot(axis)
    along = (a * a - b * b + distance * distance) / (2 * distance)
    bend = math.sqrt(max(0.0, a * a - along * along))
    knee = origin + axis * along + pole.normalized() * bend
    rig.aim(upper, lower, knee)
    rig.aim(lower, end, goal)


def squat(rig, value):
    rig.move("root", Vector((0, -0.105, -0.082)) * value)
    rig.rotate("c_spine0", Vector((1, 0, 0)), 0.34 * value)
    rig.rotate("c_spine2", Vector((1, 0, 0)), -0.09 * value)
    for side in ("l", "r"):
        upper, lower, foot = (f"{side}_{joint}" for joint in ("upleg", "lowleg", "foot"))
        hip = rig.point(upper, rest=True)
        ankle = rig.point(foot, rest=True)
        neutral_leg = (ankle - hip).normalized()
        knee_direction = rig.point(lower, rest=True) - hip
        natural_pole = (knee_direction - neutral_leg * knee_direction.dot(neutral_leg)).normalized()
        if natural_pole.dot(FORWARD) < 0.0:
            raise ValueError("The starter knee must bend toward its own forward axis.")
        pole = natural_pole.lerp(FORWARD, 0.75 * value)
        hinge(rig, upper, lower, foot, ankle, pole)
        rig.orient(foot, rig.rest_world[rig.named[foot]].to_quaternion())


def reach(rig, value):
    rig.rotate("c_spine2", UP, -0.14 * value)
    rig.rotate("c_spine3", Vector((0, 0, 1)), -0.05 * value)
    upper, lower, end = "r_uparm", "r_lowarm", "r_wrist_twist"
    shoulder = rig.point(upper)
    elbow = rig.point(lower)
    rest_wrist = rig.point(end)
    neutral_arm = (rest_wrist - shoulder).normalized()
    neutral_elbow = (elbow - shoulder)
    neutral_pole = (neutral_elbow - neutral_arm * neutral_elbow.dot(neutral_arm)).normalized()
    total = (elbow - shoulder).length + (rest_wrist - elbow).length
    direction = neutral_arm.slerp(Vector((-0.22, 0.37, 0.90)).normalized(), value)
    distance = (1 - value) * (rest_wrist - shoulder).length + value * total * 0.91
    pose_pole = neutral_pole.lerp(Vector((-0.18, -0.89, -0.15)).normalized(), value)
    hinge(rig, upper, lower, end, shoulder + direction * distance, pose_pole)


def level(frame):
    u = min(1.0, frame / 24, (FRAME_COUNT - 1 - frame) / 24)
    return u * u * (3 - 2 * u)


def add_clip(document, binary, times, rig, name, solve):
    rig.reset()
    solve(rig, 1.0)
    channels = sorted(rig.changed)
    samples = {channel: [] for channel in channels}
    for frame in range(FRAME_COUNT):
        rig.reset()
        if (value := level(frame)) > 0.0:
            solve(rig, value)
        for (bone, property), track in samples.items():
            values = rig.local_value(bone, property)
            # Explicit adjacent quaternion signs keep interpolation shortest-path.
            if property == "rotation" and track and sum(a * b for a, b in zip(track[-1], values)) < 0:
                values = tuple(-component for component in values)
            track.append(values)
    animation = {"name": name, "channels": [], "samplers": []}
    for (bone, property), rows in samples.items():
        output = append_accessor(document, binary, rows, 5126, "VEC4" if property == "rotation" else "VEC3")
        animation["channels"].append({
            "sampler": len(animation["samplers"]), "target": {"node": rig.named[bone], "path": property},
        })
        animation["samplers"].append({"input": times, "output": output, "interpolation": "LINEAR"})
    document["animations"].append(animation)


def write_clips(document, original, rig, clips, output):
    binary = bytearray(original)
    times = append_accessor(document, binary, [(frame / FPS,) for frame in range(FRAME_COUNT)],
                            5126, "SCALAR", bounds=True)
    for name, solve in clips:
        add_clip(document, binary, times, rig, name, solve)
    document["buffers"][0]["byteLength"] = len(binary)
    encoded = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 4)
    with output.open("xb") as stream:
        stream.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(encoded) + len(binary), len(encoded), b"JSON"))
        stream.write(encoded)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        stream.write(binary)


def cook(source, output):
    document, original = glb_read(source)
    rig = Rig(document)
    if "Original studio training shorts" not in rig.named or not any(
        clip.get("name") == "Forearm flex" for clip in document["animations"]
    ):
        raise ValueError("Use the clothed Persona MHR studio starter with its original forearm clip.")
    if any(clip.get("name") in (SQUAT, REACH) for clip in document["animations"]):
        raise ValueError("Use the original starter before the new motion clips are added.")

    write_clips(document, original, rig, [(SQUAT, squat), (REACH, reach)], output)
    print(json.dumps({"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "animation_prefix_unchanged": True,
                      "clips_added": [SQUAT, REACH], "fps": FPS, "frames": FRAME_COUNT}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    cook(args.source, args.output)
