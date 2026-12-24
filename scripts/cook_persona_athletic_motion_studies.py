"""Append a bind-calibrated motion study to an athletic Persona catalog character."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_persona_mhr_motion_studies import FORWARD, UP, Rig, hinge, write_clips
from cook_persona_mhr_studio_shorts import glb_read


SQUAT = "Athletic planted squat"
REACH = "Athletic right reach"
BODY_IDS = {
    "lean": "tripo_node_6eda0bc4-bf8d-4114-9b9f-adba8887c8e9",
    "bodybuilder": "tripo_node_ef060183-ac8e-4fb7-93b0-e1c82542c331",
}


def chains(rig, side):
    return [(f"thigh_{side}", f"calf_{side}", f"foot_{side}"),
            (f"upperarm_{side}", f"lowerarm_{side}", f"hand_{side}")]


def directions(rig, names):
    a, b, c = (rig.point(name, rest=True) for name in names)
    return b - a, c - b


def validate_bind(document, rig, profile):
    skin, = document["skins"]
    if (skin.get("name"), len(skin["joints"])) != ("Persona A-pose body rig", 23):
        raise ValueError("Use the skinned athletic Persona library GLB with its original 23-joint rig.")
    body = rig.nodes[rig.named[BODY_IDS[profile]]]
    mesh = document["meshes"][body["mesh"]]
    if len(mesh["primitives"]) != 1 or body.get("skin") != 0:
        raise ValueError("Expected the catalog's single skinned body and outfit primitive.")
    eyes = {name: rig.nodes[rig.named[name]] for name in ("Right Eye", "Left Eye")}
    for eye in eyes.values():
        names = document["meshes"][eye["mesh"]]["extras"]["targetNames"]
        if names != ["Gaze left", "Gaze right", "Gaze up", "Gaze down"]:
            raise ValueError("Expected the catalog's calibrated eye gaze targets.")
    for side in ("l", "r"):
        ankle = rig.point(f"foot_{side}", rest=True)
        sole = rig.point(f"ball_{side}", rest=True)
        if (sole - ankle).dot(FORWARD) < 0.035 or ankle.y <= sole.y:
            raise ValueError("Expected each toe ahead of and below its ankle in the +Z-forward bind frame.")
        legs, arms = chains(rig, side)
        thigh, calf = directions(rig, legs)
        upper, forearm = directions(rig, arms)
        if not (0.3 < thigh.length + calf.length < 0.55 and
                0.2 < upper.length + forearm.length < 0.38 and
                thigh.y < -0.16 and calf.y < -0.18 and upper.y < -0.12 and forearm.y < -0.07):
            raise ValueError("The catalog's pose and chain proportions must agree with this motion study.")
        for sequence in (legs, arms):
            indices = [rig.named[name] for name in sequence]
            if not all(rig.parent[child] == parent for parent, child in zip(indices, indices[1:])):
                raise ValueError("Expected direct two-link limbs in the original cast rig.")


def squat(rig, value):
    leg_length = sum(part.length for part in directions(rig, chains(rig, "l")[0]))
    rig.move("pelvis", Vector((0, -0.028, -0.014)) * (leg_length * value))
    rig.rotate("spine_01", Vector((1, 0, 0)), 0.08 * value)
    rig.rotate("spine_03", Vector((1, 0, 0)), -0.02 * value)
    for side in ("l", "r"):
        upper, lower, foot = chains(rig, side)[0]
        thigh, calf = directions(rig, (upper, lower, foot))
        neutral = (thigh + calf).normalized()
        natural_knee = (thigh - neutral * thigh.dot(neutral)).normalized()
        if natural_knee.dot(FORWARD) <= 0:
            raise ValueError("The bind knees must bend toward the toes.")
        hinge(rig, upper, lower, foot, rig.point(foot, rest=True),
              natural_knee.lerp(FORWARD, 0.2 * value))
        rig.orient(foot, rig.rest_world[rig.named[foot]].to_quaternion())


def reach(rig, value):
    rig.rotate("spine_03", UP, -0.08 * value)
    upper, lower, hand = chains(rig, "r")[1]
    shoulder = rig.point(upper)
    elbow, wrist = rig.point(lower), rig.point(hand)
    initial = wrist - shoulder
    direction = initial.normalized()
    bend = elbow - shoulder
    natural_elbow = (bend - direction * bend.dot(direction)).normalized()
    aim = direction.slerp(Vector((-0.28, 0.30, 0.92)).normalized(), 0.66 * value)
    length = sum(part.length for part in directions(rig, (upper, lower, hand)))
    distance = initial.length + value * (length * 0.94 - initial.length)
    hinge(rig, upper, lower, hand, shoulder + aim * distance,
          natural_elbow.lerp(Vector((-0.26, -0.95, -0.17)).normalized(), 0.7 * value))


def cook(profile, source, output):
    document, base = glb_read(source)
    rig = Rig(document)
    validate_bind(document, rig, profile)
    clip, solve = (SQUAT, squat) if profile == "lean" else (REACH, reach)
    if any(item.get("name") == clip for item in document["animations"]):
        raise ValueError("Use the original catalog entry before the motion study is appended.")
    write_clips(document, base, rig, [(clip, solve)], output)
    print(json.dumps({"clip": clip, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "profile": profile, "editable_gaze_targets": 4}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=BODY_IDS)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    cook(args.profile, args.source, args.output)
