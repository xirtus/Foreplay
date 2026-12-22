#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Bake a bounded Humanoit shoulder-span/arm-length basis as portable rig variants."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


helpers = runpy.run_path(Path(__file__).with_name("bake-persona-body-basis.py"))
append_accessor = helpers["append_accessor"]
error = helpers["error"]
glb_document = helpers["glb_document"]
joint_worlds = helpers["joint_worlds"]
matrix = helpers["matrix"]
node_transform = helpers["node_transform"]
read_accessor = helpers["read_accessor"]
read_positions = helpers["read_positions"]
skin_pose = helpers["skin_pose"]

CLIP = "Humanoit dimensional flex"
AXES = ("shoulder", "arm")
DIMENSIONS = {"surface": 3, "normals": 3, "joints": 3, "local": 10, "weights": 4, "influences": 4}
POSE_FIELDS = (("translation", 0, 3, "VEC3"), ("rotation", 3, 7, "VEC4"), ("scale", 7, 10, "VEC3"))
LANDMARKS = ("head", "clavicle_l", "upperarm_l", "lowerarm_l", "hand_l", "upperarm_r", "hand_r")


class Oracle:
    def __init__(self, folder):
        self.folder = folder
        self.info = json.loads((folder / "dimensional-body-samples.json").read_text())
        self.cases = {entry["name"]: entry for entry in self.info["cases"]}
        self.poses = self.info["poses"]
        if self.poses[0]["name"] != "rest" or self.poses[0]["time"] != 0 or len(self.poses) < 2:
            raise ValueError("a dimensional study must start at rest and include a posed sample")
        if any(not np.isfinite(pose["time"]) for pose in self.poses) or any(
            a["time"] >= b["time"] for a, b in zip(self.poses, self.poses[1:])
        ):
            raise ValueError("pose times must be finite and strictly increasing")
        if self.cases["neutral"]["values"]:
            raise ValueError("neutral may not include any dimensional controls")
        self.endpoints = {}
        for case in self.cases.values():
            if case["kind"] == "endpoint":
                (axis, value), = case["values"].items()
                if axis not in AXES or not np.isfinite(value) or not value or (axis, value > 0) in self.endpoints:
                    raise ValueError("each endpoint must isolate a distinct signed dimensional axis")
                self.endpoints[(axis, value > 0)] = (case["name"], abs(value))
        if len(self.endpoints) != len(AXES) * 2 or not any(c["kind"] == "held" for c in self.cases.values()):
            raise ValueError("both signed endpoints of each dimension and held-out samples are required")
        self.head = np.fromfile(folder / "head-membership.bin", dtype="u1").astype(bool)
        if self.head.shape != (self.info["vertices"],) or not self.head.any() or self.head.all():
            raise ValueError("head region membership does not match the sampled body topology")
        self.neck_transition = np.fromfile(folder / "neck-transition.bin", dtype="<f4")
        if self.neck_transition.shape != self.head.shape or not np.all(
            (0 <= self.neck_transition) & (self.neck_transition <= 1)
        ):
            raise ValueError("portrait transition weights do not match the sampled body topology")
        self.neck_transition[self.head] = 1

    def array(self, case, pose, attribute):
        if Path(case).name != case or Path(pose).name != pose:
            raise ValueError("sample IDs must be path-free")
        dtype = "<u2" if attribute == "influences" else "<f4"
        width = DIMENSIONS.get(attribute, 3)
        values = np.fromfile(self.folder / f"{case}-{pose}-{attribute}.bin", dtype=dtype).reshape(-1, width)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError(f"invalid {attribute} sample for {case} at {pose}")
        return values

    def evaluate(self, values, pose, attribute):
        neutral = self.array("neutral", pose, attribute)
        estimate = neutral.copy()
        for axis, value in sorted(values.items()):
            if axis not in AXES or not np.isfinite(value):
                raise ValueError("unknown or nonfinite dimensional control")
            if value == 0:
                continue
            name, extent = self.endpoints[(axis, value > 0)]
            if abs(value) > extent:
                raise ValueError(f"{axis} is outside its captured signed domain")
            endpoint = self.array(name, pose, attribute)
            if attribute == "local":
                align_rotations(neutral, endpoint)
            estimate += (endpoint - neutral) * (abs(value) / extent)
        if attribute == "local":
            normalize(estimate[:, 3:7])
        if attribute == "normals":
            normalize(estimate)
        return estimate


def normalize(vectors):
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(lengths < 1e-6):
        raise ValueError("a sampled direction or quaternion has no stable length")
    vectors /= lengths


def align_rotations(previous, upcoming):
    rotations = upcoming[:, 3:7]
    rotations[np.sum(previous[:, 3:7] * rotations, axis=1) < 0] *= -1


def encode_glb(document, binary):
    document["buffers"][0]["byteLength"] = len(binary)
    header = json.dumps(document, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON")
        + header + struct.pack("<I4s", len(binary), b"BIN\x00") + binary
    )


def serialize_clip(document, binary, skin, frames, times):
    for before, after in zip(frames, frames[1:]):
        align_rotations(before, after)
    time_accessor = append_accessor(document, binary, np.asarray(times), "SCALAR", limits=True)
    channels, samplers = [], []
    for index, joint in enumerate(skin["joints"]):
        for property_name, start, end, kind in POSE_FIELDS:
            track = frames[:, index, start:end]
            if np.array_equal(track, np.broadcast_to(track[0], track.shape)):
                continue
            output = append_accessor(document, binary, track, kind)
            channels.append({"sampler": len(samplers), "target": {"node": joint, "path": property_name}})
            samplers.append({"input": time_accessor, "output": output, "interpolation": "LINEAR"})
    document["animations"] = [{"name": CLIP, "samplers": samplers, "channels": channels}]
    return len(channels)


class VariantBaker:
    def __init__(self, source, mesh_index, oracle):
        self.oracle = oracle
        self.source_digest = hashlib.sha256(source).hexdigest()
        self.reference, self.original_binary = glb_document(source)
        self.mesh_index = mesh_index
        mesh = self.reference["meshes"][mesh_index]
        primitive, = mesh["primitives"]
        nodes = self.reference["nodes"]
        (mesh_node, node), = ((index, node) for index, node in enumerate(nodes) if node.get("mesh") == mesh_index)
        self.skin_index = node["skin"]
        skin = self.reference["skins"][self.skin_index]
        parents = {child: i for i, parent in enumerate(nodes) for child in parent.get("children", [])}
        ancestor = mesh_node
        while ancestor is not None:
            if any(field in nodes[ancestor] for field in ("matrix", "translation", "rotation", "scale")):
                raise ValueError("the neutral mesh and its ancestors must use identity transforms")
            ancestor = parents.get(ancestor)
        if self.reference.get("animations") or "JOINTS_1" in primitive["attributes"] or any(
            index != mesh_node and n.get("skin") == self.skin_index for index, n in enumerate(nodes)
        ):
            raise ValueError("select the matching four-influence neutral rig with one bound mesh and no clips")
        if any(
            set(skin["joints"]).intersection(other["joints"])
            for index, other in enumerate(self.reference["skins"])
            if index != self.skin_index
        ):
            raise ValueError("an attached surface shares this changing rig and needs a coupled fit")
        for target in primitive.get("targets", ()):
            for accessor in target.values():
                delta = read_positions(self.reference, self.original_binary, accessor)
                if len(delta) != len(oracle.head) or np.any(delta[oracle.neck_transition == 0] != 0):
                    raise ValueError("the dimensional bake can only preserve morphs in the source portrait and neck transition")
        if any(weight != 0 for weight in node.get("weights", mesh.get("weights", ()))):
            raise ValueError("the input portrait morphs must start at neutral")
        names = [self.reference["nodes"][joint]["name"] for joint in skin["joints"]]
        if names != oracle.info["jointNames"]:
            raise ValueError("source joint order does not match the oracle")
        for index, expected in zip(skin["joints"], oracle.array("neutral", "rest", "local"), strict=True):
            joint = nodes[index]
            trs = node_transform(joint)
            source_matrix = (
                np.asarray(joint["matrix"]).reshape(4, 4).T if "matrix" in joint
                else matrix(trs[:3], trs[3:7], trs[7:])
            )
            sampled_matrix = matrix(expected[:3], expected[3:7], expected[7:])
            if not np.allclose(source_matrix, sampled_matrix, atol=1e-6, rtol=0):
                raise ValueError(f"source rest joint {joint['name']} does not match the sampled local transform")
        self.landmarks = [names.index(joint) for joint in LANDMARKS]
        attributes = primitive["attributes"]
        self.neutral = read_positions(self.reference, self.original_binary, attributes["POSITION"])
        self.neutral_normals = read_positions(self.reference, self.original_binary, attributes["NORMAL"])
        if not np.array_equal(self.neutral, oracle.array("neutral", "rest", "surface")):
            raise ValueError("source rest geometry does not match the sampler")
        self.influences = read_accessor(self.reference, self.original_binary, attributes["JOINTS_0"])
        self.source_weights = read_accessor(self.reference, self.original_binary, attributes["WEIGHTS_0"])
        self.source_binds = read_accessor(
            self.reference, self.original_binary, skin["inverseBindMatrices"],
        ).reshape(-1, 4, 4).transpose(0, 2, 1)
        totals = self.source_weights.astype(np.float64).sum(axis=1, keepdims=True)
        if self.influences.max() >= len(names) or np.any(self.source_weights < 0) or np.any(totals <= 0):
            raise ValueError("source must have valid skin weights")
        self.weights = self.source_weights / totals
        self.reference_joints = oracle.array("neutral", "rest", "joints")

    def verify_skin(self, samples, name):
        if not np.array_equal(self.influences, samples.array(name, "rest", "influences")) or not np.allclose(
            self.source_weights, samples.array(name, "rest", "weights"), atol=1e-7, rtol=0,
        ):
            raise ValueError(f"{name} needs a different skin-weight layout")
        if any(
            not np.array_equal(samples.array(name, "rest", eye), self.oracle.array("neutral", "rest", eye))
            for eye in ("eye-left", "eye-right")
        ):
            raise ValueError(f"{name} changes the original eyes")

    def bake(self, case, baseline, limit, comparison=None):
        oracle = self.oracle
        values, name = case["values"], case["name"]
        for axis, value in values.items():
            if value:
                endpoint, _ = oracle.endpoints[(axis, value > 0)]
                self.verify_skin(oracle, endpoint)
        if comparison is not None:
            self.verify_skin(comparison, name)

        rest = oracle.evaluate(values, "rest", "surface")
        unprotected_rest = rest.copy()
        normals = oracle.evaluate(values, "rest", "normals")
        protection = oracle.neck_transition > 0 if values.get("shoulder") else np.zeros_like(oracle.head)
        if protection.any():
            blend = oracle.neck_transition[protection, None]
            rest[protection] = rest[protection] * (1 - blend) + self.neutral[protection] * blend
            normals[protection] = normals[protection] * (1 - blend) + self.neutral_normals[protection] * blend
            normalize(normals)
            normals[oracle.head] = self.neutral_normals[oracle.head]
        if not np.array_equal(rest[oracle.head], self.neutral[oracle.head]):
            raise ValueError(f"{name} changes the original head or eyes")

        document = copy.deepcopy(self.reference)
        binary = bytearray(self.original_binary)
        attributes = document["meshes"][self.mesh_index]["primitives"][0]["attributes"]
        attributes["POSITION"] = append_accessor(document, binary, rest, "VEC3", 34962, True)
        attributes["NORMAL"] = append_accessor(document, binary, normals, "VEC3", 34962)
        skin = document["skins"][self.skin_index]
        frames = [oracle.evaluate(values, pose["name"], "local") for pose in oracle.poses]
        for index, joint in enumerate(skin["joints"]):
            document["nodes"][joint].pop("matrix", None)
            for property_name, start, end, _ in POSE_FIELDS:
                document["nodes"][joint][property_name] = frames[0][index, start:end].tolist()
        rest_matrices = joint_worlds(document, skin, frames[0])
        inverse_binds = np.linalg.inv(rest_matrices).astype("<f4")
        rebound = int(np.count_nonzero(np.max(np.abs(inverse_binds - self.source_binds), axis=(1, 2)) > 1e-6))
        if any(values.values()) and not rebound:
            raise ValueError(f"{name} did not update any inverse bind matrices")
        skin["inverseBindMatrices"] = append_accessor(document, binary, inverse_binds.transpose(0, 2, 1), "MAT4")
        times = [pose["time"] for pose in oracle.poses]
        track_count = serialize_clip(document, binary, skin, np.array([*frames, frames[0]]), [*times, times[-1] + 1])

        metrics = {}
        predictions = {}
        for frame, pose in zip(frames, oracle.poses):
            pose_name = pose["name"]
            joints, transforms = skin_pose(document, skin, frame, inverse_binds, self.influences, self.weights)
            predicted = np.einsum("nij,nj->ni", transforms[:, :3, :3], rest) + transforms[:, :3, 3]
            predictions[pose_name] = predicted
            if comparison is None:
                continue
            expected = comparison.array(name, pose_name, "surface")
            actual_joints = comparison.array(name, pose_name, "joints")
            expected_change = expected - oracle.array("neutral", pose_name, "surface")
            measured_change = predicted - baseline.get(pose_name, predicted)
            difference = error(expected_change[~protection], measured_change[~protection])
            protected_difference = error(expected_change[protection], measured_change[protection])
            joint_error = error(actual_joints, joints)
            absolute = error(expected, predicted)
            rest_error = error(expected[~protection], predicted[~protection])
            if difference > limit or joint_error > 0.01 or (pose_name == "rest" and rest_error > 0.01):
                raise ValueError(f"{name}/{pose_name} exceeds the surface or joint gate: {difference:.6f}, {joint_error:.6f}, {absolute:.6f} mm")
            metrics[pose_name] = {
                "absolute_surface_error_mm": absolute,
                "shape_effect_error_mm": difference,
                "portrait_transition_effect_difference_mm": protected_difference,
                "joint_error_mm": joint_error,
            }
        movements = np.linalg.norm(rest_matrices[:, :3, 3] - self.reference_joints, axis=1) * 1000
        return encode_glb(document, binary), predictions, {
            "values_percent": values,
            "sample_type": case["kind"],
            "shoulder_portrait_protection": bool(protection.any()),
            "rest_vertex_movement_mm": error(unprotected_rest, self.neutral),
            "rest_joint_maximum_movement_mm": float(movements.max()),
            "rebound_joints": rebound,
            "landmark_rest_movement_mm": {joint: float(movements[index]) for joint, index in zip(LANDMARKS, self.landmarks)},
            "validated_poses": metrics,
            "clip_tracks": track_count,
            "preserved_portrait_morphs": len(self.reference["meshes"][self.mesh_index]["primitives"][0].get("targets", ())),
        }


def requested_case(oracle, values, independent_samples):
    if independent_samples is None:
        comparison = oracle
    else:
        comparison = Oracle(independent_samples)
        properties = ("sourceProjectSHA256", "jointNames", "vertices", "poses")
        if any(comparison.info[key] != oracle.info[key] for key in properties) or not np.array_equal(
            comparison.array("neutral", "rest", "surface"), oracle.array("neutral", "rest", "surface")
        ):
            raise ValueError("independent samples are from another source, rig, or pose series")
    for candidate in comparison.cases.values():
        if all(candidate["values"].get(axis, 0) == values[axis] for axis in AXES):
            return candidate, comparison
    if independent_samples is not None:
        raise ValueError("independent samples do not include the requested shoulder and arm values")
    return {"name": "requested", "kind": "bounded-estimate", "values": values}, None


def publish_variant(output, data, receipt, values, character_tool):
    label = f"Andreas shoulders {values['shoulder']:+g}% arms {values['arm']:+g}%"
    with TemporaryDirectory(prefix=".persona-dimensions-", dir=output.parent) as staging:
        stage = Path(staging)
        write_variant(stage, data, receipt, label, character_tool)
        output.mkdir()
        try:
            for name in ("Variant.glb", "Character.persona.json", "dimensional-body-receipt.json", "Scene.fscn"):
                (stage / name).rename(output / name)
        except OSError:
            shutil.rmtree(output)
            raise


def write_variant(stage, data, receipt, label, character_tool):
    source = stage / "Variant.glb"
    source.write_bytes(data)
    subprocess.run(
        [
            str(character_tool.resolve()), "create-character", str(stage / "Character.persona.json"),
            str(source.resolve()), "humanoit", label,
        ],
        check=True,
    )
    (stage / "Scene.fscn").write_text(
        f'[foreplay_scene name="{label}" format=1]\n\n'
        '[node id="1:1" name="Andreas" type="MeshInstance3D" groups=["persona"]]\n'
        'persona_document = "Character.persona.json"\n'
        "persona_document_revision = 0\n"
        f'persona_clip = "{CLIP}"\n'
        "persona_clip_loop = false\n"
        "position = Vec3(0, 0.89, 0)\n"
        "scale = Vec3(1.78, 1.78, 1.78)\n"
    )
    (stage / "dimensional-body-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="neutral Humanoit-topology GLB matched to the sample set")
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--mesh", type=int, required=True)
    parser.add_argument("--effect-error-mm", type=float, default=0.5)
    for axis in AXES:
        parser.add_argument("--" + axis, type=float, help="signed percent within the captured range")
    parser.add_argument("--verification-samples", type=Path, help="independent Humanoit sample directory for the requested pair")
    parser.add_argument("--character-tool", type=Path, help="existing super-persona binary used to publish a single variant")
    args = parser.parse_args()
    if not np.isfinite(args.effect_error_mm) or args.effect_error_mm <= 0:
        parser.error("the accepted shape-effect error must be positive and finite")
    requested = args.shoulder is not None or args.arm is not None
    if requested and (args.shoulder is None or args.arm is None or args.character_tool is None):
        parser.error("use --shoulder, --arm and --character-tool together to publish a variant")
    if not requested and (args.verification_samples or args.character_tool):
        parser.error("--verification-samples and --character-tool require a requested pair")
    if args.output.exists():
        parser.error("output must be a new directory")

    source = args.source.read_bytes()
    oracle = Oracle(args.samples)
    baker = VariantBaker(source, args.mesh, oracle)
    reference, baseline, neutral_report = baker.bake(oracle.cases["neutral"], {}, args.effect_error_mm, oracle)
    if requested:
        values = {axis: getattr(args, axis) for axis in AXES}
        for axis, value in values.items():
            if not np.isfinite(value) or abs(value) > oracle.endpoints[(axis, value > 0)][1]:
                parser.error(f"{axis} is outside its captured signed domain")
        case, comparison = requested_case(oracle, values, args.verification_samples)
        data, _, report = baker.bake(case, baseline, args.effect_error_mm, comparison)
        outputs, results = {"requested": data}, {"requested": report}
    else:
        outputs = {"neutral": reference}
        results = {"neutral": neutral_report}
        for name, case in oracle.cases.items():
            if name != "neutral":
                outputs[name], _, results[name] = baker.bake(case, baseline, args.effect_error_mm, oracle)
    if args.source.read_bytes() != source:
        raise ValueError("reference GLB changed during the bake")
    for name, data in outputs.items():
        results[name]["sha256"] = hashlib.sha256(data).hexdigest()
    receipt = {
        "source_glb_sha256": baker.source_digest,
        "source_humanoit_project_sha256": oracle.info["sourceProjectSHA256"],
        "source_binary_prefix_bytes": len(baker.original_binary),
        "preserved": [
            "indices", "UVs", "skin indices", "skin weights", "head positions",
            "eye meshes", "materials", "supported portrait morphs", "unrelated mesh data",
        ],
        "vertices": len(baker.neutral),
        "joints": len(baker.reference_joints),
        "clip": CLIP,
        "shoulder_portrait_protection": "Preserve the source portrait vertices and taper to the full upstream shoulder deformation across a 35 mm template neck band.",
        "shape_effect_tolerance_mm": args.effect_error_mm,
        "cases": results,
    }
    if requested:
        try:
            publish_variant(args.output, outputs["requested"], receipt, values, args.character_tool)
        except (OSError, subprocess.CalledProcessError) as failure:
            parser.error(f"could not publish the Persona revision: {failure}")
        measured = len(results["requested"]["validated_poses"])
        print(f"Published one coupled dimension variant with {measured} exact Humanoit comparisons")
        return
    args.output.mkdir()
    for name, data in outputs.items():
        (args.output / f"{name}.glb").write_bytes(data)
    (args.output / "dimensional-body-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Verified {len(results)} coupled dimension variants with {len(oracle.poses)} oracle keys each")


if __name__ == "__main__":
    main()
