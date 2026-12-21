#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Check a real Andreas live clip preview against its pinned calibration and pose samples."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


LIB = Path(__file__).parent
Glb = runpy.run_path(LIB / "audit-persona-cast-skin.py")["Glb"]
BAKE = runpy.run_path(LIB / "bake-persona-dimensional-body.py")
PHASES = {"rest": 0.0, "mid-flex": 0.5, "flex": 1.0, "return": 3.0}


def error_mm(a, b):
    return float(np.linalg.norm(a - b, axis=1).max() * 1000)


class Character:
    def __init__(self, path):
        self.glb = Glb(path)
        self.document = self.glb.document
        self.body = self.glb.primitive(2)
        node, = (node for node in self.document["nodes"] if node.get("mesh") == 2)
        self.skin = self.document["skins"][node["skin"]]
        self.joints = self.skin["joints"]
        self.names = [self.document["nodes"][index]["name"] for index in self.joints]
        self.rest = self.attribute("POSITION").astype(float)
        self.height = np.ptp(self.rest[:, 1])
        self.center = (self.rest.min(axis=0) + self.rest.max(axis=0)) / 2
        self.influences = self.attribute("JOINTS_0")
        weights = self.attribute("WEIGHTS_0").astype(float)
        self.weights = weights / weights.sum(axis=1, keepdims=True)
        self.binds = self.glb.read(self.skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)

    def attribute(self, name):
        return self.glb.read(self.body["attributes"][name])

    def frame(self, time):
        pose = np.array([BAKE["node_transform"](self.document["nodes"][i]) for i in self.joints])
        (animation,) = self.document["animations"]
        assert animation["name"] == BAKE["CLIP"]
        widths = {"translation": (0, 3), "rotation": (3, 7), "scale": (7, 10)}
        for channel in animation["channels"]:
            target = channel["target"]
            sampler = animation["samplers"][channel["sampler"]]
            assert sampler["interpolation"] == "LINEAR"
            times = self.glb.read(sampler["input"]).ravel()
            values = self.glb.read(sampler["output"])
            field = target["path"]
            start, end = widths[field]
            if field == "rotation":
                sampled = Slerp(times, Rotation.from_quat(values))(time).as_quat()
            else:
                sampled = [np.interp(time, times, values[:, component]) for component in range(end - start)]
            pose[self.joints.index(target["node"]), start:end] = sampled
        pivots, skinning = BAKE["skin_pose"](
            self.document, self.skin, pose, self.binds, self.influences, self.weights,
        )
        points = np.einsum("nij,nj->ni", skinning[:, :3, :3], self.rest) + skinning[:, :3, 3]
        return points, pivots

    def dumps(self, folder, phase, part):
        values = np.fromfile(folder / f"{phase}-{part}.f32", dtype="<f4").reshape(-1, 3)
        return values.astype(float) * self.height + self.center

    def spans(self, joints):
        pairs = {
            "shoulder_span": ("upperarm_l", "upperarm_r"),
            "left_forearm": ("lowerarm_l", "hand_l"),
            "right_forearm": ("lowerarm_r", "hand_r"),
        }
        return {name: float(np.linalg.norm(joints[self.names.index(a)] - joints[self.names.index(b)]) * 1000)
                for name, (a, b) in pairs.items()}

    def region(self, name_prefixes):
        matching = np.array([name.startswith(name_prefixes) for name in self.names])
        return np.sum(self.weights * matching[self.influences], axis=1) >= 0.5


def verify_unchanged(source, neutral, studio, reference):
    for target in (neutral, studio, reference):
        assert bytes(target.glb.blob).startswith(source.glb.blob)
        for field in ("images", "materials", "textures"):
            assert target.document.get(field) == source.document.get(field)
        assert target.document["meshes"][:2] == source.document["meshes"][:2]
        assert target.body["targets"] == source.body["targets"]
        assert target.body["indices"] == source.body["indices"]
        for name in ("TEXCOORD_0", "JOINTS_0", "WEIGHTS_0"):
            assert np.array_equal(target.attribute(name), source.attribute(name))
        assert target.names == source.names
    assert len(studio.body["targets"]) == 4 and len(studio.names) == 342
    assert np.count_nonzero(np.any(np.abs(studio.binds - neutral.binds) > 1e-6, axis=(1, 2))) >= 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "neutral", "studio", "reference", "oracle", "capture"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    original, neutral, studio, reference = map(Character, (args.original, args.neutral, args.studio, args.reference))
    verify_unchanged(original, neutral, studio, reference)
    oracle = BAKE["Oracle"](args.oracle)
    assert studio.names == oracle.info["jointNames"]
    assert oracle.cases["requested"]["values"] == {"shoulder": 3.75, "arm": -6.25}
    shoulder = studio.region(("clavicle_", "upperarm_")) & (oracle.neck_transition == 0)
    forearm = studio.region(("lowerarm_",)) & (oracle.neck_transition == 0)
    assert shoulder.sum() > 100 and forearm.sum() > 100
    assert np.array_equal(studio.rest[oracle.head], original.rest[oracle.head])
    studio_capture, neutral_capture, ref_capture = (args.capture / name for name in (
        "Studio revision", "Neutral", "Calibrated reference",
    ))
    report = {"shoulder_vertices": int(shoulder.sum()), "forearm_vertices": int(forearm.sum()), "poses": {}}
    preview_rest = studio.dumps(studio_capture, "rest", 2)
    for phase, time in PHASES.items():
        pose, pivots = studio.frame(time)
        _, neutral_pivots = neutral.frame(time)
        preview = studio.dumps(studio_capture, phase, 2)
        baseline = neutral.dumps(neutral_capture, phase, 2)
        comparison = reference.dumps(ref_capture, phase, 2)
        metrics = {
            "body_motion_from_rest_mm": error_mm(preview, preview_rest),
            "independent_glb_skinning_error_mm": error_mm(preview, pose),
            "published_vs_cli_calibration_error_mm": error_mm(preview, comparison),
            "portrait_drift_mm": error_mm(preview[oracle.head], baseline[oracle.head]),
            "eye_drift_mm": max(error_mm(studio.dumps(studio_capture, phase, part),
                                         neutral.dumps(neutral_capture, phase, part)) for part in (0, 1)),
            "spans_mm": {"neutral": neutral.spans(neutral_pivots), "adjusted": studio.spans(pivots)},
        }
        if phase in ("mid-flex", "flex"):
            assert metrics["body_motion_from_rest_mm"] > 20
        assert metrics["independent_glb_skinning_error_mm"] < 0.01
        for label in ("published_vs_cli_calibration_error_mm", "portrait_drift_mm", "eye_drift_mm"):
            assert metrics[label] < 0.003, (phase, label, metrics[label])
        if phase != "mid-flex":
            recorded = "rest" if phase == "return" else phase
            effect = (preview - baseline) - (oracle.array("requested", recorded, "surface")
                                             - oracle.array("neutral", recorded, "surface"))
            for name, mask in (("shoulder", shoulder), ("forearm", forearm)):
                metrics[f"{name}_oracle_effect_error_mm"] = error_mm(effect[mask], np.zeros_like(effect[mask]))
                assert metrics[f"{name}_oracle_effect_error_mm"] < 0.25
            expected = {
                case: studio.spans(oracle.array(case, recorded, "joints")) for case in ("neutral", "requested")
            }
            for label, value in metrics["spans_mm"]["adjusted"].items():
                reference_delta = expected["requested"][label] - expected["neutral"][label]
                assert abs(value - metrics["spans_mm"]["neutral"][label] - reference_delta) < 0.4
        if phase != "return":
            shifted = studio.dumps(studio_capture, f"{phase}-jaw", 2)
            metrics["jaw_excursion_mm"] = error_mm(shifted, preview)
            assert metrics["jaw_excursion_mm"] > 1.0
            assert np.array_equal(shifted[oracle.neck_transition == 0], preview[oracle.neck_transition == 0])
            for part in (0, 1):
                assert np.array_equal(studio.dumps(studio_capture, f"{phase}-jaw", part),
                                      studio.dumps(studio_capture, phase, part))
        report["poses"][phase] = metrics
    report["source_sha256"] = {fixture.glb.path.name + " (" + label + ")": hashlib.sha256(fixture.glb.data).hexdigest()
                               for label, fixture in (("original", original), ("published", studio), ("calibrated", reference))}
    report["body_return_drift_mm"] = report["poses"]["return"]["body_motion_from_rest_mm"]
    assert report["body_return_drift_mm"] < 0.003
    (args.capture / "Geometry receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
