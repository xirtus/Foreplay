#!/usr/bin/env python3
"""Verify 2-view fitting against independent measurements on a real MHR GLB."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess


GOLD = {
    "face/mhr_head_01": (0.52, "Face - MHR head 01"),
    "face/mhr_head_03": (-0.41, "Face - MHR head 03"),
    "face/mhr_head_06": (0.29, "Face - MHR head 06"),
    "face/mhr_head_09": (-0.56, "Face - MHR head 09"),
    "face/mhr_head_11": (0.36, "Face - MHR head 11"),
}


def read_vectors(info, binary, index):
    accessor = info["accessors"][index]
    points = [(0.0, 0.0, 0.0)] * accessor["count"]

    def stream(record, layout, count):
        view = info["bufferViews"][record["bufferView"]]
        cursor = view.get("byteOffset", 0) + record.get("byteOffset", 0)
        stride = view.get("byteStride", struct.calcsize(layout))
        return [struct.unpack_from(layout, binary, cursor + stride * i) for i in range(count)]

    if "bufferView" in accessor:
        points[:] = stream(accessor, "<3f", accessor["count"])
    if "sparse" in accessor:
        sparse = accessor["sparse"]
        index_format = {5121: "<B", 5123: "<H", 5125: "<I"}[sparse["indices"]["componentType"]]
        indices = stream(sparse["indices"], index_format, sparse["count"])
        values = stream(sparse["values"], "<3f", sparse["count"])
        for (vertex,), position in zip(indices, values):
            points[vertex] = position
    return points


def load_mhr(source):
    data = source.read_bytes()
    assert data[:8] == b"glTF\x02\x00\x00\x00"
    json_length = struct.unpack_from("<I", data, 12)[0]
    info = json.loads(data[20:20 + json_length])
    binary = memoryview(data)[28 + json_length:]
    node, = [index for index, entry in enumerate(info["nodes"])
             if entry.get("name") == "MHR full-body LOD 1"]
    mesh = info["meshes"][info["nodes"][node]["mesh"]]
    primitive, = mesh["primitives"]
    names = mesh["extras"]["targetNames"]
    assert not any(info["nodes"][node].get("weights", mesh["weights"]))
    assert len(names) == 117 and len(info["skins"][0]["joints"]) == 126
    rest = read_vectors(info, binary, primitive["attributes"]["POSITION"])
    morphs = {
        key: read_vectors(info, binary, primitive["targets"][names.index(label)]["POSITION"])
        for key, (_, label) in GOLD.items()
    }
    return hashlib.sha256(data).hexdigest(), node, rest, morphs


def choose_marks(rest):
    # Pick actual surface vertices across the visible head in the source frame.
    # Some vertices are duplicated at texture seams. Keep projected positions unique.
    surface = [(i, point) for i, point in enumerate(rest)
               if point[1] > 1.48 and point[2] > 0.035]
    chosen = set()
    positions = set()
    marks = []
    for row, y in enumerate([1.505, 1.535, 1.57, 1.605, 1.642, 1.678, 1.705]):
        for column, x in enumerate([-0.07, -0.045, -0.022, 0.0, 0.022, 0.045, 0.07]):
            vertex, point = min(
                ((idx, pos) for idx, pos in surface if idx not in chosen and pos not in positions),
                key=lambda item: ((item[1][0] - x) ** 2 + (item[1][1] - y) ** 2
                                  + 0.06 * (item[1][2] - 0.13) ** 2),
            )
            chosen.add(vertex)
            positions.add(point)
            marks.append((vertex, f"head surface row {row + 1}, column {column + 1}",
                          (row * 2 + column) % 5 == 0))
    return marks


def observed_view(rest, morphs, values, marks, view, noisy, perspective=False):
    scale = 2250.0
    horizontal = 0 if view == "front" else 2
    rows = [[scale if i == horizontal else 0.0 for i in range(3)], [0.0, -scale, 0.0]]
    offset = [325.0 if view == "front" else 150.0, 4075.0]
    if perspective:
        camera_from_source = (
            [[1., 0., 0., 0.], [0., -1., 0., 1.603], [0., 0., -1., .60]]
            if view == "front"
            else [[0., 0., 1., -.05], [0., -1., 0., 1.603], [1., 0., 0., .58]]
        )
        calibration = {"perspective": {
            "focal_length": [1100., 1100.],
            "principal_point": [325., 420.],
            "camera_from_source": camera_from_source,
        }}
    else:
        calibration = {"projection": rows, "offset": offset}
    measured = []
    for index, (vertex, name, holdout) in enumerate(marks):
        target = [rest[vertex][axis] + sum(
            weight * morphs[key][vertex][axis] for key, weight in values.items()
        ) for axis in range(3)]
        if perspective:
            camera_x, camera_y, camera_z = (
                sum(row[axis] * target[axis] for axis in range(3)) + row[3]
                for row in camera_from_source
            )
            sample = [325. + 1100. * camera_x / camera_z, 420. + 1100. * camera_y / camera_z]
        else:
            sample = [target[horizontal] * scale + offset[0], -target[1] * scale + offset[1]]
        if noisy:
            phase = (0.4 if view == "front" else 0.9) + index * 1.1
            sample = [sample[0] + 0.15 * math.sin(phase), sample[1] + 0.15 * math.cos(phase)]
        measured.append({"name": name, "vertex": vertex, "pixel": sample, "holdout": holdout})
    return {**calibration, "marks": measured}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def fixture_defaults(source, output, node, values):
    original = source.read_bytes()
    json_length = struct.unpack_from("<I", original, 12)[0]
    info = json.loads(original[20:20 + json_length])
    mesh = info["meshes"][info["nodes"][node]["mesh"]]
    names = mesh["extras"]["targetNames"]
    for name, weight in values.items():
        mesh["weights"][names.index(GOLD[name][1])] = weight
    encoded = json.dumps(info, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    binary_chunk = original[20 + json_length:]
    header = struct.pack("<4sIIII", b"glTF", 2, 20 + len(encoded) + len(binary_chunk),
                         len(encoded), 0x4E4F534A)
    output.write_bytes(header + encoded + binary_chunk)
    return hashlib.sha256(output.read_bytes()).hexdigest()


def run(fitter, source, request, output, success=True):
    result = subprocess.run(
        [str(fitter), str(source), str(request), str(output)], capture_output=True, text=True,
        timeout=30,
    )
    if success:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0, result.stdout
    return result


def verify_evidence(args, request, rest, morphs, truth, marks):
    evidence = deepcopy(request)
    cameras = {}
    for angle in (-35, 38):
        theta = math.radians(angle)
        sine, cosine = math.sin(theta), math.cos(theta)
        rows = [(cosine, 0., -sine), (0., -1., 0.), (-sine, 0., -cosine)]
        location = [0.62 * sine, 1.603, 0.62 * cosine]
        cameras[str(angle)] = {
            "camera_from_source": [
                [*row, -sum(value * position for value, position in zip(row, location))]
                for row in rows
            ],
            "focal_length": [1000., 1000.],
            "principal_point": [500., 500.],
        }
    evidence["supporting_cameras"] = cameras
    for view in ("front", "profile"):
        evidence[view]["evidence"] = {
            "foreground": {"width": 1200, "rows": [[[0, 1200]]] * 1200},
            "maximum_support_error_pixels": 2.0,
            "maximum_candidate_error_pixels": 2.0,
        }
        for (vertex, _, _), mark in zip(marks, evidence[view]["marks"]):
            posed = [rest[vertex][axis] + sum(
                amount * morphs[key][vertex][axis] for key, amount in truth.items()
            ) for axis in range(3)]
            mark["corroboration"] = []
            for name, camera in cameras.items():
                x, y, z = [sum(value * position for value, position in zip(row, posed)) + row[3]
                           for row in camera["camera_from_source"]]
                mark["corroboration"].append({
                    "camera": name, "pixel": [500. + 1000. * x / z, 500. + 1000. * y / z],
                })
    # Remove a deliberately masked point and an inside-mask mismatched point
    # without changing the original train/holdout membership.
    masked = evidence["front"]["marks"][1]
    masked["pixel"] = [-2.0, 50.0]
    mismatched = evidence["profile"]["marks"][2]
    mismatched["pixel"][0] += 40.0
    path = args.output / "corroborated-request.json"
    output = args.output / "corroborated-proposal.json"
    write_json(path, evidence)
    run(args.fitter, args.source, path, output)
    proposal = json.loads(output.read_text())
    reasons = {(entry["view"], entry["vertex"]): entry["reason"] for entry in proposal["rejected_marks"]}
    assert reasons == {
        ("front", masked["vertex"]): "outside foreground mask",
        ("profile", mismatched["vertex"]): "candidate disagrees with calibrated corroboration",
    }, reasons
    assert not {(entry["view"], entry["vertex"]) for entry in proposal["marks"]}.intersection(reasons)
    assert all(view["holdout"]["fitted_rms_pixels"] < 0.22 for view in proposal["views"].values())
    deficient = deepcopy(evidence)
    for mark in deficient["profile"]["marks"]:
        if mark["holdout"]:
            del mark["corroboration"]
    rejected_output = args.output / "uncorroborated-proposal.json"
    write_json(path, deficient)
    result = run(args.fitter, args.source, path, rejected_output, success=False)
    assert "0 holdout landmarks" in result.stderr and not rejected_output.exists(), result.stderr
    write_json(path, evidence)
    return proposal["rejected_marks"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fitter", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--perspective", action="store_true", help="use independently projected close-range calibrated pinhole views")
    args = parser.parse_args()
    args.output.mkdir()
    source_hash, node, rest, morphs = load_mhr(args.source)
    truth = {key: weight for key, (weight, _) in GOLD.items()}
    marks = choose_marks(rest)
    request = {
        "schema": "persona.face-landmarks/1", "source_sha256": source_hash,
        "node": node, "primitive": 0, "controls": list(truth),
        **{name: observed_view(rest, morphs, truth, marks, name, noisy=True, perspective=args.perspective)
           for name in ("front", "profile")},
    }
    request_path = args.output / "mhr-landmarks.json"
    proposal_path = args.output / "mhr-face-fit.json"
    write_json(request_path, request)
    run(args.fitter, args.source, request_path, proposal_path)
    proposal_bytes = proposal_path.read_bytes()
    proposal = json.loads(proposal_bytes)
    assert proposal["schema"] == "persona.face-fit-proposal/1" and proposal["source_sha256"] == source_hash
    assert len(proposal["marks"]) == 2 * len(marks)
    max_weight_error = max(abs(truth[key] - proposal["controls"][key]) for key in truth)
    assert max_weight_error < 0.02, proposal
    for view, errors in proposal["views"].items():
        for split in ("training", "holdout"):
            values = errors[split]
            assert values["samples"] >= 8
            assert values["fitted_rms_pixels"] < 0.22 and values["baseline_rms_pixels"] > 1.0, (view, split, values)

    bounded = {"face/mhr_head_01": 1.4}
    bounded_request = dict(
        request, controls=list(bounded),
        **{name: observed_view(rest, morphs, bounded, marks, name, noisy=False, perspective=args.perspective)
           for name in ("front", "profile")},
    )
    bounded_input = args.output / "beyond-range.json"
    bounded_output = args.output / "bounded-proposal.json"
    write_json(bounded_input, bounded_request)
    run(args.fitter, args.source, bounded_input, bounded_output)
    assert json.loads(bounded_output.read_text())["controls"] == {"face/mhr_head_01": 1.0}

    selected, fixed = "face/mhr_head_01", "face/mhr_head_03"
    preset_asset = args.output / "mhr-authored-defaults.glb"
    preset_hash = fixture_defaults(args.source, preset_asset, node, {selected: 0.2, fixed: -0.25})
    expected = 0.7
    posed_values = {selected: expected, fixed: -0.25}
    preset_request = dict(
        request, source_sha256=preset_hash, controls=[selected],
        **{name: observed_view(rest, morphs, posed_values, marks, name, noisy=False, perspective=args.perspective)
           for name in ("front", "profile")},
    )
    preset_input = args.output / "authored-defaults.json"
    preset_output = args.output / "authored-defaults-proposal.json"
    write_json(preset_input, preset_request)
    run(args.fitter, preset_asset, preset_input, preset_output)
    preset_controls = json.loads(preset_output.read_text())["controls"]
    assert preset_controls.keys() == {selected} and abs(preset_controls[selected] - expected) < 1e-8

    regularized_request = dict(preset_request, authored_prior_pixels=50.0)
    regularized_input = args.output / "authored-prior.json"
    regularized_output = args.output / "authored-prior-proposal.json"
    write_json(regularized_input, regularized_request)
    run(args.fitter, preset_asset, regularized_input, regularized_output)
    regularized = json.loads(regularized_output.read_text())
    assert regularized["authored_prior_pixels"] == 50.0
    assert regularized["controls"].keys() == {selected}
    assert 0.2 < regularized["controls"][selected] < preset_controls[selected]
    for errors in regularized["views"].values():
        holdout = errors["holdout"]
        assert 0.0 < holdout["fitted_rms_pixels"] < holdout["baseline_rms_pixels"]
    changed_holdouts = deepcopy(regularized_request)
    for view in ("front", "profile"):
        for mark in changed_holdouts[view]["marks"]:
            if mark["holdout"]:
                mark["pixel"][0] += 100
    changed_holdouts_input = args.output / "authored-prior-changed-holdouts.json"
    changed_holdouts_output = args.output / "authored-prior-changed-holdouts-proposal.json"
    write_json(changed_holdouts_input, changed_holdouts)
    run(args.fitter, preset_asset, changed_holdouts_input, changed_holdouts_output)
    assert json.loads(changed_holdouts_output.read_text())["controls"] == regularized["controls"]

    bad = args.output / "invalid.json"
    absent = args.output / "rejected.json"
    contaminated = deepcopy(request)
    contaminated["profile"]["marks"][-1]["holdout"] = not marks[-1][2]
    rejections = [
        (dict(request, source_sha256="0" * 64), "fingerprint differs"),
        (dict(request, profile=request["front"]), "viewing axes must differ"),
        (dict(request, controls=["face/missing_target"]), "unique authored face position control"),
        (contaminated, "Holdout vertices must be unused"),
        (dict(request, authored_prior_pixels=-1), "prior must be finite and nonnegative"),
    ]
    if args.perspective:
        reflected = deepcopy(request)
        reflected["front"]["perspective"]["camera_from_source"][0][0] = -1
        behind = deepcopy(request)
        behind["front"]["perspective"]["camera_from_source"][2][3] = -1
        mixed = deepcopy(request)
        mixed["front"]["offset"] = [0, 0]
        rejections.extend([
            (reflected, "proper rigid transform"),
            (behind, "behind the near plane"),
            (mixed, "Specify either"),
        ])
    for invalid, reason in rejections:
        write_json(bad, invalid)
        result = run(args.fitter, args.source, bad, absent, success=False)
        assert reason in result.stderr and not absent.exists(), result.stderr
    run(args.fitter, args.source, request_path, proposal_path, success=False)
    assert proposal_path.read_bytes() == proposal_bytes
    assert hashlib.sha256(args.source.read_bytes()).hexdigest() == source_hash
    receipt = {
        "source_sha256": source_hash,
        "projection": "perspective" if args.perspective else "orthographic",
        "gold_controls": truth,
        "fitted_controls": proposal["controls"],
        "maximum_weight_error": max_weight_error,
        "views": proposal["views"],
        "retained_unselected_authored_default": True,
        "authored_prior_control": regularized["controls"][selected],
        "authored_prior_excluded_changed_holdouts": True,
        "bounds_rejected_bad_inputs_and_preserved_source": True,
    }
    if args.perspective:
        receipt["rejected_corroboration_cases"] = verify_evidence(args, request, rest, morphs, truth, marks)
    write_json(args.output / "receipt.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
