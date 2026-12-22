#!/usr/bin/env python3
"""Create and verify the private Otto/Otis capture manifest.

This program is deliberately independent of Houdini. It never opens a Houdini
scene, reads an HDA, starts a process, or renders anything. It only writes the
planned shot list, hashes existing PNG files, and verifies those hashes.

Standard library only (Python 3.9+). Capture output must live outside the repo.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path


SCHEMA = "foreplay.houdini.capture-manifest/v1"
PROTOCOL_VERSION = "1.0"
PROTOCOL_DATE = "2026-12-21"
EXPECTED_SIZE = (1920, 1080)

FULL_BODY_CAMERAS = [
    "front_ortho",
    "back_ortho",
    "left_ortho",
    "right_ortho",
    "three_quarter_left_ortho",
]
RAMP_PHASES = [0, 4, 8, 12, 16, 20, 24]
RUN_PHASES = [0, 2, 4, 6, 8, 10, 12, 14]


def _shot(pose, camera, stem, *, phase=None, kind="image"):
    shot_id = f"{pose}/{stem}"
    return {
        "id": shot_id,
        "pose": pose,
        "phase": phase,
        "camera": camera,
        "kind": kind,
        "relative_path": shot_id + ".png",
        "status": "expected",
        "bytes": None,
        "sha256": None,
        "width": None,
        "height": None,
        "houdini_frame": None,
        "note": None,
    }


def planned_shots():
    """Return the exact 60-shot protocol plan in deterministic order."""
    shots = []
    for pose in ("tpose", "bicep_curl_hold", "squat_hold"):
        for camera in FULL_BODY_CAMERAS:
            shots.append(_shot(pose, camera, camera))
        if pose == "tpose":
            shots.append(_shot(pose, "cu_biceps_left_front_ortho", "cu_biceps_left_front_ortho", kind="closeup"))
            shots.append(_shot(pose, "cu_torso_left_three_quarter_ortho", "cu_torso_left_three_quarter_ortho", kind="closeup"))
            shots.append(_shot(pose, "cu_biceps_left_front_ortho", "diag_left_biceps_only_front_ortho", kind="muscle-diagnostic"))
        elif pose == "bicep_curl_hold":
            shots.append(_shot(pose, "cu_biceps_left_front_ortho", "cu_biceps_left_front_ortho", kind="closeup"))
            shots.append(_shot(pose, "cu_biceps_left_front_ortho", "diag_left_biceps_only_front_ortho", kind="muscle-diagnostic"))
        else:
            shots.append(_shot(pose, "cu_torso_left_three_quarter_ortho", "cu_torso_left_three_quarter_ortho", kind="closeup"))
            shots.append(_shot(pose, "cu_thigh_left_lateral_ortho", "cu_thigh_left_lateral_ortho", kind="closeup"))

    for phase in RAMP_PHASES:
        for camera in ("front_ortho", "cu_biceps_left_front_ortho"):
            shots.append(_shot("bicep_curl_ramp", camera, f"phase{phase:02d}_{camera}", phase=phase))

    for phase in RUN_PHASES:
        for camera in ("front_ortho", "left_ortho", "three_quarter_left_ortho"):
            shots.append(_shot("run_cycle", camera, f"phase{phase:02d}_{camera}", phase=phase))
    return shots


def build_manifest(run_id):
    return {
        "schema": SCHEMA,
        "protocol": {
            "name": "foreplay-houdini-otis-visual-ground-truth",
            "version": PROTOCOL_VERSION,
            "date": PROTOCOL_DATE,
            "document": "docs/genny/visual-ground-truth-protocol.md",
        },
        "run_id": run_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "helper_is_not_a_renderer": True,
        "private_capture_root": None,
        "operator": None,
        "provenance": {
            "houdini": {
                "edition": "Apprentice",
                "version": None,
                "build": None,
                "os": None,
                "gpu": None,
                "renderer": "Karma CPU",
                "ocio_config": None,
                "view_transform": None,
            },
            "scene": {
                "recipe": "Test Geometry: Otto Muscle and Tissue Simulation",
                "otto_version": None,
                "switch_sim_tissue": 1,
                "skin_sliding": True,
                "wrinkles": False,
                "shorts_hidden": True,
                "scene_file_private_only": None,
                "deviations_from_protocol": [],
            },
            "solver": {
                "substeps": None,
                "iterations": None,
                "start_frame": None,
                "mode": "Dynamic",
            },
        },
        "measurements": {
            "H_rest_m": None,
            "O_world": [None, None, None],
            "F_world": [None, None, None],
            "L_world": [None, None, None],
            "camera_targets_world": {},
            "pose_targets_private_json": None,
        },
        "capture_settings": {
            "resolution": list(EXPECTED_SIZE),
            "fps": 24,
            "aspect": "16:9",
            "pixel_aspect": 1.0,
            "units": "1 Houdini unit = 1 metre",
            "full_body_ortho_vertical_span_in_H_rest": 1.25,
            "metric_alpha_threshold": 0.5,
            "metric_roi_xyxy_px": None,
            "excluded_watermark_bbox_xyxy_px": None,
            "alpha_capture": True,
            "color_management": None,
            "renderer_settings": None,
        },
        "blind_evaluation": {
            "evaluator_is_blind": False,
            "opaque_case_mapping_private": None,
            "seed": None,
            "dev_poses": ["tpose", "bicep_curl_hold", "squat_hold"],
            "test_poses": ["bicep_curl_ramp", "run_cycle"],
        },
        "shots": planned_shots(),
        "notes": [
            "All shots start as expected. Run refresh after capturing to record hashes.",
            "Fill null metadata by hand; the helper cannot inspect Houdini or infer frames.",
            "Capture files and this manifest stay outside the repository.",
        ],
    }


def _atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("schema") != SCHEMA:
        raise ValueError(f"unsupported schema: {data.get('schema')!r}")
    return data


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError("not a PNG with an IHDR header")
    width, height = struct.unpack(">II", head[16:24])
    return width, height


def _print_plan(data):
    counts = {}
    for shot in data["shots"]:
        counts[shot["status"]] = counts.get(shot["status"], 0) + 1
    print(f"run_id: {data.get('run_id')}  planned: {len(data['shots'])}  statuses: {counts}")


def cmd_init(args):
    manifest = Path(args.manifest).expanduser().resolve()
    if manifest.exists() and not args.force:
        print(f"refusing to overwrite existing manifest: {manifest} (use --force)", file=sys.stderr)
        return 2
    if not args.run_id or any(c.isspace() for c in args.run_id):
        print("--run-id must be non-empty and contain no whitespace", file=sys.stderr)
        return 2
    data = build_manifest(args.run_id)
    data["private_capture_root"] = str(manifest.parent)
    _atomic_json(manifest, data)
    print(f"wrote planned manifest: {manifest}")
    _print_plan(data)
    print("Capture directory and PNGs are NOT created by this helper.")
    return 0


def cmd_refresh(args):
    manifest = Path(args.manifest).expanduser().resolve()
    root = Path(args.root).expanduser().resolve()
    data = _load(manifest)
    present = missing = bad = 0
    for shot in data["shots"]:
        target = root / shot["relative_path"]
        if not target.is_file():
            shot.update(status="missing", bytes=None, sha256=None, width=None, height=None)
            missing += 1
            continue
        shot["bytes"] = target.stat().st_size
        shot["sha256"] = _sha256(target)
        try:
            width, height = _png_size(target)
            shot["width"], shot["height"] = width, height
            shot["status"] = "present" if (width, height) == EXPECTED_SIZE else "wrong-size"
            if (width, height) != EXPECTED_SIZE:
                bad += 1
            else:
                present += 1
        except (ValueError, OSError) as exc:
            shot["width"] = None
            shot["height"] = None
            shot["status"] = "not-png"
            shot["note"] = str(exc)
            bad += 1
    data["last_refresh_utc"] = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    _atomic_json(manifest, data)
    print(f"refreshed {len(data['shots'])} shots: present={present} missing={missing} bad={bad}")
    if missing or bad:
        print("Manifest updated; capture is incomplete or needs correction.")
    return 0


def cmd_verify(args):
    manifest = Path(args.manifest).expanduser().resolve()
    root = Path(args.root).expanduser().resolve()
    data = _load(manifest)
    missing = changed = unsealed = wrong = 0
    for shot in data["shots"]:
        target = root / shot["relative_path"]
        if not target.is_file():
            missing += 1
            print(f"MISSING {shot['relative_path']}")
            continue
        if shot.get("sha256") is None:
            unsealed += 1
            print(f"NOT_HASHED {shot['relative_path']} (run refresh)")
            continue
        digest = _sha256(target)
        size = target.stat().st_size
        if digest != shot.get("sha256") or size != shot.get("bytes"):
            changed += 1
            print(f"HASH_MISMATCH {shot['relative_path']}")
        try:
            dims = _png_size(target)
        except (ValueError, OSError) as exc:
            wrong += 1
            print(f"NOT_PNG {shot['relative_path']}: {exc}")
            continue
        if dims != EXPECTED_SIZE:
            wrong += 1
            print(f"WRONG_SIZE {shot['relative_path']}: {dims[0]}x{dims[1]}")
        if dims != (shot.get("width"), shot.get("height")):
            changed += 1
            print(f"MANIFEST_SIZE_MISMATCH {shot['relative_path']}")
    print(f"verify: shots={len(data['shots'])} missing={missing} unsealed={unsealed} "
          f"mismatch={changed} non_png_or_wrong_size={wrong}")
    if missing:
        if args.allow_missing:
            print("missing shots allowed for this partial check")
        else:
            return 1
    return 1 if (changed or unsealed or wrong) else 0


def cmd_summary(args):
    data = _load(Path(args.manifest).expanduser().resolve())
    counts = {}
    for shot in data["shots"]:
        counts[shot.get("status", "unknown")] = counts.get(shot.get("status", "unknown"), 0) + 1
    print(json.dumps({
        "run_id": data.get("run_id"),
        "planned": len(data["shots"]),
        "statuses": counts,
        "last_refresh_utc": data.get("last_refresh_utc"),
    }, indent=2))
    return 0


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("init", help="write a manifest with the 60 expected shots")
    q.add_argument("--manifest", required=True, help="manifest JSON path outside the repo")
    q.add_argument("--run-id", required=True)
    q.add_argument("--force", action="store_true", help="replace an existing manifest")
    q.set_defaults(func=cmd_init)
    q = sub.add_parser("refresh", help="hash present PNGs and update manifest statuses")
    q.add_argument("--manifest", required=True)
    q.add_argument("--root", required=True, help="private capture directory")
    q.set_defaults(func=cmd_refresh)
    q = sub.add_parser("verify", help="verify every shot is present and matches its recorded hash")
    q.add_argument("--manifest", required=True)
    q.add_argument("--root", required=True)
    q.add_argument("--allow-missing", action="store_true")
    q.set_defaults(func=cmd_verify)
    q = sub.add_parser("summary", help="print manifest counts")
    q.add_argument("--manifest", required=True)
    q.set_defaults(func=cmd_summary)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
