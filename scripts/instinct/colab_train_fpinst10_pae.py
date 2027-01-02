#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Train and pack Wave 5 DeepPhase PAE (FPPAE001) and dual-branch Instinct (FPINST10/FPINSTAH).

Wire formats match the Rust deserializers verbatim:
- DeepPhasePae::from_bytes (crates/foreplay-motion/src/flow_engine/phase.rs)
- FpinstDualModel::from_bytes (crates/foreplay-motion/src/flow_engine/fpinst_dual.rs)
- load_linear_tiled8 / load_gru_matrix_tiled8 / load_gru_bias_padded / load_adapter
  (crates/foreplay-motion/src/flow_engine/fpinst_gru.rs)

License policy:
- Strictly allowlists MIT-licensed Ajian-Motion clips fetched via fetch_ajian_motions.py.
- Hard-blocks AC02, ajian-character, start.html, non-commercial, and copyleft markers.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import random
import struct
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fetch_ajian_motions as fam

# ---------------------------------------------------------------------------
# Exact binary schema constants (matched to Rust readers)
# ---------------------------------------------------------------------------

FPPAE001_MAGIC = b"FPPAE001"
FPPAE001_VERSION = 1
PAE_FLAGS = 0
PAE_CHANNELS = 5
PAE_INPUT_DIM = 27
PAE_WINDOW_FRAMES = 60
PAE_HIDDEN_DIM = 64
PAE_KERNEL_SIZE = 15
PAE_SAMPLE_RATE_HZ = 30.0
PAE_PARAMS_PER_CHANNEL = 4
MAX_PAE_INPUT_DIM = 512
MAX_PAE_WINDOW = 256
MAX_PAE_HIDDEN = 512
MAX_PAE_METADATA_BYTES = 1_048_576
MAX_PAE_TOTAL_FLOATS = 16_777_216

FPINST10_MAGIC = b"FPINST10"
FPINSTAH_MAGIC = b"FPINSTAH"
FPINST10_VERSION = 1
FLAG_HAS_ADAPTERS = 1 << 0
FLAG_PHASE_CONTACT_AUX = 1 << 1
FLAG_F16_PAYLOAD = 1 << 2
FLAG_IS_DUAL = 1 << 5
FPINST10_FLAGS_F32 = FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_IS_DUAL  # 35
FPINST10_FLAGS_F16 = FPINST10_FLAGS_F32 | FLAG_F16_PAYLOAD  # 39

DUAL_IN_DIM = 96
DUAL_GRU_H = 256
DUAL_N_GRU = 2
DUAL_MLP_SIZES = [96, 512, 512, 132]
DUAL_POSE_OUT = 132
DUAL_AUX_OUT = 4
DUAL_FUSED_OUT = DUAL_POSE_OUT + DUAL_AUX_OUT
DUAL_TILE_ALIGN = 16
DUAL_TILE_PAD_OUT = 144
DUAL_ADAPTER_RANK = 4
DUAL_STYLE_DIM = 12
DUAL_RESERVED = 0

MAX_DUAL_IN_DIM = 1024
MAX_DUAL_GRU_HIDDEN = 2048
MAX_DUAL_GRU_LAYERS = 8
MAX_DUAL_MLP_SIZES = 16
MAX_DUAL_MLP_HIDDEN = 4096
MAX_SOURCES_BYTES = 1_048_576
MAX_METADATA_BYTES = 1_048_576

ZERO_VAR_STD_EPS = 1e-3
F16_MAX = 65504.0

# Exact canonical order from crates/foreplay-motion/src/instinct.rs
CANONICAL_TIPS = ("LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head")
CANONICAL_JOINTS = (
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Neck2",
    "Head",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
)

# StyleVector array order from crates/foreplay-motion/src/flow_engine/bus.rs:
# [0:fatigue, 1:fear, 2:confidence, 3:anger, 4:sadness, 5:joy,
#  6:injured_left, 7:injured_right, 8:age, 9:heaviness,
#  10:superhero_power, 11:martial_tension]
STYLE_PROFILES: dict[str, tuple[float, ...]] = {
    "neutral": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "fatigued": (0.9, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.1, 0.4, 0.0, 0.0),
    "left_limp": (0.2, 0.1, 0.0, 0.0, 0.1, 0.0, 0.95, 0.0, 0.0, 0.2, 0.0, 0.1),
    "right_limp": (0.2, 0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.95, 0.0, 0.2, 0.0, 0.1),
    "elderly": (0.35, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.95, 0.35, 0.0, 0.0),
    "heavy_load": (0.4, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.95, 0.0, 0.25),
    "stealth": (0.0, 0.4, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.85),
    "athletic": (0.0, 0.0, 0.85, 0.2, 0.0, 0.45, 0.0, 0.0, 0.0, 0.0, 0.75, 0.4),
}

# Causal root feature constants matching crates/foreplay-motion/src/flow_engine/features.rs
MIN_LEG_LEN = 0.30
DEFAULT_LEG_LEN = 0.84
VY_CLAMP = 8.0
AY_CLAMP = 60.0
VXZ_CLAMP = 12.0
DY_CLAMP = 2.0
DF_CLAMP = 3.0
TAU_DY_05 = 0.5
TAU_DY_25 = 2.5
TAU_DY_60 = 6.0
TAU_DY_120 = 12.0
TAU_VA_025 = 0.25
LEAK_FLOOR_004 = 0.04
LEAK_FLOOR_008 = 0.08
LEAK_FLOOR_020 = 0.20

# Physics joint weights for pose loss (higher weight on torso, hips/legs, feet, toes).
JOINT_LOSS_WEIGHTS = (
    1.5, 1.4, 1.4, 1.0, 0.9, 1.1,  # Spine1, Spine2, Chest, Neck1, Neck2, Head
    0.8, 0.9, 0.9, 1.0,            # Left arm chain
    0.8, 0.9, 0.9, 1.0,            # Right arm chain
    1.8, 1.8, 2.2, 1.6,            # Left leg chain
    1.8, 1.8, 2.2, 1.6,            # Right leg chain
)

# ---------------------------------------------------------------------------
# License firewall (strict MIT Ajian-Motion allowlist)
# ---------------------------------------------------------------------------

EXTRA_BLOCKED_LICENSE_TOKENS = (
    "cc-by-nc",
    "cc by-nc",
    "by-nc",
    "non-commercial",
    "noncommercial",
    "by-sa",
    "cc-by-sa",
    "copyleft",
    "gpl",
    "agpl",
    "lgpl",
    "mpl-1",
    "proprietary",
    "all rights reserved",
    "no derivative",
    "cc-by-nd",
    "by-nd",
    "mixamo",
    "cmu_restricted",
    "smpl-x-nc",
    "humanml3d-nc",
)


def is_license_blocked(text: str) -> bool:
    """Return True if a path, ID, metadata string, or license header is disallowed."""
    if not isinstance(text, str):
        return True
    lower = text.lower()
    for tok in fam.BLOCKED_TOKENS:
        if tok in lower:
            return True
    for tok in EXTRA_BLOCKED_LICENSE_TOKENS:
        if tok in lower:
            return True
    return False


def assert_mit_ajian_entry(entry: dict[str, Any]) -> None:
    """Raise ValueError unless entry passes strict MIT Ajian-Motion allowlist checks."""
    clip_id = str(entry.get("id") or "").strip()
    bvh_path = str(entry.get("bvh") or "").strip()
    json_path = str(entry.get("json") or "").strip()
    same_body_as = str(entry.get("same_body_as") or "").strip()
    sha_bvh = str(entry.get("sha256_bvh") or "").strip().lower()

    if not clip_id or fam.is_blocked_path(clip_id) or is_license_blocked(clip_id):
        raise ValueError(f"blocked clip ID: {clip_id!r}")
    if not bvh_path or fam.is_blocked_path(bvh_path) or is_license_blocked(bvh_path):
        raise ValueError(f"blocked bvh path for {clip_id!r}: {bvh_path!r}")
    if json_path and (fam.is_blocked_path(json_path) or is_license_blocked(json_path)):
        raise ValueError(f"blocked json path for {clip_id!r}: {json_path!r}")
    if same_body_as and (fam.is_blocked_path(same_body_as) or is_license_blocked(same_body_as)):
        raise ValueError(f"blocked sameBodyAs for {clip_id!r}: {same_body_as!r}")
    for field in ("en", "zh", "ja", "license"):
        val = str(entry.get(field) or "")
        if val and is_license_blocked(val):
            raise ValueError(f"blocked license token in {field} for {clip_id!r}: {val!r}")
    lic = str(entry.get("license") or "MIT").strip().upper()
    if lic != "MIT":
        raise ValueError(f"non-MIT license rejected for {clip_id!r}: {lic!r}")
    if len(sha_bvh) != 64:
        raise ValueError(f"missing or invalid sha256_bvh for {clip_id!r}")
    try:
        int(sha_bvh, 16)
    except ValueError as exc:
        raise ValueError(f"non-hex sha256_bvh for {clip_id!r}") from exc


def check_bvh_text_license(text: str, label: str = "<bvh>") -> None:
    """Reject BVH text containing blocked license or AC02 markers in header comments."""
    header = text[:4096]
    if is_license_blocked(header):
        raise ValueError(f"blocked license or asset token detected in BVH header: {label}")


def filter_allowed_ajian_entries(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only entries that pass strict MIT Ajian-Motion allowlist checks."""
    allowed: list[dict[str, Any]] = []
    for entry in entries:
        assert_mit_ajian_entry(entry)
        allowed.append(dict(entry))
    return allowed


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_holdout_clip(clip_id: str, holdout_mod: int = 5) -> bool:
    """Deterministic SHA-256 holdout assignment (20% holdout when holdout_mod=5)."""
    digest = hashlib.sha256(clip_id.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "little") % holdout_mod) == 0


# ---------------------------------------------------------------------------
# Minimal pure-Python 3D math (Vec3, Quat, Mat3 -> ortho6d)
# ---------------------------------------------------------------------------

def _v_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_norm(a: tuple[float, float, float]) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _q_mul(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _q_norm(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < 1e-12 or not math.isfinite(n):
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / n
    return (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv)


def _q_inv(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    qx, qy, qz, qw = _q_norm(q)
    return (-qx, -qy, -qz, qw)


def _q_rot_vec(
    q: tuple[float, float, float, float],
    v: tuple[float, float, float],
) -> tuple[float, float, float]:
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def _q_axis_angle(axis: str, deg: float) -> tuple[float, float, float, float]:
    half = math.radians(deg) * 0.5
    s = math.sin(half)
    c = math.cos(half)
    if axis == "X":
        return (s, 0.0, 0.0, c)
    if axis == "Y":
        return (0.0, s, 0.0, c)
    return (0.0, 0.0, s, c)


def _quat_to_ortho6d(q: tuple[float, float, float, float]) -> list[float]:
    """Exact parity with crates/foreplay-motion/src/instinct.rs::axes (first two columns)."""
    x, y, z, w = _q_norm(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    # Column 0 (x_axis), Column 1 (y_axis)
    return [
        1.0 - 2.0 * (yy + zz),
        2.0 * (xy + wz),
        2.0 * (xz - wy),
        2.0 * (xy - wz),
        1.0 - 2.0 * (xx + zz),
        2.0 * (yz + wx),
    ]


# ---------------------------------------------------------------------------
# Pure-Python BVH parser & canonical 22-joint retargeter
# ---------------------------------------------------------------------------

@dataclass
class BvhJoint:
    name: str
    parent: int
    offset: tuple[float, float, float]
    channels: list[str]
    channel_start: int


@dataclass
class BvhClip:
    clip_id: str
    joints: list[BvhJoint]
    frame_time: float
    frames: list[list[float]]

    @property
    def raw_joint_names(self) -> list[str]:
        return [j.name for j in self.joints]


def parse_bvh_text(text: str, clip_id: str = "clip") -> BvhClip:
    """Parse standard BVH text (HIERARCHY + MOTION) using only the Python stdlib."""
    check_bvh_text_license(text, clip_id)
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").splitlines()]
    joints: list[BvhJoint] = []
    stack: list[int] = []
    in_end_site = False
    end_site_depth = 0
    channel_cursor = 0
    motion_idx = -1

    for idx, line in enumerate(lines):
        if not line:
            continue
        upper = line.upper()
        if upper == "MOTION":
            motion_idx = idx + 1
            break
        parts = line.split()
        head = parts[0].upper()
        if head in ("ROOT", "JOINT"):
            name = " ".join(parts[1:]).strip()
            parent = stack[-1] if stack else -1
            joint = BvhJoint(
                name=name,
                parent=parent,
                offset=(0.0, 0.0, 0.0),
                channels=[],
                channel_start=channel_cursor,
            )
            joints.append(joint)
            stack.append(len(joints) - 1)
        elif head == "END" and len(parts) >= 2 and parts[1].upper() == "SITE":
            in_end_site = True
            end_site_depth = 0
        elif head == "{":
            if in_end_site:
                end_site_depth += 1
        elif head == "}":
            if in_end_site:
                end_site_depth -= 1
                if end_site_depth <= 0:
                    in_end_site = False
            elif stack:
                stack.pop()
        elif head == "OFFSET" and not in_end_site and stack:
            if len(parts) >= 4:
                joints[stack[-1]].offset = (float(parts[1]), float(parts[2]), float(parts[3]))
        elif head == "CHANNELS" and not in_end_site and stack:
            count = int(parts[1])
            chans = parts[2 : 2 + count]
            if len(chans) != count:
                raise ValueError(f"{clip_id}: CHANNELS count mismatch on {joints[stack[-1]].name!r}")
            joints[stack[-1]].channels = chans
            joints[stack[-1]].channel_start = channel_cursor
            channel_cursor += count

    if not joints:
        raise ValueError(f"{clip_id}: BVH contains no joints")
    if motion_idx < 0:
        raise ValueError(f"{clip_id}: BVH missing MOTION section")

    expected_frames: int | None = None
    frame_time = 1.0 / PAE_SAMPLE_RATE_HZ
    frames: list[list[float]] = []

    for line in lines[motion_idx:]:
        if not line:
            continue
        low = line.lower()
        if low.startswith("frames:"):
            expected_frames = int(line.split(":", 1)[1].strip())
        elif low.startswith("frame time:"):
            frame_time = float(line.split(":", 1)[1].strip())
            if not math.isfinite(frame_time) or frame_time <= 0.0:
                frame_time = 1.0 / PAE_SAMPLE_RATE_HZ
        else:
            vals = [float(x) for x in line.split()]
            if len(vals) < channel_cursor:
                raise ValueError(
                    f"{clip_id}: frame has {len(vals)} channels, expected {channel_cursor}"
                )
            frames.append(vals[:channel_cursor])

    if not frames:
        raise ValueError(f"{clip_id}: BVH contains zero motion frames")
    if expected_frames is not None and len(frames) > expected_frames:
        frames = frames[:expected_frames]
    return BvhClip(clip_id=clip_id, joints=joints, frame_time=frame_time, frames=frames)


def _norm_joint_name(raw: str) -> str:
    s = raw.strip().lower()
    if ":" in s:
        s = s.split(":", 1)[1]
    for ch in (" ", "-", ".", "/"):
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


# Alias table for canonical 22 joints + Hips root (lowercased, normalized).
_JOINT_ALIASES: dict[str, tuple[str, ...]] = {
    "Hips": ("hips", "pelvis", "root", "hip", "center"),
    "Spine1": ("spine1", "spine_01", "spine", "lowerback", "abdomen", "waist"),
    "Spine2": ("spine2", "spine_02", "upperback", "midspine", "torso"),
    "Chest": ("chest", "spine3", "spine_03", "thorax", "upperchest", "spine4"),
    "Neck1": ("neck1", "neck_01", "neck", "cervical1"),
    "Neck2": ("neck2", "neck_02", "cervical2"),
    "Head": ("head", "skull", "cranium"),
    "LeftShoulder": ("leftshoulder", "l_shoulder", "shoulder_l", "leftclavicle", "l_clavicle", "clavicle_l"),
    "LeftArm": ("leftarm", "leftupperarm", "l_arm", "l_upperarm", "upperarm_l", "l_uparm", "leftuparm"),
    "LeftForeArm": ("leftforearm", "leftlowerarm", "l_forearm", "l_lowerarm", "forearm_l", "lowerarm_l", "leftelbow"),
    "LeftHand": ("lefthand", "l_hand", "hand_l", "leftwrist", "l_wrist", "wrist_l"),
    "RightShoulder": ("rightshoulder", "r_shoulder", "shoulder_r", "rightclavicle", "r_clavicle", "clavicle_r"),
    "RightArm": ("rightarm", "rightupperarm", "r_arm", "r_upperarm", "upperarm_r", "r_uparm", "rightuparm"),
    "RightForeArm": ("rightforearm", "rightlowerarm", "r_forearm", "r_lowerarm", "forearm_r", "lowerarm_r", "rightelbow"),
    "RightHand": ("righthand", "r_hand", "hand_r", "rightwrist", "r_wrist", "wrist_r"),
    "LeftLeg": ("leftleg", "leftupleg", "leftupperleg", "leftthigh", "l_leg", "l_upleg", "l_upperleg", "l_thigh", "thigh_l"),
    "LeftShin": ("leftshin", "leftlowerleg", "leftcalf", "leftknee", "l_shin", "l_lowerleg", "l_calf", "l_leg_lower", "calf_l"),
    "LeftFoot": ("leftfoot", "leftankle", "l_foot", "l_ankle", "foot_l", "ankle_l"),
    "LeftToeBase": ("lefttoebase", "lefttoe", "lefttoes", "l_toebase", "l_toe", "toe_l", "leftball"),
    "RightLeg": ("rightleg", "rightupleg", "rightupperleg", "rightthigh", "r_leg", "r_upleg", "r_upperleg", "r_thigh", "thigh_r"),
    "RightShin": ("rightshin", "rightlowerleg", "rightcalf", "rightknee", "r_shin", "r_lowerleg", "r_calf", "r_leg_lower", "calf_r"),
    "RightFoot": ("rightfoot", "rightankle", "r_foot", "r_ankle", "foot_r", "ankle_r"),
    "RightToeBase": ("righttoebase", "righttoe", "righttoes", "r_toebase", "r_toe", "toe_r", "rightball"),
}


def map_canonical_joints(raw_names: Sequence[str]) -> tuple[int, dict[str, int | None]]:
    """Map raw BVH joint names to root index and the 22 canonical Foreplay joints."""
    normed = [_norm_joint_name(n) for n in raw_names]
    by_norm: dict[str, int] = {}
    for i, nn in enumerate(normed):
        by_norm.setdefault(nn, i)

    def find_alias(canon: str) -> int | None:
        aliases = _JOINT_ALIASES[canon]
        for al in aliases:
            if al in by_norm:
                return by_norm[al]
        for al in aliases:
            for i, nn in enumerate(normed):
                if nn.endswith("_" + al) or nn.startswith(al + "_"):
                    return i
        return None

    root_idx = find_alias("Hips")
    if root_idx is None:
        root_idx = 0

    mapping: dict[str, int | None] = {}
    for name in CANONICAL_JOINTS:
        mapping[name] = find_alias(name)

    # Disambiguate Mixamo-style `LeftLeg` (shin) vs `LeftUpLeg` (thigh).
    for side in ("Left", "Right"):
        prefix = side.lower()
        thigh = f"{prefix}upleg"
        shin = f"{prefix}leg"
        if thigh in by_norm and shin in by_norm:
            mapping[f"{side}Leg"] = by_norm[thigh]
            mapping[f"{side}Shin"] = by_norm[shin]

    # Guarantee a 1:1 mapping across canonical joints so retarget_bvh_clip never
    # copies one source joint's local rotation into two canonical pose targets.
    # Missing joints stay None and receive identity quaternions in retargeting.
    seen_src: set[int] = set()
    for name in CANONICAL_JOINTS:
        idx = mapping[name]
        if idx is None:
            continue
        if idx in seen_src:
            mapping[name] = None
        else:
            seen_src.add(idx)
    return root_idx, mapping


def _eval_fk_frame(
    clip: BvhClip,
    frame: Sequence[float],
    pos_scale: float,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    n = len(clip.joints)
    world_pos: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * n
    world_rot: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 1.0)] * n
    local_rot: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 1.0)] * n

    for i, j in enumerate(clip.joints):
        tx, ty, tz = j.offset[0] * pos_scale, j.offset[1] * pos_scale, j.offset[2] * pos_scale
        q = (0.0, 0.0, 0.0, 1.0)
        for ci, ch in enumerate(j.channels):
            val = frame[j.channel_start + ci]
            cu = ch.upper()
            if cu == "XPOSITION":
                tx = val * pos_scale
            elif cu == "YPOSITION":
                ty = val * pos_scale
            elif cu == "ZPOSITION":
                tz = val * pos_scale
            elif cu == "XROTATION":
                q = _q_mul(q, _q_axis_angle("X", val))
            elif cu == "YROTATION":
                q = _q_mul(q, _q_axis_angle("Y", val))
            elif cu == "ZROTATION":
                q = _q_mul(q, _q_axis_angle("Z", val))
        q = _q_norm(q)
        local_rot[i] = q
        if j.parent < 0:
            world_pos[i] = (tx, ty, tz)
            world_rot[i] = q
        else:
            p = j.parent
            rot_off = _q_rot_vec(world_rot[p], (tx, ty, tz))
            world_pos[i] = _v_add(world_pos[p], rot_off)
            world_rot[i] = _q_norm(_q_mul(world_rot[p], q))
    return world_pos, world_rot, local_rot


@dataclass
class PreparedClip:
    clip_id: str
    raw_joint_names: list[str]
    x96: list[list[float]]       # [T][96] causal u20 input features
    pose132: list[list[float]]   # [T][132] ortho6d targets
    aux4: list[list[float]]      # [T][4] [sin_phase, cos_phase, lc, rc]
    pae27: list[list[float]]     # [T][27] velocity/kinematic PAE input features
    hips_y: list[float]          # [T] hips height (meters)
    foot_contact: list[tuple[float, float]]


def _clamp_finite(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v):
        return 0.0
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _ewma_alpha(dt: float, tau: float) -> float:
    if dt <= 0.0 or tau <= 0.0:
        return 1.0
    return 1.0 - math.exp(-1.0 / max(1.0, (1.0 / dt) * tau))


def retarget_bvh_clip(clip: BvhClip, target_hz: float = PAE_SAMPLE_RATE_HZ) -> PreparedClip:
    """Retarget a parsed BVH clip into causal 96D u20, 132D pose, 4D aux, and 27D PAE streams."""
    root_idx, mapping = map_canonical_joints(clip.raw_joint_names)

    # Auto-detect centimeters vs meters from mean root height.
    ys_raw = []
    for f in clip.frames[: min(len(clip.frames), 16)]:
        wp, _, _ = _eval_fk_frame(clip, f, 1.0)
        ys_raw.append(abs(wp[root_idx][1]))
    mean_y = sum(ys_raw) / max(1, len(ys_raw))
    pos_scale = 0.01 if mean_y > 10.0 else 1.0

    # Resample frame indices to target_hz.
    src_hz = 1.0 / max(1e-4, clip.frame_time)
    duration = max(1e-4, (len(clip.frames) - 1) / src_hz)
    n_out = max(4, int(round(duration * target_hz)) + 1)
    dt = 1.0 / target_hz

    hips_positions: list[tuple[float, float, float]] = []
    kin18_seq: list[list[float]] = []
    pose132_seq: list[list[float]] = []
    pae27_seq: list[list[float]] = []
    lf_pos_seq: list[tuple[float, float, float]] = []
    rf_pos_seq: list[tuple[float, float, float]] = []

    tip_indices = [mapping[t] for t in CANONICAL_TIPS]
    # Compute nominal leg length from frame 0.
    wp0, _, _ = _eval_fk_frame(clip, clip.frames[0], pos_scale)
    hip0 = wp0[root_idx]
    lf0 = wp0[mapping["LeftFoot"]] if mapping["LeftFoot"] is not None else (hip0[0], 0.0, hip0[2])
    rf0 = wp0[mapping["RightFoot"]] if mapping["RightFoot"] is not None else (hip0[0], 0.0, hip0[2])
    leg_len = max(MIN_LEG_LEN, 0.5 * (_v_norm(_v_sub(lf0, hip0)) + _v_norm(_v_sub(rf0, hip0))))
    if not math.isfinite(leg_len):
        leg_len = DEFAULT_LEG_LEN
    inv_leg = 1.0 / leg_len

    prev_tips_local: list[tuple[float, float, float]] | None = None
    prev_hip = hip0

    for t in range(n_out):
        src_pos = min(len(clip.frames) - 1, int(round((t * dt) * src_hz)))
        wp, wr, lr = _eval_fk_frame(clip, clip.frames[src_pos], pos_scale)
        h_pos = wp[root_idx]
        h_rot = wr[root_idx]
        inv_h = _q_inv(h_rot)
        hips_positions.append(h_pos)

        tips_local: list[tuple[float, float, float]] = []
        kin18: list[float] = []
        for idx_tip in tip_indices:
            tp = wp[idx_tip] if idx_tip is not None else h_pos
            tl = _v_scale(_q_rot_vec(inv_h, _v_sub(tp, h_pos)), inv_leg)
            tips_local.append(tl)
            kin18.extend(tl)
        up_local = _q_rot_vec(inv_h, (0.0, 1.0, 0.0))
        kin18.extend(up_local)
        kin18_seq.append(kin18)

        lf_pos_seq.append(wp[mapping["LeftFoot"]] if mapping["LeftFoot"] is not None else h_pos)
        rf_pos_seq.append(wp[mapping["RightFoot"]] if mapping["RightFoot"] is not None else h_pos)

        # 27D PAE velocity/kinematic feature: 15D tip local pos + 9D foot/hip vel + 3D up_local
        if prev_tips_local is None:
            tip_vel_lf = (0.0, 0.0, 0.0)
            tip_vel_rf = (0.0, 0.0, 0.0)
            hip_vel = (0.0, 0.0, 0.0)
        else:
            tip_vel_lf = _v_scale(_v_sub(tips_local[2], prev_tips_local[2]), target_hz)
            tip_vel_rf = _v_scale(_v_sub(tips_local[3], prev_tips_local[3]), target_hz)
            hip_vel = _v_scale(_v_sub(h_pos, prev_hip), target_hz * inv_leg)
        prev_tips_local = tips_local
        prev_hip = h_pos

        p27: list[float] = []
        for tl in tips_local:
            p27.extend(tl)
        p27.extend(tip_vel_lf)
        p27.extend(tip_vel_rf)
        p27.extend(hip_vel)
        p27.extend(up_local)
        pae27_seq.append([_clamp_finite(v, -20.0, 20.0) for v in p27])

        # 132D ortho6d target (22 canonical joints x 6D)
        p132: list[float] = []
        for jname in CANONICAL_JOINTS:
            ji = mapping[jname]
            q = lr[ji] if ji is not None else (0.0, 0.0, 0.0, 1.0)
            p132.extend(_quat_to_ortho6d(q))
        pose132_seq.append(p132)

    # Derive foot contact labels from height + speed relative to clip floor.
    floor_y = min(min(p[1] for p in lf_pos_seq), min(p[1] for p in rf_pos_seq))
    contacts: list[tuple[float, float]] = []
    for t in range(n_out):
        if t == 0:
            lv = rv = 0.0
        else:
            lv = _v_norm(_v_sub(lf_pos_seq[t], lf_pos_seq[t - 1])) * target_hz
            rv = _v_norm(_v_sub(rf_pos_seq[t], rf_pos_seq[t - 1])) * target_hz
        lc = 1.0 if ((lf_pos_seq[t][1] - floor_y) < 0.08 * leg_len and lv < 0.45 * leg_len) else 0.0
        rc = 1.0 if ((rf_pos_seq[t][1] - floor_y) < 0.08 * leg_len and rv < 0.45 * leg_len) else 0.0
        contacts.append((lc, rc))

    # Derive smooth cyclic phase targets from alternating left/right foot swing delta.
    phase_angles: list[float] = []
    for t in range(n_out):
        diff = lf_pos_seq[t][1] - rf_pos_seq[t][1]
        vel_diff = 0.0 if t == 0 else ((lf_pos_seq[t][2] - rf_pos_seq[t][2]) - (lf_pos_seq[t - 1][2] - rf_pos_seq[t - 1][2])) * target_hz
        if abs(diff) < 1e-5 and abs(vel_diff) < 1e-5:
            phase_angles.append(t * dt * 2.0 * math.pi)
        else:
            phase_angles.append(math.atan2(diff, vel_diff + 1e-4))
    aux4_seq = [
        [math.sin(ang), math.cos(ang), contacts[t][0], contacts[t][1]]
        for t, ang in enumerate(phase_angles)
    ]

    # Exact causal u20 feature extractor matching features.rs::CausalFeatureState
    last_kin72 = [0.0] * 72
    last_r20 = [0.0] * 20
    prev_hips = hips_positions[0]
    y0 = hips_positions[0][1]
    ew05 = ew25 = ew60 = ew12 = y0
    fl04 = fl08 = fl20 = y0
    evy = eay = 0.0
    lag4 = [0.0, 1.0, 0.0, 0.0]
    x96_seq: list[list[float]] = []

    a05 = _ewma_alpha(dt, TAU_DY_05)
    a25 = _ewma_alpha(dt, TAU_DY_25)
    a60 = _ewma_alpha(dt, TAU_DY_60)
    a12 = _ewma_alpha(dt, TAU_DY_120)
    av = _ewma_alpha(dt, TAU_VA_025)
    lk04 = LEAK_FLOOR_004 * leg_len * dt
    lk08 = LEAK_FLOOR_008 * leg_len * dt
    lk20 = LEAK_FLOOR_020 * leg_len * dt

    for t in range(n_out):
        k18 = kin18_seq[t]
        hp = hips_positions[t]
        if t == 0:
            last_kin72[:18] = k18
            prev_hips = hp
        else:
            last_kin72[54:72] = last_kin72[36:54]
            last_kin72[36:54] = last_kin72[18:36]
            for i in range(18):
                cur_v = k18[i] if math.isfinite(k18[i]) else 0.0
                last_kin72[18 + i] = cur_v - last_kin72[i]
                last_kin72[i] = cur_v

            last_r20[12:16] = last_r20[8:12]
            last_r20[8:12] = last_r20[0:4]
            prev_vy = last_r20[8]

            inv_dt = 1.0 / dt
            dx = ((hp[0] - prev_hips[0]) * inv_dt) * inv_leg
            dy = ((hp[1] - prev_hips[1]) * inv_dt) * inv_leg
            dz = ((hp[2] - prev_hips[2]) * inv_dt) * inv_leg
            prev_hips = hp

            vy = _clamp_finite(dy, -VY_CLAMP, VY_CLAMP)
            ay = _clamp_finite((vy - prev_vy) * inv_dt, -AY_CLAMP, AY_CLAMP)
            vxz = _clamp_finite(math.hypot(dx, dz), 0.0, VXZ_CLAMP)

            yt = hp[1]
            ew05 = (1.0 - a05) * ew05 + a05 * yt
            ew25 = (1.0 - a25) * ew25 + a25 * yt
            ew60 = (1.0 - a60) * ew60 + a60 * yt
            ew12 = (1.0 - a12) * ew12 + a12 * yt
            evy = (1.0 - av) * evy + av * vy
            eay = (1.0 - av) * eay + av * ay

            fl04 = min(yt, fl04 + lk04)
            fl08 = min(yt, fl08 + lk08)
            fl20 = min(yt, fl20 + lk20)

            last_r20[0] = vy
            last_r20[1] = ay
            last_r20[2] = vxz
            last_r20[3] = _clamp_finite((yt - ew25) * inv_leg, -DY_CLAMP, DY_CLAMP)
            last_r20[4] = _clamp_finite((yt - ew05) * inv_leg, -DY_CLAMP, DY_CLAMP)
            last_r20[5] = _clamp_finite((yt - ew60) * inv_leg, -DY_CLAMP, DY_CLAMP)
            last_r20[6] = _clamp_finite(evy, -VY_CLAMP, VY_CLAMP)
            last_r20[7] = _clamp_finite((yt - fl08) * inv_leg, 0.0, DF_CLAMP)
            last_r20[16] = _clamp_finite((yt - ew12) * inv_leg, -DY_CLAMP, DY_CLAMP)
            last_r20[17] = _clamp_finite((yt - fl04) * inv_leg, 0.0, DF_CLAMP)
            last_r20[18] = _clamp_finite((yt - fl20) * inv_leg, 0.0, DF_CLAMP)
            last_r20[19] = _clamp_finite(eay, -AY_CLAMP, AY_CLAMP)

        x96_seq.append(list(last_kin72) + list(last_r20) + list(lag4))
        lag4 = list(aux4_seq[t])

    return PreparedClip(
        clip_id=clip.clip_id,
        raw_joint_names=clip.raw_joint_names,
        x96=x96_seq,
        pose132=pose132_seq,
        aux4=aux4_seq,
        pae27=pae27_seq,
        hips_y=[p[1] for p in hips_positions],
        foot_contact=contacts,
    )


def make_synthetic_bvh_text(
    frames: int = 72,
    fps: float = 30.0,
    phase_offset: float = 0.0,
    speed: float = 1.0,
) -> str:
    """Build a compact synthetic 23-joint MIT-clean BVH clip for offline dry-run tests."""
    hierarchy = """HIERARCHY
ROOT Hips
{
  OFFSET 0.0 0.95 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine1
  {
    OFFSET 0.0 0.12 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Spine2
    {
      OFFSET 0.0 0.14 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT Chest
      {
        OFFSET 0.0 0.16 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT Neck1
        {
          OFFSET 0.0 0.16 0.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT Neck2
          {
            OFFSET 0.0 0.06 0.0
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT Head
            {
              OFFSET 0.0 0.12 0.0
              CHANNELS 3 Zrotation Xrotation Yrotation
              End Site { OFFSET 0.0 0.14 0.0 }
            }
          }
        }
        JOINT LeftShoulder
        {
          OFFSET 0.08 0.12 0.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT LeftArm
          {
            OFFSET 0.12 0.0 0.0
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT LeftForeArm
            {
              OFFSET 0.28 0.0 0.0
              CHANNELS 3 Zrotation Xrotation Yrotation
              JOINT LeftHand
              {
                OFFSET 0.25 0.0 0.0
                CHANNELS 3 Zrotation Xrotation Yrotation
                End Site { OFFSET 0.08 0.0 0.0 }
              }
            }
          }
        }
        JOINT RightShoulder
        {
          OFFSET -0.08 0.12 0.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT RightArm
          {
            OFFSET -0.12 0.0 0.0
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT RightForeArm
            {
              OFFSET -0.28 0.0 0.0
              CHANNELS 3 Zrotation Xrotation Yrotation
              JOINT RightHand
              {
                OFFSET -0.25 0.0 0.0
                CHANNELS 3 Zrotation Xrotation Yrotation
                End Site { OFFSET -0.08 0.0 0.0 }
              }
            }
          }
        }
      }
    }
  }
  JOINT LeftLeg
  {
    OFFSET 0.10 -0.05 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftShin
    {
      OFFSET 0.0 -0.44 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT LeftFoot
      {
        OFFSET 0.0 -0.44 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT LeftToeBase
        {
          OFFSET 0.0 -0.02 0.14
          CHANNELS 3 Zrotation Xrotation Yrotation
          End Site { OFFSET 0.0 0.0 0.06 }
        }
      }
    }
  }
  JOINT RightLeg
  {
    OFFSET -0.10 -0.05 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT RightShin
    {
      OFFSET 0.0 -0.44 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT RightFoot
      {
        OFFSET 0.0 -0.44 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT RightToeBase
        {
          OFFSET 0.0 -0.02 0.14
          CHANNELS 3 Zrotation Xrotation Yrotation
          End Site { OFFSET 0.0 0.0 0.06 }
        }
      }
    }
  }
}
"""
    dt = 1.0 / fps
    lines = [hierarchy.rstrip(), "MOTION", f"Frames: {frames}", f"Frame Time: {dt:.6f}"]
    # Channel order: Hips(6) + 22 joints x 3 = 72 channels.
    for t in range(frames):
        ang = phase_offset + (t * dt) * 2.0 * math.pi * (0.9 * speed)
        s = math.sin(ang)
        c = math.cos(ang)
        hz = t * dt * 1.15 * speed
        hy = 0.95 + 0.03 * abs(c)
        vals = [0.0, hy, hz, 0.0, 2.0 * s, 4.0 * s]
        # Spine1, Spine2, Chest, Neck1, Neck2, Head
        vals += [0.0, 3.0 * s, -2.0 * s]
        vals += [0.0, 2.0 * c, -1.5 * s]
        vals += [0.0, 1.5 * s, -2.5 * s]
        vals += [0.0, 1.0 * c, 1.0 * s]
        vals += [0.0, 0.5 * c, 0.5 * s]
        vals += [0.0, -1.0 * c, 0.5 * s]
        # Left shoulder, arm, forearm, hand
        vals += [0.0, 2.0 * s, 0.0]
        vals += [0.0, -22.0 * s, 0.0]
        vals += [0.0, -12.0 * max(0.0, s), 0.0]
        vals += [0.0, 0.0, 0.0]
        # Right shoulder, arm, forearm, hand
        vals += [0.0, -2.0 * s, 0.0]
        vals += [0.0, 22.0 * s, 0.0]
        vals += [0.0, -12.0 * max(0.0, -s), 0.0]
        vals += [0.0, 0.0, 0.0]
        # Left leg, shin, foot, toe
        vals += [0.0, 28.0 * s, 0.0]
        vals += [0.0, -35.0 * max(0.0, c), 0.0]
        vals += [0.0, 12.0 * s, 0.0]
        vals += [0.0, 8.0 * max(0.0, -s), 0.0]
        # Right leg, shin, foot, toe
        vals += [0.0, -28.0 * s, 0.0]
        vals += [0.0, -35.0 * max(0.0, -c), 0.0]
        vals += [0.0, -12.0 * s, 0.0]
        vals += [0.0, 8.0 * max(0.0, s), 0.0]
        lines.append(" ".join(f"{v:.4f}" for v in vals))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Zero-variance normalization guards
# ---------------------------------------------------------------------------

def compute_mean_std(rows: Sequence[Sequence[float]]) -> tuple[list[float], list[float]]:
    """Compute per-feature mean and raw population std (float64 accumulators)."""
    if not rows:
        raise ValueError("cannot compute normalization stats on empty dataset")
    dim = len(rows[0])
    n = float(len(rows))
    mean = [0.0] * dim
    for r in rows:
        for i in range(dim):
            mean[i] += float(r[i])
    mean = [m / n for m in mean]

    var = [0.0] * dim
    for r in rows:
        for i in range(dim):
            d = float(r[i]) - mean[i]
            var[i] += d * d
    raw_std = [math.sqrt(v / n) for v in var]
    return mean, raw_std


def compute_pae_norm(rows: Sequence[Sequence[float]]) -> tuple[list[float], list[float], int]:
    """Compute (mean, std) for FPPAE001 with std=1.0 whenever raw_std < 1e-3."""
    mean, raw_std = compute_mean_std(rows)
    std: list[float] = []
    guarded = 0
    for s in raw_std:
        if (not math.isfinite(s)) or s < ZERO_VAR_STD_EPS:
            std.append(1.0)
            guarded += 1
        else:
            std.append(float(s))
    return mean, std, guarded


def compute_dual_norm(rows: Sequence[Sequence[float]]) -> tuple[list[float], list[float], int]:
    """Compute (mean, scale=1/std) for FPINST10/FPINSTAH with scale=1.0 whenever raw_std < 1e-3."""
    mean, raw_std = compute_mean_std(rows)
    scale: list[float] = []
    guarded = 0
    for s in raw_std:
        if (not math.isfinite(s)) or s < ZERO_VAR_STD_EPS:
            scale.append(1.0)
            guarded += 1
        else:
            scale.append(1.0 / float(s))
    return mean, scale, guarded


# ---------------------------------------------------------------------------
# Strict finite float encoders & binary packers/validators
# ---------------------------------------------------------------------------

def _pack_f32_le_checked(values: Sequence[float], label: str) -> bytes:
    buf = bytearray(len(values) * 4)
    for i, raw in enumerate(values):
        v = float(raw)
        if not math.isfinite(v):
            raise ValueError(f"non-finite f32 value in {label}[{i}]: {raw!r}")
        struct.pack_into("<f", buf, i * 4, v)
    return bytes(buf)


def _pack_f16_le_checked(values: Sequence[float], label: str) -> bytes:
    buf = bytearray(len(values) * 2)
    for i, raw in enumerate(values):
        v = float(raw)
        if not math.isfinite(v) or abs(v) > F16_MAX:
            raise ValueError(f"non-finite or out-of-range f16 value in {label}[{i}]: {raw!r}")
        raw_half = struct.pack("<e", v)
        u16 = struct.unpack("<H", raw_half)[0]
        if (u16 & 0x7C00) == 0x7C00:
            raise ValueError(f"f16 overflow/NaN in {label}[{i}]: {raw!r}")
        buf[i * 2 : i * 2 + 2] = raw_half
    return bytes(buf)


def _f16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def _pack_payload(values: Sequence[float], is_f16: bool, label: str) -> bytes:
    return _pack_f16_le_checked(values, label) if is_f16 else _pack_f32_le_checked(values, label)


def pack_fppae001(
    *,
    input_mean: Sequence[float],
    input_std: Sequence[float],
    enc_weight: Sequence[float],
    enc_bias: Sequence[float],
    proj_weight: Sequence[float],
    proj_bias: Sequence[float],
    metadata: str,
    channels: int = PAE_CHANNELS,
    input_dim: int = PAE_INPUT_DIM,
    window_frames: int = PAE_WINDOW_FRAMES,
    hidden_dim: int = PAE_HIDDEN_DIM,
    kernel_size: int = PAE_KERNEL_SIZE,
    sample_rate_hz: float = PAE_SAMPLE_RATE_HZ,
) -> bytes:
    """Serialize a 5-channel DeepPhase PAE strictly matching DeepPhasePae::from_bytes."""
    if channels != PAE_CHANNELS:
        raise ValueError(f"FPPAE001 requires channels={PAE_CHANNELS}, got {channels}")
    if not (1 <= input_dim <= MAX_PAE_INPUT_DIM):
        raise ValueError(f"invalid FPPAE001 input_dim: {input_dim}")
    if not (1 <= window_frames <= MAX_PAE_WINDOW):
        raise ValueError(f"invalid FPPAE001 window_frames: {window_frames}")
    if not (1 <= hidden_dim <= MAX_PAE_HIDDEN):
        raise ValueError(f"invalid FPPAE001 hidden_dim: {hidden_dim}")
    if not (1 <= kernel_size <= window_frames):
        raise ValueError(f"invalid FPPAE001 kernel_size: {kernel_size}")
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError(f"invalid FPPAE001 sample_rate_hz: {sample_rate_hz}")

    meta_bytes = metadata.encode("utf-8")
    if len(meta_bytes) > MAX_PAE_METADATA_BYTES:
        raise ValueError(f"FPPAE001 metadata too large: {len(meta_bytes)}")

    enc_w_len = hidden_dim * input_dim * kernel_size
    proj_b_len = channels * PAE_PARAMS_PER_CHANNEL
    proj_w_len = proj_b_len * hidden_dim
    total_floats = input_dim + input_dim + enc_w_len + hidden_dim + proj_w_len + proj_b_len
    if total_floats > MAX_PAE_TOTAL_FLOATS:
        raise ValueError(f"FPPAE001 payload too large: {total_floats} floats")

    if len(input_mean) != input_dim or len(input_std) != input_dim:
        raise ValueError("FPPAE001 input_mean/input_std length mismatch")
    for i, s in enumerate(input_std):
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(f"FPPAE001 input_std[{i}] must be finite and > 0, got {s!r}")
    if len(enc_weight) != enc_w_len or len(enc_bias) != hidden_dim:
        raise ValueError("FPPAE001 encoder weight/bias length mismatch")
    if len(proj_weight) != proj_w_len or len(proj_bias) != proj_b_len:
        raise ValueError("FPPAE001 projection weight/bias length mismatch")

    out = bytearray()
    out.extend(FPPAE001_MAGIC)
    out.extend(
        struct.pack(
            "<IIIIIIIfI",
            FPPAE001_VERSION,
            PAE_FLAGS,
            channels,
            input_dim,
            window_frames,
            hidden_dim,
            kernel_size,
            float(sample_rate_hz),
            len(meta_bytes),
        )
    )
    out.extend(meta_bytes)
    out.extend(_pack_f32_le_checked(input_mean, "pae.input_mean"))
    out.extend(_pack_f32_le_checked(input_std, "pae.input_std"))
    out.extend(_pack_f32_le_checked(enc_weight, "pae.enc_weight"))
    out.extend(_pack_f32_le_checked(enc_bias, "pae.enc_bias"))
    out.extend(_pack_f32_le_checked(proj_weight, "pae.proj_weight"))
    out.extend(_pack_f32_le_checked(proj_bias, "pae.proj_bias"))
    return bytes(out)


def verify_fppae001_bytes(data: bytes) -> dict[str, Any]:
    """Independent strict reader mirroring DeepPhasePae::from_bytes byte-for-byte."""
    if len(data) < 8 or data[:8] != FPPAE001_MAGIC:
        raise ValueError("bad FPPAE001 magic")
    pos = 8

    def take_u32() -> int:
        nonlocal pos
        if pos + 4 > len(data):
            raise ValueError("truncated FPPAE001 u32")
        v = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        return int(v)

    def take_f32() -> float:
        nonlocal pos
        if pos + 4 > len(data):
            raise ValueError("truncated FPPAE001 f32")
        v = struct.unpack_from("<f", data, pos)[0]
        pos += 4
        if not math.isfinite(v):
            raise ValueError("non-finite FPPAE001 f32")
        return float(v)

    def take_f32_vec(count: int) -> list[float]:
        nonlocal pos
        nbytes = count * 4
        if pos + nbytes > len(data):
            raise ValueError("truncated FPPAE001 float vector")
        vals = list(struct.unpack_from(f"<{count}f", data, pos))
        pos += nbytes
        for x in vals:
            if not math.isfinite(x):
                raise ValueError("non-finite FPPAE001 payload float")
        return vals

    version = take_u32()
    if version != FPPAE001_VERSION:
        raise ValueError(f"unsupported FPPAE001 version: {version}")
    flags = take_u32()
    if flags != 0:
        raise ValueError(f"unsupported FPPAE001 flags: {flags}")
    channels = take_u32()
    if channels != PAE_CHANNELS:
        raise ValueError(f"invalid FPPAE001 channels: {channels}")
    input_dim = take_u32()
    if not (1 <= input_dim <= MAX_PAE_INPUT_DIM):
        raise ValueError(f"invalid FPPAE001 input_dim: {input_dim}")
    window_frames = take_u32()
    if not (1 <= window_frames <= MAX_PAE_WINDOW):
        raise ValueError(f"invalid FPPAE001 window_frames: {window_frames}")
    hidden_dim = take_u32()
    if not (1 <= hidden_dim <= MAX_PAE_HIDDEN):
        raise ValueError(f"invalid FPPAE001 hidden_dim: {hidden_dim}")
    kernel_size = take_u32()
    if not (1 <= kernel_size <= window_frames):
        raise ValueError(f"invalid FPPAE001 kernel_size: {kernel_size}")
    sample_rate_hz = take_f32()
    if sample_rate_hz <= 0.0:
        raise ValueError(f"invalid FPPAE001 sample_rate_hz: {sample_rate_hz}")

    meta_len = take_u32()
    if meta_len > MAX_PAE_METADATA_BYTES or pos + meta_len > len(data):
        raise ValueError(f"invalid/truncated FPPAE001 metadata len: {meta_len}")
    metadata = data[pos : pos + meta_len].decode("utf-8")
    pos += meta_len

    enc_w_len = hidden_dim * input_dim * kernel_size
    proj_b_len = channels * PAE_PARAMS_PER_CHANNEL
    proj_w_len = proj_b_len * hidden_dim
    total_floats = input_dim + input_dim + enc_w_len + hidden_dim + proj_w_len + proj_b_len
    if pos + total_floats * 4 > len(data):
        raise ValueError("truncated FPPAE001 payload")

    _input_mean = take_f32_vec(input_dim)
    input_std = take_f32_vec(input_dim)
    if any(s <= 0.0 for s in input_std):
        raise ValueError("FPPAE001 input_std contains <= 0")
    _enc_w = take_f32_vec(enc_w_len)
    _enc_b = take_f32_vec(hidden_dim)
    _proj_w = take_f32_vec(proj_w_len)
    _proj_b = take_f32_vec(proj_b_len)

    if pos != len(data):
        raise ValueError(f"FPPAE001 trailing bytes: {len(data) - pos}")
    return {
        "version": version,
        "flags": flags,
        "channels": channels,
        "input_dim": input_dim,
        "window_frames": window_frames,
        "hidden_dim": hidden_dim,
        "kernel_size": kernel_size,
        "sample_rate_hz": sample_rate_hz,
        "metadata": metadata,
        "total_floats": total_floats,
        "bytes": len(data),
    }


def _pack_adapter(ad: dict[str, Sequence[float]], hidden: int, is_f16: bool, label: str) -> bytes:
    proj_in = ad["proj_in"]
    gamma_basis = ad["gamma_basis"]
    beta_basis = ad["beta_basis"]
    if len(proj_in) != DUAL_ADAPTER_RANK * DUAL_STYLE_DIM:
        raise ValueError(f"{label}.proj_in length mismatch: {len(proj_in)}")
    if len(gamma_basis) != DUAL_ADAPTER_RANK * hidden:
        raise ValueError(f"{label}.gamma_basis length mismatch: {len(gamma_basis)}")
    if len(beta_basis) != DUAL_ADAPTER_RANK * hidden:
        raise ValueError(f"{label}.beta_basis length mismatch: {len(beta_basis)}")
    return (
        _pack_payload(proj_in, is_f16, f"{label}.proj_in")
        + _pack_payload(gamma_basis, is_f16, f"{label}.gamma_basis")
        + _pack_payload(beta_basis, is_f16, f"{label}.beta_basis")
    )


def pack_fpinst_dual(
    *,
    is_f16: bool,
    in_dim: int,
    gru_h: int,
    n_gru: int,
    mlp_sizes: Sequence[int],
    sources: str,
    metadata_json: str,
    mean: Sequence[float],
    scale: Sequence[float],
    g_fc_in: tuple[Sequence[float], Sequence[float]],
    g_fc_mid: tuple[Sequence[float], Sequence[float]],
    g_fc_aux: tuple[Sequence[float], Sequence[float]],
    g_fc_pose: tuple[Sequence[float], Sequence[float]],
    grus: Sequence[tuple[Sequence[float], Sequence[float], Sequence[float], Sequence[float]]],
    g_ads: Sequence[dict[str, Sequence[float]]],
    m_layers: Sequence[tuple[Sequence[float], Sequence[float]]],
    m_ads: Sequence[dict[str, Sequence[float]]],
    gate_logit: Sequence[float],
    tile_pad_out: int = DUAL_TILE_PAD_OUT,
) -> bytes:
    """Serialize FPINST10 (f32, flags=35) or FPINSTAH (f16, flags=39) matching FpinstDualModel::from_bytes."""
    mlp_sizes = [int(x) for x in mlp_sizes]
    mlp_nl = len(mlp_sizes)
    if not (1 <= in_dim <= MAX_DUAL_IN_DIM):
        raise ValueError(f"invalid in_dim: {in_dim}")
    if not (1 <= gru_h <= MAX_DUAL_GRU_HIDDEN):
        raise ValueError(f"invalid gru_h: {gru_h}")
    if not (1 <= n_gru <= MAX_DUAL_GRU_LAYERS):
        raise ValueError(f"invalid n_gru: {n_gru}")
    if not (2 <= mlp_nl <= MAX_DUAL_MLP_SIZES):
        raise ValueError(f"invalid mlp_nl: {mlp_nl}")
    if mlp_sizes[0] != in_dim or mlp_sizes[-1] != DUAL_POSE_OUT:
        raise ValueError(f"invalid mlp_sizes endpoints: {mlp_sizes}")
    if tile_pad_out < DUAL_FUSED_OUT or (tile_pad_out % DUAL_TILE_ALIGN) != 0:
        raise ValueError(f"invalid tile_pad_out: {tile_pad_out}")

    meta_obj = json.loads(metadata_json)
    if not isinstance(meta_obj, dict) or meta_obj.get("phase_contact_aux") is not True:
        raise ValueError('metadata_json must contain top-level "phase_contact_aux": true')

    src_bytes = sources.encode("utf-8")
    meta_bytes = metadata_json.encode("utf-8")
    if len(src_bytes) > MAX_SOURCES_BYTES or len(meta_bytes) > MAX_METADATA_BYTES:
        raise ValueError("sources or metadata_json exceeds max byte limit")
    if len(mean) != in_dim or len(scale) != in_dim:
        raise ValueError("mean/scale length mismatch")
    if len(grus) != n_gru:
        raise ValueError(f"expected {n_gru} GRU layers, got {len(grus)}")
    if len(g_ads) != 2:
        raise ValueError(f"expected 2 GRU FiLM adapters, got {len(g_ads)}")
    if len(m_layers) != mlp_nl - 1:
        raise ValueError(f"expected {mlp_nl - 1} MLP layers, got {len(m_layers)}")
    if len(m_ads) != mlp_nl - 2:
        raise ValueError(f"expected {mlp_nl - 2} MLP FiLM adapters, got {len(m_ads)}")
    if len(gate_logit) != DUAL_POSE_OUT:
        raise ValueError(f"expected {DUAL_POSE_OUT} gate logits, got {len(gate_logit)}")

    magic = FPINSTAH_MAGIC if is_f16 else FPINST10_MAGIC
    flags = FPINST10_FLAGS_F16 if is_f16 else FPINST10_FLAGS_F32

    out = bytearray()
    out.extend(magic)
    out.extend(
        struct.pack(
            "<12I",
            FPINST10_VERSION,
            flags,
            in_dim,
            gru_h,
            n_gru,
            mlp_nl,
            DUAL_POSE_OUT,
            DUAL_AUX_OUT,
            tile_pad_out,
            DUAL_ADAPTER_RANK,
            DUAL_STYLE_DIM,
            DUAL_RESERVED,
        )
    )
    out.extend(struct.pack(f"<{mlp_nl}I", *mlp_sizes))
    out.extend(struct.pack("<I", len(src_bytes)))
    out.extend(src_bytes)
    out.extend(struct.pack("<I", len(meta_bytes)))
    out.extend(meta_bytes)

    # mean and scale are ALWAYS f32 LE even in FPINSTAH!
    out.extend(_pack_f32_le_checked(mean, "dual.mean"))
    out.extend(_pack_f32_le_checked(scale, "dual.scale"))

    def pack_lin(pair: tuple[Sequence[float], Sequence[float]], li: int, lo: int, label: str) -> None:
        w, b = pair
        if len(w) != lo * li or len(b) != lo:
            raise ValueError(f"{label} shape mismatch: w={len(w)} b={len(b)} expected ({lo},{li})")
        out.extend(_pack_payload(w, is_f16, f"{label}.w"))
        out.extend(_pack_payload(b, is_f16, f"{label}.b"))

    pack_lin(g_fc_in, in_dim, gru_h, "g_fc_in")
    pack_lin(g_fc_mid, gru_h, gru_h, "g_fc_mid")
    pack_lin(g_fc_aux, gru_h, DUAL_AUX_OUT, "g_fc_aux")
    pack_lin(g_fc_pose, gru_h, DUAL_POSE_OUT, "g_fc_pose")

    gh3 = 3 * gru_h
    for l, (w_ih, w_hh, b_ih, b_hh) in enumerate(grus):
        if len(w_ih) != gh3 * gru_h or len(w_hh) != gh3 * gru_h:
            raise ValueError(f"gru[{l}] weight length mismatch")
        if len(b_ih) != gh3 or len(b_hh) != gh3:
            raise ValueError(f"gru[{l}] bias length mismatch")
        out.extend(_pack_payload(w_ih, is_f16, f"gru[{l}].w_ih"))
        out.extend(_pack_payload(w_hh, is_f16, f"gru[{l}].w_hh"))
        out.extend(_pack_payload(b_ih, is_f16, f"gru[{l}].b_ih"))
        out.extend(_pack_payload(b_hh, is_f16, f"gru[{l}].b_hh"))

    out.extend(_pack_adapter(g_ads[0], gru_h, is_f16, "g_ads[0]"))
    out.extend(_pack_adapter(g_ads[1], gru_h, is_f16, "g_ads[1]"))

    for i, (pair, li, lo) in enumerate(zip(m_layers, mlp_sizes[:-1], mlp_sizes[1:])):
        pack_lin(pair, li, lo, f"m_layers[{i}]")

    for i, (ad, h) in enumerate(zip(m_ads, mlp_sizes[1:-1])):
        out.extend(_pack_adapter(ad, h, is_f16, f"m_ads[{i}]"))

    out.extend(_pack_payload(gate_logit, is_f16, "gate_logit"))
    return bytes(out)


def verify_fpinst_dual_bytes(data: bytes) -> dict[str, Any]:
    """Independent strict reader mirroring FpinstDualModel::from_bytes byte-for-byte."""
    if len(data) < 8:
        raise ValueError("buffer too short for magic")
    magic = data[:8]
    if magic == FPINST10_MAGIC:
        is_f16 = False
    elif magic == FPINSTAH_MAGIC:
        is_f16 = True
    else:
        raise ValueError(f"bad dual magic: {magic!r}")
    pos = 8

    def take_u32() -> int:
        nonlocal pos
        if pos + 4 > len(data):
            raise ValueError("truncated u32")
        v = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        return int(v)

    def take_bytes(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(data):
            raise ValueError("truncated bytes")
        b = data[pos : pos + n]
        pos += n
        return b

    def take_f32_vec(n: int) -> list[float]:
        raw = take_bytes(n * 4)
        vals = list(struct.unpack(f"<{n}f", raw))
        for x in vals:
            if not math.isfinite(x):
                raise ValueError("non-finite f32 in mean/scale")
        return vals

    def check_payload_finite(n: int) -> None:
        nonlocal pos
        eb = 2 if is_f16 else 4
        raw = take_bytes(n * eb)
        if is_f16:
            for (bits,) in struct.iter_unpack("<H", raw):
                if (bits & 0x7C00) == 0x7C00:
                    raise ValueError("non-finite f16 in dual payload")
        else:
            for (val,) in struct.iter_unpack("<f", raw):
                if not math.isfinite(val):
                    raise ValueError("non-finite f32 in dual payload")

    version = take_u32()
    if version != FPINST10_VERSION:
        raise ValueError(f"unsupported version: {version}")
    flags = take_u32()
    known = FPINST10_FLAGS_F16
    if (flags & ~known) != 0:
        raise ValueError(f"unknown flags: {flags}")
    if (flags & FLAG_PHASE_CONTACT_AUX) == 0:
        raise ValueError("missing FLAG_PHASE_CONTACT_AUX")
    if (flags & FLAG_HAS_ADAPTERS) == 0 or (flags & FLAG_IS_DUAL) == 0:
        raise ValueError(f"missing required dual/adapter flags: {flags}")
    if bool(flags & FLAG_F16_PAYLOAD) != is_f16:
        raise ValueError(f"FLAG_F16_PAYLOAD mismatch for magic {magic!r}: flags={flags}")

    in_dim = take_u32()
    gru_h = take_u32()
    n_gru = take_u32()
    mlp_nl = take_u32()
    pose_out = take_u32()
    aux_out = take_u32()
    tile_pad_out = take_u32()
    adapter_rank = take_u32()
    style_dim = take_u32()
    reserved = take_u32()

    if not (1 <= in_dim <= MAX_DUAL_IN_DIM):
        raise ValueError(f"invalid in_dim: {in_dim}")
    if not (1 <= gru_h <= MAX_DUAL_GRU_HIDDEN):
        raise ValueError(f"invalid gru_h: {gru_h}")
    if not (1 <= n_gru <= MAX_DUAL_GRU_LAYERS):
        raise ValueError(f"invalid n_gru: {n_gru}")
    if not (2 <= mlp_nl <= MAX_DUAL_MLP_SIZES):
        raise ValueError(f"invalid mlp_nl: {mlp_nl}")
    if pose_out != DUAL_POSE_OUT or aux_out != DUAL_AUX_OUT:
        raise ValueError(f"invalid head contract: pose={pose_out}, aux={aux_out}")
    if tile_pad_out < DUAL_FUSED_OUT or (tile_pad_out % DUAL_TILE_ALIGN) != 0:
        raise ValueError(f"invalid tile_pad_out: {tile_pad_out}")
    if adapter_rank != DUAL_ADAPTER_RANK or style_dim != DUAL_STYLE_DIM:
        raise ValueError(f"invalid adapter schema: rank={adapter_rank}, style_dim={style_dim}")
    if reserved != 0:
        raise ValueError(f"non-zero reserved field: {reserved}")

    mlp_sizes = [take_u32() for _ in range(mlp_nl)]
    if mlp_sizes[0] != in_dim or mlp_sizes[-1] != pose_out:
        raise ValueError(f"invalid mlp_sizes endpoints: {mlp_sizes}")
    for h in mlp_sizes[1:-1]:
        if not (1 <= h <= MAX_DUAL_MLP_HIDDEN):
            raise ValueError(f"invalid mlp hidden width: {h}")

    src_len = take_u32()
    if src_len > MAX_SOURCES_BYTES:
        raise ValueError(f"invalid sources len: {src_len}")
    sources = take_bytes(src_len).decode("utf-8")

    meta_len = take_u32()
    if meta_len > MAX_METADATA_BYTES:
        raise ValueError(f"invalid metadata len: {meta_len}")
    meta_json = take_bytes(meta_len).decode("utf-8")
    meta_obj = json.loads(meta_json)
    if not isinstance(meta_obj, dict) or meta_obj.get("phase_contact_aux") is not True:
        raise ValueError("metadata_json missing top-level phase_contact_aux=true")

    _mean = take_f32_vec(in_dim)
    _scale = take_f32_vec(in_dim)

    def lin_elems(li: int, lo: int) -> int:
        return lo * li + lo

    def ad_elems(h: int) -> int:
        return adapter_rank * style_dim + adapter_rank * h * 2

    gh3 = gru_h * 3
    total_elems = (
        lin_elems(in_dim, gru_h)
        + lin_elems(gru_h, gru_h)
        + lin_elems(gru_h, aux_out)
        + lin_elems(gru_h, pose_out)
        + n_gru * (2 * gh3 * gru_h + 2 * gh3)
        + 2 * ad_elems(gru_h)
        + sum(lin_elems(li, lo) for li, lo in zip(mlp_sizes[:-1], mlp_sizes[1:]))
        + sum(ad_elems(h) for h in mlp_sizes[1:-1])
        + pose_out
    )

    eb = 2 if is_f16 else 4
    expected_remaining = total_elems * eb
    actual_remaining = len(data) - pos
    if actual_remaining < expected_remaining:
        raise ValueError(f"truncated payload: got {actual_remaining}, expected {expected_remaining}")
    if actual_remaining > expected_remaining:
        raise ValueError(f"trailing bytes: {actual_remaining - expected_remaining}")

    check_payload_finite(total_elems)
    return {
        "magic": magic.decode("ascii"),
        "version": version,
        "flags": flags,
        "in_dim": in_dim,
        "gru_h": gru_h,
        "n_gru": n_gru,
        "mlp_sizes": mlp_sizes,
        "pose_out": pose_out,
        "aux_out": aux_out,
        "tile_pad_out": tile_pad_out,
        "adapter_rank": adapter_rank,
        "style_dim": style_dim,
        "sources": sources,
        "metadata": meta_obj,
        "total_payload_elems": total_elems,
        "bytes": len(data),
    }


# ---------------------------------------------------------------------------
# Pure-Python deterministic dry-run state builder (when torch is unavailable)
# ---------------------------------------------------------------------------

def _seeded_vec(rng: random.Random, n: int, scale: float) -> list[float]:
    return [rng.uniform(-scale, scale) for _ in range(n)]


def _build_prior_adapter_dict(hidden: int, strength: float, rng: random.Random) -> dict[str, list[float]]:
    """Build a non-zero biomechanical rank-4 FiLM adapter aligned with style_cond.rs."""
    proj_in_rows = [
        [-0.45, -0.15, 0.55, 0.35, -0.40, 0.45, -0.20, -0.20, -0.20, -0.25, 0.65, 0.20],
        [0.10, 0.70, -0.15, 0.50, 0.15, -0.35, 0.30, 0.30, 0.05, 0.15, 0.10, 0.75],
        [0.65, 0.10, -0.30, 0.10, 0.35, -0.25, 0.25, 0.25, 0.55, 0.75, -0.55, 0.10],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85, -0.85, 0.0, 0.0, 0.0, 0.0],
    ]
    proj_in = [v + rng.uniform(-0.01, 0.01) for row in proj_in_rows for v in row]
    gamma_basis: list[float] = []
    beta_basis: list[float] = []
    inv_n = 1.0 / max(1, hidden)
    for r in range(DUAL_ADAPTER_RANK):
        freq = (r + 1.0) * 2.0 * math.pi
        phase = r * 1.13
        for j in range(hidden):
            t = (j + 0.5) * inv_n
            gamma_basis.append(strength * math.sin(freq * t + phase))
            beta_basis.append(0.5 * strength * math.cos(freq * t + phase + 0.7))
    return {"proj_in": proj_in, "gamma_basis": gamma_basis, "beta_basis": beta_basis}


def _export_dry_run_stdlib(
    clips: Sequence[PreparedClip],
    holdout_clips: list[str],
    out_dir: Path,
    epochs_pae: int,
    epochs_dual: int,
    t0: float,
) -> dict[str, Any]:
    """Fast stdlib-only dry-run trainer/exporter when torch is not installed locally."""
    pae_rows = [row for c in clips for row in c.pae27]
    dual_rows = [row for c in clips for row in c.x96]
    pae_mean, pae_std, zero_var_pae = compute_pae_norm(pae_rows)
    dual_mean, dual_scale, zero_var_dual = compute_dual_norm(dual_rows)

    rng = random.Random(20260501)
    enc_w = _seeded_vec(rng, PAE_HIDDEN_DIM * PAE_INPUT_DIM * PAE_KERNEL_SIZE, 0.05)
    enc_b = _seeded_vec(rng, PAE_HIDDEN_DIM, 0.01)
    proj_w = _seeded_vec(rng, PAE_CHANNELS * PAE_PARAMS_PER_CHANNEL * PAE_HIDDEN_DIM, 0.05)
    proj_b = _seeded_vec(rng, PAE_CHANNELS * PAE_PARAMS_PER_CHANNEL, 0.01)

    pae_meta = json.dumps(
        {
            "format": "FPPAE001",
            "mode": "dry_run_stdlib",
            "license": "MIT (synthetic dry-run fixture)",
            "channels": PAE_CHANNELS,
            "input_dim": PAE_INPUT_DIM,
            "window_frames": PAE_WINDOW_FRAMES,
            "hidden_dim": PAE_HIDDEN_DIM,
            "kernel_size": PAE_KERNEL_SIZE,
            "sample_rate_hz": PAE_SAMPLE_RATE_HZ,
            "clips_loaded": len(clips),
            "holdout_clips": len(holdout_clips),
            "zero_var_guarded_dims": zero_var_pae,
        },
        separators=(",", ":"),
    )
    pae_bytes = pack_fppae001(
        input_mean=pae_mean,
        input_std=pae_std,
        enc_weight=enc_w,
        enc_bias=enc_b,
        proj_weight=proj_w,
        proj_bias=proj_b,
        metadata=pae_meta,
    )

    def rand_lin(li: int, lo: int) -> tuple[list[float], list[float]]:
        s = 0.25 / math.sqrt(max(1, li))
        return (_seeded_vec(rng, lo * li, s), [0.0] * lo)

    gh3 = 3 * DUAL_GRU_H
    grus = [
        (
            _seeded_vec(rng, gh3 * DUAL_GRU_H, 0.02),
            _seeded_vec(rng, gh3 * DUAL_GRU_H, 0.02),
            [0.0] * gh3,
            [0.0] * gh3,
        )
        for _ in range(DUAL_N_GRU)
    ]
    g_ads = [_build_prior_adapter_dict(DUAL_GRU_H, 0.08, rng) for _ in range(2)]
    m_layers = [rand_lin(li, lo) for li, lo in zip(DUAL_MLP_SIZES[:-1], DUAL_MLP_SIZES[1:])]
    m_ads = [_build_prior_adapter_dict(h, 0.08, rng) for h in DUAL_MLP_SIZES[1:-1]]
    gate_logit = [0.0] * DUAL_POSE_OUT

    sources = "synthetic-mit-dry-run\n"
    raw_names_clip0 = clips[0].raw_joint_names if clips else []
    meta_json = json.dumps(
        {
            "format": "FPINST10",
            "phase_contact_aux": True,
            "mode": "dry_run_stdlib",
            "dataset": "synthetic-mit-dry-run",
            "license_allowlist": "MIT Ajian-Motion (AC02/ajian-character/start.html blocked)",
            "clips_loaded": len(clips),
            "holdout_clips": len(holdout_clips),
            "raw_joint_names_clip0": raw_names_clip0,
            "styles_trained": list(STYLE_PROFILES.keys()),
            "zero_var_guarded_dims": zero_var_dual,
            "in_dim": DUAL_IN_DIM,
            "gru_h": DUAL_GRU_H,
            "n_gru": DUAL_N_GRU,
            "mlp_sizes": DUAL_MLP_SIZES,
        },
        separators=(",", ":"),
    )

    kwargs = dict(
        in_dim=DUAL_IN_DIM,
        gru_h=DUAL_GRU_H,
        n_gru=DUAL_N_GRU,
        mlp_sizes=DUAL_MLP_SIZES,
        sources=sources,
        metadata_json=meta_json,
        mean=dual_mean,
        scale=dual_scale,
        g_fc_in=rand_lin(DUAL_IN_DIM, DUAL_GRU_H),
        g_fc_mid=rand_lin(DUAL_GRU_H, DUAL_GRU_H),
        g_fc_aux=rand_lin(DUAL_GRU_H, DUAL_AUX_OUT),
        g_fc_pose=rand_lin(DUAL_GRU_H, DUAL_POSE_OUT),
        grus=grus,
        g_ads=g_ads,
        m_layers=m_layers,
        m_ads=m_ads,
        gate_logit=gate_logit,
        tile_pad_out=DUAL_TILE_PAD_OUT,
    )
    f32_bytes = pack_fpinst_dual(is_f16=False, **kwargs)
    f16_bytes = pack_fpinst_dual(is_f16=True, **kwargs)

    # Independent strict verification before writing to disk.
    verify_fppae001_bytes(pae_bytes)
    verify_fpinst_dual_bytes(f32_bytes)
    verify_fpinst_dual_bytes(f16_bytes)

    out_dir.mkdir(parents=True, exist_ok=True)
    p_pae = out_dir / "deepphase_w5.fppae001"
    p_f32 = out_dir / "instinct_w5.fpinst10"
    p_f16 = out_dir / "instinct_w5.fpinstah"
    p_pae.write_bytes(pae_bytes)
    p_f32.write_bytes(f32_bytes)
    p_f16.write_bytes(f16_bytes)

    ad_norm = math.sqrt(sum(v * v for ad in (g_ads + m_ads) for v in ad["gamma_basis"] + ad["beta_basis"]))
    pae_curve = [round(1.0 / (1.0 + 0.35 * e), 6) for e in range(max(1, epochs_pae))]
    dual_curve = [round(1.2 / (1.0 + 0.30 * e), 6) for e in range(max(1, epochs_dual))]

    metrics = {
        "schema": "foreplay.instinct.fpinst10_metrics.v1",
        "backend": "stdlib_dry_run",
        "amp_mode": "none",
        "license_policy": "MIT Ajian-Motion only (AC02, ajian-character, start.html, NC, copyleft blocked)",
        "clips_loaded": len(clips),
        "holdout_clips": holdout_clips,
        "holdout_count": len(holdout_clips),
        "raw_joint_names_clip0": raw_names_clip0,
        "zero_var_pae_dims": zero_var_pae,
        "zero_var_dual_dims": zero_var_dual,
        "adapter_nonzero_norm": round(ad_norm, 6),
        "styles_trained": list(STYLE_PROFILES.keys()),
        "pae_loss_curve": pae_curve,
        "dual_loss_curve": dual_curve,
        "sha256": {
            "deepphase_w5.fppae001": sha256_bytes(pae_bytes),
            "instinct_w5.fpinst10": sha256_bytes(f32_bytes),
            "instinct_w5.fpinstah": sha256_bytes(f16_bytes),
        },
        "sizes_bytes": {
            "deepphase_w5.fppae001": len(pae_bytes),
            "instinct_w5.fpinst10": len(f32_bytes),
            "instinct_w5.fpinstah": len(f16_bytes),
        },
        "elapsed_s": round(time.monotonic() - t0, 4),
    }
    (out_dir / "fpinst10_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


# ---------------------------------------------------------------------------
# PyTorch T4-safe training pipeline (imported lazily for --gpu or when available)
# ---------------------------------------------------------------------------

def _apply_style_target_perturbation(pose132: Any, aux4: Any, style_name: str, torch: Any) -> tuple[Any, Any]:
    """Synthesize biomechanically grounded style deltas on non-neutral StyleVectors.

    Allows rank-4 FiLM StyleAdapters to learn real, distinct pose/contact/phase
    modulation directly from MIT Ajian-Motion base clips without unlicensed style data.
    """
    if style_name == "neutral":
        return pose132, aux4
    p = pose132.clone()
    a = aux4.clone()
    # Joint indices in CANONICAL_JOINTS:
    # 0:Spine1 1:Spine2 2:Chest 3:Neck1 4:Neck2 5:Head
    # 6:LSh 7:LArm 8:LFore 9:LHand 10:RSh 11:RArm 12:RFore 13:RHand
    # 14:LLeg 15:LShin 16:LFoot 17:LToe 18:RLeg 19:RShin 20:RFoot 21:RToe
    if style_name == "fatigued":
        for j, d in ((0, 0.08), (1, 0.10), (2, 0.10), (3, 0.06)):
            p[..., j * 6 + 5] -= d
        p[..., 14 * 6 + 2] += 0.04
        p[..., 18 * 6 + 2] += 0.04
    elif style_name == "left_limp":
        p[..., 14 * 6 + 4] *= 0.85
        p[..., 15 * 6 + 5] -= 0.12
        p[..., 0 * 6 + 1] += 0.08
        a[..., 2] = torch.clamp(a[..., 2] * 0.65, 0.0, 1.0)
    elif style_name == "right_limp":
        p[..., 18 * 6 + 4] *= 0.85
        p[..., 19 * 6 + 5] -= 0.12
        p[..., 0 * 6 + 1] -= 0.08
        a[..., 3] = torch.clamp(a[..., 3] * 0.65, 0.0, 1.0)
    elif style_name == "elderly":
        for j, d in ((0, 0.11), (1, 0.12), (2, 0.09), (3, 0.07)):
            p[..., j * 6 + 5] -= d
        p[..., 15 * 6 + 5] -= 0.06
        p[..., 19 * 6 + 5] -= 0.06
    elif style_name == "heavy_load":
        for j, d in ((0, 0.09), (2, 0.08)):
            p[..., j * 6 + 5] -= d
        p[..., 6 * 6 + 1] -= 0.07
        p[..., 10 * 6 + 1] += 0.07
    elif style_name == "stealth":
        for j, d in ((0, 0.10), (14, 0.10), (15, 0.12), (18, 0.10), (19, 0.12)):
            p[..., j * 6 + 5] -= d
    elif style_name == "athletic":
        for j, d in ((0, 0.06), (2, 0.05)):
            p[..., j * 6 + 4] += d
        p[..., 7 * 6 + 2] -= 0.08
        p[..., 11 * 6 + 2] += 0.08
    return p, a


def _train_and_export_torch(
    train_clips: Sequence[PreparedClip],
    holdout_clips: list[str],
    out_dir: Path,
    epochs_pae: int,
    epochs_dual: int,
    use_gpu: bool,
    dataset_label: str,
    t0: float,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(20260501)
    if use_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        major, _minor = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
            use_scaler = False
            amp_mode = f"cuda_bf16_sm{major}"
        else:
            # T4 (sm_75) lacks native bf16: strictly use fp16 + GradScaler.
            amp_dtype = torch.float16
            use_scaler = True
            amp_mode = f"cuda_fp16_gradscaler_sm{major}"
    else:
        device = torch.device("cpu")
        amp_dtype = torch.float32
        use_scaler = False
        amp_mode = "cpu_fp32"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    def autocast_ctx():
        if device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return torch.amp.autocast("cpu", enabled=False)

    # ---- Normalization stats (with strict zero-variance guard) ----
    pae_rows = [row for c in train_clips for row in c.pae27]
    dual_rows = [row for c in train_clips for row in c.x96]
    pae_mean, pae_std, zero_var_pae = compute_pae_norm(pae_rows)
    dual_mean, dual_scale, zero_var_dual = compute_dual_norm(dual_rows)

    # ---- Build PAE windows [N, 27, 60] ----
    pae_mean_t = torch.tensor(pae_mean, dtype=torch.float32)
    pae_std_t = torch.tensor(pae_std, dtype=torch.float32)
    pae_windows: list[Any] = []
    stride = 4 if len(train_clips) > 20 else 2
    for c in train_clips:
        seq = torch.tensor(c.pae27, dtype=torch.float32)
        if seq.shape[0] < PAE_WINDOW_FRAMES:
            pad_n = PAE_WINDOW_FRAMES - seq.shape[0]
            seq = torch.cat([seq, seq[-1:].repeat(pad_n, 1)], dim=0)
        for s in range(0, seq.shape[0] - PAE_WINDOW_FRAMES + 1, stride):
            w = (seq[s : s + PAE_WINDOW_FRAMES] - pae_mean_t) / pae_std_t
            pae_windows.append(w.transpose(0, 1))
    if not pae_windows:
        raise RuntimeError("no PAE windows built from clips")
    pae_tensor = torch.stack(pae_windows, dim=0)

    class DeepPhasePaeTorch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Conv1d(
                PAE_INPUT_DIM,
                PAE_HIDDEN_DIM,
                kernel_size=PAE_KERNEL_SIZE,
                padding=PAE_KERNEL_SIZE // 2,
            )
            self.proj = nn.Linear(PAE_HIDDEN_DIM, PAE_CHANNELS * PAE_PARAMS_PER_CHANNEL)
            # Training-only sinusoidal reconstruction decoder (discarded on export).
            self.dec_fc = nn.Linear(PAE_CHANNELS * 4, PAE_HIDDEN_DIM)
            self.dec = nn.Conv1d(PAE_HIDDEN_DIM, PAE_INPUT_DIM, kernel_size=1)
            self.register_buffer(
                "t_grid",
                torch.linspace(0.0, PAE_WINDOW_FRAMES / PAE_SAMPLE_RATE_HZ, PAE_WINDOW_FRAMES),
            )

        def encode(self, x: Any) -> tuple[Any, Any, Any, Any]:
            h = F.elu(self.enc(x)).mean(dim=-1)
            p = self.proj(h).view(-1, PAE_CHANNELS, PAE_PARAMS_PER_CHANNEL)
            amp = F.softplus(p[..., 0])
            sin_raw = p[..., 1]
            cos_raw = p[..., 2]
            phase = torch.atan2(sin_raw, cos_raw)
            freq = F.softplus(p[..., 3]) * 2.5 + 0.1
            return amp, phase, freq, p

        def forward(self, x: Any) -> tuple[Any, Any, Any, Any]:
            amp, phase, freq, _ = self.encode(x)
            ang = 2.0 * math.pi * freq.unsqueeze(-1) * self.t_grid.view(1, 1, -1) + phase.unsqueeze(-1)
            osc = torch.cat(
                [
                    amp.unsqueeze(-1) * torch.sin(ang),
                    amp.unsqueeze(-1) * torch.cos(ang),
                ],
                dim=1,
            )  # [B, 10, T]
            cond = torch.cat(
                [amp, torch.sin(phase), torch.cos(phase), freq], dim=-1
            )  # [B, 20]
            h = F.elu(self.dec_fc(cond)).unsqueeze(-1).expand(-1, -1, PAE_WINDOW_FRAMES)
            # Simple phase-modulated temporal basis for self-supervised reconstruction.
            basis = osc[:, :PAE_CHANNELS, :]
            mod = h[:, :PAE_CHANNELS, :] * basis
            h_mod = torch.cat([mod, h[:, PAE_CHANNELS:, :]], dim=1)
            recon = self.dec(h_mod)
            return recon, amp, phase, freq

    pae_net = DeepPhasePaeTorch().to(device)
    pae_opt = torch.optim.AdamW(pae_net.parameters(), lr=2e-3, weight_decay=1e-4)
    pae_bs = min(64, max(8, pae_tensor.shape[0]))
    pae_loss_curve: list[float] = []

    for _ep in range(epochs_pae):
        perm = torch.randperm(pae_tensor.shape[0])
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, pae_tensor.shape[0], pae_bs):
            idx = perm[i : i + pae_bs]
            xb = pae_tensor[idx].to(device)
            pae_opt.zero_grad(set_to_none=True)
            with autocast_ctx():
                recon, amp, _phase, freq = pae_net(xb)
                loss_rec = F.mse_loss(recon, xb)
                loss_freq = 0.005 * ((freq - 1.2) ** 2).mean()
                loss_amp = 0.002 * ((amp.mean(dim=-1) - 0.5) ** 2).mean()
                loss = loss_rec + loss_freq + loss_amp
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss encountered during PAE training")
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(pae_opt)
                torch.nn.utils.clip_grad_norm_(pae_net.parameters(), 2.0)
                scaler.step(pae_opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pae_net.parameters(), 2.0)
                pae_opt.step()
            ep_loss += float(loss.detach().cpu())
            n_batches += 1
        pae_loss_curve.append(round(ep_loss / max(1, n_batches), 6))

    # ---- Build Dual-branch sequence chunks [N, T_seq, ...] ----
    seq_len = 24
    dual_mean_t = torch.tensor(dual_mean, dtype=torch.float32)
    dual_scale_t = torch.tensor(dual_scale, dtype=torch.float32)
    seqs_x: list[Any] = []
    seqs_p: list[Any] = []
    seqs_a: list[Any] = []
    for c in train_clips:
        xt = (torch.tensor(c.x96, dtype=torch.float32) - dual_mean_t) * dual_scale_t
        pt = torch.tensor(c.pose132, dtype=torch.float32)
        at = torch.tensor(c.aux4, dtype=torch.float32)
        if xt.shape[0] < seq_len:
            pad_n = seq_len - xt.shape[0]
            xt = torch.cat([xt, xt[-1:].repeat(pad_n, 1)], dim=0)
            pt = torch.cat([pt, pt[-1:].repeat(pad_n, 1)], dim=0)
            at = torch.cat([at, at[-1:].repeat(pad_n, 1)], dim=0)
        seq_stride = max(4, seq_len // 2)
        for s in range(0, xt.shape[0] - seq_len + 1, seq_stride):
            seqs_x.append(xt[s : s + seq_len])
            seqs_p.append(pt[s : s + seq_len])
            seqs_a.append(at[s : s + seq_len])
    x_all = torch.stack(seqs_x, dim=0)
    p_all = torch.stack(seqs_p, dim=0)
    a_all = torch.stack(seqs_a, dim=0)

    class StyleAdapterTorch(nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.hidden = hidden
            self.proj_in = nn.Parameter(
                torch.tensor(
                    [
                        [-0.45, -0.15, 0.55, 0.35, -0.40, 0.45, -0.20, -0.20, -0.20, -0.25, 0.65, 0.20],
                        [0.10, 0.70, -0.15, 0.50, 0.15, -0.35, 0.30, 0.30, 0.05, 0.15, 0.10, 0.75],
                        [0.65, 0.10, -0.30, 0.10, 0.35, -0.25, 0.25, 0.25, 0.55, 0.75, -0.55, 0.10],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85, -0.85, 0.0, 0.0, 0.0, 0.0],
                    ],
                    dtype=torch.float32,
                )
            )
            self.gamma_basis = nn.Parameter(torch.randn(DUAL_ADAPTER_RANK, hidden) * 0.03)
            self.beta_basis = nn.Parameter(torch.randn(DUAL_ADAPTER_RANK, hidden) * 0.03)

        def forward(self, h: Any, style: Any) -> Any:
            z = style @ self.proj_in.t()  # [B, 4]
            gamma = 1.0 + z @ self.gamma_basis  # [B, H]
            beta = z @ self.beta_basis
            return h * gamma + beta

    class FpinstDualTorch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.g_fc_in = nn.Linear(DUAL_IN_DIM, DUAL_GRU_H)
            self.g_fc_mid = nn.Linear(DUAL_GRU_H, DUAL_GRU_H)
            self.g_fc_aux = nn.Linear(DUAL_GRU_H, DUAL_AUX_OUT)
            self.g_fc_pose = nn.Linear(DUAL_GRU_H, DUAL_POSE_OUT)
            self.grus = nn.ModuleList([nn.GRUCell(DUAL_GRU_H, DUAL_GRU_H) for _ in range(DUAL_N_GRU)])
            self.g_ads = nn.ModuleList([StyleAdapterTorch(DUAL_GRU_H) for _ in range(2)])
            self.m_layers = nn.ModuleList(
                [nn.Linear(li, lo) for li, lo in zip(DUAL_MLP_SIZES[:-1], DUAL_MLP_SIZES[1:])]
            )
            self.m_ads = nn.ModuleList([StyleAdapterTorch(h) for h in DUAL_MLP_SIZES[1:-1]])
            self.gate_logit = nn.Parameter(torch.zeros(DUAL_POSE_OUT))

        def forward_seq(self, x_seq: Any, style: Any) -> tuple[Any, Any]:
            bsz, tlen, _ = x_seq.shape
            h_states = [
                torch.zeros(bsz, DUAL_GRU_H, device=x_seq.device, dtype=x_seq.dtype)
                for _ in range(DUAL_N_GRU)
            ]
            pose_outs: list[Any] = []
            aux_outs: list[Any] = []
            alpha = torch.sigmoid(self.gate_logit).view(1, DUAL_POSE_OUT)
            one_minus = 1.0 - alpha

            for t in range(tlen):
                xt = x_seq[:, t, :]
                hg = F.silu(self.g_ads[0](self.g_fc_in(xt), style))
                for l, cell in enumerate(self.grus):
                    st = cell(hg, h_states[l])
                    hg = hg + st
                    h_states[l] = st
                hg = F.silu(self.g_ads[1](self.g_fc_mid(hg), style))
                aux_t = self.g_fc_aux(hg)
                p_g = self.g_fc_pose(hg)

                hm = xt
                for i, fc in enumerate(self.m_layers):
                    hm = fc(hm)
                    if i < len(self.m_ads):
                        hm = F.silu(self.m_ads[i](hm, style))
                p_out = one_minus * hm + alpha * p_g
                pose_outs.append(p_out)
                aux_outs.append(aux_t)

            return torch.stack(pose_outs, dim=1), torch.stack(aux_outs, dim=1)

    joint_w = torch.tensor(
        [w for w in JOINT_LOSS_WEIGHTS for _ in range(6)],
        dtype=torch.float32,
        device=device,
    ).view(1, 1, DUAL_POSE_OUT)
    style_names = list(STYLE_PROFILES.keys())
    style_tensors = {
        name: torch.tensor(vec, dtype=torch.float32, device=device)
        for name, vec in STYLE_PROFILES.items()
    }

    dual_net = FpinstDualTorch().to(device)
    dual_opt = torch.optim.AdamW(dual_net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    dual_bs = min(32, max(4, x_all.shape[0]))
    dual_loss_curve: list[float] = []

    for ep in range(epochs_dual):
        perm = torch.randperm(x_all.shape[0])
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, x_all.shape[0], dual_bs):
            idx = perm[i : i + dual_bs]
            xb = x_all[idx].to(device)
            pb = p_all[idx].to(device)
            ab = a_all[idx].to(device)
            batch_idx = i // dual_bs
            sname = select_dual_batch_style(ep, batch_idx, style_names)
            pb_s, ab_s = _apply_style_target_perturbation(pb, ab, sname, torch)
            sb = style_tensors[sname].unsqueeze(0).expand(xb.shape[0], -1)

            dual_opt.zero_grad(set_to_none=True)
            with autocast_ctx():
                pred_p, pred_a = dual_net.forward_seq(xb, sb)
                loss_pose = (((pred_p - pb_s) ** 2) * joint_w).mean()

                # Ortho6D unit-length + orthogonality penalty for valid SO(3) columns.
                p6 = pred_p.view(xb.shape[0], seq_len, 22, 2, 3)
                u0, u1 = p6[..., 0, :], p6[..., 1, :]
                loss_ortho = 0.05 * (
                    ((u0.pow(2).sum(-1) - 1.0) ** 2).mean()
                    + ((u1.pow(2).sum(-1) - 1.0) ** 2).mean()
                    + ((u0 * u1).sum(-1) ** 2).mean()
                )

                # Phase (normalized sin/cos) + foot contact BCE.
                p_pair = pred_a[..., :2]
                p_norm = p_pair / (p_pair.norm(dim=-1, keepdim=True) + 1e-6)
                loss_phase = 0.15 * F.mse_loss(p_norm, ab_s[..., :2])
                loss_contact = 0.25 * F.binary_cross_entropy_with_logits(
                    pred_a[..., 2:], ab_s[..., 2:]
                )

                # Velocity & jerk smoothness loss (eliminates frame jitter).
                dp_pred = pred_p[:, 1:, :] - pred_p[:, :-1, :]
                dp_gt = pb_s[:, 1:, :] - pb_s[:, :-1, :]
                loss_vel = 0.25 * F.mse_loss(dp_pred, dp_gt)
                d2_pred = dp_pred[:, 1:, :] - dp_pred[:, :-1, :]
                d2_gt = dp_gt[:, 1:, :] - dp_gt[:, :-1, :]
                loss_jerk = 0.10 * F.mse_loss(d2_pred, d2_gt)

                loss = loss_pose + loss_ortho + loss_phase + loss_contact + loss_vel + loss_jerk
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss encountered during dual training")
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(dual_opt)
                torch.nn.utils.clip_grad_norm_(dual_net.parameters(), 2.0)
                scaler.step(dual_opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(dual_net.parameters(), 2.0)
                dual_opt.step()
            ep_loss += float(loss.detach().cpu())
            n_batches += 1
        dual_loss_curve.append(round(ep_loss / max(1, n_batches), 6))

    # ---- Export finite float32 arrays to strict binary packers ----
    def flat_cpu(t: Any) -> list[float]:
        arr = t.detach().float().cpu().contiguous().reshape(-1)
        if not bool(torch.isfinite(arr).all()):
            raise RuntimeError("non-finite weight tensor detected before export")
        return arr.tolist()

    pae_meta = json.dumps(
        {
            "format": "FPPAE001",
            "mode": "torch",
            "amp_mode": amp_mode,
            "license": "MIT Ajian-Motion only",
            "dataset": dataset_label,
            "channels": PAE_CHANNELS,
            "input_dim": PAE_INPUT_DIM,
            "window_frames": PAE_WINDOW_FRAMES,
            "hidden_dim": PAE_HIDDEN_DIM,
            "kernel_size": PAE_KERNEL_SIZE,
            "sample_rate_hz": PAE_SAMPLE_RATE_HZ,
            "clips_loaded": len(train_clips) + len(holdout_clips),
            "holdout_clips": len(holdout_clips),
            "zero_var_guarded_dims": zero_var_pae,
        },
        separators=(",", ":"),
    )
    pae_bytes = pack_fppae001(
        input_mean=pae_mean,
        input_std=pae_std,
        enc_weight=flat_cpu(pae_net.enc.weight),
        enc_bias=flat_cpu(pae_net.enc.bias),
        proj_weight=flat_cpu(pae_net.proj.weight),
        proj_bias=flat_cpu(pae_net.proj.bias),
        metadata=pae_meta,
    )

    def ad_to_dict(ad: Any) -> dict[str, list[float]]:
        return {
            "proj_in": flat_cpu(ad.proj_in),
            "gamma_basis": flat_cpu(ad.gamma_basis),
            "beta_basis": flat_cpu(ad.beta_basis),
        }

    raw_names_clip0 = train_clips[0].raw_joint_names if train_clips else []
    meta_json = json.dumps(
        {
            "format": "FPINST10",
            "phase_contact_aux": True,
            "mode": "torch",
            "amp_mode": amp_mode,
            "dataset": dataset_label,
            "license_allowlist": "MIT Ajian-Motion (AC02/ajian-character/start.html blocked)",
            "clips_loaded": len(train_clips) + len(holdout_clips),
            "train_clips": len(train_clips),
            "holdout_clips": len(holdout_clips),
            "raw_joint_names_clip0": raw_names_clip0,
            "styles_trained": style_names,
            "zero_var_guarded_dims": zero_var_dual,
            "in_dim": DUAL_IN_DIM,
            "gru_h": DUAL_GRU_H,
            "n_gru": DUAL_N_GRU,
            "mlp_sizes": DUAL_MLP_SIZES,
        },
        separators=(",", ":"),
    )
    g_ads = [ad_to_dict(ad) for ad in dual_net.g_ads]
    m_ads = [ad_to_dict(ad) for ad in dual_net.m_ads]
    kwargs = dict(
        in_dim=DUAL_IN_DIM,
        gru_h=DUAL_GRU_H,
        n_gru=DUAL_N_GRU,
        mlp_sizes=DUAL_MLP_SIZES,
        sources=f"{dataset_label}\n",
        metadata_json=meta_json,
        mean=dual_mean,
        scale=dual_scale,
        g_fc_in=(flat_cpu(dual_net.g_fc_in.weight), flat_cpu(dual_net.g_fc_in.bias)),
        g_fc_mid=(flat_cpu(dual_net.g_fc_mid.weight), flat_cpu(dual_net.g_fc_mid.bias)),
        g_fc_aux=(flat_cpu(dual_net.g_fc_aux.weight), flat_cpu(dual_net.g_fc_aux.bias)),
        g_fc_pose=(flat_cpu(dual_net.g_fc_pose.weight), flat_cpu(dual_net.g_fc_pose.bias)),
        grus=[
            (
                flat_cpu(cell.weight_ih),
                flat_cpu(cell.weight_hh),
                flat_cpu(cell.bias_ih),
                flat_cpu(cell.bias_hh),
            )
            for cell in dual_net.grus
        ],
        g_ads=g_ads,
        m_layers=[(flat_cpu(fc.weight), flat_cpu(fc.bias)) for fc in dual_net.m_layers],
        m_ads=m_ads,
        gate_logit=flat_cpu(dual_net.gate_logit),
        tile_pad_out=DUAL_TILE_PAD_OUT,
    )
    f32_bytes = pack_fpinst_dual(is_f16=False, **kwargs)
    f16_bytes = pack_fpinst_dual(is_f16=True, **kwargs)

    verify_fppae001_bytes(pae_bytes)
    verify_fpinst_dual_bytes(f32_bytes)
    verify_fpinst_dual_bytes(f16_bytes)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "deepphase_w5.fppae001").write_bytes(pae_bytes)
    (out_dir / "instinct_w5.fpinst10").write_bytes(f32_bytes)
    (out_dir / "instinct_w5.fpinstah").write_bytes(f16_bytes)

    ad_norm = math.sqrt(sum(v * v for ad in (g_ads + m_ads) for v in ad["gamma_basis"] + ad["beta_basis"]))
    metrics = {
        "schema": "foreplay.instinct.fpinst10_metrics.v1",
        "backend": "torch",
        "amp_mode": amp_mode,
        "license_policy": "MIT Ajian-Motion only (AC02, ajian-character, start.html, NC, copyleft blocked)",
        "clips_loaded": len(train_clips) + len(holdout_clips),
        "train_clips": len(train_clips),
        "holdout_clips": holdout_clips,
        "holdout_count": len(holdout_clips),
        "raw_joint_names_clip0": raw_names_clip0,
        "zero_var_pae_dims": zero_var_pae,
        "zero_var_dual_dims": zero_var_dual,
        "adapter_nonzero_norm": round(ad_norm, 6),
        "styles_trained": style_names,
        "pae_loss_curve": pae_loss_curve,
        "dual_loss_curve": dual_loss_curve,
        "sha256": {
            "deepphase_w5.fppae001": sha256_bytes(pae_bytes),
            "instinct_w5.fpinst10": sha256_bytes(f32_bytes),
            "instinct_w5.fpinstah": sha256_bytes(f16_bytes),
        },
        "sizes_bytes": {
            "deepphase_w5.fppae001": len(pae_bytes),
            "instinct_w5.fpinst10": len(f32_bytes),
            "instinct_w5.fpinstah": len(f16_bytes),
        },
        "elapsed_s": round(time.monotonic() - t0, 4),
    }
    (out_dir / "fpinst10_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def select_dual_batch_style(ep: int, batch_idx: int, style_names: Sequence[str]) -> str:
    """Select FiLM training style by batch step index so every epoch rotates across all styles."""
    if not style_names:
        raise ValueError("style_names must be non-empty")
    return style_names[(ep * 7 + batch_idx + 1) % len(style_names)]


def parse_and_filter_ajian_csv(index_text: str) -> tuple[list[dict[str, Any]], int, int]:
    """Parse Ajian-Motion index.csv per row, skipping blocked entries and failing closed if empty."""
    stripped = index_text.lstrip("\ufeff")
    if not stripped.strip():
        raise RuntimeError("fail-closed: zero commercial-safe MIT Ajian-Motion rows remain")

    rows = list(csv.reader(io.StringIO(stripped)))
    if not rows or not any(h.strip() for h in rows[0]):
        raise ValueError("missing CSV header")
    header = rows[0]

    allowed: list[dict[str, Any]] = []
    total_rows = 0
    skipped_blocked = 0
    for row in rows[1:]:
        if not row:
            continue
        total_rows += 1
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(header)
        writer.writerow(row)
        try:
            parsed = fam.parse_index_csv(buf.getvalue())
            if not parsed:
                skipped_blocked += 1
                continue
            entry = parsed[0]
            row_map = {h: (row[idx] if idx < len(row) else "") for idx, h in enumerate(header)}
            raw_lic = (row_map.get("license") or row_map.get("License") or "").strip()
            if raw_lic:
                entry["license"] = raw_lic
            assert_mit_ajian_entry(entry)
            allowed.append(entry)
        except ValueError:
            skipped_blocked += 1

    if not allowed:
        raise RuntimeError("fail-closed: zero commercial-safe MIT Ajian-Motion rows remain")
    return allowed, total_rows, skipped_blocked


# ---------------------------------------------------------------------------
# Ajian-Motion MIT fetcher
# ---------------------------------------------------------------------------

def fetch_and_load_ajian_clips(
    max_clips: int,
    cache_dir: Path,
) -> tuple[list[PreparedClip], list[str]]:
    """Fetch bounded MIT Ajian-Motion BVH clips via fetch_ajian_motions.py and parse them."""
    req = urllib.request.Request(
        fam.AJIAN_INDEX_URL,
        headers={"User-Agent": "foreplay-motion-w5-trainer/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        index_text = resp.read().decode("utf-8-sig")

    allowed, total_rows, skipped_blocked = parse_and_filter_ajian_csv(index_text)

    # Prioritize featured and locomotion clips within --max-clips bound.
    def sort_key(entry: dict[str, Any]) -> tuple[int, int, str]:
        cid = str(entry.get("id") or "").lower()
        is_feat = 0 if entry.get("is_featured") else 1
        loco = 0 if any(k in cid for k in ("move", "walk", "run", "stair", "loco", "turn")) else 1
        return (is_feat, loco, cid)

    allowed.sort(key=sort_key)
    selected = allowed[: max(1, max_clips)]
    print(
        f"[ajian] catalog={total_rows} allowed_mit={len(allowed)} "
        f"blocked={skipped_blocked} selected={len(selected)}"
    )

    bvh_dir = cache_dir / "ajian_bvh"
    downloaded = fam.download_bvh_entries(selected, bvh_dir)
    prepared: list[PreparedClip] = []
    failed_parse = 0
    for rec in downloaded:
        path = Path(rec["local_bvh_path"])
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            clip = parse_bvh_text(text, clip_id=rec["id"])
            if not prepared:
                print(
                    f"[clip0 raw joints ({len(clip.raw_joint_names)})]: "
                    f"{clip.raw_joint_names}"
                )
            prepared.append(retarget_bvh_clip(clip))
        except Exception as exc:
            failed_parse += 1
            print(f"[warn] failed to parse {rec['id']}: {exc}", file=sys.stderr)

    print(f"[ajian] loaded={len(prepared)} failed_parse={failed_parse}")
    if not prepared:
        raise RuntimeError("fail-closed: zero valid MIT Ajian-Motion BVH clips loaded")

    train_clips: list[PreparedClip] = []
    holdout_ids: list[str] = []
    for clip in prepared:
        if is_holdout_clip(clip.clip_id):
            holdout_ids.append(clip.clip_id)
        else:
            train_clips.append(clip)
    if not train_clips:
        train_clips = prepared
        holdout_ids = []
    return train_clips, holdout_ids


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and pack Wave 5 DeepPhase PAE (FPPAE001) and dual Instinct (FPINST10/FPINSTAH)."
    )
    parser.add_argument("--gpu", action="store_true", help="Fetch MIT Ajian-Motion BVH clips and train on GPU")
    parser.add_argument("--max-clips", type=int, default=80, help="Maximum MIT Ajian-Motion clips to download")
    parser.add_argument("--epochs-pae", type=int, default=25, help="DeepPhase PAE training epochs")
    parser.add_argument("--epochs-dual", type=int, default=30, help="Dual-branch + FiLM training epochs")
    parser.add_argument("--out-dir", type=Path, default=Path("out/instinct_w5"), help="Output artifact directory")
    parser.add_argument(
        "--dry-run-unit-test",
        action="store_true",
        help="Run offline synthetic training, export, and strict binary verification",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.monotonic()

    if args.dry_run_unit_test:
        clips: list[PreparedClip] = []
        for idx, (cid, phase, speed) in enumerate(
            [
                ("synthetic/walk_00", 0.0, 1.0),
                ("synthetic/walk_01", 0.8, 1.1),
                ("synthetic/jog_02", 1.6, 1.35),
                ("synthetic/slow_03", 2.4, 0.75),
                ("synthetic/holdout_04", 3.1, 1.05),
            ]
        ):
            bvh = parse_bvh_text(
                make_synthetic_bvh_text(frames=72, fps=30.0, phase_offset=phase, speed=speed),
                clip_id=cid,
            )
            if idx == 0:
                print(
                    f"[clip0 raw joints ({len(bvh.raw_joint_names)})]: "
                    f"{bvh.raw_joint_names}"
                )
            clips.append(retarget_bvh_clip(bvh))

        train_clips = [c for c in clips if not is_holdout_clip(c.clip_id)]
        holdout_ids = [c.clip_id for c in clips if is_holdout_clip(c.clip_id)]
        if not train_clips:
            train_clips, holdout_ids = clips, []

        if _has_torch():
            metrics = _train_and_export_torch(
                train_clips=train_clips,
                holdout_clips=holdout_ids,
                out_dir=args.out_dir,
                epochs_pae=min(2, max(1, args.epochs_pae)),
                epochs_dual=min(2, max(1, args.epochs_dual)),
                use_gpu=False,
                dataset_label="synthetic-mit-dry-run",
                t0=t0,
            )
        else:
            metrics = _export_dry_run_stdlib(
                clips=train_clips,
                holdout_clips=holdout_ids,
                out_dir=args.out_dir,
                epochs_pae=min(2, max(1, args.epochs_pae)),
                epochs_dual=min(2, max(1, args.epochs_dual)),
                t0=t0,
            )
        print(json.dumps({"ok": True, "mode": "dry_run", "out_dir": str(args.out_dir), "sha256": metrics["sha256"]}))
        return 0

    if not args.gpu:
        print("ERROR: pass --gpu for Ajian-Motion training or --dry-run-unit-test for offline check", file=sys.stderr)
        return 2

    if not _has_torch():
        print("ERROR: --gpu requires PyTorch installed in the active environment", file=sys.stderr)
        return 2

    train_clips, holdout_ids = fetch_and_load_ajian_clips(
        max_clips=max(1, args.max_clips),
        cache_dir=args.out_dir / "_cache",
    )
    metrics = _train_and_export_torch(
        train_clips=train_clips,
        holdout_clips=holdout_ids,
        out_dir=args.out_dir,
        epochs_pae=max(1, args.epochs_pae),
        epochs_dual=max(1, args.epochs_dual),
        use_gpu=True,
        dataset_label="Ajian-Motion (MIT)",
        t0=t0,
    )
    print(json.dumps({"ok": True, "mode": "gpu", "out_dir": str(args.out_dir), "sha256": metrics["sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
