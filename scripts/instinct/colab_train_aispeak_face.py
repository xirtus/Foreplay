#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Train and pack an isolated FPFACE01 v2 facial-muscle instinct controller.

Supports commercial-clean ARKit/blendshape datasets (AI-SPEAK CC-BY-4.0 on
Zenodo 20310208 and sanjuhs/audio-to-blendshapes-longer-dataset MIT on Hugging
Face) with a strict license firewall, explicit bilabial (M/B/P) closure and
labiodental (F/V) tuck losses, calibrated per-channel temporal inertia, and
5-fold Leave-One-Subject-Out (LOSO) cross-validation against an inverse-distance
kNN linear pose-blend baseline.

Backends:
- Pure Python stdlib (zero external dependencies; used in dry-run / unit tests)
- Optional NumPy acceleration (auto-detected)
- Optional PyTorch GPU acceleration (auto-detected when --gpu is passed)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import random
import re
import statistics
import struct
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import zipfile

# Optional accelerators (never required for unit tests or pure-stdlib fallback).
try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:
    _np = None

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:
    _torch = None


# ---------------------------------------------------------------------------
# FPFACE01 v2 binary contract (mirrored from crates/foreplay-motion/src/face_instinct.rs)
# ---------------------------------------------------------------------------

FACE_INSTINCT_MAGIC = b"FPFACE01"
FACE_INSTINCT_VERSION = 2
FACE_CONTEXT_DIM = 16
FACE_HIDDEN_DIM = 48
FACE_MUSCLE_CHANNELS = 65
MAX_SOURCES_BYTES = 1024 * 1024
MAX_TAU_S_WIRE = 60.0
MIN_CHANNEL_TAU_S = 0.02
MAX_CHANNEL_TAU_S = 1.5
DEFAULT_FACE_TAU_S = 0.065

BIPOLAR_CHANNEL_INDICES: frozenset[int] = frozenset({52, 53, 54, 55, 59, 61, 62, 63, 64})
BIPOLAR_CONTEXT_INDICES: frozenset[int] = frozenset({0, 2, 12, 13})

# Key articulatory channel indices on /rig/biped/face.
IDX_ROLL_LOWER_LIP_L = 38
IDX_ROLL_LOWER_LIP_R = 39
IDX_LIP_PRESS_L = 40
IDX_LIP_PRESS_R = 41
IDX_LIP_TIGHTEN_L = 42
IDX_LIP_TIGHTEN_R = 43
IDX_LIPS_TOGETHER_L = 44
IDX_LIPS_TOGETHER_R = 45
IDX_NOSTRIL_FLARE_L = 48
IDX_NOSTRIL_FLARE_R = 49
IDX_JAW_OPEN = 57
IDX_JAW_SIDE = 59
IDX_JAW_FORWARD = 60
IDX_MOUTH_SIDE = 61
IDX_TONGUE_OUT = 62

ARKIT_52_NAMES: tuple[str, ...] = (
    "eyeBlinkLeft",
    "eyeLookDownLeft",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight",
    "eyeLookDownRight",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpRight",
    "eyeSquintRight",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

FACE_CHANNEL_NAMES: tuple[str, ...] = (
    "frontalis_inner_l",
    "frontalis_inner_r",
    "frontalis_outer_l",
    "frontalis_outer_r",
    "corrugator_l",
    "corrugator_r",
    "levator_palpebrae_l",
    "levator_palpebrae_r",
    "orbicularis_oculi_l",
    "orbicularis_oculi_r",
    "blink_l",
    "blink_r",
    "levator_labii_alaeque_nasi_l",
    "levator_labii_alaeque_nasi_r",
    "levator_labii_l",
    "levator_labii_r",
    "zygomaticus_major_l",
    "zygomaticus_major_r",
    "buccinator_l",
    "buccinator_r",
    "depressor_anguli_oris_l",
    "depressor_anguli_oris_r",
    "depressor_labii_l",
    "depressor_labii_r",
    "risorius_l",
    "risorius_r",
    "orbicularis_oris_l",
    "orbicularis_oris_r",
    "cheek_raiser_l",
    "cheek_raiser_r",
    "cheek_puff_l",
    "cheek_puff_r",
    "cheek_suck_l",
    "cheek_suck_r",
    "funnel_l",
    "funnel_r",
    "roll_upper_lip_l",
    "roll_upper_lip_r",
    "roll_lower_lip_l",
    "roll_lower_lip_r",
    "lip_press_l",
    "lip_press_r",
    "lip_tighten_l",
    "lip_tighten_r",
    "lips_together_l",
    "lips_together_r",
    "zygomaticus_minor_l",
    "zygomaticus_minor_r",
    "nostril_flare_l",
    "nostril_flare_r",
    "nostril_press_l",
    "nostril_press_r",
    "look_side_l",
    "look_side_r",
    "look_up_l",
    "look_up_r",
    "mentalis",
    "jaw_open",
    "upper_lip_shrug",
    "jaw_side",
    "jaw_forward",
    "mouth_side",
    "tongue_out",
    "tongue_side",
    "tongue_up",
)

EXPECTED_FLOAT_COUNT = (
    1
    + FACE_CONTEXT_DIM * 2
    + FACE_HIDDEN_DIM * FACE_CONTEXT_DIM
    + FACE_HIDDEN_DIM
    + FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM
    + FACE_MUSCLE_CHANNELS
    + FACE_MUSCLE_CHANNELS
)


def is_bipolar_channel(idx: int) -> bool:
    """Return True for signed bipolar output channels clamped to [-1.0, 1.0]."""
    return idx in BIPOLAR_CHANNEL_INDICES


def clean_unit(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return float(v)


def clean_bipolar(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    if v < -1.0:
        return -1.0
    if v > 1.0:
        return 1.0
    return float(v)


def sanitize_context(ctx: list[float]) -> list[float]:
    if len(ctx) != FACE_CONTEXT_DIM:
        raise ValueError(f"expected {FACE_CONTEXT_DIM} context values, got {len(ctx)}")
    return [
        clean_bipolar(v) if i in BIPOLAR_CONTEXT_INDICES else clean_unit(v)
        for i, v in enumerate(ctx)
    ]


def sanitize_muscles(values: list[float]) -> list[float]:
    if len(values) != FACE_MUSCLE_CHANNELS:
        raise ValueError(
            f"expected {FACE_MUSCLE_CHANNELS} muscle channels, got {len(values)}"
        )
    return [
        clean_bipolar(v) if is_bipolar_channel(i) else clean_unit(v)
        for i, v in enumerate(values)
    ]


# ---------------------------------------------------------------------------
# Commercial license firewall
# ---------------------------------------------------------------------------

AI_SPEAK_ZENODO_RECORD_ID = "20310208"
AI_SPEAK_ZENODO_API_URL = f"https://zenodo.org/api/records/{AI_SPEAK_ZENODO_RECORD_ID}"
SANJUHS_HF_REPO_ID = "sanjuhs/audio-to-blendshapes-longer-dataset"
SANJUHS_HF_API_URL = f"https://huggingface.co/api/datasets/{SANJUHS_HF_REPO_ID}"

SYNTHETIC_FALLBACK_NAME = "synthetic_arkit_benchmark_fallback"

MAX_DOWNLOAD_BYTES = 1_500_000_000  # 1.5 GB hard budget
HTTP_TIMEOUT_S = 20.0
MAX_DOWNLOAD_FILES = 16
MAX_MEMBER_BYTES = 64 * 1024 * 1024  # 64 MiB uncompressed ZIP member cap

ALLOWED_DATASETS: dict[str, dict[str, Any]] = {
    "ai-speak": {
        "canonical_name": "AI-SPEAK",
        "license": "CC-BY-4.0",
        "allowed_hosts": ("zenodo.org",),
        "url_markers": ("20310208",),
    },
    "sanjuhs/audio-to-blendshapes-longer-dataset": {
        "canonical_name": "sanjuhs/audio-to-blendshapes-longer-dataset",
        "license": "MIT",
        "allowed_hosts": ("huggingface.co", "hf.co"),
        "url_markers": ("sanjuhs/audio-to-blendshapes-longer-dataset",),
    },
}

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {"cc-by-4.0", "cc by 4.0", "cc-by-4", "mit", "spdx:mit"}
)

BLOCKED_DATASET_TOKENS: tuple[str, ...] = (
    "multiface",
    "casme",
    "vocaset",
    "mead",
    "ravdess",
    "core4d",
    "interhuman",
)

# Token-boundary NC detector avoids false positives on words like "blendshape",
# "confidence", "inference", or "sync".
_NC_TOKEN_RE = re.compile(
    r"(?:non[-_\s]?commercial|by[-_\s]?nc|nc[-_\s]?(?:nd|sa)|(?:^|[^a-z0-9])nc(?:[^a-z0-9]|$))",
    re.IGNORECASE,
)


def has_blocked_token(text: str) -> str | None:
    """Return the matched blocked dataset or non-commercial marker, else None."""
    if not isinstance(text, str):
        return "invalid_type"
    lower = text.lower()
    for token in BLOCKED_DATASET_TOKENS:
        if token in lower:
            return token
    if _NC_TOKEN_RE.search(text):
        return "NC"
    return None


def validate_safe_relpath(relpath: str) -> None:
    """Reject traversal, absolute paths, drive letters, and null bytes."""
    if not isinstance(relpath, str) or not relpath.strip() or "\x00" in relpath:
        raise ValueError(f"unsafe relative path: {relpath!r}")
    norm = relpath.replace("\\", "/")
    if norm.startswith("/") or relpath.startswith("\\"):
        raise ValueError(f"absolute path rejected: {relpath!r}")
    if len(norm) >= 2 and norm[1] == ":" and norm[0].isalpha():
        raise ValueError(f"drive path rejected: {relpath!r}")
    if PurePosixPath(norm).is_absolute() or PureWindowsPath(relpath).is_absolute():
        raise ValueError(f"absolute path rejected: {relpath!r}")
    if ".." in norm.split("/"):
        raise ValueError(f"path traversal rejected: {relpath!r}")


def validate_dataset_license(
    dataset_name: str,
    license_id: str,
    source_url: str | None = None,
) -> dict[str, Any]:
    """Enforce the strict commercial-clean dataset allowlist and blocklist.

    Raises ValueError on any blocked dataset, non-commercial license, unknown
    dataset, or disallowed host.
    """
    for field_name, val in (
        ("dataset_name", dataset_name),
        ("license_id", license_id),
        ("source_url", source_url or ""),
    ):
        hit = has_blocked_token(val)
        if hit is not None:
            raise ValueError(
                f"commercial license firewall blocked {field_name}={val!r} "
                f"(matched {hit!r})"
            )

    ds_key = dataset_name.strip().lower()
    if ds_key not in ALLOWED_DATASETS:
        raise ValueError(
            f"dataset {dataset_name!r} is not on the commercial allowlist "
            f"({sorted(ALLOWED_DATASETS)})"
        )
    spec = ALLOWED_DATASETS[ds_key]

    lic_norm = license_id.strip().lower()
    if lic_norm not in ALLOWED_LICENSES:
        raise ValueError(
            f"license {license_id!r} for {dataset_name!r} is not commercial-allowlisted"
        )

    expected_lic = spec["license"].lower()
    if expected_lic == "cc-by-4.0" and "cc" not in lic_norm:
        raise ValueError(
            f"license mismatch for {dataset_name!r}: expected {spec['license']}, got {license_id!r}"
        )
    if expected_lic == "mit" and "mit" not in lic_norm:
        raise ValueError(
            f"license mismatch for {dataset_name!r}: expected {spec['license']}, got {license_id!r}"
        )

    if source_url:
        parsed = urllib.parse.urlparse(source_url)
        if parsed.scheme != "https":
            raise ValueError(f"non-HTTPS dataset URL blocked: {source_url!r}")
        host = (parsed.hostname or "").lower()
        allowed_hosts = spec["allowed_hosts"]
        if not any(host == h or host.endswith(f".{h}") for h in allowed_hosts):
            raise ValueError(
                f"host {host!r} not allowed for {dataset_name!r} (expected {allowed_hosts})"
            )
        url_lower = source_url.lower()
        if not any(m in url_lower for m in spec["url_markers"]):
            raise ValueError(
                f"URL {source_url!r} missing required marker for {dataset_name!r}"
            )

    return spec


# ---------------------------------------------------------------------------
# ARKit 52 -> FaceMuscleState[65] (mirrors FaceMuscleState::from_arkit_pairs)
# ---------------------------------------------------------------------------

def arkit_pairs_to_face_muscle_state(pairs: dict[str, float]) -> list[float]:
    """Map Apple LiveLink ARKit 52 blendshape pairs to the 65-channel muscle bus."""
    s = [0.0] * FACE_MUSCLE_CHANNELS
    look_in_l = look_out_l = look_in_r = look_out_r = 0.0
    look_up_l = look_dn_l = look_up_r = look_dn_r = 0.0
    jaw_l = jaw_r = mouth_l = mouth_r = 0.0
    matched_gaze = False

    for raw_name, raw_val in pairs.items():
        v = clean_unit(raw_val)
        name = raw_name.strip().lower()
        if name == "browinnerup":
            s[0] = s[1] = v
        elif name == "browouterupleft":
            s[2] = v
        elif name == "browouterupright":
            s[3] = v
        elif name == "browdownleft":
            s[4] = v
        elif name == "browdownright":
            s[5] = v
        elif name == "eyewideleft":
            s[6] = v
        elif name == "eyewideright":
            s[7] = v
        elif name == "eyesquintleft":
            s[8] = v
        elif name == "eyesquintright":
            s[9] = v
        elif name == "eyeblinkleft":
            s[10] = v
        elif name == "eyeblinkright":
            s[11] = v
        elif name == "nosesneerleft":
            s[12] = v
        elif name == "nosesneerright":
            s[13] = v
        elif name == "mouthupperupleft":
            s[14] = v
        elif name == "mouthupperupright":
            s[15] = v
        elif name == "mouthsmileleft":
            s[16] = v
        elif name == "mouthsmileright":
            s[17] = v
        elif name == "mouthdimpleleft":
            s[18] = v
        elif name == "mouthdimpleright":
            s[19] = v
        elif name == "mouthfrownleft":
            s[20] = v
        elif name == "mouthfrownright":
            s[21] = v
        elif name == "mouthlowerdownleft":
            s[22] = v
        elif name == "mouthlowerdownright":
            s[23] = v
        elif name == "mouthstretchleft":
            s[24] = v
        elif name == "mouthstretchright":
            s[25] = v
        elif name == "mouthpucker":
            s[26] = s[27] = v
        elif name == "cheeksquintleft":
            s[28] = v
        elif name == "cheeksquintright":
            s[29] = v
        elif name == "cheekpuff":
            s[30] = s[31] = v
        elif name == "mouthfunnel":
            s[34] = s[35] = v
        elif name == "mouthrollupper":
            s[36] = s[37] = v
        elif name == "mouthrolllower":
            s[38] = s[39] = v
        elif name == "mouthpressleft":
            s[40] = v
        elif name == "mouthpressright":
            s[41] = v
        elif name == "mouthclose":
            s[44] = s[45] = v
        elif name == "mouthshruglower":
            s[56] = v
        elif name == "jawopen":
            s[57] = v
        elif name == "mouthshrugupper":
            s[58] = v
        elif name == "jawleft":
            jaw_l = v
        elif name == "jawright":
            jaw_r = v
        elif name == "jawforward":
            s[60] = v
        elif name == "mouthleft":
            mouth_l = v
        elif name == "mouthright":
            mouth_r = v
        elif name == "eyelookinleft":
            look_in_l = v
            matched_gaze = True
        elif name == "eyelookoutleft":
            look_out_l = v
            matched_gaze = True
        elif name == "eyelookinright":
            look_in_r = v
            matched_gaze = True
        elif name == "eyelookoutright":
            look_out_r = v
            matched_gaze = True
        elif name == "eyelookupleft":
            look_up_l = v
            matched_gaze = True
        elif name == "eyelookdownleft":
            look_dn_l = v
            matched_gaze = True
        elif name == "eyelookupright":
            look_up_r = v
            matched_gaze = True
        elif name == "eyelookdownright":
            look_dn_r = v
            matched_gaze = True
        elif name == "tongueout":
            s[62] = v

    if matched_gaze:
        s[52] = look_out_l - look_in_l
        s[53] = look_in_r - look_out_r
        s[54] = look_up_l - look_dn_l
        s[55] = look_up_r - look_dn_r
    s[59] = jaw_l - jaw_r
    s[61] = mouth_l - mouth_r
    s[IDX_NOSTRIL_FLARE_L] = max(s[IDX_NOSTRIL_FLARE_L], s[12] * 0.45)
    s[IDX_NOSTRIL_FLARE_R] = max(s[IDX_NOSTRIL_FLARE_R], s[13] * 0.45)
    s[IDX_LIP_TIGHTEN_L] = max(s[IDX_LIP_TIGHTEN_L], s[IDX_LIP_PRESS_L] * 0.35)
    s[IDX_LIP_TIGHTEN_R] = max(s[IDX_LIP_TIGHTEN_R], s[IDX_LIP_PRESS_R] * 0.35)
    return sanitize_muscles(s)


def infer_context_from_muscles(muscles: list[float]) -> list[float]:
    """Mirror FaceContext::infer_from_muscles for imported ARKit clips."""
    v = sanitize_muscles(muscles)
    smile = 0.5 * (v[16] + v[17])
    cheek = 0.5 * (v[28] + v[29])
    brow_up = 0.25 * (v[0] + v[1] + v[2] + v[3])
    frown = 0.5 * (v[4] + v[5])
    dep = 0.5 * (v[20] + v[21])
    disgust = clean_unit(0.5 * (v[50] + v[51]) + 0.5 * (v[12] + v[13]))
    jaw_open = v[IDX_JAW_OPEN]
    lips_together = 0.5 * (v[IDX_LIPS_TOGETHER_L] + v[IDX_LIPS_TOGETHER_R])
    roll_lower = 0.5 * (v[IDX_ROLL_LOWER_LIP_L] + v[IDX_ROLL_LOWER_LIP_R])
    valence = clean_bipolar(smile + 0.35 * cheek - 0.85 * frown - 0.65 * dep - 0.5 * disgust)
    arousal = clean_unit(brow_up + 0.6 * jaw_open + 0.5 * frown + 0.4 * smile)
    dominance = clean_bipolar(0.4 * frown - 0.3 * dep)
    surprise = clean_unit(brow_up * 0.75 + jaw_open * 0.55)
    fear = clean_unit(0.5 * brow_up + 0.35 * (0.5 * (v[6] + v[7])))
    gaze_x = 0.5 * (v[52] + v[53])
    gaze_y = 0.5 * (v[54] + v[55])
    speech_energy = clean_unit(
        max(0.5 * jaw_open + 0.25 * (v[34] + v[35]), 0.82 * lips_together, 0.55 * roll_lower)
    )
    speech_open = clean_unit(jaw_open * (1.0 - 0.85 * lips_together))
    return sanitize_context(
        [
            valence,
            arousal,
            dominance,
            smile,
            0.0,
            0.0,
            surprise,
            disgust,
            0.0,
            0.0,
            0.0,
            fear,
            gaze_x,
            gaze_y,
            speech_energy,
            speech_open,
        ]
    )


def classify_articulatory_tag(muscles: list[float]) -> str:
    """Detect bilabial (M/B/P) or labiodental (F/V) frames from muscle activations."""
    lips_together = 0.5 * (muscles[IDX_LIPS_TOGETHER_L] + muscles[IDX_LIPS_TOGETHER_R])
    lip_press = 0.5 * (muscles[IDX_LIP_PRESS_L] + muscles[IDX_LIP_PRESS_R])
    roll_lower = 0.5 * (muscles[IDX_ROLL_LOWER_LIP_L] + muscles[IDX_ROLL_LOWER_LIP_R])
    jaw_open = muscles[IDX_JAW_OPEN]
    if lips_together >= 0.70 and jaw_open <= 0.14 and (lip_press >= 0.25 or lips_together >= 0.82):
        return "bilabial"
    if roll_lower >= 0.55 and lips_together < 0.70:
        return "labiodental"
    if jaw_open >= 0.25:
        return "vowel"
    return "other"


# ---------------------------------------------------------------------------
# FPFACE01 v2 packing and strict verification
# ---------------------------------------------------------------------------

def default_channel_tau_s(base_tau: float = DEFAULT_FACE_TAU_S) -> list[float]:
    base = base_tau if math.isfinite(base_tau) and base_tau > 1e-4 else DEFAULT_FACE_TAU_S
    taus: list[float] = []
    for i in range(FACE_MUSCLE_CHANNELS):
        if i in (10, 11):
            t = base * 0.45
        elif i < 56 and i % 2 == 0:
            t = base * 0.94
        elif i < 56 and i % 2 == 1:
            t = base * 1.12
        elif i == IDX_JAW_OPEN:
            t = base * 0.78
        else:
            t = base
        taus.append(max(MIN_CHANNEL_TAU_S, min(MAX_CHANNEL_TAU_S, float(t))))
    return taus


def calibrate_channel_tau_s(
    sequences: list[list[list[float]]],
    dt_s: float = 1.0 / 30.0,
) -> tuple[float, list[float]]:
    """Estimate per-channel temporal inertia tau_s[65] in [0.02, 1.5] from frame dynamics."""
    if not sequences or dt_s <= 0.0 or not math.isfinite(dt_s):
        defaults = default_channel_tau_s(DEFAULT_FACE_TAU_S)
        return DEFAULT_FACE_TAU_S, defaults

    sum_x = [0.0] * FACE_MUSCLE_CHANNELS
    sum_y = [0.0] * FACE_MUSCLE_CHANNELS
    sum_xx = [0.0] * FACE_MUSCLE_CHANNELS
    sum_yy = [0.0] * FACE_MUSCLE_CHANNELS
    sum_xy = [0.0] * FACE_MUSCLE_CHANNELS
    n_pairs = 0

    for seq in sequences:
        if len(seq) < 2:
            continue
        for t in range(len(seq) - 1):
            a = seq[t]
            b = seq[t + 1]
            n_pairs += 1
            for c in range(FACE_MUSCLE_CHANNELS):
                xa = a[c]
                yb = b[c]
                sum_x[c] += xa
                sum_y[c] += yb
                sum_xx[c] += xa * xa
                sum_yy[c] += yb * yb
                sum_xy[c] += xa * yb

    if n_pairs < 4:
        defaults = default_channel_tau_s(DEFAULT_FACE_TAU_S)
        return DEFAULT_FACE_TAU_S, defaults

    defaults = default_channel_tau_s(DEFAULT_FACE_TAU_S)
    taus: list[float] = []
    for c in range(FACE_MUSCLE_CHANNELS):
        mx = sum_x[c] / n_pairs
        my = sum_y[c] / n_pairs
        vx = sum_xx[c] - n_pairs * mx * mx
        vy = sum_yy[c] - n_pairs * my * my
        if vx <= 1e-8 or vy <= 1e-8:
            taus.append(defaults[c])
            continue
        cov = sum_xy[c] - n_pairs * mx * my
        r = cov / math.sqrt(vx * vy)
        if not math.isfinite(r) or r <= 0.05:
            tau = MIN_CHANNEL_TAU_S
        else:
            r_clamped = min(r, 0.995)
            tau = -dt_s / math.log(r_clamped)
        tau = max(MIN_CHANNEL_TAU_S, min(MAX_CHANNEL_TAU_S, float(tau)))
        taus.append(tau)

    base_tau = max(
        MIN_CHANNEL_TAU_S,
        min(MAX_CHANNEL_TAU_S, float(statistics.median(taus))),
    )
    return base_tau, taus


def pack_fpface01_bytes(
    *,
    sources: str,
    tau_s: float,
    in_mean: list[float],
    in_std: list[float],
    w1: list[float],
    b1: list[float],
    w2: list[float],
    b2: list[float],
    channel_tau_s: list[float],
) -> bytes:
    """Serialize a FaceInstinct v2 payload matching Rust FaceInstinct::to_bytes/from_bytes."""
    src_bytes = sources.encode("utf-8")
    if len(src_bytes) > MAX_SOURCES_BYTES:
        raise ValueError(f"sources exceeds MAX_SOURCES_BYTES ({len(src_bytes)})")
    if len(in_mean) != FACE_CONTEXT_DIM or len(in_std) != FACE_CONTEXT_DIM:
        raise ValueError("in_mean/in_std must have length 16")
    if len(w1) != FACE_HIDDEN_DIM * FACE_CONTEXT_DIM:
        raise ValueError("w1 must have length 768 (48x16 row-major)")
    if len(b1) != FACE_HIDDEN_DIM:
        raise ValueError("b1 must have length 48")
    if len(w2) != FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM:
        raise ValueError("w2 must have length 3120 (65x48 row-major)")
    if len(b2) != FACE_MUSCLE_CHANNELS:
        raise ValueError("b2 must have length 65")
    if len(channel_tau_s) != FACE_MUSCLE_CHANNELS:
        raise ValueError("channel_tau_s must have length 65")

    if not math.isfinite(tau_s) or not (0.0 < tau_s <= MAX_TAU_S_WIRE):
        raise ValueError(f"invalid tau_s: {tau_s}")
    if any(not math.isfinite(s) or s <= 0.0 for s in in_std):
        raise ValueError("all in_std values must be finite and > 0")
    if any(not math.isfinite(t) or not (0.0 < t <= MAX_TAU_S_WIRE) for t in channel_tau_s):
        raise ValueError("all channel_tau_s values must be finite and in (0, 60]")

    def _clamp_f32_tau(val: float) -> float:
        # Keep tau strictly inside [0.02, 1.5] even after IEEE-754 f32 rounding
        # (0.02_f32 rounds down to 0.019999999552965164 in float64).
        if val <= MIN_CHANNEL_TAU_S:
            return 0.020000002
        if val >= MAX_CHANNEL_TAU_S:
            return MAX_CHANNEL_TAU_S
        return float(val)

    floats: list[float] = [_clamp_f32_tau(float(tau_s))]
    floats.extend(float(v) for v in in_mean)
    floats.extend(float(v) for v in in_std)
    floats.extend(float(v) for v in w1)
    floats.extend(float(v) for v in b1)
    floats.extend(float(v) for v in w2)
    floats.extend(float(v) for v in b2)
    floats.extend(_clamp_f32_tau(float(t)) for t in channel_tau_s)

    if len(floats) != EXPECTED_FLOAT_COUNT:
        raise ValueError(f"internal float count mismatch: {len(floats)} != {EXPECTED_FLOAT_COUNT}")
    if any(not math.isfinite(v) for v in floats):
        raise ValueError("refusing to serialize non-finite float in FPFACE01 payload")

    buf = bytearray()
    buf.extend(FACE_INSTINCT_MAGIC)
    buf.extend(struct.pack("<BI", FACE_INSTINCT_VERSION, len(src_bytes)))
    buf.extend(src_bytes)
    buf.extend(struct.pack(f"<{len(floats)}f", *floats))
    return bytes(buf)


def parse_fpface01_bytes(data: bytes) -> dict[str, Any]:
    """Strict Python mirror of Rust FaceInstinct::from_bytes for zero-error verification."""
    if len(data) < len(FACE_INSTINCT_MAGIC) + 5:
        raise ValueError("FPFACE01 payload truncated before header")
    if data[:8] != FACE_INSTINCT_MAGIC:
        raise ValueError(f"invalid magic: {data[:8]!r}")
    pos = 8
    (version,) = struct.unpack_from("<B", data, pos)
    pos += 1
    if version not in (1, FACE_INSTINCT_VERSION):
        raise ValueError(f"unsupported FPFACE01 version: {version}")
    (src_len,) = struct.unpack_from("<I", data, pos)
    pos += 4
    if src_len > MAX_SOURCES_BYTES:
        raise ValueError(f"sources length exceeds limit: {src_len}")
    if pos + src_len > len(data):
        raise ValueError("truncated sources string")
    sources = data[pos : pos + src_len].decode("utf-8")
    pos += src_len

    def read_f32s(count: int) -> list[float]:
        nonlocal pos
        byte_len = count * 4
        if pos + byte_len > len(data):
            raise ValueError(f"truncated float payload at offset {pos} (need {byte_len})")
        vals = list(struct.unpack_from(f"<{count}f", data, pos))
        pos += byte_len
        for x in vals:
            if not math.isfinite(x):
                raise ValueError(f"non-finite float decoded at offset {pos - byte_len}")
        return vals

    tau_s = read_f32s(1)[0]
    if tau_s <= 0.0 or tau_s > MAX_TAU_S_WIRE:
        raise ValueError(f"tau_s out of bounds: {tau_s}")
    in_mean = read_f32s(FACE_CONTEXT_DIM)
    in_std = read_f32s(FACE_CONTEXT_DIM)
    if any(s <= 0.0 for s in in_std):
        raise ValueError("in_std contains non-positive value")
    w1 = read_f32s(FACE_HIDDEN_DIM * FACE_CONTEXT_DIM)
    b1 = read_f32s(FACE_HIDDEN_DIM)
    w2 = read_f32s(FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM)
    b2 = read_f32s(FACE_MUSCLE_CHANNELS)
    if version == 1:
        channel_tau_s = default_channel_tau_s(tau_s)
    else:
        channel_tau_s = read_f32s(FACE_MUSCLE_CHANNELS)
        if any(t <= 0.0 or t > MAX_TAU_S_WIRE for t in channel_tau_s):
            raise ValueError("channel_tau_s out of bounds")

    if pos != len(data):
        raise ValueError(f"unexpected trailing bytes: {len(data) - pos}")

    return {
        "version": version,
        "sources": sources,
        "tau_s": tau_s,
        "in_mean": in_mean,
        "in_std": in_std,
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "channel_tau_s": channel_tau_s,
    }


def predict_model(model: dict[str, Any], ctx: list[float]) -> list[float]:
    """Exact forward pass matching Rust FaceInstinct::predict."""
    raw = sanitize_context(ctx)
    in_mean = model["in_mean"]
    in_std = model["in_std"]
    w1 = model["w1"]
    b1 = model["b1"]
    w2 = model["w2"]
    b2 = model["b2"]

    x = [(raw[i] - in_mean[i]) / max(in_std[i], 1e-6) for i in range(FACE_CONTEXT_DIM)]
    h = [0.0] * FACE_HIDDEN_DIM
    for j in range(FACE_HIDDEN_DIM):
        off = j * FACE_CONTEXT_DIM
        s = b1[j]
        for i in range(FACE_CONTEXT_DIM):
            s += w1[off + i] * x[i]
        h[j] = math.tanh(s)

    out = [0.0] * FACE_MUSCLE_CHANNELS
    for k in range(FACE_MUSCLE_CHANNELS):
        off = k * FACE_HIDDEN_DIM
        s = b2[k]
        for j in range(FACE_HIDDEN_DIM):
            s += w2[off + j] * h[j]
        out[k] = clean_bipolar(s) if is_bipolar_channel(k) else clean_unit(s)
    return out


# ---------------------------------------------------------------------------
# Dataset ingestion (real commercial-clean fetch + honest synthetic fallback)
# ---------------------------------------------------------------------------

def _http_get_bytes(url: str, *, max_bytes: int, timeout_s: float = HTTP_TIMEOUT_S) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"refusing non-HTTPS URL: {url!r}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "foreplay-face-instinct-trainer/2.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"download exceeded byte budget ({max_bytes})")
            chunks.append(chunk)
    return b"".join(chunks)


def _parse_arkit_csv_text(text: str, subject_id: str) -> list[dict[str, Any]]:
    stripped = text.lstrip("\ufeff")
    reader = csv.DictReader(io.StringIO(stripped))
    if not reader.fieldnames:
        return []
    known = {n.lower() for n in ARKIT_52_NAMES}
    matched_cols = [c for c in reader.fieldnames if c and c.strip().lower() in known]
    if len(matched_cols) < 5:
        return []

    samples: list[dict[str, Any]] = []
    for row in reader:
        pairs: dict[str, float] = {}
        for col in matched_cols:
            raw = (row.get(col) or "").strip()
            try:
                pairs[col] = float(raw)
            except ValueError:
                pairs[col] = 0.0
        muscles = arkit_pairs_to_face_muscle_state(pairs)
        ctx = infer_context_from_muscles(muscles)
        samples.append(
            {
                "subject": subject_id,
                "ctx": ctx,
                "target": muscles,
                "tag": classify_articulatory_tag(muscles),
            }
        )
    return samples


def _parse_blendshape_json_bytes(raw: bytes, subject_id: str) -> list[dict[str, Any]]:
    obj = json.loads(raw.decode("utf-8"))
    rows: list[dict[str, float]] = []
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                rows.append(
                    {
                        str(k): float(v)
                        for k, v in item.items()
                        if isinstance(v, (int, float))
                    }
                )
    elif isinstance(obj, dict) and isinstance(obj.get("frames"), list):
        names = obj.get("names")
        for frame in obj["frames"]:
            if not isinstance(frame, list):
                continue
            if isinstance(names, list) and len(names) == len(frame):
                rows.append(
                    {
                        str(n): float(v)
                        for n, v in zip(names, frame)
                        if isinstance(v, (int, float))
                    }
                )
            elif len(frame) == len(ARKIT_52_NAMES):
                rows.append(
                    {
                        n: float(v)
                        for n, v in zip(ARKIT_52_NAMES, frame)
                        if isinstance(v, (int, float))
                    }
                )
    samples: list[dict[str, Any]] = []
    for pairs in rows:
        muscles = arkit_pairs_to_face_muscle_state(pairs)
        samples.append(
            {
                "subject": subject_id,
                "ctx": infer_context_from_muscles(muscles),
                "target": muscles,
                "tag": classify_articulatory_tag(muscles),
            }
        )
    return samples


MIN_FETCH_SAMPLES = 50
MIN_FETCH_SUBJECTS = 2
TARGET_FETCH_SAMPLES = 5000


def _try_fetch_ai_speak_zenodo(
    work_dir: Path,
    budget_bytes: int = MAX_DOWNLOAD_BYTES,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Attempt fetching commercial-clean AI-SPEAK (CC-BY-4.0, Zenodo 20310208)."""
    meta_bytes = _http_get_bytes(AI_SPEAK_ZENODO_API_URL, max_bytes=4 * 1024 * 1024)
    meta = json.loads(meta_bytes.decode("utf-8"))
    metadata = meta.get("metadata") or {}
    lic_obj = metadata.get("license") or {}
    license_id = str(lic_obj.get("id") or "")
    title = str(metadata.get("title") or "")
    if has_blocked_token(title):
        raise ValueError(f"Zenodo title blocked: {title!r}")
    validate_dataset_license("AI-SPEAK", license_id, AI_SPEAK_ZENODO_API_URL)

    files = meta.get("files") or []
    candidate_files = [
        f
        for f in files
        if str(f.get("key") or "").lower().endswith((".csv", ".json", ".zip"))
        and int(f.get("size") or 0) > 0
        and int(f.get("size") or 0) <= budget_bytes
    ]
    candidate_files.sort(key=lambda f: int(f.get("size") or 0))

    samples: list[dict[str, Any]] = []
    downloaded: list[dict[str, Any]] = []
    bytes_used = 0
    work_dir.mkdir(parents=True, exist_ok=True)

    for entry in candidate_files[:MAX_DOWNLOAD_FILES]:
        key = str(entry.get("key") or "")
        validate_safe_relpath(key)
        if has_blocked_token(key):
            continue
        size = int(entry.get("size") or 0)
        if bytes_used + size > budget_bytes:
            continue
        url = str((entry.get("links") or {}).get("self") or "")
        if not url:
            continue
        url_hit = has_blocked_token(url)
        if url_hit is not None:
            raise ValueError(
                f"Zenodo file URL blocked: {url!r} (matched {url_hit!r})"
            )
        parsed_url = urllib.parse.urlparse(url)
        if parsed_url.scheme != "https":
            raise ValueError(f"non-HTTPS Zenodo file URL blocked: {url!r}")
        url_host = (parsed_url.hostname or "").lower()
        allowed_hosts = ALLOWED_DATASETS["ai-speak"]["allowed_hosts"]
        if not any(url_host == h or url_host.endswith(f".{h}") for h in allowed_hosts):
            raise ValueError(
                f"host {url_host!r} not allowed for AI-SPEAK file URL {url!r} "
                f"(expected {allowed_hosts})"
            )
        raw = _http_get_bytes(url, max_bytes=budget_bytes - bytes_used)
        bytes_used += len(raw)
        sha = hashlib.sha256(raw).hexdigest()
        downloaded.append({"file": key, "bytes": len(raw), "sha256": sha, "url": url})
        subject_base = Path(key).stem

        if key.lower().endswith(".csv"):
            samples.extend(_parse_arkit_csv_text(raw.decode("utf-8", errors="ignore"), subject_base))
        elif key.lower().endswith(".json"):
            samples.extend(_parse_blendshape_json_bytes(raw, subject_base))
        elif key.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                for member in zf.namelist()[:64]:
                    try:
                        validate_safe_relpath(member)
                    except ValueError:
                        continue
                    if has_blocked_token(member):
                        continue
                    mlow = member.lower()
                    if mlow.endswith((".csv", ".json")):
                        with zf.open(member) as mf:
                            member_bytes = mf.read(MAX_MEMBER_BYTES + 1)
                        if len(member_bytes) > MAX_MEMBER_BYTES:
                            raise ValueError(
                                f"ZIP member {member!r} exceeded uncompressed size cap "
                                f"({MAX_MEMBER_BYTES} bytes)"
                            )
                        subj = Path(member).parent.name or Path(member).stem
                        if mlow.endswith(".csv"):
                            txt = member_bytes.decode("utf-8", errors="ignore")
                            samples.extend(_parse_arkit_csv_text(txt, subj))
                        else:
                            samples.extend(_parse_blendshape_json_bytes(member_bytes, subj))
        if (
            len(samples) >= TARGET_FETCH_SAMPLES
            and len({s["subject"] for s in samples}) >= MIN_FETCH_SUBJECTS
        ):
            break

    subjects = sorted({s["subject"] for s in samples})
    if len(samples) < MIN_FETCH_SAMPLES or len(subjects) < MIN_FETCH_SUBJECTS:
        return None
    return samples, {
        "dataset_id": "AI-SPEAK",
        "license": license_id,
        "is_synthetic_fallback": False,
        "source_urls": [AI_SPEAK_ZENODO_API_URL],
        "files_downloaded": downloaded,
        "bytes_downloaded": bytes_used,
        "speaker_count": len(subjects),
        "frame_count": len(samples),
        "fallback_reason": None,
    }


def _try_fetch_sanjuhs_hf(
    budget_bytes: int = MAX_DOWNLOAD_BYTES,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Attempt fetching sanjuhs/audio-to-blendshapes-longer-dataset (MIT)."""
    meta_bytes = _http_get_bytes(SANJUHS_HF_API_URL, max_bytes=4 * 1024 * 1024)
    meta = json.loads(meta_bytes.decode("utf-8"))
    card = meta.get("cardData") or {}
    license_id = str(card.get("license") or "")
    if not license_id:
        for tag in meta.get("tags") or []:
            if isinstance(tag, str) and tag.startswith("license:"):
                license_id = tag.split(":", 1)[1]
                break
    validate_dataset_license(SANJUHS_HF_REPO_ID, license_id, SANJUHS_HF_API_URL)

    siblings = meta.get("siblings") or []
    candidate_files = [
        str(s.get("rfilename") or "")
        for s in siblings
        if str(s.get("rfilename") or "").lower().endswith((".csv", ".json", ".jsonl"))
    ]
    samples: list[dict[str, Any]] = []
    downloaded: list[dict[str, Any]] = []
    bytes_used = 0

    for rel in candidate_files[:MAX_DOWNLOAD_FILES]:
        validate_safe_relpath(rel)
        if has_blocked_token(rel):
            continue
        url = (
            f"https://huggingface.co/datasets/{SANJUHS_HF_REPO_ID}/resolve/main/"
            f"{urllib.parse.quote(rel)}"
        )
        raw = _http_get_bytes(url, max_bytes=min(budget_bytes - bytes_used, 64 * 1024 * 1024))
        bytes_used += len(raw)
        sha = hashlib.sha256(raw).hexdigest()
        downloaded.append({"file": rel, "bytes": len(raw), "sha256": sha, "url": url})
        subj = Path(rel).stem
        if rel.lower().endswith(".csv"):
            samples.extend(_parse_arkit_csv_text(raw.decode("utf-8", errors="ignore"), subj))
        elif rel.lower().endswith(".json"):
            samples.extend(_parse_blendshape_json_bytes(raw, subj))
        elif rel.lower().endswith(".jsonl"):
            for line in raw.decode("utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    bs = rec.get("blendshapes") if isinstance(rec.get("blendshapes"), dict) else rec
                    pairs = {
                        str(k): float(v)
                        for k, v in bs.items()
                        if isinstance(v, (int, float))
                    }
                    if pairs:
                        muscles = arkit_pairs_to_face_muscle_state(pairs)
                        samples.append(
                            {
                                "subject": subj,
                                "ctx": infer_context_from_muscles(muscles),
                                "target": muscles,
                                "tag": classify_articulatory_tag(muscles),
                            }
                        )
        if (
            (
                len(samples) >= TARGET_FETCH_SAMPLES
                and len({s["subject"] for s in samples}) >= MIN_FETCH_SUBJECTS
            )
            or bytes_used >= budget_bytes
        ):
            break

    subjects = sorted({s["subject"] for s in samples})
    if len(samples) < MIN_FETCH_SAMPLES or len(subjects) < MIN_FETCH_SUBJECTS:
        return None
    return samples, {
        "dataset_id": SANJUHS_HF_REPO_ID,
        "license": license_id,
        "is_synthetic_fallback": False,
        "source_urls": [SANJUHS_HF_API_URL],
        "files_downloaded": downloaded,
        "bytes_downloaded": bytes_used,
        "speaker_count": len(subjects),
        "frame_count": len(samples),
        "fallback_reason": None,
    }


def _smoothstep(u: float) -> float:
    x = clean_unit(u)
    return x * x * (3.0 - 2.0 * x)


def generate_synthetic_arkit_benchmark(
    *,
    num_subjects: int = 5,
    frames_per_subject: int = 120,
    seed: int = 20270102,
    fallback_reason: str = "dry_run_unit_test",
) -> tuple[list[dict[str, Any]], list[list[list[float]]], dict[str, Any]]:
    """Generate a reproducible 5-subject ARKit-52 -> FaceMuscleState benchmark.

    Always honestly labeled as ``synthetic_arkit_benchmark_fallback``.
    """
    rng = random.Random(seed)
    samples: list[dict[str, Any]] = []
    sequences: list[list[list[float]]] = []

    for s_idx in range(num_subjects):
        subject_id = f"synth_subj_{s_idx}"
        # Subtle per-subject anatomical bias so LOSO CV tests real generalization.
        asym = 0.03 + 0.006 * (s_idx % 5)
        dom_sign = 1.0 if s_idx % 2 == 0 else -1.0
        smile_gain = 0.94 + 0.03 * s_idx
        jaw_gain = 0.95 + 0.025 * ((s_idx + 2) % 5)

        seq_muscles: list[list[float]] = []
        for f_idx in range(frames_per_subject):
            u = f_idx / max(1, frames_per_subject - 1)
            phase = 2.0 * math.pi * u

            # Construct diverse emotional, physiological, gaze, and speech contexts.
            bucket = f_idx % 10
            valence = 0.0
            arousal = 0.25 + 0.2 * math.sin(phase * 1.5 + s_idx * 0.3)
            dominance = 0.1 * math.cos(phase + s_idx * 0.2)
            social_smile = 0.0
            effort = 0.0
            pain = 0.0
            surprise = 0.0
            disgust = 0.0
            heart_norm = 0.2 + 0.15 * abs(math.sin(phase))
            breath_phase = 0.5 + 0.5 * math.sin(phase * 3.0)
            fatigue = 0.1 + 0.1 * u
            fear = 0.0
            gaze_x = 0.65 * math.sin(phase * 2.0 + s_idx * 0.4)
            gaze_y = 0.50 * math.cos(phase * 1.7 + s_idx * 0.2)
            speech_energy = 0.0
            speech_open = 0.0
            tag = "other"

            if bucket in (0, 1):
                # Bilabial M/B/P closure: high speech_energy, low speech_open.
                speech_energy = rng.uniform(0.72, 1.0)
                speech_open = rng.uniform(0.0, 0.12)
                valence = rng.uniform(-0.15, 0.25)
                arousal = rng.uniform(0.2, 0.55)
                tag = "bilabial"
            elif bucket == 2:
                # Labiodental F/V tuck: mid-high speech_energy, mid-low speech_open.
                speech_energy = rng.uniform(0.55, 0.85)
                speech_open = rng.uniform(0.20, 0.36)
                valence = rng.uniform(-0.1, 0.25)
                arousal = rng.uniform(0.2, 0.5)
                tag = "labiodental"
            elif bucket in (3, 4):
                # Open vowel speech pose (AH/AA).
                speech_energy = rng.uniform(0.60, 0.98)
                speech_open = rng.uniform(0.58, 0.95)
                valence = rng.uniform(-0.2, 0.4)
                arousal = rng.uniform(0.35, 0.75)
                tag = "vowel"
            elif bucket == 5:
                # Social / Duchenne smile.
                social_smile = rng.uniform(0.45, 0.98)
                valence = rng.uniform(0.45, 0.95)
                arousal = rng.uniform(0.3, 0.7)
            elif bucket == 6:
                # Anger / furrowed brow.
                valence = rng.uniform(-0.95, -0.45)
                dominance = rng.uniform(0.35, 0.95)
                arousal = rng.uniform(0.55, 0.95)
                effort = rng.uniform(0.2, 0.6)
            elif bucket == 7:
                # Surprise / wide eyes + brow lift.
                surprise = rng.uniform(0.5, 0.98)
                arousal = rng.uniform(0.65, 0.98)
                valence = rng.uniform(-0.1, 0.45)
            elif bucket == 8:
                # Disgust / nose sneer + upper lip raise.
                disgust = rng.uniform(0.45, 0.95)
                valence = rng.uniform(-0.85, -0.35)
                arousal = rng.uniform(0.4, 0.8)
            else:
                # Fear / sadness / fatigue blend.
                fear = rng.uniform(0.35, 0.90)
                valence = rng.uniform(-0.85, -0.25)
                fatigue = rng.uniform(0.2, 0.8)
                pain = rng.uniform(0.0, 0.35)

            ctx = sanitize_context(
                [
                    valence,
                    arousal,
                    dominance,
                    social_smile,
                    effort,
                    pain,
                    surprise,
                    disgust,
                    heart_norm,
                    breath_phase,
                    fatigue,
                    fear,
                    gaze_x,
                    gaze_y,
                    speech_energy,
                    speech_open,
                ]
            )

            # Build physically grounded ARKit 52 blendshapes with crisp non-linear
            # bilabial closure and labiodental tuck gates.
            bilabial_gate = _smoothstep((speech_energy - 0.55) / 0.18) * _smoothstep(
                (0.18 - speech_open) / 0.10
            )
            labiodental_gate = (
                _smoothstep((speech_energy - 0.42) / 0.14)
                * _smoothstep((speech_open - 0.13) / 0.07)
                * _smoothstep((0.44 - speech_open) / 0.08)
            )
            vowel_gate = _smoothstep((speech_open - 0.44) / 0.14) * _smoothstep(
                (speech_energy - 0.30) / 0.20
            )

            smile = clean_unit(max(social_smile, max(0.0, valence) * 0.72) * smile_gain)
            frown_neg = clean_unit(max(0.0, -valence))
            anger = clean_unit(frown_neg * max(0.0, dominance))
            sad = clean_unit(frown_neg * max(0.0, -dominance + 0.35))
            brow_up = clean_unit(surprise * 0.88 + fear * 0.65 + sad * 0.35)
            brow_down = clean_unit(anger * 0.90 + disgust * 0.55 + effort * 0.40)
            jaw_raw = (
                vowel_gate * speech_open * 0.76 * jaw_gain
                + surprise * 0.42
                + fear * 0.25
                + labiodental_gate * 0.08
                + (1.0 - bilabial_gate) * effort * 0.22
            )
            jaw_open = clean_unit(jaw_raw * (1.0 - 0.98 * bilabial_gate))

            mouth_close = clean_unit(bilabial_gate * 0.96 + labiodental_gate * 0.30)
            mouth_press = clean_unit(
                bilabial_gate * (0.72 if f_idx % 2 == 0 else 0.52)
                + anger * 0.48
                + labiodental_gate * 0.22
            )
            mouth_roll_lower = clean_unit(labiodental_gate * 0.88)
            mouth_pucker = clean_unit(bilabial_gate * 0.36 + (1.0 - vowel_gate) * 0.10 * speech_energy)
            mouth_funnel = clean_unit(surprise * 0.24 + vowel_gate * 0.28)
            blink_val = 0.85 if (f_idx % 47 == 0) else clean_unit(fatigue * 0.28)

            l_scale = 1.0 if dom_sign >= 0 else (1.0 - asym)
            r_scale = (1.0 - asym) if dom_sign >= 0 else 1.0

            arkit: dict[str, float] = {
                "browInnerUp": brow_up,
                "browOuterUpLeft": clean_unit(surprise * 0.84 * l_scale),
                "browOuterUpRight": clean_unit(surprise * 0.84 * r_scale),
                "browDownLeft": clean_unit(brow_down * l_scale),
                "browDownRight": clean_unit(brow_down * r_scale),
                "eyeWideLeft": clean_unit((surprise * 0.88 + fear * 0.72) * l_scale),
                "eyeWideRight": clean_unit((surprise * 0.88 + fear * 0.72) * r_scale),
                "eyeSquintLeft": clean_unit((smile * 0.52 + disgust * 0.46 + anger * 0.35) * l_scale),
                "eyeSquintRight": clean_unit((smile * 0.52 + disgust * 0.46 + anger * 0.35) * r_scale),
                "eyeBlinkLeft": blink_val,
                "eyeBlinkRight": blink_val,
                "noseSneerLeft": clean_unit((disgust * 0.90 + anger * 0.32) * l_scale),
                "noseSneerRight": clean_unit((disgust * 0.90 + anger * 0.32) * r_scale),
                "mouthUpperUpLeft": clean_unit((disgust * 0.72 + labiodental_gate * 0.32 + vowel_gate * 0.18) * l_scale),
                "mouthUpperUpRight": clean_unit((disgust * 0.72 + labiodental_gate * 0.32 + vowel_gate * 0.18) * r_scale),
                "mouthSmileLeft": clean_unit(smile * l_scale),
                "mouthSmileRight": clean_unit(smile * r_scale),
                "mouthDimpleLeft": clean_unit(smile * 0.28 * l_scale),
                "mouthDimpleRight": clean_unit(smile * 0.28 * r_scale),
                "mouthFrownLeft": clean_unit((sad * 0.78 + disgust * 0.38 + pain * 0.32) * l_scale),
                "mouthFrownRight": clean_unit((sad * 0.78 + disgust * 0.38 + pain * 0.32) * r_scale),
                "mouthLowerDownLeft": clean_unit((vowel_gate * 0.34 + fear * 0.28 + sad * 0.22) * l_scale),
                "mouthLowerDownRight": clean_unit((vowel_gate * 0.34 + fear * 0.28 + sad * 0.22) * r_scale),
                "mouthStretchLeft": clean_unit((fear * 0.68 + pain * 0.30) * l_scale),
                "mouthStretchRight": clean_unit((fear * 0.68 + pain * 0.30) * r_scale),
                "mouthPucker": mouth_pucker,
                "cheekSquintLeft": clean_unit((smile * 0.64 + disgust * 0.34) * l_scale),
                "cheekSquintRight": clean_unit((smile * 0.64 + disgust * 0.34) * r_scale),
                "cheekPuff": clean_unit(effort * 0.12),
                "mouthFunnel": mouth_funnel,
                "mouthRollUpper": clean_unit(bilabial_gate * 0.16),
                "mouthRollLower": mouth_roll_lower,
                "mouthPressLeft": clean_unit(mouth_press * (1.0 if bilabial_gate > 0.5 else l_scale)),
                "mouthPressRight": clean_unit(mouth_press * (1.0 if bilabial_gate > 0.5 else r_scale)),
                "mouthClose": mouth_close,
                "mouthShrugLower": clean_unit(sad * 0.45 + anger * 0.36 + labiodental_gate * 0.26 + bilabial_gate * 0.16),
                "jawOpen": jaw_open,
                "mouthShrugUpper": clean_unit(disgust * 0.62 + sad * 0.18),
                "jawForward": clean_unit(anger * 0.24 + mouth_funnel * 0.16),
                "eyeLookOutLeft": clean_unit(max(0.0, gaze_x)),
                "eyeLookInLeft": clean_unit(max(0.0, -gaze_x)),
                "eyeLookInRight": clean_unit(max(0.0, gaze_x)),
                "eyeLookOutRight": clean_unit(max(0.0, -gaze_x)),
                "eyeLookUpLeft": clean_unit(max(0.0, gaze_y)),
                "eyeLookDownLeft": clean_unit(max(0.0, -gaze_y)),
                "eyeLookUpRight": clean_unit(max(0.0, gaze_y)),
                "eyeLookDownRight": clean_unit(max(0.0, -gaze_y)),
            }

            muscles = arkit_pairs_to_face_muscle_state(arkit)
            samples.append(
                {
                    "subject": subject_id,
                    "ctx": ctx,
                    "target": muscles,
                    "tag": tag,
                }
            )
            seq_muscles.append(muscles)
        sequences.append(seq_muscles)

    provenance = {
        "dataset_id": SYNTHETIC_FALLBACK_NAME,
        "license": "synthetic-generated-internal",
        "is_synthetic_fallback": True,
        "source_urls": [],
        "files_downloaded": [],
        "bytes_downloaded": 0,
        "speaker_count": num_subjects,
        "frame_count": len(samples),
        "fallback_reason": fallback_reason,
    }
    return samples, sequences, provenance


def load_dataset(
    *,
    gpu: bool,
    dry_run_unit_test: bool,
    work_dir: Path,
) -> tuple[list[dict[str, Any]], list[list[list[float]]], dict[str, Any]]:
    if dry_run_unit_test or not gpu:
        frames_per_subj = 60 if dry_run_unit_test else 120
        reason = "dry_run_unit_test" if dry_run_unit_test else "cpu_local_mode"
        return generate_synthetic_arkit_benchmark(
            num_subjects=5,
            frames_per_subject=frames_per_subj,
            fallback_reason=reason,
        )

    errors: list[str] = []
    # 1. Try AI-SPEAK (CC-BY-4.0, Zenodo 20310208)
    try:
        res = _try_fetch_ai_speak_zenodo(work_dir / "ai_speak", budget_bytes=MAX_DOWNLOAD_BYTES)
        if res is not None:
            samples, prov = res
            sequences = _group_sequences_by_subject(samples)
            return samples, sequences, prov
        errors.append(
            f"AI-SPEAK Zenodo record 20310208 returned fewer than {MIN_FETCH_SAMPLES} "
            f"usable ARKit frames across at least {MIN_FETCH_SUBJECTS} subjects"
        )
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, zipfile.BadZipFile) as exc:
        errors.append(f"AI-SPEAK Zenodo fetch failed: {exc}")

    # 2. Try sanjuhs/audio-to-blendshapes-longer-dataset (MIT, HuggingFace)
    try:
        res = _try_fetch_sanjuhs_hf(budget_bytes=MAX_DOWNLOAD_BYTES)
        if res is not None:
            samples, prov = res
            sequences = _group_sequences_by_subject(samples)
            return samples, sequences, prov
        errors.append(
            f"sanjuhs HF dataset returned fewer than {MIN_FETCH_SAMPLES} usable ARKit "
            f"CSV/JSON/JSONL frames across at least {MIN_FETCH_SUBJECTS} subjects"
        )
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        errors.append(f"sanjuhs HF fetch failed: {exc}")

    # 3. Honest synthetic fallback (NEVER mislabeled as real AI-SPEAK).
    return generate_synthetic_arkit_benchmark(
        num_subjects=5,
        frames_per_subject=180,
        fallback_reason="; ".join(errors),
    )


def _group_sequences_by_subject(samples: list[dict[str, Any]]) -> list[list[list[float]]]:
    by_subj: dict[str, list[list[float]]] = {}
    for s in samples:
        by_subj.setdefault(s["subject"], []).append(s["target"])
    return list(by_subj.values())


# ---------------------------------------------------------------------------
# Training backends (PyTorch GPU / NumPy / pure Python stdlib)
# ---------------------------------------------------------------------------

def _compute_stats(ctxs: list[list[float]]) -> tuple[list[float], list[float]]:
    n = max(1, len(ctxs))
    mean = [sum(row[i] for row in ctxs) / n for i in range(FACE_CONTEXT_DIM)]
    std = []
    for i in range(FACE_CONTEXT_DIM):
        var = sum((row[i] - mean[i]) ** 2 for row in ctxs) / n
        s = math.sqrt(var)
        std.append(s if (math.isfinite(s) and s > 1e-3) else 1.0)
    return mean, std


def _train_torch(
    samples: list[dict[str, Any]],
    *,
    epochs: int,
    seed: int,
    use_gpu: bool,
    lr: float = 0.012,
    weight_decay: float = 1e-4,
) -> tuple[dict[str, Any], list[float], str]:
    assert _torch is not None
    _torch.manual_seed(seed)
    device = _torch.device(
        "cuda"
        if (use_gpu and _torch.cuda.is_available())
        else ("mps" if (use_gpu and hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available()) else "cpu")
    )

    ctxs = [s["ctx"] for s in samples]
    targets = [s["target"] for s in samples]
    tags = [s["tag"] for s in samples]
    in_mean, in_std = _compute_stats(ctxs)

    x_t = _torch.tensor(ctxs, dtype=_torch.float32, device=device)
    mean_t = _torch.tensor(in_mean, dtype=_torch.float32, device=device)
    std_t = _torch.tensor(in_std, dtype=_torch.float32, device=device)
    xn = (x_t - mean_t) / std_t
    y_t = _torch.tensor(targets, dtype=_torch.float32, device=device)

    bilabial_mask = _torch.tensor(
        [1.0 if t == "bilabial" else 0.0 for t in tags],
        dtype=_torch.float32,
        device=device,
    )
    labiodental_mask = _torch.tensor(
        [1.0 if t == "labiodental" else 0.0 for t in tags],
        dtype=_torch.float32,
        device=device,
    )

    lim1 = math.sqrt(6.0 / (FACE_CONTEXT_DIM + FACE_HIDDEN_DIM))
    lim2 = math.sqrt(6.0 / (FACE_HIDDEN_DIM + FACE_MUSCLE_CHANNELS))
    w1 = _torch.empty(FACE_HIDDEN_DIM, FACE_CONTEXT_DIM, device=device).uniform_(-lim1, lim1).requires_grad_(True)
    b1 = _torch.zeros(FACE_HIDDEN_DIM, device=device, requires_grad=True)
    w2 = _torch.empty(FACE_MUSCLE_CHANNELS, FACE_HIDDEN_DIM, device=device).uniform_(-lim2, lim2).requires_grad_(True)
    b2 = _torch.zeros(FACE_MUSCLE_CHANNELS, device=device, requires_grad=True)

    opt = _torch.optim.Adam([w1, b1, w2, b2], lr=lr, weight_decay=weight_decay)
    loss_curve: list[float] = []
    bilabial_denom = bilabial_mask.sum().clamp_min(1.0)
    labiodental_denom = labiodental_mask.sum().clamp_min(1.0)

    for _ in range(max(1, epochs)):
        opt.zero_grad()
        h = _torch.tanh(xn @ w1.t() + b1)
        pred = h @ w2.t() + b2
        mse = ((pred - y_t) ** 2).mean()

        # Bilabial M/B/P closure loss: suppress jaw_open, boost lips_together & lip_press.
        jaw_err = _torch.relu(pred[:, IDX_JAW_OPEN] - 0.03) ** 2 + (
            pred[:, IDX_JAW_OPEN] - y_t[:, IDX_JAW_OPEN]
        ) ** 2
        seal_err = (
            _torch.relu(0.92 - pred[:, IDX_LIPS_TOGETHER_L]) ** 2
            + _torch.relu(0.92 - pred[:, IDX_LIPS_TOGETHER_R]) ** 2
            + 0.5 * (pred[:, IDX_LIP_PRESS_L] - y_t[:, IDX_LIP_PRESS_L]) ** 2
            + 0.5 * (pred[:, IDX_LIP_PRESS_R] - y_t[:, IDX_LIP_PRESS_R]) ** 2
        )
        bilabial_loss = ((jaw_err * 2.5 + seal_err * 1.8) * bilabial_mask).sum() / bilabial_denom

        # Labiodental F/V tuck loss: raise roll_lower_lip.
        roll_err = (
            _torch.relu(0.82 - pred[:, IDX_ROLL_LOWER_LIP_L]) ** 2
            + _torch.relu(0.82 - pred[:, IDX_ROLL_LOWER_LIP_R]) ** 2
            + 0.5 * (pred[:, IDX_ROLL_LOWER_LIP_L] - y_t[:, IDX_ROLL_LOWER_LIP_L]) ** 2
            + 0.5 * (pred[:, IDX_ROLL_LOWER_LIP_R] - y_t[:, IDX_ROLL_LOWER_LIP_R]) ** 2
        )
        labiodental_loss = (roll_err * 2.0 * labiodental_mask).sum() / labiodental_denom

        loss = mse + 0.15 * bilabial_loss + 0.15 * labiodental_loss
        loss.backward()
        opt.step()
        loss_curve.append(float(loss.detach().cpu().item()))

    model = {
        "in_mean": in_mean,
        "in_std": in_std,
        "w1": [float(v) for v in w1.detach().cpu().reshape(-1).tolist()],
        "b1": [float(v) for v in b1.detach().cpu().tolist()],
        "w2": [float(v) for v in w2.detach().cpu().reshape(-1).tolist()],
        "b2": [float(v) for v in b2.detach().cpu().tolist()],
    }
    return model, loss_curve, f"torch:{device.type}"


def _train_numpy(
    samples: list[dict[str, Any]],
    *,
    epochs: int,
    seed: int,
    lr: float = 0.015,
    weight_decay: float = 1e-4,
) -> tuple[dict[str, Any], list[float], str]:
    assert _np is not None
    rng = _np.random.default_rng(seed)
    n = len(samples)
    ctxs = _np.array([s["ctx"] for s in samples], dtype=_np.float64)
    y = _np.array([s["target"] for s in samples], dtype=_np.float64)
    in_mean = ctxs.mean(axis=0)
    in_std = ctxs.std(axis=0)
    in_std = _np.where(_np.isfinite(in_std) & (in_std > 1e-3), in_std, 1.0)
    xn = (ctxs - in_mean) / in_std

    bilabial_idx = _np.array([i for i, s in enumerate(samples) if s["tag"] == "bilabial"], dtype=int)
    labiodental_idx = _np.array([i for i, s in enumerate(samples) if s["tag"] == "labiodental"], dtype=int)

    lim1 = math.sqrt(6.0 / (FACE_CONTEXT_DIM + FACE_HIDDEN_DIM))
    lim2 = math.sqrt(6.0 / (FACE_HIDDEN_DIM + FACE_MUSCLE_CHANNELS))
    w1 = rng.uniform(-lim1, lim1, size=(FACE_HIDDEN_DIM, FACE_CONTEXT_DIM))
    b1 = _np.zeros(FACE_HIDDEN_DIM, dtype=_np.float64)
    w2 = rng.uniform(-lim2, lim2, size=(FACE_MUSCLE_CHANNELS, FACE_HIDDEN_DIM))
    b2 = _np.zeros(FACE_MUSCLE_CHANNELS, dtype=_np.float64)

    params = [w1, b1, w2, b2]
    m_s = [_np.zeros_like(p) for p in params]
    v_s = [_np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    inv_no = 2.0 / max(1, n * FACE_MUSCLE_CHANNELS)
    loss_curve: list[float] = []

    for ep in range(1, max(1, epochs) + 1):
        h = _np.tanh(xn @ w1.T + b1)
        pred = h @ w2.T + b2
        diff = pred - y
        mse = float(_np.mean(diff * diff))
        dpred = diff * inv_no

        bilab_loss = 0.0
        if len(bilabial_idx) > 0:
            scale = 0.15 / len(bilabial_idx)
            pj = pred[bilabial_idx, IDX_JAW_OPEN]
            yj = y[bilabial_idx, IDX_JAW_OPEN]
            over_j = _np.maximum(0.0, pj - 0.03)
            bilab_loss += float(_np.mean(2.5 * (over_j * over_j + (pj - yj) ** 2)))
            dpred[bilabial_idx, IDX_JAW_OPEN] += scale * 5.0 * (over_j + (pj - yj))

            for idx_lt in (IDX_LIPS_TOGETHER_L, IDX_LIPS_TOGETHER_R):
                p_lt = pred[bilabial_idx, idx_lt]
                short = _np.maximum(0.0, 0.92 - p_lt)
                bilab_loss += float(_np.mean(1.8 * short * short))
                dpred[bilabial_idx, idx_lt] -= scale * 3.6 * short

            for idx_lp in (IDX_LIP_PRESS_L, IDX_LIP_PRESS_R):
                err_lp = pred[bilabial_idx, idx_lp] - y[bilabial_idx, idx_lp]
                bilab_loss += float(_np.mean(0.9 * err_lp * err_lp))
                dpred[bilabial_idx, idx_lp] += scale * 1.8 * err_lp

        labio_loss = 0.0
        if len(labiodental_idx) > 0:
            scale = 0.15 / len(labiodental_idx)
            for idx_rl in (IDX_ROLL_LOWER_LIP_L, IDX_ROLL_LOWER_LIP_R):
                p_rl = pred[labiodental_idx, idx_rl]
                y_rl = y[labiodental_idx, idx_rl]
                short = _np.maximum(0.0, 0.82 - p_rl)
                err_rl = p_rl - y_rl
                labio_loss += float(_np.mean(2.0 * (short * short + 0.5 * err_rl * err_rl)))
                dpred[labiodental_idx, idx_rl] += scale * (2.0 * err_rl - 4.0 * short)

        loss_curve.append(mse + 0.15 * bilab_loss + 0.15 * labio_loss)

        gw2 = dpred.T @ h + weight_decay * w2
        gb2 = dpred.sum(axis=0)
        dh = (dpred @ w2) * (1.0 - h * h)
        gw1 = dh.T @ xn + weight_decay * w1
        gb1 = dh.sum(axis=0)

        bc1 = 1.0 - beta1**ep
        bc2 = 1.0 - beta2**ep
        for p, g, m, v in zip(params, (gw1, gb1, gw2, gb2), m_s, v_s):
            m[:] = beta1 * m + (1.0 - beta1) * g
            v[:] = beta2 * v + (1.0 - beta2) * (g * g)
            p[:] -= lr * (m / bc1) / (_np.sqrt(v / bc2) + eps)

    model = {
        "in_mean": [float(v) for v in in_mean.tolist()],
        "in_std": [float(v) for v in in_std.tolist()],
        "w1": [float(v) for v in w1.reshape(-1).tolist()],
        "b1": [float(v) for v in b1.tolist()],
        "w2": [float(v) for v in w2.reshape(-1).tolist()],
        "b2": [float(v) for v in b2.tolist()],
    }
    return model, loss_curve, "numpy:cpu"


def _train_stdlib(
    samples: list[dict[str, Any]],
    *,
    epochs: int,
    seed: int,
    lr: float = 0.022,
    weight_decay: float = 1e-4,
) -> tuple[dict[str, Any], list[float], str]:
    """Pure Python stdlib Xavier + Adam trainer with bilabial & labiodental losses."""
    rng = random.Random(seed)
    n = len(samples)
    if n == 0:
        return (
            {
                "in_mean": [0.0] * FACE_CONTEXT_DIM,
                "in_std": [1.0] * FACE_CONTEXT_DIM,
                "w1": [0.0] * (FACE_HIDDEN_DIM * FACE_CONTEXT_DIM),
                "b1": [0.0] * FACE_HIDDEN_DIM,
                "w2": [0.0] * (FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM),
                "b2": [0.0] * FACE_MUSCLE_CHANNELS,
            },
            [],
            "stdlib:cpu",
        )

    ctxs = [s["ctx"] for s in samples]
    targets = [s["target"] for s in samples]
    tags = [s["tag"] for s in samples]
    in_mean, in_std = _compute_stats(ctxs)
    xn = [
        [(row[i] - in_mean[i]) / in_std[i] for i in range(FACE_CONTEXT_DIM)]
        for row in ctxs
    ]

    lim1 = math.sqrt(6.0 / (FACE_CONTEXT_DIM + FACE_HIDDEN_DIM))
    lim2 = math.sqrt(6.0 / (FACE_HIDDEN_DIM + FACE_MUSCLE_CHANNELS))
    w1 = [rng.uniform(-lim1, lim1) for _ in range(FACE_HIDDEN_DIM * FACE_CONTEXT_DIM)]
    b1 = [0.0] * FACE_HIDDEN_DIM
    w2 = [rng.uniform(-lim2, lim2) for _ in range(FACE_MUSCLE_CHANNELS * FACE_HIDDEN_DIM)]
    b2 = [0.0] * FACE_MUSCLE_CHANNELS

    n_w1 = len(w1)
    n_w2 = len(w2)
    mw1 = [0.0] * n_w1
    vw1 = [0.0] * n_w1
    mb1 = [0.0] * FACE_HIDDEN_DIM
    vb1 = [0.0] * FACE_HIDDEN_DIM
    mw2 = [0.0] * n_w2
    vw2 = [0.0] * n_w2
    mb2 = [0.0] * FACE_MUSCLE_CHANNELS
    vb2 = [0.0] * FACE_MUSCLE_CHANNELS

    n_bilab = sum(1 for t in tags if t == "bilabial")
    n_labio = sum(1 for t in tags if t == "labiodental")
    bilab_scale = (0.15 / n_bilab) if n_bilab > 0 else 0.0
    labio_scale = (0.15 / n_labio) if n_labio > 0 else 0.0
    inv_no = 2.0 / (n * FACE_MUSCLE_CHANNELS)
    inv_n_total = 1.0 / (n * FACE_MUSCLE_CHANNELS)

    tanh = math.tanh
    sqrt = math.sqrt
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    loss_curve: list[float] = []

    for ep in range(1, max(1, epochs) + 1):
        gw1 = [0.0] * n_w1
        gb1 = [0.0] * FACE_HIDDEN_DIM
        gw2 = [0.0] * n_w2
        gb2 = [0.0] * FACE_MUSCLE_CHANNELS
        mse_sum = 0.0
        bilab_sum = 0.0
        labio_sum = 0.0

        for idx in range(n):
            xi = xn[idx]
            yi = targets[idx]
            tag = tags[idx]

            # Forward hidden
            h = [0.0] * FACE_HIDDEN_DIM
            for j in range(FACE_HIDDEN_DIM):
                off = j * FACE_CONTEXT_DIM
                s = b1[j]
                for i in range(FACE_CONTEXT_DIM):
                    s += w1[off + i] * xi[i]
                h[j] = tanh(s)

            # Forward output + loss gradient
            pred = [0.0] * FACE_MUSCLE_CHANNELS
            dpred = [0.0] * FACE_MUSCLE_CHANNELS
            for k in range(FACE_MUSCLE_CHANNELS):
                off = k * FACE_HIDDEN_DIM
                s = b2[k]
                for j in range(FACE_HIDDEN_DIM):
                    s += w2[off + j] * h[j]
                pred[k] = s
                diff = s - yi[k]
                mse_sum += diff * diff
                dpred[k] = diff * inv_no

            if tag == "bilabial":
                pj = pred[IDX_JAW_OPEN]
                yj = yi[IDX_JAW_OPEN]
                over_j = pj - 0.03 if pj > 0.03 else 0.0
                diff_j = pj - yj
                bilab_sum += 2.5 * (over_j * over_j + diff_j * diff_j)
                dpred[IDX_JAW_OPEN] += bilab_scale * 5.0 * (over_j + diff_j)

                for idx_lt in (IDX_LIPS_TOGETHER_L, IDX_LIPS_TOGETHER_R):
                    p_lt = pred[idx_lt]
                    if p_lt < 0.92:
                        short = 0.92 - p_lt
                        bilab_sum += 1.8 * short * short
                        dpred[idx_lt] -= bilab_scale * 3.6 * short

                for idx_lp in (IDX_LIP_PRESS_L, IDX_LIP_PRESS_R):
                    diff_lp = pred[idx_lp] - yi[idx_lp]
                    bilab_sum += 0.9 * diff_lp * diff_lp
                    dpred[idx_lp] += bilab_scale * 1.8 * diff_lp

            elif tag == "labiodental":
                for idx_rl in (IDX_ROLL_LOWER_LIP_L, IDX_ROLL_LOWER_LIP_R):
                    p_rl = pred[idx_rl]
                    short = 0.82 - p_rl if p_rl < 0.82 else 0.0
                    diff_rl = p_rl - yi[idx_rl]
                    labio_sum += 2.0 * (short * short + 0.5 * diff_rl * diff_rl)
                    dpred[idx_rl] += labio_scale * (2.0 * diff_rl - 4.0 * short)

            # Backward layer 2 and accumulate dh
            dh = [0.0] * FACE_HIDDEN_DIM
            for k in range(FACE_MUSCLE_CHANNELS):
                dk = dpred[k]
                if dk == 0.0:
                    continue
                gb2[k] += dk
                off = k * FACE_HIDDEN_DIM
                for j in range(FACE_HIDDEN_DIM):
                    gw2[off + j] += dk * h[j]
                    dh[j] += dk * w2[off + j]

            # Backward tanh + layer 1
            for j in range(FACE_HIDDEN_DIM):
                hj = h[j]
                dz = dh[j] * (1.0 - hj * hj)
                if dz == 0.0:
                    continue
                gb1[j] += dz
                off = j * FACE_CONTEXT_DIM
                for i in range(FACE_CONTEXT_DIM):
                    gw1[off + i] += dz * xi[i]

        total_loss = (
            mse_sum * inv_n_total
            + (bilab_scale * bilab_sum if n_bilab > 0 else 0.0)
            + (labio_scale * labio_sum if n_labio > 0 else 0.0)
        )
        loss_curve.append(total_loss)

        # Adam updates with L2 weight decay on weights only.
        step_lr = lr * sqrt(1.0 - beta2**ep) / (1.0 - beta1**ep)
        for i in range(n_w1):
            g = gw1[i] + weight_decay * w1[i]
            m = beta1 * mw1[i] + (1.0 - beta1) * g
            v = beta2 * vw1[i] + (1.0 - beta2) * g * g
            mw1[i] = m
            vw1[i] = v
            w1[i] -= step_lr * m / (sqrt(v) + eps)
        for i in range(FACE_HIDDEN_DIM):
            g = gb1[i]
            m = beta1 * mb1[i] + (1.0 - beta1) * g
            v = beta2 * vb1[i] + (1.0 - beta2) * g * g
            mb1[i] = m
            vb1[i] = v
            b1[i] -= step_lr * m / (sqrt(v) + eps)
        for i in range(n_w2):
            g = gw2[i] + weight_decay * w2[i]
            m = beta1 * mw2[i] + (1.0 - beta1) * g
            v = beta2 * vw2[i] + (1.0 - beta2) * g * g
            mw2[i] = m
            vw2[i] = v
            w2[i] -= step_lr * m / (sqrt(v) + eps)
        for i in range(FACE_MUSCLE_CHANNELS):
            g = gb2[i]
            m = beta1 * mb2[i] + (1.0 - beta1) * g
            v = beta2 * vb2[i] + (1.0 - beta2) * g * g
            mb2[i] = m
            vb2[i] = v
            b2[i] -= step_lr * m / (sqrt(v) + eps)

    return (
        {
            "in_mean": in_mean,
            "in_std": in_std,
            "w1": w1,
            "b1": b1,
            "w2": w2,
            "b2": b2,
        },
        loss_curve,
        "stdlib:cpu",
    )


def train_face_instinct(
    samples: list[dict[str, Any]],
    *,
    epochs: int,
    seed: int,
    use_gpu: bool,
) -> tuple[dict[str, Any], list[float], str]:
    if use_gpu and _torch is not None:
        return _train_torch(samples, epochs=epochs, seed=seed, use_gpu=True)
    if _np is not None:
        return _train_numpy(samples, epochs=epochs, seed=seed)
    return _train_stdlib(samples, epochs=epochs, seed=seed)


# ---------------------------------------------------------------------------
# Baseline: inverse-distance kNN linear pose-blend & metrics
# ---------------------------------------------------------------------------

def fit_knn_blend_baseline(
    train_samples: list[dict[str, Any]],
    k: int = 5,
) -> dict[str, Any]:
    ctxs = [s["ctx"] for s in train_samples]
    targets = [s["target"] for s in train_samples]
    in_mean, in_std = _compute_stats(ctxs)
    xn = [
        [(row[i] - in_mean[i]) / in_std[i] for i in range(FACE_CONTEXT_DIM)]
        for row in ctxs
    ]
    return {
        "k": max(1, min(k, len(train_samples))),
        "in_mean": in_mean,
        "in_std": in_std,
        "xn": xn,
        "targets": targets,
    }


def predict_knn_blend(baseline: dict[str, Any], ctx: list[float]) -> list[float]:
    raw = sanitize_context(ctx)
    in_mean = baseline["in_mean"]
    in_std = baseline["in_std"]
    xq = [(raw[i] - in_mean[i]) / in_std[i] for i in range(FACE_CONTEXT_DIM)]

    dists: list[tuple[float, int]] = []
    for idx, xr in enumerate(baseline["xn"]):
        d2 = 0.0
        for i in range(FACE_CONTEXT_DIM):
            diff = xq[i] - xr[i]
            d2 += diff * diff
        dists.append((math.sqrt(d2), idx))
    dists.sort(key=lambda pair: pair[0])

    k = baseline["k"]
    neighbors = dists[:k]
    weights = [1.0 / (d + 1e-4) for d, _ in neighbors]
    w_sum = sum(weights)
    out = [0.0] * FACE_MUSCLE_CHANNELS
    targets = baseline["targets"]
    for w, (_, idx) in zip(weights, neighbors):
        nw = w / w_sum
        ty = targets[idx]
        for c in range(FACE_MUSCLE_CHANNELS):
            out[c] += nw * ty[c]
    return sanitize_muscles(out)


def compute_regression_metrics(
    preds: list[list[float]],
    truths: list[list[float]],
) -> tuple[float, float, float]:
    """Return (mae, rmse, pearson_r) pooled over all frames and 65 channels."""
    if not preds or len(preds) != len(truths):
        return 0.0, 0.0, 0.0
    n = len(preds) * FACE_MUSCLE_CHANNELS
    abs_err = 0.0
    sq_err = 0.0
    sum_p = 0.0
    sum_t = 0.0
    sum_pp = 0.0
    sum_tt = 0.0
    sum_pt = 0.0
    for p_row, t_row in zip(preds, truths):
        for c in range(FACE_MUSCLE_CHANNELS):
            pv = p_row[c]
            tv = t_row[c]
            d = pv - tv
            abs_err += abs(d)
            sq_err += d * d
            sum_p += pv
            sum_t += tv
            sum_pp += pv * pv
            sum_tt += tv * tv
            sum_pt += pv * tv
    mae = abs_err / n
    rmse = math.sqrt(sq_err / n)
    mp = sum_p / n
    mt = sum_t / n
    vp = sum_pp - n * mp * mp
    vt = sum_tt - n * mt * mt
    if vp <= 1e-12 or vt <= 1e-12:
        r = 0.0
    else:
        r = (sum_pt - n * mp * mt) / math.sqrt(vp * vt)
        r = max(-1.0, min(1.0, r))
    return mae, rmse, r


def compute_bilabial_seal_rate(
    preds: list[list[float]],
    tags: list[str],
) -> float:
    bilab_total = 0
    bilab_sealed = 0
    for pred, tag in zip(preds, tags):
        if tag != "bilabial":
            continue
        bilab_total += 1
        if (
            pred[IDX_LIPS_TOGETHER_L] >= 0.80
            and pred[IDX_LIPS_TOGETHER_R] >= 0.80
            and pred[IDX_JAW_OPEN] <= 0.12
        ):
            bilab_sealed += 1
    if bilab_total == 0:
        return 0.0
    return bilab_sealed / bilab_total


def compute_labiodental_tuck_rate(
    preds: list[list[float]],
    tags: list[str],
) -> float:
    total = 0
    tucked = 0
    for pred, tag in zip(preds, tags):
        if tag != "labiodental":
            continue
        total += 1
        if (
            pred[IDX_ROLL_LOWER_LIP_L] >= 0.65
            and pred[IDX_ROLL_LOWER_LIP_R] >= 0.65
        ):
            tucked += 1
    if total == 0:
        return 0.0
    return tucked / total


def build_loso_folds(samples: list[dict[str, Any]], max_folds: int = 5) -> list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]]:
    """Build Leave-One-Subject-Out (LOSO) folds (capped at 5 balanced groups)."""
    subjects = sorted({s["subject"] for s in samples})
    if len(subjects) < 2:
        raise ValueError("LOSO cross-validation requires at least 2 distinct subjects")

    if len(subjects) <= max_folds:
        fold_groups = [[subj] for subj in subjects]
    else:
        fold_groups = [[] for _ in range(max_folds)]
        for i, subj in enumerate(subjects):
            fold_groups[i % max_folds].append(subj)

    folds: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    for idx, held_out in enumerate(fold_groups):
        held_set = set(held_out)
        train = [s for s in samples if s["subject"] not in held_set]
        test = [s for s in samples if s["subject"] in held_set]
        if not train or not test:
            continue
        label = held_out[0] if len(held_out) == 1 else f"group_{idx}({len(held_out)}_subjects)"
        folds.append((label, train, test))
    return folds


def run_training_pipeline(
    *,
    gpu: bool = False,
    epochs: int = 80,
    out_dir: str | Path = ".",
    dry_run_unit_test: bool = False,
    seed: int = 20270102,
) -> dict[str, Any]:
    t0 = time.monotonic()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    samples, sequences, provenance = load_dataset(
        gpu=gpu,
        dry_run_unit_test=dry_run_unit_test,
        work_dir=out_path / "_cache",
    )

    folds = build_loso_folds(samples, max_folds=5)
    loso_folds: list[dict[str, Any]] = []
    pooled_instinct_preds: list[list[float]] = []
    pooled_blend_preds: list[list[float]] = []
    pooled_truths: list[list[float]] = []
    pooled_tags: list[str] = []
    backend_used = "stdlib:cpu"

    for fold_idx, (held_out_label, train_s, test_s) in enumerate(folds):
        fold_model, _, backend_used = train_face_instinct(
            train_s,
            epochs=epochs,
            seed=seed + fold_idx * 97,
            use_gpu=gpu,
        )
        knn = fit_knn_blend_baseline(train_s, k=5)

        fold_ip = [predict_model(fold_model, s["ctx"]) for s in test_s]
        fold_bp = [predict_knn_blend(knn, s["ctx"]) for s in test_s]
        fold_y = [s["target"] for s in test_s]
        fold_tags = [s["tag"] for s in test_s]

        i_mae, i_rmse, i_r = compute_regression_metrics(fold_ip, fold_y)
        b_mae, b_rmse, b_r = compute_regression_metrics(fold_bp, fold_y)
        seal_rate = compute_bilabial_seal_rate(fold_ip, fold_tags)
        tuck_rate = compute_labiodental_tuck_rate(fold_ip, fold_tags)

        loso_folds.append(
            {
                "fold": fold_idx,
                "held_out": held_out_label,
                "train_frames": len(train_s),
                "test_frames": len(test_s),
                "instinct_mae": round(i_mae, 6),
                "blend_mae": round(b_mae, 6),
                "instinct_rmse": round(i_rmse, 6),
                "blend_rmse": round(b_rmse, 6),
                "instinct_pearson_r": round(i_r, 6),
                "blend_pearson_r": round(b_r, 6),
                "bilabial_seal_rate": round(seal_rate, 6),
                "labiodental_tuck_rate": round(tuck_rate, 6),
                "beats_blend": bool(i_mae < b_mae),
            }
        )

        pooled_instinct_preds.extend(fold_ip)
        pooled_blend_preds.extend(fold_bp)
        pooled_truths.extend(fold_y)
        pooled_tags.extend(fold_tags)

    instinct_mae, instinct_rmse, instinct_r = compute_regression_metrics(
        pooled_instinct_preds, pooled_truths
    )
    blend_mae, blend_rmse, blend_r = compute_regression_metrics(
        pooled_blend_preds, pooled_truths
    )
    bilabial_seal_rate = compute_bilabial_seal_rate(pooled_instinct_preds, pooled_tags)
    labiodental_tuck_rate = compute_labiodental_tuck_rate(pooled_instinct_preds, pooled_tags)
    beats_blend = bool(instinct_mae < blend_mae)

    # Train final model on full dataset and calibrate per-channel inertia.
    final_model, loss_curve, backend_used = train_face_instinct(
        samples,
        epochs=epochs,
        seed=seed,
        use_gpu=gpu,
    )
    tau_s, channel_tau_s = calibrate_channel_tau_s(sequences, dt_s=1.0 / 30.0)

    sources_label = (
        f"{provenance['dataset_id']} ({provenance['license']})"
        if not provenance["is_synthetic_fallback"]
        else SYNTHETIC_FALLBACK_NAME
    )

    blob = pack_fpface01_bytes(
        sources=sources_label,
        tau_s=tau_s,
        in_mean=final_model["in_mean"],
        in_std=final_model["in_std"],
        w1=final_model["w1"],
        b1=final_model["b1"],
        w2=final_model["w2"],
        b2=final_model["b2"],
        channel_tau_s=channel_tau_s,
    )
    # Self-verify exact Rust wire contract before committing to disk.
    decoded = parse_fpface01_bytes(blob)
    assert decoded["version"] == FACE_INSTINCT_VERSION

    model_path = out_path / "face_w5.fpface01"
    model_path.write_bytes(blob)
    sha256_hex = hashlib.sha256(blob).hexdigest()
    elapsed_s = time.monotonic() - t0

    metrics: dict[str, Any] = {
        "model_path": str(model_path),
        "model_bytes": len(blob),
        "sha256": sha256_hex,
        "format_magic": FACE_INSTINCT_MAGIC.decode("ascii"),
        "format_version": FACE_INSTINCT_VERSION,
        "architecture": f"{FACE_CONTEXT_DIM}->{FACE_HIDDEN_DIM}->{FACE_MUSCLE_CHANNELS}",
        "backend": backend_used,
        "epochs": epochs,
        "tau_s": round(tau_s, 6),
        "channel_tau_s_min": round(min(channel_tau_s), 6),
        "channel_tau_s_max": round(max(channel_tau_s), 6),
        "instinct_mae": round(instinct_mae, 6),
        "blend_mae": round(blend_mae, 6),
        "instinct_rmse": round(instinct_rmse, 6),
        "blend_rmse": round(blend_rmse, 6),
        "instinct_pearson_r": round(instinct_r, 6),
        "blend_pearson_r": round(blend_r, 6),
        "bilabial_seal_rate": round(bilabial_seal_rate, 6),
        "labiodental_tuck_rate": round(labiodental_tuck_rate, 6),
        "beats_blend": beats_blend,
        "loss_curve": [round(float(v), 6) for v in loss_curve],
        "loso_folds": loso_folds,
        "dataset_provenance": provenance,
        "elapsed_s": round(elapsed_s, 4),
    }

    metrics_path = out_path / "face_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and pack an FPFACE01 v2 facial-muscle instinct controller."
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Attempt downloading real commercial-clean data and use GPU acceleration if available.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=120,
        help="Training epochs per LOSO fold and final model (default: 120).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=".",
        help="Output directory for face_w5.fpface01 and face_metrics.json.",
    )
    parser.add_argument(
        "--dry-run-unit-test",
        action="store_true",
        help="Run a fast offline synthetic benchmark pass without network downloads.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.epochs < 1:
        print("error: --epochs must be >= 1", file=sys.stderr)
        return 2
    metrics = run_training_pipeline(
        gpu=args.gpu,
        epochs=args.epochs,
        out_dir=args.out_dir,
        dry_run_unit_test=args.dry_run_unit_test,
    )
    print(
        json.dumps(
            {
                "model_path": metrics["model_path"],
                "sha256": metrics["sha256"],
                "dataset_id": metrics["dataset_provenance"]["dataset_id"],
                "is_synthetic_fallback": metrics["dataset_provenance"][
                    "is_synthetic_fallback"
                ],
                "instinct_mae": metrics["instinct_mae"],
                "blend_mae": metrics["blend_mae"],
                "beats_blend": metrics["beats_blend"],
                "bilabial_seal_rate": metrics["bilabial_seal_rate"],
                "elapsed_s": metrics["elapsed_s"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
