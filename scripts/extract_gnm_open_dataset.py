#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Two-pass Apache-2.0 Google GNM + MediaPipe open facial/body-language extractor.

Pipeline (runs headlessly on Colab or Linux/macOS with ffmpeg + python>=3.12):
  1. Fail-closed Heap-1 license gate: every input clip MUST be declared in a JSON
     manifest with an explicit commercial-safe open license
     (`CC0`, `PD`, `Public-Domain`, `CC-BY-3.0`, `CC-BY-4.0`, `Apache-2.0`, `MIT`,
     `MPL-2.0`, `Self-Recorded`, `Licensed-Commercial`) and zero `NC` / `ND` /
     `S-Lab` / `Blu-ray` / celebrity-scrape / un-cleared markers. Unlisted or
     restricted clips are rejected.
  2. Pass 1 — Fast beat-spotting via Google MediaPipe Face Landmarker (Apache-2.0):
     computes frame-wise 52 ARKit-style blendshape motion energy & gaze shifts to
     propose tight high-expression segments without running heavy 3D fitting on idle footage.
  3. Pass 2 — High-resolution fitting via Google GNM Prediction (Apache-2.0, `google/GNM`):
     extracts 383-D expression parameters (skin, asymmetric periocular, teeth/gums,
     articulated tongue, pupil dilation), 3D head pose, and mapped 68 OpenXR blendshapes
     via `OpenXRConversion` (`gnm.shape.conversion.openxr`), emitting `frames.jsonl`,
     compact `FPXR6801` binary `openxr_68.fpxr`, and `meta.json` (`training_eligible`).
  4. Privacy/style abstraction: strips absolute identity shape coefficients (`253`-D
     GNM identity vector) on export by default so only generic motion/expression timing
     curves are saved (never likeness templates).

OpenXR-68 ordering note:
  `OPENXR_68_NAMES` matches the canonical Khronos `XR_ANDROID_face_tracking` enum
  (`XrFaceParameterIndicesANDROID`, indices 0..67) in lowercase snake_case, matching
  the channel names checked by `scripts/verify-persona-gnm-mapper.py` (`jaw_drop`,
  `eyes_closed_l`, `eyes_closed_r`, `eyes_look_*`). Because `google/GNM` LiteRT
  checkpoint `metadata.json` is not bundled locally in this checkout, runtime
  consumers reading raw positional 68-float arrays from a new checkpoint MUST
  verify `verify_openxr_channel_order(metadata["output_expression_names"])`.

Local self-test (stdlib-only, zero GPU/downloads):
  python3 scripts/extract_gnm_open_dataset.py --dry-run-unit-test
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

OPENXR_FACE_BLENDSHAPES: int = 68
GNM_EXPRESSION_DIM: int = 383
GNM_IDENTITY_DIM: int = 253
HEAD_POSE_6D_DIM: int = 6
MEDIAPIPE_ARKIT_DIM: int = 52
FPXR6801_MAGIC: bytes = b"FPXR6801"
FPXR6801_HEADER_STRUCT = struct.Struct("<8sIIfI")
FPXR6801_FLAG_EYE_GAZE_POPULATED: int = 1
SHA256_CHUNK_BYTES: int = 4 * 1024 * 1024  # 4 MiB streaming read bound
VALID_LANDMARK_PRESETS: frozenset[str] = frozenset({"vit_large", "edge_xxs"})

VIDEO_EXTENSIONS: frozenset[str] = frozenset({
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
    ".m4v",
})

# Canonical Khronos XR_ANDROID_face_tracking (XrFaceParameterIndicesANDROID) order,
# indices 0..67. Indices 0..62 are facial expressions; 63..67 are tongue channels.
# Verify against checkpoint metadata["output_expression_names"] via
# verify_openxr_channel_order() before ingesting positional arrays from a new model.
OPENXR_68_NAMES: tuple[str, ...] = (
    "brow_lowerer_l",          # 0
    "brow_lowerer_r",          # 1
    "cheek_puff_l",            # 2
    "cheek_puff_r",            # 3
    "cheek_raiser_l",          # 4
    "cheek_raiser_r",          # 5
    "cheek_suck_l",            # 6
    "cheek_suck_r",            # 7
    "chin_raiser_b",           # 8
    "chin_raiser_t",           # 9
    "dimpler_l",               # 10
    "dimpler_r",               # 11
    "eyes_closed_l",           # 12
    "eyes_closed_r",           # 13
    "eyes_look_down_l",        # 14
    "eyes_look_down_r",        # 15
    "eyes_look_left_l",        # 16
    "eyes_look_left_r",        # 17
    "eyes_look_right_l",       # 18
    "eyes_look_right_r",       # 19
    "eyes_look_up_l",          # 20
    "eyes_look_up_r",          # 21
    "inner_brow_raiser_l",     # 22
    "inner_brow_raiser_r",     # 23
    "jaw_drop",                # 24
    "jaw_sideways_left",       # 25
    "jaw_sideways_right",      # 26
    "jaw_thrust",              # 27
    "lid_tightener_l",         # 28
    "lid_tightener_r",         # 29
    "lip_corner_depressor_l",  # 30
    "lip_corner_depressor_r",  # 31
    "lip_corner_puller_l",     # 32
    "lip_corner_puller_r",     # 33
    "lip_funneler_lb",         # 34
    "lip_funneler_lt",         # 35
    "lip_funneler_rb",         # 36
    "lip_funneler_rt",         # 37
    "lip_pressor_l",           # 38
    "lip_pressor_r",           # 39
    "lip_pucker_l",            # 40
    "lip_pucker_r",            # 41
    "lip_stretcher_l",         # 42
    "lip_stretcher_r",         # 43
    "lip_suck_lb",             # 44
    "lip_suck_lt",             # 45
    "lip_suck_rb",             # 46
    "lip_suck_rt",             # 47
    "lip_tightener_l",         # 48
    "lip_tightener_r",         # 49
    "lips_toward",             # 50
    "lower_lip_depressor_l",   # 51
    "lower_lip_depressor_r",   # 52
    "mouth_left",              # 53
    "mouth_right",             # 54
    "nose_wrinkler_l",         # 55
    "nose_wrinkler_r",         # 56
    "outer_brow_raiser_l",     # 57
    "outer_brow_raiser_r",     # 58
    "upper_lid_raiser_l",      # 59
    "upper_lid_raiser_r",      # 60
    "upper_lip_raiser_l",      # 61
    "upper_lip_raiser_r",      # 62
    "tongue_out",              # 63
    "tongue_left",             # 64
    "tongue_right",            # 65
    "tongue_up",               # 66
    "tongue_down",             # 67
)

OPENXR_68_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(OPENXR_68_NAMES)}

ALLOWED_LICENSES: frozenset[str] = frozenset({
    "cc0",
    "pd",
    "public-domain",
    "public domain",
    "cc-by-3.0",
    "cc-by-4.0",
    "cc by 3.0",
    "cc by 4.0",
    "apache-2.0",
    "mit",
    "mpl-2.0",
    "self-recorded",
    "licensed-commercial",
})

BLOCKED_MARKERS: tuple[str, ...] = (
    "by-nc",
    "by-nd",
    "cc-nc",
    "cc-nd",
    "non-commercial",
    "noncommercial",
    "no-deriv",
    "noderiv",
    "s-lab",
    "bluray",
    "blu-ray",
    "bdrip",
    "webrip",
    "hdtv",
    "x-games",
    "xgames",
    "nhl",
    "nba",
    "nfl",
    "espn",
    "celebrity",
    "voxceleb",
    "celebv",
    "mead",
    "crema-d",
    "gigahands",
    "core4d",
    "lafan1",
    "trumans",
    "humoto",
    "interhuman",
)

_CLIP_ID_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_-]+")


@dataclass(frozen=True)
class ClipEntry:
    clip_id: str
    path: str
    license: str
    source: str
    archetype: str = "general"
    subject_id: str = "anon"
    consent_or_url: str = ""


def _normalize_openxr_name(name: str) -> str:
    norm = name.strip().lower()
    if norm.startswith("xr_face_parameter_indices_"):
        norm = norm[len("xr_face_parameter_indices_"):]
    if norm.endswith("_android"):
        norm = norm[: -len("_android")]
    return norm


def verify_openxr_channel_order(names: list[str] | tuple[str, ...]) -> tuple[bool, list[str]]:
    """Compare checkpoint `output_expression_names` against `OPENXR_68_NAMES`."""
    if len(names) != OPENXR_FACE_BLENDSHAPES:
        return False, [f"expected {OPENXR_FACE_BLENDSHAPES} channels, got {len(names)}"]
    mismatches: list[str] = []
    for idx, (got, exp) in enumerate(zip(names, OPENXR_68_NAMES)):
        if _normalize_openxr_name(got) != exp:
            mismatches.append(f"idx {idx}: expected '{exp}', got '{got}'")
    return not mismatches, mismatches


def validate_clip_license(entry: ClipEntry) -> tuple[bool, str]:
    """Fail-closed Heap-1 commercial-safe license validator."""
    lic = entry.license.strip().lower()
    if not lic or lic not in ALLOWED_LICENSES:
        return False, f"license '{entry.license}' is not in Heap-1 commercial-safe allowlist"
    hay = f"{entry.clip_id} {entry.path} {entry.source} {entry.consent_or_url}".lower()
    for marker in BLOCKED_MARKERS:
        if marker in hay:
            return False, f"blocked restricted/copyrighted marker '{marker}' detected"
    if not entry.consent_or_url.strip():
        return False, "missing provenance URL or performer consent reference"
    if not entry.path.strip() or not entry.source.strip():
        return False, "missing clip path or source"
    if not entry.clip_id or _CLIP_ID_SANITIZE_RE.search(entry.clip_id):
        return False, "clip_id must contain only ASCII letters, digits, hyphens or underscores"
    return True, "ok"


def _make_clip_id(rel_path: Path, used_ids: set[str]) -> str:
    raw = str(rel_path.with_suffix("")).replace("\\", "/").replace("/", "__")
    base = _CLIP_ID_SANITIZE_RE.sub("_", raw).strip("_") or "clip"
    clip_id = base
    if clip_id in used_ids:
        digest = hashlib.sha256(str(rel_path).encode("utf-8")).hexdigest()[:8]
        clip_id = f"{base}_{digest}"
    used_ids.add(clip_id)
    return clip_id


def build_manifest_from_dir(
    media_dir: Path,
    *,
    license_name: str,
    source: str,
    consent_or_url: str,
    out_path: Path,
    archetype: str = "general",
    subject_id: str = "anon",
) -> list[ClipEntry]:
    """Index clean open/self-recorded video files under `media_dir` into a manifest.

    Strictly fail-closed: invalid license, missing provenance/consent, empty folder,
    or any clip matching `BLOCKED_MARKERS` raises `ValueError` without writing `out_path`.
    """
    if not media_dir.exists() or not media_dir.is_dir():
        raise FileNotFoundError(f"media directory does not exist: {media_dir}")

    # Validate license/provenance header up front before scanning.
    header_ok, header_reason = validate_clip_license(
        ClipEntry(
            clip_id="manifest_header",
            path=str(media_dir),
            license=license_name,
            source=source,
            archetype=archetype,
            subject_id=subject_id,
            consent_or_url=consent_or_url,
        )
    )
    if not header_ok:
        raise ValueError(f"manifest rejected (fail-closed): {header_reason}")

    candidates = sorted(
        p for p in media_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not candidates:
        raise ValueError(
            f"no video files ({', '.join(sorted(VIDEO_EXTENSIONS))}) found under {media_dir}"
        )

    entries: list[ClipEntry] = []
    rejected: list[str] = []
    used_ids: set[str] = set()
    for clip in candidates:
        rel = clip.relative_to(media_dir)
        entry = ClipEntry(
            clip_id=_make_clip_id(rel, used_ids),
            path=str(clip.resolve()),
            license=license_name,
            source=source,
            archetype=archetype,
            subject_id=subject_id,
            consent_or_url=consent_or_url,
        )
        ok, reason = validate_clip_license(entry)
        if not ok:
            rejected.append(f"{rel}: {reason}")
        else:
            entries.append(entry)

    if rejected:
        detail = "; ".join(rejected)
        raise ValueError(
            f"manifest aborted (fail-closed) due to {len(rejected)} blocked clip(s): {detail}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps([asdict(e) for e in entries], indent=2) + "\n"
    out_path.write_text(payload, encoding="utf-8")
    return entries


def load_and_gate_manifest(manifest_path: Path) -> tuple[list[ClipEntry], list[dict[str, str]]]:
    """Load JSON manifest and split into (approved, rejected) with explicit reasons."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("manifest root must be a JSON list of clip entries")
    approved: list[ClipEntry] = []
    rejected: list[dict[str, str]] = []
    seen_clip_ids: set[str] = set()
    defaults = {
        "clip_id": "",
        "path": "",
        "license": "",
        "source": "",
        "archetype": "general",
        "subject_id": "anon",
        "consent_or_url": "",
    }
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            rejected.append({"clip_id": f"entry {index}", "reason": "clip entry must be a JSON object"})
            continue
        fields = {name: item.get(name, default) for name, default in defaults.items()}
        invalid = [name for name, value in fields.items() if not isinstance(value, str)]
        if invalid:
            rejected.append({
                "clip_id": f"entry {index}",
                "reason": f"manifest fields must be JSON strings: {', '.join(invalid)}",
            })
            continue
        entry = ClipEntry(**fields)
        ok, reason = validate_clip_license(entry)
        if not ok:
            rejected.append({"clip_id": entry.clip_id, "reason": reason})
        elif entry.clip_id in seen_clip_ids:
            rejected.append({"clip_id": entry.clip_id, "reason": "duplicate clip_id in manifest"})
        else:
            seen_clip_ids.add(entry.clip_id)
            approved.append(entry)
    return approved, rejected


def select_high_expression_windows(
    arkit_frames: list[list[float]],
    fps: float,
    window_sec: float = 2.0,
    top_k: int = 8,
    min_energy: float = 0.015,
) -> list[tuple[int, int, float]]:
    """Pass 1: score sliding windows by frame-to-frame blendshape velocity energy."""
    n = len(arkit_frames)
    if n < 2 or fps <= 0.0:
        return []
    energies = [0.0]
    for i in range(1, n):
        a, b = arkit_frames[i - 1], arkit_frames[i]
        dim = min(len(a), len(b))
        if dim == 0:
            energies.append(0.0)
            continue
        sq = sum((b[k] - a[k]) ** 2 for k in range(dim))
        energies.append(math.sqrt(sq / dim))

    win = max(2, int(round(window_sec * fps)))
    if win >= n:
        mean_e = sum(energies) / n
        return [(0, n, mean_e)] if mean_e >= min_energy else []

    candidates: list[tuple[float, int, int]] = []
    step = max(1, win // 2)
    for start in range(0, n - win + 1, step):
        end = start + win
        mean_e = sum(energies[start:end]) / win
        if mean_e >= min_energy:
            candidates.append((mean_e, start, end))
    candidates.sort(key=lambda t: t[0], reverse=True)

    picked: list[tuple[int, int, float]] = []
    for score, s, e in candidates:
        if any(not (e <= ps or s >= pe) for ps, pe, _ in picked):
            continue
        picked.append((s, e, round(score, 6)))
        if len(picked) >= top_k:
            break
    picked.sort(key=lambda t: t[0])
    return picked


def _clean_unit_float(value: Any) -> float:
    f = float(value)
    if not math.isfinite(f):
        return 0.0
    return max(0.0, min(1.0, f))


def _clean_finite_float(value: Any) -> float:
    f = float(value)
    return f if math.isfinite(f) else 0.0


def _require_finite_float(value: Any, label: str) -> float:
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return f


def _require_unit_float(value: Any, label: str) -> float:
    f = _require_finite_float(value, label)
    if f < 0.0 or f > 1.0:
        raise ValueError(f"{label} must be in [0.0, 1.0], got {f!r}")
    return f


def _rodrigues_to_6d(axis_angle: list[float] | tuple[float, ...] | Any) -> list[float]:
    """Convert a 3-element axis-angle vector into continuous 6D rotation (cols 0 & 1)."""
    if len(axis_angle) != 3:
        raise ValueError(f"expected 3-element axis-angle rotation, got len {len(axis_angle)}")
    rx = _require_finite_float(axis_angle[0], "axis_angle[0]")
    ry = _require_finite_float(axis_angle[1], "axis_angle[1]")
    rz = _require_finite_float(axis_angle[2], "axis_angle[2]")
    theta = math.sqrt(rx * rx + ry * ry + rz * rz)
    if theta < 1e-12:
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    kx, ky, kz = rx / theta, ry / theta, rz / theta
    c = math.cos(theta)
    s = math.sin(theta)
    v = 1.0 - c
    # Column 0 and Column 1 of R = I + sin(t)*K + (1 - cos(t))*K^2
    return [
        round(c + kx * kx * v, 6),
        round(ky * kx * v + kz * s, 6),
        round(kz * kx * v - ky * s, 6),
        round(kx * ky * v - kz * s, 6),
        round(c + ky * ky * v, 6),
        round(kz * ky * v + kx * s, 6),
    ]


def _clip_output_dir(out_dir: Path, clip_id: str) -> Path:
    if not clip_id or _CLIP_ID_SANITIZE_RE.search(clip_id):
        raise ValueError("clip_id must contain only ASCII letters, digits, hyphens or underscores")
    base = out_dir.resolve()
    clip_out = (base / clip_id).resolve()
    if clip_out.parent != base:
        raise ValueError(f"clip_id escapes output directory: {clip_id!r}")
    return clip_out


def anonymize_gnm_frame(frame: dict[str, Any], *, strict: bool = False) -> dict[str, Any]:
    """Strip 253-D identity shape vectors so only generic timing/expression curves export."""
    expr = frame.get("expression_383", [])
    openxr = frame.get("openxr_68", [])
    pose = frame.get("head_pose_6d", [])
    if len(expr) != GNM_EXPRESSION_DIM:
        raise ValueError(f"expected expression_383 len {GNM_EXPRESSION_DIM}, got {len(expr)}")
    if len(openxr) != OPENXR_FACE_BLENDSHAPES:
        raise ValueError(f"expected openxr_68 len {OPENXR_FACE_BLENDSHAPES}, got {len(openxr)}")
    if strict:
        if len(pose) != HEAD_POSE_6D_DIM:
            raise ValueError(f"expected head_pose_6d len {HEAD_POSE_6D_DIM}, got {len(pose)}")
        t_sec = _require_finite_float(frame["t_sec"], "t_sec")
        if t_sec < 0.0:
            raise ValueError(f"t_sec must be non-negative, got {t_sec!r}")
        clean_pose = [round(_require_finite_float(x, f"head_pose_6d[{i}]"), 6) for i, x in enumerate(pose)]
        clean_expr = [round(_require_finite_float(x, f"expression_383[{i}]"), 6) for i, x in enumerate(expr)]
        clean_openxr = [round(_require_unit_float(x, f"openxr_68[{i}]"), 6) for i, x in enumerate(openxr)]
    else:
        t_sec = _clean_finite_float(frame["t_sec"])
        clean_pose = [round(_clean_finite_float(x), 6) for x in pose]
        clean_expr = [round(_clean_finite_float(x), 6) for x in expr]
        clean_openxr = [round(_clean_unit_float(x), 6) for x in openxr]
    return {
        "t_sec": round(t_sec, 5),
        "head_pose_6d": clean_pose,
        "expression_383": clean_expr,
        "openxr_68": clean_openxr,
    }


def encode_fpxr6801(
    openxr_rows: list[list[float]] | tuple[list[float], ...],
    fps: float,
    *,
    flags: int = 0,
) -> bytes:
    """Pack validated OpenXR-68 frames into compact little-endian `FPXR6801` binary."""
    if not openxr_rows:
        raise ValueError("cannot encode empty FPXR6801 frame sequence")
    clean_fps = _require_finite_float(fps, "fps")
    if clean_fps <= 0.0:
        raise ValueError(f"fps must be positive, got {clean_fps!r}")
    if flags < 0 or flags > 0xFFFFFFFF:
        raise ValueError(f"flags out of u32 range: {flags!r}")
    header = FPXR6801_HEADER_STRUCT.pack(
        FPXR6801_MAGIC,
        len(openxr_rows),
        OPENXR_FACE_BLENDSHAPES,
        clean_fps,
        flags,
    )
    chunks = [header]
    row_struct = struct.Struct(f"<{OPENXR_FACE_BLENDSHAPES}f")
    for frame_idx, row in enumerate(openxr_rows):
        if len(row) != OPENXR_FACE_BLENDSHAPES:
            raise ValueError(
                f"frame {frame_idx}: expected {OPENXR_FACE_BLENDSHAPES} OpenXR weights, got {len(row)}"
            )
        vals = [
            _require_unit_float(v, f"frame[{frame_idx}].openxr_68[{ch}]")
            for ch, v in enumerate(row)
        ]
        chunks.append(row_struct.pack(*vals))
    return b"".join(chunks)


def decode_fpxr6801(blob: bytes) -> tuple[float, int, list[list[float]]]:
    """Decode and strictly validate an `FPXR6801` binary buffer."""
    if len(blob) < FPXR6801_HEADER_STRUCT.size:
        raise ValueError("truncated FPXR6801 header")
    magic, frame_count, channel_count, fps, flags = FPXR6801_HEADER_STRUCT.unpack_from(blob, 0)
    if magic != FPXR6801_MAGIC:
        raise ValueError(f"invalid FPXR6801 magic: {magic!r}")
    if channel_count != OPENXR_FACE_BLENDSHAPES:
        raise ValueError(f"expected {OPENXR_FACE_BLENDSHAPES} channels, got {channel_count}")
    if frame_count == 0 or not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"invalid FPXR6801 header values: frames={frame_count}, fps={fps!r}")
    row_struct = struct.Struct(f"<{OPENXR_FACE_BLENDSHAPES}f")
    expected_len = FPXR6801_HEADER_STRUCT.size + frame_count * row_struct.size
    if len(blob) != expected_len:
        raise ValueError(f"FPXR6801 size mismatch: expected {expected_len}, got {len(blob)}")
    rows: list[list[float]] = []
    offset = FPXR6801_HEADER_STRUCT.size
    for frame_idx in range(frame_count):
        vals = row_struct.unpack_from(blob, offset)
        offset += row_struct.size
        rows.append([
            _require_unit_float(v, f"frame[{frame_idx}].openxr_68[{ch}]")
            for ch, v in enumerate(vals)
        ])
    return fps, flags, rows


def _ensure_gnm_import_path(gnm_root: Path) -> None:
    if gnm_root.is_dir():
        root_str = str(gnm_root.resolve())
        if root_str not in sys.path:
            sys.path.insert(0, root_str)


def _probe_video_fps(clip_path: Path, default_fps: float = 25.0) -> float:
    """Query source clip FPS with `ffprobe`, falling back to `default_fps` if unavailable."""
    if shutil.which("ffprobe") is None:
        return default_fps
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=avg_frame_rate,r_frame_rate",
                "-of",
                "json",
                str(clip_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        streams = json.loads(proc.stdout).get("streams", [])
        if not streams:
            return default_fps
        for key in ("avg_frame_rate", "r_frame_rate"):
            rate = str(streams[0].get(key, "")).strip()
            if "/" in rate:
                num_s, den_s = rate.split("/", 1)
                num, den = float(num_s), float(den_s)
                if den > 0.0 and num > 0.0 and math.isfinite(num / den):
                    return num / den
            elif rate:
                val = float(rate)
                if val > 0.0 and math.isfinite(val):
                    return val
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError):
        return default_fps
    return default_fps


def sha256_file_streaming(path: str | Path, chunk_bytes: int = SHA256_CHUNK_BYTES) -> str:
    """Compute SHA-256 hex digest using bounded streaming reads (default 4 MiB chunks)."""
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes!r}")
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Atomically write binary file via `<path>.tmp` + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return path


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text file via `<path>.tmp` + `os.replace`."""
    return atomic_write_bytes(path, text.encode(encoding))


def _validate_landmark_preset(landmark_preset: str, *, gnm_root: Path | None = None) -> str:
    preset = landmark_preset.strip()
    if preset not in VALID_LANDMARK_PRESETS:
        raise ValueError(
            f"invalid --landmark-preset {landmark_preset!r}; expected one of {sorted(VALID_LANDMARK_PRESETS)}"
        )
    if gnm_root is not None:
        _ensure_gnm_import_path(gnm_root)
    try:
        from gnm.prediction.models import catalog
    except ModuleNotFoundError:
        return preset
    catalog.LandmarkModelPreset(preset)
    return preset


def check_existing_export(
    clip_out: Path,
    expected_sha256_16: str,
    *,
    require_training_eligible: bool = True,
) -> dict[str, Any] | None:
    """Return existing `meta.json` iff `.fpxr` header/size, `frames.jsonl`, SHA, and eligibility verify."""
    meta_path = clip_out / "meta.json"
    bin_path = clip_out / "openxr_68.fpxr"
    frames_path = clip_out / "frames.jsonl"
    if not (meta_path.is_file() and bin_path.is_file() and frames_path.is_file()):
        return None
    if frames_path.stat().st_size == 0:
        return None
    bin_size = bin_path.stat().st_size
    if bin_size < FPXR6801_HEADER_STRUCT.size:
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return None
        if meta.get("sha256_input") != expected_sha256_16:
            return None
        if require_training_eligible and meta.get("training_eligible") is not True:
            return None
        with bin_path.open("rb") as fh:
            hdr = fh.read(FPXR6801_HEADER_STRUCT.size)
        if len(hdr) != FPXR6801_HEADER_STRUCT.size:
            return None
        magic, frame_count, channel_count, fps, _flags = FPXR6801_HEADER_STRUCT.unpack(hdr)
        if magic != FPXR6801_MAGIC or channel_count != OPENXR_FACE_BLENDSHAPES:
            return None
        if frame_count <= 0 or not math.isfinite(fps) or fps <= 0.0:
            return None
        expected_bytes = FPXR6801_HEADER_STRUCT.size + frame_count * OPENXR_FACE_BLENDSHAPES * 4
        if bin_size != expected_bytes:
            return None
        if meta.get("frame_count") != frame_count or meta.get("openxr_bin_bytes") != expected_bytes:
            return None
    except (OSError, ValueError, struct.error):
        return None
    return meta


def preflight_validate_mapper(
    *,
    gnm_root: Path = Path("/content/GNM"),
    mapper_path: Path | None = None,
    mapper_npz: Path | None = None,
    num_threads: int = 1,
) -> dict[str, Any]:
    """Validate and pre-load the OpenXR mapper BEFORE invoking expensive `vit_large` fitting."""
    if mapper_path is not None and mapper_npz is not None:
        raise ValueError("pass at most one of --mapper-path or --mapper-npz")

    if mapper_npz is not None:
        if not mapper_npz.is_file():
            raise FileNotFoundError(f"mapper fixture .npz not found: {mapper_npz}")
        try:
            import numpy as np
        except ModuleNotFoundError:
            return {"mode": "npz", "path": mapper_npz, "validated_arrays": False}
        with np.load(mapper_npz, allow_pickle=False) as data:
            if "weight" not in data or "output_expression_names" not in data:
                raise ValueError(
                    "--mapper-npz fixture must contain 'weight' (68, 383) and 'output_expression_names' (68,)"
                )
            weight = np.asarray(data["weight"], dtype=np.float32)
            if weight.shape != (OPENXR_FACE_BLENDSHAPES, GNM_EXPRESSION_DIM) or not np.isfinite(weight).all():
                raise ValueError(
                    f"expected finite fixture 'weight' shape {(OPENXR_FACE_BLENDSHAPES, GNM_EXPRESSION_DIM)}, got {weight.shape}"
                )
            if "bias" in data:
                bias = np.asarray(data["bias"], dtype=np.float32)
                if bias.shape != (OPENXR_FACE_BLENDSHAPES,) or not np.isfinite(bias).all():
                    raise ValueError(
                        f"expected finite fixture 'bias' shape {(OPENXR_FACE_BLENDSHAPES,)}, got {bias.shape}"
                    )
            names = [str(x) for x in data["output_expression_names"].tolist()]
        ok_order, order_errs = verify_openxr_channel_order(names)
        if not ok_order:
            raise ValueError(f"fixture OpenXR-68 channel order mismatch: {'; '.join(order_errs)}")
        return {"mode": "npz", "path": mapper_npz, "validated_arrays": True}

    if mapper_path is not None:
        if not mapper_path.exists():
            raise FileNotFoundError(f"official GNM OpenXR mapper not found: {mapper_path}")
        if mapper_path.is_dir() and not (mapper_path / "metadata.json").is_file():
            raise FileNotFoundError(
                f"official GNM OpenXR mapper directory missing metadata.json: {mapper_path}"
            )

    _ensure_gnm_import_path(gnm_root)
    try:
        from gnm import gnm_specs
        from gnm.shape.conversion.openxr import openxr_conversion
    except ModuleNotFoundError as exc:
        raise FileNotFoundError(
            f"{_gnm_install_hint(gnm_root)} (missing module: {exc.name})"
        ) from exc

    converter = openxr_conversion.OpenXRConversion.from_remote(
        gnm_specs.GNMMajorVersion.V4,
        model_path=mapper_path,
        num_threads=num_threads,
    )
    names = converter.output_expression_names
    if names is None:
        raise ValueError(
            "official GNM OpenXR mapper metadata.json is required to verify output_expression_names"
        )
    ok_order, order_errs = verify_openxr_channel_order(names)
    if not ok_order:
        raise ValueError(f"OpenXR-68 channel order mismatch: {'; '.join(order_errs)}")
    return {"mode": "official", "converter": converter, "names": list(names), "mapper_path": mapper_path}


def extract_arkit_52_series_mediapipe(
    clip_path: Path,
    fps: float,
    *,
    max_frames: int | None = None,
) -> list[list[float]] | None:
    """Pass 1: extract frame-wise 52 ARKit blendshapes with MediaPipe Face Landmarker.

    Returns `None` with a warning when `mediapipe`/`cv2` or a landmarker task file
    is unavailable so callers can explicitly fall back to full-clip GNM fitting.
    """
    try:
        import cv2
        import mediapipe as mp
    except ModuleNotFoundError as exc:
        print(
            f"[WARN] Pass-1 MediaPipe beat-spotting unavailable (missing {exc.name}); "
            "falling back to full-clip fitting",
            file=sys.stderr,
        )
        return None
    if not hasattr(mp, "tasks") or not hasattr(mp.tasks, "vision"):
        print(
            "[WARN] Pass-1 MediaPipe FaceLandmarker API unavailable; falling back to full-clip fitting",
            file=sys.stderr,
        )
        return None

    model_candidates = (
        Path("/content/face_landmarker.task"),
        Path(__file__).resolve().parent / "face_landmarker.task",
    )
    model_path = next((p for p in model_candidates if p.is_file()), None)
    if model_path is None:
        print(
            "[WARN] Pass-1 MediaPipe face_landmarker.task not found; falling back to full-clip fitting",
            file=sys.stderr,
        )
        return None

    vision = mp.tasks.vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        output_face_blendshapes=True,
        num_faces=1,
        running_mode=vision.RunningMode.VIDEO,
    )
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        print(f"[WARN] OpenCV failed to open {clip_path} for Pass-1; falling back to full-clip fitting", file=sys.stderr)
        return None

    series: list[list[float]] = []
    frame_idx = 0
    try:
        with vision.FaceLandmarker.create_from_options(opts) as landmarker:
            while max_frames is None or frame_idx < max_frames:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int(round((frame_idx / max(fps, 1e-3)) * 1000.0))
                res = landmarker.detect_for_video(mp_img, ts_ms)
                if res.face_blendshapes:
                    scores = [float(c.score) for c in res.face_blendshapes[0][:MEDIAPIPE_ARKIT_DIM]]
                    if len(scores) < MEDIAPIPE_ARKIT_DIM:
                        scores.extend([0.0] * (MEDIAPIPE_ARKIT_DIM - len(scores)))
                    series.append(scores)
                else:
                    series.append([0.0] * MEDIAPIPE_ARKIT_DIM)
                frame_idx += 1
    finally:
        cap.release()
    return series if len(series) >= 2 else None


def compute_beat_windows_for_clip(
    clip_path: Path,
    fps: float,
    *,
    window_sec: float = 2.0,
    top_k: int = 8,
    min_energy: float = 0.015,
    max_frames: int | None = None,
    arkit_extractor: Any = None,
) -> list[tuple[int, int, float]] | None:
    """Run Pass-1 beat-spotting and return selected frame windows (or `None` to fall back)."""
    extractor = extract_arkit_52_series_mediapipe if arkit_extractor is None else arkit_extractor
    arkit_frames = extractor(clip_path, fps, max_frames=max_frames)
    if arkit_frames is None:
        return None
    return select_high_expression_windows(
        arkit_frames,
        fps=fps,
        window_sec=window_sec,
        top_k=top_k,
        min_energy=min_energy,
    )


def _concat_fitted_chunks(chunks: list[tuple[Any, list[list[float]], Any | None, Any | None]]):
    if len(chunks) == 1:
        return chunks[0]
    first_expr = chunks[0][0]
    if hasattr(first_expr, "tolist"):
        import numpy as np
        expr_cat = np.concatenate([np.asarray(c[0], dtype=np.float32) for c in chunks], axis=0)
        pose_cat = [row for c in chunks for row in c[1]]
        if all(c[2] is not None and c[3] is not None for c in chunks):
            l_cat = np.concatenate([np.asarray(c[2], dtype=np.float32) for c in chunks], axis=0)
            r_cat = np.concatenate([np.asarray(c[3], dtype=np.float32) for c in chunks], axis=0)
        else:
            l_cat = r_cat = None
        return expr_cat, pose_cat, l_cat, r_cat
    expr_list = [row for c in chunks for row in c[0]]
    pose_list = [row for c in chunks for row in c[1]]
    if all(c[2] is not None and c[3] is not None for c in chunks):
        l_list = [row for c in chunks for row in c[2]]
        r_list = [row for c in chunks for row in c[3]]
    else:
        l_list = r_list = None
    return expr_list, pose_list, l_list, r_list


def _slice_clip_window_ffmpeg(clip_path: Path, out_path: Path, start_f: int, end_f: int, fps: float) -> None:
    start_sec = max(0.0, start_f / fps)
    dur_sec = max(1.0 / fps, (end_f - start_f) / fps)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{start_sec:.6f}",
            "-i",
            str(clip_path),
            "-t",
            f"{dur_sec:.6f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "16",
            "-an",
            str(out_path),
        ],
        check=True,
    )


def map_expressions_with_gnm_official(
    expr_383_rows: list[list[float]] | Any,
    *,
    gnm_root: Path = Path("/content/GNM"),
    mapper_path: Path | None = None,
    left_eye_rotations: Any = None,
    right_eye_rotations: Any = None,
    num_threads: int = 1,
    converter: Any = None,
) -> tuple[list[list[float]], list[str], str, bool]:
    """Map GNM v4 HEAD 383-D expressions to OpenXR-68 using official `OpenXRConversion`."""
    _ensure_gnm_import_path(gnm_root)
    try:
        import numpy as np
        if converter is None:
            from gnm import gnm_specs
            from gnm.shape.conversion.openxr import openxr_conversion
    except ModuleNotFoundError as exc:
        raise FileNotFoundError(
            f"{_gnm_install_hint(gnm_root)} (missing module: {exc.name})"
        ) from exc

    expr_arr = np.asarray(expr_383_rows, dtype=np.float32)
    if expr_arr.ndim != 2 or expr_arr.shape[0] == 0 or expr_arr.shape[1] != GNM_EXPRESSION_DIM:
        raise ValueError(
            f"expected expression array shape (F>0, {GNM_EXPRESSION_DIM}), got {expr_arr.shape}"
        )
    if not np.isfinite(expr_arr).all():
        raise ValueError("expression_383 contains non-finite values")

    if converter is None:
        converter = openxr_conversion.OpenXRConversion.from_remote(
            gnm_specs.GNMMajorVersion.V4,
            model_path=mapper_path,
            num_threads=num_threads,
        )
    names = converter.output_expression_names
    if names is None:
        raise ValueError(
            "official GNM OpenXR mapper metadata.json is required to verify output_expression_names"
        )
    ok_order, order_errs = verify_openxr_channel_order(names)
    if not ok_order:
        raise ValueError(f"OpenXR-68 channel order mismatch: {'; '.join(order_errs)}")

    use_eyes = left_eye_rotations is not None and right_eye_rotations is not None
    if use_eyes:
        left_arr = np.asarray(left_eye_rotations, dtype=np.float32)
        right_arr = np.asarray(right_eye_rotations, dtype=np.float32)
        if not (np.isfinite(left_arr).all() and np.isfinite(right_arr).all()):
            raise ValueError("eye joint rotations contain non-finite values")
        mapped = converter.pca_to_openxr(
            expr_arr,
            left_eye_rotation=left_arr,
            right_eye_rotation=right_arr,
        )
    else:
        mapped = converter.pca_to_openxr(expr_arr)

    mapped_arr = np.asarray(mapped, dtype=np.float32)
    if mapped_arr.shape != (expr_arr.shape[0], OPENXR_FACE_BLENDSHAPES):
        raise ValueError(
            f"expected OpenXR-68 output shape {(expr_arr.shape[0], OPENXR_FACE_BLENDSHAPES)}, "
            f"got {mapped_arr.shape}"
        )
    if not np.isfinite(mapped_arr).all() or np.any(mapped_arr < 0.0) or np.any(mapped_arr > 1.0):
        raise ValueError("official GNM mapper emitted non-finite or out-of-[0, 1] OpenXR weights")

    backend = "gnm_openxr_conversion_litert_local" if mapper_path is not None else "gnm_openxr_conversion_litert"
    return mapped_arr.tolist(), list(names), backend, use_eyes


def map_expressions_with_npz_fixture(
    expr_383_rows: list[list[float]] | Any,
    npz_path: Path,
) -> tuple[list[list[float]], list[str]]:
    """Explicit test-fixture linear mapper (`weight` shape `(68, 383)`, optional `bias`, `output_expression_names`).

    Never used automatically in production export; callers MUST mark outputs
    `"training_eligible": false`.
    """
    if not npz_path.is_file():
        raise FileNotFoundError(f"mapper fixture .npz not found: {npz_path}")
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise RuntimeError("--mapper-npz requires numpy to read .npz fixture arrays") from exc

    expr_arr = np.asarray(expr_383_rows, dtype=np.float32)
    if expr_arr.ndim != 2 or expr_arr.shape[0] == 0 or expr_arr.shape[1] != GNM_EXPRESSION_DIM:
        raise ValueError(
            f"expected expression array shape (F>0, {GNM_EXPRESSION_DIM}), got {expr_arr.shape}"
        )
    if not np.isfinite(expr_arr).all():
        raise ValueError("expression_383 contains non-finite values")

    with np.load(npz_path, allow_pickle=False) as data:
        if "weight" not in data or "output_expression_names" not in data:
            raise ValueError(
                "--mapper-npz fixture must contain 'weight' (68, 383) and 'output_expression_names' (68,)"
            )
        weight = np.asarray(data["weight"], dtype=np.float32)
        if weight.shape != (OPENXR_FACE_BLENDSHAPES, GNM_EXPRESSION_DIM):
            raise ValueError(
                f"expected fixture 'weight' shape {(OPENXR_FACE_BLENDSHAPES, GNM_EXPRESSION_DIM)}, got {weight.shape}"
            )
        if not np.isfinite(weight).all():
            raise ValueError("fixture 'weight' contains non-finite values")
        if "bias" in data:
            bias = np.asarray(data["bias"], dtype=np.float32)
            if bias.shape != (OPENXR_FACE_BLENDSHAPES,) or not np.isfinite(bias).all():
                raise ValueError(f"expected finite fixture 'bias' shape {(OPENXR_FACE_BLENDSHAPES,)}, got {bias.shape}")
        else:
            bias = np.zeros((OPENXR_FACE_BLENDSHAPES,), dtype=np.float32)
        names = [str(x) for x in data["output_expression_names"].tolist()]

    ok_order, order_errs = verify_openxr_channel_order(names)
    if not ok_order:
        raise ValueError(f"fixture OpenXR-68 channel order mismatch: {'; '.join(order_errs)}")

    mapped = expr_arr @ weight.T + bias
    if not np.isfinite(mapped).all():
        raise ValueError("fixture mapper produced non-finite OpenXR weights")
    mapped = np.clip(mapped, 0.0, 1.0)
    return mapped.tolist(), names


def load_gnm_fitter_session(
    *,
    gnm_root: Path = Path("/content/GNM"),
    landmark_preset: str = "vit_large",
    gmr_preset: str = "vit_large",
) -> dict[str, Any]:
    """Load `google/GNM` models and JIT-compiled fitter once for reuse across windows/clips."""
    preset = _validate_landmark_preset(landmark_preset, gnm_root=gnm_root)
    _ensure_gnm_import_path(gnm_root)
    try:
        import numpy as np
        from gnm.prediction import gnm_loader
        from gnm.prediction.fitter import collection as collection_module
        from gnm.prediction.fitter import first_order_fitter
        from gnm.prediction.fitter import forward
        from gnm.prediction.fitter import parameters as parameters_module
        from gnm.prediction.fitter import sample_data_loader
        from gnm.prediction.fitter.losses import face_losses
        from gnm.prediction.fitter.processors import box as box_processor
        from gnm.prediction.fitter.processors import gmr as gmr_processor
        from gnm.prediction.fitter.processors import intrinsics
        from gnm.prediction.fitter.processors import landmark_weights
        from gnm.prediction.fitter.processors import landmarks as landmarks_processor
        from gnm.prediction.fitter.processors import pipeline as pipeline_module
        from gnm.prediction.fitter.processors import pnp_initializer
        from gnm.prediction.fitter.scenarios import collection_builder
        from gnm.prediction.fitter.scenarios import presets
        from gnm.prediction.fitter.scenarios import scenario
        from gnm.prediction.models import catalog
        from gnm.prediction.predictors import gmr
        from gnm.prediction.predictors import landmarks
        from gnm.prediction.predictors.detectors import sliding_window_detector
        from gnm.prediction.predictors.trackers import landmark_tracker
        from gnm.shape import gnm_jax
        from gnm.shape import gnm_numpy
    except ModuleNotFoundError as exc:
        raise FileNotFoundError(
            f"{_gnm_install_hint(gnm_root)} (missing module: {exc.name})"
        ) from exc

    landmark_model = landmarks.LandmarkModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset(preset),
    )
    gmr_model = gmr.GMRModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.GMRModelPreset(gmr_preset),
        signature="inference_with_camera_to_image",
    )
    gnm_np = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM,
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
    )
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
    fitter = first_order_fitter.FirstOrderFitter(
        stages=presets.video_preset(),
        forward_fn=lambda parameters, collection: forward.landmark_fitting_forward(
            gnm_jnp=gnm_jnp,
            parameters=parameters,
            collection=collection,
        ),
        losses=face_losses.build_face_loss(gnm_np=gnm_np),
        verbose=False,
    )
    return {
        "np": np,
        "landmark_preset": preset,
        "gmr_preset": gmr_preset,
        "landmark_model": landmark_model,
        "gmr_model": gmr_model,
        "gnm_np": gnm_np,
        "fitter": fitter,
        "sample_data_loader": sample_data_loader,
        "collection_module": collection_module,
        "parameters_module": parameters_module,
        "collection_builder": collection_builder,
        "box_processor": box_processor,
        "landmarks_processor": landmarks_processor,
        "landmark_weights": landmark_weights,
        "intrinsics": intrinsics,
        "gmr_processor": gmr_processor,
        "pnp_initializer": pnp_initializer,
        "pipeline_module": pipeline_module,
        "scenario": scenario,
        "sliding_window_detector": sliding_window_detector,
        "landmark_tracker": landmark_tracker,
    }


class _GNMSessionCache:
    """Lazy single-load holder reusing GNM models/JIT fitter across clips and windows."""

    def __init__(self, gnm_root: Path, landmark_preset: str) -> None:
        self.gnm_root = gnm_root
        self.landmark_preset = landmark_preset
        self.session: dict[str, Any] | None = None

    def get(self) -> dict[str, Any]:
        if self.session is None:
            self.session = load_gnm_fitter_session(
                gnm_root=self.gnm_root,
                landmark_preset=self.landmark_preset,
            )
        return self.session


def fit_clip_expressions_with_gnm(
    clip_path: Path,
    *,
    gnm_root: Path = Path("/content/GNM"),
    max_frames: int | None = None,
    landmark_preset: str = "vit_large",
    gmr_preset: str = "vit_large",
    session: dict[str, Any] | None = None,
) -> tuple[Any, list[list[float]], Any | None, Any | None]:
    """Run the real `google/GNM` video fitter and return `(expr_383, head_pose_6d, left_eye_rot, right_eye_rot)`.

    Reuses loaded models and JAX `FirstOrderFitter` when `session` is provided
    (fresh per-clip/window tracker prevents state bleed across disjoint cuts).
    The 253-D GNM identity vector is dropped immediately and never returned.
    """
    if not clip_path.is_file():
        raise FileNotFoundError(f"missing clip: {clip_path}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive, got {max_frames!r}")
    if session is None:
        session = load_gnm_fitter_session(
            gnm_root=gnm_root,
            landmark_preset=landmark_preset,
            gmr_preset=gmr_preset,
        )

    np = session["np"]
    scenario = session["scenario"]
    sample = session["sample_data_loader"].load_sample(str(clip_path), max_frames=max_frames)
    if sample.scenario != scenario.Scenario.SINGLE_PERSON_VIDEO:
        raise ValueError(f"expected SINGLE_PERSON_VIDEO input, got {sample.scenario.value!r}")
    num_frames = int(sample.images.shape[0])

    landmark_model = session["landmark_model"]
    gnm_np = session["gnm_np"]
    detector = session["sliding_window_detector"].SlidingWindowDetector(model=landmark_model)
    tracker = session["landmark_tracker"].LandmarkTracker(model=landmark_model, detector=detector, verbose=False)
    builder = session["collection_builder"].CollectionBuilder.from_scenario(
        scenario.Scenario.SINGLE_PERSON_VIDEO,
        gnm_np=gnm_np,
        image_processor=sample.image_processor,
    )
    pipeline = session["pipeline_module"].ProcessorPipeline(
        processors=(
            builder.processors[0],
            session["box_processor"].DetectorTrackerBoxProcessor(tracker=tracker),
            session["landmarks_processor"].DenseLandmarksProcessor(model=landmark_model, refinement_steps=1),
            *builder.processors[1:],
            session["landmark_weights"].OutOfFrameWeightsProcessor(),
            session["intrinsics"].IntrinsicsFromImageSizeProcessor(),
            session["gmr_processor"].GMRProcessor(model=session["gmr_model"], gnm_np=gnm_np),
            session["pnp_initializer"].GNMPnPInitializer(gnm_np=gnm_np),
            session["fitter"],
        )
    )
    _, fitted_parameters = pipeline.process(
        session["collection_module"].Collection(),
        session["parameters_module"].FittingParameters(),
    )

    gnm_params = fitted_parameters.gnm
    broadcasted = gnm_params.broadcast_to((gnm_params.num_people, num_frames, 1))
    expr_383 = np.asarray(broadcasted.expression.value[0, :, 0, :], dtype=np.float32)
    rotations = np.asarray(broadcasted.rotations.value[0, :, 0, :, :], dtype=np.float32)
    if expr_383.shape != (num_frames, GNM_EXPRESSION_DIM):
        raise ValueError(
            f"fitted expression shape mismatch: expected {(num_frames, GNM_EXPRESSION_DIM)}, got {expr_383.shape}"
        )
    if not np.isfinite(expr_383).all():
        raise ValueError("fitted expression_383 contains non-finite values")
    if rotations.ndim != 3 or rotations.shape[0] != num_frames or rotations.shape[2] != 3:
        raise ValueError(f"unexpected fitted rotations shape: {rotations.shape}")

    joint_names = list(getattr(gnm_np, "joint_names", ()))
    head_idx = 0
    for candidate in ("head", "neck"):
        if candidate in joint_names:
            head_idx = joint_names.index(candidate)
            break
    head_pose_6d = [_rodrigues_to_6d(rotations[f, head_idx, :]) for f in range(num_frames)]

    left_eye_rot = None
    right_eye_rot = None
    if "left_eye" in joint_names and "right_eye" in joint_names:
        left_eye_rot = rotations[:, joint_names.index("left_eye"), :]
        right_eye_rot = rotations[:, joint_names.index("right_eye"), :]

    return expr_383, head_pose_6d, left_eye_rot, right_eye_rot


_ORIGINAL_FIT_CLIP_FN = fit_clip_expressions_with_gnm


def export_fitted_sequence(
    entry: ClipEntry,
    out_dir: Path,
    *,
    expr_383_rows: list[list[float]] | Any,
    openxr_68_rows: list[list[float]] | Any,
    head_pose_6d_rows: list[list[float]],
    output_expression_names: list[str] | tuple[str, ...],
    fps: float,
    sha256_input: str,
    mapper_backend: str,
    training_eligible: bool,
    eye_gaze_populated: bool = False,
    beat_windows_used: bool = False,
    beat_windows: list[tuple[int, int, float]] | None = None,
    window_boundaries: list[dict[str, Any]] | None = None,
    source_frame_indices: list[int] | None = None,
    window_ids: list[int] | None = None,
    discontinuities: list[bool] | None = None,
    landmark_preset: str = "vit_large",
) -> dict[str, Any]:
    """Validate and atomically write `frames.jsonl`, `openxr_68.fpxr`, and `meta.json`."""
    ok_lic, lic_reason = validate_clip_license(entry)
    if not ok_lic:
        raise ValueError(f"clip rejected (fail-closed): {lic_reason}")
    ok_order, order_errs = verify_openxr_channel_order(output_expression_names)
    if not ok_order:
        raise ValueError(f"OpenXR-68 channel order mismatch: {'; '.join(order_errs)}")
    clean_fps = _require_finite_float(fps, "fps")
    if clean_fps <= 0.0:
        raise ValueError(f"fps must be positive, got {clean_fps!r}")

    expr_list = expr_383_rows.tolist() if hasattr(expr_383_rows, "tolist") else list(expr_383_rows)
    openxr_list = openxr_68_rows.tolist() if hasattr(openxr_68_rows, "tolist") else list(openxr_68_rows)
    n_frames = len(expr_list)
    if n_frames == 0:
        raise ValueError("cannot export zero fitted frames")
    if len(openxr_list) != n_frames or len(head_pose_6d_rows) != n_frames:
        raise ValueError(
            f"frame count mismatch: expr={n_frames}, openxr={len(openxr_list)}, pose={len(head_pose_6d_rows)}"
        )
    if source_frame_indices is not None and len(source_frame_indices) != n_frames:
        raise ValueError("source_frame_indices length mismatch")
    if window_ids is not None and len(window_ids) != n_frames:
        raise ValueError("window_ids length mismatch")
    if discontinuities is not None and len(discontinuities) != n_frames:
        raise ValueError("discontinuities length mismatch")

    sanitized_frames: list[dict[str, Any]] = []
    sanitized_openxr: list[list[float]] = []
    for idx in range(n_frames):
        src_idx = int(source_frame_indices[idx]) if source_frame_indices is not None else idx
        clean = anonymize_gnm_frame(
            {
                "t_sec": src_idx / clean_fps,
                "head_pose_6d": head_pose_6d_rows[idx],
                "expression_383": expr_list[idx],
                "openxr_68": openxr_list[idx],
            },
            strict=True,
        )
        if source_frame_indices is not None:
            clean["source_frame_idx"] = src_idx
        if window_ids is not None:
            clean["window_id"] = int(window_ids[idx])
        if discontinuities is not None and discontinuities[idx]:
            clean["discontinuity"] = True
        sanitized_frames.append(clean)
        sanitized_openxr.append(clean["openxr_68"])

    flags = FPXR6801_FLAG_EYE_GAZE_POPULATED if eye_gaze_populated else 0
    fpxr_blob = encode_fpxr6801(sanitized_openxr, clean_fps, flags=flags)
    frames_jsonl = "\n".join(
        json.dumps(row, allow_nan=False, separators=(",", ":"))
        for row in sanitized_frames
    ) + "\n"

    clip_out = _clip_output_dir(out_dir, entry.clip_id)
    clip_out.mkdir(parents=True, exist_ok=True)
    frames_path = clip_out / "frames.jsonl"
    bin_path = clip_out / "openxr_68.fpxr"
    meta_path = clip_out / "meta.json"
    atomic_write_text(frames_path, frames_jsonl, encoding="utf-8")
    atomic_write_bytes(bin_path, fpxr_blob)

    meta: dict[str, Any] = {
        "clip_id": entry.clip_id,
        "license": entry.license,
        "source": entry.source,
        "archetype": entry.archetype,
        "subject_id": entry.subject_id,
        "consent_or_url": entry.consent_or_url,
        "sha256_input": sha256_input,
        "fps": round(clean_fps, 6),
        "frame_count": n_frames,
        "expression_dim": GNM_EXPRESSION_DIM,
        "openxr_68_count": OPENXR_FACE_BLENDSHAPES,
        "openxr_channel_order_verified": True,
        "mapper_backend": mapper_backend,
        "landmark_preset": landmark_preset,
        "beat_windows_used": bool(beat_windows_used),
        "beat_windows": [[int(s), int(e), float(sc)] for s, e, sc in (beat_windows or [])],
        "window_boundaries": list(window_boundaries or []),
        "eye_gaze_populated": bool(eye_gaze_populated),
        "identity_stripped": True,
        "training_eligible": bool(training_eligible),
        "training_ready": bool(training_eligible),
        "frames_jsonl": frames_path.name,
        "openxr_bin": bin_path.name,
        "openxr_bin_magic": FPXR6801_MAGIC.decode("ascii"),
        "openxr_bin_bytes": len(fpxr_blob),
    }
    atomic_write_text(meta_path, json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return meta


def export_clip_frames(
    entry: ClipEntry,
    out_dir: Path,
    *,
    gnm_root: Path = Path("/content/GNM"),
    mapper_path: Path | None = None,
    mapper_npz: Path | None = None,
    max_frames: int | None = None,
    pass1_max_frames: int | None = None,
    fps_override: float | None = None,
    landmark_preset: str = "vit_large",
    skip_existing: bool = False,
    use_beat_windows: bool = True,
    beat_window_sec: float = 2.0,
    beat_top_k: int = 8,
    beat_min_energy: float = 0.015,
    arkit_extractor: Any = None,
    window_slicer: Any = None,
    preflight: dict[str, Any] | None = None,
    fitter_session: dict[str, Any] | None = None,
    session_cache: _GNMSessionCache | None = None,
) -> dict[str, Any]:
    """Fit one Heap-1 approved clip with `google/GNM` and export numeric 383->68 frames."""
    ok_lic, lic_reason = validate_clip_license(entry)
    if not ok_lic:
        raise ValueError(f"clip rejected (fail-closed): {lic_reason}")
    preset = _validate_landmark_preset(landmark_preset, gnm_root=gnm_root)
    clip_path = Path(entry.path)
    if not clip_path.is_file():
        raise FileNotFoundError(f"missing clip: {clip_path}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required on PATH for video decoding")
    if mapper_path is not None and mapper_npz is not None:
        raise ValueError("pass at most one of --mapper-path or --mapper-npz")
    if pass1_max_frames is not None and pass1_max_frames <= 0:
        raise ValueError(f"pass1_max_frames must be positive, got {pass1_max_frames!r}")

    sha256_input = sha256_file_streaming(clip_path)[:16]
    if skip_existing:
        existing_meta = check_existing_export(
            _clip_output_dir(out_dir, entry.clip_id),
            sha256_input,
            require_training_eligible=(mapper_npz is None),
        )
        if existing_meta is not None:
            print(f"[skip-existing] {entry.clip_id} (sha256={sha256_input})", flush=True)
            return {**existing_meta, "skipped_existing": True}

    # P0: Validate and load mapper BEFORE expensive vit_large fitting.
    if preflight is None:
        preflight = preflight_validate_mapper(
            gnm_root=gnm_root,
            mapper_path=mapper_path,
            mapper_npz=mapper_npz,
        )

    fps = fps_override if fps_override is not None else _probe_video_fps(clip_path)
    selected_windows: list[tuple[int, int, float]] | None = None
    beat_windows_used = False
    if use_beat_windows:
        # G2: Never pass Pass-2 output cap `max_frames` into Pass-1 beat-spotting scan.
        selected_windows = compute_beat_windows_for_clip(
            clip_path,
            fps,
            window_sec=beat_window_sec,
            top_k=beat_top_k,
            min_energy=beat_min_energy,
            max_frames=pass1_max_frames,
            arkit_extractor=arkit_extractor,
        )
        if selected_windows is not None:
            beat_windows_used = True
            if not selected_windows:
                print(
                    f"[skip-low-energy] {entry.clip_id}: Pass-1 found zero windows >= {beat_min_energy}",
                    flush=True,
                )
                return {
                    "clip_id": entry.clip_id,
                    "sha256_input": sha256_input,
                    "frame_count": 0,
                    "beat_windows_used": True,
                    "beat_windows": [],
                    "window_boundaries": [],
                    "skipped_low_energy": True,
                    "training_eligible": False,
                    "training_ready": False,
                }

    source_frame_indices: list[int] | None = None
    window_ids: list[int] | None = None
    discontinuities: list[bool] | None = None
    window_boundaries: list[dict[str, Any]] = []

    if beat_windows_used and selected_windows:
        # G1: Hoist loaded GNM models/JAX fitter across disjoint beat windows and batch clips.
        if fitter_session is None and fit_clip_expressions_with_gnm is _ORIGINAL_FIT_CLIP_FN:
            if session_cache is not None:
                fitter_session = session_cache.get()
            elif len(selected_windows) > 1:
                fitter_session = load_gnm_fitter_session(gnm_root=gnm_root, landmark_preset=preset)
        slicer = _slice_clip_window_ffmpeg if window_slicer is None else window_slicer
        fit_chunks = []
        remaining = max_frames
        source_frame_indices = []
        window_ids = []
        discontinuities = []
        out_cursor = 0
        prev_src_end: int | None = None
        with tempfile.TemporaryDirectory(prefix="gnm_win_") as wtd:
            wdir = Path(wtd)
            for w_idx, (s_f, e_f, w_score) in enumerate(selected_windows):
                if remaining is not None and remaining <= 0:
                    break
                sub_clip = wdir / f"win_{w_idx:03d}.mp4"
                slicer(clip_path, sub_clip, s_f, e_f, fps)
                win_cap = max(1, e_f - s_f)
                if remaining is not None:
                    win_cap = min(win_cap, remaining)
                fit_kwargs: dict[str, Any] = {
                    "gnm_root": gnm_root,
                    "max_frames": win_cap,
                    "landmark_preset": preset,
                }
                if fitter_session is not None:
                    fit_kwargs["session"] = fitter_session
                chunk = fit_clip_expressions_with_gnm(sub_clip, **fit_kwargs)
                fit_chunks.append(chunk)
                chunk_n = len(chunk[1])
                for j in range(chunk_n):
                    source_frame_indices.append(int(s_f) + j)
                    window_ids.append(w_idx)
                    discontinuities.append(j == 0 and prev_src_end is not None and int(s_f) != prev_src_end)
                window_boundaries.append({
                    "window_id": w_idx,
                    "out_start": out_cursor,
                    "out_end": out_cursor + chunk_n,
                    "source_start_frame": int(s_f),
                    "source_end_frame": int(s_f) + chunk_n,
                    "score": float(w_score),
                })
                out_cursor += chunk_n
                prev_src_end = int(s_f) + chunk_n
                if remaining is not None:
                    remaining -= chunk_n
        expr_383, head_pose_6d, left_eye_rot, right_eye_rot = _concat_fitted_chunks(fit_chunks)
    else:
        if fitter_session is None and session_cache is not None and fit_clip_expressions_with_gnm is _ORIGINAL_FIT_CLIP_FN:
            fitter_session = session_cache.get()
        fit_kwargs = {
            "gnm_root": gnm_root,
            "max_frames": max_frames,
            "landmark_preset": preset,
        }
        if fitter_session is not None:
            fit_kwargs["session"] = fitter_session
        expr_383, head_pose_6d, left_eye_rot, right_eye_rot = fit_clip_expressions_with_gnm(clip_path, **fit_kwargs)

    if mapper_npz is not None:
        openxr_68, names = map_expressions_with_npz_fixture(expr_383, mapper_npz)
        mapper_backend = "npz_linear_fixture"
        training_eligible = False
        eye_gaze_populated = False
    else:
        openxr_68, names, mapper_backend, eye_gaze_populated = map_expressions_with_gnm_official(
            expr_383,
            gnm_root=gnm_root,
            mapper_path=mapper_path,
            left_eye_rotations=left_eye_rot,
            right_eye_rotations=right_eye_rot,
            converter=preflight.get("converter"),
        )
        training_eligible = True

    return export_fitted_sequence(
        entry,
        out_dir,
        expr_383_rows=expr_383,
        openxr_68_rows=openxr_68,
        head_pose_6d_rows=head_pose_6d,
        output_expression_names=names,
        fps=fps,
        sha256_input=sha256_input,
        mapper_backend=mapper_backend,
        training_eligible=training_eligible,
        eye_gaze_populated=eye_gaze_populated,
        beat_windows_used=beat_windows_used,
        beat_windows=selected_windows,
        window_boundaries=window_boundaries,
        source_frame_indices=source_frame_indices,
        window_ids=window_ids,
        discontinuities=discontinuities,
        landmark_preset=preset,
    )


def build_sample_export_row() -> dict[str, Any]:
    """Build a deterministic strict-validated `frames.jsonl` row for cross-language tests."""
    openxr = [0.0] * OPENXR_FACE_BLENDSHAPES
    openxr[OPENXR_68_INDEX["brow_lowerer_l"]] = 0.78
    openxr[OPENXR_68_INDEX["brow_lowerer_r"]] = 0.12
    openxr[OPENXR_68_INDEX["eyes_closed_l"]] = 0.91
    openxr[OPENXR_68_INDEX["eyes_closed_r"]] = 0.08
    openxr[OPENXR_68_INDEX["jaw_drop"]] = 0.64
    openxr[OPENXR_68_INDEX["lip_corner_puller_l"]] = 0.85
    openxr[OPENXR_68_INDEX["lip_corner_puller_r"]] = 0.22
    openxr[OPENXR_68_INDEX["tongue_out"]] = 0.73
    openxr[OPENXR_68_INDEX["tongue_left"]] = 0.41
    openxr[OPENXR_68_INDEX["tongue_up"]] = 0.29
    return anonymize_gnm_frame(
        {
            "t_sec": 0.03333,
            "identity_253": [1.23] * GNM_IDENTITY_DIM,
            "head_pose_6d": _rodrigues_to_6d([0.0, 0.1, -0.05]),
            "expression_383": [round(0.01 * ((i % 7) - 3), 6) for i in range(GNM_EXPRESSION_DIM)],
            "openxr_68": openxr,
        },
        strict=True,
    )


def _find_bundled_gnm_sample(gnm_root: Path) -> Path:
    """Locate `google/GNM`'s built-in Apache-2.0 synthetic sample video."""
    search_dirs = (
        gnm_root / "gnm" / "prediction" / "examples",
        gnm_root / "examples",
        gnm_root,
    )
    for base in search_dirs:
        if not base.is_dir():
            continue
        pattern = "*.mp4" if base != gnm_root else "**/*.mp4"
        matches = sorted(p for p in base.glob(pattern) if p.is_file())
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"no bundled Apache-2.0 sample .mp4 found under {gnm_root}; "
        "ensure https://github.com/google/GNM is cloned cleanly"
    )


def _gnm_install_hint(gnm_root: Path) -> str:
    return (
        f"google/GNM not installed at {gnm_root}; run: "
        f"git clone https://github.com/google/GNM.git {gnm_root} && "
        f"pip install -e '{gnm_root}[predict]'"
    )


def smoke_test_gnm_bundled(gnm_root: Path, out_dir: Path) -> dict[str, Any]:
    """Run `google/GNM` fit script on its bundled Apache-2.0 sample video and emit stats."""
    gnm_script = gnm_root / "gnm" / "prediction" / "examples" / "fit_gnm_to_video.py"
    if not gnm_script.exists():
        raise FileNotFoundError(_gnm_install_hint(gnm_root))
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required on PATH for video decoding")
    sample_video = _find_bundled_gnm_sample(gnm_root)

    smoke_dir = out_dir / "smoke_gnm_bundled"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    preview_mp4 = smoke_dir / "fit_preview.mp4"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            str(gnm_script),
            "--input",
            str(sample_video),
            "--output",
            str(preview_mp4),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    elapsed = round(time.perf_counter() - t0, 4)
    extra_outputs = sorted(
        str(p.relative_to(smoke_dir))
        for p in smoke_dir.rglob("*")
        if p.is_file() and p != preview_mp4 and p.name != "smoke_stats.json"
    )
    stats: dict[str, Any] = {
        "mode": "smoke-gnm-bundled",
        "license": "Apache-2.0",
        "gnm_root": str(gnm_root),
        "sample_video": str(sample_video),
        "sha256_input": sha256_file_streaming(sample_video)[:16],
        "preview_mp4": str(preview_mp4),
        "preview_bytes": preview_mp4.stat().st_size if preview_mp4.exists() else 0,
        "elapsed_sec": elapsed,
        "openxr_68_count": len(OPENXR_68_NAMES),
        "expression_dim": GNM_EXPRESSION_DIM,
        "identity_stripped": False,
        "training_eligible": False,
        "training_ready": False,
        "extra_outputs": extra_outputs,
        "stdout_tail": proc.stdout[-500:],
    }
    stats_path = smoke_dir / "smoke_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def _build_preview_meta(
    entry: ClipEntry,
    *,
    sha256_input: str,
    preview_mp4: Path,
    stdout_tail: str,
) -> dict[str, Any]:
    return {
        "clip_id": entry.clip_id,
        "license": entry.license,
        "source": entry.source,
        "archetype": entry.archetype,
        "identity_stripped": False,
        "training_eligible": False,
        "training_ready": False,
        "sha256_input": sha256_input,
        "preview_mp4": str(preview_mp4),
        "stdout_tail": stdout_tail[-500:],
    }


def render_gnm_preview(entry: ClipEntry, out_dir: Path, gnm_root: Path = Path("/content/GNM")) -> dict[str, Any]:
    """Run the upstream fitter's overlay-video output for visual review."""
    ok_lic, lic_reason = validate_clip_license(entry)
    if not ok_lic:
        raise ValueError(f"clip rejected (fail-closed): {lic_reason}")
    gnm_script = gnm_root / "gnm" / "prediction" / "examples" / "fit_gnm_to_video.py"
    if not gnm_script.exists():
        raise FileNotFoundError(_gnm_install_hint(gnm_root))
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required on PATH for video decoding")
    clip_path = Path(entry.path)
    if not clip_path.is_file():
        raise FileNotFoundError(f"missing clip: {clip_path}")

    clip_out = _clip_output_dir(out_dir, entry.clip_id)
    clip_out.mkdir(parents=True, exist_ok=True)
    preview_mp4 = clip_out / "fit_preview.mp4"
    cmd = [
        sys.executable,
        str(gnm_script),
        "--input",
        str(clip_path),
        "--output",
        str(preview_mp4),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    meta = _build_preview_meta(
        entry,
        sha256_input=sha256_file_streaming(clip_path)[:16],
        preview_mp4=preview_mp4,
        stdout_tail=proc.stdout,
    )
    (clip_out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_dry_run_unit_test() -> int:
    t0 = time.perf_counter()

    # OpenXR-68 canonical order verification
    assert len(OPENXR_68_NAMES) == OPENXR_FACE_BLENDSHAPES == 68
    assert len(set(OPENXR_68_NAMES)) == 68
    assert OPENXR_68_INDEX["brow_lowerer_l"] == 0
    assert OPENXR_68_INDEX["eyes_closed_l"] == 12
    assert OPENXR_68_INDEX["eyes_closed_r"] == 13
    assert OPENXR_68_INDEX["jaw_drop"] == 24
    assert OPENXR_68_INDEX["lips_toward"] == 50
    assert OPENXR_68_INDEX["tongue_out"] == 63
    assert OPENXR_68_INDEX["tongue_down"] == 67
    ok_order, order_errs = verify_openxr_channel_order(
        [f"XR_FACE_PARAMETER_INDICES_{n.upper()}_ANDROID" for n in OPENXR_68_NAMES]
    )
    assert ok_order and not order_errs, f"canonical OpenXR order failed: {order_errs}"
    swapped = list(OPENXR_68_NAMES)
    swapped[12], swapped[13] = swapped[13], swapped[12]
    ok_swapped, swapped_errs = verify_openxr_channel_order(swapped)
    assert not ok_swapped and len(swapped_errs) == 2
    print("[PASS] OPENXR_68_NAMES canonical XR_ANDROID_face_tracking order & validator")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        mp = td_path / "manifest.json"
        sample = [
            {
                "clip_id": "pd_stage_monologue_01",
                "path": "/content/open/pd_01.mp4",
                "license": "Public-Domain",
                "source": "Prelinger Archives",
                "archetype": "theatrical",
                "subject_id": "pd_01",
                "consent_or_url": "https://archive.org/details/example_pd_01",
            },
            {
                "clip_id": "self_webcam_01",
                "path": "/content/open/self_01.mp4",
                "license": "Self-Recorded",
                "source": "local",
                "archetype": "wry",
                "subject_id": "owner_01",
                "consent_or_url": "performer-consent://2026-12-27-owner",
            },
            {
                "clip_id": "bad_bluray_clip",
                "path": "/Movies/film_bluray_rip.mp4",
                "license": "Public-Domain",
                "source": "rip",
                "consent_or_url": "https://example.invalid",
            },
            {
                "clip_id": "bad_nc_dataset",
                "path": "/content/MEAD/actor.mp4",
                "license": "CC-BY-NC-4.0",
                "source": "MEAD",
                "consent_or_url": "https://example.invalid",
            },
            {
                "clip_id": "bad_celeb_scrape",
                "path": "/content/open/clip.mp4",
                "license": "CC0",
                "source": "celebrity interview",
                "consent_or_url": "https://example.invalid",
            },
            {
                "clip_id": "bad_voxceleb2",
                "path": "/content/VoxCeleb2/id001.mp4",
                "license": "CC-BY-4.0",
                "source": "VoxCeleb2",
                "consent_or_url": "https://example.invalid",
            },
            {
                "clip_id": "bad_missing_url",
                "path": "/content/open/x.mp4",
                "license": "CC0",
                "source": "unknown",
                "consent_or_url": "",
            },
        ]
        mp.write_text(json.dumps(sample), encoding="utf-8")
        approved, rejected = load_and_gate_manifest(mp)
        assert len(approved) == 2, f"expected 2 approved, got {approved}"
        assert len(rejected) == 5, f"expected 5 rejected, got {rejected}"
        print(f"[PASS] Heap-1 fail-closed license gate (approved={len(approved)}, rejected={len(rejected)})")
        malformed = [
            {**sample[0], "consent_or_url": None},
            {**sample[0], "source": True},
            {**sample[0], "license": 123},
            {**sample[0], "clip_id": "../outside"},
            {**sample[0], "path": ""},
            None,
        ]
        mp.write_text(json.dumps(malformed), encoding="utf-8")
        approved, rejected = load_and_gate_manifest(mp)
        assert not approved and len(rejected) == len(malformed)
        mp.write_text(json.dumps([sample[0], sample[0]]), encoding="utf-8")
        dup_ok, dup_rej = load_and_gate_manifest(mp)
        assert len(dup_ok) == 1 and len(dup_rej) == 1 and "duplicate" in dup_rej[0]["reason"]
        print("[PASS] malformed manifest types, empty clip paths, duplicate and unsafe clip_ids rejected")

        # --build-manifest clean folder test
        clean_dir = td_path / "clean_clips"
        (clean_dir / "take_a").mkdir(parents=True)
        (clean_dir / "take_a" / "smile.mp4").write_bytes(b"fake")
        (clean_dir / "wink.MOV").write_bytes(b"fake")
        (clean_dir / "notes.txt").write_text("ignored", encoding="utf-8")
        built_path = td_path / "out" / "manifest.json"
        built = build_manifest_from_dir(
            clean_dir,
            license_name="Self-Recorded",
            source="studio-stage",
            consent_or_url="performer-consent://2026-12-27-stage",
            out_path=built_path,
        )
        assert len(built) == 2 and built_path.exists()
        re_approved, re_rejected = load_and_gate_manifest(built_path)
        assert len(re_approved) == 2 and not re_rejected

        # --build-manifest fail-closed test on blocked marker
        dirty_dir = td_path / "dirty_clips"
        dirty_dir.mkdir()
        (dirty_dir / "ok.mp4").write_bytes(b"fake")
        (dirty_dir / "actor_CELEBV_HQ.mp4").write_bytes(b"fake")
        blocked_out = td_path / "out" / "blocked.json"
        try:
            build_manifest_from_dir(
                dirty_dir,
                license_name="CC0",
                source="open",
                consent_or_url="https://example.org/open",
                out_path=blocked_out,
            )
            raise AssertionError("expected build_manifest_from_dir to reject blocked clip")
        except ValueError as exc:
            assert "celebv" in str(exc).lower()
            assert not blocked_out.exists()
        print("[PASS] --build-manifest indexing & fail-closed blocked-marker rejection")

        # --smoke-gnm-bundled sample lookup & missing-install fail-closed check
        fake_gnm = td_path / "GNM"
        ex_dir = fake_gnm / "gnm" / "prediction" / "examples"
        ex_dir.mkdir(parents=True)
        sample_mp4 = ex_dir / "synthetic_sample.mp4"
        sample_mp4.write_bytes(b"mp4")
        assert _find_bundled_gnm_sample(fake_gnm) == sample_mp4
        try:
            smoke_test_gnm_bundled(td_path / "missing_GNM", td_path / "smoke_out")
            raise AssertionError("expected FileNotFoundError when google/GNM is missing")
        except FileNotFoundError as exc:
            assert "google/GNM not installed" in str(exc)
        print("[PASS] --smoke-gnm-bundled sample discovery & fail-closed install guard")

    # Pass-1 energy window test
    frames = [[0.0] * MEDIAPIPE_ARKIT_DIM for _ in range(120)]
    for i in range(40, 80):
        frames[i][0] = math.sin((i - 40) * 0.45) * 0.8
        frames[i][12] = math.cos((i - 40) * 0.30) * 0.5
    wins = select_high_expression_windows(frames, fps=30.0, window_sec=1.0, top_k=3)
    assert wins and any(30 <= s <= 55 for s, _, _ in wins), f"unexpected windows: {wins}"
    print(f"[PASS] Pass-1 MediaPipe energy beat-spotter (windows={wins})")

    # Identity stripping & OpenXR-68 schema check (including NaN/Inf/range guard)
    fake = {
        "t_sec": 0.033333,
        "identity_253": [1.23] * GNM_IDENTITY_DIM,
        "head_pose_6d": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "expression_383": [0.05] * GNM_EXPRESSION_DIM,
        "openxr_68": [1.2, float("nan"), -0.5, float("inf")] + [0.25] * (OPENXR_FACE_BLENDSHAPES - 4),
    }
    clean = anonymize_gnm_frame(fake)
    assert "identity_253" not in clean
    assert len(clean["expression_383"]) == GNM_EXPRESSION_DIM
    assert len(clean["openxr_68"]) == OPENXR_FACE_BLENDSHAPES
    assert clean["openxr_68"][0] == 1.0
    assert clean["openxr_68"][1] == 0.0
    assert clean["openxr_68"][2] == 0.0
    assert clean["openxr_68"][3] == 0.0
    for bad_val in (float("nan"), float("inf"), -0.01, 1.01):
        bad_row = {
            "t_sec": 0.0,
            "head_pose_6d": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "expression_383": [0.0] * GNM_EXPRESSION_DIM,
            "openxr_68": [bad_val] + [0.0] * (OPENXR_FACE_BLENDSHAPES - 1),
        }
        try:
            anonymize_gnm_frame(bad_row, strict=True)
            raise AssertionError(f"strict mode accepted bad openxr_68 value {bad_val!r}")
        except ValueError:
            pass
    print("[PASS] GNM-383 + OpenXR-68 export, strict non-finite/bounds rejection & 253-D identity stripping")

    # Rodrigues 6D rotation check
    assert _rodrigues_to_6d([0.0, 0.0, 0.0]) == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    r90 = _rodrigues_to_6d([0.0, 0.0, math.pi / 2.0])
    assert abs(r90[0]) < 1e-5 and abs(r90[1] - 1.0) < 1e-5 and abs(r90[3] + 1.0) < 1e-5 and abs(r90[4]) < 1e-5
    print("[PASS] Rodrigues axis-angle -> 6D continuous head pose")

    # FPXR6801 binary round-trip & malformed rejection
    sample_row = build_sample_export_row()
    assert "identity_253" not in sample_row
    blob = encode_fpxr6801([sample_row["openxr_68"], [0.0] * OPENXR_FACE_BLENDSHAPES], 24.0, flags=FPXR6801_FLAG_EYE_GAZE_POPULATED)
    dec_fps, dec_flags, dec_rows = decode_fpxr6801(blob)
    assert abs(dec_fps - 24.0) < 1e-6 and dec_flags == FPXR6801_FLAG_EYE_GAZE_POPULATED
    assert len(dec_rows) == 2
    assert abs(dec_rows[0][OPENXR_68_INDEX["eyes_closed_l"]] - 0.91) < 1e-6
    assert abs(dec_rows[0][OPENXR_68_INDEX["tongue_out"]] - 0.73) < 1e-6
    for bad_blob in (b"BAD", b"FPXR6800" + blob[8:], blob[:-4]):
        try:
            decode_fpxr6801(bad_blob)
            raise AssertionError("decode_fpxr6801 accepted corrupt payload")
        except ValueError:
            pass
    print("[PASS] FPXR6801 binary encode/decode round-trip & corruption rejection")

    # End-to-end export_fitted_sequence tests (training_eligible true vs fixture false vs preview false)
    with tempfile.TemporaryDirectory() as td2:
        out_root = Path(td2) / "exports"
        approved_entry = ClipEntry(
            clip_id="pd_export_01",
            path="/content/open/pd_export_01.mp4",
            license="CC0",
            source="open-stage",
            archetype="neutral",
            subject_id="anon_01",
            consent_or_url="https://example.org/pd_export_01",
        )
        expr_rows = [sample_row["expression_383"], [0.0] * GNM_EXPRESSION_DIM]
        xr_rows = [sample_row["openxr_68"], [0.0] * OPENXR_FACE_BLENDSHAPES]
        pose_rows = [sample_row["head_pose_6d"], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]

        meta_real = export_fitted_sequence(
            approved_entry,
            out_root / "official",
            expr_383_rows=expr_rows,
            openxr_68_rows=xr_rows,
            head_pose_6d_rows=pose_rows,
            output_expression_names=OPENXR_68_NAMES,
            fps=30.0,
            sha256_input="deadbeef01234567",
            mapper_backend="gnm_openxr_conversion_litert",
            training_eligible=True,
            eye_gaze_populated=True,
        )
        assert meta_real["training_eligible"] is True and meta_real["training_ready"] is True
        assert meta_real["identity_stripped"] is True and meta_real["openxr_channel_order_verified"] is True
        real_dir = out_root / "official" / approved_entry.clip_id
        emitted_lines = (real_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(emitted_lines) == 2
        row0 = json.loads(emitted_lines[0])
        assert "identity_253" not in row0 and len(row0["expression_383"]) == 383 and len(row0["openxr_68"]) == 68
        _, _, bin_rows = decode_fpxr6801((real_dir / "openxr_68.fpxr").read_bytes())
        assert len(bin_rows) == 2 and abs(bin_rows[0][24] - 0.64) < 1e-6

        meta_fix = export_fitted_sequence(
            approved_entry,
            out_root / "fixture",
            expr_383_rows=expr_rows,
            openxr_68_rows=xr_rows,
            head_pose_6d_rows=pose_rows,
            output_expression_names=OPENXR_68_NAMES,
            fps=30.0,
            sha256_input="deadbeef01234567",
            mapper_backend="npz_linear_fixture",
            training_eligible=False,
        )
        assert meta_fix["training_eligible"] is False and meta_fix["training_ready"] is False

        bad_names = list(OPENXR_68_NAMES)
        bad_names[63], bad_names[64] = bad_names[64], bad_names[63]
        bad_out = out_root / "bad_order"
        try:
            export_fitted_sequence(
                approved_entry,
                bad_out,
                expr_383_rows=expr_rows,
                openxr_68_rows=xr_rows,
                head_pose_6d_rows=pose_rows,
                output_expression_names=bad_names,
                fps=30.0,
                sha256_input="deadbeef01234567",
                mapper_backend="gnm_openxr_conversion_litert",
                training_eligible=True,
            )
            raise AssertionError("export accepted swapped OpenXR channel order")
        except ValueError:
            assert not (bad_out / approved_entry.clip_id).exists()

        preview_meta = _build_preview_meta(
            approved_entry,
            sha256_input="deadbeef01234567",
            preview_mp4=out_root / "preview.mp4",
            stdout_tail="ok",
        )
        assert preview_meta["training_eligible"] is False and preview_meta["training_ready"] is False
        assert preview_meta["identity_stripped"] is False
    print("[PASS] export_fitted_sequence (official=eligible, fixture/preview=ineligible, order-mismatch aborted)")

    # Streaming SHA-256 parity across multiple chunks
    with tempfile.TemporaryDirectory() as td3:
        td3_path = Path(td3)
        blob_path = td3_path / "large_clip.mp4"
        payload_bytes = bytes((i * 73 + 19) & 0xFF for i in range(150_000))
        blob_path.write_bytes(payload_bytes)
        expected_sha = hashlib.sha256(payload_bytes).hexdigest()
        got_sha = sha256_file_streaming(str(blob_path), chunk_bytes=16384)
        assert got_sha == expected_sha, f"streaming SHA-256 mismatch: {got_sha} != {expected_sha}"
        print("[PASS] streaming SHA-256 parity (str & Path) across 16 KiB chunks")

        # Pre-flight mapper validation BEFORE fitter invocation + --skip-existing + beat-window wiring
        from unittest import mock

        test_entry = ClipEntry(
            clip_id="preflight_test_01",
            path=str(blob_path),
            license="CC0",
            source="open-stage",
            archetype="neutral",
            subject_id="anon_01",
            consent_or_url="https://example.org/preflight_test_01",
        )
        out_pf = td3_path / "out_pf"
        fitter_calls: list[dict[str, Any]] = []

        def _forbid_fitter(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("fit_clip_expressions_with_gnm MUST NOT be called on pre-flight/skip!")

        with mock.patch.object(sys.modules[__name__], "shutil") as mock_shutil, mock.patch.object(
            sys.modules[__name__], "fit_clip_expressions_with_gnm", side_effect=_forbid_fitter
        ):
            mock_shutil.which.return_value = "/usr/bin/ffmpeg"
            # 1) Missing --mapper-path fails BEFORE fitter
            try:
                export_clip_frames(test_entry, out_pf, mapper_path=td3_path / "missing_mapper")
                raise AssertionError("expected FileNotFoundError for missing --mapper-path")
            except FileNotFoundError:
                pass
            # 2) Missing --mapper-npz fails BEFORE fitter
            try:
                export_clip_frames(test_entry, out_pf, mapper_npz=td3_path / "missing.npz")
                raise AssertionError("expected FileNotFoundError for missing --mapper-npz")
            except FileNotFoundError:
                pass
            # 3) Invalid/unsupported --landmark-preset (incl. non-existent 'vit_base') fails BEFORE fitter
            for bad_preset in ("bad preset;rm", "vit_base"):
                try:
                    export_clip_frames(test_entry, out_pf, landmark_preset=bad_preset)
                    raise AssertionError(f"expected ValueError for invalid --landmark-preset={bad_preset!r}")
                except ValueError:
                    pass
            # 4) Pre-flight official mapper exception fails BEFORE fitter
            with mock.patch.object(
                sys.modules[__name__], "preflight_validate_mapper", side_effect=ValueError("bad mapper metadata")
            ):
                try:
                    export_clip_frames(test_entry, out_pf)
                    raise AssertionError("expected ValueError from preflight_validate_mapper")
                except ValueError as exc:
                    assert "bad mapper metadata" in str(exc)

        print("[PASS] pre-flight mapper & preset allowlist (rejects 'vit_base') fail BEFORE fitter invocation")

        # Beat-window wiring (quiet intro >= max_frames + late burst) + discontinuity markers + edge_xxs + --skip-existing
        pass1_calls: list[int | None] = []

        def _fake_fitter(
            clip_p: Path,
            *,
            gnm_root: Path,
            max_frames: int | None = None,
            landmark_preset: str = "vit_large",
            session: dict[str, Any] | None = None,
        ):
            fitter_calls.append({
                "path": str(clip_p),
                "max_frames": max_frames,
                "landmark_preset": landmark_preset,
                "session_reused": session is not None,
            })
            n = max_frames or 2
            return (
                [[0.0] * GNM_EXPRESSION_DIM for _ in range(n)],
                [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0] for _ in range(n)],
                None,
                None,
            )

        def _fake_arkit_two_bursts(_p: Path, _fps: float, max_frames: int | None = None) -> list[list[float]]:
            pass1_calls.append(max_frames)
            # 160-frame clip: quiet intro [0..99] >= max_frames, two disjoint bursts [40..60]? No: [100..120] & [135..155]
            # Wait: test quiet intro [0..99] + late burst [105..135] so max_frames=20 would have missed it if passed to Pass 1!
            seq = [[0.0] * MEDIAPIPE_ARKIT_DIM for _ in range(180)]
            for i in range(105, 135):
                seq[i][0] = math.sin((i - 105) * 0.45) * 0.8
            for i in range(150, 178):
                seq[i][1] = math.cos((i - 150) * 0.45) * 0.9
            return seq

        def _fake_slicer(_src: Path, dst: Path, _s: int, _e: int, _fps: float) -> None:
            dst.write_bytes(b"win")

        def _fake_map(expr_rows: Any, **_kwargs: Any):
            return ([[0.0] * OPENXR_FACE_BLENDSHAPES for _ in range(len(expr_rows))], list(OPENXR_68_NAMES), "fake_official", False)

        fake_session = {"id": "hoisted"}
        with mock.patch.object(sys.modules[__name__], "shutil") as mock_shutil, mock.patch.object(
            sys.modules[__name__], "preflight_validate_mapper", return_value={"mode": "official", "converter": object()}
        ), mock.patch.object(
            sys.modules[__name__], "fit_clip_expressions_with_gnm", side_effect=_fake_fitter
        ), mock.patch.object(
            sys.modules[__name__], "map_expressions_with_gnm_official", side_effect=_fake_map
        ):
            mock_shutil.which.return_value = "/usr/bin/ffmpeg"
            # Pass-2 cap=40 (> one 30-frame window) forces 2 disjoint windows & verifies quiet intro [0..104] wasn't truncated in Pass 1
            meta_bw = export_clip_frames(
                test_entry,
                out_pf,
                fps_override=30.0,
                max_frames=40,
                pass1_max_frames=None,
                landmark_preset="edge_xxs",
                use_beat_windows=True,
                beat_window_sec=1.0,
                beat_top_k=2,
                arkit_extractor=_fake_arkit_two_bursts,
                window_slicer=_fake_slicer,
                fitter_session=fake_session,
            )
            assert pass1_calls == [None], f"Pass-1 must not receive Pass-2 max_frames: {pass1_calls}"
            assert meta_bw["beat_windows_used"] is True and len(meta_bw["window_boundaries"]) == 2
            assert meta_bw["window_boundaries"][0]["source_start_frame"] >= 90, f"missed late burst: {meta_bw['window_boundaries']}"
            assert meta_bw["frame_count"] == 40
            assert meta_bw["landmark_preset"] == "edge_xxs"
            assert fitter_calls and all(c["landmark_preset"] == "edge_xxs" and c["session_reused"] for c in fitter_calls)
            clip_dir = out_pf / test_entry.clip_id
            assert not list(clip_dir.glob("*.tmp")), "leftover .tmp file after atomic export!"
            jsonl_rows = [json.loads(line) for line in (clip_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
            assert len(jsonl_rows) == 40
            assert jsonl_rows[0]["source_frame_idx"] == meta_bw["window_boundaries"][0]["source_start_frame"]
            assert any(r.get("discontinuity") is True for r in jsonl_rows), "expected discontinuity marker across disjoint windows"
            assert abs(jsonl_rows[0]["t_sec"] - (jsonl_rows[0]["source_frame_idx"] / 30.0)) < 1e-4

            # --skip-existing must bypass fitter when SHA-256 + header/size + training_eligible match
            fitter_calls.clear()
            meta_skip = export_clip_frames(test_entry, out_pf, fps_override=30.0, skip_existing=True)
            assert meta_skip["skipped_existing"] is True and not fitter_calls

            # Strict check_existing_export negative checks (truncated fpxr, frame_count mismatch, non-training meta)
            orig_sha = meta_bw["sha256_input"]
            orig_meta_text = (clip_dir / "meta.json").read_text(encoding="utf-8")
            orig_bin = (clip_dir / "openxr_68.fpxr").read_bytes()
            # a) non-eligible rejected in training mode, allowed when require_training_eligible=False
            bad_meta = {**meta_bw, "training_eligible": False}
            (clip_dir / "meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")
            assert check_existing_export(clip_dir, orig_sha, require_training_eligible=True) is None
            assert check_existing_export(clip_dir, orig_sha, require_training_eligible=False) is not None
            # b) frame_count mismatch rejected
            (clip_dir / "meta.json").write_text(json.dumps({**meta_bw, "frame_count": 39}), encoding="utf-8")
            assert check_existing_export(clip_dir, orig_sha) is None
            # c) openxr_bin_bytes mismatch / truncated binary rejected
            (clip_dir / "meta.json").write_text(orig_meta_text, encoding="utf-8")
            (clip_dir / "openxr_68.fpxr").write_bytes(orig_bin[:-4])
            assert check_existing_export(clip_dir, orig_sha) is None
            (clip_dir / "openxr_68.fpxr").write_bytes(orig_bin)

            # --full-clip bypasses beat-windowing when SHA changes
            blob_path.write_bytes(payload_bytes + b"!")
            meta_full = export_clip_frames(
                test_entry,
                out_pf,
                fps_override=30.0,
                skip_existing=True,
                use_beat_windows=False,
                max_frames=3,
                arkit_extractor=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("beat spotter called with --full-clip!")),
            )
            assert meta_full["beat_windows_used"] is False and len(fitter_calls) == 1 and fitter_calls[0]["max_frames"] == 3
        print("[PASS] G1/G2/G5/G6: disjoint window markers, model reuse, Pass-1 un-truncated late burst, edge_xxs, atomic + strict skip-existing")

    # Cross-check OPENXR_68_NAMES directly against Rust openxr_face.rs if present in repo
    rust_path = Path(__file__).resolve().parent.parent / "crates" / "foreplay-motion" / "src" / "openxr_face.rs"
    if rust_path.is_file():
        rust_src = rust_path.read_text(encoding="utf-8")
        m = re.search(r"pub const OPENXR_68_NAMES:.*?=\s*\[(.*?)\];", rust_src, re.S)
        assert m is not None, "could not locate OPENXR_68_NAMES in openxr_face.rs"
        rust_names = tuple(re.findall(r'"([a-z0-9_]+)"', m.group(1)))
        assert rust_names == OPENXR_68_NAMES, f"Python/Rust OPENXR_68_NAMES drift: {rust_names} != {OPENXR_68_NAMES}"
        print("[PASS] OPENXR_68_NAMES matches crates/foreplay-motion/src/openxr_face.rs")

    print(f"[SAMPLE_FRAME_JSONL] {json.dumps(sample_row, allow_nan=False, separators=(',', ':'))}")
    dt = time.perf_counter() - t0
    print(f"[DRY-RUN OK] elapsed={dt:.3f}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Two-pass Apache-2.0 Google GNM open dataset extractor")
    ap.add_argument("--manifest", type=Path, help="JSON manifest of Heap-1 open video clips")
    ap.add_argument("--preview-only", action="store_true", help="Render review videos from the manifest without producing training data")
    ap.add_argument("--export-frames", action="store_true", help="Run real GNM 383->68 fitting and export frames.jsonl + openxr_68.fpxr + meta.json")
    ap.add_argument("--mapper-path", type=Path, help="Optional local official GNM OpenXR LiteRT model.tflite or directory with metadata.json")
    ap.add_argument("--mapper-npz", type=Path, help="Optional linear-mapper test fixture .npz (forces training_eligible=false)")
    ap.add_argument("--max-frames", type=int, help="Optional positive Pass-2 output frame cap for --export-frames")
    ap.add_argument("--pass1-max-frames", type=int, default=None, help="Optional positive frame cap for Pass-1 MediaPipe scan (default: full clip)")
    ap.add_argument("--fps", type=float, help="Optional positive FPS override for --export-frames")
    ap.add_argument("--landmark-preset", type=str, default="vit_large", help="Landmark model preset: vit_large or edge_xxs (default: vit_large)")
    ap.add_argument("--skip-existing", action="store_true", help="Skip clips with valid existing openxr_68.fpxr + frames.jsonl matching input SHA-256")
    win_group = ap.add_mutually_exclusive_group()
    win_group.add_argument(
        "--use-beat-windows",
        dest="use_beat_windows",
        action="store_true",
        default=True,
        help="Run Pass-1 MediaPipe beat-spotting windows before GNM fitting (default: enabled)",
    )
    win_group.add_argument(
        "--full-clip",
        dest="use_beat_windows",
        action="store_false",
        help="Fit the entire clip without Pass-1 beat-window selection",
    )
    ap.add_argument("--beat-window-sec", type=float, default=2.0, help="Pass-1 beat window length in seconds")
    ap.add_argument("--beat-top-k", type=int, default=8, help="Maximum non-overlapping Pass-1 beat windows per clip")
    ap.add_argument("--beat-min-energy", type=float, default=0.015, help="Minimum Pass-1 blendshape velocity energy")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/gnm_out"))
    ap.add_argument("--gnm-root", type=Path, default=Path("/content/GNM"), help="Path to cloned google/GNM repo")
    ap.add_argument("--dry-run-unit-test", action="store_true")
    ap.add_argument("--emit-sample-row", action="store_true", help="Emit one strict-validated frames.jsonl row for cross-language tests")
    ap.add_argument("--smoke-gnm-bundled", action="store_true", help="Run google/GNM on its bundled Apache-2.0 sample video")

    # --build-manifest helper options
    ap.add_argument("--build-manifest", type=Path, metavar="DIR", help="Index clean open/self-recorded clips in DIR into a manifest")
    ap.add_argument("--license", dest="license_name", type=str, help="Explicit Heap-1 allowlisted license for --build-manifest")
    ap.add_argument("--source", type=str, help="Source description for --build-manifest")
    ap.add_argument("--consent-or-url", type=str, help="Performer consent ref or provenance URL for --build-manifest")
    ap.add_argument("--archetype", type=str, default="general", help="Archetype label for --build-manifest")
    ap.add_argument("--subject-id", type=str, default="anon", help="Subject ID label for --build-manifest")
    ap.add_argument("--out", type=Path, metavar="MANIFEST_JSON", help="Output manifest JSON path for --build-manifest")
    args = ap.parse_args()

    if args.dry_run_unit_test:
        return run_dry_run_unit_test()

    if args.emit_sample_row:
        print(json.dumps(build_sample_export_row(), allow_nan=False, separators=(",", ":")))
        return 0

    if args.build_manifest is not None:
        missing = [
            flag
            for flag, val in (
                ("--license", args.license_name),
                ("--source", args.source),
                ("--consent-or-url", args.consent_or_url),
                ("--out", args.out),
            )
            if not val
        ]
        if missing:
            ap.error(f"--build-manifest requires: {', '.join(missing)}")
        try:
            entries = build_manifest_from_dir(
                args.build_manifest,
                license_name=args.license_name,
                source=args.source,
                consent_or_url=args.consent_or_url,
                out_path=args.out,
                archetype=args.archetype,
                subject_id=args.subject_id,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2
        print(f"[manifest] wrote {len(entries)} approved clip(s) to {args.out}")
        return 0

    if args.smoke_gnm_bundled:
        try:
            stats = smoke_test_gnm_bundled(args.gnm_root, args.out_dir)
        except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2
        print(json.dumps(stats, indent=2))
        return 0

    if not args.manifest:
        ap.error("provide --manifest, --build-manifest, --smoke-gnm-bundled, --emit-sample-row, or --dry-run-unit-test")
    if args.preview_only and args.export_frames:
        ap.error("--preview-only and --export-frames are mutually exclusive")
    if (args.mapper_path or args.mapper_npz) and not args.export_frames:
        ap.error("--mapper-path and --mapper-npz require --export-frames")
    if args.mapper_path and args.mapper_npz:
        ap.error("pass at most one of --mapper-path or --mapper-npz")
    if not args.preview_only and not args.export_frames:
        ap.error("choose --export-frames (numeric 383->68 training export) or --preview-only (review overlay videos only)")
    if args.max_frames is not None and args.max_frames <= 0:
        ap.error("--max-frames must be positive")
    if args.pass1_max_frames is not None and args.pass1_max_frames <= 0:
        ap.error("--pass1-max-frames must be positive")
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0.0):
        ap.error("--fps must be finite and positive")
    if not math.isfinite(args.beat_window_sec) or args.beat_window_sec <= 0.0:
        ap.error("--beat-window-sec must be finite and positive")
    if args.beat_top_k <= 0:
        ap.error("--beat-top-k must be positive")
    if not math.isfinite(args.beat_min_energy) or args.beat_min_energy < 0.0:
        ap.error("--beat-min-energy must be finite and non-negative")

    approved, rejected = load_and_gate_manifest(args.manifest)
    print(f"[gate] approved={len(approved)} rejected={len(rejected)}")
    for r in rejected:
        print(f"  [REJECT] {r['clip_id']}: {r['reason']}")
    if not approved:
        print("[ERROR] zero Heap-1 approved clips in manifest", file=sys.stderr)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.preview_only:
        for entry in approved:
            render_gnm_preview(entry, args.out_dir, gnm_root=args.gnm_root)
        return 0

    if args.mapper_npz is not None:
        print("[WARN] --mapper-npz test fixture enabled; exported meta.json will mark training_eligible=false", file=sys.stderr)
    summaries: list[dict[str, Any]] = []
    try:
        preset = _validate_landmark_preset(args.landmark_preset, gnm_root=args.gnm_root)
        # Hoist mapper pre-flight once per batch (outside per-clip loop).
        batch_preflight = preflight_validate_mapper(
            gnm_root=args.gnm_root,
            mapper_path=args.mapper_path,
            mapper_npz=args.mapper_npz,
        )
        batch_session_cache = _GNMSessionCache(gnm_root=args.gnm_root, landmark_preset=preset)
        for entry in approved:
            summaries.append(
                export_clip_frames(
                    entry,
                    args.out_dir,
                    gnm_root=args.gnm_root,
                    mapper_path=args.mapper_path,
                    mapper_npz=args.mapper_npz,
                    max_frames=args.max_frames,
                    pass1_max_frames=args.pass1_max_frames,
                    fps_override=args.fps,
                    landmark_preset=preset,
                    skip_existing=args.skip_existing,
                    use_beat_windows=args.use_beat_windows,
                    beat_window_sec=args.beat_window_sec,
                    beat_top_k=args.beat_top_k,
                    beat_min_energy=args.beat_min_energy,
                    preflight=batch_preflight,
                    session_cache=batch_session_cache,
                )
            )
    except (FileNotFoundError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"exported": len(summaries), "clips": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
