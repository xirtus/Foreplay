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
     articulated tongue, pupil dilation), 3D head pose, and mapped 68 OpenXR blendshapes.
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
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

OPENXR_FACE_BLENDSHAPES: int = 68
GNM_EXPRESSION_DIM: int = 383
GNM_IDENTITY_DIM: int = 253
MEDIAPIPE_ARKIT_DIM: int = 52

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
        if ok:
            approved.append(entry)
        else:
            rejected.append({"clip_id": entry.clip_id, "reason": reason})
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


def anonymize_gnm_frame(frame: dict[str, Any]) -> dict[str, Any]:
    """Strip 253-D identity shape vectors so only generic timing/expression curves export."""
    expr = frame.get("expression_383", [])
    openxr = frame.get("openxr_68", [])
    pose = frame.get("head_pose_6d", [])
    if len(expr) != GNM_EXPRESSION_DIM:
        raise ValueError(f"expected expression_383 len {GNM_EXPRESSION_DIM}, got {len(expr)}")
    if len(openxr) != OPENXR_FACE_BLENDSHAPES:
        raise ValueError(f"expected openxr_68 len {OPENXR_FACE_BLENDSHAPES}, got {len(openxr)}")
    return {
        "t_sec": round(_clean_finite_float(frame["t_sec"]), 5),
        "head_pose_6d": [round(_clean_finite_float(x), 6) for x in pose],
        "expression_383": [round(_clean_finite_float(x), 6) for x in expr],
        "openxr_68": [round(_clean_unit_float(x), 6) for x in openxr],
    }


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
        "sha256_input": hashlib.sha256(sample_video.read_bytes()).hexdigest()[:16],
        "preview_mp4": str(preview_mp4),
        "preview_bytes": preview_mp4.stat().st_size if preview_mp4.exists() else 0,
        "elapsed_sec": elapsed,
        "openxr_68_count": len(OPENXR_68_NAMES),
        "expression_dim": GNM_EXPRESSION_DIM,
        "identity_stripped": False,
        "training_ready": False,
        "extra_outputs": extra_outputs,
        "stdout_tail": proc.stdout[-500:],
    }
    stats_path = smoke_dir / "smoke_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def render_gnm_preview(entry: ClipEntry, out_dir: Path, gnm_root: Path = Path("/content/GNM")) -> dict[str, Any]:
    """Run the upstream fitter's overlay-video output for visual review."""
    gnm_script = gnm_root / "gnm" / "prediction" / "examples" / "fit_gnm_to_video.py"
    if not gnm_script.exists():
        raise FileNotFoundError(_gnm_install_hint(gnm_root))
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required on PATH for video decoding")
    clip_path = Path(entry.path)
    if not clip_path.exists():
        raise FileNotFoundError(f"missing clip: {clip_path}")

    clip_out = out_dir / entry.clip_id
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
    meta = {
        "clip_id": entry.clip_id,
        "license": entry.license,
        "source": entry.source,
        "archetype": entry.archetype,
        "identity_stripped": False,
        "training_ready": False,
        "sha256_input": hashlib.sha256(clip_path.read_bytes()).hexdigest()[:16],
        "preview_mp4": str(preview_mp4),
        "stdout_tail": proc.stdout[-500:],
    }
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
        print("[PASS] malformed manifest types, empty clip paths, and unsafe clip identifiers rejected")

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
    print("[PASS] GNM-383 + OpenXR-68 export, non-finite clamping & 253-D identity stripping")

    dt = time.perf_counter() - t0
    print(f"[DRY-RUN OK] elapsed={dt:.3f}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Two-pass Apache-2.0 Google GNM open dataset extractor")
    ap.add_argument("--manifest", type=Path, help="JSON manifest of Heap-1 open video clips")
    ap.add_argument("--preview-only", action="store_true", help="Render review videos from the manifest without producing training data")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/gnm_out"))
    ap.add_argument("--gnm-root", type=Path, default=Path("/content/GNM"), help="Path to cloned google/GNM repo")
    ap.add_argument("--dry-run-unit-test", action="store_true")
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
        ap.error("provide --manifest, --build-manifest, --smoke-gnm-bundled, or --dry-run-unit-test")
    if not args.preview_only:
        ap.error("the upstream fitter exports overlay videos only. Use --preview-only for review; training requires fitted expression and OpenXR-68 frame export")

    approved, rejected = load_and_gate_manifest(args.manifest)
    print(f"[gate] approved={len(approved)} rejected={len(rejected)}")
    for r in rejected:
        print(f"  [REJECT] {r['clip_id']}: {r['reason']}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for entry in approved:
        render_gnm_preview(entry, args.out_dir, gnm_root=args.gnm_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
