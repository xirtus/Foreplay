#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Instinct FLOW Suite 5 Clean QAT + FP16 + Whole-Subject Holdout Trainer.

License & Dataset Policy (STRICT — Commercial-Safe Open Only):
  - Code license: MPL-2.0
  - Heap-1 open corpora supported:
      1. 100STYLE             (CC BY 4.0 — BVH only; __MACOSX and .fbx excluded)
      2. CMU MoCap            (Unrestricted — Carnegie Mellon Graphics Lab)
      3. BEAT2                (Apache-2.0 — haiyangliu0/BEAT2 EN/ES/JP/ZH)
      4. ACCAD                (CC BY 3.0 — Ohio State Female1 + Male1 BVHs)
      5. exptech/g1-moves     (CC BY 4.0 — HuggingFace *.bvh only)
      6. AIST++ v1.0          (CC BY 4.0 — official Google GitHub release v1.0)
  - Strictly excluded (NOT downloaded, NOT read, NOT referenced):
      CORE4D (CC BY-NC 4.0), LaFAN1 (CC BY-NC-ND), SFU, InterHuman, TRUMANS,
      HUMOTO, S-Lab, and any NC / gated dataset.

Key Upgrades over Suite 4 Apex:
  1. Whole-subject + whole-take deterministic hash holdout split by
     (dataset, subject_id, take_id) with SHA-256 — ZERO frame leakage across
     train/val and mirror twins kept strictly inside the same split (#1016).
  2. Straight-Through Estimator (STE) per-row symmetric int8 QAT + per-row
     percentile weight clipping (--clip-pct 0.995) targeting the 138.8 deg
     v6_apex PTQ outlier collapse observed in probe_m1_distill_int8.
  3. Dual export: standard FPINST03 (f32) (+ optional FPINST01 .bin) AND a
     JSON metadata report (plus compact FPINST03 sources metadata) recording
     simulated i8 QAT vs fp16 angular errors (mean_deg, p95_deg, max_deg) per
     style preset (uncond, fatigue, superhero, martial).
  4. T4-safe precision guard: enables bfloat16 only when
     torch.cuda.get_device_capability(0)[0] >= 8 and is_bf16_supported();
     falls back to float16 + GradScaler on Tesla T4 (sm_75).
  5. Fast CPU --dry-run-unit-test flag (< 3 s) verifying the STE quantizer,
     percentile clipper, whole-subject splitter, and FPINST03 binary writer.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fnmatch
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any
import zipfile

try:
    import numpy as np
except ImportError:  # Allows stdlib-only local verification of --dry-run-unit-test
    np = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Constants verified against foreplay-motion Rust source & Suite 4 Apex:
#   - src/instinct.rs      (FPINST01, IN=18, OUT=132, REACH=0.84, max=4096)
#   - src/flow/flat_mlp.rs (FPINST03, LANE=8, SCRATCH_CAP=512, STYLE_CACHE_CAP=1024)
#   - src/flow/style_cond.rs (STYLE_RANK=4, STYLE_DIM=12)
# ---------------------------------------------------------------------------

SEED = 20261229

INSTINCT_IN = 18
INSTINCT_OUT = 132
INSTINCT_REACH = 0.84
FLAT_MLP_LANE = 8
FLAT_MLP_SCRATCH_CAP = 512
FLAT_MLP_STYLE_CACHE_CAP = 1024
MASTER_HIDDEN = 512
STYLE_RANK = 4
STYLE_DIM = 12
TARGET_FPS = 30.0
FPINST03_MAX_SOURCES_BYTES = 1_048_576

INSTINCT_JOINTS = [
    "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase",
    "RightLeg", "RightShin", "RightFoot", "RightToeBase",
]
INSTINCT_TIPS = ["LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head"]
MIRROR_TWIN = [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 6, 7, 8, 9, 18, 19, 20, 21, 14, 15, 16, 17]

STYLE_NAMES = [
    "fatigue", "fear", "confidence", "anger", "sadness", "joy",
    "inj_l", "inj_r", "age", "heaviness", "hero", "martial",
]

# Style presets audited in the FPINST03 QAT vs FP16 error report.
STYLE_PRESETS: dict[str, dict[int, float]] = {
    "uncond": {},
    "fatigue": {0: 1.0},    # fatigue
    "superhero": {10: 1.0}, # hero
    "martial": {11: 1.0},   # martial
}

STYLE_RULES = [
    (0, re.compile(r"(tired|exhaust|fatigue|weary|drunk|slump|sleepy|bentforward|slouch|flicklegs|bentknees|yawn|drowsy|lazy|groggy)", re.I), 0.85),
    (1, re.compile(r"(scared|afraid|fear|terrified|cower|panic|cautious|sneak|tiptoe|paranoi|shy|wimpy|duck|onheels|nervous|startle|timid|creep)", re.I), 0.85),
    (2, re.compile(r"(proud|confident|strut|swagger|bold|royal|posh|dominant|march|superhero|hero|cool|sexy|catwalk|handsinpockets|handsonhips|charleston|model|upright)", re.I), 0.85),
    (3, re.compile(r"(angry|furious|rage|aggress|frantic|mad|stomping|mean|intense|fight|wide|argue|yell|shout|brawl|slam|pound|irritat|krump)", re.I), 0.85),
    (4, re.compile(r"(sad|depress|deject|grief|miserable|downcast|hurt|injured|pain|cry|weep|sob|mourn|broken|gloomy|lonely|unhappy)", re.I), 0.80),
    (5, re.compile(r"(happy|joy|elated|excited|cheer|skip|hop|bounce|bouncy|dance|jazz|skipping|playful|flamboyant|cheerful|giddy|silly|swinging|star|laugh|celebrat|salsa|disco|twist|groove|pop|lock|house|waack|ballet|aist)", re.I), 0.85),
    (6, re.compile(r"(leftleg|limpleft|leftlimp|leftfoot|hurtleft|injuredleft|peglegleft)", re.I), 0.90),
    (7, re.compile(r"(rightleg|limpright|rightlimp|limp|hobble|sprain|crutch|hurtleg|injuredleg)", re.I), 0.80),
    (8, re.compile(r"(old|elder|aged|senior|fragile|granny|grandpa|stiff|robot|zombi|zombie|arthrit|frail|cane|shuffle)", re.I), 0.85),
    (9, re.compile(r"(heavy|carry|drag|pull|push|weight|fat|wide|gorilla|bear|ape|monster|ogre|giant|bigsteps|dinosaur|lift|crate|box|haul|shovel|dig|burden)", re.I), 0.85),
    (10, re.compile(r"(superhero|hero|fly|jump|flip|acro|vault|leap|dash|sprint|parkour|spin|lunge|airplane|gymnast|cartwheel|handspring|somersault|run|hurdle|dunk|break|gBR)", re.I), 0.85),
    (11, re.compile(r"(box|punch|kick|martial|kung|karate|fight|guard|block|sparr|ninj|samurai|sneak|stealth|combat|sword|highknees|wushu|fenc|taekwondo|judo|tai.?chi|katana|staff|kata|roundhouse|uppercut)", re.I), 0.90),
]

AIST_GENRE_MAP = {
    "gBR": "breakdance acro flip parkour martial_parkour",
    "gPO": "popping dance hiphop groove",
    "gLO": "locking dance funky groove",
    "gMH": "middle hiphop dance groove",
    "gLH": "la hiphop dance groove",
    "gHO": "house dance footwork groove",
    "gWA": "waacking dance expressive",
    "gKR": "krump dance intense angry fight",
    "gJS": "street jazz dance expressive",
    "gJB": "ballet jazz dance graceful spin",
}

CMU_SUBJECT_FALLBACK: dict[str, str] = {
    "01": "playground climb jump swing", "02": "walk run jump sword punch dance everyday",
    "03": "walk uneven terrain", "05": "dance ballet expressive walk",
    "06": "basketball dribble shoot walk", "07": "walk locomotion", "08": "walk locomotion",
    "09": "run sprint locomotion", "10": "soccer kick locomotion", "11": "soccer kick",
    "12": "walk tai chi locomotion", "13": "jump boxing punch drink sit laugh wave wash everyday domestic",
    "14": "jump boxing drink sit wash clean everyday domestic",
    "15": "walk dance basketball boxing jump wave", "16": "walk run jump locomotion",
    "17": "walk anger stealth limp strut", "18": "walk jump climb", "19": "walk climb",
    "20": "walk greet sit wave dance jump", "21": "walk greet sit wave dance",
    "22": "walk greet conversation sit", "23": "walk greet conversation sit wave",
    "24": "boxing punch kick martial", "26": "walk run sit everyday",
    "27": "walk sit lean stretch", "28": "walk carry sit push pull",
    "29": "walk sit lean reach", "30": "walk sit domestic", "32": "walk locomotion",
    "35": "walk run locomotion", "36": "walk locomotion", "37": "walk locomotion",
    "38": "walk run locomotion", "39": "walk locomotion", "40": "walk locomotion",
    "41": "walk jump climb", "43": "walk locomotion", "45": "walk locomotion",
    "46": "walk locomotion", "47": "walk locomotion", "49": "run jump balance gymnast acro",
    "54": "animal pantomime", "55": "dance expressive happy",
    "56": "jump skip hop throw catch sport", "60": "salsa dance partner social_contact",
    "61": "salsa dance partner social_contact", "62": "everyday kitchen domestic sit eat drink clean",
    "63": "golf swing sport", "64": "golf swing sport", "69": "walk locomotion",
    "70": "walk locomotion", "73": "walk locomotion", "74": "walk locomotion",
    "75": "jump twist acrobat", "76": "walk sit reach everyday", "77": "walk climb carry everyday",
    "78": "walk locomotion", "79": "everyday sit wash eat drink cook clean domestic stretch yoga",
    "80": "everyday wash eat drink clean sit domestic", "81": "walk climb jump",
    "82": "walk locomotion", "83": "walk locomotion", "85": "jump flip acrobat parkour twist gymnast",
    "86": "walk run jump martial punch kick sport sit stretch",
    "87": "acro flip handstand cartwheel gymnast", "88": "acro flip cartwheel gymnast",
    "90": "cartwheel flip acrobat martial kick jump", "91": "walk balance sit carry",
    "93": "dance ballet charleston happy", "94": "dance ballet charleston happy",
    "102": "basketball dribble shoot sport", "104": "walk locomotion", "105": "walk locomotion",
    "106": "walk locomotion", "107": "walk locomotion", "111": "everyday domestic walk sit reach",
    "113": "walk carry sit everyday", "114": "everyday domestic walk reach carry",
    "115": "everyday domestic walk sit carry", "118": "walk sport jump",
    "120": "walk locomotion", "121": "walk locomotion", "122": "walk locomotion",
    "123": "walk locomotion", "124": "boxing throw basketball sport jump",
    "125": "swim stroke sport", "126": "swim stroke sport", "127": "run sprint jump sport",
    "128": "walk locomotion", "131": "walk jump climb", "132": "walk everyday sit",
    "133": "walk everyday sit", "135": "martial kung fu wushu sword kick punch",
    "136": "walk run locomotion", "137": "walk run locomotion", "138": "walk locomotion",
    "139": "walk locomotion", "140": "walk carry domestic", "141": "run jump obstacle sport acro",
    "142": "stylized walk happy sad angry tired shy old proud",
    "143": "walk run jump punch kick martial sport", "144": "walk run jump punch kick martial sport",
}

SMPLX_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
SMPLX_OFFSETS_LIST = [
    [0, 0, 0], [0.088, -0.095, 0], [-0.088, -0.095, 0], [0, 0.095, 0],
    [0, -0.40, 0], [0, -0.40, 0], [0, 0.12, 0],
    [0, -0.40, 0], [0, -0.40, 0], [0, 0.14, 0],
    [0, -0.05, 0.13], [0, -0.05, 0.13], [0, 0.14, 0],
    [0.07, 0.11, 0], [-0.07, 0.11, 0], [0, 0.13, 0],
    [0.12, 0, 0], [-0.12, 0, 0], [0.27, 0, 0], [-0.27, 0, 0], [0.25, 0, 0], [-0.25, 0, 0],
]
SMPLX_TO_INST = [3, 6, 9, 12, None, 15, 13, 16, 18, 20, 14, 17, 19, 21, 1, 4, 7, 10, 2, 5, 8, 11]

OPEN_LICENSES: dict[str, str] = {
    "100STYLE": "CC BY 4.0 (BVH only; __MACOSX and .fbx excluded)",
    "CMU_MoCap": "Unrestricted (Carnegie Mellon University Graphics Lab)",
    "BEAT2": "Apache-2.0 (haiyangliu0/BEAT2 EN/ES/JP/ZH)",
    "ACCAD": "CC BY 3.0 (Ohio State University Female1+Male1 BVHs)",
    "exptech/g1-moves": "CC BY 4.0 (HF *.bvh only)",
    "AIST++_v1.0": "CC BY 4.0 (official Google GitHub release v1.0)",
    "output_weights": "MPL-2.0 / commercial-safe open",
}

EXCLUDED_DATASETS: list[str] = [
    "CORE4D (CC BY-NC 4.0 — strictly excluded)",
    "LaFAN1 (CC BY-NC-ND — strictly excluded)",
    "SFU, InterHuman, TRUMANS, HUMOTO, S-Lab (strictly excluded)",
    "Any gated or non-commercial (NC) dataset (strictly excluded)",
]


# ---------------------------------------------------------------------------
# Pure-stdlib helpers (shared by both training and --dry-run-unit-test)
# ---------------------------------------------------------------------------


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pad_lane(n: int) -> int:
    return (n + (FLAT_MLP_LANE - 1)) & ~(FLAT_MLP_LANE - 1)


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.split(":")[-1].lower())


def _hash_unit_float(seed: int, *parts: str) -> float:
    """Deterministic cross-platform SHA-256 hash mapped uniformly to [0, 1)."""
    h = hashlib.sha256()
    h.update(f"{seed}|".encode("utf-8"))
    for part in parts:
        h.update(part.encode("utf-8", errors="ignore"))
        h.update(b"\x1f")
    return int.from_bytes(h.digest()[:8], "big") / float(1 << 64)


def assign_split_key(
    dataset: str,
    subject_id: str,
    take_id: str,
    val_subject_frac: float = 0.08,
    val_take_frac: float = 0.04,
    seed: int = SEED,
) -> tuple[str, str]:
    """Deterministic whole-subject + whole-take split (zero frame leakage).

    1. All takes belonging to a subject selected by the subject hash go to val.
    2. Remaining takes may be held out whole by the (dataset, subject_id, take_id) hash.
    3. Every mirror twin is generated strictly inside its parent take's split.
    """
    if not (0.0 <= val_subject_frac < 1.0):
        raise ValueError(f"val_subject_frac must be in [0, 1), got {val_subject_frac}")
    if not (0.0 <= val_take_frac < 1.0):
        raise ValueError(f"val_take_frac must be in [0, 1), got {val_take_frac}")
    if val_subject_frac > 0.0 and _hash_unit_float(seed, "subject", dataset, subject_id) < val_subject_frac:
        return "val", "subject_holdout"
    if val_take_frac > 0.0 and _hash_unit_float(seed, "take", dataset, subject_id, take_id) < val_take_frac:
        return "val", "take_holdout"
    return "train", "train"


def extract_take_identity(dataset: str, rel_path: str) -> tuple[str, str]:
    """Extract canonical (subject_id, take_id) for Heap-1 open corpora."""
    p = Path(rel_path)
    stem = p.stem
    parent = p.parent.name or "root"
    if dataset == "100STYLE":
        return parent, stem
    if dataset == "CMU":
        m = re.match(r"(\d+)_(\d+)", stem)
        if m:
            subj = f"{int(m.group(1)):02d}"
            return subj, f"{subj}_{int(m.group(2)):02d}"
        return parent, stem
    if dataset == "BEAT2":
        code = p.name.split("__", 1)[0] if "__" in p.name else "en"
        rest = p.name.split("__", 1)[1] if "__" in p.name else p.name
        spk = rest.split("_", 1)[0]
        return f"{code}__{spk}", stem
    if dataset in ("ACCAD_F1", "ACCAD_M1"):
        subj = "Female1" if dataset == "ACCAD_F1" else "Male1"
        return subj, stem
    if dataset == "AIST++":
        m = re.search(r"_(d\d{2})_", stem)
        subj = m.group(1) if m else parent
        return subj, stem
    if dataset == "g1-moves":
        return parent, stem
    return parent, stem


def build_preset_style_list(preset_name: str) -> list[float]:
    if preset_name not in STYLE_PRESETS:
        raise ValueError(f"Unknown style preset {preset_name!r}; expected one of {list(STYLE_PRESETS)}")
    vec = [0.0] * STYLE_DIM
    for idx, val in STYLE_PRESETS[preset_name].items():
        vec[idx] = float(val)
    return vec


def infer_style_list(text: str) -> list[float]:
    s = [0.0] * STYLE_DIM
    for idx, pat, val in STYLE_RULES:
        if pat.search(text):
            s[idx] = val
    return s


def _percentile_row_limit_py(row: list[float], clip_pct: float) -> float:
    """Exact order-statistic percentile limit matching the NumPy/PyTorch clipper."""
    if not row:
        return 1e-8
    abs_vals = sorted(abs(float(v)) for v in row)
    n = len(abs_vals)
    idx = min(max(0, int(math.floor(clip_pct * (n - 1)))), max(0, n - 2) if n >= 2 else 0)
    return max(abs_vals[idx], 1e-8)


def clip_and_fake_quant_per_row_i8_py(
    matrix_2d: list[list[float]],
    clip_pct: float | None = 0.995,
) -> tuple[list[list[float]], list[float], float]:
    """Pure-Python reference for per-row percentile clip + symmetric i8 fake quant."""
    out_rows: list[list[float]] = []
    scales: list[float] = []
    clipped_count = 0
    total_count = 0
    for row in matrix_2d:
        total_count += len(row)
        if clip_pct is not None and 0.5 < clip_pct < 1.0:
            lim = _percentile_row_limit_py(row, clip_pct)
            eff = []
            for v in row:
                if v > lim:
                    clipped_count += 1
                    eff.append(lim)
                elif v < -lim:
                    clipped_count += 1
                    eff.append(-lim)
                else:
                    eff.append(float(v))
        else:
            eff = [float(v) for v in row]
        amax = max((abs(v) for v in eff), default=0.0)
        sc = max(amax, 1e-8) / 127.0
        scales.append(sc)
        q_row = [max(-127.0, min(127.0, math.floor(v / sc + 0.5) if v >= 0.0 else math.ceil(v / sc - 0.5))) * sc for v in eff]
        out_rows.append(q_row)
    return out_rows, scales, clipped_count / max(total_count, 1)


def _check_fpinst03_sizes(sizes: list[int]) -> None:
    assert 2 <= len(sizes) <= 16, f"Bad layer count: {len(sizes)}"
    assert sizes[0] == INSTINCT_IN and sizes[-1] == INSTINCT_OUT, f"Bad IO dims: {sizes}"
    assert all(s > 0 and pad_lane(s) <= FLAT_MLP_SCRATCH_CAP for s in sizes), (
        f"Exceeds SCRATCH_CAP={FLAT_MLP_SCRATCH_CAP}: {sizes}"
    )
    hidden_cache_total = sum(pad_lane(s) for s in sizes[1:-1])
    assert hidden_cache_total <= FLAT_MLP_STYLE_CACHE_CAP, (
        f"Hidden sum {hidden_cache_total} exceeds STYLE_CACHE_CAP={FLAT_MLP_STYLE_CACHE_CAP}"
    )


def pack_fpinst01(sizes: list[int], mean: Any, scale: Any, layers: list[tuple[Any, Any]], sources: str) -> bytes:
    """Pack exact FPINST01 binary (100% compatible with foreplay-motion src/instinct.rs)."""
    assert 2 <= len(sizes) <= 9
    assert sizes[0] == INSTINCT_IN and sizes[-1] == INSTINCT_OUT
    assert all(1 <= s <= 4096 for s in sizes)
    sb = sources.encode("utf-8")
    o = bytearray(b"FPINST01")
    o += struct.pack("<I", len(sizes))
    o += struct.pack(f"<{len(sizes)}I", *sizes)
    o += struct.pack("<I", len(sb)) + sb
    if np is not None:
        mf = np.asarray(mean, dtype=np.float32).reshape(INSTINCT_IN)
        sf = np.asarray(scale, dtype=np.float32).reshape(INSTINCT_IN)
        assert np.isfinite(mf).all() and np.isfinite(sf).all()
        o += mf.astype("<f4").tobytes()
        o += sf.astype("<f4").tobytes()
        for (li, lo), (w, b) in zip(zip(sizes[:-1], sizes[1:]), layers):
            wf = np.asarray(w, dtype=np.float32).reshape(lo, li)
            bf = np.asarray(b, dtype=np.float32).reshape(lo)
            assert np.isfinite(wf).all() and np.isfinite(bf).all()
            o += wf.astype("<f4").tobytes()
            o += bf.astype("<f4").tobytes()
    else:
        assert len(mean) == INSTINCT_IN and len(scale) == INSTINCT_IN
        assert all(math.isfinite(v) for v in mean) and all(math.isfinite(v) for v in scale)
        o += struct.pack(f"<{INSTINCT_IN}f", *mean)
        o += struct.pack(f"<{INSTINCT_IN}f", *scale)
        for (li, lo), (w, b) in zip(zip(sizes[:-1], sizes[1:]), layers):
            wf = [float(x) for row in w for x in row] if (w and isinstance(w[0], (list, tuple))) else [float(x) for x in w]
            bf = [float(x) for x in b]
            assert len(wf) == lo * li and len(bf) == lo
            assert all(math.isfinite(v) for v in wf) and all(math.isfinite(v) for v in bf)
            o += struct.pack(f"<{len(wf)}f", *wf)
            o += struct.pack(f"<{len(bf)}f", *bf)
    return bytes(o)


def pack_fpinst03(
    sizes: list[int],
    mean: Any,
    scale: Any,
    layers: list[tuple[Any, Any]],
    adapters: list[tuple[Any, Any, Any]] | None,
    sources: str,
) -> bytes:
    """Pack exact FPINST03 binary (100% compatible with foreplay-motion src/flow/flat_mlp.rs)."""
    _check_fpinst03_sizes(sizes)
    sb = sources.encode("utf-8")
    assert len(sb) <= FPINST03_MAX_SOURCES_BYTES, f"sources exceeds {FPINST03_MAX_SOURCES_BYTES} bytes"
    flags = 1 if adapters is not None else 0
    o = bytearray(b"FPINST03")
    o += struct.pack("<III", 1, flags, len(sizes))
    o += struct.pack(f"<{len(sizes)}I", *sizes)
    o += struct.pack("<I", len(sb)) + sb
    if np is not None:
        mf = np.asarray(mean, dtype=np.float32).reshape(INSTINCT_IN)
        sf = np.asarray(scale, dtype=np.float32).reshape(INSTINCT_IN)
        assert np.isfinite(mf).all() and np.isfinite(sf).all()
        o += mf.astype("<f4").tobytes()
        o += sf.astype("<f4").tobytes()
        for (li, lo), (w, b) in zip(zip(sizes[:-1], sizes[1:]), layers):
            wf = np.asarray(w, dtype=np.float32).reshape(lo, li)
            bf = np.asarray(b, dtype=np.float32).reshape(lo)
            assert np.isfinite(wf).all() and np.isfinite(bf).all()
            o += wf.astype("<f4").tobytes()
            o += bf.astype("<f4").tobytes()
        if adapters is not None:
            hidden_dims = sizes[1:-1]
            assert len(adapters) == len(hidden_dims)
            o += struct.pack("<II", STYLE_RANK, STYLE_DIM)
            for h_out, (p, g, bb) in zip(hidden_dims, adapters):
                pf = np.asarray(p, dtype=np.float32).reshape(STYLE_RANK, STYLE_DIM)
                gf = np.asarray(g, dtype=np.float32).reshape(STYLE_RANK, h_out)
                bf = np.asarray(bb, dtype=np.float32).reshape(STYLE_RANK, h_out)
                assert np.isfinite(pf).all() and np.isfinite(gf).all() and np.isfinite(bf).all()
                o += pf.astype("<f4").tobytes()
                o += gf.astype("<f4").tobytes()
                o += bf.astype("<f4").tobytes()
    else:
        assert len(mean) == INSTINCT_IN and len(scale) == INSTINCT_IN
        assert all(math.isfinite(v) for v in mean) and all(math.isfinite(v) for v in scale)
        o += struct.pack(f"<{INSTINCT_IN}f", *mean)
        o += struct.pack(f"<{INSTINCT_IN}f", *scale)
        for (li, lo), (w, b) in zip(zip(sizes[:-1], sizes[1:]), layers):
            wf = [float(x) for row in w for x in row] if (w and isinstance(w[0], (list, tuple))) else [float(x) for x in w]
            bf = [float(x) for x in b]
            assert len(wf) == lo * li and len(bf) == lo
            assert all(math.isfinite(v) for v in wf) and all(math.isfinite(v) for v in bf)
            o += struct.pack(f"<{len(wf)}f", *wf)
            o += struct.pack(f"<{len(bf)}f", *bf)
        if adapters is not None:
            hidden_dims = sizes[1:-1]
            assert len(adapters) == len(hidden_dims)
            o += struct.pack("<II", STYLE_RANK, STYLE_DIM)
            for h_out, (p, g, bb) in zip(hidden_dims, adapters):
                pf = [float(x) for row in p for x in row] if (p and isinstance(p[0], (list, tuple))) else [float(x) for x in p]
                gf = [float(x) for row in g for x in row] if (g and isinstance(g[0], (list, tuple))) else [float(x) for x in g]
                bf = [float(x) for row in bb for x in row] if (bb and isinstance(bb[0], (list, tuple))) else [float(x) for x in bb]
                assert len(pf) == STYLE_RANK * STYLE_DIM
                assert len(gf) == STYLE_RANK * h_out
                assert len(bf) == STYLE_RANK * h_out
                assert all(math.isfinite(v) for v in pf + gf + bf)
                o += struct.pack(f"<{len(pf)}f", *pf)
                o += struct.pack(f"<{len(gf)}f", *gf)
                o += struct.pack(f"<{len(bf)}f", *bf)
    return bytes(o)


def unpack_fpinst03_summary(blob: bytes) -> dict[str, Any]:
    """Validate FPINST03 framing, header, exact byte length, and return metadata."""
    assert len(blob) >= 24 and blob[:8] == b"FPINST03", "Bad FPINST03 magic/length"
    version, flags, n_layers = struct.unpack_from("<III", blob, 8)
    assert version == 1, f"Unsupported FPINST03 version: {version}"
    off = 20
    sizes = list(struct.unpack_from(f"<{n_layers}I", blob, off))
    off += 4 * n_layers
    _check_fpinst03_sizes(sizes)
    (src_len,) = struct.unpack_from("<I", blob, off)
    off += 4
    sources = blob[off:off + src_len].decode("utf-8")
    off += src_len
    off += 4 * (INSTINCT_IN * 2)  # mean + scale
    for li, lo in zip(sizes[:-1], sizes[1:]):
        off += 4 * (lo * li + lo)
    style_rank = style_dim = 0
    if flags & 1:
        style_rank, style_dim = struct.unpack_from("<II", blob, off)
        off += 8
        for h_out in sizes[1:-1]:
            off += 4 * (style_rank * style_dim + 2 * style_rank * h_out)
    assert off == len(blob), f"FPINST03 byte length mismatch: parsed={off} actual={len(blob)}"
    return {
        "version": version,
        "flags": flags,
        "sizes": sizes,
        "sources": sources,
        "style_rank": style_rank,
        "style_dim": style_dim,
        "bytes": len(blob),
    }


# ---------------------------------------------------------------------------
# NumPy Quantization, Geometry, & Heap-1 Open Corpus Loaders
# ---------------------------------------------------------------------------


def infer_style(text: str) -> Any:
    return np.asarray(infer_style_list(text), dtype=np.float32)


def fast_silu_np(x: Any) -> Any:
    u = np.clip(0.5 * x, -5.5, 5.5)
    z = u * u
    num = u * (z * (z * (z + 378.0) + 17325.0) + 135135.0)
    den = z * (z * (z * 28.0 + 3150.0) + 62370.0) + 135135.0
    t = np.clip(num / den, -1.0, 1.0)
    return 0.5 * x * (1.0 + t)


def exact_silu_np(x: Any) -> Any:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _row_clip_limits_np(w: Any, clip_pct: float) -> Any:
    """Deterministic lower order-statistic per-row |w| cap (drops top spikes cleanly)."""
    w_abs = np.abs(w.astype(np.float32, copy=False))
    n_cols = w_abs.shape[1]
    k = min(max(0, int(math.floor(clip_pct * (n_cols - 1)))), max(0, n_cols - 2) if n_cols >= 2 else 0)
    return np.maximum(np.partition(w_abs, k, axis=1)[:, k:k + 1], 1e-8)


def clip_weights_percentile_np(w: Any, clip_pct: float | None = 0.995) -> tuple[Any, float, float, float]:
    """Clip matrix rows to [-p, +p] order-statistic magnitude; return (clipped, max_before, max_after, frac_clipped)."""
    wf = np.asarray(w, dtype=np.float32)
    max_before = float(np.max(np.abs(wf))) if wf.size else 0.0
    if clip_pct is None or clip_pct >= 1.0:
        return wf.copy(), max_before, max_before, 0.0
    if not (0.5 < clip_pct < 1.0):
        raise ValueError(f"clip_pct must be in (0.5, 1.0], got {clip_pct}")
    lim = _row_clip_limits_np(wf, clip_pct)
    frac = float(np.mean(np.abs(wf) > lim)) if wf.size else 0.0
    wc = np.clip(wf, -lim, lim)
    max_after = float(np.max(np.abs(wc))) if wc.size else 0.0
    return wc, max_before, max_after, frac


def quantize_per_row_i8_np(w: Any, clip_pct: float | None = None) -> tuple[Any, Any, dict[str, float]]:
    """Simulate per-row symmetric int8 quantization (dequantized back to f32)."""
    wc, max_before, max_after, frac_clipped = clip_weights_percentile_np(w, clip_pct)
    scales = np.maximum(np.max(np.abs(wc), axis=1, keepdims=True), 1e-8) / 127.0
    q = np.clip(np.rint(wc / scales), -127.0, 127.0)
    w_dq = (q * scales).astype(np.float32)
    max_err = float(np.max(np.abs(w_dq - np.asarray(w, dtype=np.float32)))) if w_dq.size else 0.0
    stats = {
        "max_abs_before": round(max_before, 6),
        "max_abs_after": round(max_after, 6),
        "clipped_frac": round(frac_clipped, 6),
        "scale_min": round(float(np.min(scales)), 8),
        "scale_p50": round(float(np.median(scales)), 8),
        "scale_max": round(float(np.max(scales)), 8),
        "max_abs_qerr_vs_raw": round(max_err, 6),
    }
    return w_dq, scales.reshape(-1), stats


def _normalize_6d_np(v: Any) -> tuple[Any, Any]:
    v6 = v.reshape(-1, 22, 6).astype(np.float32, copy=False)
    px = v6[:, :, :3]
    py = v6[:, :, 3:6]
    px = px / np.maximum(np.linalg.norm(px, axis=-1, keepdims=True), 1e-6)
    py = py / np.maximum(np.linalg.norm(py, axis=-1, keepdims=True), 1e-6)
    return px, py


def angular_error_stats_np(pred: Any, ref: Any) -> dict[str, float]:
    """Conservative joint-axis angular error (max(x_deg, y_deg) per joint) stats."""
    px, py = _normalize_6d_np(pred)
    rx, ry = _normalize_6d_np(ref)
    ax = np.degrees(np.arccos(np.clip(np.sum(px * rx, axis=-1), -1.0, 1.0)))
    ay = np.degrees(np.arccos(np.clip(np.sum(py * ry, axis=-1), -1.0, 1.0)))
    joint_max = np.maximum(ax, ay).reshape(-1)
    return {
        "mean_deg": round(float(np.mean(joint_max)), 4),
        "p95_deg": round(float(np.percentile(joint_max, 95.0)), 4),
        "max_deg": round(float(np.max(joint_max)), 4),
    }


def forward_film_np(
    x_norm: Any,
    s_vec: Any,
    layers: list[tuple[Any, Any]],
    adapters: list[tuple[Any, Any, Any]],
) -> Any:
    """FP32 forward pass with weights supplied at the desired precision."""
    h = np.asarray(x_norm, dtype=np.float32)
    s = np.asarray(s_vec, dtype=np.float32)
    n_layers = len(layers)
    for li, (w, b) in enumerate(layers):
        wc = np.asarray(w, dtype=np.float32)
        bc = np.asarray(b, dtype=np.float32)
        h = h @ wc.T + bc
        if li < n_layers - 1:
            if s.size > 0 and li < len(adapters):
                p, g, bb = adapters[li]
                pc = np.asarray(p, dtype=np.float32)
                gc_ = np.asarray(g, dtype=np.float32)
                bbc = np.asarray(bb, dtype=np.float32)
                z = s @ pc.T
                h = h * (np.float32(1.0) + z @ gc_) + (z @ bbc)
            h = exact_silu_np(h)
    return h


# ---------------------------------------------------------------------------
# Stratified Multi-Corpus Evaluation, Atomic Checkpoints, & Fail-Loud Guards
# ---------------------------------------------------------------------------


def build_stratified_val_indices(
    n_total: int,
    source_labels: Any = None,
    max_samples: int = 4096,
) -> tuple[list[int], dict[str, Any]]:
    """Deterministically sample evenly across every corpus/source label.

    Never slices `[:max_samples]` on concatenated unshuffled corpora. When
    `source_labels` is omitted, samples evenly across `[0, n_total)`.
    """
    if n_total < 0:
        raise ValueError(f"n_total must be non-negative, got {n_total}")
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    if n_total == 0:
        return [], {
            "strategy": "stratified" if source_labels is not None else "uniform_span",
            "n_total": 0,
            "n_samples": 0,
            "max_samples": max_samples,
            "n_sources_total": 0,
            "n_sources_covered": 0,
            "source_counts": {},
        }

    if source_labels is None:
        k = min(n_total, max_samples)
        indices = list(range(n_total)) if k == n_total else [(i * n_total) // k for i in range(k)]
        return indices, {
            "strategy": "uniform_span",
            "n_total": n_total,
            "n_samples": len(indices),
            "max_samples": max_samples,
            "n_sources_total": 1,
            "n_sources_covered": 1,
            "source_counts": {"unlabeled": len(indices)},
        }

    labels = source_labels.tolist() if hasattr(source_labels, "tolist") else list(source_labels)
    if len(labels) != n_total:
        raise ValueError(f"source_labels length {len(labels)} != n_total {n_total}")

    groups: dict[str, list[int]] = {}
    for idx, lbl in enumerate(labels):
        groups.setdefault(str(lbl), []).append(idx)
    keys = sorted(groups.keys())

    if n_total <= max_samples:
        selected = sorted(idx for k in keys for idx in groups[k])
        counts = {k: len(groups[k]) for k in keys}
        return selected, {
            "strategy": "stratified_full",
            "n_total": n_total,
            "n_samples": len(selected),
            "max_samples": max_samples,
            "n_sources_total": len(keys),
            "n_sources_covered": len(keys),
            "source_counts": counts,
        }

    # Max-min fair quota allocation: smaller corpora get all frames, remainder splits evenly.
    quotas: dict[str, int] = {k: 0 for k in keys}
    remaining_budget = max_samples
    remaining_keys = list(keys)
    while remaining_keys and remaining_budget > 0:
        if remaining_budget < len(remaining_keys):
            for k in remaining_keys[:remaining_budget]:
                quotas[k] += 1
            remaining_budget = 0
            break
        share = remaining_budget // len(remaining_keys)
        filled_any = False
        next_keys: list[str] = []
        for k in remaining_keys:
            cap = len(groups[k]) - quotas[k]
            if cap <= share:
                quotas[k] += cap
                remaining_budget -= cap
                filled_any = True
            else:
                next_keys.append(k)
        if not filled_any:
            for i, k in enumerate(remaining_keys):
                add = share + (1 if i < (remaining_budget - share * len(remaining_keys)) else 0)
                quotas[k] += add
            remaining_budget = 0
            break
        remaining_keys = next_keys

    selected_list: list[int] = []
    counts_out: dict[str, int] = {}
    for k in keys:
        q = quotas[k]
        if q <= 0:
            continue
        g = groups[k]
        if q >= len(g):
            picks = g
        else:
            picks = [g[(i * len(g)) // q] for i in range(q)]
        selected_list.extend(picks)
        counts_out[k] = len(picks)
    selected_list.sort()
    return selected_list, {
        "strategy": "stratified_fair_quota",
        "n_total": n_total,
        "n_samples": len(selected_list),
        "max_samples": max_samples,
        "n_sources_total": len(keys),
        "n_sources_covered": len(counts_out),
        "source_counts": counts_out,
    }


def expand_val_spans_labels(val_spans: list[dict[str, Any]], n_total: int) -> list[str]:
    """Reconstruct per-frame dataset labels from compact `split_meta['val_spans']`."""
    labels = ["unknown"] * n_total
    for span in val_spans:
        start = int(span["start"])
        end = int(span["end"])
        ds = str(span["dataset"])
        for i in range(max(0, start), min(n_total, end)):
            labels[i] = ds
    return labels


def should_run_val_epoch(ep: int, total_epochs: int, val_every: int, qat_start_epoch: int | None = None) -> bool:
    """Always evaluate epoch 1, QAT transition epoch, final epoch, and every `val_every`."""
    if val_every <= 0:
        raise ValueError(f"val_every must be >= 1, got {val_every}")
    if ep == 1 or ep == total_epochs:
        return True
    if qat_start_epoch is not None and ep == qat_start_epoch:
        return True
    return (ep % val_every) == 0


def atomic_save_checkpoint(path: Path, payload: dict[str, Any], save_fn: Any = None) -> Path:
    """Atomically write checkpoint via `<path>.tmp` + `os.replace` (preemption-safe)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if save_fn is None:
        import torch
        save_fn = torch.save
    try:
        save_fn(payload, tmp)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return path


def load_checkpoint_for_resume(path: Path, load_fn: Any = None) -> dict[str, Any]:
    """Load and validate resume checkpoint metadata before continuing training."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    if load_fn is None:
        import torch
        def _torch_load(p: Path) -> Any:
            return torch.load(p, map_location="cpu", weights_only=False)
        load_fn = _torch_load
    ckpt = load_fn(path)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Resume checkpoint must be a dict, got {type(ckpt).__name__}")
    required = ("epoch", "state_dict", "best_val_loss")
    missing = [k for k in required if k not in ckpt]
    if missing:
        raise ValueError(f"Resume checkpoint {path} missing required keys: {missing}")
    return ckpt


class BestCheckpointTracker:
    """Gates `best_state` selection so pre-QAT FP32 epochs never beat QAT epochs."""

    def __init__(
        self,
        *,
        best_val_loss: float = float("inf"),
        best_epoch: int = 0,
        best_qat_active: bool = False,
        best_fp32_val_loss: float = float("inf"),
        best_fp32_epoch: int = 0,
    ) -> None:
        self.best_val_loss = float(best_val_loss)
        self.best_epoch = int(best_epoch)
        self.best_qat_active = bool(best_qat_active)
        self.best_fp32_val_loss = float(best_fp32_val_loss)
        self.best_fp32_epoch = int(best_fp32_epoch)

    @classmethod
    def from_checkpoint(cls, ckpt: dict[str, Any]) -> "BestCheckpointTracker":
        return cls(
            best_val_loss=float(ckpt.get("best_val_loss", float("inf"))),
            best_epoch=int(ckpt.get("best_epoch", 0)),
            best_qat_active=bool(ckpt.get("best_qat_active", ckpt.get("qat_active", False))),
            best_fp32_val_loss=float(ckpt.get("best_fp32_val_loss", float("inf"))),
            best_fp32_epoch=int(ckpt.get("best_fp32_epoch", 0)),
        )

    def update(self, epoch: int, val_loss: float, qat_active: bool) -> tuple[bool, bool]:
        """Return `(is_new_best, did_reset_for_qat)`."""
        did_reset = False
        val_f = float(val_loss)
        if not qat_active:
            if val_f < self.best_fp32_val_loss:
                self.best_fp32_val_loss = val_f
                self.best_fp32_epoch = int(epoch)
            if (not self.best_qat_active) and (val_f < self.best_val_loss):
                self.best_val_loss = val_f
                self.best_epoch = int(epoch)
                self.best_qat_active = False
                return True, False
            return False, False

        if not self.best_qat_active:
            # First QAT epoch invalidates any pre-QAT FP32 winner so PTQ clipping cannot sneak in.
            self.best_val_loss = float("inf")
            self.best_epoch = 0
            self.best_qat_active = True
            did_reset = True

        if val_f < self.best_val_loss:
            self.best_val_loss = val_f
            self.best_epoch = int(epoch)
            return True, did_reset
        return False, did_reset

    def to_meta(self) -> dict[str, Any]:
        return {
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "best_qat_active": self.best_qat_active,
            "best_fp32_val_loss": self.best_fp32_val_loss,
            "best_fp32_epoch": self.best_fp32_epoch,
        }


def resolve_best_checkpoint_path(best_ckpt_path: Path, resume_path: Path | None) -> Path | None:
    """Locate `*_best_state.pt` in `--out-dir` or beside `--resume`."""
    if best_ckpt_path.is_file():
        return best_ckpt_path
    if resume_path is not None:
        sibling = Path(resume_path).parent / best_ckpt_path.name
        if sibling.is_file():
            return sibling
    return None


def verify_resume_norm_stats_values(
    current_mean: Any,
    current_scale: Any,
    ckpt: dict[str, Any],
    *,
    atol: float = 1e-5,
) -> None:
    """Fail loudly if `--resume` checkpoint normalization stats differ from current data."""
    def _to_list(val: Any) -> list[float]:
        if hasattr(val, "detach"):
            return [float(x) for x in val.detach().cpu().float().reshape(-1).tolist()]
        if hasattr(val, "tolist"):
            raw = val.tolist()
            return [float(x) for x in raw]
        return [float(x) for x in val]

    for key, cur in (("mean", current_mean), ("scale", current_scale)):
        if key not in ckpt or ckpt[key] is None:
            continue
        cur_vals = _to_list(cur)
        ref_vals = _to_list(ckpt[key])
        if len(cur_vals) != len(ref_vals):
            raise RuntimeError(
                f"FATAL: --resume normalization '{key}' shape mismatch: current={len(cur_vals)} vs ckpt={len(ref_vals)}"
            )
        max_diff = max((abs(a - b) for a, b in zip(cur_vals, ref_vals)), default=0.0)
        if max_diff > atol:
            raise RuntimeError(
                f"FATAL: --resume normalization '{key}' mismatch: max_abs_diff={max_diff:.6e} > atol={atol:.1e}"
            )


def validate_corpus_manifest(
    corpus_stats: dict[str, dict[str, int]],
    *,
    required_corpora: tuple[str, ...] = ("100STYLE", "CMU"),
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Fail loudly when total frames == 0 or required corpora return zero clips."""
    total_takes = 0
    total_frames = 0
    missing_required: list[str] = []
    empty_optional: list[str] = []
    normalized: dict[str, dict[str, int]] = {}
    for name, st in sorted(corpus_stats.items()):
        takes = int(st.get("takes", 0))
        frames = int(st.get("frames", 0))
        normalized[name] = {"takes": takes, "frames": frames}
        total_takes += takes
        total_frames += frames
        if takes == 0 or frames == 0:
            if name in required_corpora:
                missing_required.append(name)
            else:
                empty_optional.append(name)

    if total_frames == 0:
        raise RuntimeError(f"FATAL: zero training frames parsed across all corpora: {normalized}")

    partial_warning = bool(missing_required or empty_optional)
    if missing_required and not allow_partial:
        raise RuntimeError(
            f"FATAL: required corpora returned 0 clips/frames: {missing_required} | "
            f"manifest={normalized} (pass --allow-partial-corpora to override)"
        )
    if missing_required:
        print(
            f"[WARN][PARTIAL-CORPORA] Proceeding with missing required corpora={missing_required} "
            f"because --allow-partial-corpora is set!",
            flush=True,
        )
    if empty_optional:
        print(f"[WARN][CORPORA] Optional corpora returned 0 clips/frames: {empty_optional}", flush=True)

    return {
        "total_takes": total_takes,
        "total_frames": total_frames,
        "per_corpus": normalized,
        "missing_required": missing_required,
        "empty_optional": empty_optional,
        "partial_corpora_warning": partial_warning,
        "allow_partial_override": allow_partial,
    }


def evaluate_preset_precision_matrix_np(
    x_norm_val: Any,
    y_val: Any,
    layers_f32: list[tuple[Any, Any]],
    adapters_f32: list[tuple[Any, Any, Any]],
    clip_pct: float | None = None,
    max_samples: int = 4096,
    val_sources: Any = None,
    val_indices: list[int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compare f32 vs fp16 vs simulated per-row i8 QAT across all style presets."""
    if val_indices is None:
        val_indices, _ = build_stratified_val_indices(len(x_norm_val), val_sources, max_samples=max_samples)
    idx_arr = np.asarray(val_indices, dtype=np.int64)
    n = int(len(idx_arr))
    xs = np.asarray(x_norm_val[idx_arr], dtype=np.float32)
    ys = np.asarray(y_val[idx_arr], dtype=np.float32)

    layers_f16 = [(np.asarray(w, dtype=np.float16), b) for w, b in layers_f32]
    layers_i8 = []
    quant_stats: dict[str, Any] = {}
    for li, (w, b) in enumerate(layers_f32):
        # Layers are already clipped during QAT; clip_pct=None measures true stored weights.
        w_q, _, st = quantize_per_row_i8_np(w, clip_pct=clip_pct)
        layers_i8.append((w_q, np.asarray(b, dtype=np.float32)))
        quant_stats[f"fc{li + 1}"] = st

    per_preset: dict[str, Any] = {}
    for preset_name in ("uncond", "fatigue", "superhero", "martial"):
        s_one = np.asarray(build_preset_style_list(preset_name), dtype=np.float32)
        sb = np.broadcast_to(s_one[None, :], (n, STYLE_DIM)).copy()
        p_f32 = forward_film_np(xs, sb, layers_f32, adapters_f32)
        p_f16 = forward_film_np(xs, sb, layers_f16, adapters_f32)
        p_i8 = forward_film_np(xs, sb, layers_i8, adapters_f32)
        per_preset[preset_name] = {
            "style_vec": [round(float(v), 3) for v in s_one],
            "f32_vs_gt": angular_error_stats_np(p_f32, ys),
            "fp16_vs_gt": angular_error_stats_np(p_f16, ys),
            "i8_qat_vs_gt": angular_error_stats_np(p_i8, ys),
            "fp16_vs_f32": angular_error_stats_np(p_f16, p_f32),
            "i8_qat_vs_f32": angular_error_stats_np(p_i8, p_f32),
            "i8_qat_vs_fp16": angular_error_stats_np(p_i8, p_f16),
        }
    return per_preset, quant_stats


def check_fpinst01_03_parity_np(ml: Any, sl: Any, layers: list[tuple[Any, Any]], x_np: Any) -> float:
    max_err = 0.0
    for row in x_np[:16]:
        h01 = (row - ml) * sl
        h03 = h01.copy()
        for l_idx, (w, b) in enumerate(layers):
            h01 = w @ h01 + b
            h03 = w @ h03 + b
            if l_idx < len(layers) - 1:
                h01 = exact_silu_np(h01)
                h03 = fast_silu_np(h03)
        max_err = max(max_err, float(np.max(np.abs(h01 - h03))))
    return max_err


@dataclass
class TakeRecord:
    dataset: str
    subject_id: str
    take_id: str
    X: Any
    Y: Any
    S: Any


def mirror_batch_inplace(Xv: Any, Yv: Any, Sv: Any) -> tuple[Any, Any, Any]:
    Xm = Xv.copy()
    for a, b in ((0, 3), (3, 0), (6, 9), (9, 6)):
        Xm[:, a:a + 3] = Xv[:, b:b + 3]
    Xm[:, 0::3] = -Xm[:, 0::3]
    Ym = np.empty_like(Yv)
    for k in range(22):
        o = MIRROR_TWIN[k]
        s_ = Yv[:, o * 6:o * 6 + 6]
        d_ = np.empty_like(s_)
        d_[:, 0] = s_[:, 0]; d_[:, 1] = -s_[:, 1]; d_[:, 2] = -s_[:, 2]
        d_[:, 3] = -s_[:, 3]; d_[:, 4] = s_[:, 4]; d_[:, 5] = s_[:, 5]
        Ym[:, k * 6:k * 6 + 6] = d_
    Sm = Sv.copy()
    Sm[:, 6] = Sv[:, 7]
    Sm[:, 7] = Sv[:, 6]
    return Xm, Ym, Sm


def build_whole_subject_splits(
    records: list[TakeRecord],
    val_subject_frac: float = 0.08,
    val_take_frac: float = 0.04,
    seed: int = SEED,
) -> tuple[tuple[Any, Any, Any, Any], tuple[Any, Any, Any, Any], dict[str, Any]]:
    """Split strictly at whole-subject and whole-take granularity with zero frame leakage.

    Mirror twins are generated inside the same split as their source take.
    """
    tr_X, tr_Y, tr_S, tr_hn = [], [], [], []
    va_X, va_Y, va_S, va_hn = [], [], [], []
    tr_takes: set[tuple[str, str, str]] = set()
    va_takes: set[tuple[str, str, str]] = set()
    va_subj_holdout: set[tuple[str, str]] = set()
    tr_subjs: set[tuple[str, str]] = set()
    va_subjs: set[tuple[str, str]] = set()
    reason_counts = {"train": 0, "subject_holdout": 0, "take_holdout": 0}
    per_ds_counts: dict[str, dict[str, int]] = {}

    assigned: list[tuple[TakeRecord, str, str]] = []
    for rec in records:
        if len(rec.X) < 2:
            continue
        split, reason = assign_split_key(
            rec.dataset, rec.subject_id, rec.take_id,
            val_subject_frac=val_subject_frac,
            val_take_frac=val_take_frac,
            seed=seed,
        )
        assigned.append((rec, split, reason))

    # Guard against empty val on tiny synthetic inputs: move one whole take (never split frames).
    if assigned and not any(sp == "val" for _, sp, _ in assigned):
        rec0, _, _ = assigned[-1]
        assigned[-1] = (rec0, "val", "take_holdout")
    if assigned and not any(sp == "train" for _, sp, _ in assigned):
        rec0, _, _ = assigned[0]
        assigned[0] = (rec0, "train", "train")

    va_spans: list[dict[str, Any]] = []
    va_cursor = 0
    for rec, split, reason in assigned:
        take_key = (rec.dataset, rec.subject_id, rec.take_id)
        subj_key = (rec.dataset, rec.subject_id)
        xm, ym, sm = mirror_batch_inplace(rec.X, rec.Y, rec.S)
        hn = np.ones(len(rec.X), dtype=bool)
        hn[-1] = False
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        ds_stat = per_ds_counts.setdefault(rec.dataset, {"train_takes": 0, "val_takes": 0, "train_frames": 0, "val_frames": 0})
        if split == "val":
            va_X.extend((rec.X, xm)); va_Y.extend((rec.Y, ym)); va_S.extend((rec.S, sm)); va_hn.extend((hn, hn))
            n_added = int(len(rec.X) * 2)
            va_spans.append({
                "dataset": rec.dataset,
                "subject_id": rec.subject_id,
                "take_id": rec.take_id,
                "start": va_cursor,
                "end": va_cursor + n_added,
            })
            va_cursor += n_added
            va_takes.add(take_key)
            va_subjs.add(subj_key)
            if reason == "subject_holdout":
                va_subj_holdout.add(subj_key)
            ds_stat["val_takes"] += 1
            ds_stat["val_frames"] += n_added
        else:
            tr_X.extend((rec.X, xm)); tr_Y.extend((rec.Y, ym)); tr_S.extend((rec.S, sm)); tr_hn.extend((hn, hn))
            tr_takes.add(take_key)
            tr_subjs.add(subj_key)
            ds_stat["train_takes"] += 1
            ds_stat["train_frames"] += int(len(rec.X) * 2)

    assert tr_takes.isdisjoint(va_takes), "LEAKAGE: take appears in both train and val"
    assert va_subj_holdout.isdisjoint(tr_subjs), "LEAKAGE: held-out subject leaked into train"

    split_meta: dict[str, Any] = {
        "mode": "whole_subject_and_whole_take_sha256",
        "seed": seed,
        "val_subject_frac": val_subject_frac,
        "val_take_frac": val_take_frac,
        "train_takes": len(tr_takes),
        "val_takes": len(va_takes),
        "train_subjects": len(tr_subjs),
        "val_subjects": len(va_subjs),
        "val_subject_holdout_count": len(va_subj_holdout),
        "reasons": reason_counts,
        "zero_take_overlap": True,
        "zero_heldout_subject_overlap": True,
        "per_dataset": per_ds_counts,
        "val_spans": va_spans,
    }
    return (
        (np.concatenate(tr_X, axis=0), np.concatenate(tr_Y, axis=0), np.concatenate(tr_S, axis=0), np.concatenate(tr_hn, axis=0)),
        (np.concatenate(va_X, axis=0), np.concatenate(va_Y, axis=0), np.concatenate(va_S, axis=0), np.concatenate(va_hn, axis=0)),
        split_meta,
    )


# ---------------------------------------------------------------------------
# Heap-1 Open Dataset Loaders (100STYLE, CMU, BEAT2, ACCAD, g1-moves, AIST++)
# ---------------------------------------------------------------------------


def parse_cmu_index_text(text: str) -> dict[str, str]:
    descs: dict[str, str] = {}
    cur_subj_desc = ""
    subj_re = re.compile(r"^Subject\s+#(\d+)\s*\((.*?)\)", re.I)
    trial_re = re.compile(r"^\s*(\d+_\d+)\s+(.+?)\s*$")
    for line in text.splitlines():
        sm = subj_re.match(line.strip())
        if sm:
            cur_subj_desc = sm.group(2).strip()
            continue
        tm = trial_re.match(line)
        if tm:
            subj, tr = tm.group(1).split("_", 1)
            norm_tid = f"{int(subj):02d}_{int(tr):02d}"
            descs[norm_tid] = f"{cur_subj_desc} {tm.group(2).strip()}".strip()
    return descs


def lookup_cmu_description(filename: str, index_map: dict[str, str]) -> tuple[str, str]:
    stem = Path(filename).stem
    m = re.match(r"(\d+)_(\d+)", stem)
    if not m:
        return stem, "filename"
    subj = f"{int(m.group(1)):02d}"
    norm_tid = f"{subj}_{int(m.group(2)):02d}"
    if norm_tid in index_map:
        return f"{stem} {index_map[norm_tid]}", "cmu_index"
    if subj in CMU_SUBJECT_FALLBACK:
        return f"{stem} {CMU_SUBJECT_FALLBACK[subj]}", "subject_fallback"
    return stem, "filename"


def map_joints_exact(names: list[str], tag: str) -> dict[str, int | None]:
    by_norm = {norm_name(n): j for j, n in enumerate(names)}

    def pick(*cands: str) -> int | None:
        for c in cands:
            if c in by_norm:
                return by_norm[c]
        return None

    if tag == "100STYLE":
        spec = {
            "Hips": "hips", "Spine1": "chest", "Spine2": "chest2", "Chest": "chest4",
            "Neck1": "neck", "Neck2": None, "Head": "head",
            "LeftShoulder": "leftcollar", "LeftArm": "leftshoulder", "LeftForeArm": "leftelbow", "LeftHand": "leftwrist",
            "RightShoulder": "rightcollar", "RightArm": "rightshoulder", "RightForeArm": "rightelbow", "RightHand": "rightwrist",
            "LeftLeg": "lefthip", "LeftShin": "leftknee", "LeftFoot": "leftankle", "LeftToeBase": "lefttoe",
            "RightLeg": "righthip", "RightShin": "rightknee", "RightFoot": "rightankle", "RightToeBase": "righttoe",
        }
        return {k: (by_norm.get(v) if v is not None else None) for k, v in spec.items()}

    if tag == "CMU":
        spec = {
            "Hips": "hips", "Spine1": "lowerback", "Spine2": "spine", "Chest": "spine1",
            "Neck1": "neck", "Neck2": "neck1", "Head": "head",
            "LeftShoulder": "leftshoulder", "LeftArm": "leftarm", "LeftForeArm": "leftforearm", "LeftHand": "lefthand",
            "RightShoulder": "rightshoulder", "RightArm": "rightarm", "RightForeArm": "rightforearm", "RightHand": "righthand",
            "LeftLeg": "leftupleg", "LeftShin": "leftleg", "LeftFoot": "leftfoot", "LeftToeBase": "lefttoebase",
            "RightLeg": "rightupleg", "RightShin": "rightleg", "RightFoot": "rightfoot", "RightToeBase": "righttoebase",
        }
        return {k: by_norm.get(v) for k, v in spec.items()}

    has_left_collar = any(k in by_norm for k in ("leftcollar", "lcollar", "collarl"))
    has_left_arm = any(k in by_norm for k in ("leftarm", "larm", "leftupperarm", "lupperarm", "upperarml", "leftshoulderpitchlink", "leftshoulderpitchjoint"))
    if has_left_collar and not has_left_arm:
        l_sh, l_ar = ("leftcollar", "lcollar", "collarl"), ("leftshoulder", "lshoulder", "shoulderl")
        r_sh, r_ar = ("rightcollar", "rcollar", "collarr"), ("rightshoulder", "rshoulder", "shoulderr")
    else:
        l_sh = ("leftshoulder", "lshoulder", "leftcollar", "lcollar", "leftclavicle", "lclavicle")
        l_ar = ("leftarm", "larm", "leftupperarm", "lupperarm", "upperarml", "leftshoulderpitchlink", "leftshoulderpitchjoint", "leftshoulderrolllink")
        r_sh = ("rightshoulder", "rshoulder", "rightcollar", "rcollar", "rightclavicle", "rclavicle")
        r_ar = ("rightarm", "rarm", "rightupperarm", "rupperarm", "upperarmr", "rightshoulderpitchlink", "rightshoulderpitchjoint", "rightshoulderrolllink")

    return {
        "Hips": pick("hips", "pelvis", "root", "hip", "pelvislink"),
        "Spine1": pick("lowerback", "spine", "spine1", "waist", "abdomen", "waistyawlink", "waistrolllink", "waistyawjoint"),
        "Spine2": pick("spine", "spine1", "spine2", "chest", "waistpitchlink", "torso"),
        "Chest": pick("spine1", "spine2", "spine3", "tospine", "chest", "chest2", "chest4", "torsolink", "upperchest"),
        "Neck1": pick("neck", "neck1", "cervical"), "Neck2": pick("neck1", "neck2"), "Head": pick("head", "headlink", "skull"),
        "LeftShoulder": pick(*l_sh), "LeftArm": pick(*l_ar),
        "LeftForeArm": pick("leftforearm", "lforearm", "leftelbow", "lelbow", "leftlowerarm", "llowerarm", "leftelbowlink", "leftelbowjoint"),
        "LeftHand": pick("lefthand", "lhand", "leftwrist", "lwrist", "leftwristyawlink", "leftwristrolllink", "leftwristpitchlink", "lefthandlink"),
        "RightShoulder": pick(*r_sh), "RightArm": pick(*r_ar),
        "RightForeArm": pick("rightforearm", "rforearm", "rightelbow", "relbow", "rightlowerarm", "rlowerarm", "rightelbowlink", "rightelbowjoint"),
        "RightHand": pick("righthand", "rhand", "rightwrist", "rwrist", "rightwristyawlink", "rightwristrolllink", "rightwristpitchlink", "righthandlink"),
        "LeftLeg": pick("leftupleg", "lupleg", "lefthip", "lhip", "leftthigh", "lthigh", "lefthippitchlink", "lefthiprolllink", "lefthipjoint"),
        "LeftShin": pick("leftleg", "lleg", "leftknee", "lknee", "leftcalf", "lcalf", "leftshin", "lshin", "leftkneelink", "leftkneejoint"),
        "LeftFoot": pick("leftfoot", "lfoot", "leftankle", "lankle", "leftanklepitchlink", "leftanklerolllink", "leftanklejoint"),
        "LeftToeBase": pick("lefttoebase", "ltoebase", "lefttoe", "ltoe", "lefttoes", "ltoes", "leftfootend"),
        "RightLeg": pick("rightupleg", "rupleg", "righthip", "rhip", "rightthigh", "rthigh", "righthippitchlink", "righthiprolllink", "righthipjoint"),
        "RightShin": pick("rightleg", "rleg", "rightknee", "rknee", "rightcalf", "rcalf", "rightshin", "rshin", "rightkneelink", "rightkneejoint"),
        "RightFoot": pick("rightfoot", "rfoot", "rightankle", "rankle", "rightanklepitchlink", "rightanklerolllink", "rightanklejoint"),
        "RightToeBase": pick("righttoebase", "rtoebase", "righttoe", "rtoe", "righttoes", "rtoes", "rightfootend"),
    }


def parse_bvh(text: str, target_fps: float = TARGET_FPS, cap: int = 900, skip_frame0: bool = False):
    lines = text.splitlines()
    names, parents, offsets, channels, stack = [], [], [], [], []
    in_end, i = False, 0
    while i < len(lines):
        tok = lines[i].strip().split()
        i += 1
        if not tok:
            continue
        k = tok[0]
        if k in ("ROOT", "JOINT"):
            parents.append(stack[-1] if stack else -1)
            names.append(" ".join(tok[1:]))
            offsets.append([0.0, 0.0, 0.0])
            channels.append([])
            stack.append(len(names) - 1)
            in_end = False
        elif k == "End":
            in_end = True
        elif k == "OFFSET" and not in_end and stack:
            offsets[stack[-1]] = [float(tok[1]), float(tok[2]), float(tok[3])]
        elif k == "CHANNELS" and stack:
            channels[stack[-1]] = tok[2:]
        elif k == "}":
            if in_end:
                in_end = False
            elif stack:
                stack.pop()
        elif k == "MOTION":
            break
    while i < len(lines) and not lines[i].strip().startswith("Frames"):
        i += 1
    if i >= len(lines):
        return None
    n_frames = int(lines[i].split(":")[1].strip())
    i += 1
    dt = float(lines[i].split(":")[1].strip())
    i += 1
    stride = max(1, int(round((1.0 / max(dt, 1e-4)) / target_fps)))
    avail = min(n_frames, len(lines) - i)
    start_f = 1 if (skip_frame0 and avail > 2) else 0
    idx_list = list(range(start_f, avail, stride))[:cap]
    raw = []
    for f_idx in idx_list:
        arr = np.fromstring(lines[i + f_idx], dtype=np.float32, sep=" ")
        if arr.size > 0:
            raw.append(arr)
    if len(raw) < 2:
        return None
    nc = raw[0].size
    if any(a.size != nc for a in raw):
        return None
    return names, parents, np.asarray(offsets, dtype=np.float32), channels, np.stack(raw, axis=0)


def euler_to_mats(angles_deg: Any, order: str) -> Any:
    r = np.deg2rad(angles_deg)
    T = r.shape[0]
    out = np.broadcast_to(np.eye(3, dtype=np.float32), (T, 3, 3)).copy()
    for ci, ax in enumerate(order):
        ca, sa = np.cos(r[:, ci]), np.sin(r[:, ci])
        m = np.zeros((T, 3, 3), dtype=np.float32)
        if ax == "X":
            m[:, 0, 0] = 1; m[:, 1, 1] = ca; m[:, 1, 2] = -sa; m[:, 2, 1] = sa; m[:, 2, 2] = ca
        elif ax == "Y":
            m[:, 1, 1] = 1; m[:, 0, 0] = ca; m[:, 0, 2] = sa; m[:, 2, 0] = -sa; m[:, 2, 2] = ca
        else:
            m[:, 2, 2] = 1; m[:, 0, 0] = ca; m[:, 0, 1] = -sa; m[:, 1, 0] = sa; m[:, 1, 1] = ca
        out = out @ m
    return out


def rodrigues(aa: Any) -> Any:
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    small = theta < 1e-6
    k = np.where(small, np.zeros_like(aa), aa / np.where(small, 1.0, theta))
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = np.zeros_like(kx)
    K = np.stack([np.stack([z, -kz, ky], -1), np.stack([kz, z, -kx], -1), np.stack([-ky, kx, z], -1)], -2)
    return np.eye(3, dtype=np.float32) + np.sin(theta)[..., None] * K + (1.0 - np.cos(theta))[..., None] * (K @ K)


def smpl_poses_to_instinct(poses_66: Any, trans: Any = None) -> tuple[Any, Any]:
    offsets = np.asarray(SMPLX_OFFSETS_LIST, dtype=np.float32)
    T = poses_66.shape[0]
    bp = poses_66.astype(np.float32).reshape(T, 22, 3)
    bt = np.zeros((T, 3), dtype=np.float32) if trans is None else trans.astype(np.float32).reshape(T, 3)
    lr = rodrigues(bp)
    wr = np.empty_like(lr)
    wp = np.empty((T, 22, 3), dtype=np.float32)
    for j in range(22):
        par = SMPLX_PARENTS[j]
        if par < 0:
            wr[:, j] = lr[:, j]
            wp[:, j] = bt
        else:
            wr[:, j] = wr[:, par] @ lr[:, j]
            wp[:, j] = wp[:, par] + (wr[:, par] @ offsets[j])
    hRi = np.transpose(wr[:, 0], (0, 2, 1))
    hP = wp[:, 0]
    X = np.empty((T, INSTINCT_IN), dtype=np.float32)
    for tk, sj in enumerate((20, 21, 7, 8, 15)):
        X[:, tk * 3:tk * 3 + 3] = np.einsum("tij,tj->ti", hRi, wp[:, sj] - hP) / INSTINCT_REACH
    X[:, 15:18] = np.einsum("tij,j->ti", hRi, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    Y = np.empty((T, INSTINCT_OUT), dtype=np.float32)
    for jk, sj in enumerate(SMPLX_TO_INST):
        if sj is None:
            Y[:, jk * 6:jk * 6 + 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        else:
            mat = lr[:, sj]
            Y[:, jk * 6:jk * 6 + 3] = mat[:, :, 0]
            Y[:, jk * 6 + 3:jk * 6 + 6] = mat[:, :, 1]
    return X, Y


def _bvh_item_to_xy(text: str, tag: str, cap: int = 900, skip_frame0: bool = False):
    parsed = parse_bvh(text, target_fps=TARGET_FPS, cap=cap, skip_frame0=skip_frame0)
    if parsed is None:
        return None
    names, parents, offsets, chs, data = parsed
    jmap = map_joints_exact(names, tag)
    if any(jmap.get(t) is None for t in ["Hips"] + INSTINCT_TIPS):
        return None
    T, J = data.shape[0], len(names)
    ls, lf = jmap.get("LeftShin"), jmap.get("LeftFoot")
    leg_rest = (
        float(np.linalg.norm(offsets[ls]) + np.linalg.norm(offsets[lf]))
        if (ls is not None and lf is not None)
        else 84.0
    )
    unit = 0.01 if leg_rest > 50.0 else (0.0254 if leg_rest > 10.0 else 1.0)
    local_R = np.broadcast_to(np.eye(3, dtype=np.float32), (T, J, 3, 3)).copy()
    root_pos = np.zeros((T, 3), dtype=np.float32)
    col, bad = 0, False
    for j, c_list in enumerate(chs):
        if col + len(c_list) > data.shape[1]:
            bad = True
            break
        p_cols = [col + k for k, c in enumerate(c_list) if c.lower().endswith("position")]
        r_cols = [col + k for k, c in enumerate(c_list) if c.lower().endswith("rotation")]
        if j == jmap["Hips"] and len(p_cols) == 3:
            root_pos = data[:, p_cols] * unit
        if len(r_cols) == 3:
            order_ax = "".join(c_list[k - col][0].upper() for k in r_cols)
            local_R[:, j] = euler_to_mats(data[:, r_cols], order_ax)
        col += len(c_list)
    if bad or not np.isfinite(local_R).all():
        return None
    world_R = np.empty_like(local_R)
    world_P = np.empty((T, J, 3), dtype=np.float32)
    for j in range(J):
        p = parents[j]
        if p < 0:
            world_R[:, j] = local_R[:, j]
            world_P[:, j] = root_pos
        else:
            world_R[:, j] = world_R[:, p] @ local_R[:, j]
            world_P[:, j] = world_P[:, p] + (world_R[:, p] @ (offsets[j] * unit))
    if not np.isfinite(world_P).all():
        return None
    hi = jmap["Hips"]
    hR_inv = np.transpose(world_R[:, hi], (0, 2, 1))
    hP = world_P[:, hi]
    leg_scale = max(float(leg_rest * unit), 0.30)
    X = np.empty((T, INSTINCT_IN), dtype=np.float32)
    for tk, tn in enumerate(INSTINCT_TIPS):
        X[:, tk * 3:tk * 3 + 3] = np.einsum("tij,tj->ti", hR_inv, world_P[:, jmap[tn]] - hP) / leg_scale
    X[:, 15:18] = np.einsum("tij,j->ti", hR_inv, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    Y = np.empty((T, INSTINCT_OUT), dtype=np.float32)
    for jk, jn in enumerate(INSTINCT_JOINTS):
        idx = jmap.get(jn)
        if idx is None:
            Y[:, jk * 6:jk * 6 + 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        else:
            mat = local_R[:, idx]
            Y[:, jk * 6:jk * 6 + 3] = mat[:, :, 0]
            Y[:, jk * 6 + 3:jk * 6 + 6] = mat[:, :, 1]
    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        return None
    return X, Y


def download_file_resumable(
    url: str,
    dest: Path,
    label: str,
    min_bytes: int = 1000,
    expect_zip: bool = False,
    required: bool = True,
    timeout_s: int = 600,
) -> bool:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        if (not expect_zip) or zipfile.is_zipfile(dest):
            print(f"[cached] {label}: {dest.stat().st_size / 1e6:.2f} MB", flush=True)
            return True
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"[dl] {label} -> {dest.name}", flush=True)
    try:
        for attempt, resume in enumerate((["-C", "-"], []), 1):
            if attempt == 2 and part.exists():
                part.unlink()
            cmd = [
                "curl", "-L", "--fail", "--retry", "4", "--retry-delay", "2",
                "--max-time", str(timeout_s), *resume, "-sS", "-o", str(part), url,
            ]
            rc = subprocess.call(cmd)
            if rc == 0 and part.exists() and part.stat().st_size >= min_bytes:
                if (not expect_zip) or zipfile.is_zipfile(part):
                    part.rename(dest)
                    print(f"[dl] {label} OK ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
                    return True
    except Exception as e:
        print(f"[warn] {label} exception: {type(e).__name__}: {e}", flush=True)
    if part.exists():
        part.unlink()
    if required:
        raise RuntimeError(f"Required download failed: {label} ({url})")
    print(f"[skip] optional download unavailable: {label}", flush=True)
    return False


def download_hf_repo_files(repo_id: str, dest_dir: Path, allow_patterns: list[str], label: str) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = []
    for p in sorted(dest_dir.rglob("*")):
        if p.is_file() and p.stat().st_size > 64:
            rel_posix = p.relative_to(dest_dir).as_posix()
            if any(fnmatch.fnmatch(p.name, pat) or fnmatch.fnmatch(rel_posix, pat) for pat in allow_patterns):
                existing.append(p)
    if existing:
        print(f"[cached-hf] {label}: {len(existing)} files", flush=True)
        return existing
    try:
        from huggingface_hub import snapshot_download
        local = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(dest_dir),
            allow_patterns=allow_patterns,
            ignore_patterns=["*.mp4", "*.mov", "*.avi", "*.mkv"],
        )
        found = [
            p for p in sorted(Path(local).rglob("*"))
            if p.is_file() and p.stat().st_size > 0
            and any(fnmatch.fnmatch(p.name, pat) or fnmatch.fnmatch(p.relative_to(local).as_posix(), pat) for pat in allow_patterns)
        ]
        if found:
            print(f"[hf] {label}: {len(found)} files", flush=True)
            return found
    except Exception as e:
        print(f"[skip] {label} unavailable: {type(e).__name__}: {e}", flush=True)
    return []


def load_cmu_index(cmu_zip: Path) -> tuple[dict[str, str], str]:
    try:
        with zipfile.ZipFile(cmu_zip, "r") as zf:
            for m in zf.infolist():
                low = m.filename.lower()
                if low.endswith("cmu-mocap-index-text.txt") or low.endswith("index-text.txt"):
                    parsed = parse_cmu_index_text(zf.read(m).decode("utf-8", errors="ignore"))
                    if len(parsed) >= 500:
                        return parsed, f"zip:{m.filename}"
    except Exception:
        pass
    return {}, "subject_fallback"


def download_beat2_all_langs(
    beat_dir: Path,
    max_per_speaker: int = 24,
    *,
    min_clips: int = 0,
    stats_out: dict[str, Any] | None = None,
) -> tuple[int, dict[str, int]]:
    cached = sorted(p for p in beat_dir.glob("*.npz") if p.stat().st_size > 100_000)
    if len(cached) >= 100:
        lc: dict[str, int] = {"en": 0, "es": 0, "jp": 0, "zh": 0}
        for p in cached:
            code = p.name.split("__", 1)[0] if "__" in p.name else "en"
            lc[code] = lc.get(code, 0) + 1
        print(f"[cached-BEAT2] {len(cached)} clips | langs={lc}", flush=True)
        if stats_out is not None:
            stats_out.update({"cached": True, "requested": len(cached), "ok": len(cached), "failed": 0, "failed_langs": {}, "lang_counts": lc})
        return len(cached), lc
    import requests
    langs = [
        ("beat_english_v2.0.0", "en"), ("beat_spanish_v2.0.0", "es"),
        ("beat_japanese_v2.0.0", "jp"), ("beat_chinese_v2.0.0", "zh"),
    ]
    tasks: list[tuple[str, str]] = []
    failed_langs: dict[str, str] = {}
    for folder, code in langs:
        api = f"https://huggingface.co/api/datasets/haiyangliu0/BEAT2/tree/main/{folder}/smplxflame_30"
        try:
            resp = requests.get(api, timeout=30)
            resp.raise_for_status()
            items = resp.json()
            if not isinstance(items, list):
                msg = f"unexpected JSON payload type: {type(items).__name__}"
                failed_langs[code] = msg
                print(f"[warn][BEAT2:{code}] tree listing invalid: {msg}", flush=True)
                continue
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            failed_langs[code] = msg
            print(f"[warn][BEAT2:{code}] tree listing failed: {msg}", flush=True)
            continue
        by_spk: dict[str, list[str]] = {}
        for it in items:
            if it.get("type") == "file" and it["path"].endswith(".npz"):
                by_spk.setdefault(Path(it["path"]).name.split("_")[0], []).append(it["path"])
        for spk in sorted(by_spk.keys()):
            for rel in sorted(by_spk[spk])[:max_per_speaker]:
                tasks.append((code, rel))

    def fetch_one(pair: tuple[str, str]) -> tuple[str, bool, str]:
        code, rel = pair
        dest = beat_dir / f"{code}__{Path(rel).name}"
        if dest.exists() and dest.stat().st_size > 100_000:
            return code, True, ""
        part = dest.with_suffix(".npz.part")
        try:
            r = requests.get(f"https://huggingface.co/datasets/haiyangliu0/BEAT2/resolve/main/{rel}", timeout=120)
            if r.status_code == 200 and len(r.content) > 100_000:
                part.write_bytes(r.content)
                part.rename(dest)
                return code, True, ""
            return code, False, f"HTTP {r.status_code} ({len(r.content)} B)"
        except Exception as exc:
            if part.exists():
                part.unlink()
            return code, False, f"{type(exc).__name__}: {exc}"

    lang_counts = {"en": 0, "es": 0, "jp": 0, "zh": 0}
    ok = 0
    failed = 0
    sample_errors: list[str] = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for code, good, err in ex.map(fetch_one, tasks):
            if good:
                ok += 1
                lang_counts[code] = lang_counts.get(code, 0) + 1
            else:
                failed += 1
                if len(sample_errors) < 5:
                    sample_errors.append(f"{code}: {err}")
    print(
        f"[BEAT2-dl] ok={ok}/{len(tasks)} failed={failed} langs={lang_counts} failed_langs={list(failed_langs.keys())}",
        flush=True,
    )
    if sample_errors:
        print(f"[warn][BEAT2-dl] sample failures: {sample_errors}", flush=True)
    if stats_out is not None:
        stats_out.update({
            "cached": False,
            "requested": len(tasks),
            "ok": ok,
            "failed": failed,
            "failed_langs": failed_langs,
            "sample_errors": sample_errors,
            "lang_counts": lang_counts,
        })
    if min_clips > 0 and ok < min_clips:
        raise RuntimeError(
            f"BEAT2 download below min_clips={min_clips}: ok={ok} failed={failed} "
            f"failed_langs={failed_langs} sample_errors={sample_errors}"
        )
    return ok, lang_counts


def parse_zip_corpus(zip_path: Path, tag: str, cmu_index: dict[str, str] | None = None, cap: int = 750) -> tuple[list[TakeRecord], int]:
    recs: list[TakeRecord] = []
    ok, skip = 0, 0
    if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        print(f"[{tag}] skipped (missing/invalid zip)", flush=True)
        return recs, 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            m for m in zf.infolist()
            if not m.is_dir() and m.filename.lower().endswith(".bvh")
            and "__MACOSX" not in m.filename and not m.filename.lower().endswith(".fbx")
        ]
        for m in sorted(members, key=lambda x: x.filename):
            try:
                txt = zf.read(m).decode("utf-8", errors="ignore")
                res = _bvh_item_to_xy(txt, tag, cap=cap, skip_frame0=(tag == "CMU"))
            except Exception:
                skip += 1
                continue
            if res is None:
                skip += 1
                continue
            X, Y = res
            label_text = f"{m.filename} {lookup_cmu_description(m.filename, cmu_index)[0]}" if (tag == "CMU" and cmu_index) else m.filename
            sv = infer_style(label_text)
            subj, take = extract_take_identity(tag, m.filename)
            recs.append(TakeRecord(tag, subj, take, X.astype(np.float16), Y.astype(np.float16), np.broadcast_to(sv[None, :], (len(X), STYLE_DIM)).copy().astype(np.float16)))
            ok += 1
    print(f"[{tag}] {ok} OK / {skip} skip | frames={sum(len(r.X) for r in recs):,}", flush=True)
    return recs, ok


def parse_bvh_file_list(bvh_paths: list[Path], tag: str, cap: int = 900) -> tuple[list[TakeRecord], int]:
    recs: list[TakeRecord] = []
    ok, skip = 0, 0
    for p in sorted(bvh_paths):
        try:
            res = _bvh_item_to_xy(p.read_text(encoding="utf-8", errors="ignore"), tag, cap=cap)
        except Exception:
            skip += 1
            continue
        if res is None:
            skip += 1
            continue
        X, Y = res
        label_text = f"{p.parent.name} {p.stem}"
        sv = infer_style(label_text)
        if any(k in label_text.lower() for k in ("karate", "martial", "kata")):
            sv[11] = max(sv[11], 0.90)
        if "dance" in label_text.lower():
            sv[5] = max(sv[5], 0.85)
        subj, take = extract_take_identity(tag, str(p))
        recs.append(TakeRecord(tag, subj, take, X.astype(np.float16), Y.astype(np.float16), np.broadcast_to(sv[None, :], (len(X), STYLE_DIM)).copy().astype(np.float16)))
        ok += 1
    print(f"[{tag}] {ok} OK / {skip} skip | frames={sum(len(r.X) for r in recs):,}", flush=True)
    return recs, ok


def parse_aistpp_motions_zip(motions_zip: Path, cap: int = 450) -> tuple[list[TakeRecord], int]:
    recs: list[TakeRecord] = []
    ok, skip = 0, 0
    if not motions_zip.exists() or not zipfile.is_zipfile(motions_zip):
        print("[AIST++] motions.zip unavailable, skipping", flush=True)
        return recs, 0
    with zipfile.ZipFile(motions_zip, "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir() and m.filename.endswith(".pkl") and "__MACOSX" not in m.filename]
        for m in sorted(members, key=lambda x: x.filename):
            try:
                raw = zf.read(m)
                try:
                    data = pickle.loads(raw)
                except Exception:
                    data = pickle.loads(raw, encoding="latin1")
                if not isinstance(data, dict):
                    skip += 1
                    continue
                poses = np.asarray(data.get("smpl_poses"), dtype=np.float32)
                if poses.ndim != 2 or poses.shape[1] < 66 or poses.shape[0] < 8:
                    skip += 1
                    continue
                idx_s = np.arange(0, poses.shape[0], 2)[:cap]
                t_sub = None
                trans = data.get("smpl_trans")
                if trans is not None:
                    ta = np.asarray(trans, dtype=np.float32)
                    if ta.ndim == 2 and ta.shape[0] == poses.shape[0] and ta.shape[1] == 3:
                        sc_raw = data.get("smpl_scaling")
                        sc_val = float(np.asarray(sc_raw).reshape(-1)[0]) if sc_raw is not None else 1.0
                        t_sub = ta[idx_s] / max(sc_val, 1e-4) if sc_val > 10.0 else ta[idx_s]
                X, Y = smpl_poses_to_instinct(poses[idx_s, :66], t_sub)
                if not (np.isfinite(X).all() and np.isfinite(Y).all()):
                    skip += 1
                    continue
                stem = Path(m.filename).stem
                genre_code = stem.split("_", 1)[0]
                sv = infer_style(f"aist dance {stem} {AIST_GENRE_MAP.get(genre_code, '')}")
                sv[5] = max(sv[5], 0.85)
                if genre_code == "gBR":
                    sv[10] = max(sv[10], 0.85)
                if genre_code == "gKR":
                    sv[3] = max(sv[3], 0.80)
                subj, take = extract_take_identity("AIST++", m.filename)
                recs.append(TakeRecord("AIST++", subj, take, X.astype(np.float16), Y.astype(np.float16), np.broadcast_to(sv[None, :], (len(X), STYLE_DIM)).copy().astype(np.float16)))
                ok += 1
            except Exception:
                skip += 1
    print(f"[AIST++] {ok} OK / {skip} skip | frames={sum(len(r.X) for r in recs):,}", flush=True)
    return recs, ok


BEAT2_STYLE_META_KEYS: tuple[str, ...] = ("emotion", "emotions", "style", "style_label", "emotion_label")


def summarize_beat2_style_coverage(
    clips_total: int,
    clips_with_style_meta: int,
    detected_keys: set[str],
    sample_npz_keys: set[str],
) -> dict[str, Any]:
    """Honestly report whether BEAT2 `.npz` files carry emotion/style metadata."""
    has_real = clips_with_style_meta > 0
    if clips_total > 0 and not has_real:
        print(
            f"[WARN][BEAT2] 0/{clips_total} clips expose emotion/style metadata keys "
            f"(npz keys seen: {sorted(sample_npz_keys)}); style vectors remain zeros (unlabeled/neutral).",
            flush=True,
        )
    return {
        "clips_total": clips_total,
        "clips_with_style_meta": clips_with_style_meta,
        "has_real_style_labels": has_real,
        "detected_metadata_keys": sorted(detected_keys),
        "sample_npz_keys": sorted(sample_npz_keys),
        "note": (
            "BEAT2 style metadata keys present"
            if has_real
            else "No emotion/style keys present in downloaded BEAT2 .npz files; zero vectors are unlabeled placeholders, not real styles."
        ),
    }


def parse_beat2_all(
    beat_dir: Path,
    body_cap: int = 300,
    *,
    style_coverage_out: dict[str, Any] | None = None,
) -> tuple[list[TakeRecord], int]:
    recs: list[TakeRecord] = []
    ok = fail = clips_with_style = 0
    detected_keys: set[str] = set()
    sample_keys: set[str] = set()
    for p in sorted(beat_dir.glob("*.npz")):
        try:
            with np.load(p, allow_pickle=True) as d:
                keys_here = list(getattr(d, "files", ()))
                if len(sample_keys) < 32:
                    sample_keys.update(keys_here)
                meta_hits = [k for k in keys_here if k.lower() in BEAT2_STYLE_META_KEYS]
                if meta_hits:
                    clips_with_style += 1
                    detected_keys.update(meta_hits)
                poses = d["poses"].astype(np.float32)
                trans = d["trans"].astype(np.float32)
        except Exception:
            fail += 1
            continue
        T_raw = min(poses.shape[0], trans.shape[0])
        if T_raw < 4 or poses.shape[1] < 66:
            fail += 1
            continue
        bi = np.arange(0, min(T_raw, body_cap))
        X, Y = smpl_poses_to_instinct(poses[bi, :66], trans[bi])
        if np.isfinite(X).all() and np.isfinite(Y).all():
            subj, take = extract_take_identity("BEAT2", p.name)
            recs.append(TakeRecord("BEAT2", subj, take, X.astype(np.float16), Y.astype(np.float16), np.zeros((len(X), STYLE_DIM), dtype=np.float16)))
            ok += 1
        else:
            fail += 1
    cov = summarize_beat2_style_coverage(ok, clips_with_style, detected_keys, sample_keys)
    cov["clips_failed"] = fail
    if style_coverage_out is not None:
        style_coverage_out.update(cov)
    print(f"[BEAT2] {ok} body takes / {fail} skip | frames={sum(len(r.X) for r in recs):,}", flush=True)
    return recs, ok


# ---------------------------------------------------------------------------
# PyTorch STE Per-Row Int8 QAT + Percentile Clipper + Precision Guard
# ---------------------------------------------------------------------------


def select_amp_config(torch_mod: Any, device: str) -> tuple[Any, bool, tuple[int, int]]:
    """T4-safe precision guard: bf16 only on sm_80+; float16 + GradScaler on T4 (sm_75)."""
    if device != "cuda":
        return torch_mod.float32, False, (0, 0)
    cc = torch_mod.cuda.get_device_capability(0)
    use_bf16 = (cc[0] >= 8) and bool(torch_mod.cuda.is_bf16_supported())
    amp_dtype = torch_mod.bfloat16 if use_bf16 else torch_mod.float16
    use_scaler = not use_bf16
    return amp_dtype, use_scaler, (int(cc[0]), int(cc[1]))


def _row_clip_limits_torch(torch_mod: Any, w: Any, clip_pct: float) -> Any:
    """Deterministic lower order-statistic per-row |w| bound on tensor w [out, in]."""
    w_abs = w.detach().float().abs()
    n_cols = w_abs.shape[1]
    k = min(max(0, int(math.floor(clip_pct * (n_cols - 1)))), max(0, n_cols - 2) if n_cols >= 2 else 0)
    # torch.kthvalue is 1-indexed.
    return w_abs.kthvalue(k + 1, dim=1, keepdim=True).values.clamp(min=1e-8)


def clip_weights_percentile_inplace_torch(torch_mod: Any, w: Any, clip_pct: float) -> float:
    """In-place per-row percentile clamp on a parameter tensor; returns clipped fraction."""
    if clip_pct >= 1.0:
        return 0.0
    with torch_mod.no_grad():
        lim = _row_clip_limits_torch(torch_mod, w, clip_pct).to(dtype=w.dtype, device=w.device)
        frac = float((w.abs() > lim).float().mean().item())
        w.clamp_(min=-lim, max=lim)
        return frac


def fake_quantize_per_row_i8_ste(torch_mod: Any, w: Any, clip_pct: float | None = 0.995) -> Any:
    """Straight-Through Estimator (STE) per-row symmetric int8 fake quantization.

    Forward returns exact dequantized i8 weights q * scale in [-127, 127].
    Backward passes gradients straight through with respect to the (clipped) weights.
    """
    if clip_pct is not None and 0.5 < clip_pct < 1.0:
        with torch_mod.no_grad():
            lim = _row_clip_limits_torch(torch_mod, w, clip_pct).to(dtype=w.dtype, device=w.device)
        w_eff = torch_mod.clamp(w, min=-lim, max=lim)
    else:
        w_eff = w
    with torch_mod.no_grad():
        scale = w_eff.detach().float().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        scale = scale.to(dtype=w_eff.dtype, device=w_eff.device)
        q = torch_mod.clamp(torch_mod.round(w_eff / scale), -127.0, 127.0)
        w_q = q * scale
    return w_eff + (w_q - w_eff).detach()


def build_film_qat_classes(torch_mod: Any):
    nn = torch_mod.nn
    F = torch_mod.nn.functional

    class QuantLinear(nn.Linear):
        def __init__(self, in_features: int, out_features: int, clip_pct: float = 0.995):
            super().__init__(in_features, out_features)
            self.clip_pct = clip_pct
            self.qat_enabled = False

        def apply_clip_(self) -> float:
            return clip_weights_percentile_inplace_torch(torch_mod, self.weight, self.clip_pct)

        def forward(self, x: Any) -> Any:
            w = fake_quantize_per_row_i8_ste(torch_mod, self.weight, self.clip_pct) if self.qat_enabled else self.weight
            return F.linear(x, w, self.bias)

    class FilmQATNet(nn.Module):
        def __init__(self, hidden: int = MASTER_HIDDEN, clip_pct: float = 0.995):
            super().__init__()
            self.hidden = hidden
            self.clip_pct = clip_pct
            self.fc1 = QuantLinear(INSTINCT_IN, hidden, clip_pct=clip_pct)
            self.fc2 = QuantLinear(hidden, hidden, clip_pct=clip_pct)
            self.fc3 = QuantLinear(hidden, INSTINCT_OUT, clip_pct=clip_pct)
            self.p1 = nn.Parameter(torch_mod.randn(STYLE_RANK, STYLE_DIM) * 0.08)
            self.g1 = nn.Parameter(torch_mod.zeros(STYLE_RANK, hidden))
            self.b1 = nn.Parameter(torch_mod.zeros(STYLE_RANK, hidden))
            self.p2 = nn.Parameter(torch_mod.randn(STYLE_RANK, STYLE_DIM) * 0.08)
            self.g2 = nn.Parameter(torch_mod.zeros(STYLE_RANK, hidden))
            self.b2 = nn.Parameter(torch_mod.zeros(STYLE_RANK, hidden))

        def set_qat(self, enabled: bool) -> None:
            self.fc1.qat_enabled = enabled
            self.fc2.qat_enabled = enabled
            self.fc3.qat_enabled = enabled

        def apply_percentile_clip_(self) -> dict[str, float]:
            return {
                "fc1": self.fc1.apply_clip_(),
                "fc2": self.fc2.apply_clip_(),
                "fc3": self.fc3.apply_clip_(),
            }

        def forward(self, x: Any, s: Any = None) -> Any:
            h = self.fc1(x)
            if s is not None:
                z = s @ self.p1.t()
                h = h * (1.0 + z @ self.g1) + (z @ self.b1)
            h = F.silu(h)
            h = self.fc2(h)
            if s is not None:
                z = s @ self.p2.t()
                h = h * (1.0 + z @ self.g2) + (z @ self.b2)
            return self.fc3(F.silu(h))

    class ModelEMA:
        def __init__(self, model: Any, decay: float = 0.998):
            self.decay = decay
            self.step = 0
            self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

        def update(self, model: Any) -> None:
            with torch_mod.no_grad():
                self.step += 1
                d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
                    else:
                        self.shadow[k].copy_(v)

        def copy_into(self, target_model: Any) -> None:
            target_dtype = next(target_model.parameters()).dtype
            target_model.load_state_dict({k: v.to(target_dtype) for k, v in self.shadow.items()})

    return QuantLinear, FilmQATNet, ModelEMA


def export_dual_fpinst03_and_report(
    out_dir: Path,
    stem: str,
    sizes: list[int],
    mean_np: Any,
    scale_np: Any,
    layers_f32: list[tuple[Any, Any]],
    adapters_f32: list[tuple[Any, Any, Any]],
    xva_norm_np: Any,
    yva_np: Any,
    report: dict[str, Any],
    sources_prefix: str,
    write_fpinst01: bool = True,
    val_sources: Any = None,
    max_eval_samples: int = 4096,
) -> tuple[Path, Path, Path | None]:
    """Dual export: standard FPINST03 (f32) + JSON QAT-vs-FP16 per-preset angular report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if val_sources is None and isinstance(report.get("split"), dict) and report["split"].get("val_spans"):
        val_sources = expand_val_spans_labels(report["split"]["val_spans"], len(xva_norm_np))
    val_idx, val_cov = build_stratified_val_indices(
        len(xva_norm_np), val_sources, max_samples=max_eval_samples,
    )
    print(
        f"[VAL-EVAL] strategy={val_cov['strategy']} n_samples={val_cov['n_samples']}/{val_cov['n_total']} "
        f"n_sources_covered={val_cov['n_sources_covered']}/{val_cov['n_sources_total']} "
        f"counts={val_cov['source_counts']}",
        flush=True,
    )
    preset_metrics, quant_stats = evaluate_preset_precision_matrix_np(
        xva_norm_np, yva_np, layers_f32, adapters_f32, clip_pct=None, val_indices=val_idx,
    )
    compact_summary = {
        p: {
            "i8_vs_f32_max": m["i8_qat_vs_f32"]["max_deg"],
            "i8_vs_f32_p95": m["i8_qat_vs_f32"]["p95_deg"],
            "i8_vs_fp16_max": m["i8_qat_vs_fp16"]["max_deg"],
            "fp16_vs_f32_max": m["fp16_vs_f32"]["max_deg"],
        }
        for p, m in preset_metrics.items()
    }
    sources = (
        f"{sources_prefix} | qat_clip={report.get('clip_pct')} "
        f"| preset_err={json.dumps(compact_summary, separators=(',', ':'))}"
    )
    if len(sources.encode("utf-8")) > FPINST03_MAX_SOURCES_BYTES:
        sources = sources_prefix

    xva_raw_sample = ((xva_norm_np[:16] / np.maximum(scale_np, 1e-8)) + mean_np).astype(np.float32)
    parity_err = check_fpinst01_03_parity_np(mean_np, scale_np, layers_f32, xva_raw_sample)

    f3_bytes = pack_fpinst03(sizes, mean_np, scale_np, layers_f32, adapters_f32, sources)
    f3_path = out_dir / f"{stem}.fpinst03"
    f3_path.write_bytes(f3_bytes)
    unpack_fpinst03_summary(f3_bytes)  # Immediate binary round-trip self-check.

    f1_path: Path | None = None
    f1_sha = None
    f1_bytes_len = 0
    if write_fpinst01:
        f1_bytes = pack_fpinst01(sizes, mean_np, scale_np, layers_f32, sources)
        f1_path = out_dir / f"{stem}.bin"
        f1_path.write_bytes(f1_bytes)
        f1_bytes_len = len(f1_bytes)
        f1_sha = sha256_bytes(f1_bytes)

    max_i8_vs_f32 = max(m["i8_qat_vs_f32"]["max_deg"] for m in preset_metrics.values())
    max_i8_vs_fp16 = max(m["i8_qat_vs_fp16"]["max_deg"] for m in preset_metrics.values())
    report.update({
        "fpinst03_path": str(f3_path),
        "fpinst03_bytes": len(f3_bytes),
        "fpinst03_sha256": sha256_bytes(f3_bytes),
        "fpinst01_bytes": f1_bytes_len,
        "fpinst01_sha256": f1_sha,
        "fpinst01_03_max_parity_err": round(parity_err, 6),
        "val_eval_coverage": val_cov,
        "quant_weight_stats": quant_stats,
        "preset_precision_errors_deg": preset_metrics,
        "worst_i8_vs_f32_max_deg": round(max_i8_vs_f32, 4),
        "worst_i8_vs_fp16_max_deg": round(max_i8_vs_fp16, 4),
    })
    rep_path = out_dir / f"{stem}_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return f3_path, rep_path, f1_path


# ---------------------------------------------------------------------------
# Fast Synthetic CPU Self-Test (--dry-run-unit-test, < 3 s)
# ---------------------------------------------------------------------------


def run_dry_run_unit_test(clip_pct: float = 0.995, hidden: int = 32) -> int:
    t0 = time.time()
    rng = random.Random(SEED)
    print(f"[dry-run] starting Suite 5 QAT unit tests (clip_pct={clip_pct}, numpy={np is not None})", flush=True)

    # 1. Deterministic whole-subject + whole-take hash splitter test.
    keys = [
        ("100STYLE", f"Style{s:02d}", f"Style{s:02d}_T{t}")
        for s in range(16) for t in range(4)
    ] + [
        ("CMU", f"{s:02d}", f"{s:02d}_{t:02d}")
        for s in range(1, 13) for t in range(3)
    ] + [
        ("AIST++", f"d{d:02d}", f"gBR_sBM_cAll_d{d:02d}_mBR0_ch0{c}")
        for d in range(1, 11) for c in range(2)
    ]
    split_a = {k: assign_split_key(*k, val_subject_frac=0.2, val_take_frac=0.1, seed=SEED) for k in keys}
    split_b = {k: assign_split_key(*k, val_subject_frac=0.2, val_take_frac=0.1, seed=SEED) for k in keys}
    assert split_a == split_b, "Hash splitter is not deterministic"
    subj_held = {(k[0], k[1]) for k, (sp, rs) in split_a.items() if rs == "subject_holdout"}
    subj_train = {(k[0], k[1]) for k, (sp, _) in split_a.items() if sp == "train"}
    assert subj_held and subj_train and subj_held.isdisjoint(subj_train), "Subject holdout leak!"
    assert extract_take_identity("AIST++", "motions/gBR_sBM_cAll_d04_mBR0_ch01.pkl") == ("d04", "gBR_sBM_cAll_d04_mBR0_ch01")
    assert extract_take_identity("CMU", "02/2_1.bvh") == ("02", "02_01")
    assert extract_take_identity("BEAT2", "en__12_scott_0_1.npz") == ("en__12", "en__12_scott_0_1")
    print(f"[PASS] whole-subject/take hash split (held_subjs={len(subj_held)}, train_subjs={len(subj_train)})", flush=True)

    # 2. Pure-Python percentile clipper + per-row i8 outlier suppression check.
    spike_mat = [[rng.gauss(0.0, 0.08) for _ in range(64)] for _ in range(8)]
    spike_mat[3][7] = 120.0  # Simulate v6_apex-style outlier spike.
    unclipped_q, _, _ = clip_and_fake_quant_per_row_i8_py(spike_mat, clip_pct=None)
    clipped_q, q_scales, c_frac = clip_and_fake_quant_per_row_i8_py(spike_mat, clip_pct=clip_pct)
    err_unclipped = max(abs(unclipped_q[3][j] - spike_mat[3][j]) for j in range(64) if j != 7)
    err_clipped = max(abs(clipped_q[3][j] - spike_mat[3][j]) for j in range(64) if j != 7)
    assert err_clipped < err_unclipped * 0.05, f"Clipper failed to crush outlier error: {err_clipped} vs {err_unclipped}"
    assert c_frac > 0.0 and all(s > 0.0 for s in q_scales)
    print(f"[PASS] outlier clip+i8 quant (non-spike err: unclipped={err_unclipped:.5f} -> clipped={err_clipped:.5f})", flush=True)

    # 3. FPINST03 (+ FPINST01) binary round-trip check.
    sizes = [INSTINCT_IN, hidden, hidden, INSTINCT_OUT]
    mean_py = [0.0] * INSTINCT_IN
    scale_py = [1.0] * INSTINCT_IN
    layers_py = [
        ([[rng.gauss(0.0, 0.05) for _ in range(li)] for _ in range(lo)], [0.0] * lo)
        for li, lo in zip(sizes[:-1], sizes[1:])
    ]
    adapters_py = [
        (
            [[rng.gauss(0.0, 0.05) for _ in range(STYLE_DIM)] for _ in range(STYLE_RANK)],
            [[0.0] * h for _ in range(STYLE_RANK)],
            [[0.0] * h for _ in range(STYLE_RANK)],
        )
        for h in sizes[1:-1]
    ]
    src_tag = "dry-run-unit-test: synthetic FPINST03"
    f3 = pack_fpinst03(sizes, mean_py, scale_py, layers_py, adapters_py, src_tag)
    f1 = pack_fpinst01(sizes, mean_py, scale_py, layers_py, src_tag)
    meta = unpack_fpinst03_summary(f3)
    assert meta["sizes"] == sizes and meta["style_rank"] == STYLE_RANK and meta["style_dim"] == STYLE_DIM
    assert f1[:8] == b"FPINST01" and meta["sources"] == src_tag
    print(f"[PASS] FPINST03/01 binary round-trip (fpinst03={len(f3)} B, fpinst01={len(f1)} B)", flush=True)

    # 3b. Stratified multi-corpus validation sampling across 3 imbalanced mock corpora.
    mock_labels = ["100STYLE"] * 1000 + ["CMU"] * 500 + ["g1-moves"] * 12
    naive_sources = set(mock_labels[:60])
    assert naive_sources == {"100STYLE"}, "Expected naive [:60] slice to cover only 1 corpus"
    idx_a, cov_a = build_stratified_val_indices(len(mock_labels), mock_labels, max_samples=60)
    idx_b, cov_b = build_stratified_val_indices(len(mock_labels), mock_labels, max_samples=60)
    assert idx_a == idx_b and cov_a == cov_b, "Stratified val sampling must be deterministic"
    assert len(idx_a) == 60 and len(set(idx_a)) == 60
    assert cov_a["n_sources_covered"] == 3 and cov_a["source_counts"] == {"100STYLE": 24, "CMU": 24, "g1-moves": 12}
    # Check expand_val_spans_labels round-trip.
    spans_mock = [
        {"dataset": "100STYLE", "start": 0, "end": 1000},
        {"dataset": "CMU", "start": 1000, "end": 1500},
        {"dataset": "g1-moves", "start": 1500, "end": 1512},
    ]
    assert expand_val_spans_labels(spans_mock, len(mock_labels)) == mock_labels
    print(f"[PASS] stratified multi-corpus val (covered={cov_a['n_sources_covered']}/3, counts={cov_a['source_counts']})", flush=True)

    # 3c. Atomic checkpoint save + resume round-trip (epoch 1 -> save -> resume epoch 2).
    assert should_run_val_epoch(1, 10, 5, qat_start_epoch=3) is True
    assert should_run_val_epoch(3, 10, 5, qat_start_epoch=3) is True
    assert should_run_val_epoch(5, 10, 5, qat_start_epoch=3) is True
    assert should_run_val_epoch(10, 10, 5, qat_start_epoch=3) is True
    assert should_run_val_epoch(4, 10, 5, qat_start_epoch=3) is False
    with tempfile.TemporaryDirectory(prefix="instinct_s5_ckpt_") as ctd:
        ckpt_path = Path(ctd) / "latest_state.pt"
        best_path = Path(ctd) / "best_state.pt"

        def _pk_save(obj: dict[str, Any], p: Path) -> None:
            p.write_bytes(pickle.dumps(obj))

        def _pk_load(p: Path) -> Any:
            return pickle.loads(p.read_bytes())

        best_val = float("inf")
        best_ep = 0
        # Epoch 1
        ep1_val = 0.42
        if ep1_val < best_val:
            best_val, best_ep = ep1_val, 1
            atomic_save_checkpoint(best_path, {"epoch": 1, "state_dict": {"w": [1.0]}, "best_val_loss": best_val, "best_epoch": best_ep}, save_fn=_pk_save)
        atomic_save_checkpoint(ckpt_path, {"epoch": 1, "state_dict": {"w": [1.0]}, "optimizer_state": {"step": 1}, "best_val_loss": best_val, "best_epoch": best_ep}, save_fn=_pk_save)
        assert not ckpt_path.with_name(ckpt_path.name + ".tmp").exists(), "Temp checkpoint file leaked!"
        # Resume -> Epoch 2
        resumed = load_checkpoint_for_resume(ckpt_path, load_fn=_pk_load)
        start_ep = int(resumed["epoch"]) + 1
        best_val = float(resumed["best_val_loss"])
        best_ep = int(resumed["best_epoch"])
        assert start_ep == 2 and abs(best_val - 0.42) < 1e-9 and best_ep == 1
        ep2_val = 0.31
        if ep2_val < best_val:
            best_val, best_ep = ep2_val, start_ep
            atomic_save_checkpoint(best_path, {"epoch": start_ep, "state_dict": {"w": [2.0]}, "best_val_loss": best_val, "best_epoch": best_ep}, save_fn=_pk_save)
        atomic_save_checkpoint(ckpt_path, {"epoch": start_ep, "state_dict": {"w": [2.0]}, "optimizer_state": {"step": 2}, "best_val_loss": best_val, "best_epoch": best_ep}, save_fn=_pk_save)
        final_best = load_checkpoint_for_resume(best_path, load_fn=_pk_load)
        assert final_best["epoch"] == 2 and abs(final_best["best_val_loss"] - 0.31) < 1e-9
        try:
            load_checkpoint_for_resume(Path(ctd) / "missing.pt", load_fn=_pk_load)
            raise AssertionError("Expected FileNotFoundError for missing checkpoint")
        except FileNotFoundError:
            pass
    print("[PASS] atomic checkpoint save + resume round-trip (ep1 -> save -> resume ep2)", flush=True)

    # 3d. Fail-loud empty/partial corpus guard & honest BEAT2 style metadata check.
    try:
        validate_corpus_manifest({"100STYLE": {"takes": 0, "frames": 0}, "CMU": {"takes": 0, "frames": 0}})
        raise AssertionError("Expected RuntimeError for 0 total frames")
    except RuntimeError as exc:
        assert "zero training frames" in str(exc)
    try:
        validate_corpus_manifest({"100STYLE": {"takes": 0, "frames": 0}, "CMU": {"takes": 5, "frames": 500}})
        raise AssertionError("Expected RuntimeError for missing required corpus")
    except RuntimeError as exc:
        assert "100STYLE" in str(exc)
    partial_ok = validate_corpus_manifest(
        {"100STYLE": {"takes": 0, "frames": 0}, "CMU": {"takes": 5, "frames": 500}, "BEAT2": {"takes": 0, "frames": 0}},
        allow_partial=True,
    )
    assert partial_ok["partial_corpora_warning"] is True and partial_ok["total_frames"] == 500
    beat_cov = summarize_beat2_style_coverage(10, 0, set(), {"poses", "trans"})
    assert beat_cov["has_real_style_labels"] is False and beat_cov["clips_with_style_meta"] == 0
    print("[PASS] fail-loud corpus guards + honest BEAT2 style_coverage flag", flush=True)

    # 3e. G3/G4 checks: QAT-gated best checkpoint tracker + resume fallback + norm-stat guard.
    tracker = BestCheckpointTracker()
    is_best_fp, reset_fp = tracker.update(1, 0.10, qat_active=False)
    assert is_best_fp and not reset_fp and tracker.best_epoch == 1 and tracker.best_fp32_val_loss == 0.10
    is_best_qat, reset_qat = tracker.update(2, 0.15, qat_active=True)
    assert is_best_qat and reset_qat and tracker.best_epoch == 2
    assert tracker.best_qat_active is True and abs(tracker.best_val_loss - 0.15) < 1e-9
    assert abs(tracker.best_fp32_val_loss - 0.10) < 1e-9 and tracker.best_fp32_epoch == 1
    # FP32-only run (total_epochs < qat_start_epoch) still keeps FP32 best cleanly.
    fp_only = BestCheckpointTracker()
    assert fp_only.update(1, 0.30, qat_active=False)[0] is True
    assert fp_only.update(2, 0.22, qat_active=False)[0] is True
    assert fp_only.best_epoch == 2 and fp_only.best_qat_active is False
    # Resume best fallback to resume parent dir + norm-stat mismatch guard.
    with tempfile.TemporaryDirectory(prefix="instinct_s5_g4_") as gtd:
        resume_dir = Path(gtd) / "prev_out"
        resume_dir.mkdir()
        sibling_best = resume_dir / "run_best_state.pt"
        sibling_best.write_bytes(b"ok")
        assert resolve_best_checkpoint_path(Path(gtd) / "new_out" / "run_best_state.pt", resume_dir / "run_latest_state.pt") == sibling_best
        assert resolve_best_checkpoint_path(Path(gtd) / "new_out" / "missing_best.pt", resume_dir / "run_latest_state.pt") is None
    verify_resume_norm_stats_values([0.0, 1.0], [1.0, 2.0], {"mean": [0.0, 1.0], "scale": [1.0, 2.0]})
    try:
        verify_resume_norm_stats_values([0.0, 1.0], [1.0, 2.0], {"mean": [0.0, 1.5], "scale": [1.0, 2.0]})
        raise AssertionError("Expected RuntimeError on norm-stat mismatch")
    except RuntimeError as exc:
        assert "normalization 'mean' mismatch" in str(exc)
    print("[PASS] QAT-gated best tracker (FP32=0.10 overridden by QAT=0.15) + resume sibling fallback + norm-stat guard", flush=True)

    # 4. NumPy path: whole-subject split with mirror twins + preset precision matrix.
    mode = "stdlib"
    if np is not None:
        mode = "numpy"
        nrng = np.random.default_rng(SEED)
        recs = []
        for s_idx in range(8):
            for t_idx in range(2):
                x_s = nrng.normal(0.0, 0.5, size=(16, INSTINCT_IN)).astype(np.float32)
                y_s = np.tile(np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32), (16, 22))
                sv = np.zeros((16, STYLE_DIM), dtype=np.float32)
                sv[:, s_idx % STYLE_DIM] = 0.85
                recs.append(TakeRecord("CMU", f"{s_idx:02d}", f"{s_idx:02d}_{t_idx:02d}", x_s, y_s, sv))
        (xtr, ytr, str_, htr), (xva, yva, sva, hva), smeta = build_whole_subject_splits(
            recs, val_subject_frac=0.25, val_take_frac=0.1, seed=SEED,
        )
        assert smeta["zero_take_overlap"] and smeta["zero_heldout_subject_overlap"]
        assert len(xtr) > 0 and len(xva) > 0 and len(htr) == len(xtr) and len(hva) == len(xva)
        mean_np = np.zeros(INSTINCT_IN, dtype=np.float32)
        scale_np = np.ones(INSTINCT_IN, dtype=np.float32)
        layers_np = [(np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)) for w, b in layers_py]
        adapters_np = [
            (np.asarray(p, dtype=np.float32), np.asarray(g, dtype=np.float32), np.asarray(b, dtype=np.float32))
            for p, g, b in adapters_py
        ]
        # Inject an outlier spike and confirm clipping slashes i8 angular error.
        layers_spike = [(layers_np[0][0].copy(), layers_np[0][1].copy()), layers_np[1], layers_np[2]]
        layers_spike[0][0][0, 0] = 80.0
        _, _, st_raw = quantize_per_row_i8_np(layers_spike[0][0], clip_pct=None)
        _, _, st_clp = quantize_per_row_i8_np(layers_spike[0][0], clip_pct=clip_pct)
        assert st_clp["max_abs_after"] < st_raw["max_abs_before"] * 0.1
        with tempfile.TemporaryDirectory(prefix="instinct_s5_test_") as td:
            rep: dict[str, Any] = {"suite": "suite5_qat_dry_run", "clip_pct": clip_pct, "split": smeta}
            f3p, rp, _ = export_dual_fpinst03_and_report(
                Path(td), "dry_run_s5", sizes, mean_np, scale_np, layers_np, adapters_np, xva, yva, rep, "dry-run-np",
            )
            loaded_rep = json.loads(rp.read_text(encoding="utf-8"))
            assert f3p.exists() and set(loaded_rep["preset_precision_errors_deg"].keys()) == set(STYLE_PRESETS.keys())
        print(f"[PASS] NumPy split+dual-export+preset report (val_frames={len(xva)}, worst_i8_vs_f32={loaded_rep['worst_i8_vs_f32_max_deg']:.3f}°)", flush=True)

    # 5. PyTorch path (if installed): STE backward gradient + T4 guard + 2-epoch FilmQATNet.
    try:
        import torch
    except ImportError:
        print(f"[SKIP] torch not installed locally — PyTorch STE autograd & 2-ep loop ready for Colab GPU", flush=True)
    else:
        mode = "numpy+torch"
        amp_dt, use_sc, cc = select_amp_config(torch, "cpu")
        assert amp_dt == torch.float32 and not use_sc and cc == (0, 0)
        w_t = torch.randn(16, 32, requires_grad=True)
        w_t_data = w_t.detach().clone()
        w_t_data[0, 0] = 50.0
        w_t = w_t_data.requires_grad_(True)
        lim_t = _row_clip_limits_torch(torch, w_t, clip_pct)
        wq = fake_quantize_per_row_i8_ste(torch, w_t, clip_pct=clip_pct)
        wq.sum().backward()
        assert w_t.grad is not None and torch.isfinite(w_t.grad).all()
        assert float(w_t.grad[0, 0].item()) == 0.0, "Clipped outlier spike should receive zero gradient"
        interior = w_t.detach().abs() < lim_t
        assert torch.allclose(w_t.grad[interior], torch.ones_like(w_t.grad[interior])), "STE gradient failed on interior weights"
        q_scales = wq.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        q_levels = wq.detach() / q_scales
        assert torch.allclose(q_levels, q_levels.round(), atol=1e-4) and float(q_levels.abs().max().item()) <= 127.01
        assert float(wq.detach().abs().max().item()) < 5.0, "Outlier was not clipped in STE forward"

        _, FilmQATNet, ModelEMA = build_film_qat_classes(torch)
        torch.manual_seed(SEED)
        net = FilmQATNet(hidden=hidden, clip_pct=clip_pct)
        net.set_qat(True)
        ema = ModelEMA(net, decay=0.9)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        xt = torch.from_numpy(xtr[:64].astype(np.float32))
        yt = torch.from_numpy(ytr[:64].astype(np.float32))
        st = torch.from_numpy(str_[:64].astype(np.float32))
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(net(xt, st), yt)
            loss.backward()
            opt.step()
            net.apply_percentile_clip_()
            ema.update(net)
        print(f"[PASS] PyTorch STE autograd + FilmQATNet 2-ep + EMA (loss={float(loss.item()):.5f})", flush=True)

    elapsed = time.time() - t0
    limit_s = 30.0 if "torch" in mode else 3.0
    assert elapsed < limit_s, f"Dry-run unit test took too long: {elapsed:.2f}s (limit={limit_s:.1f}s)"
    print(f"[DRY-RUN OK] mode={mode} elapsed={elapsed:.3f}s", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Main Suite 5 QAT GPU Training Pipeline
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Instinct FLOW Suite 5 Clean QAT + FP16 + Whole-Subject Holdout Trainer")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/instinct_suite_work"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/instinct_out_suite5_qat"))
    parser.add_argument("--stem", type=str, default="instinct_open_suite5_qat")
    parser.add_argument("--max-per-speaker", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--qat-start-epoch", type=int, default=20, help="Epoch to enable STE per-row i8 fake quantization")
    parser.add_argument("--clip-pct", type=float, default=0.995, help="Per-row percentile weight clip (targets v6_apex outlier collapse)")
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--hidden", type=int, default=MASTER_HIDDEN)
    parser.add_argument("--val-subject-frac", type=float, default=0.08, help="Deterministic whole-subject val holdout fraction")
    parser.add_argument("--val-take-frac", type=float, default=0.04, help="Deterministic whole-take val holdout fraction")
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--val-every", type=int, default=1, help="Evaluate validation loss every N epochs (always evals ep 1, qat_start, final)")
    parser.add_argument("--resume", type=Path, default=None, help="Resume training from a saved *_latest_state.pt checkpoint")
    parser.add_argument("--allow-partial-corpora", action="store_true", help="Allow missing required corpora/BEAT2 below min_clips with warning banner")
    parser.add_argument("--dry-run-unit-test", action="store_true", help="Run fast (<3s) CPU self-test without Colab/downloads")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run_unit_test:
        return run_dry_run_unit_test(clip_pct=args.clip_pct)

    if np is None:
        raise RuntimeError("numpy is required for training (use --dry-run-unit-test for stdlib self-test)")
    import torch
    import torch.nn.functional as F

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0
    amp_dtype, use_scaler, cc = select_amp_config(torch, device)
    bs_pairs = 8192 if vram_gb >= 35 else (4096 if vram_gb >= 18 else (2048 if device == "cuda" else 256))

    print(
        f"=== INSTINCT SUITE 5 QAT === device={device} gpu={gpu_name} cc={cc} vram={vram_gb:.1f}GB "
        f"amp={amp_dtype} scaler={use_scaler} clip_pct={args.clip_pct} qat_start_ep={args.qat_start_epoch}",
        flush=True,
    )

    work: Path = args.work_dir
    out: Path = args.out_dir
    beat_dir, accad_dir, g1_dir, aist_dir = work / "beat2", work / "accad", work / "g1_moves", work / "aistpp"
    for d in (work, out, beat_dir, accad_dir, g1_dir, aist_dir):
        d.mkdir(parents=True, exist_ok=True)

    if args.val_every < 1:
        raise ValueError(f"--val-every must be >= 1, got {args.val_every}")

    f3_out = out / f"{args.stem}.fpinst03"
    rep_out = out / f"{args.stem}_report.json"
    if (not args.force) and (args.resume is None) and f3_out.exists() and rep_out.exists():
        print(f"[cached] {f3_out} ({f3_out.stat().st_size / 1e6:.2f} MB)", flush=True)
        return 0

    # --- 1. Heap-1 Open Downloads (zero NC / S-Lab / gated datasets) ---
    style_zip = work / "100STYLE.zip"
    cmu_zip = work / "cmu-mocap.zip"
    download_file_resumable("https://zenodo.org/records/8127870/files/100STYLE.zip", style_zip, "100STYLE (CC BY 4.0)", min_bytes=10_000_000, expect_zip=True)
    download_file_resumable("https://github.com/una-dinosauria/cmu-mocap/archive/refs/heads/master.zip", cmu_zip, "CMU MoCap (Unrestricted)", min_bytes=10_000_000, expect_zip=True)
    cmu_index, cmu_index_src = load_cmu_index(cmu_zip)
    beat_dl_stats: dict[str, Any] = {}
    beat_min_clips = 0 if args.allow_partial_corpora else 10
    n_beat, beat_lang_counts = download_beat2_all_langs(
        beat_dir, max_per_speaker=args.max_per_speaker, min_clips=beat_min_clips, stats_out=beat_dl_stats,
    )
    accad_f_zip = accad_dir / "Female1_bvh.zip"
    accad_m_zip = accad_dir / "Male1_bvh.zip"
    download_file_resumable("https://accad.osu.edu/sites/accad.osu.edu/files/Female1_bvh.zip", accad_f_zip, "ACCAD Female1", min_bytes=100_000, expect_zip=True, required=False)
    download_file_resumable("https://accad.osu.edu/sites/accad.osu.edu/files/Male1_bvh.zip", accad_m_zip, "ACCAD Male1", min_bytes=100_000, expect_zip=True, required=False)
    g1_bvhs = download_hf_repo_files("exptech/g1-moves", g1_dir, ["*.bvh", "**/*.bvh"], "exptech/g1-moves")
    aist_motions_zip = aist_dir / "motions.zip"
    download_file_resumable("https://github.com/google/aistplusplus_dataset/releases/download/v1.0/motions.zip", aist_motions_zip, "AIST++ motions.zip", min_bytes=1_000_000, expect_zip=True, required=False)

    # --- 2. Parse Corpora into Whole-Take Records ---
    r1, ok1 = parse_zip_corpus(style_zip, "100STYLE", cap=750)
    r2, ok2 = parse_zip_corpus(cmu_zip, "CMU", cmu_index=cmu_index, cap=750)
    beat_style_cov: dict[str, Any] = {}
    r3, ok3 = parse_beat2_all(beat_dir, body_cap=300, style_coverage_out=beat_style_cov)
    r4f, ok4f = parse_zip_corpus(accad_f_zip, "ACCAD_F1", cap=750)
    r4m, ok4m = parse_zip_corpus(accad_m_zip, "ACCAD_M1", cap=750)
    r5, ok5 = parse_bvh_file_list(g1_bvhs, "g1-moves", cap=900)
    r6, ok6 = parse_aistpp_motions_zip(aist_motions_zip, cap=450)
    corpus_manifest = validate_corpus_manifest(
        {
            "100STYLE": {"takes": ok1, "frames": sum(len(r.X) for r in r1)},
            "CMU": {"takes": ok2, "frames": sum(len(r.X) for r in r2)},
            "BEAT2": {"takes": ok3, "frames": sum(len(r.X) for r in r3)},
            "ACCAD_F1": {"takes": ok4f, "frames": sum(len(r.X) for r in r4f)},
            "ACCAD_M1": {"takes": ok4m, "frames": sum(len(r.X) for r in r4m)},
            "g1-moves": {"takes": ok5, "frames": sum(len(r.X) for r in r5)},
            "AIST++": {"takes": ok6, "frames": sum(len(r.X) for r in r6)},
        },
        required_corpora=("100STYLE", "CMU"),
        allow_partial=args.allow_partial_corpora,
    )
    print(f"[CORPUS-MANIFEST] total_takes={corpus_manifest['total_takes']} total_frames={corpus_manifest['total_frames']:,} partial_warn={corpus_manifest['partial_corpora_warning']}", flush=True)
    all_recs = r1 + r2 + r3 + r4f + r4m + r5 + r6
    del r1, r2, r3, r4f, r4m, r5, r6
    gc.collect()

    # --- 3. Whole-Subject + Whole-Take Deterministic Hash Split ---
    (Xtr_np, Ytr_np, Str_np, hn_tr), (Xva_np, Yva_np, Sva_np, hn_va), split_meta = build_whole_subject_splits(
        all_recs, val_subject_frac=args.val_subject_frac, val_take_frac=args.val_take_frac, seed=SEED,
    )
    del all_recs
    gc.collect()

    pair_tr_np = np.flatnonzero(hn_tr)
    pair_va_np = np.flatnonzero(hn_va)
    N_tr, N_va = len(Xtr_np), len(Xva_np)
    val_sources_list = expand_val_spans_labels(split_meta["val_spans"], N_va)
    val_pair_sources = [val_sources_list[int(i)] for i in pair_va_np]
    val_pair_sel, val_pair_cov = build_stratified_val_indices(len(pair_va_np), val_pair_sources, max_samples=4096)
    pair_va_eval_np = pair_va_np[np.asarray(val_pair_sel, dtype=np.int64)] if val_pair_sel else pair_va_np
    est_gb = ((N_tr + N_va) * (INSTINCT_IN + INSTINCT_OUT + STYLE_DIM) * 4) / 1e9
    data_dev = device if (device == "cuda" and est_gb < max(2.0, vram_gb * 0.42)) else "cpu"
    print(
        f"[SPLIT] zero-leak whole-subject/take: tr={N_tr:,} va={N_va:,} "
        f"val_eval_pairs={len(pair_va_eval_np):,} sources={val_pair_cov['n_sources_covered']}/{val_pair_cov['n_sources_total']} "
        f"est={est_gb:.2f}GB -> {data_dev}",
        flush=True,
    )

    Xtr = torch.from_numpy(Xtr_np.astype(np.float32)).to(data_dev)
    Ytr = torch.from_numpy(Ytr_np.astype(np.float32)).to(data_dev)
    Str = torch.from_numpy(Str_np.astype(np.float32)).to(data_dev)
    Xva = torch.from_numpy(Xva_np.astype(np.float32)).to(data_dev)
    Yva = torch.from_numpy(Yva_np.astype(np.float32)).to(data_dev)
    Sva = torch.from_numpy(Sva_np.astype(np.float32)).to(data_dev)
    pair_tr = torch.from_numpy(pair_tr_np.astype(np.int64)).to(data_dev)
    pair_va = torch.from_numpy(pair_va_np.astype(np.int64)).to(data_dev)
    pair_va_eval = torch.from_numpy(pair_va_eval_np.astype(np.int64)).to(data_dev)
    del Xtr_np, Ytr_np, Str_np, hn_tr, Xva_np, Sva_np, hn_va
    gc.collect()

    mean_t = Xtr.mean(0)
    raw_std = Xtr.std(0)
    std_t = torch.where(raw_std < 1e-3, torch.ones_like(raw_std), raw_std)
    scale_t = 1.0 / std_t
    Xtr = (Xtr - mean_t) * scale_t
    Xva = (Xva - mean_t) * scale_t

    # --- 4. Train FilmQATNet with STE per-row i8 QAT + Percentile Clipping ---
    _, FilmQATNet, ModelEMA = build_film_qat_classes(torch)
    net = FilmQATNet(hidden=args.hidden, clip_pct=args.clip_pct).to(device)
    ema = ModelEMA(net, decay=args.ema_decay)
    ema_net = FilmQATNet(hidden=args.hidden, clip_pct=args.clip_pct).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=5e-5)
    warmup_ep = min(5, max(1, args.epochs // 20))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    eye_styles = torch.eye(STYLE_DIM, device=device)

    def geo_ortho_loss(pred: Any, target: Any):
        p = pred.float()
        y = target.float()
        mse = F.mse_loss(p, y)
        p6 = p.view(-1, 22, 6)
        y6 = y.view(-1, 22, 6)
        px_raw, py_raw = p6[:, :, :3], p6[:, :, 3:6]
        px = F.normalize(px_raw, dim=-1, eps=1e-5)
        py = F.normalize(py_raw, dim=-1, eps=1e-5)
        cx = 1.0 - (px * y6[:, :, :3]).sum(-1).mean()
        cy = 1.0 - (py * y6[:, :, 3:6]).sum(-1).mean()
        dot_sq = (px * py).sum(-1) ** 2
        unit_pen = ((px_raw.norm(dim=-1) - 1.0) ** 2).mean() + ((py_raw.norm(dim=-1) - 1.0) ** 2).mean()
        return mse + 0.08 * (cx + cy) + 0.05 * dot_sq.mean() + 0.02 * dot_sq.max(dim=-1).values.mean() + 0.01 * unit_pen, mse

    best_ckpt_path = out / f"{args.stem}_best_state.pt"
    latest_ckpt_path = out / f"{args.stem}_latest_state.pt"
    start_epoch = 1
    tracker = BestCheckpointTracker()
    val_history: list[dict[str, Any]] = []

    if args.resume is not None:
        ckpt = load_checkpoint_for_resume(args.resume)
        verify_resume_norm_stats_values(mean_t, scale_t, ckpt, atol=1e-5)
        net.load_state_dict(ckpt["state_dict"])
        if "ema_shadow" in ckpt:
            ema.shadow = {k: v.to(device).float() for k, v in ckpt["ema_shadow"].items()}
            ema.step = int(ckpt.get("ema_step", 0))
        if "optimizer_state" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state"])
        if use_scaler and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        tracker = BestCheckpointTracker.from_checkpoint(ckpt)
        val_history = list(ckpt.get("val_history", []))
        print(
            f"[RESUME] loaded {args.resume}: start_epoch={start_epoch}/{args.epochs} "
            f"best_val_loss={tracker.best_val_loss:.6f} (ep {tracker.best_epoch}, qat={tracker.best_qat_active})",
            flush=True,
        )

    def eval_val_loss(model_eval: Any) -> tuple[float, float]:
        model_eval.eval()
        tot_l = tot_m = 0.0
        n_val_b = 0
        with torch.no_grad():
            for vi in range(0, len(pair_va_eval), bs_pairs):
                pv = pair_va_eval[vi:vi + bs_pairs]
                if len(pv) == 0:
                    continue
                xv = Xva[pv].to(device, non_blocking=True)
                xv1 = Xva[pv + 1].to(device, non_blocking=True)
                yv = Yva[pv].to(device, non_blocking=True)
                yv1 = Yva[pv + 1].to(device, non_blocking=True)
                sv = Sva[pv].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=amp_dtype):
                    pr_v = model_eval(torch.cat([xv, xv1], dim=0), torch.cat([sv, sv], dim=0))
                    vl, vm = geo_ortho_loss(pr_v, torch.cat([yv, yv1], dim=0))
                w_b = float(len(pv))
                tot_l += float(vl.item()) * w_b
                tot_m += float(vm.item()) * w_b
                n_val_b += len(pv)
        denom = max(n_val_b, 1)
        return tot_l / denom, tot_m / denom

    t0 = time.time()
    for ep in range(start_epoch, args.epochs + 1):
        qat_active = ep >= args.qat_start_epoch
        net.set_qat(qat_active)
        if ep <= warmup_ep:
            lr_cur = args.lr * (ep / warmup_ep)
        else:
            prog = (ep - warmup_ep) / max(1, args.epochs - warmup_ep)
            lr_cur = 1.5e-5 + 0.5 * (args.lr - 1.5e-5) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        net.train()
        ord_p = pair_tr[torch.randperm(len(pair_tr), device=data_dev)]
        tot_mse = tot_vel = 0.0
        nb = 0
        for i in range(0, len(ord_p), bs_pairs):
            pi = ord_p[i:i + bs_pairs]
            if len(pi) < 8:
                continue
            xt = Xtr[pi].to(device, non_blocking=True)
            xt1 = Xtr[pi + 1].to(device, non_blocking=True)
            yt = Ytr[pi].to(device, non_blocking=True)
            yt1 = Ytr[pi + 1].to(device, non_blocking=True)
            st = Str[pi].to(device, non_blocking=True)
            use_s = st if (nb % 5 != 0) else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=amp_dtype):
                xb_cat = torch.cat([xt, xt1], dim=0)
                sb_cat = torch.cat([use_s, use_s], dim=0) if use_s is not None else None
                pr_cat = net(xb_cat, sb_cat)
                B = len(pi)
                pose_loss, mse_t = geo_ortho_loss(pr_cat, torch.cat([yt, yt1], dim=0))
                dtgt = (yt1 - yt).float()
                good_v = dtgt.norm(dim=-1) < 1.5
                vel_loss = F.smooth_l1_loss((pr_cat[B:] - pr_cat[:B]).float()[good_v], dtgt[good_v], beta=0.05) if good_v.any() else pose_loss * 0.0
                loss = pose_loss + 0.25 * vel_loss

                if nb % 4 == 0:
                    ns = min(192, B)
                    xa = xt[:ns]
                    p_neu_x = F.normalize(net(xa, torch.zeros(ns, STYLE_DIM, device=device)).float().view(ns, 22, 6)[:, :, :3], dim=-1, eps=1e-5)
                    k1 = int((ep * 7 + nb * 3) % STYLE_DIM)
                    k2 = int((k1 + 1 + (nb % (STYLE_DIM - 1))) % STYLE_DIM)
                    p1 = net(xa, eye_styles[k1].unsqueeze(0).expand(ns, -1)).float().view(ns, 22, 6)
                    p2 = net(xa, eye_styles[k2].unsqueeze(0).expand(ns, -1)).float().view(ns, 22, 6)
                    ang1 = torch.rad2deg(torch.acos((F.normalize(p1[:, :, :3], dim=-1, eps=1e-5) * p_neu_x).sum(-1).clamp(-0.9999, 0.9999))).mean()
                    ang2 = torch.rad2deg(torch.acos((F.normalize(p2[:, :, :3], dim=-1, eps=1e-5) * p_neu_x).sum(-1).clamp(-0.9999, 0.9999))).mean()
                    loss = loss + 0.015 * (F.relu(4.3 - ang1).pow(2) + F.relu(4.3 - ang2).pow(2))
                    loss = loss + 0.008 * (F.relu(ang1 - 9.7).pow(2) + F.relu(ang2 - 9.7).pow(2))
                    loss = loss + 0.08 * F.relu(0.005 - (p1 - p2).pow(2).mean())

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            if qat_active:
                net.apply_percentile_clip_()
            ema.update(net)
            tot_mse += mse_t.item()
            tot_vel += vel_loss.item()
            nb += 1

        val_msg = ""
        if should_run_val_epoch(ep, args.epochs, args.val_every, qat_start_epoch=args.qat_start_epoch):
            ema.copy_into(ema_net)
            ema_net.set_qat(qat_active)
            val_loss, val_mse = eval_val_loss(ema_net)
            is_best, did_reset_qat = tracker.update(ep, val_loss, qat_active=qat_active)
            if did_reset_qat:
                print(
                    f"[S5-QAT] Entered QAT at ep {ep}: reset best_val_loss "
                    f"(prev FP32 best={tracker.best_fp32_val_loss:.5f} @ ep {tracker.best_fp32_epoch})",
                    flush=True,
                )
            if is_best:
                atomic_save_checkpoint(
                    best_ckpt_path,
                    {
                        "epoch": ep,
                        "qat_active": qat_active,
                        "state_dict": {k: v.detach().cpu() for k, v in ema_net.state_dict().items()},
                        "mean": mean_t.detach().cpu(),
                        "scale": scale_t.detach().cpu(),
                        "val_mse": val_mse,
                        **tracker.to_meta(),
                    },
                )
            val_history.append({
                "epoch": ep,
                "qat_active": qat_active,
                "val_loss": round(val_loss, 6),
                "val_mse": round(val_mse, 6),
                "best": is_best,
            })
            val_msg = f" | val={val_loss:.5f} val_mse={val_mse:.5f}{'*' if is_best else ''}"

        atomic_save_checkpoint(
            latest_ckpt_path,
            {
                "epoch": ep,
                "qat_active": qat_active,
                "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "ema_shadow": {k: v.detach().cpu() for k, v in ema.shadow.items()},
                "ema_step": ema.step,
                "optimizer_state": opt.state_dict(),
                "scaler_state": scaler.state_dict() if use_scaler else None,
                "mean": mean_t.detach().cpu(),
                "scale": scale_t.detach().cpu(),
                "val_history": val_history,
                **tracker.to_meta(),
            },
        )

        if ep in (1, args.qat_start_epoch, 50, 100, args.epochs) or val_msg.endswith("*"):
            print(
                f"[S5-QAT] Ep {ep:03d}/{args.epochs} | qat={qat_active} | lr={lr_cur:.2e} | "
                f"t={time.time() - t0:6.1f}s | tr_mse={tot_mse / max(nb, 1):.5f} vel={tot_vel / max(nb, 1):.5f}{val_msg}",
                flush=True,
            )

    # --- 5. Dual Export (best EMA weights if available, clipped to --clip-pct) ---
    chosen_best_path = resolve_best_checkpoint_path(best_ckpt_path, args.resume)
    if chosen_best_path is not None:
        best_ckpt = load_checkpoint_for_resume(chosen_best_path)
        ema_net.load_state_dict(best_ckpt["state_dict"])
        exported_from = str(chosen_best_path)
        export_best_epoch: int | None = int(best_ckpt.get("best_epoch", best_ckpt.get("epoch", 0)))
        export_best_val_loss: float | None = float(best_ckpt.get("best_val_loss", float("inf")))
        export_best_qat_active = bool(best_ckpt.get("best_qat_active", best_ckpt.get("qat_active", False)))
        print(
            f"[EXPORT] loaded best checkpoint {chosen_best_path} ep={export_best_epoch} "
            f"val_loss={export_best_val_loss:.6f} qat={export_best_qat_active}",
            flush=True,
        )
    else:
        print(
            f"[WARN][EXPORT] best checkpoint not found ({best_ckpt_path}); "
            "falling back to latest EMA weights!",
            flush=True,
        )
        ema.copy_into(ema_net)
        exported_from = "latest_ema_fallback"
        export_best_epoch = None
        export_best_val_loss = None
        export_best_qat_active = bool(args.epochs >= args.qat_start_epoch)
    ema_net.apply_percentile_clip_()
    ema_net.eval()
    mc = ema_net.cpu()

    sizes = [INSTINCT_IN, args.hidden, args.hidden, INSTINCT_OUT]
    mean_np = mean_t.detach().cpu().numpy().astype(np.float32)
    scale_np = scale_t.detach().cpu().numpy().astype(np.float32)
    layers_f32 = [
        (mc.fc1.weight.detach().numpy().astype(np.float32), mc.fc1.bias.detach().numpy().astype(np.float32)),
        (mc.fc2.weight.detach().numpy().astype(np.float32), mc.fc2.bias.detach().numpy().astype(np.float32)),
        (mc.fc3.weight.detach().numpy().astype(np.float32), mc.fc3.bias.detach().numpy().astype(np.float32)),
    ]
    adapters_f32 = [
        (mc.p1.detach().numpy().astype(np.float32), mc.g1.detach().numpy().astype(np.float32), mc.b1.detach().numpy().astype(np.float32)),
        (mc.p2.detach().numpy().astype(np.float32), mc.g2.detach().numpy().astype(np.float32), mc.b2.detach().numpy().astype(np.float32)),
    ]
    report: dict[str, Any] = {
        "suite": "instinct_open_suite5_qat",
        "license": "MPL-2.0",
        "gpu": gpu_name,
        "device_capability": list(cc),
        "vram_gb": round(vram_gb, 1),
        "amp_dtype": str(amp_dtype),
        "use_grad_scaler": use_scaler,
        "epochs": args.epochs,
        "val_every": args.val_every,
        "exported_from": exported_from,
        "best_epoch": export_best_epoch,
        "best_val_loss": round(export_best_val_loss, 6) if (export_best_val_loss is not None and math.isfinite(export_best_val_loss)) else None,
        "best_qat_active": export_best_qat_active,
        "best_fp32_epoch": tracker.best_fp32_epoch or None,
        "best_fp32_val_loss": round(tracker.best_fp32_val_loss, 6) if math.isfinite(tracker.best_fp32_val_loss) else None,
        "val_history": val_history,
        "qat_start_epoch": args.qat_start_epoch,
        "clip_pct": args.clip_pct,
        "ema_decay": args.ema_decay,
        "train_frames": N_tr,
        "val_frames": N_va,
        "train_pairs": int(len(pair_tr)),
        "val_pairs": int(len(pair_va)),
        "split": split_meta,
        "corpus_manifest": corpus_manifest,
        "beat2_download": beat_dl_stats,
        "beat2_style_coverage": beat_style_cov,
        "licenses": OPEN_LICENSES,
        "excluded_datasets": EXCLUDED_DATASETS,
        "datasets": {
            "100STYLE": ok1, "CMU": ok2, "cmu_index_src": cmu_index_src,
            "BEAT2": ok3, "beat2_lang_clips": beat_lang_counts,
            "ACCAD_F1": ok4f, "ACCAD_M1": ok4m, "g1-moves": ok5, "AIST++": ok6,
        },
    }
    sources_prefix = (
        f"open-suite5-qat: 100STYLE({ok1})+CMU({ok2})+BEAT2({ok3})+ACCAD({ok4f + ok4m})"
        f"+g1({ok5})+AIST++({ok6}), {N_tr + N_va}f, {args.epochs}ep STE-i8-QAT(start={args.qat_start_epoch})"
    )
    f3_path, rep_path, f1_path = export_dual_fpinst03_and_report(
        out, args.stem, sizes, mean_np, scale_np, layers_f32, adapters_f32,
        Xva.detach().cpu().numpy(), Yva_np.astype(np.float32), report, sources_prefix,
        val_sources=val_sources_list,
    )
    atomic_save_checkpoint(
        out / f"{args.stem}_state.pt",
        {
            "state_dict": mc.state_dict(),
            "mean": mean_t.detach().cpu(),
            "scale": scale_t.detach().cpu(),
            "qat_active": export_best_qat_active,
            "exported_from": exported_from,
            "best_epoch": export_best_epoch,
            "best_val_loss": export_best_val_loss,
            "best_qat_active": export_best_qat_active,
            "best_fp32_val_loss": tracker.best_fp32_val_loss,
            "best_fp32_epoch": tracker.best_fp32_epoch,
        },
    )
    print(
        f"[DONE] fpinst03={f3_path} fpinst01={f1_path} report={rep_path} | "
        f"worst_i8_vs_f32={report['worst_i8_vs_f32_max_deg']:.3f}° worst_i8_vs_fp16={report['worst_i8_vs_fp16_max_deg']:.3f}°",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
