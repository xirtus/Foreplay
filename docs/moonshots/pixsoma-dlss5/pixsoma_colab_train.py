# SPDX-License-Identifier: MPL-2.0
"""
PixSoma-Cine Training & Falsification Suite (Colab GPU + Pure-Python/NumPy Smoke)

Inspired by PixRenderer (arXiv:2612.41443), fused with Foreplay/RaysHouse Soma
primitives and scene-linear cinema optics to beat closed-weight neural renderers
on film quality, structural/text/identity fidelity, and cross-vendor speed
(<= 512 KiB FP16 WGSL weight payload):

  - VAE-free 2D Feature-Coupled Streaming Residual Decoder (log1p / LogC4 HDR)
  - Randomized-Color Structure Conditioning (hue/scale/sun-azimuth invariance)
  - Live user adherence knob lambda in [0, 1]
  - Looped-Organ K=3 shared block vs unshared K=3 (soma_looped_cfg_denoise.rs)
  - FWHT-64 (6.5 B/px) & Procrustes SO(8) (5.5 B/px) temporal latent cache
    (soma_fwht_kivi.rs / soma_procrustes_delta.rs)
  - B4 Structural-Lock Loss & Metrics:
      * Sobel edge drift (edge_iou, edge_iou_drift_pct)
      * High-frequency text/logo/bracket region lock (text_psnr_db)
      * Facial-proportion / landmark identity lock (landmark_drift)
      * Strict finite-output gate (non_finite == 0)
  - B5 Scene-Linear Film-Optics Residual Head:
      * Exact reversible ARRI LogC4 <-> Linear HDR (> 1.0 snow/sun highlights)
      * AgX & ACES filmic highlight roll-off helpers
      * Learnable 18-param head (halation threshold/tint, glare, 3x3 warm-key /
        cool-shadow chromatic balance delta, LogC4 highlight knee/shoulder,
        luminance-dependent subtle grain — strictly masked OFF text/UI regions)
      * CC0 / open-license dataset loader hooks (DATASET_CATALOG)
  - B8 Offline Heavy-Teacher -> Tiny-Student Residual Distillation Hook:
      * Optional --teacher-dir linear-HDR target directory
      * Low-pass, clamped, edge- & text-locked residual supervision only
        (never geometry hallucination)
  - EP-SIGReg isotropic latent anti-collapse regularization
  - Surprise-gated top-15% sparse neural dispatch vs full-screen eval
  - Real IEEE-754 FP16 binary (.bin) + WGSL metadata stub exporter (<= 512 KiB)

NOTE: Unless --data-dir supplies real Foreplay `reference_pt` / `neptune` or CC0
linear HDR dumps, ALL benchmarks run on a clearly labeled SYNTHETIC procedural
linear HDR dataset for rapid falsification before writing full WGSL shaders.

Usage:
  python3 docs/moonshots/pixsoma-dlss5/pixsoma_colab_train.py --smoke
  python3 docs/moonshots/pixsoma-dlss5/pixsoma_colab_train.py --epochs 40 --batch-size 4 --img-size 128
  python3 docs/moonshots/pixsoma-dlss5/pixsoma_colab_train.py --dataset krea2-scene-linear-hdr --data-dir /content/krea2_hdr --teacher-dir /content/teacher_hdr --epochs 60
"""

from __future__ import annotations

import argparse
import colorsys
import contextlib
import json
import math
import random
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Optional dependency detection (3-tier: torch -> numpy -> pure Python stdlib)
# ---------------------------------------------------------------------------
try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False

# ---------------------------------------------------------------------------
# Shared Foreplay / RaysHouse Constants (aligned with Rust modules)
# ---------------------------------------------------------------------------
GBUFFER_CHANNELS = 16  # direct(3) + soma_gi(3) + albedo(3) + normal(3) + depth(1) + rough_metal(2) + mat_flag(1)
TEMPORAL_CHANNELS = 8  # TemporalMemory8Ch
INPUT_CHANNELS = GBUFFER_CHANNELS + TEMPORAL_CHANNELS  # 24
FWHT_TILE_DIM = 64  # 8 px x 8 ch
TEMPORAL_TILE_PIXELS = 8
ANCHOR_SINK_COUNT = 4
FWHT64_TILE_BYTES = 52  # 6.5 B/px (soma_fwht_kivi.rs)
PROCRUSTES_TILE_BYTES = 44  # 5.5 B/px (soma_procrustes_delta.rs)
PROCRUSTES_GAUGE_BYTES = 208
F16_MAX_FINITE = 65_504.0
LOG_RATIO_CLAMP = math.log(2.0)  # color-balance ratio r in [0.5, 2.0]
EXPORT_MAGIC = b"PXSM"
EXPORT_VERSION = 2  # v2: includes PixSoma-Cine LogC4 + FilmOpticsHead + B4/B8 metadata
MAX_WGSL_FP16_BYTES = 512 * 1024  # Hard 512 KiB budget ceiling (524,288 B)

# ---------------------------------------------------------------------------
# Official ARRI LogC4 Specification Constants (REVEAL Color Science)
# Exact piecewise C1-continuous linear scene HDR <-> normalized LogC4 encoding
# Safely represents > 1.0 snow/sun/specular highlights without clipping.
# ---------------------------------------------------------------------------
LOGC4_A = (2**18 - 16) / 117.45  # 2231.8263090676883
LOGC4_B = (1023 - 95) / 1023.0  # 0.9071358748778104
LOGC4_C = 95 / 1023.0  # 0.09286412512218964
LOGC4_S = (7.0 * math.log(2.0) * (2.0 ** (7.0 - 14.0 * LOGC4_C / LOGC4_B))) / (LOGC4_A * LOGC4_B)
LOGC4_T = (2.0 ** (14.0 * (-LOGC4_C / LOGC4_B) + 6.0) - 64.0) / LOGC4_A  # -0.01805699611991131
TEACHER_CLAMP_DELTA_DEFAULT = 0.35  # Max allowed teacher low-freq LogC4 lighting/SSS delta

# Hard Kill Criteria from docs/moonshots/pixsoma-dlss5/MOONSHOT_BLUEPRINT.md + PixSoma-Cine gates
KILL_GATES = {
    "b1_min_psnr_gain_db": 1.5,
    "b1_max_edge_iou_drift_pct": 0.5,
    "b1_max_temporal_flicker_ratio": 1.15,
    "b1_max_params": 250_000,
    "b1_max_fp16_bytes": MAX_WGSL_FP16_BYTES,  # <= 512 KiB (target <= 500 KB payload)
    "b1_target_fp16_bytes": 512_000,
    "b2_min_zero_shot_psnr_gain_db": 1.0,
    "b3_max_looped_loss_vs_unshared_db": 0.5,
    "b4_max_quant_psnr_drop_db": 0.3,
    "b4_min_text_psnr_db": 28.0,
    "b4_max_landmark_drift": 0.02,
    "b5_max_seam_gradient_ratio": 1.15,
    "b5_sparse_fraction": 0.15,
    "b5_max_logc4_roundtrip_err": 1e-5,
    "b5_max_film_optics_text_leak": 1e-6,
    "b8_max_teacher_text_leak": 1e-6,
}

# ---------------------------------------------------------------------------
# Open-License Linear-HDR Dataset Catalog & License Ledger Guard
# Synchronized with docs/moonshots/pixsoma-dlss5/OPEN_SOURCE_LICENSE_LEDGER.json
# NOTE: HdM-HDR-2014 was REMOVED (academic-only, no redistribution; #1054/#1072)
# and is explicitly blocked as allowed_for_training=false in the ledger.
# ---------------------------------------------------------------------------
LICENSE_LEDGER_PATH = Path(__file__).resolve().parent / "OPEN_SOURCE_LICENSE_LEDGER.json"

DATASET_CATALOG: Dict[str, Dict[str, Any]] = {
    "krea2-scene-linear-hdr": {
        "source": "LAXMAYDAY/krea2-scene-linear-hdr-dataset",
        "platform": "Hugging Face",
        "license": "CC0-1.0",
        "provenance_confirmed": True,
        "allowed_for_training": True,
        "format": "ARRI LogC4 / OpenEXR (320 scene-linear HDR stills)",
        "url": "https://huggingface.co/datasets/LAXMAYDAY/krea2-scene-linear-hdr-dataset",
        "credit_line": "LAXMAYDAY (Hugging Face) / Poly Haven CC0 environment skies.",
        "notes": "320 stills from Poly Haven CC0 skies. CAVEAT: 8-bit source origin; verify >1.0 specular range before shoulder-only fitting.",
    },
    "hdr-gs": {
        "source": "CaiYuanhao/HDR-GS",
        "platform": "Hugging Face",
        "license": "Apache-2.0",
        "provenance_confirmed": True,
        "allowed_for_training": True,
        "format": "OpenEXR multi-exposure HDR sequences",
        "url": "https://huggingface.co/datasets/CaiYuanhao/HDR-GS",
        "credit_line": "CaiYuanhao et al., HDR-GS (Apache-2.0 on HF repo).",
        "notes": "Multi-exposure OpenEXR HDR for GS tone-mapping. Check upstream repo LICENSE and per-scene notices before redistribution.",
    },
    "wildrelight": {
        "source": "Lez/wildrelight",
        "platform": "Hugging Face",
        "license": "CC-BY-4.0",
        "provenance_confirmed": True,
        "allowed_for_training": True,
        "format": "OpenEXR (196 paired outdoor captures + 360-degree HDRIs)",
        "url": "https://huggingface.co/datasets/Lez/wildrelight",
        "credit_line": "Lezhong Wang, Mehmet Onurcan Kaya, Siavash Bigdeli, Jeppe Revall Frisvad (CC BY 4.0).",
        "notes": "196 paired outdoor OpenEXR images + 360-degree HDRIs across time-of-day. Attribution required.",
    },
    "s2r-hdr": {
        "source": "iimmortall/S2R-HDR",
        "platform": "Hugging Face",
        "license": "CC-BY-4.0",
        "provenance_confirmed": True,
        "allowed_for_training": True,
        "format": "Synthetic-to-real 1080p HDR camera pairs",
        "url": "https://huggingface.co/datasets/iimmortall/S2R-HDR",
        "credit_line": "S2R-HDR by iimmortall (CC BY 4.0).",
        "notes": "Synthetic-to-real 1080p HDR camera pairs. Attribution required.",
    },
    "cinetechbench": {
        "source": "Xinran0906/CineTechBench",
        "platform": "Hugging Face",
        "license": "CC-BY-NC-ND-4.0",
        "provenance_confirmed": True,
        "allowed_for_training": False,
        "format": "600+ stills / 120 clips lighting, color, contrast labels",
        "url": "https://huggingface.co/datasets/Xinran0906/CineTechBench",
        "credit_line": "CineTechBench by Xinran0906 (CC BY-NC-ND 4.0).",
        "notes": "RESTRICTED: NonCommercial + NoDerivatives. Blocked for MPL-2.0/commercial training.",
    },
    "cinematic-mood-palette": {
        "source": "danielritchie/cinematic-mood-palette",
        "platform": "Hugging Face",
        "license": "CC-BY-4.0",
        "provenance_confirmed": True,
        "allowed_for_training": True,
        "format": "Mood -> numeric color/contrast vectors",
        "url": "https://huggingface.co/datasets/danielritchie/cinematic-mood-palette",
        "credit_line": "cinematic-mood-palette by danielritchie (CC BY 4.0).",
        "notes": "Numeric mood/palette vectors for conditioning Stage 2 .lobe cartridges. Attribution required.",
    },
    "cinematika": {
        "source": "jondurbin/cinematika-v0.1",
        "platform": "Hugging Face",
        "license": "CC-BY-NC-4.0",
        "provenance_confirmed": True,
        "allowed_for_training": False,
        "format": "Scene lighting cues (INT. NIGHT, EXT. DUSK)",
        "url": "https://huggingface.co/datasets/jondurbin/cinematika-v0.1",
        "credit_line": "cinematika-v0.1 by jondurbin (CC BY-NC 4.0).",
        "notes": "RESTRICTED: NonCommercial. Blocked for MPL-2.0/commercial training.",
    },
    "netflix-open-content": {
        "source": "Netflix Open Content",
        "platform": "AWS S3 / Netflix Open Content Portal",
        "license": "CC-BY-4.0",
        "provenance_confirmed": True,
        "allowed_for_training": True,
        "format": "4K HDR / OpenEXR / ProRes open test media",
        "url": "https://opencontent.netflix.com/",
        "credit_line": "Netflix Open Content (CC BY 4.0) — Meridian, Nocturne, Cosmos Laundromat, Sol Levante, Chimera, El Fuente.",
        "notes": "Credit required. Only the 6 listed titles are cleared; Sparks is blocked separately as 'netflix-sparks'.",
    },
    "netflix-sparks": {
        "source": "Netflix Open Content / Sparks",
        "platform": "AWS S3 / Netflix Open Content Portal",
        "license": "Unchecked (pending per-title S3 README audit)",
        "provenance_confirmed": False,
        "allowed_for_training": False,
        "format": "4K HDR / OpenEXR / ProRes open test sequence",
        "url": "https://opencontent.netflix.com/",
        "credit_line": "Netflix Open Content — Sparks (per-title license README not yet audited).",
        "notes": "BLOCKED (license_unchecked): split from netflix-open-content until per-title S3 README is audited.",
    },
    "blender-studio-open-movies": {
        "source": "Blender Studio Open Movies",
        "platform": "studio.blender.org",
        "license": "CC-BY (varies per film: 2.5/3.0/4.0)",
        "provenance_confirmed": False,
        "allowed_for_training": False,
        "format": "OpenEXR / rendered frames / Blender scenes",
        "url": "https://studio.blender.org/films/",
        "credit_line": "Blender Studio / Blender Foundation (per-film CC BY attribution).",
        "notes": "PENDING: per-asset license check required before enabling allowed_for_training.",
    },
    "loc-national-screening-room": {
        "source": "Library of Congress National Screening Room",
        "platform": "loc.gov",
        "license": "US Public Domain (exceptions exist)",
        "provenance_confirmed": False,
        "allowed_for_training": False,
        "format": "Historical motion pictures (MP4 / ProRes)",
        "url": "https://www.loc.gov/collections/national-screening-room/about-this-collection/",
        "credit_line": "Library of Congress, Motion Picture, Broadcasting, and Recorded Sound Division.",
        "notes": "PENDING: per-title rights check required (rare copyrighted items, foreign/privacy/trademark caveats).",
    },
    "aces-odt-sample-frames": {
        "source": "ampas/ACES_ODT_SampleFrames",
        "platform": "GitHub",
        "license": "MIT (repo LICENSE; per-frame provenance unconfirmed)",
        "provenance_confirmed": False,
        "allowed_for_training": False,
        "format": "ACES scene-linear OpenEXR sample frames",
        "url": "https://github.com/ampas/ACES_ODT_SampleFrames",
        "credit_line": "AMPAS — confirm per-frame image provenance before training.",
        "notes": "FLAGGED (#1054): provenance_confirmed=false / allowed_for_training=false until image provenance is verified.",
    },
    "fp-engine-hdr": {
        "source": "fp-engine self-exported pairs",
        "platform": "Local / internal engine export",
        "license": "MPL-2.0",
        "provenance_confirmed": True,
        "allowed_for_training": True,
        "format": "PyTorch .pt dicts (gbuf, raw_hdr, target_hdr, optional text_mask, landmark_mask)",
        "url": "repo://docs/moonshots/pixsoma-dlss5/",
        "credit_line": "Foreplay / fp-engine contributors (MPL-2.0, own data).",
        "notes": "Self-exported reference_pt / Powder / Emerald Beach / Persona linear-HDR G-buffer + target pairs.",
    },
}


def verify_license_ledger_sync(ledger_path: Path = LICENSE_LEDGER_PATH) -> Dict[str, Any]:
    """Assert DATASET_CATALOG excludes HdM-HDR-2014 and matches OPEN_SOURCE_LICENSE_LEDGER.json flags."""
    # Hard invariant: HdM-HDR-2014 must never re-enter DATASET_CATALOG
    for key, meta in DATASET_CATALOG.items():
        if "hdm" in key.lower() or "hdm-hdr-2014" in str(meta.get("source", "")).lower():
            raise RuntimeError(f"License violation: banned dataset '{key}' present in DATASET_CATALOG!")
    if not ledger_path.exists():
        return {"ledger_found": False, "passed": False, "error": f"Missing {ledger_path}"}
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    entries = ledger.get("datasets", {})
    if "hdm-hdr-2014" not in entries or entries["hdm-hdr-2014"].get("allowed_for_training") is not False:
        raise RuntimeError("License ledger violation: hdm-hdr-2014 must be present with allowed_for_training=false!")
    if entries["aces-odt-sample-frames"].get("provenance_confirmed") is not False:
        raise RuntimeError("License ledger violation: aces-odt-sample-frames provenance_confirmed must be false!")
    if entries["aces-odt-sample-frames"].get("allowed_for_training") is not False:
        raise RuntimeError("License ledger violation: aces-odt-sample-frames allowed_for_training must be false!")
    if "netflix-sparks" not in entries or entries["netflix-sparks"].get("allowed_for_training") is not False:
        raise RuntimeError("License ledger violation: netflix-sparks must be present with allowed_for_training=false!")
    mismatches: List[str] = []
    for key, meta in DATASET_CATALOG.items():
        le = entries.get(key)
        if le is None:
            mismatches.append(f"{key}:missing_in_ledger")
            continue
        if bool(meta.get("allowed_for_training")) != bool(le.get("allowed_for_training")):
            mismatches.append(f"{key}:allowed_for_training_mismatch")
        if bool(meta.get("provenance_confirmed")) != bool(le.get("provenance_confirmed")):
            mismatches.append(f"{key}:provenance_confirmed_mismatch")
    allowed_count = sum(1 for m in DATASET_CATALOG.values() if m.get("allowed_for_training") is True)
    blocked_count = len(DATASET_CATALOG) - allowed_count
    if mismatches:
        raise RuntimeError(f"DATASET_CATALOG out of sync with license ledger: {mismatches}")
    return {
        "ledger_found": True,
        "verified_date": ledger.get("verified_date"),
        "catalog_count": len(DATASET_CATALOG),
        "allowed_for_training_count": allowed_count,
        "blocked_or_pending_count": blocked_count,
        "hdm_hdr_2014_removed": True,
        "aces_odt_flagged": True,
        "passed": True,
    }

# Biome profiles: (sun_color, sky_color, ground_albedo, foliage_albedo, water_tint, caustic_strength, sss_strength)
BIOME_SPECS: Dict[str, Dict[str, Any]] = {
    "fernbank": {
        "sun_color": (2.8, 2.45, 1.95),
        "sky_color": (0.28, 0.44, 0.72),
        "ground_albedo": (0.34, 0.31, 0.23),
        "foliage_albedo": (0.14, 0.38, 0.12),
        "water_tint": (0.16, 0.38, 0.42),
        "caustic_strength": 0.55,
        "sss_strength": 0.75,
        "bounce_warmth": (0.22, 0.24, 0.11),
    },
    "rainline": {
        "sun_color": (1.45, 1.58, 1.85),
        "sky_color": (0.36, 0.46, 0.62),
        "ground_albedo": (0.24, 0.25, 0.28),
        "foliage_albedo": (0.10, 0.28, 0.18),
        "water_tint": (0.14, 0.26, 0.36),
        "caustic_strength": 0.35,
        "sss_strength": 0.45,
        "bounce_warmth": (0.11, 0.16, 0.23),
    },
    # Held out for B2 zero-shot cross-biome evaluation!
    "emerald_beach": {
        "sun_color": (3.25, 2.85, 2.15),
        "sky_color": (0.24, 0.52, 0.85),
        "ground_albedo": (0.72, 0.65, 0.48),
        "foliage_albedo": (0.18, 0.46, 0.16),
        "water_tint": (0.08, 0.52, 0.54),
        "caustic_strength": 0.90,
        "sss_strength": 0.85,
        "bounce_warmth": (0.34, 0.30, 0.16),
    },
}


# ---------------------------------------------------------------------------
# Helpers: safe IEEE-754 float16 clamp/pack, log1p HDR, ARRI LogC4, AgX/ACES
# ---------------------------------------------------------------------------
def clamp_f16(val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    if val > F16_MAX_FINITE:
        return F16_MAX_FINITE
    if val < -F16_MAX_FINITE:
        return -F16_MAX_FINITE
    return val


def pack_f16_list(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}e", *(clamp_f16(float(v)) for v in values))


def log1p_hdr(x: float) -> float:
    return math.log1p(max(0.0, x))


def expm1_hdr(y: float) -> float:
    return math.expm1(min(11.0, max(0.0, y)))


def linear_to_logc4(e: float) -> float:
    """Official ARRI LogC4 encoding: scene-linear HDR -> normalized LogC4."""
    if not math.isfinite(e):
        return 0.0
    if e < LOGC4_T:
        return (e - LOGC4_T) / LOGC4_S
    arg = LOGC4_A * e + 64.0
    if arg <= 1e-12:
        return (LOGC4_T - LOGC4_T) / LOGC4_S
    return ((math.log2(arg) - 6.0) / 14.0) * LOGC4_B + LOGC4_C


def logc4_to_linear(ep: float) -> float:
    """Official ARRI LogC4 decoding: normalized LogC4 -> scene-linear HDR."""
    if not math.isfinite(ep):
        return 0.0
    if ep < 0.0:
        return ep * LOGC4_S + LOGC4_T
    exp_val = min(60.0, 14.0 * ((ep - LOGC4_C) / LOGC4_B) + 6.0)
    return (math.pow(2.0, exp_val) - 64.0) / LOGC4_A


def verify_logc4_roundtrip() -> Dict[str, Any]:
    """Verify ARRI LogC4 <-> linear HDR round-trip error across toe, mid-grey, and >1.0 snow/sun."""
    samples = [LOGC4_T - 0.01, -0.005, 0.0, 0.001, 0.18, 1.0, 4.0, 16.0, 64.0, 256.0]
    max_abs_err = 0.0
    max_rel_err = 0.0
    for e in samples:
        enc = linear_to_logc4(e)
        dec = logc4_to_linear(enc)
        abs_err = abs(dec - e)
        rel_err = abs_err / max(1.0, abs(e))
        max_abs_err = max(max_abs_err, abs_err)
        max_rel_err = max(max_rel_err, rel_err)
    mid_grey_lc4 = linear_to_logc4(0.18)
    # Check C0 continuity across threshold LOGC4_T
    eps = 1e-9
    c0_jump = abs(linear_to_logc4(LOGC4_T + eps) - linear_to_logc4(LOGC4_T - eps))
    return {
        "samples_tested": len(samples),
        "mid_grey_018_logc4": round(mid_grey_lc4, 6),
        "snow_16_logc4": round(linear_to_logc4(16.0), 6),
        "sun_256_logc4": round(linear_to_logc4(256.0), 6),
        "c0_continuity_jump": c0_jump,
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "passed": max(max_abs_err, max_rel_err) < KILL_GATES["b5_max_logc4_roundtrip_err"],
    }


def aces_filmic_rolloff(rgb: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Narkowicz ACES Filmic RRT/ODT highlight roll-off curve (maps [0, inf) -> [0, 1])."""
    out = []
    for c in rgb:
        x = max(0.0, c)
        num = x * (2.51 * x + 0.03)
        den = x * (2.43 * x + 0.59) + 0.14
        out.append(max(0.0, min(1.0, num / max(den, 1e-8))))
    return (out[0], out[1], out[2])


def _agx_contrast_approx(x: float) -> float:
    x = max(0.0, min(1.0, x))
    x2 = x * x
    x4 = x2 * x2
    return (
        15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232
    )


def agx_rolloff(rgb: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Compact AgX-inspired inset + log2 + sigmoid + outset roll-off (desaturates extreme highlights naturally)."""
    r, g, b = max(0.0, rgb[0]), max(0.0, rgb[1]), max(0.0, rgb[2])
    # Inset matrix (Rec.709 -> AgX-like desaturated working primaries)
    ir = 0.842479062253094 * r + 0.0784335999999992 * g + 0.0792237451477643 * b
    ig = 0.0423282422610123 * r + 0.878468636469772 * g + 0.0791661274605434 * b
    ib = 0.0423756549057051 * r + 0.0784336 * g + 0.879142973793104 * b
    min_ev, max_ev = -12.47393, 4.026069
    mapped = []
    for v in (ir, ig, ib):
        lv = (math.log2(max(v, 1e-10)) - min_ev) / (max_ev - min_ev)
        mapped.append(max(0.0, min(1.0, _agx_contrast_approx(lv))))
    mr, mg, mb = mapped
    # Outset matrix (inverse approximation)
    or_ = 1.19687900512017 * mr - 0.0980208811401368 * mg - 0.0990297440797205 * mb
    og_ = -0.0528968517574562 * mr + 1.15190312990417 * mg - 0.0989611768448433 * mb
    ob_ = -0.0529716355144438 * mr - 0.0980434501171241 * mg + 1.15107367264116 * mb
    return (max(0.0, min(1.0, or_)), max(0.0, min(1.0, og_)), max(0.0, min(1.0, ob_)))


# ---------------------------------------------------------------------------
# FWHT-64 & Procrustes SO(8) Temporal Cache Compression (B4 legacy path)
# ---------------------------------------------------------------------------
def fwht64_inplace_py(vec: List[float]) -> List[float]:
    """Exact orthonormal FWHT-64 involution matching soma_fwht_kivi.rs (scale = 1/sqrt(64) = 0.125)."""
    n = 64
    h = 1
    while h < n:
        step = h * 2
        for i in range(0, n, step):
            for j in range(i, i + h):
                u = vec[j]
                v = vec[j + h]
                vec[j] = u + v
                vec[j + h] = u - v
        h = step
    inv_sqrt = 0.125
    for i in range(n):
        vec[i] *= inv_sqrt
    return vec


def quantize_group_uniform_py(vals: Sequence[float], bits: int) -> List[float]:
    levels = (1 << bits) - 1
    vmin = min(vals)
    vmax = max(vals)
    scale = (vmax - vmin) / levels if vmax > vmin + 1e-12 else 0.0
    if scale == 0.0:
        return [clamp_f16(vmin)] * len(vals)
    out = []
    vmin16 = struct.unpack("<e", struct.pack("<e", clamp_f16(vmin)))[0]
    scale16 = struct.unpack("<e", struct.pack("<e", clamp_f16(scale)))[0]
    if scale16 <= 0.0:
        return [vmin16] * len(vals)
    for v in vals:
        q = int(round((v - vmin16) / scale16))
        if q < 0:
            q = 0
        elif q > levels:
            q = levels
        out.append(vmin16 + q * scale16)
    return out


def fwht64_compress_tile_py(tile64: Sequence[float]) -> Tuple[List[float], int]:
    """52 B / 8 px (6.5 B/px): FWHT-64 + 4 FP16 anchors + 2-group Q4."""
    w = fwht64_inplace_py(list(tile64))
    idx_sorted = sorted(range(64), key=lambda i: abs(w[i]), reverse=True)
    anchors = {i: struct.unpack("<e", struct.pack("<e", clamp_f16(w[i])))[0] for i in idx_sorted[:ANCHOR_SINK_COUNT]}
    masked = [0.0 if i in anchors else w[i] for i in range(64)]
    q0 = quantize_group_uniform_py(masked[:32], bits=4)
    q1 = quantize_group_uniform_py(masked[32:], bits=4)
    recon_w = q0 + q1
    for i, aval in anchors.items():
        recon_w[i] = aval
    return fwht64_inplace_py(recon_w), FWHT64_TILE_BYTES


def _matmul8(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    out = [[0.0] * 8 for _ in range(8)]
    for i in range(8):
        ai = a[i]
        oi = out[i]
        for k in range(8):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            for j in range(8):
                oi[j] += aik * bk[j]
    return out


def _transpose8(a: List[List[float]]) -> List[List[float]]:
    return [[a[j][i] for j in range(8)] for i in range(8)]


def _jacobi_eigen8(sym: List[List[float]], sweeps: int = 24) -> Tuple[List[float], List[List[float]]]:
    """Symmetric 8x8 Jacobi eigendecomposition: returns (evals, evecs_cols)."""
    a = [row[:] for row in sym]
    v = [[1.0 if i == j else 0.0 for j in range(8)] for i in range(8)]
    for _ in range(sweeps):
        max_off = 0.0
        for p in range(7):
            for q in range(p + 1, 8):
                apq = a[p][q]
                if abs(apq) <= 1e-12:
                    continue
                if abs(apq) > max_off:
                    max_off = abs(apq)
                diff = a[q][q] - a[p][p]
                if abs(apq) < 1e-18 * abs(diff):
                    t = apq / diff if diff != 0.0 else 0.0
                else:
                    phi = diff / (2.0 * apq)
                    t = 1.0 / (abs(phi) + math.sqrt(phi * phi + 1.0))
                    if phi < 0.0:
                        t = -t
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                tau = s / (1.0 + c)
                a[p][q] = 0.0
                a[q][p] = 0.0
                a[p][p] -= t * apq
                a[q][q] += t * apq
                for r in range(8):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        a[r][p] = arp - s * (arq + tau * arp)
                        a[p][r] = a[r][p]
                        a[r][q] = arq + s * (arp - tau * arq)
                        a[q][r] = a[r][q]
                for r in range(8):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = vrp - s * (vrq + tau * vrp)
                    v[r][q] = vrq + s * (vrp - tau * vrq)
        if max_off < 1e-10:
            break
    return [a[i][i] for i in range(8)], v


def fit_procrustes_so8_py(
    src_px: Sequence[Sequence[float]], dst_px: Sequence[Sequence[float]]
) -> Tuple[List[float], List[float], float, List[List[float]]]:
    """Centered scaled orthogonal Procrustes y_hat = mu_dst + alpha * R * (x - mu_src), R in SO(8)."""
    n = max(1, len(src_px))
    mu_src = [sum(p[c] for p in src_px) / n for c in range(8)]
    mu_dst = [sum(p[c] for p in dst_px) / n for c in range(8)]
    m = [[0.0] * 8 for _ in range(8)]
    var_src = 0.0
    for x, y in zip(src_px, dst_px):
        dx = [x[c] - mu_src[c] for c in range(8)]
        dy = [y[c] - mu_dst[c] for c in range(8)]
        var_src += sum(v * v for v in dx)
        for i in range(8):
            dyi = dy[i]
            mi = m[i]
            for j in range(8):
                mi[j] += dyi * dx[j]
    mtm = _matmul8(_transpose8(m), m)
    evals, evecs = _jacobi_eigen8(mtm)
    inv_sqrt = [[0.0] * 8 for _ in range(8)]
    trace_sigma = 0.0
    for k in range(8):
        ev = max(0.0, evals[k])
        sv = math.sqrt(ev)
        trace_sigma += sv
        if sv > 1e-8:
            inv_sv = 1.0 / sv
            for i in range(8):
                for j in range(8):
                    inv_sqrt[i][j] += evecs[i][k] * inv_sv * evecs[j][k]
        else:
            for i in range(8):
                for j in range(8):
                    inv_sqrt[i][j] += evecs[i][k] * evecs[j][k]
    r = _matmul8(m, inv_sqrt)
    if trace_sigma < 1e-7 or var_src < 1e-9:
        r = [[1.0 if i == j else 0.0 for j in range(8)] for i in range(8)]
        alpha = 1.0
    else:
        alpha = max(0.1, min(4.0, trace_sigma / max(var_src, 1e-9)))
    return mu_src, mu_dst, alpha, r


def procrustes_compress_pixels_py(
    src_px: Sequence[Sequence[float]], dst_px: Sequence[Sequence[float]]
) -> Tuple[List[List[float]], float]:
    """ProcrustesGauge8 (208 B) + ProcrustesDeltaTile44 (44 B / 8 px = 5.5 B/px)."""
    mu_src, mu_dst, alpha, r = fit_procrustes_so8_py(src_px, dst_px)
    n = len(dst_px)
    pred = []
    res_flat = []
    for x, y in zip(src_px, dst_px):
        dx = [x[c] - mu_src[c] for c in range(8)]
        yhat = [mu_dst[c] + alpha * sum(r[c][j] * dx[j] for j in range(8)) for c in range(8)]
        pred.append(yhat)
        res_flat.extend(y[c] - yhat[c] for c in range(8))

    pad = (-len(res_flat)) % FWHT_TILE_DIM
    if pad:
        res_flat.extend([0.0] * pad)
    num_tiles = len(res_flat) // FWHT_TILE_DIM
    recon_flat = [0.0] * len(res_flat)
    for t in range(num_tiles):
        off = t * FWHT_TILE_DIM
        tile = fwht64_inplace_py(res_flat[off : off + FWHT_TILE_DIM])
        idx_sorted = sorted(range(64), key=lambda i: abs(tile[i]), reverse=True)
        anchors = {i: struct.unpack("<e", struct.pack("<e", clamp_f16(tile[i])))[0] for i in idx_sorted[:ANCHOR_SINK_COUNT]}
        even_vals = [0.0 if (i in anchors) else tile[i] for i in range(0, 64, 2)]
        odd_vals = [0.0 if (i in anchors) else tile[i] for i in range(1, 64, 2)]
        even_q = quantize_group_uniform_py(even_vals, bits=4)
        odd_q = quantize_group_uniform_py(odd_vals, bits=2)
        recon_w = [0.0] * 64
        for k in range(32):
            recon_w[2 * k] = even_q[k]
            recon_w[2 * k + 1] = odd_q[k]
        for i, aval in anchors.items():
            recon_w[i] = aval
        recon_tile = fwht64_inplace_py(recon_w)
        recon_flat[off : off + FWHT_TILE_DIM] = recon_tile

    recon_dst = [[pred[p][c] + recon_flat[p * 8 + c] for c in range(8)] for p in range(n)]
    total_bytes = num_tiles * PROCRUSTES_TILE_BYTES + PROCRUSTES_GAUGE_BYTES
    return recon_dst, total_bytes / max(1, n)


# ---------------------------------------------------------------------------
# Color jitter (B2: Randomized-Color Structure Conditioning from arXiv:2612.41443)
# ---------------------------------------------------------------------------
def jitter_rgb_hue_scale(rgb: Tuple[float, float, float], hue_shift: float, scale: float) -> Tuple[float, float, float]:
    r, g, b = max(0.0, rgb[0]), max(0.0, rgb[1]), max(0.0, rgb[2])
    mx = max(r, g, b, 1e-6)
    h, s, v = colorsys.rgb_to_hsv(r / mx, g / mx, b / mx)
    h = (h + hue_shift) % 1.0
    nr, ng, nb = colorsys.hsv_to_rgb(h, min(1.0, s), min(1.0, v))
    mag = mx * scale
    return (nr * mag, ng * mag, nb * mag)


# ---------------------------------------------------------------------------
# Synthetic Linear HDR G-Buffer + Text/Logo/Bracket & Landmark Masks
# ---------------------------------------------------------------------------
def _make_scene_frame_py(
    h: int,
    w: int,
    biome_name: str,
    seed: int,
    frame_idx: int,
    randomize_albedo: bool = False,
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """
    Generate ONE synthetic linear HDR G-buffer + high-SPP reference target pair.
    Includes:
      - > 1.0 sun/water specular highlights (exercises ARRI LogC4 encoding)
      - High-frequency signage/text & wall-bracket region (`text_mask`)
      - Proportional facial/character landmark anchor cluster (`landmark_mask`)
    """
    spec = BIOME_SPECS[biome_name]
    rgen = rng if rng is not None else random.Random(seed)
    phase = seed * 0.73 + frame_idx * 0.14
    sun_x = 0.55 + 0.18 * math.sin(seed * 1.31)
    sun_y = 0.62
    sun_z = 0.45 + 0.15 * math.cos(seed * 0.89)
    if randomize_albedo:
        az = rgen.uniform(0.0, 2.0 * math.pi)
        sun_x = 0.75 * math.cos(az)
        sun_z = 0.75 * math.sin(az)
        sun_y = rgen.uniform(0.4, 0.88)
    snorm = math.sqrt(sun_x * sun_x + sun_y * sun_y + sun_z * sun_z)
    sun_dir = (sun_x / snorm, sun_y / snorm, sun_z / snorm)

    hue_shift = rgen.uniform(0.0, 1.0) if randomize_albedo else 0.0
    alb_scale = rgen.uniform(0.5, 1.5) if randomize_albedo else 1.0
    sun_c = spec["sun_color"]
    sky_c = spec["sky_color"]
    g_alb = spec["ground_albedo"]
    f_alb = spec["foliage_albedo"]
    w_tint = spec["water_tint"]
    bounce = spec["bounce_warmth"]
    if randomize_albedo:
        g_alb = jitter_rgb_hue_scale(g_alb, hue_shift, alb_scale)
        f_alb = jitter_rgb_hue_scale(f_alb, hue_shift, alb_scale)
        w_tint = jitter_rgb_hue_scale(w_tint, hue_shift, alb_scale)

    shift_x = 0.04 * math.sin(frame_idx * 0.7 + seed * 0.3)
    shift_y = 0.02 * math.cos(frame_idx * 0.5 + seed * 0.2)

    gbuf = [[[0.0] * GBUFFER_CHANNELS for _ in range(w)] for _ in range(h)]
    target = [[[0.0] * 3 for _ in range(w)] for _ in range(h)]
    raw_hdr = [[[0.0] * 3 for _ in range(w)] for _ in range(h)]
    text_mask = [[0.0] * w for _ in range(h)]
    landmark_mask = [[0.0] * w for _ in range(h)]

    # Deterministic pixel-aligned synthetic signage / wall-bracket & landmark coords
    tx0, tx1 = max(1, w - max(3, w // 4)), w - 1
    ty0, ty1 = 1, min(h - 2, max(3, h // 4))
    lx0, lx1 = max(1, w // 2 - 1), min(w - 1, w // 2 + 2)
    ly0, ly1 = max(1, h // 3 - 1), min(h - 1, h // 3 + 2)

    for y in range(h):
        v = (y + 0.5) / h + shift_y
        for x in range(w):
            u = (x + 0.5) / w + shift_x
            water_line = 0.56 + 0.05 * math.sin(u * 6.0 + seed * 0.4)
            dx_f = u - (0.34 + 0.06 * math.sin(seed * 1.1))
            dy_f = v - (0.38 + 0.04 * math.cos(seed * 0.9))
            foliage_d = math.sqrt(dx_f * dx_f + dy_f * dy_f)
            is_water = v > water_line
            is_foliage = foliage_d < 0.20

            if is_foliage:
                nx = dx_f / 0.22
                ny = 0.55 - dy_f / 0.24
                nz = 0.65
                depth = 0.32 + 0.12 * foliage_d
                alb = f_alb
                rough, metal, mat_flag = 0.62, 0.0, 0.5
            elif is_water:
                ripple = math.sin(u * 26.0 + phase * 3.0) * math.cos(v * 22.0 - phase * 2.2)
                nx = 0.18 * ripple
                ny = 0.96
                nz = 0.14 * math.cos(u * 20.0 - phase * 2.5)
                depth = 0.45 + 0.40 * (v - water_line)
                alb = w_tint
                rough, metal, mat_flag = 0.08, 0.05, 1.0
            else:
                nx = 0.12 * math.sin(u * 11.0 + seed)
                ny = 0.98
                nz = 0.10 * math.cos(v * 9.0 + seed)
                depth = 0.42 + 0.35 * v
                alb = g_alb
                rough, metal, mat_flag = 0.78, 0.0, 0.0

            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            nx, ny, nz = nx / nlen, ny / nlen, nz / nlen
            ndotl = max(0.0, nx * sun_dir[0] + ny * sun_dir[1] + nz * sun_dir[2])
            hemi = 0.5 * (ny + 1.0)

            sx = u - (0.34 + 0.06 * math.sin(seed * 1.1)) - 0.12 * sun_dir[0]
            sy = v - (0.50 + 0.04 * math.cos(seed * 0.9)) - 0.08 * sun_dir[2]
            sd = math.sqrt(sx * sx + sy * sy)
            hard_vis = 0.18 if (not is_foliage and sd < 0.16) else 1.0
            soft_vis = max(0.18, min(1.0, (sd - 0.11) / 0.12)) if not is_foliage else 1.0

            edge_ao = 1.0 - 0.25 * math.exp(-((v - water_line) / 0.06) ** 2)
            wet_factor = 0.74 if (not is_water and not is_foliage and 0.0 < (water_line - v) < 0.08) else 1.0

            noise_s = 0.055 * (rgen.random() - 0.5)
            d_hdr = [
                max(0.0, alb[c] * (sun_c[c] * ndotl * hard_vis + sky_c[c] * hemi * 0.55) * (1.0 + noise_s))
                for c in range(3)
            ]
            s_gi = [
                max(0.0, alb[c] * (sky_c[c] * 0.24 + bounce[c] * 0.32 * (1.0 - 0.5 * hard_vis)))
                for c in range(3)
            ]
            raw = [d_hdr[c] + s_gi[c] for c in range(3)]

            # > 1.0 sun-glint highlight on water to exercise ARRI LogC4 snow/sun encoding
            glint = 0.0
            if is_water and (abs(u - 0.70) < 0.09 and abs(v - 0.76) < 0.08):
                glint = 3.2 * (0.5 + 0.5 * math.cos(u * 18.0 - phase))

            caustic = 0.0
            if is_water:
                cw = 0.5 + 0.5 * math.sin(u * 24.0 + v * 18.0 + phase * 2.0) * math.cos(u * 15.0 - v * 21.0 + phase)
                caustic = spec["caustic_strength"] * (cw ** 3) * 0.45
            sss = 0.0
            if is_foliage:
                backlight = max(0.0, -sun_dir[2] * 0.5 + (1.0 - ndotl) * 0.55)
                sss = spec["sss_strength"] * 0.36 * backlight

            t_hdr = [
                max(
                    0.0,
                    alb[c]
                    * wet_factor
                    * edge_ao
                    * (
                        sun_c[c] * ndotl * soft_vis
                        + sky_c[c] * (hemi * 0.62 + 0.22)
                        + bounce[c] * (0.48 + 0.28 * (1.0 - soft_vis))
                        + sss * sun_c[c]
                    )
                    + (caustic * (sun_c[c] * 0.6 + w_tint[c] * 0.8) if is_water else 0.0)
                    + glint * sun_c[c],
                )
                for c in range(3)
            ]
            raw = [raw[c] + glint * sun_c[c] for c in range(3)]

            # High-frequency signage / bracket stroke region (must NOT drift or blur!)
            if tx0 <= x < tx1 and ty0 <= y < ty1:
                text_mask[y][x] = 1.0
                stroke = 1.0 if ((x - tx0 + y - ty0) % 2 == 0) else 0.08
                raw = [stroke * 1.15, stroke * 1.15, stroke * 1.15]
                t_hdr = [raw[0], raw[1], raw[2]]
                d_hdr = [raw[0], raw[1], raw[2]]
                s_gi = [0.0, 0.0, 0.0]

            # Facial / character landmark proportion anchor patch
            if lx0 <= x < lx1 and ly0 <= y < ly1:
                landmark_mask[y][x] = 1.0
                is_anchor = (x == lx0 and y == ly0) or (x == lx1 - 1 and y == ly0) or (x == (lx0 + lx1) // 2 and y == ly1 - 1)
                if is_anchor:
                    raw = [0.92, 0.72, 0.58]
                    t_hdr = [0.96, 0.76, 0.61]
                    d_hdr = [0.76, 0.58, 0.46]
                    s_gi = [0.16, 0.14, 0.12]

            raw_hdr[y][x] = raw
            target[y][x] = t_hdr
            cell = gbuf[y][x]
            cell[0:3] = d_hdr
            cell[3:6] = s_gi
            cell[6:9] = list(alb)
            cell[9:12] = [nx, ny, nz]
            cell[12] = depth
            cell[13] = rough
            cell[14] = metal
            cell[15] = mat_flag

    return {
        "gbuf": gbuf,
        "raw_hdr": raw_hdr,
        "target_hdr": target,
        "text_mask": text_mask,
        "landmark_mask": landmark_mask,
        "biome": biome_name,
        "seed": seed,
        "frame_idx": frame_idx,
        "data_source": "synthetic_procedural_linear_hdr",
    }


def make_sequence_py(
    h: int,
    w: int,
    biome_name: str,
    seed: int,
    num_frames: int,
    randomize_albedo: bool = False,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed * 997 + (17 if randomize_albedo else 0))
    return [
        _make_scene_frame_py(h, w, biome_name, seed, t, randomize_albedo=randomize_albedo, rng=rng)
        for t in range(num_frames)
    ]


# ---------------------------------------------------------------------------
# Metrics: PSNR (log1p HDR), Sobel Edge IoU, Text/Logo Lock, Landmark Drift, Non-Finite
# ---------------------------------------------------------------------------
def luma_rgb(rgb: Sequence[float]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def non_finite_count_py(frames: Sequence[List[List[List[float]]]]) -> int:
    cnt = 0
    for img in frames:
        for row in img:
            for px in row:
                for v in px:
                    if not math.isfinite(v):
                        cnt += 1
    return cnt


def psnr_log_hdr_py(pred: List[List[List[float]]], target: List[List[List[float]]]) -> float:
    h, w = len(target), len(target[0])
    mse = 0.0
    max_val = 0.0
    for y in range(h):
        pr = pred[y]
        tr = target[y]
        for x in range(w):
            pp = pr[x]
            tp = tr[x]
            for c in range(3):
                pv = log1p_hdr(pp[c])
                tv = log1p_hdr(tp[c])
                d = pv - tv
                mse += d * d
                if tv > max_val:
                    max_val = tv
    mse /= max(1, h * w * 3)
    peak = max(1.5, max_val)
    if mse <= 1e-12:
        return 60.0
    return 20.0 * math.log10(peak / math.sqrt(mse))


def text_psnr_db_py(
    pred: List[List[List[float]]],
    target: List[List[List[float]]],
    text_mask: Optional[List[List[float]]],
) -> float:
    """PSNR strictly inside high-frequency text/logo/wall-bracket lock mask."""
    if text_mask is None:
        return 60.0
    h, w = len(target), len(target[0])
    mse = 0.0
    cnt = 0
    peak = 1.0
    for y in range(h):
        for x in range(w):
            if text_mask[y][x] > 0.5:
                for c in range(3):
                    pv = linear_to_logc4(pred[y][x][c])
                    tv = linear_to_logc4(target[y][x][c])
                    d = pv - tv
                    mse += d * d
                    peak = max(peak, abs(tv))
                    cnt += 1
    if cnt == 0:
        return 60.0
    mse /= cnt
    if mse <= 1e-12:
        return 60.0
    return 20.0 * math.log10(max(1.0, peak) / math.sqrt(mse))


def landmark_drift_py(
    pred: List[List[List[float]]],
    raw: List[List[List[float]]],
    landmark_mask: Optional[List[List[float]]],
) -> float:
    """
    Normalized luminance-centroid drift inside the facial/character landmark region.
    0.0 = exact identity/proportion lock (zero shifted eyes/nose/bracket geometry).
    """
    if landmark_mask is None:
        return 0.0
    h, w = len(raw), len(raw[0])
    wp_sum = wr_sum = 0.0
    px_c = py_c = rx_c = ry_c = 0.0
    for y in range(h):
        for x in range(w):
            if landmark_mask[y][x] > 0.5:
                lp = max(1e-5, luma_rgb(pred[y][x]))
                lr = max(1e-5, luma_rgb(raw[y][x]))
                wp_sum += lp
                wr_sum += lr
                px_c += x * lp
                py_c += y * lp
                rx_c += x * lr
                ry_c += y * lr
    if wp_sum <= 1e-8 or wr_sum <= 1e-8:
        return 0.0
    dx = (px_c / wp_sum) - (rx_c / wr_sum)
    dy = (py_c / wp_sum) - (ry_c / wr_sum)
    return math.sqrt(dx * dx + dy * dy) / max(1.0, math.sqrt(w * w + h * h))


def _sobel_mag_py(img: List[List[List[float]]]) -> List[List[float]]:
    h, w = len(img), len(img[0])
    lum = [[log1p_hdr(luma_rgb(img[y][x])) for x in range(w)] for y in range(h)]
    mag = [[0.0] * w for _ in range(h)]
    for y in range(1, h - 1):
        lm1, l0, lp1 = lum[y - 1], lum[y], lum[y + 1]
        mr = mag[y]
        for x in range(1, w - 1):
            gx = -lm1[x - 1] + lm1[x + 1] - 2.0 * l0[x - 1] + 2.0 * l0[x + 1] - lp1[x - 1] + lp1[x + 1]
            gy = -lm1[x - 1] - 2.0 * lm1[x] - lm1[x + 1] + lp1[x - 1] + 2.0 * lp1[x] + lp1[x + 1]
            mr[x] = math.sqrt(gx * gx + gy * gy)
    return mag


def edge_iou_py(pred: List[List[List[float]]], ref: List[List[List[float]]]) -> float:
    mp = _sobel_mag_py(pred)
    mr = _sobel_mag_py(ref)
    flat_r = sorted(v for row in mr for v in row)
    thresh = flat_r[int(0.75 * (len(flat_r) - 1))] if flat_r else 0.1
    thresh = max(thresh, 1e-4)
    inter = union = 0
    for y in range(len(mr)):
        mpr = mp[y]
        mrr = mr[y]
        for x in range(len(mrr)):
            bp = mpr[x] >= thresh
            br = mrr[x] >= thresh
            if bp and br:
                inter += 1
            if bp or br:
                union += 1
    return (inter / union) if union > 0 else 1.0


def edge_iou_drift_pct_py(
    pred: List[List[List[float]]],
    raw: List[List[List[float]]],
    target: List[List[List[float]]],
) -> Tuple[float, float, float]:
    iou_raw = edge_iou_py(raw, target)
    iou_pred = edge_iou_py(pred, target)
    drift_pct = max(0.0, iou_raw - iou_pred) * 100.0
    return iou_raw, iou_pred, drift_pct


def temporal_flicker_rms_py(frames: Sequence[List[List[List[float]]]]) -> float:
    if len(frames) < 2:
        return 0.0
    h, w = len(frames[0]), len(frames[0][0])
    total = 0.0
    cnt = 0
    for t in range(1, len(frames)):
        f0, f1 = frames[t - 1], frames[t]
        for y in range(h):
            r0, r1 = f0[y], f1[y]
            for x in range(w):
                p0, p1 = r0[x], r1[x]
                for c in range(3):
                    d = log1p_hdr(p1[c]) - log1p_hdr(p0[c])
                    total += d * d
                    cnt += 1
    return math.sqrt(total / max(1, cnt))


def _surprise_scores_py(
    raw_hdr: List[List[List[float]]],
    gbuf: List[List[List[float]]],
    prev_raw: Optional[List[List[List[float]]]] = None,
) -> List[List[float]]:
    h, w = len(raw_hdr), len(raw_hdr[0])
    edges = _sobel_mag_py(raw_hdr)
    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            mat_flag = gbuf[y][x][15]
            tdiff = 0.0
            if prev_raw is not None:
                tdiff = (
                    sum(abs(log1p_hdr(raw_hdr[y][x][c]) - log1p_hdr(prev_raw[y][x][c])) for c in range(3))
                    / 3.0
                )
            out[y][x] = edges[y][x] + 0.55 * tdiff + 0.40 * mat_flag
    return out


def surprise_mask_py(
    raw_hdr: List[List[List[float]]],
    gbuf: List[List[List[float]]],
    prev_raw: Optional[List[List[List[float]]]] = None,
    fraction: float = 0.15,
) -> List[List[bool]]:
    h, w = len(raw_hdr), len(raw_hdr[0])
    score_grid = _surprise_scores_py(raw_hdr, gbuf, prev_raw=prev_raw)
    scores = [(score_grid[y][x], y, x) for y in range(h) for x in range(w)]
    scores.sort(key=lambda t: t[0], reverse=True)
    k = max(1, int(round(len(scores) * fraction)))
    mask = [[False] * w for _ in range(h)]
    for _, y, x in scores[:k]:
        mask[y][x] = True
    return mask


def _separable_cosine_feather3x3_py(
    weights: List[List[float]],
    passes: int = 2,
) -> List[List[float]]:
    """Separable 3x3 cosine feather kernel [0.25, 0.5, 0.25] (zero boundary discontinuity)."""
    h, w = len(weights), len(weights[0])
    cur = [row[:] for row in weights]
    for _ in range(max(1, passes)):
        tmp = [[0.0] * w for _ in range(h)]
        for y in range(h):
            row = cur[y]
            dst = tmp[y]
            for x in range(w):
                xl = x - 1 if x > 0 else 0
                xr = x + 1 if x < w - 1 else w - 1
                dst[x] = 0.25 * row[xl] + 0.5 * row[x] + 0.25 * row[xr]
        nxt = [[0.0] * w for _ in range(h)]
        for y in range(h):
            yt = y - 1 if y > 0 else 0
            yb = y + 1 if y < h - 1 else h - 1
            rt, rc, rb = tmp[yt], tmp[y], tmp[yb]
            dst = nxt[y]
            for x in range(w):
                dst[x] = 0.25 * rt[x] + 0.5 * rc[x] + 0.25 * rb[x]
        cur = nxt
    return cur


def surprise_weights_py(
    raw_hdr: List[List[List[float]]],
    gbuf: List[List[List[float]]],
    prev_raw: Optional[List[List[List[float]]]] = None,
    fraction: float = 0.15,
    text_mask: Optional[List[List[float]]] = None,
    feather_passes: int = 3,
) -> List[List[float]]:
    """Smooth cosine-feathered confidence ramp w in [0, 1] replacing the hard binary top-15% mask.

    1. Maps surprise scores through a smooth half-cosine ramp centered at the top-`fraction` threshold.
    2. Applies a separable 3x3 cosine feather `[0.25, 0.5, 0.25]` (X then Y) so |dw/dx| is strictly
       bounded even across step-edge boundaries (fixing B5_sparse_seam).
    3. Zeroes locked text/UI pixels strictly (`w = 0.0`).
    """
    h, w = len(raw_hdr), len(raw_hdr[0])
    score_grid = _surprise_scores_py(raw_hdr, gbuf, prev_raw=prev_raw)
    flat = sorted((score_grid[y][x] for y in range(h) for x in range(w)), reverse=True)
    n = len(flat)
    k = max(1, min(n, int(round(n * fraction))))
    tau = flat[k - 1]
    lo_idx = min(n - 1, int(round(n * min(0.95, fraction * 2.5))))
    hi_idx = max(0, int(round(n * max(0.02, fraction * 0.5))))
    s_lo = flat[lo_idx]
    s_hi = flat[hi_idx]
    if s_hi <= s_lo + 1e-6:
        s_lo = tau - 0.15
        s_hi = tau + 0.15
    inv_span = 1.0 / max(s_hi - s_lo, 1e-6)
    ramp = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            t = max(0.0, min(1.0, (score_grid[y][x] - s_lo) * inv_span))
            ramp[y][x] = 0.5 - 0.5 * math.cos(math.pi * t)
    feathered = _separable_cosine_feather3x3_py(ramp, passes=feather_passes)
    for y in range(h):
        for x in range(w):
            val = max(0.0, min(1.0, feathered[y][x]))
            if text_mask is not None and text_mask[y][x] > 0.5:
                val = 0.0
            feathered[y][x] = val
    return feathered


def composite_sparse_py(
    raw_hdr: List[List[List[float]]],
    pred_hdr: List[List[List[float]]],
    weights: List[List[float]],
) -> List[List[List[float]]]:
    """Blend raw and predicted HDR via smooth confidence weights w in [0, 1]."""
    h, w = len(pred_hdr), len(pred_hdr[0])
    out = [[[0.0] * 3 for _ in range(w)] for _ in range(h)]
    for y in range(h):
        rr, pr, wr = raw_hdr[y], pred_hdr[y], weights[y]
        dst = out[y]
        for x in range(w):
            alpha = max(0.0, min(1.0, wr[x]))
            if alpha <= 0.0:
                dst[x] = [rr[x][0], rr[x][1], rr[x][2]]
            elif alpha >= 1.0:
                dst[x] = [pr[x][0], pr[x][1], pr[x][2]]
            else:
                r0, r1, r2 = rr[x]
                p0, p1, p2 = pr[x]
                dst[x] = [r0 + alpha * (p0 - r0), r1 + alpha * (p1 - r1), r2 + alpha * (p2 - r2)]
    return out


def seam_gradient_ratio_py(
    composite: List[List[List[float]]],
    full_pred: List[List[List[float]]],
    mask: List[List[bool]],
) -> Tuple[float, float]:
    h, w = len(composite), len(composite[0])
    bnd_comp = bnd_full = int_comp = 0.0
    bnd_n = int_n = 0
    for y in range(h):
        cr, fr, mr = composite[y], full_pred[y], mask[y]
        for x in range(w - 1):
            dc = abs(log1p_hdr(luma_rgb(cr[x + 1])) - log1p_hdr(luma_rgb(cr[x])))
            df = abs(log1p_hdr(luma_rgb(fr[x + 1])) - log1p_hdr(luma_rgb(fr[x])))
            if mr[x] != mr[x + 1]:
                bnd_comp += dc
                bnd_full += df
                bnd_n += 1
            else:
                int_comp += dc
                int_n += 1
    bc_mean = bnd_comp / max(1, bnd_n)
    bf_mean = bnd_full / max(1, bnd_n)
    ic_mean = int_comp / max(1, int_n)
    return bc_mean / max(bf_mean, 1e-5), bc_mean / max(ic_mean, 1e-5)


# ---------------------------------------------------------------------------
# B5: Learnable Scene-Linear Film-Optics Residual Head (Pure Python + 18 params)
# ---------------------------------------------------------------------------
def _box_blur3x3_rgb_py(img: List[List[List[float]]]) -> List[List[List[float]]]:
    h, w = len(img), len(img[0])
    out = [[[0.0] * 3 for _ in range(w)] for _ in range(h)]
    for y in range(h):
        y0, y1 = max(0, y - 1), min(h - 1, y + 1)
        for x in range(w):
            x0, x1 = max(0, x - 1), min(w - 1, x + 1)
            r = g = b = 0.0
            cnt = 0
            for yy in range(y0, y1 + 1):
                row = img[yy]
                for xx in range(x0, x1 + 1):
                    px = row[xx]
                    r += px[0]
                    g += px[1]
                    b += px[2]
                    cnt += 1
            inv = 1.0 / cnt
            out[y][x] = [r * inv, g * inv, b * inv]
    return out


class FilmOpticsHeadPy:
    """
    Tiny 18-parameter learnable Film-Optics Residual Head operating in
    scene-linear HDR <-> ARRI LogC4 space:
      1. Halation bloom above threshold (warm red-amber scatter)
      2. Subtle veiling glare (low-frequency highlight spread)
      3. Warm-key / cool-shadow 3x3 chromatic balance delta around I_3
      4. Highlight knee/shoulder roll-off in LogC4 domain
      5. Luminance-dependent subtle film grain (optional during eval)
    Strictly gated by adherence lambda in [0, 1] and (1 - text_mask) so text,
    logos, HUD brackets, and signage NEVER receive bloom or grain.
    """

    PARAM_COUNT = 18

    def __init__(self) -> None:
        self.halation_threshold: float = 1.2
        self.halation_rgb: List[float] = [0.032, 0.011, 0.003]
        self.glare_strength: float = 0.014
        # 3x3 chromatic balance residual around identity (warm key / subtle cool shadow feel)
        self.chroma_delta: List[float] = [
            0.02, 0.005, -0.005,
            0.002, 0.008, -0.003,
            -0.006, 0.002, 0.015,
        ]
        self.highlight_knee: float = 0.58  # LogC4 knee (approx 3.8 linear)
        self.highlight_shoulder: float = 0.25  # Gentle highlight compression factor
        self.grain_sigma: float = 0.0045
        self.grain_midtone: float = 0.34  # LogC4 midtone bell center

    def param_count(self) -> int:
        return self.PARAM_COUNT

    def named_tensors(self) -> List[Tuple[str, Tuple[int, ...], List[float]]]:
        return [
            ("film_optics.halation_threshold", (1,), [self.halation_threshold]),
            ("film_optics.halation_rgb", (3,), list(self.halation_rgb)),
            ("film_optics.glare_strength", (1,), [self.glare_strength]),
            ("film_optics.chroma_delta", (3, 3), list(self.chroma_delta)),
            ("film_optics.highlight_knee_shoulder", (2,), [self.highlight_knee, self.highlight_shoulder]),
            ("film_optics.grain_sigma_midtone", (2,), [self.grain_sigma, self.grain_midtone]),
        ]

    def apply_frame(
        self,
        hdr: List[List[List[float]]],
        text_mask: Optional[List[List[float]]] = None,
        lam: float = 1.0,
        apply_grain: bool = False,
        seed: int = 0,
    ) -> List[List[List[float]]]:
        lam_c = max(0.0, min(1.0, lam))
        if lam_c == 0.0:
            return [[px[:] for px in row] for row in hdr]
        h, w = len(hdr), len(hdr[0])
        thr = max(0.1, self.halation_threshold)
        bright = [
            [
                [max(0.0, px[c] - thr) for c in range(3)]
                for px in row
            ]
            for row in hdr
        ]
        halo = _box_blur3x3_rgb_py(bright)
        glare = _box_blur3x3_rgb_py(halo)
        rng = random.Random(seed) if apply_grain else None
        out = [[[0.0] * 3 for _ in range(w)] for _ in range(h)]
        cd = self.chroma_delta
        knee = max(0.2, min(0.95, self.highlight_knee))
        shoulder = max(0.0, min(0.9, self.highlight_shoulder))

        for y in range(h):
            for x in range(w):
                tm = text_mask[y][x] if text_mask is not None else 0.0
                eff_lam = lam_c * (1.0 - max(0.0, min(1.0, tm)))
                src = hdr[y][x]
                if eff_lam <= 1e-9:
                    out[y][x] = [max(0.0, min(F16_MAX_FINITE, src[c])) for c in range(3)]
                    continue
                hp = halo[y][x]
                gp = glare[y][x]
                h_lum = luma_rgb(hp)
                g_lum = luma_rgb(gp)
                # Halation (warm red/amber) + veiling glare in scene-linear space
                r0 = max(0.0, src[0] + eff_lam * (h_lum * self.halation_rgb[0] + g_lum * self.glare_strength))
                g0 = max(0.0, src[1] + eff_lam * (h_lum * self.halation_rgb[1] + g_lum * self.glare_strength))
                b0 = max(0.0, src[2] + eff_lam * (h_lum * self.halation_rgb[2] + g_lum * self.glare_strength))
                # Luminance-dependent warm-key / cool-shadow 3x3 balance delta
                lum_w = max(0.0, min(1.0, linear_to_logc4(luma_rgb((r0, g0, b0)))))
                m_w = eff_lam * (0.4 + 0.6 * lum_w)
                rr = r0 + m_w * (cd[0] * r0 + cd[1] * g0 + cd[2] * b0)
                gg = g0 + m_w * (cd[3] * r0 + cd[4] * g0 + cd[5] * b0)
                bb = b0 + m_w * (cd[6] * r0 + cd[7] * g0 + cd[8] * b0)
                # LogC4 highlight knee roll-off + optional luminance-dependent midtone grain
                res = [0.0, 0.0, 0.0]
                g_noise = 0.0
                if rng is not None and self.grain_sigma > 0.0:
                    bell = math.exp(-((lum_w - self.grain_midtone) / 0.22) ** 2)
                    g_noise = rng.gauss(0.0, self.grain_sigma * bell * eff_lam)
                for c, val in enumerate((rr, gg, bb)):
                    lc = linear_to_logc4(max(0.0, val))
                    if lc > knee:
                        excess = lc - knee
                        lc_roll = knee + excess / (1.0 + shoulder * excess * 4.0)
                        lc = lc + eff_lam * (lc_roll - lc)
                    lc = lc + g_noise
                    lin = logc4_to_linear(lc)
                    res[c] = clamp_f16(max(0.0, lin))
                out[y][x] = res
        return out


# ---------------------------------------------------------------------------
# B8: Offline Heavy-Teacher -> Tiny-Student Edge-Locked Residual Distillation
# ---------------------------------------------------------------------------
def compute_edge_locked_teacher_residual_py(
    raw_hdr: List[List[List[float]]],
    teacher_hdr: List[List[List[float]]],
    text_mask: Optional[List[List[float]]] = None,
    landmark_mask: Optional[List[List[float]]] = None,
    clamp_delta: float = TEACHER_CLAMP_DELTA_DEFAULT,
    edge_thresh: float = 0.14,
) -> Tuple[List[List[List[float]]], Dict[str, float]]:
    """
    Extract ONLY a low-frequency, clamped, edge- & text-locked lighting/SSS
    residual from an offline heavy teacher (reference_pt / video / diffusion).
    Strips high-frequency hallucinated geometry, brackets, or text warping.
    """
    h, w = len(raw_hdr), len(raw_hdr[0])
    diff_lc = [
        [
            [linear_to_logc4(teacher_hdr[y][x][c]) - linear_to_logc4(raw_hdr[y][x][c]) for c in range(3)]
            for x in range(w)
        ]
        for y in range(h)
    ]
    # Two-pass 3x3 low-pass filter keeps slow lighting/SSS bounce, drops crisp hallucinated strokes
    low_freq = _box_blur3x3_rgb_py(_box_blur3x3_rgb_py(diff_lc))
    edges = _sobel_mag_py(raw_hdr)
    locked = [[[0.0] * 3 for _ in range(w)] for _ in range(h)]
    max_abs = 0.0
    mean_abs = 0.0
    suppressed = 0
    text_leak = 0.0
    denom = max(1, h * w)
    inv_eth2 = 1.0 / max(edge_thresh * edge_thresh, 1e-8)

    for y in range(h):
        for x in range(w):
            tm = text_mask[y][x] if text_mask is not None else 0.0
            lm = landmark_mask[y][x] if landmark_mask is not None else 0.0
            em = edges[y][x]
            edge_w = math.exp(-(em * em) * inv_eth2)
            lock_w = max(0.0, 1.0 - max(tm, lm)) * edge_w
            if lock_w < 0.5:
                suppressed += 1
            for c in range(3):
                raw_d = low_freq[y][x][c]
                clamped = max(-clamp_delta, min(clamp_delta, raw_d))
                val = clamped * lock_w
                locked[y][x][c] = val
                av = abs(val)
                if av > max_abs:
                    max_abs = av
                mean_abs += av
                if tm > 0.5 and av > text_leak:
                    text_leak = av

    return locked, {
        "max_abs_delta": round(max_abs, 6),
        "mean_abs_residual": round(mean_abs / (denom * 3), 6),
        "edge_suppressed_fraction": round(suppressed / denom, 4),
        "text_leakage_max": text_leak,
        "clamp_delta": clamp_delta,
    }


def _eval_b8_teacher_hook_py(sample_frame: Dict[str, Any]) -> Dict[str, Any]:
    """
    Falsify B8's anti-hallucination guarantee on a synthetic teacher frame that
    attempts BOTH a valid warm low-frequency SSS bounce AND malicious high-frequency
    text/wall-bracket corruption. Must strip text/edge corruption while preserving SSS!
    """
    raw = sample_frame["raw_hdr"]
    h, w = len(raw), len(raw[0])
    tm = sample_frame.get("text_mask")
    if tm is None:
        tm = [[0.0] * w for _ in range(h)]
    lm = sample_frame.get("landmark_mask")
    if lm is None:
        lm = [[0.0] * w for _ in range(h)]
    corrupted_teacher = [[[0.0] * 3 for _ in range(w)] for _ in range(h)]
    for y in range(h):
        for x in range(w):
            # Valid warm low-frequency lighting/SSS boost + malicious text corruption + huge spike
            if tm[y][x] > 0.5:
                corrupted_teacher[y][x] = [raw[y][x][0] * 0.1 + 3.5, 0.0, 2.8]
            elif y == h // 2 and x == w // 2:
                corrupted_teacher[y][x] = [raw[y][x][0] + 15.0, raw[y][x][1] + 15.0, raw[y][x][2] + 15.0]
            else:
                corrupted_teacher[y][x] = [
                    raw[y][x][0] * 1.18 + 0.04,
                    raw[y][x][1] * 1.10 + 0.02,
                    raw[y][x][2] * 0.96,
                ]
    _, stats = compute_edge_locked_teacher_residual_py(
        raw, corrupted_teacher, text_mask=tm, landmark_mask=lm, clamp_delta=TEACHER_CLAMP_DELTA_DEFAULT
    )
    stats["mode"] = "synthetic_hallucination_rejection_test"
    stats["passed"] = (
        stats["text_leakage_max"] <= KILL_GATES["b8_max_teacher_text_leak"]
        and stats["max_abs_delta"] <= TEACHER_CLAMP_DELTA_DEFAULT + 1e-6
        and stats["mean_abs_residual"] > 0.0
    )
    return stats


# ---------------------------------------------------------------------------
# Pure-Python Reference PixSoma-Tiny (zero-dep smoke & mathematical verifier)
# ---------------------------------------------------------------------------
def _extract_features_py(
    frame: Dict[str, Any],
    prev_feat: Optional[List[List[List[float]]]],
    wgsl_v2: bool = False,
) -> List[List[List[float]]]:
    """Build 24ch streaming feature map: 16ch G-buffer + 8ch prev_feat.

    When `frame["gbuf_layout"] == "wgsl_fused_v2"`, channels are already pre-encoded
    in exact `WGSL_PIXSOMA_V2_FUSED_TINY::stem_eval_pixel` order:
      [0..3]=log1p(raw_rgb), [3..6]=normal.xyz, [6]=clamp(depth*0.01,0,1), [7]=rough,
      [8..11]=albedo.xyz, [11..13]=clamp(mot_xy*0.0625,-1,1), [13]=log1p(luma),
      [14]=is_sky, [15]=mat_flag.
    Never apply `log1p(clamp(min=0))` onto `normal.xyz` in channels 3..6 or double-log1p 0..3.
    """
    gbuf = frame["gbuf"]
    raw_hdr = frame.get("raw_hdr")
    pre_encoded_wgsl = frame.get("gbuf_layout") == "wgsl_fused_v2"
    h, w = len(gbuf), len(gbuf[0])
    feats = [[[0.0] * INPUT_CHANNELS for _ in range(w)] for _ in range(h)]
    for y in range(h):
        gr = gbuf[y]
        rr = raw_hdr[y] if raw_hdr is not None else None
        fr = feats[y]
        pr = prev_feat[y] if prev_feat is not None else None
        for x in range(w):
            src = gr[x]
            dst = fr[x]
            if pre_encoded_wgsl:
                for c in range(16):
                    dst[c] = src[c]
            elif wgsl_v2 and rr is not None:
                rx, ry, rz = max(0.0, rr[x][0]), max(0.0, rr[x][1]), max(0.0, rr[x][2])
                luma = max(0.0, 0.2126 * rx + 0.7152 * ry + 0.0722 * rz)
                dst[0] = math.log1p(rx)
                dst[1] = math.log1p(ry)
                dst[2] = math.log1p(rz)
                dst[3] = src[9]
                dst[4] = src[10]
                dst[5] = src[11]
                dst[6] = max(0.0, min(1.0, src[12]))
                dst[7] = max(0.0, min(1.0, src[13]))
                dst[8] = src[6]
                dst[9] = src[7]
                dst[10] = src[8]
                dst[11] = 0.0
                dst[12] = 0.0
                dst[13] = math.log1p(luma)
                dst[14] = 0.0
                dst[15] = src[15]
            else:
                for c in range(6):
                    dst[c] = math.log1p(src[c]) if src[c] > 0.0 else 0.0
                for c in range(6, 16):
                    dst[c] = src[c]
            if pr is not None:
                dst[16:24] = pr[x]
    return feats


def _analytic_pixsoma_param_count(
    c_in: int = 24,
    c_hid: int = 96,
    loop_k: int = 3,
    shared: bool = True,
    include_film_optics: bool = True,
) -> int:
    """Exact parameter count of the full PyTorch PixSoma-Cine architecture."""
    stem = c_in * c_hid + c_hid

    def ds_block(c: int) -> int:
        return (c * 9 + c) + (c * c + c) + (c * 9 + c) + (c * c + c) + (1 * 2 * c + 2 * c)

    pre_block = ds_block(c_hid)
    organ = ds_block(c_hid) * (1 if shared else loop_k)
    t_gate = (c_hid + TEMPORAL_CHANNELS) * (TEMPORAL_CHANNELS * 2) + (TEMPORAL_CHANNELS * 2)
    head = c_hid * 14 + 14
    optics = FilmOpticsHeadPy.PARAM_COUNT if include_film_optics else 0
    return stem + pre_block + organ + t_gate + head + optics


# ---------------------------------------------------------------------------
# PixSoma-Cine v2 Fused `var<workgroup>` `C_hid = 16` Exact Weight-Layout Contract
# Mirrors `crates/foreplay-render/src/rays_house/denoiser.rs::WGSL_PIXSOMA_V2_FUSED_TINY`
# ---------------------------------------------------------------------------
PIXSOMA_V2_HIDDEN_CH = 16
PIXSOMA_V2_INPUT_CH = 24
PIXSOMA_V2_TEMPORAL_CH = 8
PIXSOMA_V2_LOOP_K = 3
PIXSOMA_V2_PARAM_COUNT = 1368
PIXSOMA_V2_WEIGHT_BYTES = PIXSOMA_V2_PARAM_COUNT * 4  # 5,472 B (<f32> x 1368)
PIXSOMA_V2_FUSED_ARCH_SPEC: Dict[str, Any] = {
    "arch": "pixsoma_v2_fused_tiny_wgsl",
    "hidden_ch": PIXSOMA_V2_HIDDEN_CH,
    "input_ch": PIXSOMA_V2_INPUT_CH,
    "temporal_ch": PIXSOMA_V2_TEMPORAL_CH,
    "loop_k": PIXSOMA_V2_LOOP_K,
    "depthwise_blocks": 1,
    "pointwise_iterations": 3,
    "param_count": PIXSOMA_V2_PARAM_COUNT,
    "f32_bytes": PIXSOMA_V2_WEIGHT_BYTES,
    "layout_scalar_ranges": {
        "stem.weight": [0, 384],       # [16, 24] -> vec4 0..96
        "stem.bias": [384, 400],       # [16]     -> vec4 96..100
        "organ_dw.weight": [400, 544], # [9, 16]  -> vec4 100..136 (SoA tap-major)
        "organ_dw.bias": [544, 560],   # [16]     -> vec4 136..140
        "organ_pw.weight": [560, 816], # [16, 16] -> vec4 140..204
        "organ_pw.bias": [816, 832],   # [16]     -> vec4 204..208
        "film.gamma": [832, 848],      # [16]     -> vec4 208..212
        "film.beta": [848, 864],       # [16]     -> vec4 212..216
        "t_gate.weight": [864, 1248],  # [16, 24] -> vec4 216..312
        "t_gate.bias": [1248, 1264],   # [16]     -> vec4 312..316
        "head.weight": [1264, 1360],   # [6, 16]  -> vec4 316..340
        "head.bias_pad8": [1360, 1368],# [d_log.xyz, 0, l_rat.xyz, 0] -> vec4 340..342
    },
}


def _fast_sigmoid_scalar(v: float) -> float:
    return max(0.0, min(1.0, v * 0.25 + 0.5))


def _fast_silu_scalar(v: float) -> float:
    return v * _fast_sigmoid_scalar(v)


def _fast_tanh_scalar(v: float) -> float:
    x = max(-3.0, min(3.0, v))
    x2 = x * x
    return x * (27.0 + x2) / (27.0 + 9.0 * x2)


def _decode_residual_hdr_v2_scalar(
    raw_val: float, d_log: float, l_rat: float, lam: float
) -> float:
    """Exact mirror of WGSL_PIXSOMA_V2_FUSED_TINY step 8 (decode using lambda FIRST)."""
    raw_c = max(0.0, min(F16_MAX_FINITE, raw_val)) if math.isfinite(raw_val) else 0.0
    raw_log = math.log(1.0 + raw_c)
    blended_log = max(0.0, min(11.0, raw_log + lam * d_log))
    lin = math.exp(blended_log) - 1.0
    lr_c = max(-LOG_RATIO_CLAMP, min(LOG_RATIO_CLAMP, l_rat))
    ratio_lin = raw_c * math.exp(lam * lr_c)
    pred = 0.8 * lin + 0.2 * ratio_lin
    return max(0.0, min(F16_MAX_FINITE, pred)) if math.isfinite(pred) else 0.0


class PyPixSomaV2FusedTiny:
    """
    Exact pure-Python mirror of `WGSL_PIXSOMA_V2_FUSED_TINY` (`denoiser.rs`):
      - Stem:     [16, 24] + [16]            (fast_tanh)
      - Organ DW: [9, 16] SoA + [16]         (1 spatial 3x3 depthwise + fast_silu residual)
      - Organ PW: [16, 16] + [16]            (K=3 shared pointwise + FiLM gamma/beta)
      - T-Gate:   [16, 24] + [16]            (8-ch GRU-style temporal state update)
      - Head:     [6, 16] + [8] padded       ([d_log.xyz, 0.0, l_rat.xyz, 0.0])
    Exact flat weight count (when shared=True): 1,368 f32 scalars (5,472 B).
    """

    def __init__(
        self,
        shared: bool = True,
        seed: int = 42,
        enable_film_optics: bool = True,
    ) -> None:
        self.c_hid = PIXSOMA_V2_HIDDEN_CH
        self.loop_k = PIXSOMA_V2_LOOP_K
        self.shared = shared
        self.enable_film_optics = enable_film_optics
        rng = random.Random(seed)
        self.w_stem = [[rng.gauss(0.0, 0.06) for _ in range(INPUT_CHANNELS)] for _ in range(self.c_hid)]
        self.b_stem = [0.0] * self.c_hid
        # SoA [9][16] depthwise weights initialized near smooth residual-preserving identity.
        self.w_dw = [
            [0.50 if tap == 4 else (0.09 if tap in (1, 3, 5, 7) else 0.035) for _ in range(self.c_hid)]
            for tap in range(9)
        ]
        self.b_dw = [0.0] * self.c_hid
        n_pw = 1 if shared else self.loop_k
        self.w_pw = [
            [[rng.gauss(0.0, 0.05) for _ in range(self.c_hid)] for _ in range(self.c_hid)]
            for _ in range(n_pw)
        ]
        self.b_pw = [[0.0] * self.c_hid for _ in range(n_pw)]
        self.film_gamma = [rng.gauss(0.0, 0.10) for _ in range(self.c_hid)]
        self.film_beta = [rng.gauss(0.0, 0.10) for _ in range(self.c_hid)]
        self.w_tgate = [[rng.gauss(0.0, 0.05) for _ in range(INPUT_CHANNELS)] for _ in range(self.c_hid)]
        self.b_tgate = [0.0] * self.c_hid
        self.w_head = [[rng.gauss(0.0, 0.01) for _ in range(self.c_hid)] for _ in range(6)]
        self.b_head = [0.0] * 6
        self.film_optics = FilmOpticsHeadPy() if enable_film_optics else None

    def param_count(self) -> int:
        if self.shared:
            return PIXSOMA_V2_PARAM_COUNT
        return (
            384 + 16 + 144 + 16
            + len(self.w_pw) * (256 + 16)
            + 32 + 384 + 16 + 96 + 8
        )

    def flatten_v2_weights(self) -> List[float]:
        """Flatten parameters into the exact 1,368-scalar WGSL_PIXSOMA_V2_FUSED_TINY layout."""
        if not self.shared:
            raise ValueError("flatten_v2_weights requires shared=True (exact 1,368-scalar WGSL layout)")
        vals: List[float] = []
        vals.extend(v for r in self.w_stem for v in r)          # 0..384
        vals.extend(self.b_stem)                                # 384..400
        vals.extend(v for r in self.w_dw for v in r)            # 400..544
        vals.extend(self.b_dw)                                  # 544..560
        vals.extend(v for r in self.w_pw[0] for v in r)         # 560..816
        vals.extend(self.b_pw[0])                               # 816..832
        vals.extend(self.film_gamma)                            # 832..848
        vals.extend(self.film_beta)                             # 848..864
        vals.extend(v for r in self.w_tgate for v in r)         # 864..1248
        vals.extend(self.b_tgate)                               # 1248..1264
        vals.extend(v for r in self.w_head for v in r)          # 1264..1360
        vals.extend([self.b_head[0], self.b_head[1], self.b_head[2], 0.0])  # 1360..1364 (vec4[340])
        vals.extend([self.b_head[3], self.b_head[4], self.b_head[5], 0.0])  # 1364..1368 (vec4[341])
        if len(vals) != PIXSOMA_V2_PARAM_COUNT:
            raise ValueError(
                f"Expected exact {PIXSOMA_V2_PARAM_COUNT} scalars for WGSL_PIXSOMA_V2_FUSED_TINY, got {len(vals)}"
            )
        return vals

    def named_tensors(self) -> List[Tuple[str, Tuple[int, ...], List[float]]]:
        tensors: List[Tuple[str, Tuple[int, ...], List[float]]] = [
            ("stem.weight", (16, 24), [v for r in self.w_stem for v in r]),
            ("stem.bias", (16,), list(self.b_stem)),
            ("organ_dw.weight", (9, 16), [v for r in self.w_dw for v in r]),
            ("organ_dw.bias", (16,), list(self.b_dw)),
        ]
        if self.shared:
            tensors.append(("organ_pw.weight", (16, 16), [v for r in self.w_pw[0] for v in r]))
            tensors.append(("organ_pw.bias", (16,), list(self.b_pw[0])))
        else:
            for idx, (wp, bp) in enumerate(zip(self.w_pw, self.b_pw)):
                tensors.append((f"organ_pw_{idx}.weight", (16, 16), [v for r in wp for v in r]))
                tensors.append((f"organ_pw_{idx}.bias", (16,), list(bp)))
        tensors.extend([
            ("film.gamma", (16,), list(self.film_gamma)),
            ("film.beta", (16,), list(self.film_beta)),
            ("t_gate.weight", (16, 24), [v for r in self.w_tgate for v in r]),
            ("t_gate.bias", (16,), list(self.b_tgate)),
            ("head.weight", (6, 16), [v for r in self.w_head for v in r]),
            ("head.bias_pad8", (8,), [
                self.b_head[0], self.b_head[1], self.b_head[2], 0.0,
                self.b_head[3], self.b_head[4], self.b_head[5], 0.0,
            ]),
        ])
        return tensors

    def _encode_hidden(
        self, frame: Dict[str, Any], prev_feat: Optional[List[List[List[float]]]], lam: float = 1.0
    ) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
        feats = _extract_features_py(frame, prev_feat, wgsl_v2=True)
        h, w = len(feats), len(feats[0])
        ch = self.c_hid
        lam_u = max(0.0, min(1.0, float(lam)))

        # 1. Stem: fast_tanh(stem_w @ [f, t_prev] + stem_b)
        stem_h = [[[0.0] * ch for _ in range(w)] for _ in range(h)]
        for y in range(h):
            for x in range(w):
                fv = feats[y][x]
                dst = stem_h[y][x]
                for o in range(ch):
                    wr = self.w_stem[o]
                    acc = self.b_stem[o]
                    for i in range(INPUT_CHANNELS):
                        acc += wr[i] * fv[i]
                    dst[o] = _fast_tanh_scalar(acc)

        # 2. Single 3x3 depthwise convolution (SoA [tap][ch]) + fast_silu residual
        hid = [[[0.0] * ch for _ in range(w)] for _ in range(h)]
        for y in range(h):
            for x in range(w):
                hc = stem_h[y][x]
                d = list(self.b_dw)
                for dy in range(3):
                    ny = max(0, min(h - 1, y + dy - 1))
                    for dx in range(3):
                        nx = max(0, min(w - 1, x + dx - 1))
                        nb = stem_h[ny][nx]
                        wt = self.w_dw[dy * 3 + dx]
                        for c in range(ch):
                            d[c] += nb[c] * wt[c]
                hid[y][x] = [hc[c] + _fast_silu_scalar(d[c]) for c in range(ch)]

        # 3. K=3 shared pointwise iterations with FiLM modulation
        g = [1.0 + 0.25 * _fast_tanh_scalar(self.film_gamma[c] * lam_u) for c in range(ch)]
        b = [0.10 * _fast_tanh_scalar(self.film_beta[c] * lam_u) for c in range(ch)]
        for k in range(self.loop_k):
            bidx = 0 if self.shared else k
            wp = self.w_pw[bidx]
            bp = self.b_pw[bidx]
            for y in range(h):
                for x in range(w):
                    hc = hid[y][x]
                    nxt = [0.0] * ch
                    for o in range(ch):
                        wr = wp[o]
                        acc = bp[o]
                        for i in range(ch):
                            acc += wr[i] * hc[i]
                        nxt[o] = hc[o] + _fast_silu_scalar(g[o] * acc + b[o])
                    hid[y][x] = nxt

        # 4. 8-channel GRU-style temporal gate
        next_feat = [[[0.0] * TEMPORAL_CHANNELS for _ in range(w)] for _ in range(h)]
        for y in range(h):
            pr = prev_feat[y] if prev_feat is not None else None
            for x in range(w):
                hc = hid[y][x]
                pf = pr[x] if pr is not None else [0.0] * TEMPORAL_CHANNELS
                vec = hc + pf
                tg = [0.0] * ch
                for o in range(ch):
                    wr = self.w_tgate[o]
                    acc = self.b_tgate[o]
                    for i in range(INPUT_CHANNELS):
                        acc += wr[i] * vec[i]
                    tg[o] = acc
                nf = next_feat[y][x]
                for c in range(TEMPORAL_CHANNELS):
                    z = _fast_sigmoid_scalar(tg[c])
                    cand = _fast_tanh_scalar(tg[TEMPORAL_CHANNELS + c])
                    val = pf[c] + z * (cand - pf[c])
                    nf[c] = max(-1.0, min(1.0, val))
        return hid, next_feat

    def predict_frame(
        self,
        frame: Dict[str, Any],
        prev_feat: Optional[List[List[List[float]]]] = None,
        lam: float = 1.0,
        apply_film_optics: bool = False,
        apply_grain: bool = False,
    ) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
        hid, next_feat = self._encode_hidden(frame, prev_feat, lam=lam)
        raw = frame["raw_hdr"]
        text_mask = frame.get("text_mask")
        landmark_mask = frame.get("landmark_mask")
        h, w = len(raw), len(raw[0])
        pred = [[[0.0] * 3 for _ in range(w)] for _ in range(h)]
        lam_c = max(0.0, min(1.0, float(lam)))
        for y in range(h):
            for x in range(w):
                tm = text_mask[y][x] if text_mask is not None else 0.0
                lm = landmark_mask[y][x] if landmark_mask is not None else 0.0
                eff_lam = lam_c * (1.0 - max(0.0, min(1.0, tm))) * (1.0 - 0.85 * max(0.0, min(1.0, lm)))
                if eff_lam <= 1e-9:
                    pred[y][x] = [raw[y][x][0], raw[y][x][1], raw[y][x][2]]
                    if prev_feat is not None and tm > 0.5:
                        next_feat[y][x] = list(prev_feat[y][x])
                    continue
                hc = hid[y][x]
                out6 = [
                    self.b_head[o] + sum(self.w_head[o][j] * hc[j] for j in range(self.c_hid))
                    for o in range(6)
                ]
                pred[y][x] = [
                    _decode_residual_hdr_v2_scalar(raw[y][x][c], out6[c], out6[3 + c], eff_lam)
                    for c in range(3)
                ]
        if apply_film_optics and self.film_optics is not None:
            pred = self.film_optics.apply_frame(
                pred,
                text_mask=text_mask,
                lam=lam_c,
                apply_grain=apply_grain,
                seed=int(frame.get("seed", 0)) * 31 + int(frame.get("frame_idx", 0)),
            )
        return pred, next_feat

    def fit_head_ridge(
        self,
        sequences: Sequence[List[Dict[str, Any]]],
        reg: float = 1e-2,
        n_iters: int = 40,
        lr: float = 0.16,
    ) -> float:
        """Fast pure-Python momentum ridge fit on unmasked log1p(HDR) residuals."""
        xs: List[List[float]] = []
        ys: List[List[float]] = []
        for seq in sequences:
            prev_feat = None
            for frame in seq:
                hid, prev_feat = self._encode_hidden(frame, prev_feat, lam=1.0)
                raw = frame["raw_hdr"]
                tgt = frame["target_hdr"]
                tm = frame.get("text_mask")
                for y in range(len(raw)):
                    for x in range(len(raw[0])):
                        if tm is not None and tm[y][x] > 0.5:
                            continue
                        xs.append(hid[y][x])
                        ys.append([log1p_hdr(tgt[y][x][c]) - log1p_hdr(raw[y][x][c]) for c in range(3)])
        n = max(1, len(xs))
        inv_n = 2.0 / n
        ch = self.c_hid
        vw = [[0.0] * ch for _ in range(3)]
        vb = [0.0] * 3
        loss = 0.0
        for _ in range(n_iters):
            gw = [[0.0] * ch for _ in range(3)]
            gb = [0.0] * 3
            loss = 0.0
            for hv, yv in zip(xs, ys):
                for c in range(3):
                    p = self.b_head[c] + sum(self.w_head[c][j] * hv[j] for j in range(ch))
                    e = p - yv[c]
                    loss += e * e
                    g = e * inv_n
                    gb[c] += g
                    for j in range(ch):
                        gw[c][j] += g * hv[j]
            loss /= n
            for c in range(3):
                vb[c] = 0.85 * vb[c] - lr * gb[c]
                self.b_head[c] += vb[c]
                for j in range(ch):
                    grad = gw[c][j] + reg * self.w_head[c][j]
                    vw[c][j] = 0.85 * vw[c][j] - lr * grad
                    self.w_head[c][j] += vw[c][j]
        return loss


class PyPixSomaTiny:
    """
    Lightweight pure-Python PixSoma-Cine streaming decoder for dependency-free
    `--smoke` runs (< 5s). Implements the exact same residual physics contract:
      - 24ch G-buffer + 8ch temporal state + 3x3 halo context
      - Looped-Organ K=3 shared block vs unshared K=3
      - Live user adherence knob lambda in [0, 1]
      - Clamped color-balance ratio r in [0.5, 2.0]
      - Structural lock mask (text/logo/bracket passthrough -> zero warping)
      - Optional 18-param FilmOpticsHeadPy (LogC4 highlight knee, halation, 3x3 balance)
    """

    def __init__(
        self,
        c_hid: int = 16,
        loop_k: int = 3,
        shared: bool = True,
        seed: int = 42,
        enable_film_optics: bool = True,
    ) -> None:
        self.c_hid = c_hid
        self.loop_k = loop_k
        self.shared = shared
        self.enable_film_optics = enable_film_optics
        rng = random.Random(seed)
        scale = 0.08
        self.w_stem = [[rng.gauss(0.0, scale) for _ in range(INPUT_CHANNELS)] for _ in range(c_hid)]
        self.b_stem = [0.0] * c_hid
        n_blocks = 1 if shared else loop_k
        self.w_organ = [
            [[rng.gauss(0.0, scale) for _ in range(c_hid * 2)] for _ in range(c_hid)]
            for _ in range(n_blocks)
        ]
        self.b_organ = [[0.0] * c_hid for _ in range(n_blocks)]
        self.w_feat = [[rng.gauss(0.0, scale) for _ in range(c_hid)] for _ in range(TEMPORAL_CHANNELS)]
        self.w_head = [[rng.gauss(0.0, 0.01) for _ in range(c_hid)] for _ in range(6)]
        self.b_head = [0.0] * 6
        self.film_optics = FilmOpticsHeadPy() if enable_film_optics else None

    def param_count(self) -> int:
        cnt = self.c_hid * INPUT_CHANNELS + self.c_hid
        for wb, bb in zip(self.w_organ, self.b_organ):
            cnt += sum(len(r) for r in wb) + len(bb)
        cnt += sum(len(r) for r in self.w_feat)
        cnt += sum(len(r) for r in self.w_head) + len(self.b_head)
        if self.film_optics is not None:
            cnt += self.film_optics.param_count()
        return cnt

    def named_tensors(self) -> List[Tuple[str, Tuple[int, ...], List[float]]]:
        tensors: List[Tuple[str, Tuple[int, ...], List[float]]] = [
            ("stem.weight", (self.c_hid, INPUT_CHANNELS), [v for r in self.w_stem for v in r]),
            ("stem.bias", (self.c_hid,), list(self.b_stem)),
        ]
        for idx, (wb, bb) in enumerate(zip(self.w_organ, self.b_organ)):
            tensors.append((f"organ_{idx}.weight", (self.c_hid, self.c_hid * 2), [v for r in wb for v in r]))
            tensors.append((f"organ_{idx}.bias", (self.c_hid,), list(bb)))
        tensors.append(("temporal_proj.weight", (TEMPORAL_CHANNELS, self.c_hid), [v for r in self.w_feat for v in r]))
        tensors.append(("head.weight", (6, self.c_hid), [v for r in self.w_head for v in r]))
        tensors.append(("head.bias", (6,), list(self.b_head)))
        if self.film_optics is not None:
            tensors.extend(self.film_optics.named_tensors())
        return tensors

    def _encode_hidden(
        self, frame: Dict[str, Any], prev_feat: Optional[List[List[List[float]]]], lam: float = 1.0
    ) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
        feats = _extract_features_py(frame, prev_feat, wgsl_v2=False)
        h, w = len(feats), len(feats[0])
        ch = self.c_hid
        tanh = math.tanh
        w_stem = self.w_stem
        b_stem = self.b_stem
        hid = [[[0.0] * ch for _ in range(w)] for _ in range(h)]
        for y in range(h):
            fr = feats[y]
            hr = hid[y]
            for x in range(w):
                fvec = fr[x]
                dst = hr[x]
                for o in range(ch):
                    wr = w_stem[o]
                    acc = b_stem[o]
                    for i in range(INPUT_CHANNELS):
                        acc += wr[i] * fvec[i]
                    dst[o] = tanh(acc)

        scale_lam = 0.35 * lam
        for k in range(self.loop_k):
            bidx = 0 if self.shared else k
            wo = self.w_organ[bidx]
            bo = self.b_organ[bidx]
            nxt = [[[0.0] * ch for _ in range(w)] for _ in range(h)]
            for y in range(h):
                y0 = y - 1 if y > 0 else 0
                y1 = y + 1 if y < h - 1 else h - 1
                hr_y = hid[y]
                nr_y = nxt[y]
                for x in range(w):
                    x0 = x - 1 if x > 0 else 0
                    x1 = x + 1 if x < w - 1 else w - 1
                    hc = hr_y[x]
                    mean_nb = [0.0] * ch
                    cnt = 0
                    for yy in range(y0, y1 + 1):
                        row = hid[yy]
                        for xx in range(x0, x1 + 1):
                            nb = row[xx]
                            for c in range(ch):
                                mean_nb[c] += nb[c]
                            cnt += 1
                    inv = 1.0 / cnt
                    ctx = hc + [m * inv for m in mean_nb]
                    dst = nr_y[x]
                    for o in range(ch):
                        wr = wo[o]
                        acc = bo[o]
                        for i in range(ch * 2):
                            acc += wr[i] * ctx[i]
                        dst[o] = hc[o] + scale_lam * tanh(acc)
            hid = nxt

        next_feat = [[[0.0] * TEMPORAL_CHANNELS for _ in range(w)] for _ in range(h)]
        w_feat = self.w_feat
        for y in range(h):
            hr = hid[y]
            nfr = next_feat[y]
            pr = prev_feat[y] if prev_feat is not None else None
            for x in range(w):
                hc = hr[x]
                nf = nfr[x]
                pf = pr[x] if pr is not None else None
                for c in range(TEMPORAL_CHANNELS):
                    wc = w_feat[c]
                    acc = 0.0
                    for j in range(ch):
                        acc += wc[j] * hc[j]
                    val = tanh(acc)
                    nf[c] = (0.65 * pf[c] + 0.35 * val) if pf is not None else (0.35 * val)
        return hid, next_feat

    def predict_frame(
        self,
        frame: Dict[str, Any],
        prev_feat: Optional[List[List[List[float]]]] = None,
        lam: float = 1.0,
        apply_film_optics: bool = False,
        apply_grain: bool = False,
    ) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
        hid, next_feat = self._encode_hidden(frame, prev_feat, lam=lam)
        raw = frame["raw_hdr"]
        text_mask = frame.get("text_mask")
        landmark_mask = frame.get("landmark_mask")
        h, w = len(raw), len(raw[0])
        ch = self.c_hid
        pred = [[[0.0] * 3 for _ in range(w)] for _ in range(h)]
        lam_c = max(0.0, min(1.0, lam))
        wh = self.w_head
        bh = self.b_head
        for y in range(h):
            for x in range(w):
                tm = text_mask[y][x] if text_mask is not None else 0.0
                lm = landmark_mask[y][x] if landmark_mask is not None else 0.0
                # B4 structural lock: exact passthrough on signage/text/brackets, gentle damp on landmarks
                eff_lam = lam_c * (1.0 - max(0.0, min(1.0, tm))) * (1.0 - 0.85 * max(0.0, min(1.0, lm)))
                if eff_lam <= 1e-9:
                    pred[y][x] = [max(0.0, raw[y][x][c]) for c in range(3)]
                    continue
                hc = hid[y][x]
                out6 = [bh[o] + sum(wh[o][j] * hc[j] for j in range(ch)) for o in range(6)]
                for c in range(3):
                    raw_log = log1p_hdr(raw[y][x][c])
                    log_ratio = max(-LOG_RATIO_CLAMP, min(LOG_RATIO_CLAMP, out6[3 + c]))
                    ratio = math.exp(log_ratio)
                    blended_log = raw_log + eff_lam * out6[c]
                    lin = expm1_hdr(blended_log)
                    base = max(1e-4, raw[y][x][c])
                    if lin > 0.0:
                        est_r = max(0.5, min(2.0, lin / base)) if base > 0.05 else ratio
                        pred[y][x][c] = max(0.0, 0.75 * lin + 0.25 * (base * est_r))
        if apply_film_optics and self.film_optics is not None:
            pred = self.film_optics.apply_frame(
                pred,
                text_mask=text_mask,
                lam=lam_c,
                apply_grain=apply_grain,
                seed=int(frame.get("seed", 0)) * 31 + int(frame.get("frame_idx", 0)),
            )
        return pred, next_feat

    def fit_head_ridge(
        self,
        sequences: Sequence[List[Dict[str, Any]]],
        reg: float = 1e-2,
        n_iters: int = 40,
        lr: float = 0.16,
    ) -> float:
        """Fast pure-Python momentum ridge fit on unmasked log1p(HDR) residuals."""
        xs: List[List[float]] = []
        ys: List[List[float]] = []
        for seq in sequences:
            prev_feat = None
            for frame in seq:
                hid, prev_feat = self._encode_hidden(frame, prev_feat, lam=1.0)
                raw = frame["raw_hdr"]
                tgt = frame["target_hdr"]
                tm = frame.get("text_mask")
                for y in range(len(raw)):
                    for x in range(len(raw[0])):
                        if tm is not None and tm[y][x] > 0.5:
                            continue
                        xs.append(hid[y][x])
                        ys.append([log1p_hdr(tgt[y][x][c]) - log1p_hdr(raw[y][x][c]) for c in range(3)])
        n = max(1, len(xs))
        inv_n = 2.0 / n
        ch = self.c_hid
        vw = [[0.0] * ch for _ in range(3)]
        vb = [0.0] * 3
        wh = self.w_head
        bh = self.b_head
        loss = 0.0
        for _ in range(n_iters):
            gw0 = [0.0] * ch
            gw1 = [0.0] * ch
            gw2 = [0.0] * ch
            gb0 = gb1 = gb2 = 0.0
            loss = 0.0
            b0, b1, b2 = bh[0], bh[1], bh[2]
            w0, w1, w2 = wh[0], wh[1], wh[2]
            for hv, yv in zip(xs, ys):
                p0 = b0
                p1 = b1
                p2 = b2
                for j in range(ch):
                    hj = hv[j]
                    p0 += w0[j] * hj
                    p1 += w1[j] * hj
                    p2 += w2[j] * hj
                e0 = p0 - yv[0]
                e1 = p1 - yv[1]
                e2 = p2 - yv[2]
                loss += e0 * e0 + e1 * e1 + e2 * e2
                g0 = e0 * inv_n
                g1 = e1 * inv_n
                g2 = e2 * inv_n
                gb0 += g0
                gb1 += g1
                gb2 += g2
                for j in range(ch):
                    hj = hv[j]
                    gw0[j] += g0 * hj
                    gw1[j] += g1 * hj
                    gw2[j] += g2 * hj
            loss /= n
            for c, gb, gw in ((0, gb0, gw0), (1, gb1, gw1), (2, gb2, gw2)):
                vb[c] = 0.85 * vb[c] - lr * gb
                bh[c] += vb[c]
                vwc = vw[c]
                whc = wh[c]
                for j in range(ch):
                    grad = gw[j] + reg * whc[j]
                    vwc[j] = 0.85 * vwc[j] - lr * grad
                    whc[j] += vwc[j]
        return loss


# ---------------------------------------------------------------------------
# External .pt Frame Normalization (pure-Python, works with tensors/arrays)
# ---------------------------------------------------------------------------
def _normalize_to_nested_list(value: Any) -> Any:
    """Convert PyTorch tensors / numpy arrays (anything exposing .tolist()) to nested Python lists."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _normalize_external_frame(frame: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize an external .pt frame dict to nested Python lists with guaranteed [H][W] masks."""
    out = dict(frame)
    for key in ("gbuf", "raw_hdr", "target_hdr"):
        if key in out and out[key] is not None:
            out[key] = _normalize_to_nested_list(out[key])
    raw = out.get("raw_hdr") or out.get("target_hdr")
    h = len(raw) if raw is not None else 0
    w = len(raw[0]) if h > 0 else 0
    for mask_key in ("text_mask", "landmark_mask"):
        if out.get(mask_key) is None:
            out[mask_key] = [[0.0] * w for _ in range(h)]
        else:
            out[mask_key] = _normalize_to_nested_list(out[mask_key])
    return out


# ---------------------------------------------------------------------------
# PyTorch Full-Scale PixSoma-Cine (used automatically on Colab CUDA / CPU)
# ---------------------------------------------------------------------------
if HAS_TORCH:

    def linear_to_logc4_torch(e: "torch.Tensor") -> "torch.Tensor":
        """Vectorized official ARRI LogC4 encoding for PyTorch tensors."""
        lin_branch = (e - LOGC4_T) / LOGC4_S
        log_arg = (LOGC4_A * e + 64.0).clamp(min=1e-12)
        log_branch = ((torch.log2(log_arg) - 6.0) / 14.0) * LOGC4_B + LOGC4_C
        return torch.where(e < LOGC4_T, lin_branch, log_branch)

    def logc4_to_linear_torch(ep: "torch.Tensor") -> "torch.Tensor":
        """Vectorized official ARRI LogC4 decoding for PyTorch tensors."""
        lin_branch = ep * LOGC4_S + LOGC4_T
        exp_val = (14.0 * ((ep - LOGC4_C) / LOGC4_B) + 6.0).clamp(max=60.0)
        log_branch = (torch.pow(2.0, exp_val) - 64.0) / LOGC4_A
        return torch.where(ep < 0.0, lin_branch, log_branch)

    def aces_filmic_rolloff_torch(x: "torch.Tensor") -> "torch.Tensor":
        xc = x.clamp(min=0.0)
        return ((xc * (2.51 * xc + 0.03)) / (xc * (2.43 * xc + 0.59) + 0.14)).clamp(0.0, 1.0)

    def agx_rolloff_torch(x: "torch.Tensor") -> "torch.Tensor":
        xc = x.clamp(min=0.0)
        inset = torch.tensor(
            [
                [0.842479062253094, 0.0784335999999992, 0.0792237451477643],
                [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
                [0.0423756549057051, 0.0784336, 0.879142973793104],
            ],
            device=xc.device,
            dtype=xc.dtype,
        )
        outset = torch.tensor(
            [
                [1.19687900512017, -0.0980208811401368, -0.0990297440797205],
                [-0.0528968517574562, 1.15190312990417, -0.0989611768448433],
                [-0.0529716355144438, -0.0980434501171241, 1.15107367264116],
            ],
            device=xc.device,
            dtype=xc.dtype,
        )
        v = torch.einsum("ij,bjhw->bihw", inset, xc).clamp(min=1e-10)
        lv = ((torch.log2(v) - (-12.47393)) / (4.026069 - (-12.47393))).clamp(0.0, 1.0)
        lv2 = lv * lv
        lv4 = lv2 * lv2
        sig = (
            15.5 * lv4 * lv2
            - 40.14 * lv4 * lv
            + 31.96 * lv4
            - 6.868 * lv2 * lv
            + 0.4298 * lv2
            + 0.1191 * lv
            - 0.00232
        ).clamp(0.0, 1.0)
        return torch.einsum("ij,bjhw->bihw", outset, sig).clamp(0.0, 1.0)

    class FilmOpticsHeadTorch(nn.Module):
        """
        Differentiable 18-parameter Scene-Linear Film-Optics Residual Head:
          - Halation bloom threshold & warm RGB scatter
          - Subtle veiling glare
          - Warm-key / cool-shadow 3x3 chromatic balance delta
          - LogC4 highlight knee/shoulder roll-off
          - Optional luminance-dependent subtle grain
        Masked strictly OFF text_mask regions.
        """

        def __init__(self) -> None:
            super().__init__()
            self.halation_threshold = nn.Parameter(torch.tensor([1.2]))
            self.halation_rgb = nn.Parameter(torch.tensor([0.032, 0.011, 0.003]))
            self.glare_strength = nn.Parameter(torch.tensor([0.014]))
            self.chroma_delta = nn.Parameter(
                torch.tensor(
                    [
                        [0.02, 0.005, -0.005],
                        [0.002, 0.008, -0.003],
                        [-0.006, 0.002, 0.015],
                    ]
                )
            )
            self.highlight_knee_shoulder = nn.Parameter(torch.tensor([0.58, 0.25]))
            self.grain_sigma_midtone = nn.Parameter(torch.tensor([0.0045, 0.34]))

        def forward(
            self,
            hdr: "torch.Tensor",
            text_mask: Optional["torch.Tensor"] = None,
            lam: float = 1.0,
            apply_grain: bool = False,
        ) -> "torch.Tensor":
            lam_c = max(0.0, min(1.0, float(lam)))
            if lam_c <= 0.0:
                return hdr
            if text_mask is None:
                eff_lam = torch.full((hdr.shape[0], 1, hdr.shape[2], hdr.shape[3]), lam_c, device=hdr.device, dtype=hdr.dtype)
            else:
                eff_lam = lam_c * (1.0 - text_mask.clamp(0.0, 1.0))

            thr = F.softplus(self.halation_threshold).clamp(min=0.1)
            bright = F.relu(hdr - thr)
            halo = F.avg_pool2d(bright, 3, stride=1, padding=1)
            glare = F.avg_pool2d(halo, 3, stride=1, padding=1)
            h_lum = 0.2126 * halo[:, 0:1] + 0.7152 * halo[:, 1:2] + 0.0722 * halo[:, 2:3]
            g_lum = 0.2126 * glare[:, 0:1] + 0.7152 * glare[:, 1:2] + 0.0722 * glare[:, 2:3]
            h_tint = F.relu(self.halation_rgb).view(1, 3, 1, 1)
            g_str = F.relu(self.glare_strength).view(1, 1, 1, 1)
            lin = (hdr + eff_lam * (h_lum * h_tint + g_lum * g_str)).clamp(min=0.0)

            lum = 0.2126 * lin[:, 0:1] + 0.7152 * lin[:, 1:2] + 0.0722 * lin[:, 2:3]
            lum_w = linear_to_logc4_torch(lum).clamp(0.0, 1.0)
            m_w = eff_lam * (0.4 + 0.6 * lum_w)
            delta_rgb = torch.einsum("ij,bjhw->bihw", self.chroma_delta, lin)
            lin = (lin + m_w * delta_rgb).clamp(min=0.0)

            knee = self.highlight_knee_shoulder[0].clamp(0.2, 0.95)
            shoulder = self.highlight_knee_shoulder[1].clamp(0.0, 0.9)
            lc = linear_to_logc4_torch(lin)
            excess = F.relu(lc - knee)
            lc_roll = torch.where(lc > knee, knee + excess / (1.0 + shoulder * excess * 4.0), lc)
            lc = lc + eff_lam * (lc_roll - lc)
            if apply_grain:
                sigma = F.relu(self.grain_sigma_midtone[0]).clamp(max=0.03)
                mid = self.grain_sigma_midtone[1].clamp(0.1, 0.8)
                bell = torch.exp(-(((lum_w - mid) / 0.22) ** 2))
                lc = lc + torch.randn_like(lc) * sigma * bell * eff_lam
            return logc4_to_linear_torch(lc).clamp(min=0.0, max=F16_MAX_FINITE)

    class DepthwiseSeparableBlock(nn.Module):
        """Compact 2D depthwise-separable conv block with FiLM adherence conditioning."""

        def __init__(self, channels: int) -> None:
            super().__init__()
            self.dw1 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
            self.pw1 = nn.Conv2d(channels, channels, 1)
            self.dw2 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
            self.pw2 = nn.Conv2d(channels, channels, 1)
            self.film = nn.Linear(1, channels * 2)
            self.act = nn.SiLU(inplace=True)

        def forward(self, x: "torch.Tensor", lam: "torch.Tensor") -> "torch.Tensor":
            h = self.act(self.pw1(self.dw1(x)))
            h = self.pw2(self.dw2(h))
            gb = self.film(lam).view(-1, 2, x.shape[1], 1, 1)
            gamma = 1.0 + 0.25 * torch.tanh(gb[:, 0])
            beta = 0.1 * torch.tanh(gb[:, 1])
            return x + self.act(gamma * h + beta)

    class PixSomaTinyTorch(nn.Module):
        """
        VAE-Free 2D Feature-Coupled Streaming Residual Decoder + 18-param FilmOpticsHead.
        Inputs:  gbuf_feat [B, 16, H, W], raw_hdr [B, 3, H, W], prev_feat [B, 8, H, W]
        Outputs: (pred_hdr [B, 3, H, W], next_feat [B, 8, H, W], delta_log [B, 3, H, W])
        """

        def __init__(
            self,
            c_in: int = INPUT_CHANNELS,
            c_hid: int = 96,
            loop_k: int = 3,
            shared_organ: bool = True,
            enable_film_optics: bool = True,
        ) -> None:
            super().__init__()
            self.c_hid = c_hid
            self.loop_k = loop_k
            self.shared_organ = shared_organ
            self.stem = nn.Conv2d(c_in, c_hid, 1)
            self.pre_block = DepthwiseSeparableBlock(c_hid)
            if shared_organ:
                self.organ = nn.ModuleList([DepthwiseSeparableBlock(c_hid)])
            else:
                self.organ = nn.ModuleList([DepthwiseSeparableBlock(c_hid) for _ in range(loop_k)])
            self.temporal_gate = nn.Conv2d(c_hid + TEMPORAL_CHANNELS, TEMPORAL_CHANNELS * 2, 1)
            self.head = nn.Conv2d(c_hid, 6, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            self.film_optics = FilmOpticsHeadTorch() if enable_film_optics else None

        def forward(
            self,
            gbuf_feat: "torch.Tensor",
            raw_hdr: "torch.Tensor",
            prev_feat: "torch.Tensor",
            lam: float = 1.0,
            text_mask: Optional["torch.Tensor"] = None,
            landmark_mask: Optional["torch.Tensor"] = None,
            apply_film_optics: bool = False,
            apply_grain: bool = False,
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            bsz = gbuf_feat.shape[0]
            lam_t = torch.full((bsz, 1), float(lam), device=gbuf_feat.device, dtype=gbuf_feat.dtype)
            x = torch.cat([gbuf_feat, prev_feat], dim=1)
            h = F.silu(self.stem(x))
            h = self.pre_block(h, lam_t)
            for k in range(self.loop_k):
                blk = self.organ[0] if self.shared_organ else self.organ[k]
                h = blk(h, lam_t)

            tg = self.temporal_gate(torch.cat([h, prev_feat], dim=1))
            z_gate, cand = torch.chunk(tg, 2, dim=1)
            z = torch.sigmoid(z_gate)
            next_feat = (1.0 - z) * prev_feat + z * torch.tanh(cand)

            out6 = self.head(h)
            delta_log = out6[:, :3]
            log_ratio = out6[:, 3:].clamp(-LOG_RATIO_CLAMP, LOG_RATIO_CLAMP)
            # B4 structural lock mask suppresses residual drift on signage/text & landmarks
            eff_lam = float(lam)
            if text_mask is not None:
                eff_lam_map = eff_lam * (1.0 - text_mask.clamp(0.0, 1.0))
            else:
                eff_lam_map = torch.full_like(raw_hdr[:, 0:1], eff_lam)
            if landmark_mask is not None:
                eff_lam_map = eff_lam_map * (1.0 - 0.85 * landmark_mask.clamp(0.0, 1.0))

            raw_log = torch.log1p(raw_hdr.clamp(min=0.0))
            blended_log = (raw_log + eff_lam_map * delta_log).clamp(min=0.0, max=11.0)
            lin = torch.expm1(blended_log)
            ratio_lin = raw_hdr.clamp(min=0.0) * torch.exp(eff_lam_map * log_ratio)
            pred_hdr = (0.8 * lin + 0.2 * ratio_lin).clamp(min=0.0, max=F16_MAX_FINITE)
            if apply_film_optics and self.film_optics is not None:
                pred_hdr = self.film_optics(pred_hdr, text_mask=text_mask, lam=lam, apply_grain=apply_grain)
            return pred_hdr, next_feat, delta_log

    class PixSomaV2FusedTinyTorch(nn.Module):
        """
        Exact PyTorch mirror of `WGSL_PIXSOMA_V2_FUSED_TINY` (`denoiser.rs`):
        1 stem + 1 3x3 depthwise + K=3 shared pointwise + FiLM + 8-ch temporal gate + 6-ch head.
        Exact flattened layout (when shared_organ=True): 1,368 f32 scalars (5,472 B).
        """

        def __init__(
            self,
            shared_organ: bool = True,
            enable_film_optics: bool = False,
        ) -> None:
            super().__init__()
            self.c_hid = PIXSOMA_V2_HIDDEN_CH
            self.loop_k = PIXSOMA_V2_LOOP_K
            self.shared_organ = shared_organ
            self.stem = nn.Conv2d(INPUT_CHANNELS, self.c_hid, 1)
            self.organ_dw = nn.Conv2d(
                self.c_hid, self.c_hid, 3, padding=1, padding_mode="replicate", groups=self.c_hid
            )
            if shared_organ:
                self.organ_pw = nn.ModuleList([nn.Conv2d(self.c_hid, self.c_hid, 1)])
            else:
                self.organ_pw = nn.ModuleList(
                    [nn.Conv2d(self.c_hid, self.c_hid, 1) for _ in range(self.loop_k)]
                )
            self.film_gamma = nn.Parameter(torch.zeros(self.c_hid))
            self.film_beta = nn.Parameter(torch.zeros(self.c_hid))
            self.temporal_gate = nn.Conv2d(self.c_hid + TEMPORAL_CHANNELS, TEMPORAL_CHANNELS * 2, 1)
            self.head = nn.Conv2d(self.c_hid, 6, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            self.film_optics = FilmOpticsHeadTorch() if enable_film_optics else None

        @staticmethod
        def _fast_sigmoid(v: "torch.Tensor") -> "torch.Tensor":
            return (v * 0.25 + 0.5).clamp(0.0, 1.0)

        @classmethod
        def _fast_silu(cls, v: "torch.Tensor") -> "torch.Tensor":
            return v * cls._fast_sigmoid(v)

        @staticmethod
        def _fast_tanh(v: "torch.Tensor") -> "torch.Tensor":
            x = v.clamp(-3.0, 3.0)
            x2 = x * x
            return x * (27.0 + x2) / (27.0 + 9.0 * x2)

        def flatten_v2_weights(self) -> List[float]:
            if not self.shared_organ:
                raise ValueError("flatten_v2_weights requires shared_organ=True (exact 1,368-scalar layout)")
            # organ_dw weight in PyTorch is [16, 1, 3, 3]; WGSL expects SoA [9, 16] (tap-major).
            dw_soa = self.organ_dw.weight.detach().cpu().squeeze(1).reshape(self.c_hid, 9).transpose(0, 1)
            hb = self.head.bias.detach().cpu().reshape(6).tolist()
            vals: List[float] = []
            vals.extend(self.stem.weight.detach().cpu().reshape(-1).tolist())         # 0..384
            vals.extend(self.stem.bias.detach().cpu().reshape(-1).tolist())           # 384..400
            vals.extend(dw_soa.reshape(-1).tolist())                                  # 400..544
            vals.extend(self.organ_dw.bias.detach().cpu().reshape(-1).tolist())       # 544..560
            vals.extend(self.organ_pw[0].weight.detach().cpu().reshape(-1).tolist())  # 560..816
            vals.extend(self.organ_pw[0].bias.detach().cpu().reshape(-1).tolist())    # 816..832
            vals.extend(self.film_gamma.detach().cpu().reshape(-1).tolist())          # 832..848
            vals.extend(self.film_beta.detach().cpu().reshape(-1).tolist())           # 848..864
            vals.extend(self.temporal_gate.weight.detach().cpu().reshape(-1).tolist())# 864..1248
            vals.extend(self.temporal_gate.bias.detach().cpu().reshape(-1).tolist())  # 1248..1264
            vals.extend(self.head.weight.detach().cpu().reshape(-1).tolist())         # 1264..1360
            vals.extend([hb[0], hb[1], hb[2], 0.0, hb[3], hb[4], hb[5], 0.0])         # 1360..1368
            if len(vals) != PIXSOMA_V2_PARAM_COUNT:
                raise ValueError(
                    f"Expected exact {PIXSOMA_V2_PARAM_COUNT} scalars for WGSL_PIXSOMA_V2_FUSED_TINY, got {len(vals)}"
                )
            return vals

        def forward(
            self,
            gbuf_feat: "torch.Tensor",
            raw_hdr: "torch.Tensor",
            prev_feat: "torch.Tensor",
            lam: float = 1.0,
            text_mask: Optional["torch.Tensor"] = None,
            landmark_mask: Optional["torch.Tensor"] = None,
            apply_film_optics: bool = False,
            apply_grain: bool = False,
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            lam_u = max(0.0, min(1.0, float(lam)))
            x = torch.cat([gbuf_feat, prev_feat], dim=1)
            h_stem = self._fast_tanh(self.stem(x))
            h = h_stem + self._fast_silu(self.organ_dw(h_stem))
            g = (1.0 + 0.25 * self._fast_tanh(self.film_gamma * lam_u)).view(1, self.c_hid, 1, 1)
            b = (0.10 * self._fast_tanh(self.film_beta * lam_u)).view(1, self.c_hid, 1, 1)
            for k in range(self.loop_k):
                blk = self.organ_pw[0] if self.shared_organ else self.organ_pw[k]
                h = h + self._fast_silu(g * blk(h) + b)

            tg = self.temporal_gate(torch.cat([h, prev_feat], dim=1))
            z_gate, cand = torch.chunk(tg, 2, dim=1)
            z = self._fast_sigmoid(z_gate)
            next_feat = ((1.0 - z) * prev_feat + z * self._fast_tanh(cand)).clamp(-1.0, 1.0)

            out6 = self.head(h)
            delta_log = out6[:, :3]
            log_ratio = out6[:, 3:].clamp(-LOG_RATIO_CLAMP, LOG_RATIO_CLAMP)
            eff_lam = lam_u
            if text_mask is not None:
                eff_lam_map = eff_lam * (1.0 - text_mask.clamp(0.0, 1.0))
            else:
                eff_lam_map = torch.full_like(raw_hdr[:, 0:1], eff_lam)
            if landmark_mask is not None:
                eff_lam_map = eff_lam_map * (1.0 - 0.85 * landmark_mask.clamp(0.0, 1.0))

            raw_c = raw_hdr.clamp(min=0.0, max=F16_MAX_FINITE)
            raw_log = torch.log1p(raw_c)
            blended_log = (raw_log + eff_lam_map * delta_log).clamp(min=0.0, max=11.0)
            lin = torch.expm1(blended_log)
            ratio_lin = raw_c * torch.exp(eff_lam_map * log_ratio)
            pred_hdr = (0.8 * lin + 0.2 * ratio_lin).clamp(min=0.0, max=F16_MAX_FINITE)
            if apply_film_optics and self.film_optics is not None:
                pred_hdr = self.film_optics(pred_hdr, text_mask=text_mask, lam=lam_u, apply_grain=apply_grain)
            return pred_hdr, next_feat, delta_log

    def ep_sigreg_loss(z: "torch.Tensor", num_slices: int = 16) -> "torch.Tensor":
        """Epps-Pulley Sketched Isotropic Gaussian Regularizer (anti-collapse)."""
        flat = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
        if flat.shape[0] > 512:
            idx = torch.randint(0, flat.shape[0], (512,), device=flat.device)
            flat = flat[idx]
        c = flat.shape[1]
        dirs = F.normalize(torch.randn(c, num_slices, device=flat.device, dtype=flat.dtype), dim=0)
        proj = flat @ dirs
        knots = torch.linspace(-3.0, 3.0, 17, device=flat.device, dtype=flat.dtype).view(-1, 1, 1)
        tp = knots * proj.unsqueeze(0)
        cf_re = torch.cos(tp).mean(dim=1)
        cf_im = torch.sin(tp).mean(dim=1)
        target_cf = torch.exp(-0.5 * (knots.squeeze(-1) ** 2))
        diff2 = (cf_re - target_cf) ** 2 + cf_im ** 2
        return (diff2 * target_cf).mean()

    def ssim_loss_approx(pred: "torch.Tensor", tgt: "torch.Tensor") -> "torch.Tensor":
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        mu_p = F.avg_pool2d(pred, 3, stride=1, padding=1)
        mu_t = F.avg_pool2d(tgt, 3, stride=1, padding=1)
        var_p = (F.avg_pool2d(pred * pred, 3, stride=1, padding=1) - mu_p * mu_p).clamp(min=0.0)
        var_t = (F.avg_pool2d(tgt * tgt, 3, stride=1, padding=1) - mu_t * mu_t).clamp(min=0.0)
        cov = F.avg_pool2d(pred * tgt, 3, stride=1, padding=1) - mu_p * mu_t
        ssim_map = ((2 * mu_p * mu_t + c1) * (2 * cov + c2)) / ((mu_p ** 2 + mu_t ** 2 + c1) * (var_p + var_t + c2))
        return (1.0 - ssim_map).clamp(min=0.0).mean()

    _SOBEL_KERNEL_CACHE: Dict[Tuple[str, Any], Tuple["torch.Tensor", "torch.Tensor"]] = {}

    def _get_sobel_kernels(device: Any, dtype: Any) -> Tuple["torch.Tensor", "torch.Tensor"]:
        key = (str(device), dtype)
        pair = _SOBEL_KERNEL_CACHE.get(key)
        if pair is None:
            kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device, dtype=dtype).view(1, 1, 3, 3)
            ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=device, dtype=dtype).view(1, 1, 3, 3)
            pair = (kx, ky)
            _SOBEL_KERNEL_CACHE[key] = pair
        return pair

    def sobel_edge_lock_loss(pred_log: "torch.Tensor", tgt_log: "torch.Tensor") -> "torch.Tensor":
        kx, ky = _get_sobel_kernels(pred_log.device, pred_log.dtype)
        lp = 0.2126 * pred_log[:, 0:1] + 0.7152 * pred_log[:, 1:2] + 0.0722 * pred_log[:, 2:3]
        lt = 0.2126 * tgt_log[:, 0:1] + 0.7152 * tgt_log[:, 1:2] + 0.0722 * tgt_log[:, 2:3]
        gp = torch.sqrt(F.conv2d(lp, kx, padding=1) ** 2 + F.conv2d(lp, ky, padding=1) ** 2 + 1e-8)
        gt = torch.sqrt(F.conv2d(lt, kx, padding=1) ** 2 + F.conv2d(lt, ky, padding=1) ** 2 + 1e-8)
        return F.l1_loss(gp, gt)

    def text_region_lock_loss(
        pred_hdr: "torch.Tensor",
        raw_hdr: "torch.Tensor",
        text_mask: Optional["torch.Tensor"],
    ) -> "torch.Tensor":
        """B4: Strictly penalize high-frequency signage/logo/bracket drift against raw geometry."""
        if text_mask is None:
            return torch.tensor(0.0, device=pred_hdr.device, dtype=pred_hdr.dtype)
        m = text_mask.clamp(0.0, 1.0)
        denom = m.sum().clamp(min=1.0)
        diff = (linear_to_logc4_torch(pred_hdr) - linear_to_logc4_torch(raw_hdr)).abs()
        return (diff * m).sum() / (denom * 3.0)

    def landmark_identity_lock_loss(
        pred_hdr: "torch.Tensor",
        raw_hdr: "torch.Tensor",
        landmark_mask: Optional["torch.Tensor"],
    ) -> "torch.Tensor":
        """B4: Preserve facial/character landmark edge proportions against warping."""
        if landmark_mask is None:
            return torch.tensor(0.0, device=pred_hdr.device, dtype=pred_hdr.dtype)
        m = landmark_mask.clamp(0.0, 1.0)
        denom = m.sum().clamp(min=1.0)
        pred_l = 0.2126 * pred_hdr[:, 0:1] + 0.7152 * pred_hdr[:, 1:2] + 0.0722 * pred_hdr[:, 2:3]
        raw_l = 0.2126 * raw_hdr[:, 0:1] + 0.7152 * raw_hdr[:, 1:2] + 0.0722 * raw_hdr[:, 2:3]
        return ((linear_to_logc4_torch(pred_l) - linear_to_logc4_torch(raw_l)).abs() * m).sum() / denom

    def compute_edge_locked_teacher_residual_torch(
        raw_hdr: "torch.Tensor",
        teacher_hdr: "torch.Tensor",
        text_mask: Optional["torch.Tensor"] = None,
        landmark_mask: Optional["torch.Tensor"] = None,
        clamp_delta: float = TEACHER_CLAMP_DELTA_DEFAULT,
        edge_thresh: float = 0.14,
    ) -> "torch.Tensor":
        """B8: Low-frequency, clamped, edge- & text-locked teacher residual in LogC4 space."""
        diff_lc = linear_to_logc4_torch(teacher_hdr) - linear_to_logc4_torch(raw_hdr)
        low = F.avg_pool2d(F.avg_pool2d(diff_lc, 3, stride=1, padding=1), 3, stride=1, padding=1)
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=raw_hdr.device, dtype=raw_hdr.dtype).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=raw_hdr.device, dtype=raw_hdr.dtype).view(1, 1, 3, 3)
        rl = 0.2126 * raw_hdr[:, 0:1] + 0.7152 * raw_hdr[:, 1:2] + 0.0722 * raw_hdr[:, 2:3]
        em = torch.sqrt(F.conv2d(torch.log1p(rl.clamp(min=0.0)), kx, padding=1) ** 2 + F.conv2d(torch.log1p(rl.clamp(min=0.0)), ky, padding=1) ** 2 + 1e-8)
        lock_w = torch.exp(-(em * em) / max(edge_thresh * edge_thresh, 1e-8))
        if text_mask is not None:
            lock_w = lock_w * (1.0 - text_mask.clamp(0.0, 1.0))
        if landmark_mask is not None:
            lock_w = lock_w * (1.0 - landmark_mask.clamp(0.0, 1.0))
        return low.clamp(-clamp_delta, clamp_delta) * lock_w

    def _frame_to_tensors(
        frame: Dict[str, Any], device: Any, arch: str = "full"
    ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        g_t = torch.tensor(frame["gbuf"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)
        r_t = torch.tensor(frame["raw_hdr"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)
        t_t = torch.tensor(frame["target_hdr"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)
        pre_encoded_wgsl = frame.get("gbuf_layout") == "wgsl_fused_v2"
        if pre_encoded_wgsl:
            # Already in exact WGSL_PIXSOMA_V2_FUSED_TINY::stem_eval_pixel 16-ch layout:
            # [0..3]=log1p(raw_rgb), [3..6]=normal.xyz, [6]=depth*0.01, [7]=rough,
            # [8..11]=albedo.xyz, [11..13]=mot*0.0625, [13]=log1p(luma), [14]=is_sky, [15]=mat_flag.
            pass
        elif arch == "fused-tiny":
            # Remap legacy synthetic G-buffer into exact 16-ch WGSL_PIXSOMA_V2_FUSED_TINY layout
            # without clobbering signed normal.xyz in channels 3..6.
            raw_c = r_t.clamp(min=0.0, max=F16_MAX_FINITE)
            luma = (0.2126 * raw_c[:, 0:1] + 0.7152 * raw_c[:, 1:2] + 0.0722 * raw_c[:, 2:3]).clamp(min=0.0)
            wgsl_g = torch.zeros_like(g_t)
            wgsl_g[:, 0:3] = torch.log1p(raw_c)
            wgsl_g[:, 3:6] = g_t[:, 9:12]
            wgsl_g[:, 6:7] = g_t[:, 12:13].clamp(0.0, 1.0)
            wgsl_g[:, 7:8] = g_t[:, 13:14].clamp(0.0, 1.0)
            wgsl_g[:, 8:11] = g_t[:, 6:9]
            wgsl_g[:, 13:14] = torch.log1p(luma)
            wgsl_g[:, 15:16] = g_t[:, 15:16]
            g_t = wgsl_g
        else:
            g_t[:, 0:6] = torch.log1p(g_t[:, 0:6].clamp(min=0.0))
        tm = None
        if frame.get("text_mask") is not None:
            tm = torch.tensor(frame["text_mask"], dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
        lm = None
        if frame.get("landmark_mask") is not None:
            lm = torch.tensor(frame["landmark_mask"], dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
        return g_t, r_t, t_t, tm, lm

    def _load_external_data_dir(
        data_dir: Path, max_samples: int = 2000, dataset_key: str = "fp-engine-hdr"
    ) -> List[List[Dict[str, Any]]]:
        """
        Loader hook for CC0 / open-license datasets (DATASET_CATALOG) and self-exported
        Foreplay `reference_pt` / `powder` / `emerald_beach` / `persona_portrait` linear HDR pairs.
        Expects `.pt` files containing dicts (or lists of dicts for sequences) with keys:
          gbuf [H,W,16], raw_hdr [H,W,3], target_hdr [H,W,3], biome (str),
          optional text_mask [H,W], optional landmark_mask [H,W].
        Tensors are normalized to nested Python lists and missing masks default to zeros.
        """
        meta = DATASET_CATALOG.get(dataset_key, DATASET_CATALOG["fp-engine-hdr"])
        print(f"[DATA HOOK] dataset={dataset_key} | source={meta['source']} | license={meta['license']}")
        files = sorted(data_dir.glob("*.pt"))[:max_samples]
        if not files:
            raise FileNotFoundError(
                f"No .pt linear HDR dataset files found in {data_dir} (dataset={dataset_key}, "
                f"format={meta['format']}). Convert OpenEXR/LogC4 pairs from {meta['url']} or drop "
                "fp-engine reference_pt .pt dumps there, or omit --data-dir to run synthetic benchmark."
            )
        seqs: List[List[Dict[str, Any]]] = []
        for fpath in files:
            item = torch.load(fpath, map_location="cpu")
            raw_seq = item if isinstance(item, list) else [item]
            seqs.append([_normalize_external_frame(fr) for fr in raw_seq])
        return seqs

    def _load_teacher_dir(teacher_dir: Path, max_samples: int = 2000) -> List["torch.Tensor"]:
        """Load optional offline heavy-teacher linear HDR target frames (.pt) for B8 distillation."""
        files = sorted(teacher_dir.glob("*.pt"))[:max_samples]
        if not files:
            raise FileNotFoundError(
                f"No teacher .pt linear HDR files found in {teacher_dir}. "
                "Export offline reference_pt / video-diffusion teacher frames as [H,W,3] linear HDR .pt tensors."
            )
        out: List["torch.Tensor"] = []
        for fpath in files:
            item = torch.load(fpath, map_location="cpu")
            if isinstance(item, dict) and "target_hdr" in item:
                out.append(torch.tensor(item["target_hdr"], dtype=torch.float32))
            elif isinstance(item, torch.Tensor):
                out.append(item.float())
            else:
                out.append(torch.tensor(item, dtype=torch.float32))
        return out

    def _tensor_to_hwc_list(t: "torch.Tensor") -> List[List[List[float]]]:
        return t.squeeze(0).detach().cpu().permute(1, 2, 0).tolist()

    def _synthesize_zero_bias_active_noise_torch(
        tgt: "torch.Tensor",
        noise_scale: float,
    ) -> "torch.Tensor":
        """On-the-fly zero-bias active-pixel-only heteroscedastic noise (exact 0.0 on black)."""
        clean = tgt.clamp(min=0.0, max=F16_MAX_FINITE)
        active = clean > 1e-9
        sigma = float(noise_scale) * torch.sqrt(clean.clamp(min=0.01))
        eps = torch.randn_like(clean) * sigma
        eps = torch.where(active, eps, torch.zeros_like(eps))
        active_f = active.to(clean.dtype)
        active_cnt = active_f.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        eps_mean = eps.sum(dim=(2, 3), keepdim=True) / active_cnt
        noisy = (clean + eps - eps_mean).clamp(min=0.0)
        noisy = torch.where(active, noisy, torch.zeros_like(noisy))
        tgt_sum = (clean * active_f).sum(dim=(2, 3), keepdim=True)
        raw_sum = (noisy * active_f).sum(dim=(2, 3), keepdim=True)
        scale = torch.where(
            (tgt_sum > 1e-9) & (raw_sum > 1e-9),
            tgt_sum / raw_sum.clamp(min=1e-9),
            torch.ones_like(tgt_sum),
        )
        out = torch.where(active, noisy * scale, torch.zeros_like(noisy))
        return out.clamp(min=0.0, max=F16_MAX_FINITE)

    def _build_wgsl_gbuf_torch(raw_hdr: "torch.Tensor") -> "torch.Tensor":
        """Vectorized PyTorch mirror of WGSL_PIXSOMA_V2_FUSED_TINY::stem_eval_pixel 16-ch G-buffer."""
        raw_c = raw_hdr.clamp(min=0.0, max=F16_MAX_FINITE)
        luma = (0.2126 * raw_c[:, 0:1] + 0.7152 * raw_c[:, 1:2] + 0.0722 * raw_c[:, 2:3]).clamp(min=0.0)
        log_luma = torch.log1p(luma)
        # Central interior / one-sided border finite differences matching np.gradient
        gx = torch.zeros_like(log_luma)
        if log_luma.shape[3] > 1:
            gx[:, :, :, 0] = log_luma[:, :, :, 1] - log_luma[:, :, :, 0]
            gx[:, :, :, -1] = log_luma[:, :, :, -1] - log_luma[:, :, :, -2]
            if log_luma.shape[3] > 2:
                gx[:, :, :, 1:-1] = 0.5 * (log_luma[:, :, :, 2:] - log_luma[:, :, :, :-2])
        gy = torch.zeros_like(log_luma)
        if log_luma.shape[2] > 1:
            gy[:, :, 0, :] = log_luma[:, :, 1, :] - log_luma[:, :, 0, :]
            gy[:, :, -1, :] = log_luma[:, :, -1, :] - log_luma[:, :, -2, :]
            if log_luma.shape[2] > 2:
                gy[:, :, 1:-1, :] = 0.5 * (log_luma[:, :, 2:, :] - log_luma[:, :, :-2, :])
        nz = torch.ones_like(log_luma)
        nlen = torch.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
        depth_m = (100.0 / (1.0 + luma)).clamp(min=0.5, max=100.0)
        depth_norm = (depth_m * 0.01).clamp(min=0.0, max=1.0)
        rough = torch.full_like(log_luma, 8.0 / 15.0)
        albedo = (raw_c / luma.clamp(min=0.05)).clamp(min=0.0, max=2.0)
        zeros = torch.zeros_like(log_luma)
        return torch.cat(
            [
                torch.log1p(raw_c),          # 0..3
                -gx / nlen,                  # 3
                -gy / nlen,                  # 4
                nz / nlen,                   # 5
                depth_norm,                  # 6
                rough,                       # 7
                albedo,                      # 8..11
                zeros,                       # 11 (mot.x)
                zeros,                       # 12 (mot.y)
                log_luma,                    # 13
                zeros,                       # 14 (is_sky)
                zeros,                       # 15 (mat_flag)
            ],
            dim=1,
        )

    def _build_neutral_gray_batch_torch(
        levels: Sequence[float],
        size: int,
        device: Any,
        arch: str,
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Build clean uniform neutral-gray patches matching denoiser.rs ZERO_BIAS_NEUTRAL_GAIN."""
        raws = [
            torch.full((1, 3, size, size), float(lv), dtype=torch.float32, device=device)
            for lv in levels
        ]
        r_batch = torch.cat(raws, dim=0)
        if arch == "fused-tiny":
            g_batch = _build_wgsl_gbuf_torch(r_batch)
            # Match denoiser.rs neutral-gray patch albedo=[1,1,1] exactly (even for level < 0.05)
            g_batch[:, 8:11] = 1.0
        else:
            g_batch = torch.zeros((len(levels), GBUFFER_CHANNELS, size, size), dtype=torch.float32, device=device)
            g_batch[:, 0:3] = torch.log1p(r_batch * 0.85)
            g_batch[:, 3:6] = torch.log1p(r_batch * 0.15)
            g_batch[:, 6:9] = 1.0
            g_batch[:, 11:12] = 1.0
            g_batch[:, 12:13] = 0.5
            g_batch[:, 13:14] = 8.0 / 15.0
        return g_batch, r_batch

    def eval_neutral_gray_gain_torch(
        model: "nn.Module",
        device: Any,
        arch: str,
        levels: Sequence[float] = (0.18, 0.50, 1.00),
    ) -> Dict[str, Any]:
        """Measure neutral-gray exposure gain on uniform patches matching denoiser.rs."""
        model.eval()
        g_b, r_b = _build_neutral_gray_batch_torch(levels, 32, device, arch)
        prev_f = torch.zeros((len(levels), TEMPORAL_CHANNELS, 32, 32), dtype=torch.float32, device=device)
        with torch.no_grad():
            pred_b, _, _ = model(g_b, r_b, prev_f, lam=1.0, apply_film_optics=(model.film_optics is not None))
        per_level: Dict[str, float] = {}
        gains: List[float] = []
        for idx, lv in enumerate(levels):
            mean_out = float(pred_b[idx].mean().detach().cpu().item())
            gain = mean_out / max(float(lv), 1e-8)
            per_level[f"{lv:.2f}"] = round(gain, 5)
            gains.append(gain)
        min_g = min(gains) if gains else 1.0
        max_g = max(gains) if gains else 1.0
        return {
            "per_level": per_level,
            "min_gain": round(min_g, 5),
            "max_gain": round(max_g, 5),
            "in_range_097_103": bool(0.97 <= min_g and max_g <= 1.03),
        }

    def _rebuild_wgsl_gbuf_torch(raw_hdr: "torch.Tensor") -> "torch.Tensor":
        """Vectorized PyTorch mirror of WGSL_PIXSOMA_V2_FUSED_TINY 16-ch G-buffer for image-derived EXRs."""
        raw_c = raw_hdr.clamp(min=0.0, max=F16_MAX_FINITE)
        luma = (0.2126 * raw_c[:, 0:1] + 0.7152 * raw_c[:, 1:2] + 0.0722 * raw_c[:, 2:3]).clamp(min=0.0)
        log_luma = torch.log1p(luma)
        gx = torch.zeros_like(log_luma)
        if log_luma.shape[3] > 1:
            gx[:, :, :, 0] = log_luma[:, :, :, 1] - log_luma[:, :, :, 0]
            gx[:, :, :, -1] = log_luma[:, :, :, -1] - log_luma[:, :, :, -2]
            if log_luma.shape[3] > 2:
                gx[:, :, :, 1:-1] = 0.5 * (log_luma[:, :, :, 2:] - log_luma[:, :, :, :-2])
        gy = torch.zeros_like(log_luma)
        if log_luma.shape[2] > 1:
            gy[:, :, 0, :] = log_luma[:, :, 1, :] - log_luma[:, :, 0, :]
            gy[:, :, -1, :] = log_luma[:, :, -1, :] - log_luma[:, :, -2, :]
            if log_luma.shape[2] > 2:
                gy[:, :, 1:-1, :] = 0.5 * (log_luma[:, :, 2:, :] - log_luma[:, :, :-2, :])
        nz = torch.ones_like(log_luma)
        nlen = torch.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
        depth_m = (100.0 / (1.0 + luma)).clamp(min=0.5, max=100.0)
        depth_norm = (depth_m * 0.01).clamp(min=0.0, max=1.0)
        rough = torch.full_like(log_luma, 8.0 / 15.0)
        albedo = (raw_c / luma.clamp(min=0.05)).clamp(min=0.0, max=2.0)
        zeros = torch.zeros_like(log_luma)
        return torch.cat(
            [
                torch.log1p(raw_c),
                -gx / nlen,
                -gy / nlen,
                nz / nlen,
                depth_norm,
                rough,
                albedo,
                zeros,
                zeros,
                log_luma,
                zeros,
                zeros,
            ],
            dim=1,
        )

    def charbonnier_log1p_loss(
        pred_log: "torch.Tensor", tgt_log: "torch.Tensor", eps: float = 1e-3
    ) -> "torch.Tensor":
        diff = pred_log - tgt_log
        return torch.sqrt(diff * diff + eps * eps).mean()

    def train_torch_model(
        model: PixSomaTinyTorch,
        train_seqs: List[List[Dict[str, Any]]],
        epochs: int,
        lr: float,
        device: Any,
        use_amp: bool = False,
        batch_size: int = 1,
        teacher_frames: Optional[List["torch.Tensor"]] = None,
        teacher_weight: float = 0.25,
        arch: str = "full",
        log_mse_weight: float = 0.5,
        l1_weight: float = 1.0,
        charbonnier_weight: float = 0.0,
        charbonnier_eps: float = 1e-3,
        psnr_loss_weight: float = 0.0,
        ssim_weight: float = 0.2,
        sobel_weight: float = 0.1,
        sigreg_weight: float = 0.05,
        temp_weight: float = 0.1,
        gray_anchor_weight: float = 0.25,
        dynamic_noise_scale: float = 0.0,
        rebuild_gbuf_on_renoise: bool = False,
        swa_frac: float = 0.0,
        crop_size: int = 0,
        random_flip: bool = False,
        bptt: bool = False,
        seed: int = 42,
    ) -> float:
        model.to(device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        # Never run FP16 AMP on tiny 1,368-param fused-tiny (prevents gradient underflow on T4);
        # protect full C_hid=128 AMP with GradScaler("cuda").
        amp_enabled = bool(use_amp and device.type == "cuda" and arch != "fused-tiny")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if device.type == "cuda" else None
        cached_seqs = []
        init_t_cursor = 0
        for seq in train_seqs:
            seq_t = []
            for frame in seq:
                g_t, r_t, t_t, tm, lm = _frame_to_tensors(frame, device, arch=arch)
                if tm is not None and not bool((tm > 0.0).any().item()):
                    tm = None
                if lm is not None and not bool((lm > 0.0).any().item()):
                    lm = None
                tf_t: Optional["torch.Tensor"] = None
                if teacher_frames:
                    tf_i = teacher_frames[init_t_cursor % len(teacher_frames)].to(device)
                    init_t_cursor += 1
                    if tf_i.ndim == 3:
                        tf_i = tf_i.permute(2, 0, 1).unsqueeze(0)
                    if (
                        tf_i.ndim == 4
                        and tf_i.shape[0] == 1
                        and tf_i.shape[1] == t_t.shape[1]
                        and tf_i.shape[2:] == t_t.shape[2:]
                    ):
                        tf_t = tf_i
                seq_t.append((g_t, r_t, t_t, tm, lm, tf_t))
            cached_seqs.append(seq_t)
        gray_g: Optional[torch.Tensor] = None
        gray_r: Optional[torch.Tensor] = None
        gray_tgt_log: Optional[torch.Tensor] = None
        if gray_anchor_weight > 0.0:
            gray_g, gray_r = _build_neutral_gray_batch_torch((0.05, 0.18, 0.50, 1.00, 2.00), 16, device, arch)
            gray_tgt_log = torch.log1p(gray_r)
        last_loss_t = torch.tensor(0.0, device=device)
        eff_bs = max(1, int(batch_size))
        seq_indices = list(range(len(cached_seqs)))
        ac_ctx = torch.amp.autocast("cuda", enabled=True) if amp_enabled else contextlib.nullcontext()

        def _prep_seq_frames(
            seq_tensors: List[
                Tuple[
                    "torch.Tensor",
                    "torch.Tensor",
                    "torch.Tensor",
                    Optional["torch.Tensor"],
                    Optional["torch.Tensor"],
                    Optional["torch.Tensor"],
                ]
            ],
            ep_rng: random.Random,
        ) -> Tuple[
            List[
                Tuple[
                    "torch.Tensor",
                    "torch.Tensor",
                    "torch.Tensor",
                    Optional["torch.Tensor"],
                    Optional["torch.Tensor"],
                    Optional["torch.Tensor"],
                ]
            ],
            int,
            int,
        ]:
            g0 = seq_tensors[0][0]
            fh, fw = int(g0.shape[2]), int(g0.shape[3])
            if crop_size > 0 and (crop_size < fh or crop_size < fw):
                ch = min(int(crop_size), fh)
                cw = min(int(crop_size), fw)
                y0 = ep_rng.randint(0, fh - ch)
                x0 = ep_rng.randint(0, fw - cw)
            else:
                ch, cw, y0, x0 = fh, fw, 0, 0
            do_hflip = bool(random_flip and ep_rng.random() < 0.5)
            do_vflip = bool(random_flip and ep_rng.random() < 0.5)
            flip_dims: List[int] = []
            if do_vflip:
                flip_dims.append(2)
            if do_hflip:
                flip_dims.append(3)
            out_frames = []
            for g_orig, r_orig, t_orig, tm_orig, lm_orig, tf_orig in seq_tensors:
                if ch != fh or cw != fw:
                    g_t = g_orig[:, :, y0 : y0 + ch, x0 : x0 + cw]
                    r_t = r_orig[:, :, y0 : y0 + ch, x0 : x0 + cw]
                    t_t = t_orig[:, :, y0 : y0 + ch, x0 : x0 + cw]
                    tm = tm_orig[:, :, y0 : y0 + ch, x0 : x0 + cw] if tm_orig is not None else None
                    lm = lm_orig[:, :, y0 : y0 + ch, x0 : x0 + cw] if lm_orig is not None else None
                    tf = tf_orig[:, :, y0 : y0 + ch, x0 : x0 + cw] if tf_orig is not None else None
                else:
                    g_t, r_t, t_t, tm, lm, tf = g_orig, r_orig, t_orig, tm_orig, lm_orig, tf_orig
                if flip_dims:
                    g_t = torch.flip(g_t, dims=flip_dims)
                    r_t = torch.flip(r_t, dims=flip_dims)
                    t_t = torch.flip(t_t, dims=flip_dims)
                    if tm is not None:
                        tm = torch.flip(tm, dims=flip_dims)
                    if lm is not None:
                        lm = torch.flip(lm, dims=flip_dims)
                    if tf is not None:
                        tf = torch.flip(tf, dims=flip_dims)
                    if arch == "fused-tiny":
                        g_t = g_t.clone()
                        if do_hflip:
                            g_t[:, 3:4] = -g_t[:, 3:4]
                            g_t[:, 11:12] = -g_t[:, 11:12]
                        if do_vflip:
                            g_t[:, 4:5] = -g_t[:, 4:5]
                            g_t[:, 12:13] = -g_t[:, 12:13]
                    else:
                        g_t = g_t.clone()
                        if do_hflip:
                            g_t[:, 9:10] = -g_t[:, 9:10]
                        if do_vflip:
                            g_t[:, 10:11] = -g_t[:, 10:11]
                out_frames.append((g_t, r_t, t_t, tm, lm, tf))
            return out_frames, ch, cw

        def _seq_batch_loss(
            batched_frames: List[
                Tuple[
                    "torch.Tensor",
                    "torch.Tensor",
                    "torch.Tensor",
                    Optional["torch.Tensor"],
                    Optional["torch.Tensor"],
                    Optional["torch.Tensor"],
                ]
            ],
        ) -> "torch.Tensor":
            bsz = batched_frames[0][0].shape[0]
            ch, cw = batched_frames[0][0].shape[2], batched_frames[0][0].shape[3]
            prev_feat = torch.zeros(bsz, TEMPORAL_CHANNELS, ch, cw, device=device)
            prev_pred_log: Optional[torch.Tensor] = None
            seq_loss = torch.tensor(0.0, device=device)
            for g_t, r_t, t_t, tm, lm, tf in batched_frames:
                if dynamic_noise_scale > 0.0:
                    r_t = _synthesize_zero_bias_active_noise_torch(t_t, dynamic_noise_scale)
                    if arch == "fused-tiny":
                        if rebuild_gbuf_on_renoise:
                            g_t = _rebuild_wgsl_gbuf_torch(r_t)
                        else:
                            raw_c = r_t.clamp(min=0.0, max=F16_MAX_FINITE)
                            luma = (
                                0.2126 * raw_c[:, 0:1]
                                + 0.7152 * raw_c[:, 1:2]
                                + 0.0722 * raw_c[:, 2:3]
                            ).clamp(min=0.0)
                            g_t = g_t.clone()
                            g_t[:, 0:3] = torch.log1p(raw_c)
                            g_t[:, 13:14] = torch.log1p(luma)
                    else:
                        g_t = g_t.clone()
                        g_t[:, 0:3] = torch.log1p(r_t * 0.85)
                        g_t[:, 3:6] = torch.log1p(r_t * 0.15)
                pred_hdr, next_feat, _ = model(
                    g_t,
                    r_t,
                    prev_feat,
                    lam=1.0,
                    text_mask=tm,
                    landmark_mask=lm,
                    apply_film_optics=(model.film_optics is not None),
                )
                pred_log = torch.log1p(pred_hdr.clamp(min=0.0))
                tgt_log = torch.log1p(t_t.clamp(min=0.0))
                l1_hdr = F.l1_loss(pred_log, tgt_log) if l1_weight > 0.0 else torch.tensor(0.0, device=device)
                l_charb = (
                    charbonnier_log1p_loss(pred_log, tgt_log, eps=charbonnier_eps)
                    if charbonnier_weight > 0.0
                    else torch.tensor(0.0, device=device)
                )
                l_mse = F.mse_loss(pred_log, tgt_log)
                l_psnr = (
                    torch.log(l_mse + 1e-6)
                    if psnr_loss_weight > 0.0
                    else torch.tensor(0.0, device=device)
                )
                l_ssim = ssim_loss_approx(pred_log, tgt_log) if ssim_weight > 0.0 else torch.tensor(0.0, device=device)
                l_sobel = sobel_edge_lock_loss(pred_log, tgt_log) if sobel_weight > 0.0 else torch.tensor(0.0, device=device)
                l_text = text_region_lock_loss(pred_hdr, r_t, tm)
                l_landmark = landmark_identity_lock_loss(pred_hdr, r_t, lm)
                l_sig = ep_sigreg_loss(next_feat) if sigreg_weight > 0.0 else torch.tensor(0.0, device=device)
                l_temp = (
                    F.l1_loss(pred_log, prev_pred_log.detach())
                    if (prev_pred_log is not None and temp_weight > 0.0)
                    else torch.tensor(0.0, device=device)
                )
                l_teach = torch.tensor(0.0, device=device)
                if tf is not None and tf.shape[2:] == r_t.shape[2:]:
                    target_delta = compute_edge_locked_teacher_residual_torch(
                        r_t, tf, text_mask=tm, landmark_mask=lm
                    )
                    pred_delta = linear_to_logc4_torch(pred_hdr) - linear_to_logc4_torch(r_t)
                    l_teach = F.l1_loss(pred_delta, target_delta)
                seq_loss = seq_loss + (
                    l1_weight * l1_hdr
                    + charbonnier_weight * l_charb
                    + log_mse_weight * l_mse
                    + psnr_loss_weight * l_psnr
                    + ssim_weight * l_ssim
                    + sobel_weight * l_sobel
                    + 0.5 * l_text
                    + 0.25 * l_landmark
                    + sigreg_weight * l_sig
                    + temp_weight * l_temp
                    + teacher_weight * l_teach
                )
                prev_feat = next_feat if bptt else next_feat.detach()
                prev_pred_log = pred_log
            return seq_loss / max(1, len(batched_frames))

        swa_start = int(epochs * (1.0 - max(0.0, min(1.0, float(swa_frac))))) if swa_frac > 0.0 else epochs + 1
        swa_accum: Optional[Dict[str, "torch.Tensor"]] = None
        swa_count = 0

        for ep in range(epochs):
            ep_rng = random.Random(seed + ep * 1009)
            ep_rng.shuffle(seq_indices)
            ep_loss_t = torch.tensor(0.0, device=device)
            steps = 0
            for start in range(0, len(seq_indices), eff_bs):
                chunk_ids = seq_indices[start : start + eff_bs]
                opt.zero_grad(set_to_none=True)
                prepped = [_prep_seq_frames(cached_seqs[i], ep_rng) for i in chunk_ids]
                can_stack = (
                    len(prepped) > 1
                    and len({(len(p[0]), p[1], p[2]) for p in prepped}) == 1
                    and len(
                        {
                            tuple(
                                (fr[3] is not None, fr[4] is not None, fr[5] is not None)
                                for fr in p[0]
                            )
                            for p in prepped
                        }
                    )
                    == 1
                )
                if can_stack:
                    n_frames = len(prepped[0][0])
                    batched = []
                    for t_idx in range(n_frames):
                        has_tm = prepped[0][0][t_idx][3] is not None
                        has_lm = prepped[0][0][t_idx][4] is not None
                        has_tf = prepped[0][0][t_idx][5] is not None
                        g_b = torch.cat([p[0][t_idx][0] for p in prepped], dim=0)
                        r_b = torch.cat([p[0][t_idx][1] for p in prepped], dim=0)
                        t_b = torch.cat([p[0][t_idx][2] for p in prepped], dim=0)
                        tm_b = torch.cat([p[0][t_idx][3] for p in prepped], dim=0) if has_tm else None
                        lm_b = torch.cat([p[0][t_idx][4] for p in prepped], dim=0) if has_lm else None
                        tf_b = torch.cat([p[0][t_idx][5] for p in prepped], dim=0) if has_tf else None
                        batched.append((g_b, r_b, t_b, tm_b, lm_b, tf_b))
                    with ac_ctx:
                        batch_loss = _seq_batch_loss(batched)
                    if amp_enabled and scaler is not None:
                        scaler.scale(batch_loss).backward()
                    else:
                        batch_loss.backward()
                    ep_loss_t = ep_loss_t + batch_loss.detach()
                    steps += 1
                else:
                    n_chunk = max(1, len(prepped))
                    for frames_i, _, _ in prepped:
                        with ac_ctx:
                            s_loss = _seq_batch_loss(frames_i)
                        if amp_enabled and scaler is not None:
                            scaler.scale(s_loss / n_chunk).backward()
                        else:
                            (s_loss / n_chunk).backward()
                        ep_loss_t = ep_loss_t + s_loss.detach() / n_chunk
                    steps += 1

                if gray_anchor_weight > 0.0 and gray_g is not None and gray_r is not None and gray_tgt_log is not None:
                    with ac_ctx:
                        gp_prev = torch.zeros(
                            (gray_g.shape[0], TEMPORAL_CHANNELS, gray_g.shape[2], gray_g.shape[3]),
                            dtype=torch.float32,
                            device=device,
                        )
                        gp0, gf0, _ = model(
                            gray_g, gray_r, gp_prev, lam=1.0, apply_film_optics=(model.film_optics is not None)
                        )
                        gp1, _, _ = model(
                            gray_g,
                            gray_r,
                            gf0 if bptt else gf0.detach(),
                            lam=1.0,
                            apply_film_optics=(model.film_optics is not None),
                        )
                        gp0_log = torch.log1p(gp0.clamp(min=0.0))
                        gp1_log = torch.log1p(gp1.clamp(min=0.0))
                        l_gray = 0.5 * (
                            F.mse_loss(gp0_log, gray_tgt_log)
                            + 0.5 * F.l1_loss(gp0_log, gray_tgt_log)
                            + F.mse_loss(gp1_log, gray_tgt_log)
                            + 0.5 * F.l1_loss(gp1_log, gray_tgt_log)
                        )
                        l_gray_scaled = gray_anchor_weight * l_gray
                    if amp_enabled and scaler is not None:
                        scaler.scale(l_gray_scaled).backward()
                    else:
                        l_gray_scaled.backward()

                if amp_enabled and scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            sched.step()
            last_loss_t = ep_loss_t / max(1, steps)
            if ep >= swa_start:
                with torch.no_grad():
                    if swa_accum is None:
                        swa_accum = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
                    else:
                        for k, v in model.state_dict().items():
                            swa_accum[k].add_(v.detach().float())
                    swa_count += 1
        if swa_accum is not None and swa_count > 0:
            with torch.no_grad():
                sd = model.state_dict()
                model.load_state_dict({k: (v / float(swa_count)).to(dtype=sd[k].dtype) for k, v in swa_accum.items()})
        return float(last_loss_t.detach().cpu())


# ---------------------------------------------------------------------------
# FP16 Binary (.bin) + Companion WGSL Metadata Stub Exporter (<= 512 KiB)
# ---------------------------------------------------------------------------
def export_fp16_bundle(
    tensors: Sequence[Tuple[str, Tuple[int, ...], List[float]]],
    out_dir: Path,
    hidden_ch: int,
    loop_k: int,
    shared_organ: bool,
    default_lambda: float = 1.0,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "pixsoma_weights_fp16.bin"
    wgsl_path = out_dir / "pixsoma_weights_meta.wgsl"

    param_count = sum(len(vals) for _, _, vals in tensors)
    dir_buf = bytearray()
    payload_buf = bytearray()
    lam_clamped = max(0.0, min(1.0, float(default_lambda)))
    wgsl_lines = [
        "// SPDX-License-Identifier: MPL-2.0",
        "// Auto-generated by docs/moonshots/pixsoma-dlss5/pixsoma_colab_train.py",
        "// Companion constants stub for foreplay-render::rays_house (#ifdef PIXSOMA)",
        "",
        f"const PIXSOMA_MAGIC: u32 = 0x{struct.unpack('<I', EXPORT_MAGIC)[0]:08X}u;",
        f"const PIXSOMA_VERSION: u32 = {EXPORT_VERSION}u;",
        f"const PIXSOMA_INPUT_CH: u32 = {INPUT_CHANNELS}u;",
        f"const PIXSOMA_GBUFFER_CH: u32 = {GBUFFER_CHANNELS}u;",
        f"const PIXSOMA_TEMPORAL_CH: u32 = {TEMPORAL_CHANNELS}u;",
        f"const PIXSOMA_HIDDEN_CH: u32 = {hidden_ch}u;",
        f"const PIXSOMA_LOOP_K: u32 = {loop_k}u;",
        f"const PIXSOMA_SHARED_ORGAN: u32 = {1 if shared_organ else 0}u;",
        f"const PIXSOMA_PARAM_COUNT: u32 = {param_count}u;",
        f"const PIXSOMA_FILM_OPTICS_PARAMS: u32 = {FilmOpticsHeadPy.PARAM_COUNT}u;",
        f"const PIXSOMA_DEFAULT_LAMBDA: f32 = {lam_clamped:.4f};",
        f"const PIXSOMA_F16_MAX_FINITE: f32 = {F16_MAX_FINITE:.1f};",
        f"const PIXSOMA_TEACHER_CLAMP_DELTA: f32 = {TEACHER_CLAMP_DELTA_DEFAULT:.4f};",
        "",
        "// Official ARRI LogC4 scene-linear <-> log constants:",
        f"const PIXSOMA_LOGC4_A: f32 = {LOGC4_A:.8f};",
        f"const PIXSOMA_LOGC4_B: f32 = {LOGC4_B:.8f};",
        f"const PIXSOMA_LOGC4_C: f32 = {LOGC4_C:.8f};",
        f"const PIXSOMA_LOGC4_S: f32 = {LOGC4_S:.8f};",
        f"const PIXSOMA_LOGC4_T: f32 = {LOGC4_T:.8f};",
        "",
        "// Tensor directory (f16 element offsets inside pixsoma_weights_fp16.bin payload):",
    ]
    elem_cursor = 0
    for name, shape, vals in tensors:
        name_b = name.encode("utf-8")
        packed = pack_f16_list(vals)
        byte_off = len(payload_buf)
        payload_buf.extend(packed)
        dims = list(shape) + [1] * (4 - len(shape))
        dir_buf.extend(struct.pack("<HHHH4III", len(name_b), 1, len(shape), 0, *dims[:4], byte_off, len(packed)))
        dir_buf.extend(name_b)
        safe_name = name.upper().replace(".", "_")
        wgsl_lines.append(
            f"const PIXSOMA_OFF_{safe_name}: u32 = {elem_cursor}u; // shape={list(shape)}, bytes={len(packed)}"
        )
        elem_cursor += len(vals)

    flags = 1 if shared_organ else 0
    header = struct.pack(
        "<4sIIIIIII",
        EXPORT_MAGIC,
        EXPORT_VERSION,
        flags,
        param_count,
        len(tensors),
        hidden_ch,
        loop_k,
        len(dir_buf),
    )
    full_blob = header + bytes(dir_buf) + bytes(payload_buf)
    assert len(full_blob) <= MAX_WGSL_FP16_BYTES, (
        f"Exported FP16 weight payload {len(full_blob)} B exceeds hard 512 KiB ({MAX_WGSL_FP16_BYTES} B) WGSL budget!"
    )
    bin_path.write_bytes(full_blob)
    wgsl_path.write_text("\n".join(wgsl_lines) + "\n", encoding="utf-8")

    rb = bin_path.read_bytes()
    assert rb[:4] == EXPORT_MAGIC and len(rb) == len(full_blob)
    return {
        "bin_path": str(bin_path),
        "wgsl_meta_path": str(wgsl_path),
        "param_count": param_count,
        "fp16_bytes": len(full_blob),
        "fp16_kib": round(len(full_blob) / 1024.0, 2),
        "under_512kib_limit": len(full_blob) <= MAX_WGSL_FP16_BYTES,
        "under_500kb_limit": len(full_blob) <= KILL_GATES["b1_target_fp16_bytes"],
    }


def export_pixsoma_v2_fused_weights(
    flat_weights: Sequence[float],
    out_dir: Path,
) -> Dict[str, Any]:
    """Export exact 1,368-scalar `<f32>` weight blob matching `PixSomaV2Weights::from_f32_slice`.

    Uses explicit `ValueError` checks (never `assert`, so `python3 -O` enforces them).
    """
    n = len(flat_weights)
    if n != PIXSOMA_V2_PARAM_COUNT:
        raise ValueError(
            f"pixsoma_v2_fused_weights.bin requires exact {PIXSOMA_V2_PARAM_COUNT} f32 scalars "
            f"(1 stem + 1 depthwise + K=3 shared pointwise + FiLM + t_gate + padded head), got {n}."
        )
    for idx, v in enumerate(flat_weights):
        if not math.isfinite(float(v)):
            raise ValueError(f"Non-finite weight at scalar index {idx}: {v!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "pixsoma_v2_fused_weights.bin"
    payload = struct.pack(f"<{PIXSOMA_V2_PARAM_COUNT}f", *(float(v) for v in flat_weights))
    if len(payload) != PIXSOMA_V2_WEIGHT_BYTES:
        raise ValueError(
            f"Unexpected payload size {len(payload)} B (expected {PIXSOMA_V2_WEIGHT_BYTES} B)"
        )
    bin_path.write_bytes(payload)
    return {
        "fused_weights_path": str(bin_path),
        "fused_weights_param_count": PIXSOMA_V2_PARAM_COUNT,
        "fused_weights_bytes": len(payload),
        "arch_spec": PIXSOMA_V2_FUSED_ARCH_SPEC,
    }


def _verify_fused_tiny_parity_py(model: PyPixSomaV2FusedTiny, out_dir: Path) -> Dict[str, Any]:
    """Runtime parity check safe under `python3 -O` (raises ValueError on any mismatch)."""
    flat = model.flatten_v2_weights()
    if len(flat) != PIXSOMA_V2_PARAM_COUNT:
        raise ValueError(f"Expected {PIXSOMA_V2_PARAM_COUNT} fused weights, got {len(flat)}")

    # 1. Confirm mismatched lengths fail loudly (never silently truncate/pad).
    rejected = False
    try:
        export_pixsoma_v2_fused_weights(flat[:-1], out_dir)
    except ValueError:
        rejected = True
    if not rejected:
        raise ValueError("export_pixsoma_v2_fused_weights failed to reject mismatched scalar count!")

    # 2. Codex exact numeric case for feather weight order:
    #    raw=1.0, lambda=1.0, delta_log=ln(2), log_ratio=0.0, w=0.5 => 1.8 (NOT ~1.663).
    pred_px = _decode_residual_hdr_v2_scalar(1.0, math.log(2.0), 0.0, 1.0)
    comp = composite_sparse_py([[[1.0, 1.0, 1.0]]], [[[pred_px, pred_px, pred_px]]], [[0.5]])
    got = comp[0][0][0]
    expected = 1.8
    if abs(got - expected) > 1e-6:
        raise ValueError(
            f"Feather composite parity mismatch on Codex case: expected {expected}, got {got}"
        )

    return {
        "passed": True,
        "param_count": len(flat),
        "f32_bytes": PIXSOMA_V2_WEIGHT_BYTES,
        "mismatched_length_rejected": rejected,
        "codex_feather_case_raw1_lam1_dlogln2_w05": round(got, 6),
        "codex_feather_case_expected": expected,
    }


# ---------------------------------------------------------------------------
# End-to-End Falsification Suite (B1–B5 + B8)
# ---------------------------------------------------------------------------
def _eval_py_sequence(
    model: PyPixSomaTiny,
    seq: List[Dict[str, Any]],
    lam: float = 1.0,
    apply_film_optics: bool = False,
) -> Dict[str, Any]:
    prev_feat = None
    prev_raw = None
    preds: List[List[List[float]]] = []
    raws: List[List[List[float]]] = []
    tgts: List[List[List[float]]] = []
    feats_seq: List[List[List[List[float]]]] = []
    sparse_preds: List[List[List[float]]] = []
    seam_excess: List[float] = []
    seam_raw: List[float] = []
    seam_bin_excess: List[float] = []
    text_psnrs: List[float] = []
    lm_drifts: List[float] = []
    for frame in seq:
        pred, nf = model.predict_frame(
            frame, prev_feat=prev_feat, lam=lam, apply_film_optics=apply_film_optics
        )
        mask = surprise_mask_py(
            frame["raw_hdr"], frame["gbuf"], prev_raw=prev_raw, fraction=KILL_GATES["b5_sparse_fraction"]
        )
        weights = surprise_weights_py(
            frame["raw_hdr"],
            frame["gbuf"],
            prev_raw=prev_raw,
            fraction=KILL_GATES["b5_sparse_fraction"],
            text_mask=frame.get("text_mask"),
        )
        h, w = len(pred), len(pred[0])
        comp_bin = [
            [pred[y][x] if mask[y][x] else frame["raw_hdr"][y][x] for x in range(w)]
            for y in range(h)
        ]
        comp = composite_sparse_py(frame["raw_hdr"], pred, weights)
        preds.append(pred)
        raws.append(frame["raw_hdr"])
        tgts.append(frame["target_hdr"])
        feats_seq.append(nf)
        sparse_preds.append(comp)
        ex_bin, _ = seam_gradient_ratio_py(comp_bin, pred, mask)
        ex, rr = seam_gradient_ratio_py(comp, pred, mask)
        seam_bin_excess.append(ex_bin)
        seam_excess.append(ex)
        seam_raw.append(rr)
        text_psnrs.append(text_psnr_db_py(pred, frame["target_hdr"], frame.get("text_mask")))
        lm_drifts.append(landmark_drift_py(pred, frame["raw_hdr"], frame.get("landmark_mask")))
        prev_feat = nf
        prev_raw = frame["raw_hdr"]

    raw_psnr = sum(psnr_log_hdr_py(r, t) for r, t in zip(raws, tgts)) / len(tgts)
    pred_psnr = sum(psnr_log_hdr_py(p, t) for p, t in zip(preds, tgts)) / len(tgts)
    sparse_psnr = sum(psnr_log_hdr_py(s, t) for s, t in zip(sparse_preds, tgts)) / len(tgts)
    iou_pairs = [edge_iou_drift_pct_py(p, r, t) for p, r, t in zip(preds, raws, tgts)]
    raw_flk = temporal_flicker_rms_py(raws)
    pred_flk = temporal_flicker_rms_py(preds)
    return {
        "raw_psnr_db": raw_psnr,
        "pred_psnr_db": pred_psnr,
        "psnr_gain_db": pred_psnr - raw_psnr,
        "sparse_psnr_db": sparse_psnr,
        "sparse_gain_db": sparse_psnr - raw_psnr,
        "seam_gradient_ratio": sum(seam_excess) / len(seam_excess),
        "seam_binary_baseline_ratio": sum(seam_bin_excess) / len(seam_bin_excess),
        "seam_raw_bnd_vs_int_ratio": sum(seam_raw) / len(seam_raw),
        "edge_iou_raw": sum(x[0] for x in iou_pairs) / len(iou_pairs),
        "edge_iou_pred": sum(x[1] for x in iou_pairs) / len(iou_pairs),
        "edge_iou_drift_pct": sum(x[2] for x in iou_pairs) / len(iou_pairs),
        "text_psnr_db": sum(text_psnrs) / len(text_psnrs),
        "landmark_drift": sum(lm_drifts) / len(lm_drifts),
        "non_finite": non_finite_count_py(preds),
        "flicker_raw_rms": raw_flk,
        "flicker_pred_rms": pred_flk,
        "flicker_ratio": pred_flk / max(raw_flk, 1e-6),
        "feats_seq": feats_seq,
        "preds": preds,
    }


def _eval_b4_compression(feats_seq: Sequence[List[List[List[float]]]]) -> Dict[str, Any]:
    """Round-trip 8ch streaming temporal latent cache: FWHT-64 (6.5 B/px) & Procrustes SO(8) (5.5 B/px).

    Reports a latent-space SNR proxy (NOT decoded image PSNR through the model).
    Single-frame inputs keep the identical schema with temporal compression marked untested.
    """
    if len(feats_seq) < 2:
        return {
            "temporal_compression_tested": False,
            "metric_kind": "untested_single_frame",
            "fwht64_bpp": round(FWHT64_TILE_BYTES / TEMPORAL_TILE_PIXELS, 2),
            "fwht64_latent_snr_db": None,
            "fwht64_psnr_drop_db": None,
            "fwht64_latent_proxy_drop_db": None,
            "procrustes_bpp_tile_only": round(PROCRUSTES_TILE_BYTES / TEMPORAL_TILE_PIXELS, 2),
            "procrustes_bpp_effective_with_gauge": None,
            "procrustes_latent_snr_db": None,
            "procrustes_psnr_drop_db": None,
            "procrustes_latent_proxy_drop_db": None,
        }
    src_px = [cell for row in feats_seq[0] for cell in row]
    dst_px = [cell for row in feats_seq[1] for cell in row]
    n_px = len(dst_px)

    flat_dst = [v for p in dst_px for v in p]
    pad = (-len(flat_dst)) % FWHT_TILE_DIM
    if pad:
        flat_dst.extend([0.0] * pad)
    fwht_recon_flat = []
    for off in range(0, len(flat_dst), FWHT_TILE_DIM):
        r_tile, _ = fwht64_compress_tile_py(flat_dst[off : off + FWHT_TILE_DIM])
        fwht_recon_flat.extend(r_tile)
    fwht_recon = [fwht_recon_flat[i * 8 : (i + 1) * 8] for i in range(n_px)]
    proc_recon, proc_bpp = procrustes_compress_pixels_py(src_px, dst_px)

    def latent_snr_db(orig: Sequence[Sequence[float]], recon: Sequence[Sequence[float]]) -> float:
        mse = 0.0
        sig_p = 0.0
        for a, b in zip(orig, recon):
            for c in range(8):
                d = a[c] - b[c]
                mse += d * d
                sig_p += a[c] * a[c]
        mse /= max(1, len(orig) * 8)
        sig_p /= max(1, len(orig) * 8)
        return 10.0 * math.log10(max(sig_p, 1e-6) / max(mse, 1e-10))

    fwht_snr = latent_snr_db(dst_px, fwht_recon)
    proc_snr = latent_snr_db(dst_px, proc_recon)
    fwht_proxy = round(max(0.0, 40.0 - fwht_snr) * 0.02, 4)
    proc_proxy = round(max(0.0, 40.0 - proc_snr) * 0.02, 4)
    return {
        "temporal_compression_tested": True,
        "metric_kind": "latent_snr_proxy",
        "fwht64_bpp": round(FWHT64_TILE_BYTES / TEMPORAL_TILE_PIXELS, 2),
        "fwht64_latent_snr_db": round(fwht_snr, 2),
        "fwht64_psnr_drop_db": None,
        "fwht64_latent_proxy_drop_db": fwht_proxy,
        "procrustes_bpp_tile_only": round(PROCRUSTES_TILE_BYTES / TEMPORAL_TILE_PIXELS, 2),
        "procrustes_bpp_effective_with_gauge": round(proc_bpp, 2),
        "procrustes_latent_snr_db": round(proc_snr, 2),
        "procrustes_psnr_drop_db": None,
        "procrustes_latent_proxy_drop_db": proc_proxy,
    }


def _eval_film_optics_py(frame: Dict[str, Any], head: FilmOpticsHeadPy, lam: float = 1.0) -> Dict[str, Any]:
    """Verify LogC4 round-trip, highlight roll-off, text-mask leakage == 0, and ACES/AgX finiteness."""
    rt = verify_logc4_roundtrip()
    graded = head.apply_frame(frame["raw_hdr"], text_mask=frame.get("text_mask"), lam=lam, apply_grain=False)
    graded_grain = head.apply_frame(frame["raw_hdr"], text_mask=frame.get("text_mask"), lam=lam, apply_grain=True, seed=7)
    tm = frame.get("text_mask")
    text_leak_max = 0.0
    if tm is not None:
        for y in range(len(tm)):
            for x in range(len(tm[0])):
                if tm[y][x] > 0.5:
                    for c in range(3):
                        text_leak_max = max(text_leak_max, abs(graded_grain[y][x][c] - frame["raw_hdr"][y][x][c]))
    peak_raw = max(v for row in frame["raw_hdr"] for px in row for v in px)
    peak_graded = max(v for row in graded for px in row for v in px)
    aces_peak = max(aces_filmic_rolloff((peak_raw, peak_raw, peak_raw)))
    agx_peak = max(agx_rolloff((peak_raw, peak_raw, peak_raw)))
    nf = non_finite_count_py([graded, graded_grain])
    return {
        "logc4_roundtrip": rt,
        "film_optics_params": head.param_count(),
        "film_optics_fp16_bytes": head.param_count() * 2,
        "peak_raw_hdr": round(peak_raw, 4),
        "peak_graded_hdr": round(peak_graded, 4),
        "aces_rolloff_at_peak": round(aces_peak, 4),
        "agx_rolloff_at_peak": round(agx_peak, 4),
        "text_leakage_max": text_leak_max,
        "non_finite": nf,
    }


def _evaluate_kill_gates(report: Dict[str, Any]) -> Dict[str, str]:
    b1 = report["b1"]
    b2 = report["b2"]
    b3 = report["b3"]
    b4 = report["b4"]
    b5 = report["b5"]
    fo = report["film_optics"]
    sl = report["structural_lock"]
    b8 = report["b8_teacher_distill"]
    exp = report["export"]

    return {
        "B1_psnr_gain": "PASS" if b1["psnr_gain_db"] >= KILL_GATES["b1_min_psnr_gain_db"] else "KILL",
        "B1_edge_iou_drift": "PASS" if b1["edge_iou_drift_pct"] <= KILL_GATES["b1_max_edge_iou_drift_pct"] else "KILL",
        "B1_temporal_flicker": "PASS" if b1["flicker_ratio"] <= KILL_GATES["b1_max_temporal_flicker_ratio"] else "KILL",
        "B1_param_budget": "PASS" if report["full_colab_arch_params"] <= KILL_GATES["b1_max_params"] else "KILL",
        "B1_fp16_export_size": "PASS" if exp["fp16_bytes"] <= KILL_GATES["b1_max_fp16_bytes"] else "KILL",
        "B2_zero_shot_cross_biome": (
            "SKIP_OVERLAP"
            if not b2.get("split_disjoint", True)
            else ("PASS" if b2["zero_shot_psnr_gain_db"] >= KILL_GATES["b2_min_zero_shot_psnr_gain_db"] else "KILL")
        ),
        "B3_looped_vs_unshared": (
            "PASS"
            if (b3["looped_k3_psnr_db"] - b3["unshared_k3_psnr_db"]) >= -KILL_GATES["b3_max_looped_loss_vs_unshared_db"]
            else "KILL"
        ),
        "B4_fwht64_drop": (
            "SKIP_UNTESTED"
            if not b4.get("temporal_compression_tested", False)
            else (
                "SKIP_LATENT_PROXY"
                if b4["fwht64_psnr_drop_db"] is None
                else ("PASS" if b4["fwht64_psnr_drop_db"] <= KILL_GATES["b4_max_quant_psnr_drop_db"] else "KILL")
            )
        ),
        "B4_procrustes_drop": (
            "SKIP_UNTESTED"
            if not b4.get("temporal_compression_tested", False)
            else (
                "SKIP_LATENT_PROXY"
                if b4["procrustes_psnr_drop_db"] is None
                else ("PASS" if b4["procrustes_psnr_drop_db"] <= KILL_GATES["b4_max_quant_psnr_drop_db"] else "KILL")
            )
        ),
        "B4_text_region_lock": "PASS" if sl["text_psnr_db"] >= KILL_GATES["b4_min_text_psnr_db"] else "KILL",
        "B4_landmark_identity_lock": "PASS" if sl["landmark_drift"] <= KILL_GATES["b4_max_landmark_drift"] else "KILL",
        "B4_non_finite_zero": "PASS" if report["non_finite"] == 0 else "KILL",
        "B5_sparse_seam": "PASS" if b5["seam_gradient_ratio"] <= KILL_GATES["b5_max_seam_gradient_ratio"] else "KILL",
        "B5_logc4_roundtrip": "PASS" if fo["logc4_roundtrip"]["passed"] else "KILL",
        "B5_film_optics_text_clean": "PASS" if fo["text_leakage_max"] <= KILL_GATES["b5_max_film_optics_text_leak"] else "KILL",
        "B8_teacher_edge_lock": "PASS" if b8["passed"] else "KILL",
        "EXPORT_under_512kib": "PASS" if exp["under_512kib_limit"] else "KILL",
    }


def run_suite(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    random.seed(args.seed)
    lam = max(0.0, min(1.0, float(args.lam)))

    if args.arch == "fused-tiny":
        effective_hidden_ch = 16
    else:
        effective_hidden_ch = int(args.hidden_ch)

    if args.smoke:
        backend = "pure-python-stdlib (smoke)"
        h = w = 12
        num_frames = 3
        n_train_per_biome = 2
        n_eval_seqs = 2
        epochs = 3
        c_hid_active = 16 if args.arch == "fused-tiny" else 12
        use_torch = False  # Guarantee fast (< 10s) deterministic stdlib smoke
    else:
        if HAS_TORCH and not args.force_pure_python:
            backend = f"torch-{args.device}"
            use_torch = True
        else:
            backend = "pure-python-stdlib (numpy installed)" if HAS_NUMPY else "pure-python-stdlib"
            use_torch = False
        h = w = args.img_size
        num_frames = args.frames
        n_train_per_biome = args.train_seqs
        n_eval_seqs = args.eval_seqs
        epochs = args.epochs
        c_hid_active = effective_hidden_ch

    data_source = "external_data_dir" if args.data_dir else "synthetic_procedural_linear_hdr"
    license_ledger_status = verify_license_ledger_sync()
    if args.data_dir:
        ds_meta = DATASET_CATALOG.get(args.dataset, {})
        if ds_meta.get("allowed_for_training") is not True:
            raise RuntimeError(
                f"REFUSED --data-dir training on dataset '{args.dataset}' "
                f"(allowed_for_training={ds_meta.get('allowed_for_training')}, "
                f"provenance_confirmed={ds_meta.get('provenance_confirmed')}, "
                f"license={ds_meta.get('license')}). "
                "See docs/moonshots/pixsoma-dlss5/OPEN_SOURCE_LICENSE_LEDGER.json."
            )
    teacher_frames = None
    if args.data_dir and HAS_TORCH:
        ext_seqs = _load_external_data_dir(Path(args.data_dir), dataset_key=args.dataset)
        if ext_seqs and ext_seqs[0] and ext_seqs[0][0].get("raw_hdr"):
            h = len(ext_seqs[0][0]["raw_hdr"])
            w = len(ext_seqs[0][0]["raw_hdr"][0]) if h > 0 else w
        if len(ext_seqs) >= 2:
            n_eval = max(1, len(ext_seqs) // 4)
            n_eval = min(n_eval, len(ext_seqs) - 1)
            train_seqs_std = ext_seqs[:-n_eval]
            eval_seqs_unseen = ext_seqs[-n_eval:]
            b2_split_disjoint = True
            b2_train_biomes = [f"external:{args.dataset}:train({len(train_seqs_std)})"]
            b2_eval_label = f"external:{args.dataset}:heldout({len(eval_seqs_unseen)})"
        else:
            train_seqs_std = ext_seqs
            eval_seqs_unseen = ext_seqs
            b2_split_disjoint = False
            b2_train_biomes = [f"external:{args.dataset}:train({len(train_seqs_std)})"]
            b2_eval_label = f"external:{args.dataset}:single_seq_overlap"
        train_seqs_rand = train_seqs_std
    else:
        train_seqs_std = [
            make_sequence_py(h, w, "fernbank", args.seed + i, num_frames, randomize_albedo=False)
            for i in range(n_train_per_biome)
        ] + [
            make_sequence_py(h, w, "rainline", args.seed + 100 + i, num_frames, randomize_albedo=False)
            for i in range(n_train_per_biome)
        ]
        train_seqs_rand = [
            make_sequence_py(h, w, "fernbank", args.seed + i, num_frames, randomize_albedo=True)
            for i in range(n_train_per_biome)
        ] + [
            make_sequence_py(h, w, "rainline", args.seed + 100 + i, num_frames, randomize_albedo=True)
            for i in range(n_train_per_biome)
        ]
        eval_seqs_unseen = [
            make_sequence_py(h, w, "emerald_beach", args.seed + 500 + i, num_frames, randomize_albedo=False)
            for i in range(n_eval_seqs)
        ]
        b2_split_disjoint = True
        b2_train_biomes = ["fernbank", "rainline"]
        b2_eval_label = "emerald_beach"

    if args.teacher_dir:
        if HAS_TORCH:
            teacher_frames = _load_teacher_dir(Path(args.teacher_dir))
            print(f"[B8 TEACHER] Loaded {len(teacher_frames)} offline teacher linear-HDR frames from {args.teacher_dir}")
        else:
            print(f"[B8 TEACHER] NOTE: --teacher-dir provided ({args.teacher_dir}), PyTorch unavailable; running stdlib anti-hallucination check.")

    if args.arch == "fused-tiny":
        full_arch_params = PIXSOMA_V2_PARAM_COUNT
        full_arch_unshared = (
            384 + 16 + 144 + 16 + 3 * (256 + 16) + 32 + 384 + 16 + 96 + 8
        )
    else:
        full_arch_params = _analytic_pixsoma_param_count(
            INPUT_CHANNELS, effective_hidden_ch, loop_k=3, shared=True, include_film_optics=True
        )
        full_arch_unshared = _analytic_pixsoma_param_count(
            INPUT_CHANNELS, effective_hidden_ch, loop_k=3, shared=False, include_film_optics=True
        )

    print("=" * 74)
    print("PixSoma-Cine Falsification Suite (PixRenderer arXiv:2612.41443 + LogC4 Film Optics)")
    print(f"Backend: {backend} | Mode: {'SMOKE' if args.smoke else 'FULL'} | Arch: {args.arch} (C_hid={effective_hidden_ch}) | Dataset: {args.dataset} ({data_source})")
    if data_source == "synthetic_procedural_linear_hdr":
        print("NOTE: SYNTHETIC linear HDR benchmark (pass --data-dir for CC0/OpenEXR/reference_pt dumps).")
    print(
        f"Target Arch ({args.arch}, C_hid={effective_hidden_ch}): K=3 shared={full_arch_params:,} params "
        f"(~{full_arch_params * 2 / 1024:.1f} KiB FP16 <= 512 KiB) | unshared={full_arch_unshared:,} params"
    )
    print(f"Adherence knob lambda={lam:.2f} | FilmOpticsHead={FilmOpticsHeadPy.PARAM_COUNT} params")
    print("=" * 74)

    fused_export_info: Optional[Dict[str, Any]] = None
    fused_parity_info: Optional[Dict[str, Any]] = None
    neutral_gray_info: Optional[Dict[str, Any]] = None

    if use_torch and HAS_TORCH:
        mps_avail = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        if args.device == "cuda" and torch.cuda.is_available():
            resolved_dev = "cuda"
        elif args.device == "mps" and mps_avail:
            resolved_dev = "mps"
        else:
            if args.device != "cpu":
                print(f"WARN: {args.device.upper()} requested but unavailable; falling back to CPU.")
            resolved_dev = "cpu"
        device = torch.device(resolved_dev)
        backend = f"torch-{resolved_dev}"

        if args.arch == "fused-tiny":
            m_b1 = PixSomaV2FusedTinyTorch(shared_organ=True, enable_film_optics=False)
            m_b2 = PixSomaV2FusedTinyTorch(shared_organ=True, enable_film_optics=False)
            m_unshared = PixSomaV2FusedTinyTorch(shared_organ=False, enable_film_optics=False)
        else:
            m_b1 = PixSomaTinyTorch(c_hid=c_hid_active, loop_k=3, shared_organ=True, enable_film_optics=True)
            m_b2 = PixSomaTinyTorch(c_hid=c_hid_active, loop_k=3, shared_organ=True, enable_film_optics=True)
            m_unshared = PixSomaTinyTorch(c_hid=c_hid_active, loop_k=3, shared_organ=False, enable_film_optics=True)

        train_kwargs = dict(
            epochs=epochs,
            lr=args.lr,
            device=device,
            use_amp=args.amp,
            batch_size=args.batch_size,
            teacher_frames=teacher_frames,
            teacher_weight=args.teacher_weight,
            arch=args.arch,
            log_mse_weight=args.log_mse_weight,
            l1_weight=args.l1_weight,
            charbonnier_weight=args.charbonnier_weight,
            charbonnier_eps=args.charbonnier_eps,
            psnr_loss_weight=args.psnr_loss_weight,
            ssim_weight=args.ssim_weight,
            sobel_weight=args.sobel_weight,
            sigreg_weight=args.sigreg_weight,
            temp_weight=args.temp_weight,
            gray_anchor_weight=args.gray_anchor_weight,
            dynamic_noise_scale=args.dynamic_noise_scale,
            rebuild_gbuf_on_renoise=args.rebuild_gbuf_on_renoise,
            swa_frac=args.swa_frac,
            crop_size=args.crop_size,
            random_flip=args.random_flip,
            bptt=args.bptt,
            seed=args.seed,
        )
        train_torch_model(m_b1, train_seqs_std, **train_kwargs)
        train_torch_model(m_b2, train_seqs_rand, **train_kwargs)
        train_torch_model(m_unshared, train_seqs_std, **train_kwargs)
        neutral_gray_info = eval_neutral_gray_gain_torch(m_b1, device=device, arch=args.arch)

        def eval_torch(model: PixSomaTinyTorch, seqs: List[List[Dict[str, Any]]], eval_lam: float = 1.0) -> Dict[str, Any]:
            model.eval()
            metrics = []
            last_feats: List[List[List[List[float]]]] = []
            with torch.no_grad():
                for seq in seqs:
                    g0, _, _, _, _ = _frame_to_tensors(seq[0], device, arch=args.arch)
                    prev_feat = torch.zeros(1, TEMPORAL_CHANNELS, g0.shape[2], g0.shape[3], device=device)
                    prev_raw = None
                    preds, raws, tgts, sparses, seams, seams_bin, seams_raw, text_psnrs, lm_drifts = [], [], [], [], [], [], [], [], []
                    feats_seq = []
                    for frame in seq:
                        g_t, r_t, _, tm, lm = _frame_to_tensors(frame, device, arch=args.arch)
                        p_t, nf, _ = model(
                            g_t,
                            r_t,
                            prev_feat,
                            lam=eval_lam,
                            text_mask=tm,
                            landmark_mask=lm,
                            apply_film_optics=(model.film_optics is not None),
                        )
                        p_l = _tensor_to_hwc_list(p_t)
                        mask = surprise_mask_py(frame["raw_hdr"], frame["gbuf"], prev_raw=prev_raw, fraction=KILL_GATES["b5_sparse_fraction"])
                        weights = surprise_weights_py(
                            frame["raw_hdr"],
                            frame["gbuf"],
                            prev_raw=prev_raw,
                            fraction=KILL_GATES["b5_sparse_fraction"],
                            text_mask=frame.get("text_mask"),
                        )
                        comp_bin = [
                            [p_l[y][x] if mask[y][x] else frame["raw_hdr"][y][x] for x in range(len(p_l[0]))]
                            for y in range(len(p_l))
                        ]
                        comp = composite_sparse_py(frame["raw_hdr"], p_l, weights)
                        preds.append(p_l)
                        raws.append(frame["raw_hdr"])
                        tgts.append(frame["target_hdr"])
                        sparses.append(comp)
                        ex_bin, _ = seam_gradient_ratio_py(comp_bin, p_l, mask)
                        ex, rr = seam_gradient_ratio_py(comp, p_l, mask)
                        seams_bin.append(ex_bin)
                        seams.append(ex)
                        seams_raw.append(rr)
                        text_psnrs.append(text_psnr_db_py(p_l, frame["target_hdr"], frame.get("text_mask")))
                        lm_drifts.append(landmark_drift_py(p_l, frame["raw_hdr"], frame.get("landmark_mask")))
                        feats_seq.append(_tensor_to_hwc_list(nf))
                        prev_feat = nf
                        prev_raw = frame["raw_hdr"]
                    last_feats = feats_seq
                    rp = sum(psnr_log_hdr_py(r, t) for r, t in zip(raws, tgts)) / len(tgts)
                    pp = sum(psnr_log_hdr_py(p, t) for p, t in zip(preds, tgts)) / len(tgts)
                    sp = sum(psnr_log_hdr_py(s, t) for s, t in zip(sparses, tgts)) / len(tgts)
                    iou_p = [edge_iou_drift_pct_py(p, r, t) for p, r, t in zip(preds, raws, tgts)]
                    rf = temporal_flicker_rms_py(raws)
                    pf = temporal_flicker_rms_py(preds)
                    metrics.append(
                        {
                            "raw_psnr_db": rp,
                            "pred_psnr_db": pp,
                            "psnr_gain_db": pp - rp,
                            "sparse_psnr_db": sp,
                            "sparse_gain_db": sp - rp,
                            "seam_gradient_ratio": sum(seams) / len(seams),
                            "seam_binary_baseline_ratio": sum(seams_bin) / len(seams_bin),
                            "seam_raw_bnd_vs_int_ratio": sum(seams_raw) / len(seams_raw),
                            "edge_iou_raw": sum(x[0] for x in iou_p) / len(iou_p),
                            "edge_iou_pred": sum(x[1] for x in iou_p) / len(iou_p),
                            "edge_iou_drift_pct": sum(x[2] for x in iou_p) / len(iou_p),
                            "text_psnr_db": sum(text_psnrs) / len(text_psnrs),
                            "landmark_drift": sum(lm_drifts) / len(lm_drifts),
                            "non_finite": non_finite_count_py(preds),
                            "flicker_raw_rms": rf,
                            "flicker_pred_rms": pf,
                            "flicker_ratio": pf / max(rf, 1e-6),
                        }
                    )
            keys = metrics[0].keys()
            agg = {k: sum(m[k] for m in metrics) / len(metrics) for k in keys}
            agg["non_finite"] = int(sum(m["non_finite"] for m in metrics))
            agg["feats_seq"] = last_feats
            return agg

        e_b1 = eval_torch(m_b1, train_seqs_std[:2], eval_lam=lam)
        e_b1_lam05 = eval_torch(m_b1, train_seqs_std[:1], eval_lam=0.5)
        e_b1_lam00 = eval_torch(m_b1, train_seqs_std[:1], eval_lam=0.0)
        e_b2 = eval_torch(m_b2, eval_seqs_unseen, eval_lam=lam)
        e_unsh = eval_torch(m_unshared, train_seqs_std[:2], eval_lam=lam)
        e_b1_params = sum(p.numel() for p in m_b1.parameters())
        e_unsh_params = sum(p.numel() for p in m_unshared.parameters())
        if args.arch == "fused-tiny":
            flat_v2 = m_b1.flatten_v2_weights()
            fused_export_info = export_pixsoma_v2_fused_weights(flat_v2, out_dir=Path(args.export_dir))
            e_b1_params = PIXSOMA_V2_PARAM_COUNT
            export_tensors = [
                ("stem.weight", (16, 24), flat_v2[0:384]),
                ("stem.bias", (16,), flat_v2[384:400]),
                ("organ_dw.weight", (9, 16), flat_v2[400:544]),
                ("organ_dw.bias", (16,), flat_v2[544:560]),
                ("organ_pw.weight", (16, 16), flat_v2[560:816]),
                ("organ_pw.bias", (16,), flat_v2[816:832]),
                ("film.gamma", (16,), flat_v2[832:848]),
                ("film.beta", (16,), flat_v2[848:864]),
                ("t_gate.weight", (16, 24), flat_v2[864:1248]),
                ("t_gate.bias", (16,), flat_v2[1248:1264]),
                ("head.weight", (6, 16), flat_v2[1264:1360]),
                ("head.bias_pad8", (8,), flat_v2[1360:1368]),
            ]
            fused_parity_info = _verify_fused_tiny_parity_py(
                PyPixSomaV2FusedTiny(shared=True, seed=args.seed), Path(args.export_dir)
            )
        else:
            export_tensors = [
                (name, tuple(param.shape), param.detach().cpu().reshape(-1).tolist())
                for name, param in m_b1.named_parameters()
            ]
        # Mirror trained FilmOpticsHead params into pure-Python evaluator
        fo_py = FilmOpticsHeadPy()
        if m_b1.film_optics is not None:
            fo_py.halation_threshold = float(F.softplus(m_b1.film_optics.halation_threshold).detach().cpu().item())
            fo_py.halation_rgb = [float(v) for v in F.relu(m_b1.film_optics.halation_rgb).detach().cpu().tolist()]
            fo_py.glare_strength = float(F.relu(m_b1.film_optics.glare_strength).detach().cpu().item())
            fo_py.chroma_delta = [float(v) for v in m_b1.film_optics.chroma_delta.detach().cpu().reshape(-1).tolist()]
            fo_py.highlight_knee = float(m_b1.film_optics.highlight_knee_shoulder[0].detach().cpu().item())
            fo_py.highlight_shoulder = float(m_b1.film_optics.highlight_knee_shoulder[1].detach().cpu().item())
            fo_py.grain_sigma = float(F.relu(m_b1.film_optics.grain_sigma_midtone[0]).detach().cpu().item())
            fo_py.grain_midtone = float(m_b1.film_optics.grain_sigma_midtone[1].detach().cpu().item())
    else:
        if args.arch == "fused-tiny":
            m_b1 = PyPixSomaV2FusedTiny(shared=True, seed=args.seed, enable_film_optics=True)
            m_b2 = PyPixSomaV2FusedTiny(shared=True, seed=args.seed + 7, enable_film_optics=True)
            m_unshared = PyPixSomaV2FusedTiny(shared=False, seed=args.seed + 13, enable_film_optics=True)
        else:
            m_b1 = PyPixSomaTiny(c_hid=c_hid_active, loop_k=3, shared=True, seed=args.seed, enable_film_optics=True)
            m_b2 = PyPixSomaTiny(c_hid=c_hid_active, loop_k=3, shared=True, seed=args.seed + 7, enable_film_optics=True)
            m_unshared = PyPixSomaTiny(c_hid=c_hid_active, loop_k=3, shared=False, seed=args.seed + 13, enable_film_optics=True)

        m_b1.fit_head_ridge(train_seqs_std, n_iters=35, lr=0.18)
        m_b2.fit_head_ridge(train_seqs_rand, n_iters=35, lr=0.18)
        m_unshared.fit_head_ridge(train_seqs_std, n_iters=35, lr=0.18)

        e_b1 = _eval_py_sequence(m_b1, train_seqs_std[0], lam=lam)
        e_b1_lam05 = _eval_py_sequence(m_b1, train_seqs_std[0], lam=0.5)
        e_b1_lam00 = _eval_py_sequence(m_b1, train_seqs_std[0], lam=0.0)
        e_b2 = _eval_py_sequence(m_b2, eval_seqs_unseen[0], lam=lam)
        e_unsh = _eval_py_sequence(m_unshared, train_seqs_std[0], lam=lam)
        e_b1_params = m_b1.param_count()
        e_unsh_params = m_unshared.param_count()
        export_tensors = m_b1.named_tensors()
        if args.arch == "fused-tiny":
            fused_export_info = export_pixsoma_v2_fused_weights(
                m_b1.flatten_v2_weights(), out_dir=Path(args.export_dir)
            )
            fused_parity_info = _verify_fused_tiny_parity_py(m_b1, Path(args.export_dir))
        fo_py = m_b1.film_optics if m_b1.film_optics is not None else FilmOpticsHeadPy()

    b4 = _eval_b4_compression(e_b1["feats_seq"])
    film_optics_metrics = _eval_film_optics_py(train_seqs_std[0][0], fo_py, lam=lam)
    b8_stats = _eval_b8_teacher_hook_py(train_seqs_std[0][0])
    if teacher_frames:
        b8_stats["teacher_frames_loaded"] = len(teacher_frames)
        b8_stats["teacher_dir"] = str(args.teacher_dir)

    export_info = export_fp16_bundle(
        export_tensors,
        out_dir=Path(args.export_dir),
        hidden_ch=c_hid_active,
        loop_k=3,
        shared_organ=True,
        default_lambda=lam,
    )
    if fused_export_info is not None:
        export_info.update(fused_export_info)
    if fused_parity_info is not None:
        export_info["fused_parity"] = fused_parity_info

    total_non_finite = int(e_b1["non_finite"]) + int(e_b2["non_finite"]) + int(film_optics_metrics["non_finite"])
    elapsed = time.perf_counter() - t0
    report: Dict[str, Any] = {
        "backend": backend,
        "mode": "smoke" if args.smoke else "full",
        "arch": args.arch,
        "arch_spec": PIXSOMA_V2_FUSED_ARCH_SPEC if args.arch == "fused-tiny" else None,
        "hidden_ch": effective_hidden_ch,
        "dataset": args.dataset,
        "data_source": data_source,
        "elapsed_sec": round(elapsed, 3),
        "img_size": [h, w],
        "adherence_lambda": lam,
        "active_model_params": e_b1_params,
        "full_colab_arch_params": full_arch_params,
        "full_colab_arch_unshared_params": full_arch_unshared,
        # Top-level structural-lock summary keys for fast CI/audit consumption
        "edge_iou": round(e_b1["edge_iou_pred"], 4),
        "text_psnr_db": round(e_b1["text_psnr_db"], 3),
        "non_finite": total_non_finite,
        "b1": {
            "raw_psnr_db": round(e_b1["raw_psnr_db"], 3),
            "pred_psnr_db": round(e_b1["pred_psnr_db"], 3),
            "psnr_gain_db": round(e_b1["psnr_gain_db"], 3),
            "lambda_05_psnr_gain_db": round(e_b1_lam05["psnr_gain_db"], 3),
            "lambda_00_psnr_gain_db": round(e_b1_lam00["psnr_gain_db"], 3),
            "edge_iou_raw": round(e_b1["edge_iou_raw"], 4),
            "edge_iou_pred": round(e_b1["edge_iou_pred"], 4),
            "edge_iou_drift_pct": round(e_b1["edge_iou_drift_pct"], 3),
            "flicker_raw_rms": round(e_b1["flicker_raw_rms"], 5),
            "flicker_pred_rms": round(e_b1["flicker_pred_rms"], 5),
            "flicker_ratio": round(e_b1["flicker_ratio"], 3),
        },
        "b2": {
            "train_biomes": b2_train_biomes,
            "eval_biome_unseen": b2_eval_label,
            "split_disjoint": b2_split_disjoint,
            "raw_psnr_db": round(e_b2["raw_psnr_db"], 3),
            "pred_psnr_db": round(e_b2["pred_psnr_db"], 3),
            "zero_shot_psnr_gain_db": round(e_b2["psnr_gain_db"], 3),
        },
        "b3": {
            "looped_k3_params": e_b1_params,
            "unshared_k3_params": e_unsh_params,
            "looped_k3_psnr_db": round(e_b1["pred_psnr_db"], 3),
            "unshared_k3_psnr_db": round(e_unsh["pred_psnr_db"], 3),
            "delta_db": round(e_b1["pred_psnr_db"] - e_unsh["pred_psnr_db"], 3),
        },
        "b4": b4,
        "structural_lock": {
            "edge_iou_raw": round(e_b1["edge_iou_raw"], 4),
            "edge_iou": round(e_b1["edge_iou_pred"], 4),
            "edge_iou_drift_pct": round(e_b1["edge_iou_drift_pct"], 3),
            "text_psnr_db": round(e_b1["text_psnr_db"], 3),
            "landmark_drift": round(e_b1["landmark_drift"], 6),
            "non_finite": total_non_finite,
        },
        "b5": {
            "seam_mode": "cosine_feathered_3x3",
            "sparse_fraction": KILL_GATES["b5_sparse_fraction"],
            "full_screen_psnr_db": round(e_b1["pred_psnr_db"], 3),
            "sparse_psnr_db": round(e_b1["sparse_psnr_db"], 3),
            "sparse_gain_db": round(e_b1["sparse_gain_db"], 3),
            "seam_binary_baseline_ratio": round(e_b1["seam_binary_baseline_ratio"], 3),
            "seam_gradient_ratio": round(e_b1["seam_gradient_ratio"], 3),
            "seam_raw_bnd_vs_int_ratio": round(e_b1["seam_raw_bnd_vs_int_ratio"], 3),
        },
        "film_optics": film_optics_metrics,
        "neutral_gray": neutral_gray_info,
        "b8_teacher_distill": b8_stats,
        "datasets": DATASET_CATALOG,
        "license_ledger": license_ledger_status,
        "export": export_info,
        "kill_gates": KILL_GATES,
    }
    report["verdicts"] = _evaluate_kill_gates(report)
    report["verdicts"]["LICENSE_ledger_sync"] = "PASS" if license_ledger_status["passed"] else "KILL"

    report_path = Path(args.export_dir) / "pixsoma_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    rt = film_optics_metrics["logc4_roundtrip"]
    print(
        f"[B1] PSNR gain={report['b1']['psnr_gain_db']:+.2f} dB "
        f"(lam=0.5: {report['b1']['lambda_05_psnr_gain_db']:+.2f} dB, lam=0.0: {report['b1']['lambda_00_psnr_gain_db']:+.2f} dB) "
        f"| edge_iou={report['edge_iou']:.4f} (drift={report['b1']['edge_iou_drift_pct']:.3f}%) "
        f"| flicker={report['b1']['flicker_ratio']:.3f}x"
    )
    print(
        f"[B2] Zero-shot eval '{report['b2']['eval_biome_unseen']}' "
        f"(disjoint={report['b2']['split_disjoint']}) PSNR gain={report['b2']['zero_shot_psnr_gain_db']:+.2f} dB "
        f"(trained on {', '.join(report['b2']['train_biomes'])})"
    )
    print(
        f"[B3] Looped K=3 ({e_b1_params:,} p)={report['b3']['looped_k3_psnr_db']:.2f} dB vs "
        f"Unshared K=3 ({e_unsh_params:,} p)={report['b3']['unshared_k3_psnr_db']:.2f} dB "
        f"(delta={report['b3']['delta_db']:+.3f} dB)"
    )
    if b4["temporal_compression_tested"]:
        b4_str = (
            f"FWHT-64 ({b4['fwht64_bpp']} B/px) latent_proxy={b4['fwht64_latent_proxy_drop_db']:.4f} dB "
            f"(snr={b4['fwht64_latent_snr_db']} dB) | "
            f"Procrustes SO(8) ({b4['procrustes_bpp_tile_only']} B/px tile, "
            f"{b4['procrustes_bpp_effective_with_gauge']} B/px eff) "
            f"latent_proxy={b4['procrustes_latent_proxy_drop_db']:.4f} dB "
            f"(snr={b4['procrustes_latent_snr_db']} dB)"
        )
    else:
        b4_str = (
            f"temporal compression UNTESTED (single frame; FWHT-64={b4['fwht64_bpp']} B/px, "
            f"Procrustes tile={b4['procrustes_bpp_tile_only']} B/px)"
        )
    print(
        f"[B4] {b4_str} | text_psnr={report['text_psnr_db']:.2f} dB "
        f"| landmark_drift={report['structural_lock']['landmark_drift']:.6f} | non_finite={total_non_finite}"
    )
    print(
        f"[B5] Feathered top-15% sparse gain={report['b5']['sparse_gain_db']:+.2f} dB "
        f"| seam binary={report['b5']['seam_binary_baseline_ratio']:.3f}x -> feathered={report['b5']['seam_gradient_ratio']:.3f}x "
        f"| LogC4 rt_err={rt['max_abs_err']:.2e} (0.18->{rt['mid_grey_018_logc4']}, 256->{rt['sun_256_logc4']}) "
        f"| ACES={film_optics_metrics['aces_rolloff_at_peak']:.3f} AgX={film_optics_metrics['agx_rolloff_at_peak']:.3f} "
        f"| text_leak={film_optics_metrics['text_leakage_max']:.2e}"
    )
    print(
        f"[B8] Teacher edge-lock: max_delta={b8_stats['max_abs_delta']:.4f} <= {b8_stats['clamp_delta']:.2f} "
        f"| mean_res={b8_stats['mean_abs_residual']:.4f} | edge_suppressed={b8_stats['edge_suppressed_fraction']:.2%} "
        f"| text_leak={b8_stats['text_leakage_max']:.2e}"
    )
    print(
        f"[LICENSE] ledger_sync={license_ledger_status['passed']} | "
        f"allowed={license_ledger_status.get('allowed_for_training_count', 0)} | "
        f"blocked/pending={license_ledger_status.get('blocked_or_pending_count', 0)} | "
        f"hdm_removed={license_ledger_status.get('hdm_hdr_2014_removed', False)} | "
        f"aces_flagged={license_ledger_status.get('aces_odt_flagged', False)}"
    )
    if neutral_gray_info is not None:
        print(
            f"[NEUTRAL] gains={neutral_gray_info['per_level']} "
            f"| range=[{neutral_gray_info['min_gain']:.5f}, {neutral_gray_info['max_gain']:.5f}] "
            f"| in_[0.97,1.03]={neutral_gray_info['in_range_097_103']}"
        )
    print(
        f"[EXPORT] {export_info['bin_path']} -> {export_info['fp16_bytes']:,} B ({export_info['fp16_kib']} KiB, "
        f"<=512 KiB: {export_info['under_512kib_limit']})"
    )
    print("[VERDICTS]")
    for k, v in report["verdicts"].items():
        print(f"  {k:<28s} : {v}")
    print(f"Done in {elapsed:.3f}s | Report: {report_path}")
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PixSoma-Cine Colab Training & Falsification Suite (MPL-2.0)")
    p.add_argument("--smoke", action="store_true", help="Run fast (<10s) deterministic smoke falsification (pure Python stdlib)")
    p.add_argument("--epochs", type=int, default=30, help="Full training epochs (PyTorch mode)")
    p.add_argument("--batch-size", type=int, default=4, help="Gradient accumulation batch size in sequences (PyTorch mode)")
    p.add_argument("--img-size", type=int, default=64, help="Synthetic frame height=width in full mode")
    p.add_argument("--frames", type=int, default=6, help="Frames per temporal sequence")
    p.add_argument("--train-seqs", type=int, default=6, help="Training sequences per biome")
    p.add_argument("--eval-seqs", type=int, default=3, help="Zero-shot unseen biome eval sequences")
    p.add_argument(
        "--arch",
        type=str,
        default="full",
        choices=["full", "fused-tiny"],
        help="Model architecture: 'full' (C_hid=128) or 'fused-tiny' (exact 1,368-scalar WGSL_PIXSOMA_V2_FUSED_TINY layout: 1 DW + K=3 PW + FiLM + t_gate + padded head)",
    )
    p.add_argument("--hidden-ch", type=int, default=128, help="Hidden channel width for --arch full (128 -> ~80k params, ~160 KiB FP16)")
    p.add_argument("--lr", type=float, default=2e-3, help="AdamW learning rate (PyTorch mode)")
    p.add_argument("--lam", type=float, default=1.0, help="User adherence knob lambda in [0, 1]")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "mps", "cpu"], help="Preferred PyTorch device")
    p.add_argument("--amp", action="store_true", help="Enable CUDA AMP mixed precision")
    p.add_argument("--force-pure-python", action="store_true", help="Force pure-Python reference path even if torch is installed")
    p.add_argument(
        "--dataset",
        type=str,
        default="fp-engine-hdr",
        choices=sorted(DATASET_CATALOG.keys()),
        help="CC0/open-license dataset hook metadata key (see DATASET_CATALOG)",
    )
    p.add_argument("--data-dir", type=str, default="", help="Optional dir of real reference_pt / CC0 .pt linear HDR pairs")
    p.add_argument("--teacher-dir", type=str, default="", help="Optional dir of offline heavy-teacher linear HDR .pt frames (B8)")
    p.add_argument("--teacher-weight", type=float, default=0.25, help="Loss weight for B8 edge-locked teacher residual")
    p.add_argument("--log-mse-weight", type=float, default=0.5, help="Weight on log1p MSE loss aligning directly with B1 PSNR")
    p.add_argument("--l1-weight", type=float, default=1.0, help="Weight on log1p L1 loss")
    p.add_argument("--charbonnier-weight", type=float, default=0.0, help="Weight on smooth firefly-robust Charbonnier-log1p loss")
    p.add_argument("--charbonnier-eps", type=float, default=1e-3, help="Epsilon for Charbonnier-log1p loss")
    p.add_argument("--psnr-loss-weight", type=float, default=0.0, help="Optional weight on log(MSE(log1p) + 1e-6) PSNR-aligned loss")
    p.add_argument("--ssim-weight", type=float, default=0.2, help="Weight on 3x3 SSIM loss approximation")
    p.add_argument("--sobel-weight", type=float, default=0.1, help="Weight on Sobel edge lock loss")
    p.add_argument("--sigreg-weight", type=float, default=0.05, help="Weight on Epps-Pulley SIGReg temporal feature regularizer")
    p.add_argument("--temp-weight", type=float, default=0.1, help="Weight on temporal consistency L1 loss")
    p.add_argument("--gray-anchor-weight", type=float, default=0.25, help="Gentle neutral-gray exposure anchor loss weight (keeps gain in [0.97, 1.03])")
    p.add_argument("--dynamic-noise-scale", type=float, default=0.0, help="If >0, apply on-the-fly zero-bias active-pixel-only heteroscedastic re-noising each epoch")
    p.add_argument("--rebuild-gbuf-on-renoise", action="store_true", help="Rebuild image-derived 16-ch WGSL G-buffer from re-noised raw_hdr (prevents frame-0 proxy leakage on OpenEXR datasets)")
    p.add_argument("--swa-frac", type=float, default=0.0, help="If >0 (e.g. 0.25), apply Stochastic Weight Averaging over the final fraction of epochs")
    p.add_argument("--crop-size", type=int, default=0, help="If >0, random spatial crop size per sequence per epoch")
    p.add_argument("--random-flip", action="store_true", help="Enable normal-preserving random H/V flips per sequence per epoch")
    p.add_argument("--bptt", action="store_true", help="Backpropagate temporal state through sequence frames instead of detaching")
    p.add_argument("--export-dir", type=str, default="pixsoma_artifacts", help="Directory for .bin, .wgsl stub, and report JSON")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_suite(parse_args())
