#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""CLOB v2 zero-pixel optical cartridge extractor and strict binary codec (#1054).

Matches `crates/foreplay-render/src/clob_v2.rs` byte-for-byte:
- Header (16 B): `<8sHHI` = magic (`b"FPCLOB02"`), version (`2`), flags (`0`), IEEE CRC-32.
- Payload (1,796 B): `<24f 65f 64f HHff4f4B 66f 32f 19f 27f 48f 24f 36f 36f`
- Total: 1,812 B (`12,432 + 1,812 = 14,244 <= 16,384` SRAM budget with `FPCINE01`).

All 12 descriptors are real, physics-based, zero-pixel statistical extractors:
1. `temporal_grain_psd` (24): flat-masked, cut-skipped consecutive-pair grain PSD
   across 3 luma bands x 4 radial frequency rings (`rfft2` shifted on axis 0) x 2 lags.
2. `radial_mtf_ca` (65): vignette-invariant high-frequency edge-spread energy across
   5 rings x 3 channels x 4 octave taps + 5 lateral CA `(R-G, B-G)` radial edge shifts.
3. `highlight_chroma_path` (64): CIE 1976 `u'v'` `(du', dv', purity_slope, var)` across
   16 luminance bins in `Y in [0.5, 1.0]`.
4. `shadow_floor` (32 B): 1st percentile `floor_u16`, empty-bin `skip_u16 <= floor_u16`,
   Shannon `lsb_entropy` (`[0, 1]` bits/pixel), `toe_ev`, 4 piecewise percentile slopes,
   and 4 diagnostic flag bytes.
5. `key_light_dipole` (66): low-frequency gradient/structure-tensor 8x8 polar histogram
   + vertical and horizontal luminance tilts.
6. `shutter_psf` (32): temporal-difference gradient anisotropy (parallel vs orthogonal)
   across 8 speed bins.
7. `moffat_glare` (19): bright-core (>p98) Moffat halo fit per R/G/B channel + veil floor.
8. `spatial_psd_beta` (27): DC-removed, 2D Hann-windowed `rfft2` log-log `1/f^beta`
   slope, curvature, and break frequency across 3 tonal zones x 3 channels.
9. `clarity_tensor` (48): 4-octave DoG/box ratio `(p10, p50, p90)` across 4 luma bins.
10. `aspect_vignette` (24): radial luminance falloff `(c0..c3)` + RGB edge tint written
    into the nearest aspect slot (`0`: `16:9`, `1`: `1.85`, `2`: `2.39`).
11. `gate_weave_psd` (36): global phase-correlation `(dx, dy, dtheta)` PSD across
    12 frequency bins x 3 axes.
12. `cut_cadence_ev` (36): shot-cut Weibull `(k, lam)` MLE + real 4x4 EV Markov matrix
    + real 4x4 CCT Markov matrix + cut rate & mean |dEV| jump.

Pure Python stdlib fallback with `ffmpeg` (`rgb48le`) pipe decoding is always available;
`numpy` and `OpenEXR` accelerate decoding and vectorized extraction when installed.
"""

from __future__ import annotations

import argparse
import cmath
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple
import zlib

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - optional
    np = None  # type: ignore

try:
    import OpenEXR  # type: ignore
    import Imath  # type: ignore
except ImportError:  # pragma: no cover - optional
    OpenEXR = None  # type: ignore
    Imath = None  # type: ignore

CLOB_V2_MAGIC = b"FPCLOB02"
CLOB_V2_VERSION = 2
CLOB_V2_FLAGS = 0
FPCINE01_BYTES = 12_432
MAX_SRAM_BYTES = 16_384

TEMPORAL_GRAIN_PSD_LEN = 24
RADIAL_MTF_CA_LEN = 65
HIGHLIGHT_CHROMA_PATH_LEN = 64
KEY_LIGHT_DIPOLE_LEN = 66
SHUTTER_PSF_LEN = 32
MOFFAT_GLARE_LEN = 19
SPATIAL_PSD_BETA_LEN = 27
CLARITY_TENSOR_LEN = 48
ASPECT_VIGNETTE_LEN = 24
GATE_WEAVE_PSD_LEN = 36
CUT_CADENCE_EV_LEN = 36

HEADER_STRUCT = struct.Struct("<8sHHI")
SHADOW_FLOOR_STRUCT = struct.Struct("<HHff4f4B")
PAYLOAD_STRUCT = struct.Struct(
    "<"
    f"{TEMPORAL_GRAIN_PSD_LEN}f"
    f"{RADIAL_MTF_CA_LEN}f"
    f"{HIGHLIGHT_CHROMA_PATH_LEN}f"
    "HHff4f4B"
    f"{KEY_LIGHT_DIPOLE_LEN}f"
    f"{SHUTTER_PSF_LEN}f"
    f"{MOFFAT_GLARE_LEN}f"
    f"{SPATIAL_PSD_BETA_LEN}f"
    f"{CLARITY_TENSOR_LEN}f"
    f"{ASPECT_VIGNETTE_LEN}f"
    f"{GATE_WEAVE_PSD_LEN}f"
    f"{CUT_CADENCE_EV_LEN}f"
)

CLOB_V2_HEADER_BYTES = HEADER_STRUCT.size
CLOB_V2_PAYLOAD_BYTES = PAYLOAD_STRUCT.size
CLOB_V2_TOTAL_BYTES = CLOB_V2_HEADER_BYTES + CLOB_V2_PAYLOAD_BYTES

if CLOB_V2_HEADER_BYTES != 16:
    raise RuntimeError(f"invalid CLOB v2 header size: {CLOB_V2_HEADER_BYTES}")
if SHADOW_FLOOR_STRUCT.size != 32:
    raise RuntimeError(f"invalid ShadowFloor32 size: {SHADOW_FLOOR_STRUCT.size}")
if CLOB_V2_PAYLOAD_BYTES != 1_796:
    raise RuntimeError(f"invalid CLOB v2 payload size: {CLOB_V2_PAYLOAD_BYTES}")
if CLOB_V2_TOTAL_BYTES != 1_812:
    raise RuntimeError(f"invalid CLOB v2 total size: {CLOB_V2_TOTAL_BYTES}")
if FPCINE01_BYTES + CLOB_V2_TOTAL_BYTES != 14_244 or 14_244 > MAX_SRAM_BYTES:
    raise RuntimeError("invalid combined SRAM budget")

F32_MAX = 3.4028234663852886e38
CUT_LUMA_DELTA_THRESH = 0.12
DEFAULT_FPS = 24.0
MAX_FRAMES = 64
MAX_PURE_PY_DIM = 128
CANONICAL_ASPECTS = (16.0 / 9.0, 1.85, 2.39)
D65_U_PRIME = 0.19783982482140777
D65_V_PRIME = 0.46833630293240974


@dataclass(frozen=True)
class ShadowFloor32:
    floor_u16: int
    skip_u16: int
    lsb_entropy: float
    toe_ev: float
    slopes: Tuple[float, float, float, float]
    flags: Tuple[int, int, int, int]


@dataclass(frozen=True)
class ClobV2:
    temporal_grain_psd: Tuple[float, ...]
    radial_mtf_ca: Tuple[float, ...]
    highlight_chroma_path: Tuple[float, ...]
    shadow_floor: ShadowFloor32
    key_light_dipole: Tuple[float, ...]
    shutter_psf: Tuple[float, ...]
    moffat_glare: Tuple[float, ...]
    spatial_psd_beta: Tuple[float, ...]
    clarity_tensor: Tuple[float, ...]
    aspect_vignette: Tuple[float, ...]
    gate_weave_psd: Tuple[float, ...]
    cut_cadence_ev: Tuple[float, ...]


def ieee_crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFF_FFFF


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return 0.0
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _check_floats(name: str, values: Sequence[float], expected_len: int) -> Tuple[float, ...]:
    if len(values) != expected_len:
        raise ValueError(f"{name}: got {len(values)} floats, expected {expected_len}")
    out: List[float] = []
    for idx, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv) or abs(fv) > F32_MAX:
            raise ValueError(f"non-finite or out-of-range f32 in {name}[{idx}]")
        out.append(fv)
    return tuple(out)


def _check_non_negative_floats(name: str, values: Sequence[float]) -> None:
    for idx, v in enumerate(values):
        if v < 0.0:
            raise ValueError(f"negative value {v} in non-negative field {name}[{idx}]")


def _check_u_int(name: str, val: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= hi):
        raise ValueError(f"{name} out of range: {val!r}")
    return val


def _check_shadow_floor(sf: ShadowFloor32) -> ShadowFloor32:
    floor_u16 = _check_u_int("shadow_floor.floor_u16", sf.floor_u16, 0xFFFF)
    skip_u16 = _check_u_int("shadow_floor.skip_u16", sf.skip_u16, 0xFFFF)
    if skip_u16 > floor_u16:
        raise ValueError(
            f"shadow_floor.skip_u16 ({skip_u16}) exceeds shadow_floor.floor_u16 ({floor_u16})"
        )
    lsb_entropy = float(sf.lsb_entropy)
    toe_ev = float(sf.toe_ev)
    if not math.isfinite(lsb_entropy) or abs(lsb_entropy) > F32_MAX:
        raise ValueError("non-finite or out-of-range f32 in shadow_floor.lsb_entropy")
    if not (0.0 <= lsb_entropy <= 16.0):
        raise ValueError(f"shadow_floor.lsb_entropy out of domain [0, 16]: {lsb_entropy}")
    if not math.isfinite(toe_ev) or abs(toe_ev) > F32_MAX:
        raise ValueError("non-finite or out-of-range f32 in shadow_floor.toe_ev")
    if not (-32.0 <= toe_ev <= 16.0):
        raise ValueError(f"shadow_floor.toe_ev out of domain [-32, 16]: {toe_ev}")
    slopes = _check_floats("shadow_floor.slopes", sf.slopes, 4)
    _check_non_negative_floats("shadow_floor.slopes", slopes)
    if len(sf.flags) != 4:
        raise ValueError(f"shadow_floor.flags: got {len(sf.flags)} bytes, expected 4")
    flags = tuple(_check_u_int(f"shadow_floor.flags[{idx}]", b, 0xFF) for idx, b in enumerate(sf.flags))
    return ShadowFloor32(
        floor_u16=floor_u16,
        skip_u16=skip_u16,
        lsb_entropy=lsb_entropy,
        toe_ev=toe_ev,
        slopes=(slopes[0], slopes[1], slopes[2], slopes[3]),
        flags=(flags[0], flags[1], flags[2], flags[3]),
    )


def _check_domain_bounds(
    temporal: Tuple[float, ...],
    weave: Tuple[float, ...],
    cadence: Tuple[float, ...],
) -> None:
    _check_non_negative_floats("temporal_grain_psd", temporal)
    _check_non_negative_floats("gate_weave_psd", weave)
    k, lam = cadence[0], cadence[1]
    if (k != 0.0 or lam != 0.0) and (k <= 0.0 or lam <= 0.0):
        raise ValueError(
            f"cut_cadence_ev Weibull (k, lam) must both be > 0 when non-zero, got ({k}, {lam})"
        )


def encode_clob_v2(c: ClobV2) -> bytes:
    """Serialize and validate a `ClobV2` cartridge to exact `1,812 B` little-endian binary."""
    temporal = _check_floats("temporal_grain_psd", c.temporal_grain_psd, TEMPORAL_GRAIN_PSD_LEN)
    mtf = _check_floats("radial_mtf_ca", c.radial_mtf_ca, RADIAL_MTF_CA_LEN)
    chroma = _check_floats("highlight_chroma_path", c.highlight_chroma_path, HIGHLIGHT_CHROMA_PATH_LEN)
    sf = _check_shadow_floor(c.shadow_floor)
    dipole = _check_floats("key_light_dipole", c.key_light_dipole, KEY_LIGHT_DIPOLE_LEN)
    shutter = _check_floats("shutter_psf", c.shutter_psf, SHUTTER_PSF_LEN)
    moffat = _check_floats("moffat_glare", c.moffat_glare, MOFFAT_GLARE_LEN)
    beta = _check_floats("spatial_psd_beta", c.spatial_psd_beta, SPATIAL_PSD_BETA_LEN)
    clarity = _check_floats("clarity_tensor", c.clarity_tensor, CLARITY_TENSOR_LEN)
    vig = _check_floats("aspect_vignette", c.aspect_vignette, ASPECT_VIGNETTE_LEN)
    weave = _check_floats("gate_weave_psd", c.gate_weave_psd, GATE_WEAVE_PSD_LEN)
    cadence = _check_floats("cut_cadence_ev", c.cut_cadence_ev, CUT_CADENCE_EV_LEN)
    _check_domain_bounds(temporal, weave, cadence)

    payload = PAYLOAD_STRUCT.pack(
        *temporal,
        *mtf,
        *chroma,
        sf.floor_u16,
        sf.skip_u16,
        sf.lsb_entropy,
        sf.toe_ev,
        *sf.slopes,
        *sf.flags,
        *dipole,
        *shutter,
        *moffat,
        *beta,
        *clarity,
        *vig,
        *weave,
        *cadence,
    )
    if len(payload) != CLOB_V2_PAYLOAD_BYTES:
        raise RuntimeError(f"internal payload size mismatch: {len(payload)}")
    crc = ieee_crc32(payload)
    header = HEADER_STRUCT.pack(CLOB_V2_MAGIC, CLOB_V2_VERSION, CLOB_V2_FLAGS, crc)
    out = header + payload
    if len(out) != CLOB_V2_TOTAL_BYTES:
        raise RuntimeError(f"internal total size mismatch: {len(out)}")
    return out


def decode_clob_v2(raw: bytes) -> ClobV2:
    """Strictly decode and validate a `CLOB` v2 binary cartridge."""
    if len(raw) != CLOB_V2_TOTAL_BYTES:
        raise ValueError(f"invalid CLOB v2 length: got {len(raw)} B, expected {CLOB_V2_TOTAL_BYTES} B")

    magic, version, flags, header_crc = HEADER_STRUCT.unpack_from(raw, 0)
    if magic != CLOB_V2_MAGIC:
        raise ValueError(f"invalid CLOB v2 magic: {magic!r}")
    if version != CLOB_V2_VERSION:
        raise ValueError(f"unsupported CLOB v2 version: got {version}, expected {CLOB_V2_VERSION}")
    if flags != CLOB_V2_FLAGS:
        raise ValueError(f"invalid CLOB v2 header flags: {flags:#06x} (expected 0)")

    payload = raw[CLOB_V2_HEADER_BYTES:]
    actual_crc = ieee_crc32(payload)
    if actual_crc != header_crc:
        raise ValueError(f"CLOB v2 CRC-32 mismatch: header={header_crc:#010x}, computed={actual_crc:#010x}")

    vals = PAYLOAD_STRUCT.unpack(payload)
    pos = 0

    def take(n: int, name: str) -> Tuple[float, ...]:
        nonlocal pos
        chunk = vals[pos : pos + n]
        pos += n
        return _check_floats(name, chunk, n)

    temporal = take(TEMPORAL_GRAIN_PSD_LEN, "temporal_grain_psd")
    mtf = take(RADIAL_MTF_CA_LEN, "radial_mtf_ca")
    chroma = take(HIGHLIGHT_CHROMA_PATH_LEN, "highlight_chroma_path")

    floor_u16, skip_u16, lsb_entropy, toe_ev = vals[pos : pos + 4]
    pos += 4
    slopes = vals[pos : pos + 4]
    pos += 4
    sf_flags = vals[pos : pos + 4]
    pos += 4
    sf = _check_shadow_floor(
        ShadowFloor32(
            floor_u16=int(floor_u16),
            skip_u16=int(skip_u16),
            lsb_entropy=float(lsb_entropy),
            toe_ev=float(toe_ev),
            slopes=(float(slopes[0]), float(slopes[1]), float(slopes[2]), float(slopes[3])),
            flags=(int(sf_flags[0]), int(sf_flags[1]), int(sf_flags[2]), int(sf_flags[3])),
        )
    )

    dipole = take(KEY_LIGHT_DIPOLE_LEN, "key_light_dipole")
    shutter = take(SHUTTER_PSF_LEN, "shutter_psf")
    moffat = take(MOFFAT_GLARE_LEN, "moffat_glare")
    beta = take(SPATIAL_PSD_BETA_LEN, "spatial_psd_beta")
    clarity = take(CLARITY_TENSOR_LEN, "clarity_tensor")
    vig = take(ASPECT_VIGNETTE_LEN, "aspect_vignette")
    weave = take(GATE_WEAVE_PSD_LEN, "gate_weave_psd")
    cadence = take(CUT_CADENCE_EV_LEN, "cut_cadence_ev")
    _check_domain_bounds(temporal, weave, cadence)
    if pos != len(vals):
        raise RuntimeError(f"internal payload unpack cursor mismatch: {pos} != {len(vals)}")

    return ClobV2(
        temporal_grain_psd=temporal,
        radial_mtf_ca=mtf,
        highlight_chroma_path=chroma,
        shadow_floor=sf,
        key_light_dipole=dipole,
        shutter_psf=shutter,
        moffat_glare=moffat,
        spatial_psd_beta=beta,
        clarity_tensor=clarity,
        aspect_vignette=vig,
        gate_weave_psd=weave,
        cut_cadence_ev=cadence,
    )


def neutral_identity() -> ClobV2:
    mtf = [0.0] * RADIAL_MTF_CA_LEN
    for ring in range(5):
        for ch in range(3):
            mtf[ring * 12 + ch * 4] = 1.0
    vig = [0.0] * ASPECT_VIGNETTE_LEN
    vig[0], vig[1] = 16.0 / 9.0, 1.0
    vig[8], vig[9] = 1.85, 1.0
    vig[16], vig[17] = 2.39, 1.0
    cadence = [0.0] * CUT_CADENCE_EV_LEN
    cadence[0], cadence[1] = 1.5, 4.0
    return ClobV2(
        temporal_grain_psd=tuple([0.0] * TEMPORAL_GRAIN_PSD_LEN),
        radial_mtf_ca=tuple(mtf),
        highlight_chroma_path=tuple([0.0] * HIGHLIGHT_CHROMA_PATH_LEN),
        shadow_floor=ShadowFloor32(0, 0, 0.0, -6.0, (1.0, 1.0, 1.0, 1.0), (0, 0, 0, 0)),
        key_light_dipole=tuple([0.0] * KEY_LIGHT_DIPOLE_LEN),
        shutter_psf=tuple([0.0] * SHUTTER_PSF_LEN),
        moffat_glare=tuple([0.0] * MOFFAT_GLARE_LEN),
        spatial_psd_beta=tuple([0.0] * SPATIAL_PSD_BETA_LEN),
        clarity_tensor=tuple([0.0] * CLARITY_TENSOR_LEN),
        aspect_vignette=tuple(vig),
        gate_weave_psd=tuple([0.0] * GATE_WEAVE_PSD_LEN),
        cut_cadence_ev=tuple(cadence),
    )


def build_smoke_cartridge() -> ClobV2:
    """Deterministic synthetic optical cartridge exercising every `CLOB` v2 slot."""
    return ClobV2(
        temporal_grain_psd=tuple(i * 0.0125 + 0.001 for i in range(TEMPORAL_GRAIN_PSD_LEN)),
        radial_mtf_ca=tuple(1.0 - i * 0.01 for i in range(RADIAL_MTF_CA_LEN)),
        highlight_chroma_path=tuple((i - 32) * 0.0025 for i in range(HIGHLIGHT_CHROMA_PATH_LEN)),
        shadow_floor=ShadowFloor32(
            floor_u16=64,
            skip_u16=3,
            lsb_entropy=0.94,
            toe_ev=-7.25,
            slopes=(0.42, 0.78, 1.01, 1.15),
            flags=(0x01, 0x02, 0x04, 0x80),
        ),
        key_light_dipole=tuple(math.sin(i * 0.37) for i in range(KEY_LIGHT_DIPOLE_LEN)),
        shutter_psf=tuple(i * 0.0625 for i in range(SHUTTER_PSF_LEN)),
        moffat_glare=tuple(0.05 + i * 0.03 for i in range(MOFFAT_GLARE_LEN)),
        spatial_psd_beta=tuple(-1.8 + i * 0.05 for i in range(SPATIAL_PSD_BETA_LEN)),
        clarity_tensor=tuple(i * 0.02 - 0.1 for i in range(CLARITY_TENSOR_LEN)),
        aspect_vignette=tuple(0.1 * i + 0.5 for i in range(ASPECT_VIGNETTE_LEN)),
        gate_weave_psd=tuple(i * 0.0015 for i in range(GATE_WEAVE_PSD_LEN)),
        cut_cadence_ev=tuple(0.25 * i + 0.125 for i in range(CUT_CADENCE_EV_LEN)),
    )


# ---------------------------------------------------------------------------
# Media discovery & decoding (OpenEXR, numpy, 8/16-bit PPM, ffmpeg rgb48le)
# ---------------------------------------------------------------------------


def _find_tool(name: str) -> Optional[str]:
    hb = Path(f"/opt/homebrew/bin/{name}")
    if hb.is_file():
        return str(hb)
    return shutil.which(name)


def _probe_media(path: Path) -> Tuple[int, int, float]:
    ffprobe = _find_tool("ffprobe")
    if ffprobe is None:
        raise RuntimeError(f"ffprobe is required to inspect media dimensions for {path}")
    res = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {res.stderr.strip()}")
    data = json.loads(res.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise ValueError(f"No video/image stream found in {path}")
    st = streams[0]
    w = int(st.get("width", 0))
    h = int(st.get("height", 0))
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid media dimensions in {path}: {w}x{h}")
    fps = DEFAULT_FPS
    rate_str = str(st.get("r_frame_rate", ""))
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if num > 0.0 and den > 0.0 and math.isfinite(num / den):
                fps = _clamp(num / den, 1.0, 240.0)
        except ValueError:
            pass
    elif rate_str:
        try:
            val = float(rate_str)
            if val > 0.0 and math.isfinite(val):
                fps = _clamp(val, 1.0, 240.0)
        except ValueError:
            pass
    return w, h, fps


def _decode_via_ffmpeg(
    path: Path, max_frames: int = MAX_FRAMES
) -> Tuple[List[Tuple[int, int, List[float]]], float]:
    ffmpeg = _find_tool("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(f"ffmpeg is required to decode {path} without OpenEXR")
    w, h, fps = _probe_media(path)
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-frames:v",
        str(max_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed decoding {path}: {err}")
    frame_bytes = w * h * 3 * 2
    n_frames = len(res.stdout) // frame_bytes
    if n_frames <= 0:
        raise ValueError(f"ffmpeg produced 0 frames from {path} ({w}x{h})")
    inv = 1.0 / 65535.0
    frames: List[Tuple[int, int, List[float]]] = []
    if np is not None:
        arr = np.frombuffer(res.stdout[: n_frames * frame_bytes], dtype="<u2")
        arr = arr.reshape((n_frames, h, w, 3)).astype(np.float32) * inv
        for i in range(n_frames):
            frames.append((w, h, arr[i]))  # type: ignore[arg-type]
    else:
        fmt = f"<{w * h * 3}H"
        for i in range(n_frames):
            start = i * frame_bytes
            vals = struct.unpack_from(fmt, res.stdout, start)
            frames.append((w, h, [v * inv for v in vals]))
    return frames, fps


def _load_exr_rgb(path: Path):
    if OpenEXR is None or Imath is None or np is None:
        raise RuntimeError("OpenEXR and numpy are required for native EXR loading")
    exr = OpenEXR.InputFile(str(path))
    try:
        header = exr.header()
        channels = header.get("channels") or {}
        missing = [c for c in ("R", "G", "B") if c not in channels]
        if missing:
            raise ValueError(f"EXR {path} missing required channels: {missing}")
        dw = header["dataWindow"]
        w = int(dw.max.x - dw.min.x + 1)
        h = int(dw.max.y - dw.min.y + 1)
        if w <= 0 or h <= 0:
            raise ValueError(f"EXR {path} has invalid dataWindow dimensions: {w}x{h}")
        pt = Imath.PixelType(Imath.PixelType.FLOAT)
        expected = w * h * 4
        r_buf = exr.channel("R", pt)
        g_buf = exr.channel("G", pt)
        b_buf = exr.channel("B", pt)
        if len(r_buf) != expected or len(g_buf) != expected or len(b_buf) != expected:
            raise ValueError(f"EXR {path} channel payload length mismatch for {w}x{h}")
        r = np.frombuffer(r_buf, dtype=np.float32).reshape((h, w))
        g = np.frombuffer(g_buf, dtype=np.float32).reshape((h, w))
        b = np.frombuffer(b_buf, dtype=np.float32).reshape((h, w))
        return np.stack([r, g, b], axis=-1).copy()
    finally:
        exr.close()


def _load_ppm_rgb(path: Path) -> Tuple[int, int, List[float]]:
    data = path.read_bytes()
    if not data.startswith(b"P6"):
        raise ValueError(f"Unsupported PPM format in {path}")
    idx = 2
    tokens: List[bytes] = []
    while len(tokens) < 3:
        while idx < len(data) and data[idx : idx + 1].isspace():
            idx += 1
        if idx >= len(data):
            raise ValueError(f"Truncated PPM header in {path}")
        if data[idx : idx + 1] == b"#":
            while idx < len(data) and data[idx : idx + 1] != b"\n":
                idx += 1
            continue
        start = idx
        while idx < len(data) and not data[idx : idx + 1].isspace():
            idx += 1
        tokens.append(data[start:idx])
    w, h, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
    if w <= 0 or h <= 0 or not (1 <= maxval <= 65535):
        raise ValueError(
            f"Unsupported or invalid PPM dimensions/maxval in {path}: {w}x{h} maxval={maxval}"
        )
    if idx < len(data) and data[idx : idx + 2] == b"\r\n":
        idx += 2
    else:
        idx += 1
    inv = 1.0 / float(maxval)
    raw = data[idx:]
    if maxval <= 255:
        need = w * h * 3
        if len(raw) < need:
            raise ValueError(f"Truncated 8-bit PPM payload in {path}: got {len(raw)}, need {need}")
        return w, h, [b * inv for b in raw[:need]]
    need = w * h * 3 * 2
    if len(raw) < need:
        raise ValueError(f"Truncated 16-bit PPM payload in {path}: got {len(raw)}, need {need}")
    vals = struct.unpack_from(f">{w * h * 3}H", raw, 0)
    return w, h, [v * inv for v in vals]


def _validate_same_shapes_py(frames: Sequence[Tuple[int, int, List[float]]]) -> Tuple[int, int]:
    if not frames:
        raise ValueError("No readable RGB frames found")
    w0, h0, p0 = frames[0]
    if w0 <= 0 or h0 <= 0 or len(p0) != w0 * h0 * 3:
        raise ValueError(f"Invalid frame shape ({h0}, {w0}, 3) / payload {len(p0)}")
    for i, (w, h, p) in enumerate(frames[1:], start=1):
        if (w, h) != (w0, h0) or len(p) != w0 * h0 * 3:
            raise ValueError(
                f"Inconsistent frame shape at index {i}: got ({h}, {w}, 3), expected ({h0}, {w0}, 3)"
            )
    return w0, h0


def _validate_same_shapes_np(frames: Sequence["np.ndarray"]) -> Tuple[int, int]:
    if not frames:
        raise ValueError("No readable RGB frames found")
    if frames[0].ndim != 3 or frames[0].shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) frame, got {frames[0].shape}")
    h0, w0, _ = frames[0].shape
    if h0 <= 0 or w0 <= 0:
        raise ValueError(f"Invalid empty frame shape: {frames[0].shape}")
    for i, f in enumerate(frames[1:], start=1):
        if f.shape != (h0, w0, 3):
            raise ValueError(
                f"Inconsistent frame shape at index {i}: got {f.shape}, expected {(h0, w0, 3)}"
            )
    return w0, h0


def extract_from_directory(input_dir: Path) -> ClobV2:
    """Extract a `CLOB` v2 optical cartridge from frames or video in `input_dir`."""
    if not input_dir.exists():
        raise ValueError(f"Input path does not exist: {input_dir}")

    if input_dir.is_file():
        suffix = input_dir.suffix.lower()
        if suffix in (".mp4", ".mkv", ".mov", ".exr", ".png"):
            decoded, fps = _decode_via_ffmpeg(input_dir, MAX_FRAMES)
            if np is not None:
                arrs = [f[2] for f in decoded]
                _validate_same_shapes_np(arrs)
                return _extract_with_numpy(arrs, fps=fps)
            _validate_same_shapes_py(decoded)
            return _extract_pure_python(decoded, fps=fps)
        if suffix == ".ppm":
            frame = _load_ppm_rgb(input_dir)
            if np is not None:
                w, h, pix = frame
                arr = np.asarray(pix, dtype=np.float32).reshape((h, w, 3))
                return _extract_with_numpy([arr], fps=DEFAULT_FPS)
            return _extract_pure_python([frame], fps=DEFAULT_FPS)
        raise ValueError(f"Unsupported input file type: {input_dir}")

    exr_files = sorted(input_dir.glob("*.exr"))
    npy_files = sorted(input_dir.glob("*.npy"))
    ppm_files = sorted(input_dir.glob("*.ppm"))
    png_files = sorted(input_dir.glob("*.png"))
    vid_files = sorted(
        list(input_dir.glob("*.mp4")) + list(input_dir.glob("*.mkv")) + list(input_dir.glob("*.mov"))
    )

    if exr_files and npy_files:
        raise ValueError(
            f"Refusing mixed .exr ({len(exr_files)}) and .npy ({len(npy_files)}) directory: {input_dir}"
        )

    if exr_files:
        if OpenEXR is not None and Imath is not None and np is not None:
            frames_np = [_load_exr_rgb(p) for p in exr_files[:MAX_FRAMES]]
            _validate_same_shapes_np(frames_np)
            return _extract_with_numpy(frames_np, fps=DEFAULT_FPS)
        if _find_tool("ffmpeg") is None or _find_tool("ffprobe") is None:
            raise RuntimeError(
                "Missing dependencies to decode .exr files: install OpenEXR+numpy or ffmpeg/ffprobe"
            )
        decoded_exr: List[Tuple[int, int, object]] = []
        for p in exr_files[:MAX_FRAMES]:
            fr, _ = _decode_via_ffmpeg(p, max_frames=1)
            decoded_exr.extend(fr)
        if np is not None:
            arrs = [f[2] for f in decoded_exr]
            _validate_same_shapes_np(arrs)  # type: ignore[arg-type]
            return _extract_with_numpy(arrs, fps=DEFAULT_FPS)  # type: ignore[arg-type]
        _validate_same_shapes_py(decoded_exr)  # type: ignore[arg-type]
        return _extract_pure_python(decoded_exr, fps=DEFAULT_FPS)  # type: ignore[arg-type]

    if npy_files:
        if np is None:
            raise RuntimeError("numpy is required to load .npy frame sequences")
        frames_np = []
        for p in npy_files[:MAX_FRAMES]:
            arr = np.asarray(np.load(p), dtype=np.float32)
            if arr.ndim != 3 or arr.shape[2] < 3:
                raise ValueError(f"Invalid .npy frame shape in {p}: {arr.shape}")
            frames_np.append(arr[:, :, :3])
        _validate_same_shapes_np(frames_np)
        return _extract_with_numpy(frames_np, fps=DEFAULT_FPS)

    if ppm_files:
        loaded_ppm = [_load_ppm_rgb(p) for p in ppm_files[:MAX_FRAMES]]
        _validate_same_shapes_py(loaded_ppm)
        if np is not None:
            arrs = [
                np.asarray(pix, dtype=np.float32).reshape((h, w, 3))
                for (w, h, pix) in loaded_ppm
            ]
            return _extract_with_numpy(arrs, fps=DEFAULT_FPS)
        return _extract_pure_python(loaded_ppm, fps=DEFAULT_FPS)

    if png_files:
        if _find_tool("ffmpeg") is None or _find_tool("ffprobe") is None:
            raise RuntimeError("ffmpeg/ffprobe are required to decode .png frames")
        decoded_png: List[Tuple[int, int, object]] = []
        for p in png_files[:MAX_FRAMES]:
            fr, _ = _decode_via_ffmpeg(p, max_frames=1)
            decoded_png.extend(fr)
        if np is not None:
            arrs = [f[2] for f in decoded_png]
            _validate_same_shapes_np(arrs)  # type: ignore[arg-type]
            return _extract_with_numpy(arrs, fps=DEFAULT_FPS)  # type: ignore[arg-type]
        _validate_same_shapes_py(decoded_png)  # type: ignore[arg-type]
        return _extract_pure_python(decoded_png, fps=DEFAULT_FPS)  # type: ignore[arg-type]

    if vid_files:
        decoded_vid, fps = _decode_via_ffmpeg(vid_files[0], max_frames=MAX_FRAMES)
        if np is not None:
            arrs = [f[2] for f in decoded_vid]
            _validate_same_shapes_np(arrs)  # type: ignore[arg-type]
            return _extract_with_numpy(arrs, fps=fps)  # type: ignore[arg-type]
        _validate_same_shapes_py(decoded_vid)  # type: ignore[arg-type]
        return _extract_pure_python(decoded_vid, fps=fps)  # type: ignore[arg-type]

    raise ValueError(
        f"No supported frames (.exr, .npy, .ppm, .png, .mp4, .mkv, .mov) found in {input_dir}"
    )


# ---------------------------------------------------------------------------
# Shared math helpers (pure Python — used by both backends)
# ---------------------------------------------------------------------------


def _solve_linear_system(a: List[List[float]], b: List[float]) -> Optional[List[float]]:
    n = len(b)
    mat = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = col
        best = abs(mat[col][col])
        for row in range(col + 1, n):
            cand = abs(mat[row][col])
            if cand > best:
                best = cand
                pivot = row
        if best < 1e-12:
            return None
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
        diag = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for row in range(n):
            if row == col:
                continue
            factor = mat[row][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    mat[row][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def _nearest_aspect_slot(aspect: float) -> int:
    best_i = 0
    best_d = abs(aspect - CANONICAL_ASPECTS[0])
    for i in range(1, len(CANONICAL_ASPECTS)):
        d = abs(aspect - CANONICAL_ASPECTS[i])
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def _weibull_mle(durations: Sequence[float]) -> Tuple[float, float]:
    valid = [d for d in durations if d > 0.0 and math.isfinite(d)]
    if not valid:
        return (1.0, 1.0)
    total = sum(valid)
    if len(valid) < 2:
        return (1.0, max(1.0, total))
    mean_d = total / len(valid)
    if all(abs(d - mean_d) <= 1e-6 * max(1.0, mean_d) for d in valid):
        return (1.0, max(1.0, mean_d))

    logs = [math.log(d) for d in valid]
    mean_log = sum(logs) / len(logs)

    def score(k: float) -> float:
        s0 = 0.0
        s1 = 0.0
        for d, ld in zip(valid, logs):
            val = math.exp(min(60.0, max(-60.0, k * ld)))
            s0 += val
            s1 += val * ld
        if s0 <= 1e-30:
            return 0.0
        return (1.0 / k) + mean_log - (s1 / s0)

    lo, hi = 0.1, 20.0
    f_lo = score(lo)
    f_hi = score(hi)
    if f_lo * f_hi > 0.0:
        return (1.0, max(1.0, mean_d))
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        fm = score(mid)
        if abs(fm) < 1e-7 or (hi - lo) < 1e-6:
            k = mid
            break
        if f_lo * fm <= 0.0:
            hi = mid
        else:
            lo = mid
            f_lo = fm
    else:
        k = 0.5 * (lo + hi)

    lam_pow = sum(math.exp(min(60.0, max(-60.0, k * ld))) for ld in logs) / len(logs)
    lam = math.pow(max(1e-12, lam_pow), 1.0 / k)
    return (_clamp(k, 0.1, 20.0), _clamp(lam, 1e-3, 1e6))


def _rgb_to_cct_kelvin(r: float, g: float, b: float) -> float:
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    s = x + y + z
    if s <= 1e-8:
        return 5500.0
    cx = x / s
    cy = y / s
    denom = 0.1858 - cy
    if abs(denom) < 1e-6:
        return 5500.0
    n = (cx - 0.3320) / denom
    cct = 449.0 * n * n * n + 3525.0 * n * n + 6823.3 * n + 5520.33
    return _clamp(cct, 1500.0, 20000.0)


def _ev_zone(ev: float) -> int:
    if ev < -2.0:
        return 0
    if ev < 0.0:
        return 1
    if ev < 2.0:
        return 2
    return 3


def _cct_zone(cct: float) -> int:
    if cct < 3500.0:
        return 0
    if cct < 5000.0:
        return 1
    if cct < 6800.0:
        return 2
    return 3


def _row_normalize_4x4(counts: List[List[float]]) -> List[float]:
    out: List[float] = []
    for row in counts:
        s = sum(row)
        if s > 0.0:
            out.extend(v / s for v in row)
        else:
            out.extend([0.0, 0.0, 0.0, 0.0])
    return out


def _build_cut_cadence(
    frame_deltas: Sequence[float],
    frame_means_rgb: Sequence[Tuple[float, float, float]],
    fps: float,
) -> List[float]:
    n = len(frame_means_rgb)
    evs = [
        math.log2(max(1e-6, (0.2126 * r + 0.7152 * g + 0.0722 * b) / 0.18))
        for (r, g, b) in frame_means_rgb
    ]
    ccts = [_rgb_to_cct_kelvin(r, g, b) for (r, g, b) in frame_means_rgb]

    cuts: List[int] = []
    for i, dl in enumerate(frame_deltas):
        if dl > CUT_LUMA_DELTA_THRESH:
            cuts.append(i + 1)

    shot_durations: List[float] = []
    if n > 0:
        prev = 0
        for c in cuts:
            shot_durations.append(max(1, c - prev) / max(1e-3, fps))
            prev = c
        shot_durations.append(max(1, n - prev) / max(1e-3, fps))
    k, lam = _weibull_mle(shot_durations)

    ev_mat = [[0.0] * 4 for _ in range(4)]
    cct_mat = [[0.0] * 4 for _ in range(4)]
    for t in range(max(0, n - 1)):
        ev_mat[_ev_zone(evs[t])][_ev_zone(evs[t + 1])] += 1.0
        cct_mat[_cct_zone(ccts[t])][_cct_zone(ccts[t + 1])] += 1.0

    total_dur = max(1e-6, n / max(1e-3, fps))
    cut_rate = len(cuts) / total_dur
    if cuts:
        mean_dev = sum(abs(evs[c] - evs[c - 1]) for c in cuts) / len(cuts)
    else:
        mean_dev = 0.0

    out = [0.0] * CUT_CADENCE_EV_LEN
    out[0] = k
    out[1] = lam
    out[2:18] = _row_normalize_4x4(ev_mat)
    out[18:34] = _row_normalize_4x4(cct_mat)
    out[34] = _clamp(cut_rate, 0.0, 240.0)
    out[35] = _clamp(mean_dev, 0.0, 32.0)
    return out


def _shadow_floor_from_sorted_codes(sorted_codes: Sequence[int]) -> ShadowFloor32:
    n = len(sorted_codes)
    if n == 0:
        return ShadowFloor32(0, 0, 0.0, -6.0, (0.0, 0.0, 0.0, 0.0), (0, 0, 0, 0))

    def pct(q: float) -> int:
        idx = min(n - 1, max(0, int(round(q * (n - 1)))))
        return int(sorted_codes[idx])

    floor_u16 = pct(0.01)
    upper = min(128, floor_u16)
    if upper > 0:
        present = set()
        for code in sorted_codes:
            if code >= upper:
                break
            present.add(code)
        skip_u16 = upper - len(present)
    else:
        skip_u16 = 0
    if skip_u16 > floor_u16:
        skip_u16 = floor_u16

    # 1-bit LSB Shannon entropy in [0.0, 1.0] bits/pixel over shadow window.
    p10 = pct(0.10)
    win_hi = max(floor_u16 * 2, p10)
    ones = 0
    cnt = 0
    for code in sorted_codes:
        if code > win_hi:
            break
        ones += code & 1
        cnt += 1
    if cnt == 0:
        for code in sorted_codes:
            ones += code & 1
        cnt = n
    p1 = ones / float(cnt)
    p0 = 1.0 - p1
    lsb_entropy = 0.0
    if p0 > 0.0:
        lsb_entropy -= p0 * math.log2(p0)
    if p1 > 0.0:
        lsb_entropy -= p1 * math.log2(p1)
    lsb_entropy = _clamp(lsb_entropy, 0.0, 1.0)

    p01_luma = floor_u16 / 65535.0
    toe_ev = _clamp(math.log2(max(1e-6, p01_luma / 0.18)), -32.0, 16.0)

    qs = (0.01, 0.05, 0.15, 0.35, 0.60)
    evs = [math.log2(max(1e-6, max(1, pct(q)) / 65535.0)) for q in qs]
    slopes: List[float] = []
    for i in range(4):
        dq = qs[i + 1] - qs[i]
        de = max(1e-4, evs[i + 1] - evs[i])
        slopes.append(_clamp(dq / de, 0.0, 100.0))

    has_clipped = 1 if sorted_codes[0] == 0 else 0
    has_skip = 1 if skip_u16 > 0 else 0
    has_noise = 1 if lsb_entropy > 0.5 else 0
    has_high = 1 if sorted_codes[-1] >= 65535 else 0

    return ShadowFloor32(
        floor_u16=floor_u16,
        skip_u16=skip_u16,
        lsb_entropy=lsb_entropy,
        toe_ev=toe_ev,
        slopes=(slopes[0], slopes[1], slopes[2], slopes[3]),
        flags=(has_clipped, has_skip, has_noise, has_high),
    )


def _fit_moffat_1d(rs: Sequence[float], prof: Sequence[float]) -> Tuple[float, float, float, float]:
    if not rs or not prof:
        return (0.0, 0.05, 2.0, 0.0)
    max_p = max(prof)
    if max_p <= 1e-6:
        return (0.0, 0.05, 2.0, 0.0)
    best_err = float("inf")
    best = (max_p, 0.1, 2.0)
    for alpha in (0.02, 0.05, 0.1, 0.2, 0.4, 0.8):
        inv_a2 = 1.0 / (alpha * alpha)
        for beta in (1.0, 1.5, 2.0, 3.0, 4.5, 6.0):
            basis = [math.pow(1.0 + r * r * inv_a2, -beta) for r in rs]
            denom = sum(b * b for b in basis)
            if denom <= 1e-12:
                continue
            amp = max(0.0, sum(p * b for p, b in zip(prof, basis)) / denom)
            err = sum((p - amp * b) ** 2 for p, b in zip(prof, basis))
            if err < best_err:
                best_err = err
                best = (amp, alpha, beta)
    amp, alpha, beta = best
    tail_start = max(0, (2 * len(prof)) // 3)
    tail = sum(prof[tail_start:]) / max(1, len(prof) - tail_start)
    tail_ratio = _clamp(tail / max(1e-6, amp), 0.0, 4.0)
    return (_clamp(amp, 0.0, 64.0), alpha, beta, tail_ratio)


def _fit_log_psd_slope(freqs: Sequence[float], powers: Sequence[float]) -> Tuple[float, float, float]:
    pts = [(math.log(f), math.log(p)) for f, p in zip(freqs, powers) if f > 0.0 and p > 1e-18]
    if len(pts) < 3:
        return (0.0, 0.0, 0.0)
    # Quadratic OLS: y = c0 + c1 * x + c2 * x^2
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    s0 = float(len(pts))
    s1 = sum(xs)
    s2 = sum(x * x for x in xs)
    s3 = sum(x * x * x for x in xs)
    s4 = sum(x * x * x * x for x in xs)
    b0 = sum(ys)
    b1 = sum(x * y for x, y in zip(xs, ys))
    b2 = sum(x * x * y for x, y in zip(xs, ys))
    sol = _solve_linear_system(
        [[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]],
        [b0, b1, b2],
    )
    if sol is None:
        # Fallback to linear fit y = c0 + c1 * x
        denom = s0 * s2 - s1 * s1
        if abs(denom) < 1e-12:
            return (0.0, 0.0, 0.0)
        slope = (s0 * b1 - s1 * b0) / denom
        return (_clamp(-slope, -10.0, 10.0), 0.0, 0.5)
    _, c1, c2 = sol
    # Break frequency = frequency bin with largest slope change
    best_idx = len(pts) // 2
    best_jump = -1.0
    for i in range(1, len(pts) - 1):
        sl_l = (ys[i] - ys[i - 1]) / max(1e-6, xs[i] - xs[i - 1])
        sl_r = (ys[i + 1] - ys[i]) / max(1e-6, xs[i + 1] - xs[i])
        jump = abs(sl_r - sl_l)
        if jump > best_jump:
            best_jump = jump
            best_idx = i
    break_f = _clamp(math.exp(xs[best_idx]), 0.0, 1.0)
    return (_clamp(-c1, -10.0, 10.0), _clamp(c2, -10.0, 10.0), break_f)


def _fit_vignette_poly(rs_norm: Sequence[float], ratios: Sequence[float]) -> Tuple[float, float, float, float]:
    # Fit L(r)/L(0) = c0 + c1*r^2 + c2*r^4 + c3*r^6
    if len(rs_norm) < 4:
        return (1.0, 0.0, 0.0, 0.0)
    ata = [[0.0] * 4 for _ in range(4)]
    atb = [0.0] * 4
    for r, y in zip(rs_norm, ratios):
        r2 = r * r
        row = (1.0, r2, r2 * r2, r2 * r2 * r2)
        for i in range(4):
            atb[i] += row[i] * y
            for j in range(4):
                ata[i][j] += row[i] * row[j]
    # Tiny ridge for stability on uniform/small synthetic frames
    for i in range(1, 4):
        ata[i][i] += 1e-8
    sol = _solve_linear_system(ata, atb)
    if sol is None:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(_clamp(v, -16.0, 16.0) for v in sol)  # type: ignore[return-value]


def _bin_1d_psd(series: Sequence[float], n_bins: int = 12) -> List[float]:
    n = len(series)
    if n < 2:
        return [0.0] * n_bins
    mean = sum(series) / n
    centered = [x - mean for x in series]
    # Real DFT up to Nyquist
    n_freq = n // 2 + 1
    powers: List[float] = []
    for k in range(n_freq):
        re = 0.0
        im = 0.0
        ang = -2.0 * math.pi * k / n
        for t, v in enumerate(centered):
            a = ang * t
            re += v * math.cos(a)
            im += v * math.sin(a)
        powers.append((re * re + im * im) / n)
    out = [0.0] * n_bins
    counts = [0] * n_bins
    if n_freq == 1:
        out[0] = powers[0]
        return out
    for k, p in enumerate(powers):
        b = min(n_bins - 1, int(k * n_bins / n_freq))
        out[b] += p
        counts[b] += 1
    return [out[b] / counts[b] if counts[b] > 0 else 0.0 for b in range(n_bins)]


def _circular_shift_peak(h0: Sequence[float], h1: Sequence[float]) -> float:
    n = len(h0)
    if n == 0:
        return 0.0
    m0 = sum(h0) / n
    m1 = sum(h1) / n
    a = [v - m0 for v in h0]
    b = [v - m1 for v in h1]
    best_s = 0
    best_c = -1e30
    for s in range(n):
        c = 0.0
        for i in range(n):
            c += a[i] * b[(i + s) % n]
        if c > best_c:
            best_c = c
            best_s = s
    if best_s > n // 2:
        best_s -= n
    # Convert bin shift over [-pi, pi) to radians
    return best_s * (2.0 * math.pi / n)


# ---------------------------------------------------------------------------
# Pure-Python 1D/2D FFT helpers (zero dependencies)
# ---------------------------------------------------------------------------


def _fft1d(vals: List[complex], inverse: bool = False) -> List[complex]:
    n = len(vals)
    if n <= 1:
        return list(vals)
    if n & (n - 1) == 0:
        # Iterative Cooley-Tukey radix-2
        a = list(vals)
        j = 0
        for i in range(1, n):
            bit = n >> 1
            while j & bit:
                j ^= bit
                bit >>= 1
            j ^= bit
            if i < j:
                a[i], a[j] = a[j], a[i]
        sign = 2.0 * math.pi if inverse else -2.0 * math.pi
        size = 2
        while size <= n:
            half = size >> 1
            step = cmath.exp(1j * (sign / size))
            for start in range(0, n, size):
                w = 1.0 + 0.0j
                for k in range(half):
                    u = a[start + k]
                    v = a[start + k + half] * w
                    a[start + k] = u + v
                    a[start + k + half] = u - v
                    w *= step
            size <<= 1
        if inverse:
            inv_n = 1.0 / n
            a = [v * inv_n for v in a]
        return a
    # Direct DFT for non-power-of-2 sizes
    sign = 2.0 * math.pi if inverse else -2.0 * math.pi
    out: List[complex] = []
    inv_n = 1.0 / n if inverse else 1.0
    for k in range(n):
        s = 0.0 + 0.0j
        ang = sign * k / n
        for t, v in enumerate(vals):
            s += v * cmath.exp(1j * (ang * t))
        out.append(s * inv_n)
    return out


def _fft2_py(grid: List[List[complex]], inverse: bool = False) -> List[List[complex]]:
    h = len(grid)
    w = len(grid[0])
    rows = [_fft1d(row, inverse=inverse) for row in grid]
    cols: List[List[complex]] = []
    for x in range(w):
        col = [rows[y][x] for y in range(h)]
        cols.append(_fft1d(col, inverse=inverse))
    return [[cols[x][y] for x in range(w)] for y in range(h)]


def _rfft2_shifted_power_py(mat: List[List[float]]) -> List[List[float]]:
    h = len(mat)
    w = len(mat[0])
    spec = _fft2_py([[complex(v, 0.0) for v in row] for row in mat], inverse=False)
    hw = w // 2 + 1
    shift = h // 2
    out = [[0.0] * hw for _ in range(h)]
    for y in range(h):
        sy = (y + shift) % h
        row = spec[y]
        dst = out[sy]
        for x in range(hw):
            c = row[x]
            dst[x] = c.real * c.real + c.imag * c.imag
    return out


# ---------------------------------------------------------------------------
# NumPy vectorized extractor (all 12 real physics-based signals)
# ---------------------------------------------------------------------------


def _box_blur_np(arr: "np.ndarray", radius: int) -> "np.ndarray":
    if radius <= 0:
        return arr
    h, w = arr.shape
    r = min(radius, max(1, min(h, w) - 1))
    pad_h = np.pad(arr, ((r, r), (0, 0)), mode="edge")
    cs_h = np.concatenate([np.zeros((1, w), dtype=np.float64), np.cumsum(pad_h, axis=0)], axis=0)
    win = 2 * r + 1
    bh = (cs_h[win:, :] - cs_h[:-win, :]) / win
    pad_w = np.pad(bh, ((0, 0), (r, r)), mode="edge")
    cs_w = np.concatenate([np.zeros((h, 1), dtype=np.float64), np.cumsum(pad_w, axis=1)], axis=1)
    return (cs_w[:, win:] - cs_w[:, :-win]) / win


def _grad_np(arr: "np.ndarray") -> Tuple["np.ndarray", "np.ndarray"]:
    gx = np.empty_like(arr)
    gy = np.empty_like(arr)
    gx[:, 1:-1] = 0.5 * (arr[:, 2:] - arr[:, :-2])
    gx[:, 0] = arr[:, 1] - arr[:, 0] if arr.shape[1] > 1 else 0.0
    gx[:, -1] = arr[:, -1] - arr[:, -2] if arr.shape[1] > 1 else 0.0
    gy[1:-1, :] = 0.5 * (arr[2:, :] - arr[:-2, :])
    gy[0, :] = arr[1, :] - arr[0, :] if arr.shape[0] > 1 else 0.0
    gy[-1, :] = arr[-1, :] - arr[-2, :] if arr.shape[0] > 1 else 0.0
    return gx, gy


def _radial_freq_bins_np(h: int, w: int) -> "np.ndarray":
    hw = w // 2 + 1
    fy = (np.arange(h, dtype=np.float64) - (h // 2)) / max(1.0, h * 0.5)
    fx = np.arange(hw, dtype=np.float64) / max(1.0, w * 0.5)
    fr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    return np.clip((fr * 4.0).astype(np.int32), 0, 3)


def _extract_with_numpy(frames: Sequence["np.ndarray"], fps: float = DEFAULT_FPS) -> ClobV2:
    frame_list = [
        np.nan_to_num(np.asarray(f, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        for f in frames
    ]
    w, h = _validate_same_shapes_np(frame_list)[0], frame_list[0].shape[0]
    n_frames = len(frame_list)
    lumas = [0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2] for f in frame_list]
    frame_means_rgb = [
        (float(np.mean(f[:, :, 0])), float(np.mean(f[:, :, 1])), float(np.mean(f[:, :, 2])))
        for f in frame_list
    ]
    frame_deltas = [
        float(np.mean(np.abs(lumas[t + 1] - lumas[t]))) for t in range(max(0, n_frames - 1))
    ]
    is_cut = [d > CUT_LUMA_DELTA_THRESH for d in frame_deltas]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    ny = (yy - (h - 1) * 0.5) / max(1.0, (h - 1) * 0.5)
    nx = (xx - (w - 1) * 0.5) / max(1.0, (w - 1) * 0.5)
    rad = np.sqrt(nx * nx + ny * ny)
    rad_norm = rad / max(1e-6, math.sqrt(2.0))
    freq_rbin = _radial_freq_bins_np(h, w)

    # 1. temporal_grain_psd (3 luma bands x 4 radial rings x 2 lags)
    temporal_acc = np.zeros((3, 4, 2), dtype=np.float64)
    temporal_cnt = np.zeros((3, 2), dtype=np.float64)
    for lag_idx, lag in enumerate((1, 2)):
        for t in range(max(0, n_frames - lag)):
            if any(is_cut[t : t + lag]):
                continue
            d = lumas[t + lag] - lumas[t]
            if float(np.mean(np.abs(d))) > CUT_LUMA_DELTA_THRESH:
                continue
            l_ref = 0.5 * (lumas[t] + lumas[t + lag])
            gx, gy = _grad_np(l_ref)
            gmag = np.sqrt(gx * gx + gy * gy)
            g_p50 = float(np.percentile(gmag, 50))
            flat_thresh = min(0.08, max(1e-4, g_p50))
            flat_mask = gmag <= flat_thresh if g_p50 > 0.0 else np.ones_like(gmag, dtype=bool)
            for band in range(3):
                if band == 0:
                    bmask = flat_mask & (l_ref < 0.25)
                elif band == 1:
                    bmask = flat_mask & (l_ref >= 0.25) & (l_ref <= 0.65)
                else:
                    bmask = flat_mask & (l_ref > 0.65)
                cnt = int(np.count_nonzero(bmask))
                if cnt < 16:
                    continue
                dm = np.zeros_like(d)
                dm[bmask] = d[bmask] - float(np.mean(d[bmask]))
                spec = np.abs(np.fft.fftshift(np.fft.rfft2(dm), axes=0)) ** 2 / float(cnt)
                for rbin in range(4):
                    rm = freq_rbin == rbin
                    if np.any(rm):
                        temporal_acc[band, rbin, lag_idx] += float(np.mean(spec[rm]))
                temporal_cnt[band, lag_idx] += 1.0
    temporal = [0.0] * TEMPORAL_GRAIN_PSD_LEN
    for band in range(3):
        for rbin in range(4):
            for lag_idx in range(2):
                c = temporal_cnt[band, lag_idx]
                if c > 0.0:
                    temporal[band * 8 + rbin * 2 + lag_idx] = max(
                        0.0, float(temporal_acc[band, rbin, lag_idx] / c)
                    )

    # 2. radial_mtf_ca (5 rings x 3 ch x 4 octave taps + 5 lateral CA shifts)
    mtf = [0.0] * RADIAL_MTF_CA_LEN
    f0 = frame_list[0]
    ring_masks = [
        (rad >= ring * 0.2) & ((rad < (ring + 1) * 0.2) if ring < 4 else np.ones_like(rad, dtype=bool))
        for ring in range(5)
    ]
    edge_radial_mag: List[List[np.ndarray]] = [[np.zeros(1) for _ in range(3)] for _ in range(5)]
    rad_safe = np.maximum(rad, 1e-6)
    ux_rad = nx / rad_safe
    uy_rad = ny / rad_safe
    for ch in range(3):
        plane = f0[:, :, ch]
        center_sharp = [1.0] * 4
        for tap, scale in enumerate((1, 2, 4, 8)):
            sm_a = _box_blur_np(plane, scale - 1) if scale > 1 else plane
            sm_b = _box_blur_np(plane, scale)
            hp = sm_a - sm_b
            gx_c, gy_c = _grad_np(sm_a)
            gmag_c = np.sqrt(gx_c * gx_c + gy_c * gy_c)
            local_mean = _box_blur_np(sm_a, max(2, scale * 2))
            local_var = np.maximum(0.0, _box_blur_np(sm_a * sm_a, max(2, scale * 2)) - local_mean * local_mean)
            local_std = np.sqrt(local_var)
            for ring in range(5):
                rm = ring_masks[ring]
                if not np.any(rm):
                    val = 1.0 if tap == 0 else 0.0
                else:
                    e_rms = float(np.sqrt(np.mean(hp[rm] ** 2)))
                    g_rms = float(np.sqrt(np.mean(gmag_c[rm] ** 2)))
                    c_rms = float(np.mean(local_std[rm]))
                    raw_sharp = (0.5 * e_rms + 0.5 * g_rms) / max(1e-5, c_rms) if c_rms > 1e-5 else 0.0
                    if ring == 0:
                        center_sharp[tap] = raw_sharp
                        val = 1.0 if raw_sharp > 1e-6 else (1.0 if tap == 0 else 0.0)
                    else:
                        if center_sharp[tap] > 1e-6:
                            val = _clamp(raw_sharp / center_sharp[tap], 0.0, 2.0)
                        else:
                            val = 1.0 if tap == 0 else 0.0
                mtf[ring * 12 + ch * 4 + tap] = val
        # Radial derivative magnitude for lateral CA edge-centroid
        gx_p, gy_p = _grad_np(plane)
        gr = np.abs(gx_p * ux_rad + gy_p * uy_rad)
        for ring in range(5):
            edge_radial_mag[ring][ch] = gr[ring_masks[ring]]
    for ring in range(5):
        rm = ring_masks[ring]
        if not np.any(rm):
            continue
        r_vals = rad[rm]
        centroids = []
        ok = True
        for ch in range(3):
            w_arr = edge_radial_mag[ring][ch]
            w_sum = float(np.sum(w_arr))
            if w_sum <= 1e-4:
                ok = False
                break
            centroids.append(float(np.sum(w_arr * r_vals) / w_sum))
        if ok:
            dr_rg = centroids[0] - centroids[1]
            dr_bg = centroids[2] - centroids[1]
            mtf[60 + ring] = _clamp(0.5 * (dr_rg - dr_bg), -1.0, 1.0)

    # 3. highlight_chroma_path (16 bins x 4 (du', dv', purity_slope, var) in Y=[0.5, 1.0])
    chroma = [0.0] * HIGHLIGHT_CHROMA_PATH_LEN
    du_bins: List[List[np.ndarray]] = [[] for _ in range(16)]
    dv_bins: List[List[np.ndarray]] = [[] for _ in range(16)]
    y_bins: List[List[np.ndarray]] = [[] for _ in range(16)]
    for f in frame_list[: min(8, n_frames)]:
        r_p, g_p, b_p = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        x_cie = 0.4124564 * r_p + 0.3575761 * g_p + 0.1804375 * b_p
        y_cie = 0.2126729 * r_p + 0.7151522 * g_p + 0.0721750 * b_p
        z_cie = 0.0193339 * r_p + 0.1191920 * g_p + 0.9503041 * b_p
        denom = np.maximum(1e-8, x_cie + 15.0 * y_cie + 3.0 * z_cie)
        du = (4.0 * x_cie / denom) - D65_U_PRIME
        dv = (9.0 * y_cie / denom) - D65_V_PRIME
        mask = (y_cie >= 0.5) & (y_cie <= 1.0)
        if np.any(mask):
            yb = y_cie[mask]
            dub = du[mask]
            dvb = dv[mask]
            bidx = np.clip(((yb - 0.5) * 32.0).astype(np.int32), 0, 15)
            for b in range(16):
                bm = bidx == b
                if np.any(bm):
                    du_bins[b].append(dub[bm])
                    dv_bins[b].append(dvb[bm])
                    y_bins[b].append(yb[bm])
    purities: List[Optional[float]] = [None] * 16
    y_means: List[Optional[float]] = [None] * 16
    for b in range(16):
        if du_bins[b]:
            du_all = np.concatenate(du_bins[b])
            dv_all = np.concatenate(dv_bins[b])
            y_all = np.concatenate(y_bins[b])
            m_du = float(np.mean(du_all))
            m_dv = float(np.mean(dv_all))
            var_uv = float(np.var(du_all) + np.var(dv_all))
            purities[b] = math.sqrt(m_du * m_du + m_dv * m_dv)
            y_means[b] = float(np.mean(y_all))
            chroma[b * 4 + 0] = _clamp(m_du, -1.0, 1.0)
            chroma[b * 4 + 1] = _clamp(m_dv, -1.0, 1.0)
            chroma[b * 4 + 3] = _clamp(var_uv, 0.0, 4.0)
    for b in range(16):
        if purities[b] is None or y_means[b] is None:
            continue
        slope = 0.0
        if b + 1 < 16 and purities[b + 1] is not None and y_means[b + 1] is not None:
            dy = y_means[b + 1] - y_means[b]  # type: ignore[operator]
            if abs(dy) > 1e-6:
                slope = (purities[b + 1] - purities[b]) / dy  # type: ignore[operator]
        elif b > 0 and purities[b - 1] is not None and y_means[b - 1] is not None:
            dy = y_means[b] - y_means[b - 1]  # type: ignore[operator]
            if abs(dy) > 1e-6:
                slope = (purities[b] - purities[b - 1]) / dy  # type: ignore[operator]
        chroma[b * 4 + 2] = _clamp(slope, -16.0, 16.0)

    # 4. shadow_floor (32 B)
    codes_all = np.rint(np.clip(np.concatenate([l.ravel() for l in lumas[: min(8, n_frames)]]), 0.0, 1.0) * 65535.0).astype(np.int32)
    sorted_codes = np.sort(codes_all)
    sf = _shadow_floor_from_sorted_codes(sorted_codes.tolist())

    # 5. key_light_dipole (8x8 polar + vertical tilt + horizontal tilt)
    dipole = [0.0] * KEY_LIGHT_DIPOLE_LEN
    lf = _box_blur_np(lumas[0], max(1, min(h, w) // 16))
    gx_d, gy_d = _grad_np(lf)
    gmag_d = np.sqrt(gx_d * gx_d + gy_d * gy_d)
    total_w = float(np.sum(gmag_d))
    if total_w > 1e-8:
        az = np.arctan2(gy_d, gx_d)
        az_bin = np.clip(((az + math.pi) / (2.0 * math.pi) * 8.0).astype(np.int32), 0, 7)
        r_bin = np.clip((rad_norm * 8.0).astype(np.int32), 0, 7)
        hist = np.zeros((8, 8), dtype=np.float64)
        np.add.at(hist, (az_bin, r_bin), gmag_d)
        hist /= total_w
        dipole[:64] = hist.ravel().tolist()
    mean_l = max(1e-6, float(np.mean(lumas[0])))
    top_l = float(np.mean(lumas[0][: max(1, h // 2), :]))
    bot_l = float(np.mean(lumas[0][h // 2 :, :]))
    left_l = float(np.mean(lumas[0][:, : max(1, w // 2)]))
    right_l = float(np.mean(lumas[0][:, w // 2 :]))
    dipole[64] = _clamp((top_l - bot_l) / mean_l, -2.0, 2.0)
    dipole[65] = _clamp((right_l - left_l) / mean_l, -2.0, 2.0)

    # 6. shutter_psf (8 speed bins x 4 moments)
    shutter = [0.0] * SHUTTER_PSF_LEN
    s_par = [[] for _ in range(8)]
    s_ort = [[] for _ in range(8)]
    s_aniso = [[] for _ in range(8)]
    s_dt = [[] for _ in range(8)]
    for t in range(max(0, n_frames - 1)):
        if is_cut[t]:
            continue
        dt = lumas[t + 1] - lumas[t]
        ref = 0.5 * (lumas[t] + lumas[t + 1])
        gx_r, gy_r = _grad_np(ref)
        gmag_r = np.sqrt(gx_r * gx_r + gy_r * gy_r)
        speed = np.clip(np.abs(dt) / (gmag_r + 0.02), 0.0, 7.999)
        sbin = speed.astype(np.int32)
        denom_g = np.maximum(1e-6, gmag_r)
        ux = gx_r / denom_g
        uy = gy_r / denom_g
        dgx, dgy = _grad_np(dt)
        epar = (dgx * ux + dgy * uy) ** 2
        eort = (-dgx * uy + dgy * ux) ** 2
        aniso = (epar - eort) / (epar + eort + 1e-8)
        for b in range(8):
            bm = sbin == b
            if np.any(bm):
                s_par[b].append(float(np.mean(epar[bm])))
                s_ort[b].append(float(np.mean(eort[bm])))
                s_aniso[b].append(float(np.mean(aniso[bm])))
                s_dt[b].append(float(np.sqrt(np.mean(dt[bm] ** 2))))
    for b in range(8):
        if s_par[b]:
            shutter[b * 4 + 0] = _clamp(sum(s_par[b]) / len(s_par[b]), 0.0, 64.0)
            shutter[b * 4 + 1] = _clamp(sum(s_ort[b]) / len(s_ort[b]), 0.0, 64.0)
            shutter[b * 4 + 2] = _clamp(sum(s_aniso[b]) / len(s_aniso[b]), -1.0, 1.0)
            shutter[b * 4 + 3] = _clamp(sum(s_dt[b]) / len(s_dt[b]), 0.0, 16.0)

    # 7. moffat_glare (3 ch x 6 params + veil floor)
    moffat = [0.0] * MOFFAT_GLARE_LEN
    bright_idx = int(np.argmax([float(np.percentile(l, 99)) for l in lumas]))
    lf_b = lumas[bright_idx]
    fb = frame_list[bright_idx]
    p98 = float(np.percentile(lf_b, 98))
    veil = float(np.percentile(lf_b, 5))
    moffat[18] = _clamp(veil, 0.0, 16.0)
    core_mask = (lf_b > p98) & (lf_b > 0.05)
    if np.any(core_mask):
        w_core = np.maximum(0.0, lf_b[core_mask] - veil)
        w_sum = float(np.sum(w_core))
        if w_sum > 1e-8:
            cx = float(np.sum(nx[core_mask] * w_core) / w_sum)
            cy = float(np.sum(ny[core_mask] * w_core) / w_sum)
        else:
            cx, cy = 0.0, 0.0
        dr = np.sqrt((nx - cx) ** 2 + (ny - cy) ** 2)
        rbins = np.linspace(0.0, max(0.25, float(np.max(dr))), 13)
        rs_mid: List[float] = []
        valid_r_masks: List[np.ndarray] = []
        for i in range(12):
            rm = (dr >= rbins[i]) & (dr < rbins[i + 1])
            if np.any(rm):
                rs_mid.append(0.5 * (float(rbins[i]) + float(rbins[i + 1])))
                valid_r_masks.append(rm)
        for ch in range(3):
            plane = np.maximum(0.0, fb[:, :, ch] - veil)
            prof = [float(np.mean(plane[rm])) for rm in valid_r_masks]
            amp, alpha, beta, tail_ratio = _fit_moffat_1d(rs_mid, prof)
            moffat[ch * 6 + 0] = amp
            moffat[ch * 6 + 1] = alpha
            moffat[ch * 6 + 2] = beta
            moffat[ch * 6 + 3] = _clamp(cx, -1.0, 1.0)
            moffat[ch * 6 + 4] = _clamp(cy, -1.0, 1.0)
            moffat[ch * 6 + 5] = tail_ratio

    # 8. spatial_psd_beta (3 tonal zones x 3 ch x 3 (beta, curv, break_f))
    beta_out = [0.0] * SPATIAL_PSD_BETA_LEN
    wy = np.hanning(h) if h > 1 else np.ones(1)
    wx = np.hanning(w) if w > 1 else np.ones(1)
    win2d = wy[:, None] * wx[None, :]
    fy_s = (np.arange(h, dtype=np.float64) - (h // 2)) / max(1.0, h * 0.5)
    fx_s = np.arange(w // 2 + 1, dtype=np.float64) / max(1.0, w * 0.5)
    fr_s = np.sqrt(fy_s[:, None] ** 2 + fx_s[None, :] ** 2)
    f_edges = np.geomspace(max(1.0 / max(h, w), 1e-3), 1.0, 9)
    l0 = lumas[0]
    zone_masks = [l0 < 0.25, (l0 >= 0.25) & (l0 <= 0.65), l0 > 0.65]
    for z, zmask in enumerate(zone_masks):
        if int(np.count_nonzero(zmask)) < 16:
            continue
        for ch in range(3):
            plane = f0[:, :, ch]
            vals = plane[zmask]
            if float(np.var(vals)) < 1e-10:
                continue
            buf = np.zeros_like(plane)
            buf[zmask] = vals - float(np.mean(vals))
            buf *= win2d
            p2 = np.abs(np.fft.fftshift(np.fft.rfft2(buf), axes=0)) ** 2
            fs: List[float] = []
            ps: List[float] = []
            for bi in range(8):
                bm = (fr_s >= f_edges[bi]) & (fr_s < f_edges[bi + 1])
                if np.any(bm):
                    mp = float(np.mean(p2[bm]))
                    if mp > 1e-18:
                        fs.append(math.sqrt(float(f_edges[bi] * f_edges[bi + 1])))
                        ps.append(mp)
            b_val, curv_val, brk_val = _fit_log_psd_slope(fs, ps)
            off = (z * 3 + ch) * 3
            beta_out[off + 0] = b_val
            beta_out[off + 1] = curv_val
            beta_out[off + 2] = brk_val

    # 9. clarity_tensor (4 octaves x 4 luma bins x (p10, p50, p90))
    clarity = [0.0] * CLARITY_TENSOR_LEN
    l_bins = [
        l0 < 0.25,
        (l0 >= 0.25) & (l0 < 0.5),
        (l0 >= 0.5) & (l0 < 0.75),
        l0 >= 0.75,
    ]
    for oct_i, (r_s, r_l) in enumerate(((1, 2), (2, 4), (4, 8), (8, 16))):
        b_s = _box_blur_np(l0, r_s)
        b_l = _box_blur_np(l0, r_l)
        ratio = (b_s - b_l) / np.maximum(0.01, b_l)
        for lb in range(4):
            bm = l_bins[lb]
            if np.any(bm):
                p10, p50, p90 = np.percentile(ratio[bm], [10, 50, 90])
                off = (oct_i * 4 + lb) * 3
                clarity[off + 0] = _clamp(float(p10), -16.0, 16.0)
                clarity[off + 1] = _clamp(float(p50), -16.0, 16.0)
                clarity[off + 2] = _clamp(float(p90), -16.0, 16.0)

    # 10. aspect_vignette (3 aspects x (aspect, c0, c1, c2, c3, rt, gt, bt))
    vig = [0.0] * ASPECT_VIGNETTE_LEN
    for si, a_canon in enumerate(CANONICAL_ASPECTS):
        vig[si * 8 + 0] = a_canon
        vig[si * 8 + 1] = 1.0
    aspect = float(w) / float(max(1, h))
    slot = _nearest_aspect_slot(aspect)
    c_mask = rad_norm < 0.15
    c_luma = float(np.mean(l0[c_mask])) if np.any(c_mask) else float(np.mean(l0))
    c_luma = max(1e-6, c_luma)
    rb_edges = np.linspace(0.0, 1.0, 17)
    r_samples: List[float] = []
    y_samples: List[float] = []
    for i in range(16):
        rm = (rad_norm >= rb_edges[i]) & (rad_norm < rb_edges[i + 1] if i < 15 else rad_norm <= 1.01)
        if np.any(rm):
            r_samples.append(float(np.mean(rad_norm[rm])))
            y_samples.append(float(np.mean(l0[rm])) / c_luma)
    c0, c1, c2, c3 = _fit_vignette_poly(r_samples, y_samples)
    edge_mask = rad_norm > 0.7
    ctr_mask = rad_norm < 0.2
    rt = gt = bt = 0.0
    if np.any(edge_mask) and np.any(ctr_mask):
        e_l = max(1e-6, float(np.mean(l0[edge_mask])))
        k_l = max(1e-6, float(np.mean(l0[ctr_mask])))
        rt = _clamp(float(np.mean(f0[:, :, 0][edge_mask])) / e_l - float(np.mean(f0[:, :, 0][ctr_mask])) / k_l, -4.0, 4.0)
        gt = _clamp(float(np.mean(f0[:, :, 1][edge_mask])) / e_l - float(np.mean(f0[:, :, 1][ctr_mask])) / k_l, -4.0, 4.0)
        bt = _clamp(float(np.mean(f0[:, :, 2][edge_mask])) / e_l - float(np.mean(f0[:, :, 2][ctr_mask])) / k_l, -4.0, 4.0)
    soff = slot * 8
    vig[soff + 0] = aspect
    vig[soff + 1] = c0
    vig[soff + 2] = c1
    vig[soff + 3] = c2
    vig[soff + 4] = c3
    vig[soff + 5] = rt
    vig[soff + 6] = gt
    vig[soff + 7] = bt

    # 11. gate_weave_psd (12 freq bins x 3 axes (dx, dy, dtheta))
    dxs: List[float] = []
    dys: List[float] = []
    dthetas: List[float] = []
    for t in range(max(0, n_frames - 1)):
        if is_cut[t]:
            continue
        w0 = (lumas[t] - float(np.mean(lumas[t]))) * win2d
        w1 = (lumas[t + 1] - float(np.mean(lumas[t + 1]))) * win2d
        f0_fft = np.fft.fft2(w0)
        f1_fft = np.fft.fft2(w1)
        cross = f1_fft * np.conj(f0_fft)
        mag = np.maximum(1e-8, np.abs(cross))
        cc = np.real(np.fft.ifft2(cross / mag))
        py, px = np.unravel_index(int(np.argmax(cc)), cc.shape)
        dy = float(py - h if py > h // 2 else py)
        dx = float(px - w if px > w // 2 else px)
        # Parabolic subpixel refinement
        if h >= 3:
            ym, yp = (py - 1) % h, (py + 1) % h
            denom = 2.0 * (2.0 * cc[py, px] - cc[ym, px] - cc[yp, px])
            if abs(denom) > 1e-8:
                dy += _clamp((cc[yp, px] - cc[ym, px]) / denom, -0.5, 0.5)
        if w >= 3:
            xm, xp = (px - 1) % w, (px + 1) % w
            denom = 2.0 * (2.0 * cc[py, px] - cc[py, xm] - cc[py, xp])
            if abs(denom) > 1e-8:
                dx += _clamp((cc[py, xp] - cc[py, xm]) / denom, -0.5, 0.5)
        dxs.append(dx)
        dys.append(dy)
        # Orientation histogram circular shift for global dtheta
        gx0, gy0 = _grad_np(lumas[t])
        gx1, gy1 = _grad_np(lumas[t + 1])
        m0 = np.sqrt(gx0 * gx0 + gy0 * gy0)
        m1 = np.sqrt(gx1 * gx1 + gy1 * gy1)
        if float(np.sum(m0)) > 1e-6 and float(np.sum(m1)) > 1e-6:
            h0_ang, _ = np.histogram(np.arctan2(gy0, gx0), bins=64, range=(-math.pi, math.pi), weights=m0)
            h1_ang, _ = np.histogram(np.arctan2(gy1, gx1), bins=64, range=(-math.pi, math.pi), weights=m1)
            dthetas.append(_circular_shift_peak(h0_ang.tolist(), h1_ang.tolist()))
        else:
            dthetas.append(0.0)
    weave = [0.0] * GATE_WEAVE_PSD_LEN
    if len(dxs) >= 2:
        px_psd = _bin_1d_psd(dxs, 12)
        py_psd = _bin_1d_psd(dys, 12)
        pt_psd = _bin_1d_psd(dthetas, 12)
        for fb_i in range(12):
            weave[fb_i * 3 + 0] = max(0.0, px_psd[fb_i])
            weave[fb_i * 3 + 1] = max(0.0, py_psd[fb_i])
            weave[fb_i * 3 + 2] = max(0.0, pt_psd[fb_i])

    # 12. cut_cadence_ev (Weibull + 4x4 EV Markov + 4x4 CCT Markov + rate & |dEV|)
    cadence = _build_cut_cadence(frame_deltas, frame_means_rgb, fps)

    return ClobV2(
        temporal_grain_psd=tuple(temporal),
        radial_mtf_ca=tuple(mtf),
        highlight_chroma_path=tuple(chroma),
        shadow_floor=sf,
        key_light_dipole=tuple(dipole),
        shutter_psf=tuple(shutter),
        moffat_glare=tuple(moffat),
        spatial_psd_beta=tuple(beta_out),
        clarity_tensor=tuple(clarity),
        aspect_vignette=tuple(vig),
        gate_weave_psd=tuple(weave),
        cut_cadence_ev=tuple(cadence),
    )


# ---------------------------------------------------------------------------
# Pure-Python stdlib extractor (all 12 real physics-based signals, zero numpy)
# ---------------------------------------------------------------------------


def _downsample_frame_py(
    w: int, h: int, pixels: List[float], max_dim: int = MAX_PURE_PY_DIM
) -> Tuple[int, int, List[float]]:
    if w <= max_dim and h <= max_dim:
        return w, h, pixels
    scale = max(w / float(max_dim), h / float(max_dim))
    nw = max(4, int(round(w / scale)))
    nh = max(4, int(round(h / scale)))
    out = [0.0] * (nw * nh * 3)
    for y in range(nh):
        sy = min(h - 1, int(y * h / nh))
        for x in range(nw):
            sx = min(w - 1, int(x * w / nw))
            si = (sy * w + sx) * 3
            di = (y * nw + x) * 3
            out[di] = pixels[si]
            out[di + 1] = pixels[si + 1]
            out[di + 2] = pixels[si + 2]
    return nw, nh, out


def _box_blur_py(grid: List[List[float]], radius: int) -> List[List[float]]:
    h = len(grid)
    w = len(grid[0])
    if radius <= 0:
        return [list(r) for r in grid]
    r = min(radius, max(1, min(h, w) - 1))
    tmp = [[0.0] * w for _ in range(h)]
    win = 2 * r + 1
    inv = 1.0 / win
    for y in range(h):
        row = grid[y]
        acc = sum(row[0 if i < 0 else (w - 1 if i >= w else i)] for i in range(-r, r + 1))
        tmp[y][0] = acc * inv
        for x in range(1, w):
            rem = row[0 if x - r - 1 < 0 else x - r - 1]
            add = row[w - 1 if x + r >= w else x + r]
            acc += add - rem
            tmp[y][x] = acc * inv
    out = [[0.0] * w for _ in range(h)]
    for x in range(w):
        acc = sum(tmp[0 if i < 0 else (h - 1 if i >= h else i)][x] for i in range(-r, r + 1))
        out[0][x] = acc * inv
        for y in range(1, h):
            rem = tmp[0 if y - r - 1 < 0 else y - r - 1][x]
            add = tmp[h - 1 if y + r >= h else y + r][x]
            acc += add - rem
            out[y][x] = acc * inv
    return out


def _grad_py(grid: List[List[float]]) -> Tuple[List[List[float]], List[List[float]]]:
    h = len(grid)
    w = len(grid[0])
    gx = [[0.0] * w for _ in range(h)]
    gy = [[0.0] * w for _ in range(h)]
    for y in range(h):
        row = grid[y]
        if w > 1:
            gx[y][0] = row[1] - row[0]
            gx[y][w - 1] = row[w - 1] - row[w - 2]
            for x in range(1, w - 1):
                gx[y][x] = 0.5 * (row[x + 1] - row[x - 1])
    if h > 1:
        for x in range(w):
            gy[0][x] = grid[1][x] - grid[0][x]
            gy[h - 1][x] = grid[h - 1][x] - grid[h - 2][x]
            for y in range(1, h - 1):
                gy[y][x] = 0.5 * (grid[y + 1][x] - grid[y - 1][x])
    return gx, gy


def _percentile_sorted(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    idx = q * (len(vals) - 1)
    lo = int(math.floor(idx))
    hi = min(len(vals) - 1, lo + 1)
    t = idx - lo
    return vals[lo] * (1.0 - t) + vals[hi] * t


def _extract_pure_python(
    frames: Sequence[Tuple[int, int, List[float]]], fps: float = DEFAULT_FPS
) -> ClobV2:
    orig_w, orig_h = _validate_same_shapes_py(frames)
    aspect = float(orig_w) / float(max(1, orig_h))

    # Keep original aspect ratio and sanitize floats; downsample only huge frames.
    ds_frames = [_downsample_frame_py(w, h, pix) for (w, h, pix) in frames]
    w, h, _ = ds_frames[0]
    n_frames = len(ds_frames)

    rgb_planes: List[Tuple[List[List[float]], List[List[float]], List[List[float]]]] = []
    lumas: List[List[List[float]]] = []
    frame_means_rgb: List[Tuple[float, float, float]] = []
    for _, _, pix in ds_frames:
        r_g = [[0.0] * w for _ in range(h)]
        g_g = [[0.0] * w for _ in range(h)]
        b_g = [[0.0] * w for _ in range(h)]
        l_g = [[0.0] * w for _ in range(h)]
        sr = sg = sb = 0.0
        idx = 0
        for y in range(h):
            for x in range(w):
                rv = pix[idx] if math.isfinite(pix[idx]) else 0.0
                gv = pix[idx + 1] if math.isfinite(pix[idx + 1]) else 0.0
                bv = pix[idx + 2] if math.isfinite(pix[idx + 2]) else 0.0
                idx += 3
                r_g[y][x] = rv
                g_g[y][x] = gv
                b_g[y][x] = bv
                l_g[y][x] = 0.2126 * rv + 0.7152 * gv + 0.0722 * bv
                sr += rv
                sg += gv
                sb += bv
        inv_hw = 1.0 / max(1, w * h)
        rgb_planes.append((r_g, g_g, b_g))
        lumas.append(l_g)
        frame_means_rgb.append((sr * inv_hw, sg * inv_hw, sb * inv_hw))

    frame_deltas: List[float] = []
    for t in range(max(0, n_frames - 1)):
        la, lb = lumas[t], lumas[t + 1]
        s = 0.0
        for y in range(h):
            for x in range(w):
                s += abs(lb[y][x] - la[y][x])
        frame_deltas.append(s / max(1, w * h))
    is_cut = [d > CUT_LUMA_DELTA_THRESH for d in frame_deltas]

    nx_g = [[(x - (w - 1) * 0.5) / max(1.0, (w - 1) * 0.5) for x in range(w)] for _ in range(h)]
    ny_g = [[(y - (h - 1) * 0.5) / max(1.0, (h - 1) * 0.5) for _ in range(w)] for y in range(h)]
    rad_g = [[math.sqrt(nx_g[y][x] ** 2 + ny_g[y][x] ** 2) for x in range(w)] for y in range(h)]
    sqrt2 = math.sqrt(2.0)
    rad_norm_g = [[rad_g[y][x] / sqrt2 for x in range(w)] for y in range(h)]

    hw = w // 2 + 1
    freq_rbin = [
        [
            min(
                3,
                max(
                    0,
                    int(
                        math.sqrt(
                            ((y - (h // 2)) / max(1.0, h * 0.5)) ** 2
                            + (x / max(1.0, w * 0.5)) ** 2
                        )
                        * 4.0
                    ),
                ),
            )
            for x in range(hw)
        ]
        for y in range(h)
    ]

    # 1. temporal_grain_psd
    t_acc = [[[0.0, 0.0] for _ in range(4)] for _ in range(3)]
    t_cnt = [[0.0, 0.0] for _ in range(3)]
    for lag_idx, lag in enumerate((1, 2)):
        for t in range(max(0, n_frames - lag)):
            if any(is_cut[t : t + lag]):
                continue
            la, lb = lumas[t], lumas[t + lag]
            d = [[lb[y][x] - la[y][x] for x in range(w)] for y in range(h)]
            mean_abs = sum(abs(v) for row in d for v in row) / max(1, w * h)
            if mean_abs > CUT_LUMA_DELTA_THRESH:
                continue
            l_ref = [[0.5 * (la[y][x] + lb[y][x]) for x in range(w)] for y in range(h)]
            gx, gy = _grad_py(l_ref)
            gmags = [math.sqrt(gx[y][x] ** 2 + gy[y][x] ** 2) for y in range(h) for x in range(w)]
            gmags_sorted = sorted(gmags)
            g_p50 = _percentile_sorted(gmags_sorted, 0.5)
            flat_thresh = min(0.08, max(1e-4, g_p50))
            for band in range(3):
                coords: List[Tuple[int, int, float]] = []
                for y in range(h):
                    for x in range(w):
                        gmag = gmags[y * w + x]
                        if g_p50 > 0.0 and gmag > flat_thresh:
                            continue
                        lv = l_ref[y][x]
                        if (band == 0 and lv < 0.25) or (band == 1 and 0.25 <= lv <= 0.65) or (band == 2 and lv > 0.65):
                            coords.append((y, x, d[y][x]))
                cnt = len(coords)
                if cnt < 16:
                    continue
                m_d = sum(v for _, _, v in coords) / cnt
                dm = [[0.0] * w for _ in range(h)]
                for cy, cx, v in coords:
                    dm[cy][cx] = v - m_d
                spec = _rfft2_shifted_power_py(dm)
                inv_c = 1.0 / cnt
                rs_sum = [0.0] * 4
                rs_cnt = [0] * 4
                for y in range(h):
                    for x in range(hw):
                        rb = freq_rbin[y][x]
                        rs_sum[rb] += spec[y][x] * inv_c
                        rs_cnt[rb] += 1
                for rb in range(4):
                    if rs_cnt[rb] > 0:
                        t_acc[band][rb][lag_idx] += rs_sum[rb] / rs_cnt[rb]
                t_cnt[band][lag_idx] += 1.0
    temporal = [0.0] * TEMPORAL_GRAIN_PSD_LEN
    for band in range(3):
        for rb in range(4):
            for li in range(2):
                if t_cnt[band][li] > 0.0:
                    temporal[band * 8 + rb * 2 + li] = max(0.0, t_acc[band][rb][li] / t_cnt[band][li])

    # 2. radial_mtf_ca
    mtf = [0.0] * RADIAL_MTF_CA_LEN
    ring_coords: List[List[Tuple[int, int]]] = [[] for _ in range(5)]
    for y in range(h):
        for x in range(w):
            r = rad_g[y][x]
            ri = min(4, int(r / 0.2))
            ring_coords[ri].append((y, x))
    ca_centroids: List[List[float]] = [[0.0] * 3 for _ in range(5)]
    ca_weights: List[List[float]] = [[0.0] * 3 for _ in range(5)]
    for ch in range(3):
        plane = rgb_planes[0][ch]
        center_sharp = [1.0] * 4
        for tap, scale in enumerate((1, 2, 4, 8)):
            sm_a = _box_blur_py(plane, scale - 1) if scale > 1 else plane
            sm_b = _box_blur_py(plane, scale)
            gx_c, gy_c = _grad_py(sm_a)
            loc_r = max(2, scale * 2)
            lm = _box_blur_py(sm_a, loc_r)
            sq = [[sm_a[y][x] * sm_a[y][x] for x in range(w)] for y in range(h)]
            lsq = _box_blur_py(sq, loc_r)
            for ring in range(5):
                rc = ring_coords[ring]
                if not rc:
                    mtf[ring * 12 + ch * 4 + tap] = 1.0 if tap == 0 else 0.0
                    continue
                e2 = 0.0
                g2 = 0.0
                cs = 0.0
                for y, x in rc:
                    hp = sm_a[y][x] - sm_b[y][x]
                    e2 += hp * hp
                    g2 += gx_c[y][x] ** 2 + gy_c[y][x] ** 2
                    lv = max(0.0, lsq[y][x] - lm[y][x] ** 2)
                    cs += math.sqrt(lv)
                rn = len(rc)
                c_rms = cs / rn
                raw_sharp = (
                    (0.5 * math.sqrt(e2 / rn) + 0.5 * math.sqrt(g2 / rn)) / max(1e-5, c_rms)
                    if c_rms > 1e-5
                    else 0.0
                )
                if ring == 0:
                    center_sharp[tap] = raw_sharp
                    mtf[ring * 12 + ch * 4 + tap] = 1.0 if (raw_sharp > 1e-6 or tap == 0) else 0.0
                else:
                    if center_sharp[tap] > 1e-6:
                        mtf[ring * 12 + ch * 4 + tap] = _clamp(raw_sharp / center_sharp[tap], 0.0, 2.0)
                    else:
                        mtf[ring * 12 + ch * 4 + tap] = 1.0 if tap == 0 else 0.0
        gx_p, gy_p = _grad_py(plane)
        for ring in range(5):
            ws = 0.0
            wr = 0.0
            for y, x in ring_coords[ring]:
                r = rad_g[y][x]
                rsafe = max(1e-6, r)
                gr = abs(gx_p[y][x] * (nx_g[y][x] / rsafe) + gy_p[y][x] * (ny_g[y][x] / rsafe))
                ws += gr
                wr += gr * r
            ca_weights[ring][ch] = ws
            ca_centroids[ring][ch] = (wr / ws) if ws > 1e-4 else 0.0
    for ring in range(5):
        if all(ca_weights[ring][ch] > 1e-4 for ch in range(3)):
            dr_rg = ca_centroids[ring][0] - ca_centroids[ring][1]
            dr_bg = ca_centroids[ring][2] - ca_centroids[ring][1]
            mtf[60 + ring] = _clamp(0.5 * (dr_rg - dr_bg), -1.0, 1.0)

    # 3. highlight_chroma_path
    chroma = [0.0] * HIGHLIGHT_CHROMA_PATH_LEN
    h_du: List[List[float]] = [[] for _ in range(16)]
    h_dv: List[List[float]] = [[] for _ in range(16)]
    h_y: List[List[float]] = [[] for _ in range(16)]
    for fi in range(min(8, n_frames)):
        rp, gp, bp = rgb_planes[fi]
        for y in range(h):
            for x in range(w):
                rv, gv, bv = rp[y][x], gp[y][x], bp[y][x]
                xc = 0.4124564 * rv + 0.3575761 * gv + 0.1804375 * bv
                yc = 0.2126729 * rv + 0.7151522 * gv + 0.0721750 * bv
                zc = 0.0193339 * rv + 0.1191920 * gv + 0.9503041 * bv
                if 0.5 <= yc <= 1.0:
                    denom = max(1e-8, xc + 15.0 * yc + 3.0 * zc)
                    b = min(15, max(0, int((yc - 0.5) * 32.0)))
                    h_du[b].append(4.0 * xc / denom - D65_U_PRIME)
                    h_dv[b].append(9.0 * yc / denom - D65_V_PRIME)
                    h_y[b].append(yc)
    purities: List[Optional[float]] = [None] * 16
    y_means: List[Optional[float]] = [None] * 16
    for b in range(16):
        if h_du[b]:
            n_b = len(h_du[b])
            m_du = sum(h_du[b]) / n_b
            m_dv = sum(h_dv[b]) / n_b
            v_du = sum((v - m_du) ** 2 for v in h_du[b]) / n_b
            v_dv = sum((v - m_dv) ** 2 for v in h_dv[b]) / n_b
            purities[b] = math.sqrt(m_du * m_du + m_dv * m_dv)
            y_means[b] = sum(h_y[b]) / n_b
            chroma[b * 4 + 0] = _clamp(m_du, -1.0, 1.0)
            chroma[b * 4 + 1] = _clamp(m_dv, -1.0, 1.0)
            chroma[b * 4 + 3] = _clamp(v_du + v_dv, 0.0, 4.0)
    for b in range(16):
        if purities[b] is None or y_means[b] is None:
            continue
        slope = 0.0
        if b + 1 < 16 and purities[b + 1] is not None and y_means[b + 1] is not None:
            dy = y_means[b + 1] - y_means[b]  # type: ignore[operator]
            if abs(dy) > 1e-6:
                slope = (purities[b + 1] - purities[b]) / dy  # type: ignore[operator]
        elif b > 0 and purities[b - 1] is not None and y_means[b - 1] is not None:
            dy = y_means[b] - y_means[b - 1]  # type: ignore[operator]
            if abs(dy) > 1e-6:
                slope = (purities[b] - purities[b - 1]) / dy  # type: ignore[operator]
        chroma[b * 4 + 2] = _clamp(slope, -16.0, 16.0)

    # 4. shadow_floor
    codes: List[int] = []
    for fi in range(min(8, n_frames)):
        lg = lumas[fi]
        for y in range(h):
            for x in range(w):
                codes.append(int(round(_clamp(lg[y][x], 0.0, 1.0) * 65535.0)))
    codes.sort()
    sf = _shadow_floor_from_sorted_codes(codes)

    # 5. key_light_dipole
    dipole = [0.0] * KEY_LIGHT_DIPOLE_LEN
    l0 = lumas[0]
    lf = _box_blur_py(l0, max(1, min(h, w) // 16))
    gx_d, gy_d = _grad_py(lf)
    hist_d = [0.0] * 64
    total_w = 0.0
    for y in range(h):
        for x in range(w):
            gm = math.sqrt(gx_d[y][x] ** 2 + gy_d[y][x] ** 2)
            if gm > 0.0:
                az = math.atan2(gy_d[y][x], gx_d[y][x])
                ab = min(7, max(0, int((az + math.pi) / (2.0 * math.pi) * 8.0)))
                rb = min(7, max(0, int(rad_norm_g[y][x] * 8.0)))
                hist_d[ab * 8 + rb] += gm
                total_w += gm
    if total_w > 1e-8:
        dipole[:64] = [v / total_w for v in hist_d]
    top_vals = [l0[y][x] for y in range(max(1, h // 2)) for x in range(w)]
    bot_vals = [l0[y][x] for y in range(h // 2, h) for x in range(w)]
    left_vals = [l0[y][x] for y in range(h) for x in range(max(1, w // 2))]
    right_vals = [l0[y][x] for y in range(h) for x in range(w // 2, w)]
    mean_l = max(1e-6, sum(sum(r) for r in l0) / max(1, w * h))
    dipole[64] = _clamp((sum(top_vals) / max(1, len(top_vals)) - sum(bot_vals) / max(1, len(bot_vals))) / mean_l, -2.0, 2.0)
    dipole[65] = _clamp((sum(right_vals) / max(1, len(right_vals)) - sum(left_vals) / max(1, len(left_vals))) / mean_l, -2.0, 2.0)

    # 6. shutter_psf
    shutter = [0.0] * SHUTTER_PSF_LEN
    sp_par = [0.0] * 8
    sp_ort = [0.0] * 8
    sp_an = [0.0] * 8
    sp_dt2 = [0.0] * 8
    sp_cnt = [0] * 8
    for t in range(max(0, n_frames - 1)):
        if is_cut[t]:
            continue
        la, lb = lumas[t], lumas[t + 1]
        dt = [[lb[y][x] - la[y][x] for x in range(w)] for y in range(h)]
        ref = [[0.5 * (la[y][x] + lb[y][x]) for x in range(w)] for y in range(h)]
        gx_r, gy_r = _grad_py(ref)
        dgx, dgy = _grad_py(dt)
        for y in range(h):
            for x in range(w):
                gm = math.sqrt(gx_r[y][x] ** 2 + gy_r[y][x] ** 2)
                speed = _clamp(abs(dt[y][x]) / (gm + 0.02), 0.0, 7.999)
                b = int(speed)
                ds = max(1e-6, gm)
                ux, uy = gx_r[y][x] / ds, gy_r[y][x] / ds
                epar = (dgx[y][x] * ux + dgy[y][x] * uy) ** 2
                eort = (-dgx[y][x] * uy + dgy[y][x] * ux) ** 2
                sp_par[b] += epar
                sp_ort[b] += eort
                sp_an[b] += (epar - eort) / (epar + eort + 1e-8)
                sp_dt2[b] += dt[y][x] ** 2
                sp_cnt[b] += 1
    for b in range(8):
        if sp_cnt[b] > 0:
            inv_c = 1.0 / sp_cnt[b]
            shutter[b * 4 + 0] = _clamp(sp_par[b] * inv_c, 0.0, 64.0)
            shutter[b * 4 + 1] = _clamp(sp_ort[b] * inv_c, 0.0, 64.0)
            shutter[b * 4 + 2] = _clamp(sp_an[b] * inv_c, -1.0, 1.0)
            shutter[b * 4 + 3] = _clamp(math.sqrt(sp_dt2[b] * inv_c), 0.0, 16.0)

    # 7. moffat_glare
    moffat = [0.0] * MOFFAT_GLARE_LEN
    best_fi = 0
    best_p99 = -1.0
    for fi in range(n_frames):
        s_l = sorted(v for row in lumas[fi] for v in row)
        p99 = _percentile_sorted(s_l, 0.99)
        if p99 > best_p99:
            best_p99 = p99
            best_fi = fi
    lf_b = lumas[best_fi]
    sorted_b = sorted(v for row in lf_b for v in row)
    p98 = _percentile_sorted(sorted_b, 0.98)
    veil = _percentile_sorted(sorted_b, 0.05)
    moffat[18] = _clamp(veil, 0.0, 16.0)
    wx_c = wy_c = ws_c = 0.0
    for y in range(h):
        for x in range(w):
            lv = lf_b[y][x]
            if lv > p98 and lv > 0.05:
                wt = max(0.0, lv - veil)
                wx_c += nx_g[y][x] * wt
                wy_c += ny_g[y][x] * wt
                ws_c += wt
    if ws_c > 1e-8 or best_p99 > 0.05:
        cx = (wx_c / ws_c) if ws_c > 1e-8 else 0.0
        cy = (wy_c / ws_c) if ws_c > 1e-8 else 0.0
        max_dr = 0.25
        drs = [[0.0] * w for _ in range(h)]
        for y in range(h):
            for x in range(w):
                dv = math.sqrt((nx_g[y][x] - cx) ** 2 + (ny_g[y][x] - cy) ** 2)
                drs[y][x] = dv
                if dv > max_dr:
                    max_dr = dv
        rb_lists: List[List[Tuple[int, int]]] = [[] for _ in range(12)]
        for y in range(h):
            for x in range(w):
                bi = min(11, int(drs[y][x] * 12.0 / max_dr))
                rb_lists[bi].append((y, x))
        rs_mid = [(i + 0.5) * max_dr / 12.0 for i in range(12) if rb_lists[i]]
        valid_rbl = [rl for rl in rb_lists if rl]
        for ch in range(3):
            plane = rgb_planes[best_fi][ch]
            prof = [sum(max(0.0, plane[y][x] - veil) for y, x in rl) / len(rl) for rl in valid_rbl]
            amp, alpha, beta, tail_ratio = _fit_moffat_1d(rs_mid, prof)
            moffat[ch * 6 + 0] = amp
            moffat[ch * 6 + 1] = alpha
            moffat[ch * 6 + 2] = beta
            moffat[ch * 6 + 3] = _clamp(cx, -1.0, 1.0)
            moffat[ch * 6 + 4] = _clamp(cy, -1.0, 1.0)
            moffat[ch * 6 + 5] = tail_ratio

    # 8. spatial_psd_beta
    beta_out = [0.0] * SPATIAL_PSD_BETA_LEN
    wy_h = [0.5 - 0.5 * math.cos(2.0 * math.pi * y / (h - 1)) for y in range(h)] if h > 1 else [1.0]
    wx_h = [0.5 - 0.5 * math.cos(2.0 * math.pi * x / (w - 1)) for x in range(w)] if w > 1 else [1.0]
    fr_s = [
        [
            math.sqrt(
                ((y - (h // 2)) / max(1.0, h * 0.5)) ** 2
                + (x / max(1.0, w * 0.5)) ** 2
            )
            for x in range(hw)
        ]
        for y in range(h)
    ]
    f_min = max(1.0 / max(h, w), 1e-3)
    f_edges = [f_min * math.pow(1.0 / f_min, i / 8.0) for i in range(9)]
    for z in range(3):
        zcoords = [
            (y, x)
            for y in range(h)
            for x in range(w)
            if (z == 0 and l0[y][x] < 0.25)
            or (z == 1 and 0.25 <= l0[y][x] <= 0.65)
            or (z == 2 and l0[y][x] > 0.65)
        ]
        if len(zcoords) < 16:
            continue
        for ch in range(3):
            plane = rgb_planes[0][ch]
            vals = [plane[y][x] for y, x in zcoords]
            mv = sum(vals) / len(vals)
            var_v = sum((v - mv) ** 2 for v in vals) / len(vals)
            if var_v < 1e-10:
                continue
            buf = [[0.0] * w for _ in range(h)]
            for y, x in zcoords:
                buf[y][x] = (plane[y][x] - mv) * wy_h[y] * wx_h[x]
            p2 = _rfft2_shifted_power_py(buf)
            fs: List[float] = []
            ps: List[float] = []
            for bi in range(8):
                acc = 0.0
                cnt = 0
                lo, hi = f_edges[bi], f_edges[bi + 1]
                for y in range(h):
                    for x in range(hw):
                        fv = fr_s[y][x]
                        if lo <= fv < hi:
                            acc += p2[y][x]
                            cnt += 1
                if cnt > 0:
                    mp = acc / cnt
                    if mp > 1e-18:
                        fs.append(math.sqrt(lo * hi))
                        ps.append(mp)
            b_val, curv_val, brk_val = _fit_log_psd_slope(fs, ps)
            off = (z * 3 + ch) * 3
            beta_out[off + 0] = b_val
            beta_out[off + 1] = curv_val
            beta_out[off + 2] = brk_val

    # 9. clarity_tensor
    clarity = [0.0] * CLARITY_TENSOR_LEN
    lb_coords: List[List[Tuple[int, int]]] = [[] for _ in range(4)]
    for y in range(h):
        for x in range(w):
            lb_coords[min(3, max(0, int(l0[y][x] * 4.0)))].append((y, x))
    for oct_i, (r_s, r_l) in enumerate(((1, 2), (2, 4), (4, 8), (8, 16))):
        b_s = _box_blur_py(l0, r_s)
        b_l = _box_blur_py(l0, r_l)
        for lb in range(4):
            coords = lb_coords[lb]
            if not coords:
                continue
            ratios = sorted((b_s[y][x] - b_l[y][x]) / max(0.01, b_l[y][x]) for y, x in coords)
            off = (oct_i * 4 + lb) * 3
            clarity[off + 0] = _clamp(_percentile_sorted(ratios, 0.10), -16.0, 16.0)
            clarity[off + 1] = _clamp(_percentile_sorted(ratios, 0.50), -16.0, 16.0)
            clarity[off + 2] = _clamp(_percentile_sorted(ratios, 0.90), -16.0, 16.0)

    # 10. aspect_vignette
    vig = [0.0] * ASPECT_VIGNETTE_LEN
    for si, a_canon in enumerate(CANONICAL_ASPECTS):
        vig[si * 8 + 0] = a_canon
        vig[si * 8 + 1] = 1.0
    slot = _nearest_aspect_slot(aspect)
    c_vals = [l0[y][x] for y in range(h) for x in range(w) if rad_norm_g[y][x] < 0.15]
    c_luma = max(1e-6, (sum(c_vals) / len(c_vals)) if c_vals else mean_l)
    r_sums = [0.0] * 16
    y_sums = [0.0] * 16
    r_cnts = [0] * 16
    for y in range(h):
        for x in range(w):
            rn = rad_norm_g[y][x]
            bi = min(15, int(rn * 16.0))
            r_sums[bi] += rn
            y_sums[bi] += l0[y][x] / c_luma
            r_cnts[bi] += 1
    r_samples = [r_sums[i] / r_cnts[i] for i in range(16) if r_cnts[i] > 0]
    y_samples = [y_sums[i] / r_cnts[i] for i in range(16) if r_cnts[i] > 0]
    c0, c1, c2, c3 = _fit_vignette_poly(r_samples, y_samples)
    edge_c = [(y, x) for y in range(h) for x in range(w) if rad_norm_g[y][x] > 0.7]
    ctr_c = [(y, x) for y in range(h) for x in range(w) if rad_norm_g[y][x] < 0.2]
    rt = gt = bt = 0.0
    if edge_c and ctr_c:
        e_l = max(1e-6, sum(l0[y][x] for y, x in edge_c) / len(edge_c))
        k_l = max(1e-6, sum(l0[y][x] for y, x in ctr_c) / len(ctr_c))
        r0, g0, b0 = rgb_planes[0]
        rt = _clamp(sum(r0[y][x] for y, x in edge_c) / len(edge_c) / e_l - sum(r0[y][x] for y, x in ctr_c) / len(ctr_c) / k_l, -4.0, 4.0)
        gt = _clamp(sum(g0[y][x] for y, x in edge_c) / len(edge_c) / e_l - sum(g0[y][x] for y, x in ctr_c) / len(ctr_c) / k_l, -4.0, 4.0)
        bt = _clamp(sum(b0[y][x] for y, x in edge_c) / len(edge_c) / e_l - sum(b0[y][x] for y, x in ctr_c) / len(ctr_c) / k_l, -4.0, 4.0)
    soff = slot * 8
    vig[soff + 0] = aspect
    vig[soff + 1] = c0
    vig[soff + 2] = c1
    vig[soff + 3] = c2
    vig[soff + 4] = c3
    vig[soff + 5] = rt
    vig[soff + 6] = gt
    vig[soff + 7] = bt

    # 11. gate_weave_psd (phase correlation in pure Python)
    dxs: List[float] = []
    dys: List[float] = []
    dthetas: List[float] = []
    for t in range(max(0, n_frames - 1)):
        if is_cut[t]:
            continue
        la, lb = lumas[t], lumas[t + 1]
        ma = sum(sum(r) for r in la) / max(1, w * h)
        mb = sum(sum(r) for r in lb) / max(1, w * h)
        wa = [[complex((la[y][x] - ma) * wy_h[y] * wx_h[x], 0.0) for x in range(w)] for y in range(h)]
        wb = [[complex((lb[y][x] - mb) * wy_h[y] * wx_h[x], 0.0) for x in range(w)] for y in range(h)]
        fa = _fft2_py(wa, inverse=False)
        fb = _fft2_py(wb, inverse=False)
        cross = [[0j] * w for _ in range(h)]
        for y in range(h):
            for x in range(w):
                cv = fb[y][x] * fa[y][x].conjugate()
                mag = max(1e-8, abs(cv))
                cross[y][x] = cv / mag
        cc = _fft2_py(cross, inverse=True)
        best_v = -1e30
        py = px = 0
        for y in range(h):
            for x in range(w):
                rv = cc[y][x].real
                if rv > best_v:
                    best_v = rv
                    py, px = y, x
        dy = float(py - h if py > h // 2 else py)
        dx = float(px - w if px > w // 2 else px)
        dxs.append(dx)
        dys.append(dy)
        gx0, gy0 = _grad_py(la)
        gx1, gy1 = _grad_py(lb)
        h0_a = [0.0] * 64
        h1_a = [0.0] * 64
        s0 = s1 = 0.0
        for y in range(h):
            for x in range(w):
                m0 = math.sqrt(gx0[y][x] ** 2 + gy0[y][x] ** 2)
                m1 = math.sqrt(gx1[y][x] ** 2 + gy1[y][x] ** 2)
                if m0 > 0.0:
                    b0 = min(63, max(0, int((math.atan2(gy0[y][x], gx0[y][x]) + math.pi) / (2.0 * math.pi) * 64.0)))
                    h0_a[b0] += m0
                    s0 += m0
                if m1 > 0.0:
                    b1 = min(63, max(0, int((math.atan2(gy1[y][x], gx1[y][x]) + math.pi) / (2.0 * math.pi) * 64.0)))
                    h1_a[b1] += m1
                    s1 += m1
        if s0 > 1e-6 and s1 > 1e-6:
            dthetas.append(_circular_shift_peak(h0_a, h1_a))
        else:
            dthetas.append(0.0)
    weave = [0.0] * GATE_WEAVE_PSD_LEN
    if len(dxs) >= 2:
        px_psd = _bin_1d_psd(dxs, 12)
        py_psd = _bin_1d_psd(dys, 12)
        pt_psd = _bin_1d_psd(dthetas, 12)
        for fb_i in range(12):
            weave[fb_i * 3 + 0] = max(0.0, px_psd[fb_i])
            weave[fb_i * 3 + 1] = max(0.0, py_psd[fb_i])
            weave[fb_i * 3 + 2] = max(0.0, pt_psd[fb_i])

    # 12. cut_cadence_ev
    cadence = _build_cut_cadence(frame_deltas, frame_means_rgb, fps)

    return ClobV2(
        temporal_grain_psd=tuple(temporal),
        radial_mtf_ca=tuple(mtf),
        highlight_chroma_path=tuple(chroma),
        shadow_floor=sf,
        key_light_dipole=tuple(dipole),
        shutter_psf=tuple(shutter),
        moffat_glare=tuple(moffat),
        spatial_psd_beta=tuple(beta_out),
        clarity_tensor=tuple(clarity),
        aspect_vignette=tuple(vig),
        gate_weave_psd=tuple(weave),
        cut_cadence_ev=tuple(cadence),
    )


# ---------------------------------------------------------------------------
# Smoke & synthetic ground-truth physics selftest (safe under `python3 -O`)
# ---------------------------------------------------------------------------


def _expect_raises(label: str, fn) -> None:
    try:
        fn()
    except ValueError:
        return
    raise RuntimeError(f"expected ValueError for {label}")


def _write_ppm16(path: Path, w: int, h: int, pixels: Sequence[float]) -> None:
    header = f"P6\n{w} {h}\n65535\n".encode("ascii")
    ints = [min(65535, max(0, int(round(v * 65535.0)))) for v in pixels]
    body = struct.pack(f">{len(ints)}H", *ints)
    path.write_bytes(header + body)


def _extract_auto(frames: Sequence[Tuple[int, int, List[float]]], fps: float = DEFAULT_FPS) -> ClobV2:
    if np is not None:
        arrs = [np.asarray(pix, dtype=np.float32).reshape((h, w, 3)) for (w, h, pix) in frames]
        return _extract_with_numpy(arrs, fps=fps)
    return _extract_pure_python(frames, fps=fps)


def _deterministic_noise(seed: int) -> float:
    x = (seed * 1664525 + 1013904223) & 0xFFFF_FFFF
    x ^= (x >> 13)
    x = (x * 1274126177) & 0xFFFF_FFFF
    return ((x & 0xFFFF) / 32767.5) - 1.0


def run_selftest() -> dict:
    checks: Dict[str, bool] = {}

    # 1. Known radial vignette + nearest aspect slot selection (2.40 -> slot 2: 2.39)
    vw, vh = 96, 40
    vig_pix = [0.0] * (vw * vh * 3)
    for y in range(vh):
        ny = (y - (vh - 1) * 0.5) / ((vh - 1) * 0.5)
        for x in range(vw):
            nx = (x - (vw - 1) * 0.5) / ((vw - 1) * 0.5)
            rn2 = (nx * nx + ny * ny) / 2.0
            val = max(0.05, 1.0 - 0.5 * rn2)
            i = (y * vw + x) * 3
            vig_pix[i] = vig_pix[i + 1] = vig_pix[i + 2] = val
    c_vig = _extract_auto([(vw, vh, vig_pix)])
    _require(abs(c_vig.aspect_vignette[0] - 16.0 / 9.0) < 1e-4, "slot 0 clobbered by 2.40 aspect")
    _require(abs(c_vig.aspect_vignette[1] - 1.0) < 1e-4, "slot 0 c0 clobbered")
    _require(abs(c_vig.aspect_vignette[16] - 2.4) < 1e-3, f"expected 2.4 in slot 2, got {c_vig.aspect_vignette[16]}")
    _require(abs(c_vig.aspect_vignette[17] - 1.0) < 0.08, f"expected c0~1.0, got {c_vig.aspect_vignette[17]}")
    _require(abs(c_vig.aspect_vignette[18] + 0.5) < 0.12, f"expected c1~-0.5, got {c_vig.aspect_vignette[18]}")
    # Roundtrip extracted real cartridge through binary codec
    _require(encode_clob_v2(decode_clob_v2(encode_clob_v2(c_vig))) == encode_clob_v2(c_vig), "vig roundtrip failed")
    checks["aspect_vignette_slot_and_fit"] = True

    # 2. Known temporal grain variance across 3 real luma bands (band1 > band0 > band2)
    gw, gh = 64, 48
    grain_frames: List[Tuple[int, int, List[float]]] = []
    for fi in range(4):
        pix = [0.0] * (gw * gh * 3)
        for y in range(gh):
            if y < gh // 3:
                base_l, amp = 0.15, 0.025
            elif y < (2 * gh) // 3:
                base_l, amp = 0.45, 0.080
            else:
                base_l, amp = 0.85, 0.006
            for x in range(gw):
                n = _deterministic_noise(fi * 100003 + y * 997 + x * 31) * amp
                v = _clamp(base_l + n, 0.0, 1.0)
                i = (y * gw + x) * 3
                pix[i] = pix[i + 1] = pix[i + 2] = v
        grain_frames.append((gw, gh, pix))
    c_grain = _extract_auto(grain_frames)
    b0 = sum(c_grain.temporal_grain_psd[0:8])
    b1 = sum(c_grain.temporal_grain_psd[8:16])
    b2 = sum(c_grain.temporal_grain_psd[16:24])
    _require(b1 > b0 * 3.0, f"expected band1 grain >> band0 grain: b0={b0}, b1={b1}, b2={b2}")
    _require(b0 > b2 * 3.0, f"expected band0 grain >> band2 grain: b0={b0}, b1={b1}, b2={b2}")
    checks["temporal_grain_3bands"] = True

    # 2b. Verify DC temporal shift lands strictly in rbin 0 (rfft2 axis-0 shifted)
    dc_frames: List[Tuple[int, int, List[float]]] = []
    for fi in range(3):
        pix = [0.0] * (gw * gh * 3)
        for y in range(gh):
            for x in range(gw):
                v = 0.40 if fi % 2 == 0 else 0.48
                # tiny checker so mean stays pure DC offset within midtone band
                i = (y * gw + x) * 3
                pix[i] = pix[i + 1] = pix[i + 2] = v
        dc_frames.append((gw, gh, pix))
    # Directly verify rfft2 axis-0 shift places DC at (h//2, 0) -> rbin 0
    if np is not None:
        arr_dc = np.full((gh, gw), 0.08, dtype=np.float64)
        spec_dc = np.abs(np.fft.fftshift(np.fft.rfft2(arr_dc), axes=0)) ** 2
        rb_dc = _radial_freq_bins_np(gh, gw)
        _require(int(rb_dc[gh // 2, 0]) == 0, "rfft2 shifted DC not in rbin 0")
        _require(
            float(np.mean(spec_dc[rb_dc == 0])) > float(np.mean(spec_dc[rb_dc == 3])) * 1e6,
            "rfft2 DC energy leaked out of rbin 0",
        )
    else:
        spec_dc_py = _rfft2_shifted_power_py([[0.08] * gw for _ in range(gh)])
        _require(spec_dc_py[gh // 2][0] > spec_dc_py[0][gw // 2] * 1e6, "pure-py rfft2 DC not at (h//2, 0)")
    checks["rfft2_axis0_dc_in_rbin0"] = True

    # 3. Shadow floor: empty bottom 128 codes, known floor, and LSB entropy contrast
    sw, sh = 32, 32
    sf_flat = [200.0 / 65535.0] * (sw * sh * 3)
    c_sf_flat = _extract_auto([(sw, sh, sf_flat)])
    _require(195 <= c_sf_flat.shadow_floor.floor_u16 <= 205, f"unexpected floor_u16: {c_sf_flat.shadow_floor.floor_u16}")
    _require(c_sf_flat.shadow_floor.skip_u16 == 128, f"expected skip_u16=128, got {c_sf_flat.shadow_floor.skip_u16}")
    _require(c_sf_flat.shadow_floor.skip_u16 <= c_sf_flat.shadow_floor.floor_u16, "skip > floor")
    _require(c_sf_flat.shadow_floor.lsb_entropy < 0.05, f"expected low flat entropy, got {c_sf_flat.shadow_floor.lsb_entropy}")

    sf_noisy = [0.0] * (sw * sh * 3)
    for i in range(sw * sh):
        code = 200 + (i % 2)
        v = code / 65535.0
        sf_noisy[i * 3 : i * 3 + 3] = [v, v, v]
    c_sf_noisy = _extract_auto([(sw, sh, sf_noisy)])
    _require(c_sf_noisy.shadow_floor.lsb_entropy > 0.95, f"expected high noisy LSB entropy, got {c_sf_noisy.shadow_floor.lsb_entropy}")
    checks["shadow_floor_and_lsb_entropy"] = True

    # 4. Known hard cut + EV & CCT Markov transition matrices
    cw, ch_h = 32, 24
    warm_dark = [0.04, 0.02, 0.005] * (cw * ch_h)
    cool_bright = [0.35, 0.45, 0.70] * (cw * ch_h)
    c_cut = _extract_auto(
        [
            (cw, ch_h, warm_dark),
            (cw, ch_h, warm_dark),
            (cw, ch_h, warm_dark),
            (cw, ch_h, cool_bright),
            (cw, ch_h, cool_bright),
            (cw, ch_h, cool_bright),
        ],
        fps=24.0,
    )
    _require(c_cut.cut_cadence_ev[0] > 0.0 and c_cut.cut_cadence_ev[1] > 0.0, "invalid Weibull (k, lam)")
    _require(c_cut.cut_cadence_ev[34] > 0.0, "cut rate should be > 0")
    _require(c_cut.cut_cadence_ev[35] > 2.0, f"expected large |dEV| cut jump, got {c_cut.cut_cadence_ev[35]}")
    ev_mat = c_cut.cut_cadence_ev[2:18]
    cct_mat = c_cut.cut_cadence_ev[18:34]
    # Dark warm frame is EV zone 0, bright cool frame is EV zone 2
    _require(abs(sum(ev_mat[0:4]) - 1.0) < 1e-4, "EV row 0 not normalized")
    _require(ev_mat[2] > 0.2, f"expected dark->bright EV transition, got row0={ev_mat[0:4]}")
    _require(sum(cct_mat[0:4]) > 0.99, "CCT row 0 not normalized")
    _require(cct_mat[3] > 0.2, f"expected warm->cool CCT transition, got row0={cct_mat[0:4]}")
    checks["cut_cadence_ev_and_cct_markov"] = True

    # 5. Key-light dipole horizontal & vertical tilts
    dw, dh = 32, 32
    ramp_pix = [0.0] * (dw * dh * 3)
    for y in range(dh):
        for x in range(dw):
            v = 0.1 + 0.8 * (0.65 * (x / (dw - 1)) + 0.35 * (1.0 - y / (dh - 1)))
            i = (y * dw + x) * 3
            ramp_pix[i] = ramp_pix[i + 1] = ramp_pix[i + 2] = v
    c_dip = _extract_auto([(dw, dh, ramp_pix)])
    _require(c_dip.key_light_dipole[64] > 0.15, f"expected positive vertical tilt, got {c_dip.key_light_dipole[64]}")
    _require(c_dip.key_light_dipole[65] > 0.25, f"expected positive horizontal tilt, got {c_dip.key_light_dipole[65]}")
    checks["key_light_dipole_tilts"] = True

    # 6. Highlight chroma path (warm highlight ramp in Y=[0.5, 1.0])
    hl_pix = [0.0] * (32 * 32 * 3)
    for y in range(32):
        luma_t = 0.55 + 0.40 * (y / 31.0)
        for x in range(32):
            i = (y * 32 + x) * 3
            hl_pix[i] = min(1.0, luma_t * 1.15)
            hl_pix[i + 1] = min(1.0, luma_t * 0.95)
            hl_pix[i + 2] = min(1.0, luma_t * 0.65)
    c_hl = _extract_auto([(32, 32, hl_pix)])
    warm_dus = [c_hl.highlight_chroma_path[b * 4] for b in range(16) if c_hl.highlight_chroma_path[b * 4] != 0.0]
    _require(len(warm_dus) >= 3 and all(d > 0.0 for d in warm_dus), f"expected warm du' > 0, got {warm_dus}")
    checks["highlight_chroma_path"] = True

    # 7. Gate weave phase-correlation PSD (horizontal shift >> vertical shift)
    ww, wh = 32, 32
    weave_frames: List[Tuple[int, int, List[float]]] = []
    for fi in range(6):
        shift_x = 2 if fi % 2 == 0 else -2
        pix = [0.0] * (ww * wh * 3)
        for y in range(wh):
            for x in range(ww):
                cx = x - (ww // 2 + shift_x)
                cy = y - wh // 2
                v = 0.2 + 0.6 * math.exp(-(cx * cx + cy * cy) / 28.0)
                i = (y * ww + x) * 3
                pix[i] = pix[i + 1] = pix[i + 2] = v
        weave_frames.append((ww, wh, pix))
    c_wv = _extract_auto(weave_frames)
    dx_e = sum(c_wv.gate_weave_psd[i * 3 + 0] for i in range(12))
    dy_e = sum(c_wv.gate_weave_psd[i * 3 + 1] for i in range(12))
    _require(dx_e > max(1e-3, dy_e * 10.0), f"expected dx weave energy >> dy: dx={dx_e}, dy={dy_e}")
    checks["gate_weave_phase_corr"] = True

    # 8. Lateral chromatic aberration (R shifted outward vs G=B)
    aw, ah = 48, 48
    ca_pix = [0.0] * (aw * ah * 3)
    for y in range(ah):
        for x in range(aw):
            r_val = 0.9 if abs(x - aw * 0.5) > 10 else 0.1
            gb_val = 0.9 if abs(x - aw * 0.5) > 12 else 0.1
            i = (y * aw + x) * 3
            ca_pix[i] = r_val
            ca_pix[i + 1] = gb_val
            ca_pix[i + 2] = gb_val
    c_ca = _extract_auto([(aw, ah, ca_pix)])
    _require(any(abs(v) > 1e-4 for v in c_ca.radial_mtf_ca[60:65]), f"expected nonzero lateral CA: {c_ca.radial_mtf_ca[60:65]}")
    checks["radial_mtf_lateral_ca"] = True

    # 9. 16-bit PPM loader, mixed directory rejection, and ffmpeg pipe check
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        ppm16 = td_path / "f0.ppm"
        _write_ppm16(ppm16, 4, 4, [0.5] * (4 * 4 * 3))
        lw, lh, lp = _load_ppm_rgb(ppm16)
        _require((lw, lh) == (4, 4) and abs(lp[0] - 0.5) < 1e-4, "16-bit PPM decode mismatch")

        mix_dir = td_path / "mix"
        mix_dir.mkdir()
        (mix_dir / "a.exr").write_bytes(b"stub")
        (mix_dir / "b.npy").write_bytes(b"stub")
        _expect_raises("mixed exr+npy directory", lambda: extract_from_directory(mix_dir))

        if _find_tool("ffmpeg") is not None and _find_tool("ffprobe") is not None:
            png_path = td_path / "pipe.png"
            subprocess.run(
                [_find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(ppm16), str(png_path)],
                check=True,
            )
            fr, _ = _decode_via_ffmpeg(png_path, max_frames=1)
            _require(len(fr) == 1 and fr[0][0] == 4 and fr[0][1] == 4, "ffmpeg rgb48le pipe decode mismatch")
            checks["ffmpeg_rgb48le_pipe"] = True
    checks["ppm16_and_mixed_dir_guard"] = True

    # 10. Physical domain negative checks
    base = build_smoke_cartridge()
    _expect_raises(
        "skip_u16 > floor_u16",
        lambda: encode_clob_v2(
            ClobV2(
                base.temporal_grain_psd,
                base.radial_mtf_ca,
                base.highlight_chroma_path,
                ShadowFloor32(10, 11, 0.5, -5.0, (1.0, 1.0, 1.0, 1.0), (0, 0, 0, 0)),
                base.key_light_dipole,
                base.shutter_psf,
                base.moffat_glare,
                base.spatial_psd_beta,
                base.clarity_tensor,
                base.aspect_vignette,
                base.gate_weave_psd,
                base.cut_cadence_ev,
            )
        ),
    )
    _expect_raises(
        "lsb_entropy > 16",
        lambda: encode_clob_v2(
            ClobV2(
                base.temporal_grain_psd,
                base.radial_mtf_ca,
                base.highlight_chroma_path,
                ShadowFloor32(64, 3, 16.5, -5.0, (1.0, 1.0, 1.0, 1.0), (0, 0, 0, 0)),
                base.key_light_dipole,
                base.shutter_psf,
                base.moffat_glare,
                base.spatial_psd_beta,
                base.clarity_tensor,
                base.aspect_vignette,
                base.gate_weave_psd,
                base.cut_cadence_ev,
            )
        ),
    )
    _expect_raises(
        "toe_ev < -32",
        lambda: encode_clob_v2(
            ClobV2(
                base.temporal_grain_psd,
                base.radial_mtf_ca,
                base.highlight_chroma_path,
                ShadowFloor32(64, 3, 0.5, -33.0, (1.0, 1.0, 1.0, 1.0), (0, 0, 0, 0)),
                base.key_light_dipole,
                base.shutter_psf,
                base.moffat_glare,
                base.spatial_psd_beta,
                base.clarity_tensor,
                base.aspect_vignette,
                base.gate_weave_psd,
                base.cut_cadence_ev,
            )
        ),
    )
    _expect_raises(
        "negative slope",
        lambda: encode_clob_v2(
            ClobV2(
                base.temporal_grain_psd,
                base.radial_mtf_ca,
                base.highlight_chroma_path,
                ShadowFloor32(64, 3, 0.5, -5.0, (1.0, -0.1, 1.0, 1.0), (0, 0, 0, 0)),
                base.key_light_dipole,
                base.shutter_psf,
                base.moffat_glare,
                base.spatial_psd_beta,
                base.clarity_tensor,
                base.aspect_vignette,
                base.gate_weave_psd,
                base.cut_cadence_ev,
            )
        ),
    )
    _expect_raises(
        "negative temporal_grain_psd",
        lambda: encode_clob_v2(
            ClobV2(
                (-0.01,) + base.temporal_grain_psd[1:],
                base.radial_mtf_ca,
                base.highlight_chroma_path,
                base.shadow_floor,
                base.key_light_dipole,
                base.shutter_psf,
                base.moffat_glare,
                base.spatial_psd_beta,
                base.clarity_tensor,
                base.aspect_vignette,
                base.gate_weave_psd,
                base.cut_cadence_ev,
            )
        ),
    )
    _expect_raises(
        "negative gate_weave_psd",
        lambda: encode_clob_v2(
            ClobV2(
                base.temporal_grain_psd,
                base.radial_mtf_ca,
                base.highlight_chroma_path,
                base.shadow_floor,
                base.key_light_dipole,
                base.shutter_psf,
                base.moffat_glare,
                base.spatial_psd_beta,
                base.clarity_tensor,
                base.aspect_vignette,
                (-0.01,) + base.gate_weave_psd[1:],
                base.cut_cadence_ev,
            )
        ),
    )
    _expect_raises(
        "invalid Weibull k <= 0",
        lambda: encode_clob_v2(
            ClobV2(
                base.temporal_grain_psd,
                base.radial_mtf_ca,
                base.highlight_chroma_path,
                base.shadow_floor,
                base.key_light_dipole,
                base.shutter_psf,
                base.moffat_glare,
                base.spatial_psd_beta,
                base.clarity_tensor,
                base.aspect_vignette,
                base.gate_weave_psd,
                (-1.0, 2.0) + base.cut_cadence_ev[2:],
            )
        ),
    )
    checks["domain_bounds_negative_checks"] = True

    return {
        "status": "ok",
        "backend": "numpy" if np is not None else "pure_python",
        "checks_passed": len(checks),
        "checks": checks,
    }


def run_smoke(out_path: Path) -> dict:
    cartridge = build_smoke_cartridge()
    raw = encode_clob_v2(cartridge)
    out_path.write_bytes(raw)

    decoded = decode_clob_v2(raw)
    reencoded = encode_clob_v2(decoded)
    _require(reencoded == raw, "roundtrip byte mismatch")

    # Negative validation checks.
    _expect_raises("truncated", lambda: decode_clob_v2(raw[:-1]))
    _expect_raises("extended", lambda: decode_clob_v2(raw + b"\x00"))
    _expect_raises("bad magic", lambda: decode_clob_v2(b"FPCLOB01" + raw[8:]))
    _expect_raises("bad version", lambda: decode_clob_v2(raw[:8] + struct.pack("<H", 3) + raw[10:]))
    _expect_raises("bad flags", lambda: decode_clob_v2(raw[:10] + struct.pack("<H", 1) + raw[12:]))

    tampered = bytearray(raw)
    tampered[CLOB_V2_HEADER_BYTES + 40] ^= 0x01
    _expect_raises("crc tamper", lambda: decode_clob_v2(bytes(tampered)))

    nan_payload = bytearray(raw[CLOB_V2_HEADER_BYTES:])
    nan_payload[0:4] = struct.pack("<f", math.nan)
    nan_crc = ieee_crc32(bytes(nan_payload))
    nan_buf = HEADER_STRUCT.pack(CLOB_V2_MAGIC, CLOB_V2_VERSION, CLOB_V2_FLAGS, nan_crc) + bytes(nan_payload)
    _expect_raises("non-finite f32", lambda: decode_clob_v2(nan_buf))

    return {
        "status": "ok",
        "path": str(out_path),
        "header_bytes": CLOB_V2_HEADER_BYTES,
        "payload_bytes": CLOB_V2_PAYLOAD_BYTES,
        "total_bytes": len(raw),
        "combined_sram_bytes": FPCINE01_BYTES + len(raw),
        "sram_limit_bytes": MAX_SRAM_BYTES,
        "crc32": f"0x{ieee_crc32(raw[CLOB_V2_HEADER_BYTES:]):08x}",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "negative_checks_passed": 7,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CLOB v2 zero-pixel optical cartridge extractor")
    parser.add_argument("--smoke", action="store_true", help="Run roundtrip & tamper self-test")
    parser.add_argument("--selftest", action="store_true", help="Run synthetic ground-truth physics self-test")
    parser.add_argument("--input", type=Path, help="Input directory or media file (.exr, .npy, .ppm, .png, .mp4, .mkv)")
    parser.add_argument("--verify", type=Path, help="Strictly verify an existing .clob2/.bin file")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/clob_v2_smoke.bin"),
        help="Output cartridge path (default: /tmp/clob_v2_smoke.bin)",
    )
    args = parser.parse_args(argv)

    result: Dict[str, object] = {}
    did_work = False

    if args.smoke:
        result["smoke"] = run_smoke(args.out)
        did_work = True

    if args.selftest:
        result["selftest"] = run_selftest()
        did_work = True

    if did_work:
        if len(result) == 1:
            print(json.dumps(next(iter(result.values())), indent=2))
        else:
            print(json.dumps(result, indent=2))
        return 0

    if args.verify is not None:
        raw = args.verify.read_bytes()
        decoded = decode_clob_v2(raw)
        _require(encode_clob_v2(decoded) == raw, "verify roundtrip byte mismatch")
        print(
            json.dumps(
                {
                    "status": "valid",
                    "path": str(args.verify),
                    "total_bytes": len(raw),
                    "crc32": f"0x{ieee_crc32(raw[CLOB_V2_HEADER_BYTES:]):08x}",
                    "floor_u16": decoded.shadow_floor.floor_u16,
                    "skip_u16": decoded.shadow_floor.skip_u16,
                },
                indent=2,
            )
        )
        return 0

    if args.input is not None:
        cartridge = extract_from_directory(args.input)
        raw = encode_clob_v2(cartridge)
        args.out.write_bytes(raw)
        print(
            json.dumps(
                {
                    "status": "extracted",
                    "input": str(args.input),
                    "out": str(args.out),
                    "backend": "numpy" if np is not None else "pure_python",
                    "total_bytes": len(raw),
                    "crc32": f"0x{ieee_crc32(raw[CLOB_V2_HEADER_BYTES:]):08x}",
                },
                indent=2,
            )
        )
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
