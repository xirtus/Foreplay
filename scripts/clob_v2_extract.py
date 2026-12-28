#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""CLOB v2 zero-pixel optical cartridge extractor and strict binary codec (#1054).

Matches `crates/foreplay-render/src/clob_v2.rs` byte-for-byte:
- Header (16 B): `<8sHHI` = magic (`b"FPCLOB02"`), version (`2`), flags (`0`), IEEE CRC-32.
- Payload (1,796 B): `<24f 65f 64f HHff4f4B 66f 32f 19f 27f 48f 24f 36f 36f`
- Total: 1,812 B (`12,432 + 1,812 = 14,244 <= 16,384` SRAM budget with `FPCINE01`).

Pure Python stdlib; `numpy` and `OpenEXR` are optional accelerations for real frame extraction.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Iterable, List, Optional, Sequence, Tuple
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

assert CLOB_V2_HEADER_BYTES == 16
assert SHADOW_FLOOR_STRUCT.size == 32
assert CLOB_V2_PAYLOAD_BYTES == 1_796
assert CLOB_V2_TOTAL_BYTES == 1_812
assert FPCINE01_BYTES + CLOB_V2_TOTAL_BYTES == 14_244 <= MAX_SRAM_BYTES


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


F32_MAX = 3.4028234663852886e38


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


def _check_u_int(name: str, val: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= hi):
        raise ValueError(f"{name} out of range: {val!r}")
    return val


def _check_shadow_floor(sf: ShadowFloor32) -> ShadowFloor32:
    floor_u16 = _check_u_int("shadow_floor.floor_u16", sf.floor_u16, 0xFFFF)
    skip_u16 = _check_u_int("shadow_floor.skip_u16", sf.skip_u16, 0xFFFF)
    lsb_entropy = float(sf.lsb_entropy)
    toe_ev = float(sf.toe_ev)
    if not math.isfinite(lsb_entropy) or abs(lsb_entropy) > F32_MAX:
        raise ValueError("non-finite or out-of-range f32 in shadow_floor.lsb_entropy")
    if not math.isfinite(toe_ev) or abs(toe_ev) > F32_MAX:
        raise ValueError("non-finite or out-of-range f32 in shadow_floor.toe_ev")
    slopes = _check_floats("shadow_floor.slopes", sf.slopes, 4)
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
    assert pos == len(vals)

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


def _load_exr_rgb(path: Path):
    if OpenEXR is None or Imath is None or np is None:
        raise RuntimeError("OpenEXR and numpy are required to load .exr frames")
    exr = OpenEXR.InputFile(str(path))
    dw = exr.header()["dataWindow"]
    w = dw.max.x - dw.min.x + 1
    h = dw.max.y - dw.min.y + 1
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    r = np.frombuffer(exr.channel("R", pt), dtype=np.float32).reshape((h, w))
    g = np.frombuffer(exr.channel("G", pt), dtype=np.float32).reshape((h, w))
    b = np.frombuffer(exr.channel("B", pt), dtype=np.float32).reshape((h, w))
    return np.stack([r, g, b], axis=-1)


def _load_ppm_rgb(path: Path) -> Tuple[int, int, List[float]]:
    data = path.read_bytes()
    if not data.startswith(b"P6"):
        raise ValueError(f"Unsupported PPM format in {path}")
    idx = 2
    tokens: List[bytes] = []
    while len(tokens) < 3:
        while idx < len(data) and data[idx : idx + 1].isspace():
            idx += 1
        if data[idx : idx + 1] == b"#":
            while idx < len(data) and data[idx : idx + 1] != b"\n":
                idx += 1
            continue
        start = idx
        while idx < len(data) and not data[idx : idx + 1].isspace():
            idx += 1
        tokens.append(data[start:idx])
    w, h, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
    if w <= 0 or h <= 0 or not (1 <= maxval <= 255):
        raise ValueError(f"Unsupported or invalid PPM dimensions/maxval in {path}: {w}x{h} maxval={maxval}")
    if idx < len(data) and data[idx : idx + 2] == b"\r\n":
        idx += 2
    else:
        idx += 1
    need = w * h * 3
    raw = data[idx:]
    if len(raw) < need:
        raise ValueError(f"Truncated PPM pixel payload in {path}: got {len(raw)}, need {need}")
    inv = 1.0 / maxval
    return w, h, [b * inv for b in raw[:need]]


def extract_from_directory(input_dir: Path) -> ClobV2:
    """Extract a `CLOB` v2 optical cartridge from a directory of frames (`.exr`, `.npy`, `.ppm`)."""
    exr_files = sorted(input_dir.glob("*.exr"))
    npy_files = sorted(input_dir.glob("*.npy"))
    ppm_files = sorted(input_dir.glob("*.ppm"))

    if np is not None and (exr_files or npy_files):
        frames = []
        for p in exr_files[:64]:
            frames.append(_load_exr_rgb(p))
        for p in npy_files[:64]:
            arr = np.asarray(np.load(p), dtype=np.float32)
            if arr.ndim == 3 and arr.shape[2] >= 3:
                frames.append(arr[:, :, :3])
        if not frames:
            raise ValueError(f"No readable RGB frames found in {input_dir}")
        return _extract_with_numpy(frames)

    if ppm_files:
        # Pure-stdlib summary fallback for PPM sequences.
        _, _, pixels = _load_ppm_rgb(ppm_files[0])
        mean_luma = sum(
            0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2]
            for i in range(0, len(pixels), 3)
        ) / max(1, len(pixels) // 3)
        base = neutral_identity()
        ev = math.log2(max(1e-6, mean_luma / 0.18))
        cadence = list(base.cut_cadence_ev)
        cadence[2 + min(15, max(0, int(round(ev + 8.0))))] = 1.0
        return ClobV2(
            temporal_grain_psd=base.temporal_grain_psd,
            radial_mtf_ca=base.radial_mtf_ca,
            highlight_chroma_path=base.highlight_chroma_path,
            shadow_floor=base.shadow_floor,
            key_light_dipole=base.key_light_dipole,
            shutter_psf=base.shutter_psf,
            moffat_glare=base.moffat_glare,
            spatial_psd_beta=base.spatial_psd_beta,
            clarity_tensor=base.clarity_tensor,
            aspect_vignette=base.aspect_vignette,
            gate_weave_psd=base.gate_weave_psd,
            cut_cadence_ev=tuple(cadence),
        )

    raise ValueError(f"No supported frames (.exr, .npy, .ppm) found in {input_dir}")


def _extract_with_numpy(frames: Iterable["np.ndarray"]) -> ClobV2:
    frame_list = [np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0) for f in frames]
    base = neutral_identity()
    h, w, _ = frame_list[0].shape
    lumas = [0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2] for f in frame_list]

    # Temporal grain PSD (3 luma bands x 4 radial freq x 2 lags)
    temporal = [0.0] * TEMPORAL_GRAIN_PSD_LEN
    if len(lumas) >= 2:
        d1 = lumas[1] - lumas[0]
        d2 = (lumas[2] - lumas[0]) if len(lumas) >= 3 else d1
        spec1 = np.abs(np.fft.fftshift(np.fft.rfft2(d1), axes=0)) ** 2
        spec2 = np.abs(np.fft.fftshift(np.fft.rfft2(d2), axes=0)) ** 2
        for band in range(3):
            for rbin in range(4):
                lo = int(rbin * spec1.shape[1] / 4)
                hi = max(lo + 1, int((rbin + 1) * spec1.shape[1] / 4))
                scale = (band + 1) / 3.0
                temporal[band * 8 + rbin * 2] = float(np.mean(spec1[:, lo:hi])) * scale
                temporal[band * 8 + rbin * 2 + 1] = float(np.mean(spec2[:, lo:hi])) * scale

    # Radial MTF + simple aspect vignette estimation
    mtf = list(base.radial_mtf_ca)
    vig = list(base.aspect_vignette)
    yy, xx = np.mgrid[0:h, 0:w]
    ny = (yy - h * 0.5) / max(1.0, h * 0.5)
    nx = (xx - w * 0.5) / max(1.0, w * 0.5)
    rad = np.sqrt(nx * nx + ny * ny)
    center_mask = rad < 0.2
    center_mean = float(np.mean(lumas[0][center_mask])) if np.any(center_mask) else 1.0
    center_mean = max(center_mean, 1e-6)
    for ring in range(5):
        mask = (rad >= ring * 0.2) & (rad < (ring + 1) * 0.2)
        if np.any(mask):
            val = float(np.mean(lumas[0][mask])) / center_mean
            for ch in range(3):
                mtf[ring * 12 + ch * 4] = min(2.0, max(0.0, val))

    # Shadow floor descriptor from first frame
    flat = np.sort(np.clip(lumas[0].ravel(), 0.0, 1.0))
    p01 = float(flat[min(len(flat) - 1, max(0, len(flat) // 100))])
    floor_u16 = min(65535, max(0, int(round(p01 * 65535.0))))
    sf = ShadowFloor32(
        floor_u16=floor_u16,
        skip_u16=0,
        lsb_entropy=0.5,
        toe_ev=math.log2(max(1e-6, p01)),
        slopes=(1.0, 1.0, 1.0, 1.0),
        flags=(0, 0, 0, 0),
    )

    # EV histogram inside cut_cadence_ev
    cadence = list(base.cut_cadence_ev)
    for lum in lumas:
        ev = math.log2(max(1e-6, float(np.mean(lum)) / 0.18))
        b = min(15, max(0, int(round(ev + 8.0))))
        cadence[2 + b] += 1.0 / len(lumas)

    aspect = float(w) / float(max(1, h))
    vig[0] = aspect

    return ClobV2(
        temporal_grain_psd=tuple(temporal),
        radial_mtf_ca=tuple(mtf),
        highlight_chroma_path=base.highlight_chroma_path,
        shadow_floor=sf,
        key_light_dipole=base.key_light_dipole,
        shutter_psf=base.shutter_psf,
        moffat_glare=base.moffat_glare,
        spatial_psd_beta=base.spatial_psd_beta,
        clarity_tensor=base.clarity_tensor,
        aspect_vignette=tuple(vig),
        gate_weave_psd=base.gate_weave_psd,
        cut_cadence_ev=tuple(cadence),
    )


def _expect_raises(label: str, fn) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"expected ValueError for {label}")


def run_smoke(out_path: Path) -> dict:
    cartridge = build_smoke_cartridge()
    raw = encode_clob_v2(cartridge)
    out_path.write_bytes(raw)

    decoded = decode_clob_v2(raw)
    reencoded = encode_clob_v2(decoded)
    assert reencoded == raw, "roundtrip byte mismatch"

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
    parser.add_argument("--input", type=Path, help="Input directory containing frames (.exr, .npy, .ppm)")
    parser.add_argument("--verify", type=Path, help="Strictly verify an existing .clob2/.bin file")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/clob_v2_smoke.bin"),
        help="Output cartridge path (default: /tmp/clob_v2_smoke.bin)",
    )
    args = parser.parse_args(argv)

    if args.smoke:
        receipt = run_smoke(args.out)
        print(json.dumps(receipt, indent=2))
        return 0

    if args.verify is not None:
        raw = args.verify.read_bytes()
        decoded = decode_clob_v2(raw)
        assert encode_clob_v2(decoded) == raw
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
