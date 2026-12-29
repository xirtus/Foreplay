// SPDX-License-Identifier: MPL-2.0

//! `CLOB` v2 zero-pixel optical cartridge codec (`#1054`, `MPL-2.0`).
//!
//! Compact, fixed-size binary representation of measured cinema camera/lens optical
//! statistics extracted offline without storing raw imagery.
//!
//! Binary layout (`1,812 B` total, little-endian IEEE-754):
//! - Header (`16 B`):
//!   - `magic`: `[u8; 8]` = `*b"FPCLOB02"`
//!   - `version`: `u16` = `2`
//!   - `flags`: `u16` = `0`
//!   - `crc32`: `u32` = IEEE CRC-32 over the `1,796 B` payload
//! - Payload (`1,796 B`):
//!   1. `temporal_grain_psd: [f32; 24]` (`96 B`) — 3 luma bands x 4 radial freq x 2 lags
//!   2. `radial_mtf_ca: [f32; 65]` (`260 B`) — 5 rings x 3 ch x 4 MTF taps + 5 lateral CA shifts
//!   3. `highlight_chroma_path: [f32; 64]` (`256 B`) — 16 bins x 4 `(du', dv', slope, var)`
//!   4. `shadow_floor: ShadowFloor32` (`32 B`) — sensor floor, skip, entropy, toe, slopes, flags
//!   5. `key_light_dipole: [f32; 66]` (`264 B`) — 8x8 polar + 2 vertical/horizontal tilts
//!   6. `shutter_psf: [f32; 32]` (`128 B`) — 8 speed bins x 4 moments
//!   7. `moffat_glare: [f32; 19]` (`76 B`) — 3 ch x 6 params + veil floor
//!   8. `spatial_psd_beta: [f32; 27]` (`108 B`) — 3 zones x 3 ch x 3 `(beta, curv, break_f)`
//!   9. `clarity_tensor: [f32; 48]` (`192 B`) — 4 octaves x 4 luma bins x `(p10, p50, p90)`
//!   10. `aspect_vignette: [f32; 24]` (`96 B`) — 3 aspects x `(aspect, c0, c1, c2, c3, rt, gt, bt)`
//!   11. `gate_weave_psd: [f32; 36]` (`144 B`) — 12 freq bins x 3 axes `(dx, dy, dtheta)`
//!   12. `cut_cadence_ev: [f32; 36]` (`144 B`) — Weibull `(k, lam)` + 4x4 EV + 4x4 CCT + 2 stats
//!
//! Together with `FPCINE01` (`12,432 B`), the combined cartridge footprint is
//! `12,432 + 1,812 = 14,244 B <= 16,384 B` SRAM budget.

#![forbid(unsafe_code)]

use core::fmt;

use crate::cine_postprocess::{CINEMA_CARTRIDGE_BYTES, CINEMA_CARTRIDGE_MAX_BYTES};

/// Magic header bytes for the `CLOB` v2 binary optical cartridge format.
pub const CLOB_V2_MAGIC: [u8; 8] = *b"FPCLOB02";

/// Binary codec version for `CLOB` v2.
pub const CLOB_V2_VERSION: u16 = 2;

/// Reserved header flags (must be `0` for `CLOB` v2).
pub const CLOB_V2_FLAGS: u16 = 0;

/// Fixed binary header size in bytes (`magic + version + flags + crc32`).
pub const CLOB_V2_HEADER_BYTES: usize = 16;

/// Fixed binary payload size in bytes.
pub const CLOB_V2_PAYLOAD_BYTES: usize = 1_796;

/// Exact serialized size of a `CLOB` v2 cartridge in bytes (`16 + 1,796 = 1,812 B`).
pub const CLOB_V2_TOTAL_BYTES: usize = CLOB_V2_HEADER_BYTES + CLOB_V2_PAYLOAD_BYTES;

/// Exact byte size of [`ShadowFloor32`].
pub const SHADOW_FLOOR_32_BYTES: usize = 32;

/// Combined `FPCINE01` + `CLOB` v2 SRAM budget footprint (`14,244 B`).
pub const COMBINED_FPCINE01_CLOB_V2_BYTES: usize = CINEMA_CARTRIDGE_BYTES + CLOB_V2_TOTAL_BYTES;

/// Fixed byte size of the companion `FPCINE01` cartridge prefix (`12,432 B`).
pub const FPCINE01_CARTRIDGE_BYTES: usize = 12_432;

/// Expected magic header bytes for a companion `FPCINE01` cartridge.
pub const FPCINE01_MAGIC: [u8; 8] = *b"FPCINE01";

/// Exact serialized size of a paired `FPCINE01` + `CLOB` v2 cartridge (`14,244 B <= 16,384 B`).
pub const PAIRED_CARTRIDGE_BYTES: usize = FPCINE01_CARTRIDGE_BYTES + CLOB_V2_TOTAL_BYTES;

/// IEEE 802.3 CRC-32 reflected polynomial.
const CRC32_IEEE_POLY: u32 = 0xEDB8_8320;

/// Physical domain bounds for [`ShadowFloor32`].
const SHADOW_LSB_ENTROPY_MIN: f32 = 0.0;
const SHADOW_LSB_ENTROPY_MAX: f32 = 16.0;
const SHADOW_TOE_EV_MIN: f32 = -32.0;
const SHADOW_TOE_EV_MAX: f32 = 16.0;

// Element counts for each payload section.
pub const TEMPORAL_GRAIN_PSD_LEN: usize = 24;
pub const RADIAL_MTF_CA_LEN: usize = 65;
pub const HIGHLIGHT_CHROMA_PATH_LEN: usize = 64;
pub const KEY_LIGHT_DIPOLE_LEN: usize = 66;
pub const SHUTTER_PSF_LEN: usize = 32;
pub const MOFFAT_GLARE_LEN: usize = 19;
pub const SPATIAL_PSD_BETA_LEN: usize = 27;
pub const CLARITY_TENSOR_LEN: usize = 48;
pub const ASPECT_VIGNETTE_LEN: usize = 24;
pub const GATE_WEAVE_PSD_LEN: usize = 36;
pub const CUT_CADENCE_EV_LEN: usize = 36;

// Compile-time layout and SRAM budget proofs.
const _: () = assert!(CLOB_V2_HEADER_BYTES == 8 + 2 + 2 + 4);
const _: () = assert!(SHADOW_FLOOR_32_BYTES == 2 + 2 + 4 + 4 + 16 + 4);
const _: () = assert!(core::mem::size_of::<ShadowFloor32>() == SHADOW_FLOOR_32_BYTES);
const _: () = assert!(
    TEMPORAL_GRAIN_PSD_LEN * 4
        + RADIAL_MTF_CA_LEN * 4
        + HIGHLIGHT_CHROMA_PATH_LEN * 4
        + SHADOW_FLOOR_32_BYTES
        + KEY_LIGHT_DIPOLE_LEN * 4
        + SHUTTER_PSF_LEN * 4
        + MOFFAT_GLARE_LEN * 4
        + SPATIAL_PSD_BETA_LEN * 4
        + CLARITY_TENSOR_LEN * 4
        + ASPECT_VIGNETTE_LEN * 4
        + GATE_WEAVE_PSD_LEN * 4
        + CUT_CADENCE_EV_LEN * 4
        == CLOB_V2_PAYLOAD_BYTES
);
const _: () = assert!(CLOB_V2_TOTAL_BYTES == 1_812);
const _: () = assert!(CINEMA_CARTRIDGE_BYTES == 12_432);
const _: () = assert!(FPCINE01_CARTRIDGE_BYTES == CINEMA_CARTRIDGE_BYTES);
const _: () = assert!(COMBINED_FPCINE01_CLOB_V2_BYTES == 14_244);
const _: () = assert!(COMBINED_FPCINE01_CLOB_V2_BYTES <= CINEMA_CARTRIDGE_MAX_BYTES);
const _: () = assert!(PAIRED_CARTRIDGE_BYTES == 14_244);
const _: () = assert!(PAIRED_CARTRIDGE_BYTES <= 16_384);
const _: () = assert!(PAIRED_CARTRIDGE_BYTES <= CINEMA_CARTRIDGE_MAX_BYTES);

// Payload field byte offsets (relative to start of payload).
const OFF_TEMPORAL_GRAIN_PSD: usize = 0;
const OFF_RADIAL_MTF_CA: usize = OFF_TEMPORAL_GRAIN_PSD + TEMPORAL_GRAIN_PSD_LEN * 4;
const OFF_HIGHLIGHT_CHROMA_PATH: usize = OFF_RADIAL_MTF_CA + RADIAL_MTF_CA_LEN * 4;
const OFF_SHADOW_FLOOR: usize = OFF_HIGHLIGHT_CHROMA_PATH + HIGHLIGHT_CHROMA_PATH_LEN * 4;
const OFF_KEY_LIGHT_DIPOLE: usize = OFF_SHADOW_FLOOR + SHADOW_FLOOR_32_BYTES;
const OFF_SHUTTER_PSF: usize = OFF_KEY_LIGHT_DIPOLE + KEY_LIGHT_DIPOLE_LEN * 4;
const OFF_MOFFAT_GLARE: usize = OFF_SHUTTER_PSF + SHUTTER_PSF_LEN * 4;
const OFF_SPATIAL_PSD_BETA: usize = OFF_MOFFAT_GLARE + MOFFAT_GLARE_LEN * 4;
const OFF_CLARITY_TENSOR: usize = OFF_SPATIAL_PSD_BETA + SPATIAL_PSD_BETA_LEN * 4;
const OFF_ASPECT_VIGNETTE: usize = OFF_CLARITY_TENSOR + CLARITY_TENSOR_LEN * 4;
const OFF_GATE_WEAVE_PSD: usize = OFF_ASPECT_VIGNETTE + ASPECT_VIGNETTE_LEN * 4;
const OFF_CUT_CADENCE_EV: usize = OFF_GATE_WEAVE_PSD + GATE_WEAVE_PSD_LEN * 4;
const _: () = assert!(OFF_CUT_CADENCE_EV + CUT_CADENCE_EV_LEN * 4 == CLOB_V2_PAYLOAD_BYTES);

/// Compact 32-byte shadow floor and sensor toe descriptor.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowFloor32 {
    /// Measured black/noise floor code value (`u16`).
    pub floor_u16: u16,
    /// Number of skipped/clipped bottom code bins (`u16`).
    pub skip_u16: u16,
    /// Entropy of the least-significant bits in the shadow floor window (bits).
    pub lsb_entropy: f32,
    /// Shadow toe transition point in exposure stops (EV).
    pub toe_ev: f32,
    /// Four piecewise log-shadow recovery slopes.
    pub slopes: [f32; 4],
    /// Four compact status/codec flag bytes.
    pub flags: [u8; 4],
}

impl Default for ShadowFloor32 {
    fn default() -> Self {
        Self {
            floor_u16: 0,
            skip_u16: 0,
            lsb_entropy: 0.0,
            toe_ev: -6.0,
            slopes: [1.0, 1.0, 1.0, 1.0],
            flags: [0; 4],
        }
    }
}

/// Complete `CLOB` v2 zero-pixel optical statistics cartridge (`1,796 B` payload).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClobV2 {
    /// 3 luma bands x 4 radial frequencies x 2 temporal lags.
    pub temporal_grain_psd: [f32; TEMPORAL_GRAIN_PSD_LEN],
    /// 5 radial rings x 3 channels x 4 MTF taps + 5 lateral CA shifts.
    pub radial_mtf_ca: [f32; RADIAL_MTF_CA_LEN],
    /// 16 highlight bins x 4 `(du', dv', slope, var)`.
    pub highlight_chroma_path: [f32; HIGHLIGHT_CHROMA_PATH_LEN],
    /// 32-byte shadow floor descriptor.
    pub shadow_floor: ShadowFloor32,
    /// 8x8 polar key-light dipole + 2 vertical/horizontal tilts.
    pub key_light_dipole: [f32; KEY_LIGHT_DIPOLE_LEN],
    /// 8 speed bins x 4 shutter PSF moments.
    pub shutter_psf: [f32; SHUTTER_PSF_LEN],
    /// 3 channels x 6 Moffat glare parameters + scalar veil floor.
    pub moffat_glare: [f32; MOFFAT_GLARE_LEN],
    /// 3 zones x 3 channels x 3 `(beta, curv, break_f)`.
    pub spatial_psd_beta: [f32; SPATIAL_PSD_BETA_LEN],
    /// 4 octaves x 4 luma bins x `(p10, p50, p90)`.
    pub clarity_tensor: [f32; CLARITY_TENSOR_LEN],
    /// 3 aspect ratios x `(aspect, c0, c1, c2, c3, rt, gt, bt)`.
    pub aspect_vignette: [f32; ASPECT_VIGNETTE_LEN],
    /// 12 frequency bins x 3 axes `(dx, dy, dtheta)`.
    pub gate_weave_psd: [f32; GATE_WEAVE_PSD_LEN],
    /// Weibull `(k, lam)` + 4x4 EV histogram + 4x4 CCT histogram + 2 summary stats.
    pub cut_cadence_ev: [f32; CUT_CADENCE_EV_LEN],
}

impl Default for ClobV2 {
    fn default() -> Self {
        Self::neutral_identity()
    }
}

/// Errors returned when validating, encoding, or decoding a `CLOB` v2 cartridge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClobV2Error {
    /// Input buffer length does not equal [`CLOB_V2_TOTAL_BYTES`] (`1,812 B`).
    InvalidLength { got: usize, expected: usize },
    /// Header magic bytes do not equal [`CLOB_V2_MAGIC`] (`b"FPCLOB02"`).
    InvalidMagic { got: [u8; 8] },
    /// Header version is not [`CLOB_V2_VERSION`] (`2`).
    UnsupportedVersion { got: u16, expected: u16 },
    /// Header flags field is non-zero.
    InvalidFlags { got: u16 },
    /// Header IEEE CRC-32 does not match the payload bytes.
    CrcMismatch { expected: u32, actual: u32 },
    /// A float field contains `NaN` or `±Inf`.
    NonFiniteFloat { field: &'static str, index: usize },
    /// A field violates its physical domain contract.
    DomainOutOfRange {
        field: &'static str,
        index: usize,
        reason: &'static str,
    },
    /// Companion `FPCINE01` prefix magic bytes do not equal `b"FPCINE01"`.
    InvalidFpcine01Magic { got: [u8; 8] },
}

impl fmt::Display for ClobV2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength { got, expected } => {
                write!(f, "invalid CLOB v2 length: got {got} B, expected {expected} B")
            }
            Self::InvalidMagic { got } => {
                write!(f, "invalid CLOB v2 magic: {got:?}")
            }
            Self::UnsupportedVersion { got, expected } => {
                write!(f, "unsupported CLOB v2 version: got {got}, expected {expected}")
            }
            Self::InvalidFlags { got } => {
                write!(f, "invalid CLOB v2 header flags: {got:#06x} (expected 0)")
            }
            Self::CrcMismatch { expected, actual } => {
                write!(
                    f,
                    "CLOB v2 CRC-32 mismatch: header={expected:#010x}, computed={actual:#010x}"
                )
            }
            Self::NonFiniteFloat { field, index } => {
                write!(f, "non-finite f32 in CLOB v2 field `{field}[{index}]`")
            }
            Self::DomainOutOfRange {
                field,
                index,
                reason,
            } => {
                write!(
                    f,
                    "out-of-domain value in CLOB v2 field `{field}[{index}]`: {reason}"
                )
            }
            Self::InvalidFpcine01Magic { got } => {
                write!(f, "invalid FPCINE01 companion magic: {got:?}")
            }
        }
    }
}

impl std::error::Error for ClobV2Error {}

/// Precompute the 256-entry reflected IEEE 802.3 CRC-32 lookup table.
const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (CRC32_IEEE_POLY & mask);
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32_IEEE_TABLE: [u32; 256] = build_crc32_table();

/// Compute IEEE 802.3 CRC-32 (`0xEDB8_8320`, matching Python `zlib.crc32`)
/// using a compile-time 256-entry lookup table.
#[must_use]
pub const fn ieee_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    let mut i = 0;
    while i < data.len() {
        let idx = ((crc ^ (data[i] as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_IEEE_TABLE[idx];
        i += 1;
    }
    !crc
}

/// Encode a companion `FPCINE01` (`12,432 B`) and [`ClobV2`] (`1,812 B`) into a
/// contiguous `14,244 B` paired cartridge buffer with zero heap allocations.
pub fn encode_paired_bytes(
    fpcine01: &[u8],
    clob: &ClobV2,
) -> Result<[u8; PAIRED_CARTRIDGE_BYTES], ClobV2Error> {
    if fpcine01.len() != FPCINE01_CARTRIDGE_BYTES {
        return Err(ClobV2Error::InvalidLength {
            got: fpcine01.len(),
            expected: FPCINE01_CARTRIDGE_BYTES,
        });
    }
    let mut magic = [0_u8; 8];
    magic.copy_from_slice(&fpcine01[0..8]);
    if magic != FPCINE01_MAGIC {
        return Err(ClobV2Error::InvalidFpcine01Magic { got: magic });
    }

    let mut out = [0_u8; PAIRED_CARTRIDGE_BYTES];
    let (head, tail) = out.split_at_mut(FPCINE01_CARTRIDGE_BYTES);
    let tail_arr: &mut [u8; CLOB_V2_TOTAL_BYTES] = tail
        .try_into()
        .expect("PAIRED_CARTRIDGE_BYTES == FPCINE01_CARTRIDGE_BYTES + CLOB_V2_TOTAL_BYTES");
    clob.encode_into(tail_arr)?;
    head.copy_from_slice(fpcine01);
    Ok(out)
}

/// Validate and split a `14,244 B` paired cartridge buffer into its `FPCINE01`
/// slice (`12,432 B`) and decoded [`ClobV2`] companion (`1,812 B`).
pub fn decode_paired_bytes(bytes: &[u8]) -> Result<(&[u8], ClobV2), ClobV2Error> {
    if bytes.len() != PAIRED_CARTRIDGE_BYTES {
        return Err(ClobV2Error::InvalidLength {
            got: bytes.len(),
            expected: PAIRED_CARTRIDGE_BYTES,
        });
    }
    let mut magic = [0_u8; 8];
    magic.copy_from_slice(&bytes[0..8]);
    if magic != FPCINE01_MAGIC {
        return Err(ClobV2Error::InvalidFpcine01Magic { got: magic });
    }

    let clob = ClobV2::from_bytes(&bytes[FPCINE01_CARTRIDGE_BYTES..])?;
    Ok((&bytes[..FPCINE01_CARTRIDGE_BYTES], clob))
}

impl ClobV2 {
    /// Physically neutral identity cartridge (all values finite, zero heap allocation).
    #[must_use]
    pub const fn neutral_identity() -> Self {
        let mut radial_mtf_ca = [0.0_f32; RADIAL_MTF_CA_LEN];
        let mut ring = 0;
        while ring < 5 {
            let mut ch = 0;
            while ch < 3 {
                // First MTF tap = 1.0 (identity), higher frequency taps = 0.0.
                radial_mtf_ca[ring * 12 + ch * 4] = 1.0;
                ch += 1;
            }
            ring += 1;
        }

        let mut aspect_vignette = [0.0_f32; ASPECT_VIGNETTE_LEN];
        // Three standard cinema aspects with identity vignette (c0 = 1.0, others = 0.0).
        aspect_vignette[0] = 16.0 / 9.0;
        aspect_vignette[1] = 1.0;
        aspect_vignette[8] = 1.85;
        aspect_vignette[9] = 1.0;
        aspect_vignette[16] = 2.39;
        aspect_vignette[17] = 1.0;

        let mut cut_cadence_ev = [0.0_f32; CUT_CADENCE_EV_LEN];
        // Neutral Weibull shape/scale defaults (k = 1.5, lambda = 4.0 s).
        cut_cadence_ev[0] = 1.5;
        cut_cadence_ev[1] = 4.0;

        Self {
            temporal_grain_psd: [0.0; TEMPORAL_GRAIN_PSD_LEN],
            radial_mtf_ca,
            highlight_chroma_path: [0.0; HIGHLIGHT_CHROMA_PATH_LEN],
            shadow_floor: ShadowFloor32 {
                floor_u16: 0,
                skip_u16: 0,
                lsb_entropy: 0.0,
                toe_ev: -6.0,
                slopes: [1.0, 1.0, 1.0, 1.0],
                flags: [0; 4],
            },
            key_light_dipole: [0.0; KEY_LIGHT_DIPOLE_LEN],
            shutter_psf: [0.0; SHUTTER_PSF_LEN],
            moffat_glare: [0.0; MOFFAT_GLARE_LEN],
            spatial_psd_beta: [0.0; SPATIAL_PSD_BETA_LEN],
            clarity_tensor: [0.0; CLARITY_TENSOR_LEN],
            aspect_vignette,
            gate_weave_psd: [0.0; GATE_WEAVE_PSD_LEN],
            cut_cadence_ev,
        }
    }

    /// Combined serialized size with `FPCINE01` (`12,432 + 1,812 = 14,244 B`).
    #[must_use]
    pub const fn combined_sram_bytes() -> usize {
        COMBINED_FPCINE01_CLOB_V2_BYTES
    }

    /// Validate finiteness and physical domain bounds across all sections.
    pub fn validate(&self) -> Result<(), ClobV2Error> {
        check_finite_slice("temporal_grain_psd", &self.temporal_grain_psd)?;
        check_finite_slice("radial_mtf_ca", &self.radial_mtf_ca)?;
        check_finite_slice("highlight_chroma_path", &self.highlight_chroma_path)?;
        if !self.shadow_floor.lsb_entropy.is_finite() {
            return Err(ClobV2Error::NonFiniteFloat {
                field: "shadow_floor.lsb_entropy",
                index: 0,
            });
        }
        if !self.shadow_floor.toe_ev.is_finite() {
            return Err(ClobV2Error::NonFiniteFloat {
                field: "shadow_floor.toe_ev",
                index: 0,
            });
        }
        check_finite_slice("shadow_floor.slopes", &self.shadow_floor.slopes)?;
        check_finite_slice("key_light_dipole", &self.key_light_dipole)?;
        check_finite_slice("shutter_psf", &self.shutter_psf)?;
        check_finite_slice("moffat_glare", &self.moffat_glare)?;
        check_finite_slice("spatial_psd_beta", &self.spatial_psd_beta)?;
        check_finite_slice("clarity_tensor", &self.clarity_tensor)?;
        check_finite_slice("aspect_vignette", &self.aspect_vignette)?;
        check_finite_slice("gate_weave_psd", &self.gate_weave_psd)?;
        check_finite_slice("cut_cadence_ev", &self.cut_cadence_ev)?;

        // Physical domain bounds (matching extractor contract).
        let sf = &self.shadow_floor;
        if !(SHADOW_LSB_ENTROPY_MIN..=SHADOW_LSB_ENTROPY_MAX).contains(&sf.lsb_entropy) {
            return Err(ClobV2Error::DomainOutOfRange {
                field: "shadow_floor.lsb_entropy",
                index: 0,
                reason: "must be in [0.0, 16.0]",
            });
        }
        if !(SHADOW_TOE_EV_MIN..=SHADOW_TOE_EV_MAX).contains(&sf.toe_ev) {
            return Err(ClobV2Error::DomainOutOfRange {
                field: "shadow_floor.toe_ev",
                index: 0,
                reason: "must be in [-32.0, 16.0]",
            });
        }
        check_non_negative_slice("shadow_floor.slopes", &sf.slopes)?;
        if sf.skip_u16 > sf.floor_u16 {
            return Err(ClobV2Error::DomainOutOfRange {
                field: "shadow_floor.skip_u16",
                index: 0,
                reason: "must be <= floor_u16 (or both 0)",
            });
        }
        check_non_negative_slice("temporal_grain_psd", &self.temporal_grain_psd)?;
        check_non_negative_slice("gate_weave_psd", &self.gate_weave_psd)?;
        let wk = self.cut_cadence_ev[0];
        let wlam = self.cut_cadence_ev[1];
        if (wk == 0.0) != (wlam == 0.0) {
            return Err(ClobV2Error::DomainOutOfRange {
                field: "cut_cadence_ev",
                index: 0,
                reason: "Weibull (k, lambda) must both be zero or both > 0.0",
            });
        }
        if wk < 0.0 {
            return Err(ClobV2Error::DomainOutOfRange {
                field: "cut_cadence_ev",
                index: 0,
                reason: "Weibull k must be > 0.0 when non-zero",
            });
        }
        if wlam < 0.0 {
            return Err(ClobV2Error::DomainOutOfRange {
                field: "cut_cadence_ev",
                index: 1,
                reason: "Weibull lambda must be > 0.0 when non-zero",
            });
        }
        Ok(())
    }

    /// Encode this cartridge into a caller-provided fixed-size buffer with zero heap allocations.
    pub fn encode_into(&self, out: &mut [u8; CLOB_V2_TOTAL_BYTES]) -> Result<(), ClobV2Error> {
        self.validate()?;

        let payload = &mut out[CLOB_V2_HEADER_BYTES..CLOB_V2_TOTAL_BYTES];
        write_f32_array(payload, OFF_TEMPORAL_GRAIN_PSD, &self.temporal_grain_psd);
        write_f32_array(payload, OFF_RADIAL_MTF_CA, &self.radial_mtf_ca);
        write_f32_array(payload, OFF_HIGHLIGHT_CHROMA_PATH, &self.highlight_chroma_path);
        write_shadow_floor(payload, OFF_SHADOW_FLOOR, &self.shadow_floor);
        write_f32_array(payload, OFF_KEY_LIGHT_DIPOLE, &self.key_light_dipole);
        write_f32_array(payload, OFF_SHUTTER_PSF, &self.shutter_psf);
        write_f32_array(payload, OFF_MOFFAT_GLARE, &self.moffat_glare);
        write_f32_array(payload, OFF_SPATIAL_PSD_BETA, &self.spatial_psd_beta);
        write_f32_array(payload, OFF_CLARITY_TENSOR, &self.clarity_tensor);
        write_f32_array(payload, OFF_ASPECT_VIGNETTE, &self.aspect_vignette);
        write_f32_array(payload, OFF_GATE_WEAVE_PSD, &self.gate_weave_psd);
        write_f32_array(payload, OFF_CUT_CADENCE_EV, &self.cut_cadence_ev);

        let crc = ieee_crc32(payload);
        out[0..8].copy_from_slice(&CLOB_V2_MAGIC);
        out[8..10].copy_from_slice(&CLOB_V2_VERSION.to_le_bytes());
        out[10..12].copy_from_slice(&CLOB_V2_FLAGS.to_le_bytes());
        out[12..16].copy_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Encode this cartridge into a stack-allocated `[u8; 1_812]` with zero heap allocations.
    pub fn to_bytes(&self) -> Result<[u8; CLOB_V2_TOTAL_BYTES], ClobV2Error> {
        let mut buf = [0_u8; CLOB_V2_TOTAL_BYTES];
        self.encode_into(&mut buf)?;
        Ok(buf)
    }

    /// Strictly decode and verify a `CLOB` v2 cartridge with zero heap allocations.
    ///
    /// Rejects wrong length, bad magic, unsupported version, non-zero flags,
    /// IEEE CRC-32 mismatch, and any non-finite (`NaN`/`±Inf`) `f32`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ClobV2Error> {
        if bytes.len() != CLOB_V2_TOTAL_BYTES {
            return Err(ClobV2Error::InvalidLength {
                got: bytes.len(),
                expected: CLOB_V2_TOTAL_BYTES,
            });
        }

        let mut magic = [0_u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        if magic != CLOB_V2_MAGIC {
            return Err(ClobV2Error::InvalidMagic { got: magic });
        }

        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != CLOB_V2_VERSION {
            return Err(ClobV2Error::UnsupportedVersion {
                got: version,
                expected: CLOB_V2_VERSION,
            });
        }

        let flags = u16::from_le_bytes([bytes[10], bytes[11]]);
        if flags != CLOB_V2_FLAGS {
            return Err(ClobV2Error::InvalidFlags { got: flags });
        }

        let expected_crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let payload = &bytes[CLOB_V2_HEADER_BYTES..CLOB_V2_TOTAL_BYTES];
        let actual_crc = ieee_crc32(payload);
        if actual_crc != expected_crc {
            return Err(ClobV2Error::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let cartridge = Self {
            temporal_grain_psd: read_f32_array(payload, OFF_TEMPORAL_GRAIN_PSD, "temporal_grain_psd")?,
            radial_mtf_ca: read_f32_array(payload, OFF_RADIAL_MTF_CA, "radial_mtf_ca")?,
            highlight_chroma_path: read_f32_array(
                payload,
                OFF_HIGHLIGHT_CHROMA_PATH,
                "highlight_chroma_path",
            )?,
            shadow_floor: read_shadow_floor(payload, OFF_SHADOW_FLOOR)?,
            key_light_dipole: read_f32_array(payload, OFF_KEY_LIGHT_DIPOLE, "key_light_dipole")?,
            shutter_psf: read_f32_array(payload, OFF_SHUTTER_PSF, "shutter_psf")?,
            moffat_glare: read_f32_array(payload, OFF_MOFFAT_GLARE, "moffat_glare")?,
            spatial_psd_beta: read_f32_array(payload, OFF_SPATIAL_PSD_BETA, "spatial_psd_beta")?,
            clarity_tensor: read_f32_array(payload, OFF_CLARITY_TENSOR, "clarity_tensor")?,
            aspect_vignette: read_f32_array(payload, OFF_ASPECT_VIGNETTE, "aspect_vignette")?,
            gate_weave_psd: read_f32_array(payload, OFF_GATE_WEAVE_PSD, "gate_weave_psd")?,
            cut_cadence_ev: read_f32_array(payload, OFF_CUT_CADENCE_EV, "cut_cadence_ev")?,
        };
        cartridge.validate()?;
        Ok(cartridge)
    }
}

#[inline]
fn check_finite_slice(field: &'static str, values: &[f32]) -> Result<(), ClobV2Error> {
    for (index, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(ClobV2Error::NonFiniteFloat { field, index });
        }
    }
    Ok(())
}

#[inline]
fn check_non_negative_slice(field: &'static str, values: &[f32]) -> Result<(), ClobV2Error> {
    for (index, &v) in values.iter().enumerate() {
        if v < 0.0 {
            return Err(ClobV2Error::DomainOutOfRange {
                field,
                index,
                reason: "must be >= 0.0",
            });
        }
    }
    Ok(())
}

#[inline]
fn write_f32_array<const N: usize>(payload: &mut [u8], offset: usize, values: &[f32; N]) {
    let mut i = 0;
    while i < N {
        let start = offset + i * 4;
        payload[start..start + 4].copy_from_slice(&values[i].to_le_bytes());
        i += 1;
    }
}

#[inline]
fn read_f32_array<const N: usize>(
    payload: &[u8],
    offset: usize,
    field: &'static str,
) -> Result<[f32; N], ClobV2Error> {
    let mut out = [0.0_f32; N];
    let mut i = 0;
    while i < N {
        let start = offset + i * 4;
        let v = f32::from_le_bytes([
            payload[start],
            payload[start + 1],
            payload[start + 2],
            payload[start + 3],
        ]);
        if !v.is_finite() {
            return Err(ClobV2Error::NonFiniteFloat { field, index: i });
        }
        out[i] = v;
        i += 1;
    }
    Ok(out)
}

#[inline]
fn write_shadow_floor(payload: &mut [u8], offset: usize, sf: &ShadowFloor32) {
    payload[offset..offset + 2].copy_from_slice(&sf.floor_u16.to_le_bytes());
    payload[offset + 2..offset + 4].copy_from_slice(&sf.skip_u16.to_le_bytes());
    payload[offset + 4..offset + 8].copy_from_slice(&sf.lsb_entropy.to_le_bytes());
    payload[offset + 8..offset + 12].copy_from_slice(&sf.toe_ev.to_le_bytes());
    write_f32_array(payload, offset + 12, &sf.slopes);
    payload[offset + 28..offset + 32].copy_from_slice(&sf.flags);
}

#[inline]
fn read_shadow_floor(payload: &[u8], offset: usize) -> Result<ShadowFloor32, ClobV2Error> {
    let floor_u16 = u16::from_le_bytes([payload[offset], payload[offset + 1]]);
    let skip_u16 = u16::from_le_bytes([payload[offset + 2], payload[offset + 3]]);
    let lsb_entropy = f32::from_le_bytes([
        payload[offset + 4],
        payload[offset + 5],
        payload[offset + 6],
        payload[offset + 7],
    ]);
    if !lsb_entropy.is_finite() {
        return Err(ClobV2Error::NonFiniteFloat {
            field: "shadow_floor.lsb_entropy",
            index: 0,
        });
    }
    let toe_ev = f32::from_le_bytes([
        payload[offset + 8],
        payload[offset + 9],
        payload[offset + 10],
        payload[offset + 11],
    ]);
    if !toe_ev.is_finite() {
        return Err(ClobV2Error::NonFiniteFloat {
            field: "shadow_floor.toe_ev",
            index: 0,
        });
    }
    let slopes = read_f32_array(payload, offset + 12, "shadow_floor.slopes")?;
    let flags = [
        payload[offset + 28],
        payload[offset + 29],
        payload[offset + 30],
        payload[offset + 31],
    ];
    Ok(ShadowFloor32 {
        floor_u16,
        skip_u16,
        lsb_entropy,
        toe_ev,
        slopes,
        flags,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic in-domain synthetic cartridge covering every payload section.
    ///
    /// All fields satisfy physical domain bounds (`PSD >= 0`, `skip_u16 <= floor_u16`,
    /// `lsb_entropy` in `[0, 16]`, `toe_ev` in `[-32, 16]`, `slopes >= 0`,
    /// Weibull `(k, lambda) > 0`).
    fn sample_cartridge() -> ClobV2 {
        let mut c = ClobV2::neutral_identity();
        for (i, v) in c.temporal_grain_psd.iter_mut().enumerate() {
            *v = (i as f32) * 0.0125 + 0.001;
        }
        for (i, v) in c.radial_mtf_ca.iter_mut().enumerate() {
            *v = 1.0 - (i as f32) * 0.01;
        }
        for (i, v) in c.highlight_chroma_path.iter_mut().enumerate() {
            *v = ((i as f32) - 32.0) * 0.0025;
        }
        c.shadow_floor = ShadowFloor32 {
            floor_u16: 64,
            skip_u16: 3,
            lsb_entropy: 0.94,
            toe_ev: -7.25,
            slopes: [0.42, 0.78, 1.01, 1.15],
            flags: [0x01, 0x02, 0x04, 0x80],
        };
        for (i, v) in c.key_light_dipole.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37).sin();
        }
        for (i, v) in c.shutter_psf.iter_mut().enumerate() {
            *v = (i as f32) * 0.0625;
        }
        for (i, v) in c.moffat_glare.iter_mut().enumerate() {
            *v = 0.05 + (i as f32) * 0.03;
        }
        for (i, v) in c.spatial_psd_beta.iter_mut().enumerate() {
            *v = -1.8 + (i as f32) * 0.05;
        }
        for (i, v) in c.clarity_tensor.iter_mut().enumerate() {
            *v = (i as f32) * 0.02 - 0.1;
        }
        for (i, v) in c.aspect_vignette.iter_mut().enumerate() {
            *v = 0.1 * (i as f32) + 0.5;
        }
        for (i, v) in c.gate_weave_psd.iter_mut().enumerate() {
            *v = (i as f32) * 0.0015;
        }
        for (i, v) in c.cut_cadence_ev.iter_mut().enumerate() {
            *v = 0.25 * (i as f32) + 0.125;
        }
        c
    }

    fn resign_crc(buf: &mut [u8; CLOB_V2_TOTAL_BYTES]) {
        let crc = ieee_crc32(&buf[CLOB_V2_HEADER_BYTES..]);
        buf[12..16].copy_from_slice(&crc.to_le_bytes());
    }

    #[test]
    fn exact_sizes_and_sram_budget() {
        assert_eq!(CLOB_V2_HEADER_BYTES, 16);
        assert_eq!(CLOB_V2_PAYLOAD_BYTES, 1_796);
        assert_eq!(CLOB_V2_TOTAL_BYTES, 1_812);
        assert_eq!(core::mem::size_of::<ShadowFloor32>(), 32);
        assert_eq!(CINEMA_CARTRIDGE_BYTES, 12_432);
        assert_eq!(ClobV2::combined_sram_bytes(), 14_244);
        assert!(ClobV2::combined_sram_bytes() <= 16_384);
    }

    #[test]
    fn ieee_crc32_known_vector() {
        assert_eq!(ieee_crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(ieee_crc32(b""), 0x0000_0000);
    }

    #[test]
    fn byte_for_byte_roundtrip() {
        let original = sample_cartridge();
        let bytes = original.to_bytes().expect("encode valid CLOB v2");
        assert_eq!(bytes.len(), CLOB_V2_TOTAL_BYTES);
        assert_eq!(&bytes[0..8], &CLOB_V2_MAGIC);
        assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), 2);
        assert_eq!(u16::from_le_bytes([bytes[10], bytes[11]]), 0);

        let decoded = ClobV2::from_bytes(&bytes).expect("decode valid CLOB v2");
        assert_eq!(decoded, original);

        let reencoded = decoded.to_bytes().expect("re-encode decoded CLOB v2");
        assert_eq!(reencoded, bytes);
    }

    #[test]
    fn rejects_truncation_and_extension() {
        let bytes = sample_cartridge().to_bytes().unwrap();
        assert_eq!(
            ClobV2::from_bytes(&bytes[..bytes.len() - 1]),
            Err(ClobV2Error::InvalidLength {
                got: 1_811,
                expected: 1_812,
            })
        );
        let mut extended = [0_u8; CLOB_V2_TOTAL_BYTES + 1];
        extended[..CLOB_V2_TOTAL_BYTES].copy_from_slice(&bytes);
        assert_eq!(
            ClobV2::from_bytes(&extended),
            Err(ClobV2Error::InvalidLength {
                got: 1_813,
                expected: 1_812,
            })
        );
    }

    #[test]
    fn rejects_bad_magic_version_flags_and_tampered_payload() {
        let base = sample_cartridge().to_bytes().unwrap();

        let mut bad_magic = base;
        bad_magic[7] = b'1';
        assert_eq!(
            ClobV2::from_bytes(&bad_magic),
            Err(ClobV2Error::InvalidMagic { got: *b"FPCLOB01" })
        );

        let mut bad_ver = base;
        bad_ver[8..10].copy_from_slice(&3_u16.to_le_bytes());
        assert_eq!(
            ClobV2::from_bytes(&bad_ver),
            Err(ClobV2Error::UnsupportedVersion { got: 3, expected: 2 })
        );

        let mut bad_flags = base;
        bad_flags[10..12].copy_from_slice(&1_u16.to_le_bytes());
        assert_eq!(
            ClobV2::from_bytes(&bad_flags),
            Err(ClobV2Error::InvalidFlags { got: 1 })
        );

        let mut tampered = base;
        tampered[CLOB_V2_HEADER_BYTES + 40] ^= 0x01;
        let header_crc = u32::from_le_bytes([tampered[12], tampered[13], tampered[14], tampered[15]]);
        let actual_crc = ieee_crc32(&tampered[CLOB_V2_HEADER_BYTES..]);
        assert_ne!(header_crc, actual_crc);
        assert_eq!(
            ClobV2::from_bytes(&tampered),
            Err(ClobV2Error::CrcMismatch {
                expected: header_crc,
                actual: actual_crc,
            })
        );
    }

    #[test]
    fn rejects_non_finite_floats_on_decode_and_encode() {
        let mut c = sample_cartridge();
        c.moffat_glare[4] = f32::NAN;
        assert_eq!(
            c.to_bytes(),
            Err(ClobV2Error::NonFiniteFloat {
                field: "moffat_glare",
                index: 4,
            })
        );

        let mut raw = sample_cartridge().to_bytes().unwrap();
        let off = CLOB_V2_HEADER_BYTES + OFF_MOFFAT_GLARE + 4 * 4;
        raw[off..off + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        resign_crc(&mut raw);
        assert_eq!(
            ClobV2::from_bytes(&raw),
            Err(ClobV2Error::NonFiniteFloat {
                field: "moffat_glare",
                index: 4,
            })
        );

        let mut sf_raw = sample_cartridge().to_bytes().unwrap();
        let sf_off = CLOB_V2_HEADER_BYTES + OFF_SHADOW_FLOOR + 8;
        sf_raw[sf_off..sf_off + 4].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
        resign_crc(&mut sf_raw);
        assert_eq!(
            ClobV2::from_bytes(&sf_raw),
            Err(ClobV2Error::NonFiniteFloat {
                field: "shadow_floor.toe_ev",
                index: 0,
            })
        );
    }

    #[test]
    fn pinned_header_crc32_and_roundtrip_contract() {
        assert_eq!(CLOB_V2_MAGIC, *b"FPCLOB02");
        assert_eq!(CLOB_V2_VERSION, 2);
        assert_eq!(CLOB_V2_FLAGS, 0);
        assert_eq!(CLOB_V2_TOTAL_BYTES, 1_812);
        assert_eq!(ieee_crc32(b"123456789"), 0xcbf4_3926);

        let original = sample_cartridge();
        let bytes = original.to_bytes().expect("encode valid CLOB v2");
        assert_eq!(&bytes[0..8], &CLOB_V2_MAGIC);
        assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), CLOB_V2_VERSION);
        assert_eq!(u16::from_le_bytes([bytes[10], bytes[11]]), CLOB_V2_FLAGS);
        let stored_crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        assert_eq!(stored_crc, ieee_crc32(&bytes[CLOB_V2_HEADER_BYTES..]));

        let decoded = ClobV2::from_bytes(&bytes).expect("decode valid CLOB v2");
        assert_eq!(decoded, original);
        assert_eq!(decoded.to_bytes().expect("re-encode"), bytes);
        assert_eq!(decoded.shadow_floor.floor_u16, 64);
        assert_eq!(decoded.shadow_floor.skip_u16, 3);
        assert_eq!(decoded.shadow_floor.flags, [0x01, 0x02, 0x04, 0x80]);

        let neutral = ClobV2::neutral_identity();
        let neutral_bytes = neutral.to_bytes().expect("encode neutral identity");
        assert_eq!(
            ClobV2::from_bytes(&neutral_bytes).expect("decode neutral identity"),
            neutral
        );
        assert_eq!(
            neutral_bytes[CLOB_V2_HEADER_BYTES..].len(),
            CLOB_V2_PAYLOAD_BYTES
        );
        let neutral_crc =
            u32::from_le_bytes([neutral_bytes[12], neutral_bytes[13], neutral_bytes[14], neutral_bytes[15]]);
        assert_eq!(neutral_crc, ieee_crc32(&neutral_bytes[CLOB_V2_HEADER_BYTES..]));
    }

    #[test]
    fn crc32_table_matches_bitwise_reference() {
        let payloads: [&[u8]; 4] = [
            b"",
            b"123456789",
            b"FPCLOB02",
            &[0x00, 0xFF, 0xA5, 0x5A, 0x13, 0x37, 0x42, 0x99],
        ];
        for data in payloads {
            let mut crc = 0xFFFF_FFFF_u32;
            for &b in data {
                crc ^= b as u32;
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (CRC32_IEEE_POLY & mask);
                }
            }
            assert_eq!(ieee_crc32(data), !crc);
        }
    }

    #[test]
    fn rejects_shadow_floor_domain_violations() {
        let assert_roundtrip_rejected = |mut c: ClobV2, field: &str, index: usize| {
            let err = c.validate().expect_err("expected validate failure");
            assert!(matches!(
                err,
                ClobV2Error::DomainOutOfRange { field: f, index: i, .. } if f == field && i == index
            ));
            assert_eq!(c.to_bytes(), Err(err));

            // Also verify `from_bytes` rejects a properly CRC-signed out-of-domain buffer.
            let mut raw = sample_cartridge().to_bytes().unwrap();
            let payload = &mut raw[CLOB_V2_HEADER_BYTES..];
            write_shadow_floor(payload, OFF_SHADOW_FLOOR, &c.shadow_floor);
            resign_crc(&mut raw);
            assert_eq!(ClobV2::from_bytes(&raw), Err(err));

            c.shadow_floor = ShadowFloor32::default();
            assert!(c.validate().is_ok());
        };

        let mut low_entropy = sample_cartridge();
        low_entropy.shadow_floor.lsb_entropy = -0.01;
        assert_roundtrip_rejected(low_entropy, "shadow_floor.lsb_entropy", 0);

        let mut high_entropy = sample_cartridge();
        high_entropy.shadow_floor.lsb_entropy = 16.01;
        assert_roundtrip_rejected(high_entropy, "shadow_floor.lsb_entropy", 0);

        let mut low_toe = sample_cartridge();
        low_toe.shadow_floor.toe_ev = -32.01;
        assert_roundtrip_rejected(low_toe, "shadow_floor.toe_ev", 0);

        let mut high_toe = sample_cartridge();
        high_toe.shadow_floor.toe_ev = 16.01;
        assert_roundtrip_rejected(high_toe, "shadow_floor.toe_ev", 0);

        let mut neg_slope = sample_cartridge();
        neg_slope.shadow_floor.slopes[2] = -0.1;
        assert_roundtrip_rejected(neg_slope, "shadow_floor.slopes", 2);

        let mut bad_skip = sample_cartridge();
        bad_skip.shadow_floor.floor_u16 = 16;
        bad_skip.shadow_floor.skip_u16 = 17;
        assert_roundtrip_rejected(bad_skip, "shadow_floor.skip_u16", 0);

        let mut zero_floor_nonzero_skip = sample_cartridge();
        zero_floor_nonzero_skip.shadow_floor.floor_u16 = 0;
        zero_floor_nonzero_skip.shadow_floor.skip_u16 = 1;
        assert_roundtrip_rejected(zero_floor_nonzero_skip, "shadow_floor.skip_u16", 0);

        // Allowed boundary values: floor == skip == 0, extreme inclusive limits.
        let mut valid_bounds = sample_cartridge();
        valid_bounds.shadow_floor = ShadowFloor32 {
            floor_u16: 0,
            skip_u16: 0,
            lsb_entropy: 16.0,
            toe_ev: -32.0,
            slopes: [0.0; 4],
            flags: [0; 4],
        };
        assert!(valid_bounds.to_bytes().is_ok());
        valid_bounds.shadow_floor.lsb_entropy = 0.0;
        valid_bounds.shadow_floor.toe_ev = 16.0;
        valid_bounds.shadow_floor.floor_u16 = 64;
        valid_bounds.shadow_floor.skip_u16 = 64;
        assert!(valid_bounds.to_bytes().is_ok());
    }

    #[test]
    fn rejects_psd_and_weibull_domain_violations() {
        let mut bad_grain = sample_cartridge();
        bad_grain.temporal_grain_psd[7] = -1e-6;
        let err = bad_grain.to_bytes().expect_err("negative grain PSD");
        assert!(matches!(
            err,
            ClobV2Error::DomainOutOfRange {
                field: "temporal_grain_psd",
                index: 7,
                ..
            }
        ));
        let mut raw = sample_cartridge().to_bytes().unwrap();
        let off = CLOB_V2_HEADER_BYTES + OFF_TEMPORAL_GRAIN_PSD + 7 * 4;
        raw[off..off + 4].copy_from_slice(&(-1e-6_f32).to_le_bytes());
        resign_crc(&mut raw);
        assert_eq!(ClobV2::from_bytes(&raw), Err(err));

        let mut bad_weave = sample_cartridge();
        bad_weave.gate_weave_psd[11] = -0.25;
        let err = bad_weave.to_bytes().expect_err("negative gate weave PSD");
        assert!(matches!(
            err,
            ClobV2Error::DomainOutOfRange {
                field: "gate_weave_psd",
                index: 11,
                ..
            }
        ));
        let mut raw = sample_cartridge().to_bytes().unwrap();
        let off = CLOB_V2_HEADER_BYTES + OFF_GATE_WEAVE_PSD + 11 * 4;
        raw[off..off + 4].copy_from_slice(&(-0.25_f32).to_le_bytes());
        resign_crc(&mut raw);
        assert_eq!(ClobV2::from_bytes(&raw), Err(err));

        let mut bad_k = sample_cartridge();
        bad_k.cut_cadence_ev[0] = -1.0;
        let err = bad_k.to_bytes().expect_err("negative Weibull k");
        assert!(matches!(
            err,
            ClobV2Error::DomainOutOfRange {
                field: "cut_cadence_ev",
                index: 0,
                ..
            }
        ));

        let mut bad_lam = sample_cartridge();
        bad_lam.cut_cadence_ev[1] = -0.5;
        let err = bad_lam.to_bytes().expect_err("negative Weibull lambda");
        assert!(matches!(
            err,
            ClobV2Error::DomainOutOfRange {
                field: "cut_cadence_ev",
                index: 1,
                ..
            }
        ));

        // Zero Weibull parameters are permitted (disabled/unset).
        let mut zero_weibull = sample_cartridge();
        zero_weibull.cut_cadence_ev[0] = 0.0;
        zero_weibull.cut_cadence_ev[1] = 0.0;
        assert!(zero_weibull.to_bytes().is_ok());
    }

    #[test]
    fn paired_cartridge_roundtrip_and_rejection() {
        assert_eq!(PAIRED_CARTRIDGE_BYTES, 14_244);
        assert!(PAIRED_CARTRIDGE_BYTES <= 16_384);

        let mut fpcine01 = [0x5A_u8; FPCINE01_CARTRIDGE_BYTES];
        fpcine01[0..8].copy_from_slice(&FPCINE01_MAGIC);
        let clob = sample_cartridge();

        let paired = encode_paired_bytes(&fpcine01, &clob).expect("encode paired cartridge");
        assert_eq!(paired.len(), PAIRED_CARTRIDGE_BYTES);
        assert_eq!(&paired[..8], b"FPCINE01");
        assert_eq!(&paired[FPCINE01_CARTRIDGE_BYTES..FPCINE01_CARTRIDGE_BYTES + 8], b"FPCLOB02");

        let (head, decoded_clob) = decode_paired_bytes(&paired).expect("decode paired cartridge");
        assert_eq!(head, &fpcine01[..]);
        assert_eq!(decoded_clob, clob);

        assert_eq!(
            encode_paired_bytes(&fpcine01[..FPCINE01_CARTRIDGE_BYTES - 1], &clob),
            Err(ClobV2Error::InvalidLength {
                got: 12_431,
                expected: 12_432,
            })
        );
        let mut bad_prefix = fpcine01;
        bad_prefix[7] = b'2';
        assert_eq!(
            encode_paired_bytes(&bad_prefix, &clob),
            Err(ClobV2Error::InvalidFpcine01Magic { got: *b"FPCINE02" })
        );
        assert_eq!(
            decode_paired_bytes(&paired[..PAIRED_CARTRIDGE_BYTES - 1]),
            Err(ClobV2Error::InvalidLength {
                got: 14_243,
                expected: 14_244,
            })
        );
        let mut bad_paired = paired;
        bad_paired[0] = b'X';
        assert_eq!(
            decode_paired_bytes(&bad_paired),
            Err(ClobV2Error::InvalidFpcine01Magic { got: *b"XPCINE01" })
        );
    }
}
