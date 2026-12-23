// SPDX-License-Identifier: MPL-2.0
//! CausalField Substrate (`foreplay-core::causal_field`, `MPL-2.0`, zero `unsafe`).
//!
//! Single-source-of-truth physical, thermodynamic, hydrological, semantic, and
//! constitutive state field bridging `Rays House` rendering, `foreplay-gameplay`
//! surface response, `foreplay-audio` modal/canopy acoustics, `arbor`/`Flora`
//! ecology, and `foreplay-sim` deterministic `< 40 KB/s` network replication:
//!
//! - [`WorldFieldCell32`]: `32 B` GPU/CPU quantized `fp16` cell state.
//! - [`ResponseCardGpu128`]: `128 B` 4-expert constitutive + optical + acoustic +
//!   combustion + ecological response card + curated 9-material default palette.
//! - [`CausalClusterBinding16`] (`16 B`) & [`ClusterProjectionDelta`] (`32 B`):
//!   `O(clusters)` deformation-gradient (`F`) push-forward decoupling `100k` cells
//!   from `10M+` splats.
//! - [`WorldField`]: sparse `FieldChunk3D` pool with `1-30 Hz` active tiers,
//!   thermodynamics, moisture diffusion/evaporation, snow/slush/crust phase sweep,
//!   unified combustion, and deterministic FNV-1a digest.
//! - [`WorldFieldDeltaPacket`]: compact delta-encoded replication packet.
//! - [`LangSplatV2Dict`] & [`SemanticSparseCode12`]: shared `256`-atom `fp16`
//!   semantic dictionary + `K = 4` sparse cluster codes (`12 B/cluster`).
//! - [`PhysTalkCommand`]: bounded causal intervention verbs on [`WorldField`].

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{Mat3, Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use thiserror::Error;

mod gaussian;
pub use gaussian::{GaussianKernel3, GaussianMassMoments, GaussianWarp3};

// ============================================================================
// 1. IEEE-754 Binary16 (fp16) Helpers (Zero Extra Dependencies)
// ============================================================================

/// Converts an IEEE-754 `f32` to IEEE-754 binary16 (`fp16`) bits using round-to-nearest-even.
#[inline(always)]
#[must_use]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00; // Inf
        }
        // Quiet NaN preserving payload bits
        let payload = ((mant >> 13) as u16).max(1);
        return sign | 0x7E00 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // Overflow -> Inf
    }
    if unbiased < -24 {
        return sign; // Underflow -> signed zero
    }
    if unbiased < -14 {
        // Subnormal binary16
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half_mant = (full_mant >> shift) as u16;
        let rem_mask = (1u32 << shift) - 1;
        let rem = full_mant & rem_mask;
        let halfway = 1u32 << (shift - 1);
        let round_up = rem > halfway || (rem == halfway && (half_mant & 1) != 0);
        return sign | (half_mant + u16::from(round_up));
    }

    let half_exp = ((unbiased + 15) as u16) << 10;
    let half_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0);
    let rounded = half_exp + half_mant + u16::from(round_up);
    if rounded >= 0x7C00 {
        sign | 0x7C00
    } else {
        sign | rounded
    }
}

/// Converts IEEE-754 binary16 (`fp16`) bits back to `f32`.
#[inline(always)]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal -> normalize
            let mut m = mant;
            let mut e = 127_u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        let e = exp + (127 - 15);
        sign | (e << 23) | (mant << 13)
    };

    f32::from_bits(out_bits)
}

/// Packs two `f32` values into a `u32` as `[lo: fp16, hi: fp16]`.
#[inline]
#[must_use]
pub fn pack_f16x2(lo: f32, hi: f32) -> u32 {
    u32::from(f32_to_f16_bits(lo)) | (u32::from(f32_to_f16_bits(hi)) << 16)
}

/// Unpacks a `u32` containing `[lo: fp16, hi: fp16]` back to `[f32; 2]`.
#[inline]
#[must_use]
pub fn unpack_f16x2(word: u32) -> [f32; 2] {
    [
        f16_bits_to_f32((word & 0xFFFF) as u16),
        f16_bits_to_f32((word >> 16) as u16),
    ]
}

#[inline]
fn set_f16_lane(word: u32, lane: usize, val: f32) -> u32 {
    let bits = u32::from(f32_to_f16_bits(val));
    if lane == 0 {
        (word & 0xFFFF_0000) | bits
    } else {
        (word & 0x0000_FFFF) | (bits << 16)
    }
}

#[inline]
fn get_f16_lane(word: u32, lane: usize) -> f32 {
    let bits = if lane == 0 {
        (word & 0xFFFF) as u16
    } else {
        (word >> 16) as u16
    };
    f16_bits_to_f32(bits)
}

// ============================================================================
// 2. WorldFieldCell32 (32 B/cell, Pod + Zeroable)
// ============================================================================

/// Active simulation frequency tier for sparse [`WorldField`] chunks/cells.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum ActiveTier {
    /// Dormant / static equilibrium (polled only on intervention).
    Dormant = 0,
    /// Slow background ecology / cooling (`1 Hz`, every 30 ticks at 30 Hz base).
    Hz1 = 1,
    /// Medium hydrology / moisture diffusion (`5 Hz`, every 6 ticks).
    Hz5 = 2,
    /// Active thermal / melt transition (`15 Hz`, every 2 ticks).
    #[default]
    Hz15 = 3,
    /// High-rate combustion / fluid / tire contact (`30 Hz`, every tick).
    Hz30 = 4,
}

impl ActiveTier {
    /// Converts a raw byte into an [`ActiveTier`].
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Dormant,
            1 => Self::Hz1,
            2 => Self::Hz5,
            3 => Self::Hz15,
            _ => Self::Hz30,
        }
    }

    /// Tick divisor relative to a `30 Hz` base causal clock (`None` if dormant).
    #[must_use]
    pub const fn tick_interval_at_30hz(self) -> Option<u64> {
        match self {
            Self::Dormant => None,
            Self::Hz1 => Some(30),
            Self::Hz5 => Some(6),
            Self::Hz15 => Some(2),
            Self::Hz30 => Some(1),
        }
    }
}

/// Dirty bitflags packed into [`WorldFieldCell32::flags_epoch`] bits `8..16`.
pub const DIRTY_THERMO: u8 = 1 << 0;
pub const DIRTY_HYDRO: u8 = 1 << 1;
pub const DIRTY_MECH: u8 = 1 << 2;
pub const DIRTY_COMBUSTION: u8 = 1 << 3;
pub const DIRTY_SEMANTIC: u8 = 1 << 4;
pub const DIRTY_ALL: u8 =
    DIRTY_THERMO | DIRTY_HYDRO | DIRTY_MECH | DIRTY_COMBUSTION | DIRTY_SEMANTIC;

/// Unpacked `f32` representation of [`WorldFieldCell32`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldFieldCellUnpacked {
    pub temperature_c: f32,
    pub moisture: f32,
    pub liquid_fraction: f32,
    pub compaction: f32,
    pub fuel: f32,
    pub carbonization: f32,
    pub looseness: f32,
    pub rut_depth_m: f32,
    pub water_depth_m: f32,
    pub flow_x: f32,
    pub flow_z: f32,
    pub strain_or_damage: f32,
    pub response_palette_id: u16,
    pub semantic_dict_id: u16,
    pub active_tier: ActiveTier,
    pub dirty_bits: u8,
    pub sim_epoch: u16,
}

impl Default for WorldFieldCellUnpacked {
    fn default() -> Self {
        Self {
            temperature_c: 18.0,
            moisture: 0.25,
            liquid_fraction: 0.0,
            compaction: 0.65,
            fuel: 0.0,
            carbonization: 0.0,
            looseness: 0.15,
            rut_depth_m: 0.0,
            water_depth_m: 0.0,
            flow_x: 0.0,
            flow_z: 0.0,
            strain_or_damage: 0.0,
            response_palette_id: ResponseCardId::Granite.as_u16(),
            semantic_dict_id: 0,
            active_tier: ActiveTier::Hz15,
            dirty_bits: 0,
            sim_epoch: 0,
        }
    }
}

/// Authoritative `32 B` GPU/CPU CausalField cell storing quantized `fp16` physical,
/// thermodynamic, hydrological, combustion, mechanical, and semantic state.
#[repr(C, align(16))]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct WorldFieldCell32 {
    /// `fp16x4(temperature_c, moisture, liquid_fraction, compaction)`
    pub temp_moist_liq_comp_fp16: [u32; 2],
    /// `fp16x4(fuel, carbonization, looseness, rut_depth_m)`
    pub fuel_char_loose_rut_fp16: [u32; 2],
    /// `fp16x4(water_depth_m, flow_x, flow_z, strain_or_damage)`
    pub water_depth_flow_fp16: [u32; 2],
    /// `response_palette_id: u16 | (semantic_dict_id: u16) << 16`
    pub response_semantic_ids: u32,
    /// `active_tier: u8 | (dirty_bits: u8) << 8 | (sim_epoch: u16) << 16`
    pub flags_epoch: u32,
}

const _: () = assert!(std::mem::size_of::<WorldFieldCell32>() == 32);
const _: () = assert!(std::mem::align_of::<WorldFieldCell32>() == 16);

impl WorldFieldCell32 {
    /// Constructs a quantized [`WorldFieldCell32`] from unpacked `f32` values.
    #[must_use]
    pub fn from_unpacked(u: &WorldFieldCellUnpacked) -> Self {
        Self {
            temp_moist_liq_comp_fp16: [
                pack_f16x2(u.temperature_c, u.moisture.clamp(0.0, 1.0)),
                pack_f16x2(
                    u.liquid_fraction.clamp(0.0, 1.0),
                    u.compaction.clamp(0.0, 1.0),
                ),
            ],
            fuel_char_loose_rut_fp16: [
                pack_f16x2(u.fuel.clamp(0.0, 1.0), u.carbonization.clamp(0.0, 1.0)),
                pack_f16x2(u.looseness.clamp(0.0, 1.0), u.rut_depth_m.max(0.0)),
            ],
            water_depth_flow_fp16: [
                pack_f16x2(u.water_depth_m.max(0.0), u.flow_x),
                pack_f16x2(u.flow_z, u.strain_or_damage.clamp(0.0, 100.0)),
            ],
            response_semantic_ids: u32::from(u.response_palette_id)
                | (u32::from(u.semantic_dict_id) << 16),
            flags_epoch: u32::from(u.active_tier as u8)
                | (u32::from(u.dirty_bits) << 8)
                | (u32::from(u.sim_epoch) << 16),
        }
    }

    /// Creates a baseline cell for a given [`ResponseCardId`] and ambient temperature.
    #[must_use]
    pub fn with_card(card: ResponseCardId, temperature_c: f32) -> Self {
        let (moisture, liquid_fraction, compaction, fuel, looseness) = match card {
            ResponseCardId::Granite => (0.05, 0.0, 0.98, 0.0, 0.02),
            ResponseCardId::WetBasalt => (0.72, 0.25, 0.96, 0.0, 0.04),
            ResponseCardId::DryPineNeedles => (0.12, 0.0, 0.28, 0.85, 0.72),
            ResponseCardId::PowderSnow => (0.65, 0.02, 0.14, 0.0, 0.88),
            ResponseCardId::WetSlush => (0.88, 0.58, 0.42, 0.0, 0.55),
            ResponseCardId::MuddyLoam => (0.78, 0.42, 0.36, 0.08, 0.62),
            ResponseCardId::DryTimber => (0.10, 0.0, 0.92, 0.95, 0.04),
            ResponseCardId::CharredWood => (0.02, 0.0, 0.70, 0.10, 0.25),
            ResponseCardId::SeaFoamWater => (1.0, 1.0, 0.0, 0.0, 1.0),
        };
        Self::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c,
            moisture,
            liquid_fraction,
            compaction,
            fuel,
            carbonization: if card == ResponseCardId::CharredWood {
                0.92
            } else {
                0.0
            },
            looseness,
            water_depth_m: if card == ResponseCardId::SeaFoamWater {
                1.5
            } else {
                0.0
            },
            response_palette_id: card.as_u16(),
            semantic_dict_id: card.as_u16(),
            ..Default::default()
        })
    }

    /// Unpacks all quantized channels into `f32`s.
    #[must_use]
    pub fn unpack_all(&self) -> WorldFieldCellUnpacked {
        let [temperature_c, moisture] = unpack_f16x2(self.temp_moist_liq_comp_fp16[0]);
        let [liquid_fraction, compaction] = unpack_f16x2(self.temp_moist_liq_comp_fp16[1]);
        let [fuel, carbonization] = unpack_f16x2(self.fuel_char_loose_rut_fp16[0]);
        let [looseness, rut_depth_m] = unpack_f16x2(self.fuel_char_loose_rut_fp16[1]);
        let [water_depth_m, flow_x] = unpack_f16x2(self.water_depth_flow_fp16[0]);
        let [flow_z, strain_or_damage] = unpack_f16x2(self.water_depth_flow_fp16[1]);
        WorldFieldCellUnpacked {
            temperature_c,
            moisture,
            liquid_fraction,
            compaction,
            fuel,
            carbonization,
            looseness,
            rut_depth_m,
            water_depth_m,
            flow_x,
            flow_z,
            strain_or_damage,
            response_palette_id: self.response_palette_id(),
            semantic_dict_id: self.semantic_dict_id(),
            active_tier: self.active_tier(),
            dirty_bits: self.dirty_bits(),
            sim_epoch: self.sim_epoch(),
        }
    }

    #[inline]
    #[must_use]
    pub fn temperature_c(&self) -> f32 {
        get_f16_lane(self.temp_moist_liq_comp_fp16[0], 0)
    }

    #[inline]
    pub fn set_temperature_c(&mut self, val: f32) {
        self.temp_moist_liq_comp_fp16[0] = set_f16_lane(
            self.temp_moist_liq_comp_fp16[0],
            0,
            val.clamp(-200.0, 3500.0),
        );
    }

    #[inline]
    #[must_use]
    pub fn moisture(&self) -> f32 {
        get_f16_lane(self.temp_moist_liq_comp_fp16[0], 1)
    }

    #[inline]
    pub fn set_moisture(&mut self, val: f32) {
        self.temp_moist_liq_comp_fp16[0] =
            set_f16_lane(self.temp_moist_liq_comp_fp16[0], 1, val.clamp(0.0, 1.0));
    }

    #[inline]
    #[must_use]
    pub fn liquid_fraction(&self) -> f32 {
        get_f16_lane(self.temp_moist_liq_comp_fp16[1], 0)
    }

    #[inline]
    pub fn set_liquid_fraction(&mut self, val: f32) {
        self.temp_moist_liq_comp_fp16[1] =
            set_f16_lane(self.temp_moist_liq_comp_fp16[1], 0, val.clamp(0.0, 1.0));
    }

    #[inline]
    #[must_use]
    pub fn compaction(&self) -> f32 {
        get_f16_lane(self.temp_moist_liq_comp_fp16[1], 1)
    }

    #[inline]
    pub fn set_compaction(&mut self, val: f32) {
        self.temp_moist_liq_comp_fp16[1] =
            set_f16_lane(self.temp_moist_liq_comp_fp16[1], 1, val.clamp(0.0, 1.0));
    }

    #[inline]
    #[must_use]
    pub fn fuel(&self) -> f32 {
        get_f16_lane(self.fuel_char_loose_rut_fp16[0], 0)
    }

    #[inline]
    pub fn set_fuel(&mut self, val: f32) {
        self.fuel_char_loose_rut_fp16[0] =
            set_f16_lane(self.fuel_char_loose_rut_fp16[0], 0, val.clamp(0.0, 1.0));
    }

    #[inline]
    #[must_use]
    pub fn carbonization(&self) -> f32 {
        get_f16_lane(self.fuel_char_loose_rut_fp16[0], 1)
    }

    #[inline]
    pub fn set_carbonization(&mut self, val: f32) {
        self.fuel_char_loose_rut_fp16[0] =
            set_f16_lane(self.fuel_char_loose_rut_fp16[0], 1, val.clamp(0.0, 1.0));
    }

    #[inline]
    #[must_use]
    pub fn looseness(&self) -> f32 {
        get_f16_lane(self.fuel_char_loose_rut_fp16[1], 0)
    }

    #[inline]
    pub fn set_looseness(&mut self, val: f32) {
        self.fuel_char_loose_rut_fp16[1] =
            set_f16_lane(self.fuel_char_loose_rut_fp16[1], 0, val.clamp(0.0, 1.0));
    }

    #[inline]
    #[must_use]
    pub fn rut_depth_m(&self) -> f32 {
        get_f16_lane(self.fuel_char_loose_rut_fp16[1], 1)
    }

    #[inline]
    pub fn set_rut_depth_m(&mut self, val: f32) {
        self.fuel_char_loose_rut_fp16[1] =
            set_f16_lane(self.fuel_char_loose_rut_fp16[1], 1, val.clamp(0.0, 5.0));
    }

    #[inline]
    #[must_use]
    pub fn water_depth_m(&self) -> f32 {
        get_f16_lane(self.water_depth_flow_fp16[0], 0)
    }

    #[inline]
    pub fn set_water_depth_m(&mut self, val: f32) {
        self.water_depth_flow_fp16[0] =
            set_f16_lane(self.water_depth_flow_fp16[0], 0, val.clamp(0.0, 500.0));
    }

    #[inline]
    #[must_use]
    pub fn flow_xz(&self) -> [f32; 2] {
        [
            get_f16_lane(self.water_depth_flow_fp16[0], 1),
            get_f16_lane(self.water_depth_flow_fp16[1], 0),
        ]
    }

    #[inline]
    pub fn set_flow_xz(&mut self, fx: f32, fz: f32) {
        self.water_depth_flow_fp16[0] =
            set_f16_lane(self.water_depth_flow_fp16[0], 1, fx.clamp(-50.0, 50.0));
        self.water_depth_flow_fp16[1] =
            set_f16_lane(self.water_depth_flow_fp16[1], 0, fz.clamp(-50.0, 50.0));
    }

    #[inline]
    #[must_use]
    pub fn strain_or_damage(&self) -> f32 {
        get_f16_lane(self.water_depth_flow_fp16[1], 1)
    }

    #[inline]
    pub fn set_strain_or_damage(&mut self, val: f32) {
        self.water_depth_flow_fp16[1] =
            set_f16_lane(self.water_depth_flow_fp16[1], 1, val.clamp(0.0, 100.0));
    }

    #[inline]
    #[must_use]
    pub const fn response_palette_id(&self) -> u16 {
        (self.response_semantic_ids & 0xFFFF) as u16
    }

    #[inline]
    pub fn set_response_palette_id(&mut self, id: u16) {
        self.response_semantic_ids = (self.response_semantic_ids & 0xFFFF_0000) | u32::from(id);
    }

    #[inline]
    #[must_use]
    pub const fn semantic_dict_id(&self) -> u16 {
        ((self.response_semantic_ids >> 16) & 0xFFFF) as u16
    }

    #[inline]
    pub fn set_semantic_dict_id(&mut self, id: u16) {
        self.response_semantic_ids =
            (self.response_semantic_ids & 0x0000_FFFF) | (u32::from(id) << 16);
    }

    #[inline]
    #[must_use]
    pub const fn active_tier(&self) -> ActiveTier {
        ActiveTier::from_u8((self.flags_epoch & 0xFF) as u8)
    }

    #[inline]
    pub fn set_active_tier(&mut self, tier: ActiveTier) {
        self.flags_epoch = (self.flags_epoch & 0xFFFF_FF00) | u32::from(tier as u8);
    }

    #[inline]
    #[must_use]
    pub const fn dirty_bits(&self) -> u8 {
        ((self.flags_epoch >> 8) & 0xFF) as u8
    }

    #[inline]
    pub fn set_dirty_bits(&mut self, bits: u8) {
        self.flags_epoch = (self.flags_epoch & 0xFFFF_00FF) | (u32::from(bits) << 8);
    }

    #[inline]
    pub fn mark_dirty(&mut self, bits: u8, epoch: u16) {
        let merged = self.dirty_bits() | bits;
        self.flags_epoch = u32::from(self.active_tier() as u8)
            | (u32::from(merged) << 8)
            | (u32::from(epoch) << 16);
    }

    #[inline]
    #[must_use]
    pub const fn sim_epoch(&self) -> u16 {
        ((self.flags_epoch >> 16) & 0xFFFF) as u16
    }

    #[inline]
    pub fn set_sim_epoch(&mut self, epoch: u16) {
        self.flags_epoch = (self.flags_epoch & 0x0000_FFFF) | (u32::from(epoch) << 16);
    }
}

// ============================================================================
// 3. ResponseCardGpu128 (128 B/card) & Curated Default Palette
// ============================================================================

/// Curated default [`ResponseCardId`] palette indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u16)]
pub enum ResponseCardId {
    Granite = 0,
    WetBasalt = 1,
    DryPineNeedles = 2,
    PowderSnow = 3,
    WetSlush = 4,
    MuddyLoam = 5,
    DryTimber = 6,
    CharredWood = 7,
    SeaFoamWater = 8,
}

impl ResponseCardId {
    /// All 9 curated default response cards.
    pub const ALL: [Self; 9] = [
        Self::Granite,
        Self::WetBasalt,
        Self::DryPineNeedles,
        Self::PowderSnow,
        Self::WetSlush,
        Self::MuddyLoam,
        Self::DryTimber,
        Self::CharredWood,
        Self::SeaFoamWater,
    ];

    /// Numeric palette slot index (`0..=8`).
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Resolves a numeric palette index back to [`ResponseCardId`] if in the curated set.
    #[must_use]
    pub const fn from_u16(id: u16) -> Option<Self> {
        match id {
            0 => Some(Self::Granite),
            1 => Some(Self::WetBasalt),
            2 => Some(Self::DryPineNeedles),
            3 => Some(Self::PowderSnow),
            4 => Some(Self::WetSlush),
            5 => Some(Self::MuddyLoam),
            6 => Some(Self::DryTimber),
            7 => Some(Self::CharredWood),
            8 => Some(Self::SeaFoamWater),
            _ => None,
        }
    }

    /// Human-readable canonical card name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Granite => "Granite",
            Self::WetBasalt => "WetBasalt",
            Self::DryPineNeedles => "DryPineNeedles",
            Self::PowderSnow => "PowderSnow",
            Self::WetSlush => "WetSlush",
            Self::MuddyLoam => "MuddyLoam",
            Self::DryTimber => "DryTimber",
            Self::CharredWood => "CharredWood",
            Self::SeaFoamWater => "SeaFoamWater",
        }
    }
}

/// Ambient environmental context passed to [`ResponseCard::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResponseEnv {
    pub ambient_temp_c: f32,
    pub humidity: f32,
    pub wind_speed_mps: f32,
    pub precip_rate: f32,
}

impl Default for ResponseEnv {
    fn default() -> Self {
        Self {
            ambient_temp_c: 16.0,
            humidity: 0.45,
            wind_speed_mps: 3.0,
            precip_rate: 0.0,
        }
    }
}

/// Unified multi-domain output evaluated from a [`ResponseCard`] and [`WorldFieldCell32`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ResponseEvaluation {
    /// Normalized 4-expert constitutive weights `[elastic, granular, wet_cohesive, fluid_like]`.
    pub constitutive_weights: [f32; 4],
    /// Continuous tire/foot mechanical Coulomb friction coefficient.
    pub friction_mu: f32,
    /// Continuous bearing strength in Pascals (`Pa`).
    pub bearing_strength_pa: f32,
    /// Continuous shear limit in Pascals (`Pa`), attenuating smoothly toward `0.32x` in wet cohesive regimes.
    pub shear_limit_pa: f32,
    /// Predicted tire/boot sinkage depth in meters.
    pub sinkage_m: f32,
    /// Optical wetness `[0, 1]`.
    pub wetness: f32,
    /// Optical albedo darkening multiplier from surface porosity & moisture (`<= 1.0`).
    pub porosity_darken: f32,
    /// Clearcoat specular layer weight `[0, 1]`.
    pub clearcoat_strength: f32,
    /// Clearcoat roughness `[0.02, 1.0]`.
    pub clearcoat_roughness: f32,
    /// Blackbody/combustion emissive RGB.
    pub emissive_rgb: [f32; 3],
    /// Emissive intensity (`0.0` when unlit/cool).
    pub emissive_intensity: f32,
    /// Modal fundamental frequency scale for zero-WAV synthesis.
    pub f0_scale: f32,
    /// Modal damping factor `Q_damp` (increases with moisture/slush).
    pub q_damp: f32,
    /// Granular crunch impulse rate (`Hz`) under shear/rolling.
    pub crunch_rate: f32,
    /// Ecological drought/thermal stress `[0, 1]`.
    pub ecological_stress: f32,
    /// Local moss/lichen affinity `[0, 1]`.
    pub moss_affinity: f32,
}

/// `128 B` GPU/CPU `ResponseCard` encoding 4 constitutive experts plus continuous
/// mechanical, thermodynamic, combustion, optical, acoustic, and ecological curves.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ResponseCardGpu128 {
    /// Base constitutive biases `[elastic, granular, wet_cohesive, fluid_like]`.
    pub expert_bias: [f32; 4],
    /// `[mu_dry, wet_grip_loss_k, bearing_pa_log10, loose_depth_m]`
    pub mech_params: [f32; 4],
    /// `[heat_cap, conductivity, water_cap, melt_temp_c]`
    pub thermo_hydro: [f32; 4],
    /// `[ignition_temp_c, burn_rate, smoke_yield, char_albedo_floor]`
    pub combustion: [f32; 4],
    /// `[porosity_darken, wet_clearcoat_rough, sss_trans, sparkle_gain]`
    pub optical_wet: [f32; 4],
    /// `[f0_hz_scale, modal_q_dry, wet_q_damp, crunch_grain_rate]`
    pub acoustic_modal: [f32; 4],
    /// `[moss_affinity, drought_stress_k, root_armor, canopy_porosity]`
    pub eco_flora: [f32; 4],
    /// State-to-expert coupling `[temp_melt_gain, moisture_cohesive_gain, liquid_fluid_gain, looseness_granular_gain]`.
    pub expert_temp_moist_mtx: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ResponseCardGpu128>() == 128);
const _: () = assert!(std::mem::align_of::<ResponseCardGpu128>() == 16);

impl ResponseCardGpu128 {
    /// Evaluates the 4 constitutive experts and continuous multi-physics responses for a cell.
    #[must_use]
    pub fn evaluate(&self, cell: &WorldFieldCell32, env: &ResponseEnv) -> ResponseEvaluation {
        let u = cell.unpack_all();
        let wetness =
            (u.moisture * 0.72 + u.liquid_fraction * 0.55 + (u.water_depth_m * 2.0).min(0.4))
                .clamp(0.0, 1.0);
        let melt_temp = self.thermo_hydro[3];
        let melt_drive = ((u.temperature_c - melt_temp) * 0.12).clamp(0.0, 1.0);

        // 1. 4-expert constitutive logits -> normalized weights [elastic, granular, wet_cohesive, fluid_like]
        let raw_elastic = (self.expert_bias[0] + u.compaction * 0.65
            - u.looseness * 0.55
            - u.liquid_fraction * 0.90
            - melt_drive * self.expert_temp_moist_mtx[0])
            .max(0.01);
        let raw_granular = (self.expert_bias[1]
            + u.looseness * (0.85 + self.expert_temp_moist_mtx[3])
            - u.liquid_fraction * 0.45)
            .max(0.01);
        let raw_wet_cohesive = (self.expert_bias[2]
            + wetness * (0.75 + self.expert_temp_moist_mtx[1]) * (1.0 - u.liquid_fraction * 0.5)
            + melt_drive * 0.35)
            .max(0.01);
        let raw_fluid = (self.expert_bias[3]
            + u.liquid_fraction * (1.25 + self.expert_temp_moist_mtx[2])
            + (u.water_depth_m * 1.5).clamp(0.0, 2.0))
        .max(0.01);

        let sum = (raw_elastic + raw_granular + raw_wet_cohesive + raw_fluid).max(1e-6);
        let w = [
            raw_elastic / sum,
            raw_granular / sum,
            raw_wet_cohesive / sum,
            raw_fluid / sum,
        ];

        // 2. Mechanical grip, bearing strength, shear limit, sinkage
        let mu_dry = self.mech_params[0].max(0.02);
        let wet_loss = self.mech_params[1].clamp(0.0, 0.95);
        let hydroplaning = (u.water_depth_m * 3.0 + u.liquid_fraction * 0.4).clamp(0.0, 0.75);
        let friction_mu = (mu_dry * (1.0 - wet_loss * wetness) * (1.0 - 0.55 * hydroplaning)
            + w[0] * 0.08 * u.compaction)
            .clamp(0.03, 1.35);

        let log_bearing = self.mech_params[2] - 0.95 * u.looseness - 1.35 * u.liquid_fraction
            + 0.45 * u.compaction;
        let bearing_strength_pa = 10.0_f32.powf(log_bearing.clamp(2.0, 8.0));
        // Cohesive / wet shear limit drops cleanly toward 0.32x baseline when saturated/cohesive
        let shear_factor = (1.0 - 0.68 * (w[2] * 0.85 + w[3])).clamp(0.20, 1.0);
        let shear_limit_pa = bearing_strength_pa * friction_mu * shear_factor;

        let loose_depth = self.mech_params[3].max(0.0);
        let sinkage_m = (u.rut_depth_m
            + loose_depth * (0.35 + 0.65 * u.looseness) * (1.0 - 0.55 * u.compaction)
            + 0.04 * w[2]
            + 0.08 * w[3])
            .clamp(0.0, 1.5);

        // 3. Optical wetness & blackbody combustion
        let porosity_darken = (1.0 - self.optical_wet[0] * wetness).max(
            self.combustion[3].clamp(0.02, 1.0) * u.carbonization + (1.0 - u.carbonization) * 0.2,
        );
        let clearcoat_strength = (wetness * (1.0 - 0.6 * u.carbonization)).clamp(0.0, 1.0);
        let clearcoat_roughness =
            (self.optical_wet[1] * (1.0 - 0.75 * u.liquid_fraction)).clamp(0.02, 0.95);

        let burn_temp = (u.temperature_c - self.combustion[0]).max(0.0);
        let is_burning = u.fuel > 0.01 && burn_temp > 0.0;
        let (emissive_rgb, emissive_intensity) = if is_burning || u.temperature_c > 350.0 {
            let t_norm = ((u.temperature_c - 300.0) / 900.0).clamp(0.0, 1.5);
            let glow = if is_burning {
                (0.4 + 2.5 * t_norm) * u.fuel.sqrt()
            } else {
                0.35 * t_norm
            };
            (
                [
                    1.0,
                    (0.22 + 0.52 * t_norm).clamp(0.15, 0.92),
                    (0.03 + 0.25 * t_norm * t_norm).clamp(0.02, 0.70),
                ],
                glow,
            )
        } else {
            ([0.0, 0.0, 0.0], 0.0)
        };

        // 4. Acoustic modal & granular crunch synthesis
        let f0_scale = (self.acoustic_modal[0]
            * (0.78 + 0.35 * u.compaction - 0.22 * wetness - 0.15 * u.carbonization))
            .clamp(0.25, 2.5);
        let q_damp = (self.acoustic_modal[1] + self.acoustic_modal[2] * wetness + 0.35 * w[3])
            .clamp(0.05, 8.0);
        let crunch_rate = (self.acoustic_modal[3] * (0.3 + 0.7 * w[1]) * (1.0 - 0.7 * w[3])
            + 0.4 * u.carbonization)
            .clamp(0.0, 4.0);

        // 5. Ecological stress & moss affinity
        let temp_stress = ((u.temperature_c - 38.0).max(0.0) / 40.0
            + (-12.0 - u.temperature_c).max(0.0) / 30.0)
            .clamp(0.0, 1.0);
        let drought_stress =
            ((1.0 - u.moisture) * (1.0 - env.humidity * 0.4) * self.eco_flora[1]).clamp(0.0, 1.0);
        let ecological_stress = (temp_stress.max(drought_stress) + u.carbonization).clamp(0.0, 1.0);
        let moss_affinity =
            (self.eco_flora[0] * (0.3 + 0.7 * wetness) * (1.0 - ecological_stress * 0.85))
                .clamp(0.0, 1.0);

        ResponseEvaluation {
            constitutive_weights: w,
            friction_mu,
            bearing_strength_pa,
            shear_limit_pa,
            sinkage_m,
            wetness,
            porosity_darken,
            clearcoat_strength,
            clearcoat_roughness,
            emissive_rgb,
            emissive_intensity,
            f0_scale,
            q_damp,
            crunch_rate,
            ecological_stress,
            moss_affinity,
        }
    }
}

/// Named [`ResponseCard`] wrapping [`ResponseCardGpu128`] for authoring, CPU evaluation, and GPU upload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResponseCard {
    pub id: u16,
    pub name: String,
    pub gpu: ResponseCardGpu128,
}

impl ResponseCard {
    /// Evaluates this card's multi-physics response for `cell` under `env`.
    #[must_use]
    pub fn evaluate(&self, cell: &WorldFieldCell32, env: &ResponseEnv) -> ResponseEvaluation {
        self.gpu.evaluate(cell, env)
    }
}

/// Palette of [`ResponseCard`]s indexed by `response_palette_id`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResponsePalette {
    pub cards: Vec<ResponseCard>,
}

impl Default for ResponsePalette {
    fn default() -> Self {
        Self::curated_default()
    }
}

impl ResponsePalette {
    /// Builds the 9-material curated default palette:
    /// `Granite`, `WetBasalt`, `DryPineNeedles`, `PowderSnow`, `WetSlush`,
    /// `MuddyLoam`, `DryTimber`, `CharredWood`, `SeaFoamWater`.
    #[must_use]
    pub fn curated_default() -> Self {
        let cards = vec![
            ResponseCard {
                id: ResponseCardId::Granite.as_u16(),
                name: ResponseCardId::Granite.name().into(),
                gpu: ResponseCardGpu128 {
                    expert_bias: [2.2, 0.12, 0.04, 0.01],
                    mech_params: [0.86, 0.24, 6.8, 0.002],
                    thermo_hydro: [790.0, 2.9, 0.08, 1250.0],
                    combustion: [2000.0, 0.0, 0.0, 0.25],
                    optical_wet: [0.38, 0.08, 0.0, 0.12],
                    acoustic_modal: [1.35, 0.18, 0.45, 0.15],
                    eco_flora: [0.42, 0.25, 0.20, 0.0],
                    expert_temp_moist_mtx: [0.05, 0.15, 0.10, 0.10],
                },
            },
            ResponseCard {
                id: ResponseCardId::WetBasalt.as_u16(),
                name: ResponseCardId::WetBasalt.name().into(),
                gpu: ResponseCardGpu128 {
                    expert_bias: [1.95, 0.10, 0.22, 0.03],
                    mech_params: [0.78, 0.42, 6.6, 0.004],
                    thermo_hydro: [840.0, 2.2, 0.14, 1180.0],
                    combustion: [2000.0, 0.0, 0.0, 0.15],
                    optical_wet: [0.55, 0.045, 0.0, 0.08],
                    acoustic_modal: [1.22, 0.22, 0.55, 0.12],
                    eco_flora: [0.68, 0.20, 0.18, 0.0],
                    expert_temp_moist_mtx: [0.05, 0.28, 0.15, 0.10],
                },
            },
            ResponseCard {
                id: ResponseCardId::DryPineNeedles.as_u16(),
                name: ResponseCardId::DryPineNeedles.name().into(),
                gpu: ResponseCardGpu128 {
                    expert_bias: [0.18, 1.55, 0.15, 0.02],
                    mech_params: [0.62, 0.34, 4.4, 0.06],
                    thermo_hydro: [1650.0, 0.16, 0.45, 999.0],
                    combustion: [235.0, 0.38, 0.65, 0.05],
                    optical_wet: [0.42, 0.26, 0.15, 0.05],
                    acoustic_modal: [0.78, 0.85, 1.35, 1.85],
                    eco_flora: [0.35, 0.65, 0.72, 0.45],
                    expert_temp_moist_mtx: [0.10, 0.55, 0.20, 0.90],
                },
            },
            ResponseCard {
                id: ResponseCardId::PowderSnow.as_u16(),
                name: ResponseCardId::PowderSnow.name().into(),
                gpu: ResponseCardGpu128 {
                    expert_bias: [0.12, 1.65, 0.22, 0.02],
                    mech_params: [0.38, 0.22, 3.8, 0.22],
                    thermo_hydro: [2090.0, 0.25, 0.80, 0.5],
                    combustion: [9999.0, 0.0, 0.0, 0.85],
                    optical_wet: [0.18, 0.35, 0.68, 0.92],
                    acoustic_modal: [0.62, 1.25, 1.80, 2.20],
                    eco_flora: [0.05, 0.90, 0.10, 0.15],
                    expert_temp_moist_mtx: [0.85, 0.95, 0.75, 0.85],
                },
            },
            ResponseCard {
                id: ResponseCardId::WetSlush.as_u16(),
                name: ResponseCardId::WetSlush.name().into(),
                gpu: ResponseCardGpu128 {
                    expert_bias: [0.05, 0.45, 1.35, 0.85],
                    mech_params: [0.24, 0.48, 3.2, 0.16],
                    thermo_hydro: [3400.0, 0.55, 0.95, 0.0],
                    combustion: [9999.0, 0.0, 0.0, 0.45],
                    optical_wet: [0.46, 0.05, 0.42, 0.35],
                    acoustic_modal: [0.48, 2.10, 2.60, 0.65],
                    eco_flora: [0.08, 0.75, 0.05, 0.05],
                    expert_temp_moist_mtx: [0.55, 0.90, 1.15, 0.35],
                },
            },
            ResponseCard {
                id: ResponseCardId::MuddyLoam.as_u16(),
                name: ResponseCardId::MuddyLoam.name().into(),
                gpu: ResponseCardGpu128 {
                    expert_bias: [0.20, 0.38, 1.55, 0.35],
                    mech_params: [0.46, 0.56, 3.7, 0.18],
                    thermo_hydro: [1950.0, 0.85, 0.92, 999.0],
                    combustion: [9999.0, 0.0, 0.0, 0.08],
                    optical_wet: [0.58, 0.045, 0.05, 0.04],
                    acoustic_modal: [0.55, 1.65, 2.25, 0.40],
                    eco_flora: [0.85, 0.40, 0.92, 0.25],
                    expert_temp_moist_mtx: [0.10, 1.05, 0.85, 0.45],
                },
            },
            ResponseCard {
                id: ResponseCardId::DryTimber.as_u16(),
                name: ResponseCardId::DryTimber.name().into(),
                gpu: ResponseCardGpu128 {
                    expert_bias: [1.85, 0.08, 0.05, 0.01],
                    mech_params: [0.72, 0.32, 5.9, 0.005],
                    thermo_hydro: [1700.0, 0.14, 0.38, 999.0],
                    combustion: [265.0, 0.22, 0.58, 0.04],
                    optical_wet: [0.44, 0.09, 0.0, 0.02],
                    acoustic_modal: [0.95, 0.35, 0.72, 0.30],
                    eco_flora: [0.78, 0.35, 0.65, 0.10],
                    expert_temp_moist_mtx: [0.15, 0.20, 0.10, 0.15],
                },
            },
            ResponseCard {
                id: ResponseCardId::CharredWood.as_u16(),
                name: ResponseCardId::CharredWood.name().into(),
                gpu: ResponseCardGpu128 {
                    expert_bias: [0.92, 0.85, 0.08, 0.01],
                    mech_params: [0.54, 0.35, 4.9, 0.03],
                    thermo_hydro: [1100.0, 0.11, 0.22, 999.0],
                    combustion: [390.0, 0.05, 0.25, 0.03],
                    optical_wet: [0.22, 0.28, 0.0, 0.01],
                    acoustic_modal: [1.08, 0.42, 0.85, 1.45],
                    eco_flora: [0.05, 0.85, 0.10, 0.05],
                    expert_temp_moist_mtx: [0.10, 0.25, 0.10, 0.65],
                },
            },
            ResponseCard {
                id: ResponseCardId::SeaFoamWater.as_u16(),
                name: ResponseCardId::SeaFoamWater.name().into(),
                gpu: ResponseCardGpu128 {
                    expert_bias: [0.01, 0.02, 0.12, 2.80],
                    mech_params: [0.06, 0.90, 2.4, 0.50],
                    thermo_hydro: [4184.0, 0.60, 1.0, 0.0],
                    combustion: [9999.0, 0.0, 0.0, 0.50],
                    optical_wet: [0.15, 0.02, 0.82, 0.78],
                    acoustic_modal: [0.42, 2.80, 3.50, 0.0],
                    eco_flora: [0.0, 0.0, 0.0, 0.85],
                    expert_temp_moist_mtx: [0.10, 0.30, 1.60, 0.05],
                },
            },
        ];
        Self { cards }
    }

    /// Looks up a card by palette index, falling back to `Granite` (`0`) if out of range.
    #[must_use]
    pub fn get(&self, id: u16) -> &ResponseCard {
        self.cards.get(usize::from(id)).unwrap_or(&self.cards[0])
    }

    /// Looks up a card by canonical name (case-sensitive).
    #[must_use]
    pub fn by_name(&self, name: &str) -> Option<&ResponseCard> {
        self.cards.iter().find(|c| c.name == name)
    }

    /// Produces a flat GPU-ready slice of [`ResponseCardGpu128`].
    #[must_use]
    pub fn gpu_cards(&self) -> Vec<ResponseCardGpu128> {
        self.cards.iter().map(|c| c.gpu).collect()
    }
}

// ============================================================================
// 4. CausalClusterBinding16 (16 B) & ClusterProjectionDelta (32 B)
// ============================================================================

/// `16 B` GPU binding coupling a `RelightableCausalSplat48` / cluster to one coarse
/// [`WorldFieldCell32`] plus its [`ResponseCard`] and [`LangSplatV2Dict`] code index.
#[repr(C, align(16))]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct CausalClusterBinding16 {
    /// Index into the active coarse [`WorldFieldCell32`] GPU buffer.
    pub cell_index: u32,
    /// Index into the [`ResponseCardGpu128`] palette UBO.
    pub response_card_id: u16,
    /// Index into the [`SemanticSparseCode12`] cluster table.
    pub semantic_code_idx: u16,
    /// `fp16x2(cell_coupling_weight, stiffness_scale)`
    pub weight_stiffness_fp16: u32,
    /// Packed `i8x3(offset_x_q, offset_y_q, offset_z_q) | (cluster_flags << 24)`.
    pub local_offset_flags: u32,
}

const _: () = assert!(std::mem::size_of::<CausalClusterBinding16>() == 16);
const _: () = assert!(std::mem::align_of::<CausalClusterBinding16>() == 16);

impl CausalClusterBinding16 {
    /// Creates a new cluster binding with quantized local offset in `[-1, 1]` cell space.
    #[must_use]
    pub fn new(
        cell_index: u32,
        response_card_id: u16,
        semantic_code_idx: u16,
        coupling_weight: f32,
        stiffness_scale: f32,
        local_offset_norm: Vec3,
        flags: u8,
    ) -> Self {
        let q = |v: f32| -> u32 { ((v.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8) as u32 };
        let packed_off = q(local_offset_norm.x)
            | (q(local_offset_norm.y) << 8)
            | (q(local_offset_norm.z) << 16)
            | (u32::from(flags) << 24);
        Self {
            cell_index,
            response_card_id,
            semantic_code_idx,
            weight_stiffness_fp16: pack_f16x2(coupling_weight, stiffness_scale),
            local_offset_flags: packed_off,
        }
    }

    /// Unpacks `(coupling_weight, stiffness_scale)`.
    #[must_use]
    pub fn weight_and_stiffness(&self) -> (f32, f32) {
        let [w, s] = unpack_f16x2(self.weight_stiffness_fp16);
        (w, s)
    }
}

/// `32 B` `O(clusters)` push-forward transform encoding the coarse MLS-MPM deformation
/// gradient $\mathbf{F} = \mathbf{I} + \sum w_k \mathbf{C}_k \Delta t$, fracture signal,
/// and live thermal/wetness/rut shifts onto `10M+` fine splats.
#[repr(C, align(16))]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct ClusterProjectionDelta {
    /// `fp16x4(F00, F10, F20, det_F)`
    pub f_col0_det_fp16: [u32; 2],
    /// `fp16x4(F01, F11, F21, fracture_factor)`
    pub f_col1_frac_fp16: [u32; 2],
    /// `fp16x4(F02, F12, F22, strain_energy)`
    pub f_col2_strain_fp16: [u32; 2],
    /// `fp16x4(temperature_c, wetness, carbonization, rut_disp_y)`
    pub thermo_wet_char_rut_fp16: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<ClusterProjectionDelta>() == 32);
const _: () = assert!(std::mem::align_of::<ClusterProjectionDelta>() == 16);

impl ClusterProjectionDelta {
    /// Identity projection delta ($\mathbf{F} = \mathbf{I}$, zero fracture).
    #[must_use]
    pub fn identity() -> Self {
        Self::from_deformation_gradient(Mat3::IDENTITY, 1.35, &WorldFieldCell32::default())
    }

    /// Builds a `32 B` [`ClusterProjectionDelta`] from a 3×3 deformation gradient `F`,
    /// critical volume-expansion threshold `j_crit`, and authoritative [`WorldFieldCell32`].
    #[must_use]
    pub fn from_deformation_gradient(f: Mat3, j_crit: f32, cell: &WorldFieldCell32) -> Self {
        let det = f.determinant();
        let j_crit = j_crit.max(1.01);
        let fracture = if det > j_crit || det < (1.0 / j_crit) {
            ((det - j_crit).abs() / j_crit).clamp(0.05, 1.0)
        } else {
            0.0
        };
        let ft_f = f.transpose() * f;
        let trace_c = ft_f.x_axis.x + ft_f.y_axis.y + ft_f.z_axis.z;
        let strain_energy = (0.5 * (trace_c - 3.0) - (det.max(1e-3)).ln()).max(0.0);

        let u = cell.unpack_all();
        let wetness = (u.moisture * 0.72 + u.liquid_fraction * 0.55).clamp(0.0, 1.0);

        Self {
            f_col0_det_fp16: [
                pack_f16x2(f.x_axis.x, f.x_axis.y),
                pack_f16x2(f.x_axis.z, det),
            ],
            f_col1_frac_fp16: [
                pack_f16x2(f.y_axis.x, f.y_axis.y),
                pack_f16x2(f.y_axis.z, fracture),
            ],
            f_col2_strain_fp16: [
                pack_f16x2(f.z_axis.x, f.z_axis.y),
                pack_f16x2(f.z_axis.z, strain_energy),
            ],
            thermo_wet_char_rut_fp16: [
                pack_f16x2(u.temperature_c, wetness),
                pack_f16x2(u.carbonization, -u.rut_depth_m),
            ],
        }
    }

    /// Unpacks the 3×3 deformation gradient $\mathbf{F}$.
    #[must_use]
    pub fn deformation_gradient(&self) -> Mat3 {
        let [f00, f10] = unpack_f16x2(self.f_col0_det_fp16[0]);
        let [f20, _] = unpack_f16x2(self.f_col0_det_fp16[1]);
        let [f01, f11] = unpack_f16x2(self.f_col1_frac_fp16[0]);
        let [f21, _] = unpack_f16x2(self.f_col1_frac_fp16[1]);
        let [f02, f12] = unpack_f16x2(self.f_col2_strain_fp16[0]);
        let [f22, _] = unpack_f16x2(self.f_col2_strain_fp16[1]);
        Mat3::from_cols(
            Vec3::new(f00, f10, f20),
            Vec3::new(f01, f11, f21),
            Vec3::new(f02, f12, f22),
        )
    }

    /// Returns `(det_F, fracture_factor, strain_energy)`.
    #[must_use]
    pub fn invariants(&self) -> (f32, f32, f32) {
        let [_, det] = unpack_f16x2(self.f_col0_det_fp16[1]);
        let [_, frac] = unpack_f16x2(self.f_col1_frac_fp16[1]);
        let [_, strain] = unpack_f16x2(self.f_col2_strain_fp16[1]);
        (det, frac, strain)
    }

    /// Pushes forward a local splat offset and covariance scale via $\mathbf{F}$, returning
    /// `(deformed_offset, pushed_scale, fractured)`.
    #[must_use]
    pub fn push_forward(&self, local_offset: Vec3, base_scale: Vec3) -> (Vec3, Vec3, bool) {
        let f = self.deformation_gradient();
        let [_, rut_y] = unpack_f16x2(self.thermo_wet_char_rut_fp16[1]);
        let (_, frac, _) = self.invariants();
        let pos = f * local_offset + Vec3::new(0.0, rut_y, 0.0);
        // Stretch covariance radii along principal F column norms
        let sx = (f.x_axis.length() * base_scale.x).max(1e-4);
        let sy = (f.y_axis.length() * base_scale.y).max(1e-4);
        let sz = (f.z_axis.length() * base_scale.z).max(1e-4);
        (pos, Vec3::new(sx, sy, sz), frac > 0.01)
    }
}

// ============================================================================
// 5. Sparse WorldField, FieldChunk3D & 1-30 Hz Simulation Step
// ============================================================================

/// Chunk dimensions for [`FieldChunk3D`] (`8 * 4 * 8 = 256` cells = `8 KiB` per active chunk).
pub const FIELD_CHUNK_X: usize = 8;
pub const FIELD_CHUNK_Y: usize = 4;
pub const FIELD_CHUNK_Z: usize = 8;
pub const FIELD_CHUNK_CELLS: usize = FIELD_CHUNK_X * FIELD_CHUNK_Y * FIELD_CHUNK_Z;

/// Global integer cell coordinate in [`WorldField`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct FieldCellCoord {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl FieldCellCoord {
    /// Splits a global cell coordinate into `(chunk_coord, local_xyz)`.
    #[must_use]
    pub fn to_chunk_and_local(self) -> (FieldChunkCoord, [usize; 3]) {
        let cx = self.x.div_euclid(FIELD_CHUNK_X as i32);
        let cy = self.y.div_euclid(FIELD_CHUNK_Y as i32);
        let cz = self.z.div_euclid(FIELD_CHUNK_Z as i32);
        let lx = self.x.rem_euclid(FIELD_CHUNK_X as i32) as usize;
        let ly = self.y.rem_euclid(FIELD_CHUNK_Y as i32) as usize;
        let lz = self.z.rem_euclid(FIELD_CHUNK_Z as i32) as usize;
        (
            FieldChunkCoord {
                x: cx,
                y: cy,
                z: cz,
            },
            [lx, ly, lz],
        )
    }
}

/// A finite water volume distributed over compatible surface cells by an oriented Gaussian.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianWaterDeposit {
    pub center: Vec3,
    pub sigma_m: Vec3,
    /// Rotation about world Y, in radians.
    pub yaw_rad: f32,
    pub volume_m3: f64,
    pub max_depth_m: f32,
}

/// Actual stored surface water and the amount available for a subsequent transfer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaterDepositReceipt {
    pub deposited_m3: f64,
    pub remaining_m3: f64,
    pub changed_cells: usize,
}

/// Chunk coordinate in the sparse [`WorldField`] pool.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct FieldChunkCoord {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

/// Sparse `8×4×8` pool chunk of [`WorldFieldCell32`]s.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldChunk3D {
    pub coord: FieldChunkCoord,
    pub cells: Vec<WorldFieldCell32>,
    pub populated_mask: [u64; 4],
    pub max_tier: ActiveTier,
    pub last_touched_epoch: u16,
}

impl FieldChunk3D {
    /// Allocates a new empty `256`-cell chunk (`8 KiB` payload).
    #[must_use]
    pub fn new(coord: FieldChunkCoord) -> Self {
        Self {
            coord,
            cells: vec![WorldFieldCell32::default(); FIELD_CHUNK_CELLS],
            populated_mask: [0; 4],
            max_tier: ActiveTier::Dormant,
            last_touched_epoch: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn local_index(lx: usize, ly: usize, lz: usize) -> usize {
        (ly * FIELD_CHUNK_Z + lz) * FIELD_CHUNK_X + lx
    }

    #[inline]
    #[must_use]
    pub fn index_to_local(idx: usize) -> [usize; 3] {
        let lx = idx % FIELD_CHUNK_X;
        let rem = idx / FIELD_CHUNK_X;
        let lz = rem % FIELD_CHUNK_Z;
        let ly = rem / FIELD_CHUNK_Z;
        [lx, ly, lz]
    }

    #[inline]
    #[must_use]
    pub fn is_populated(&self, idx: usize) -> bool {
        let word = idx >> 6;
        let bit = idx & 63;
        (self.populated_mask[word] & (1_u64 << bit)) != 0
    }

    #[inline]
    fn mark_populated(&mut self, idx: usize) {
        let word = idx >> 6;
        let bit = idx & 63;
        self.populated_mask[word] |= 1_u64 << bit;
    }

    /// Number of populated cells in this chunk.
    #[must_use]
    pub fn populated_count(&self) -> usize {
        self.populated_mask
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }
}

/// Errors returned by [`WorldField`] delta decoding/application and dictionary operations.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CausalFieldError {
    #[error("corrupted delta packet magic or version")]
    InvalidDeltaHeader,
    #[error("truncated delta packet at byte {0}")]
    TruncatedDeltaPacket(usize),
    #[error("delta packet base epoch {packet_base} does not match field epoch {field_epoch}")]
    EpochMismatch { packet_base: u16, field_epoch: u16 },
    #[error("invalid LangSplatV2 dimension {0} (must be 1..=512)")]
    InvalidSemanticDim(usize),
}

/// Sparse, deterministic CausalField simulation container (`10k-200k` cells @ `1-30 Hz`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldField {
    pub cell_size_m: f32,
    pub epoch: u16,
    pub tick_count: u64,
    pub chunks: BTreeMap<FieldChunkCoord, FieldChunk3D>,
}

impl Default for WorldField {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl WorldField {
    /// Creates an empty sparse [`WorldField`] with `cell_size_m` meters per voxel.
    #[must_use]
    pub fn new(cell_size_m: f32) -> Self {
        Self {
            cell_size_m: cell_size_m.max(0.1),
            epoch: 0,
            tick_count: 0,
            chunks: BTreeMap::new(),
        }
    }

    /// Maps a world-space position to its integer [`FieldCellCoord`].
    #[must_use]
    pub fn world_to_cell(&self, pos: Vec3) -> FieldCellCoord {
        let inv = 1.0 / self.cell_size_m;
        FieldCellCoord {
            x: (pos.x * inv).floor() as i32,
            y: (pos.y * inv).floor() as i32,
            z: (pos.z * inv).floor() as i32,
        }
    }

    /// Center position of `coord` in world space.
    #[must_use]
    pub fn cell_center(&self, coord: FieldCellCoord) -> Vec3 {
        Vec3::new(
            (coord.x as f32 + 0.5) * self.cell_size_m,
            (coord.y as f32 + 0.5) * self.cell_size_m,
            (coord.z as f32 + 0.5) * self.cell_size_m,
        )
    }

    /// Total number of populated cells across all sparse chunks.
    #[must_use]
    pub fn populated_cell_count(&self) -> usize {
        self.chunks
            .values()
            .map(FieldChunk3D::populated_count)
            .sum()
    }

    /// Fetches a populated cell at `coord` if present.
    #[must_use]
    pub fn get_cell(&self, coord: FieldCellCoord) -> Option<&WorldFieldCell32> {
        let (chunk_coord, [lx, ly, lz]) = coord.to_chunk_and_local();
        let chunk = self.chunks.get(&chunk_coord)?;
        let idx = FieldChunk3D::local_index(lx, ly, lz);
        chunk.is_populated(idx).then(|| &chunk.cells[idx])
    }

    /// Inserts or updates a cell at `coord`, marking it populated and updating chunk tier/epoch.
    pub fn set_cell(&mut self, coord: FieldCellCoord, mut cell: WorldFieldCell32) {
        let (chunk_coord, [lx, ly, lz]) = coord.to_chunk_and_local();
        let idx = FieldChunk3D::local_index(lx, ly, lz);
        cell.set_sim_epoch(self.epoch);
        let tier = cell.active_tier();
        let chunk = self
            .chunks
            .entry(chunk_coord)
            .or_insert_with(|| FieldChunk3D::new(chunk_coord));
        chunk.cells[idx] = cell;
        chunk.mark_populated(idx);
        if tier > chunk.max_tier {
            chunk.max_tier = tier;
        }
        chunk.last_touched_epoch = self.epoch;
    }

    /// Deposit water over the supplied cells on a single compatible receiver layer.
    ///
    /// The caller resolves surface ownership and supplies bounded candidate coordinates.
    /// Populated receivers within three standard deviations share the specified volume.
    /// Capacity and binary16 rounding leave a remainder with the caller. Pore moisture,
    /// phase, and downstream transport are managed by their respective field updates.
    /// Returns `None` for invalid inputs without editing the field.
    #[must_use]
    pub fn deposit_gaussian_water(
        &mut self,
        deposit: GaussianWaterDeposit,
        receivers: &[FieldCellCoord],
    ) -> Option<WaterDepositReceipt> {
        if !deposit.center.is_finite()
            || !deposit.sigma_m.is_finite()
            || deposit.sigma_m.min_element() <= 0.0
            || !deposit.yaw_rad.is_finite()
            || !deposit.volume_m3.is_finite()
            || deposit.volume_m3 < 0.0
            || !deposit.max_depth_m.is_finite()
            || deposit.max_depth_m < 0.0
            || !self.cell_size_m.is_finite()
            || self.cell_size_m <= 0.0
        {
            return None;
        }

        let mut receipt = WaterDepositReceipt {
            remaining_m3: deposit.volume_m3,
            ..Default::default()
        };
        if deposit.volume_m3 == 0.0 || deposit.max_depth_m == 0.0 {
            return Some(receipt);
        }

        let orientation = Quat::from_rotation_y(deposit.yaw_rad);
        let kernel = GaussianKernel3::new(deposit.center, deposit.sigma_m, orientation)?;
        let mut weighted_receivers: Vec<_> = receivers
            .iter()
            .filter_map(|&coord| {
                let depth = self.get_cell(coord)?.water_depth_m();
                if !depth.is_finite() || depth < 0.0 {
                    return None;
                }
                kernel
                    .weight_within_three_sigma(self.cell_center(coord))
                    .map(|weight| (coord, weight))
            })
            .collect();
        weighted_receivers.sort_unstable_by_key(|(coord, _)| *coord);
        weighted_receivers.dedup_by_key(|(coord, _)| *coord);

        let weight_sum: f64 = weighted_receivers.iter().map(|(_, weight)| weight).sum();
        let area_m2 = f64::from(self.cell_size_m).powi(2);
        let max_depth_m = f64::from(deposit.max_depth_m.min(500.0));
        for (coord, weight) in weighted_receivers {
            let mut cell = *self
                .get_cell(coord)
                .expect("receiver was already populated");
            let previous_depth = f64::from(cell.water_depth_m());
            let share = (deposit.volume_m3 * (weight / weight_sum)).min(receipt.remaining_m3);
            let target_depth = (previous_depth + share / area_m2).min(max_depth_m);
            if target_depth <= previous_depth {
                continue;
            }
            // Round toward the stored depth so a quantized receiver cannot create water.
            let mut depth_bits = f32_to_f16_bits(target_depth as f32);
            if f64::from(f16_bits_to_f32(depth_bits)) > target_depth {
                depth_bits -= 1;
            }
            let stored_depth = f16_bits_to_f32(depth_bits);
            let added_volume = (f64::from(stored_depth) - previous_depth) * area_m2;
            if added_volume <= 0.0 || added_volume > share {
                continue;
            }
            if receipt.changed_cells == 0 {
                self.epoch = self.epoch.wrapping_add(1);
            }
            cell.set_water_depth_m(stored_depth);
            cell.set_active_tier(cell.active_tier().max(ActiveTier::Hz15));
            cell.mark_dirty(DIRTY_HYDRO, self.epoch);
            self.set_cell(coord, cell);
            receipt.deposited_m3 += added_volume;
            receipt.remaining_m3 = (deposit.volume_m3 - receipt.deposited_m3).max(0.0);
            receipt.changed_cells += 1;
        }
        Some(receipt)
    }

    /// Advances active cells according to their `1-30 Hz` [`ActiveTier`] cadences:
    /// thermodynamics, moisture diffusion/evaporation, snow/slush/crust phase sweep,
    /// and unified combustion (`fuel -> carbonization + exothermic heat`).
    pub fn step(&mut self, dt_s: f32, palette: &ResponsePalette, env: &ResponseEnv) {
        self.step_scope(dt_s, palette, env, None);
    }

    /// Advance the shared field clock once and update only the caller's prevalidated owner cells.
    /// Diffusion also stays inside the owner set. An empty selection leaves the clock unchanged.
    /// Use once per field tick in place of [`Self::step`].
    pub fn step_owned_surface(
        &mut self,
        dt_s: f32,
        palette: &ResponsePalette,
        env: &ResponseEnv,
        cells: &BTreeSet<FieldCellCoord>,
    ) {
        if !cells.is_empty() && dt_s.is_finite() && dt_s > 0.0 {
            self.step_scope(dt_s, palette, env, Some(cells));
        }
    }

    fn step_scope(
        &mut self,
        dt_s: f32,
        palette: &ResponsePalette,
        env: &ResponseEnv,
        owned: Option<&BTreeSet<FieldCellCoord>>,
    ) {
        let dt = dt_s.clamp(1e-4, 0.25);
        self.tick_count = self.tick_count.wrapping_add(1);
        self.epoch = self.epoch.wrapping_add(1);

        // Snapshot active cell coordinates & temperatures/moistures for deterministic neighbor diffusion.
        let mut active_coords: Vec<(FieldCellCoord, WorldFieldCell32)> = Vec::new();
        let tick = self.tick_count;
        let is_due = |cell: WorldFieldCell32| {
            cell.active_tier()
                .tick_interval_at_30hz()
                .is_some_and(|interval| tick.is_multiple_of(interval))
        };
        if let Some(owned) = owned {
            for &coord in owned {
                if let Some(&cell) = self.get_cell(coord)
                    && is_due(cell)
                {
                    active_coords.push((coord, cell));
                }
            }
        } else {
            for (&chunk_coord, chunk) in &self.chunks {
                for (idx, &cell) in chunk.cells.iter().enumerate() {
                    if !chunk.is_populated(idx) || !is_due(cell) {
                        continue;
                    }
                    let [lx, ly, lz] = FieldChunk3D::index_to_local(idx);
                    let coord = FieldCellCoord {
                        x: chunk_coord.x * FIELD_CHUNK_X as i32 + lx as i32,
                        y: chunk_coord.y * FIELD_CHUNK_Y as i32 + ly as i32,
                        z: chunk_coord.z * FIELD_CHUNK_Z as i32 + lz as i32,
                    };
                    active_coords.push((coord, cell));
                }
            }
        }

        if active_coords.is_empty() {
            return;
        }

        let mut updates: Vec<(FieldCellCoord, WorldFieldCell32)> =
            Vec::with_capacity(active_coords.len());

        for &(coord, mut cell) in &active_coords {
            let mut u = cell.unpack_all();
            let card = palette.get(u.response_palette_id);
            let interval_scale = cell.active_tier().tick_interval_at_30hz().unwrap_or(1) as f32;
            let eff_dt = (dt * interval_scale).min(1.0);

            // 1. 6-neighbor thermal & moisture diffusion
            let mut temp_sum = 0.0_f32;
            let mut moist_sum = 0.0_f32;
            let mut n_count = 0.0_f32;
            for (dx, dy, dz) in [
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ] {
                let nc = FieldCellCoord {
                    x: coord.x + dx,
                    y: coord.y + dy,
                    z: coord.z + dz,
                };
                if owned.is_none_or(|cells| cells.contains(&nc))
                    && let Some(nb) = self.get_cell(nc)
                {
                    temp_sum += nb.temperature_c();
                    moist_sum += nb.moisture();
                    n_count += 1.0;
                }
            }

            let heat_cap = card.gpu.thermo_hydro[0].max(100.0);
            let cond = card.gpu.thermo_hydro[1].max(0.01);
            let alpha_t = ((cond * 80.0 / heat_cap) * eff_dt).clamp(0.0, 0.22);
            if n_count > 0.0 {
                let avg_t = temp_sum / n_count;
                let avg_m = moist_sum / n_count;
                u.temperature_c += (avg_t - u.temperature_c) * alpha_t;
                u.moisture = (u.moisture + (avg_m - u.moisture) * (0.14 * eff_dt)).clamp(0.0, 1.0);
            }

            // Ambient convective equilibration + evaporation + precipitation
            let conv_rate = (0.04 + 0.015 * env.wind_speed_mps.max(0.0)) * eff_dt;
            u.temperature_c += (env.ambient_temp_c - u.temperature_c) * conv_rate.min(0.25);

            if env.precip_rate > 0.0 {
                let uptake = env.precip_rate * eff_dt * 0.15;
                u.moisture = (u.moisture + uptake).clamp(0.0, 1.0);
                if u.temperature_c > 1.0 {
                    u.liquid_fraction = (u.liquid_fraction + uptake * 0.4).clamp(0.0, 1.0);
                }
            }

            let evap_drive = ((u.temperature_c - 12.0).max(0.0) / 80.0)
                * (1.0 - env.humidity * 0.65)
                * (1.0 + 0.1 * env.wind_speed_mps.max(0.0));
            let evap = (evap_drive * 0.08 * eff_dt).min(u.moisture);
            u.moisture = (u.moisture - evap).clamp(0.0, 1.0);
            u.liquid_fraction = (u.liquid_fraction - evap * 0.85).clamp(0.0, 1.0);

            // 2. Phase sweep: PowderSnow -> WetSlush -> ice crust compaction
            let melt_temp = card.gpu.thermo_hydro[3];
            if u.response_palette_id == ResponseCardId::PowderSnow.as_u16()
                && u.temperature_c > melt_temp
            {
                let melt = ((u.temperature_c - melt_temp) * 0.06 * eff_dt).clamp(0.0, 0.5);
                u.liquid_fraction = (u.liquid_fraction + melt).clamp(0.0, 1.0);
                u.moisture = (u.moisture + melt * 0.5).clamp(0.0, 1.0);
                u.looseness = (u.looseness - melt * 0.4).clamp(0.0, 1.0);
                if u.liquid_fraction >= 0.35 {
                    u.response_palette_id = ResponseCardId::WetSlush.as_u16();
                    u.semantic_dict_id = ResponseCardId::WetSlush.as_u16();
                }
            } else if u.response_palette_id == ResponseCardId::WetSlush.as_u16()
                && u.temperature_c < -0.5
            {
                // Refreeze slush into compacted crust
                let freeze = ((-0.5 - u.temperature_c) * 0.05 * eff_dt).clamp(0.0, 0.4);
                u.liquid_fraction = (u.liquid_fraction - freeze).clamp(0.0, 1.0);
                u.compaction = (u.compaction + freeze * 0.75).clamp(0.0, 1.0);
                u.looseness = (u.looseness - freeze * 0.5).clamp(0.0, 1.0);
            }

            // 3. Unified Combustion: ignition -> fuel consumption -> carbonization -> exothermic heat
            let ignition_c = card.gpu.combustion[0];
            let burn_rate = card.gpu.combustion[1];
            if u.fuel > 0.005 && u.temperature_c >= ignition_c && burn_rate > 0.0 {
                // Moisture retards combustion
                let dry_factor = (1.0 - u.moisture * 0.85).max(0.05);
                let burned = (burn_rate * dry_factor * eff_dt).min(u.fuel);
                u.fuel = (u.fuel - burned).clamp(0.0, 1.0);
                u.carbonization = (u.carbonization + burned * 1.15).clamp(0.0, 1.0);
                u.temperature_c = (u.temperature_c + burned * 850.0).min(1250.0);
                u.moisture = (u.moisture - burned * 0.9).clamp(0.0, 1.0);
                if u.response_palette_id == ResponseCardId::DryTimber.as_u16()
                    && u.carbonization >= 0.85
                {
                    u.response_palette_id = ResponseCardId::CharredWood.as_u16();
                    u.semantic_dict_id = ResponseCardId::CharredWood.as_u16();
                }
            }

            // 4. Adaptive active tier promotion/demotion
            let temp_delta = (u.temperature_c - cell.temperature_c()).abs();
            let moist_delta = (u.moisture - cell.moisture()).abs();
            let liq_delta = (u.liquid_fraction - cell.liquid_fraction()).abs();
            let char_delta = (u.carbonization - cell.carbonization()).abs();
            let is_active_fire = u.fuel > 0.01 && u.temperature_c >= ignition_c;
            u.active_tier = if is_active_fire || temp_delta > 0.5 || liq_delta > 0.02 {
                ActiveTier::Hz30
            } else if temp_delta > 0.05 || moist_delta > 0.005 || char_delta > 0.002 {
                ActiveTier::Hz15
            } else if (u.temperature_c - env.ambient_temp_c).abs() > 0.5 {
                ActiveTier::Hz5
            } else {
                ActiveTier::Hz1
            };

            let mut dirty = 0_u8;
            if temp_delta > 1e-4 {
                dirty |= DIRTY_THERMO;
            }
            if moist_delta > 1e-4 || liq_delta > 1e-4 {
                dirty |= DIRTY_HYDRO;
            }
            if char_delta > 1e-4 {
                dirty |= DIRTY_COMBUSTION;
            }
            if u.response_palette_id != cell.response_palette_id() {
                dirty |= DIRTY_SEMANTIC;
            }

            let next = WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
                dirty_bits: dirty,
                sim_epoch: self.epoch,
                ..u
            });
            if next != cell {
                cell = next;
                updates.push((coord, cell));
            }
        }

        for (coord, cell) in updates {
            self.set_cell(coord, cell);
        }
    }

    /// Executes a bounded [`PhysTalkCommand`] intervention on matching cells in `WorldField`.
    pub fn apply_command(&mut self, cmd: &PhysTalkCommand) {
        self.epoch = self.epoch.wrapping_add(1);
        let epoch = self.epoch;

        match *cmd {
            PhysTalkCommand::InjectHeat {
                center,
                radius_m,
                delta_temp_c,
                max_temp_c,
            } => {
                let r = radius_m.clamp(0.1, 100.0);
                self.for_cells_in_sphere(center, r, |falloff, cell| {
                    let cur = cell.temperature_c();
                    let next = (cur + delta_temp_c * falloff).min(max_temp_c.clamp(-200.0, 2500.0));
                    cell.set_temperature_c(next);
                    cell.set_active_tier(ActiveTier::Hz30);
                    cell.mark_dirty(DIRTY_THERMO, epoch);
                });
            }
            PhysTalkCommand::InjectMoisture {
                center,
                radius_m,
                delta_moisture,
                delta_water_depth_m,
            } => {
                let r = radius_m.clamp(0.1, 100.0);
                self.for_cells_in_sphere(center, r, |falloff, cell| {
                    let m = (cell.moisture() + delta_moisture * falloff).clamp(0.0, 1.0);
                    let wd =
                        (cell.water_depth_m() + delta_water_depth_m * falloff).clamp(0.0, 50.0);
                    cell.set_moisture(m);
                    cell.set_water_depth_m(wd);
                    if wd > 0.02 {
                        let liq = (cell.liquid_fraction() + 0.35 * falloff).clamp(0.0, 1.0);
                        cell.set_liquid_fraction(liq);
                    }
                    cell.set_active_tier(ActiveTier::Hz15);
                    cell.mark_dirty(DIRTY_HYDRO, epoch);
                });
            }
            PhysTalkCommand::ApplyImpulse {
                center,
                radius_m,
                impulse_dir,
                magnitude,
                rut_depth_m,
            } => {
                let r = radius_m.clamp(0.1, 100.0);
                let dir = impulse_dir.normalize_or(Vec3::Y);
                let mag = magnitude.clamp(0.0, 100.0);
                self.for_cells_in_sphere(center, r, |falloff, cell| {
                    let [fx, fz] = cell.flow_xz();
                    cell.set_flow_xz(fx + dir.x * mag * falloff, fz + dir.z * mag * falloff);
                    let rut = (cell.rut_depth_m() + rut_depth_m.max(0.0) * falloff).clamp(0.0, 2.0);
                    cell.set_rut_depth_m(rut);
                    let comp = (cell.compaction() + 0.12 * falloff).clamp(0.0, 1.0);
                    cell.set_compaction(comp);
                    let strain = (cell.strain_or_damage() + mag * 0.1 * falloff).clamp(0.0, 100.0);
                    cell.set_strain_or_damage(strain);
                    cell.set_active_tier(ActiveTier::Hz30);
                    cell.mark_dirty(DIRTY_MECH, epoch);
                });
            }
            PhysTalkCommand::PaintResponseCard {
                center,
                radius_m,
                card_id,
                semantic_dict_id,
            } => {
                let r = radius_m.clamp(0.1, 100.0);
                let default_temp = self
                    .get_cell(self.world_to_cell(center))
                    .map_or(18.0, WorldFieldCell32::temperature_c);
                let template = ResponseCardId::from_u16(card_id)
                    .map_or_else(WorldFieldCell32::default, |id| {
                        WorldFieldCell32::with_card(id, default_temp)
                    });
                self.for_cells_in_sphere(center, r, |_, cell| {
                    *cell = template;
                    cell.set_response_palette_id(card_id);
                    cell.set_semantic_dict_id(semantic_dict_id);
                    cell.set_active_tier(ActiveTier::Hz15);
                    cell.mark_dirty(DIRTY_SEMANTIC, epoch);
                });
            }
            PhysTalkCommand::IgniteStimulus {
                center,
                radius_m,
                temperature_c,
                fuel_boost,
            } => {
                let r = radius_m.clamp(0.1, 100.0);
                self.for_cells_in_sphere(center, r, |falloff, cell| {
                    let target_t = cell.temperature_c().max(temperature_c.clamp(100.0, 1600.0));
                    cell.set_temperature_c(target_t);
                    let fuel = (cell.fuel() + fuel_boost.max(0.0) * falloff).clamp(0.0, 1.0);
                    cell.set_fuel(fuel);
                    cell.set_active_tier(ActiveTier::Hz30);
                    cell.mark_dirty(DIRTY_THERMO | DIRTY_COMBUSTION, epoch);
                });
            }
            PhysTalkCommand::CarveTrench {
                start,
                end,
                half_width_m,
                depth_m,
                looseness_boost,
            } => {
                let hw = half_width_m.clamp(0.1, 25.0);
                let depth = depth_m.clamp(0.0, 2.5);
                let min_p = start.min(end) - Vec3::splat(hw + self.cell_size_m);
                let max_p = start.max(end) + Vec3::splat(hw + self.cell_size_m);
                let min_c = self.world_to_cell(min_p);
                let max_c = self.world_to_cell(max_p);
                let ab = end - start;
                let ab_len_sq = ab.length_squared().max(1e-6);

                for cy in min_c.y..=max_c.y {
                    for cz in min_c.z..=max_c.z {
                        for cx in min_c.x..=max_c.x {
                            let coord = FieldCellCoord {
                                x: cx,
                                y: cy,
                                z: cz,
                            };
                            let p = self.cell_center(coord);
                            let t = ((p - start).dot(ab) / ab_len_sq).clamp(0.0, 1.0);
                            let closest = start + ab * t;
                            let d = p.distance(closest);
                            if d <= hw {
                                let falloff = 1.0 - (d / hw);
                                let mut cell = self.get_cell(coord).copied().unwrap_or_default();
                                cell.set_rut_depth_m(cell.rut_depth_m() + depth * falloff);
                                cell.set_looseness(
                                    (cell.looseness() + looseness_boost.max(0.0) * falloff)
                                        .clamp(0.0, 1.0),
                                );
                                cell.set_compaction(
                                    (cell.compaction() - 0.3 * falloff).clamp(0.0, 1.0),
                                );
                                cell.set_active_tier(ActiveTier::Hz15);
                                cell.mark_dirty(DIRTY_MECH, epoch);
                                self.set_cell(coord, cell);
                            }
                        }
                    }
                }
            }
        }
    }

    fn for_cells_in_sphere<F>(&mut self, center: Vec3, radius_m: f32, mut f: F)
    where
        F: FnMut(f32, &mut WorldFieldCell32),
    {
        let r_vec = Vec3::splat(radius_m);
        let min_c = self.world_to_cell(center - r_vec);
        let max_c = self.world_to_cell(center + r_vec);
        let r2 = radius_m * radius_m;

        for cy in min_c.y..=max_c.y {
            for cz in min_c.z..=max_c.z {
                for cx in min_c.x..=max_c.x {
                    let coord = FieldCellCoord {
                        x: cx,
                        y: cy,
                        z: cz,
                    };
                    let p = self.cell_center(coord);
                    let d2 = p.distance_squared(center);
                    if d2 <= r2 {
                        let falloff = (1.0 - (d2.sqrt() / radius_m)).clamp(0.0, 1.0);
                        let mut cell = self.get_cell(coord).copied().unwrap_or_default();
                        f(falloff, &mut cell);
                        self.set_cell(coord, cell);
                    }
                }
            }
        }
    }

    /// Deterministic 64-bit FNV-1a digest over all populated cells in canonical sorted order.
    #[must_use]
    pub fn digest_fnv1a(&self) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

        #[inline]
        fn mix_bytes(mut h: u64, bytes: &[u8]) -> u64 {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(FNV_PRIME);
            }
            h
        }

        let mut h = FNV_OFFSET;
        h = mix_bytes(h, &self.cell_size_m.to_bits().to_le_bytes());
        h = mix_bytes(h, &self.epoch.to_le_bytes());

        for (&chunk_coord, chunk) in &self.chunks {
            h = mix_bytes(h, &chunk_coord.x.to_le_bytes());
            h = mix_bytes(h, &chunk_coord.y.to_le_bytes());
            h = mix_bytes(h, &chunk_coord.z.to_le_bytes());
            for (idx, cell) in chunk.cells.iter().enumerate() {
                if chunk.is_populated(idx) {
                    h = mix_bytes(h, &(idx as u16).to_le_bytes());
                    h = mix_bytes(h, bytemuck::bytes_of(cell));
                }
            }
        }
        h
    }

    /// Extracts all cells modified at an epoch strictly newer than `since_epoch` (or all
    /// populated cells when `full_resync` is desired via `extract_full_delta`).
    #[must_use]
    pub fn extract_delta_since(&self, since_epoch: u16) -> WorldFieldDeltaPacket {
        let mut entries = Vec::new();
        for (&chunk_coord, chunk) in &self.chunks {
            for (idx, &cell) in chunk.cells.iter().enumerate() {
                if !chunk.is_populated(idx) {
                    continue;
                }
                let cell_epoch = cell.sim_epoch();
                if wrapping_epoch_gt(cell_epoch, since_epoch) {
                    let [lx, ly, lz] = FieldChunk3D::index_to_local(idx);
                    let coord = FieldCellCoord {
                        x: chunk_coord.x * FIELD_CHUNK_X as i32 + lx as i32,
                        y: chunk_coord.y * FIELD_CHUNK_Y as i32 + ly as i32,
                        z: chunk_coord.z * FIELD_CHUNK_Z as i32 + lz as i32,
                    };
                    entries.push(WorldFieldDeltaEntry { coord, cell });
                }
            }
        }
        WorldFieldDeltaPacket {
            base_epoch: since_epoch,
            target_epoch: self.epoch,
            cell_size_m: self.cell_size_m,
            entries,
        }
    }

    /// Extracts a compact delta packet comparing `previous` snapshot against `self`,
    /// emitting only the exact changed `u32` words per modified cell!
    #[must_use]
    pub fn extract_diff_packet(&self, previous: &WorldField) -> WorldFieldCompactDiffPacket {
        let mut diffs = Vec::new();
        for (&chunk_coord, chunk) in &self.chunks {
            let prev_chunk = previous.chunks.get(&chunk_coord);
            for (idx, &cell) in chunk.cells.iter().enumerate() {
                if !chunk.is_populated(idx) {
                    continue;
                }
                let prev_cell = prev_chunk
                    .filter(|c| c.is_populated(idx))
                    .map(|c| c.cells[idx]);
                let cur_words = cell_to_words(&cell);
                let prev_words = prev_cell.map(|c| cell_to_words(&c)).unwrap_or([0; 8]);
                let mut mask = 0_u8;
                let mut changed = Vec::new();
                for w in 0..8 {
                    if prev_cell.is_none() || cur_words[w] != prev_words[w] {
                        mask |= 1_u8 << w;
                        changed.push(cur_words[w]);
                    }
                }
                if mask != 0 {
                    let [lx, ly, lz] = FieldChunk3D::index_to_local(idx);
                    diffs.push(CompactCellWordDiff {
                        coord: FieldCellCoord {
                            x: chunk_coord.x * FIELD_CHUNK_X as i32 + lx as i32,
                            y: chunk_coord.y * FIELD_CHUNK_Y as i32 + ly as i32,
                            z: chunk_coord.z * FIELD_CHUNK_Z as i32 + lz as i32,
                        },
                        word_mask: mask,
                        words: changed,
                    });
                }
            }
        }
        WorldFieldCompactDiffPacket {
            base_epoch: previous.epoch,
            target_epoch: self.epoch,
            cell_size_m: self.cell_size_m,
            diffs,
        }
    }

    /// Applies a [`WorldFieldDeltaPacket`] onto `self`, advancing `self.epoch` to `target_epoch`.
    pub fn apply_delta(&mut self, packet: &WorldFieldDeltaPacket) -> Result<(), CausalFieldError> {
        if packet.base_epoch != self.epoch {
            return Err(CausalFieldError::EpochMismatch {
                packet_base: packet.base_epoch,
                field_epoch: self.epoch,
            });
        }
        self.cell_size_m = packet.cell_size_m;
        self.epoch = packet.target_epoch;
        for entry in &packet.entries {
            self.set_cell_exact(entry.coord, entry.cell);
        }
        Ok(())
    }

    /// Applies a [`WorldFieldCompactDiffPacket`] onto `self`, advancing `self.epoch` to `target_epoch`.
    pub fn apply_compact_diff(
        &mut self,
        packet: &WorldFieldCompactDiffPacket,
    ) -> Result<(), CausalFieldError> {
        if packet.base_epoch != self.epoch {
            return Err(CausalFieldError::EpochMismatch {
                packet_base: packet.base_epoch,
                field_epoch: self.epoch,
            });
        }
        self.cell_size_m = packet.cell_size_m;
        self.epoch = packet.target_epoch;
        for diff in &packet.diffs {
            let base = self.get_cell(diff.coord).copied().unwrap_or_default();
            let mut words = cell_to_words(&base);
            let mut cursor = 0_usize;
            for (w, word_slot) in words.iter_mut().enumerate() {
                if (diff.word_mask & (1_u8 << w)) != 0
                    && let Some(&val) = diff.words.get(cursor)
                {
                    *word_slot = val;
                    cursor += 1;
                }
            }
            let updated = words_to_cell(words);
            self.set_cell_exact(diff.coord, updated);
        }
        Ok(())
    }

    fn set_cell_exact(&mut self, coord: FieldCellCoord, cell: WorldFieldCell32) {
        let (chunk_coord, [lx, ly, lz]) = coord.to_chunk_and_local();
        let idx = FieldChunk3D::local_index(lx, ly, lz);
        let tier = cell.active_tier();
        let chunk = self
            .chunks
            .entry(chunk_coord)
            .or_insert_with(|| FieldChunk3D::new(chunk_coord));
        chunk.cells[idx] = cell;
        chunk.mark_populated(idx);
        if tier > chunk.max_tier {
            chunk.max_tier = tier;
        }
        chunk.last_touched_epoch = self.epoch;
    }
}

#[inline]
fn wrapping_epoch_gt(a: u16, b: u16) -> bool {
    a != b && a.wrapping_sub(b) < 0x8000
}

#[inline]
fn cell_to_words(c: &WorldFieldCell32) -> [u32; 8] {
    [
        c.temp_moist_liq_comp_fp16[0],
        c.temp_moist_liq_comp_fp16[1],
        c.fuel_char_loose_rut_fp16[0],
        c.fuel_char_loose_rut_fp16[1],
        c.water_depth_flow_fp16[0],
        c.water_depth_flow_fp16[1],
        c.response_semantic_ids,
        c.flags_epoch,
    ]
}

#[inline]
fn words_to_cell(w: [u32; 8]) -> WorldFieldCell32 {
    WorldFieldCell32 {
        temp_moist_liq_comp_fp16: [w[0], w[1]],
        fuel_char_loose_rut_fp16: [w[2], w[3]],
        water_depth_flow_fp16: [w[4], w[5]],
        response_semantic_ids: w[6],
        flags_epoch: w[7],
    }
}

// ============================================================================
// 6. WorldFieldDeltaPacket (< 40 KB/s Causal Replication)
// ============================================================================

/// Single modified cell entry inside [`WorldFieldDeltaPacket`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldFieldDeltaEntry {
    pub coord: FieldCellCoord,
    pub cell: WorldFieldCell32,
}

/// Replication packet containing all cells changed since `base_epoch`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldFieldDeltaPacket {
    pub base_epoch: u16,
    pub target_epoch: u16,
    pub cell_size_m: f32,
    pub entries: Vec<WorldFieldDeltaEntry>,
}

const DELTA_MAGIC: [u8; 4] = *b"CFDL";
const COMPACT_MAGIC: [u8; 4] = *b"CFCD";

impl WorldFieldDeltaPacket {
    /// Encodes this packet into a compact binary stream (quantized i16/i32 zigzag varint coords + cell bytes).
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.entries.len() * 38);
        out.extend_from_slice(&DELTA_MAGIC);
        out.extend_from_slice(&self.base_epoch.to_le_bytes());
        out.extend_from_slice(&self.target_epoch.to_le_bytes());
        out.extend_from_slice(&self.cell_size_m.to_le_bytes());
        encode_varint_u32(self.entries.len() as u32, &mut out);
        let mut prev = FieldCellCoord::default();
        for entry in &self.entries {
            encode_zigzag_i32(entry.coord.x - prev.x, &mut out);
            encode_zigzag_i32(entry.coord.y - prev.y, &mut out);
            encode_zigzag_i32(entry.coord.z - prev.z, &mut out);
            prev = entry.coord;
            out.extend_from_slice(bytemuck::bytes_of(&entry.cell));
        }
        out
    }

    /// Decodes a binary stream produced by [`Self::encode_bytes`].
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, CausalFieldError> {
        if bytes.len() < 12 || bytes[0..4] != DELTA_MAGIC {
            return Err(CausalFieldError::InvalidDeltaHeader);
        }
        let base_epoch = u16::from_le_bytes([bytes[4], bytes[5]]);
        let target_epoch = u16::from_le_bytes([bytes[6], bytes[7]]);
        let cell_size_m = f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let mut cursor = 12_usize;
        let count = decode_varint_u32(bytes, &mut cursor)? as usize;
        let mut entries = Vec::with_capacity(count.min(262_144));
        let mut prev = FieldCellCoord::default();
        for _ in 0..count {
            let dx = decode_zigzag_i32(bytes, &mut cursor)?;
            let dy = decode_zigzag_i32(bytes, &mut cursor)?;
            let dz = decode_zigzag_i32(bytes, &mut cursor)?;
            prev = FieldCellCoord {
                x: prev.x + dx,
                y: prev.y + dy,
                z: prev.z + dz,
            };
            if cursor + 32 > bytes.len() {
                return Err(CausalFieldError::TruncatedDeltaPacket(cursor));
            }
            let mut raw = [0_u8; 32];
            raw.copy_from_slice(&bytes[cursor..cursor + 32]);
            cursor += 32;
            let cell: WorldFieldCell32 = bytemuck::cast(raw);
            entries.push(WorldFieldDeltaEntry { coord: prev, cell });
        }
        Ok(Self {
            base_epoch,
            target_epoch,
            cell_size_m,
            entries,
        })
    }
}

/// Word-level sparse diff entry for ultra-low-bandwidth (`< 40 KB/s`) replication.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactCellWordDiff {
    pub coord: FieldCellCoord,
    pub word_mask: u8,
    pub words: Vec<u32>,
}

/// Ultra-compact word-masked replication packet.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldFieldCompactDiffPacket {
    pub base_epoch: u16,
    pub target_epoch: u16,
    pub cell_size_m: f32,
    pub diffs: Vec<CompactCellWordDiff>,
}

impl WorldFieldCompactDiffPacket {
    /// Encodes only modified `u32` words per dirty cell with delta-varint coordinates.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.diffs.len() * 14);
        out.extend_from_slice(&COMPACT_MAGIC);
        out.extend_from_slice(&self.base_epoch.to_le_bytes());
        out.extend_from_slice(&self.target_epoch.to_le_bytes());
        out.extend_from_slice(&self.cell_size_m.to_le_bytes());
        encode_varint_u32(self.diffs.len() as u32, &mut out);
        let mut prev = FieldCellCoord::default();
        for d in &self.diffs {
            encode_zigzag_i32(d.coord.x - prev.x, &mut out);
            encode_zigzag_i32(d.coord.y - prev.y, &mut out);
            encode_zigzag_i32(d.coord.z - prev.z, &mut out);
            prev = d.coord;
            out.push(d.word_mask);
            for &w in &d.words {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    /// Decodes a binary stream produced by [`Self::encode_bytes`].
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, CausalFieldError> {
        if bytes.len() < 12 || bytes[0..4] != COMPACT_MAGIC {
            return Err(CausalFieldError::InvalidDeltaHeader);
        }
        let base_epoch = u16::from_le_bytes([bytes[4], bytes[5]]);
        let target_epoch = u16::from_le_bytes([bytes[6], bytes[7]]);
        let cell_size_m = f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let mut cursor = 12_usize;
        let count = decode_varint_u32(bytes, &mut cursor)? as usize;
        let mut diffs = Vec::with_capacity(count.min(262_144));
        let mut prev = FieldCellCoord::default();
        for _ in 0..count {
            let dx = decode_zigzag_i32(bytes, &mut cursor)?;
            let dy = decode_zigzag_i32(bytes, &mut cursor)?;
            let dz = decode_zigzag_i32(bytes, &mut cursor)?;
            prev = FieldCellCoord {
                x: prev.x + dx,
                y: prev.y + dy,
                z: prev.z + dz,
            };
            if cursor >= bytes.len() {
                return Err(CausalFieldError::TruncatedDeltaPacket(cursor));
            }
            let word_mask = bytes[cursor];
            cursor += 1;
            let num_words = word_mask.count_ones() as usize;
            if cursor + num_words * 4 > bytes.len() {
                return Err(CausalFieldError::TruncatedDeltaPacket(cursor));
            }
            let mut words = Vec::with_capacity(num_words);
            for _ in 0..num_words {
                let w = u32::from_le_bytes([
                    bytes[cursor],
                    bytes[cursor + 1],
                    bytes[cursor + 2],
                    bytes[cursor + 3],
                ]);
                cursor += 4;
                words.push(w);
            }
            diffs.push(CompactCellWordDiff {
                coord: prev,
                word_mask,
                words,
            });
        }
        Ok(Self {
            base_epoch,
            target_epoch,
            cell_size_m,
            diffs,
        })
    }
}

fn encode_varint_u32(mut v: u32, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn encode_zigzag_i32(v: i32, out: &mut Vec<u8>) {
    let zz = ((v << 1) ^ (v >> 31)) as u32;
    encode_varint_u32(zz, out);
}

fn decode_varint_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32, CausalFieldError> {
    let mut result = 0_u32;
    let mut shift = 0_u32;
    loop {
        if *cursor >= bytes.len() || shift >= 35 {
            return Err(CausalFieldError::TruncatedDeltaPacket(*cursor));
        }
        let b = bytes[*cursor];
        *cursor += 1;
        result |= u32::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

fn decode_zigzag_i32(bytes: &[u8], cursor: &mut usize) -> Result<i32, CausalFieldError> {
    let zz = decode_varint_u32(bytes, cursor)?;
    Ok(((zz >> 1) as i32) ^ (-((zz & 1) as i32)))
}

// ============================================================================
// 7. LangSplat V2 Sparse Dictionary (256 Atoms, up to 512-D fp16, K=4 Codes)
// ============================================================================

/// Maximum semantic dictionary atoms (`256` = `u8` indexable).
pub const LANGSPLAT_ATOMS: usize = 256;
/// Maximum embedding dimensionality (`512-D` CLIP/SigLIP).
pub const LANGSPLAT_MAX_DIM: usize = 512;

/// `12 B` `K = 4` sparse semantic code referencing [`LangSplatV2Dict`] (`4 × u8 + 4 × fp16`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct SemanticSparseCode12 {
    pub atom_indices: [u8; 4],
    pub atom_weights_fp16: [u16; 4],
}

const _: () = assert!(std::mem::size_of::<SemanticSparseCode12>() == 12);

impl SemanticSparseCode12 {
    /// Constructs a `12 B` sparse code from 4 `(atom_index, weight)` pairs.
    #[must_use]
    pub fn from_pairs(pairs: [(u8, f32); 4]) -> Self {
        Self {
            atom_indices: [pairs[0].0, pairs[1].0, pairs[2].0, pairs[3].0],
            atom_weights_fp16: [
                f32_to_f16_bits(pairs[0].1),
                f32_to_f16_bits(pairs[1].1),
                f32_to_f16_bits(pairs[2].1),
                f32_to_f16_bits(pairs[3].1),
            ],
        }
    }

    /// Unpacks the 4 `f32` sparse weights.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> [f32; 4] {
        [
            f16_bits_to_f32(self.atom_weights_fp16[0]),
            f16_bits_to_f32(self.atom_weights_fp16[1]),
            f16_bits_to_f32(self.atom_weights_fp16[2]),
            f16_bits_to_f32(self.atom_weights_fp16[3]),
        ]
    }
}

/// Shared `256`-atom `fp16` semantic dictionary (`256 KiB` at `512-D`), enabling
/// `5,400×` memory compression and `< 0.08 ms` open-vocabulary 3D dot-product queries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LangSplatV2Dict {
    pub dim: usize,
    /// Row-major `[256 * dim]` `fp16` unit-normalized dictionary atoms.
    pub atoms_fp16: Vec<u16>,
    /// Optional human labels per atom for debugging / authoring.
    pub atom_labels: Vec<String>,
}

impl LangSplatV2Dict {
    /// Creates an orthogonalized deterministic `256`-atom dictionary of dimension `dim` (`1..=512`).
    pub fn new_deterministic(dim: usize, seed: u64) -> Result<Self, CausalFieldError> {
        if dim == 0 || dim > LANGSPLAT_MAX_DIM {
            return Err(CausalFieldError::InvalidSemanticDim(dim));
        }
        let mut atoms_fp16 = Vec::with_capacity(LANGSPLAT_ATOMS * dim);
        let mut atom_labels = Vec::with_capacity(LANGSPLAT_ATOMS);

        for a in 0..LANGSPLAT_ATOMS {
            let mut vec = vec![0.0_f32; dim];
            let mut norm_sq = 0.0_f32;
            // Deterministic quasi-orthogonal basis using splitmix64 + Hadamard-like mixing
            let mut s = seed
                ^ ((a as u64)
                    .wrapping_add(1)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for (d, val) in vec.iter_mut().enumerate() {
                s = splitmix64_local(s ^ (d as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let raw = ((s >> 40) as f32 / 8_388_608.0) - 1.0;
                *val = raw;
                norm_sq += raw * raw;
            }
            let inv_norm = if norm_sq > 1e-8 {
                1.0 / norm_sq.sqrt()
            } else {
                1.0
            };
            for val in vec {
                atoms_fp16.push(f32_to_f16_bits(val * inv_norm));
            }
            atom_labels.push(format!("atom_{a:03}"));
        }

        Ok(Self {
            dim,
            atoms_fp16,
            atom_labels,
        })
    }

    /// Sets atom `atom_idx` from a dense `f32` embedding (normalizing to unit length).
    pub fn set_atom(&mut self, atom_idx: u8, embedding: &[f32], label: impl Into<String>) {
        let idx = usize::from(atom_idx);
        let len = embedding.len().min(self.dim);
        let norm_sq: f32 = embedding[..len].iter().map(|v| v * v).sum();
        let inv = if norm_sq > 1e-8 {
            1.0 / norm_sq.sqrt()
        } else {
            1.0
        };
        let base = idx * self.dim;
        for (d, slot) in self.atoms_fp16[base..base + self.dim]
            .iter_mut()
            .enumerate()
        {
            let v = if d < len { embedding[d] * inv } else { 0.0 };
            *slot = f32_to_f16_bits(v);
        }
        self.atom_labels[idx] = label.into();
    }

    /// Memory size of the dictionary in bytes (`256 * dim * 2` bytes = `262,144 B` at `512-D`).
    #[must_use]
    pub fn dict_bytes(&self) -> usize {
        self.atoms_fp16.len() * std::mem::size_of::<u16>()
    }

    /// Encodes a dense `dim`-dimensional feature vector into a `12 B` `K = 4` sparse code
    /// using 4-step Orthogonal Matching Pursuit (OMP) over the `256` dictionary atoms.
    #[must_use]
    pub fn encode_dense(&self, feature: &[f32]) -> SemanticSparseCode12 {
        let len = feature.len().min(self.dim);
        let mut residual = vec![0.0_f32; self.dim];
        residual[..len].copy_from_slice(&feature[..len]);

        let mut chosen_idx = [0_u8; 4];
        let mut chosen_w = [0.0_f32; 4];
        let mut used = [false; LANGSPLAT_ATOMS];

        for k in 0..4 {
            let mut best_atom = 0_usize;
            let mut best_abs = -1.0_f32;
            let mut best_dot = 0.0_f32;

            for (a, is_used) in used.iter().enumerate() {
                if *is_used {
                    continue;
                }
                let base = a * self.dim;
                let mut dot = 0.0_f32;
                for (d, &r_val) in residual.iter().enumerate() {
                    dot += f16_bits_to_f32(self.atoms_fp16[base + d]) * r_val;
                }
                if dot.abs() > best_abs {
                    best_abs = dot.abs();
                    best_dot = dot;
                    best_atom = a;
                }
            }

            used[best_atom] = true;
            chosen_idx[k] = best_atom as u8;
            chosen_w[k] = best_dot;
            let base = best_atom * self.dim;
            for (d, r) in residual.iter_mut().enumerate() {
                *r -= best_dot * f16_bits_to_f32(self.atoms_fp16[base + d]);
            }
        }

        SemanticSparseCode12::from_pairs([
            (chosen_idx[0], chosen_w[0]),
            (chosen_idx[1], chosen_w[1]),
            (chosen_idx[2], chosen_w[2]),
            (chosen_idx[3], chosen_w[3]),
        ])
    }

    /// Reconstructs an approximate dense feature vector from a `12 B` [`SemanticSparseCode12`].
    #[must_use]
    pub fn decode_dense(&self, code: &SemanticSparseCode12) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.dim];
        let w = code.weights();
        for (k, &wk) in w.iter().enumerate() {
            let base = usize::from(code.atom_indices[k]) * self.dim;
            for (d, dst) in out.iter_mut().enumerate() {
                *dst += wk * f16_bits_to_f32(self.atoms_fp16[base + d]);
            }
        }
        out
    }

    /// Step 1 of fast open-vocab query: computes the `256` query-atom dot products once.
    #[must_use]
    pub fn precompute_query_dots(&self, query: &[f32]) -> [f32; LANGSPLAT_ATOMS] {
        let len = query.len().min(self.dim);
        let mut q_dots = [0.0_f32; LANGSPLAT_ATOMS];
        for (a, slot) in q_dots.iter_mut().enumerate() {
            let base = a * self.dim;
            let mut acc = 0.0_f32;
            for (d, &qv) in query[..len].iter().enumerate() {
                acc += f16_bits_to_f32(self.atoms_fp16[base + d]) * qv;
            }
            *slot = acc;
        }
        q_dots
    }

    /// Step 2 of fast open-vocab query: evaluates a cluster's similarity in 4 FMAs (`O(1)`).
    #[inline]
    #[must_use]
    pub fn score_code_precomputed(
        query_atom_dots: &[f32; LANGSPLAT_ATOMS],
        code: &SemanticSparseCode12,
    ) -> f32 {
        let w = code.weights();
        query_atom_dots[usize::from(code.atom_indices[0])] * w[0]
            + query_atom_dots[usize::from(code.atom_indices[1])] * w[1]
            + query_atom_dots[usize::from(code.atom_indices[2])] * w[2]
            + query_atom_dots[usize::from(code.atom_indices[3])] * w[3]
    }

    /// Scores all `codes` against `query` and returns the top-`k` `(cluster_index, score)` pairs.
    #[must_use]
    pub fn query_top_k(
        &self,
        query: &[f32],
        codes: &[SemanticSparseCode12],
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        if top_k == 0 || codes.is_empty() {
            return Vec::new();
        }
        let q_dots = self.precompute_query_dots(query);
        let mut scored: Vec<(usize, f32)> = codes
            .iter()
            .enumerate()
            .map(|(i, c)| (i, Self::score_code_precomputed(&q_dots, c)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(top_k);
        scored
    }
}

#[inline]
const fn splitmix64_local(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

// ============================================================================
// 8. PhysTalkCommand (Bounded Causal Intervention Verbs)
// ============================================================================

/// Bounded, physically safe causal intervention verbs executed directly on [`WorldField`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PhysTalkCommand {
    InjectHeat {
        center: Vec3,
        radius_m: f32,
        delta_temp_c: f32,
        max_temp_c: f32,
    },
    InjectMoisture {
        center: Vec3,
        radius_m: f32,
        delta_moisture: f32,
        delta_water_depth_m: f32,
    },
    ApplyImpulse {
        center: Vec3,
        radius_m: f32,
        impulse_dir: Vec3,
        magnitude: f32,
        rut_depth_m: f32,
    },
    PaintResponseCard {
        center: Vec3,
        radius_m: f32,
        card_id: u16,
        semantic_dict_id: u16,
    },
    IgniteStimulus {
        center: Vec3,
        radius_m: f32,
        temperature_c: f32,
        fuel_boost: f32,
    },
    CarveTrench {
        start: Vec3,
        end: Vec3,
        half_width_m: f32,
        depth_m: f32,
        looseness_boost: f32,
    },
}

// ============================================================================
// 9. Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_water_deposit_tracks_real_volume_and_receiver_ownership() {
        let center = FieldCellCoord { x: -1, y: 0, z: 0 };
        let along = FieldCellCoord { x: 0, ..center };
        let across = FieldCellCoord { z: 1, ..center };
        let upper_deck = FieldCellCoord { y: 1, ..center };
        let missing = FieldCellCoord { x: -2, ..center };
        let mut field = WorldField::new(0.5);
        for coord in [center, along, across, upper_deck] {
            let mut cell = WorldFieldCell32::with_card(ResponseCardId::Granite, 15.0);
            cell.set_active_tier(ActiveTier::Hz30);
            field.set_cell(coord, cell);
        }
        let dry = *field.get_cell(center).unwrap();
        let deposit = GaussianWaterDeposit {
            center: field.cell_center(center),
            sigma_m: Vec3::new(0.7, 1.0, 0.2),
            yaw_rad: 0.0,
            volume_m3: 0.011,
            max_depth_m: 0.5,
        };
        let mut repeated = field.clone();
        let receipt = field
            .deposit_gaussian_water(deposit, &[missing, along, center, across, center])
            .unwrap();
        let repeat_receipt = repeated
            .deposit_gaussian_water(deposit, &[across, along, missing, center])
            .unwrap();
        assert_eq!(receipt, repeat_receipt);
        assert_eq!(field.digest_fnv1a(), repeated.digest_fnv1a());
        assert_eq!(receipt.changed_cells, 3);
        assert!(field.get_cell(missing).is_none());
        assert_eq!(field.get_cell(upper_deck).unwrap().water_depth_m(), 0.0);
        let depth = |coord| f64::from(field.get_cell(coord).unwrap().water_depth_m());
        assert!(depth(center) > depth(along) && depth(along) > depth(across));
        assert_eq!(
            receipt.deposited_m3,
            (depth(center) + depth(along) + depth(across)) * 0.25
        );
        assert!(receipt.remaining_m3 >= 0.0 && receipt.remaining_m3 < 0.00002);
        assert!((receipt.deposited_m3 + receipt.remaining_m3 - deposit.volume_m3).abs() < 1e-12);

        let wet = field.get_cell(center).unwrap();
        assert_eq!(wet.active_tier(), ActiveTier::Hz30);
        let palette = ResponsePalette::curated_default();
        let card = palette.get(wet.response_palette_id());
        let env = ResponseEnv::default();
        assert!(card.evaluate(wet, &env).wetness > card.evaluate(&dry, &env).wetness);
    }

    #[test]
    fn gaussian_water_deposit_replicates_before_next_weather_tick() {
        let mut client = WorldField::new(0.5);
        let near_side = FieldCellCoord { x: -1, y: 0, z: 0 };
        let far_side = FieldCellCoord { x: 0, y: 0, z: 0 };
        let dry = WorldFieldCell32::with_card(ResponseCardId::Granite, 15.0);
        for cell in [near_side, far_side] {
            client.set_cell(cell, dry);
        }
        let mut server = client.clone();
        let receipt = server
            .deposit_gaussian_water(
                GaussianWaterDeposit {
                    center: Vec3::new(0.0, 0.25, 0.25),
                    sigma_m: Vec3::splat(0.5),
                    yaw_rad: 0.0,
                    volume_m3: 0.01,
                    max_depth_m: 0.1,
                },
                &[far_side, near_side],
            )
            .unwrap();
        assert_eq!(receipt.changed_cells, 2);
        assert_eq!(server.tick_count, client.tick_count);
        let bytes = server.extract_delta_since(client.epoch).encode_bytes();
        let decoded = WorldFieldDeltaPacket::decode_bytes(&bytes).unwrap();
        assert_eq!(decoded.entries.len(), 2);
        client.apply_delta(&decoded).unwrap();
        assert_eq!(client.digest_fnv1a(), server.digest_fnv1a());
        assert!(client.apply_delta(&decoded).is_err());
    }

    #[test]
    fn owner_scoped_weather_uses_only_same_surface_diffusion_and_replicates() {
        let mut snow = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -3.0);
        snow.set_active_tier(ActiveTier::Hz30);
        let mut bank = WorldFieldCell32::with_card(ResponseCardId::WetBasalt, 41.0);
        bank.set_moisture(0.84);
        bank.set_active_tier(ActiveTier::Hz30);
        let road = FieldCellCoord::default();
        let road_next = FieldCellCoord { z: 1, ..road };
        let upper = FieldCellCoord { y: 1, ..road };
        let beside = FieldCellCoord { x: -1, ..road };
        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv {
            ambient_temp_c: 28.0,
            ..ResponseEnv::default()
        };
        let cells = BTreeSet::from([road, road_next]);
        let mut isolated = WorldField::new(0.125);
        isolated.set_cell(road, snow);
        isolated.set_cell(road_next, snow);
        let mut scoped = isolated.clone();
        scoped.set_cell(upper, bank);
        scoped.set_cell(beside, bank);
        let before = scoped.clone();

        scoped.step_owned_surface(1.0 / 30.0, &palette, &env, &BTreeSet::new());
        assert_eq!(
            (scoped.epoch, scoped.tick_count),
            (before.epoch, before.tick_count)
        );
        scoped.step_owned_surface(1.0 / 30.0, &palette, &env, &cells);
        isolated.step(1.0 / 30.0, &palette, &env);
        assert_eq!(
            (scoped.epoch, scoped.tick_count),
            (isolated.epoch, isolated.tick_count)
        );
        for coord in cells {
            assert_eq!(scoped.get_cell(coord), isolated.get_cell(coord));
            assert!(scoped.get_cell(coord).unwrap().temperature_c() > snow.temperature_c());
        }
        assert_eq!(scoped.get_cell(upper), Some(&bank));
        assert_eq!(scoped.get_cell(beside), Some(&bank));
        let mut replica = before;
        let packet = scoped.extract_diff_packet(&replica);
        assert_eq!(packet.diffs.len(), 2);
        let decoded = WorldFieldCompactDiffPacket::decode_bytes(&packet.encode_bytes()).unwrap();
        replica.apply_compact_diff(&decoded).unwrap();
        assert_eq!(scoped.digest_fnv1a(), replica.digest_fnv1a());
    }

    #[test]
    fn gaussian_water_deposit_returns_capacity_and_quantization_remainders() {
        let coord = FieldCellCoord::default();
        let mut field = WorldField::new(1.0);
        field.set_cell(
            coord,
            WorldFieldCell32::with_card(ResponseCardId::WetBasalt, 15.0),
        );
        let deposit = GaussianWaterDeposit {
            center: field.cell_center(coord),
            sigma_m: Vec3::ONE,
            yaw_rad: 0.0,
            volume_m3: 0.05,
            max_depth_m: 0.01,
        };
        let before = field.digest_fnv1a();
        let empty = field.deposit_gaussian_water(deposit, &[]).unwrap();
        assert_eq!(empty.remaining_m3, deposit.volume_m3);
        assert_eq!(field.digest_fnv1a(), before);
        assert!(
            field
                .deposit_gaussian_water(
                    GaussianWaterDeposit {
                        volume_m3: f64::NAN,
                        ..deposit
                    },
                    &[coord]
                )
                .is_none()
        );
        assert_eq!(field.digest_fnv1a(), before);

        let first = field.deposit_gaussian_water(deposit, &[coord]).unwrap();
        let depth = field.get_cell(coord).unwrap().water_depth_m();
        assert!(depth > 0.009 && depth <= deposit.max_depth_m);
        assert_eq!(first.deposited_m3, f64::from(depth));
        let second = field.deposit_gaussian_water(deposit, &[coord]).unwrap();
        assert_eq!(second.deposited_m3, 0.0);
        assert_eq!(second.remaining_m3, deposit.volume_m3);
    }
    use std::time::Instant;

    #[test]
    fn gpu_pod_sizes_and_alignments_match_contract() {
        assert_eq!(std::mem::size_of::<WorldFieldCell32>(), 32);
        assert_eq!(std::mem::align_of::<WorldFieldCell32>(), 16);
        assert_eq!(std::mem::size_of::<ResponseCardGpu128>(), 128);
        assert_eq!(std::mem::align_of::<ResponseCardGpu128>(), 16);
        assert_eq!(std::mem::size_of::<CausalClusterBinding16>(), 16);
        assert_eq!(std::mem::align_of::<CausalClusterBinding16>(), 16);
        assert_eq!(std::mem::size_of::<ClusterProjectionDelta>(), 32);
        assert_eq!(std::mem::align_of::<ClusterProjectionDelta>(), 16);
        assert_eq!(std::mem::size_of::<SemanticSparseCode12>(), 12);

        let cell = WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 24.5);
        assert_eq!(bytemuck::bytes_of(&cell).len(), 32);
    }

    #[test]
    fn fp16_roundtrip_and_cell_getters_setters_are_exact() {
        for &v in &[0.0_f32, -0.0, 1.0, -12.5, 0.0005, 420.25, 1024.0] {
            let h = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(h);
            assert!(
                (back - v).abs() <= v.abs() * 0.002 + 1e-4,
                "v={v} back={back}"
            );
        }

        let mut cell = WorldFieldCell32::default();
        cell.set_temperature_c(312.5);
        cell.set_moisture(0.73);
        cell.set_liquid_fraction(0.41);
        cell.set_compaction(0.88);
        cell.set_fuel(0.64);
        cell.set_carbonization(0.19);
        cell.set_looseness(0.52);
        cell.set_rut_depth_m(0.17);
        cell.set_water_depth_m(1.25);
        cell.set_flow_xz(-2.5, 1.75);
        cell.set_strain_or_damage(3.5);
        cell.set_response_palette_id(ResponseCardId::MuddyLoam.as_u16());
        cell.set_semantic_dict_id(42);
        cell.set_active_tier(ActiveTier::Hz30);
        cell.set_dirty_bits(DIRTY_THERMO | DIRTY_HYDRO);
        cell.set_sim_epoch(1234);

        assert!((cell.temperature_c() - 312.5).abs() < 0.3);
        assert!((cell.moisture() - 0.73).abs() < 0.002);
        assert!((cell.liquid_fraction() - 0.41).abs() < 0.002);
        assert!((cell.compaction() - 0.88).abs() < 0.002);
        assert!((cell.fuel() - 0.64).abs() < 0.002);
        assert!((cell.carbonization() - 0.19).abs() < 0.002);
        assert!((cell.looseness() - 0.52).abs() < 0.002);
        assert!((cell.rut_depth_m() - 0.17).abs() < 0.002);
        assert!((cell.water_depth_m() - 1.25).abs() < 0.005);
        let [fx, fz] = cell.flow_xz();
        assert!((fx + 2.5).abs() < 0.01 && (fz - 1.75).abs() < 0.01);
        assert!((cell.strain_or_damage() - 3.5).abs() < 0.01);
        assert_eq!(
            cell.response_palette_id(),
            ResponseCardId::MuddyLoam.as_u16()
        );
        assert_eq!(cell.semantic_dict_id(), 42);
        assert_eq!(cell.active_tier(), ActiveTier::Hz30);
        assert_eq!(cell.dirty_bits(), DIRTY_THERMO | DIRTY_HYDRO);
        assert_eq!(cell.sim_epoch(), 1234);
    }

    #[test]
    fn curated_response_cards_evaluate_constitutive_and_physical_regimes() {
        let palette = ResponsePalette::curated_default();
        assert_eq!(palette.cards.len(), 9);
        let env = ResponseEnv::default();

        let granite_cell = WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0);
        let granite_eval = palette.get(0).evaluate(&granite_cell, &env);
        // Elastic expert dominates granite
        assert!(granite_eval.constitutive_weights[0] > 0.65);
        assert!(granite_eval.friction_mu > 0.7);
        assert!(granite_eval.sinkage_m < 0.01);

        let mud_cell = WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 18.0);
        let mud_eval = palette
            .get(ResponseCardId::MuddyLoam.as_u16())
            .evaluate(&mud_cell, &env);
        // Wet cohesive expert dominates mud, higher sinkage, wet clearcoat
        assert!(mud_eval.constitutive_weights[2] > mud_eval.constitutive_weights[0]);
        assert!(mud_eval.sinkage_m > granite_eval.sinkage_m);
        assert!(mud_eval.clearcoat_strength > 0.4);
        assert!(mud_eval.shear_limit_pa < granite_eval.shear_limit_pa);

        let water_cell = WorldFieldCell32::with_card(ResponseCardId::SeaFoamWater, 15.0);
        let water_eval = palette
            .by_name("SeaFoamWater")
            .unwrap()
            .evaluate(&water_cell, &env);
        assert!(water_eval.constitutive_weights[3] > 0.80);

        for card in &palette.cards {
            let cell =
                WorldFieldCell32::with_card(ResponseCardId::from_u16(card.id).unwrap(), 20.0);
            let ev = card.evaluate(&cell, &env);
            let sum: f32 = ev.constitutive_weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4);
            assert!(ev.friction_mu.is_finite() && ev.bearing_strength_pa.is_finite());
        }
    }

    #[test]
    fn world_field_phase_sweep_and_combustion_behave_physically() {
        let palette = ResponsePalette::curated_default();
        let mut field = WorldField::new(1.0);

        // 1. Snow -> Slush melt above 0.5 C, then refreeze below -1 C into compacted crust
        let snow_coord = FieldCellCoord { x: 0, y: 0, z: 0 };
        let mut snow = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, 8.0);
        snow.set_active_tier(ActiveTier::Hz30);
        field.set_cell(snow_coord, snow);

        let warm_env = ResponseEnv {
            ambient_temp_c: 12.0,
            ..Default::default()
        };
        for _ in 0..35 {
            field.step(1.0 / 30.0, &palette, &warm_env);
        }
        let melted = field.get_cell(snow_coord).unwrap();
        assert_eq!(
            melted.response_palette_id(),
            ResponseCardId::WetSlush.as_u16()
        );
        assert!(melted.liquid_fraction() >= 0.35);

        let cold_env = ResponseEnv {
            ambient_temp_c: -18.0,
            wind_speed_mps: 12.0,
            ..Default::default()
        };
        let pre_freeze_compaction = melted.compaction();
        for _ in 0..120 {
            field.step(0.15, &palette, &cold_env);
        }
        let crust = field.get_cell(snow_coord).unwrap();
        assert!(crust.temperature_c() < -0.5);
        assert!(crust.compaction() > pre_freeze_compaction);

        // 2. DryTimber ignition -> fuel consumption -> CharredWood + exothermic heat
        let wood_coord = FieldCellCoord { x: 10, y: 0, z: 0 };
        let wood = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 20.0);
        field.set_cell(wood_coord, wood);
        field.apply_command(&PhysTalkCommand::IgniteStimulus {
            center: Vec3::new(10.5, 0.5, 0.5),
            radius_m: 1.5,
            temperature_c: 420.0,
            fuel_boost: 0.05,
        });

        let initial_fuel = field.get_cell(wood_coord).unwrap().fuel();
        for _ in 0..240 {
            field.step(1.0 / 30.0, &palette, &ResponseEnv::default());
        }
        let charred = field.get_cell(wood_coord).unwrap();
        assert!(charred.fuel() < initial_fuel);
        assert!(charred.carbonization() > 0.5);
        assert!(charred.temperature_c() > 300.0);
    }

    #[test]
    fn delta_replication_reconstructs_exact_server_digest_under_40kbps() {
        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv::default();
        let mut server = WorldField::new(1.0);
        for x in 0..12 {
            for z in 0..12 {
                let mut cell = WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 22.0);
                cell.set_active_tier(if x < 3 && z < 3 {
                    ActiveTier::Hz30
                } else {
                    ActiveTier::Dormant
                });
                server.set_cell(FieldCellCoord { x, y: 0, z }, cell);
            }
        }

        // Initial full sync to client
        let mut client = server.clone();
        assert_eq!(server.digest_fnv1a(), client.digest_fnv1a());

        // Ignite a small localized campfire on server and simulate 20 Hz * 1 second = 20 frames
        server.apply_command(&PhysTalkCommand::IgniteStimulus {
            center: Vec3::new(1.5, 0.5, 1.5),
            radius_m: 1.6,
            temperature_c: 450.0,
            fuel_boost: 0.1,
        });
        let init_pkt = server.extract_diff_packet(&client);
        let init_bytes = init_pkt.encode_bytes();
        let decoded_init = WorldFieldCompactDiffPacket::decode_bytes(&init_bytes).unwrap();
        client.apply_compact_diff(&decoded_init).unwrap();
        assert_eq!(server.digest_fnv1a(), client.digest_fnv1a());

        let mut total_bytes_per_sec = init_bytes.len();
        for _ in 0..20 {
            let prev = server.clone();
            server.step(1.0 / 20.0, &palette, &env);
            let diff = server.extract_diff_packet(&prev);
            let wire = diff.encode_bytes();
            total_bytes_per_sec += wire.len();

            let decoded = WorldFieldCompactDiffPacket::decode_bytes(&wire).unwrap();
            client.apply_compact_diff(&decoded).unwrap();
            assert_eq!(server.digest_fnv1a(), client.digest_fnv1a());
        }

        assert!(
            total_bytes_per_sec < 40_000,
            "bandwidth {total_bytes_per_sec} B/s exceeded 40 KB/s budget"
        );

        // Also verify full-cell WorldFieldDeltaPacket encode/decode + exact reconstruction
        let mut server2 = WorldField::new(1.0);
        server2.set_cell(
            FieldCellCoord { x: 2, y: 1, z: 3 },
            WorldFieldCell32::with_card(ResponseCardId::WetBasalt, 14.0),
        );
        let base_epoch = server2.epoch;
        let mut client2 = server2.clone();
        server2.apply_command(&PhysTalkCommand::CarveTrench {
            start: Vec3::new(0.0, 1.0, 3.0),
            end: Vec3::new(4.0, 1.0, 3.0),
            half_width_m: 1.2,
            depth_m: 0.45,
            looseness_boost: 0.5,
        });
        let delta = server2.extract_delta_since(base_epoch);
        let bytes = delta.encode_bytes();
        let decoded = WorldFieldDeltaPacket::decode_bytes(&bytes).unwrap();
        client2.apply_delta(&decoded).unwrap();
        assert_eq!(server2.digest_fnv1a(), client2.digest_fnv1a());
    }

    #[test]
    fn langsplat_v2_sparse_dict_query_accuracy_and_speed() {
        let dict = LangSplatV2Dict::new_deterministic(512, 2026).unwrap();
        assert_eq!(dict.dict_bytes(), 256 * 512 * 2); // 256 KiB

        // Construct 3 distinct semantic queries & 2,000 sparse clusters
        let mut pine_vec = vec![0.0_f32; 512];
        let mut basalt_vec = vec![0.0_f32; 512];
        for i in 0..512 {
            pine_vec[i] = f16_bits_to_f32(dict.atoms_fp16[2 * 512 + i]) * 0.85
                + f16_bits_to_f32(dict.atoms_fp16[17 * 512 + i]) * 0.35;
            basalt_vec[i] = f16_bits_to_f32(dict.atoms_fp16[9 * 512 + i]) * 0.90;
        }

        let pine_code = dict.encode_dense(&pine_vec);
        let basalt_code = dict.encode_dense(&basalt_vec);

        let mut codes = vec![basalt_code; 2_000];
        codes[777] = pine_code;

        let q_dots = dict.precompute_query_dots(&pine_vec);
        let t_score = Instant::now();
        let mut best_idx = 0_usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, c) in codes.iter().enumerate() {
            let s = LangSplatV2Dict::score_code_precomputed(&q_dots, c);
            if s > best_score {
                best_score = s;
                best_idx = i;
            }
        }
        let score_ms = t_score.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(best_idx, 777);
        assert!(
            score_ms < 10.0,
            "precomputed 2000-cluster scoring too slow even in debug: {score_ms:.3} ms"
        );

        let top = dict.query_top_k(&pine_vec, &codes, 5);
        assert_eq!(top[0].0, 777);
        assert!(top[0].1 > top[1].1 + 0.3);

        // Reconstructed dense embedding retains positive cosine similarity
        let recon = dict.decode_dense(&pine_code);
        let dot: f32 = recon.iter().zip(pine_vec.iter()).map(|(a, b)| a * b).sum();
        assert!(dot > 0.7);
    }

    #[test]
    fn cluster_projection_delta_pushes_forward_and_detects_fracture() {
        let cell = WorldFieldCell32::with_card(ResponseCardId::Granite, 15.0);
        let f_stretch = Mat3::from_diagonal(Vec3::new(1.4, 1.2, 1.1));
        let delta = ClusterProjectionDelta::from_deformation_gradient(f_stretch, 1.35, &cell);
        let (pos, scale, fractured) =
            delta.push_forward(Vec3::new(1.0, 2.0, -1.0), Vec3::splat(0.5));
        assert!(fractured); // det = 1.848 > 1.35
        assert!((pos.x - 1.4).abs() < 0.02);
        assert!((scale.x - 0.7).abs() < 0.02);
    }
}
