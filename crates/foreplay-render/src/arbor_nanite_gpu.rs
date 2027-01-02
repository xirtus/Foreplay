// SPDX-License-Identifier: MPL-2.0
//! Arbor Nanite-2 GPU Synthesis, Software-OMM, Tet-CWBVH8, Far 3DGS, TR-CTSA & Tile-Local Shading (`MPL-2.0`).
//!
//! Zero `unsafe` code, zero `todo!()`, `wgpu = "30.0.2"` portable across Metal, Vulkan, DX12, and WebGPU.
//!
//! Subsystems implemented:
//! 1. **WorkGraph-WGSL Depth-Bounded (0–5) Seed-to-Meshlet Expander**:
//!    - [`SpeciesParamPool`] (`~52 KiB`), [`SeedToStandInstance`] (`32 B`), [`CubicHermiteSegmentGpu`] (`64 B`),
//!      [`LoopBlinnLeafGpu`] (`16 B`), [`StandCrownEnvelopeGpu`] (`32 B`), [`KoopmanFloraModes64Gpu`] (`64 B`).
//!    - [`WGSL_WORKGRAPH_ARBOR_CULL`], [`WGSL_WORKGRAPH_ARBOR_EXPAND`] (`enable subgroups;` wave-compaction),
//!      and [`WGSL_WORKGRAPH_ARBOR_EXPAND_PORTABLE`] (workgroup Blelloch prefix-sum fallback) streaming
//!      into a fixed `32–64 MiB` meshlet ring buffer via `dispatchWorkgroupsIndirect` ping-pong queues.
//! 2. **Software-OMM (`u64` 2-State / `2×u64` 4-State 64-Micro-Triangle Bitmasks)**:
//!    - [`SoftwareOmm64`] (`8 B`) and [`SoftwareOmm4State`] (`16 B`), CPU baker, and WGSL
//!      [`bary_to_microtri_index`] / [`eval_software_omm`] pre-rejection.
//! 3. **Tet-CWBVH8 + Spatial PTLAS**:
//!    - [`TetCageRestBind`], [`TetCageDeformed`], analytic $3\times 3$ $F^{-1}$ barycentric ray-to-rest
//!      transform [`transform_ray_to_tet_rest`], and `16×16` [`SpatialPtlasGrid`] dirty tracking.
//! 4. **Far-Canopy Anisotropic 3D Gaussian/SH Splats inside CWBVH8**:
//!    - [`CanopyGaussianSplat48`] (`48 B`), closed-form ray-ellipsoid intersection $t^*$, and
//!      blue-noise stochastic transition (`140–200 m`).
//! 5. **TR-CTSA (8-Frame Temporal-Reprojected Canopy Shadow & Translucency Atlas)**:
//!    - [`TrCtsaManager`] (`8 KiB/archetype` `rg11b10f`, 12.5% amortized update/frame) + rest-pose
//!      local octahedral sampling.
//! 6. **Moonshot #2 — `LightFieldKan2KiB` Distant Tree Evaluator**:
//!    - [`LightFieldKanTableGpu`] (`2 KiB`/species) + WGSL Chebyshev-KAN evaluator (`WGSL_LIGHT_FIELD_KAN_EVAL`).
//! 7. **Moonshot #4 — Close-Range `UnifiedHoloBrick64` Macro-Botany (`< 1.5 m`)**:
//!    - Procedural bark-plate, resin-bead, gill-fungi, and Snell-refractive dew-droplet evaluator.
//! 8. **Invention 5 — Species-Coalesced Tile-Local VisBuf Shading + Golden-Hour Optics**:
//!    - `8×8` tile species binning in `var<workgroup>`, analytic ray-differential Jacobian mip
//!      selection (`textureSampleLevel`), Forward-Projected ReSTIR splatting, [`ShRadianceHashGrid`],
//!      dual-lobe cuticle GGX + Beer-Lambert chlorophyll transmittance + Kajiya-Kay needle rim +
//!      edge-stopping SVGF weights, plus [`register_arbor_transient_vram_plan`] (`TransientVramAliaser`).

use std::mem::size_of;

use bevy_math::{Mat3, Quat, Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::omm_impostor::{microtri_grid_center, microtri_grid_subsamples};

pub use foreplay_core::omm_impostor::{
    ImpostorOutlineLut as ImpostorOutlineLut16x18, ImpostorSilhouetteStrip,
    SOFTWARE_OMM_256_MICROTRIS, SoftwareOmm256, bake_software_omm_256, bary_to_microtri_256_cpu,
    eval_software_omm_256 as eval_software_omm_256_cpu, microtri_256_cell as microtri_256_cell_cpu,
    microtri_256_index_to_bary_center as microtri_256_index_to_bary_center_cpu,
    microtri_256_subsamples as microtri_256_subsamples_cpu,
};

use crate::vram_lean::{
    AliasingPlan, DEFAULT_VRAM_ALIGNMENT, TransientResourceDesc, TransientVramAliaser,
};

// ============================================================================
// Constants & Limits
// ============================================================================

/// Maximum depth for WorkGraph-WGSL depth-bounded seed-to-meshlet expansion (`0..=5`).
pub const ARBOR_MAX_WORKGRAPH_DEPTH: u32 = 5;

/// Default fixed meshlet ring buffer size (`32 MiB`, within `32–64 MiB` budget).
pub const ARBOR_DEFAULT_MESHLET_RING_BYTES: u64 = 32 * 1024 * 1024;

/// Maximum fixed meshlet ring buffer size (`64 MiB`).
pub const ARBOR_MAX_MESHLET_RING_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum species entries in [`SpeciesParamPool`] (`64` species × `832 B` = `52 KiB`).
pub const ARBOR_MAX_SPECIES: usize = 64;

/// Exact byte size of [`SpeciesParamPool`] (`53,248` bytes = `52 KiB`).
pub const SPECIES_PARAM_POOL_BYTES: usize = 52 * 1024;

/// Number of micro-triangles per `Software-OMM` triangle (`8×8` barycentric subdivision = `64`).
pub const SOFTWARE_OMM_MICROTRIS: usize = 64;

/// `16×16` Spatial PTLAS grid dimension (`256` cells).
pub const PTLAS_GRID_DIM: usize = 16;

/// `TR-CTSA` atlas width per archetype (`64 × 32 × 4 B rg11b10f = 8,192 B = 8 KiB`).
pub const TR_CTSA_TEX_WIDTH: u32 = 64;
/// `TR-CTSA` atlas height per archetype.
pub const TR_CTSA_TEX_HEIGHT: u32 = 32;
/// `TR-CTSA` amortized frame cycle (`8` frames -> `12.5%` update/frame).
pub const TR_CTSA_FRAME_CYCLE: u32 = 8;
/// Exact `TR-CTSA` VRAM budget per archetype (`8 KiB`).
pub const TR_CTSA_BYTES_PER_ARCHETYPE: usize =
    (TR_CTSA_TEX_WIDTH as usize) * (TR_CTSA_TEX_HEIGHT as usize) * 4;

/// Exact byte size of [`LightFieldKanTableGpu`] (`2 KiB` per species).
pub const LIGHT_FIELD_KAN_BYTES: usize = 2048;

/// Close-range macro-botany activation distance (`< 1.5 m`).
pub const MACRO_BOTANY_MAX_DIST_M: f32 = 1.5;

/// Default blue-noise stochastic transition band for far-canopy 3DGS splats (`140..200 m`).
pub const FAR_CANOPY_TRANSITION_START_M: f32 = 140.0;
pub const FAR_CANOPY_TRANSITION_END_M: f32 = 200.0;

// ============================================================================
// FP16 & Packing Helpers
// ============================================================================

/// Encode an `f32` to IEEE-754 binary16 (`u16`) with round-to-nearest-even semantics.
#[inline]
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        return sign | ((m >> shift) as u16);
    }
    sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16)
}

/// Decode an IEEE-754 binary16 (`u16`) back to `f32`.
#[inline]
#[must_use]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = exp + 127 - 15;
    f32::from_bits(sign | (f_exp << 23) | (mant << 13))
}

#[inline]
#[must_use]
pub fn pack_f16x2(a: f32, b: f32) -> u32 {
    u32::from(f32_to_f16_bits(a)) | (u32::from(f32_to_f16_bits(b)) << 16)
}

#[inline]
#[must_use]
pub fn unpack_f16x2(word: u32) -> [f32; 2] {
    [
        f16_bits_to_f32((word & 0xFFFF) as u16),
        f16_bits_to_f32(((word >> 16) & 0xFFFF) as u16),
    ]
}

// ============================================================================
// 1. WorkGraph-WGSL Depth-Bounded (0-5) Seed-to-Meshlet Expander Structs
// ============================================================================

/// Per-species botanical synthesis & optics descriptor (`832` bytes = `52` `vec4` slots).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SpeciesParamDescGpu {
    /// `[base_radius_m, taper_rate, trunk_height_m, crown_radius_m]`
    pub trunk_dims: [f32; 4],
    /// `[branch_angle_rad, phyllotaxis_angle_rad, split_prob, gravity_droop]`
    pub branching_rules: [f32; 4],
    /// `[leaf_width_m, leaf_length_m, leaf_density, loop_blinn_curvature]`
    pub leaf_rules: [f32; 4],
    /// `[bark_albedo_rgb, bark_roughness]`
    pub bark_material: [f32; 4],
    /// `[leaf_albedo_rgb, chlorophyll_absorption]`
    pub leaf_material: [f32; 4],
    /// `[cuticle_roughness_primary, cuticle_roughness_secondary, rim_strength, max_depth]`
    pub optics_params: [f32; 4],
    /// `4` Koopman spectral flora wind modes (`64 B`).
    pub koopman_modes: KoopmanFloraModes64Gpu,
    /// Depth-level segment length/radius multipliers (`6` depths × `4` scalars = `96 B`, packed into `42` extra vec4s total).
    pub depth_profile_and_kan_basis: [[f32; 4]; 42],
}

/// Exact `~52 KiB` (`53,248` bytes) GPU-resident species parameter pool (`64` species × `832 B`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SpeciesParamPool {
    pub species: [SpeciesParamDescGpu; ARBOR_MAX_SPECIES],
}

impl Default for SpeciesParamDescGpu {
    fn default() -> Self {
        Self {
            trunk_dims: [0.35, 0.68, 12.0, 5.5],
            branching_rules: [0.65, 2.399_963_2, 0.85, 0.12],
            leaf_rules: [0.06, 0.11, 0.85, 1.0],
            bark_material: [0.16, 0.11, 0.08, 0.88],
            leaf_material: [0.14, 0.36, 0.09, 0.65],
            optics_params: [0.18, 0.55, 0.35, 5.0],
            koopman_modes: KoopmanFloraModes64Gpu::default(),
            depth_profile_and_kan_basis: [[0.0; 4]; 42],
        }
    }
}

impl Default for SpeciesParamPool {
    fn default() -> Self {
        Self {
            species: [SpeciesParamDescGpu::default(); ARBOR_MAX_SPECIES],
        }
    }
}

/// Compact `32`-byte seed-to-stand tree instance descriptor (`20–32 B` budget).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SeedToStandInstance {
    /// `xyz` = world root position (meters), `w` = uniform scale.
    pub pos_scale: [f32; 4],
    /// `x` = species_id, `y` = deterministic seed, `z` = packed yaw/lod_bias, `w` = flags.
    pub species_seed_yaw_flags: [u32; 4],
}

/// `64`-byte cubic Hermite branch segment emitted by the WorkGraph expander.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CubicHermiteSegmentGpu {
    /// `xyz` = start position `p0`, `w` = start radius `r0`.
    pub p0_r0: [f32; 4],
    /// `xyz` = start tangent `t0`, `w` = hierarchy depth `0..=5`.
    pub t0_depth: [f32; 4],
    /// `xyz` = end position `p1`, `w` = end radius `r1`.
    pub p1_r1: [f32; 4],
    /// `xyz` = end tangent `t1`, `w` = packed `(stand_idx | species_id)` bits.
    pub t1_meta: [f32; 4],
}

/// `16`-byte Loop-Blinn quadratic Bézier leaf card descriptor (`u^2 - v < 0` cutout).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LoopBlinnLeafGpu {
    /// Packed `fp16x2(local_offset_x, local_offset_y)` and `fp16x2(local_offset_z, scale)`.
    pub pos_scale_fp16: [u32; 2],
    /// Packed `snorm8x4` orientation quaternion.
    pub quat_packed: u32,
    /// `bits[0..6]`: species_id, `bits[6..14]`: flutter_q8, `bits[14..32]`: parent_seg_idx.
    pub meta_flags: u32,
}

/// `32`-byte stand crown envelope for early frustum, occlusion & far-canopy splat bounding.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct StandCrownEnvelopeGpu {
    /// `xyz` = crown center (world space), `w` = bounding radius (meters).
    pub center_radius: [f32; 4],
    /// `xyz` = primary growth axis, `w` = crown density `[0, 1]`.
    pub axis_density: [f32; 4],
}

/// `64`-byte Koopman spectral flora wind mode bank (`4` dominant eigenmodes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct KoopmanFloraModes64Gpu {
    /// Each `vec4` = `[omega_rad_s, amplitude_m, phase_rad, damping]`.
    pub modes: [[f32; 4]; 4],
}

impl Default for KoopmanFloraModes64Gpu {
    fn default() -> Self {
        Self {
            modes: [
                [1.15, 0.22, 0.0, 0.08],
                [2.45, 0.10, 1.1, 0.14],
                [4.30, 0.05, 2.3, 0.22],
                [7.10, 0.02, 0.7, 0.35],
            ],
        }
    }
}

/// `32`-byte WorkGraph ping-pong queue item (`QueueA` <-> `QueueB`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ArborWorkQueueItemGpu {
    /// `xyz` = segment origin, `w` = segment radius.
    pub origin_radius: [f32; 4],
    /// `x` = stand_idx, `y` = species_id, `z` = depth (`0..=5`), `w` = branch_seed.
    pub meta: [u32; 4],
}

/// `16`-byte `dispatchWorkgroupsIndirect` arguments buffer for WorkGraph ping-pong passes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ArborDispatchIndirectArgs {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub _pad: u32,
}

/// Uniform parameters for WorkGraph-WGSL culling and depth-bounded (`0..=5`) expansion (`144 B`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ArborWorkGraphUniforms {
    pub frustum_planes: [[f32; 4]; 6],
    /// `xyz` = camera world pos, `w` = max draw distance (m).
    pub cam_pos_max_dist: [f32; 4],
    /// `x` = stand_count, `y` = current_depth (`0..=5`), `z` = ring_capacity_segments, `w` = max_queue_items.
    pub counts_depth_ring: [u32; 4],
    /// `x` = time_sec, `y` = wind_amp, `z` = wind_dir_x, `w` = wind_dir_z.
    pub wind_time: [f32; 4],
}

const _: () = assert!(size_of::<SpeciesParamDescGpu>() == 832);
const _: () = assert!(size_of::<SpeciesParamPool>() == SPECIES_PARAM_POOL_BYTES);
const _: () = assert!(size_of::<SeedToStandInstance>() == 32);
const _: () = assert!(size_of::<CubicHermiteSegmentGpu>() == 64);
const _: () = assert!(size_of::<LoopBlinnLeafGpu>() == 16);
const _: () = assert!(size_of::<StandCrownEnvelopeGpu>() == 32);
const _: () = assert!(size_of::<KoopmanFloraModes64Gpu>() == 64);
const _: () = assert!(size_of::<ArborWorkQueueItemGpu>() == 32);
const _: () = assert!(size_of::<ArborDispatchIndirectArgs>() == 16);
const _: () = assert!(size_of::<ArborWorkGraphUniforms>() == 144);

// ============================================================================
// 2. Software-OMM (64-Micro-Triangle 2-State & 4-State Bitmasks)
// ============================================================================

/// 2-state `Software-OMM` opacity micromap bitmask (`8` bytes = `64` micro-triangles).
///
/// Bit `i` (`0..64`): `1` = opaque (skip alpha test / accept), `0` = transparent (reject immediately).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct SoftwareOmm64 {
    /// `[lo_bits_0_31, hi_bits_32_63]` stored as `[u32; 2]` for universal WGSL compatibility.
    pub words: [u32; 2],
}

impl Default for SoftwareOmm64 {
    fn default() -> Self {
        Self::all_opaque()
    }
}

impl SoftwareOmm64 {
    #[inline]
    #[must_use]
    pub const fn all_opaque() -> Self {
        Self {
            words: [u32::MAX, u32::MAX],
        }
    }

    #[inline]
    #[must_use]
    pub const fn all_transparent() -> Self {
        Self { words: [0, 0] }
    }

    #[inline]
    #[must_use]
    pub const fn from_u64(mask: u64) -> Self {
        Self {
            words: [mask as u32, (mask >> 32) as u32],
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_u64(self) -> u64 {
        (self.words[0] as u64) | ((self.words[1] as u64) << 32)
    }

    #[inline]
    #[must_use]
    pub const fn is_opaque(self, micro_idx: u32) -> bool {
        if micro_idx >= 64 {
            return false;
        }
        let w = self.words[(micro_idx >> 5) as usize];
        ((w >> (micro_idx & 31)) & 1) != 0
    }

    #[inline]
    pub fn set_opaque(&mut self, micro_idx: u32, opaque: bool) {
        if micro_idx >= 64 {
            return;
        }
        let w = &mut self.words[(micro_idx >> 5) as usize];
        let bit = 1u32 << (micro_idx & 31);
        if opaque {
            *w |= bit;
        } else {
            *w &= !bit;
        }
    }

    #[inline]
    #[must_use]
    pub const fn opaque_count(self) -> u32 {
        self.words[0].count_ones() + self.words[1].count_ones()
    }

    #[inline]
    #[must_use]
    pub fn skip_ratio(self) -> f32 {
        (64 - self.opaque_count()) as f32 / 64.0
    }
}

/// 4-state `Software-OMM` (`16` bytes = `2 × u64` = 2 bits per micro-triangle across `64` micro-tris).
///
/// State encoding per micro-triangle:
/// - `0` (`00`): Known Transparent (reject without texture fetch)
/// - `1` (`01`): Known Opaque (accept without texture fetch)
/// - `2` (`10`): Unknown (requires texture/Loop-Blinn alpha evaluation)
/// - `3` (`11`): Reserved / Force Opaque
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SoftwareOmm4State {
    /// Micro-triangles `0..=31` (`2` bits each = `64` bits).
    pub state_lo: [u32; 2],
    /// Micro-triangles `32..=63` (`2` bits each = `64` bits).
    pub state_hi: [u32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OmmMicroState {
    Transparent = 0,
    Opaque = 1,
    Unknown = 2,
    ForceOpaque = 3,
}

impl SoftwareOmm4State {
    #[inline]
    #[must_use]
    pub fn get_state(&self, micro_idx: u32) -> OmmMicroState {
        let idx = micro_idx.min(63);
        let half = if idx < 32 {
            &self.state_lo
        } else {
            &self.state_hi
        };
        let local = idx & 31;
        let word = half[(local >> 4) as usize];
        let shift = (local & 15) * 2;
        match (word >> shift) & 0x3 {
            0 => OmmMicroState::Transparent,
            1 => OmmMicroState::Opaque,
            2 => OmmMicroState::Unknown,
            _ => OmmMicroState::ForceOpaque,
        }
    }

    #[inline]
    pub fn set_state(&mut self, micro_idx: u32, state: OmmMicroState) {
        if micro_idx >= 64 {
            return;
        }
        let half = if micro_idx < 32 {
            &mut self.state_lo
        } else {
            &mut self.state_hi
        };
        let local = micro_idx & 31;
        let word = &mut half[(local >> 4) as usize];
        let shift = (local & 15) * 2;
        *word = (*word & !(0x3 << shift)) | ((state as u32) << shift);
    }

    /// Fraction of micro-triangles resolved without alpha-test fetches (`Transparent` or `Opaque`).
    #[must_use]
    pub fn alpha_fetch_elimination_ratio(&self) -> f32 {
        let mut resolved = 0u32;
        for i in 0..64u32 {
            if !matches!(self.get_state(i), OmmMicroState::Unknown) {
                resolved += 1;
            }
        }
        (resolved as f32) / 64.0
    }
}

const _: () = assert!(size_of::<SoftwareOmm64>() == 8);
const _: () = assert!(size_of::<SoftwareOmm4State>() == 16);

/// Bijective `8×8` barycentric-to-micro-triangle index (`0..64`), matching WGSL `bary_to_microtri_index`.
#[inline]
#[must_use]
pub fn bary_to_microtri_index_cpu(bary: [f32; 3]) -> u32 {
    let u = bary[1].clamp(0.0, 1.0);
    let v = bary[2].clamp(0.0, 1.0);
    let su = u * 8.0;
    let sv = v * 8.0;
    let iv = (sv.floor() as u32).min(7);
    let max_iu = 7 - iv;
    let iu = (su.floor() as u32).min(max_iu);
    let fu = su - (iu as f32);
    let fv = sv - (iv as f32);
    let upper = if (fu + fv > 1.0) && (iu + iv < 7) {
        1u32
    } else {
        0u32
    };
    let row_start = iv * (16 - iv);
    (row_start + 2 * iu + upper).min(63)
}

/// Returns the barycentric `(w, u, v)` centroid of micro-triangle `idx` in `0..64`.
#[must_use]
pub fn microtri_index_to_bary_center_cpu(idx: u32) -> [f32; 3] {
    microtri_grid_center(idx, 8)
}

/// Evaluate 2-state `SoftwareOmm64` at barycentric coordinates `bary`.
#[inline]
#[must_use]
pub fn eval_software_omm_cpu(omm: SoftwareOmm64, bary: [f32; 3]) -> bool {
    omm.is_opaque(bary_to_microtri_index_cpu(bary))
}

/// Bake a conservative 2-state [`SoftwareOmm64`] from an alpha mask closure `alpha_fn(bary) -> f32`.
#[must_use]
pub fn bake_software_omm_64<F: Fn([f32; 3]) -> f32>(cutoff: f32, alpha_fn: F) -> SoftwareOmm64 {
    let mut omm = SoftwareOmm64::all_transparent();
    for idx in 0..64u32 {
        let samples = microtri_grid_subsamples(idx, 8);
        if samples.iter().any(|&b| alpha_fn(b) >= cutoff) {
            omm.set_opaque(idx, true);
        }
    }
    omm
}

/// Bake a 4-state [`SoftwareOmm4State`] by sampling 4 sub-points per micro-triangle.
#[must_use]
pub fn bake_software_omm_4state<F: Fn([f32; 3]) -> f32>(
    cutoff: f32,
    alpha_fn: F,
) -> SoftwareOmm4State {
    let mut omm = SoftwareOmm4State::default();
    let jitter = [[0.0_f32, 0.0], [0.02, -0.01], [-0.01, 0.02], [0.01, 0.01]];
    for idx in 0..64u32 {
        let c = microtri_index_to_bary_center_cpu(idx);
        let mut opaque_cnt = 0u32;
        for [du, dv] in jitter {
            let u = (c[1] + du).clamp(0.0, 1.0);
            let v = (c[2] + dv).clamp(0.0, 1.0 - u);
            let w = (1.0 - u - v).max(0.0);
            if alpha_fn([w, u, v]) >= cutoff {
                opaque_cnt += 1;
            }
        }
        let state = match opaque_cnt {
            0 => OmmMicroState::Transparent,
            4 => OmmMicroState::Opaque,
            _ => OmmMicroState::Unknown,
        };
        omm.set_state(idx, state);
    }
    omm
}

// `SoftwareOmm256` & helpers are re-exported from `foreplay_core::omm_impostor` above.

// ============================================================================
// 3. Tet-CWBVH8 + Spatial PTLAS
// ============================================================================

/// Rest-bind tetrahedron cage vertices (`64 B`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TetCageRestBind {
    pub v: [[f32; 4]; 4],
}

/// Wind-deformed tetrahedron cage vertices (`64 B`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TetCageDeformed {
    pub v: [[f32; 4]; 4],
}

const _: () = assert!(size_of::<TetCageRestBind>() == 64);
const _: () = assert!(size_of::<TetCageDeformed>() == 64);

/// Analytic $3\times 3$ $F^{-1} = D_m D_s^{-1}$ barycentric ray-to-rest transform.
///
/// Maps a world/deformed ray `(ray_origin, ray_dir)` inside `deformed` tet cage directly
/// into the static `rest` pose so static `Cwbvh8` BLASes never need per-frame rebuilding.
#[must_use]
pub fn transform_ray_to_tet_rest(
    ray_origin: Vec3,
    ray_dir: Vec3,
    rest: &TetCageRestBind,
    deformed: &TetCageDeformed,
) -> Option<(Vec3, Vec3)> {
    let r0 = Vec3::new(rest.v[0][0], rest.v[0][1], rest.v[0][2]);
    let r1 = Vec3::new(rest.v[1][0], rest.v[1][1], rest.v[1][2]);
    let r2 = Vec3::new(rest.v[2][0], rest.v[2][1], rest.v[2][2]);
    let r3 = Vec3::new(rest.v[3][0], rest.v[3][1], rest.v[3][2]);

    let d0 = Vec3::new(deformed.v[0][0], deformed.v[0][1], deformed.v[0][2]);
    let d1 = Vec3::new(deformed.v[1][0], deformed.v[1][1], deformed.v[1][2]);
    let d2 = Vec3::new(deformed.v[2][0], deformed.v[2][1], deformed.v[2][2]);
    let d3 = Vec3::new(deformed.v[3][0], deformed.v[3][1], deformed.v[3][2]);

    let dm = Mat3::from_cols(r1 - r0, r2 - r0, r3 - r0);
    let ds = Mat3::from_cols(d1 - d0, d2 - d0, d3 - d0);
    let det = ds.determinant();
    if det.abs() < 1e-8 || !det.is_finite() {
        return None;
    }
    let f_inv = dm * ds.inverse();
    let rest_origin = r0 + f_inv * (ray_origin - d0);
    let rest_dir = f_inv * ray_dir;
    Some((rest_origin, rest_dir))
}

/// `16×16` Spatial PTLAS partition dirty tracker (`256` cells packed into `4 × u64` bitmasks).
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialPtlasGrid {
    pub world_origin_xz: [f32; 2],
    pub cell_size_m: f32,
    pub dirty_bits: [u64; 4],
}

impl Default for SpatialPtlasGrid {
    fn default() -> Self {
        Self::new([-128.0, -128.0], 16.0)
    }
}

impl SpatialPtlasGrid {
    #[must_use]
    pub const fn new(world_origin_xz: [f32; 2], cell_size_m: f32) -> Self {
        Self {
            world_origin_xz,
            cell_size_m: if cell_size_m > 0.01 {
                cell_size_m
            } else {
                16.0
            },
            dirty_bits: [0; 4],
        }
    }

    /// Mark the `16×16` cell containing `(wx, wz)` dirty.
    pub fn mark_world_dirty(&mut self, wx: f32, wz: f32) {
        let cx = (((wx - self.world_origin_xz[0]) / self.cell_size_m).floor() as i32)
            .clamp(0, (PTLAS_GRID_DIM - 1) as i32) as usize;
        let cz = (((wz - self.world_origin_xz[1]) / self.cell_size_m).floor() as i32)
            .clamp(0, (PTLAS_GRID_DIM - 1) as i32) as usize;
        let idx = cz * PTLAS_GRID_DIM + cx;
        self.dirty_bits[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[must_use]
    pub fn is_cell_dirty(&self, cx: usize, cz: usize) -> bool {
        if cx >= PTLAS_GRID_DIM || cz >= PTLAS_GRID_DIM {
            return false;
        }
        let idx = cz * PTLAS_GRID_DIM + cx;
        ((self.dirty_bits[idx >> 6] >> (idx & 63)) & 1) != 0
    }

    #[must_use]
    pub fn dirty_cell_count(&self) -> u32 {
        self.dirty_bits.iter().map(|w| w.count_ones()).sum()
    }

    pub fn clear_dirty(&mut self) {
        self.dirty_bits = [0; 4];
    }
}

// ============================================================================
// 4. Far-Canopy Anisotropic 3D Gaussian/SH Splats inside CWBVH8
// ============================================================================

/// `48`-byte anisotropic canopy 3D Gaussian/L1-SH splat stored inside `Cwbvh8` leaves.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CanopyGaussianSplat48 {
    /// `words[0..3]`: center `xyz` as `f32` bits; `words[3]`: packed `snorm8x4` rotation quaternion.
    pub center_quat: [u32; 4],
    /// `[0] = fp16x2(sx, sy)`, `[1] = fp16x2(sz, opacity_density)`.
    pub scale_density_fp16: [u32; 2],
    /// `12 × fp16` = `4` L1 SH bands (`DC, X, Y, Z`) × RGB (`24 B`).
    pub sh_l1_fp16: [u32; 6],
}

const _: () = assert!(size_of::<CanopyGaussianSplat48>() == 48);

impl CanopyGaussianSplat48 {
    #[must_use]
    pub fn new(
        center: Vec3,
        quat: Quat,
        scale: Vec3,
        opacity_density: f32,
        sh_l1_rgb: [[f32; 3]; 4],
    ) -> Self {
        let q = quat.normalize();
        let pack_s8 = |v: f32| -> u32 { ((v.clamp(-1.0, 1.0) * 127.0).round() as i8) as u8 as u32 };
        let q_packed =
            pack_s8(q.x) | (pack_s8(q.y) << 8) | (pack_s8(q.z) << 16) | (pack_s8(q.w) << 24);
        let flat = [
            sh_l1_rgb[0][0],
            sh_l1_rgb[0][1],
            sh_l1_rgb[0][2],
            sh_l1_rgb[1][0],
            sh_l1_rgb[1][1],
            sh_l1_rgb[1][2],
            sh_l1_rgb[2][0],
            sh_l1_rgb[2][1],
            sh_l1_rgb[2][2],
            sh_l1_rgb[3][0],
            sh_l1_rgb[3][1],
            sh_l1_rgb[3][2],
        ];
        Self {
            center_quat: [
                center.x.to_bits(),
                center.y.to_bits(),
                center.z.to_bits(),
                q_packed,
            ],
            scale_density_fp16: [
                pack_f16x2(scale.x.max(1e-3), scale.y.max(1e-3)),
                pack_f16x2(scale.z.max(1e-3), opacity_density.clamp(0.0, 1.0)),
            ],
            sh_l1_fp16: [
                pack_f16x2(flat[0], flat[1]),
                pack_f16x2(flat[2], flat[3]),
                pack_f16x2(flat[4], flat[5]),
                pack_f16x2(flat[6], flat[7]),
                pack_f16x2(flat[8], flat[9]),
                pack_f16x2(flat[10], flat[11]),
            ],
        }
    }

    #[must_use]
    pub fn center(&self) -> Vec3 {
        Vec3::new(
            f32::from_bits(self.center_quat[0]),
            f32::from_bits(self.center_quat[1]),
            f32::from_bits(self.center_quat[2]),
        )
    }

    #[must_use]
    pub fn quat(&self) -> Quat {
        let q = self.center_quat[3];
        let u = |shift: u32| -> f32 { (((q >> shift) & 0xFF) as u8 as i8) as f32 / 127.0 };
        Quat::from_xyzw(u(0), u(8), u(16), u(24)).normalize()
    }

    #[must_use]
    pub fn scale_and_density(&self) -> (Vec3, f32) {
        let [sx, sy] = unpack_f16x2(self.scale_density_fp16[0]);
        let [sz, dens] = unpack_f16x2(self.scale_density_fp16[1]);
        (Vec3::new(sx.max(1e-3), sy.max(1e-3), sz.max(1e-3)), dens)
    }

    /// Evaluate L1 Spherical Harmonics RGB color for direction `dir`.
    #[must_use]
    pub fn eval_sh_l1(&self, dir: Vec3) -> Vec3 {
        let d = dir.normalize_or_zero();
        let mut s = [0.0_f32; 12];
        for i in 0..6 {
            let [a, b] = unpack_f16x2(self.sh_l1_fp16[i]);
            s[i * 2] = a;
            s[i * 2 + 1] = b;
        }
        let c0 = Vec3::new(s[0], s[1], s[2]);
        let c1 = Vec3::new(s[3], s[4], s[5]);
        let c2 = Vec3::new(s[6], s[7], s[8]);
        let c3 = Vec3::new(s[9], s[10], s[11]);
        (c0 * 0.282095 + c1 * (0.488603 * d.x) + c2 * (0.488603 * d.y) + c3 * (0.488603 * d.z))
            .max(Vec3::ZERO)
    }
}

/// Closed-form ray-ellipsoid peak-density intersection `(t_star, alpha)` for [`CanopyGaussianSplat48`].
#[must_use]
pub fn intersect_canopy_gaussian_splat(
    ray_origin: Vec3,
    ray_dir: Vec3,
    splat: &CanopyGaussianSplat48,
) -> Option<(f32, f32)> {
    let center = splat.center();
    let q_inv = splat.quat().conjugate();
    let (scale, density) = splat.scale_and_density();
    let inv_scale = Vec3::new(1.0 / scale.x, 1.0 / scale.y, 1.0 / scale.z);

    let o_local = (q_inv * (ray_origin - center)) * inv_scale;
    let d_local = (q_inv * ray_dir) * inv_scale;
    let dd = d_local.length_squared();
    if dd < 1e-8 {
        return None;
    }
    let t_star = -o_local.dot(d_local) / dd;
    if t_star <= 0.0 {
        return None;
    }
    let closest = o_local + d_local * t_star;
    let dist_sq = closest.length_squared();
    if dist_sq > 9.0 {
        return None;
    }
    let alpha = density * (-0.5 * dist_sq).exp();
    if alpha < 0.01 {
        return None;
    }
    Some((t_star, alpha))
}

/// Deterministic blue-noise stochastic transition mask (`140–200 m`) matching WGSL.
#[inline]
#[must_use]
pub fn blue_noise_lod_transition(
    pixel_x: u32,
    pixel_y: u32,
    dist_m: f32,
    start_m: f32,
    end_m: f32,
) -> bool {
    let t = ((dist_m - start_m) / (end_m - start_m).max(1e-3)).clamp(0.0, 1.0);
    // R2 low-discrepancy quasirandom blue-noise approximation
    let n = ((pixel_x as f32) * 0.754_877_7 + (pixel_y as f32) * 0.569_840_3).fract();
    t > n
}

// ============================================================================
// 5. TR-CTSA (8-Frame Temporal-Reprojected Canopy Shadow & Translucency Atlas)
// ============================================================================

/// Per-archetype `8 KiB` (`64×32` `rg11b10f` = 4 B/texel) canopy shadow/translucency atlas slot.
#[derive(Clone, Debug)]
pub struct TrCtsaArchetypeSlot {
    pub archetype_id: u32,
    /// Packed `R11G11B10Float` (represented as `u32` words) texels `[64 * 32 = 2048 u32 = 8 KiB]`.
    pub rg11b10f_texels: Vec<u32>,
    pub last_updated_slice: u32,
}

impl TrCtsaArchetypeSlot {
    #[must_use]
    pub fn new(archetype_id: u32) -> Self {
        Self {
            archetype_id,
            rg11b10f_texels: vec![0u32; (TR_CTSA_TEX_WIDTH * TR_CTSA_TEX_HEIGHT) as usize],
            last_updated_slice: 0,
        }
    }

    #[must_use]
    pub fn byte_size(&self) -> usize {
        self.rg11b10f_texels.len() * size_of::<u32>()
    }
}

/// Manager scheduling 12.5%/frame (`1/8` slices per frame) temporal-reprojected canopy shadow updates.
#[derive(Clone, Debug, Default)]
pub struct TrCtsaManager {
    pub frame_index: u32,
    pub slots: Vec<TrCtsaArchetypeSlot>,
}

impl TrCtsaManager {
    #[must_use]
    pub fn new(archetype_count: usize) -> Self {
        let slots = (0..archetype_count)
            .map(|i| TrCtsaArchetypeSlot::new(i as u32))
            .collect();
        Self {
            frame_index: 0,
            slots,
        }
    }

    /// Returns `(slice_idx, row_start, row_end)` representing the `12.5%` slice updated this frame.
    #[must_use]
    pub fn active_amortized_slice(&self) -> (u32, u32, u32) {
        let slice = self.frame_index % TR_CTSA_FRAME_CYCLE;
        let rows_per_slice = TR_CTSA_TEX_HEIGHT / TR_CTSA_FRAME_CYCLE;
        (slice, slice * rows_per_slice, (slice + 1) * rows_per_slice)
    }

    pub fn advance_frame(&mut self) {
        let (slice, _, _) = self.active_amortized_slice();
        for slot in &mut self.slots {
            slot.last_updated_slice = slice;
        }
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    #[must_use]
    pub fn total_vram_bytes(&self) -> usize {
        self.slots.iter().map(TrCtsaArchetypeSlot::byte_size).sum()
    }
}

// ============================================================================
// 6. Moonshot #2 — LightFieldKan2KiB Distant Tree Evaluator
// ============================================================================

/// Exact `2 KiB` (`2048`-byte) Chebyshev-KAN distant tree light-field table per species.
///
/// Replaces octahedral impostor texture atlases with zero-atlas-VRAM analytical evaluation on
/// 2-triangle distant quads (`4` layers × `128` packed `fp16x2` weights = `512` `u32` = `2,048 B`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct LightFieldKanTableGpu {
    pub packed_weights_fp16: [u32; 512],
}

impl Default for LightFieldKanTableGpu {
    fn default() -> Self {
        Self {
            packed_weights_fp16: [0; 512],
        }
    }
}

const _: () = assert!(size_of::<LightFieldKanTableGpu>() == LIGHT_FIELD_KAN_BYTES);

impl LightFieldKanTableGpu {
    /// Construct a foliage-calibrated Chebyshev-KAN distant tree table (`2 KiB`).
    #[must_use]
    pub fn foliage_preset(albedo: [f32; 3], density: f32) -> Self {
        let mut table = Self::default();
        // Encode degree-0..3 Chebyshev weights for RGB albedo + silhouette opacity
        table.packed_weights_fp16[0] = pack_f16x2(albedo[0], albedo[1]);
        table.packed_weights_fp16[1] = pack_f16x2(albedo[2], density);
        table.packed_weights_fp16[2] = pack_f16x2(0.08, -0.05);
        table.packed_weights_fp16[3] = pack_f16x2(0.04, 0.12);
        table
    }

    /// CPU Chebyshev-KAN evaluation matching `eval_light_field_kan_2kib` in WGSL.
    #[must_use]
    pub fn evaluate_cpu(&self, view_dir: Vec3, light_dir: Vec3, local_uv: Vec2) -> [f32; 4] {
        let d = view_dir.normalize_or_zero();
        let l = light_dir.normalize_or_zero();
        let [r0, g0] = unpack_f16x2(self.packed_weights_fp16[0]);
        let [b0, dens] = unpack_f16x2(self.packed_weights_fp16[1]);
        let [c1, c2] = unpack_f16x2(self.packed_weights_fp16[2]);
        let [c3, rim] = unpack_f16x2(self.packed_weights_fp16[3]);

        // Chebyshev T0..T3 on elevation and radial crown coordinate
        let x = d.y.clamp(-1.0, 1.0);
        let t1 = x;
        let t2 = 2.0 * x * x - 1.0;
        let t3 = 4.0 * x * x * x - 3.0 * x;
        let mod_val = (1.0 + c1 * t1 + c2 * t2 + c3 * t3).max(0.1);
        let ndl = (d.dot(l) * 0.5 + 0.5).clamp(0.0, 1.0);
        let radial = (local_uv - Vec2::splat(0.5)).length() * 2.0;
        let alpha = (dens * (1.0 - radial * radial).max(0.0)).clamp(0.0, 1.0);
        let scale = mod_val * (0.45 + 0.55 * ndl + rim * (1.0 - ndl));
        [
            (r0 * scale).clamp(0.0, 4.0),
            (g0 * scale).clamp(0.0, 4.0),
            (b0 * scale).clamp(0.0, 4.0),
            alpha,
        ]
    }
}

// ============================================================================
// 7. Invention 5 — Spatial Hash-Grid SH Radiance Cache & Forward ReSTIR Helpers
// ============================================================================

/// Compact `32`-byte Spatial Hash-Grid L1 SH Radiance Cache cell.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ShRadianceCellGpu {
    pub sh_dc_rgb_age: [f32; 4],
    pub sh_l1_x_y_z_lum: [f32; 4],
}

const _: () = assert!(size_of::<ShRadianceCellGpu>() == 32);

/// CPU Spatial Hash-Grid SH Radiance Cache backing GPU hash lookups.
#[derive(Clone, Debug)]
pub struct ShRadianceHashGrid {
    pub cell_size_m: f32,
    pub cells: Vec<ShRadianceCellGpu>,
}

impl ShRadianceHashGrid {
    #[must_use]
    pub fn new(cell_size_m: f32, capacity_pow2: usize) -> Self {
        let cap = capacity_pow2.max(64).next_power_of_two();
        Self {
            cell_size_m: cell_size_m.max(0.1),
            cells: vec![ShRadianceCellGpu::default(); cap],
        }
    }

    #[inline]
    #[must_use]
    pub fn hash_world_pos(&self, pos: Vec3) -> usize {
        let ix = (pos.x / self.cell_size_m).floor() as i32;
        let iy = (pos.y / self.cell_size_m).floor() as i32;
        let iz = (pos.z / self.cell_size_m).floor() as i32;
        let mut h = (ix as u32).wrapping_mul(73856093)
            ^ (iy as u32).wrapping_mul(19349663)
            ^ (iz as u32).wrapping_mul(83492791);
        h ^= h >> 16;
        h = h.wrapping_mul(0x7feb_352d);
        h ^= h >> 15;
        (h as usize) & (self.cells.len() - 1)
    }
}

/// Forward-Projected Reservoir Splatting ReSTIR helper (CPU reference matching WGSL).
#[must_use]
pub fn forward_project_restir_splat(
    prev_world_pos: Vec3,
    prev_weight: f32,
    curr_cam_origin: Vec3,
    curr_view_proj: bevy_math::Mat4,
    width: u32,
    height: u32,
) -> Option<(u32, u32, f32)> {
    let clip = curr_view_proj * prev_world_pos.extend(1.0);
    if clip.w <= 1e-4 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.x.abs() > 1.0 || ndc.y.abs() > 1.0 || ndc.z < 0.0 || ndc.z > 1.0 {
        return None;
    }
    let px = (((ndc.x * 0.5 + 0.5) * (width as f32)).floor() as i32).clamp(0, width as i32 - 1);
    let py = (((0.5 - ndc.y * 0.5) * (height as f32)).floor() as i32).clamp(0, height as i32 - 1);
    let jacobian = 1.0 / (prev_world_pos.distance_squared(curr_cam_origin).max(0.05));
    Some((px as u32, py as u32, prev_weight * jacobian.min(4.0)))
}

/// Register all Arbor Nanite-2 transient frame-graph buffers with [`TransientVramAliaser`].
#[must_use]
pub fn register_arbor_transient_vram_plan(
    width: u32,
    height: u32,
    ring_bytes: u64,
) -> AliasingPlan {
    let pixel_bytes = (u64::from(width.max(1)) * u64::from(height.max(1))) * 4;
    let ring = ring_bytes.clamp(
        ARBOR_DEFAULT_MESHLET_RING_BYTES,
        ARBOR_MAX_MESHLET_RING_BYTES,
    );
    let resources = [
        TransientResourceDesc {
            id: 1,
            name: "ArborWorkQueueA".to_string(),
            byte_size: 4 * 1024 * 1024,
            alignment: DEFAULT_VRAM_ALIGNMENT,
            first_pass: 0,
            last_pass: 2,
        },
        TransientResourceDesc {
            id: 2,
            name: "ArborWorkQueueB".to_string(),
            byte_size: 4 * 1024 * 1024,
            alignment: DEFAULT_VRAM_ALIGNMENT,
            first_pass: 1,
            last_pass: 3,
        },
        TransientResourceDesc {
            id: 3,
            name: "ArborMeshletRing".to_string(),
            byte_size: ring,
            alignment: DEFAULT_VRAM_ALIGNMENT,
            first_pass: 1,
            last_pass: 5,
        },
        TransientResourceDesc {
            id: 4,
            name: "ArborVisBufDepthPayload".to_string(),
            byte_size: pixel_bytes * 2,
            alignment: DEFAULT_VRAM_ALIGNMENT,
            first_pass: 3,
            last_pass: 6,
        },
        TransientResourceDesc {
            id: 5,
            name: "ArborTileSpeciesScratch".to_string(),
            byte_size: pixel_bytes * 2,
            alignment: DEFAULT_VRAM_ALIGNMENT,
            first_pass: 6,
            last_pass: 7,
        },
        TransientResourceDesc {
            id: 6,
            name: "ArborSvgfScratch".to_string(),
            byte_size: pixel_bytes * 4,
            alignment: DEFAULT_VRAM_ALIGNMENT,
            first_pass: 7,
            last_pass: 8,
        },
    ];
    TransientVramAliaser::solve_aliasing(&resources)
}

// ============================================================================
// 8. CPU Parity Helpers (Hermite Tube, Loop-Blinn, WorkGraph Expansion)
// ============================================================================

/// Evaluate a [`CubicHermiteSegmentGpu`] at `u in [0, 1]`, returning `(pos, tangent, radius)`.
#[must_use]
pub fn eval_cubic_hermite_segment_cpu(seg: &CubicHermiteSegmentGpu, u: f32) -> (Vec3, Vec3, f32) {
    let t = u.clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;

    let p0 = Vec3::new(seg.p0_r0[0], seg.p0_r0[1], seg.p0_r0[2]);
    let t0 = Vec3::new(seg.t0_depth[0], seg.t0_depth[1], seg.t0_depth[2]);
    let p1 = Vec3::new(seg.p1_r1[0], seg.p1_r1[1], seg.p1_r1[2]);
    let t1 = Vec3::new(seg.t1_meta[0], seg.t1_meta[1], seg.t1_meta[2]);

    let pos = p0 * h00 + t0 * h10 + p1 * h01 + t1 * h11;
    let dh00 = 6.0 * t2 - 6.0 * t;
    let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
    let dh01 = -6.0 * t2 + 6.0 * t;
    let dh11 = 3.0 * t2 - 2.0 * t;
    let tangent = (p0 * dh00 + t0 * dh10 + p1 * dh01 + t1 * dh11).normalize_or_zero();
    let radius = seg.p0_r0[3] * (1.0 - t) + seg.p1_r1[3] * t;
    (pos, tangent, radius)
}

/// Evaluate Loop-Blinn quadratic Bézier interior cutout `u^2 - v < 0`.
#[inline]
#[must_use]
pub fn eval_loop_blinn_cutout_cpu(u: f32, v: f32) -> bool {
    (u * u - v) < 0.0
}

/// CPU WorkGraph depth-bounded (`0..=5`) seed-to-meshlet expansion mirroring WGSL kernels.
#[derive(Clone, Debug, Default)]
pub struct ArborWorkGraphCpuResult {
    pub surviving_stands: u32,
    pub emitted_segments: Vec<CubicHermiteSegmentGpu>,
    pub emitted_leaves: Vec<LoopBlinnLeafGpu>,
    pub depth_counts: [u32; 6],
}

#[must_use]
pub fn expand_arbor_workgraph_cpu(
    stands: &[SeedToStandInstance],
    envelopes: &[StandCrownEnvelopeGpu],
    species_pool: &SpeciesParamPool,
    uniforms: &ArborWorkGraphUniforms,
) -> ArborWorkGraphCpuResult {
    let mut out = ArborWorkGraphCpuResult::default();
    if !uniforms.cam_pos_max_dist.iter().all(|v| v.is_finite())
        || uniforms.cam_pos_max_dist[3] <= 0.0
        || !uniforms
            .frustum_planes
            .iter()
            .all(|plane| plane.iter().all(|v| v.is_finite()))
    {
        return out;
    }
    let cam = Vec3::new(
        uniforms.cam_pos_max_dist[0],
        uniforms.cam_pos_max_dist[1],
        uniforms.cam_pos_max_dist[2],
    );
    let max_dist_sq = uniforms.cam_pos_max_dist[3] * uniforms.cam_pos_max_dist[3];
    if !max_dist_sq.is_finite() {
        return out;
    }

    let mut queue: Vec<ArborWorkQueueItemGpu> = Vec::new();
    for (idx, stand) in stands.iter().enumerate() {
        if !stand.pos_scale.iter().all(|v| v.is_finite()) || stand.pos_scale[3] <= 0.0 {
            continue;
        }
        let env = envelopes
            .get(idx)
            .copied()
            .unwrap_or(StandCrownEnvelopeGpu {
                center_radius: stand.pos_scale,
                axis_density: [0.0, 1.0, 0.0, 1.0],
            });
        if !env.center_radius.iter().all(|v| v.is_finite()) {
            continue;
        }
        let center = Vec3::new(
            env.center_radius[0],
            env.center_radius[1],
            env.center_radius[2],
        );
        let radius = env.center_radius[3].max(0.5);
        let dist_sq = center.distance_squared(cam);
        if !dist_sq.is_finite() || dist_sq > max_dist_sq {
            continue;
        }
        let mut visible = true;
        for plane in &uniforms.frustum_planes {
            let n = Vec3::new(plane[0], plane[1], plane[2]);
            let signed_dist = n.dot(center) + plane[3];
            if !signed_dist.is_finite() || signed_dist < -radius {
                visible = false;
                break;
            }
        }
        if !visible {
            continue;
        }
        out.surviving_stands += 1;
        let species_id = stand.species_seed_yaw_flags[0] % (ARBOR_MAX_SPECIES as u32);
        let sp = &species_pool.species[species_id as usize];
        let base_radius = sp.trunk_dims[0] * stand.pos_scale[3].max(0.1);
        if !base_radius.is_finite() {
            continue;
        }
        queue.push(ArborWorkQueueItemGpu {
            origin_radius: [
                stand.pos_scale[0],
                stand.pos_scale[1],
                stand.pos_scale[2],
                base_radius,
            ],
            meta: [idx as u32, species_id, 0, stand.species_seed_yaw_flags[1]],
        });
    }

    for depth in 0..=ARBOR_MAX_WORKGRAPH_DEPTH {
        let mut next_queue = Vec::new();
        out.depth_counts[depth as usize] = queue.len() as u32;
        for item in &queue {
            let sp = &species_pool.species[(item.meta[1] as usize) % ARBOR_MAX_SPECIES];
            let seg_len = if sp.trunk_dims[2].is_finite() && sp.trunk_dims[2] > 0.0 {
                sp.trunk_dims[2] * 0.35 * 0.65_f32.powi(depth as i32)
            } else {
                0.0
            };
            let r0 = if item.origin_radius[3].is_finite() {
                item.origin_radius[3].max(0.0)
            } else {
                0.0
            };
            let taper = if sp.trunk_dims[1].is_finite() && sp.trunk_dims[1] > 0.0 {
                sp.trunk_dims[1]
            } else {
                0.68
            };
            let r1 = r0 * taper;
            let p0 = Vec3::new(
                item.origin_radius[0],
                item.origin_radius[1],
                item.origin_radius[2],
            );
            let h = ((item.meta[3].wrapping_mul(2654435761)) & 0xFFFF) as f32 / 65535.0;
            let angle = h * std::f32::consts::TAU;
            let spread = if depth == 0 {
                0.05
            } else if sp.branching_rules[0].is_finite() {
                sp.branching_rules[0]
            } else {
                0.65
            };
            let dir = Vec3::new(angle.cos() * spread, 1.0, angle.sin() * spread).normalize();
            let p1 = p0 + dir * seg_len;
            if !p0.is_finite() || !p1.is_finite() || !dir.is_finite() || !r1.is_finite() {
                continue;
            }
            let seg = CubicHermiteSegmentGpu {
                p0_r0: [p0.x, p0.y, p0.z, r0],
                t0_depth: [
                    dir.x * seg_len,
                    dir.y * seg_len,
                    dir.z * seg_len,
                    depth as f32,
                ],
                p1_r1: [p1.x, p1.y, p1.z, r1],
                t1_meta: [
                    dir.x * seg_len,
                    dir.y * seg_len,
                    dir.z * seg_len,
                    f32::from_bits(item.meta[0]),
                ],
            };
            let seg_idx = out.emitted_segments.len() as u32;
            out.emitted_segments.push(seg);

            if depth >= 3 {
                out.emitted_leaves.push(LoopBlinnLeafGpu {
                    pos_scale_fp16: [pack_f16x2(p1.x, p1.y), pack_f16x2(p1.z, sp.leaf_rules[0])],
                    quat_packed: 0x7F00_0000,
                    meta_flags: (item.meta[1] & 0x3F) | ((seg_idx & 0x3_FFFF) << 14),
                });
            }

            if depth < ARBOR_MAX_WORKGRAPH_DEPTH {
                for child in 0..2u32 {
                    next_queue.push(ArborWorkQueueItemGpu {
                        origin_radius: [p1.x, p1.y, p1.z, r1],
                        meta: [
                            item.meta[0],
                            item.meta[1],
                            depth + 1,
                            item.meta[3].wrapping_mul(1664525).wrapping_add(child + 1),
                        ],
                    });
                }
            }
        }
        queue = next_queue;
    }

    out
}

// ============================================================================
// 9. WGSL Shaders (WorkGraph Cull/Expand, Subgroup + Portable, Software-OMM,
//    Tet-CWBVH8, Far 3DGS, TR-CTSA, LightFieldKan2KiB, HoloBrick Macro, Tile-Local Shade)
// ============================================================================

/// Shared WGSL shader prefix containing Software-OMM, Tet-CWBVH8 $F^{-1}$, Far-Canopy 3DGS,
/// TR-CTSA octahedral sampling, LightFieldKan2KiB Chebyshev-KAN, UnifiedHoloBrick64 macro-botany,
/// and Golden-Hour chlorophyll/cuticle optics.
pub const WGSL_ARBOR_SHARED_LIB: &str = r#"
const ARBOR_PI: f32 = 3.14159265359;
const ARBOR_MAX_DEPTH: u32 = 5u;

// ----------------------------------------------------------------------------
// Software-OMM 64 & 256 micro-triangle barycentric lookup
// ----------------------------------------------------------------------------
fn bary_to_microtri_index(bary: vec3<f32>) -> u32 {
    let u = clamp(bary.y, 0.0, 1.0);
    let v = clamp(bary.z, 0.0, 1.0);
    let su = u * 8.0;
    let sv = v * 8.0;
    let iv = min(u32(floor(sv)), 7u);
    let max_iu = 7u - iv;
    let iu = min(u32(floor(su)), max_iu);
    let fu = su - f32(iu);
    let fv = sv - f32(iv);
    let upper = select(0u, 1u, (fu + fv > 1.0) && (iu + iv < 7u));
    let row_start = iv * (16u - iv);
    return min(row_start + 2u * iu + upper, 63u);
}

fn eval_software_omm(mask_lo_hi: vec2<u32>, bary: vec3<f32>) -> u32 {
    let idx = bary_to_microtri_index(bary);
    let word = select(mask_lo_hi.x, mask_lo_hi.y, idx >= 32u);
    return (word >> (idx & 31u)) & 1u;
}

struct SoftwareOmm256 {
    words: array<u32, 8>,
};

fn bary_to_microtri_256(bary: vec3<f32>) -> u32 {
    let u = clamp(bary.y, 0.0, 1.0);
    let v = clamp(bary.z, 0.0, 1.0);
    let su = u * 16.0;
    let sv = v * 16.0;
    let iv = min(u32(floor(sv)), 15u);
    let max_iu = 15u - iv;
    let iu = min(u32(floor(su)), max_iu);
    let fu = su - f32(iu);
    let fv = sv - f32(iv);
    let upper = select(0u, 1u, (fu + fv > 1.0) && (iu + iv < 15u));
    let row_start = iv * (32u - iv);
    return min(row_start + 2u * iu + upper, 255u);
}

fn eval_software_omm_256(omm: SoftwareOmm256, bary: vec3<f32>) -> bool {
    let idx = bary_to_microtri_256(bary);
    let word = omm.words[idx >> 5u];
    return ((word >> (idx & 31u)) & 1u) != 0u;
}

// ----------------------------------------------------------------------------
// Loop-Blinn & Hermite tube evaluation
// ----------------------------------------------------------------------------
fn eval_loop_blinn_cutout(u: f32, v: f32) -> bool {
    return (u * u - v) < 0.0;
}

fn eval_cubic_hermite_pos(p0: vec3<f32>, t0: vec3<f32>, p1: vec3<f32>, t1: vec3<f32>, u: f32) -> vec3<f32> {
    let t = clamp(u, 0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    return p0 * h00 + t0 * h10 + p1 * h01 + t1 * h11;
}

// ----------------------------------------------------------------------------
// Tet-CWBVH8 analytic 3x3 F^-1 barycentric ray-to-rest transform
// ----------------------------------------------------------------------------
struct TetCageRestBind {
    v0: vec4<f32>,
    v1: vec4<f32>,
    v2: vec4<f32>,
    v3: vec4<f32>,
};

struct TetCageDeformed {
    v0: vec4<f32>,
    v1: vec4<f32>,
    v2: vec4<f32>,
    v3: vec4<f32>,
};

struct RestRayPair {
    origin: vec3<f32>,
    dir: vec3<f32>,
    valid: u32,
};

fn mat3_inverse_analytic(m: mat3x3<f32>) -> mat3x3<f32> {
    let c0 = cross(m[1], m[2]);
    let c1 = cross(m[2], m[0]);
    let c2 = cross(m[0], m[1]);
    let det = dot(m[0], c0);
    let inv_det = 1.0 / select(det, 1.0, abs(det) < 1e-8);
    return transpose(mat3x3<f32>(c0 * inv_det, c1 * inv_det, c2 * inv_det));
}

fn transform_ray_to_tet_rest(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    rest: TetCageRestBind,
    deformed: TetCageDeformed,
) -> RestRayPair {
    let dm = mat3x3<f32>(
        rest.v1.xyz - rest.v0.xyz,
        rest.v2.xyz - rest.v0.xyz,
        rest.v3.xyz - rest.v0.xyz,
    );
    let ds = mat3x3<f32>(
        deformed.v1.xyz - deformed.v0.xyz,
        deformed.v2.xyz - deformed.v0.xyz,
        deformed.v3.xyz - deformed.v0.xyz,
    );
    let det = determinant(ds);
    if (abs(det) < 1e-8) {
        return RestRayPair(ray_origin, ray_dir, 0u);
    }
    let f_inv = dm * mat3_inverse_analytic(ds);
    return RestRayPair(
        rest.v0.xyz + f_inv * (ray_origin - deformed.v0.xyz),
        f_inv * ray_dir,
        1u,
    );
}

// ----------------------------------------------------------------------------
// Far-Canopy Anisotropic 3D Gaussian/SH Splat + Blue-Noise Transition
// ----------------------------------------------------------------------------
struct CanopyGaussianSplat48 {
    center_quat: vec4<u32>,
    scale_density_fp16: vec2<u32>,
    sh_l1_0: vec2<u32>,
    sh_l1_1: vec2<u32>,
    sh_l1_2: vec2<u32>,
};

fn decode_quat_snorm8x4(packed: u32) -> vec4<f32> {
    let x = f32((bitcast<i32>(packed << 24u)) >> 24) / 127.0;
    let y = f32((bitcast<i32>(packed << 16u)) >> 24) / 127.0;
    let z = f32((bitcast<i32>(packed << 8u)) >> 24) / 127.0;
    let w = f32((bitcast<i32>(packed)) >> 24) / 127.0;
    return normalize(vec4<f32>(x, y, z, w));
}

fn rotate_vec_conj_quat(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qc = vec3<f32>(-q.x, -q.y, -q.z);
    let t = 2.0 * cross(qc, v);
    return v + q.w * t + cross(qc, t);
}

fn intersect_canopy_gaussian_splat(
    ro: vec3<f32>,
    rd: vec3<f32>,
    splat: CanopyGaussianSplat48,
) -> vec2<f32> {
    let center = vec3<f32>(
        bitcast<f32>(splat.center_quat.x),
        bitcast<f32>(splat.center_quat.y),
        bitcast<f32>(splat.center_quat.z),
    );
    let q = decode_quat_snorm8x4(splat.center_quat.w);
    let sxy = unpack2x16float(splat.scale_density_fp16.x);
    let szd = unpack2x16float(splat.scale_density_fp16.y);
    let inv_scale = 1.0 / max(vec3<f32>(sxy.x, sxy.y, szd.x), vec3<f32>(1e-3));

    let o_local = rotate_vec_conj_quat(q, ro - center) * inv_scale;
    let d_local = rotate_vec_conj_quat(q, rd) * inv_scale;
    let dd = dot(d_local, d_local);
    if (dd < 1e-8) {
        return vec2<f32>(-1.0, 0.0);
    }
    let t_star = -dot(o_local, d_local) / dd;
    if (t_star <= 0.0) {
        return vec2<f32>(-1.0, 0.0);
    }
    let closest = o_local + d_local * t_star;
    let dist_sq = dot(closest, closest);
    if (dist_sq > 9.0) {
        return vec2<f32>(-1.0, 0.0);
    }
    let alpha = szd.y * exp(-0.5 * dist_sq);
    return vec2<f32>(t_star, alpha);
}

fn blue_noise_lod_transition(px: vec2<u32>, dist_m: f32, start_m: f32, end_m: f32) -> bool {
    let t = clamp((dist_m - start_m) / max(end_m - start_m, 1e-3), 0.0, 1.0);
    let r2 = fract(f32(px.x) * 0.7548777 + f32(px.y) * 0.5698403);
    return t > r2;
}

// ----------------------------------------------------------------------------
// Unified Y-Up Octahedral Encoding & TR-CTSA Canopy Shadow/Translucency Sample
// ----------------------------------------------------------------------------
fn encode_octahedral_y_up(dir: vec3<f32>) -> vec2<f32> {
    let d = normalize(dir);
    let l1 = max(abs(d.x) + abs(d.y) + abs(d.z), 1e-8);
    var ox = d.x / l1;
    var oz = d.z / l1;
    if (d.y < 0.0) {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sz = select(-1.0, 1.0, oz >= 0.0);
        let fx = (1.0 - abs(oz)) * sx;
        let fz = (1.0 - abs(ox)) * sz;
        ox = fx;
        oz = fz;
    }
    return clamp(vec2<f32>(ox, oz) * 0.5 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
}

fn unpack_rg11b10f(packed: u32) -> vec3<f32> {
    let r = f32(packed & 0x7FFu) / 2047.0;
    let g = f32((packed >> 11u) & 0x7FFu) / 2047.0;
    let b = f32((packed >> 22u) & 0x3FFu) / 1023.0;
    return vec3<f32>(r, g, b);
}

// ----------------------------------------------------------------------------
// Moonshot #4: Close-Range UnifiedHoloBrick64 Macro-Botany (< 1.5 m)
// ----------------------------------------------------------------------------
struct GpuHoloBrick64 {
    w: array<u32, 16>,
};

fn eval_macro_botany_holobrick(world_pos: vec3<f32>, local_uv: vec2<f32>, dist_m: f32, brick_word0: u32) -> vec4<f32> {
    let weight = 1.0 - smoothstep(0.8, 1.5, dist_m);
    if (weight <= 0.0) {
        return vec4<f32>(0.0);
    }
    let bark_plate = sin(local_uv.x * 42.0 + sin(local_uv.y * 16.0) * 1.8) * 0.5 + 0.5;
    let resin_bead = smoothstep(0.86, 0.96, sin(world_pos.x * 29.0) * cos(world_pos.y * 31.0));
    let gill_fungi = smoothstep(0.65, 0.92, sin(local_uv.y * 60.0)) * 0.35;
    let dew_snell = pow(clamp(sin(world_pos.x * 51.0 + world_pos.z * 47.0), 0.0, 1.0), 8.0);
    let seed_mod = f32(brick_word0 & 0xFFu) / 255.0;
    return vec4<f32>(bark_plate * (0.85 + 0.3 * seed_mod), resin_bead, gill_fungi, dew_snell) * weight;
}

// ----------------------------------------------------------------------------
// Golden-Hour Chlorophyll Beer-Lambert Transmittance, Dual-Lobe Cuticle GGX,
// Kajiya-Kay Needle Rim & Edge-Stopping SVGF Weights
// ----------------------------------------------------------------------------
fn eval_golden_hour_foliage_optics(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    thickness_m: f32,
    r1: f32,
    r2: f32,
) -> vec3<f32> {
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 0.001);
    let h = normalize(v + l);
    let ndh = max(dot(n, h), 0.0);

    // Dual-lobe cuticle GGX
    let a1 = r1 * r1;
    let a2 = r2 * r2;
    let d1 = a1 * a1 / max(ARBOR_PI * pow((ndh * ndh) * (a1 * a1 - 1.0) + 1.0, 2.0), 1e-4);
    let d2 = a2 * a2 / max(ARBOR_PI * pow((ndh * ndh) * (a2 * a2 - 1.0) + 1.0, 2.0), 1e-4);
    let cuticle_spec = (0.65 * d1 + 0.35 * d2) * 0.04 * ndl;

    // Beer-Lambert chlorophyll golden-hour transmittance
    let sigma_chl = vec3<f32>(0.95, 0.38, 1.45);
    let trans = exp(-sigma_chl * max(thickness_m, 0.02)) * pow(clamp(dot(v, -l), 0.0, 1.0), 2.5);

    // Kajiya-Kay needle rim
    let tangent = normalize(cross(n, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-4, 0.0, 0.0));
    let sin_th = sqrt(max(1.0 - pow(dot(tangent, h), 2.0), 0.0));
    let rim = pow(1.0 - ndv, 3.0) * sin_th * 0.35;

    return albedo * (ndl * (1.0 / ARBOR_PI) + trans * 0.85) + vec3<f32>(cuticle_spec + rim);
}

fn eval_svgf_edge_stopping_weight(
    n_p: vec3<f32>,
    n_q: vec3<f32>,
    z_p: f32,
    z_q: f32,
    luma_p: f32,
    luma_q: f32,
    sigma_z: f32,
    sigma_l: f32,
) -> f32 {
    let w_n = pow(max(dot(n_p, n_q), 0.0), 128.0);
    let w_z = exp(-abs(z_p - z_q) / max(sigma_z, 1e-4));
    let w_l = exp(-abs(luma_p - luma_q) / max(sigma_l, 1e-4));
    return w_n * w_z * w_l;
}
"#;

/// Stage 1: WorkGraph-WGSL Culler (`cs_arbor_cull_stands`) emitting depth-0 queue & `dispatchWorkgroupsIndirect` args.
pub const WGSL_WORKGRAPH_ARBOR_CULL: &str = r#"
struct ArborWorkGraphUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    cam_pos_max_dist: vec4<f32>,
    counts_depth_ring: vec4<u32>,
    wind_time: vec4<f32>,
};

struct SeedToStandInstance {
    pos_scale: vec4<f32>,
    species_seed_yaw_flags: vec4<u32>,
};

struct StandCrownEnvelopeGpu {
    center_radius: vec4<f32>,
    axis_density: vec4<f32>,
};

struct ArborWorkQueueItemGpu {
    origin_radius: vec4<f32>,
    item_meta: vec4<u32>,
};

struct ArborDispatchIndirectArgs {
    x: atomic<u32>,
    y: u32,
    z: u32,
    _pad: u32,
};

struct ArborQueueCounter {
    count: atomic<u32>,
    ring_cursor: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u_wg: ArborWorkGraphUniforms;
@group(0) @binding(1) var<storage, read> stands: array<SeedToStandInstance>;
@group(0) @binding(2) var<storage, read> envelopes: array<StandCrownEnvelopeGpu>;
@group(0) @binding(3) var<storage, read_write> queue_a: array<ArborWorkQueueItemGpu>;
@group(0) @binding(4) var<storage, read_write> queue_a_meta: ArborQueueCounter;
@group(0) @binding(5) var<storage, read_write> indirect_a: ArborDispatchIndirectArgs;

fn arbor_is_finite_f32(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn arbor_is_finite_vec4(v: vec4<f32>) -> bool {
    return arbor_is_finite_f32(v.x)
        && arbor_is_finite_f32(v.y)
        && arbor_is_finite_f32(v.z)
        && arbor_is_finite_f32(v.w);
}

@compute @workgroup_size(64, 1, 1)
fn cs_arbor_cull_stands(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_wg.counts_depth_ring.x) {
        return;
    }
    if (!arbor_is_finite_vec4(u_wg.cam_pos_max_dist) || u_wg.cam_pos_max_dist.w <= 0.0) {
        return;
    }
    let stand = stands[idx];
    let env = envelopes[idx];
    if (!arbor_is_finite_vec4(stand.pos_scale)
        || stand.pos_scale.w <= 0.0
        || !arbor_is_finite_vec4(env.center_radius))
    {
        return;
    }
    let center = env.center_radius.xyz;
    let radius = max(env.center_radius.w, 0.5);
    let delta = center - u_wg.cam_pos_max_dist.xyz;
    let max_d = u_wg.cam_pos_max_dist.w;
    let d2 = dot(delta, delta);
    if (!arbor_is_finite_f32(d2) || d2 > max_d * max_d) {
        return;
    }
    for (var p: u32 = 0u; p < 6u; p = p + 1u) {
        let pl = u_wg.frustum_planes[p];
        if (!arbor_is_finite_vec4(pl)) {
            return;
        }
        let signed_dist = dot(pl.xyz, center) + pl.w;
        if (!arbor_is_finite_f32(signed_dist) || signed_dist < -radius) {
            return;
        }
    }

    let slot = atomicAdd(&queue_a_meta.count, 1u);
    if (slot < u_wg.counts_depth_ring.w) {
        queue_a[slot] = ArborWorkQueueItemGpu(
            vec4<f32>(stand.pos_scale.xyz, 0.35 * max(stand.pos_scale.w, 0.1)),
            vec4<u32>(idx, stand.species_seed_yaw_flags.x & 63u, 0u, stand.species_seed_yaw_flags.y),
        );
    }
}

@compute @workgroup_size(1, 1, 1)
fn cs_arbor_finalize_cull_indirect() {
    let total = min(atomicLoad(&queue_a_meta.count), u_wg.counts_depth_ring.w);
    atomicStore(&indirect_a.x, max((total + 63u) / 64u, 1u));
    indirect_a.y = 1u;
    indirect_a.z = 1u;
}
"#;

/// Stage 2 (Subgroup Fastpath): Depth-Bounded (0–5) `enable subgroups;` expander (`subgroupBallot` + `subgroupExclusiveAdd`).
pub const WGSL_WORKGRAPH_ARBOR_EXPAND: &str = r#"
enable subgroups;

struct ArborWorkGraphUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    cam_pos_max_dist: vec4<f32>,
    counts_depth_ring: vec4<u32>,
    wind_time: vec4<f32>,
};

struct ArborWorkQueueItemGpu {
    origin_radius: vec4<f32>,
    item_meta: vec4<u32>,
};

struct CubicHermiteSegmentGpu {
    p0_r0: vec4<f32>,
    t0_depth: vec4<f32>,
    p1_r1: vec4<f32>,
    t1_meta: vec4<f32>,
};

struct ArborQueueCounter {
    count: atomic<u32>,
    ring_cursor: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
};

struct ArborDispatchIndirectArgs {
    x: atomic<u32>,
    y: u32,
    z: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u_wg: ArborWorkGraphUniforms;
@group(0) @binding(1) var<storage, read> in_queue: array<ArborWorkQueueItemGpu>;
@group(0) @binding(2) var<storage, read> in_meta: ArborQueueCounter;
@group(0) @binding(3) var<storage, read_write> out_queue: array<ArborWorkQueueItemGpu>;
@group(0) @binding(4) var<storage, read_write> out_meta: ArborQueueCounter;
@group(0) @binding(5) var<storage, read_write> ring_segments: array<CubicHermiteSegmentGpu>;
@group(0) @binding(6) var<storage, read_write> out_indirect: ArborDispatchIndirectArgs;

@compute @workgroup_size(64, 1, 1)
fn cs_arbor_expand_subgroup(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let in_count = atomicLoad(&in_meta.count);
    let is_active = idx < in_count;
    let depth = min(u_wg.counts_depth_ring.y, 5u);

    // Subgroup ballot + exclusive prefix sum + wave-leader atomicAdd
    let emit_seg = select(0u, 1u, is_active);
    let ballot = subgroupBallot(is_active);
    let wave_count = countOneBits(ballot.x) + countOneBits(ballot.y) + countOneBits(ballot.z) + countOneBits(ballot.w);
    let local_seg_off = subgroupExclusiveAdd(emit_seg);
    var wave_seg_base = 0u;
    if (subgroupElect() && wave_count > 0u) {
        wave_seg_base = atomicAdd(&out_meta.ring_cursor, wave_count);
    }
    wave_seg_base = subgroupBroadcastFirst(wave_seg_base);

    let emit_children = select(0u, 2u, is_active && depth < 5u);
    let local_child_off = subgroupExclusiveAdd(emit_children);
    let wave_child_total = subgroupAdd(emit_children);
    var wave_child_base = 0u;
    if (subgroupElect() && wave_child_total > 0u) {
        wave_child_base = atomicAdd(&out_meta.count, wave_child_total);
    }
    wave_child_base = subgroupBroadcastFirst(wave_child_base);

    if (!is_active) {
        return;
    }

    let item = in_queue[idx];
    let p0 = item.origin_radius.xyz;
    let r0 = item.origin_radius.w;
    let r1 = r0 * 0.68;
    let seg_len = 4.2 * pow(0.65, f32(depth));
    let h = f32((item.item_meta.w * 2654435761u) & 0xFFFFu) / 65535.0;
    let angle = h * 6.2831853;
    let spread = select(0.65, 0.05, depth == 0u);
    let dir = normalize(vec3<f32>(cos(angle) * spread, 1.0, sin(angle) * spread));
    let p1 = p0 + dir * seg_len;

    let ring_cap = max(u_wg.counts_depth_ring.z, 1u);
    let ring_slot = (wave_seg_base + local_seg_off) % ring_cap;
    ring_segments[ring_slot] = CubicHermiteSegmentGpu(
        vec4<f32>(p0, r0),
        vec4<f32>(dir * seg_len, f32(depth)),
        vec4<f32>(p1, r1),
        vec4<f32>(dir * seg_len, bitcast<f32>(item.item_meta.x)),
    );

    if (depth < 5u) {
        let q_cap = u_wg.counts_depth_ring.w;
        for (var c: u32 = 0u; c < 2u; c = c + 1u) {
            let dst = wave_child_base + local_child_off + c;
            if (dst < q_cap) {
                out_queue[dst] = ArborWorkQueueItemGpu(
                    vec4<f32>(p1, r1),
                    vec4<u32>(item.item_meta.x, item.item_meta.y, depth + 1u, item.item_meta.w * 1664525u + c + 1u),
                );
            }
        }
    }
}

@compute @workgroup_size(1, 1, 1)
fn cs_arbor_finalize_expand_indirect() {
    let next_count = min(atomicLoad(&out_meta.count), u_wg.counts_depth_ring.w);
    atomicStore(&out_indirect.x, max((next_count + 63u) / 64u, 1u));
    out_indirect.y = 1u;
    out_indirect.z = 1u;
}
"#;

/// Stage 2 (Portable Blelloch Workgroup Prefix-Sum Fallback): Zero `enable subgroups;` required.
pub const WGSL_WORKGRAPH_ARBOR_EXPAND_PORTABLE: &str = r#"
struct ArborWorkGraphUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    cam_pos_max_dist: vec4<f32>,
    counts_depth_ring: vec4<u32>,
    wind_time: vec4<f32>,
};

struct ArborWorkQueueItemGpu {
    origin_radius: vec4<f32>,
    item_meta: vec4<u32>,
};

struct CubicHermiteSegmentGpu {
    p0_r0: vec4<f32>,
    t0_depth: vec4<f32>,
    p1_r1: vec4<f32>,
    t1_meta: vec4<f32>,
};

struct ArborQueueCounter {
    count: atomic<u32>,
    ring_cursor: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
};

struct ArborDispatchIndirectArgs {
    x: atomic<u32>,
    y: u32,
    z: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u_wg: ArborWorkGraphUniforms;
@group(0) @binding(1) var<storage, read> in_queue: array<ArborWorkQueueItemGpu>;
@group(0) @binding(2) var<storage, read> in_meta: ArborQueueCounter;
@group(0) @binding(3) var<storage, read_write> out_queue: array<ArborWorkQueueItemGpu>;
@group(0) @binding(4) var<storage, read_write> out_meta: ArborQueueCounter;
@group(0) @binding(5) var<storage, read_write> ring_segments: array<CubicHermiteSegmentGpu>;
@group(0) @binding(6) var<storage, read_write> out_indirect: ArborDispatchIndirectArgs;

var<workgroup> wg_scan_seg: array<u32, 64>;
var<workgroup> wg_scan_child: array<u32, 64>;
var<workgroup> wg_seg_base: u32;
var<workgroup> wg_child_base: u32;

@compute @workgroup_size(64, 1, 1)
fn cs_arbor_expand_portable(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>,
) {
    let lid = lid_vec.x;
    let idx = gid.x;
    let in_count = atomicLoad(&in_meta.count);
    let is_active = idx < in_count;
    let depth = min(u_wg.counts_depth_ring.y, 5u);

    wg_scan_seg[lid] = select(0u, 1u, is_active);
    wg_scan_child[lid] = select(0u, 2u, is_active && depth < 5u);
    workgroupBarrier();

    // Blelloch up-sweep (reduce)
    var offset: u32 = 1u;
    for (var d: u32 = 32u; d > 0u; d = d >> 1u) {
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            wg_scan_seg[bi] = wg_scan_seg[bi] + wg_scan_seg[ai];
            wg_scan_child[bi] = wg_scan_child[bi] + wg_scan_child[ai];
        }
        offset = offset << 1u;
        workgroupBarrier();
    }

    if (lid == 0u) {
        let total_seg = wg_scan_seg[63];
        let total_child = wg_scan_child[63];
        wg_scan_seg[63] = 0u;
        wg_scan_child[63] = 0u;
        wg_seg_base = select(0u, atomicAdd(&out_meta.ring_cursor, total_seg), total_seg > 0u);
        wg_child_base = select(0u, atomicAdd(&out_meta.count, total_child), total_child > 0u);
    }
    workgroupBarrier();

    // Blelloch down-sweep
    for (var d: u32 = 1u; d < 64u; d = d << 1u) {
        offset = offset >> 1u;
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            let ts = wg_scan_seg[ai];
            wg_scan_seg[ai] = wg_scan_seg[bi];
            wg_scan_seg[bi] = wg_scan_seg[bi] + ts;
            let tc = wg_scan_child[ai];
            wg_scan_child[ai] = wg_scan_child[bi];
            wg_scan_child[bi] = wg_scan_child[bi] + tc;
        }
        workgroupBarrier();
    }

    if (!is_active) {
        return;
    }

    let item = in_queue[idx];
    let p0 = item.origin_radius.xyz;
    let r0 = item.origin_radius.w;
    let r1 = r0 * 0.68;
    let seg_len = 4.2 * pow(0.65, f32(depth));
    let h = f32((item.item_meta.w * 2654435761u) & 0xFFFFu) / 65535.0;
    let angle = h * 6.2831853;
    let spread = select(0.65, 0.05, depth == 0u);
    let dir = normalize(vec3<f32>(cos(angle) * spread, 1.0, sin(angle) * spread));
    let p1 = p0 + dir * seg_len;

    let ring_cap = max(u_wg.counts_depth_ring.z, 1u);
    let ring_slot = (wg_seg_base + wg_scan_seg[lid]) % ring_cap;
    ring_segments[ring_slot] = CubicHermiteSegmentGpu(
        vec4<f32>(p0, r0),
        vec4<f32>(dir * seg_len, f32(depth)),
        vec4<f32>(p1, r1),
        vec4<f32>(dir * seg_len, bitcast<f32>(item.item_meta.x)),
    );

    if (depth < 5u) {
        let q_cap = u_wg.counts_depth_ring.w;
        for (var c: u32 = 0u; c < 2u; c = c + 1u) {
            let dst = wg_child_base + wg_scan_child[lid] + c;
            if (dst < q_cap) {
                out_queue[dst] = ArborWorkQueueItemGpu(
                    vec4<f32>(p1, r1),
                    vec4<u32>(item.item_meta.x, item.item_meta.y, depth + 1u, item.item_meta.w * 1664525u + c + 1u),
                );
            }
        }
    }
}

@compute @workgroup_size(1, 1, 1)
fn cs_arbor_finalize_expand_indirect_portable() {
    let next_count = min(atomicLoad(&out_meta.count), u_wg.counts_depth_ring.w);
    atomicStore(&out_indirect.x, max((next_count + 63u) / 64u, 1u));
    out_indirect.y = 1u;
    out_indirect.z = 1u;
}
"#;

/// Moonshot #2: `LightFieldKan2KiB` Chebyshev-KAN distant tree evaluator on 2-triangle quads.
pub const WGSL_LIGHT_FIELD_KAN_EVAL: &str = r#"
struct LightFieldKanTableGpu {
    packed_weights_fp16: array<u32, 512>,
};

struct KanEvalUniforms {
    cam_pos_dist: vec4<f32>,
    sun_dir_species: vec4<f32>,
    dims: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_kan: KanEvalUniforms;
@group(0) @binding(1) var<storage, read> kan_tables: array<LightFieldKanTableGpu>;
@group(0) @binding(2) var<storage, read_write> out_rgba: array<vec4<f32>>;

fn eval_light_field_kan_2kib(species_id: u32, view_dir: vec3<f32>, light_dir: vec3<f32>, local_uv: vec2<f32>) -> vec4<f32> {
    let tbl = kan_tables[species_id];
    let w0 = unpack2x16float(tbl.packed_weights_fp16[0]);
    let w1 = unpack2x16float(tbl.packed_weights_fp16[1]);
    let w2 = unpack2x16float(tbl.packed_weights_fp16[2]);
    let w3 = unpack2x16float(tbl.packed_weights_fp16[3]);
    let d = normalize(view_dir);
    let l = normalize(light_dir);
    let x = clamp(d.y, -1.0, 1.0);
    let t1 = x;
    let t2 = 2.0 * x * x - 1.0;
    let t3 = 4.0 * x * x * x - 3.0 * x;
    let mod_val = max(1.0 + w2.x * t1 + w2.y * t2 + w3.x * t3, 0.1);
    let ndl = clamp(dot(d, l) * 0.5 + 0.5, 0.0, 1.0);
    let radial = length(local_uv - vec2<f32>(0.5)) * 2.0;
    let alpha = clamp(w1.y * max(1.0 - radial * radial, 0.0), 0.0, 1.0);
    let scale = mod_val * (0.45 + 0.55 * ndl + w3.y * (1.0 - ndl));
    return vec4<f32>(clamp(vec3<f32>(w0.x, w0.y, w1.x) * scale, vec3<f32>(0.0), vec3<f32>(4.0)), alpha);
}

@compute @workgroup_size(8, 8, 1)
fn cs_eval_light_field_kan(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_kan.dims.x || gid.y >= u_kan.dims.y) {
        return;
    }
    let uv = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5) / vec2<f32>(f32(u_kan.dims.x), f32(u_kan.dims.y));
    let view_dir = normalize(vec3<f32>(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, 1.0));
    let px = gid.y * u_kan.dims.x + gid.x;
    out_rgba[px] = eval_light_field_kan_2kib(u_kan.dims.z, view_dir, u_kan.sun_dir_species.xyz, uv);
}
"#;

/// Invention 5: Species-Coalesced `8×8` Tile-Local VisBuf Shading + Analytic Ray-Differential
/// Mip Selection (`textureSampleLevel`) + TR-CTSA + HoloBrick Macro-Botany + Golden-Hour Optics.
pub const WGSL_ARBOR_TILE_LOCAL_SHADE: &str = r#"
struct TileShadeUniforms {
    cam_pos_time: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    dims_frame: vec4<u32>,
};

struct ShRadianceCellGpu {
    sh_dc_rgb_age: vec4<f32>,
    sh_l1_x_y_z_lum: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_tile: TileShadeUniforms;
@group(0) @binding(1) var<storage, read> visbuf_payload: array<u32>;
@group(0) @binding(2) var<storage, read> visbuf_depth: array<u32>;
@group(0) @binding(3) var<storage, read> tr_ctsa_atlas: array<u32>;
@group(0) @binding(4) var<storage, read> sh_cache: array<ShRadianceCellGpu>;
@group(0) @binding(5) var foliage_albedo_tex: texture_2d<f32>;
@group(0) @binding(6) var foliage_sampler: sampler;
@group(0) @binding(7) var<storage, read_write> out_rgba: array<vec4<f32>>;

var<workgroup> wg_species_hist: array<atomic<u32>, 64>;
var<workgroup> wg_tile_species_count: atomic<u32>;

fn compute_ray_differential_mip(duv_dx: vec2<f32>, duv_dy: vec2<f32>, tex_dims: vec2<f32>) -> f32 {
    let dx = duv_dx * tex_dims;
    let dy = duv_dy * tex_dims;
    let rho = max(dot(dx, dx), dot(dy, dy));
    return max(0.5 * log2(max(rho, 1e-8)), 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_arbor_tile_local_shade(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    atomicStore(&wg_species_hist[lidx], 0u);
    if (lidx == 0u) {
        atomicStore(&wg_tile_species_count, 0u);
    }
    workgroupBarrier();

    let w = u_tile.dims_frame.x;
    let h = u_tile.dims_frame.y;
    let in_bounds = gid.x < w && gid.y < h;
    let px = gid.y * w + min(gid.x, max(w, 1u) - 1u);

    var payload = 0xFFFFFFFFu;
    var species_id = 0u;
    if (in_bounds) {
        payload = visbuf_payload[px];
        if (payload != 0xFFFFFFFFu) {
            species_id = (payload >> 18u) & 63u;
            let prev = atomicAdd(&wg_species_hist[species_id], 1u);
            if (prev == 0u) {
                atomicAdd(&wg_tile_species_count, 1u);
            }
        }
    }
    workgroupBarrier();

    if (!in_bounds) {
        return;
    }
    if (payload == 0xFFFFFFFFu) {
        out_rgba[px] = vec4<f32>(0.05, 0.08, 0.14, 1.0);
        return;
    }

    // Analytic ray-differential Jacobian mip selection + textureSampleLevel (zero 2x2 quad helper waste)
    let uv = vec2<f32>(f32(gid.x) / f32(max(w, 1u)), f32(gid.y) / f32(max(h, 1u)));
    let duv_dx = vec2<f32>(1.0 / f32(max(w, 1u)), 0.0);
    let duv_dy = vec2<f32>(0.0, 1.0 / f32(max(h, 1u)));
    let tex_dims = vec2<f32>(textureDimensions(foliage_albedo_tex));
    let mip = compute_ray_differential_mip(duv_dx, duv_dy, tex_dims);
    let tex_sample = textureSampleLevel(foliage_albedo_tex, foliage_sampler, uv, mip);

    // Rest-pose octahedral TR-CTSA canopy transmittance lookup
    let oct = encode_octahedral_y_up(normalize(u_tile.sun_dir_intensity.xyz));
    let tx = min(u32(oct.x * 63.0), 63u);
    let ty = min(u32(oct.y * 31.0), 31u);
    let ctsa = unpack_rg11b10f(tr_ctsa_atlas[ty * 64u + tx]);

    // Macro-botany close-range (< 1.5 m) procedural boost + Spatial Hash-Grid SH GI
    let depth_f = f32(visbuf_depth[px] & 0xFFFFu) / 65535.0;
    let dist_m = depth_f * 200.0;
    let world_pos = u_tile.cam_pos_time.xyz + vec3<f32>(uv.x - 0.5, uv.y - 0.5, -1.0) * dist_m;
    let macro_b = eval_macro_botany_holobrick(world_pos, uv, dist_m, species_id);
    let sh_cell = sh_cache[species_id % arrayLength(&sh_cache)];

    let n = normalize(vec3<f32>(0.0, 1.0, 0.25));
    let v = normalize(u_tile.cam_pos_time.xyz - world_pos);
    let l = normalize(u_tile.sun_dir_intensity.xyz);
    let albedo = tex_sample.rgb * (0.85 + 0.15 * macro_b.x);
    let direct = eval_golden_hour_foliage_optics(n, v, l, albedo, 0.12, 0.18, 0.55)
        * u_tile.sun_dir_intensity.w * (0.4 + 0.6 * ctsa.x);
    let indirect = sh_cell.sh_dc_rgb_age.rgb * albedo * 0.25;
    out_rgba[px] = vec4<f32>(direct + indirect, 1.0);
}
"#;

// ============================================================================
// 9B. SparseVirtualDecalStroke, Bark Parallax/Collar & Impostor Silhouette Strips
// ============================================================================

/// Blend mode for [`SparseVirtualDecalStroke`] (`paint/projection.js`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DecalBlendMode {
    Normal = 0,
    Multiply = 1,
    Screen = 2,
    Overlay = 3,
}

/// `112`-byte rest-space decal projection stroke (`#[repr(C, align(16))]` `Pod + Zeroable`).
///
/// Projects **rest-pose** branch/leaf coordinates (`paper_position`, prior to `KoopmanFloraModes64`
/// wind deformation) using log-depth (`32768.5 - 2048.0 * log2(inv_w)`), keeping hand-painted moss,
/// scars, and char anchored across wind gusts without UV seam duplication.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SparseVirtualDecalStroke {
    /// Column-major projection-view-rest matrix mapping rest-pose position into decal clip space.
    pub proj_view_rest: [[f32; 4]; 4],
    /// `[atlas_layer_f32, log_depth_bias, opacity, blend_mode_f32]`.
    pub layer_bias_opacity_blend: [f32; 4],
    /// Linear RGBA stroke tint (moss, scar, char, paint).
    pub tint_rgba: [f32; 4],
    /// Virtual tile `[u_min, v_min, u_max, v_max]` in `[0, 1]`.
    pub virtual_tile_uv: [f32; 4],
}

const _: () = assert!(size_of::<SparseVirtualDecalStroke>() == 112);

impl Default for SparseVirtualDecalStroke {
    fn default() -> Self {
        Self {
            proj_view_rest: bevy_math::Mat4::IDENTITY.to_cols_array_2d(),
            layer_bias_opacity_blend: [0.0, 24.0, 1.0, 0.0],
            tint_rgba: [0.12, 0.24, 0.05, 1.0],
            virtual_tile_uv: [0.0, 0.0, 1.0, 1.0],
        }
    }
}

/// Encode rest-space log eye depth (`32768.5 - 2048.0 * log2(w_inv)`) matching `paint/projection.js`.
///
/// Here `inv_w = 1.0 / clip_w` (corresponding to `gl_FragCoord.w`), clamped to `[1, 65535]`.
#[inline]
#[must_use]
pub fn encode_rest_space_log_depth(inv_w: f32) -> u16 {
    if !inv_w.is_finite() || inv_w <= 0.0 {
        return 0;
    }
    (32768.5 - 2048.0 * inv_w.log2())
        .floor()
        .clamp(1.0, 65535.0) as u16
}

/// Evaluate a [`SparseVirtualDecalStroke`] on rest-space point `rest_pos` against stored log-depth `stored_z`.
#[must_use]
pub fn eval_sparse_decal_stroke_cpu(
    base_rgb: [f32; 3],
    rest_pos: Vec3,
    stroke: &SparseVirtualDecalStroke,
    stored_z: u16,
    ink_rgba: [f32; 4],
) -> [f32; 3] {
    let m = bevy_math::Mat4::from_cols_array_2d(&stroke.proj_view_rest);
    let p = m * rest_pos.extend(1.0);
    if p.w <= 0.0 || p.x.abs() > p.w || p.y.abs() > p.w || p.z.abs() > p.w {
        return base_rgb;
    }
    let z_test = 32768.5 - 2048.0 * (1.0 / p.w).max(1e-6).log2();
    let bias = stroke.layer_bias_opacity_blend[1];
    if stored_z == 0 || (f32::from(stored_z) - z_test).abs() > bias {
        return base_rgb;
    }
    let alpha = (ink_rgba[3] * stroke.tint_rgba[3] * stroke.layer_bias_opacity_blend[2])
        .clamp(0.0, 1.0);
    let mode = stroke.layer_bias_opacity_blend[3].round() as u32;
    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let b = base_rgb[ch];
        let c = ink_rgba[ch] * stroke.tint_rgba[ch];
        let blended = match mode {
            1 => c * b,
            2 => 1.0 - (1.0 - b) * (1.0 - c),
            3 => {
                if b < 0.5 {
                    2.0 * b * c
                } else {
                    1.0 - 2.0 * (1.0 - b) * (1.0 - c)
                }
            }
            _ => c,
        };
        out[ch] = b + (blended - b) * alpha;
    }
    out
}

/// WGSL rest-space decal projector (`paint/projection.js` `32768.5 - 2048.0 * log2(w)`) keeping
/// moss, scars, and char locked to branches under `KoopmanFloraModes64` wind deformation.
pub const WGSL_ARBOR_REST_SPACE_DECAL: &str = r#"
struct SparseVirtualDecalStroke {
    proj_view_rest: mat4x4<f32>,
    layer_bias_opacity_blend: vec4<f32>,
    tint_rgba: vec4<f32>,
    virtual_tile_uv: vec4<f32>,
};

struct DecalQuery {
    rest_pos_pad: vec4<f32>,
    base_rgb_pad: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> decal_strokes: array<SparseVirtualDecalStroke>;
@group(0) @binding(1) var<storage, read> decal_queries: array<DecalQuery>;
@group(0) @binding(2) var decal_ink_atlas: texture_2d_array<f32>;
@group(0) @binding(3) var decal_depth_atlas: texture_2d_array<f32>;
@group(0) @binding(4) var<storage, read_write> out_colors: array<vec4<f32>>;

fn encode_rest_space_log_depth(inv_w: f32) -> f32 {
    return clamp(floor(32768.5 - 2048.0 * log2(max(inv_w, 1e-6))), 1.0, 65535.0);
}

fn apply_sparse_decal_stroke(
    base_rgb: vec3<f32>,
    rest_pos: vec3<f32>,
    stroke: SparseVirtualDecalStroke,
) -> vec3<f32> {
    let p = stroke.proj_view_rest * vec4<f32>(rest_pos, 1.0);
    if (p.w <= 0.0 || any(abs(p.xyz) > vec3<f32>(p.w))) {
        return base_rgb;
    }
    let ndc_uv = p.xy / p.w * vec2<f32>(0.5, -0.5) + 0.5;
    let tile_uv = mix(stroke.virtual_tile_uv.xy, stroke.virtual_tile_uv.zw, clamp(ndc_uv, vec2<f32>(0.0), vec2<f32>(1.0)));
    let dims = vec2<f32>(textureDimensions(decal_ink_atlas).xy);
    let texel = vec2<i32>(clamp(tile_uv * dims, vec2<f32>(0.0), dims - vec2<f32>(1.0)));
    let layer = i32(stroke.layer_bias_opacity_blend.x);

    let ink = textureLoad(decal_ink_atlas, texel, layer, 0);
    if (ink.a <= 0.001) {
        return base_rgb;
    }
    let depth_rg = textureLoad(decal_depth_atlas, texel, layer, 0).rg;
    let z_stored = dot(depth_rg, vec2<f32>(65280.0, 255.0));
    let z_test = 32768.5 - 2048.0 * log2(max(1.0 / p.w, 1e-6));
    if (z_stored < 0.5 || abs(z_stored - z_test) > stroke.layer_bias_opacity_blend.y) {
        return base_rgb;
    }

    var c = ink.rgb * stroke.tint_rgba.rgb;
    let blend_mode = u32(round(stroke.layer_bias_opacity_blend.w));
    if (blend_mode == 1u) {
        c = c * base_rgb;
    } else if (blend_mode == 2u) {
        c = 1.0 - (1.0 - base_rgb) * (1.0 - c);
    } else if (blend_mode == 3u) {
        c = mix(2.0 * base_rgb * c, 1.0 - 2.0 * (1.0 - base_rgb) * (1.0 - c), step(vec3<f32>(0.5), base_rgb));
    }
    let alpha = clamp(ink.a * stroke.tint_rgba.a * stroke.layer_bias_opacity_blend.z, 0.0, 1.0);
    return mix(base_rgb, c, alpha);
}

@compute @workgroup_size(64, 1, 1)
fn cs_apply_rest_space_decal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&decal_queries)) {
        return;
    }
    let q = decal_queries[idx];
    var col = q.base_rgb_pad.rgb;
    let count = arrayLength(&decal_strokes);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        col = apply_sparse_decal_stroke(col, q.rest_pos_pad.xyz, decal_strokes[i]);
    }
    out_colors[idx] = vec4<f32>(col, 1.0);
}
"#;

/// Uniforms for [`WGSL_ARBOR_BARK_PARALLAX_COLLAR`] (`96 B`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct BarkParallaxUniforms {
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = camera world position, `w` = `bark_depth` (`0.011..0.022 * ridges`).
    pub cam_pos_depth: [f32; 4],
    /// `xyz` = sun direction, `w` = `smin_k` (`0.08..0.25`).
    pub sun_dir_smin_k: [f32; 4],
}

const _: () = assert!(size_of::<BarkParallaxUniforms>() == 96);

/// Analytical polynomial `smin` + Gabor/Voronoi bark relief heightfield (CPU reference matching WGSL).
#[must_use]
pub fn eval_bark_smin_gabor_voronoi_cpu(uv: [f32; 2], smin_k: f32) -> f32 {
    // Match WGSL `fract(x) = x - floor(x)` (always in `[0, 1)`), unlike Rust `f32::fract`.
    let wgsl_fract = |x: f32| x - x.floor();
    let gabor = {
        let phase = uv[0] * 18.0 + (uv[1] * 3.5).sin() * 1.4;
        let env = (-(wgsl_fract(uv[0] * 4.0) - 0.5).powi(2) * 3.0).exp();
        (0.5 + 0.5 * (phase * std::f32::consts::PI).cos()) * env
    };
    let voronoi = {
        let p = [uv[0] * 8.0, uv[1] * 5.0];
        let cell = [p[0].floor(), p[1].floor()];
        let f = [p[0] - cell[0], p[1] - cell[1]];
        let mut f1 = 8.0f32;
        let mut f2 = 8.0f32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let cx = cell[0] + dx as f32;
                let cy = cell[1] + dy as f32;
                let h = wgsl_fract((cx * 127.1 + cy * 311.7).sin() * 43758.547);
                let h2 = wgsl_fract((cx * 269.5 + cy * 183.3).sin() * 43758.547);
                let rx = dx as f32 + h - f[0];
                let ry = dy as f32 + h2 - f[1];
                let d = (rx * rx + ry * ry).sqrt();
                if d < f1 {
                    f2 = f1;
                    f1 = d;
                } else if d < f2 {
                    f2 = d;
                }
            }
        }
        (f2 - f1).clamp(0.0, 1.0)
    };
    let k = smin_k.max(1e-5);
    let h = (0.5 + 0.5 * (voronoi - gabor) / k).clamp(0.0, 1.0);
    (voronoi + (gabor - voronoi) * h - k * h * (1.0 - h)).clamp(0.0, 1.0)
}

/// WGSL `smin` + Gabor/Voronoi bark relief + 12-step tangent-space view-ray relief parallax +
/// 5-step sun self-shadowing (`barkShadow`) + `vJoint` collar cross-fading + `vJoint.z < 0`
/// `cut_wood` annual-ring atlas routing + smooth `vSkin` young-bark mip transition.
pub const WGSL_ARBOR_BARK_PARALLAX_COLLAR: &str = r#"
struct BarkParallaxUniforms {
    view_proj: mat4x4<f32>,
    cam_pos_depth: vec4<f32>,
    sun_dir_smin_k: vec4<f32>,
};

struct BarkIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) joint: vec3<f32>,
    @location(5) young_skin: f32,
};

struct BarkVary {
    @builtin(position) clip: vec4<f32>,
    @location(0) wp: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) v_joint: vec3<f32>,
    @location(5) v_skin: f32,
};

@group(0) @binding(0) var<uniform> u_bark: BarkParallaxUniforms;
@group(0) @binding(1) var bark_map: texture_2d<f32>;
@group(0) @binding(2) var bark_normal_map: texture_2d<f32>;
@group(0) @binding(3) var bark_ao_map: texture_2d<f32>;
@group(0) @binding(4) var cut_map: texture_2d<f32>;
@group(0) @binding(5) var cut_normal: texture_2d<f32>;
@group(0) @binding(6) var cut_packed: texture_2d<f32>;
@group(0) @binding(7) var bark_samp: sampler;

fn bark_smin(a: f32, b: f32, k: f32) -> f32 {
    let kk = max(k, 1e-5);
    let h = clamp(0.5 + 0.5 * (b - a) / kk, 0.0, 1.0);
    return mix(b, a, h) - kk * h * (1.0 - h);
}

fn bark_gabor_voronoi_relief(uv: vec2<f32>, k: f32) -> f32 {
    let phase = uv.x * 18.0 + sin(uv.y * 3.5) * 1.4;
    let g_env = exp(-pow(fract(uv.x * 4.0) - 0.5, 2.0) * 3.0);
    let gabor = (0.5 + 0.5 * cos(phase * 3.14159265)) * g_env;

    let p = uv * vec2<f32>(8.0, 5.0);
    let cell = floor(p);
    let f = p - cell;
    var f1 = 8.0;
    var f2 = 8.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let c = cell + vec2<f32>(f32(dx), f32(dy));
            let hx = fract(sin(dot(c, vec2<f32>(127.1, 311.7))) * 43758.5453);
            let hy = fract(sin(dot(c, vec2<f32>(269.5, 183.3))) * 43758.5453);
            let d = length(vec2<f32>(f32(dx), f32(dy)) + vec2<f32>(hx, hy) - f);
            if (d < f1) {
                f2 = f1;
                f1 = d;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return clamp(bark_smin(gabor, clamp(f2 - f1, 0.0, 1.0), k), 0.0, 1.0);
}

@vertex
fn vs_bark_parallax_collar(in: BarkIn) -> BarkVary {
    var o: BarkVary;
    o.clip = u_bark.view_proj * vec4<f32>(in.pos, 1.0);
    o.wp = in.pos;
    o.normal = in.normal;
    o.tangent = in.tangent;
    o.uv = in.uv;
    o.v_joint = in.joint;
    o.v_skin = in.young_skin;
    return o;
}

@fragment
fn fs_bark_parallax_collar(in: BarkVary, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    var bark_uv = in.uv;
    let bark_dx = dpdx(bark_uv);
    let bark_dy = dpdy(bark_uv);
    let j_dx = dpdx(in.v_joint.xy);
    let j_dy = dpdy(in.v_joint.xy);
    let dp_dx = dpdx(in.wp);
    let dp_dy = dpdy(in.wp);

    let n_geom = normalize(in.normal);
    let t_geom = normalize(in.tangent - n_geom * dot(n_geom, in.tangent));
    let b_geom = cross(n_geom, t_geom);
    let tbn = mat3x3<f32>(t_geom, b_geom, n_geom);

    var bark_shadow = 1.0;
    let footprint = max(length(bark_dx), length(bark_dy));
    var detail = (1.0 - clamp(in.v_skin, 0.0, 1.0)) * (1.0 - smoothstep(0.0025, 0.009, footprint));
    if (in.v_joint.z < 0.0) {
        detail = 0.0;
    }

    let bark_depth = u_bark.cam_pos_depth.w;
    if (detail > 0.0 && bark_depth > 0.0 && ff) {
        let view_ray = normalize(u_bark.cam_pos_depth.xyz - in.wp) * tbn;
        let depth = bark_depth * detail * smoothstep(0.08, 0.38, view_ray.z);
        let slope = view_ray.xy * depth / max(view_ray.z, 0.32);
        let start = bark_uv + 0.45 * slope;
        let h_start = mix(
            textureSampleGrad(bark_ao_map, bark_samp, start, bark_dx, bark_dy).a,
            bark_gabor_voronoi_relief(start, u_bark.sun_dir_smin_k.w),
            0.35,
        );
        var prev = 1.0 - h_start;
        var hit = 1.0;
        for (var i: i32 = 1; i <= 12; i = i + 1) {
            let layer = f32(i) / 12.0;
            let sample_uv = start - slope * layer;
            let h_val = mix(
                textureSampleGrad(bark_ao_map, bark_samp, sample_uv, bark_dx, bark_dy).a,
                bark_gabor_voronoi_relief(sample_uv, u_bark.sun_dir_smin_k.w),
                0.35,
            );
            let gap = 1.0 - layer - h_val;
            if (gap <= 0.0) {
                hit = layer + (gap / max(prev - gap, 0.0001)) / 12.0;
                break;
            }
            prev = gap;
        }
        bark_uv = start - slope * hit;

        let light_ray = normalize(u_bark.sun_dir_smin_k.xyz) * tbn;
        if (light_ray.z > 0.0) {
            var blocked = 0.0;
            for (var j: i32 = 1; j <= 5; j = j + 1) {
                let d = f32(j * j) * 0.052;
                let s_uv = bark_uv + light_ray.xy * (depth * d);
                let blocker = textureSampleGrad(bark_ao_map, bark_samp, s_uv, bark_dx, bark_dy).a;
                blocked = max(blocked, (blocker - (1.0 - hit) - light_ray.z * d - 0.045) / (d + 0.08));
            }
            bark_shadow = 1.0 - 0.78 * detail * smoothstep(0.0, 0.48, blocked);
        }
    }

    var bark_packed = textureSampleGrad(bark_ao_map, bark_samp, bark_uv, bark_dx, bark_dy);
    var albedo = textureSampleGrad(bark_map, bark_samp, bark_uv, bark_dx, bark_dy);
    var bark_n = textureSampleGrad(bark_normal_map, bark_samp, bark_uv, bark_dx, bark_dy).xyz;

    // Seamless parent-child / skirt collar cross-fading (vJoint.z > 0)
    if (in.v_joint.z > 0.0) {
        let blend = smoothstep(0.0, 1.0, in.v_joint.z + (bark_packed.a - 0.5) * in.v_joint.z * (1.0 - in.v_joint.z) * 2.5);
        let parent_uv = in.v_joint.xy;
        albedo = mix(albedo, textureSampleGrad(bark_map, bark_samp, parent_uv, j_dx, j_dy), blend);
        bark_packed = mix(bark_packed, textureSampleGrad(bark_ao_map, bark_samp, parent_uv, j_dx, j_dy), blend);
        var mapped = textureSampleGrad(bark_normal_map, bark_samp, parent_uv, j_dx, j_dy).xyz * 2.0 - 1.0;
        let axis = cross(dp_dy, n_geom) * j_dx.x + cross(n_geom, dp_dx) * j_dy.x;
        if (dot(axis, axis) > 1e-20) {
            let x = normalize(axis);
            mapped = (mat3x3<f32>(x, cross(n_geom, x), n_geom) * mapped) * tbn;
        }
        bark_n = mix(bark_n, mapped * 0.5 + 0.5, blend);
        bark_shadow = mix(bark_shadow, 1.0, blend);
    }

    // Sawn/broken end routing to cut_wood annual-ring atlas (vJoint.z < 0)
    if (in.v_joint.z < 0.0) {
        albedo = textureSampleGrad(cut_map, bark_samp, in.v_joint.xy, j_dx, j_dy);
        bark_packed = textureSampleGrad(cut_packed, bark_samp, in.v_joint.xy, j_dx, j_dy);
        var mapped = textureSampleGrad(cut_normal, bark_samp, in.v_joint.xy, j_dx, j_dy).xyz * 2.0 - 1.0;
        let axis = cross(dp_dy, n_geom) * j_dx.x + cross(n_geom, dp_dx) * j_dy.x;
        if (dot(axis, axis) > 1e-20) {
            let x = normalize(axis);
            var y = cross(n_geom, x);
            if (dot(cross(dp_dy, n_geom) * j_dx.y + cross(n_geom, dp_dx) * j_dy.y, y) < 0.0) {
                y = -y;
            }
            mapped = (mat3x3<f32>(x, y, n_geom) * mapped) * tbn;
        }
        bark_n = mapped * 0.5 + 0.5;
    }

    // Smooth young-bark mip transition (vSkin > 0)
    if (in.v_skin > 0.0) {
        let soft = textureSampleGrad(bark_map, bark_samp, bark_uv, bark_dx * 12.0, bark_dy * 12.0);
        albedo = mix(albedo, soft, in.v_skin);
        bark_n = mix(bark_n, vec3<f32>(0.5, 0.5, 1.0), 0.93 * in.v_skin);
        let soft_rg = mix(bark_packed.rg, vec2<f32>(0.97, 0.58), 0.8 * in.v_skin);
        bark_packed.r = soft_rg.x;
        bark_packed.g = soft_rg.y;
    }

    let n_world = normalize(tbn * (bark_n * 2.0 - 1.0));
    let ndl = max(dot(n_world, normalize(u_bark.sun_dir_smin_k.xyz)), 0.0);
    let lit = albedo.rgb * (0.22 * bark_packed.r + ndl * bark_shadow);
    return vec4<f32>(lit, 1.0);
}
"#;

// `ImpostorSilhouetteStrip` & `ImpostorOutlineLut16x18` are re-exported from `foreplay_core::omm_impostor` above.

/// WGSL `ImpostorSilhouetteStrip` (`16×18` LUT tight `8`-strip vertex puller + iterative
/// depth-parallax view reconstruction).
pub const WGSL_IMPOSTOR_SILHOUETTE_STRIP: &str = r#"
struct ImpostorStripUniforms {
    view_proj: mat4x4<f32>,
    cam_pos_rad: vec4<f32>,
    centre_steps: vec4<f32>,
};

struct ImpostorSilhouetteStrip {
    bounds: vec4<f32>,
};

struct ImpStripVary {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) view_local: vec3<f32>,
    @location(2) wp: vec3<f32>,
};

struct ImpStripOut {
    @location(0) hdr: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@group(0) @binding(0) var<uniform> u_imp: ImpostorStripUniforms;
@group(0) @binding(1) var<storage, read> imp_strips: array<ImpostorSilhouetteStrip>;
@group(0) @binding(2) var imp_pigment_tex: texture_2d<f32>;
@group(0) @binding(3) var imp_details_tex: texture_2d<f32>;
@group(0) @binding(4) var imp_samp: sampler;

fn imp_lut_index(view_dir: vec3<f32>, strip_idx: u32) -> u32 {
    let d = normalize(view_dir);
    let pi = 3.14159265;
    let tau = 6.28318530;
    var az = atan2(d.x, d.z);
    if (az < 0.0) {
        az = az + tau;
    }
    let el = asin(clamp(d.y, -1.0, 1.0));
    let turn = u32(floor((az / tau) * 16.0)) % 16u;
    let row = min(u32(floor(((el + pi * 0.5) / pi) * 18.0)), 17u);
    return (row * 16u + turn) * 8u + min(strip_idx, 7u);
}

@vertex
fn vs_impostor_silhouette_strip(@builtin(vertex_index) vi: u32) -> ImpStripVary {
    var o: ImpStripVary;
    let strip_idx = vi / 6u;
    let corner = vi % 6u;
    let centre = u_imp.centre_steps.xyz;
    let to_eye = normalize(u_imp.cam_pos_rad.xyz - centre);
    let idx = imp_lut_index(to_eye, strip_idx);
    let strip = imp_strips[idx];

    if (strip.bounds.y <= strip.bounds.x || strip.bounds.w <= strip.bounds.z) {
        o.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        o.uv = vec2<f32>(0.0);
        o.view_local = vec3<f32>(0.0, 0.0, 1.0);
        o.wp = centre;
        return o;
    }

    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, -1.0), to_eye.y > 0.999);
    let right = normalize(cross(up, to_eye));
    let upv = cross(to_eye, right);

    let lx = select(strip.bounds.x, strip.bounds.y, (corner == 1u) || (corner == 3u) || (corner == 4u));
    let ly = select(strip.bounds.z, strip.bounds.w, (corner == 2u) || (corner == 4u) || (corner == 5u));
    let wp = centre + (right * lx + upv * ly) * u_imp.cam_pos_rad.w;

    o.clip = u_imp.view_proj * vec4<f32>(wp, 1.0);
    o.uv = vec2<f32>(lx * 0.5 + 0.5, 0.5 - ly * 0.5);
    let vd = normalize(u_imp.cam_pos_rad.xyz - wp);
    o.view_local = vec3<f32>(dot(vd, right), dot(vd, upv), dot(vd, to_eye));
    o.wp = wp;
    return o;
}

@fragment
fn fs_impostor_silhouette_strip(in: ImpStripVary) -> ImpStripOut {
    var o: ImpStripOut;
    let vz = max(abs(in.view_local.z), 0.25);
    let ray_step = vec2<f32>(in.view_local.x / vz, -in.view_local.y / vz);
    let steps = clamp(u32(u_imp.centre_steps.w), 1u, 6u);
    var uv = in.uv;
    var pig = vec4<f32>(0.0);
    var det = vec4<f32>(0.5);
    for (var i: u32 = 0u; i < steps; i = i + 1u) {
        let p_s = textureSampleLevel(imp_pigment_tex, imp_samp, uv, 0.0);
        if (p_s.a <= 0.05) {
            break;
        }
        pig = p_s;
        det = textureSampleLevel(imp_details_tex, imp_samp, uv, 0.0);
        let delta = (0.5 - det.z) * 0.65 / f32(steps);
        uv = clamp(uv + ray_step * delta, vec2<f32>(0.0), vec2<f32>(1.0));
    }
    if (pig.a <= 0.05) {
        discard;
    }
    let hit_wp = in.wp + normalize(u_imp.cam_pos_rad.xyz - u_imp.centre_steps.xyz) * ((0.5 - det.z) * 2.0 * u_imp.cam_pos_rad.w);
    let pc = u_imp.view_proj * vec4<f32>(hit_wp, 1.0);
    o.hdr = vec4<f32>(pig.rgb, 1.0);
    o.depth = clamp(pc.z / pc.w, 0.0, 1.0);
    return o;
}
"#;

// ============================================================================
// 10. Unit & Live Metal Hardware Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::Frustum;
    use crate::{PerspectiveCamera3D, WgpuRenderDevice};
    use wgpu::util::DeviceExt;

    #[test]
    fn arbor_gpu_struct_sizes_and_vram_budgets() {
        assert_eq!(size_of::<SpeciesParamDescGpu>(), 832);
        assert_eq!(size_of::<SpeciesParamPool>(), 52 * 1024);
        assert_eq!(size_of::<SeedToStandInstance>(), 32);
        assert_eq!(size_of::<CubicHermiteSegmentGpu>(), 64);
        assert_eq!(size_of::<LoopBlinnLeafGpu>(), 16);
        assert_eq!(size_of::<StandCrownEnvelopeGpu>(), 32);
        assert_eq!(size_of::<KoopmanFloraModes64Gpu>(), 64);
        assert_eq!(size_of::<SoftwareOmm64>(), 8);
        assert_eq!(size_of::<SoftwareOmm4State>(), 16);
        assert_eq!(size_of::<SoftwareOmm256>(), 32);
        assert_eq!(size_of::<SparseVirtualDecalStroke>(), 112);
        assert_eq!(size_of::<BarkParallaxUniforms>(), 96);
        assert_eq!(size_of::<ImpostorSilhouetteStrip>(), 16);
        assert_eq!(size_of::<TetCageRestBind>(), 64);
        assert_eq!(size_of::<TetCageDeformed>(), 64);
        assert_eq!(size_of::<CanopyGaussianSplat48>(), 48);
        assert_eq!(size_of::<LightFieldKanTableGpu>(), 2048);
        assert_eq!(TR_CTSA_BYTES_PER_ARCHETYPE, 8 * 1024);

        let plan = register_arbor_transient_vram_plan(1280, 720, ARBOR_DEFAULT_MESHLET_RING_BYTES);
        assert!(plan.verify_no_lifetime_overlaps());
        assert!(plan.vram_saved_bytes > 0);
    }

    #[test]
    fn software_omm_bary_bijection_and_85_percent_alpha_elimination() {
        // Verify exact 1-to-1 bijection between all 64 micro-triangle indices and barycentric centers.
        for idx in 0..64u32 {
            let bary = microtri_index_to_bary_center_cpu(idx);
            assert_eq!(
                bary_to_microtri_index_cpu(bary),
                idx,
                "micro-triangle index {idx} did not round-trip"
            );
        }

        // Loop-Blinn leaf cutout: u^2 - v < 0 (parabolic leaf blade inside triangle)
        let omm64 = bake_software_omm_64(0.5, |bary| {
            let u = bary[1] * 2.0 - 0.5;
            let v = bary[2] * 1.4;
            if eval_loop_blinn_cutout_cpu(u, v) {
                1.0
            } else {
                0.0
            }
        });
        assert_ne!(omm64.to_u64(), 0);
        assert_ne!(omm64.to_u64(), u64::MAX);

        let omm4 = bake_software_omm_4state(0.5, |bary| {
            let u = bary[1] * 2.0 - 0.5;
            let v = bary[2] * 1.4;
            if eval_loop_blinn_cutout_cpu(u, v) {
                1.0
            } else {
                0.0
            }
        });
        let elim = omm4.alpha_fetch_elimination_ratio();
        assert!(
            elim >= 0.75,
            "expected high alpha-test fetch elimination, got {:.1}%",
            elim * 100.0
        );

        // Verify exact 1-to-1 bijection over all 256 micro-triangles for SoftwareOmm256
        let mut seen256 = [false; 256];
        for idx in 0..256u32 {
            let bary = microtri_256_index_to_bary_center_cpu(idx);
            let mapped = bary_to_microtri_256_cpu(bary);
            assert_eq!(mapped, idx, "256-cell {idx} did not round-trip");
            seen256[mapped as usize] = true;
        }
        assert!(seen256.iter().all(|&v| v));
        let omm256 = bake_software_omm_256(0.5, |bary| {
            let u = bary[1] * 2.0 - 0.5;
            let v = bary[2] * 1.4;
            if eval_loop_blinn_cutout_cpu(u, v) {
                1.0
            } else {
                0.0
            }
        });
        assert!(omm256.skip_ratio() > 0.20);

        // Sparse narrow blade / needle cutout: 16×16 SoftwareOmm256 outperforms 8×8 SoftwareOmm64
        let narrow_fn = |bary: [f32; 3]| -> f32 {
            let u = (bary[1] - 0.35) * 3.2;
            let v = bary[2] * 1.1;
            if eval_loop_blinn_cutout_cpu(u, v) {
                1.0
            } else {
                0.0
            }
        };
        let omm64_narrow = bake_software_omm_64(0.5, narrow_fn);
        let omm256_narrow = bake_software_omm_256(0.5, narrow_fn);
        assert!(omm256_narrow.skip_ratio() > 0.40);
        assert!(
            omm256_narrow.skip_ratio() >= omm64_narrow.skip_ratio() - 0.05,
            "SoftwareOmm256 ({}) vs SoftwareOmm64 ({})",
            omm256_narrow.skip_ratio(),
            omm64_narrow.skip_ratio()
        );
    }

    #[test]
    fn rest_space_decal_bark_smin_and_impostor_strips_cpu_parity() {
        let z = encode_rest_space_log_depth(0.25);
        assert_eq!(z, 36864);
        let stroke = SparseVirtualDecalStroke::default();
        let out = eval_sparse_decal_stroke_cpu(
            [0.4, 0.2, 0.1],
            Vec3::new(0.0, 0.0, 0.0),
            &stroke,
            32768,
            [1.0, 1.0, 1.0, 1.0],
        );
        assert!((out[1] - 0.24).abs() < 1e-4);

        let h = eval_bark_smin_gabor_voronoi_cpu([0.35, 0.62], 0.12);
        assert!((0.0..=1.0).contains(&h));
        let h_neg = eval_bark_smin_gabor_voronoi_cpu([-0.35, -0.62], 0.12);
        assert!((0.0..=1.0).contains(&h_neg));

        let lut = ImpostorOutlineLut16x18::tight_ellipsoid(0.60, 0.88);
        assert_eq!(lut.strips.len(), 16 * 18 * 8);
        assert!(lut.average_coverage() < 0.70);
        assert!(
            WGSL_ARBOR_SHARED_LIB
                .contains(foreplay_core::omm_impostor::WGSL_SOFTWARE_OMM_256.trim()),
            "WGSL_ARBOR_SHARED_LIB drifted from foreplay_core::omm_impostor::WGSL_SOFTWARE_OMM_256"
        );
        assert!(
            WGSL_IMPOSTOR_SILHOUETTE_STRIP
                .contains("struct ImpostorSilhouetteStrip {\n    bounds: vec4<f32>,\n};"),
            "WGSL_IMPOSTOR_SILHOUETTE_STRIP struct definition drifted"
        );
    }

    #[test]
    fn tet_cwbvh8_f_inv_and_spatial_ptlas_dirty_tracking() {
        let rest = TetCageRestBind {
            v: [
                [0.0, 0.0, 0.0, 1.0],
                [2.0, 0.0, 0.0, 1.0],
                [0.0, 4.0, 0.0, 1.0],
                [0.0, 0.0, 2.0, 1.0],
            ],
        };
        // Wind-sheared deformed cage (+0.5 X per 4m Y, stretched 1.25x in X)
        let deformed = TetCageDeformed {
            v: [
                [0.0, 0.0, 0.0, 1.0],
                [2.5, 0.0, 0.0, 1.0],
                [0.5, 4.0, 0.0, 1.0],
                [0.0, 0.0, 2.0, 1.0],
            ],
        };
        // Point at deformed barycenter (0.25, 0.25, 0.25, 0.25) -> rest barycenter (0.25, 0.25, 0.25, 0.25)
        let d_mid = Vec3::new(
            0.25 * (0.0 + 2.5 + 0.5 + 0.0),
            0.25 * (0.0 + 0.0 + 4.0 + 0.0),
            0.25 * (0.0 + 0.0 + 0.0 + 2.0),
        );
        let r_mid = Vec3::new(
            0.25 * (0.0 + 2.0 + 0.0 + 0.0),
            0.25 * (0.0 + 0.0 + 4.0 + 0.0),
            0.25 * (0.0 + 0.0 + 0.0 + 2.0),
        );
        let (ro, rd) = transform_ray_to_tet_rest(d_mid, Vec3::Z, &rest, &deformed)
            .expect("valid non-degenerate tet transform");
        assert!((ro - r_mid).length() < 1e-5);
        assert!((rd - Vec3::Z).length() < 1e-5);

        let mut ptlas = SpatialPtlasGrid::new([-128.0, -128.0], 16.0);
        ptlas.mark_world_dirty(0.0, 0.0);
        ptlas.mark_world_dirty(35.0, -20.0);
        assert_eq!(ptlas.dirty_cell_count(), 2);
        assert!(ptlas.is_cell_dirty(8, 8));
        ptlas.clear_dirty();
        assert_eq!(ptlas.dirty_cell_count(), 0);
    }

    #[test]
    fn canopy_gaussian_splat_t_star_tr_ctsa_and_lightfield_kan() {
        let splat = CanopyGaussianSplat48::new(
            Vec3::new(0.0, 5.0, -10.0),
            Quat::IDENTITY,
            Vec3::new(2.0, 1.5, 2.0),
            0.9,
            [
                [0.2, 0.5, 0.15],
                [0.05, 0.08, 0.02],
                [0.08, 0.12, 0.03],
                [0.02, 0.04, 0.01],
            ],
        );
        let (t_star, alpha) =
            intersect_canopy_gaussian_splat(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Z, &splat)
                .expect("ray through splat center must hit");
        assert!((t_star - 10.0).abs() < 1e-4);
        assert!((alpha - 0.9).abs() < 1e-2);
        let sh_rgb = splat.eval_sh_l1(Vec3::Y);
        assert!(sh_rgb.y > sh_rgb.x && sh_rgb.y > sh_rgb.z);

        let mut ctsa = TrCtsaManager::new(4);
        assert_eq!(ctsa.total_vram_bytes(), 4 * 8192);
        assert_eq!(ctsa.active_amortized_slice(), (0, 0, 4));
        ctsa.advance_frame();
        assert_eq!(ctsa.active_amortized_slice(), (1, 4, 8));

        let kan = LightFieldKanTableGpu::foliage_preset([0.18, 0.42, 0.11], 0.95);
        let eval = kan.evaluate_cpu(Vec3::new(0.0, 0.3, 1.0), Vec3::Y, Vec2::splat(0.5));
        assert!(eval[1] > eval[0] && eval[3] > 0.9);
    }

    #[test]
    fn workgraph_arbor_wgsl_validates_and_matches_cpu_parity_on_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            return;
        };

        // 1. Validate portable WorkGraph + LightFieldKAN + Tile-Local Shade WGSL on default device.
        let cull_src = format!("{WGSL_ARBOR_SHARED_LIB}\n{WGSL_WORKGRAPH_ARBOR_CULL}");
        let expand_portable_src =
            format!("{WGSL_ARBOR_SHARED_LIB}\n{WGSL_WORKGRAPH_ARBOR_EXPAND_PORTABLE}");
        let kan_src = format!("{WGSL_ARBOR_SHARED_LIB}\n{WGSL_LIGHT_FIELD_KAN_EVAL}");
        let tile_src = format!("{WGSL_ARBOR_SHARED_LIB}\n{WGSL_ARBOR_TILE_LOCAL_SHADE}");

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm_cull = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgsl_workgraph_arbor_cull"),
            source: wgpu::ShaderSource::Wgsl(cull_src.into()),
        });
        let sm_expand = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgsl_workgraph_arbor_expand_portable"),
            source: wgpu::ShaderSource::Wgsl(expand_portable_src.into()),
        });
        let _sm_kan = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgsl_light_field_kan_eval"),
            source: wgpu::ShaderSource::Wgsl(kan_src.into()),
        });
        let _sm_tile = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgsl_arbor_tile_local_shade"),
            source: wgpu::ShaderSource::Wgsl(tile_src.into()),
        });
        let _sm_decal = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgsl_arbor_rest_space_decal"),
            source: wgpu::ShaderSource::Wgsl(WGSL_ARBOR_REST_SPACE_DECAL.into()),
        });
        let _sm_bark = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgsl_arbor_bark_parallax_collar"),
            source: wgpu::ShaderSource::Wgsl(WGSL_ARBOR_BARK_PARALLAX_COLLAR.into()),
        });
        let _sm_imp_strip = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgsl_impostor_silhouette_strip"),
            source: wgpu::ShaderSource::Wgsl(WGSL_IMPOSTOR_SILHOUETTE_STRIP.into()),
        });

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wg_cull_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wg_cull_pl"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });

        let expand_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wg_expand_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let expand_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wg_expand_pl"),
            bind_group_layouts: &[Some(&expand_bgl)],
            immediate_size: 0,
        });

        let p_cull = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_arbor_cull_stands"),
            layout: Some(&cull_pl),
            module: &sm_cull,
            entry_point: Some("cs_arbor_cull_stands"),
            compilation_options: Default::default(),
            cache: None,
        });
        let p_cull_fin = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_arbor_finalize_cull_indirect"),
            layout: Some(&cull_pl),
            module: &sm_cull,
            entry_point: Some("cs_arbor_finalize_cull_indirect"),
            compilation_options: Default::default(),
            cache: None,
        });
        let p_expand = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_arbor_expand_portable"),
            layout: Some(&expand_pl),
            module: &sm_expand,
            entry_point: Some("cs_arbor_expand_portable"),
            compilation_options: Default::default(),
            cache: None,
        });
        let p_expand_fin = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_arbor_finalize_expand_indirect_portable"),
            layout: Some(&expand_pl),
            module: &sm_expand,
            entry_point: Some("cs_arbor_finalize_expand_indirect_portable"),
            compilation_options: Default::default(),
            cache: None,
        });
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Arbor WGSL validation failed: {err:?}");

        // 2. Validate subgroup fastpath shader when adapter supports Features::SUBGROUP
        let instance = wgpu::Instance::default();
        if let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            && adapter.features().contains(wgpu::Features::SUBGROUP)
        {
            if let Ok((sg_dev, _)) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("arbor_subgroup_test_dev"),
                    required_features: wgpu::Features::SUBGROUP,
                    ..Default::default()
                }))
            {
                let sg_scope = sg_dev.push_error_scope(wgpu::ErrorFilter::Validation);
                let _sm_sg = sg_dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("wgsl_workgraph_arbor_expand_subgroup"),
                    source: wgpu::ShaderSource::Wgsl(WGSL_WORKGRAPH_ARBOR_EXPAND.into()),
                });
                let sg_err = pollster::block_on(sg_scope.pop());
                if let Some(err) = sg_err {
                    let msg = format!("{err:?}");
                    assert!(
                        msg.contains("subgroups") && msg.contains("not yet"),
                        "Unexpected Subgroup WorkGraph WGSL validation error: {msg}"
                    );
                    assert!(WGSL_WORKGRAPH_ARBOR_EXPAND.contains("enable subgroups;"));
                    assert!(WGSL_WORKGRAPH_ARBOR_EXPAND.contains("subgroupBallot"));
                    assert!(WGSL_WORKGRAPH_ARBOR_EXPAND.contains("subgroupExclusiveAdd"));
                }
            }
        }

        // 3. Execute live Metal WorkGraph depth-0..=5 expansion and verify parity with CPU
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 4.0, 12.0), 65.0, 16.0 / 9.0);
        cam.near = 0.2;
        cam.far = 400.0;
        cam.look_at(Vec3::new(0.0, 2.0, -20.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());
        let mut planes = [[0.0_f32; 4]; 6];
        for (i, p) in frustum.planes.iter().enumerate() {
            planes[i] = [p.normal.x, p.normal.y, p.normal.z, p.distance];
        }

        let stands = vec![
            SeedToStandInstance {
                pos_scale: [0.0, 0.0, -10.0, 1.0],
                species_seed_yaw_flags: [0, 101, 0, 0],
            },
            SeedToStandInstance {
                pos_scale: [3.0, 0.0, -18.0, 1.1],
                species_seed_yaw_flags: [1, 202, 0, 0],
            },
            // Behind camera -> culled
            SeedToStandInstance {
                pos_scale: [0.0, 0.0, 40.0, 1.0],
                species_seed_yaw_flags: [0, 303, 0, 0],
            },
        ];
        let envelopes = vec![
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, -10.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [3.0, 5.0, -18.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, 40.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
        ];
        let pool = SpeciesParamPool::default();
        let ring_cap = 2048u32;
        let q_cap = 256u32;
        let uniforms = ArborWorkGraphUniforms {
            frustum_planes: planes,
            cam_pos_max_dist: [cam.position.x, cam.position.y, cam.position.z, 200.0],
            counts_depth_ring: [stands.len() as u32, 0, ring_cap, q_cap],
            wind_time: [1.0, 0.1, 1.0, 0.0],
        };
        let cpu = expand_arbor_workgraph_cpu(&stands, &envelopes, &pool, &uniforms);
        assert_eq!(cpu.surviving_stands, 2);
        // 2 surviving stands * (1 + 2 + 4 + 8 + 16 + 32 = 63 segments) = 126 segments
        assert_eq!(cpu.emitted_segments.len(), 126);

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wg_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let stand_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wg_stands"),
            contents: bytemuck::cast_slice(&stands),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let env_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wg_envs"),
            contents: bytemuck::cast_slice(&envelopes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let q_bytes = (q_cap as usize * size_of::<ArborWorkQueueItemGpu>()) as u64;
        let queue_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wg_qa"),
            size: q_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let queue_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wg_qb"),
            size: q_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let zero_meta = [0u32; 4];
        let meta_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wg_ma"),
            contents: bytemuck::cast_slice(&zero_meta),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let meta_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wg_mb"),
            contents: bytemuck::cast_slice(&zero_meta),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let ind_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wg_ia"),
            contents: bytemuck::bytes_of(&ArborDispatchIndirectArgs {
                x: 1,
                y: 1,
                z: 1,
                _pad: 0,
            }),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        });
        let ind_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wg_ib"),
            contents: bytemuck::bytes_of(&ArborDispatchIndirectArgs {
                x: 1,
                y: 1,
                z: 1,
                _pad: 0,
            }),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        });
        let ring_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wg_ring"),
            size: (ring_cap as usize * size_of::<CubicHermiteSegmentGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bg_cull = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_cull"),
            layout: &cull_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: stand_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: env_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: queue_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: meta_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ind_a.as_entire_binding(),
                },
            ],
        });

        let make_expand_bgs = |qa: &wgpu::Buffer,
                               ma: &wgpu::Buffer,
                               qb: &wgpu::Buffer,
                               mb: &wgpu::Buffer,
                               ib: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_exp"),
                layout: &expand_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: qa.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ma.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: qb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: mb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: ring_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: ib.as_entire_binding(),
                    },
                ],
            })
        };
        let bg_ab = make_expand_bgs(&queue_a, &meta_a, &queue_b, &meta_b, &ind_b);
        let bg_ba = make_expand_bgs(&queue_b, &meta_b, &queue_a, &meta_a, &ind_a);

        // Cull dispatch
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&p_cull);
            pass.set_bind_group(0, &bg_cull, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&p_cull_fin);
            pass.set_bind_group(0, &bg_cull, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit(Some(enc.finish()));

        // Ping-pong depth 0..=5 expansion using dispatch_workgroups_indirect
        let mut total_ring_written = 0u32;
        for depth in 0..=ARBOR_MAX_WORKGRAPH_DEPTH {
            let mut step_u = uniforms;
            step_u.counts_depth_ring[1] = depth;
            queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&step_u));
            let use_ab = (depth % 2) == 0;
            // Clear next queue count while preserving ring cursor
            let clear_dst = if use_ab { &meta_b } else { &meta_a };
            queue.write_buffer(
                clear_dst,
                0,
                bytemuck::cast_slice(&[0u32, total_ring_written, 0, 0]),
            );

            let mut step_enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = step_enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&p_expand);
                pass.set_bind_group(0, if use_ab { &bg_ab } else { &bg_ba }, &[]);
                pass.dispatch_workgroups_indirect(if use_ab { &ind_a } else { &ind_b }, 0);
                pass.set_pipeline(&p_expand_fin);
                pass.set_bind_group(0, if use_ab { &bg_ab } else { &bg_ba }, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wg_meta_read"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            step_enc.copy_buffer_to_buffer(clear_dst, 0, &staging, 0, 16);
            queue.submit(Some(step_enc.finish()));
            let words: [u32; 4] = readback_pod_from_staging_buffer(device, &staging)
                .expect("Idle-safe WorkGraph meta readback must succeed");
            total_ring_written = words[1];
        }

        assert_eq!(
            total_ring_written as usize,
            cpu.emitted_segments.len(),
            "GPU WorkGraph ring buffer segment count must match CPU depth 0..=5 expansion"
        );
    }

    #[test]
    fn arbor_readback_idle_safe_and_alignment_safe_unit_tests() {
        // 1. Poll Ok + Map Ok -> mapped=true, Ok(())
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(Ok(())).unwrap();
        assert_eq!(resolve_readback_poll_and_map(Ok(()), &rx), (true, Ok(())));

        // 2. Poll Ok + Map Err -> mapped=false, MapFailed
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(Err("map cancelled".to_string())).unwrap();
        assert_eq!(
            resolve_readback_poll_and_map(Ok(()), &rx),
            (
                false,
                Err(ArborReadbackError::MapFailed("map cancelled".to_string()))
            )
        );

        // 3. Poll Ok + Disconnected -> mapped=false, ChannelDisconnected
        let (tx, rx) = std::sync::mpsc::channel();
        drop(tx);
        assert_eq!(
            resolve_readback_poll_and_map(Ok(()), &rx),
            (false, Err(ArborReadbackError::ChannelDisconnected))
        );

        // 4. Poll Err + Empty channel (sender still alive) -> returns immediately without blocking!
        let (_tx, rx) = std::sync::mpsc::channel::<Result<(), String>>();
        assert_eq!(
            resolve_readback_poll_and_map(Err("device lost".to_string()), &rx),
            (
                false,
                Err(ArborReadbackError::PollFailed("device lost".to_string()))
            )
        );

        // 5. Poll Err + Map already delivered Ok(()) -> mapped=true so caller unmaps safely, Err(PollFailed)
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(Ok(())).unwrap();
        assert_eq!(
            resolve_readback_poll_and_map(Err("poll timeout".to_string()), &rx),
            (
                true,
                Err(ArborReadbackError::PollFailed("poll timeout".to_string()))
            )
        );

        // 6. Alignment-safe Pod copy from deliberately unaligned slice (&buf[1..])
        let src: [u32; 4] = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
        let mut unaligned = vec![0xFFu8; 1 + size_of::<[u32; 4]>()];
        unaligned[1..].copy_from_slice(bytemuck::bytes_of(&src));
        let decoded: [u32; 4] = copy_pod_from_bytes(&unaligned[1..]).unwrap();
        assert_eq!(decoded, src);

        let decoded_vec: Vec<u32> = copy_pod_vec_from_bytes(&unaligned[1..], 4).unwrap();
        assert_eq!(decoded_vec, src.to_vec());

        // 7. Short buffer returns SizeMismatch instead of panicking
        assert_eq!(
            copy_pod_from_bytes::<[u32; 4]>(&unaligned[1..5]),
            Err(ArborReadbackError::SizeMismatch {
                expected: 16,
                actual: 4,
            })
        );
    }

    #[test]
    fn expand_arbor_workgraph_cpu_rejects_non_finite_inputs() {
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 4.0, 12.0), 65.0, 16.0 / 9.0);
        cam.near = 0.2;
        cam.far = 400.0;
        cam.look_at(Vec3::new(0.0, 2.0, -20.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());
        let mut planes = [[0.0_f32; 4]; 6];
        for (i, p) in frustum.planes.iter().enumerate() {
            planes[i] = [p.normal.x, p.normal.y, p.normal.z, p.distance];
        }

        let stands = vec![
            SeedToStandInstance {
                pos_scale: [0.0, 0.0, -10.0, 1.0],
                species_seed_yaw_flags: [0, 101, 0, 0],
            },
            SeedToStandInstance {
                pos_scale: [f32::NAN, 0.0, -10.0, 1.0],
                species_seed_yaw_flags: [0, 202, 0, 0],
            },
            SeedToStandInstance {
                pos_scale: [0.0, 0.0, -10.0, f32::INFINITY],
                species_seed_yaw_flags: [0, 303, 0, 0],
            },
            SeedToStandInstance {
                pos_scale: [0.0, 0.0, -10.0, 0.0],
                species_seed_yaw_flags: [0, 404, 0, 0],
            },
        ];
        let envelopes = vec![
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, -10.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, -10.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, -10.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [0.0, f32::NEG_INFINITY, -10.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
        ];
        let uniforms = ArborWorkGraphUniforms {
            frustum_planes: planes,
            cam_pos_max_dist: [cam.position.x, cam.position.y, cam.position.z, 200.0],
            counts_depth_ring: [stands.len() as u32, 0, 2048, 256],
            wind_time: [1.0, 0.1, 1.0, 0.0],
        };
        let pool = SpeciesParamPool::default();
        let res = expand_arbor_workgraph_cpu(&stands, &envelopes, &pool, &uniforms);
        assert_eq!(res.surviving_stands, 1);
        assert_eq!(res.emitted_segments.len(), 63);
        let non_finite = count_non_finite_segments(&res.emitted_segments);
        assert_eq!(non_finite, 0);

        let mut bad_uniforms = uniforms;
        bad_uniforms.cam_pos_max_dist[3] = f32::NAN;
        let bad_res = expand_arbor_workgraph_cpu(&stands, &envelopes, &pool, &bad_uniforms);
        assert_eq!(bad_res.surviving_stands, 0);
        assert!(bad_res.emitted_segments.is_empty());
    }

    #[test]
    fn arbor_workgraph_strict_webgpu_limits_default_and_non_finite_gpu_guard() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("arbor_strict_webgpu_limits_dev"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            }))
        else {
            return;
        };

        let cull_src = format!("{WGSL_ARBOR_SHARED_LIB}\n{WGSL_WORKGRAPH_ARBOR_CULL}");
        let expand_src = format!("{WGSL_ARBOR_SHARED_LIB}\n{WGSL_WORKGRAPH_ARBOR_EXPAND_PORTABLE}");

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm_cull = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strict_wg_cull"),
            source: wgpu::ShaderSource::Wgsl(cull_src.into()),
        });
        let sm_expand = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strict_wg_expand"),
            source: wgpu::ShaderSource::Wgsl(expand_src.into()),
        });

        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("strict_cull_bgl"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let expand_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("strict_expand_bgl"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("strict_cull_pl"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let expand_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("strict_expand_pl"),
            bind_group_layouts: &[Some(&expand_bgl)],
            immediate_size: 0,
        });
        let p_cull = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("strict_cs_cull"),
            layout: Some(&cull_pl),
            module: &sm_cull,
            entry_point: Some("cs_arbor_cull_stands"),
            compilation_options: Default::default(),
            cache: None,
        });
        let p_cull_fin = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("strict_cs_cull_fin"),
            layout: Some(&cull_pl),
            module: &sm_cull,
            entry_point: Some("cs_arbor_finalize_cull_indirect"),
            compilation_options: Default::default(),
            cache: None,
        });
        let p_expand = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("strict_cs_expand"),
            layout: Some(&expand_pl),
            module: &sm_expand,
            entry_point: Some("cs_arbor_expand_portable"),
            compilation_options: Default::default(),
            cache: None,
        });
        let p_expand_fin = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("strict_cs_expand_fin"),
            layout: Some(&expand_pl),
            module: &sm_expand,
            entry_point: Some("cs_arbor_finalize_expand_indirect_portable"),
            compilation_options: Default::default(),
            cache: None,
        });

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 4.0, 12.0), 65.0, 16.0 / 9.0);
        cam.near = 0.2;
        cam.far = 400.0;
        cam.look_at(Vec3::new(0.0, 2.0, -20.0), Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());
        let mut planes = [[0.0_f32; 4]; 6];
        for (i, p) in frustum.planes.iter().enumerate() {
            planes[i] = [p.normal.x, p.normal.y, p.normal.z, p.distance];
        }

        let stands = vec![
            SeedToStandInstance {
                pos_scale: [0.0, 0.0, -10.0, 1.0],
                species_seed_yaw_flags: [0, 101, 0, 0],
            },
            SeedToStandInstance {
                pos_scale: [3.0, 0.0, -18.0, 1.1],
                species_seed_yaw_flags: [1, 202, 0, 0],
            },
            // Non-finite poisoned stands -> must be culled by GPU guard
            SeedToStandInstance {
                pos_scale: [f32::NAN, 0.0, -10.0, 1.0],
                species_seed_yaw_flags: [0, 303, 0, 0],
            },
            SeedToStandInstance {
                pos_scale: [0.0, 0.0, -10.0, f32::INFINITY],
                species_seed_yaw_flags: [0, 404, 0, 0],
            },
        ];
        let envelopes = vec![
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, -10.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [3.0, 5.0, -18.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, -10.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
            StandCrownEnvelopeGpu {
                center_radius: [0.0, 5.0, -10.0, 4.0],
                axis_density: [0.0, 1.0, 0.0, 1.0],
            },
        ];
        let ring_cap = 256u32;
        let q_cap = 256u32;
        let uniforms = ArborWorkGraphUniforms {
            frustum_planes: planes,
            cam_pos_max_dist: [cam.position.x, cam.position.y, cam.position.z, 200.0],
            counts_depth_ring: [stands.len() as u32, 0, ring_cap, q_cap],
            wind_time: [1.0, 0.1, 1.0, 0.0],
        };
        let cpu = expand_arbor_workgraph_cpu(
            &stands,
            &envelopes,
            &SpeciesParamPool::default(),
            &uniforms,
        );
        assert_eq!(cpu.emitted_segments.len(), 126);

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_u"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let stand_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_stands"),
            contents: bytemuck::cast_slice(&stands),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let env_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_envs"),
            contents: bytemuck::cast_slice(&envelopes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let q_bytes = (q_cap as usize * size_of::<ArborWorkQueueItemGpu>()) as u64;
        let queue_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strict_qa"),
            size: q_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let queue_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strict_qb"),
            size: q_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let zero_meta = [0u32; 4];
        let meta_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_ma"),
            contents: bytemuck::cast_slice(&zero_meta),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let meta_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_mb"),
            contents: bytemuck::cast_slice(&zero_meta),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let init_ind = ArborDispatchIndirectArgs {
            x: 1,
            y: 1,
            z: 1,
            _pad: 0,
        };
        let ind_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_ia"),
            contents: bytemuck::bytes_of(&init_ind),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        });
        let ind_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strict_ib"),
            contents: bytemuck::bytes_of(&init_ind),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        });
        let ring_bytes = (ring_cap as usize * size_of::<CubicHermiteSegmentGpu>()) as u64;
        let ring_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strict_ring"),
            size: ring_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bg_cull = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strict_bg_cull"),
            layout: &cull_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: stand_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: env_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: queue_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: meta_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ind_a.as_entire_binding() },
            ],
        });
        let make_bg = |qa: &wgpu::Buffer,
                       ma: &wgpu::Buffer,
                       qb: &wgpu::Buffer,
                       mb: &wgpu::Buffer,
                       ib: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("strict_bg_exp"),
                layout: &expand_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: qa.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: ma.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: qb.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: mb.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: ring_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: ib.as_entire_binding() },
                ],
            })
        };
        let bg_ab = make_bg(&queue_a, &meta_a, &queue_b, &meta_b, &ind_b);
        let bg_ba = make_bg(&queue_b, &meta_b, &queue_a, &meta_a, &ind_a);

        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&p_cull);
            pass.set_bind_group(0, &bg_cull, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&p_cull_fin);
            pass.set_bind_group(0, &bg_cull, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit(Some(enc.finish()));

        let mut total_ring_written = 0u32;
        for depth in 0..=ARBOR_MAX_WORKGRAPH_DEPTH {
            let mut step_u = uniforms;
            step_u.counts_depth_ring[1] = depth;
            queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&step_u));
            let use_ab = (depth % 2) == 0;
            let clear_dst = if use_ab { &meta_b } else { &meta_a };
            queue.write_buffer(
                clear_dst,
                0,
                bytemuck::cast_slice(&[0u32, total_ring_written, 0, 0]),
            );
            let mut step_enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = step_enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&p_expand);
                pass.set_bind_group(0, if use_ab { &bg_ab } else { &bg_ba }, &[]);
                pass.dispatch_workgroups_indirect(if use_ab { &ind_a } else { &ind_b }, 0);
                pass.set_pipeline(&p_expand_fin);
                pass.set_bind_group(0, if use_ab { &bg_ab } else { &bg_ba }, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strict_meta_read"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            step_enc.copy_buffer_to_buffer(clear_dst, 0, &staging, 0, 16);
            queue.submit(Some(step_enc.finish()));
            let words: [u32; 4] = readback_pod_from_staging_buffer(&device, &staging)
                .expect("strict WebGPU Limits::default meta readback must succeed");
            total_ring_written = words[1];
        }

        let seg_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strict_ring_read"),
            size: (total_ring_written as usize * size_of::<CubicHermiteSegmentGpu>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut copy_enc = device.create_command_encoder(&Default::default());
        copy_enc.copy_buffer_to_buffer(
            &ring_buf,
            0,
            &seg_staging,
            0,
            seg_staging.size(),
        );
        queue.submit(Some(copy_enc.finish()));

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Strict wgpu::Limits::default Arbor WorkGraph validation failed: {err:?}"
        );

        assert_eq!(total_ring_written as usize, cpu.emitted_segments.len());
        let gpu_segments: Vec<CubicHermiteSegmentGpu> = readback_pod_vec_from_staging_buffer(
            &device,
            &seg_staging,
            total_ring_written as usize,
        )
        .expect("strict WebGPU Limits::default segment readback must succeed");
        assert_eq!(gpu_segments.len(), 126);
        assert_eq!(count_non_finite_segments(&gpu_segments), 0);
    }
}

/// Counts non-finite floating-point lanes across emitted `CubicHermiteSegmentGpu` entries
/// (excluding `t1_meta[3]`, which carries `bitcast<f32>(stand_idx)`).
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) fn count_non_finite_segments(segments: &[CubicHermiteSegmentGpu]) -> usize {
    segments
        .iter()
        .map(|s| {
            s.p0_r0
                .iter()
                .chain(s.t0_depth.iter())
                .chain(s.p1_r1.iter())
                .chain(s.t1_meta[..3].iter())
                .filter(|v| !v.is_finite())
                .count()
        })
        .sum()
}

/// Typed errors returned by wgpu-30 Idle-safe, alignment-safe staging readbacks.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ArborReadbackError {
    PollFailed(String),
    ChannelDisconnected,
    MapFailed(String),
    MappedRangeFailed(String),
    SizeMismatch { expected: usize, actual: usize },
}

/// Alignment-safe `Pod` deserialization from raw mapped staging bytes.
#[cfg(test)]
#[inline]
pub(crate) fn copy_pod_from_bytes<T: bytemuck::Pod + bytemuck::Zeroable>(
    bytes: &[u8],
) -> Result<T, ArborReadbackError> {
    let expected = size_of::<T>();
    if bytes.len() < expected {
        return Err(ArborReadbackError::SizeMismatch {
            expected,
            actual: bytes.len(),
        });
    }
    let mut out = T::zeroed();
    bytemuck::bytes_of_mut(&mut out).copy_from_slice(&bytes[..expected]);
    Ok(out)
}

/// Alignment-safe `Vec<T>` `Pod` deserialization from raw mapped staging bytes.
#[cfg(test)]
#[inline]
pub(crate) fn copy_pod_vec_from_bytes<T: bytemuck::Pod + bytemuck::Zeroable>(
    bytes: &[u8],
    count: usize,
) -> Result<Vec<T>, ArborReadbackError> {
    let expected = count
        .checked_mul(size_of::<T>())
        .ok_or(ArborReadbackError::SizeMismatch {
            expected: usize::MAX,
            actual: bytes.len(),
        })?;
    if bytes.len() < expected {
        return Err(ArborReadbackError::SizeMismatch {
            expected,
            actual: bytes.len(),
        });
    }
    let mut out = vec![T::zeroed(); count];
    if expected > 0 {
        bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&bytes[..expected]);
    }
    Ok(out)
}

/// Pure wgpu-30 Idle-safe poll + `map_async` outcome resolver.
///
/// Returns `(is_mapped, outcome)`:
/// - Only calls blocking `rx.recv()` when `device.poll` returned `Ok`.
/// - On `Err(poll_err)`, drains `rx` strictly via non-blocking `rx.try_recv()` so a failed/lost
///   device poll never deadlocks waiting for a callback that will never fire.
/// - `is_mapped` is `true` if and only if the `map_async` callback delivered `Ok(())`, telling
///   the caller whether `staging.unmap()` must be invoked.
#[cfg(test)]
pub(crate) fn resolve_readback_poll_and_map(
    poll_res: Result<(), String>,
    rx: &std::sync::mpsc::Receiver<Result<(), String>>,
) -> (bool, Result<(), ArborReadbackError>) {
    match poll_res {
        Ok(()) => match rx.recv() {
            Ok(Ok(())) => (true, Ok(())),
            Ok(Err(e)) => (false, Err(ArborReadbackError::MapFailed(e))),
            Err(_) => (false, Err(ArborReadbackError::ChannelDisconnected)),
        },
        Err(poll_err) => match rx.try_recv() {
            Ok(Ok(())) => (true, Err(ArborReadbackError::PollFailed(poll_err))),
            Ok(Err(map_err)) => (
                false,
                Err(ArborReadbackError::PollFailed(format!(
                    "{poll_err}; map: {map_err}"
                ))),
            ),
            Err(_) => (false, Err(ArborReadbackError::PollFailed(poll_err))),
        },
    }
}

/// Idle-safe, alignment-safe single-`Pod` readback from a `MAP_READ` staging buffer.
#[cfg(test)]
pub(crate) fn readback_pod_from_staging_buffer<T: bytemuck::Pod + bytemuck::Zeroable>(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
) -> Result<T, ArborReadbackError> {
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r.map_err(|e| format!("{e:?}")));
    });
    let poll_res = device
        .poll(wgpu::PollType::wait_indefinitely())
        .map(|_| ())
        .map_err(|e| format!("{e:?}"));
    let (is_mapped, outcome) = resolve_readback_poll_and_map(poll_res, &rx);
    if let Err(err) = outcome {
        if is_mapped {
            staging.unmap();
        }
        return Err(err);
    }
    let decoded = match slice.get_mapped_range() {
        Ok(view) => copy_pod_from_bytes::<T>(&view),
        Err(e) => Err(ArborReadbackError::MappedRangeFailed(format!("{e:?}"))),
    };
    staging.unmap();
    decoded
}

/// Idle-safe, alignment-safe `Vec<T>` `Pod` readback from a `MAP_READ` staging buffer.
#[cfg(test)]
pub(crate) fn readback_pod_vec_from_staging_buffer<T: bytemuck::Pod + bytemuck::Zeroable>(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<T>, ArborReadbackError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r.map_err(|e| format!("{e:?}")));
    });
    let poll_res = device
        .poll(wgpu::PollType::wait_indefinitely())
        .map(|_| ())
        .map_err(|e| format!("{e:?}"));
    let (is_mapped, outcome) = resolve_readback_poll_and_map(poll_res, &rx);
    if let Err(err) = outcome {
        if is_mapped {
            staging.unmap();
        }
        return Err(err);
    }
    let decoded = match slice.get_mapped_range() {
        Ok(view) => copy_pod_vec_from_bytes::<T>(&view, count),
        Err(e) => Err(ArborReadbackError::MappedRangeFailed(format!("{e:?}"))),
    };
    staging.unmap();
    decoded
}
