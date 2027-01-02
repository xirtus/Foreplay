// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Unified GPU-driven indirect 10,000-person finished-`GENNY` crowd renderer
//! (`foreplay-render::crowd_renderer`, `MPL-2.0`, `xirtus/Foreplay#1056`).
//!
//! Composes `S0` (`crowd_lod`), `S2` (`crowd_archetype`), and `S3` (`crowd_impostor`)
//! into one `#![forbid(unsafe_code)]`, zero-per-frame-allocation, zero-mid-frame-readback
//! hardware Metal / Vulkan / DX12 / WebGPU pipeline:
//! - **Unified 3D Skinned Geometry:** All `K` finished `GENNY` archetypes × 3 3D LOD
//!   tiers (`HeroLod0`, `NearLod1`, `CrowdLod2`) packed into one vertex buffer + one
//!   index buffer, rendered in `K × 3` indirect draw calls (`12` draws for `K = 4`).
//! - **Shared GPU Pose Atlas ("One Pose Serves Many"):** `222` bones × `4` gait cycles
//!   × `16` frames × `48 B` affine `3×4` + cloth-fold sway table (`~667 KiB` VRAM).
//! - **GPU Compute Culling, Hysteresis LOD, Dual-Emission Blue-Noise Cross-Fade &
//!   Stream Compaction (`CROWD_CULL_COMPACT_WGSL`):** Exact 6-plane frustum sphere test,
//!   projected screen-height / distance LOD classification, hysteresis + `SwapMaskContext`
//!   gating, `4.0 m` dual-emission stochastic cross-fade, and atomic per-bucket stream
//!   compaction with zero sorting pass.
//! - **Unified Depth-Tested Render Pass:**
//!   1. Sunlit Mediterranean sky dome & travertine town-square plaza matching
//!      [`CrowdLightingUniforms`].
//!   2. `K × 3` indirect 3D skinned draws (`CROWD_SKINNED_3D_WGSL`) shaded via
//!      [`CROWD_SHARED_LIGHTING_WGSL`] (`shade_crowd_surface`) and
//!      [`CROWD_BLUE_NOISE_WGSL`].
//!   3. `1` single indirect draw call for ALL `ImpostorLod3` people via
//!      [`CrowdImpostorPipeline::encode_draw_indirect`] sharing the exact same depth
//!      buffer, lighting uniforms, and complementary blue-noise dither partition.

#![forbid(unsafe_code)]

use std::mem::size_of;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use foreplay_persona::crowd_archetype::{
    CrowdLodMesh, CrowdPoseAtlas, CrowdSkinnedVertex, FinishedArchetypeBank,
};
use foreplay_persona::crowd_lod::{
    CrowdLodPolicy, CrowdPersonDescriptor, CrowdPopulationLayout, DEFAULT_REFERENCE_HEIGHT_M,
    DEFAULT_REFERENCE_VFOV_RAD, GAIT_STROLL, SwapMaskContext,
};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::PerspectiveCamera3D;
use crate::crowd_impostor::{
    CROWD_BLUE_NOISE_WGSL, CROWD_SHARED_LIGHTING_WGSL, CrowdImpostorArchetypeMeta,
    CrowdImpostorAtlas, CrowdImpostorCameraUniforms, CrowdImpostorInstanceGpu,
    CrowdImpostorPipeline, CrowdLightingUniforms,
};

/// Compute workgroup size for [`CROWD_CULL_COMPACT_WGSL`].
pub const CROWD_CULL_WORKGROUP_SIZE: u32 = 64;

/// Maximum archetype count supported by 8-bit `bucket_and_slot` packing (`85 * 3 = 255 <= 255`).
pub const MAX_CROWD_ARCHETYPES: usize = 85;

/// Maximum person capacity supported by `slot << 10u` (`2^22`) and `dispatch_workgroups` (`65535 * 64`).
pub const MAX_CROWD_PEOPLE_CAPACITY: usize = 2_000_000;

/// Number of 3D skinned LOD tiers per archetype (`HeroLod0`, `NearLod1`, `CrowdLod2`).
pub const CROWD_3D_TIERS: usize = 3;

/// Default offscreen render width (`1280×720` HD proof resolution).
pub const DEFAULT_CROWD_RENDER_WIDTH: u32 = 1280;

/// Default offscreen render height (`1280×720` HD proof resolution).
pub const DEFAULT_CROWD_RENDER_HEIGHT: u32 = 720;

/// Default persistent GPU capacity for people (`10,000`).
pub const DEFAULT_CROWD_MAX_PEOPLE: usize = 10_000;

/// Maximum finite magnitude representable in IEEE-754 binary16 (`Rgba16Float`).
pub const CROWD_HDR_F16_MAX_FINITE: f32 = 65_504.0;

/// Portrait surface flag matching `rays_house::denoiser::PORTRAIT_FLAG_SKIN`.
pub const CROWD_PORTRAIT_FLAG_SKIN: u32 = 1 << 0;
/// Portrait surface flag matching `rays_house::denoiser::PORTRAIT_FLAG_LOCKED_TEXT`.
pub const CROWD_PORTRAIT_FLAG_LOCKED_TEXT: u32 = 1 << 1;
/// Portrait surface flag matching `rays_house::denoiser::PORTRAIT_FLAG_EYE_IRIS`.
pub const CROWD_PORTRAIT_FLAG_EYE_IRIS: u32 = 1 << 2;
/// Portrait surface flag matching `rays_house::denoiser::PORTRAIT_FLAG_HAIR`.
pub const CROWD_PORTRAIT_FLAG_HAIR: u32 = 1 << 3;

const _: () = {
    assert!(CROWD_PORTRAIT_FLAG_SKIN == crate::rays_house::denoiser::PORTRAIT_FLAG_SKIN);
    assert!(
        CROWD_PORTRAIT_FLAG_LOCKED_TEXT == crate::rays_house::denoiser::PORTRAIT_FLAG_LOCKED_TEXT
    );
    assert!(CROWD_PORTRAIT_FLAG_EYE_IRIS == crate::rays_house::denoiser::PORTRAIT_FLAG_EYE_IRIS);
    assert!(CROWD_PORTRAIT_FLAG_HAIR == crate::rays_house::denoiser::PORTRAIT_FLAG_HAIR);
};

/// Maximum roughness stored in the fractional lane of `portrait_guide.w` (`63 / 64`).
/// Guarantees exact integer `flags` recovery in `f16` across the full `0..=15` flag range.
const CROWD_GUIDE_ROUGH_MAX: f32 = 0.984_375;

/// Uninitialized `prev_tier` sentinel stored in `CrowdPersonGpu::arch_cycle_tier_flags[2]`
/// so frame 0 snaps cleanly to `classify_raw_tier(eff_dist)` without triggering deferral.
pub const CROWD_TIER_UNINITIALIZED: u32 = 0xFFFF_FFFF;

/// Crowd rendering mode controlling LOD selection inside [`CROWD_CULL_COMPACT_WGSL`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RenderMode {
    /// Full 4-tier GPU LOD (`HeroLod0` / `NearLod1` / `CrowdLod2` / `ImpostorLod3`) with
    /// `4.0 m` dual-emission blue-noise cross-fade and hysteresis/swap-masking.
    #[default]
    FastMultiTier = 0,
    /// Skips LOD downgrade and renders every frustum-visible person at full `HeroLod0`
    /// (`97k–171k` tris each) for honest apples-to-apples reference parity & speedup gates.
    ReferenceFullHero = 1,
}

/// Configuration for constructing a [`CrowdRenderer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdRendererConfig {
    /// Offscreen viewport width in pixels.
    pub width: u32,
    /// Offscreen viewport height in pixels.
    pub height: u32,
    /// Initial persistent GPU person capacity (grows geometrically only if exceeded).
    pub max_people: usize,
    /// Render target color format (default `Rgba8UnormSrgb` so linear `shade_crowd_surface`
    /// radiance converts automatically via hardware sRGB OETF to display-ready RGBA8).
    pub color_format: wgpu::TextureFormat,
    /// Shared crowd LOD thresholds, hysteresis margins, and cross-fade band width.
    pub lod_policy: CrowdLodPolicy,
    /// Shared sunlit sky/sun/ground lighting uniforms.
    pub lighting: CrowdLightingUniforms,
    /// Opt-in linear `Rgba16Float` HDR + `Rgba16Float` Portrait Guide MRT render mode.
    ///
    /// When `false` (default), zero extra textures, buffers, bind groups, or pipelines are
    /// allocated and the default `Rgba8Unorm`/`Rgba8UnormSrgb` path runs with zero overhead.
    pub enable_hdr_portrait_mrt: bool,
}

impl Default for CrowdRendererConfig {
    fn default() -> Self {
        Self {
            width: DEFAULT_CROWD_RENDER_WIDTH,
            height: DEFAULT_CROWD_RENDER_HEIGHT,
            max_people: DEFAULT_CROWD_MAX_PEOPLE,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            lod_policy: CrowdLodPolicy::default(),
            lighting: CrowdLightingUniforms::default(),
            enable_hdr_portrait_mrt: false,
        }
    }
}

/// Silicon-native `32`-byte (`-50%` vs `64 B`) GPU skinned vertex — 2 vertices per 64 B
/// cache line with hardware-decoded `Float16x4` normal, sRGB-encoded `Unorm8x4` albedo+mat,
/// `Uint8x4` bone indices (`bone_count <= 255`), and `Unorm8x4` normalized skin weights.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CrowdSkinnedVertexGpu {
    pub position: [f32; 3],
    pub normal_f16: [u16; 4],
    pub color_mat: [u8; 4],
    pub joints: [u8; 4],
    pub weights: [u8; 4],
}

const _: () = assert!(size_of::<CrowdSkinnedVertexGpu>() == 32);

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
    let x = c.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn quantize_weights_unorm8(w: [f32; 4]) -> [u8; 4] {
    let mut sum_f = 0.0_f32;
    let mut clean = [0.0_f32; 4];
    for k in 0..4 {
        if w[k].is_finite() && w[k] > 0.0 {
            clean[k] = w[k];
            sum_f += w[k];
        }
    }
    if sum_f <= 1e-8 {
        return [255, 0, 0, 0];
    }
    let inv = 255.0 / sum_f;
    let mut out = [0u8; 4];
    let mut total = 0i32;
    let mut max_k = 0usize;
    let mut max_w = -1.0_f32;
    for k in 0..4 {
        if clean[k] > max_w {
            max_w = clean[k];
            max_k = k;
        }
        let q = (clean[k] * inv).round().clamp(0.0, 255.0) as u8;
        out[k] = q;
        total += i32::from(q);
    }
    let adjusted = (i32::from(out[max_k]) + (255 - total)).clamp(0, 255) as u8;
    out[max_k] = adjusted;
    out
}

impl From<&CrowdSkinnedVertex> for CrowdSkinnedVertexGpu {
    #[inline]
    fn from(v: &CrowdSkinnedVertex) -> Self {
        let mat_bits = v.material_kind.min(3) as u8;
        Self {
            position: v.position,
            normal_f16: [
                crate::crowd_impostor::f32_to_f16_bits(v.normal[0]),
                crate::crowd_impostor::f32_to_f16_bits(v.normal[1]),
                crate::crowd_impostor::f32_to_f16_bits(v.normal[2]),
                0,
            ],
            color_mat: [
                linear_to_srgb_u8(v.color[0]),
                linear_to_srgb_u8(v.color[1]),
                linear_to_srgb_u8(v.color[2]),
                mat_bits,
            ],
            joints: [
                v.joints[0].min(255) as u8,
                v.joints[1].min(255) as u8,
                v.joints[2].min(255) as u8,
                v.joints[3].min(255) as u8,
            ],
            weights: quantize_weights_unorm8(v.weights),
        }
    }
}

/// `96`-byte persistent per-person GPU state stored in `b_people` (`read_write` in compute).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CrowdPersonGpu {
    /// `[world_x, world_y, world_z, yaw_rad]`.
    pub world_pos_yaw: [f32; 4],
    /// `[height_scale, width_scale, base_gait_phase, instance_seed]`.
    pub scale_phase_seed: [f32; 4],
    /// `[archetype_id, gait_cycle, prev_tier, flags]`.
    pub arch_cycle_tier_flags: [u32; 4],
    /// `[skin_rel_tint_r, skin_rel_tint_g, skin_rel_tint_b, cloth_fold_scale]`.
    pub skin_tint_fold: [f32; 4],
    /// `[hair_rel_tint_r, hair_rel_tint_g, hair_rel_tint_b, gait_speed]`.
    pub hair_tint_speed: [f32; 4],
    /// `[cloth_rel_tint_r, cloth_rel_tint_g, cloth_rel_tint_b, reserved]`.
    pub cloth_tint_pad: [f32; 4],
}

const _: () = assert!(size_of::<CrowdPersonGpu>() == 96);

impl CrowdPersonGpu {
    /// Converts a deterministic [`CrowdPersonDescriptor`] into a tint-matched GPU crowd
    /// person aligned identically with both 3D skinned meshes and `CrowdImpostorAtlas`.
    #[must_use]
    pub fn from_descriptor(
        desc: &CrowdPersonDescriptor,
        bank: &FinishedArchetypeBank,
        atlas: &CrowdImpostorAtlas,
    ) -> Self {
        let arch_id = bank.archetype_index_for_cast(desc.cast_index) as u32;
        let meta = &atlas.archetypes[(arch_id as usize) % atlas.archetypes.len()];
        let skin_tint = CrowdImpostorArchetypeMeta::relative_tint(desc.skin_tint, meta.base_skin_rgb);
        let hair_tint = CrowdImpostorArchetypeMeta::relative_tint(desc.hair_tint, meta.base_hair_rgb);
        // Desaturate and bound relative cloth multiplier so multi-garment outfits
        // (white shirt + dark trousers) shift naturally into GENNY's garment palette
        // without clipping channels into neon magenta/cyan, identically for 3D and impostors.
        let raw_cloth =
            CrowdImpostorArchetypeMeta::relative_tint(desc.cloth_tint, meta.base_cloth_rgb);
        let cloth_lum = 0.2126 * raw_cloth[0] + 0.7152 * raw_cloth[1] + 0.0722 * raw_cloth[2];
        let cloth_tint = [
            (0.45 + 0.55 * (cloth_lum + (raw_cloth[0] - cloth_lum) * 0.58)).clamp(0.42, 1.48),
            (0.45 + 0.55 * (cloth_lum + (raw_cloth[1] - cloth_lum) * 0.58)).clamp(0.42, 1.48),
            (0.45 + 0.55 * (cloth_lum + (raw_cloth[2] - cloth_lum) * 0.58)).clamp(0.42, 1.48),
        ];
        Self {
            world_pos_yaw: [
                desc.position[0],
                desc.position[1],
                desc.position[2],
                desc.yaw_rad,
            ],
            scale_phase_seed: [
                desc.height_scale,
                desc.width_scale,
                desc.gait_phase,
                desc.person_id as f32,
            ],
            arch_cycle_tier_flags: [
                arch_id,
                u32::from(desc.gait_cycle_id),
                CROWD_TIER_UNINITIALIZED,
                0,
            ],
            skin_tint_fold: [skin_tint[0], skin_tint[1], skin_tint[2], 1.0],
            hair_tint_speed: [hair_tint[0], hair_tint[1], hair_tint[2], desc.gait_speed],
            cloth_tint_pad: [cloth_tint[0], cloth_tint[1], cloth_tint[2], 0.0],
        }
    }

    /// Tags this person to skin from a live
    /// [`InstinctSkinPalettePass`](crate::instinct_skin_palette::InstinctSkinPalettePass) slot
    /// (`Some(s)` -> `s.saturating_add(1)` stored in `arch_cycle_tier_flags[3]`), or from the
    /// baked [`CrowdPoseAtlas`] (`None` -> `0`).
    #[inline]
    #[must_use]
    pub fn with_live_pose_slot(mut self, slot: Option<u32>) -> Self {
        self.arch_cycle_tier_flags[3] = match slot {
            None => 0,
            Some(s) => s.saturating_add(1),
        };
        self
    }
}

/// Compact HiGS-style `48`-byte (`-40%` vs `80 B`) GPU-compacted 3D skinned instance
/// emitted by [`CROWD_CULL_COMPACT_WGSL`] using WGSL `pack2x16float` / `unpack2x16float`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CrowdSkinnedInstanceGpu {
    /// `[world_x, world_y, world_z, yaw_rad]` (full `f32` precision).
    pub world_pos_yaw: [f32; 4],
    /// `[pack2x16f(height_scale, width_scale), gait_phase.to_bits(), (cycle & 0x3FFF) | ((fade_mode & 0x3) << 14) | (f16(fade_t) << 16), pack2x16f(cloth_fold_amp, cloth_b)]`.
    pub scale_phase_cycle_fade: [u32; 4],
    /// `[pack2x16f(skin_r, skin_g), pack2x16f(skin_b, hair_r), pack2x16f(hair_g, hair_b), pack2x16f(cloth_r, cloth_g)]`.
    pub tints_packed: [u32; 4],
}

const _: () = assert!(size_of::<CrowdSkinnedInstanceGpu>() == 48);

/// Per-pass visibility mask used by [`CrowdRenderer::encode_frame_masked`] and
/// [`CrowdRenderer::render_frame_timed_masked`] for exact hardware pass-isolation profiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrowdPassMask {
    pub sky_ground: bool,
    pub shadows: bool,
    pub skinned_3d: bool,
    pub impostors: bool,
}

impl CrowdPassMask {
    pub const ALL: Self = Self {
        sky_ground: true,
        shadows: true,
        skinned_3d: true,
        impostors: true,
    };
}

impl Default for CrowdPassMask {
    fn default() -> Self {
        Self::ALL
    }
}

/// Hardware `TIMESTAMP_QUERY` split for the last rendered frame (in milliseconds).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CrowdGpuPassTimings {
    pub cull_compute_ms: f64,
    pub render_pass_ms: f64,
}

/// `32`-byte GPU compacted instanced soft elliptical ground-shadow descriptor emitted
/// for every frustum-visible person in BOTH [`RenderMode::ReferenceFullHero`] and
/// [`RenderMode::FastMultiTier`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct CrowdShadowInstanceGpu {
    /// `[world_x, world_y, world_z, height_scale]`.
    world_pos_height: [f32; 4],
    /// `[width_scale, raw_dist, yaw_rad, pad]`.
    width_dist_yaw_pad: [f32; 4],
}

const _: () = assert!(size_of::<CrowdShadowInstanceGpu>() == 32);

/// Hardware `20`-byte `DrawIndexedIndirectArgs` ABI struct.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct DrawIndexedIndirectArgsGpu {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

const _: () = assert!(size_of::<DrawIndexedIndirectArgsGpu>() == 20);

/// Hardware `16`-byte `DrawIndirectArgs` ABI struct for the single impostor indirect call.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct DrawIndirectArgsGpu {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

const _: () = assert!(size_of::<DrawIndirectArgsGpu>() == 16);

/// `16`-byte per-bucket offset uniform so every `draw_indexed_indirect` uses `first_instance = 0`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct CrowdBucketUniformGpu {
    base_offset: u32,
    bucket_id: u32,
    pad0: u32,
    pad1: u32,
}

const _: () = assert!(size_of::<CrowdBucketUniformGpu>() == 16);

/// `320`-byte frame uniform shared by compute culling, sky/ground, and 3D skinned rendering.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct CrowdFrameUniformsGpu {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    frustum_planes: [[f32; 4]; 6],
    /// `[cam_x, cam_y, cam_z, tan_half_fov_ratio]` (`tan(vfov/2) / tan(ref_vfov/2)`).
    cam_pos_fov_ratio: [f32; 4],
    /// `[hero_max_m, near_max_m, crowd_max_m, crossfade_width_m]`.
    lod_thresholds: [f32; 4],
    /// `[hysteresis_m, hysteresis_ratio, turn_mask_rad_s, emergency_margin_m]`.
    lod_hysteresis: [f32; 4],
    /// `[time_s, camera_angular_speed_rad_s, reference_height_m, viewer_blink_flag]`.
    time_swap: [f32; 4],
    /// `[person_count, archetype_count, bucket_stride, render_mode]`.
    counts_mode: [u32; 4],
    /// `[bone_count, gait_cycles, frames_per_cycle, flags]`.
    pose_params: [u32; 4],
}

const _: () = assert!(size_of::<CrowdFrameUniformsGpu>() == 320);

/// `48`-byte raw GPU atomic telemetry block read back only on explicit [`CrowdRenderer::readback_stats`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct CrowdCullStatsRawGpu {
    visible_people: u32,
    culled_people: u32,
    hero_instances: u32,
    near_instances: u32,
    crowd_instances: u32,
    impostor_instances: u32,
    crossfade_dual_people: u32,
    swap_deferred_people: u32,
    pending_3d_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const _: () = assert!(size_of::<CrowdCullStatsRawGpu>() == 48);

/// `16`-byte pending 3D instance reference emitted by `cs_cull_and_count` for `M8` prefix compaction.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct Pending3dRefGpu {
    person_idx: u32,
    bucket_and_slot: u32,
    phase_bits: u32,
    fade_fold_packed: u32,
}

const _: () = assert!(size_of::<Pending3dRefGpu>() == 16);

/// Per-frame GPU-computed crowd culling & LOD tier statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrowdFrameStats {
    pub total_people: u32,
    pub visible_people: u32,
    pub culled_people: u32,
    pub hero_instances: u32,
    pub near_instances: u32,
    pub crowd_instances: u32,
    pub impostor_instances: u32,
    pub crossfade_dual_people: u32,
    pub swap_deferred_people: u32,
    /// Indirect 3D skinned draw calls (`K * 3` logical buckets; split `[Skin | Ribbon]` inside).
    pub draw_calls_3d: u32,
    /// Indirect impostor draw calls (`1`).
    pub draw_calls_impostor: u32,
    /// Indirect instanced ground-shadow draw calls (`1`).
    pub draw_calls_shadow: u32,
    /// Total GPU-driven indirect crowd draw calls (`K * 3 + 2`).
    pub draw_calls_crowd_total: u32,
}

/// Honest GPU-synced frame timing returned by [`CrowdRenderer::render_frame_timed`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CrowdFrameTiming {
    /// Total wall-clock milliseconds including encode, queue submit, and full GPU completion wait.
    pub gpu_ms: f64,
    /// CPU command encoding + queue submission portion (milliseconds).
    pub encode_submit_ms: f64,
}

/// Descriptor for one `(archetype, 3D tier)` slice inside the unified skinned VBO/IBO,
/// partitioned cleanly as `[solid (all-Skin, cull_mode: Back) | ribbon (Cloth+Eye+Hair, cull_mode: None)]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchetypeTierMeshDesc {
    pub archetype_index: u32,
    pub tier_index: u32,
    pub base_vertex: i32,
    pub first_index: u32,
    pub index_count: u32,
    pub solid_first_index: u32,
    pub solid_index_count: u32,
    pub ribbon_first_index: u32,
    pub ribbon_index_count: u32,
}

/// Extracts 6 normalized inward-facing frustum planes from a right-handed Vulkan/wgpu
/// `[0, 1]`-depth column-major view-projection matrix.
#[must_use]
pub fn extract_frustum_planes_wgpu(vp: &[[f32; 4]; 4]) -> [[f32; 4]; 6] {
    let row = |r: usize| [vp[0][r], vp[1][r], vp[2][r], vp[3][r]];
    let r0 = row(0);
    let r1 = row(1);
    let r2 = row(2);
    let r3 = row(3);

    let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    let norm = |p: [f32; 4]| {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if len > 1e-6 && len.is_finite() {
            [p[0] / len, p[1] / len, p[2] / len, p[3] / len]
        } else {
            [0.0, 1.0, 0.0, 1e6]
        }
    };

    [
        norm(add(r3, r0)), // Left:   x >= -w
        norm(sub(r3, r0)), // Right:  x <=  w
        norm(add(r3, r1)), // Bottom: y >= -w
        norm(sub(r3, r1)), // Top:    y <=  w
        norm(r2),          // Near:   z >=  0  (wgpu depth [0, 1])
        norm(sub(r3, r2)), // Far:    z <=  w
    ]
}

/// `64`-byte camera basis uniform for the opt-in HDR + Portrait Guide MRT pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct CrowdPortraitCameraUniformsGpu {
    cam_origin_pad: [f32; 4],
    cam_right_pad: [f32; 4],
    cam_up_pad: [f32; 4],
    cam_fwd_pad: [f32; 4],
}

const _: () = assert!(size_of::<CrowdPortraitCameraUniformsGpu>() == 64);

impl CrowdPortraitCameraUniformsGpu {
    #[inline]
    fn from_camera(camera: &PerspectiveCamera3D) -> Self {
        let right = (camera.rotation * bevy_math::Vec3::X)
            .try_normalize()
            .unwrap_or(bevy_math::Vec3::X);
        let up = (camera.rotation * bevy_math::Vec3::Y)
            .try_normalize()
            .unwrap_or(bevy_math::Vec3::Y);
        let fwd = (camera.rotation * bevy_math::Vec3::NEG_Z)
            .try_normalize()
            .unwrap_or(bevy_math::Vec3::NEG_Z);
        Self {
            cam_origin_pad: [camera.position.x, camera.position.y, camera.position.z, 0.0],
            cam_right_pad: [right.x, right.y, right.z, 0.0],
            cam_up_pad: [up.x, up.y, up.z, 0.0],
            cam_fwd_pad: [fwd.x, fwd.y, fwd.z, 0.0],
        }
    }
}

/// Optional resident resources for the opt-in 3-target HDR (`Rgba16Float`), Portrait Guide
/// (`Rgba16Float`), and unlit base albedo (`Rgba8Unorm`) MRT pass.
/// Allocated ONLY when [`CrowdRendererConfig::enable_hdr_portrait_mrt`] is `true`.
/// Total attachment footprint: `8 + 8 + 4 = 20 <= 32` B/sample (WebGPU baseline limit).
#[derive(Debug)]
struct CrowdHdrPortraitMrt {
    portrait_cam_buf: wgpu::Buffer,
    portrait_cam_bg: wgpu::BindGroup,
    sky_mrt_pipeline: wgpu::RenderPipeline,
    ground_mrt_pipeline: wgpu::RenderPipeline,
    shadow_mrt_pipeline: wgpu::RenderPipeline,
    skinned_mrt_pipeline: wgpu::RenderPipeline,
    skinned_mrt_pipeline_cull_back: wgpu::RenderPipeline,
    hdr_color_tex: wgpu::Texture,
    hdr_color_view: wgpu::TextureView,
    portrait_guide_tex: wgpu::Texture,
    portrait_guide_view: wgpu::TextureView,
    portrait_albedo_tex: wgpu::Texture,
    portrait_albedo_view: wgpu::TextureView,
    hdr_readback_staging_buf: wgpu::Buffer,
    guide_readback_staging_buf: wgpu::Buffer,
    albedo_readback_staging_buf: wgpu::Buffer,
    readback_padded_bpr_f16: u32,
    readback_padded_bpr_rgba8: u32,
}

struct HdrMrtTargets {
    hdr_color_tex: wgpu::Texture,
    hdr_color_view: wgpu::TextureView,
    portrait_guide_tex: wgpu::Texture,
    portrait_guide_view: wgpu::TextureView,
    portrait_albedo_tex: wgpu::Texture,
    portrait_albedo_view: wgpu::TextureView,
    hdr_readback_staging_buf: wgpu::Buffer,
    guide_readback_staging_buf: wgpu::Buffer,
    albedo_readback_staging_buf: wgpu::Buffer,
    readback_padded_bpr_f16: u32,
    readback_padded_bpr_rgba8: u32,
}

/// Decodes a `portrait_guide` `Rgba16Float` texel written by [`CrowdRenderer::encode_hdr_portrait_mrt_frame`]
/// into `(normal_cam, view_z, portrait_flags, roughness)` matching `PortraitSurfaceGuide`'s
/// right-handed camera-space normal (`+X` right, `+Y` up, `+Z` toward viewer), planar linear depth
/// (`> 0.0` foreground, `<= 0.0` miss), `PORTRAIT_FLAG_*` bitmask, and perceptual roughness.
#[must_use]
pub fn decode_crowd_portrait_guide_f16(guide_rgba: [f32; 4]) -> ([f32; 3], f32, u32, f32) {
    let sx = if guide_rgba[0].is_finite() {
        guide_rgba[0].clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let sy = if guide_rgba[1].is_finite() {
        guide_rgba[1].clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let mut nx = sx;
    let mut ny = sy;
    let nz = 1.0 - sx.abs() - sy.abs();
    if nz < 0.0 {
        let t = -nz;
        nx += if nx >= 0.0 { -t } else { t };
        ny += if ny >= 0.0 { -t } else { t };
    }
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    let normal_cam = if len.is_finite() && len > 1e-6 {
        [nx / len, ny / len, nz / len]
    } else {
        [0.0, 0.0, 1.0]
    };

    let depth = if guide_rgba[2].is_finite() {
        guide_rgba[2].clamp(-CROWD_HDR_F16_MAX_FINITE, CROWD_HDR_F16_MAX_FINITE)
    } else {
        -1.0
    };
    let packed = if guide_rgba[3].is_finite() && guide_rgba[3] >= 0.0 {
        guide_rgba[3]
    } else {
        0.0
    };
    let flags_f = packed.floor().clamp(0.0, 15.0);
    let flags = flags_f as u32;
    let roughness = (packed - flags_f).clamp(0.0, 1.0);
    (normal_cam, depth, flags, roughness)
}

/// Converts paired unlit base-albedo (`Rgba8Unorm`) and portrait-guide (`Rgba16Float`) MRT
/// texels read from [`CrowdRenderer::readback_hdr_portrait_mrt_with_albedo_f32`] into compact
/// 16-byte [`PortraitSurfaceGuide`](crate::rays_house::denoiser::PortraitSurfaceGuide) records
/// ready for [`PortraitRealismGpuRunner::upload_frame`](crate::rays_house::denoiser::PortraitRealismGpuRunner::upload_frame).
///
/// Always pass target 2 (`portrait_albedo`) — never target 0 shaded HDR radiance — so skin SSS
/// irradiance division (`tap_rgb / albedo`) remains lighting-independent.
#[must_use]
pub fn crowd_hdr_mrt_to_portrait_surface_guides(
    albedo_rgba: &[[f32; 4]],
    guide_rgba: &[[f32; 4]],
) -> Vec<crate::rays_house::denoiser::PortraitSurfaceGuide> {
    use crate::rays_house::denoiser::PortraitSurfaceGuide;
    albedo_rgba
        .iter()
        .zip(guide_rgba.iter())
        .map(|(alb, guide)| {
            let (n_cam, depth, flags, roughness) = decode_crowd_portrait_guide_f16(*guide);
            let clamp_unit = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
            let albedo = [clamp_unit(alb[0]), clamp_unit(alb[1]), clamp_unit(alb[2])];
            PortraitSurfaceGuide::new(
                bevy_math::Vec3::from_array(n_cam),
                depth,
                albedo,
                roughness,
                flags,
            )
        })
        .collect()
}

/// Unified GPU-driven indirect 10,000-person finished-`GENNY` crowd renderer.
#[derive(Debug)]
pub struct CrowdRenderer {
    config: CrowdRendererConfig,
    archetype_count: u32,
    bone_count: u32,
    gait_cycles: u32,
    frames_per_cycle: u32,
    person_capacity: usize,
    person_count: u32,
    realloc_count: u64,

    // Unified 3D skinned geometry & pose atlas (uploaded once).
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    mesh_descs: Vec<ArchetypeTierMeshDesc>,
    pose_atlas_bytes: u64,
    mesh_bytes: u64,
    pose_bones_buf: wgpu::Buffer,
    dummy_live_palette_buf: wgpu::Buffer,
    dummy_bone_to_slot_buf: wgpu::Buffer,
    disabled_live_pose_uniform_buf: wgpu::Buffer,

    // Impostor atlas & runtime pipeline (S3).
    impostor_atlas: CrowdImpostorAtlas,
    impostor_pipeline: CrowdImpostorPipeline,

    // Persistent GPU buffers (reused every frame with zero per-frame allocations).
    frame_uniform_buf: wgpu::Buffer,
    lighting_uniform_buf: wgpu::Buffer,
    impostor_cam_buf: wgpu::Buffer,
    people_buf: wgpu::Buffer,
    cloth_fold_buf: wgpu::Buffer,
    /// Packed `2 * bucket_count` `DrawIndexedIndirectArgsGpu`:
    /// `[0..B]` solid (closed all-Skin, `cull_mode: Back`) | `[B..2B]` ribbon (Cloth+Eye+Hair+mixed, `cull_mode: None`).
    indirect_3d_buf: wgpu::Buffer,
    indirect_3d_reset_buf: wgpu::Buffer,
    /// Holds 2 packed `DrawIndirectArgsGpu` (`[0]` = impostor @ 0 B, `[1]` = ground shadows @ 16 B).
    indirect_quad_buf: wgpu::Buffer,
    indirect_quad_reset_buf: wgpu::Buffer,
    /// `M8`: O(N) prefix-compacted 3D instances (`2 * cap * 48 B`, independent of `K` for `K <= 85`).
    instances_3d_buf: wgpu::Buffer,
    /// Per-instance live skin palette tag (`2 * cap * 4 B`; `0` = baked atlas, `slot + 1` = live palette).
    inst_pose_slot_buf: wgpu::Buffer,
    pending_3d_buf: wgpu::Buffer,
    bucket_counts_buf: wgpu::Buffer,
    bucket_offsets_buf: wgpu::Buffer,
    /// Indirect compute dispatch args for `cs_scatter_3d` (`16 B`).
    dispatch_args_buf: wgpu::Buffer,
    instances_impostor_buf: wgpu::Buffer,
    instances_shadow_buf: wgpu::Buffer,
    stats_buf: wgpu::Buffer,
    stats_readback_buf: wgpu::Buffer,
    // Optional hardware TIMESTAMP_QUERY resources for exact compute-vs-render attribution.
    ts_query_set: Option<wgpu::QuerySet>,
    ts_resolve_buf: Option<wgpu::Buffer>,
    ts_readback_buf: Option<wgpu::Buffer>,
    ts_period_ns: f32,

    // Pipelines & bind groups.
    cull_bgl: wgpu::BindGroupLayout,
    cull_bg: wgpu::BindGroup,
    cull_pipeline: wgpu::ComputePipeline,
    prefix_sum_bg: wgpu::BindGroup,
    prefix_sum_pipeline: wgpu::ComputePipeline,
    scatter_bgl: wgpu::BindGroupLayout,
    scatter_bg: wgpu::BindGroup,
    scatter_pipeline: wgpu::ComputePipeline,

    sky_ground_bg: wgpu::BindGroup,
    sky_pipeline: wgpu::RenderPipeline,
    ground_pipeline: wgpu::RenderPipeline,

    shadow_bgl: wgpu::BindGroupLayout,
    shadow_bg: wgpu::BindGroup,
    shadow_pipeline: wgpu::RenderPipeline,

    skinned_pose_bgl: wgpu::BindGroupLayout,
    skinned_pose_bg: wgpu::BindGroup,
    skinned_frame_bgl: wgpu::BindGroupLayout,
    skinned_frame_bg: wgpu::BindGroup,
    bucket_bind_groups: Vec<wgpu::BindGroup>,
    skinned_pipeline: wgpu::RenderPipeline,
    skinned_pipeline_cull_back: wgpu::RenderPipeline,

    impostor_frame_bg: wgpu::BindGroup,

    // Offscreen render targets & persistent RGBA8 readback staging buffer.
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    readback_staging_buf: wgpu::Buffer,
    readback_padded_bpr: u32,

    // Opt-in linear Rgba16Float HDR + Rgba16Float Portrait Guide MRT state (`None` by default).
    hdr_portrait_mrt: Option<CrowdHdrPortraitMrt>,
}

impl CrowdRenderer {
    /// Returns the complete concatenated WGSL source compiled for the 3D skinned pass
    /// (`CROWD_SHARED_LIGHTING_WGSL` + `CROWD_BLUE_NOISE_WGSL` + `CROWD_SKINNED_3D_WGSL`).
    #[must_use]
    pub fn skinned_3d_wgsl() -> String {
        format!(
            "{CROWD_SHARED_LIGHTING_WGSL}\n{CROWD_BLUE_NOISE_WGSL}\n{CROWD_SKINNED_3D_WGSL}"
        )
    }

    /// Returns the complete concatenated WGSL source compiled for the sunlit sky & ground pass.
    #[must_use]
    pub fn ground_sky_wgsl() -> String {
        format!("{CROWD_SHARED_LIGHTING_WGSL}\n{CROWD_GROUND_SKY_WGSL}")
    }

    /// Returns the complete concatenated WGSL source compiled for the 1-draw-call instanced
    /// soft elliptical sun/contact ground-shadow pass.
    #[must_use]
    pub fn shadow_wgsl() -> String {
        format!("{CROWD_SHARED_LIGHTING_WGSL}\n{CROWD_SHADOW_WGSL}")
    }

    /// Returns the complete concatenated WGSL source compiled for the opt-in 3D skinned
    /// linear `Rgba16Float` HDR + `Rgba16Float` Portrait Guide MRT pass.
    #[must_use]
    pub fn skinned_3d_hdr_mrt_wgsl() -> String {
        format!(
            "{}\n{CROWD_PORTRAIT_MRT_HELPERS_WGSL}\n{CROWD_SKINNED_3D_HDR_MRT_WGSL}",
            Self::skinned_3d_wgsl()
        )
    }

    /// Returns the complete concatenated WGSL source compiled for the opt-in sunlit sky &
    /// ground linear `Rgba16Float` HDR + `Rgba16Float` Portrait Guide MRT pass.
    #[must_use]
    pub fn ground_sky_hdr_mrt_wgsl() -> String {
        format!(
            "{}\n{CROWD_PORTRAIT_MRT_HELPERS_WGSL}\n{CROWD_GROUND_SKY_HDR_MRT_WGSL}",
            Self::ground_sky_wgsl()
        )
    }

    /// Returns the complete concatenated WGSL source compiled for the opt-in shadow
    /// linear `Rgba16Float` HDR + Portrait Guide MRT pass.
    #[must_use]
    pub fn shadow_hdr_mrt_wgsl() -> String {
        format!(
            "{}\n{CROWD_PORTRAIT_MRT_HELPERS_WGSL}\n{CROWD_SHADOW_HDR_MRT_WGSL}",
            Self::shadow_wgsl()
        )
    }

    /// Builds a persistent GPU-driven indirect [`CrowdRenderer`] from `bank` (`S2`) and
    /// `pose_atlas` (`S2`), baking the deferred octahedral [`CrowdImpostorAtlas`] (`S3`)
    /// once on hardware GPU.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bank: &FinishedArchetypeBank,
        pose_atlas: &CrowdPoseAtlas,
        config: CrowdRendererConfig,
    ) -> Result<Self, String> {
        if bank.archetypes.is_empty() {
            return Err("CrowdRenderer::new requires at least one finished archetype".to_string());
        }
        if bank.archetypes.len() > MAX_CROWD_ARCHETYPES {
            return Err(format!(
                "CrowdRenderer::new supports at most {MAX_CROWD_ARCHETYPES} archetypes (255 buckets in 8-bit packing, got {})",
                bank.archetypes.len()
            ));
        }
        if config.max_people > MAX_CROWD_PEOPLE_CAPACITY {
            return Err(format!(
                "CrowdRenderer::new supports max_people <= {MAX_CROWD_PEOPLE_CAPACITY} (got {})",
                config.max_people
            ));
        }
        if pose_atlas.bone_count == 0 || pose_atlas.matrices.is_empty() {
            return Err("CrowdRenderer::new requires a non-empty CrowdPoseAtlas".to_string());
        }
        if pose_atlas.bone_count > 255 {
            return Err(format!(
                "CrowdRenderer::new supports bone_count <= 255 for 32B Uint8x4 vertices (got {})",
                pose_atlas.bone_count
            ));
        }

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let width = config.width.max(1);
        let height = config.height.max(1);
        let max_people = config.max_people.max(1);
        let config = CrowdRendererConfig {
            width,
            height,
            max_people,
            ..config
        };

        // 1. Bake deferred octahedral impostor atlas once on GPU (`S3`).
        let impostor_atlas =
            CrowdImpostorAtlas::bake(device, queue, bank, pose_atlas, GAIT_STROLL);
        let impostor_pipeline = CrowdImpostorPipeline::new(
            device,
            &impostor_atlas,
            config.color_format,
            Some(wgpu::TextureFormat::Depth32Float),
        );

        // 2. Pack all K archetypes × 3 3D LOD tiers into one unified 32B VBO + partitioned IBO:
        //    [solid (all-Skin, cull_mode: Back) | ribbon (Cloth+Eye+Hair+mixed, cull_mode: None)].
        let archetype_count = bank.archetypes.len() as u32;
        let bucket_count = bank.archetypes.len() * CROWD_3D_TIERS;
        let mut unified_verts: Vec<CrowdSkinnedVertexGpu> = Vec::new();
        let mut unified_indices: Vec<u32> = Vec::new();
        let mut mesh_descs: Vec<ArchetypeTierMeshDesc> = Vec::with_capacity(bucket_count);
        let mut indirect_3d_reset_template: Vec<DrawIndexedIndirectArgsGpu> =
            vec![DrawIndexedIndirectArgsGpu::default(); bucket_count * 2];

        for (arch_idx, arch) in bank.archetypes.iter().enumerate() {
            let tier_meshes: [&CrowdLodMesh; 3] =
                [&arch.hero_lod0, &arch.near_lod1, &arch.crowd_lod2];

            for (tier_idx, mesh) in tier_meshes.iter().enumerate() {
                let base_vertex = unified_verts.len() as i32;
                let first_index = unified_indices.len() as u32;

                unified_verts.extend(mesh.vertices.iter().map(CrowdSkinnedVertexGpu::from));

                let mut solid_tris: Vec<[u32; 3]> = Vec::new();
                let mut ribbon_tris: Vec<[u32; 3]> = Vec::new();
                for tri in mesh.indices.chunks_exact(3) {
                    let m0 = mesh.vertices[tri[0] as usize].material_kind.min(3);
                    let m1 = mesh.vertices[tri[1] as usize].material_kind.min(3);
                    let m2 = mesh.vertices[tri[2] as usize].material_kind.min(3);
                    let t = [tri[0], tri[1], tri[2]];
                    if m0 == 0 && m1 == 0 && m2 == 0 {
                        solid_tris.push(t);
                    } else {
                        ribbon_tris.push(t);
                    }
                }

                let solid_first_index = unified_indices.len() as u32;
                for t in &solid_tris {
                    unified_indices.extend_from_slice(t);
                }
                let solid_index_count = (solid_tris.len() * 3) as u32;

                let ribbon_first_index = unified_indices.len() as u32;
                for t in &ribbon_tris {
                    unified_indices.extend_from_slice(t);
                }
                let ribbon_index_count = (ribbon_tris.len() * 3) as u32;
                let index_count = solid_index_count + ribbon_index_count;

                let b = arch_idx * CROWD_3D_TIERS + tier_idx;
                indirect_3d_reset_template[b] = DrawIndexedIndirectArgsGpu {
                    index_count: solid_index_count,
                    instance_count: 0,
                    first_index: solid_first_index,
                    base_vertex,
                    first_instance: 0,
                };
                indirect_3d_reset_template[bucket_count + b] = DrawIndexedIndirectArgsGpu {
                    index_count: ribbon_index_count,
                    instance_count: 0,
                    first_index: ribbon_first_index,
                    base_vertex,
                    first_instance: 0,
                };

                mesh_descs.push(ArchetypeTierMeshDesc {
                    archetype_index: arch_idx as u32,
                    tier_index: tier_idx as u32,
                    base_vertex,
                    first_index,
                    index_count,
                    solid_first_index,
                    solid_index_count,
                    ribbon_first_index,
                    ribbon_index_count,
                });
            }
        }

        let vbo_bytes = (unified_verts.len() * size_of::<CrowdSkinnedVertexGpu>()) as u64;
        let ibo_bytes = (unified_indices.len() * size_of::<u32>()) as u64;
        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_unified_vbo"),
            size: vbo_bytes.max(64),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_unified_ibo"),
            size: ibo_bytes.max(12),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !unified_verts.is_empty() {
            queue.write_buffer(&vertex_buf, 0, bytemuck::cast_slice(&unified_verts));
        }
        if !unified_indices.is_empty() {
            queue.write_buffer(&index_buf, 0, bytemuck::cast_slice(&unified_indices));
        }
        let mesh_bytes = vbo_bytes + ibo_bytes;

        // 3. Upload shared 16-frame CrowdPoseAtlas (~667 KiB cache-friendly L1/L2 footprint).
        let pose_bones_bytes = (pose_atlas.matrices.len() * size_of::<[f32; 12]>()) as u64;
        let pose_bones_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_pose_bones"),
            size: pose_bones_bytes.max(48),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &pose_bones_buf,
            0,
            bytemuck::cast_slice(&pose_atlas.matrices),
        );

        let cloth_fold_bytes = (pose_atlas.cloth_fold_params.len() * size_of::<[f32; 4]>()) as u64;
        let cloth_fold_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_cloth_fold_params"),
            size: cloth_fold_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &cloth_fold_buf,
            0,
            bytemuck::cast_slice(&pose_atlas.cloth_fold_params),
        );
        let pose_atlas_bytes = pose_bones_bytes + cloth_fold_bytes;

        // Minimal 1-element default dummy bindings for optional live InstinctSkinPalettePass.
        let dummy_live_palette_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_dummy_live_palette"),
            size: size_of::<crate::instinct_skin_palette::GpuBoneAffine3x4>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &dummy_live_palette_buf,
            0,
            bytemuck::bytes_of(&crate::instinct_skin_palette::GpuBoneAffine3x4::IDENTITY),
        );
        let dummy_bone_to_slot_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_dummy_bone_to_slot"),
            size: size_of::<u32>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let disabled_live_pose_uniform_buf =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("crowd_renderer_disabled_live_pose_uniforms"),
                contents: bytemuck::bytes_of(&[0u32, 0, 0, 0]),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        // 4. Create persistent uniform, O(N) instance, indirect, hair-cluster, and stats buffers.
        let frame_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_frame_uniforms"),
            size: size_of::<CrowdFrameUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lighting_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_lighting_uniforms"),
            size: size_of::<CrowdLightingUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &lighting_uniform_buf,
            0,
            bytemuck::bytes_of(&config.lighting),
        );
        let impostor_cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_impostor_cam_uniforms"),
            size: size_of::<CrowdImpostorCameraUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (
            people_buf,
            instances_3d_buf,
            inst_pose_slot_buf,
            pending_3d_buf,
            instances_impostor_buf,
            instances_shadow_buf,
        ) = create_population_buffers(device, max_people);

        let bucket_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_bucket_counts"),
            size: ((bucket_count.max(1)) * size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bucket_offsets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_bucket_offsets"),
            size: (bucket_count.max(1) * size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dispatch_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_dispatch_args"),
            size: 16,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let indirect_3d_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_indirect_3d"),
            size: (bucket_count * 2 * size_of::<DrawIndexedIndirectArgsGpu>()) as u64,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let indirect_3d_reset_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_indirect_3d_reset"),
            size: (bucket_count * 2 * size_of::<DrawIndexedIndirectArgsGpu>()) as u64,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &indirect_3d_reset_buf,
            0,
            bytemuck::cast_slice(&indirect_3d_reset_template),
        );
        queue.write_buffer(
            &indirect_3d_buf,
            0,
            bytemuck::cast_slice(&indirect_3d_reset_template),
        );

        let indirect_quad_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_indirect_quads"),
            size: (2 * size_of::<DrawIndirectArgsGpu>()) as u64,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let indirect_quad_reset_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_indirect_quads_reset"),
            size: (2 * size_of::<DrawIndirectArgsGpu>()) as u64,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let quad_resets = [
            DrawIndirectArgsGpu {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            },
            DrawIndirectArgsGpu {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            },
        ];
        queue.write_buffer(
            &indirect_quad_reset_buf,
            0,
            bytemuck::cast_slice(&quad_resets),
        );
        queue.write_buffer(&indirect_quad_buf, 0, bytemuck::cast_slice(&quad_resets));

        let (ts_query_set, ts_resolve_buf, ts_readback_buf, ts_period_ns) =
            if device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("crowd_renderer_ts_queries"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 4,
                });
                let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("crowd_renderer_ts_resolve"),
                    size: 4 * 8,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let readback = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("crowd_renderer_ts_readback"),
                    size: 4 * 8,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (Some(qs), Some(resolve), Some(readback), queue.get_timestamp_period())
            } else {
                (None, None, None, 0.0)
            };

        let stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_stats_gpu"),
            size: size_of::<CrowdCullStatsRawGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stats_readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_renderer_stats_readback"),
            size: size_of::<CrowdCullStatsRawGpu>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // 5. Build M8 3-stage compute compaction + M-OUT-2 HeroLod0 hair cluster culling pipelines.
        let cull_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crowd_cull_compact_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CROWD_CULL_COMPACT_WGSL.into()),
        });
        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd_cull_compact_bgl"),
            entries: &[
                bgl_buf(0, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Uniform),
                bgl_buf(1, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(2, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(3, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(4, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(5, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(6, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(7, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(8, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crowd_cull_compact_pl"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("crowd_cull_compact_pipeline"),
            layout: Some(&cull_pl),
            module: &cull_sm,
            entry_point: Some("cs_cull_and_count"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let cull_bg = create_cull_bind_group(
            device,
            &cull_bgl,
            &frame_uniform_buf,
            &people_buf,
            &cloth_fold_buf,
            &indirect_quad_buf,
            &instances_impostor_buf,
            &instances_shadow_buf,
            &stats_buf,
            &pending_3d_buf,
            &bucket_counts_buf,
        );

        let prefix_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crowd_prefix_sum_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CROWD_PREFIX_SUM_WGSL.into()),
        });
        let prefix_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd_prefix_sum_bgl"),
            entries: &[
                bgl_buf(0, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Uniform),
                bgl_buf(1, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(2, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(3, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(4, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(5, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let prefix_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crowd_prefix_sum_pl"),
            bind_group_layouts: &[Some(&prefix_bgl)],
            immediate_size: 0,
        });
        let prefix_sum_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("crowd_prefix_sum_pipeline"),
            layout: Some(&prefix_pl),
            module: &prefix_sm,
            entry_point: Some("cs_prefix_sum_buckets"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let prefix_sum_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("crowd_prefix_sum_bg"),
            layout: &prefix_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bucket_counts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bucket_offsets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: indirect_3d_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dispatch_args_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: stats_buf.as_entire_binding() },
            ],
        });

        let scatter_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crowd_scatter_3d_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CROWD_SCATTER_3D_WGSL.into()),
        });
        let scatter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd_scatter_3d_bgl"),
            entries: &[
                bgl_buf(0, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Uniform),
                bgl_buf(1, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(2, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(3, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(4, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(5, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(6, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let scatter_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crowd_scatter_3d_pl"),
            bind_group_layouts: &[Some(&scatter_bgl)],
            immediate_size: 0,
        });
        let scatter_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("crowd_scatter_3d_pipeline"),
            layout: Some(&scatter_pl),
            module: &scatter_sm,
            entry_point: Some("cs_scatter_3d"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let scatter_bg = create_scatter_bind_group(
            device,
            &scatter_bgl,
            &frame_uniform_buf,
            &people_buf,
            &pending_3d_buf,
            &bucket_offsets_buf,
            &instances_3d_buf,
            &stats_buf,
            &inst_pose_slot_buf,
        );

        // 6. Build Sunlit Sky & Travertine Town Square Ground Pipelines.
        let sky_ground_wgsl = Self::ground_sky_wgsl();
        let sky_ground_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crowd_ground_sky_wgsl"),
            source: wgpu::ShaderSource::Wgsl(sky_ground_wgsl.into()),
        });
        let sky_ground_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd_ground_sky_bgl"),
            entries: &[
                bgl_buf(
                    0,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buf(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
            ],
        });
        let sky_ground_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("crowd_ground_sky_bg"),
            layout: &sky_ground_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lighting_uniform_buf.as_entire_binding(),
                },
            ],
        });
        let sky_ground_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crowd_ground_sky_pl"),
            bind_group_layouts: &[Some(&sky_ground_bgl)],
            immediate_size: 0,
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crowd_sky_pipeline"),
            layout: Some(&sky_ground_pl),
            vertex: wgpu::VertexState {
                module: &sky_ground_sm,
                entry_point: Some("vs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_ground_sm,
                entry_point: Some("fs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let ground_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crowd_ground_pipeline"),
            layout: Some(&sky_ground_pl),
            vertex: wgpu::VertexState {
                module: &sky_ground_sm,
                entry_point: Some("vs_ground"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_ground_sm,
                entry_point: Some("fs_ground"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 6b. Build 1-Draw-Call Instanced Soft Elliptical Sun/Contact Ground-Shadow Pipeline.
        let shadow_wgsl = Self::shadow_wgsl();
        let shadow_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crowd_shadow_wgsl"),
            source: wgpu::ShaderSource::Wgsl(shadow_wgsl.into()),
        });
        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd_shadow_bgl"),
            entries: &[
                bgl_buf(
                    0,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buf(
                    1,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buf(
                    2,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
            ],
        });
        let shadow_bg = create_shadow_bg(
            device,
            &shadow_bgl,
            &frame_uniform_buf,
            &lighting_uniform_buf,
            &instances_shadow_buf,
        );
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crowd_shadow_pl"),
            bind_group_layouts: &[Some(&shadow_bgl)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crowd_shadow_pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shadow_sm,
                entry_point: Some("vs_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shadow_sm,
                entry_point: Some("fs_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: -2,
                    slope_scale: -1.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 7. Build 3D Skinned Instanced Indirect Pipeline (`CROWD_SKINNED_3D_WGSL`).
        let skinned_wgsl = Self::skinned_3d_wgsl();
        let skinned_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crowd_skinned_3d_wgsl"),
            source: wgpu::ShaderSource::Wgsl(skinned_wgsl.into()),
        });
        let skinned_pose_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd_skinned_pose_bgl"),
            entries: &[
                bgl_buf(
                    0,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                bgl_buf(
                    1,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                bgl_buf(
                    2,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                bgl_buf(
                    3,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Uniform,
                ),
            ],
        });
        let skinned_pose_bg = create_skinned_pose_bg(
            device,
            &skinned_pose_bgl,
            &pose_bones_buf,
            &dummy_live_palette_buf,
            &dummy_bone_to_slot_buf,
            &disabled_live_pose_uniform_buf,
        );
        let skinned_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd_skinned_frame_bgl"),
            entries: &[
                bgl_buf(
                    0,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buf(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                bgl_buf(
                    2,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                bgl_buf(
                    3,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                bgl_buf(
                    4,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
            ],
        });
        let skinned_frame_bg = create_skinned_frame_bg(
            device,
            &skinned_frame_bgl,
            &frame_uniform_buf,
            &lighting_uniform_buf,
            &instances_3d_buf,
            &bucket_offsets_buf,
            &inst_pose_slot_buf,
        );
        let bucket_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd_skinned_bucket_bgl"),
            entries: &[bgl_buf(
                0,
                wgpu::ShaderStages::VERTEX,
                wgpu::BufferBindingType::Uniform,
            )],
        });
        let mut bucket_bind_groups = Vec::with_capacity(bucket_count);
        for b in 0..bucket_count {
            let ub = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("crowd_skinned_bucket_u"),
                size: size_of::<CrowdBucketUniformGpu>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let data = CrowdBucketUniformGpu {
                base_offset: 0,
                bucket_id: b as u32,
                pad0: (b % CROWD_3D_TIERS) as u32,
                pad1: 0,
            };
            queue.write_buffer(&ub, 0, bytemuck::bytes_of(&data));
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("crowd_skinned_bucket_bg"),
                layout: &bucket_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ub.as_entire_binding(),
                }],
            });
            bucket_bind_groups.push(bg);
        }

        let skinned_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crowd_skinned_3d_pl"),
            bind_group_layouts: &[
                Some(&skinned_pose_bgl),
                Some(&skinned_frame_bgl),
                Some(&bucket_bgl),
            ],
            immediate_size: 0,
        });
        let skinned_vbo_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<CrowdSkinnedVertexGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float16x4,
                },
                wgpu::VertexAttribute {
                    offset: 20,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Unorm8x4,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Uint8x4,
                },
                wgpu::VertexAttribute {
                    offset: 28,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Unorm8x4,
                },
            ],
        };
        let skinned_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crowd_skinned_3d_pipeline"),
            layout: Some(&skinned_pl),
            vertex: wgpu::VertexState {
                module: &skinned_sm,
                entry_point: Some("vs_skinned_3d"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(skinned_vbo_layout.clone())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &skinned_sm,
                entry_point: Some("fs_skinned_3d"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let skinned_pipeline_cull_back =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("crowd_skinned_3d_cull_back_pipeline"),
                layout: Some(&skinned_pl),
                vertex: wgpu::VertexState {
                    module: &skinned_sm,
                    entry_point: Some("vs_skinned_3d"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(skinned_vbo_layout.clone())],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &skinned_sm,
                    entry_point: Some("fs_skinned_3d"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: config.color_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        let impostor_frame_bg = impostor_pipeline.create_frame_bind_group(
            device,
            &impostor_cam_buf,
            &lighting_uniform_buf,
            &instances_impostor_buf,
        );

        // 8. Create persistent offscreen color/depth targets & readback staging buffer.
        let (color_tex, color_view, depth_tex, depth_view, readback_staging_buf, readback_padded_bpr) =
            create_render_targets(device, width, height, config.color_format);

        // 9. Opt-in linear Rgba16Float HDR + Portrait Guide MRT pipelines & targets.
        let hdr_portrait_mrt = if config.enable_hdr_portrait_mrt {
            Some(create_hdr_portrait_mrt(
                device,
                width,
                height,
                &sky_ground_bgl,
                &shadow_bgl,
                &skinned_pose_bgl,
                &skinned_frame_bgl,
                &bucket_bgl,
                &skinned_vbo_layout,
            ))
        } else {
            None
        };

        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("CrowdRenderer wgpu validation error: {err}"));
        }

        Ok(Self {
            config,
            archetype_count,
            bone_count: pose_atlas.bone_count as u32,
            gait_cycles: pose_atlas.cycles as u32,
            frames_per_cycle: pose_atlas.frames_per_cycle as u32,
            person_capacity: max_people,
            person_count: 0,
            realloc_count: 0,
            vertex_buf,
            index_buf,
            mesh_descs,
            pose_atlas_bytes,
            mesh_bytes,
            pose_bones_buf,
            dummy_live_palette_buf,
            dummy_bone_to_slot_buf,
            disabled_live_pose_uniform_buf,
            impostor_atlas,
            impostor_pipeline,
            frame_uniform_buf,
            lighting_uniform_buf,
            impostor_cam_buf,
            people_buf,
            cloth_fold_buf,
            indirect_3d_buf,
            indirect_3d_reset_buf,
            indirect_quad_buf,
            indirect_quad_reset_buf,
            instances_3d_buf,
            inst_pose_slot_buf,
            pending_3d_buf,
            bucket_counts_buf,
            bucket_offsets_buf,
            dispatch_args_buf,
            instances_impostor_buf,
            instances_shadow_buf,
            stats_buf,
            stats_readback_buf,
            ts_query_set,
            ts_resolve_buf,
            ts_readback_buf,
            ts_period_ns,
            cull_bgl,
            cull_bg,
            cull_pipeline,
            prefix_sum_bg,
            prefix_sum_pipeline,
            scatter_bgl,
            scatter_bg,
            scatter_pipeline,
            sky_ground_bg,
            sky_pipeline,
            ground_pipeline,
            shadow_bgl,
            shadow_bg,
            shadow_pipeline,
            skinned_pose_bgl,
            skinned_pose_bg,
            skinned_frame_bgl,
            skinned_frame_bg,
            bucket_bind_groups,
            skinned_pipeline,
            skinned_pipeline_cull_back,
            impostor_frame_bg,
            color_tex,
            color_view,
            depth_tex,
            depth_view,
            readback_staging_buf,
            readback_padded_bpr,
            hdr_portrait_mrt,
        })
    }

    /// Resizes offscreen render targets and persistent readback buffer only when `(width, height)` changes.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if w == self.config.width && h == self.config.height {
            return;
        }
        self.config.width = w;
        self.config.height = h;
        let (ct, cv, dt, dv, rb, bpr) =
            create_render_targets(device, w, h, self.config.color_format);
        self.color_tex = ct;
        self.color_view = cv;
        self.depth_tex = dt;
        self.depth_view = dv;
        self.readback_staging_buf = rb;
        self.readback_padded_bpr = bpr;
        if let Some(mrt) = self.hdr_portrait_mrt.as_mut() {
            let t = create_hdr_mrt_targets(device, w, h);
            mrt.hdr_color_tex = t.hdr_color_tex;
            mrt.hdr_color_view = t.hdr_color_view;
            mrt.portrait_guide_tex = t.portrait_guide_tex;
            mrt.portrait_guide_view = t.portrait_guide_view;
            mrt.portrait_albedo_tex = t.portrait_albedo_tex;
            mrt.portrait_albedo_view = t.portrait_albedo_view;
            mrt.hdr_readback_staging_buf = t.hdr_readback_staging_buf;
            mrt.guide_readback_staging_buf = t.guide_readback_staging_buf;
            mrt.albedo_readback_staging_buf = t.albedo_readback_staging_buf;
            mrt.readback_padded_bpr_f16 = t.readback_padded_bpr_f16;
            mrt.readback_padded_bpr_rgba8 = t.readback_padded_bpr_rgba8;
        }
    }

    /// Uploads a new crowd population to GPU, growing persistent buffers only if
    /// `people.len() > person_capacity`.
    pub fn set_population(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        people: &[CrowdPersonGpu],
    ) {
        assert!(
            people.len() <= MAX_CROWD_PEOPLE_CAPACITY,
            "CrowdRenderer::set_population supports <= {MAX_CROWD_PEOPLE_CAPACITY} people (got {})",
            people.len()
        );
        let needed = people.len();
        if needed > self.person_capacity {
            let next_cap = needed.max(self.person_capacity.saturating_mul(2));
            let (pb, i3d, ipslot, p3d, iimp, ishd) = create_population_buffers(device, next_cap);
            self.people_buf = pb;
            self.instances_3d_buf = i3d;
            self.inst_pose_slot_buf = ipslot;
            self.pending_3d_buf = p3d;
            self.instances_impostor_buf = iimp;
            self.instances_shadow_buf = ishd;
            self.person_capacity = next_cap;
            self.realloc_count += 1;

            self.cull_bg = create_cull_bind_group(
                device,
                &self.cull_bgl,
                &self.frame_uniform_buf,
                &self.people_buf,
                &self.cloth_fold_buf,
                &self.indirect_quad_buf,
                &self.instances_impostor_buf,
                &self.instances_shadow_buf,
                &self.stats_buf,
                &self.pending_3d_buf,
                &self.bucket_counts_buf,
            );
            self.scatter_bg = create_scatter_bind_group(
                device,
                &self.scatter_bgl,
                &self.frame_uniform_buf,
                &self.people_buf,
                &self.pending_3d_buf,
                &self.bucket_offsets_buf,
                &self.instances_3d_buf,
                &self.stats_buf,
                &self.inst_pose_slot_buf,
            );
            self.shadow_bg = create_shadow_bg(
                device,
                &self.shadow_bgl,
                &self.frame_uniform_buf,
                &self.lighting_uniform_buf,
                &self.instances_shadow_buf,
            );
            self.skinned_frame_bg = create_skinned_frame_bg(
                device,
                &self.skinned_frame_bgl,
                &self.frame_uniform_buf,
                &self.lighting_uniform_buf,
                &self.instances_3d_buf,
                &self.bucket_offsets_buf,
                &self.inst_pose_slot_buf,
            );
            self.impostor_frame_bg = self.impostor_pipeline.create_frame_bind_group(
                device,
                &self.impostor_cam_buf,
                &self.lighting_uniform_buf,
                &self.instances_impostor_buf,
            );
        }

        if !people.is_empty() {
            queue.write_buffer(&self.people_buf, 0, bytemuck::cast_slice(people));
        }
        self.person_count = people.len() as u32;
    }

    /// Converts a deterministic [`CrowdPopulationLayout`] into [`CrowdPersonGpu`] entries
    /// and uploads them into the renderer's persistent GPU buffer.
    pub fn set_layout(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &CrowdPopulationLayout,
        bank: &FinishedArchetypeBank,
    ) {
        let gpu_people: Vec<CrowdPersonGpu> = layout
            .people
            .iter()
            .map(|p| CrowdPersonGpu::from_descriptor(p, bank, &self.impostor_atlas))
            .collect();
        self.set_population(device, queue, &gpu_people);
    }

    /// Updates existing crowd person descriptors in place with zero GPU allocations.
    pub fn update_people_in_place(&self, queue: &wgpu::Queue, people: &[CrowdPersonGpu]) {
        let count = people.len().min(self.person_capacity);
        if count > 0 {
            queue.write_buffer(&self.people_buf, 0, bytemuck::cast_slice(&people[..count]));
        }
    }

    /// Updates shared sunlit sky/sun/ground lighting uniforms across all passes.
    pub fn set_lighting(&mut self, queue: &wgpu::Queue, lighting: CrowdLightingUniforms) {
        self.config.lighting = lighting;
        queue.write_buffer(
            &self.lighting_uniform_buf,
            0,
            bytemuck::bytes_of(&lighting),
        );
    }

    /// Updates the runtime LOD thresholds, hysteresis margins, and cross-fade band width.
    pub fn set_lod_policy(&mut self, policy: CrowdLodPolicy) {
        self.config.lod_policy = policy;
    }

    /// Binds a live
    /// [`InstinctSkinPalettePass`](crate::instinct_skin_palette::InstinctSkinPalettePass)
    /// palette buffer directly into `@group(0) @binding(1)` with zero readback and zero copies.
    ///
    /// Reuses [`InstinctSkinPalettePass::bone_map`] and
    /// [`InstinctSkinPalettePass::bone_to_slot_u32`] directly (primary archetype 0), unlocking
    /// custom [`PaletteBoneMap`](crate::instinct_skin_palette::PaletteBoneMap) rigs and avoiding
    /// per-bind `generate_anatomy()` rebuilds. Requires non-empty packed LUT data matching
    /// `pose_atlas.bone_count == map.bone_to_slot.len()` (`222` for `GENNY`) and
    /// `palette.slot_stride() >= map.slots.len()`; otherwise safely clears back to the baked
    /// [`CrowdPoseAtlas`].
    /// Allocates immutable per-bind `b_bone_to_slot` and `u_live_pose` buffers so previously
    /// recorded command encoders keep their exact live-pose bounds until submitted.
    /// People tagged with [`CrowdPersonGpu::with_live_pose_slot`] (`Some(slot)`) skin from the
    /// live palette; untagged people (`None` / `0`) continue reading the baked pose atlas unchanged.
    pub fn set_live_skin_palette(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        palette: &crate::instinct_skin_palette::InstinctSkinPalettePass,
    ) {
        let map = palette.bone_map();
        let packed_lut = palette.bone_to_slot_u32();
        if map.bone_to_slot.is_empty()
            || map.bone_to_slot.len() != self.bone_count as usize
            || map.slots.len() > palette.slot_stride()
            || packed_lut.len() < map.bone_to_slot.len().div_ceil(4)
        {
            self.clear_live_skin_palette(device, queue);
            return;
        }
        let lut_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("crowd_renderer_live_bone_to_slot"),
            contents: bytemuck::cast_slice(packed_lut),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let live_pose_u: [u32; 4] = [
            palette.slot_stride() as u32,
            palette.max_agents() as u32,
            map.bone_to_slot.len() as u32,
            1,
        ];
        let live_pose_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("crowd_renderer_live_pose_uniforms"),
            contents: bytemuck::bytes_of(&live_pose_u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        self.skinned_pose_bg = create_skinned_pose_bg(
            device,
            &self.skinned_pose_bgl,
            &self.pose_bones_buf,
            palette.palette_buffer(),
            &lut_buf,
            &live_pose_uniform_buf,
        );
    }

    /// Detaches any live skin palette and restores default immutable dummy bindings so all
    /// subsequent encodes skin from the baked [`CrowdPoseAtlas`].
    /// Previously recorded command encoders retain their bound live-pose uniforms until submit.
    pub fn clear_live_skin_palette(&mut self, device: &wgpu::Device, _queue: &wgpu::Queue) {
        self.skinned_pose_bg = create_skinned_pose_bg(
            device,
            &self.skinned_pose_bgl,
            &self.pose_bones_buf,
            &self.dummy_live_palette_buf,
            &self.dummy_bone_to_slot_buf,
            &self.disabled_live_pose_uniform_buf,
        );
    }

    /// Encodes the complete single-encoder GPU frame (tiny uniform writes + encoder-timeline
    /// indirect/stats resets + compute cull/LOD/dual-emission compaction + unified depth-tested
    /// sky/ground + 3D skinned indirect draws + single impostor indirect draw) with ZERO
    /// per-frame allocations and ZERO mid-frame CPU readbacks.
    pub fn encode_frame(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        time_s: f32,
        render_mode: RenderMode,
        swap_ctx: SwapMaskContext,
    ) {
        self.encode_frame_masked(
            encoder,
            queue,
            camera,
            time_s,
            render_mode,
            swap_ctx,
            CrowdPassMask::ALL,
        );
    }

    fn encode_frame_setup_and_cull(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        time_s: f32,
        render_mode: RenderMode,
        swap_ctx: SwapMaskContext,
        cpass_ts: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let vp_mat = camera.view_projection_matrix();
        let inv_vp_mat = vp_mat.inverse();
        let vp = vp_mat.to_cols_array_2d();
        let inv_vp = inv_vp_mat.to_cols_array_2d();
        let frustum_planes = extract_frustum_planes_wgpu(&vp);

        let half_fov = (camera.fov_y_radians * 0.5).clamp(0.01, std::f32::consts::PI * 0.49);
        let ref_half_fov = DEFAULT_REFERENCE_VFOV_RAD * 0.5;
        let fov_ratio = half_fov.tan() / ref_half_fov.tan();

        let policy = self.config.lod_policy;
        let frame_u = CrowdFrameUniformsGpu {
            view_proj: vp,
            inv_view_proj: inv_vp,
            frustum_planes,
            cam_pos_fov_ratio: [
                camera.position.x,
                camera.position.y,
                camera.position.z,
                fov_ratio,
            ],
            lod_thresholds: [
                policy.thresholds.hero_max_m,
                policy.thresholds.near_max_m,
                policy.thresholds.crowd_max_m,
                policy.crossfade_width_m,
            ],
            lod_hysteresis: [
                policy.hysteresis_m,
                policy.hysteresis_ratio,
                policy.turn_mask_rad_s,
                swap_ctx.forced_emergency_margin_m.max(0.0),
            ],
            time_swap: [
                time_s,
                swap_ctx.camera_angular_speed_rad_s.abs(),
                DEFAULT_REFERENCE_HEIGHT_M,
                if swap_ctx.viewer_blink_active { 1.0 } else { 0.0 },
            ],
            counts_mode: [
                self.person_count,
                self.archetype_count,
                self.person_capacity as u32,
                render_mode as u32,
            ],
            pose_params: [
                self.bone_count,
                self.gait_cycles,
                self.frames_per_cycle,
                0,
            ],
        };
        queue.write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&frame_u));

        let imp_cam_u = CrowdImpostorCameraUniforms::new(
            vp,
            [camera.position.x, camera.position.y, camera.position.z],
            &self.impostor_atlas,
        );
        queue.write_buffer(&self.impostor_cam_buf, 0, bytemuck::bytes_of(&imp_cam_u));

        // Encoder-timeline resets (safe across multi-camera encoders, zero queue write clobbering).
        encoder.copy_buffer_to_buffer(
            &self.indirect_3d_reset_buf,
            0,
            &self.indirect_3d_buf,
            0,
            self.indirect_3d_reset_buf.size(),
        );
        encoder.copy_buffer_to_buffer(
            &self.indirect_quad_reset_buf,
            0,
            &self.indirect_quad_buf,
            0,
            self.indirect_quad_reset_buf.size(),
        );
        encoder.clear_buffer(&self.bucket_counts_buf, 0, None);
        encoder.clear_buffer(&self.stats_buf, 0, None);
        encoder.clear_buffer(&self.dispatch_args_buf, 0, None);

        // Pass 1 (`M8` O(N) prefix-sum compaction: cull_count -> prefix_sum -> scatter).
        if self.person_count > 0 {
            let workgroups = self.person_count.div_ceil(CROWD_CULL_WORKGROUP_SIZE);
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("crowd_cull_compact_pass"),
                timestamp_writes: cpass_ts,
            });
            cpass.set_pipeline(&self.cull_pipeline);
            cpass.set_bind_group(0, &self.cull_bg, &[]);
            cpass.dispatch_workgroups(workgroups, 1, 1);

            cpass.set_pipeline(&self.prefix_sum_pipeline);
            cpass.set_bind_group(0, &self.prefix_sum_bg, &[]);
            cpass.dispatch_workgroups(1, 1, 1);

            cpass.set_pipeline(&self.scatter_pipeline);
            cpass.set_bind_group(0, &self.scatter_bg, &[]);
            cpass.dispatch_workgroups_indirect(&self.dispatch_args_buf, 0);
        }
    }

    /// Variant of [`Self::encode_frame`] accepting a [`CrowdPassMask`] so benchmarks can
    /// isolate individual render pass timings on hardware with zero shader recompiles.
    /// Ships with `M8` (`O(N)` prefix-sum `instances_3d_buf`) and `M-OUT-1` (hardware
    /// backface culling on closed `Skin` indices, double-sided `Cloth+Eye+Hair`) ON by default.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_frame_masked(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        time_s: f32,
        render_mode: RenderMode,
        swap_ctx: SwapMaskContext,
        pass_mask: CrowdPassMask,
    ) {
        self.encode_frame_to_view(
            encoder,
            queue,
            camera,
            time_s,
            render_mode,
            swap_ctx,
            pass_mask,
            &self.color_view,
        );
    }

    /// Encodes the complete single-encoder GPU frame directly into an external `target_view`
    /// with zero intermediate copies and zero mid-frame CPU readbacks.
    ///
    /// `target_view` must match `self.width() × self.height()` and `config.color_format`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_frame_to_view(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        time_s: f32,
        render_mode: RenderMode,
        swap_ctx: SwapMaskContext,
        pass_mask: CrowdPassMask,
        target_view: &wgpu::TextureView,
    ) {
        let cpass_ts = self.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        let rpass_ts = self.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(2),
            end_of_pass_write_index: Some(3),
        });

        self.encode_frame_setup_and_cull(
            encoder,
            queue,
            camera,
            time_s,
            render_mode,
            swap_ctx,
            cpass_ts,
        );

        // Pass 2: Unified Depth-Tested Render Pass (Sky -> Plaza Ground -> Shadows -> 3D -> Impostors).
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("crowd_unified_render_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.46,
                        g: 0.62,
                        b: 0.84,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: rpass_ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        if pass_mask.sky_ground {
            rpass.set_pipeline(&self.sky_pipeline);
            rpass.set_bind_group(0, &self.sky_ground_bg, &[]);
            rpass.draw(0..3, 0..1);

            rpass.set_pipeline(&self.ground_pipeline);
            rpass.set_bind_group(0, &self.sky_ground_bg, &[]);
            rpass.draw(0..6, 0..1);
        }

        if self.person_count > 0 {
            if pass_mask.shadows {
                rpass.set_pipeline(&self.shadow_pipeline);
                rpass.set_bind_group(0, &self.shadow_bg, &[]);
                rpass.draw_indirect(
                    &self.indirect_quad_buf,
                    size_of::<DrawIndirectArgsGpu>() as u64,
                );
            }

            if pass_mask.skinned_3d {
                rpass.set_bind_group(0, &self.skinned_pose_bg, &[]);
                rpass.set_bind_group(1, &self.skinned_frame_bg, &[]);
                rpass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                rpass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);

                let stride_bytes = size_of::<DrawIndexedIndirectArgsGpu>() as u64;
                let b_count = self.bucket_bind_groups.len() as u64;

                // `M-OUT-1`: solid closed all-Skin indices (`[0..B]`) with hardware backface culling.
                rpass.set_pipeline(&self.skinned_pipeline_cull_back);
                for (bucket_idx, bucket_bg) in self.bucket_bind_groups.iter().enumerate() {
                    rpass.set_bind_group(2, bucket_bg, &[]);
                    rpass.draw_indexed_indirect(
                        &self.indirect_3d_buf,
                        (bucket_idx as u64) * stride_bytes,
                    );
                }

                // Double-sided ribbons (`[B..2B]`: Cloth + Eye + Hair + mixed) with `cull_mode: None`.
                rpass.set_pipeline(&self.skinned_pipeline);
                for (bucket_idx, bucket_bg) in self.bucket_bind_groups.iter().enumerate() {
                    rpass.set_bind_group(2, bucket_bg, &[]);
                    rpass.draw_indexed_indirect(
                        &self.indirect_3d_buf,
                        (b_count + bucket_idx as u64) * stride_bytes,
                    );
                }
            }

            if pass_mask.impostors {
                self.impostor_pipeline.encode_draw_indirect(
                    &mut rpass,
                    &self.impostor_frame_bg,
                    &self.indirect_quad_buf,
                    0,
                );
            }
        }
    }

    /// Encodes the opt-in 2-target `Rgba16Float` HDR + Portrait Guide MRT frame:
    /// - Target 0 (`@location(0)`): linear HDR radiance clamped finite to `[0.0, 65504.0]`
    ///   (preserving super-white specular highlights without 8-bit clipping).
    /// - Target 1 (`@location(1)`): `Rgba16Float` portrait guide matching
    ///   `PortraitRealismGpuRunner` / `RaysHouse` semantics:
    ///   - `.xy`: right-handed camera-space octahedral unit shading normal (`+Z` toward viewer)
    ///   - `.z`: planar camera-space linear view depth (`> 0.0` foreground, `-1.0` sky/miss)
    ///   - `.w`: `f32(flags) + clamp(roughness, 0.0, 0.984375)` (`PORTRAIT_FLAG_SKIN`,
    ///     `PORTRAIT_FLAG_EYE_IRIS`, `PORTRAIT_FLAG_HAIR`, exact integer recovery in `f16`).
    ///
    /// Reuses the exact `vs_skinned_3d` vertex shader and `#1244` Instinct live skin palette seam.
    /// Draws sky, ground, shadows (target 0 only; target 1 write mask empty), and all 3D skinned
    /// tiers (`HeroLod0` / `NearLod1` / `CrowdLod2`). `ImpostorLod3` quads are omitted because
    /// `CrowdImpostorPipeline` targets single-attachment output; pass
    /// [`RenderMode::ReferenceFullHero`] for full 3D coverage across all distances.
    pub fn encode_hdr_portrait_mrt_frame(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        time_s: f32,
        render_mode: RenderMode,
        swap_ctx: SwapMaskContext,
    ) -> Result<(), &'static str> {
        let Some(mrt) = self.hdr_portrait_mrt.as_ref() else {
            return Err("CrowdRenderer HDR+Portrait MRT is disabled (set enable_hdr_portrait_mrt: true)");
        };

        let portrait_cam_u = CrowdPortraitCameraUniformsGpu::from_camera(camera);
        queue.write_buffer(
            &mrt.portrait_cam_buf,
            0,
            bytemuck::bytes_of(&portrait_cam_u),
        );

        let cpass_ts = self.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        let rpass_ts = self.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(2),
            end_of_pass_write_index: Some(3),
        });

        self.encode_frame_setup_and_cull(
            encoder,
            queue,
            camera,
            time_s,
            render_mode,
            swap_ctx,
            cpass_ts,
        );

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("crowd_hdr_portrait_mrt_render_pass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &mrt.hdr_color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.46,
                            g: 0.62,
                            b: 0.84,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &mrt.portrait_guide_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: -1.0,
                            a: f64::from(CROWD_GUIDE_ROUGH_MAX),
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &mrt.portrait_albedo_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: rpass_ts,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        rpass.set_pipeline(&mrt.sky_mrt_pipeline);
        rpass.set_bind_group(0, &self.sky_ground_bg, &[]);
        rpass.set_bind_group(1, &mrt.portrait_cam_bg, &[]);
        rpass.draw(0..3, 0..1);

        rpass.set_pipeline(&mrt.ground_mrt_pipeline);
        rpass.set_bind_group(0, &self.sky_ground_bg, &[]);
        rpass.set_bind_group(1, &mrt.portrait_cam_bg, &[]);
        rpass.draw(0..6, 0..1);

        if self.person_count > 0 {
            rpass.set_pipeline(&mrt.shadow_mrt_pipeline);
            rpass.set_bind_group(0, &self.shadow_bg, &[]);
            rpass.draw_indirect(
                &self.indirect_quad_buf,
                size_of::<DrawIndirectArgsGpu>() as u64,
            );

            rpass.set_bind_group(0, &self.skinned_pose_bg, &[]);
            rpass.set_bind_group(1, &self.skinned_frame_bg, &[]);
            rpass.set_bind_group(3, &mrt.portrait_cam_bg, &[]);
            rpass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            rpass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);

            let stride_bytes = size_of::<DrawIndexedIndirectArgsGpu>() as u64;
            let b_count = self.bucket_bind_groups.len() as u64;

            rpass.set_pipeline(&mrt.skinned_mrt_pipeline_cull_back);
            for (bucket_idx, bucket_bg) in self.bucket_bind_groups.iter().enumerate() {
                rpass.set_bind_group(2, bucket_bg, &[]);
                rpass.draw_indexed_indirect(
                    &self.indirect_3d_buf,
                    (bucket_idx as u64) * stride_bytes,
                );
            }

            rpass.set_pipeline(&mrt.skinned_mrt_pipeline);
            for (bucket_idx, bucket_bg) in self.bucket_bind_groups.iter().enumerate() {
                rpass.set_bind_group(2, bucket_bg, &[]);
                rpass.draw_indexed_indirect(
                    &self.indirect_3d_buf,
                    (b_count + bucket_idx as u64) * stride_bytes,
                );
            }
        }

        Ok(())
    }

    fn readback_hdr_portrait_mrt_inner(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        time_s: f32,
        render_mode: RenderMode,
        swap_ctx: SwapMaskContext,
        read_albedo: bool,
    ) -> Option<(Vec<[f32; 4]>, Vec<[f32; 4]>, Option<Vec<[f32; 4]>>)> {
        let mrt = self.hdr_portrait_mrt.as_ref()?;
        let width = self.config.width;
        let height = self.config.height;
        let unpadded_f16 = width * 8;
        let unpadded_rgba8 = width * 4;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("crowd_renderer_hdr_mrt_readback_encoder"),
        });
        self.encode_hdr_portrait_mrt_frame(
            &mut encoder,
            queue,
            camera,
            time_s,
            render_mode,
            swap_ctx,
        )
        .ok()?;
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let layout_f16 = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(mrt.readback_padded_bpr_f16),
            rows_per_image: Some(height),
        };
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &mrt.hdr_color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &mrt.hdr_readback_staging_buf,
                layout: layout_f16,
            },
            extent,
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &mrt.portrait_guide_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &mrt.guide_readback_staging_buf,
                layout: layout_f16,
            },
            extent,
        );
        if read_albedo {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &mrt.portrait_albedo_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &mrt.albedo_readback_staging_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(mrt.readback_padded_bpr_rgba8),
                        rows_per_image: Some(height),
                    },
                },
                extent,
            );
        }
        queue.submit(Some(encoder.finish()));

        let read_buf = |buf: &wgpu::Buffer,
                        padded_bpr: u32,
                        unpadded: u32,
                        is_f16: bool|
         -> Result<Vec<[f32; 4]>, CrowdReadbackError> {
            map_buffer_read_checked(device, buf, |mapped| {
                let mut out = Vec::with_capacity((width * height) as usize);
                for row in 0..height as usize {
                    let row_start = row * (padded_bpr as usize);
                    let row_end = row_start + (unpadded as usize);
                    if row_end > mapped.len() {
                        return Err(CrowdReadbackError::ShortBuffer {
                            expected: row_end,
                            actual: mapped.len(),
                        });
                    }
                    let row_bytes = &mapped[row_start..row_end];
                    if is_f16 {
                        for px in row_bytes.chunks_exact(8) {
                            // Preserve raw decoded f16 values (including NaN/Inf) so callers and
                            // tests genuinely audit shader non-finite regressions without masking.
                            out.push([
                                crate::gaussian_causal_splats::f16_to_f32(u16::from_le_bytes([px[0], px[1]])),
                                crate::gaussian_causal_splats::f16_to_f32(u16::from_le_bytes([px[2], px[3]])),
                                crate::gaussian_causal_splats::f16_to_f32(u16::from_le_bytes([px[4], px[5]])),
                                crate::gaussian_causal_splats::f16_to_f32(u16::from_le_bytes([px[6], px[7]])),
                            ]);
                        }
                    } else {
                        for px in row_bytes.chunks_exact(4) {
                            out.push([
                                f32::from(px[0]) / 255.0,
                                f32::from(px[1]) / 255.0,
                                f32::from(px[2]) / 255.0,
                                f32::from(px[3]) / 255.0,
                            ]);
                        }
                    }
                }
                Ok(out)
            })
        };

        let hdr = read_buf(
            &mrt.hdr_readback_staging_buf,
            mrt.readback_padded_bpr_f16,
            unpadded_f16,
            true,
        )
        .ok()?;
        let guide = read_buf(
            &mrt.guide_readback_staging_buf,
            mrt.readback_padded_bpr_f16,
            unpadded_f16,
            true,
        )
        .ok()?;
        let albedo = if read_albedo {
            Some(
                read_buf(
                    &mrt.albedo_readback_staging_buf,
                    mrt.readback_padded_bpr_rgba8,
                    unpadded_rgba8,
                    false,
                )
                .ok()?,
            )
        } else {
            None
        };
        Some((hdr, guide, albedo))
    }

    /// Renders one opt-in HDR + Portrait Guide MRT frame and reads back both `Rgba16Float`
    /// targets unpacked to tightly packed `width × height` `[f32; 4]` arrays.
    /// Returns `None` when [`CrowdRendererConfig::enable_hdr_portrait_mrt`] is `false`.
    #[must_use]
    pub fn readback_hdr_portrait_mrt_f32(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        time_s: f32,
        render_mode: RenderMode,
        swap_ctx: SwapMaskContext,
    ) -> Option<(Vec<[f32; 4]>, Vec<[f32; 4]>)> {
        let (hdr, guide, _) = self.readback_hdr_portrait_mrt_inner(
            device,
            queue,
            camera,
            time_s,
            render_mode,
            swap_ctx,
            false,
        )?;
        Some((hdr, guide))
    }

    /// Renders one opt-in HDR + Portrait Guide + Base Albedo MRT frame and reads back all three
    /// targets (`hdr_rgba16f`, `guide_rgba16f`, `albedo_rgba8unorm`) unpacked to tightly packed
    /// `width × height` `[f32; 4]` arrays.
    /// Returns `None` when [`CrowdRendererConfig::enable_hdr_portrait_mrt`] is `false`.
    #[must_use]
    pub fn readback_hdr_portrait_mrt_with_albedo_f32(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        time_s: f32,
        render_mode: RenderMode,
        swap_ctx: SwapMaskContext,
    ) -> Option<(Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>)> {
        let (hdr, guide, albedo) = self.readback_hdr_portrait_mrt_inner(
            device,
            queue,
            camera,
            time_s,
            render_mode,
            swap_ctx,
            true,
        )?;
        Some((hdr, guide, albedo?))
    }

    /// Variant of [`Self::render_frame_timed`] returning both end-to-end GPU-synced wall ms
    /// and exact hardware `TIMESTAMP_QUERY` split (`cull_compute_ms`, `render_pass_ms`)
    /// when `TIMESTAMP_QUERY` is available on the adapter.
    #[must_use]
    pub fn render_frame_timed_masked(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        time_s: f32,
        render_mode: RenderMode,
        swap_ctx: SwapMaskContext,
        pass_mask: CrowdPassMask,
    ) -> (CrowdFrameTiming, Option<CrowdGpuPassTimings>) {
        let t0 = Instant::now();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("crowd_renderer_timed_masked_encoder"),
        });
        self.encode_frame_masked(
            &mut encoder,
            queue,
            camera,
            time_s,
            render_mode,
            swap_ctx,
            pass_mask,
        );
        if let (Some(qs), Some(res_buf), Some(rb_buf)) = (
            self.ts_query_set.as_ref(),
            self.ts_resolve_buf.as_ref(),
            self.ts_readback_buf.as_ref(),
        ) {
            encoder.resolve_query_set(qs, 0..4, res_buf, 0);
            encoder.copy_buffer_to_buffer(res_buf, 0, rb_buf, 0, 4 * 8);
        }
        queue.submit(Some(encoder.finish()));
        let encode_submit_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let gpu_ms = t0.elapsed().as_secs_f64() * 1_000.0;

        let ts_split = self.ts_readback_buf.as_ref().and_then(|rb_buf| {
            let ts = map_buffer_read_checked(device, rb_buf, |mapped| {
                read_pod_slice_aligned::<u64>(mapped, 4)
            })
            .ok()?;
            let period_ms = f64::from(self.ts_period_ns) * 1e-6;
            let cull_ms = if self.person_count > 0 && ts[1] >= ts[0] {
                (ts[1] - ts[0]) as f64 * period_ms
            } else {
                0.0
            };
            let render_ms = if ts[3] >= ts[2] {
                (ts[3] - ts[2]) as f64 * period_ms
            } else {
                0.0
            };
            Some(CrowdGpuPassTimings {
                cull_compute_ms: cull_ms,
                render_pass_ms: render_ms,
            })
        });

        (
            CrowdFrameTiming {
                gpu_ms,
                encode_submit_ms,
            },
            ts_split,
        )
    }

    /// Encodes, submits, and waits for full GPU completion (`PollType::wait_indefinitely()`)
    /// so returned [`CrowdFrameTiming::gpu_ms`] is honest end-to-end hardware wall time.
    #[must_use]
    pub fn render_frame_timed(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        time_s: f32,
        render_mode: RenderMode,
        swap_ctx: SwapMaskContext,
    ) -> CrowdFrameTiming {
        let t0 = Instant::now();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("crowd_renderer_timed_encoder"),
        });
        self.encode_frame(&mut encoder, queue, camera, time_s, render_mode, swap_ctx);
        queue.submit(Some(encoder.finish()));
        let encode_submit_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let gpu_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        CrowdFrameTiming {
            gpu_ms,
            encode_submit_ms,
        }
    }

    /// Fallible variant of [`Self::render_frame_rgba8`] using wgpu-30 Idle-safe readback.
    pub fn try_render_frame_rgba8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        time_s: f32,
        render_mode: RenderMode,
        swap_ctx: SwapMaskContext,
    ) -> Result<Vec<u8>, CrowdReadbackError> {
        let width = self.config.width;
        let height = self.config.height;
        let unpadded = width * 4;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("crowd_renderer_rgba8_encoder"),
        });
        self.encode_frame(&mut encoder, queue, camera, time_s, render_mode, swap_ctx);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.readback_padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        map_buffer_read_checked(device, &self.readback_staging_buf, |mapped| {
            let mut out = Vec::with_capacity((width * height * 4) as usize);
            for row in 0..height as usize {
                let start = row * (self.readback_padded_bpr as usize);
                let end = start + (unpadded as usize);
                if end > mapped.len() {
                    return Err(CrowdReadbackError::ShortBuffer {
                        expected: end,
                        actual: mapped.len(),
                    });
                }
                out.extend_from_slice(&mapped[start..end]);
            }
            Ok(out)
        })
    }

    /// Renders one frame and reads back tightly packed `width × height × 4` RGBA8 pixels
    /// for PNG export and perceptual parity verification (`compute_psnr_rgba8`, `compute_ssim_rgba8`).
    #[must_use]
    pub fn render_frame_rgba8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &PerspectiveCamera3D,
        time_s: f32,
        render_mode: RenderMode,
        swap_ctx: SwapMaskContext,
    ) -> Vec<u8> {
        self.try_render_frame_rgba8(device, queue, camera, time_s, render_mode, swap_ctx)
            .unwrap_or_default()
    }

    /// Fallible variant of [`Self::readback_stats`] using wgpu-30 Idle-safe alignment-safe `Pod` readback.
    pub fn try_readback_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<CrowdFrameStats, CrowdReadbackError> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("crowd_renderer_stats_copy_encoder"),
        });
        encoder.copy_buffer_to_buffer(
            &self.stats_buf,
            0,
            &self.stats_readback_buf,
            0,
            size_of::<CrowdCullStatsRawGpu>() as u64,
        );
        queue.submit(Some(encoder.finish()));

        let raw: CrowdCullStatsRawGpu =
            map_buffer_read_checked(device, &self.stats_readback_buf, read_pod_aligned)?;

        // Each (arch, tier) bucket submits 2 indirect draws (`M-OUT-1`: solid all-Skin + double-sided Ribbon).
        let draw_calls_3d = self.archetype_count * (CROWD_3D_TIERS as u32) * 2;
        Ok(CrowdFrameStats {
            total_people: self.person_count,
            visible_people: raw.visible_people,
            culled_people: raw.culled_people,
            hero_instances: raw.hero_instances,
            near_instances: raw.near_instances,
            crowd_instances: raw.crowd_instances,
            impostor_instances: raw.impostor_instances,
            crossfade_dual_people: raw.crossfade_dual_people,
            swap_deferred_people: raw.swap_deferred_people,
            draw_calls_3d,
            draw_calls_impostor: 1,
            draw_calls_shadow: 1,
            draw_calls_crowd_total: draw_calls_3d + 2,
        })
    }

    /// Reads back the 32-byte GPU atomic culling/LOD statistics from the last rendered frame.
    /// Never called during steady-state [`Self::render_frame_timed`].
    #[must_use]
    pub fn readback_stats(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> CrowdFrameStats {
        let draw_calls_3d = self.archetype_count * (CROWD_3D_TIERS as u32) * 2;
        self.try_readback_stats(device, queue)
            .unwrap_or(CrowdFrameStats {
                total_people: self.person_count,
                visible_people: 0,
                culled_people: 0,
                hero_instances: 0,
                near_instances: 0,
                crowd_instances: 0,
                impostor_instances: 0,
                crossfade_dual_people: 0,
                swap_deferred_people: 0,
                draw_calls_3d,
                draw_calls_impostor: 1,
                draw_calls_shadow: 1,
                draw_calls_crowd_total: draw_calls_3d + 2,
            })
    }

    #[inline]
    #[must_use]
    pub fn impostor_atlas(&self) -> &CrowdImpostorAtlas {
        &self.impostor_atlas
    }

    #[inline]
    #[must_use]
    pub fn mesh_descs(&self) -> &[ArchetypeTierMeshDesc] {
        &self.mesh_descs
    }

    #[inline]
    #[must_use]
    pub const fn archetype_count(&self) -> u32 {
        self.archetype_count
    }

    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.config.width
    }

    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.config.height
    }

    #[inline]
    #[must_use]
    pub const fn person_count(&self) -> u32 {
        self.person_count
    }

    #[inline]
    #[must_use]
    pub const fn pose_atlas_bytes(&self) -> u64 {
        self.pose_atlas_bytes
    }

    #[inline]
    #[must_use]
    pub const fn total_3d_mesh_bytes(&self) -> u64 {
        self.mesh_bytes
    }

    /// Total GPU bytes allocated for compacted 3D, live pose slot, pending 3D, & impostor instance buffers.
    #[inline]
    #[must_use]
    pub fn instance_buffers_bytes(&self) -> u64 {
        self.instances_3d_buf.size()
            + self.inst_pose_slot_buf.size()
            + self.pending_3d_buf.size()
            + self.instances_impostor_buf.size()
    }

    #[inline]
    #[must_use]
    pub fn instances_3d_bytes(&self) -> u64 {
        self.instances_3d_buf.size()
    }

    #[inline]
    #[must_use]
    pub fn pending_3d_bytes(&self) -> u64 {
        self.pending_3d_buf.size()
    }

    #[inline]
    #[must_use]
    pub const fn gpu_buffer_realloc_count(&self) -> u64 {
        self.realloc_count
    }

    #[inline]
    #[must_use]
    pub const fn has_hdr_portrait_mrt(&self) -> bool {
        self.hdr_portrait_mrt.is_some()
    }

    /// Zero-readback offscreen color target texture populated by [`Self::encode_frame`] and
    /// [`Self::encode_frame_masked`].
    #[inline]
    #[must_use]
    pub fn color_texture(&self) -> &wgpu::Texture {
        &self.color_tex
    }

    /// Zero-readback view into [`Self::color_texture`].
    #[inline]
    #[must_use]
    pub fn color_view(&self) -> &wgpu::TextureView {
        &self.color_view
    }

    #[inline]
    #[must_use]
    pub fn hdr_color_texture(&self) -> Option<&wgpu::Texture> {
        self.hdr_portrait_mrt.as_ref().map(|m| &m.hdr_color_tex)
    }

    #[inline]
    #[must_use]
    pub fn hdr_color_view(&self) -> Option<&wgpu::TextureView> {
        self.hdr_portrait_mrt.as_ref().map(|m| &m.hdr_color_view)
    }

    #[inline]
    #[must_use]
    pub fn portrait_guide_texture(&self) -> Option<&wgpu::Texture> {
        self.hdr_portrait_mrt
            .as_ref()
            .map(|m| &m.portrait_guide_tex)
    }

    #[inline]
    #[must_use]
    pub fn portrait_guide_view(&self) -> Option<&wgpu::TextureView> {
        self.hdr_portrait_mrt
            .as_ref()
            .map(|m| &m.portrait_guide_view)
    }

    #[inline]
    #[must_use]
    pub fn portrait_albedo_texture(&self) -> Option<&wgpu::Texture> {
        self.hdr_portrait_mrt
            .as_ref()
            .map(|m| &m.portrait_albedo_tex)
    }

    #[inline]
    #[must_use]
    pub fn portrait_albedo_view(&self) -> Option<&wgpu::TextureView> {
        self.hdr_portrait_mrt
            .as_ref()
            .map(|m| &m.portrait_albedo_view)
    }
}

// ============================================================================
// Internal Buffer & Render Target Builders
// ============================================================================

#[inline]
fn bgl_buf(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_population_buffers(
    device: &wgpu::Device,
    capacity: usize,
) -> (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
) {
    let cap = capacity.max(1);
    let people_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd_renderer_people_buf"),
        size: (cap * size_of::<CrowdPersonGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // `M8`: O(N) prefix-sum compacted 3D buffer — strictly 2 * cap regardless of archetype count K!
    let instances_3d_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd_renderer_instances_3d_buf"),
        size: (cap * 2 * size_of::<CrowdSkinnedInstanceGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    // Side buffer keeping `CrowdSkinnedInstanceGpu` at exact 48 B (`0` = baked atlas, `slot + 1` = live palette).
    let inst_pose_slot_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd_renderer_inst_pose_slot_buf"),
        size: (cap * 2 * size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let pending_3d_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd_renderer_pending_3d_buf"),
        size: (cap * 2 * size_of::<Pending3dRefGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let instances_impostor_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd_renderer_instances_impostor_buf"),
        size: (cap * size_of::<CrowdImpostorInstanceGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let instances_shadow_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd_renderer_instances_shadow_buf"),
        size: (cap * size_of::<CrowdShadowInstanceGpu>()) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    (
        people_buf,
        instances_3d_buf,
        inst_pose_slot_buf,
        pending_3d_buf,
        instances_impostor_buf,
        instances_shadow_buf,
    )
}

#[allow(clippy::too_many_arguments)]
fn create_cull_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_uniform_buf: &wgpu::Buffer,
    people_buf: &wgpu::Buffer,
    cloth_fold_buf: &wgpu::Buffer,
    indirect_quad_buf: &wgpu::Buffer,
    instances_impostor_buf: &wgpu::Buffer,
    instances_shadow_buf: &wgpu::Buffer,
    stats_buf: &wgpu::Buffer,
    pending_3d_buf: &wgpu::Buffer,
    bucket_counts_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("crowd_cull_compact_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: people_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: cloth_fold_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: indirect_quad_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: instances_impostor_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: instances_shadow_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: stats_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: pending_3d_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: bucket_counts_buf.as_entire_binding(),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn create_scatter_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_uniform_buf: &wgpu::Buffer,
    people_buf: &wgpu::Buffer,
    pending_3d_buf: &wgpu::Buffer,
    bucket_offsets_buf: &wgpu::Buffer,
    instances_3d_buf: &wgpu::Buffer,
    stats_buf: &wgpu::Buffer,
    inst_pose_slot_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("crowd_scatter_3d_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: people_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: pending_3d_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: bucket_offsets_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: instances_3d_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: stats_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: inst_pose_slot_buf.as_entire_binding(),
            },
        ],
    })
}

fn create_shadow_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_uniform_buf: &wgpu::Buffer,
    lighting_uniform_buf: &wgpu::Buffer,
    instances_shadow_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("crowd_shadow_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: lighting_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: instances_shadow_buf.as_entire_binding(),
            },
        ],
    })
}

fn create_skinned_pose_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    pose_bones_buf: &wgpu::Buffer,
    live_palette_buf: &wgpu::Buffer,
    bone_to_slot_buf: &wgpu::Buffer,
    live_pose_uniform_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("crowd_skinned_pose_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: pose_bones_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: live_palette_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: bone_to_slot_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: live_pose_uniform_buf.as_entire_binding(),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn create_skinned_frame_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_uniform_buf: &wgpu::Buffer,
    lighting_uniform_buf: &wgpu::Buffer,
    instances_3d_buf: &wgpu::Buffer,
    bucket_offsets_buf: &wgpu::Buffer,
    inst_pose_slot_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("crowd_skinned_frame_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: lighting_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: instances_3d_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: bucket_offsets_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: inst_pose_slot_buf.as_entire_binding(),
            },
        ],
    })
}

fn create_render_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    color_format: wgpu::TextureFormat,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Buffer,
    u32,
) {
    let extent = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("crowd_renderer_color_target"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: color_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("crowd_renderer_depth_target"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let unpadded = width * 4;
    let padded_bpr = (unpadded + align - 1) & !(align - 1);
    let readback_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd_renderer_rgba8_readback_staging"),
        size: u64::from(padded_bpr) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    (
        color_tex,
        color_view,
        depth_tex,
        depth_view,
        readback_staging_buf,
        padded_bpr,
    )
}

fn create_hdr_mrt_targets(device: &wgpu::Device, width: u32, height: u32) -> HdrMrtTargets {
    let extent = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let hdr_color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("crowd_renderer_hdr_color_rgba16f"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let hdr_color_view = hdr_color_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let portrait_guide_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("crowd_renderer_portrait_guide_rgba16f"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let portrait_guide_view =
        portrait_guide_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let portrait_albedo_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("crowd_renderer_portrait_albedo_rgba8unorm"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let portrait_albedo_view =
        portrait_albedo_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let unpadded_f16 = width * 8;
    let readback_padded_bpr_f16 = (unpadded_f16 + align - 1) & !(align - 1);
    let buf_size_f16 = u64::from(readback_padded_bpr_f16) * u64::from(height);
    let hdr_readback_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd_renderer_hdr_f16_readback_staging"),
        size: buf_size_f16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let guide_readback_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd_renderer_portrait_guide_f16_readback_staging"),
        size: buf_size_f16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let unpadded_rgba8 = width * 4;
    let readback_padded_bpr_rgba8 = (unpadded_rgba8 + align - 1) & !(align - 1);
    let buf_size_rgba8 = u64::from(readback_padded_bpr_rgba8) * u64::from(height);
    let albedo_readback_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd_renderer_portrait_albedo_rgba8_readback_staging"),
        size: buf_size_rgba8,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    HdrMrtTargets {
        hdr_color_tex,
        hdr_color_view,
        portrait_guide_tex,
        portrait_guide_view,
        portrait_albedo_tex,
        portrait_albedo_view,
        hdr_readback_staging_buf,
        guide_readback_staging_buf,
        albedo_readback_staging_buf,
        readback_padded_bpr_f16,
        readback_padded_bpr_rgba8,
    }
}

#[allow(clippy::too_many_arguments)]
fn create_hdr_portrait_mrt(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    sky_ground_bgl: &wgpu::BindGroupLayout,
    shadow_bgl: &wgpu::BindGroupLayout,
    skinned_pose_bgl: &wgpu::BindGroupLayout,
    skinned_frame_bgl: &wgpu::BindGroupLayout,
    bucket_bgl: &wgpu::BindGroupLayout,
    skinned_vbo_layout: &wgpu::VertexBufferLayout<'_>,
) -> CrowdHdrPortraitMrt {
    let portrait_cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd_portrait_cam_uniforms"),
        size: size_of::<CrowdPortraitCameraUniformsGpu>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let portrait_cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("crowd_portrait_cam_bgl"),
        entries: &[bgl_buf(
            0,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::BufferBindingType::Uniform,
        )],
    });
    let portrait_cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("crowd_portrait_cam_bg"),
        layout: &portrait_cam_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: portrait_cam_buf.as_entire_binding(),
        }],
    });

    let mrt_targets_opaque: [Option<wgpu::ColorTargetState>; 3] = [
        Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba16Float,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }),
        Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba16Float,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }),
        Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }),
    ];
    let mrt_targets_shadow: [Option<wgpu::ColorTargetState>; 3] = [
        Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba16Float,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        }),
        Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba16Float,
            blend: None,
            write_mask: wgpu::ColorWrites::empty(),
        }),
        Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: wgpu::ColorWrites::empty(),
        }),
    ];

    let sky_ground_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("crowd_ground_sky_hdr_mrt_wgsl"),
        source: wgpu::ShaderSource::Wgsl(CrowdRenderer::ground_sky_hdr_mrt_wgsl().into()),
    });
    let sky_ground_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("crowd_ground_sky_hdr_mrt_pl"),
        bind_group_layouts: &[Some(sky_ground_bgl), Some(&portrait_cam_bgl)],
        immediate_size: 0,
    });
    let sky_mrt_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("crowd_sky_hdr_mrt_pipeline"),
        layout: Some(&sky_ground_pl),
        vertex: wgpu::VertexState {
            module: &sky_ground_sm,
            entry_point: Some("vs_sky"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &sky_ground_sm,
            entry_point: Some("fs_sky_hdr_mrt"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &mrt_targets_opaque,
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let ground_mrt_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("crowd_ground_hdr_mrt_pipeline"),
        layout: Some(&sky_ground_pl),
        vertex: wgpu::VertexState {
            module: &sky_ground_sm,
            entry_point: Some("vs_ground"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &sky_ground_sm,
            entry_point: Some("fs_ground_hdr_mrt"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &mrt_targets_opaque,
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let shadow_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("crowd_shadow_hdr_mrt_wgsl"),
        source: wgpu::ShaderSource::Wgsl(CrowdRenderer::shadow_hdr_mrt_wgsl().into()),
    });
    let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("crowd_shadow_hdr_mrt_pl"),
        bind_group_layouts: &[Some(shadow_bgl)],
        immediate_size: 0,
    });
    let shadow_mrt_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("crowd_shadow_hdr_mrt_pipeline"),
        layout: Some(&shadow_pl),
        vertex: wgpu::VertexState {
            module: &shadow_sm,
            entry_point: Some("vs_shadow"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shadow_sm,
            entry_point: Some("fs_shadow_hdr_mrt"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &mrt_targets_shadow,
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: -2,
                slope_scale: -1.0,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let skinned_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("crowd_skinned_3d_hdr_mrt_wgsl"),
        source: wgpu::ShaderSource::Wgsl(CrowdRenderer::skinned_3d_hdr_mrt_wgsl().into()),
    });
    let skinned_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("crowd_skinned_3d_hdr_mrt_pl"),
        bind_group_layouts: &[
            Some(skinned_pose_bgl),
            Some(skinned_frame_bgl),
            Some(bucket_bgl),
            Some(&portrait_cam_bgl),
        ],
        immediate_size: 0,
    });
    let skinned_mrt_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("crowd_skinned_3d_hdr_mrt_pipeline"),
        layout: Some(&skinned_pl),
        vertex: wgpu::VertexState {
            module: &skinned_sm,
            entry_point: Some("vs_skinned_3d"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(skinned_vbo_layout.clone())],
        },
        fragment: Some(wgpu::FragmentState {
            module: &skinned_sm,
            entry_point: Some("fs_skinned_3d_hdr_mrt"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &mrt_targets_opaque,
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let skinned_mrt_pipeline_cull_back =
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crowd_skinned_3d_hdr_mrt_cull_back_pipeline"),
            layout: Some(&skinned_pl),
            vertex: wgpu::VertexState {
                module: &skinned_sm,
                entry_point: Some("vs_skinned_3d"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(skinned_vbo_layout.clone())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &skinned_sm,
                entry_point: Some("fs_skinned_3d_hdr_mrt"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &mrt_targets_opaque,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

    let targets = create_hdr_mrt_targets(device, width, height);

    CrowdHdrPortraitMrt {
        portrait_cam_buf,
        portrait_cam_bg,
        sky_mrt_pipeline,
        ground_mrt_pipeline,
        shadow_mrt_pipeline,
        skinned_mrt_pipeline,
        skinned_mrt_pipeline_cull_back,
        hdr_color_tex: targets.hdr_color_tex,
        hdr_color_view: targets.hdr_color_view,
        portrait_guide_tex: targets.portrait_guide_tex,
        portrait_guide_view: targets.portrait_guide_view,
        portrait_albedo_tex: targets.portrait_albedo_tex,
        portrait_albedo_view: targets.portrait_albedo_view,
        hdr_readback_staging_buf: targets.hdr_readback_staging_buf,
        guide_readback_staging_buf: targets.guide_readback_staging_buf,
        albedo_readback_staging_buf: targets.albedo_readback_staging_buf,
        readback_padded_bpr_f16: targets.readback_padded_bpr_f16,
        readback_padded_bpr_rgba8: targets.readback_padded_bpr_rgba8,
    }
}

// ============================================================================
// Embedded WGSL Shaders
// ============================================================================

/// GPU compute shader (`@workgroup_size(64)`) performing exact 6-plane frustum culling,
/// hysteresis + `SwapMaskContext` LOD selection, `4.0 m` dual-emission blue-noise
/// cross-fade, and atomic stream compaction into `K × 3` 3D buckets + `1` impostor bucket.
pub const CROWD_CULL_COMPACT_WGSL: &str = r#"
struct CrowdFrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    cam_pos_fov_ratio: vec4<f32>,
    lod_thresholds: vec4<f32>,
    lod_hysteresis: vec4<f32>,
    time_swap: vec4<f32>,
    counts_mode: vec4<u32>,
    pose_params: vec4<u32>,
};

struct CrowdPersonGpu {
    world_pos_yaw: vec4<f32>,
    scale_phase_seed: vec4<f32>,
    arch_cycle_tier_flags: vec4<u32>,
    skin_tint_fold: vec4<f32>,
    hair_tint_speed: vec4<f32>,
    cloth_tint_pad: vec4<f32>,
};

struct DrawIndexedIndirectArgsAtomic {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct DrawIndirectArgsAtomic {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

struct CrowdSkinnedInstanceGpu {
    world_pos_yaw: vec4<f32>,
    scale_phase_cycle_fade: vec4<u32>,
    tints_packed: vec4<u32>,
};

struct CrowdImpostorInstanceGpu {
    world_pos_yaw: vec4<f32>,
    scale_phase_arch_blend: vec4<u32>,
    tints_packed: vec4<u32>,
};

struct CrowdShadowInstanceGpu {
    world_pos_height: vec4<f32>,
    width_dist_yaw_pad: vec4<f32>,
};

struct CrowdCullStatsAtomic {
    visible_people: atomic<u32>,
    culled_people: atomic<u32>,
    hero_instances: atomic<u32>,
    near_instances: atomic<u32>,
    crowd_instances: atomic<u32>,
    impostor_instances: atomic<u32>,
    crossfade_dual_people: atomic<u32>,
    swap_deferred_people: atomic<u32>,
    pending_3d_count: atomic<u32>,
    _pad0: atomic<u32>,
    _pad1: atomic<u32>,
    _pad2: atomic<u32>,
};

struct Pending3dRefGpu {
    person_idx: u32,
    bucket_and_slot: u32,
    phase_bits: u32,
    fade_fold_packed: u32,
};

@group(0) @binding(0) var<uniform> u_frame: CrowdFrameUniforms;
@group(0) @binding(1) var<storage, read_write> b_people: array<CrowdPersonGpu>;
@group(0) @binding(2) var<storage, read> b_cloth_folds: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> b_indirect_quads: array<DrawIndirectArgsAtomic>;
@group(0) @binding(4) var<storage, read_write> b_instances_impostor: array<CrowdImpostorInstanceGpu>;
@group(0) @binding(5) var<storage, read_write> b_instances_shadow: array<CrowdShadowInstanceGpu>;
@group(0) @binding(6) var<storage, read_write> b_stats: CrowdCullStatsAtomic;
@group(0) @binding(7) var<storage, read_write> b_pending_3d: array<Pending3dRefGpu>;
@group(0) @binding(8) var<storage, read_write> b_bucket_counts: array<atomic<u32>>;

fn boundary_dist(rank: u32) -> f32 {
    if (rank == 0u) {
        return u_frame.lod_thresholds.x;
    } else if (rank == 1u) {
        return u_frame.lod_thresholds.y;
    }
    return u_frame.lod_thresholds.z;
}

fn boundary_hysteresis(rank: u32) -> f32 {
    let base_h = max(u_frame.lod_hysteresis.x, 0.0);
    let ratio_h = max(u_frame.lod_hysteresis.y, 0.0);
    if (base_h == 0.0 && ratio_h == 0.0) {
        return 0.0;
    }
    let b = boundary_dist(rank);
    let raw = max(base_h, b * ratio_h);
    let b0 = u_frame.lod_thresholds.x;
    let b1 = u_frame.lod_thresholds.y;
    let b2 = u_frame.lod_thresholds.z;
    var max_safe = (b2 - b1) * 0.4;
    if (rank == 0u) {
        max_safe = min(b0 * 0.4, (b1 - b0) * 0.4);
    } else if (rank == 1u) {
        max_safe = min((b1 - b0) * 0.4, (b2 - b1) * 0.4);
    }
    return min(raw, max(max_safe, 0.0));
}

fn classify_raw_tier(d: f32) -> u32 {
    if (d < u_frame.lod_thresholds.x) {
        return 0u;
    } else if (d < u_frame.lod_thresholds.y) {
        return 1u;
    } else if (d < u_frame.lod_thresholds.z) {
        return 2u;
    }
    return 3u;
}

fn classify_hysteresis(prev_tier: u32, d: f32) -> u32 {
    var rank = min(prev_tier, 3u);
    loop {
        if (rank >= 3u) {
            break;
        }
        let trig = boundary_dist(rank) + boundary_hysteresis(rank);
        if (d >= trig) {
            rank = rank + 1u;
        } else {
            break;
        }
    }
    loop {
        if (rank == 0u) {
            break;
        }
        let trig = boundary_dist(rank - 1u) - boundary_hysteresis(rank - 1u);
        if (d <= trig) {
            rank = rank - 1u;
        } else {
            break;
        }
    }
    return rank;
}

fn eval_swap_allowed(prev_tier: u32, target_tier: u32, d: f32) -> bool {
    if (prev_tier == target_tier) {
        return true;
    }
    if (u_frame.time_swap.w > 0.5) {
        return true;
    }
    if (u_frame.time_swap.y >= u_frame.lod_hysteresis.z) {
        return true;
    }
    let diff = select(prev_tier - target_tier, target_tier - prev_tier, target_tier > prev_tier);
    if (diff > 1u) {
        return true;
    }
    let emergency = max(u_frame.lod_hysteresis.w, 0.0);
    var overshoot = 0.0;
    if (target_tier > prev_tier) {
        let trig = boundary_dist(prev_tier) + boundary_hysteresis(prev_tier);
        overshoot = d - trig;
    } else {
        let trig = boundary_dist(target_tier) - boundary_hysteresis(target_tier);
        overshoot = trig - d;
    }
    return overshoot >= emergency;
}

fn sample_cloth_fold(cycle: u32, phase: f32, fold_scale: f32) -> f32 {
    let cycles = max(u_frame.pose_params.y, 1u);
    let fpc = max(u_frame.pose_params.z, 1u);
    let c = cycle % cycles;
    let scaled = fract(phase) * f32(fpc);
    let f0 = u32(floor(scaled)) % fpc;
    let f1 = (f0 + 1u) % fpc;
    let t = fract(scaled);
    let i0 = c * fpc + f0;
    let i1 = c * fpc + f1;
    let cap = arrayLength(&b_cloth_folds);
    if (i0 >= cap || i1 >= cap) {
        return 0.0;
    }
    let cf = mix(b_cloth_folds[i0], b_cloth_folds[i1], t);
    return clamp(cf.x * cf.w * 0.35 * fold_scale, -0.35, 0.35);
}

fn emit_3d_instance(
    person_idx: u32,
    arch_id: u32,
    tier: u32,
    phase: f32,
    fade_t: f32,
    fade_mode: f32,
    cloth_fold_amp: f32,
) {
    let bucket = arch_id * 3u + tier;
    if (bucket >= arrayLength(&b_bucket_counts)) {
        return;
    }
    let pslot = atomicAdd(&b_stats.pending_3d_count, 1u);
    if (pslot < arrayLength(&b_pending_3d)) {
        let slot = atomicAdd(&b_bucket_counts[bucket], 1u);
        let fade_mode_u = u32(fade_mode + 0.5) & 0x3u;
        b_pending_3d[pslot] = Pending3dRefGpu(
            person_idx,
            (bucket & 0xFFu) | (fade_mode_u << 8u) | (slot << 10u),
            bitcast<u32>(phase),
            pack2x16float(vec2<f32>(fade_t, cloth_fold_amp)),
        );
        if (tier == 0u) {
            atomicAdd(&b_stats.hero_instances, 1u);
        } else if (tier == 1u) {
            atomicAdd(&b_stats.near_instances, 1u);
        } else {
            atomicAdd(&b_stats.crowd_instances, 1u);
        }
    }
}

fn emit_impostor_instance(
    person: CrowdPersonGpu,
    arch_id: u32,
    phase: f32,
    lod_blend_alpha: f32,
    cloth_fold_amp: f32,
) {
    let stride = u_frame.counts_mode.z;
    let slot = atomicAdd(&b_indirect_quads[0].instance_count, 1u);
    let gait_cycle = person.arch_cycle_tier_flags.y;
    // P2-3: Clamp stationary cycles (`IdleShift = 0`, `ConversingSway = 3`) to neutral standing
    // stance (`0.0`) so standing people never start walking past the impostor threshold.
    let imp_phase = select(phase, 0.0, gait_cycle == 0u || gait_cycle == 3u);
    if (slot < stride) {
        let blend_bits = (pack2x16float(vec2<f32>(0.0, clamp(lod_blend_alpha, 0.0, 1.0))) >> 16u) & 0xFFFFu;
        b_instances_impostor[slot] = CrowdImpostorInstanceGpu(
            person.world_pos_yaw,
            vec4<u32>(
                pack2x16float(vec2<f32>(person.scale_phase_seed.x, person.scale_phase_seed.y)),
                bitcast<u32>(imp_phase),
                (arch_id & 0xFFFFu) | (blend_bits << 16u),
                pack2x16float(vec2<f32>(cloth_fold_amp, person.cloth_tint_pad.z)),
            ),
            vec4<u32>(
                pack2x16float(vec2<f32>(person.skin_tint_fold.x, person.skin_tint_fold.y)),
                pack2x16float(vec2<f32>(person.skin_tint_fold.z, person.hair_tint_speed.x)),
                pack2x16float(vec2<f32>(person.hair_tint_speed.y, person.hair_tint_speed.z)),
                pack2x16float(vec2<f32>(person.cloth_tint_pad.x, person.cloth_tint_pad.y)),
            ),
        );
        atomicAdd(&b_stats.impostor_instances, 1u);
    }
}

fn emit_shadow_instance(person: CrowdPersonGpu, raw_dist: f32) {
    let stride = u_frame.counts_mode.z;
    let slot = atomicAdd(&b_indirect_quads[1].instance_count, 1u);
    if (slot < stride) {
        b_instances_shadow[slot] = CrowdShadowInstanceGpu(
            vec4<f32>(
                person.world_pos_yaw.xyz,
                person.scale_phase_seed.x,
            ),
            vec4<f32>(
                person.scale_phase_seed.y,
                raw_dist,
                person.world_pos_yaw.w,
                0.0,
            ),
        );
    }
}

fn emit_solid_tier(
    person_idx: u32,
    person: CrowdPersonGpu,
    arch_id: u32,
    tier: u32,
    phase: f32,
    cloth_fold_amp: f32,
) {
    if (tier < 3u) {
        emit_3d_instance(person_idx, arch_id, tier, phase, 0.0, 0.0, cloth_fold_amp);
    } else {
        emit_impostor_instance(person, arch_id, phase, 1.0, cloth_fold_amp);
    }
}

@compute @workgroup_size(64)
fn cs_cull_and_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_frame.counts_mode.x || idx >= arrayLength(&b_people)) {
        return;
    }

    let person = b_people[idx];
    let height_scale = max(person.scale_phase_seed.x, 0.25);
    let width_scale = max(person.scale_phase_seed.y, 0.25);
    let center = person.world_pos_yaw.xyz + vec3<f32>(0.0, 0.92 * height_scale, 0.0);
    let radius = 1.15 * max(height_scale, width_scale);

    // Exact 6-plane frustum sphere test.
    var visible = true;
    for (var p = 0u; p < 6u; p = p + 1u) {
        let pl = u_frame.frustum_planes[p];
        if (dot(pl.xyz, center) + pl.w < -radius) {
            visible = false;
            break;
        }
    }

    let raw_dist = length(center - u_frame.cam_pos_fov_ratio.xyz);
    let person_height_m = height_scale * u_frame.time_swap.z;
    let height_ratio = u_frame.time_swap.z / max(person_height_m, 0.25);
    let eff_dist = raw_dist * height_ratio * u_frame.cam_pos_fov_ratio.w;

    if (!visible) {
        // Offscreen swaps are always masked -> commit immediately into persistent prev_tier.
        b_people[idx].arch_cycle_tier_flags.z = classify_raw_tier(eff_dist);
        atomicAdd(&b_stats.culled_people, 1u);
        return;
    }

    atomicAdd(&b_stats.visible_people, 1u);
    emit_shadow_instance(person, raw_dist);

    let arch_count = max(u_frame.counts_mode.y, 1u);
    let arch_id = person.arch_cycle_tier_flags.x % arch_count;
    let gait_cycle = person.arch_cycle_tier_flags.y;
    let phase = fract(person.scale_phase_seed.z + u_frame.time_swap.x * person.hair_tint_speed.w);
    let cloth_fold_amp = sample_cloth_fold(gait_cycle, phase, person.skin_tint_fold.w);

    // RenderMode::ReferenceFullHero (1u): emit every visible person at full HeroLod0.
    if (u_frame.counts_mode.w == 1u) {
        emit_3d_instance(idx, arch_id, 0u, phase, 0.0, 0.0, cloth_fold_amp);
        return;
    }

    // RenderMode::FastMultiTier (0u): Frame-0 sentinel snap + GPU Hysteresis + SwapMaskContext.
    let raw_prev = person.arch_cycle_tier_flags.z;
    var active_tier: u32;
    var deferred = false;
    if (raw_prev == 0xFFFFFFFFu) {
        active_tier = classify_raw_tier(eff_dist);
        b_people[idx].arch_cycle_tier_flags.z = active_tier;
    } else {
        let prev_tier = min(raw_prev, 3u);
        let target_tier = classify_hysteresis(prev_tier, eff_dist);
        let swap_ok = eval_swap_allowed(prev_tier, target_tier, eff_dist);
        if (swap_ok) {
            active_tier = target_tier;
            if (active_tier != prev_tier) {
                b_people[idx].arch_cycle_tier_flags.z = active_tier;
            }
        } else {
            active_tier = prev_tier;
            deferred = true;
            atomicAdd(&b_stats.swap_deferred_people, 1u);
        }
    }

    // When a swap is deferred by SwapMaskContext, strictly hold ONLY `active_tier` at full opacity.
    let half_cf = max(u_frame.lod_thresholds.w * 0.5, 0.0);
    if (deferred || half_cf <= 1e-4) {
        emit_solid_tier(idx, person, arch_id, active_tier, phase, cloth_fold_amp);
        return;
    }

    let b0 = u_frame.lod_thresholds.x;
    let b1 = u_frame.lod_thresholds.y;
    let b2 = u_frame.lod_thresholds.z;
    let h0 = max(min(half_cf, min(b0 * 0.45, (b1 - b0) * 0.45)), 1e-4);
    let h1 = max(min(half_cf, min((b1 - b0) * 0.45, (b2 - b1) * 0.45)), 1e-4);
    let h2 = max(min(half_cf, (b2 - b1) * 0.45), 1e-4);

    let in_b0 = (eff_dist > b0 - h0) && (eff_dist < b0 + h0);
    let in_b1 = (eff_dist > b1 - h1) && (eff_dist < b1 + h1);
    let in_b2 = (eff_dist > b2 - h2) && (eff_dist < b2 + h2);

    if (active_tier == 0u) {
        if (in_b0) {
            let t = clamp((eff_dist - (b0 - h0)) / (2.0 * h0), 0.0, 1.0);
            emit_3d_instance(idx, arch_id, 0u, phase, t, 1.0, cloth_fold_amp);
            emit_3d_instance(idx, arch_id, 1u, phase, t, 2.0, cloth_fold_amp);
            atomicAdd(&b_stats.crossfade_dual_people, 1u);
        } else {
            emit_3d_instance(idx, arch_id, 0u, phase, 0.0, 0.0, cloth_fold_amp);
        }
    } else if (active_tier == 1u) {
        if (in_b0) {
            let t = clamp((eff_dist - (b0 - h0)) / (2.0 * h0), 0.0, 1.0);
            emit_3d_instance(idx, arch_id, 0u, phase, t, 1.0, cloth_fold_amp);
            emit_3d_instance(idx, arch_id, 1u, phase, t, 2.0, cloth_fold_amp);
            atomicAdd(&b_stats.crossfade_dual_people, 1u);
        } else if (in_b1) {
            let t = clamp((eff_dist - (b1 - h1)) / (2.0 * h1), 0.0, 1.0);
            emit_3d_instance(idx, arch_id, 1u, phase, t, 1.0, cloth_fold_amp);
            emit_3d_instance(idx, arch_id, 2u, phase, t, 2.0, cloth_fold_amp);
            atomicAdd(&b_stats.crossfade_dual_people, 1u);
        } else {
            emit_3d_instance(idx, arch_id, 1u, phase, 0.0, 0.0, cloth_fold_amp);
        }
    } else if (active_tier == 2u) {
        if (in_b1) {
            let t = clamp((eff_dist - (b1 - h1)) / (2.0 * h1), 0.0, 1.0);
            emit_3d_instance(idx, arch_id, 1u, phase, t, 1.0, cloth_fold_amp);
            emit_3d_instance(idx, arch_id, 2u, phase, t, 2.0, cloth_fold_amp);
            atomicAdd(&b_stats.crossfade_dual_people, 1u);
        } else if (in_b2) {
            let t = clamp((eff_dist - (b2 - h2)) / (2.0 * h2), 0.0, 1.0);
            emit_3d_instance(idx, arch_id, 2u, phase, t, 1.0, cloth_fold_amp);
            emit_impostor_instance(person, arch_id, phase, t, cloth_fold_amp);
            atomicAdd(&b_stats.crossfade_dual_people, 1u);
        } else {
            emit_3d_instance(idx, arch_id, 2u, phase, 0.0, 0.0, cloth_fold_amp);
        }
    } else {
        if (in_b2) {
            let t = clamp((eff_dist - (b2 - h2)) / (2.0 * h2), 0.0, 1.0);
            emit_3d_instance(idx, arch_id, 2u, phase, t, 1.0, cloth_fold_amp);
            emit_impostor_instance(person, arch_id, phase, t, cloth_fold_amp);
            atomicAdd(&b_stats.crossfade_dual_people, 1u);
        } else {
            emit_impostor_instance(person, arch_id, phase, 1.0, cloth_fold_amp);
        }
    }
}
"#;

/// `M8` single-workgroup exclusive prefix-sum shader: turns `K*3` atomic bucket counts into
/// packed `bucket_offsets[0..B]`, populates both `DrawIndexedIndirectArgs` slices
/// (`[0..B]` solid all-Skin | `[B..2B]` double-sided Cloth+Eye+Hair+mixed), and writes
/// the indirect compute dispatch count for `cs_scatter_3d`.
pub const CROWD_PREFIX_SUM_WGSL: &str = r#"
struct CrowdFrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    cam_pos_fov_ratio: vec4<f32>,
    lod_thresholds: vec4<f32>,
    lod_hysteresis: vec4<f32>,
    time_swap: vec4<f32>,
    counts_mode: vec4<u32>,
    pose_params: vec4<u32>,
};

struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct CrowdCullStatsRead {
    visible_people: u32,
    culled_people: u32,
    hero_instances: u32,
    near_instances: u32,
    crowd_instances: u32,
    impostor_instances: u32,
    crossfade_dual_people: u32,
    swap_deferred_people: u32,
    pending_3d_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u_frame: CrowdFrameUniforms;
@group(0) @binding(1) var<storage, read_write> b_bucket_counts: array<u32>;
@group(0) @binding(2) var<storage, read_write> b_bucket_offsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> b_indirect_3d: array<DrawIndexedIndirectArgs>;
@group(0) @binding(4) var<storage, read_write> b_dispatch_args: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> b_stats: CrowdCullStatsRead;

@compute @workgroup_size(1)
fn cs_prefix_sum_buckets() {
    let arch_count = max(u_frame.counts_mode.y, 1u);
    let bucket_count = min(
        arch_count * 3u,
        min(arrayLength(&b_bucket_counts), arrayLength(&b_bucket_offsets)),
    );
    var running = 0u;
    for (var b = 0u; b < bucket_count; b = b + 1u) {
        let c = b_bucket_counts[b];
        b_bucket_offsets[b] = running;
        running = running + c;
        b_indirect_3d[b].instance_count = c;
        b_indirect_3d[bucket_count + b].instance_count = c;
    }

    let max_pending = u_frame.counts_mode.z * 2u;
    let pending_clamped = min(b_stats.pending_3d_count, max_pending);
    let scatter_wg = (pending_clamped + 63u) / 64u;
    b_dispatch_args[0] = vec4<u32>(scatter_wg, 1u, 1u, 0u);
}
"#;

/// `M8` indirect scatter shader: packs every visible/cross-fading 3D instance into `2 * N`
/// tightly contiguous `48 B` slots (`O(N)` VRAM for any `K`).
pub const CROWD_SCATTER_3D_WGSL: &str = r#"
struct CrowdFrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    cam_pos_fov_ratio: vec4<f32>,
    lod_thresholds: vec4<f32>,
    lod_hysteresis: vec4<f32>,
    time_swap: vec4<f32>,
    counts_mode: vec4<u32>,
    pose_params: vec4<u32>,
};

struct CrowdPersonGpu {
    world_pos_yaw: vec4<f32>,
    scale_phase_seed: vec4<f32>,
    arch_cycle_tier_flags: vec4<u32>,
    skin_tint_fold: vec4<f32>,
    hair_tint_speed: vec4<f32>,
    cloth_tint_pad: vec4<f32>,
};

struct Pending3dRefGpu {
    person_idx: u32,
    bucket_and_slot: u32,
    phase_bits: u32,
    fade_fold_packed: u32,
};

struct CrowdSkinnedInstanceGpu {
    world_pos_yaw: vec4<f32>,
    scale_phase_cycle_fade: vec4<u32>,
    tints_packed: vec4<u32>,
};

struct CrowdCullStatsRead {
    visible_people: u32,
    culled_people: u32,
    hero_instances: u32,
    near_instances: u32,
    crowd_instances: u32,
    impostor_instances: u32,
    crossfade_dual_people: u32,
    swap_deferred_people: u32,
    pending_3d_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u_frame: CrowdFrameUniforms;
@group(0) @binding(1) var<storage, read> b_people: array<CrowdPersonGpu>;
@group(0) @binding(2) var<storage, read> b_pending_3d: array<Pending3dRefGpu>;
@group(0) @binding(3) var<storage, read> b_bucket_offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> b_instances_3d: array<CrowdSkinnedInstanceGpu>;
@group(0) @binding(5) var<storage, read> b_stats: CrowdCullStatsRead;
@group(0) @binding(6) var<storage, read_write> b_inst_pose_slot: array<u32>;

@compute @workgroup_size(64)
fn cs_scatter_3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let total_pending = min(b_stats.pending_3d_count, arrayLength(&b_pending_3d));
    if (i >= total_pending) {
        return;
    }

    let pref = b_pending_3d[i];
    let bucket = pref.bucket_and_slot & 0xFFu;
    let fade_mode_u = (pref.bucket_and_slot >> 8u) & 0x3u;
    let slot = pref.bucket_and_slot >> 10u;

    let arch_count = max(u_frame.counts_mode.y, 1u);
    let bucket_count = arch_count * 3u;
    if (bucket >= bucket_count) {
        return;
    }

    let dst = b_bucket_offsets[bucket] + slot;
    if (dst >= arrayLength(&b_instances_3d) || pref.person_idx >= arrayLength(&b_people)) {
        return;
    }

    let person = b_people[pref.person_idx];
    let ff = unpack2x16float(pref.fade_fold_packed);
    let fade_t = ff.x;
    let cloth_fold_amp = ff.y;
    let cycle_u = person.arch_cycle_tier_flags.y & 0x3FFFu;
    let fade_t_bits = (pack2x16float(vec2<f32>(0.0, fade_t)) >> 16u) & 0xFFFFu;

    b_instances_3d[dst] = CrowdSkinnedInstanceGpu(
        person.world_pos_yaw,
        vec4<u32>(
            pack2x16float(vec2<f32>(person.scale_phase_seed.x, person.scale_phase_seed.y)),
            pref.phase_bits,
            cycle_u | (fade_mode_u << 14u) | (fade_t_bits << 16u),
            pack2x16float(vec2<f32>(cloth_fold_amp, person.cloth_tint_pad.z)),
        ),
        vec4<u32>(
            pack2x16float(vec2<f32>(person.skin_tint_fold.x, person.skin_tint_fold.y)),
            pack2x16float(vec2<f32>(person.skin_tint_fold.z, person.hair_tint_speed.x)),
            pack2x16float(vec2<f32>(person.hair_tint_speed.y, person.hair_tint_speed.z)),
            pack2x16float(vec2<f32>(person.cloth_tint_pad.x, person.cloth_tint_pad.y)),
        ),
    );
    if (dst < arrayLength(&b_inst_pose_slot)) {
        b_inst_pose_slot[dst] = person.arch_cycle_tier_flags.w;
    }
}
"#;

/// 3D skinned instanced indirect crowd shader (`CROWD_SHARED_LIGHTING_WGSL` and
/// `CROWD_BLUE_NOISE_WGSL` are prepended at pipeline creation).
pub const CROWD_SKINNED_3D_WGSL: &str = r#"
struct GpuBoneAffine3x4 {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
};

struct CrowdFrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    cam_pos_fov_ratio: vec4<f32>,
    lod_thresholds: vec4<f32>,
    lod_hysteresis: vec4<f32>,
    time_swap: vec4<f32>,
    counts_mode: vec4<u32>,
    pose_params: vec4<u32>,
};

struct CrowdSkinnedInstanceGpu {
    world_pos_yaw: vec4<f32>,
    scale_phase_cycle_fade: vec4<u32>,
    tints_packed: vec4<u32>,
};

struct CrowdBucketUniform {
    base_offset: u32,
    bucket_id: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<storage, read> b_pose_bones: array<GpuBoneAffine3x4>;
@group(0) @binding(1) var<storage, read> b_live_palette: array<GpuBoneAffine3x4>;
@group(0) @binding(2) var<storage, read> b_bone_to_slot: array<u32>;
@group(0) @binding(3) var<uniform> u_live_pose: vec4<u32>;

@group(1) @binding(0) var<uniform> u_frame: CrowdFrameUniforms;
@group(1) @binding(1) var<uniform> u_light: CrowdLightingUniforms;
@group(1) @binding(2) var<storage, read> b_instances_3d: array<CrowdSkinnedInstanceGpu>;
@group(1) @binding(3) var<storage, read> b_bucket_offsets: array<u32>;
@group(1) @binding(4) var<storage, read> b_inst_pose_slot: array<u32>;

@group(2) @binding(0) var<uniform> u_bucket: CrowdBucketUniform;

struct SkinnedVertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal_f16: vec4<f32>,
    @location(2) color_mat: vec4<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

fn srgb_to_linear_channel(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c * (1.0 / 12.92);
    }
    return pow((c + 0.055) * (1.0 / 1.055), 2.4);
}

fn srgb_to_linear_rgb(srgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_channel(srgb.x),
        srgb_to_linear_channel(srgb.y),
        srgb_to_linear_channel(srgb.z),
    );
}

fn skin_bone_single(
    pos: vec3<f32>,
    nrm: vec3<f32>,
    b_idx: u32,
    base0: u32,
    base1: u32,
    ft: f32,
    single_tap: bool,
    live_tag: u32,
) -> mat2x3<f32> {
    if (u_live_pose.w != 0u && live_tag != 0u && (live_tag - 1u) < u_live_pose.y && b_idx < u_live_pose.z) {
        let slot = (b_bone_to_slot[b_idx >> 2u] >> ((b_idx & 3u) * 8u)) & 0xFFu;
        if (slot < u_live_pose.x) {
            let m = b_live_palette[(live_tag - 1u) * u_live_pose.x + slot];
            return mat2x3<f32>(
                vec3<f32>(
                    dot(m.row0.xyz, pos) + m.row0.w,
                    dot(m.row1.xyz, pos) + m.row1.w,
                    dot(m.row2.xyz, pos) + m.row2.w,
                ),
                vec3<f32>(
                    dot(m.row0.xyz, nrm),
                    dot(m.row1.xyz, nrm),
                    dot(m.row2.xyz, nrm),
                ),
            );
        }
    }
    let m0 = b_pose_bones[base0 + b_idx];
    var r0 = m0.row0;
    var r1 = m0.row1;
    var r2 = m0.row2;
    if (!single_tap) {
        let m1 = b_pose_bones[base1 + b_idx];
        r0 = mix(r0, m1.row0, ft);
        r1 = mix(r1, m1.row1, ft);
        r2 = mix(r2, m1.row2, ft);
    }
    return mat2x3<f32>(
        vec3<f32>(
            dot(r0.xyz, pos) + r0.w,
            dot(r1.xyz, pos) + r1.w,
            dot(r2.xyz, pos) + r2.w,
        ),
        vec3<f32>(
            dot(r0.xyz, nrm),
            dot(r1.xyz, nrm),
            dot(r2.xyz, nrm),
        ),
    );
}

struct SkinnedVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    @location(3) @interpolate(flat) mat_kind: u32,
    @location(4) @interpolate(flat) fade_params: vec4<f32>,
};

fn rotate_y_3d(v: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec3<f32>(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

fn tint_crowd_albedo_3d(
    albedo: vec3<f32>,
    mat_kind: u32,
    skin_tint: vec3<f32>,
    hair_tint: vec3<f32>,
    cloth_tint: vec3<f32>,
) -> vec3<f32> {
    if (mat_kind == 0u) {
        return clamp(albedo * skin_tint, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (mat_kind == 1u) {
        return clamp(albedo * hair_tint, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (mat_kind == 2u) {
        return clamp(albedo * cloth_tint, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return albedo;
}

@vertex
fn vs_skinned_3d(
    in: SkinnedVertexIn,
    @builtin(instance_index) iid: u32,
) -> SkinnedVertexOut {
    let inst_idx = b_bucket_offsets[u_bucket.bucket_id] + iid;
    let inst = b_instances_3d[inst_idx];
    let live_tag = b_inst_pose_slot[inst_idx];

    let hw = unpack2x16float(inst.scale_phase_cycle_fade.x);
    let gait_phase = bitcast<f32>(inst.scale_phase_cycle_fade.y);
    let cycle_raw = inst.scale_phase_cycle_fade.z & 0x3FFFu;
    let fade_mode = f32((inst.scale_phase_cycle_fade.z >> 14u) & 0x3u);
    let fade_t = unpack2x16float(inst.scale_phase_cycle_fade.z).y;
    let fold_cloth_b = unpack2x16float(inst.scale_phase_cycle_fade.w);
    let skin_rg = unpack2x16float(inst.tints_packed.x);
    let skin_b_hair_r = unpack2x16float(inst.tints_packed.y);
    let hair_gb = unpack2x16float(inst.tints_packed.z);
    let cloth_rg = unpack2x16float(inst.tints_packed.w);

    let in_normal = in.normal_f16.xyz;
    let in_mat_kind = min(u32(round(in.color_mat.a * 255.0)), 3u);
    let in_color = srgb_to_linear_rgb(in.color_mat.rgb);

    let bone_count = max(u_frame.pose_params.x, 1u);
    let cycles = max(u_frame.pose_params.y, 1u);
    let fpc = max(u_frame.pose_params.z, 1u);
    let cycle = cycle_raw % cycles;
    let phase_scaled = fract(gait_phase) * f32(fpc);
    // M5: CrowdLod2 (26..52 m, tier pad0 == 2) snaps to nearest atlas frame, halving bone reads.
    let is_coarse_tier = u_bucket.pad0 >= 2u;
    let ft_raw = fract(phase_scaled);
    let single_tap = is_coarse_tier || (ft_raw < 0.004) || (ft_raw > 0.996);
    let f0 = select(
        u32(floor(phase_scaled)) % fpc,
        u32(floor(phase_scaled + 0.5)) % fpc,
        single_tap,
    );
    let f1 = (f0 + 1u) % fpc;
    let base0 = (cycle * fpc + f0) * bone_count;
    let base1 = (cycle * fpc + f1) * bone_count;
    let max_bone = bone_count - 1u;

    var pos_acc: vec3<f32>;
    var nrm_acc: vec3<f32>;

    // M5: Unrolled rigid 1-bone fast path (covers ~70-80% of HeroLod0 tris: skull hair + eyes).
    if (in.weights.x >= 0.996) {
        let res = skin_bone_single(in.position, in_normal, min(in.joints.x, max_bone), base0, base1, ft_raw, single_tap, live_tag);
        pos_acc = res[0];
        nrm_acc = res[1];
    } else {
        let r0 = skin_bone_single(in.position, in_normal, min(in.joints.x, max_bone), base0, base1, ft_raw, single_tap, live_tag);
        pos_acc = r0[0] * in.weights.x;
        nrm_acc = r0[1] * in.weights.x;
        if (in.weights.y > 0.0) {
            let r1 = skin_bone_single(in.position, in_normal, min(in.joints.y, max_bone), base0, base1, ft_raw, single_tap, live_tag);
            pos_acc += r1[0] * in.weights.y;
            nrm_acc += r1[1] * in.weights.y;
        }
        if (in.weights.z > 0.0) {
            let r2 = skin_bone_single(in.position, in_normal, min(in.joints.z, max_bone), base0, base1, ft_raw, single_tap, live_tag);
            pos_acc += r2[0] * in.weights.z;
            nrm_acc += r2[1] * in.weights.z;
        }
        if (in.weights.w > 0.0) {
            let r3 = skin_bone_single(in.position, in_normal, min(in.joints.w, max_bone), base0, base1, ft_raw, single_tap, live_tag);
            pos_acc += r3[0] * in.weights.w;
            nrm_acc += r3[1] * in.weights.w;
        }
    }

    let height_scale = max(hw.x, 0.25);
    let width_scale = max(hw.y, 0.25);
    let scaled_pos = vec3<f32>(
        pos_acc.x * width_scale,
        pos_acc.y * height_scale,
        pos_acc.z * width_scale,
    );
    let scaled_nrm_raw = vec3<f32>(
        nrm_acc.x / width_scale,
        nrm_acc.y / height_scale,
        nrm_acc.z / width_scale,
    );
    let n_len = length(scaled_nrm_raw);
    let local_n = select(in_normal, scaled_nrm_raw / n_len, n_len > 1e-5);

    let yaw = inst.world_pos_yaw.w;
    let world_pos = rotate_y_3d(scaled_pos, yaw) + inst.world_pos_yaw.xyz;
    let world_n = rotate_y_3d(local_n, yaw);

    let tinted = tint_crowd_albedo_3d(
        in_color,
        in_mat_kind,
        vec3<f32>(skin_rg.x, skin_rg.y, skin_b_hair_r.x),
        vec3<f32>(skin_b_hair_r.y, hair_gb.x, hair_gb.y),
        vec3<f32>(cloth_rg.x, cloth_rg.y, fold_cloth_b.y),
    );

    var out: SkinnedVertexOut;
    out.clip_pos = u_frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_n = world_n;
    out.albedo = tinted;
    out.mat_kind = in_mat_kind;
    out.fade_params = vec4<f32>(fade_t, fade_mode, fold_cloth_b.x, 0.0);
    return out;
}

@fragment
fn fs_skinned_3d(in: SkinnedVertexOut) -> @location(0) vec4<f32> {
    let fade_t = in.fade_params.x;
    let fade_mode = in.fade_params.y;
    if (fade_mode > 0.5 && fade_mode < 1.5) {
        if (!crowd_dither_keep_primary(in.clip_pos.xy, fade_t)) {
            discard;
        }
    } else if (fade_mode >= 1.5) {
        if (!crowd_dither_keep_secondary(in.clip_pos.xy, fade_t)) {
            discard;
        }
    }

    let n_len = length(in.world_n);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), in.world_n / n_len, n_len > 1e-5);
    let view_dir = normalize(u_frame.cam_pos_fov_ratio.xyz - in.world_pos);
    let lit = shade_crowd_surface(
        in.albedo,
        n,
        view_dir,
        in.mat_kind,
        in.fade_params.z,
        u_light,
    );
    return vec4<f32>(lit, 1.0);
}
"#;

/// Sunlit Mediterranean sky dome & travertine town-square plaza ground shader.
pub const CROWD_GROUND_SKY_WGSL: &str = r#"
struct CrowdFrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    cam_pos_fov_ratio: vec4<f32>,
    lod_thresholds: vec4<f32>,
    lod_hysteresis: vec4<f32>,
    time_swap: vec4<f32>,
    counts_mode: vec4<u32>,
    pose_params: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_frame: CrowdFrameUniforms;
@group(0) @binding(1) var<uniform> u_light: CrowdLightingUniforms;

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = pos[vid];
    var out: SkyOut;
    out.clip_pos = vec4<f32>(p, 0.999999, 1.0);
    out.ndc = p;
    return out;
}

fn eval_sky_radiance(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let sun_dir = normalize(u_light.sun_dir_intensity.xyz);
    let zenith = u_light.sky_color_exposure.xyz * 0.95;
    let horizon = mix(u_light.sky_color_exposure.xyz, vec3<f32>(0.86, 0.88, 0.92), 0.62);
    let ground_haze = u_light.ground_color_pad.xyz * 1.15;

    let up_t = pow(clamp(d.y, 0.0, 1.0), 0.55);
    var col = mix(horizon, zenith, up_t);
    if (d.y < 0.0) {
        col = mix(horizon, ground_haze, clamp(-d.y * 4.0, 0.0, 1.0));
    }

    let sun_cos = max(dot(d, sun_dir), 0.0);
    let sun_halo = pow(sun_cos, 18.0) * 0.24 + pow(sun_cos, 360.0) * 1.6;
    col += u_light.sun_color_ambient.xyz * sun_halo;
    return max(col * max(u_light.sky_color_exposure.w, 0.0), vec3<f32>(0.0));
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let far_clip = u_frame.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let far_world = far_clip.xyz / max(abs(far_clip.w), 1e-5) * sign(far_clip.w);
    let ray_dir = normalize(far_world - u_frame.cam_pos_fov_ratio.xyz);
    return vec4<f32>(eval_sky_radiance(ray_dir), 1.0);
}

struct GroundOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_ground(@builtin(vertex_index) vid: u32) -> GroundOut {
    let extent = 1200.0;
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-extent, -extent),
        vec2<f32>( extent, -extent),
        vec2<f32>( extent,  extent),
        vec2<f32>(-extent, -extent),
        vec2<f32>( extent,  extent),
        vec2<f32>(-extent,  extent),
    );
    let c = corners[vid % 6u];
    let wp = vec3<f32>(c.x, 0.0, c.y);
    var out: GroundOut;
    out.clip_pos = u_frame.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    return out;
}

fn tile_hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

struct GroundSample {
    lit: vec3<f32>,
    albedo: vec3<f32>,
};

fn eval_ground_lit_and_albedo(world_pos: vec3<f32>) -> GroundSample {
    let xz = world_pos.xz;
    let dist = length(world_pos - u_frame.cam_pos_fov_ratio.xyz);

    // Sunlit travertine / limestone ashlar paving slabs (2.0 m module).
    let tile_uv = xz * 0.5;
    let tile_id = floor(tile_uv);
    let f = fract(tile_uv);
    let joint = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    let joint_fade = clamp(1.0 - dist / 90.0, 0.0, 1.0);
    let mortar = 1.0 - smoothstep(0.014, 0.032, joint) * 1.0;

    let tone_var = (tile_hash(tile_id) - 0.5) * 0.065;
    let fine_grain = (sin(xz.x * 3.7) * cos(xz.y * 4.1)) * 0.012;
    let base_travertine = vec3<f32>(0.54, 0.49, 0.41) + vec3<f32>(tone_var + fine_grain);
    let mortar_col = vec3<f32>(0.36, 0.33, 0.28);
    var albedo = mix(base_travertine, mortar_col, mortar * 0.45 * joint_fade);

    // Subtle inlaid stone plaza rings & central walk-in promenade strips.
    let r = length(xz);
    let ring = smoothstep(0.28, 0.0, abs(r - 12.0))
        + smoothstep(0.32, 0.0, abs(r - 52.0))
        + smoothstep(0.45, 0.0, abs(r - 110.0));
    let promenade_edge = smoothstep(0.18, 0.0, abs(abs(xz.x) - 2.6)) * step(0.0, xz.y) * step(xz.y, 110.0);
    let inlay = clamp(ring * 0.55 + promenade_edge * 0.45, 0.0, 0.65) * joint_fade;
    albedo = mix(albedo, vec3<f32>(0.39, 0.36, 0.32), inlay);

    // Match sun + hemisphere sky lighting from CrowdLightingUniforms.
    let sun_dir = normalize(u_light.sun_dir_intensity.xyz);
    let sun_rad = u_light.sun_color_ambient.xyz * max(u_light.sun_dir_intensity.w, 0.0);
    let amb = u_light.sky_color_exposure.xyz * max(u_light.sun_color_ambient.w, 0.0);
    let nl = max(sun_dir.y, 0.0);
    var lit = albedo * (sun_rad * nl + amb * 0.85 + vec3<f32>(0.04));
    lit *= max(u_light.sky_color_exposure.w, 0.0);

    // Gentle sunlit aerial perspective blending the distant plaza seamlessly into sky haze.
    let fog_t = smoothstep(135.0, 460.0, dist);
    let view_ray = normalize(world_pos - u_frame.cam_pos_fov_ratio.xyz);
    let horizon_col = eval_sky_radiance(vec3<f32>(view_ray.x, max(view_ray.y, 0.015), view_ray.z));
    let final_col = mix(lit, horizon_col, fog_t);
    var out: GroundSample;
    out.lit = max(final_col, vec3<f32>(0.0));
    out.albedo = clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0));
    return out;
}

fn eval_ground_rgba(world_pos: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(eval_ground_lit_and_albedo(world_pos).lit, 1.0);
}

@fragment
fn fs_ground(in: GroundOut) -> @location(0) vec4<f32> {
    return eval_ground_rgba(in.world_pos);
}
"#;

/// 1-draw-call instanced soft elliptical sun + contact ground-shadow shader
/// (`CROWD_SHARED_LIGHTING_WGSL` is prepended at pipeline creation).
pub const CROWD_SHADOW_WGSL: &str = r#"
struct CrowdFrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    cam_pos_fov_ratio: vec4<f32>,
    lod_thresholds: vec4<f32>,
    lod_hysteresis: vec4<f32>,
    time_swap: vec4<f32>,
    counts_mode: vec4<u32>,
    pose_params: vec4<u32>,
};

struct CrowdShadowInstanceGpu {
    world_pos_height: vec4<f32>,
    width_dist_yaw_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_frame: CrowdFrameUniforms;
@group(0) @binding(1) var<uniform> u_light: CrowdLightingUniforms;
@group(0) @binding(2) var<storage, read> b_shadows: array<CrowdShadowInstanceGpu>;

struct ShadowOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_xz: vec2<f32>,
    @location(1) @interpolate(flat) params: vec4<f32>,
};

@vertex
fn vs_shadow(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> ShadowOut {
    let inst = b_shadows[iid];
    let h = max(inst.world_pos_height.w, 0.25);
    let w = max(inst.width_dist_yaw_pad.x, 0.25);
    let dist_m = inst.width_dist_yaw_pad.y;

    let sun_dir = normalize(u_light.sun_dir_intensity.xyz);
    let sun_xz_len = length(sun_dir.xz);
    let cast_dir = select(vec2<f32>(0.6, 0.8), -sun_dir.xz / sun_xz_len, sun_xz_len > 1e-4);
    let cast_right = vec2<f32>(-cast_dir.y, cast_dir.x);

    let cast_len = clamp(1.38 * h * sun_xz_len / max(sun_dir.y, 0.35), 0.42, 1.95 * h);
    let rx = 0.64 * w;
    let z_min = -0.48 * w;
    let z_max = cast_len + 0.42 * w;

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-rx, z_min),
        vec2<f32>( rx, z_min),
        vec2<f32>( rx, z_max),
        vec2<f32>(-rx, z_min),
        vec2<f32>( rx, z_max),
        vec2<f32>(-rx, z_max),
    );
    let c = corners[vid % 6u];
    let world_xz = inst.world_pos_height.xz + cast_right * c.x + cast_dir * c.y;
    let world_pos = vec3<f32>(world_xz.x, inst.world_pos_height.y + 0.004, world_xz.y);

    var out: ShadowOut;
    out.clip_pos = u_frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.local_xz = c;
    out.params = vec4<f32>(w, cast_len, dist_m, 0.0);
    return out;
}

fn eval_shadow_rgba(in: ShadowOut) -> vec4<f32> {
    let w = in.params.x;
    let cast_len = in.params.y;
    let dist_m = in.params.z;

    // Grounded elliptical contact AO directly around feet/ankles.
    let c_uv = vec2<f32>(in.local_xz.x / (0.44 * w), in.local_xz.y / (0.35 * w));
    let c_r2 = dot(c_uv, c_uv);
    let contact = exp(-1.35 * c_r2) * smoothstep(1.35, 0.12, c_r2);

    // Sun-angled elliptical drop shadow stretched away from the sun across the travertine.
    let s_uv = vec2<f32>(
        in.local_xz.x / (0.38 * w),
        (in.local_xz.y - 0.50 * cast_len) / (0.58 * cast_len),
    );
    let s_r2 = dot(s_uv, s_uv);
    let drop = exp(-1.20 * s_r2) * smoothstep(1.35, 0.12, s_r2);

    // Smooth union avoids harsh double-darkening where feet meet the cast lobe.
    let mask = clamp(contact * 0.92 + drop * 0.78 - contact * drop * 0.58, 0.0, 1.0);

    // Fade smoothly with distance so 10,000 shadows remain crisp and never muddy from overhead.
    let dist_fade = mix(1.0, 0.42, smoothstep(30.0, 145.0, dist_m))
        * (1.0 - smoothstep(195.0, 295.0, dist_m));
    let alpha = clamp(mask * 0.36 * dist_fade, 0.0, 0.36);

    // Subtle cool-neutral sky-lit umbra on sunlit travertine (linear space -> sRGB target).
    let shadow_col = vec3<f32>(0.020, 0.024, 0.036);
    return vec4<f32>(shadow_col, alpha);
}

@fragment
fn fs_shadow(in: ShadowOut) -> @location(0) vec4<f32> {
    let sh = eval_shadow_rgba(in);
    if (sh.w < 0.004) {
        discard;
    }
    return sh;
}
"#;

/// Shared WGSL helpers for the opt-in linear `Rgba16Float` HDR + `Rgba16Float` Portrait Guide
/// MRT pass, matching `rays_house::denoiser::PortraitSurfaceGuide` octahedral camera-space
/// normal (`+X` right, `+Y` up, `+Z` toward viewer), planar linear view depth, and
/// `PORTRAIT_FLAG_*` semantics with hard finite `f16` clamping (`<= 65504.0`).
pub const CROWD_PORTRAIT_MRT_HELPERS_WGSL: &str = r#"
struct CrowdPortraitCameraUniforms {
    cam_origin_pad: vec4<f32>,
    cam_right_pad: vec4<f32>,
    cam_up_pad: vec4<f32>,
    cam_fwd_pad: vec4<f32>,
};

const CROWD_F16_MAX_FINITE: f32 = 65504.0;
const CROWD_PORTRAIT_FLAG_SKIN: u32 = 1u;
const CROWD_PORTRAIT_FLAG_LOCKED_TEXT: u32 = 2u;
const CROWD_PORTRAIT_FLAG_EYE_IRIS: u32 = 4u;
const CROWD_PORTRAIT_FLAG_HAIR: u32 = 8u;
const CROWD_GUIDE_ROUGH_MAX: f32 = 0.984375;

fn crowd_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn crowd_sanitize_f16_pos(v: f32) -> f32 {
    return select(0.0, clamp(v, 0.0, CROWD_F16_MAX_FINITE), crowd_is_finite(v));
}

fn crowd_sanitize_f16_signed(v: f32, fallback: f32) -> f32 {
    return select(fallback, clamp(v, -CROWD_F16_MAX_FINITE, CROWD_F16_MAX_FINITE), crowd_is_finite(v));
}

fn crowd_sanitize_hdr_rgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        crowd_sanitize_f16_pos(rgb.x),
        crowd_sanitize_f16_pos(rgb.y),
        crowd_sanitize_f16_pos(rgb.z),
    );
}

fn crowd_sanitize_albedo_rgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        select(0.0, clamp(rgb.x, 0.0, 1.0), crowd_is_finite(rgb.x)),
        select(0.0, clamp(rgb.y, 0.0, 1.0), crowd_is_finite(rgb.y)),
        select(0.0, clamp(rgb.z, 0.0, 1.0), crowd_is_finite(rgb.z)),
    );
}

fn crowd_oct_encode(n_in: vec3<f32>) -> vec2<f32> {
    let len = length(n_in);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), n_in / len, crowd_is_finite(len) && len > 1e-6);
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy * inv_l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sy);
    }
    return clamp(p, vec2<f32>(-1.0), vec2<f32>(1.0));
}

fn crowd_world_to_cam_normal(wn_in: vec3<f32>, cam: CrowdPortraitCameraUniforms) -> vec3<f32> {
    let len = length(wn_in);
    if (!crowd_is_finite(len) || len <= 1e-6) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    let wn = wn_in / len;
    let nc = vec3<f32>(
        dot(wn, cam.cam_right_pad.xyz),
        dot(wn, cam.cam_up_pad.xyz),
        dot(wn, -cam.cam_fwd_pad.xyz),
    );
    let nc_len = length(nc);
    return select(vec3<f32>(0.0, 0.0, 1.0), nc / nc_len, crowd_is_finite(nc_len) && nc_len > 1e-6);
}

fn crowd_planar_view_z(world_pos: vec3<f32>, cam: CrowdPortraitCameraUniforms) -> f32 {
    let z = dot(world_pos - cam.cam_origin_pad.xyz, cam.cam_fwd_pad.xyz);
    return select(-1.0, clamp(z, 1e-4, CROWD_F16_MAX_FINITE), crowd_is_finite(z) && z > 0.0);
}

fn crowd_pack_guide_flags_rough(flags: u32, rough: f32) -> f32 {
    let f = f32(flags & 0xFu);
    let r = clamp(crowd_sanitize_f16_pos(rough), 0.0, CROWD_GUIDE_ROUGH_MAX);
    return crowd_sanitize_f16_pos(f + r);
}

fn crowd_portrait_guide_for_surface(
    world_pos: vec3<f32>,
    world_n: vec3<f32>,
    flags: u32,
    rough: f32,
    cam: CrowdPortraitCameraUniforms,
) -> vec4<f32> {
    let n_cam = crowd_world_to_cam_normal(world_n, cam);
    let oct = crowd_oct_encode(n_cam);
    let view_z = crowd_planar_view_z(world_pos, cam);
    return vec4<f32>(
        crowd_sanitize_f16_signed(oct.x, 0.0),
        crowd_sanitize_f16_signed(oct.y, 0.0),
        crowd_sanitize_f16_signed(view_z, -1.0),
        crowd_pack_guide_flags_rough(flags, rough),
    );
}

struct CrowdHdrMrtOut {
    @location(0) hdr_color: vec4<f32>,
    @location(1) portrait_guide: vec4<f32>,
    @location(2) portrait_albedo: vec4<f32>,
};
"#;

/// Opt-in 3D skinned fragment entry point emitting linear `Rgba16Float` HDR color +
/// `Rgba16Float` Portrait Guide MRT outputs. Reuses `vs_skinned_3d` verbatim.
pub const CROWD_SKINNED_3D_HDR_MRT_WGSL: &str = r#"
@group(3) @binding(0) var<uniform> u_portrait_cam: CrowdPortraitCameraUniforms;

@fragment
fn fs_skinned_3d_hdr_mrt(in: SkinnedVertexOut) -> CrowdHdrMrtOut {
    let fade_t = in.fade_params.x;
    let fade_mode = in.fade_params.y;
    if (fade_mode > 0.5 && fade_mode < 1.5) {
        if (!crowd_dither_keep_primary(in.clip_pos.xy, fade_t)) {
            discard;
        }
    } else if (fade_mode >= 1.5) {
        if (!crowd_dither_keep_secondary(in.clip_pos.xy, fade_t)) {
            discard;
        }
    }

    let n_len = length(in.world_n);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), in.world_n / n_len, crowd_is_finite(n_len) && n_len > 1e-5);
    let view_dir = normalize(u_frame.cam_pos_fov_ratio.xyz - in.world_pos);
    let lit = shade_crowd_surface(
        in.albedo,
        n,
        view_dir,
        in.mat_kind,
        in.fade_params.z,
        u_light,
    );

    var p_flags = 0u;
    var rough = 0.78;
    if (in.mat_kind == 0u) {
        p_flags = CROWD_PORTRAIT_FLAG_SKIN;
        rough = 0.45;
    } else if (in.mat_kind == 1u) {
        p_flags = CROWD_PORTRAIT_FLAG_HAIR;
        rough = 0.38;
    } else if (in.mat_kind == 3u) {
        p_flags = CROWD_PORTRAIT_FLAG_EYE_IRIS;
        rough = 0.08;
    }

    var out: CrowdHdrMrtOut;
    out.hdr_color = vec4<f32>(crowd_sanitize_hdr_rgb(lit), 1.0);
    out.portrait_guide = crowd_portrait_guide_for_surface(
        in.world_pos,
        n,
        p_flags,
        rough,
        u_portrait_cam,
    );
    out.portrait_albedo = vec4<f32>(crowd_sanitize_albedo_rgb(in.albedo), 1.0);
    return out;
}
"#;

/// Opt-in sky & travertine ground fragment entry points emitting linear `Rgba16Float` HDR color,
/// `Rgba16Float` Portrait Guide, and `Rgba8Unorm` unlit base albedo MRT outputs.
pub const CROWD_GROUND_SKY_HDR_MRT_WGSL: &str = r#"
@group(1) @binding(0) var<uniform> u_portrait_cam: CrowdPortraitCameraUniforms;

@fragment
fn fs_sky_hdr_mrt(in: SkyOut) -> CrowdHdrMrtOut {
    let far_clip = u_frame.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let far_world = far_clip.xyz / max(abs(far_clip.w), 1e-5) * sign(far_clip.w);
    let ray_dir = normalize(far_world - u_frame.cam_pos_fov_ratio.xyz);
    let sky_rgb = eval_sky_radiance(ray_dir);
    var out: CrowdHdrMrtOut;
    out.hdr_color = vec4<f32>(crowd_sanitize_hdr_rgb(sky_rgb), 1.0);
    out.portrait_guide = vec4<f32>(0.0, 0.0, -1.0, CROWD_GUIDE_ROUGH_MAX);
    out.portrait_albedo = vec4<f32>(0.0);
    return out;
}

@fragment
fn fs_ground_hdr_mrt(in: GroundOut) -> CrowdHdrMrtOut {
    let ground = eval_ground_lit_and_albedo(in.world_pos);
    var out: CrowdHdrMrtOut;
    out.hdr_color = vec4<f32>(crowd_sanitize_hdr_rgb(ground.lit), 1.0);
    out.portrait_guide = crowd_portrait_guide_for_surface(
        in.world_pos,
        vec3<f32>(0.0, 1.0, 0.0),
        0u,
        0.85,
        u_portrait_cam,
    );
    out.portrait_albedo = vec4<f32>(crowd_sanitize_albedo_rgb(ground.albedo), 1.0);
    return out;
}
"#;

/// Opt-in shadow fragment entry point writing sanitized alpha-blended shadow into target 0 only
/// (targets 1 and 2 have `ColorWrites::empty()` so ground guides and base albedo remain untouched).
pub const CROWD_SHADOW_HDR_MRT_WGSL: &str = r#"
@fragment
fn fs_shadow_hdr_mrt(in: ShadowOut) -> CrowdHdrMrtOut {
    let sh = eval_shadow_rgba(in);
    if (sh.w < 0.004) {
        discard;
    }
    var out: CrowdHdrMrtOut;
    out.hdr_color = vec4<f32>(crowd_sanitize_hdr_rgb(sh.xyz), crowd_sanitize_f16_pos(sh.w));
    out.portrait_guide = vec4<f32>(0.0);
    out.portrait_albedo = vec4<f32>(0.0);
    return out;
}
"#;

// ============================================================================
// Hardware Metal Unit Tests
// ============================================================================

/// Typed GPU readback error for [`CrowdRenderer`].
#[derive(Debug)]
pub enum CrowdReadbackError {
    /// `wgpu::Device::poll` returned an error before mapping completed.
    DevicePoll(wgpu::PollError),
    /// The `map_async` callback reported a buffer-mapping failure.
    MapAsync(wgpu::BufferAsyncError),
    /// The `map_async` completion channel closed without delivering a result.
    ChannelClosed,
    /// `BufferSlice::get_mapped_range` failed after mapping completed.
    MappedRange(wgpu::MapRangeError),
    /// Mapped buffer was shorter than the requested slice or `Pod` struct.
    ShortBuffer { expected: usize, actual: usize },
}

impl std::fmt::Display for CrowdReadbackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DevicePoll(err) => write!(f, "crowd_renderer device poll failed: {err}"),
            Self::MapAsync(err) => write!(f, "crowd_renderer map_async failed: {err}"),
            Self::ChannelClosed => {
                f.write_str("crowd_renderer map_async completion channel closed")
            }
            Self::MappedRange(err) => write!(f, "crowd_renderer get_mapped_range failed: {err}"),
            Self::ShortBuffer { expected, actual } => write!(
                f,
                "crowd_renderer readback buffer too short: expected {expected} B, got {actual} B"
            ),
        }
    }
}

impl std::error::Error for CrowdReadbackError {}

/// Alignment-safe single `Pod` value read from an arbitrarily aligned byte slice.
fn read_pod_aligned<T: bytemuck::Pod>(bytes: &[u8]) -> Result<T, CrowdReadbackError> {
    let expected = size_of::<T>();
    if bytes.len() < expected {
        return Err(CrowdReadbackError::ShortBuffer {
            expected,
            actual: bytes.len(),
        });
    }
    let mut out = T::zeroed();
    bytemuck::bytes_of_mut(&mut out).copy_from_slice(&bytes[..expected]);
    Ok(out)
}

/// Alignment-safe `Pod` slice read from an arbitrarily aligned byte slice.
fn read_pod_slice_aligned<T: bytemuck::Pod>(
    bytes: &[u8],
    count: usize,
) -> Result<Vec<T>, CrowdReadbackError> {
    let expected = count.saturating_mul(size_of::<T>());
    if bytes.len() < expected {
        return Err(CrowdReadbackError::ShortBuffer {
            expected,
            actual: bytes.len(),
        });
    }
    let mut out = vec![T::zeroed(); count];
    bytemuck::cast_slice_mut(&mut out).copy_from_slice(&bytes[..expected]);
    Ok(out)
}

/// wgpu-30 Idle-safe readback completion state machine:
/// - Never blocks on `recv()` after `device.poll` error (caller drains via `try_recv()`).
/// - Calls `unmap()` ONLY when `map_async` delivered `Ok(())` so already-`Idle` buffers never
///   trigger wgpu-30 validation errors.
fn complete_mapped_read<T, M>(
    poll_res: Result<wgpu::PollStatus, wgpu::PollError>,
    recv_res: Result<Result<(), wgpu::BufferAsyncError>, std::sync::mpsc::RecvError>,
    get_range: impl FnOnce() -> Result<M, wgpu::MapRangeError>,
    read_fn: impl FnOnce(&M) -> Result<T, CrowdReadbackError>,
    unmap: impl FnOnce(),
) -> Result<T, CrowdReadbackError> {
    if let Err(err) = poll_res {
        if matches!(recv_res, Ok(Ok(()))) {
            unmap();
        }
        return Err(CrowdReadbackError::DevicePoll(err));
    }
    match recv_res {
        Ok(Ok(())) => {}
        Ok(Err(err)) => return Err(CrowdReadbackError::MapAsync(err)),
        Err(_) => return Err(CrowdReadbackError::ChannelClosed),
    }
    let result = match get_range() {
        Ok(data) => read_fn(&data),
        Err(err) => Err(CrowdReadbackError::MappedRange(err)),
    };
    unmap();
    result
}

const MAP_STATE_PENDING: u8 = 0;
const MAP_STATE_ABANDONED: u8 = 1;
const MAP_STATE_COMPLETED: u8 = 2;

/// Race-free `map_async` callback delivery: if the caller already abandoned the request after a
/// failed `device.poll` and `res` is `Ok(())`, immediately calls `unmap()` so reused staging
/// buffers never remain stranded in the mapped state.
fn deliver_map_async_result(
    state: &std::sync::atomic::AtomicU8,
    tx: &std::sync::mpsc::Sender<Result<(), wgpu::BufferAsyncError>>,
    res: Result<(), wgpu::BufferAsyncError>,
    unmap: impl FnOnce(),
) {
    let prev = state.swap(MAP_STATE_COMPLETED, std::sync::atomic::Ordering::AcqRel);
    if prev == MAP_STATE_ABANDONED {
        if res.is_ok() {
            unmap();
        }
    } else {
        let _ = tx.send(res);
    }
}

/// Race-free abandonment after a failed `device.poll`: if the callback already won the atomic
/// swap (`MAP_STATE_COMPLETED`), drains its result from `rx` so `complete_mapped_read` can unmap;
/// otherwise transitions to `MAP_STATE_ABANDONED` so a late `Ok(())` callback self-unmaps.
fn abandon_or_drain_map(
    state: &std::sync::atomic::AtomicU8,
    rx: &std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
) -> Result<Result<(), wgpu::BufferAsyncError>, std::sync::mpsc::RecvError> {
    let prev = state.swap(MAP_STATE_ABANDONED, std::sync::atomic::Ordering::AcqRel);
    if prev == MAP_STATE_COMPLETED {
        rx.recv()
    } else {
        Err(std::sync::mpsc::RecvError)
    }
}

fn map_buffer_read_checked<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    read_fn: impl FnOnce(&[u8]) -> Result<T, CrowdReadbackError>,
) -> Result<T, CrowdReadbackError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    let state = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING));
    let state_cb = std::sync::Arc::clone(&state);
    let buf_cb = buffer.clone();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        deliver_map_async_result(&state_cb, &tx, res, || buf_cb.unmap());
    });
    let poll_res = device.poll(wgpu::PollType::wait_indefinitely());
    let recv_res = if poll_res.is_ok() {
        rx.recv()
    } else {
        abandon_or_drain_map(&state, &rx)
    };
    complete_mapped_read(
        poll_res,
        recv_res,
        || slice.get_mapped_range(),
        |view| read_fn(view),
        || buffer.unmap(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perceptual::{compute_psnr_rgba8, compute_ssim_rgba8};
    use crate::wgpu_backend::WgpuRenderDevice;
    use bevy_math::Vec3;
    use foreplay_persona::crowd_lod::generate_square_population;

    fn mean_luminance_rgba8(rgba: &[u8]) -> f64 {
        let mut sum = 0.0_f64;
        let count = rgba.len() / 4;
        for px in rgba.chunks_exact(4) {
            sum += 0.2126 * f64::from(px[0])
                + 0.7152 * f64::from(px[1])
                + 0.0722 * f64::from(px[2]);
        }
        sum / (count.max(1) as f64 * 255.0)
    }

    #[test]
    fn crowd_renderer_wgsl_compiles_and_passes_64_person_parity_on_metal() {
        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (device, queue) = match (render_dev.device(), render_dev.queue()) {
            (Some(d), Some(q)) => (d, q),
            _ => panic!("hardware Metal/wgpu device required for crowd_renderer test"),
        };

        let bank = FinishedArchetypeBank::build(2);
        let pose_atlas = bank.build_pose_atlas();

        let cfg = CrowdRendererConfig {
            width: 640,
            height: 360,
            max_people: 256,
            ..CrowdRendererConfig::default()
        };
        let mut renderer = CrowdRenderer::new(device, queue, &bank, &pose_atlas, cfg)
            .expect("CrowdRenderer creation & WGSL compilation must succeed with 0 validation errors");

        let layout = generate_square_population(64, 1056);
        renderer.set_layout(device, queue, &layout, &bank);
        assert_eq!(renderer.person_count(), 64);
        assert_eq!(renderer.gpu_buffer_realloc_count(), 0);
        // G10: verify M-OUT-1 partition invariants and honest draw_calls_3d = 2*K*3.
        for d in renderer.mesh_descs() {
            assert_eq!(d.solid_index_count + d.ribbon_index_count, d.index_count);
            assert_eq!(d.solid_index_count % 3, 0);
            assert_eq!(d.ribbon_index_count % 3, 0);
        }
        assert_eq!(MAX_CROWD_ARCHETYPES * CROWD_3D_TIERS, 255);

        // Camera positioned so N=64 spans HeroLod0 + NearLod1 + CrowdLod2.
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 3.8, 22.0), 48.0, 640.0 / 360.0);
        cam.near = 0.15;
        cam.far = 400.0;
        cam.look_at(Vec3::new(0.0, 1.0, 0.0), Vec3::Y);
        let swap_ctx = SwapMaskContext::default();

        // Steady-state timed frame check (zero reallocations).
        let timing = renderer.render_frame_timed(
            device,
            queue,
            &cam,
            0.25,
            RenderMode::FastMultiTier,
            swap_ctx,
        );
        assert!(timing.gpu_ms > 0.0 && timing.gpu_ms.is_finite());
        assert_eq!(renderer.gpu_buffer_realloc_count(), 0);

        let ref_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.25,
            RenderMode::ReferenceFullHero,
            swap_ctx,
        );
        let ref_stats = renderer.readback_stats(device, queue);

        let fast_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.25,
            RenderMode::FastMultiTier,
            swap_ctx,
        );
        let fast_stats = renderer.readback_stats(device, queue);

        assert!(ref_stats.visible_people > 30, "expected visible crowd: {ref_stats:?}");
        assert_eq!(ref_stats.hero_instances, ref_stats.visible_people);
        assert_eq!(fast_stats.visible_people, ref_stats.visible_people);
        assert!(
            fast_stats.near_instances + fast_stats.crowd_instances > 0,
            "FastMultiTier must actively use lower LOD tiers: {fast_stats:?}"
        );

        let ref_lum = mean_luminance_rgba8(&ref_rgba);
        let fast_lum = mean_luminance_rgba8(&fast_rgba);
        let lum_delta_pct = ((fast_lum - ref_lum).abs() / ref_lum.max(1e-6)) * 100.0;
        let psnr_db = compute_psnr_rgba8(&ref_rgba, &fast_rgba, 640, 360);
        let ssim = compute_ssim_rgba8(&ref_rgba, &fast_rgba, 640, 360);

        println!(
            "[S4 unit] N=64 Metal parity: fast_gpu={:.2}ms | vis={} (H={} N={} C={} I={}) | lum_ref={:.4} lum_fast={:.4} delta={:.3}% | PSNR={:.2}dB | SSIM={:.4}",
            timing.gpu_ms,
            fast_stats.visible_people,
            fast_stats.hero_instances,
            fast_stats.near_instances,
            fast_stats.crowd_instances,
            fast_stats.impostor_instances,
            ref_lum,
            fast_lum,
            lum_delta_pct,
            psnr_db,
            ssim,
        );

        assert_eq!(fast_stats.draw_calls_3d, 2 * (CROWD_3D_TIERS as u32) * 2);
        assert_eq!(fast_stats.draw_calls_crowd_total, fast_stats.draw_calls_3d + 2);
        assert!(
            lum_delta_pct < 1.0,
            "N=64 brightness delta must be < 1.0%, got {lum_delta_pct:.3}%"
        );
        assert!(
            ssim > 0.90,
            "N=64 SSIM must be > 0.90, got {ssim:.4}"
        );
    }

    #[test]
    fn crowd_renderer_swap_mask_holds_tier_until_turn_or_blink() {
        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (device, queue) = match (render_dev.device(), render_dev.queue()) {
            (Some(d), Some(q)) => (d, q),
            _ => panic!("hardware Metal/wgpu device required for swap-mask GPU test"),
        };

        let bank = FinishedArchetypeBank::build(1);
        let pose_atlas = bank.build_pose_atlas();
        let cfg = CrowdRendererConfig {
            width: 320,
            height: 180,
            max_people: 8,
            ..CrowdRendererConfig::default()
        };
        let mut renderer = CrowdRenderer::new(device, queue, &bank, &pose_atlas, cfg)
            .expect("CrowdRenderer creation must succeed on Metal");

        // Single reference-height (`1.72 m`) person standing at `(0, 0, 0)` with uninitialized
        // sentinel `CROWD_TIER_UNINITIALIZED` so frame 0 snaps cleanly to `HeroLod0`.
        let layout = generate_square_population(1, 1056);
        let mut person = CrowdPersonGpu::from_descriptor(
            &layout.people[0],
            &bank,
            renderer.impostor_atlas(),
        );
        person.world_pos_yaw = [0.0, 0.0, 0.0, 0.0];
        person.scale_phase_seed[0] = 1.0; // exact 1.72 m reference height
        assert_eq!(person.arch_cycle_tier_flags[2], CROWD_TIER_UNINITIALIZED);
        renderer.set_population(device, queue, &[person]);

        let make_cam_at_z = |z: f32| {
            let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.92, z), 50.0, 320.0 / 180.0);
            cam.near = 0.15;
            cam.far = 400.0;
            cam.look_at(Vec3::new(0.0, 0.92, 0.0), Vec3::Y);
            cam
        };

        let still_ctx = SwapMaskContext {
            camera_angular_speed_rad_s: 0.0,
            is_occluded_or_offscreen: false,
            viewer_blink_active: false,
            forced_emergency_margin_m: 4.0,
        };

        // Frame 0: Person at 8.5 m (< 10.0 m) initializes cleanly to HeroLod0 with zero deferrals.
        let cam_8_5 = make_cam_at_z(8.5);
        let _ = renderer.render_frame_timed(
            device,
            queue,
            &cam_8_5,
            0.0,
            RenderMode::FastMultiTier,
            still_ctx,
        );
        let s0 = renderer.readback_stats(device, queue);
        assert_eq!(s0.visible_people, 1);
        assert_eq!(
            s0.swap_deferred_people, 0,
            "frame-0 initialization must not count as deferred: {s0:?}"
        );
        assert_eq!(
            s0.hero_instances, 1,
            "frame-0 at 8.5 m must initialize to HeroLod0: {s0:?}"
        );

        // Frame 1: Move camera to 12.5 m (past 10 m + 2 m hysteresis = 12.0 m, within 4 m emergency)
        // with still camera -> swap MUST defer and hold HeroLod0 (zero NearLod1 emission!).
        let cam_12_5 = make_cam_at_z(12.5);
        let _ = renderer.render_frame_timed(
            device,
            queue,
            &cam_12_5,
            0.05,
            RenderMode::FastMultiTier,
            still_ctx,
        );
        let s1 = renderer.readback_stats(device, queue);
        assert_eq!(s1.visible_people, 1);
        assert!(
            s1.swap_deferred_people > 0,
            "still camera at 12.5 m must defer Hero->Near swap: {s1:?}"
        );
        assert_eq!(
            s1.hero_instances, 1,
            "deferred swap must hold HeroLod0 instance: {s1:?}"
        );
        assert_eq!(
            s1.near_instances, 0,
            "deferred swap must NOT prematurely downgrade to NearLod1: {s1:?}"
        );

        // Frame 2: Camera turn (`0.6 rad/s >= 0.45 rad/s`) unmasks swap -> switches cleanly to NearLod1.
        let turn_ctx = SwapMaskContext {
            camera_angular_speed_rad_s: 0.6,
            ..still_ctx
        };
        let _ = renderer.render_frame_timed(
            device,
            queue,
            &cam_12_5,
            0.10,
            RenderMode::FastMultiTier,
            turn_ctx,
        );
        let s2 = renderer.readback_stats(device, queue);
        assert_eq!(s2.visible_people, 1);
        assert_eq!(
            s2.swap_deferred_people, 0,
            "fast camera turn must unmask swap immediately: {s2:?}"
        );
        assert_eq!(s2.hero_instances, 0);
        assert_eq!(
            s2.near_instances, 1,
            "person must switch to NearLod1 on fast turn: {s2:?}"
        );

        // Frame 3: Move back to 7.5 m (past 10 m - 2 m hysteresis = 8.0 m) with still camera ->
        // refinement Near->Hero defers and holds NearLod1.
        let cam_7_5 = make_cam_at_z(7.5);
        let _ = renderer.render_frame_timed(
            device,
            queue,
            &cam_7_5,
            0.15,
            RenderMode::FastMultiTier,
            still_ctx,
        );
        let s3 = renderer.readback_stats(device, queue);
        assert_eq!(s3.swap_deferred_people, 1);
        assert_eq!(s3.near_instances, 1);
        assert_eq!(s3.hero_instances, 0);

        // Frame 4: Viewer blink (`viewer_blink_active = true`) unmasks refinement -> HeroLod0.
        let blink_ctx = SwapMaskContext {
            viewer_blink_active: true,
            ..still_ctx
        };
        let _ = renderer.render_frame_timed(
            device,
            queue,
            &cam_7_5,
            0.20,
            RenderMode::FastMultiTier,
            blink_ctx,
        );
        let s4 = renderer.readback_stats(device, queue);
        assert_eq!(s4.swap_deferred_people, 0);
        assert_eq!(s4.hero_instances, 1);
        assert_eq!(s4.near_instances, 0);

        println!(
            "[P1-1 GPU SwapMask] f0(8.5m)=H:{} def:{} | f1(12.5m still)=H:{} N:{} def:{} | f2(turn)=H:{} N:{} def:{} | f3(7.5m still)=H:{} N:{} def:{} | f4(blink)=H:{} N:{} def:{}",
            s0.hero_instances,
            s0.swap_deferred_people,
            s1.hero_instances,
            s1.near_instances,
            s1.swap_deferred_people,
            s2.hero_instances,
            s2.near_instances,
            s2.swap_deferred_people,
            s3.hero_instances,
            s3.near_instances,
            s3.swap_deferred_people,
            s4.hero_instances,
            s4.near_instances,
            s4.swap_deferred_people,
        );
    }

    #[test]
    fn crowd_person_with_live_pose_slot_encodes_tag() {
        let base = CrowdPersonGpu::default();
        assert_eq!(base.arch_cycle_tier_flags[3], 0);
        assert_eq!(base.with_live_pose_slot(None).arch_cycle_tier_flags[3], 0);
        assert_eq!(base.with_live_pose_slot(Some(0)).arch_cycle_tier_flags[3], 1);
        assert_eq!(base.with_live_pose_slot(Some(41)).arch_cycle_tier_flags[3], 42);
        assert_eq!(
            base.with_live_pose_slot(Some(u32::MAX)).arch_cycle_tier_flags[3],
            u32::MAX
        );
        assert_eq!(size_of::<CrowdSkinnedInstanceGpu>(), 48);
    }

    #[test]
    fn crowd_renderer_live_skin_palette_seam_on_metal() {
        use crate::instinct_crowd_gpu::{
            FPINST03_MAGIC, FPINST03_VERSION, INSTINCT_IN_DIM, INSTINCT_OUT_DIM,
            InstinctCrowdGpuRunner, InstinctGpuNetwork, WeightFormat,
        };
        use crate::instinct_skin_palette::{InstinctSkinPalettePass, PaletteBoneMap};

        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (device, queue) = match (render_dev.device(), render_dev.queue()) {
            (Some(d), Some(q)) => (d, q),
            _ => panic!("hardware Metal/wgpu device required for live palette seam test"),
        };

        let bank = FinishedArchetypeBank::build(1);
        let pose_atlas = bank.build_pose_atlas();
        let cfg = CrowdRendererConfig {
            width: 320,
            height: 180,
            max_people: 2, // intentionally tiny to test inst_pose_slot_buf reallocation & rebind
            ..CrowdRendererConfig::default()
        };
        let mut renderer = CrowdRenderer::new(device, queue, &bank, &pose_atlas, cfg)
            .expect("CrowdRenderer creation & WGSL compilation must succeed with 0 validation errors");

        // Verify instance_buffers_bytes() includes inst_pose_slot_buf (G4).
        let expected_inst_bytes = renderer.instances_3d_buf.size()
            + renderer.inst_pose_slot_buf.size()
            + renderer.pending_3d_buf.size()
            + renderer.instances_impostor_buf.size();
        assert_eq!(renderer.instance_buffers_bytes(), expected_inst_bytes);
        assert_eq!(renderer.inst_pose_slot_buf.size(), 2 * 2 * 4);

        // Helper building a deterministic 3-layer FPINST03 network (18->64->64->132) with
        // input-sensitive weights and NON-UNIFORM per-joint biases across all 22 joints.
        let build_net = |phase_offset: f32, input_gain: f32| -> InstinctGpuNetwork {
            let dims = [INSTINCT_IN_DIM, 64, 64, INSTINCT_OUT_DIM];
            let mut bytes = FPINST03_MAGIC.to_vec();
            for n in [FPINST03_VERSION, 0, dims.len() as u32]
                .into_iter()
                .chain(dims.map(|d| d as u32))
                .chain([0])
            {
                bytes.extend(n.to_le_bytes());
            }
            let mean = std::iter::repeat_n(0.0_f32, INSTINCT_IN_DIM);
            let scale = std::iter::repeat_n(1.0_f32, INSTINCT_IN_DIM);
            bytes.extend(mean.chain(scale).flat_map(f32::to_le_bytes));
            for (l, pair) in dims.windows(2).enumerate() {
                let (li, lo) = (pair[0], pair[1]);
                for row in 0..lo {
                    for col in 0..li {
                        let w: f32 = if col == (row * 5 + l * 3 + 1) % li {
                            input_gain
                        } else if col == (row * 7 + l * 2) % li {
                            -input_gain * 0.6
                        } else {
                            0.0
                        };
                        bytes.extend(w.to_le_bytes());
                    }
                }
                for row in 0..lo {
                    let b: f32 = if l == 2 {
                        let j = row / 6;
                        let c = row % 6;
                        let angle = (j as f32 * 0.37 + phase_offset).sin() * 1.1;
                        match c {
                            0 => angle.cos(),
                            2 => angle.sin(),
                            4 => 1.0,
                            _ => 0.0,
                        }
                    } else {
                        0.0
                    };
                    bytes.extend(b.to_le_bytes());
                }
            }
            InstinctGpuNetwork::from_fpinst03_bytes(&bytes, WeightFormat::Fp16Packed)
                .expect("test FPINST03")
        };

        let readback_color = |dev: &wgpu::Device,
                              q: &wgpu::Queue,
                              enc: wgpu::CommandEncoder,
                              rb: &wgpu::Buffer,
                              bpr: u32,
                              w: u32,
                              h: u32|
         -> Vec<u8> {
            q.submit(Some(enc.finish()));
            map_buffer_read_checked(dev, rb, |mapped| {
                let unpadded = (w * 4) as usize;
                let mut out = Vec::with_capacity(unpadded * h as usize);
                for row in 0..h as usize {
                    let start = row * bpr as usize;
                    out.extend_from_slice(&mapped[start..start + unpadded]);
                }
                Ok(out)
            })
            .expect("crowd test readback_color")
        };

        let net_a = build_net(0.25, 0.45);
        let net_b = build_net(2.15, 0.55);
        let mut runner_a =
            InstinctCrowdGpuRunner::new(device, queue, &net_a, 4).expect("crowd runner A");
        let mut runner_b =
            InstinctCrowdGpuRunner::new(device, queue, &net_b, 16).expect("crowd runner B");
        let map = PaletteBoneMap::genny_default().expect("GENNY map");
        let palette_a =
            InstinctSkinPalettePass::from_runner(device, queue, &runner_a, std::slice::from_ref(&map))
                .expect("palette A");
        let palette_b =
            InstinctSkinPalettePass::from_runner(device, queue, &runner_b, &[map])
                .expect("palette B");

        // Distinct input vectors for slot 0 and slot 1 so multi-agent stride produces distinct poses.
        let inputs_a: Vec<[f32; INSTINCT_IN_DIM]> = vec![
            std::array::from_fn(|i| if i % 2 == 0 { 1.8 } else { -1.2 }),
            std::array::from_fn(|i| if i % 2 == 0 { -1.9 } else { 1.6 }),
        ];
        let inputs_b: Vec<[f32; INSTINCT_IN_DIM]> = vec![
            std::array::from_fn(|i| (i as f32 * 0.4).sin() * 2.0),
            std::array::from_fn(|i| (i as f32 * 0.4).cos() * -2.2),
        ];
        runner_a.upload_inputs_reuse(queue, &inputs_a);
        runner_b.upload_inputs_reuse(queue, &inputs_b);

        let layout = generate_square_population(1, 1056);
        let mut base_person = CrowdPersonGpu::from_descriptor(
            &layout.people[0],
            &bank,
            renderer.impostor_atlas(),
        );
        base_person.world_pos_yaw = [0.0, 0.0, 0.0, 0.0];
        base_person.scale_phase_seed[0] = 1.0;

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.0, 4.2), 48.0, 320.0 / 180.0);
        cam.near = 0.15;
        cam.far = 400.0;
        cam.look_at(Vec3::new(0.0, 0.9, 0.0), Vec3::Y);
        let swap_ctx = SwapMaskContext::default();

        // 1. Render untagged person (live_tag == 0) with default dummy bindings.
        let untagged = base_person.with_live_pose_slot(None);
        renderer.set_population(device, queue, &[untagged]);
        let baked_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.0,
            RenderMode::FastMultiTier,
            swap_ctx,
        );

        // 2. Bind palette_a and chain runner_a -> palette_a -> crowd render (2 agents) on ONE
        //    encoder with ZERO readbacks; confirm live_tag == 0 matches baked atlas bit-for-bit.
        let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        renderer.set_live_skin_palette(device, queue, &palette_a);
        let mut chain_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("g7_live_palette_zero_readback_chain"),
        });
        runner_a.dispatch(&mut chain_enc, 2);
        palette_a.encode(queue, &mut chain_enc, 2);
        renderer.encode_frame(
            &mut chain_enc,
            queue,
            &cam,
            0.0,
            RenderMode::FastMultiTier,
            swap_ctx,
        );
        queue.submit(Some(chain_enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        // Verify palette_a has non-uniform transforms across joints AND distinct slot 0 vs slot 1.
        let pal_a_data = palette_a
            .read_palette(device, queue, 2)
            .expect("read palette A");
        let stride = palette_a.slot_stride();
        let joint_spread = (1..stride)
            .map(|s| pal_a_data[s].max_abs_diff(pal_a_data[0]))
            .fold(0.0_f32, f32::max);
        assert!(
            joint_spread > 0.1,
            "test pose must be non-uniform across bone slots (spread={joint_spread})"
        );
        let slot_spread = (0..stride)
            .map(|s| pal_a_data[s].max_abs_diff(pal_a_data[stride + s]))
            .fold(0.0_f32, f32::max);
        assert!(
            slot_spread > 0.1,
            "slot 0 and slot 1 must have distinct palettes (slot_spread={slot_spread})"
        );

        let live_untagged_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.0,
            RenderMode::FastMultiTier,
            swap_ctx,
        );
        assert_eq!(
            live_untagged_rgba, baked_rgba,
            "live_tag == 0 must match baked atlas bit-for-bit when live palette is bound"
        );

        // 3. Multi-agent stride: slot 0 and slot 1 must both differ from baked AND from each other.
        let count_diff = |a: &[u8], b: &[u8]| -> usize {
            a.chunks_exact(4)
                .zip(b.chunks_exact(4))
                .filter(|(x, y)| x != y)
                .count()
        };
        let tagged_0 = base_person.with_live_pose_slot(Some(0));
        renderer.set_population(device, queue, &[tagged_0]);
        let slot0_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.0,
            RenderMode::FastMultiTier,
            swap_ctx,
        );
        let diff_0_baked = count_diff(&slot0_rgba, &baked_rgba);
        assert!(
            diff_0_baked > 50,
            "live slot 0 must visibly articulate away from baked atlas (diff={diff_0_baked})"
        );

        let tagged_1 = base_person.with_live_pose_slot(Some(1));
        renderer.set_population(device, queue, &[tagged_1]);
        let slot1_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.0,
            RenderMode::FastMultiTier,
            swap_ctx,
        );
        let diff_1_baked = count_diff(&slot1_rgba, &baked_rgba);
        let diff_0_1 = count_diff(&slot0_rgba, &slot1_rgba);
        assert!(
            diff_1_baked > 50,
            "live slot 1 must visibly articulate away from baked atlas (diff={diff_1_baked})"
        );
        assert!(
            diff_0_1 > 50,
            "live slot 0 and slot 1 must produce distinct pixels (diff={diff_0_1})"
        );

        // 4. Cross-encoder immutable-uniform safety (G1 regression):
        //    Encode enc1 with palette_a (max_agents=4) + slot 1, then call clear_live_skin_palette()
        //    BEFORE submitting enc1. enc1 MUST still render slot1_rgba bit-for-bit identically.
        let make_rb = |dev: &wgpu::Device, bpr: u32, h: u32| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("g7_cross_enc_rb"),
                size: u64::from(bpr) * u64::from(h),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let encode_copy = |enc: &mut wgpu::CommandEncoder, r: &CrowdRenderer, rb: &wgpu::Buffer| {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &r.color_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: rb,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(r.readback_padded_bpr),
                        rows_per_image: Some(r.config.height),
                    },
                },
                wgpu::Extent3d {
                    width: r.config.width,
                    height: r.config.height,
                    depth_or_array_layers: 1,
                },
            );
        };

        let rb1 = make_rb(device, renderer.readback_padded_bpr, renderer.config.height);
        let mut enc1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("g7_enc1_before_clear"),
        });
        renderer.encode_frame(&mut enc1, queue, &cam, 0.0, RenderMode::FastMultiTier, swap_ctx);
        encode_copy(&mut enc1, &renderer, &rb1);
        renderer.clear_live_skin_palette(device, queue);
        let enc1_rgba = readback_color(
            device,
            queue,
            enc1,
            &rb1,
            renderer.readback_padded_bpr,
            renderer.config.width,
            renderer.config.height,
        );
        assert_eq!(
            enc1_rgba, slot1_rgba,
            "enc1 recorded with palette_a must remain unaffected by subsequent clear_live_skin_palette"
        );

        // Compute palette_b (max_agents=16) on GPU, bind palette_a, record enc2, then rebind
        // palette_b BEFORE submitting enc2. enc2 MUST still match slot1_rgba bit-for-bit!
        let mut enc_b = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("g7_dispatch_palette_b"),
        });
        runner_b.dispatch(&mut enc_b, 2);
        palette_b.encode(queue, &mut enc_b, 2);
        queue.submit(Some(enc_b.finish()));

        renderer.set_live_skin_palette(device, queue, &palette_a);
        let rb2 = make_rb(device, renderer.readback_padded_bpr, renderer.config.height);
        let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("g7_enc2_before_rebind_b"),
        });
        renderer.encode_frame(&mut enc2, queue, &cam, 0.0, RenderMode::FastMultiTier, swap_ctx);
        encode_copy(&mut enc2, &renderer, &rb2);
        renderer.set_live_skin_palette(device, queue, &palette_b);
        let enc2_rgba = readback_color(
            device,
            queue,
            enc2,
            &rb2,
            renderer.readback_padded_bpr,
            renderer.config.width,
            renderer.config.height,
        );
        assert_eq!(
            enc2_rgba, slot1_rgba,
            "enc2 recorded with palette_a must remain unaffected by subsequent rebind to palette_b"
        );

        // 5. OOB live slot tag (>= max_agents) must safely fall back to baked atlas bit-for-bit.
        renderer.set_live_skin_palette(device, queue, &palette_a);
        let oob_tagged = base_person.with_live_pose_slot(Some(palette_a.max_agents() as u32 + 5));
        renderer.set_population(device, queue, &[oob_tagged]);
        let oob_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.0,
            RenderMode::FastMultiTier,
            swap_ctx,
        );
        assert_eq!(
            oob_rgba, baked_rgba,
            "OOB live_tag must fall through to baked atlas bit-for-bit"
        );

        // 6. inst_pose_slot_buf reallocation & rebind test (capacity 2 -> 5 people).
        //    Place 4 untagged people far behind camera, and the 5th person (index 4, past initial
        //    capacity 2) at origin tagged with live slot 1.
        let mut offscreen = base_person.with_live_pose_slot(None);
        offscreen.world_pos_yaw = [0.0, 0.0, 100.0, 0.0];
        let grown_pop = vec![offscreen, offscreen, offscreen, offscreen, tagged_1];
        let bytes_before_grow = renderer.instance_buffers_bytes();
        renderer.set_population(device, queue, &grown_pop);
        assert!(
            renderer.gpu_buffer_realloc_count() >= 1,
            "growing 2 -> 5 must trigger buffer reallocation"
        );
        assert!(
            renderer.instance_buffers_bytes() > bytes_before_grow,
            "instance_buffers_bytes must grow after reallocation"
        );
        let realloc_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.0,
            RenderMode::FastMultiTier,
            swap_ctx,
        );
        assert_eq!(
            realloc_rgba, slot1_rgba,
            "person past original capacity must skin from live slot 1 after inst_pose_slot_buf realloc"
        );

        // 7. clear_live_skin_palette restores baked atlas bit-for-bit even with tagged person.
        renderer.set_population(device, queue, &[tagged_1]);
        renderer.clear_live_skin_palette(device, queue);
        let cleared_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.0,
            RenderMode::FastMultiTier,
            swap_ctx,
        );
        assert_eq!(
            cleared_rgba, baked_rgba,
            "clear_live_skin_palette must restore baked atlas bit-for-bit"
        );

        assert!(
            pollster::block_on(val_scope.pop()).is_none(),
            "live palette seam must produce zero wgpu/Naga validation errors"
        );

        println!(
            "[G7 PR-B Metal] spread(joint={joint_spread:.3}, slot={slot_spread:.3}) | diff(0vB={diff_0_baked}, 1vB={diff_1_baked}, 0v1={diff_0_1}) | cross_enc_clear==exact | cross_enc_rebind==exact | realloc_slot1==exact | oob==exact | cleared==exact | validation_errors=0"
        );
    }

    #[test]
    fn crowd_renderer_custom_bone_map_and_encode_frame_to_view_on_metal() {
        use crate::instinct_crowd_gpu::{
            FPINST03_MAGIC, FPINST03_VERSION, INSTINCT_IN_DIM, INSTINCT_OUT_DIM,
            InstinctCrowdGpuRunner, InstinctGpuNetwork, WeightFormat,
        };
        use crate::instinct_skin_palette::{InstinctSkinPalettePass, PaletteBoneMap};

        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (device, queue) = match (render_dev.device(), render_dev.queue()) {
            (Some(d), Some(q)) => (d, q),
            _ => panic!("hardware Metal/wgpu device required for custom map & external view test"),
        };
        let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let bank = FinishedArchetypeBank::build(1);
        let pose_atlas = bank.build_pose_atlas();
        let w = 160u32;
        let h = 90u32;
        let cfg = CrowdRendererConfig {
            width: w,
            height: h,
            max_people: 2,
            ..CrowdRendererConfig::default()
        };
        let mut renderer = CrowdRenderer::new(device, queue, &bank, &pose_atlas, cfg)
            .expect("CrowdRenderer creation");

        assert_eq!(renderer.color_texture().width(), w);
        assert_eq!(renderer.color_texture().height(), h);
        assert_eq!(renderer.color_texture().format(), cfg.color_format);
        let _internal_view: &wgpu::TextureView = renderer.color_view();

        let layout = generate_square_population(1, 2109);
        let mut person = CrowdPersonGpu::from_descriptor(
            &layout.people[0],
            &bank,
            renderer.impostor_atlas(),
        );
        person.world_pos_yaw = [0.0, 0.0, 0.0, 0.0];
        person.scale_phase_seed[0] = 1.0;

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.0, 4.2), 48.0, w as f32 / h as f32);
        cam.near = 0.15;
        cam.far = 400.0;
        cam.look_at(Vec3::new(0.0, 0.9, 0.0), Vec3::Y);
        let swap_ctx = SwapMaskContext::default();

        // 1. External target view matches internal render_frame_rgba8 bit-for-bit.
        renderer.set_population(device, queue, &[person.with_live_pose_slot(None)]);
        let internal_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.0,
            RenderMode::ReferenceFullHero,
            swap_ctx,
        );
        let ext_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("crowd_ext_target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: cfg.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let ext_view = ext_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bpr = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crowd_ext_rb"),
            size: u64::from(bpr) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("crowd_ext_view_enc"),
        });
        renderer.encode_frame_to_view(
            &mut enc,
            queue,
            &cam,
            0.0,
            RenderMode::ReferenceFullHero,
            swap_ctx,
            CrowdPassMask::ALL,
            &ext_view,
        );
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &ext_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &rb,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));
        let ext_rgba = map_buffer_read_checked(device, &rb, |mapped| {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for row in 0..h as usize {
                let start = row * bpr as usize;
                out.extend_from_slice(&mapped[start..start + (w * 4) as usize]);
            }
            Ok(out)
        })
        .expect("crowd test external readback");
        assert_eq!(
            ext_rgba, internal_rgba,
            "encode_frame_to_view must match internal color_view bit-for-bit"
        );

        // 2. Custom PaletteBoneMap (same 222 bones, collapsed bone_to_slot LUT pointing all bones
        //    at slot 0) must be respected directly instead of rebuilding genny_default().
        let genny_map = PaletteBoneMap::genny_default().expect("GENNY map");
        let mut collapsed_map = genny_map.clone();
        collapsed_map.bone_to_slot.fill(0);
        collapsed_map.validate().expect("collapsed custom map valid");

        let dims = [INSTINCT_IN_DIM, 64, 64, INSTINCT_OUT_DIM];
        let mut bytes = FPINST03_MAGIC.to_vec();
        for n in [FPINST03_VERSION, 0, dims.len() as u32]
            .into_iter()
            .chain(dims.map(|d| d as u32))
            .chain([0])
        {
            bytes.extend(n.to_le_bytes());
        }
        let mean = std::iter::repeat_n(0.0_f32, INSTINCT_IN_DIM);
        let scale = std::iter::repeat_n(1.0_f32, INSTINCT_IN_DIM);
        bytes.extend(mean.chain(scale).flat_map(f32::to_le_bytes));
        for (l, pair) in dims.windows(2).enumerate() {
            let (li, lo) = (pair[0], pair[1]);
            for _row in 0..lo {
                for _col in 0..li {
                    bytes.extend(0.0_f32.to_le_bytes());
                }
            }
            for row in 0..lo {
                let b: f32 = if l == 2 {
                    let j = row / 6;
                    let c = row % 6;
                    let angle = (j as f32 * 0.43 + 0.5).sin() * 1.1;
                    match c {
                        0 => angle.cos(),
                        2 => angle.sin(),
                        4 => 1.0,
                        _ => 0.0,
                    }
                } else {
                    0.0
                };
                bytes.extend(b.to_le_bytes());
            }
        }
        let net = InstinctGpuNetwork::from_fpinst03_bytes(&bytes, WeightFormat::Fp16Packed)
            .expect("test net");
        let runner = InstinctCrowdGpuRunner::new(device, queue, &net, 2).expect("runner");
        let genny_pass = InstinctSkinPalettePass::from_runner(
            device,
            queue,
            &runner,
            std::slice::from_ref(&genny_map),
        )
        .expect("genny pass");
        let custom_pass = InstinctSkinPalettePass::from_runner(
            device,
            queue,
            &runner,
            std::slice::from_ref(&collapsed_map),
        )
        .expect("custom pass");

        let inputs = [[0.25_f32; INSTINCT_IN_DIM]];
        runner.upload_inputs(queue, &inputs);
        let mut enc_p = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("custom_map_dispatch"),
        });
        runner.dispatch(&mut enc_p, 1);
        genny_pass.encode(queue, &mut enc_p, 1);
        custom_pass.encode(queue, &mut enc_p, 1);
        queue.submit(Some(enc_p.finish()));

        renderer.set_population(device, queue, &[person.with_live_pose_slot(Some(0))]);
        renderer.set_live_skin_palette(device, queue, &genny_pass);
        let genny_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.0,
            RenderMode::ReferenceFullHero,
            swap_ctx,
        );
        renderer.set_live_skin_palette(device, queue, &custom_pass);
        let custom_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.0,
            RenderMode::ReferenceFullHero,
            swap_ctx,
        );
        let diff_px = genny_rgba
            .chunks_exact(4)
            .zip(custom_rgba.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            diff_px > 50,
            "custom bone_to_slot LUT must change rendered pose vs genny_default (diff_px={diff_px})"
        );
        assert!(
            pollster::block_on(val_scope.pop()).is_none(),
            "custom bone map & external view test must produce zero validation errors"
        );
        println!(
            "[G7 custom_map+ext_view Metal] ext_vs_internal=exact custom_vs_genny_diff_px={diff_px} validation_errors=0"
        );
    }

    #[test]
    fn crowd_portrait_guide_f16_roundtrip_matches_portrait_surface_guide_contract() {
        use crate::rays_house::denoiser::{
            PORTRAIT_FLAG_EYE_IRIS, PORTRAIT_FLAG_HAIR, PORTRAIT_FLAG_SKIN, PortraitSurfaceGuide,
        };
        use bevy_math::Vec3;

        let cases = [
            (Vec3::Z, 1.25_f32, PORTRAIT_FLAG_SKIN, 0.45_f32),
            (Vec3::new(0.4, 0.2, 0.89).normalize(), 2.8, PORTRAIT_FLAG_HAIR, 0.38),
            (Vec3::new(-0.2, 0.1, 0.97).normalize(), 1.1, PORTRAIT_FLAG_EYE_IRIS, 0.08),
            (Vec3::new(0.0, 0.7, -0.71).normalize(), 5.5, 0, 0.78),
            (Vec3::Z, -1.0, 0, CROWD_GUIDE_ROUGH_MAX),
        ];
        for (n_in, depth_in, flags_in, rough_in) in cases {
            let len_l1 = n_in.x.abs() + n_in.y.abs() + n_in.z.abs();
            let mut oct_x = n_in.x / len_l1;
            let mut oct_y = n_in.y / len_l1;
            if n_in.z < 0.0 {
                let sx = if oct_x >= 0.0 { 1.0 } else { -1.0 };
                let sy = if oct_y >= 0.0 { 1.0 } else { -1.0 };
                let ox = (1.0 - oct_y.abs()) * sx;
                let oy = (1.0 - oct_x.abs()) * sy;
                oct_x = ox;
                oct_y = oy;
            }
            let f16_rt = |v: f32| {
                crate::gaussian_causal_splats::f16_to_f32(
                    crate::crowd_impostor::f32_to_f16_bits(v),
                )
            };
            let texel = [
                f16_rt(oct_x),
                f16_rt(oct_y),
                f16_rt(depth_in),
                f16_rt(flags_in as f32 + rough_in),
            ];
            let (n_dec, d_dec, f_dec, r_dec) = decode_crowd_portrait_guide_f16(texel);
            let n_dot = Vec3::from_array(n_dec).dot(n_in);
            assert!(n_dot > 0.999, "normal roundtrip drift: {n_in:?} -> {n_dec:?} (dot={n_dot})");
            assert!((d_dec - depth_in).abs() < 0.01);
            assert_eq!(f_dec, flags_in, "flags must recover bit-exact from f16");
            assert!((r_dec - rough_in).abs() < 0.016, "rough drift: {rough_in} -> {r_dec}");

            let guides = crowd_hdr_mrt_to_portrait_surface_guides(&[[0.62, 0.44, 0.34, 1.0]], &[texel]);
            let g = guides[0];
            let ref_g = PortraitSurfaceGuide::new(n_in, depth_in, [0.62, 0.44, 0.34], r_dec, flags_in);
            assert_eq!(g.albedo_rgb9e5, ref_g.albedo_rgb9e5);
            assert_eq!(g.flags_rough_ao & 0xFF, ref_g.flags_rough_ao & 0xFF);
            let expected_sss = if (flags_in & PORTRAIT_FLAG_SKIN) != 0 {
                255
            } else {
                0
            };
            assert_eq!((g.flags_rough_ao >> 24) & 0xFF, expected_sss);
        }

        // Non-finite and out-of-range albedo sanitization clamp to [0, 1].
        let bad_guide = crowd_hdr_mrt_to_portrait_surface_guides(
            &[[f32::NAN, 1.8, -0.4, 1.0]],
            &[[0.0, 0.0, 1.0, 1.45]],
        )[0];
        let bad_alb = crate::rays_house::packed_surface::unpack_rgb9e5(bad_guide.albedo_rgb9e5);
        assert_eq!(bad_alb[0], 0.0);
        assert!((bad_alb[1] - 1.0).abs() < 0.01);
        assert_eq!(bad_alb[2], 0.0);

        // Non-finite sanitization fallback check.
        let (n_bad, d_bad, f_bad, r_bad) =
            decode_crowd_portrait_guide_f16([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
        assert!((Vec3::from_array(n_bad).length() - 1.0).abs() < 1e-5);
        assert_eq!(d_bad, -1.0);
        assert_eq!(f_bad, 0);
        assert_eq!(r_bad, 0.0);
    }

    #[test]
    fn crowd_renderer_hdr_portrait_mrt_disabled_by_default_and_works_on_metal() {
        use crate::rays_house::denoiser::{
            PORTRAIT_FLAG_EYE_IRIS, PORTRAIT_FLAG_HAIR, PORTRAIT_FLAG_SKIN,
            PortraitRealismConfig, PortraitRealismGpuRunner,
        };

        let render_dev = WgpuRenderDevice::new_or_fallback();
        let (device, queue) = match (render_dev.device(), render_dev.queue()) {
            (Some(d), Some(q)) => (d, q),
            _ => panic!("hardware Metal/wgpu device required for HDR+MRT test"),
        };

        let bank = FinishedArchetypeBank::build(1);
        let pose_atlas = bank.build_pose_atlas();

        // 1. Default config keeps HDR+MRT disabled with zero extra targets/overhead.
        let default_cfg = CrowdRendererConfig {
            width: 256,
            height: 144,
            max_people: 8,
            ..CrowdRendererConfig::default()
        };
        assert!(!default_cfg.enable_hdr_portrait_mrt);
        let default_renderer =
            CrowdRenderer::new(device, queue, &bank, &pose_atlas, default_cfg)
                .expect("default CrowdRenderer creation must succeed");
        assert!(!default_renderer.has_hdr_portrait_mrt());
        assert!(default_renderer.hdr_color_texture().is_none());
        assert!(default_renderer.portrait_guide_texture().is_none());
        assert!(default_renderer.portrait_albedo_texture().is_none());

        let mut enc_disabled = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("w3d_disabled_mrt_check"),
        });
        let cam_check = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 2.2), 36.0, 256.0 / 144.0);
        assert!(
            default_renderer
                .encode_hdr_portrait_mrt_frame(
                    &mut enc_disabled,
                    queue,
                    &cam_check,
                    0.0,
                    RenderMode::ReferenceFullHero,
                    SwapMaskContext::default(),
                )
                .is_err()
        );

        // 2. Opt-in HDR + Portrait Guide MRT enabled with boosted sun exposure to verify
        //    super-white (> 1.0) linear HDR highlights survive without 8-bit clipping.
        let mut bright_lighting = CrowdLightingUniforms::default();
        bright_lighting.sun_dir_intensity[3] = 4.5;
        bright_lighting.sky_color_exposure[3] = 1.6;
        let mrt_cfg = CrowdRendererConfig {
            width: 256,
            height: 144,
            max_people: 8,
            lighting: bright_lighting,
            enable_hdr_portrait_mrt: true,
            ..CrowdRendererConfig::default()
        };
        let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut mrt_renderer = CrowdRenderer::new(device, queue, &bank, &pose_atlas, mrt_cfg)
            .expect("HDR+MRT CrowdRenderer creation & WGSL compilation must succeed on Metal");
        assert!(mrt_renderer.has_hdr_portrait_mrt());
        assert_eq!(
            mrt_renderer.hdr_color_texture().unwrap().format(),
            wgpu::TextureFormat::Rgba16Float
        );
        assert_eq!(
            mrt_renderer.portrait_guide_texture().unwrap().format(),
            wgpu::TextureFormat::Rgba16Float
        );
        assert_eq!(
            mrt_renderer.portrait_albedo_texture().unwrap().format(),
            wgpu::TextureFormat::Rgba8Unorm
        );

        // Close-up hero facing the camera so skin, hair, and eye/iris flags are all visible.
        let layout = generate_square_population(1, 1056);
        let mut hero = CrowdPersonGpu::from_descriptor(
            &layout.people[0],
            &bank,
            mrt_renderer.impostor_atlas(),
        );
        hero.world_pos_yaw = [0.0, 0.0, 0.0, 0.0];
        hero.scale_phase_seed[0] = 1.0;
        mrt_renderer.set_population(device, queue, &[hero]);

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.56, 1.15), 40.0, 256.0 / 144.0);
        cam.near = 0.1;
        cam.far = 200.0;
        cam.look_at(Vec3::new(0.0, 1.52, 0.0), Vec3::Y);
        let swap_ctx = SwapMaskContext::default();

        // Compare default Rgba8UnormSrgb path vs opt-in Rgba16Float HDR path.
        let sdr_rgba = mrt_renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.0,
            RenderMode::ReferenceFullHero,
            swap_ctx,
        );
        assert!(sdr_rgba.iter().any(|&v| v == 255), "boosted exposure should clip SDR at 255");

        let (hdr, guide) = mrt_renderer
            .readback_hdr_portrait_mrt_f32(
                device,
                queue,
                &cam,
                0.0,
                RenderMode::ReferenceFullHero,
                swap_ctx,
            )
            .expect("HDR+MRT readback must succeed when enabled");

        assert_eq!(hdr.len(), 256 * 144);
        assert_eq!(guide.len(), 256 * 144);

        let mut non_finite_hdr = 0usize;
        let mut non_finite_guide = 0usize;
        let mut positive_hdr = 0usize;
        let mut super_white = 0usize;
        let mut max_hdr = 0.0_f32;
        let mut skin_px = 0usize;
        let mut hair_px = 0usize;
        let mut iris_px = 0usize;
        let mut fg_depth_px = 0usize;
        let mut sky_depth_px = 0usize;
        let mut bad_norm_px = 0usize;

        for (h_px, g_px) in hdr.iter().zip(guide.iter()) {
            if !h_px.iter().all(|v| v.is_finite()) {
                non_finite_hdr += 1;
            }
            if !g_px.iter().all(|v| v.is_finite()) {
                non_finite_guide += 1;
            }
            let cmax = h_px[0].max(h_px[1]).max(h_px[2]);
            if cmax > 0.0 {
                positive_hdr += 1;
            }
            if cmax > 1.0 {
                super_white += 1;
            }
            if cmax > max_hdr {
                max_hdr = cmax;
            }

            let (n_cam, depth, flags, rough) = decode_crowd_portrait_guide_f16(*g_px);
            let n_len = Vec3::from_array(n_cam).length();
            if (n_len - 1.0).abs() > 0.02 {
                bad_norm_px += 1;
            }
            if depth > 0.0 {
                fg_depth_px += 1;
            } else {
                sky_depth_px += 1;
            }
            if (flags & PORTRAIT_FLAG_SKIN) != 0 {
                skin_px += 1;
                assert!((rough - 0.45).abs() < 0.02, "skin rough={rough}");
            }
            if (flags & PORTRAIT_FLAG_HAIR) != 0 {
                hair_px += 1;
                assert!((rough - 0.38).abs() < 0.02, "hair rough={rough}");
            }
            if (flags & PORTRAIT_FLAG_EYE_IRIS) != 0 {
                iris_px += 1;
                assert!((rough - 0.08).abs() < 0.02, "iris rough={rough}");
            }
        }

        assert_eq!(non_finite_hdr, 0, "HDR target must contain zero NaN/Inf");
        assert_eq!(non_finite_guide, 0, "guide target must contain zero NaN/Inf");
        assert!(positive_hdr > 256 * 144 / 2, "HDR must be non-zero (got {positive_hdr})");
        assert!(
            super_white > 0 && max_hdr > 1.0,
            "HDR must preserve super-white highlights > 1.0 (super_white={super_white}, max={max_hdr})"
        );
        assert_eq!(bad_norm_px, 0, "all decoded normals must be unit length");
        assert!(fg_depth_px > 500, "expected foreground positive depth pixels (got {fg_depth_px})");
        assert!(skin_px > 500, "expected skin-flagged pixels (got {skin_px})");
        assert!(hair_px > 100, "expected hair-flagged pixels (got {hair_px})");

        // 3. Resize preserves HDR+MRT target allocation cleanly (incl. base albedo target 2).
        mrt_renderer.resize(device, 192, 108);
        let (hdr_r, guide_r, albedo_r) = mrt_renderer
            .readback_hdr_portrait_mrt_with_albedo_f32(
                device,
                queue,
                &cam,
                0.0,
                RenderMode::ReferenceFullHero,
                swap_ctx,
            )
            .expect("resized HDR+MRT+albedo readback");
        assert_eq!(hdr_r.len(), 192 * 108);
        assert_eq!(guide_r.len(), 192 * 108);
        assert_eq!(albedo_r.len(), 192 * 108);

        // Verify target 2 holds unlit base albedo in [0, 1], distinct from lit HDR radiance
        // on skin pixels under boosted sun exposure (preventing SSS irradiance cancellation).
        assert!(albedo_r.iter().all(|px| px.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))));
        let mut skin_lit_diff_px = 0usize;
        let mut max_skin_hdr_minus_alb = 0.0_f32;
        for ((h_px, g_px), a_px) in hdr_r.iter().zip(guide_r.iter()).zip(albedo_r.iter()) {
            let (_, _, flags, _) = decode_crowd_portrait_guide_f16(*g_px);
            if (flags & PORTRAIT_FLAG_SKIN) != 0 {
                let diff = (h_px[0] - a_px[0])
                    .abs()
                    .max((h_px[1] - a_px[1]).abs())
                    .max((h_px[2] - a_px[2]).abs());
                if diff > 0.15 {
                    skin_lit_diff_px += 1;
                }
                let signed = (h_px[0] - a_px[0])
                    .max(h_px[1] - a_px[1])
                    .max(h_px[2] - a_px[2]);
                if signed > max_skin_hdr_minus_alb {
                    max_skin_hdr_minus_alb = signed;
                }
            }
        }
        assert!(
            skin_lit_diff_px > 100 && max_skin_hdr_minus_alb > 0.25,
            "base albedo must stay unlit and distinct from lit HDR on skin (diff_px={skin_lit_diff_px}, max_delta={max_skin_hdr_minus_alb})"
        );

        // 4. End-to-end feed into PortraitRealismGpuRunner using base albedo (not HDR target 0).
        let ps_guides = crowd_hdr_mrt_to_portrait_surface_guides(&albedo_r, &guide_r);
        for (psg, a_px) in ps_guides.iter().zip(albedo_r.iter()) {
            let unpacked = crate::rays_house::packed_surface::unpack_rgb9e5(psg.albedo_rgb9e5);
            assert!(
                (unpacked[0] - a_px[0]).abs() < 0.02
                    && (unpacked[1] - a_px[1]).abs() < 0.02
                    && (unpacked[2] - a_px[2]).abs() < 0.02,
                "PortraitSurfaceGuide albedo mismatch: unpacked={unpacked:?} vs base={a_px:?}"
            );
        }
        let mut runner = PortraitRealismGpuRunner::new(
            device,
            192,
            108,
            PortraitRealismConfig::cinema_portrait(),
        );
        runner.upload_frame(queue, &hdr_r, &ps_guides);
        let _ = runner.dispatch_timed(device, queue);
        let enhanced = runner.readback_output_hdr(device, queue);
        assert_eq!(enhanced.len(), 192 * 108);
        assert!(
            enhanced.iter().all(|px| px.iter().all(|v| v.is_finite())),
            "PortraitRealismGpuRunner output must remain 100% finite"
        );

        assert!(
            pollster::block_on(val_scope.pop()).is_none(),
            "HDR+MRT pass + PortraitRealismGpuRunner seam must emit zero validation errors"
        );

        println!(
            "[W3-D Metal HDR+MRT] max_hdr={max_hdr:.3} super_white={super_white} non_finite=0/0 | fg_z={fg_depth_px} sky_z={sky_depth_px} | skin={skin_px} hair={hair_px} iris={iris_px} | bad_norm=0 | PortraitRealismGpuRunner=OK"
        );
    }

    #[test]
    fn crowd_readback_idle_safe_guards_and_alignment_safe_pod() {
        // 1. Ok path unmaps and returns value.
        let mut unmapped = false;
        let ok = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Ok(Ok(())),
            || Ok(vec![7u8; 8]),
            |bytes| Ok(bytes[0]),
            || unmapped = true,
        );
        assert_eq!(ok.unwrap(), 7);
        assert!(unmapped);

        // 2. Poll error without completed map_async skips unmap and returns DevicePoll without blocking.
        let mut unmapped = false;
        let poll_err = complete_mapped_read(
            Err(wgpu::PollError::Timeout),
            Err(std::sync::mpsc::RecvError),
            || Ok(vec![0u8; 8]),
            |_| Ok(()),
            || unmapped = true,
        );
        assert!(matches!(poll_err, Err(CrowdReadbackError::DevicePoll(wgpu::PollError::Timeout))));
        assert!(!unmapped);

        // 3. Poll error where map_async already delivered Ok(()) unmaps cleanly and still returns DevicePoll.
        let mut unmapped = false;
        let poll_late_ok = complete_mapped_read(
            Err(wgpu::PollError::Timeout),
            Ok(Ok(())),
            || Ok(vec![0u8; 8]),
            |_| Ok(()),
            || unmapped = true,
        );
        assert!(matches!(
            poll_late_ok,
            Err(CrowdReadbackError::DevicePoll(wgpu::PollError::Timeout))
        ));
        assert!(unmapped);

        // 4. MapAsync error and channel disconnect skip unmap (wgpu-30 already-Idle guard).
        let mut unmapped = false;
        let map_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Ok(Err(wgpu::BufferAsyncError)),
            || Ok(vec![0u8; 8]),
            |_| Ok(()),
            || unmapped = true,
        );
        assert!(matches!(map_err, Err(CrowdReadbackError::MapAsync(_))));
        assert!(!unmapped);

        let mut unmapped = false;
        let ch_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Err(std::sync::mpsc::RecvError),
            || Ok(vec![0u8; 8]),
            |_| Ok(()),
            || unmapped = true,
        );
        assert!(matches!(ch_err, Err(CrowdReadbackError::ChannelClosed)));
        assert!(!unmapped);

        // 5. Alignment-safe Pod readback handles deliberately unaligned &[u8] slices & short buffers.
        let mut unaligned = vec![0xAAu8; 1 + 4 * size_of::<u64>()];
        let expected_ts = [10u64, 25, 100, 250];
        unaligned[1..].copy_from_slice(bytemuck::cast_slice(&expected_ts));
        let parsed = read_pod_slice_aligned::<u64>(&unaligned[1..], 4).expect("aligned copy");
        assert_eq!(parsed, expected_ts);
        assert!(matches!(
            read_pod_slice_aligned::<u64>(&unaligned[1..9], 4),
            Err(CrowdReadbackError::ShortBuffer { expected: 32, actual: 8 })
        ));

        let stats_raw = CrowdCullStatsRawGpu {
            visible_people: 42,
            culled_people: 8,
            hero_instances: 2,
            near_instances: 10,
            crowd_instances: 20,
            impostor_instances: 10,
            crossfade_dual_people: 3,
            swap_deferred_people: 1,
            ..bytemuck::Zeroable::zeroed()
        };
        let mut unaligned_stats = vec![0x55u8; 1 + size_of::<CrowdCullStatsRawGpu>()];
        unaligned_stats[1..].copy_from_slice(bytemuck::bytes_of(&stats_raw));
        let parsed_stats: CrowdCullStatsRawGpu =
            read_pod_aligned(&unaligned_stats[1..]).expect("aligned stats copy");
        assert_eq!(parsed_stats.visible_people, 42);
        assert_eq!(parsed_stats.crossfade_dual_people, 3);
        assert_eq!(parsed_stats.swap_deferred_people, 1);

        // 6. Abandoned-then-late-Ok(()) callback self-unmaps reused staging buffer without race.
        {
            let state = std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING);
            let (tx, rx) = std::sync::mpsc::channel();
            // Caller abandons first on poll error -> returns Err without blocking.
            assert!(abandon_or_drain_map(&state, &rx).is_err());
            // Late Ok(()) callback arrives after abandonment -> must call unmap() once.
            let mut late_unmapped = 0u32;
            deliver_map_async_result(&state, &tx, Ok(()), || late_unmapped += 1);
            assert_eq!(late_unmapped, 1);

            // Late Err(_) callback after abandonment -> already Idle, must NOT call unmap().
            let state_err = std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING);
            let (tx_err, rx_err) = std::sync::mpsc::channel();
            assert!(abandon_or_drain_map(&state_err, &rx_err).is_err());
            let mut err_unmapped = 0u32;
            deliver_map_async_result(&state_err, &tx_err, Err(wgpu::BufferAsyncError), || {
                err_unmapped += 1;
            });
            assert_eq!(err_unmapped, 0);

            // Callback wins before abandon -> abandon_or_drain_map drains Ok(Ok(())) so caller unmaps once.
            let state_win = std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING);
            let (tx_win, rx_win) = std::sync::mpsc::channel();
            let mut cb_unmapped = 0u32;
            deliver_map_async_result(&state_win, &tx_win, Ok(()), || cb_unmapped += 1);
            assert_eq!(cb_unmapped, 0);
            assert!(matches!(abandon_or_drain_map(&state_win, &rx_win), Ok(Ok(()))));
        }

        // Display impl remains informative.
        assert!(!CrowdReadbackError::ChannelClosed.to_string().is_empty());
        assert!(!CrowdReadbackError::ShortBuffer { expected: 32, actual: 4 }.to_string().is_empty());
    }
}
