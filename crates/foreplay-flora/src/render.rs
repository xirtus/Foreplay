// SPDX-License-Identifier: MPL-2.0
//! The GPU side of Flora.
//!
//! Per frame: three views (camera, near shadow cascade, far shadow cascade)
//! each run one compute pass over every plant that frustum-tests it and picks
//! a detail level, writing visible lists and indirect draw arguments. Draws
//! then pull vertices straight from storage buffers:
//!
//! * bark: indexed tubes, thick limbs first so far trees draw a prefix;
//! * leaves: one quad per real leaf, outline cut by an exact formula
//!   (alpha-to-coverage, no sorting); a tree drawn at fraction `f` keeps the
//!   leaves with rank < `f` and scales them by `1/sqrt(f)`;
//! * impostors: 8x8 hemi-octahedral views baked once per archetype at start,
//!   leaf and bark layers separate so seasons and leaf drop still work.

use crate::dynamics::{CausalEnvSample, FloraCausalResponse, FloraDynamicState};
use crate::env::Light;
use crate::grow::{BarkVertex, Leaf, TreeModel};
use crate::omm::{
    LeafCardOmmGrid, LeafQuadOmm256Gpu, LeafQuadOmmGpu, WGSL_SOFTWARE_OMM_256,
    bake_all_species_card_omm, bake_all_species_omm, bake_all_species_omm_256,
};
use crate::species;
use crate::splat::{
    FarCanopyHierarchy, ImpostorOutlineLut, ImpostorOutlineLutTreeExt, ImpostorParallaxHit,
    ImpostorSilhouetteStrip, LightFieldKan2KiB, RelightableFloraSplat48,
    WGSL_IMPOSTOR_SILHOUETTE_STRIP, bake_all_species_light_field_kan, bake_tree_canopy_splats,
    reconstruct_impostor_parallax_cpu,
};
use crate::world::{Forest, Instance};
use bevy_math::{Mat4, Vec3, Vec4};

pub const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Sunlight caught by the haze (.r) and ray depth (.g) for bilateral blur, at quarter size.
const SHAFTS: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
const IMP: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Leaf detail levels per archetype (4 bark levels mapped via `BARK_FOR_LEAF`).
const LEAF_LEVELS: usize = 6;
/// Largest leaf fraction each leaf mesh level can show.
const LEAF_CAP_6: [f32; LEAF_LEVELS] = [1.0, 0.50, 0.25, 0.12, 0.055, 0.025];
/// Which bark prefix level (`0..4`) pairs with each leaf level.
const BARK_FOR_LEAF: [usize; LEAF_LEVELS] = [0, 0, 1, 2, 3, 3];
/// Draw buckets per archetype: 6 mesh levels + imp_near + imp_far.
const NB: usize = LEAF_LEVELS + 2;

/// Species LeafShape IDs (`(flags >> 8) & 0xFF`):
/// `0 = Oval (Beech)`, `1 = OakLobed`, `2 = Palmate (Maple)`, `3 = Birch`, `7 = Hazel`.
#[inline]
fn is_broadleaf_blade(flags: u32) -> bool {
    matches!((flags >> 8) & 0xFF, 0 | 1 | 2 | 3 | 7)
}
const IMP_GRID: u32 = 8;
const IMP_CELL: u32 = 64;
const IMP_SIZE: u32 = IMP_GRID * IMP_CELL;
const SHADOW_SIZE: u32 = 2048;
const FRAME_STRIDE: u64 = 768;
const DRAW_STRIDE: u64 = 256;
/// Indirect args stride per bucket: 5-word bark DrawIndexedIndirectArgs + 1 pad
/// + 5-word leaf/impostor DrawIndexedIndirectArgs + 1 pad = 12 u32 (48 B).
const ARGS_STRIDE: usize = 48;

/// Quads per side of the near-ground detail grid (draw.wgsl DETAIL_N).
const DETAIL_N: u32 = 192;

/// What every Flora shader starts with: the shared gusts and the common declarations.
fn common_wgsl() -> String {
    format!("{}\n{}", foreplay_ground::WIND_WGSL, include_str!("shaders/common.wgsl"))
}

/// Uniform block shared by every Flora shader (matches `common.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameU {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub shadow0: [[f32; 4]; 4],
    pub shadow1: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
    pub lod_pos: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_col: [f32; 4],
    pub sky_col: [f32; 4],
    pub horizon_col: [f32; 4],
    pub fog: [f32; 4],
    pub wind: [f32; 4],
    pub season: [f32; 4],
    pub weather: [f32; 4],
    pub lod: [f32; 4],
    pub mode: [u32; 4],
    pub planes: [[f32; 4]; 6],
    pub screen: [f32; 4],
    pub terrain: [f32; 4],
    pub shadow_dir: [f32; 4],
    pub causal: [f32; 4],
    /// Parallax relief depth per surface (ground, bark, rock, litter) in
    /// texture-uv units; 0 = flat (scans, or FLORA_RELIEF=0).
    pub relief: [f32; 4],
    /// xy how far the air has moved (m), z how gusty it is.
    pub gusts: [f32; 4],
    /// Haze under the trees: light scattered per metre at the ground, height of that ground (m),
    /// how fast it thins with height (1/m), how far it reaches (m).
    pub haze: [f32; 4],
    /// Precomputed causal response A: `[leaf_retention, chlorophyll_browning, porosity_darken, char_blackening]`.
    pub causal_a: [f32; 4],
    /// Precomputed causal response B: `[wet_sheen, snow_bend, ember_glow, evergreen_browning]`.
    pub causal_b: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<FrameU>() <= FRAME_STRIDE as usize);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct ArchU {
    leaf_start: u32,
    leaf_count: u32,
    bark_vstart: u32,
    bark_istart: u32,
    bark_n: [u32; 4],
    height: f32,
    radius: f32,
    species: u32,
    flags: u32,
    trunk_r: f32,
    autumn_shift: f32,
    layer: u32,
    pad: u32,
    col_spring: [f32; 4],
    col_summer: [f32; 4],
    col_autumn: [f32; 4],
    col_bark: [f32; 4],
}

/// Camera for one frame.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub pos: Vec3,
    pub forward: Vec3,
    pub fov_y: f32,
    pub width: u32,
    pub height: u32,
    /// Eye height above the ground (m): weather particles thin out high up.
    pub above_ground: f32,
}

/// Detail settings (pixel thresholds of a tree's projected height).
#[derive(Clone, Copy, Debug)]
pub struct Quality {
    /// Leaves drawn per square pixel of a plant's projected height.
    pub leaf_density: f32,
    /// Impostor cross-fade band.
    pub imp_lo_px: f32,
    pub imp_hi_px: f32,
    /// Below this, a plant is not drawn.
    pub cull_px: f32,
    pub msaa: u32,
}

impl Default for Quality {
    fn default() -> Self {
        Self {
            leaf_density: 0.06,
            imp_lo_px: 70.0,
            imp_hi_px: 110.0,
            cull_px: 1.5,
            msaa: 4,
        }
    }
}

struct ViewGpu {
    frame: wgpu::Buffer,
    _vis: wgpu::Buffer,
    _vis_wind: wgpu::Buffer,
    args: wgpu::Buffer,
    cull_bg: wgpu::BindGroup,
    bg0: wgpu::BindGroup,
}

struct Targets {
    w: u32,
    h: u32,
    samples: u32,
    hdr_ms: Option<wgpu::TextureView>,
    aux_ms: Option<wgpu::TextureView>,
    hdr: wgpu::TextureView,
    aux: wgpu::TextureView,
    depth: wgpu::TextureView,
    shafts: wgpu::TextureView,
    shafts_h: wgpu::TextureView,
    post_bg: wgpu::BindGroup,
    shafts_bg: wgpu::BindGroup,
    shafts_blur_h_bg: wgpu::BindGroup,
}

/// Hardware GPU pass timings (in milliseconds) captured via `TIMESTAMP_QUERY`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuFrameTimings {
    pub cull_ms: f32,
    pub shadow0_ms: f32,
    pub shadow1_ms: f32,
    pub main_ms: f32,
    pub shafts_ms: f32,
    pub post_ms: f32,
    pub total_ms: f32,
}

const TS_COUNT: u32 = 14;
/// Each independently resolved timestamp range starts at a 256-byte aligned slot.
const TS_STRIDE: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
const TS_SLOTS: u64 = 6;
const TS_BUF_BYTES: u64 = TS_SLOTS * TS_STRIDE;

struct GpuTimers {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    read_buf: wgpu::Buffer,
    period_ns: f32,
    shafts_ran: bool,
    shadow0_ran: bool,
    shadow1_ran: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ShadowCacheKey {
    s0_bits: [u32; 16],
    s1_bits: [u32; 16],
    cam_pos_bits: [u32; 3],
    px_per_bits: u32,
    lod_bits: [u32; 4],
    wetness_bits: u32,
    causal_bits: [u32; 4],
    snow_load_bits: u32,
    snow_droop_bits: u32,
    lean_stiffness_bits: u32,
    instance_flags: u32,
    wind_calm: bool,
    show_trees: bool,
    floor: bool,
    season_bits: [u32; 4],
}

impl ShadowCacheKey {
    #[allow(clippy::too_many_arguments)]
    fn from_frame(
        s0: Mat4,
        s1: Mat4,
        cam_pos: Vec3,
        px_per: f32,
        quality: Quality,
        causal_env: &CausalEnvSample,
        dynamic_state: &FloraDynamicState,
        light: &Light,
        show_trees: bool,
        floor: bool,
    ) -> Self {
        let to_bits = |m: Mat4| m.to_cols_array().map(f32::to_bits);
        Self {
            s0_bits: to_bits(s0),
            s1_bits: to_bits(s1),
            cam_pos_bits: cam_pos.to_array().map(f32::to_bits),
            px_per_bits: px_per.to_bits(),
            lod_bits: [
                quality.leaf_density.to_bits(),
                quality.imp_lo_px.to_bits(),
                quality.imp_hi_px.to_bits(),
                quality.cull_px.to_bits(),
            ],
            wetness_bits: light.weather[1].to_bits(),
            causal_bits: [
                causal_env.moisture.to_bits(),
                causal_env.temperature_c.to_bits(),
                causal_env.burn_severity.to_bits(),
                causal_env.char_severity.to_bits(),
            ],
            snow_load_bits: causal_env.snow_load.to_bits(),
            snow_droop_bits: dynamic_state.koopman.snow_droop.to_bits(),
            lean_stiffness_bits: dynamic_state.lean_stiffness.to_bits(),
            instance_flags: dynamic_state.instance_flags,
            wind_calm: light.wind[2] <= 0.001,
            show_trees,
            floor,
            season_bits: light.season.map(f32::to_bits),
        }
    }
}

struct Pipes {
    leaf: wgpu::RenderPipeline,
    leaf_opaque: wgpu::RenderPipeline,
    leaf_opaque_fade: wgpu::RenderPipeline,
    bark: wgpu::RenderPipeline,
    bark_opaque: wgpu::RenderPipeline,
    imp: wgpu::RenderPipeline,
    imp_far: wgpu::RenderPipeline,
    terrain: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    particles: wgpu::RenderPipeline,
    leaf_shadow: wgpu::RenderPipeline,
    leaf_shadow_opaque: wgpu::RenderPipeline,
    bark_shadow: wgpu::RenderPipeline,
    imp_shadow: wgpu::RenderPipeline,
    terrain_shadow: wgpu::RenderPipeline,
    terrain_detail: wgpu::RenderPipeline,
    leaf_bake: wgpu::RenderPipeline,
    bark_bake: wgpu::RenderPipeline,
    cull: wgpu::ComputePipeline,
    finalize: wgpu::ComputePipeline,
}

/// Stats for the window title / logs.
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderStats {
    pub archetypes: usize,
    pub leaves_total: usize,
    pub instances: usize,
}

/// Pre-baked GPU data pack bridging Flora to **Tessera**, **CausalField**, and **Rays House**.
#[derive(Clone, Debug, Default)]
pub struct FloraGpuPack {
    pub species_omm: Vec<LeafQuadOmmGpu>,
    pub species_omm_256: Vec<LeafQuadOmm256Gpu>,
    pub species_card_omm: Vec<LeafCardOmmGrid>,
    pub species_kan: Vec<LightFieldKan2KiB>,
    pub archetype_splats: Vec<RelightableFloraSplat48>,
    pub archetype_splat_ranges: Vec<[u32; 2]>,
    pub far_hierarchy: FarCanopyHierarchy,
    pub impostor_outlines: Vec<ImpostorOutlineLut>,
}

impl FloraGpuPack {
    /// Bake all species OMM masks (`64`, `256`, and `2×2` grid), 2 KiB LightField KAN tables,
    /// 48 B relightable canopy splats, hierarchical far-canopy voxel aggregates, and `16×18`
    /// 8-strip impostor silhouette LUTs for `models` and `forest`.
    #[must_use]
    pub fn bake(
        models: &[TreeModel],
        forest: &Forest,
        splats_per_archetype: usize,
        fine_cell_m: f32,
    ) -> Self {
        let species_omm = bake_all_species_omm();
        let species_omm_256 = bake_all_species_omm_256();
        let species_card_omm = bake_all_species_card_omm();
        let species_kan = bake_all_species_light_field_kan(Some(models));
        let mut archetype_splats = Vec::new();
        let mut archetype_splat_ranges = Vec::with_capacity(models.len());
        let mut impostor_outlines = Vec::with_capacity(models.len());
        let mut a = 0usize;
        for (si, sp) in species::ALL.iter().enumerate() {
            for _ in 0..species::VARIANTS[si] {
                if let Some(m) = models.get(a) {
                    let start = archetype_splats.len() as u32;
                    let baked = bake_tree_canopy_splats(m, sp, si as u8, splats_per_archetype);
                    let count = baked.len() as u32;
                    archetype_splats.extend(baked);
                    archetype_splat_ranges.push([start, count]);
                    impostor_outlines.push(ImpostorOutlineLut::bake_from_tree_model(m));
                }
                a += 1;
            }
        }
        let far_hierarchy = FarCanopyHierarchy::build_from_forest(forest, models, fine_cell_m);
        Self {
            species_omm,
            species_omm_256,
            species_card_omm,
            species_kan,
            archetype_splats,
            archetype_splat_ranges,
            far_hierarchy,
            impostor_outlines,
        }
    }

    /// Lookup tight `8`-strip impostor silhouette bounds for archetype `arch_idx` along `view_dir`.
    #[must_use]
    pub fn impostor_strips(
        &self,
        arch_idx: usize,
        view_dir: Vec3,
    ) -> [ImpostorSilhouetteStrip; crate::splat::IMPOSTOR_OUTLINE_STRIPS] {
        self.impostor_outlines.get(arch_idx).map_or_else(
            || ImpostorOutlineLut::full_square().lookup_strips(view_dir),
            |lut| lut.lookup_strips(view_dir),
        )
    }
}

/// WGSL `ImpostorSilhouetteStrip` + iterative depth-parallax reconstruction pass for `foreplay-flora`.
pub const WGSL_FLORA_IMPOSTOR_STRIP_RECONSTRUCT: &str = r#"
struct FloraImpostorStrip {
    bounds: vec4<f32>,
};

fn flora_impostor_strip_pos(strip: FloraImpostorStrip, corner: u32, basis_r: vec3<f32>, basis_u: vec3<f32>, centre: vec3<f32>, rad: f32) -> vec3<f32> {
    if (strip.bounds.y <= strip.bounds.x || strip.bounds.w <= strip.bounds.z) {
        return centre;
    }
    let lx = select(strip.bounds.x, strip.bounds.y, (corner == 1u) || (corner == 3u) || (corner == 4u));
    let ly = select(strip.bounds.z, strip.bounds.w, (corner == 2u) || (corner == 4u) || (corner == 5u));
    return centre + (basis_r * lx + basis_u * ly) * rad;
}

fn flora_impostor_parallax_trace(
    start_uv: vec2<f32>,
    view_local: vec3<f32>,
    alpha_tex: texture_2d_array<f32>,
    depth_tex: texture_2d_array<f32>,
    samp: sampler,
    layer: i32,
    steps: u32,
) -> vec4<f32> {
    let vz = max(abs(view_local.z), 0.25);
    let ray_step = vec2<f32>(view_local.x / vz, -view_local.y / vz);
    var uv = start_uv;
    let n_steps = clamp(steps, 1u, 6u);
    var hit_depth = 0.5;
    var hit_alpha = 0.0;
    for (var i: u32 = 0u; i < n_steps; i = i + 1u) {
        let la = textureSampleLevel(alpha_tex, samp, uv, layer, 0.0);
        if (la.a <= 0.05) {
            break;
        }
        let lb = textureSampleLevel(depth_tex, samp, uv, layer, 0.0);
        hit_alpha = la.a;
        hit_depth = lb.w / max(la.a, 0.001);
        let delta = (0.5 - hit_depth) * 0.65 / f32(n_steps);
        uv = clamp(uv + ray_step * delta, vec2<f32>(0.0), vec2<f32>(1.0));
    }
    return vec4<f32>(uv, hit_depth, hit_alpha);
}
"#;

/// Combined WGSL module wiring [`WGSL_SOFTWARE_OMM_256`], [`WGSL_IMPOSTOR_SILHOUETTE_STRIP`],
/// and [`WGSL_FLORA_IMPOSTOR_STRIP_RECONSTRUCT`] into a GPU compute evaluation kernel.
#[must_use]
pub fn flora_impostor_reconstruct_wgsl() -> String {
    format!(
        "{WGSL_SOFTWARE_OMM_256}\n{WGSL_IMPOSTOR_SILHOUETTE_STRIP}\n{WGSL_FLORA_IMPOSTOR_STRIP_RECONSTRUCT}\n{}",
        r#"
@group(0) @binding(0) var<storage, read> omm256_table: array<SoftwareOmm256>;
@group(0) @binding(1) var<storage, read> impostor_strips: array<ImpostorSilhouetteStrip>;
@group(0) @binding(2) var imp_alpha_tex: texture_2d_array<f32>;
@group(0) @binding(3) var imp_depth_tex: texture_2d_array<f32>;
@group(0) @binding(4) var imp_samp: sampler;
@group(0) @binding(5) var<storage, read_write> recon_out: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn cs_eval_omm256_and_impostor_strip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&recon_out)) {
        return;
    }
    let omm_count = max(arrayLength(&omm256_table), 1u);
    let omm = omm256_table[idx % omm_count];
    let opaque = eval_software_omm_256(omm, vec3<f32>(0.34, 0.33, 0.33));
    let view_dir = normalize(vec3<f32>(0.0, 0.15, 1.0));
    let lut_idx = impostor_lut_index(view_dir, idx & 7u);
    let strip_count = max(arrayLength(&impostor_strips), 1u);
    let strip = impostor_strips[lut_idx % strip_count];
    let world_corner = flora_impostor_strip_pos(
        FloraImpostorStrip(strip.bounds),
        idx % 6u,
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0),
        1.0,
    );
    let hit = flora_impostor_parallax_trace(
        vec2<f32>(0.5, 0.5),
        view_dir,
        imp_alpha_tex,
        imp_depth_tex,
        imp_samp,
        0,
        3u,
    );
    recon_out[idx] = vec4<f32>(world_corner.x, hit.z, hit.w, select(0.0, 1.0, opaque));
}
"#
    )
}

pub struct FloraRenderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub quality: Quality,
    pub stats: RenderStats,
    pub causal_env: CausalEnvSample,
    pub dynamic_state: FloraDynamicState,
    pub gpu_pack: FloraGpuPack,
    pub last_gpu_timings: Option<GpuFrameTimings>,
    /// Fraction of impostor atlas quad area retained by pixel-tight 8-strip hulls (`0.0..=1.0`).
    pub impostor_kept_ratio: f32,
    output_format: wgpu::TextureFormat,
    pipes: Pipes,
    post_pipe: wgpu::RenderPipeline,
    post_bgl: wgpu::BindGroupLayout,
    shafts_pipe: wgpu::RenderPipeline,
    shafts_blur_h_pipe: wgpu::RenderPipeline,
    bgl0: wgpu::BindGroupLayout,
    bg1: wgpu::BindGroup,
    bg2_main: wgpu::BindGroup,
    bg2_dummy: wgpu::BindGroup,
    bg3: wgpu::BindGroup,
    views: Vec<ViewGpu>,
    trees: wgpu::Buffer,
    idx_buf: wgpu::Buffer,
    leaf_quad_idx: wgpu::Buffer,
    leaf_blade_idx: wgpu::Buffer,
    arch_is_broadleaf: Vec<bool>,
    terrain_idx: wgpu::Buffer,
    terrain_idx_count: u32,
    terrain_sh_idx: wgpu::Buffer,
    terrain_sh_idx_count: u32,
    terrain_detail_idx: wgpu::Buffer,
    flora_dyn_buf: wgpu::Buffer,
    imp_cell_strips_buf: wgpu::Buffer,
    tree_cap: usize,
    relief: crate::materials::Relief,
    args_template: wgpu::Buffer,
    archs: Vec<ArchU>,
    n_buckets: usize,
    shadow_layers: [wgpu::TextureView; 2],
    shadow_cache: Option<ShadowCacheKey>,
    timers: Option<GpuTimers>,
    capture_timers: bool,
    canopy: wgpu::Texture,
    canopy_n: u32,
    /// The same cover on the CPU, 0..1.
    canopy_cpu: Vec<f32>,
    targets: Option<Targets>,
    terrain_n: u32,
    terrain_size: f32,
    frame_index: u32,
    shared_light: crate::floor::SharedLight,
    stones: crate::stones::Stones,
    /// Moss, ferns, grass and fallen leaves around the eye.
    floor: crate::floor::Floor,
}

impl std::fmt::Debug for FloraRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FloraRenderer")
            .field("stats", &self.stats)
            .finish()
    }
}

fn m4(m: Mat4) -> [[f32; 4]; 4] {
    m.to_cols_array_2d()
}

/// Frustum planes (normal points inside) for a z in [0, 1] clip space.
fn planes(vp: Mat4) -> [[f32; 4]; 6] {
    let r = |i: usize| vp.row(i);
    let ps = [
        r(3) + r(0),
        r(3) - r(0),
        r(3) + r(1),
        r(3) - r(1),
        r(2),
        r(3) - r(2),
    ];
    ps.map(|p: Vec4| {
        let l = p.truncate().length().max(1e-9);
        (p / l).to_array()
    })
}

/// Same basis as `frame_basis` in the shader.
fn frame_basis(d: Vec3) -> (Vec3, Vec3) {
    let up = if d.y > 0.999 {
        Vec3::new(0.0, 0.0, -1.0)
    } else {
        Vec3::Y
    };
    let right = up.cross(d).normalize();
    (right, d.cross(right))
}

fn hemi_oct_decode(e: [f32; 2]) -> Vec3 {
    let p = [(e[0] + e[1]) * 0.5, (e[0] - e[1]) * 0.5];
    Vec3::new(p[0], 1.0 - p[0].abs() - p[1].abs(), p[1]).normalize()
}

/// Orthographic view onto a unit sphere from direction `d` (z 0 near the eye).
fn ortho_from(d: Vec3, centre: Vec3, half: f32, depth: f32) -> Mat4 {
    let (r, u) = frame_basis(d);
    let rows = [
        (r / half).extend(-r.dot(centre) / half),
        (u / half).extend(-u.dot(centre) / half),
        (-d / (2.0 * depth)).extend(0.5 + d.dot(centre) / (2.0 * depth)),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    ];
    Mat4::from_cols(rows[0], rows[1], rows[2], rows[3]).transpose()
}

fn storage_entry(
    binding: u32,
    vis: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex_entry_staged(
    binding: u32,
    vis: wgpu::ShaderStages,
    sample: wgpu::TextureSampleType,
    dim: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Texture {
            sample_type: sample,
            view_dimension: dim,
            multisampled: false,
        },
        count: None,
    }
}

fn tex_entry(
    binding: u32,
    sample: wgpu::TextureSampleType,
    dim: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    tex_entry_staged(binding, wgpu::ShaderStages::VERTEX_FRAGMENT, sample, dim)
}

/// Build `u32` triangle indices for a `cells × cells` quad grid sampling a `stride`-wide
/// vertex lattice at stride `step` (matching `terrain_vertex` and `detail_vertex` winding).
fn build_grid_indices(stride: u32, cells: u32, step: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity((cells * cells * 6) as usize);
    for qz in 0..cells {
        let z0 = qz * step;
        let z1 = z0 + step;
        for qx in 0..cells {
            let x0 = qx * step;
            let x1 = x0 + step;
            let i00 = z0 * stride + x0;
            let i01 = z1 * stride + x0;
            let i10 = z0 * stride + x1;
            let i11 = z1 * stride + x1;
            out.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
    out
}

#[cfg(test)]
fn reconstruct_bgl_entries() -> [wgpu::BindGroupLayoutEntry; 6] {
    let cs = wgpu::ShaderStages::COMPUTE;
    let f = wgpu::TextureSampleType::Float { filterable: true };
    let d2a = wgpu::TextureViewDimension::D2Array;
    [
        storage_entry(0, cs, true),
        storage_entry(1, cs, true),
        tex_entry_staged(2, cs, f, d2a),
        tex_entry_staged(3, cs, f, d2a),
        wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: cs,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        storage_entry(5, cs, false),
    ]
}

#[cfg(test)]
fn create_reconstruct_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entries = reconstruct_bgl_entries();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("flora omm256 reconstruct bgl"),
        entries: &entries,
    })
}

#[cfg(test)]
fn create_reconstruct_pipeline(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
) -> wgpu::ComputePipeline {
    let reconstruct_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("flora omm256 reconstruct layout"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    let reconstruct_wgsl = flora_impostor_reconstruct_wgsl();
    let reconstruct_m = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("flora omm256 reconstruct"),
        source: wgpu::ShaderSource::Wgsl(reconstruct_wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("flora omm256 reconstruct pipe"),
        layout: Some(&reconstruct_layout),
        module: &reconstruct_m,
        entry_point: Some("cs_eval_omm256_and_impostor_strip"),
        compilation_options: Default::default(),
        cache: None,
    })
}

impl FloraRenderer {
    /// Open a headless device (captures, tests).
    pub fn headless() -> Result<(wgpu::Device, wgpu::Queue), String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("adapter: {e:?}"))?;
        eprintln!("[flora] adapter: {}", adapter.get_info().name);
        Self::request_device(&adapter)
    }

    pub fn request_device(adapter: &wgpu::Adapter) -> Result<(wgpu::Device, wgpu::Queue), String> {
        let mut limits = wgpu::Limits::default();
        let al = adapter.limits();
        limits.max_buffer_size = al.max_buffer_size;
        limits.max_storage_buffer_binding_size = al.max_storage_buffer_binding_size;
        limits.max_texture_array_layers = al.max_texture_array_layers;
        let mut features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("flora"),
            required_features: features,
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(|e| format!("device: {e:?}"))
    }

    /// Upload archetypes, the forest and the terrain; bake impostors.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        models: &[TreeModel],
        forest: &Forest,
        output_format: wgpu::TextureFormat,
        quality: Quality,
    ) -> Self {
        use wgpu::util::DeviceExt;
        // ---- archetype geometry
        let mut leaves: Vec<Leaf> = Vec::new();
        let mut bark: Vec<BarkVertex> = Vec::new();
        let mut idx: Vec<u32> = Vec::new();
        let mut archs: Vec<ArchU> = Vec::new();
        let mut a = 0;
        for (si, sp) in species::ALL.iter().enumerate() {
            for v in 0..species::VARIANTS[si] {
                let m = &models[a];
                let col = |c: [f32; 3]| [c[0], c[1], c[2], 1.0];
                let flags = u32::from(sp.evergreen)
                    | (u32::from(sp.form == species::Form::Conifer) << 1)
                    | ((sp.leaf as u32) << 8)
                    | (sp.bark_pattern << 16);
                archs.push(ArchU {
                    leaf_start: leaves.len() as u32,
                    leaf_count: m.leaves.len() as u32,
                    bark_vstart: bark.len() as u32,
                    bark_istart: idx.len() as u32,
                    bark_n: m.bark_counts,
                    height: m.height,
                    radius: m.radius,
                    species: si as u32,
                    flags,
                    trunk_r: m.trunk_radius,
                    autumn_shift: (v as f32 - 1.5) * 0.06,
                    layer: a as u32,
                    pad: 0,
                    col_spring: col(sp.leaf_spring),
                    col_summer: col(sp.leaf_summer),
                    col_autumn: col(sp.leaf_autumn),
                    col_bark: col(sp.bark),
                });
                leaves.extend_from_slice(&m.leaves);
                bark.extend_from_slice(&m.bark);
                idx.extend_from_slice(&m.bark_index);
                a += 1;
            }
        }
        let n_arch = archs.len();
        let stats = RenderStats {
            archetypes: n_arch,
            leaves_total: leaves.len(),
            instances: forest.plants.len(),
        };
        eprintln!(
            "[flora] {} archetypes, {} leaves, {} bark tris uploaded",
            n_arch,
            leaves.len(),
            idx.len() / 3
        );
        let usage_s = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let arch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("archs"),
            contents: bytemuck::cast_slice(&archs),
            usage: usage_s,
        });
        let leaf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("leaves"),
            contents: bytemuck::cast_slice(&leaves),
            usage: usage_s,
        });
        let bark_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bark"),
            contents: bytemuck::cast_slice(&bark),
            usage: usage_s,
        });
        let idx_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bark idx"),
            contents: bytemuck::cast_slice(&idx),
            usage: usage_s | wgpu::BufferUsages::INDEX,
        });
        let arch_is_broadleaf: Vec<bool> = archs
            .iter()
            .map(|ar| is_broadleaf_blade(ar.flags))
            .collect();
        // Shared quad index buffer for cutout leaves, impostor strips (8 quads), and
        // SDF impostor baking of ALL archetypes (including broadleaf).
        let max_quads = archs
            .iter()
            .map(|ar| ar.leaf_count as usize)
            .max()
            .unwrap_or(0)
            .max(8);
        let mut quad_indices: Vec<u32> = Vec::with_capacity(max_quads * 6);
        for i in 0..max_quads as u32 {
            let base = 4 * i;
            quad_indices.extend_from_slice(&[base, base + 1, base + 2, base + 1, base + 3, base + 2]);
        }
        let leaf_quad_idx = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("leaf quad idx"),
            contents: bytemuck::cast_slice(&quad_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        // Shared 9-vertex / 8-triangle blade index buffer for opaque broadleaf rendering.
        let max_blades = archs
            .iter()
            .enumerate()
            .filter(|(ai, _)| arch_is_broadleaf[*ai])
            .map(|(_, ar)| ar.leaf_count as usize)
            .max()
            .unwrap_or(0)
            .max(1);
        let mut blade_indices: Vec<u32> = Vec::with_capacity(max_blades * 24);
        for i in 0..max_blades as u32 {
            let base = 9 * i;
            blade_indices.extend_from_slice(&[
                base,
                base + 1,
                base + 3,
                base + 3,
                base + 1,
                base + 4,
                base + 4,
                base + 1,
                base + 5,
                base + 5,
                base + 1,
                base + 2,
                base,
                base + 6,
                base + 1,
                base + 6,
                base + 7,
                base + 1,
                base + 7,
                base + 8,
                base + 1,
                base + 8,
                base + 2,
                base + 1,
            ]);
        }
        let leaf_blade_idx = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("leaf blade idx"),
            contents: bytemuck::cast_slice(&blade_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let species_card_omm = bake_all_species_card_omm();
        let omm_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("leaf omms"),
            contents: bytemuck::cast_slice(&species_card_omm),
            usage: usage_s,
        });
        let gpu_pack = FloraGpuPack {
            species_card_omm,
            ..FloraGpuPack::default()
        };
        let imp_cell_strips_count = (n_arch.max(1) as u64) * 64 * 8;
        let imp_cell_strips_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("impostor cell strips"),
            size: imp_cell_strips_count * std::mem::size_of::<[f32; 4]>() as u64,
            usage: usage_s,
            mapped_at_creation: false,
        });
        let dynamic_state = FloraDynamicState::from_species_and_env(
            &species::SPRUCE,
            &crate::env::Env::default(),
            1,
        );
        let causal_env = CausalEnvSample::default();
        let flora_dyn_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flora dyn"),
            contents: bytemuck::bytes_of(&dynamic_state),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        // trees: capacity + 1 slot for the bake instance
        let tree_cap = forest.max_plants();
        let trees = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trees"),
            size: ((tree_cap + 1) * std::mem::size_of::<Instance>()) as u64,
            usage: usage_s,
            mapped_at_creation: false,
        });

        // ---- buckets: visible-list ranges per (archetype, level)
        let mut per_arch = vec![0usize; n_arch];
        for p in &forest.plants {
            per_arch[p.arch as usize] += 1;
            if p.arch != p.grown {
                per_arch[p.grown as usize] += 1;
            }
        }
        let mut buckets: Vec<[u32; 2]> = Vec::new();
        let mut base = 0u32;
        let mut template: Vec<u32> = Vec::new();
        for (ai, ar) in archs.iter().enumerate() {
            let cap_all = (per_arch[ai] as f32 * 1.6) as u32 + 256;
            let caps = [
                cap_all.min(2000),
                cap_all.min(5000),
                cap_all.min(12000),
                cap_all.min(25000),
                cap_all.min(50000),
                cap_all.min(80000),
                cap_all.min(60000),
                cap_all,
            ];
            for (k, cap) in caps.iter().enumerate() {
                buckets.push([base, *cap]);
                base += cap;
                if k < LEAF_LEVELS {
                    let bk = BARK_FOR_LEAF[k];
                    let leaf_n =
                        ((ar.leaf_count as f32 * LEAF_CAP_6[k]).ceil() as u32).min(ar.leaf_count);
                    let leaf_idx_n = if arch_is_broadleaf[ai] {
                        leaf_n * 24
                    } else {
                        leaf_n * 6
                    };
                    // 0..5: bark DrawIndexedIndirectArgs [index_count, instance_count, first_index, base_vertex, first_instance]
                    // 5: pad
                    // 6..11: leaf DrawIndexedIndirectArgs [index_count, instance_count, first_index, base_vertex, first_instance]
                    // 11: pad
                    template.extend_from_slice(&[
                        ar.bark_n[bk],
                        0,
                        ar.bark_istart,
                        ar.bark_vstart,
                        0,
                        0,
                        leaf_idx_n,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ]);
                } else {
                    // 8 tight horizontal ImpostorSilhouetteStrip quads x 6 indices
                    template.extend_from_slice(&[0, 0, 0, 0, 0, 0, 48, 0, 0, 0, 0, 0]);
                }
            }
        }
        let n_buckets = buckets.len();
        let vis_total = base as u64;
        let bucket_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("buckets"),
            contents: bytemuck::cast_slice(&buckets),
            usage: usage_s,
        });
        let args_template = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("args template"),
            contents: bytemuck::cast_slice(&template),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        // draw info: one per bucket, then 3 particle kinds, then the bake entry
        let mut draws = vec![0u8; ((n_buckets + 4) as u64 * DRAW_STRIDE) as usize];
        for (b, bk) in buckets.iter().enumerate() {
            let e = [bk[0], (b / NB) as u32, (b % NB) as u32, 0u32];
            draws[b * DRAW_STRIDE as usize..b * DRAW_STRIDE as usize + 16]
                .copy_from_slice(bytemuck::cast_slice(&e));
        }
        for k in 0..3u32 {
            let o = (n_buckets + k as usize) * DRAW_STRIDE as usize;
            draws[o..o + 16].copy_from_slice(bytemuck::cast_slice(&[0u32, 0, 0, k]));
        }
        let draw_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("draws"),
            contents: &draws,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        // ---- terrain height, indexed grid meshes + canopy cover
        let tn = forest.terrain.n as u32;
        let quads = tn - 1;
        // Keep exact 4 m grid on main terrain so ±32 m detail edges stitch water-tight while
        // indexed drawing still delivers ~5-6x post-transform vertex cache reuse; decimate sh1.
        let main_step = 1;
        let sh_step = if quads >= 1024 && quads % 4 == 0 {
            4
        } else if quads >= 512 && quads % 2 == 0 {
            2
        } else {
            1
        };
        let terrain_indices = build_grid_indices(tn, quads / main_step, main_step);
        let terrain_idx_count = terrain_indices.len() as u32;
        let terrain_idx = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain idx"),
            contents: bytemuck::cast_slice(&terrain_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let terrain_sh_indices = build_grid_indices(tn, quads / sh_step, sh_step);
        let terrain_sh_idx_count = terrain_sh_indices.len() as u32;
        let terrain_sh_idx = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain shadow idx"),
            contents: bytemuck::cast_slice(&terrain_sh_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let terrain_detail_indices = build_grid_indices(DETAIL_N + 1, DETAIL_N, 1);
        let terrain_detail_idx = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain detail idx"),
            contents: bytemuck::cast_slice(&terrain_detail_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let height_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("height"),
                size: wgpu::Extent3d {
                    width: tn,
                    height: tn,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&forest.terrain.h),
        );
        let canopy_n = 1024;
        let canopy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("canopy"),
            size: wgpu::Extent3d {
                width: canopy_n,
                height: canopy_n,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        // ---- impostor atlases
        let imp_tex = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: IMP_SIZE,
                    height: IMP_SIZE,
                    depth_or_array_layers: n_arch as u32,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: IMP,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let imps = [
            imp_tex("imp leaf a"),
            imp_tex("imp leaf b"),
            imp_tex("imp bark a"),
            imp_tex("imp bark b"),
        ];
        let arr = |t: &wgpu::Texture| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        let lin = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // ---- shadows
        let shadow = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow"),
            size: wgpu::Extent3d {
                width: SHADOW_SIZE,
                height: SHADOW_SIZE,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let shadow_layers = [0, 1].map(|l| {
            shadow.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: l,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
        let dummy_shadow = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dummy shadow"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let cmp = device.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // ---- layouts
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flora g0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vf | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<FrameU>() as u64
                        ),
                    },
                    count: None,
                },
                storage_entry(1, vf, true),
                storage_entry(2, wgpu::ShaderStages::VERTEX, true),
            ],
        });
        let f = wgpu::TextureSampleType::Float { filterable: true };
        let fnf = wgpu::TextureSampleType::Float { filterable: false };
        let d2 = wgpu::TextureViewDimension::D2;
        let d2a = wgpu::TextureViewDimension::D2Array;
        let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flora g1"),
            entries: &[
                storage_entry(0, vf, true),
                storage_entry(1, vf, true),
                storage_entry(2, wgpu::ShaderStages::VERTEX, true),
                storage_entry(3, wgpu::ShaderStages::VERTEX, true),
                tex_entry(5, fnf, d2),
                tex_entry(6, f, d2),
                tex_entry(7, f, d2a),
                tex_entry(8, f, d2a),
                tex_entry(9, f, d2a),
                tex_entry(10, f, d2a),
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: vf,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage_entry(12, wgpu::ShaderStages::FRAGMENT, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 13,
                    visibility: vf,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<FloraDynamicState>() as u64,
                        ),
                    },
                    count: None,
                },
                tex_entry(14, f, d2a),
                wgpu::BindGroupLayoutEntry {
                    binding: 15,
                    visibility: vf,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage_entry(16, wgpu::ShaderStages::VERTEX, true),
            ],
        });
        let bgl2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flora g2"),
            entries: &[
                tex_entry(0, wgpu::TextureSampleType::Depth, d2a),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: vf,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let bgl3 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flora g3"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: vf,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            }],
        });
        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flora cull"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<FrameU>() as u64
                        ),
                    },
                    count: None,
                },
                storage_entry(1, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(4, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(5, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(6, wgpu::ShaderStages::COMPUTE, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<FloraDynamicState>() as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });
        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flora post"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<FrameU>() as u64
                        ),
                    },
                    count: None,
                },
                tex_entry(1, fnf, d2),
                tex_entry(2, fnf, d2),
                tex_entry(3, fnf, d2),
            ],
        });

        let (scans, relief) = crate::materials::upload(&device, &queue);
        let scans_view = scans.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(d2a),
            ..Default::default()
        });
        let tile = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("flora scans"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let height_view = height_tex.create_view(&Default::default());
        let canopy_view = canopy.create_view(&Default::default());
        let mk_bg1 = |iv: [&wgpu::TextureView; 4]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("flora g1"),
                layout: &bgl1,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: arch_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: trees.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: leaf_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: bark_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&height_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&canopy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(iv[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(iv[1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(iv[2]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(iv[3]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::Sampler(&lin),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: omm_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: flora_dyn_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(&scans_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: wgpu::BindingResource::Sampler(&tile),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: imp_cell_strips_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let imp_views = [arr(&imps[0]), arr(&imps[1]), arr(&imps[2]), arr(&imps[3])];
        let bg1 = mk_bg1([&imp_views[0], &imp_views[1], &imp_views[2], &imp_views[3]]);
        let dummy_imp = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dummy imp"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IMP,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dv = arr(&dummy_imp);
        let bg1_bake = mk_bg1([&dv, &dv, &dv, &dv]);
        let shadow_arr = shadow.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(d2a),
            ..Default::default()
        });
        let mk_bg2 = |view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("flora g2"),
                layout: &bgl2,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&cmp),
                    },
                ],
            })
        };
        let bg2_main = mk_bg2(&shadow_arr);
        let bg2_dummy = mk_bg2(&dummy_shadow.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(d2a),
            ..Default::default()
        }));
        let bg3 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flora g3"),
            layout: &bgl3,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &draw_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(16),
                }),
            }],
        });

        // ---- views: 0 camera, 1 near shadow, 2 far shadow
        fn frame_binding(buf: &wgpu::Buffer) -> wgpu::BindingResource<'_> {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: buf,
                offset: 0,
                size: wgpu::BufferSize::new(std::mem::size_of::<FrameU>() as u64),
            })
        }
        let views: Vec<ViewGpu> = (0..3)
            .map(|k| {
                let frame = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frame"),
                    size: FRAME_STRIDE,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let vis = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vis"),
                    size: vis_total.max(1) * 8,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let vis_wind = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vis wind"),
                    size: vis_total.max(1) * 16,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let args = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("args"),
                    size: (n_buckets * ARGS_STRIDE) as u64,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(if k == 0 { "cull main" } else { "cull shadow" }),
                    layout: &cull_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: frame_binding(&frame),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: trees.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: arch_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: bucket_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: vis.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: args.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: vis_wind.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: flora_dyn_buf.as_entire_binding(),
                        },
                    ],
                });
                let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("flora g0"),
                    layout: &bgl0,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: frame_binding(&frame),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: vis.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: vis_wind.as_entire_binding(),
                        },
                    ],
                });
                ViewGpu {
                    frame,
                    _vis: vis,
                    _vis_wind: vis_wind,
                    args,
                    cull_bg,
                    bg0,
                }
            })
            .collect();

        // ---- shaders and pipelines
        let common = common_wgsl();
        let module = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(format!("{common}\n{src}").into()),
            })
        };
        let draw_m = module("flora draw", concat!(include_str!("shaders/draw.wgsl"), "\n", include_str!("shaders/light.wgsl")));
        let cull_m = module("flora cull", include_str!("shaders/cull.wgsl"));
        let post_m = module("flora post", include_str!("shaders/post.wgsl"));
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flora"),
            bind_group_layouts: &[Some(&bgl0), Some(&bgl1), Some(&bgl2), Some(&bgl3)],
            immediate_size: 0,
        });
        let cull_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flora cull"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let post_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flora post"),
            bind_group_layouts: &[Some(&post_bgl), Some(&bgl2)],
            immediate_size: 0,
        });
        let samples = quality.msaa.max(1);

        #[derive(Clone, Copy, PartialEq)]
        enum Kind {
            Main,
            Shadow,
            Bake,
        }
        let mk = |label: &str,
                  vs: &str,
                  fs: Option<&str>,
                  kind: Kind,
                  cull: Option<wgpu::Face>,
                  a2c: bool,
                  blend: bool| {
            let hdr_target = [
                Some(wgpu::ColorTargetState {
                    format: HDR,
                    blend: blend.then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: HDR,
                    blend: None,
                    write_mask: if blend {
                        wgpu::ColorWrites::empty()
                    } else {
                        wgpu::ColorWrites::ALL
                    },
                }),
            ];
            let bake_target = [
                Some(wgpu::ColorTargetState {
                    format: IMP,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: IMP,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ];
            let targets: &[Option<wgpu::ColorTargetState>] = match kind {
                Kind::Main => &hdr_target,
                Kind::Shadow => &[],
                Kind::Bake => &bake_target,
            };
            let depth = match kind {
                Kind::Main => wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(!blend),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                },
                Kind::Shadow => wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 2,
                        slope_scale: 2.0,
                        clamp: 0.0,
                    },
                },
                Kind::Bake => wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                },
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &draw_m,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: fs.map(|fs| wgpu::FragmentState {
                    module: &draw_m,
                    entry_point: Some(fs),
                    targets,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(depth),
                multisample: wgpu::MultisampleState {
                    count: if kind == Kind::Main { samples } else { 1 },
                    mask: !0,
                    alpha_to_coverage_enabled: a2c && samples > 1 && kind == Kind::Main,
                },
                multiview_mask: None,
                cache: None,
            })
        };
        let back = Some(wgpu::Face::Back);
        let pipes = Pipes {
            leaf: mk(
                "leaf",
                "vs_leaf",
                Some("fs_leaf"),
                Kind::Main,
                None,
                true,
                false,
            ),
            leaf_opaque: mk(
                "leaf opaque",
                "vs_leaf_opaque",
                Some("fs_leaf_opaque"),
                Kind::Main,
                None,
                false,
                false,
            ),
            leaf_opaque_fade: mk(
                "leaf opaque fade",
                "vs_leaf_opaque",
                Some("fs_leaf_opaque_fade"),
                Kind::Main,
                None,
                false,
                false,
            ),
            bark: mk(
                "bark",
                "vs_bark",
                Some("fs_bark"),
                Kind::Main,
                back,
                false,
                false,
            ),
            bark_opaque: mk(
                "bark opaque",
                "vs_bark",
                Some("fs_bark_opaque"),
                Kind::Main,
                back,
                false,
                false,
            ),
            imp: mk(
                "impostor",
                "vs_imp",
                Some("fs_imp"),
                Kind::Main,
                None,
                false,
                false,
            ),
            imp_far: mk(
                "impostor far",
                "vs_imp",
                Some("fs_imp_far"),
                Kind::Main,
                None,
                false,
                false,
            ),
            terrain: mk(
                "terrain",
                "vs_terrain",
                Some("fs_terrain_coarse"),
                Kind::Main,
                None,
                false,
                false,
            ),
            terrain_detail: mk(
                "terrain detail",
                "vs_terrain_detail",
                Some("fs_terrain"),
                Kind::Main,
                None,
                false,
                false,
            ),
            sky: {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("sky"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &draw_m,
                        entry_point: Some("vs_sky"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &draw_m,
                        entry_point: Some("fs_sky"),
                        targets: &[
                            Some(wgpu::ColorTargetState {
                                format: HDR,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            Some(wgpu::ColorTargetState {
                                format: HDR,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                        ],
                        compilation_options: Default::default(),
                    }),
                    primitive: Default::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: samples,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    multiview_mask: None,
                    cache: None,
                })
            },
            particles: mk(
                "particles",
                "vs_particle",
                Some("fs_particle"),
                Kind::Main,
                None,
                false,
                true,
            ),
            leaf_shadow: mk(
                "leaf shadow",
                "vs_leaf",
                Some("fs_leaf_shadow"),
                Kind::Shadow,
                None,
                false,
                false,
            ),
            leaf_shadow_opaque: mk(
                "leaf shadow opaque",
                "vs_leaf_opaque",
                None,
                Kind::Shadow,
                None,
                false,
                false,
            ),
            bark_shadow: mk(
                "bark shadow",
                "vs_bark",
                None,
                Kind::Shadow,
                back,
                false,
                false,
            ),
            imp_shadow: mk(
                "imp shadow",
                "vs_imp",
                Some("fs_imp_shadow"),
                Kind::Shadow,
                None,
                false,
                false,
            ),
            terrain_shadow: mk(
                "terrain shadow",
                "vs_terrain_shadow",
                None,
                Kind::Shadow,
                None,
                false,
                false,
            ),
            leaf_bake: mk(
                "leaf bake",
                "vs_leaf",
                Some("fs_leaf_bake"),
                Kind::Bake,
                None,
                false,
                false,
            ),
            bark_bake: mk(
                "bark bake",
                "vs_bark",
                Some("fs_bark_bake"),
                Kind::Bake,
                back,
                false,
                false,
            ),
            cull: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cull"),
                layout: Some(&cull_layout),
                module: &cull_m,
                entry_point: Some("cull"),
                compilation_options: Default::default(),
                cache: None,
            }),
            finalize: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("finalize"),
                layout: Some(&cull_layout),
                module: &cull_m,
                entry_point: Some("finalize"),
                compilation_options: Default::default(),
                cache: None,
            }),
        };
        let mk_post = |entry: &str, format: wgpu::TextureFormat| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry),
            layout: Some(&post_layout),
            vertex: wgpu::VertexState {
                module: &post_m,
                entry_point: Some("vs_post"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_m,
                entry_point: Some(entry),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let post_pipe = mk_post("fs_post", output_format);
        let shafts_pipe = mk_post("fs_shafts", SHAFTS);
        let shafts_blur_h_pipe = mk_post("fs_shafts_blur_h", SHAFTS);

        let shared_light = crate::floor::SharedLight::new(
            &device,
            &[HDR, HDR],
            samples,
            &crate::floor::LightViews {
                frame: &views[0].frame,
                frame_size: std::mem::size_of::<FrameU>() as u64,
                canopy: &canopy_view,
                canopy_sampler: &lin,
                shadow: &shadow_arr,
                shadow_sampler: &cmp,
            },
        );
        let t0 = std::time::Instant::now();
        let shapes = crate::stones::Shapes::quarry();
        eprintln!("[flora] rocks quarried in {:.1?}", t0.elapsed());
        let stones = crate::stones::Stones::new(&device, &shapes, &forest.rocks, &shared_light)
            .expect("the rocks' shaders and pipelines");
        let floor = crate::floor::Floor::new(&device, &queue, &shared_light, shapes.perches)
            .expect("the floor's shaders and pipelines");

        let timers = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| {
                let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("flora gpu timers"),
                    ty: wgpu::QueryType::Timestamp,
                    count: TS_COUNT,
                });
                let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("flora timer resolve"),
                    size: TS_BUF_BYTES,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("flora timer read"),
                    size: TS_BUF_BYTES,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                GpuTimers {
                    query_set,
                    resolve_buf,
                    read_buf,
                    period_ns: queue.get_timestamp_period(),
                    shafts_ran: false,
                    shadow0_ran: false,
                    shadow1_ran: false,
                }
            });

        let mut r = Self {
            device,
            queue,
            quality,
            stats,
            causal_env,
            dynamic_state,
            gpu_pack,
            last_gpu_timings: None,
            impostor_kept_ratio: 1.0,
            output_format,
            pipes,
            post_pipe,
            shafts_pipe,
            shafts_blur_h_pipe,
            post_bgl,
            bgl0,
            bg1,
            bg2_main,
            bg2_dummy,
            bg3,
            views,
            trees,
            idx_buf,
            leaf_quad_idx,
            leaf_blade_idx,
            arch_is_broadleaf,
            terrain_idx,
            terrain_idx_count,
            terrain_sh_idx,
            terrain_sh_idx_count,
            terrain_detail_idx,
            flora_dyn_buf,
            imp_cell_strips_buf,
            tree_cap,
            relief,
            args_template,
            archs,
            n_buckets,
            shadow_layers,
            shadow_cache: None,
            timers,
            capture_timers: false,
            canopy,
            canopy_n,
            canopy_cpu: Vec::new(),
            targets: None,
            terrain_n: tn,
            terrain_size: forest.terrain.size,
            frame_index: 0,
            shared_light,
            stones,
            floor,
        };
        r.upload_forest(forest);
        let t0 = std::time::Instant::now();
        r.bake_impostors(&imps, &bg1_bake);
        r.impostor_kept_ratio = r.bake_impostor_strips_gpu(&imps);
        eprintln!(
            "[flora] impostors baked in {:.1?} ({:.1}% strip area kept, {:.1}% empty sky culled)",
            t0.elapsed(),
            r.impostor_kept_ratio * 100.0,
            (1.0 - r.impostor_kept_ratio) * 100.0
        );
        r
    }

    /// Re-upload plant instances and the canopy cover map.
    pub fn upload_forest(&mut self, forest: &Forest) {
        self.shadow_cache = None;
        let mut inst = forest.instances();
        inst.truncate(self.tree_cap);
        self.queue
            .write_buffer(&self.trees, 0, bytemuck::cast_slice(&inst));
        // canopy cover
        let n = self.canopy_n as usize;
        let mut cover = vec![0.0f32; n * n];
        let cell = forest.terrain.size / n as f32;
        for p in &forest.plants {
            if !matches!(p.life, crate::world::Life::Growing)
                || p.species as usize >= species::FIRST_UNDERSTORY
            {
                continue;
            }
            let a = &forest.archs[p.arch as usize];
            let r = a.crown_radius * forest.scale_of(p);
            let cx = (p.pos.x + forest.terrain.size * 0.5) / cell;
            let cz = (p.pos.z + forest.terrain.size * 0.5) / cell;
            let rc = r / cell;
            let (x0, x1) = (
                (cx - rc).floor().max(0.0) as usize,
                ((cx + rc).ceil() as usize).min(n - 1),
            );
            let (z0, z1) = (
                (cz - rc).floor().max(0.0) as usize,
                ((cz + rc).ceil() as usize).min(n - 1),
            );
            for z in z0..=z1 {
                for x in x0..=x1 {
                    let d = ((x as f32 + 0.5 - cx).powi(2) + (z as f32 + 0.5 - cz).powi(2)).sqrt()
                        / rc.max(0.01);
                    if d < 1.0 {
                        cover[z * n + x] += (1.0 - d * d) * 0.6;
                    }
                }
            }
        }
        for c in &mut cover {
            *c = c.min(1.0);
        }
        let bytes: Vec<u8> = cover.iter().map(|c| (c.min(1.0) * 255.0) as u8).collect();
        self.queue.write_texture(
            self.canopy.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.canopy_n),
                rows_per_image: Some(self.canopy_n),
            },
            wgpu::Extent3d {
                width: self.canopy_n,
                height: self.canopy_n,
                depth_or_array_layers: 1,
            },
        );
        self.floor.set_forest(forest, &cover, n);
        self.canopy_cpu = cover;
    }

    /// How closed the canopy is around a place, 0 in the open to 1 in dense forest.
    fn canopy_near(&self, p: Vec3) -> f32 {
        let n = self.canopy_n as i32;
        let cell = self.terrain_size / self.canopy_n as f32;
        let at = |v: f32| ((v + self.terrain_size * 0.5) / cell) as i32;
        let (cx, cz) = (at(p.x), at(p.z));
        let reach = (24.0 / cell).ceil() as i32;
        let (mut sum, mut count) = (0.0, 0.0);
        for z in (cz - reach).max(0)..=(cz + reach).min(n - 1) {
            for x in (cx - reach).max(0)..=(cx + reach).min(n - 1) {
                sum += self.canopy_cpu[(z * n + x) as usize];
                count += 1.0;
            }
        }
        (sum / f32::max(count, 1.0) * 2.0).min(1.0)
    }

    /// Update the CausalField environmental sample driving drought/wet/burn/char/snow shader responses.
    pub fn set_causal_env(&mut self, causal_env: CausalEnvSample) {
        self.shadow_cache = None;
        self.causal_env = causal_env;
    }

    /// Update the Koopman + `GPU_INSTANCE_LEANS` dynamic wind & TAA jitter guard state.
    pub fn set_dynamic_state(&mut self, dynamic_state: FloraDynamicState) {
        self.shadow_cache = None;
        self.dynamic_state = dynamic_state;
        self.queue.write_buffer(
            &self.flora_dyn_buf,
            0,
            bytemuck::bytes_of(&self.dynamic_state),
        );
    }

    /// Lazily bake the full splat/KAN/OMM256/impostor-outline GPU data pack on demand.
    pub fn bake_full_gpu_pack(&mut self, models: &[TreeModel], forest: &Forest) {
        self.gpu_pack = FloraGpuPack::bake(models, forest, 32, 64.0);
    }

    /// Lookup tight `8`-strip impostor silhouette bounds for `arch_idx` along `view_dir`.
    #[must_use]
    pub fn impostor_outline_strips(
        &self,
        arch_idx: usize,
        view_dir: Vec3,
    ) -> [ImpostorSilhouetteStrip; crate::splat::IMPOSTOR_OUTLINE_STRIPS] {
        self.gpu_pack.impostor_strips(arch_idx, view_dir)
    }

    /// Run CPU reference iterative depth-parallax reconstruction matching `WGSL_FLORA_IMPOSTOR_STRIP_RECONSTRUCT`.
    #[must_use]
    pub fn reconstruct_impostor_parallax<F: Fn([f32; 2]) -> (f32, f32)>(
        uv: [f32; 2],
        view_local: Vec3,
        steps: u32,
        sampler: F,
    ) -> Option<ImpostorParallaxHit> {
        reconstruct_impostor_parallax_cpu(uv, view_local, steps, sampler)
    }

    fn base_frame(&self, light: &Light) -> FrameU {
        let causal_sample = CausalEnvSample {
            wetness: light.weather[1],
            snow_load: light.season[3],
            ..self.causal_env
        };
        let cr = FloraCausalResponse::from_causal_sample(&causal_sample, false);
        let cr_eg = FloraCausalResponse::from_causal_sample(&causal_sample, true);
        FrameU {
            view_proj: m4(Mat4::IDENTITY),
            inv_view_proj: m4(Mat4::IDENTITY),
            shadow0: m4(Mat4::IDENTITY),
            shadow1: m4(Mat4::IDENTITY),
            cam_pos: [0.0; 4],
            lod_pos: [0.0; 4],
            sun_dir: light.sun_dir.extend(light.sun_intensity).to_array(),
            sun_col: light.sun_col.extend(1.0).to_array(),
            sky_col: light.sky_col.extend(light.cloudiness).to_array(),
            horizon_col: light.horizon_col.extend(light.exposure).to_array(),
            fog: light.fog_col.extend(light.fog_density).to_array(),
            wind: light.wind,
            gusts: light.gusts,
            haze: [light.haze, 0.0, 1.0 / 14.0, 90.0],
            season: light.season,
            weather: light.weather,
            lod: [
                self.quality.leaf_density,
                self.quality.imp_lo_px,
                self.quality.imp_hi_px,
                self.quality.cull_px,
            ],
            mode: [0, u32::from(self.quality.msaa > 1), 0, self.frame_index],
            planes: [[0.0, 0.0, 0.0, 1e9]; 6],
            screen: [1.0; 4],
            terrain: [
                self.terrain_size,
                self.terrain_n as f32,
                self.terrain_size / (self.terrain_n - 1) as f32,
                light.litter,
            ],
            shadow_dir: [0.0, 1.0, 0.0, 0.0],
            causal: [
                self.causal_env.moisture,
                self.causal_env.temperature_c,
                self.causal_env.burn_severity,
                self.causal_env.char_severity,
            ],
            relief: self.relief,
            causal_a: [
                cr.leaf_retention,
                cr.chlorophyll_browning,
                cr.porosity_darken,
                cr.char_blackening,
            ],
            causal_b: [
                cr.wet_sheen,
                cr.snow_bend,
                cr.ember_glow,
                cr_eg.chlorophyll_browning,
            ],
        }
    }

    fn bake_impostors(&mut self, imps: &[wgpu::Texture; 4], bg1: &wgpu::BindGroup) {
        let light = crate::env::Env::default().light();
        // 64 frames, one per view direction, each a dynamic-offset slice
        let frames_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake frames"),
            size: FRAME_STRIDE * u64::from(IMP_GRID * IMP_GRID),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut data = vec![0u8; (FRAME_STRIDE * u64::from(IMP_GRID * IMP_GRID)) as usize];
        for gy in 0..IMP_GRID {
            for gx in 0..IMP_GRID {
                let e = [
                    gx as f32 / (IMP_GRID - 1) as f32 * 2.0 - 1.0,
                    gy as f32 / (IMP_GRID - 1) as f32 * 2.0 - 1.0,
                ];
                let d = hemi_oct_decode(e);
                let mut fu = self.base_frame(&light);
                fu.view_proj = m4(ortho_from(d, Vec3::ZERO, 1.0, 1.0));
                fu.mode = [2, 0, 0, 0];
                fu.wind = [1.0, 0.0, 0.0, 0.0];
                fu.shadow_dir = d.extend(0.0).to_array();
                fu.cam_pos = (d * 10.0).extend(0.0).to_array();
                let o = ((gy * IMP_GRID + gx) as u64 * FRAME_STRIDE) as usize;
                data[o..o + std::mem::size_of::<FrameU>()].copy_from_slice(bytemuck::bytes_of(&fu));
            }
        }
        self.queue.write_buffer(&frames_buf, 0, &data);
        // the bake tree sits in the last instance slot; its visible list has one entry
        let bake_slot = self.tree_cap as u32;
        let vis = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake vis"),
            size: 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vis_wind = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake vis wind"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&vis_wind, 0, bytemuck::cast_slice(&[0.0f32; 4]));
        let bg0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bake g0"),
            layout: &self.bgl0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &frames_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<FrameU>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: vis.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vis_wind.as_entire_binding(),
                },
            ],
        });
        let depth = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bake depth"),
            size: wgpu::Extent3d {
                width: IMP_SIZE,
                height: IMP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_v = depth.create_view(&Default::default());
        let bake_draw = ((self.n_buckets + 3) as u64 * DRAW_STRIDE) as u32;
        for (a, ar) in self.archs.clone().iter().enumerate() {
            let r = ar.radius;
            let inst = Instance {
                pos: [0.0, -ar.height * 0.5 / r, 0.0],
                yaw: 0.0,
                scale: 1.0 / r,
                arch: a as u32,
                fall: 0.0,
                fall_dir: 0.0,
                leaf_mul: 1.0,
                hue: 0.5,
                state: 1,
                decay: 0.0,
            };
            self.queue.write_buffer(
                &self.trees,
                (self.tree_cap * std::mem::size_of::<Instance>()) as u64,
                bytemuck::bytes_of(&inst),
            );
            // Boost conifer impostor bake density (0.50 vs 0.30) so distant evergreens keep full needle crowns.
            let bake_frac = if (ar.flags & 2) != 0 { 0.50f32 } else { 0.30f32 };
            let packed = 65535u32 | (((bake_frac * 65535.0) as u32) << 16);
            self.queue
                .write_buffer(&vis, 0, bytemuck::cast_slice(&[bake_slot, packed]));
            let layer = |t: &wgpu::Texture| {
                t.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: a as u32,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            };
            let (la, lb, ba, bb) = (
                layer(&imps[0]),
                layer(&imps[1]),
                layer(&imps[2]),
                layer(&imps[3]),
            );
            let mut enc = self.device.create_command_encoder(&Default::default());
            let clear = wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            };
            let leaf_n = ((ar.leaf_count as f32 * bake_frac).ceil() as u32).min(ar.leaf_count);
            for (pass, (ta, tb)) in [(&ba, &bb), (&la, &lb)].into_iter().enumerate() {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bake"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: ta,
                            depth_slice: None,
                            resolve_target: None,
                            ops: clear,
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: tb,
                            depth_slice: None,
                            resolve_target: None,
                            ops: clear,
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_v,
                        depth_ops: Some(wgpu::Operations {
                            load: if pass == 0 {
                                wgpu::LoadOp::Clear(1.0)
                            } else {
                                wgpu::LoadOp::Load
                            },
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                rp.set_bind_group(1, bg1, &[]);
                rp.set_bind_group(2, &self.bg2_dummy, &[]);
                rp.set_bind_group(3, &self.bg3, &[bake_draw]);
                if pass == 0 {
                    rp.set_pipeline(&self.pipes.bark_bake);
                    rp.set_index_buffer(self.idx_buf.slice(..), wgpu::IndexFormat::Uint32);
                } else {
                    rp.set_pipeline(&self.pipes.leaf_bake);
                    rp.set_index_buffer(self.leaf_quad_idx.slice(..), wgpu::IndexFormat::Uint32);
                }
                for f in 0..IMP_GRID * IMP_GRID {
                    let (gx, gy) = (f % IMP_GRID, f / IMP_GRID);
                    rp.set_viewport(
                        (gx * IMP_CELL) as f32,
                        (gy * IMP_CELL) as f32,
                        IMP_CELL as f32,
                        IMP_CELL as f32,
                        0.0,
                        1.0,
                    );
                    rp.set_scissor_rect(gx * IMP_CELL, gy * IMP_CELL, IMP_CELL, IMP_CELL);
                    rp.set_bind_group(0, &bg0, &[(u64::from(f) * FRAME_STRIDE) as u32]);
                    if pass == 0 {
                        if ar.bark_n[0] > 0 {
                            rp.draw_indexed(
                                ar.bark_istart..ar.bark_istart + ar.bark_n[0],
                                ar.bark_vstart as i32,
                                0..1,
                            );
                        }
                    } else {
                        rp.draw_indexed(0..leaf_n * 6, 0, 0..1);
                    }
                }
            }
            self.queue.submit([enc.finish()]);
        }
        if let Ok(dir) = std::env::var("FLORA_DUMP_IMP") {
            for (k, name) in ["leaf_a", "leaf_b", "bark_a", "bark_b"].iter().enumerate() {
                let img = self.read_layer(&imps[k], 0);
                let _ = img.save(format!("{dir}/imp_{name}.png"));
            }
        }
        // park the bake slot
        self.queue.write_buffer(
            &self.trees,
            (self.tree_cap * std::mem::size_of::<Instance>()) as u64,
            bytemuck::bytes_of(&Instance::default()),
        );
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
    }

    /// Compute exact pixel-tight 8-strip horizontal silhouette bounds directly from the
    /// rendered 8x8 hemi-octahedral impostor atlas on GPU (`cs_bake_impostor_strips`).
    /// Returns the fraction of full-quad impostor area kept (`0.0..=1.0`).
    fn bake_impostor_strips_gpu(&self, imps: &[wgpu::Texture; 4]) -> f32 {
        let cs = wgpu::ShaderStages::COMPUTE;
        let f_unfilt = wgpu::TextureSampleType::Float { filterable: false };
        let d2a = wgpu::TextureViewDimension::D2Array;
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("flora strip bake bgl"),
                entries: &[
                    tex_entry_staged(0, cs, f_unfilt, d2a),
                    tex_entry_staged(1, cs, f_unfilt, d2a),
                    storage_entry(2, cs, false),
                    storage_entry(3, cs, false),
                ],
            });
        let stats_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flora strip stats"),
            size: 8,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let read_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flora strip stats read"),
            size: 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let v_leaf = imps[0].create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(d2a),
            ..Default::default()
        });
        let v_bark = imps[2].create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(d2a),
            ..Default::default()
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flora strip bake bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&v_leaf),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&v_bark),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.imp_cell_strips_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: stats_buf.as_entire_binding(),
                },
            ],
        });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("flora strip bake layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("flora strip bake shader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("shaders/impostor_strip_bake.wgsl").into(),
                ),
            });
        let pipe = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("flora strip bake pipe"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("cs_bake_impostor_strips"),
                compilation_options: Default::default(),
                cache: None,
            });
        self.queue
            .write_buffer(&stats_buf, 0, bytemuck::cast_slice(&[0u32; 2]));
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bake impostor strips"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&pipe);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(1, 1, self.archs.len().max(1) as u32);
        }
        enc.copy_buffer_to_buffer(&stats_buf, 0, &read_buf, 0, 8);
        self.queue.submit([enc.finish()]);
        let slice = read_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let data = slice.get_mapped_range().expect("strip stats map");
        let vals: &[u32] = bytemuck::cast_slice(&data);
        let kept = vals[0] as f32;
        let total = vals[1].max(1) as f32;
        drop(data);
        read_buf.unmap();
        (kept / total).clamp(0.0, 1.0)
    }

    fn read_layer(&self, tex: &wgpu::Texture, layer: u32) -> image::RgbaImage {
        let (w, h) = (tex.width(), tex.height());
        let bpr = (w * 4).div_ceil(256) * 256;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: u64::from(bpr * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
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
        self.queue.submit([enc.finish()]);
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let data = slice.get_mapped_range().expect("map");
        let mut img = image::RgbaImage::new(w, h);
        for y in 0..h {
            img.as_mut()[(y * w * 4) as usize..((y + 1) * w * 4) as usize]
                .copy_from_slice(&data[(y * bpr) as usize..(y * bpr + w * 4) as usize]);
        }
        drop(data);
        buf.unmap();
        img
    }

    fn ensure_targets(&mut self, w: u32, h: u32) {
        let samples = self.quality.msaa.max(1);
        if self
            .targets
            .as_ref()
            .is_some_and(|t| t.w == w && t.h == h && t.samples == samples)
        {
            return;
        }
        let tex = |label, format, samples, usage| {
            self.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let ra = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let rt = ra | wgpu::TextureUsages::TEXTURE_BINDING;
        let (hdr_ms, aux_ms) = if samples > 1 {
            (
                Some(tex("hdr ms", HDR, samples, ra)),
                Some(tex("aux ms", HDR, samples, ra)),
            )
        } else {
            (None, None)
        };
        let hdr = tex("hdr", HDR, 1, rt);
        let aux = tex("aux", HDR, 1, rt);
        let depth = tex("depth", DEPTH, samples, ra);
        let sw = (w / 4).max(1);
        let sh = (h / 4).max(1);
        let shafts = self
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("shafts"),
                size: wgpu::Extent3d {
                    width: sw,
                    height: sh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SHAFTS,
                usage: rt,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let shafts_h = self
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("shafts_h"),
                size: wgpu::Extent3d {
                    width: sw,
                    height: sh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SHAFTS,
                usage: rt,
                view_formats: &[],
            })
            .create_view(&Default::default());
        // the shafts pass writes quarter-res (lit, depth); horizontal bilateral blur reads
        // shafts -> shafts_h; post reads shafts_h for the vertical bilateral finish.
        let mk_bg = |third: &wgpu::TextureView| self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post"),
            layout: &self.post_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.views[0].frame,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<FrameU>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&aux),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(third),
                },
            ],
        });
        let (post_bg, shafts_bg, shafts_blur_h_bg) = (mk_bg(&shafts_h), mk_bg(&hdr), mk_bg(&shafts));
        self.targets = Some(Targets {
            w,
            h,
            samples,
            hdr_ms,
            aux_ms,
            hdr,
            aux,
            depth,
            shafts,
            shafts_h,
            post_bg,
            shafts_bg,
            shafts_blur_h_bg,
        });
    }

    /// Light-space cascade around `centre` with half-size `half` (m), snapped to texels.
    fn cascade(sun: Vec3, centre: Vec3, half: f32) -> Mat4 {
        let (r, u) = frame_basis(sun);
        let texel = 2.0 * half / SHADOW_SIZE as f32;
        let cx = (centre.dot(r) / texel).round() * texel;
        let cy = (centre.dot(u) / texel).round() * texel;
        let c = r * cx + u * cy + sun * centre.dot(sun);
        ortho_from(sun, c, half, 900.0)
    }

    /// Draw one frame into `target` (a view of `output_format`).
    pub fn render(&mut self, view: &View, light: &Light, target: &wgpu::TextureView, show: Show) {
        self.frame_index = self.frame_index.wrapping_add(1);
        self.dynamic_state.prev_time_sec = self.dynamic_state.curr_time_sec;
        self.dynamic_state.curr_time_sec = light.time;
        self.dynamic_state.wind_speed_mps = light.wind[2];
        self.dynamic_state.snow_load = light.season[3].max(self.causal_env.snow_load);
        self.dynamic_state.koopman.wind_dir_xz = [light.wind[0], light.wind[1]];
        self.queue.write_buffer(
            &self.flora_dyn_buf,
            0,
            bytemuck::bytes_of(&self.dynamic_state),
        );
        self.ensure_targets(view.width, view.height);
        let aspect = view.width as f32 / view.height as f32;
        let proj = bevy_math::Mat4::from_cols(
            Vec4::new(1.0 / (view.fov_y * 0.5).tan() / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0 / (view.fov_y * 0.5).tan(), 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, 0.1, 0.0),
        );
        let look = look_to(view.pos, view.forward);
        let vp = proj * look;
        // shadows follow the sun; the near cascade sits a little ahead of the eye
        let sun = light.sun_dir;
        let fwd_flat = Vec3::new(view.forward.x, 0.0, view.forward.z).normalize_or_zero();
        let s0 = Self::cascade(sun, view.pos + fwd_flat * 30.0, 45.0);
        let s1 = Self::cascade(sun, view.pos + fwd_flat * 260.0, 380.0);
        let px_per = view.height as f32 / (2.0 * (view.fov_y * 0.5).tan());
        let mut fu = self.base_frame(light);
        fu.view_proj = m4(vp);
        fu.inv_view_proj = m4(vp.inverse());
        fu.shadow0 = m4(s0);
        fu.shadow1 = m4(s1);
        fu.cam_pos = view.pos.extend(light.time).to_array();
        fu.lod_pos = view.pos.extend(px_per).to_array();
        fu.planes = planes(vp);
        fu.screen = [
            view.width as f32,
            view.height as f32,
            1.0 / view.width as f32,
            1.0 / view.height as f32,
        ];
        // from high above there is no floor to see
        let floor = show.trees && view.above_ground < 45.0;
        fu.shadow_dir = sun.extend(if floor { crate::floor::FERN_NEAR } else { 0.0 }).to_array();
        fu.haze[0] *= self.canopy_near(view.pos);
        fu.haze[1] = view.pos.y - view.above_ground;
        let main = fu;
        let mut sh0 = fu;
        sh0.view_proj = m4(s0);
        sh0.planes = planes(s0);
        sh0.mode[0] = 1;
        sh0.mode[2] = 0;
        sh0.lod[0] *= 0.6;
        let mut sh1 = sh0;
        sh1.view_proj = m4(s1);
        sh1.planes = planes(s1);
        sh1.mode[2] = 1;
        sh1.lod[0] *= 0.6;
        for (k, f) in [main, sh0, sh1].iter().enumerate() {
            self.queue
                .write_buffer(&self.views[k].frame, 0, bytemuck::bytes_of(f));
        }

        // trees, shrubs and rocks near the eye stand on the banks that are drawn there
        let eye = view.pos.to_array();
        let moves = self.floor.raise(eye);
        if !moves.is_empty() {
            self.shadow_cache = None;
            let floor = &self.floor;
            self.stones.raise(&self.queue, eye, |x, z, r| floor.relief_under(eye, [x, z], r));
        }
        for (id, y) in moves {
            let at = u64::from(id) * std::mem::size_of::<Instance>() as u64 + 4;
            if (id as usize) < self.tree_cap {
                self.queue.write_buffer(&self.trees, at, bytemuck::bytes_of(&y));
            }
        }
        let shadow_key = ShadowCacheKey::from_frame(
            s0,
            s1,
            view.pos,
            px_per,
            self.quality,
            &self.causal_env,
            &self.dynamic_state,
            light,
            show.trees,
            floor,
        );
        let cache_hit = self.shadow_cache == Some(shadow_key);
        let run_shadow0 = !(cache_hit && shadow_key.wind_calm);
        let run_shadow1 = !(cache_hit && (shadow_key.wind_calm || self.frame_index % 4 != 0));
        if run_shadow0 && run_shadow1 {
            self.shadow_cache = Some(shadow_key);
        }
        let run_views = [true, run_shadow0, run_shadow1];
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("flora frame"),
            });
        for (idx, v) in self.views.iter().enumerate() {
            if !run_views[idx] {
                continue;
            }
            enc.copy_buffer_to_buffer(
                &self.args_template,
                0,
                &v.args,
                0,
                (self.n_buckets * ARGS_STRIDE) as u64,
            );
        }
        let run_shafts = main.haze[0] > 0.0;
        let ts_qs = if self.capture_timers {
            self.timers.as_ref().map(|tm| &tm.query_set)
        } else {
            None
        };
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cull"),
                timestamp_writes: ts_qs.map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            let groups = (self.tree_cap as u32).div_ceil(256);
            for (idx, v) in self.views.iter().enumerate() {
                if !run_views[idx] {
                    continue;
                }
                cp.set_bind_group(0, &v.cull_bg, &[0]);
                cp.set_pipeline(&self.pipes.cull);
                cp.dispatch_workgroups(groups.min(65535), 1, 1);
                cp.set_pipeline(&self.pipes.finalize);
                cp.dispatch_workgroups((self.n_buckets as u32).div_ceil(64), 1, 1);
            }
        }
        let camera = foreplay_tessera_scatter::ScatterCamera {
            view_proj: vp.to_cols_array_2d(),
            position: eye,
            proj_scale: px_per,
        };
        let suns = [s0, s1].map(|s| s.to_cols_array_2d());
        self.stones.encode_cull(&self.queue, &mut enc, &camera, suns);
        if floor {
            self.floor.update(&self.device, &self.queue, eye, light);
            self.floor.encode_cull(&self.queue, &mut enc, &camera, s0);
        }
        let n_arch = self.archs.len();
        // ---- shadow cascades (static-sun cache skips redundant redraws)
        for (c, should_run) in [(0usize, run_shadow0), (1usize, run_shadow1)] {
            if !should_run {
                continue;
            }
            let v = &self.views[1 + c];
            let ts_base = 2 + (c as u32) * 2;
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_layers[c],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: ts_qs.map(|qs| wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(ts_base),
                    end_of_pass_write_index: Some(ts_base + 1),
                }),
                ..Default::default()
            });
            rp.set_bind_group(0, &v.bg0, &[0]);
            rp.set_bind_group(1, &self.bg1, &[]);
            rp.set_bind_group(2, &self.bg2_dummy, &[]);
            if show.trees {
                self.draw_trees(
                    &mut rp,
                    v,
                    n_arch,
                    &self.pipes.bark_shadow,
                    &self.pipes.bark_shadow,
                    &self.pipes.leaf_shadow_opaque,
                    &self.pipes.leaf_shadow_opaque,
                    &self.pipes.leaf_shadow,
                    &self.pipes.imp_shadow,
                    &self.pipes.imp_shadow,
                );
            }
            if c == 1 {
                rp.set_bind_group(3, &self.bg3, &[0]);
                rp.set_pipeline(&self.pipes.terrain_shadow);
                rp.set_index_buffer(self.terrain_sh_idx.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..self.terrain_sh_idx_count, 0, 0..1);
            }
            self.stones.draw_shadow(&mut rp, c as u32);
            if c == 0 && floor {
                self.floor.draw_shadow(&mut rp);
            }
        }
        // ---- main
        let t = self.targets.as_ref().expect("targets");
        {
            let (hdr_view, hdr_resolve) = match &t.hdr_ms {
                Some(ms) => (ms, Some(&t.hdr)),
                None => (&t.hdr, None),
            };
            let (aux_view, aux_resolve) = match &t.aux_ms {
                Some(ms) => (ms, Some(&t.aux)),
                None => (&t.aux, None),
            };
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: hdr_view,
                        depth_slice: None,
                        resolve_target: hdr_resolve,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: aux_view,
                        depth_slice: None,
                        resolve_target: aux_resolve,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 200.0,
                                g: 0.0,
                                b: 0.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: ts_qs.map(|qs| wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(6),
                    end_of_pass_write_index: Some(7),
                }),
                ..Default::default()
            });
            let v = &self.views[0];
            rp.set_bind_group(0, &v.bg0, &[0]);
            rp.set_bind_group(1, &self.bg1, &[]);
            rp.set_bind_group(2, &self.bg2_main, &[]);
            if show.trees {
                self.draw_trees(
                    &mut rp,
                    v,
                    n_arch,
                    &self.pipes.bark_opaque,
                    &self.pipes.bark,
                    &self.pipes.leaf_opaque,
                    &self.pipes.leaf_opaque_fade,
                    &self.pipes.leaf,
                    &self.pipes.imp,
                    &self.pipes.imp_far,
                );
            }
            rp.set_bind_group(3, &self.bg3, &[0]);
            // Draw near detail terrain BEFORE coarse terrain so hardware Early-Z / TBDR HSR
            // rejects covered coarse fragments without any fragment discard.
            rp.set_pipeline(&self.pipes.terrain_detail);
            rp.set_index_buffer(self.terrain_detail_idx.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..DETAIL_N * DETAIL_N * 6, 0, 0..1);
            rp.set_pipeline(&self.pipes.terrain);
            rp.set_index_buffer(self.terrain_idx.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.terrain_idx_count, 0, 0..1);
            self.stones.draw(&mut rp, &self.shared_light);
            if floor {
                self.floor.draw(&mut rp, &self.shared_light);
            }
            rp.set_bind_group(0, &v.bg0, &[0]);
            rp.set_bind_group(1, &self.bg1, &[]);
            rp.set_bind_group(2, &self.bg2_main, &[]);
            rp.set_bind_group(3, &self.bg3, &[0]);
            rp.set_pipeline(&self.pipes.sky);
            rp.draw(0..3, 0..1);
            // weather particles
            let near = (1.0 - (view.above_ground - 25.0) / 40.0).clamp(0.0, 1.0);
            let counts = [
                (light.weather[0] * 14000.0) as u32,
                (light.weather[3] * 9000.0) as u32,
                (light.leaf_fall * 2500.0 * near) as u32,
            ];
            rp.set_pipeline(&self.pipes.particles);
            for (k, n) in counts.iter().enumerate() {
                if *n > 0 {
                    rp.set_bind_group(
                        3,
                        &self.bg3,
                        &[((self.n_buckets + k) as u64 * DRAW_STRIDE) as u32],
                    );
                    rp.draw(0..6, 0..*n);
                }
            }
        }
        if run_shafts {
            for (label, view, pipe, bg, ts_base) in [
                ("shafts", &t.shafts, &self.shafts_pipe, &t.shafts_bg, 8u32),
                (
                    "shafts_blur_h",
                    &t.shafts_h,
                    &self.shafts_blur_h_pipe,
                    &t.shafts_blur_h_bg,
                    10u32,
                ),
            ] {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: ts_qs.map(|qs| wgpu::RenderPassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(ts_base),
                        end_of_pass_write_index: Some(ts_base + 1),
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(pipe);
                rp.set_bind_group(0, bg, &[0]);
                rp.set_bind_group(1, &self.bg2_main, &[]);
                rp.draw(0..3, 0..1);
            }
        }
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("post"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts_qs.map(|qs| wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(12),
                    end_of_pass_write_index: Some(13),
                }),
                ..Default::default()
            });
            rp.set_pipeline(&self.post_pipe);
            rp.set_bind_group(0, &t.post_bg, &[0]);
            rp.set_bind_group(1, &self.bg2_main, &[]);
            rp.draw(0..3, 0..1);
        }
        if self.capture_timers {
            if let Some(tm) = &mut self.timers {
                tm.shafts_ran = run_shafts;
                tm.shadow0_ran = run_shadow0;
                tm.shadow1_ran = run_shadow1;
            }
        }
        self.queue.submit([enc.finish()]);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_trees(
        &self,
        rp: &mut wgpu::RenderPass<'_>,
        v: &ViewGpu,
        n_arch: usize,
        bark_opaque: &wgpu::RenderPipeline,
        bark_fade: &wgpu::RenderPipeline,
        leaf_opaque: &wgpu::RenderPipeline,
        leaf_opaque_fade: &wgpu::RenderPipeline,
        leaf_cutout: &wgpu::RenderPipeline,
        imp_near: &wgpu::RenderPipeline,
        imp_far: &wgpu::RenderPipeline,
    ) {
        rp.set_index_buffer(self.idx_buf.slice(..), wgpu::IndexFormat::Uint32);
        rp.set_pipeline(bark_opaque);
        for a in 0..n_arch {
            for k in 0..3 {
                let b = a * NB + k;
                rp.set_bind_group(3, &self.bg3, &[(b as u64 * DRAW_STRIDE) as u32]);
                rp.draw_indexed_indirect(&v.args, (b * ARGS_STRIDE) as u64);
            }
        }
        rp.set_pipeline(bark_fade);
        for a in 0..n_arch {
            for k in 3..LEAF_LEVELS {
                let b = a * NB + k;
                rp.set_bind_group(3, &self.bg3, &[(b as u64 * DRAW_STRIDE) as u32]);
                rp.draw_indexed_indirect(&v.args, (b * ARGS_STRIDE) as u64);
            }
        }
        rp.set_index_buffer(self.leaf_blade_idx.slice(..), wgpu::IndexFormat::Uint32);
        rp.set_pipeline(leaf_opaque);
        for a in 0..n_arch {
            if !self.arch_is_broadleaf[a] {
                continue;
            }
            for k in 0..3 {
                let b = a * NB + k;
                rp.set_bind_group(3, &self.bg3, &[(b as u64 * DRAW_STRIDE) as u32]);
                rp.draw_indexed_indirect(&v.args, (b * ARGS_STRIDE + 24) as u64);
            }
        }
        rp.set_pipeline(leaf_opaque_fade);
        for a in 0..n_arch {
            if !self.arch_is_broadleaf[a] {
                continue;
            }
            for k in 3..LEAF_LEVELS {
                let b = a * NB + k;
                rp.set_bind_group(3, &self.bg3, &[(b as u64 * DRAW_STRIDE) as u32]);
                rp.draw_indexed_indirect(&v.args, (b * ARGS_STRIDE + 24) as u64);
            }
        }
        rp.set_index_buffer(self.leaf_quad_idx.slice(..), wgpu::IndexFormat::Uint32);
        rp.set_pipeline(leaf_cutout);
        for a in 0..n_arch {
            if self.arch_is_broadleaf[a] {
                continue;
            }
            for k in 0..LEAF_LEVELS {
                let b = a * NB + k;
                rp.set_bind_group(3, &self.bg3, &[(b as u64 * DRAW_STRIDE) as u32]);
                rp.draw_indexed_indirect(&v.args, (b * ARGS_STRIDE + 24) as u64);
            }
        }
        rp.set_pipeline(imp_near);
        for a in 0..n_arch {
            let b = a * NB + LEAF_LEVELS;
            rp.set_bind_group(3, &self.bg3, &[(b as u64 * DRAW_STRIDE) as u32]);
            rp.draw_indexed_indirect(&v.args, (b * ARGS_STRIDE + 24) as u64);
        }
        rp.set_pipeline(imp_far);
        for a in 0..n_arch {
            let b = a * NB + LEAF_LEVELS + 1;
            rp.set_bind_group(3, &self.bg3, &[(b as u64 * DRAW_STRIDE) as u32]);
            rp.draw_indexed_indirect(&v.args, (b * ARGS_STRIDE + 24) as u64);
        }
    }

    /// Render into a fresh texture and read it back (captures).
    pub fn render_image(&mut self, view: &View, light: &Light, show: Show) -> image::RgbaImage {
        let (w, h) = (view.width, view.height);
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("capture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.output_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.capture_timers = true;
        self.render(view, light, &tex.create_view(&Default::default()), show);
        self.capture_timers = false;
        let bpr = (w * 4).div_ceil(256) * 256;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: u64::from(bpr * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        if let Some(tm) = &self.timers {
            // Resolve only written timestamp ranges at 256-byte aligned slots in a follow-up
            // command buffer so unwritten queries are untouched and Apple Silicon TBDR flushes
            // the trailing `post` pass fragment timestamp before counter readback.
            enc.resolve_query_set(&tm.query_set, 0..2, &tm.resolve_buf, 0);
            if tm.shadow0_ran {
                enc.resolve_query_set(&tm.query_set, 2..4, &tm.resolve_buf, TS_STRIDE);
            }
            if tm.shadow1_ran {
                enc.resolve_query_set(&tm.query_set, 4..6, &tm.resolve_buf, 2 * TS_STRIDE);
            }
            enc.resolve_query_set(&tm.query_set, 6..8, &tm.resolve_buf, 3 * TS_STRIDE);
            if tm.shafts_ran {
                enc.resolve_query_set(&tm.query_set, 8..12, &tm.resolve_buf, 4 * TS_STRIDE);
            }
            enc.resolve_query_set(&tm.query_set, 12..14, &tm.resolve_buf, 5 * TS_STRIDE);
            enc.copy_buffer_to_buffer(&tm.resolve_buf, 0, &tm.read_buf, 0, TS_BUF_BYTES);
        }
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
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
        self.queue.submit([enc.finish()]);
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let ts_slice = self.timers.as_ref().map(|tm| tm.read_buf.slice(..));
        if let Some(s) = &ts_slice {
            s.map_async(wgpu::MapMode::Read, |_| {});
        }
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        if let (Some(tm), Some(ts_s)) = (&self.timers, &ts_slice) {
            let td = ts_s.get_mapped_range().expect("timer map");
            let vals: &[u64] = bytemuck::cast_slice(&td);
            let words_per_slot = (TS_STRIDE / 8) as usize;
            let span_slot = |slot: usize, sub: usize| -> f32 {
                let base = slot * words_per_slot + sub;
                let a = vals[base];
                let b = vals[base + 1];
                if a == u64::MAX || b == u64::MAX {
                    return 0.0;
                }
                let d = b.saturating_sub(a);
                (d as f32 * tm.period_ns) * 1e-6
            };
            let cull_ms = span_slot(0, 0);
            let shadow0_ms = if tm.shadow0_ran { span_slot(1, 0) } else { 0.0 };
            let shadow1_ms = if tm.shadow1_ran { span_slot(2, 0) } else { 0.0 };
            let main_ms = span_slot(3, 0);
            let shafts_ms = if tm.shafts_ran {
                span_slot(4, 0) + span_slot(4, 2)
            } else {
                0.0
            };
            let post_ms = span_slot(5, 0);
            let total_ms = cull_ms + shadow0_ms + shadow1_ms + main_ms + shafts_ms + post_ms;
            self.last_gpu_timings = Some(GpuFrameTimings {
                cull_ms,
                shadow0_ms,
                shadow1_ms,
                main_ms,
                shafts_ms,
                post_ms,
                total_ms,
            });
            drop(td);
            tm.read_buf.unmap();
        }
        let data = slice.get_mapped_range().expect("map");
        let mut img = image::RgbaImage::new(w, h);
        let bgra = matches!(
            self.output_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        for y in 0..h {
            let row = &data[(y * bpr) as usize..(y * bpr + w * 4) as usize];
            let dst = &mut img.as_mut()[(y * w * 4) as usize..((y + 1) * w * 4) as usize];
            dst.copy_from_slice(row);
            if bgra {
                for px in dst.chunks_mut(4) {
                    px.swap(0, 2);
                }
            }
        }
        drop(data);
        buf.unmap();
        img
    }
}

/// Right-handed view matrix looking along `dir`.
fn look_to(eye: Vec3, dir: Vec3) -> Mat4 {
    let f = dir.normalize();
    let s = f.cross(Vec3::Y).normalize();
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

/// What to draw (debug toggles).
#[derive(Clone, Copy, Debug)]
pub struct Show {
    pub trees: bool,
}

impl Default for Show {
    fn default() -> Self {
        Self { trees: true }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Env;
    use crate::grow;
    use crate::world::{ArchInfo, WorldConfig};

    #[test]
    fn frame_uniform_fits_stride_and_gpu_pack_bakes_cleanly() {
        assert!(std::mem::size_of::<FrameU>() <= FRAME_STRIDE as usize);
        let mut models = Vec::new();
        let mut archs = Vec::new();
        for (si, sp) in species::ALL.iter().enumerate() {
            let m = grow::grow(sp, 10 + si as u64);
            let info = ArchInfo::of(si as u8, &m);
            for _ in 0..species::VARIANTS[si] {
                models.push(m.clone());
                archs.push(info);
            }
        }
        let m0 = &models[0];
        let sp0 = &species::ALL[0];
        assert!(!m0.bake_canopy_splats(sp0, 0, 16).is_empty());
        assert!(m0.bake_leaf_omm(sp0).alpha_elimination_ratio() > 0.35);
        assert_ne!(m0.dynamic_state(sp0, &Env::default(), 7).instance_flags, 0);

        let forest = Forest::new(
            WorldConfig {
                seed: 7,
                size: 256.0,
                grid: 33,
                trees: 120,
                understory: 40,
            },
            archs,
        );
        let pack = FloraGpuPack::bake(&models, &forest, 16, 32.0);
        assert_eq!(pack.species_omm.len(), species::ALL.len());
        assert_eq!(pack.species_omm_256.len(), species::ALL.len());
        assert_eq!(pack.species_card_omm.len(), species::ALL.len());
        assert_eq!(pack.species_kan.len(), species::ALL.len());
        assert_eq!(pack.archetype_splat_ranges.len(), models.len());
        assert_eq!(pack.impostor_outlines.len(), models.len());
        assert!(!pack.archetype_splats.is_empty());
        assert!(!pack.far_hierarchy.fine.is_empty());
        let strips = pack.impostor_strips(0, Vec3::Z);
        assert_eq!(strips.len(), crate::splat::IMPOSTOR_OUTLINE_STRIPS);
        assert!(
            pack.impostor_outlines
                .last()
                .expect("understory/conifer outline")
                .average_coverage_at(0.0)
                < 0.95,
            "impostor strips must tighten silhouette bounds"
        );
    }

    #[test]
    fn flora_impostor_strip_wgsl_validates_with_naga() {
        let src = flora_impostor_reconstruct_wgsl();
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("flora_impostor_reconstruct_wgsl parse failed: {}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("flora_impostor_reconstruct_wgsl validation failed: {}", e.emit_to_string(&src)));
    }

    #[test]
    fn wgpu_shaders_compile_if_adapter_available() {
        let Ok((device, _queue)) = FloraRenderer::headless() else {
            return;
        };
        let common = common_wgsl();
        for (name, src) in [
            ("cull", include_str!("shaders/cull.wgsl")),
            ("draw", concat!(include_str!("shaders/draw.wgsl"), "\n", include_str!("shaders/light.wgsl"))),
            ("post", include_str!("shaders/post.wgsl")),
            ("splat", include_str!("shaders/splat.wgsl")),
        ] {
            let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(format!("{common}\n{src}").into()),
            });
        }
        let reconstruct_bgl = create_reconstruct_bgl(&device);
        let _reconstruct_pipe = create_reconstruct_pipeline(&device, &reconstruct_bgl);
        let _strip_bake_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("impostor_strip_bake"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/impostor_strip_bake.wgsl").into(),
            ),
        });
    }

    #[test]
    fn reconstruct_bgl_entries_are_compute_visible() {
        for entry in reconstruct_bgl_entries() {
            assert!(
                entry.visibility.contains(wgpu::ShaderStages::COMPUTE),
                "reconstruct_bgl binding {} missing COMPUTE visibility: {:?}",
                entry.binding,
                entry.visibility
            );
        }
    }

    #[test]
    fn reconstruct_pipeline_validates_explicit_bgl() {
        let Ok((device, _queue)) = FloraRenderer::headless() else {
            eprintln!("[flora] skipping GPU reconstruct BGL check: no headless adapter");
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let bgl = create_reconstruct_bgl(&device);
        let _pipe = create_reconstruct_pipeline(&device, &bgl);
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "reconstruct compute pipeline failed wgpu validation: {err:?}"
        );
    }

    #[test]
    fn shadow_cache_key_invalidates_on_wind_sun_and_dynamic_state() {
        let mut env = Env {
            wind: 0.0,
            ..Default::default()
        };
        let light_calm = env.light();
        let cam_pos = Vec3::new(10.0, 20.0, 30.0);
        let s0 = FloraRenderer::cascade(light_calm.sun_dir, cam_pos, 45.0);
        let s1 = FloraRenderer::cascade(light_calm.sun_dir, cam_pos, 380.0);
        let quality = Quality::default();
        let causal = CausalEnvSample::default();
        let dyn_s = FloraDynamicState::from_species_and_env(&species::SPRUCE, &env, 1);

        let k0 = ShadowCacheKey::from_frame(
            s0,
            s1,
            cam_pos,
            700.0,
            quality,
            &causal,
            &dyn_s,
            &light_calm,
            true,
            true,
        );
        let k_same = ShadowCacheKey::from_frame(
            s0,
            s1,
            cam_pos,
            700.0,
            quality,
            &causal,
            &dyn_s,
            &light_calm,
            true,
            true,
        );
        assert_eq!(k0, k_same);
        assert!(k0.wind_calm);

        // Wind turning non-calm invalidates calm shadow cache.
        env.wind = 2.0;
        let light_windy = env.light();
        let k_wind = ShadowCacheKey::from_frame(
            s0,
            s1,
            cam_pos,
            700.0,
            quality,
            &causal,
            &dyn_s,
            &light_windy,
            true,
            true,
        );
        assert_ne!(k0, k_wind);
        assert!(!k_wind.wind_calm);

        // Sun movement invalidates cascade matrices in the cache key.
        env.wind = 0.0;
        env.hour = 15.0;
        let light_pm = env.light();
        let s0_pm = FloraRenderer::cascade(light_pm.sun_dir, cam_pos, 45.0);
        let s1_pm = FloraRenderer::cascade(light_pm.sun_dir, cam_pos, 380.0);
        let k_sun = ShadowCacheKey::from_frame(
            s0_pm,
            s1_pm,
            cam_pos,
            700.0,
            quality,
            &causal,
            &dyn_s,
            &light_pm,
            true,
            true,
        );
        assert_ne!(k0, k_sun);

        // Dynamic state changes (snow_droop, lean_stiffness, instance_flags) invalidate the cache.
        let mut dyn_droop = dyn_s;
        dyn_droop.koopman.snow_droop += 0.25;
        let k_droop = ShadowCacheKey::from_frame(
            s0,
            s1,
            cam_pos,
            700.0,
            quality,
            &causal,
            &dyn_droop,
            &light_calm,
            true,
            true,
        );
        assert_ne!(k0, k_droop);

        let mut dyn_stiff = dyn_s;
        dyn_stiff.lean_stiffness = 0.35;
        let k_stiff = ShadowCacheKey::from_frame(
            s0,
            s1,
            cam_pos,
            700.0,
            quality,
            &causal,
            &dyn_stiff,
            &light_calm,
            true,
            true,
        );
        assert_ne!(k0, k_stiff);

        let mut dyn_flags = dyn_s;
        dyn_flags.instance_flags ^= crate::dynamics::GPU_INSTANCE_LEANS;
        let k_flags = ShadowCacheKey::from_frame(
            s0,
            s1,
            cam_pos,
            700.0,
            quality,
            &causal,
            &dyn_flags,
            &light_calm,
            true,
            true,
        );
        assert_ne!(k0, k_flags);
    }
}
