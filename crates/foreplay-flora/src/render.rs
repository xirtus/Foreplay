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

use crate::dynamics::{CausalEnvSample, FloraDynamicState};
use crate::env::Light;
use crate::grow::{BarkVertex, LEAF_CAP, LEVELS, Leaf, TreeModel};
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
/// Sunlight caught by the haze, at half size.
const SHAFTS: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
const IMP: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Draw buckets per archetype: 4 mesh levels + impostor.
const NB: usize = LEVELS + 1;
const IMP_GRID: u32 = 8;
const IMP_CELL: u32 = 64;
const IMP_SIZE: u32 = IMP_GRID * IMP_CELL;
const SHADOW_SIZE: u32 = 2048;
const FRAME_STRIDE: u64 = 768;
const DRAW_STRIDE: u64 = 256;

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
}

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
    post_bg: wgpu::BindGroup,
    shafts_bg: wgpu::BindGroup,
}

struct Pipes {
    leaf: wgpu::RenderPipeline,
    bark: wgpu::RenderPipeline,
    imp: wgpu::RenderPipeline,
    terrain: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    particles: wgpu::RenderPipeline,
    leaf_shadow: wgpu::RenderPipeline,
    bark_shadow: wgpu::RenderPipeline,
    imp_shadow: wgpu::RenderPipeline,
    terrain_shadow: wgpu::RenderPipeline,
    terrain_detail: wgpu::RenderPipeline,
    terrain_detail_shadow: wgpu::RenderPipeline,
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
    output_format: wgpu::TextureFormat,
    pipes: Pipes,
    post_pipe: wgpu::RenderPipeline,
    post_bgl: wgpu::BindGroupLayout,
    shafts_pipe: wgpu::RenderPipeline,
    bgl0: wgpu::BindGroupLayout,
    bg1: wgpu::BindGroup,
    bg2_main: wgpu::BindGroup,
    bg2_dummy: wgpu::BindGroup,
    bg3: wgpu::BindGroup,
    views: Vec<ViewGpu>,
    trees: wgpu::Buffer,
    flora_dyn_buf: wgpu::Buffer,
    tree_cap: usize,
    relief: crate::materials::Relief,
    args_template: wgpu::Buffer,
    archs: Vec<ArchU>,
    n_buckets: usize,
    shadow_layers: [wgpu::TextureView; 2],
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
    _omm256_buf: wgpu::Buffer,
    _impostor_strips_buf: wgpu::Buffer,
    _recon_out_buf: wgpu::Buffer,
    _reconstruct_bg: wgpu::BindGroup,
    _reconstruct_pipe: wgpu::ComputePipeline,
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

fn create_reconstruct_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entries = reconstruct_bgl_entries();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("flora omm256 reconstruct bgl"),
        entries: &entries,
    })
}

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
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("flora"),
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
            usage: usage_s,
        });
        let gpu_pack = FloraGpuPack::bake(models, forest, 32, 64.0);
        let omm_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("leaf omms"),
            contents: bytemuck::cast_slice(&gpu_pack.species_card_omm),
            usage: usage_s,
        });
        let omm256_fallback = [LeafQuadOmm256Gpu::default()];
        let omm256_slice: &[LeafQuadOmm256Gpu] = if gpu_pack.species_omm_256.is_empty() {
            &omm256_fallback
        } else {
            &gpu_pack.species_omm_256
        };
        let omm256_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("leaf omm256"),
            contents: bytemuck::cast_slice(omm256_slice),
            usage: usage_s,
        });
        let mut strips_flat: Vec<ImpostorSilhouetteStrip> = gpu_pack
            .impostor_outlines
            .iter()
            .flat_map(|lut| lut.strips.iter().copied())
            .collect();
        if strips_flat.is_empty() {
            strips_flat.push(ImpostorSilhouetteStrip::default());
        }
        let impostor_strips_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("impostor silhouette strips"),
            contents: bytemuck::cast_slice(&strips_flat),
            usage: usage_s,
        });
        let recon_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("impostor reconstruct out"),
            size: (64 * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: usage_s | wgpu::BufferUsages::COPY_SRC,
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
                cap_all.min(2500),
                cap_all.min(12000),
                cap_all.min(40000),
                cap_all.min(80000),
                cap_all,
            ];
            for (k, cap) in caps.iter().enumerate() {
                buckets.push([base, *cap]);
                base += cap;
                if k < LEVELS {
                    let leaf_n =
                        ((ar.leaf_count as f32 * LEAF_CAP[k]).ceil() as u32).min(ar.leaf_count);
                    template.extend_from_slice(&[ar.bark_n[k], 0, 0, 0, leaf_n * 6, 0, 0, 0]);
                } else {
                    template.extend_from_slice(&[0, 0, 0, 0, 6, 0, 0, 0]);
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

        // ---- terrain height + canopy cover
        let tn = forest.terrain.n as u32;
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
                storage_entry(4, wgpu::ShaderStages::VERTEX, true),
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
                        binding: 4,
                        resource: idx_buf.as_entire_binding(),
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
                let args = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("args"),
                    size: (n_buckets * 32) as u64,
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
                    ],
                });
                ViewGpu {
                    frame,
                    _vis: vis,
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
            bark: mk(
                "bark",
                "vs_bark",
                Some("fs_bark"),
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
            bark_shadow: mk(
                "bark shadow",
                "vs_bark",
                None,
                Kind::Shadow,
                None,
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
            terrain_detail_shadow: mk(
                "terrain detail shadow",
                "vs_terrain_detail_shadow",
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

        let reconstruct_bgl = create_reconstruct_bgl(&device);
        let reconstruct_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flora omm256 reconstruct bg"),
            layout: &reconstruct_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: omm256_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: impostor_strips_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&imp_views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&imp_views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&lin),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: recon_out_buf.as_entire_binding(),
                },
            ],
        });
        let reconstruct_pipe = create_reconstruct_pipeline(&device, &reconstruct_bgl);

        let mut r = Self {
            device,
            queue,
            quality,
            stats,
            causal_env,
            dynamic_state,
            gpu_pack,
            output_format,
            pipes,
            post_pipe,
            shafts_pipe,
            post_bgl,
            bgl0,
            bg1,
            bg2_main,
            bg2_dummy,
            bg3,
            views,
            trees,
            flora_dyn_buf,
            tree_cap,
            relief,
            args_template,
            archs,
            n_buckets,
            shadow_layers,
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
            _omm256_buf: omm256_buf,
            _impostor_strips_buf: impostor_strips_buf,
            _recon_out_buf: recon_out_buf,
            _reconstruct_bg: reconstruct_bg,
            _reconstruct_pipe: reconstruct_pipe,
        };
        r.upload_forest(forest);
        let t0 = std::time::Instant::now();
        r.bake_impostors(&imps, &bg1_bake);
        eprintln!("[flora] impostors baked in {:.1?}", t0.elapsed());
        r
    }

    /// Re-upload plant instances and the canopy cover map.
    pub fn upload_forest(&mut self, forest: &Forest) {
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
        self.causal_env = causal_env;
    }

    /// Update the Koopman + `GPU_INSTANCE_LEANS` dynamic wind & TAA jitter guard state.
    pub fn set_dynamic_state(&mut self, dynamic_state: FloraDynamicState) {
        self.dynamic_state = dynamic_state;
        self.queue.write_buffer(
            &self.flora_dyn_buf,
            0,
            bytemuck::bytes_of(&self.dynamic_state),
        );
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

    /// Pack weather and causal uniforms so `causal_env.wetness` reaches shader `wetness()`
    /// (`weather[1]`) without perturbing soil moisture (`causal[0]`).
    fn pack_weather_and_causal(
        light: &Light,
        causal_env: &CausalEnvSample,
    ) -> ([f32; 4], [f32; 4]) {
        let weather = [
            light.weather[0],
            light.weather[1].max(causal_env.wetness.clamp(0.0, 1.0)),
            light.weather[2],
            light.weather[3],
        ];
        let causal = [
            causal_env.moisture,
            causal_env.temperature_c,
            causal_env.burn_severity,
            causal_env.char_severity,
        ];
        (weather, causal)
    }

    /// Sync per-frame simulation time, snow load, and wind (`light.wind[2]` strength -> m/s).
    fn sync_dynamic_state(
        state: &mut FloraDynamicState,
        light: &Light,
        causal_env: &CausalEnvSample,
    ) {
        const WIND_STRENGTH_TO_MPS: f32 = 3.0; // matches env::MPS, floor.rs, viewer.rs
        state.prev_time_sec = state.curr_time_sec;
        state.curr_time_sec = light.time;
        state.wind_speed_mps = light.wind[2].max(0.0) * WIND_STRENGTH_TO_MPS;
        state.snow_load = light.season[3].max(causal_env.snow_load);
        state.koopman.wind_dir_xz = [light.wind[0], light.wind[1]];
    }

    fn base_frame(&self, light: &Light) -> FrameU {
        let (weather, causal) = Self::pack_weather_and_causal(light, &self.causal_env);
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
            weather,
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
            causal,
            relief: self.relief,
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
        let packed = (65535u32) | ((0.3f32 * 65535.0) as u32) << 16;
        self.queue
            .write_buffer(&vis, 0, bytemuck::cast_slice(&[bake_slot, packed]));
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
            let leaf_n = (ar.leaf_count as f32 * 0.3).ceil() as u32;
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
                rp.set_pipeline(if pass == 0 {
                    &self.pipes.bark_bake
                } else {
                    &self.pipes.leaf_bake
                });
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
                        rp.draw(0..ar.bark_n[0], 0..1);
                    } else {
                        rp.draw(0..leaf_n * 6, 0..1);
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
        let shafts = self
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("shafts"),
                size: wgpu::Extent3d {
                    width: w.div_ceil(2),
                    height: h.div_ceil(2),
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
        // the shafts pass writes the shafts, so it reads the picture in their place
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
        let (post_bg, shafts_bg) = (mk_bg(&shafts), mk_bg(&hdr));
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
            post_bg,
            shafts_bg,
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
        Self::sync_dynamic_state(&mut self.dynamic_state, light, &self.causal_env);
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
        sh0.lod[0] *= 0.6;
        let mut sh1 = sh0;
        sh1.view_proj = m4(s1);
        sh1.planes = planes(s1);
        sh1.lod[0] *= 0.6;
        for (k, f) in [main, sh0, sh1].iter().enumerate() {
            self.queue
                .write_buffer(&self.views[k].frame, 0, bytemuck::bytes_of(f));
        }

        // trees, shrubs and rocks near the eye stand on the banks that are drawn there
        let eye = view.pos.to_array();
        let moves = self.floor.raise(eye);
        if !moves.is_empty() {
            let floor = &self.floor;
            self.stones.raise(&self.queue, eye, |x, z, r| floor.relief_under(eye, [x, z], r));
        }
        for (id, y) in moves {
            let at = u64::from(id) * std::mem::size_of::<Instance>() as u64 + 4;
            if (id as usize) < self.tree_cap {
                self.queue.write_buffer(&self.trees, at, bytemuck::bytes_of(&y));
            }
        }
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("flora frame"),
            });
        for v in &self.views {
            enc.copy_buffer_to_buffer(
                &self.args_template,
                0,
                &v.args,
                0,
                (self.n_buckets * 32) as u64,
            );
        }
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cull"),
                timestamp_writes: None,
            });
            let groups = (self.tree_cap as u32).div_ceil(256);
            for v in &self.views {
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
        // ---- shadow cascades
        for c in 0..2 {
            let v = &self.views[1 + c];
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
                    &self.pipes.leaf_shadow,
                    &self.pipes.imp_shadow,
                );
            }
            if c == 1 {
                rp.set_bind_group(3, &self.bg3, &[0]);
                rp.set_pipeline(&self.pipes.terrain_shadow);
                rp.draw(0..(self.terrain_n - 1) * (self.terrain_n - 1) * 6, 0..1);
                rp.set_pipeline(&self.pipes.terrain_detail_shadow);
                rp.draw(0..DETAIL_N * DETAIL_N * 6, 0..1);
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
                                r: 1e5,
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
                    &self.pipes.bark,
                    &self.pipes.leaf,
                    &self.pipes.imp,
                );
            }
            rp.set_bind_group(3, &self.bg3, &[0]);
            rp.set_pipeline(&self.pipes.terrain);
            rp.draw(0..(self.terrain_n - 1) * (self.terrain_n - 1) * 6, 0..1);
            rp.set_pipeline(&self.pipes.terrain_detail);
            rp.draw(0..DETAIL_N * DETAIL_N * 6, 0..1);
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
        for (label, view, pipe, bg) in [
            ("shafts", &t.shafts, &self.shafts_pipe, &t.shafts_bg),
            ("post", target, &self.post_pipe, &t.post_bg),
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
                ..Default::default()
            });
            rp.set_pipeline(pipe);
            rp.set_bind_group(0, bg, &[0]);
            rp.set_bind_group(1, &self.bg2_main, &[]);
            rp.draw(0..3, 0..1);
        }
        self.queue.submit([enc.finish()]);
    }

    fn draw_trees(
        &self,
        rp: &mut wgpu::RenderPass<'_>,
        v: &ViewGpu,
        n_arch: usize,
        bark: &wgpu::RenderPipeline,
        leaf: &wgpu::RenderPipeline,
        imp: &wgpu::RenderPipeline,
    ) {
        rp.set_pipeline(bark);
        for a in 0..n_arch {
            for k in 0..LEVELS {
                let b = a * NB + k;
                rp.set_bind_group(3, &self.bg3, &[(b as u64 * DRAW_STRIDE) as u32]);
                rp.draw_indirect(&v.args, (b * 32) as u64);
            }
        }
        rp.set_pipeline(leaf);
        for a in 0..n_arch {
            for k in 0..LEVELS {
                let b = a * NB + k;
                rp.set_bind_group(3, &self.bg3, &[(b as u64 * DRAW_STRIDE) as u32]);
                rp.draw_indirect(&v.args, (b * 32 + 16) as u64);
            }
        }
        rp.set_pipeline(imp);
        for a in 0..n_arch {
            let b = a * NB + LEVELS;
            rp.set_bind_group(3, &self.bg3, &[(b as u64 * DRAW_STRIDE) as u32]);
            rp.draw_indirect(&v.args, (b * 32 + 16) as u64);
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
        self.render(view, light, &tex.create_view(&Default::default()), show);
        let bpr = (w * 4).div_ceil(256) * 256;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: u64::from(bpr * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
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
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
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
    fn pack_weather_and_causal_preserves_causal_wetness_without_corrupting_moisture() {
        let mut light = Env::default().light();
        light.weather = [0.2, 0.1, 0.0, 0.0];
        let causal_env = CausalEnvSample {
            moisture: 0.15,
            temperature_c: 28.0,
            burn_severity: 0.3,
            char_severity: 0.4,
            wetness: 0.85,
            ..Default::default()
        };
        let (weather, causal) = FloraRenderer::pack_weather_and_causal(&light, &causal_env);
        assert_eq!(weather, [0.2, 0.85, 0.0, 0.0]);
        assert_eq!(causal, [0.15, 28.0, 0.3, 0.4]);

        light.weather[1] = 0.92;
        let (weather_hi, _) = FloraRenderer::pack_weather_and_causal(&light, &causal_env);
        assert_eq!(weather_hi[1], 0.92);

        light.weather[1] = 0.0;
        let unclamped = CausalEnvSample {
            wetness: 1.5,
            ..causal_env
        };
        let (weather_clamped, _) = FloraRenderer::pack_weather_and_causal(&light, &unclamped);
        assert_eq!(weather_clamped[1], 1.0);
    }

    #[test]
    fn sync_dynamic_state_converts_wind_strength_to_mps() {
        let env = Env {
            wind: 2.5,
            rain: 0.0,
            time: 1.25,
            ..Default::default()
        };
        let light = env.light();
        let causal_env = CausalEnvSample {
            snow_load: 0.4,
            ..Default::default()
        };
        let mut state = FloraDynamicState::default();
        FloraRenderer::sync_dynamic_state(&mut state, &light, &causal_env);
        assert!((state.wind_speed_mps - light.wind[2] * 3.0).abs() < 1e-5);
        assert_eq!(state.koopman.wind_dir_xz, [light.wind[0], light.wind[1]]);
        assert_eq!(state.snow_load, light.season[3].max(0.4));
        assert_eq!(state.curr_time_sec, 1.25);

        let mut calm = light;
        calm.wind = [1.0, 0.0, 0.0, 1.0];
        FloraRenderer::sync_dynamic_state(&mut state, &calm, &CausalEnvSample::default());
        assert_eq!(state.wind_speed_mps, 0.0);

        let mut neg = light;
        neg.wind[2] = -2.0;
        FloraRenderer::sync_dynamic_state(&mut state, &neg, &CausalEnvSample::default());
        assert_eq!(state.wind_speed_mps, 0.0);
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
}
