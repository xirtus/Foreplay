// SPDX-License-Identifier: MPL-2.0
//! Real Extracted PBR Texture Bank, Directional Shadow Map & Full-Detail Instanced `.fpm` Renderer
//! for FluidFlux & Fernbank 2.0 (`MPL-2.0`).
//!
//! Eliminates flat sine-wave vertex colors and destructive Rossignac-Borrel mesh decimation:
//! - Uploads each extracted FluidFlux `.fpm` mesh ONCE at 100% original triangle fidelity.
//! - Loads real extracted UE 5.9 Albedo + Normal + Roughness/ORM PNGs (`1024×1024` mipmapped with
//!   anisotropic filtering) for photoscan rocks, palms, boat, crate, landscape layers, water detail
//!   waves, seafoam NSH, turbulent waterfall foam, and Niagara 4×2 splash flipbooks.
//! - Renders a `2048×2048 Depth32Float` directional shadow map with 3×3 PCF soft shadow sampling.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_render::nanite_cluster_gpu::{
    CULL_FLAG_FRUSTUM, CULL_FLAG_LOD, ClusterBuildConfig, ClusterDagBuilder, ClusteredMesh,
    DEFAULT_CULL_FLAGS, INSTANCE_FLAG_DISABLE_BACKFACE, NaniteClusterCullerGpu, NaniteCullParams,
    NaniteHiZPyramid, pack_combined_cluster_scene,
};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;

/// Resolution of the directional shadow map (`2048×2048 Depth32Float`).
pub const SHADOW_MAP_SIZE: u32 = 2048;

/// Material/mesh ID for articulated UE5-style Manny mannequin satin pearl-white armor plates.
pub const MESH_ID_MANNY_SHELL: u32 = 9901;

/// Material/mesh ID for articulated UE5-style Manny mannequin matte charcoal carbon-grey joints.
pub const MESH_ID_MANNY_JOINTS: u32 = 9902;

/// Maximum texture dimension for GPU upload (2048px keeps 4K photoscan rocks razor-sharp on Metal).
const MAX_GPU_TEX_DIM: u32 = 2048;

// ============================================================================
// 1. CPU Image Loader & Mipmap Generator (Real Extracted PNGs + Safe Fallbacks)
// ============================================================================

/// Decoded RGBA8 image with full box-filtered mipmap chain ready for GPU upload.
#[derive(Clone, Debug)]
pub struct DecodedMipImage {
    pub width: u32,
    pub height: u32,
    pub mips: Vec<Vec<u8>>,
}

impl DecodedMipImage {
    #[must_use]
    pub fn solid(rgba: [u8; 4]) -> Self {
        Self {
            width: 1,
            height: 1,
            mips: vec![rgba.to_vec()],
        }
    }

    #[must_use]
    pub fn from_rgba8(width: u32, height: u32, pixels: Vec<u8>) -> Self {
        let mut mips = vec![pixels];
        let mut w = width;
        let mut h = height;
        while w > 1 || h > 1 {
            let nw = (w / 2).max(1);
            let nh = (h / 2).max(1);
            let prev = mips.last().expect("at least one mip");
            let mut next = vec![0u8; (nw * nh * 4) as usize];
            for y in 0..nh {
                let sy0 = (y * 2).min(h - 1);
                let sy1 = (sy0 + 1).min(h - 1);
                for x in 0..nw {
                    let sx0 = (x * 2).min(w - 1);
                    let sx1 = (sx0 + 1).min(w - 1);
                    let p00 = ((sy0 * w + sx0) * 4) as usize;
                    let p10 = ((sy0 * w + sx1) * 4) as usize;
                    let p01 = ((sy1 * w + sx0) * 4) as usize;
                    let p11 = ((sy1 * w + sx1) * 4) as usize;
                    let dst = ((y * nw + x) * 4) as usize;
                    for c in 0..4 {
                        let sum = u32::from(prev[p00 + c])
                            + u32::from(prev[p10 + c])
                            + u32::from(prev[p01 + c])
                            + u32::from(prev[p11 + c]);
                        next[dst + c] = ((sum + 2) / 4) as u8;
                    }
                }
            }
            mips.push(next);
            w = nw;
            h = nh;
        }
        Self {
            width,
            height,
            mips,
        }
    }
}

fn candidate_texture_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let rels = [
        "port_mounts/oracle-runs/ue59-fluidflux/exports/textures",
        "port_mounts/port-archives/fluid-flux/scene/textures",
    ];
    for r in rels {
        let p1 = PathBuf::from(r);
        if p1.is_dir() {
            dirs.push(p1);
        }
        let p2 = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(r);
        if p2.is_dir() && !dirs.iter().any(|d| d == &p2) {
            dirs.push(p2);
        }
    }
    dirs
}

/// Find an extracted FluidFlux PNG by any of its known filenames across oracle & archive mounts.
pub fn find_fluidflux_texture_file(candidates: &[&str]) -> Option<PathBuf> {
    let dirs = candidate_texture_dirs();
    for dir in &dirs {
        for name in candidates {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Decode a PNG from disk (downscaling > `max_dim` with Triangle filter) and build its mip chain.
pub fn load_png_with_mips(candidates: &[&str], max_dim: u32, fallback: [u8; 4]) -> DecodedMipImage {
    let Some(path) = find_fluidflux_texture_file(candidates) else {
        return DecodedMipImage::solid(fallback);
    };
    let Ok(img) = image::open(&path) else {
        return DecodedMipImage::solid(fallback);
    };
    let (w, h) = (img.width(), img.height());
    let rgba = if w > max_dim || h > max_dim {
        let scale = (max_dim as f32 / w.max(h) as f32).min(1.0);
        let nw = ((w as f32 * scale).round() as u32).max(1);
        let nh = ((h as f32 * scale).round() as u32).max(1);
        img.resize_exact(nw, nh, image::imageops::FilterType::Triangle)
            .to_rgba8()
    } else {
        img.to_rgba8()
    };
    let (fw, fh) = rgba.dimensions();
    DecodedMipImage::from_rgba8(fw, fh, rgba.into_raw())
}

/// Load a raw (un-mipped) RGBA8 image for Niagara flipbooks/atlases.
pub fn load_png_rgba8(candidates: &[&str], max_dim: u32) -> Option<(Vec<u8>, u32, u32)> {
    let path = find_fluidflux_texture_file(candidates)?;
    let img = image::open(&path).ok()?;
    let (w, h) = (img.width(), img.height());
    let rgba = if w > max_dim || h > max_dim {
        let scale = (max_dim as f32 / w.max(h) as f32).min(1.0);
        let nw = ((w as f32 * scale).round() as u32).max(1);
        let nh = ((h as f32 * scale).round() as u32).max(1);
        img.resize_exact(nw, nh, image::imageops::FilterType::Triangle)
            .to_rgba8()
    } else {
        img.to_rgba8()
    };
    let (fw, fh) = rgba.dimensions();
    Some((rgba.into_raw(), fw, fh))
}

pub fn upload_mip_texture(
    device: &Device,
    queue: &Queue,
    label: &str,
    img: &DecodedMipImage,
    srgb: bool,
) -> (Texture, TextureView) {
    let format = if srgb {
        TextureFormat::Rgba8UnormSrgb
    } else {
        TextureFormat::Rgba8Unorm
    };
    let tex = device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: img.width,
            height: img.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: img.mips.len() as u32,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut mw = img.width;
    let mut mh = img.height;
    for (level, data) in img.mips.iter().enumerate() {
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &tex,
                mip_level: level as u32,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            data,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(mw * 4),
                rows_per_image: Some(mh),
            },
            Extent3d {
                width: mw,
                height: mh,
                depth_or_array_layers: 1,
            },
        );
        mw = (mw / 2).max(1);
        mh = (mh / 2).max(1);
    }
    let view = tex.create_view(&Default::default());
    (tex, view)
}

// ============================================================================
// 2. FluidFlux Extracted Landscape + Water + Niagara Texture Bank
// ============================================================================

/// GPU texture bank holding all extracted UE 5.9 FluidFlux landscape, water, foam, and caustics textures.
#[derive(Debug)]
pub struct FluidFluxEnvTextures {
    pub _textures: Vec<Texture>,
    pub cliff_d: TextureView,
    pub cliff_n: TextureView,
    pub sand_d: TextureView,
    pub sand_n: TextureView,
    pub sand_detail_n: TextureView,
    pub grass_d: TextureView,
    pub grass_n: TextureView,
    pub detail_wave_n: TextureView,
    /// `M_FluxSurfaceOver` `Material_Texture2D_6` (foam UV distortion noise).
    pub flux_noise: TextureView,
    pub seafoam_nsh: TextureView,
    pub wave_foam: TextureView,
    pub wave_foam_n: TextureView,
    pub caustics_wave: TextureView,
    pub caustics_anim: TextureView,
    pub pbr_sampler: Sampler,
    pub loaded_real_count: usize,
}

impl FluidFluxEnvTextures {
    pub fn load(device: &Device, queue: &Queue) -> Self {
        let mut textures = Vec::new();
        let mut loaded_real_count = 0usize;

        let mut load_tex =
            |label: &str, names: &[&str], srgb: bool, fallback: [u8; 4]| -> TextureView {
                let img = load_png_with_mips(names, MAX_GPU_TEX_DIM, fallback);
                if img.width > 1 {
                    loaded_real_count += 1;
                }
                let (t, v) = upload_mip_texture(device, queue, label, &img, srgb);
                textures.push(t);
                v
            };

        let cliff_d = load_tex(
            "T_CliffRockTile_03_D",
            &[
                "Demo__Environment__Landscape__Rocks__T_CliffRockTile_03_D.png",
                "83_T_CliffRockTile_03_D.png",
            ],
            true,
            [62, 64, 68, 255],
        );
        let cliff_n = load_tex(
            "T_CliffRock_03_N",
            &[
                "Demo__Environment__Landscape__Rocks__T_CliffRock_03_N.png",
                "Demo__Environment__Landscape__Rocks__T_CliffRockTile_03_N.png",
                "84_T_CliffRock_03_N.png",
            ],
            false,
            [128, 128, 255, 255],
        );
        let sand_d = load_tex(
            "T_Sand_D",
            &["Demo__Environment__Landscape__Sand__T_Sand_D.png"],
            true,
            [188, 165, 130, 255],
        );
        let sand_n = load_tex(
            "T_Sand_NAC",
            &[
                "Demo__Environment__Landscape__Sand__T_Sand_NAC.png",
                "90_T_Sand_NAC.png",
            ],
            false,
            [128, 128, 255, 255],
        );
        let sand_detail_n = load_tex(
            "T_Detail_N_01",
            &["Demo__Environment__Landscape__Sand__T_Detail_N_01.png"],
            false,
            [128, 128, 255, 255],
        );
        let grass_d = load_tex(
            "T_GroundGrass_D",
            &[
                "Demo__Environment__Landscape__Grass__T_GroundGrass_D.png",
                "73_T_GroundGrass_D.png",
            ],
            true,
            [68, 96, 46, 255],
        );
        let grass_n = load_tex(
            "T_GroundGrass_N",
            &[
                "Demo__Environment__Landscape__Grass__T_GroundGrass_N.png",
                "74_T_GroundGrass_N.png",
            ],
            false,
            [128, 128, 255, 255],
        );
        let detail_wave_n = load_tex(
            "T_DetailWaveTexture_01",
            &[
                "Surface__Materials__Textures__T_DetailWaveTexture_01.png",
                "597_T_DetailWaveTexture_01.png",
            ],
            false,
            [128, 128, 255, 255],
        );
        let flux_noise = load_tex(
            "T_Turbulence",
            &["Surface__Materials__Textures__T_Turbulence.png"],
            false,
            [128, 128, 128, 128],
        );
        let seafoam_nsh = load_tex(
            "T_Seafoam_03_NSH",
            &["Surface__Materials__Textures__T_Seafoam_03_NSH.png"],
            false,
            [128, 128, 200, 180],
        );
        let wave_foam = load_tex(
            "T_WaveFoam",
            &["Demo__Environment__Splash__Materials__T_WaveFoam.png"],
            true,
            [235, 240, 244, 255],
        );
        let wave_foam_n = load_tex(
            "T_WaveFoam_N",
            &[
                "Demo__Environment__Splash__Materials__T_WaveFoam_N.png",
                "152_T_WaveFoam_N.png",
            ],
            false,
            [128, 128, 255, 255],
        );
        let caustics_wave = load_tex(
            "T_CausticsWave_01",
            &[
                "Demo__Environment__Dust__T_CausticsWave_01.png",
                "50_T_CausticsWave_01.png",
            ],
            false,
            [180, 180, 180, 255],
        );
        let caustics_anim = load_tex(
            "T_CausticsAnimation_01",
            &["Surface__Materials__Textures__T_CausticsAnimation_01.png"],
            false,
            [40, 40, 40, 255],
        );

        let pbr_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("FluidFlux Aniso Repeat Sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        Self {
            _textures: textures,
            cliff_d,
            cliff_n,
            sand_d,
            sand_n,
            sand_detail_n,
            grass_d,
            grass_n,
            detail_wave_n,
            flux_noise,
            seafoam_nsh,
            wave_foam,
            wave_foam_n,
            caustics_wave,
            caustics_anim,
            pbr_sampler,
            loaded_real_count,
        }
    }
}

// ============================================================================
// 3. Full-Detail Instanced PBR + Normal-Map + Shadow-Casting Static Mesh Pass
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PbrPropVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

impl PbrPropVertex {
    const ATTRIBS: [VertexAttribute; 3] = [
        VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: VertexFormat::Float32x3,
        },
        VertexAttribute {
            offset: 12,
            shader_location: 1,
            format: VertexFormat::Float32x3,
        },
        VertexAttribute {
            offset: 24,
            shader_location: 2,
            format: VertexFormat::Float32x2,
        },
    ];
    const LAYOUT: VertexBufferLayout<'static> = VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as u64,
        step_mode: VertexStepMode::Vertex,
        attributes: &Self::ATTRIBS,
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PbrInstanceRaw {
    col0: [f32; 4],
    col1: [f32; 4],
    col2: [f32; 4],
    col3: [f32; 4],
    /// xyz = tint multiplier, w = material flags (1.0 = rock w/ moss+wetness, 2.0 = foliage, 0.0 = generic)
    tint_flags: [f32; 4],
}

impl PbrInstanceRaw {
    const ATTRIBS: [VertexAttribute; 5] = [
        VertexAttribute {
            offset: 0,
            shader_location: 3,
            format: VertexFormat::Float32x4,
        },
        VertexAttribute {
            offset: 16,
            shader_location: 4,
            format: VertexFormat::Float32x4,
        },
        VertexAttribute {
            offset: 32,
            shader_location: 5,
            format: VertexFormat::Float32x4,
        },
        VertexAttribute {
            offset: 48,
            shader_location: 6,
            format: VertexFormat::Float32x4,
        },
        VertexAttribute {
            offset: 64,
            shader_location: 7,
            format: VertexFormat::Float32x4,
        },
    ];
    const LAYOUT: VertexBufferLayout<'static> = VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as u64,
        step_mode: VertexStepMode::Instance,
        attributes: &Self::ATTRIBS,
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PbrFrameUniform {
    view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    eye_time: [f32; 4],
    sun_water_y: [f32; 4],     // xyz = sun dir, w = sea/plunge water_y
    wf_spray_pos: [f32; 4],    // xyz = waterfall plunge center, w = spray_radius
    mat_params: [f32; 4],      // x = shadow_bias, y = shadow_texel, z = fog_density, w = unused
    flux_wet_domain: [f32; 4], // [center_x, center_z, size_x, size_z]
    flux_wet_meta: [f32; 4],   // [enabled (0.0 or 1.0), u_along_neg_z (0.0 or 1.0), top_y_m, 0.0]
}

const FULL_PBR_PROPS_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct FrameU {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    sun_water_y: vec4<f32>,
    wf_spray_pos: vec4<f32>,
    mat_params: vec4<f32>,
    flux_wet_domain: vec4<f32>,
    flux_wet_meta: vec4<f32>,
};

@group(0) @binding(0) var<uniform> fu: FrameU;
@group(0) @binding(1) var shadow_tex: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
@group(0) @binding(3) var detail_rock_n_tex: texture_2d<f32>;
@group(0) @binding(4) var detail_rock_samp: sampler;
@group(0) @binding(5) var caustics_tex: texture_2d<f32>;
@group(0) @binding(6) var flux_wet_tex: texture_2d<f32>;

@group(1) @binding(0) var albedo_tex: texture_2d<f32>;
@group(1) @binding(1) var normal_tex: texture_2d<f32>;
@group(1) @binding(2) var pbr_samp: sampler;

// Group 2: Nanite Cluster-DAG GPU-Driven Vertex-Pulling Buffers (1 single draw_indirect per material!)
struct NaniteVertex {
    pos: vec3<f32>,
    nx: f32,
    ny: f32,
    nz: f32,
    u: f32,
    v: f32,
};
struct NaniteInstance {
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    m3: vec4<f32>,
    tint_flags: vec4<f32>,
    mesh_info: vec4<u32>,
};
struct NaniteVisibleDraw {
    instance_index: u32,
    cluster_index: u32,
    lod_level: u32,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    draw_flags: u32,
    reserved: u32,
};

@group(2) @binding(0) var<storage, read> nanite_verts: array<NaniteVertex>;
@group(2) @binding(1) var<storage, read> nanite_indices: array<u32>;
@group(2) @binding(2) var<storage, read> nanite_instances: array<NaniteInstance>;
@group(2) @binding(3) var<storage, read> nanite_visible_draws: array<NaniteVisibleDraw>;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    @location(7) tint_flags: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) shadow_pos: vec4<f32>,
    @location(4) tint_flags: vec4<f32>,
};

fn safe_norm(v: vec3<f32>, fb: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(fb, v * inverseSqrt(l2), l2 > 1e-8);
}

fn animate_local_pos(local_pos: vec3<f32>, world_origin: vec3<f32>, flags: f32, t: f32) -> vec3<f32> {
    var p = local_pos;
    // Swaying palm fronds & underwater kelp (flags ~ 2.0)
    if (flags >= 1.5 && flags < 2.5) {
        let sway_h = clamp(max(local_pos.y, 0.0) * 0.25, 0.0, 1.4);
        let phase = t * 1.9 + world_origin.x * 0.37 + world_origin.z * 0.29;
        p.x += sin(phase + local_pos.y * 0.6) * 0.14 * sway_h;
        p.z += cos(phase * 0.83 + local_pos.y * 0.5) * 0.10 * sway_h;
    } else if (flags >= 2.5 && flags < 3.5) {
        // Swimming fish lateral tail undulation (flags ~ 3.0)
        let phase = t * 8.5 + world_origin.x * 1.3 + world_origin.z * 1.1;
        let tail_w = clamp(abs(local_pos.x) * 2.2 + abs(local_pos.z) * 1.5, 0.0, 1.0);
        p.z += sin(phase + local_pos.x * 5.0) * 0.06 * tail_w;
    }
    return p;
}

@vertex
fn vs_shadow(in: VertIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let lp = animate_local_pos(in.pos, in.m3.xyz, in.tint_flags.w, fu.eye_time.w);
    let wp = (model * vec4<f32>(lp, 1.0)).xyz;
    return fu.light_view_proj * vec4<f32>(wp, 1.0);
}

@vertex
fn vs_nanite_shadow(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> @builtin(position) vec4<f32> {
    let draw = nanite_visible_draws[iid];
    if (vid >= draw.index_count) {
        return vec4<f32>(0.0, 0.0, -2.0, 1.0);
    }
    let idx = nanite_indices[draw.first_index + vid];
    let v = nanite_verts[u32(i32(idx) + draw.base_vertex)];
    let inst = nanite_instances[draw.instance_index];
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let wp = (model * vec4<f32>(v.pos, 1.0)).xyz;
    return fu.light_view_proj * vec4<f32>(wp, 1.0);
}

@vertex
fn vs_pbr(in: VertIn) -> VertOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let lp = animate_local_pos(in.pos, in.m3.xyz, in.tint_flags.w, fu.eye_time.w);
    let wp = (model * vec4<f32>(lp, 1.0)).xyz;
    // Transform normal safely for non-uniform scale via adjugate / inverse-transpose approximation
    let sx = max(dot(in.m0.xyz, in.m0.xyz), 1e-5);
    let sy = max(dot(in.m1.xyz, in.m1.xyz), 1e-5);
    let sz = max(dot(in.m2.xyz, in.m2.xyz), 1e-5);
    let wn = safe_norm(
        in.m0.xyz * (in.normal.x / sx) + in.m1.xyz * (in.normal.y / sy) + in.m2.xyz * (in.normal.z / sz),
        vec3<f32>(0.0, 1.0, 0.0),
    );
    let clip = fu.view_proj * vec4<f32>(wp, 1.0);
    let spos = fu.light_view_proj * vec4<f32>(wp + wn * 0.08, 1.0);
    return VertOut(clip, wp, wn, in.uv, spos, in.tint_flags);
}

@vertex
fn vs_nanite_pbr(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VertOut {
    let draw = nanite_visible_draws[iid];
    if (vid >= draw.index_count) {
        return VertOut(
            vec4<f32>(0.0, 0.0, -2.0, 1.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec2<f32>(0.0),
            vec4<f32>(0.0),
            vec4<f32>(1.0),
        );
    }
    let idx = nanite_indices[draw.first_index + vid];
    let v = nanite_verts[u32(i32(idx) + draw.base_vertex)];
    let inst = nanite_instances[draw.instance_index];
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let wp = (model * vec4<f32>(v.pos, 1.0)).xyz;
    let sx = max(dot(inst.m0.xyz, inst.m0.xyz), 1e-5);
    let sy = max(dot(inst.m1.xyz, inst.m1.xyz), 1e-5);
    let sz = max(dot(inst.m2.xyz, inst.m2.xyz), 1e-5);
    let wn = safe_norm(
        inst.m0.xyz * (v.nx / sx) + inst.m1.xyz * (v.ny / sy) + inst.m2.xyz * (v.nz / sz),
        vec3<f32>(0.0, 1.0, 0.0),
    );
    let clip = fu.view_proj * vec4<f32>(wp, 1.0);
    let spos = fu.light_view_proj * vec4<f32>(wp + wn * 0.08, 1.0);
    return VertOut(clip, wp, wn, vec2<f32>(v.u, v.v), spos, inst.tint_flags);
}

fn sample_pcf_shadow(shadow_pos: vec4<f32>, ndotl: f32) -> f32 {
    let proj = shadow_pos.xyz / max(shadow_pos.w, 1e-5);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }
    let bias = max(fu.mat_params.x * (1.0 - ndotl), fu.mat_params.x * 0.25);
    let texel = fu.mat_params.y;
    var acc = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            acc += textureSampleCompareLevel(
                shadow_tex,
                shadow_samp,
                uv + vec2<f32>(f32(dx), f32(dy)) * texel,
                proj.z - bias,
            );
        }
    }
    return acc * (1.0 / 9.0);
}

fn perturb_normal(N: vec3<f32>, world_pos: vec3<f32>, uv: vec2<f32>, n_sample: vec3<f32>, strength: f32) -> vec3<f32> {
    let dp1 = dpdx(world_pos);
    let dp2 = dpdy(world_pos);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, N);
    let dp1perp = cross(N, dp1);
    let T = dp2perp * duv1.x + dp1perp * duv2.x;
    let B = dp2perp * duv1.y + dp1perp * duv2.y;
    let invmax = inverseSqrt(max(max(dot(T, T), dot(B, B)), 1e-8));
    let tn = vec3<f32>((n_sample.x * 2.0 - 1.0) * strength, (n_sample.y * 2.0 - 1.0) * strength, max(n_sample.z * 2.0 - 1.0, 0.05));
    return safe_norm(T * (tn.x * invmax) + B * (tn.y * invmax) + N * tn.z, N);
}

fn ggx_ndf(ndh: f32, rough: f32) -> f32 {
    let a = max(rough * rough, 0.002);
    let a2 = a * a;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d + 1e-6);
}

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.yzx + vec3<f32>(33.33));
    return fract((q.x + q.y) * q.z);
}

fn value_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

// VisibilityBase(0.1) + |v| * VisibilityVelocityScale / 1000 at a nominal 2 m/s; gain matches fs_terrain.
// Guess: brightness trim for photoscan rock albedo (see fs_pbr rock branch).
const ROCK_ALBEDO_GAIN: f32 = 1.50;
const CAUSTICS_PROP_VISIBILITY: f32 = 0.24;
const CAUSTICS_LIGHT_GAIN: f32 = 1.0;
// Same constants as fs_terrain in fluid_flux_v2.rs.
const CAUSTICS_ANIMATION_SPEED: f32 = -0.5;
const CAUSTICS_UV_SCALE: f32 = 0.0034;

// VT_CausticsAnimation_01: 4x4 atlas of 16 tileable 256^2 slices looping along W (see fs_terrain).
fn caustics_slice(uv: vec2<f32>, slice: f32, lod: f32) -> vec3<f32> {
    let inset = 0.5 * exp2(lod) / 256.0;
    let cell = clamp(fract(uv), vec2<f32>(inset), vec2<f32>(1.0 - inset));
    let origin = vec2<f32>(slice % 4.0, floor(slice * 0.25));
    return textureSampleLevel(caustics_tex, detail_rock_samp, (origin + cell) * 0.25, lod).rgb;
}

fn caustics_volume(uv: vec2<f32>, w: f32, lod_in: f32) -> vec3<f32> {
    let lod = clamp(lod_in, 0.0, 4.0);
    let fw = fract(w) * 16.0;
    let s0 = floor(fw);
    let s1 = (s0 + 1.0) % 16.0;
    return mix(caustics_slice(uv, s0, lod), caustics_slice(uv, s1, lod), fw - s0);
}

@fragment
fn fs_pbr(in: VertOut) -> @location(0) vec4<f32> {
    let sun_dir = safe_norm(fu.sun_water_y.xyz, vec3<f32>(0.4, 0.8, 0.4));
    let V = safe_norm(fu.eye_time.xyz - in.world_pos, vec3<f32>(0.0, 1.0, 0.0));
    let geom_N = safe_norm(in.world_normal, vec3<f32>(0.0, 1.0, 0.0));

    let alb_s = textureSample(albedo_tex, pbr_samp, in.uv);
    let norm_s = textureSample(normal_tex, pbr_samp, in.uv);

    let flags = in.tint_flags.w;
    let is_rock = flags > 0.5 && flags < 1.5;
    let is_foliage = flags >= 1.5 && flags < 2.5;
    let is_manny_shell = flags >= 3.5 && flags < 4.5;
    let is_manny_joints = flags >= 4.5 && flags < 5.5;

    // Alpha-cutout for palm leaves & foliage cards
    if (is_foliage && alb_s.a < 0.35) {
        discard;
    }

    let normal_strength = select(1.0, 1.42, is_rock);
    var N = perturb_normal(geom_N, in.world_pos, in.uv, norm_s.rgb, normal_strength);

    // M_Photoscan_Master DetailNormal: dual-scale world-space triplanar rock fracture & basalt grain
    // (0.45 m macro crack strata + 0.11 m basalt grain blended via abs(N)^4) keeps 5x-10x scaled
    // boulders AND close-up cliff ledges razor-sharp with zero UV blur (matching UE 5.9 FluidFlux!).
    var detail_crevice = 0.0;
    var tri_moss_var = 0.5;
    var rock_micro_alb = 1.0;
    var rock_micro_tint = vec3<f32>(1.0);
    var rock_micro_rough = 0.0;
    if (is_rock) {
        let w = pow(abs(geom_N), vec3<f32>(4.0));
        let wn = w / max(w.x + w.y + w.z, 1e-4);

        // Scale 1: 0.45 m macro crack strata (full 3-axis triplanar)
        let macro_scale = 0.45;
        let dn_x = textureSample(detail_rock_n_tex, detail_rock_samp, in.world_pos.zy * macro_scale).rgb * 2.0 - vec3<f32>(1.0);
        let dn_y = textureSample(detail_rock_n_tex, detail_rock_samp, in.world_pos.xz * macro_scale).rgb * 2.0 - vec3<f32>(1.0);
        let dn_z = textureSample(detail_rock_n_tex, detail_rock_samp, in.world_pos.xy * macro_scale).rgb * 2.0 - vec3<f32>(1.0);
        let d_macro_raw = vec3<f32>(0.0, dn_x.y, dn_x.x) * wn.x
                        + vec3<f32>(dn_y.x, 0.0, dn_y.y) * wn.y
                        + vec3<f32>(dn_z.x, dn_z.y, 0.0) * wn.z;

        // Scale 2: 0.11 m fine basalt fracture grain (full 3-axis triplanar + non-repeating 3D mineral grain)
        let grain_scale = 2.05;
        let fg_x = textureSample(detail_rock_n_tex, detail_rock_samp, in.world_pos.zy * grain_scale + vec2<f32>(0.37, 0.71)).rgb * 2.0 - vec3<f32>(1.0);
        let fg_y = textureSample(detail_rock_n_tex, detail_rock_samp, in.world_pos.xz * grain_scale + vec2<f32>(0.61, 0.19)).rgb * 2.0 - vec3<f32>(1.0);
        let fg_z = textureSample(detail_rock_n_tex, detail_rock_samp, in.world_pos.xy * grain_scale + vec2<f32>(0.23, 0.53)).rgb * 2.0 - vec3<f32>(1.0);
        let d_grain_raw = vec3<f32>(0.0, fg_x.y, fg_x.x) * wn.x
                        + vec3<f32>(fg_y.x, 0.0, fg_y.y) * wn.y
                        + vec3<f32>(fg_z.x, fg_z.y, 0.0) * wn.z;

        let n_strata = value_noise3(in.world_pos * (1.0 / 0.45));
        let p_grain = in.world_pos * (1.0 / 0.11);
        let n_grain = value_noise3(p_grain);
        let gx = value_noise3(p_grain + vec3<f32>(0.35, 0.0, 0.0)) - n_grain;
        let gy = value_noise3(p_grain + vec3<f32>(0.0, 0.35, 0.0)) - n_grain;
        let gz = value_noise3(p_grain + vec3<f32>(0.0, 0.0, 0.35)) - n_grain;
        let g3 = vec3<f32>(gx, gy, gz);
        let d_grain_3d = g3 - N * dot(g3, N);

        let d_macro = d_macro_raw - N * dot(d_macro_raw, N);
        let d_grain = d_grain_raw - N * dot(d_grain_raw, N);
        N = safe_norm(N + d_macro * 0.86 + d_grain * 0.42 + d_grain_3d * 0.24, N);

        detail_crevice = clamp(length(d_macro) * 0.60 + length(d_grain) * 0.24, 0.0, 0.58);
        tri_moss_var = clamp(0.5 + dn_y.x * 0.32 + (n_strata - 0.5) * 0.42 + (n_grain - 0.5) * 0.24, 0.0, 1.0);
        rock_micro_alb = clamp(
            mix(0.76, 1.20, n_strata) * mix(0.86, 1.16, n_grain) * (1.0 - length(d_macro) * 0.26),
            0.52,
            1.36,
        );
        rock_micro_tint = mix(vec3<f32>(0.95, 0.98, 1.03), vec3<f32>(1.06, 1.01, 0.94), n_grain);
        rock_micro_rough = (n_grain - 0.5) * 0.20 + (n_strata - 0.5) * 0.14 + length(d_macro) * 0.12;
    }

    // Deep sculptural basalt crevice contrast (matching Windows UE5 win_waterfall_15s/140s.png!)
    let normal_dev = clamp(1.0 - max(dot(N, geom_N), 0.0), 0.0, 1.0);
    let up_occ = 0.45 + 0.55 * clamp(geom_N.y * 0.5 + 0.5, 0.0, 1.0);
    let cavity_ao = clamp(up_occ * (1.0 - normal_dev * 0.55 - detail_crevice * 0.45), 0.20, 1.0);

    // Photoscan rocks store color in RGB and roughness in Alpha (`_D_CC_R`); contrast-shaped basalt base
    var albedo = alb_s.rgb * in.tint_flags.rgb;
    var roughness = select(0.68, clamp(mix(0.44, 0.88, alb_s.a) + rock_micro_rough, 0.22, 0.96), is_rock);
    var metallic = 0.02;
    if (is_manny_shell) {
        roughness = 0.28;
        metallic = 0.08;
    } else if (is_manny_joints) {
        roughness = 0.45;
        metallic = 0.25;
    }

    var wet_band = 0.0;
    var wet = 0.0;
    var live_wet = 0.0;
    var live_foam_splash = 0.0;
    var moss_mask = 0.0;
    let water_y = fu.sun_water_y.w;
    let h_above_w = in.world_pos.y - water_y;
    let depth_below_water = max(water_y - in.world_pos.y, 0.0);
    let under_w = smoothstep(0.0, 0.18, depth_below_water);

    // Sample live FluidFluxExactGpu HeightWet / flux_foam_tex (.g = wetness_mask, .r = foam_density)
    if (fu.flux_wet_meta.x > 0.5) {
        let cx = fu.flux_wet_domain.x;
        let cz = fu.flux_wet_domain.y;
        let sx = max(fu.flux_wet_domain.z, 1e-3);
        let sz = max(fu.flux_wet_domain.w, 1e-3);
        let wet_uv = select(
            vec2<f32>(0.5 + (in.world_pos.x - cx) / sx, 0.5 + (in.world_pos.z - cz) / sz),
            vec2<f32>(0.5 - (in.world_pos.z - cz) / sz, 0.5 + (in.world_pos.x - cx) / sx),
            fu.flux_wet_meta.y > 0.5,
        );
        let edge_u = smoothstep(0.01, 0.04, wet_uv.x) * (1.0 - smoothstep(0.96, 0.99, wet_uv.x));
        let edge_v = smoothstep(0.01, 0.04, wet_uv.y) * (1.0 - smoothstep(0.96, 0.99, wet_uv.y));
        let wet_ceil = select(water_y + 1.35, max(fu.flux_wet_meta.z, water_y + 0.5), fu.flux_wet_meta.y > 0.5);
        let height_mask = 1.0 - smoothstep(wet_ceil - 0.35, wet_ceil + 0.85, in.world_pos.y);
        let dom_mask = edge_u * edge_v * height_mask;
        if (dom_mask > 0.001) {
            let wet_s = textureSampleLevel(
                flux_wet_tex,
                pbr_samp,
                clamp(wet_uv, vec2<f32>(0.005), vec2<f32>(0.995)),
                0.0,
            );
            live_wet = clamp(wet_s.g, 0.0, 1.0) * dom_mask;
            live_foam_splash = clamp(wet_s.r, 0.0, 1.0) * dom_mask;
        }
    }

    if (is_rock) {
        // Sculpted high-contrast volcanic basalt + triplanar world-space mineral micro-variation
        // M_Photoscan_Master (rea_data_assets.json material_instances): only MI_GroundRevealRock001a (mesh 132,
        // flags 1.0) sets Desaturation = 0.5 and TintColor = (1, 0.8, 0.75). MI_GroundRevealRock002 (flags 1.1) and
        // MI_River_Rock_01 (flags 1.2) leave both at the parent defaults (assumed 0 / white), so their scans keep
        // their own colour: River_Rock_01 carries the oracle's yellow-green lichen in its albedo. Desaturate-
        // before-tint order is a guess. ROCK_ALBEDO_GAIN is a guess standing in for our missing Lumen bounce.
        if (flags < 1.05) {
            let rock_luma = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
            albedo = mix(albedo, vec3<f32>(rock_luma), 0.5) * vec3<f32>(1.0, 0.8, 0.75);
        } else {
            // Guess: saturation lift for the untinted scans, offsetting the AgX desaturation so the baked lichen
            // reads as the oracle's yellow-green (oracle mossy boulder sRGB ~ (133,128,86), ours was (135,132,116)).
            let rock_luma = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
            albedo = max(mix(vec3<f32>(rock_luma), albedo, 1.45), vec3<f32>(0.0));
        }
        albedo = albedo * ROCK_ALBEDO_GAIN * rock_micro_alb * rock_micro_tint;

        // Organic world-space noise for patchy cliff moss & non-uniform waterline capillary edge
        let n_macro = value_noise3(in.world_pos * 0.34);
        let n_micro = value_noise3(in.world_pos * 1.42 + vec3<f32>(17.3, 6.1, 11.7));
        let moss_organic = clamp(n_macro * 0.52 + n_micro * 0.26 + tri_moss_var * 0.22, 0.0, 1.0);

        // Darkened, glossy wet rock band along waterline & lower plunge spray zone + live SWE HeightWet
        // (keeps upper dry sunlit cliff ledges bright, sculpted, and photographic!)
        let shore_wet = 1.0 - smoothstep(-0.08, 0.92, h_above_w + (n_macro - 0.5) * 0.22);
        let spray_r = fu.wf_spray_pos.w;
        var spray_wet = 0.0;
        if (spray_r > 0.5) {
            let d_spray = length(in.world_pos - fu.wf_spray_pos.xyz);
            let spray_h = 1.0 - smoothstep(1.5, 9.5, h_above_w);
            spray_wet = (1.0 - smoothstep(spray_r * 0.18, spray_r * 0.72, d_spray)) * spray_h;
        }
        // Spray wetting is weak (guess 0.45, was 0.92): oracle rocks flanking the falls stay light and matte.
        wet_band = clamp(max(shore_wet, spray_wet * 0.45), 0.0, 1.0);
        wet = clamp(max(wet_band, live_wet), 0.0, 1.0);

        // Steep/wet chutes stay bare dark glossy wet basalt; upward-facing dry ledges grow moss + lichen
        let steep_chute = smoothstep(0.54, 0.18, geom_N.y) * smoothstep(0.22, 0.68, wet);
        let chute_suppress = (1.0 - steep_chute * 0.92) * mix(1.0, 0.28, smoothstep(0.45, 0.85, live_wet));

        // Sunlit golden-olive moss on upward basalt ledges (matches win_waterfall_140s.png!)
        let up_ledge = smoothstep(0.52, 0.86, geom_N.y);
        let rock_n_up = smoothstep(0.40, 0.85, N.y);
        // Moss only grows on rock the live HeightWet map reports dry (oracle: submerged river bed is bare grey rock).
        let above_water_moss = smoothstep(0.02, 0.62, h_above_w) * (1.0 - smoothstep(0.05, 0.45, live_wet));
        let raw_moss = clamp(
            up_ledge * mix(0.45, 1.10, rock_n_up) * smoothstep(0.56, 0.84, moss_organic) * above_water_moss * chute_suppress * 0.30,
            0.0,
            0.30,
        );

        // M_Photoscan_Master has no moss layer: the oracle's modest yellow-green on top faces is in the scan
        // albedo. The procedural layer is therefore a thin, rarer olive overlay (coverage 0.30, colours are guesses
        // picked from the oracle waterfall front shot), not a saturated green carpet.
        let moss_deep = vec3<f32>(0.070, 0.082, 0.038);
        let moss_lush = vec3<f32>(0.170, 0.190, 0.078);
        let moss_gold = vec3<f32>(0.300, 0.305, 0.120);
        var moss_col = mix(moss_deep, moss_lush, smoothstep(0.20, 0.75, cavity_ao));
        moss_col = mix(moss_col, moss_gold, smoothstep(0.42, 0.88, n_micro * 0.65 + N.y * 0.35) * 0.74);
        moss_col *= mix(1.0, 0.64, wet);

        // Pale yellow-green & sage Icelandic lichen crust mottling on dry upward rock ledges (win_waterfall_15s.png!)
        let lich_patch = value_noise3(in.world_pos * 0.48 + vec3<f32>(31.1, 12.7, 5.3));
        let lich_c1 = value_noise3(in.world_pos * 1.85 + vec3<f32>(4.7, 9.2, 13.1));
        let lich_c2 = value_noise3(in.world_pos * 4.60 + vec3<f32>(21.3, 3.4, 7.8));
        let lich_field = lich_c1 * 0.58 + lich_c2 * 0.27 + tri_moss_var * 0.15;
        let dry_ledge = smoothstep(0.42, 0.78, geom_N.y) * smoothstep(0.25, 1.05, h_above_w) * (1.0 - smoothstep(0.30, 0.75, wet));
        let lichen_mask = clamp(
            smoothstep(0.56, 0.70, lich_field) * smoothstep(0.42, 0.70, lich_patch) * dry_ledge * 0.42,
            0.0,
            0.42,
        );
        // Dull yellow-green crust (guess from the oracle front shot), far less saturated than before.
        let lichen_chartreuse = vec3<f32>(0.40, 0.41, 0.20);
        let lichen_pale = vec3<f32>(0.48, 0.48, 0.36);
        let lichen_col = mix(lichen_chartreuse, lichen_pale, smoothstep(0.45, 0.85, lich_c2));

        moss_mask = clamp(max(raw_moss, lichen_mask), 0.0, 0.45);
        let veg_col = mix(moss_col, lichen_col, clamp(lichen_mask / max(moss_mask, 1e-4), 0.0, 1.0));

        // Physical porous volcanic basalt wetting strictly where wet > 0.01 (M_Photoscan_Master + M_HeightWetUpdate):
        // rich dark glossy wet stone right at the waterline and steep waterfall chutes (win_waterfall_15s/140s.png!)
        if (wet > 0.01) {
            let bare_wet = wet * (1.0 - moss_mask * 0.55);
            let wet_basalt_tint = mix(vec3<f32>(1.0), vec3<f32>(0.90, 0.95, 1.02), bare_wet * 0.32);
            // Wet darkening 0.72 (guess, was 0.62): oracle wet river-bed rock is mid grey, not near black.
            albedo = albedo * mix(1.0, 0.72, bare_wet) * wet_basalt_tint;
        }
        albedo = mix(albedo, veg_col, moss_mask);

        if (wet > 0.01) {
            let bare_rough = mix(roughness, 0.08, wet);
            let moss_rough = mix(0.80, 0.34, wet);
            roughness = mix(bare_rough, moss_rough, moss_mask);
        } else {
            roughness = mix(roughness, mix(0.80, 0.86, lichen_mask), moss_mask);
        }

        // Subtle downward-trickling water sheen on steep wet cliff faces (natural wet stone, zero blotches!)
        if (abs(N.y) < 0.78 && live_wet > 0.20) {
            let t_flow = fu.eye_time.w;
            let steep_w = smoothstep(0.78, 0.32, abs(N.y)) * smoothstep(0.20, 0.65, live_wet);
            let p_riv1 = vec3<f32>(
                in.world_pos.x * 1.8,
                (in.world_pos.y + t_flow * 2.2) * 0.55,
                in.world_pos.z * 1.8,
            );
            let r0 = value_noise3(p_riv1);
            let rx = value_noise3(p_riv1 + vec3<f32>(0.25, 0.0, 0.0)) - r0;
            let rz = value_noise3(p_riv1 + vec3<f32>(0.0, 0.0, 0.25)) - r0;
            let riv_grad = vec3<f32>(rx, 0.0, rz);
            let riv_tan = riv_grad - N * dot(riv_grad, N);
            let bare_riv = 1.0 - moss_mask * 0.80;
            N = safe_norm(N + riv_tan * (0.08 * steep_w * bare_riv), N);
        }
    } else if (is_manny_shell || is_manny_joints) {
        // Subtle capillary wading wetness line right where Manny meets water
        let manny_wet = smoothstep(0.22, -0.02, h_above_w) * smoothstep(-0.35, 0.0, h_above_w);
        albedo *= mix(1.0, 0.78, manny_wet);
        roughness = mix(roughness, 0.14, manny_wet * 0.55);
    }

    // Prevent strong micro-detail normals from flipping N behind V at grazing angles (zero white edge frost!)
    if (dot(N, V) < 0.12) {
        N = safe_norm(mix(N, geom_N, 0.80), geom_N);
    }

    let ndotl = max(dot(N, sun_dir), 0.0);
    let ndotv = max(dot(N, V), 0.12);
    let geom_ndotv = max(dot(geom_N, V), 0.18);
    let H = safe_norm(sun_dir + V, N);
    let ndoth = max(dot(N, H), 0.0);
    let vdoth = max(dot(V, H), 0.0);

    let shadow = sample_pcf_shadow(in.shadow_pos, max(dot(geom_N, sun_dir), 0.0));

    // Crisp warm-white directional sunlight + Lumen-grade multi-lobe hemisphere GI bounce
    // (sky zenith + atmospheric horizon + warm sunlit rock/ground bounce + plunge water-caustic sky bounce)
    // + Physical Beer-Lambert extinction underwater!
    let sun_col = vec3<f32>(5.15, 4.82, 4.14);
    let sky_zenith = vec3<f32>(0.34, 0.56, 0.92);
    let sky_horizon = vec3<f32>(0.42, 0.56, 0.74);
    let ground_bounce = vec3<f32>(0.28, 0.24, 0.18);

    let beer_trans = exp(-vec3<f32>(0.42, 0.14, 0.16) * depth_below_water);

    let sun_eff = sun_col * beer_trans;
    let up_w = max(N.y, 0.0);
    let down_w = max(-N.y, 0.0);
    let horiz_w = 1.0 - abs(N.y);
    let sky_lobe = sky_zenith * pow(up_w, 0.85)
                 + sky_horizon * (horiz_w * 0.82 + up_w * 0.22);
    let opp_sun_dir = safe_norm(vec3<f32>(-sun_dir.x, -0.25, -sun_dir.z), vec3<f32>(0.0, -1.0, 0.0));
    let bounce_dir_w = 0.55 + 0.45 * clamp(dot(N, opp_sun_dir) * 0.5 + 0.5, 0.0, 1.0);
    let ground_lobe = ground_bounce * (down_w * 1.15 + horiz_w * 0.52) * bounce_dir_w;

    // Upward water-caustic & foaming whitewater sky bounce near waterfall plunge pool (`plunge_pos`)
    var water_caustic_bounce = vec3<f32>(0.0);
    let plunge_r = fu.wf_spray_pos.w;
    if (plunge_r > 0.5) {
        let to_plunge = fu.wf_spray_pos.xyz - in.world_pos;
        let d_plunge = length(to_plunge);
        let plunge_dir = safe_norm(to_plunge, vec3<f32>(0.0, -1.0, 0.0));
        let plunge_atten = (1.0 - smoothstep(plunge_r * 0.15, plunge_r * 1.35, d_plunge))
                         * smoothstep(-1.0, 0.4, h_above_w);
        let face_plunge = clamp(dot(N, plunge_dir) * 0.55 + 0.45, 0.0, 1.0)
                        * (0.45 + 0.55 * smoothstep(0.65, -0.45, N.y));
        let t_cb = fu.eye_time.w;
        let cb_shimmer = 0.88 + 0.12 * sin(in.world_pos.x * 1.7 + t_cb * 2.1) * cos(in.world_pos.z * 1.5 - t_cb * 1.8);
        water_caustic_bounce = vec3<f32>(0.24, 0.44, 0.56) * (plunge_atten * face_plunge * cb_shimmer * 0.85);
    }

    let dry_amb = (sky_lobe + ground_lobe + water_caustic_bounce) * cavity_ao * select(0.72, 0.84 * mix(0.80, 1.0, cavity_ao), is_rock);
    // Deep ocean emerald-teal indirect ambient for submerged rocks (matches win_waterfall_170s.png!)
    let ocean_amb = vec3<f32>(0.022, 0.112, 0.122)
        * (0.45 + 0.55 * clamp(0.5 + 0.5 * N.y, 0.0, 1.0))
        * cavity_ao
        * exp(-0.075 * depth_below_water);
    let hemi_amb = mix(dry_amb, dry_amb * beer_trans * 0.48 + ocean_amb, under_w);

    let f0_dielectric = mix(0.04, 0.06, wet);
    let f0 = mix(vec3<f32>(f0_dielectric), albedo, metallic);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdoth, 5.0);
    let D = ggx_ndf(ndoth, roughness);
    let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    let gv = ndotv / (ndotv * (1.0 - k) + k);
    let gl = ndotl / (ndotl * (1.0 - k) + k);
    // Clamp grazing direct specular cleanly so glossy wet basalt never blows out into white rim frost
    let grazing_clamp = smoothstep(0.04, 0.28, geom_ndotv);
    let spec = min((D * gv * gl * fresnel) / max(4.0 * ndotv * ndotl, 0.025), vec3<f32>(3.2)) * mix(0.65, 1.0, grazing_clamp);
    let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);

    let rock_crevice_pocket = select(1.0, mix(0.80, 1.04, cavity_ao * cavity_ao) * (1.0 - detail_crevice * 0.25), is_rock);
    var color = (kd * albedo * (1.0 / PI) + spec) * sun_eff * ndotl * shadow * select(0.62 + 0.38 * cavity_ao, 0.54 + 0.46 * cavity_ao, is_rock) * rock_crevice_pocket + albedo * hemi_amb;

    // Subtle Lumen sky-dome specular IBL on dry rough minerals & satin Manny armor plates
    if (under_w < 0.85) {
        let R_env = reflect(-V, N);
        let env_sky = mix(
            ground_bounce,
            mix(sky_horizon, sky_zenith, clamp(R_env.y, 0.0, 1.0)),
            smoothstep(-0.25, 0.25, R_env.y),
        );
        let rough_atten = (1.0 - roughness * 0.80) * (1.0 - roughness * 0.80);
        let f_dry = clamp(f0_dielectric + (0.28 - f0_dielectric) * pow(1.0 - geom_ndotv, 4.0), 0.0, 0.24)
                  * grazing_clamp;
        let f_ibl = mix(vec3<f32>(f_dry), f0 + (vec3<f32>(0.34) - f0) * pow(1.0 - geom_ndotv, 4.0) * grazing_clamp, metallic);
        color += env_sky * f_ibl * rough_atten * cavity_ao * (1.0 - under_w) * 0.36;
    }

    // Caustics on upward-facing submerged rock, including the shallow upper river above the cliff lip.
    let upper_river_d = select(
        0.0,
        // Props have no depth field: the HeightWet mask marks the river bed, at a nominal 0.35 m of water.
        0.35 * smoothstep(0.35, 0.78, live_wet) * smoothstep(1.0, 2.5, h_above_w),
        fu.flux_wet_meta.y > 0.5,
    );
    let eff_caustic_d = max(depth_below_water, upper_river_d);
    if (eff_caustic_d > 0.04 && eff_caustic_d < 11.0 && geom_N.y > 0.28) {
        // M_FluxCausticsDecal graph defaults (UE cm): UV = sun.xy * LightDirectionShift(0.008) * depth
        // + world * AdvectionUVScale(0.0045), sine turbulence (0.7 repeats, 0.03), shaping C * (C + 0.3) * 4,
        // depth fade (1 - depth / VisibilityEndDepth(1100))^2. Props have no velocity field: VisibilityBase plus a
        // nominal river speed stands in for the flow visibility term.
        let t = fu.eye_time.w;
        let d_cm = eff_caustic_d * 100.0;
        let c_uv0 = sun_dir.xz * (0.008 * d_cm) + in.world_pos.xz * 100.0 * CAUSTICS_UV_SCALE;
        let cuv = c_uv0 + sin((c_uv0 * 0.7 + vec2<f32>(t * 0.30000001)) * 6.28318548).yx * 0.03;
        let cph3 = fract(vec3<f32>(fract(t * -0.8)) + vec3<f32>(0.0, 0.33333334, 0.66666669));
        let cw3 = (vec3<f32>(1.0) - cos(cph3 * 6.28318548)) * 0.33333334;
        let c_w = t * CAUSTICS_ANIMATION_SPEED + 0.02 * d_cm;
        let c_lod = (0.003 * d_cm) * (0.003 * d_cm);
        let cc = caustics_volume(cuv, c_w + 0.112, c_lod) * cw3.x
               + caustics_volume(cuv + vec2<f32>(0.66000003, 0.33000001), c_w + 0.323, c_lod) * cw3.y
               + caustics_volume(cuv + vec2<f32>(0.33000001, 0.66000003), c_w + 0.6345, c_lod) * cw3.z;
        let c_shaped = cc * (cc + vec3<f32>(0.3)) * 4.0;
        // ShadowFromFoamCover(6): surface foam shadows the bed.
        let c_foam = clamp(3.0 - 6.0 * live_foam_splash, 0.0, 1.0);
        let up_mask = smoothstep(0.28, 0.70, geom_N.y) * c_foam;
        let c_out = 1.0 - clamp(d_cm * 0.000909091, 0.0, 1.0);
        let d_fade = c_out * c_out * clamp((d_cm - 2.0) * 0.0333333, 0.0, 1.0) * up_mask;
        color += c_shaped * sun_col * (d_fade * (0.30 + 0.70 * shadow) * CAUSTICS_PROP_VISIBILITY * CAUSTICS_LIGHT_GAIN);
    }

    // Crisp glossy dark-wet clearcoat sky & sun reflection on wet basalt ledges + steep glistening cliffs
    // (strictly clamped at grazing angles — ZERO white frost!)
    if (wet > 0.01 && under_w < 0.85) {
        let R = reflect(-V, N);
        let sky_refl = mix(vec3<f32>(0.30, 0.46, 0.68), vec3<f32>(0.16, 0.36, 0.70), clamp(R.y, 0.0, 1.0));
        let f_wet = clamp(mix(0.03, 0.065, wet) + 0.34 * pow(1.0 - geom_ndotv, 4.0), 0.0, 0.38) * smoothstep(0.06, 0.36, geom_ndotv);
        let wet_up = mix(smoothstep(-0.25, 0.45, N.y), 1.0, clamp(max(live_wet, wet * 0.60) * 0.70, 0.0, 0.75));
        let bare_gloss = 1.0 - moss_mask * 0.75;
        let cc_D = ggx_ndf(ndoth, mix(0.18, 0.06, wet));
        let cc_f = f0_dielectric + (1.0 - f0_dielectric) * pow(1.0 - vdoth, 5.0);
        let cc_spec = min(cc_D * cc_f * 0.22, 1.6) * ndotl * shadow * mix(0.65, 1.0, grazing_clamp);
        color += sky_refl * f_wet * wet * bare_gloss * wet_up * cavity_ao * (1.0 - under_w) * 0.48;
        color += sun_eff * cc_spec * wet * bare_gloss * (0.55 + 0.45 * cavity_ao) * (1.0 - under_w) * 0.42;
    }

    // Warm foliage subsurface translucency when backlit by sun
    if (is_foliage) {
        let sss = pow(max(dot(-V, sun_dir), 0.0), 3.0) * 0.42;
        color += albedo * sun_eff * sss * (0.4 + 0.6 * shadow);
    }

    // Subtle aerial perspective haze starting beyond 85m (suppressed underwater so Beer-Lambert teal stays pure!)
    let dist = length(fu.eye_time.xyz - in.world_pos);
    let fog_t = (1.0 - exp(-0.00042 * max(dist - 85.0, 0.0))) * (1.0 - under_w * 0.88);
    let fog_col = vec3<f32>(0.42, 0.64, 0.86);
    color = mix(color, fog_col, clamp(fog_t, 0.0, 0.58));

    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
"#;

#[derive(Debug)]
struct NaniteMeshAsset {
    clustered: ClusteredMesh,
    vb_storage: Buffer,
    ib_storage: Buffer,
}

#[derive(Debug)]
struct NaniteActiveCuller {
    culler: NaniteClusterCullerGpu,
    pull_bg: BindGroup,
    shadow_culler: NaniteClusterCullerGpu,
    shadow_pull_bg: BindGroup,
}

#[derive(Debug)]
struct GpuMeshBatch {
    vb: Buffer,
    ib: Buffer,
    index_count: u32,
    mat_bg: BindGroup,
    _albedo_tex: Texture,
    _normal_tex: Texture,
    instance_buf: Buffer,
    instance_capacity: usize,
    instance_count: u32,
    nanite_asset: Option<NaniteMeshAsset>,
    nanite_active: Option<NaniteActiveCuller>,
}

/// Full-detail GPU instanced + Nanite Cluster-DAG GPU-Culled PBR + Normal-Map + Shadow-Map renderer
/// for all FluidFlux `.fpm` props.
#[derive(Debug)]
pub struct FluidFluxFullPbrProps {
    device: Device,
    shadow_tex: Texture,
    pub shadow_view: TextureView,
    pub shadow_sampler: Sampler,
    frame_buf: Buffer,
    shadow_frame_bg: BindGroup,
    frame_bgl: BindGroupLayout,
    frame_bg: BindGroup,
    detail_rock_n_view: TextureView,
    caustics_view: TextureView,
    _dummy_wet_tex: Texture,
    dummy_wet_view: TextureView,
    flux_wet_domain: [f32; 4],
    flux_wet_meta: [f32; 4],
    mat_bgl: BindGroupLayout,
    nanite_pull_bgl: BindGroupLayout,
    pbr_sampler: Sampler,
    shadow_pipe: RenderPipeline,
    nanite_shadow_pipe: RenderPipeline,
    pbr_pipe: RenderPipeline,
    nanite_pbr_pipe: RenderPipeline,
    meshes: HashMap<u32, GpuMeshBatch>,
    queued_instances: HashMap<u32, Vec<PbrInstanceRaw>>,
    queued_models: HashMap<u32, Vec<(Mat4, [f32; 4])>>,
    hiz_pyramid: Option<NaniteHiZPyramid>,
    hiz_view_proj: Option<Mat4>,
    hiz_eye: Option<Vec3>,
    last_cull_camera: Mutex<Option<(u32, u32, Mat4, Vec3)>>,
    pub total_triangles_drawn: usize,
    pub real_material_pairs_loaded: usize,
    pub nanite_clusters_total: usize,
    pub nanite_clusters_visible: usize,
    pub nanite_clusters_hiz_culled: usize,
}

fn prop_material_spec(
    mesh_id: u32,
) -> (
    &'static [&'static str],
    &'static [&'static str],
    [f32; 4],
    [u8; 4],
) {
    // Returns (albedo_candidates, normal_candidates, tint_and_flags, fallback_albedo_rgba)
    // flags: 1.0 = photoscan rock (moss/wetness/roughness-in-alpha), 2.0 = foliage, 0.0 = generic
    match mesh_id {
        132 => (
            &[
                "Demo__Environment__Rocks__Environments__Meshes__GroundRevealRock001__T_GroundRevealRock001a_D_CC_R.png",
                "133_T_GroundRevealRock001a_D_CC_R.png",
            ],
            &[
                "Demo__Environment__Rocks__Environments__Meshes__GroundRevealRock001__T_GroundRevealRock001a_N.png",
                "134_T_GroundRevealRock001a_N.png",
            ],
            [1.02, 1.00, 0.98, 1.0],
            [72, 74, 78, 220],
        ),
        136 => (
            &[
                "Demo__Environment__Rocks__Environments__Meshes__GroundRevealRock002__T_GroundRevealRock002_D_CC_R.png",
                "137_T_GroundRevealRock002_D_CC_R.png",
            ],
            &[
                "Demo__Environment__Rocks__Environments__Meshes__GroundRevealRock002__T_GroundRevealRock002_N.png",
                "138_T_GroundRevealRock002_N.png",
            ],
            [1.02, 1.01, 0.99, 1.1],
            [78, 78, 82, 220],
        ),
        140 => (
            &[
                "Demo__Environment__Rocks__Environments__Meshes__River_Rock_01__T_River_Rock_01_D_CC_R.png",
                "141_T_River_Rock_01_D_CC_R.png",
            ],
            &[
                "Demo__Environment__Rocks__Environments__Meshes__River_Rock_01__T_River_Rock_01_N.png",
                "142_T_River_Rock_01_N.png",
            ],
            [1.02, 1.02, 1.00, 1.2],
            [76, 78, 74, 215],
        ),
        101 | 102 => (
            &[
                "Demo__Environment__Palm__T_PalmTree_D.png",
                "103_T_PalmTree_D.png",
            ],
            &[
                "Demo__Environment__Palm__T_PalmTree_N.png",
                "104_T_PalmTree_N.png",
            ],
            [1.0, 1.0, 1.0, 2.0],
            [52, 94, 38, 255],
        ),
        115 => (
            &[
                "Demo__Environment__Plant__Meshes__T_PlantLeaf_D.png",
                "116_T_PlantLeaf_D.png",
            ],
            &[
                "Demo__Environment__Plant__Meshes__T_PlantLeaf_N.png",
                "117_T_PlantLeaf_N.png",
            ],
            [1.0, 1.0, 1.0, 2.0],
            [48, 92, 36, 255],
        ),
        29 => (
            &[
                "Demo__Environment__Boat__Mesh__T_Boat_A.png",
                "30_T_Boat_A.png",
                "Demo__Environment__Boat__Mesh__T_Wood_D.png",
            ],
            &[
                "Demo__Environment__Boat__Mesh__T_Wood_N.png",
                "32_T_Wood_N.png",
            ],
            [1.85, 1.38, 0.08, 0.0],
            [245, 205, 32, 255],
        ),
        40 => (
            &[
                "Demo__Environment__Crate__Mesh__T_WoodPlank.png",
                "41_T_WoodPlank.png",
            ],
            &[
                "Demo__Environment__Crate__Mesh__T_WoodPlank_N.png",
                "42_T_WoodPlank_N.png",
            ],
            [1.0, 1.0, 1.0, 0.0],
            [110, 76, 46, 255],
        ),
        52 => (
            &["Demo__Environment__Fish__Meshes__T_Fish_01_D.png"],
            &["Demo__Environment__Fish__Meshes__T_Fish_01_N.png"],
            [1.15, 1.05, 0.95, 3.0],
            [195, 128, 56, 255],
        ),
        463 | 9000..=9099 => (
            // Architectural dark brushed steel tunnel frame & ribs (BP_FluxGlassSplineActor)
            &[],
            &[],
            [0.34, 0.38, 0.42, 0.0],
            [74, 82, 92, 96],
        ),
        457 => (
            // Brushed titanium viewing sphere frame ring (BP_FluxGlassSphere)
            &[],
            &[],
            [0.44, 0.48, 0.52, 0.0],
            [98, 106, 114, 72],
        ),
        238 | 239 => (
            // Architectural concrete/stone props in FluxSectionMap cutaway tank
            &[],
            &[],
            [0.82, 0.84, 0.86, 0.0],
            [156, 158, 162, 196],
        ),
        9500 => (
            // Interactive wading/swimming diver avatar (high-visibility neoprene wetsuit accent)
            &[],
            &[],
            [0.22, 0.62, 0.86, 0.0],
            [48, 148, 212, 140],
        ),
        MESH_ID_MANNY_SHELL => (
            // Articulated UE5 Manny mannequin satin pearl-white/light-silver armor plates
            &[],
            &[],
            [0.82, 0.83, 0.85, 4.0],
            [255, 255, 255, 255],
        ),
        MESH_ID_MANNY_JOINTS => (
            // Articulated UE5 Manny mannequin matte charcoal carbon-grey joints/belt/collar
            &[],
            &[],
            [0.16, 0.17, 0.19, 5.0],
            [255, 255, 255, 255],
        ),
        226 => (
            &[
                "Demo__Environment__Landscape__Rocks__T_CliffRockTile_03_D.png",
                "83_T_CliffRockTile_03_D.png",
            ],
            &[
                "Demo__Environment__Landscape__Rocks__T_CliffRock_03_N.png",
                "Demo__Environment__Landscape__Rocks__T_CliffRockTile_03_N.png",
                "84_T_CliffRock_03_N.png",
            ],
            [0.96, 0.96, 0.95, 1.0],
            [68, 70, 72, 230],
        ),
        _ => (
            &[
                "Demo__Environment__Landscape__Rocks__T_CliffRockTile_03_D.png",
                "83_T_CliffRockTile_03_D.png",
            ],
            &[
                "Demo__Environment__Landscape__Rocks__T_CliffRock_03_N.png",
                "Demo__Environment__Landscape__Rocks__T_CliffRockTile_03_N.png",
                "84_T_CliffRock_03_N.png",
            ],
            [0.98, 0.98, 0.97, 1.0],
            [92, 94, 98, 220],
        ),
    }
}

impl FluidFluxFullPbrProps {
    pub fn new(
        device: &Device,
        hdr_format: TextureFormat,
        depth_format: TextureFormat,
        detail_rock_n_view: &TextureView,
        caustics_view: &TextureView,
    ) -> Self {
        let shadow_tex = device.create_texture(&TextureDescriptor {
            label: Some("FluidFlux Directional ShadowMap 2048"),
            size: Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&Default::default());
        let shadow_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("FluidFlux Shadow PCF Sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            compare: Some(CompareFunction::LessEqual),
            ..Default::default()
        });
        let pbr_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("FluidFlux Props Aniso Sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        let frame_buf = device.create_buffer(&BufferDescriptor {
            label: Some("FluidFlux Props Frame Uniform"),
            size: std::mem::size_of::<PbrFrameUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shadow_frame_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("FluidFlux Props Shadow Frame BGL"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let shadow_frame_bg = device.create_bind_group(&BindGroupDescriptor {
            label: Some("FluidFlux Props Shadow Frame BG"),
            layout: &shadow_frame_bgl,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });

        let frame_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("FluidFlux Props Frame BGL"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Comparison),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 6,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let dummy_wet_tex = device.create_texture(&TextureDescriptor {
            label: Some("FluidFlux Dummy HeightWet 1x1"),
            size: Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_wet_view = dummy_wet_tex.create_view(&Default::default());
        let frame_bg = Self::create_frame_bg(
            device,
            &frame_bgl,
            &frame_buf,
            &shadow_view,
            &shadow_sampler,
            detail_rock_n_view,
            &pbr_sampler,
            caustics_view,
            &dummy_wet_view,
        );

        let mat_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("FluidFlux Props Mat BGL"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let nanite_pull_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("FluidFlux Nanite Pull BGL"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("FluidFlux Full PBR Props WGSL"),
            source: ShaderSource::Wgsl(FULL_PBR_PROPS_WGSL.into()),
        });

        let shadow_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("FluidFlux Props Shadow PL"),
            bind_group_layouts: &[Some(&shadow_frame_bgl)],
            immediate_size: 0,
        });
        let shadow_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("FluidFlux Props Shadow Pipeline"),
            layout: Some(&shadow_pl),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: &[Some(PbrPropVertex::LAYOUT), Some(PbrInstanceRaw::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let nanite_shadow_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("FluidFlux Nanite Props Shadow PL"),
            bind_group_layouts: &[
                Some(&shadow_frame_bgl),
                Some(&mat_bgl),
                Some(&nanite_pull_bgl),
            ],
            immediate_size: 0,
        });
        let nanite_shadow_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("FluidFlux Nanite Props Shadow Pipeline"),
            layout: Some(&nanite_shadow_pl),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_nanite_shadow"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let pbr_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("FluidFlux Props PBR PL"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });
        let pbr_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("FluidFlux Props PBR Pipeline"),
            layout: Some(&pbr_pl),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_pbr"),
                buffers: &[Some(PbrPropVertex::LAYOUT), Some(PbrInstanceRaw::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs_pbr"),
                targets: &[Some(ColorTargetState {
                    format: hdr_format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let nanite_pbr_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("FluidFlux Nanite Props PBR PL"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&mat_bgl), Some(&nanite_pull_bgl)],
            immediate_size: 0,
        });
        let nanite_pbr_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("FluidFlux Nanite Props PBR Pipeline"),
            layout: Some(&nanite_pbr_pl),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_nanite_pbr"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs_pbr"),
                targets: &[Some(ColorTargetState {
                    format: hdr_format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            device: device.clone(),
            shadow_tex,
            shadow_view,
            shadow_sampler,
            frame_buf,
            shadow_frame_bg,
            frame_bgl,
            frame_bg,
            detail_rock_n_view: detail_rock_n_view.clone(),
            caustics_view: caustics_view.clone(),
            _dummy_wet_tex: dummy_wet_tex,
            dummy_wet_view,
            flux_wet_domain: [0.0, 0.0, 1.0, 1.0],
            flux_wet_meta: [0.0, 0.0, 0.0, 0.0],
            mat_bgl,
            nanite_pull_bgl,
            pbr_sampler,
            shadow_pipe,
            nanite_shadow_pipe,
            pbr_pipe,
            nanite_pbr_pipe,
            meshes: HashMap::new(),
            queued_instances: HashMap::new(),
            queued_models: HashMap::new(),
            hiz_pyramid: None,
            hiz_view_proj: None,
            hiz_eye: None,
            last_cull_camera: Mutex::new(None),
            total_triangles_drawn: 0,
            real_material_pairs_loaded: 0,
            nanite_clusters_total: 0,
            nanite_clusters_visible: 0,
            nanite_clusters_hiz_culled: 0,
        }
    }

    /// Ensure a full-detail `.fpm` mesh (zero decimation!) and its real Albedo+Normal textures are on GPU.
    pub fn ensure_mesh_uploaded(
        &mut self,
        device: &Device,
        queue: &Queue,
        mesh_id: u32,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        indices: &[u32],
    ) {
        if self.meshes.contains_key(&mesh_id) || positions.is_empty() || indices.is_empty() {
            return;
        }
        let verts: Vec<PbrPropVertex> = (0..positions.len())
            .map(|i| PbrPropVertex {
                pos: positions[i],
                normal: normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            })
            .collect();
        let vb = device.create_buffer_init(&BufferInitDescriptor {
            label: Some(&format!("FluidFlux FullMesh VB {mesh_id}")),
            contents: bytemuck::cast_slice(&verts),
            usage: BufferUsages::VERTEX,
        });
        let ib = device.create_buffer_init(&BufferInitDescriptor {
            label: Some(&format!("FluidFlux FullMesh IB {mesh_id}")),
            contents: bytemuck::cast_slice(indices),
            usage: BufferUsages::INDEX,
        });

        let (alb_names, norm_names, _tint, fallback) = prop_material_spec(mesh_id);
        let alb_img = load_png_with_mips(alb_names, MAX_GPU_TEX_DIM, fallback);
        let norm_img = load_png_with_mips(norm_names, MAX_GPU_TEX_DIM, [128, 128, 255, 255]);
        if alb_img.width > 1 {
            self.real_material_pairs_loaded += 1;
        }
        let (albedo_tex, albedo_view) = upload_mip_texture(
            device,
            queue,
            &format!("FluidFlux Mesh {mesh_id} Albedo"),
            &alb_img,
            true,
        );
        let (normal_tex, normal_view) = upload_mip_texture(
            device,
            queue,
            &format!("FluidFlux Mesh {mesh_id} Normal"),
            &norm_img,
            false,
        );
        let mat_bg = device.create_bind_group(&BindGroupDescriptor {
            label: Some(&format!("FluidFlux Mesh {mesh_id} Mat BG")),
            layout: &self.mat_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&albedo_view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&normal_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&self.pbr_sampler),
                },
            ],
        });

        let init_cap = 32usize;
        let instance_buf = device.create_buffer(&BufferDescriptor {
            label: Some(&format!("FluidFlux Mesh {mesh_id} Instances")),
            size: (init_cap * std::mem::size_of::<PbrInstanceRaw>()) as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Build a Nanite 128-tri Morton Cluster-DAG + 4-level watertight QEM LOD hierarchy for heavy meshes (>= 2K tris)!
        let nanite_asset = if indices.len() / 3 >= 2_000 {
            let build_cfg = ClusterBuildConfig {
                max_lod_levels: 4,
                ..ClusterBuildConfig::default()
            };
            let clustered =
                ClusterDagBuilder::build_with_config(&build_cfg, positions, normals, uvs, indices);
            let vb_storage = device.create_buffer_init(&BufferInitDescriptor {
                label: Some(&format!("Nanite Mesh {mesh_id} Storage VB")),
                contents: bytemuck::cast_slice(&clustered.vertices),
                usage: BufferUsages::STORAGE,
            });
            let ib_storage = device.create_buffer_init(&BufferInitDescriptor {
                label: Some(&format!("Nanite Mesh {mesh_id} Storage IB")),
                contents: bytemuck::cast_slice(&clustered.indices),
                usage: BufferUsages::STORAGE,
            });
            Some(NaniteMeshAsset {
                clustered,
                vb_storage,
                ib_storage,
            })
        } else {
            None
        };

        self.meshes.insert(
            mesh_id,
            GpuMeshBatch {
                vb,
                ib,
                index_count: indices.len() as u32,
                mat_bg,
                _albedo_tex: albedo_tex,
                _normal_tex: normal_tex,
                instance_buf,
                instance_capacity: init_cap,
                instance_count: 0,
                nanite_asset,
                nanite_active: None,
            },
        );
    }

    pub fn remove_mesh(&mut self, mesh_id: u32) {
        self.meshes.remove(&mesh_id);
        self.queued_instances.remove(&mesh_id);
        self.queued_models.remove(&mesh_id);
    }

    pub fn clear_instances(&mut self) {
        for v in self.queued_instances.values_mut() {
            v.clear();
        }
        for v in self.queued_models.values_mut() {
            v.clear();
        }
        for batch in self.meshes.values_mut() {
            batch.instance_count = 0;
            batch.nanite_active = None;
        }
        self.total_triangles_drawn = 0;
        self.nanite_clusters_total = 0;
        self.nanite_clusters_visible = 0;
        self.nanite_clusters_hiz_culled = 0;
        self.hiz_view_proj = None;
        self.hiz_eye = None;
    }

    pub fn push_instance(&mut self, mesh_id: u32, model: Mat4) {
        let (_, _, tint_flags, _) = prop_material_spec(mesh_id);
        let cols = model.to_cols_array_2d();
        self.queued_instances
            .entry(mesh_id)
            .or_default()
            .push(PbrInstanceRaw {
                col0: cols[0],
                col1: cols[1],
                col2: cols[2],
                col3: cols[3],
                tint_flags,
            });
        self.queued_models
            .entry(mesh_id)
            .or_default()
            .push((model, tint_flags));
    }

    pub fn upload_frame(
        &mut self,
        device: &Device,
        queue: &Queue,
        view_proj: Mat4,
        light_view_proj: Mat4,
        eye: Vec3,
        time_s: f32,
        sun_dir: Vec3,
        water_y: f32,
        wf_spray_pos: Vec3,
        wf_spray_radius: f32,
    ) {
        let u = PbrFrameUniform {
            view_proj: view_proj.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            eye_time: [eye.x, eye.y, eye.z, time_s],
            sun_water_y: [sun_dir.x, sun_dir.y, sun_dir.z, water_y],
            wf_spray_pos: [
                wf_spray_pos.x,
                wf_spray_pos.y,
                wf_spray_pos.z,
                wf_spray_radius,
            ],
            mat_params: [0.0022, 1.0 / (SHADOW_MAP_SIZE as f32), 0.0014, 0.0],
            flux_wet_domain: self.flux_wet_domain,
            flux_wet_meta: self.flux_wet_meta,
        };
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&u));

        let mut total_tris = 0usize;
        for (&mesh_id, list) in &self.queued_instances {
            let Some(batch) = self.meshes.get_mut(&mesh_id) else {
                continue;
            };
            batch.instance_count = list.len() as u32;
            if list.is_empty() {
                continue;
            }
            if list.len() > batch.instance_capacity {
                let new_cap = list.len().next_power_of_two().max(32);
                batch.instance_buf = device.create_buffer(&BufferDescriptor {
                    label: Some(&format!("FluidFlux Mesh {mesh_id} Instances")),
                    size: (new_cap * std::mem::size_of::<PbrInstanceRaw>()) as u64,
                    usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                batch.instance_capacity = new_cap;
            }
            queue.write_buffer(&batch.instance_buf, 0, bytemuck::cast_slice(list));
            total_tris += (batch.index_count as usize / 3) * list.len();
        }
        self.total_triangles_drawn = total_tris;

        // Build per-batch NaniteClusterCullerGpu for all active high-poly meshes (>= 2K tris)
        let mut total_cluster_pairs = 0usize;
        for (&mesh_id, models) in &self.queued_models {
            if models.is_empty() {
                continue;
            }
            let Some(batch) = self.meshes.get_mut(&mesh_id) else {
                continue;
            };
            let Some(asset) = &batch.nanite_asset else {
                continue;
            };
            let placements: Vec<(usize, Mat4, [f32; 4], u32)> = models
                .iter()
                .map(|&(model, tint)| {
                    // Disable cluster backface cone culling for foliage cards; rocks use full frustum+cone+LOD!
                    let inst_flags = if tint[3] >= 1.5 && tint[3] < 2.5 {
                        INSTANCE_FLAG_DISABLE_BACKFACE
                    } else {
                        0
                    };
                    (0usize, model, tint, inst_flags)
                })
                .collect();
            let scene = pack_combined_cluster_scene(&[&asset.clustered], &placements);
            if let (Ok(mut culler), Ok(shadow_culler)) = (
                NaniteClusterCullerGpu::new(
                    device,
                    &scene.clusters,
                    &scene.instances,
                    &scene.draw_descs,
                ),
                NaniteClusterCullerGpu::new(
                    device,
                    &scene.clusters,
                    &scene.instances,
                    &scene.draw_descs,
                ),
            ) {
                if let Some(hiz) = &self.hiz_pyramid {
                    culler.bind_hiz(device, hiz);
                }
                total_cluster_pairs += culler.total_draw_descs() as usize;
                let pull_bg = device.create_bind_group(&BindGroupDescriptor {
                    label: Some(&format!("Nanite Mesh {mesh_id} Pull BG")),
                    layout: &self.nanite_pull_bgl,
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: asset.vb_storage.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: asset.ib_storage.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: culler.instances_buffer().as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: culler.visible_draws_buffer().as_entire_binding(),
                        },
                    ],
                });
                let shadow_pull_bg = device.create_bind_group(&BindGroupDescriptor {
                    label: Some(&format!("Nanite Mesh {mesh_id} Shadow Pull BG")),
                    layout: &self.nanite_pull_bgl,
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: asset.vb_storage.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: asset.ib_storage.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: shadow_culler.instances_buffer().as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: shadow_culler.visible_draws_buffer().as_entire_binding(),
                        },
                    ],
                });
                batch.nanite_active = Some(NaniteActiveCuller {
                    culler,
                    pull_bg,
                    shadow_culler,
                    shadow_pull_bg,
                });
            }
        }
        self.nanite_clusters_total = total_cluster_pairs;
        self.hiz_view_proj = None;
        self.hiz_eye = None;
    }

    /// Fast per-frame uniform update (for live 60-120 FPS interactive mode without rebuilding static Nanite DAGs!).
    pub fn update_frame_uniforms(
        &self,
        queue: &Queue,
        view_proj: Mat4,
        light_view_proj: Mat4,
        eye: Vec3,
        time_s: f32,
        sun_dir: Vec3,
        water_y: f32,
        wf_spray_pos: Vec3,
        wf_spray_radius: f32,
    ) {
        let u = PbrFrameUniform {
            view_proj: view_proj.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            eye_time: [eye.x, eye.y, eye.z, time_s],
            sun_water_y: [sun_dir.x, sun_dir.y, sun_dir.z, water_y],
            wf_spray_pos: [
                wf_spray_pos.x,
                wf_spray_pos.y,
                wf_spray_pos.z,
                wf_spray_radius,
            ],
            mat_params: [0.0022, 1.0 / (SHADOW_MAP_SIZE as f32), 0.0014, 0.0],
            flux_wet_domain: self.flux_wet_domain,
            flux_wet_meta: self.flux_wet_meta,
        };
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Fast per-frame update for lightweight dynamic instanced meshes (e.g. buoyant boat, swimming fish school).
    pub fn update_dynamic_instances(
        &mut self,
        device: &Device,
        queue: &Queue,
        mesh_id: u32,
        models: &[Mat4],
    ) {
        let Some(batch) = self.meshes.get_mut(&mesh_id) else {
            return;
        };
        let (_, _, tint_flags, _) = prop_material_spec(mesh_id);
        let raw: Vec<PbrInstanceRaw> = models
            .iter()
            .map(|m| {
                let cols = m.to_cols_array_2d();
                PbrInstanceRaw {
                    col0: cols[0],
                    col1: cols[1],
                    col2: cols[2],
                    col3: cols[3],
                    tint_flags,
                }
            })
            .collect();
        batch.instance_count = raw.len() as u32;
        if raw.is_empty() {
            return;
        }
        if raw.len() > batch.instance_capacity {
            let new_cap = raw.len().next_power_of_two().max(32);
            batch.instance_buf = device.create_buffer(&BufferDescriptor {
                label: Some(&format!("FluidFlux Dynamic Mesh {mesh_id} Instances")),
                size: (new_cap * std::mem::size_of::<PbrInstanceRaw>()) as u64,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            batch.instance_capacity = new_cap;
        }
        queue.write_buffer(&batch.instance_buf, 0, bytemuck::cast_slice(&raw));
    }

    /// Build/update the GPU Hi-Z depth-max mip pyramid from the opaque scene `Depth32Float` buffer
    /// (e.g., `refract_depth_view` right after opaque terrain + PBR props render).
    ///
    /// Automatically uses the viewport dimensions and camera `view_proj` recorded by this frame's
    /// [`Self::encode_nanite_cull`], binds the pyramid to all active Nanite cullers with zero
    /// steady-state allocations, and enables conservative temporal Hi-Z occlusion culling on the
    /// next frame's [`Self::encode_nanite_cull`].
    pub fn update_hiz(&mut self, enc: &mut CommandEncoder, depth_view: &TextureView) {
        let Some((width, height, view_proj, eye)) =
            self.last_cull_camera.lock().ok().and_then(|guard| *guard)
        else {
            return;
        };
        self.update_hiz_with_size(enc, depth_view, width, height, view_proj, eye);
    }

    /// Explicit Hi-Z update overload supplying `(width, height, view_proj, eye)` directly.
    pub fn update_hiz_with_size(
        &mut self,
        enc: &mut CommandEncoder,
        depth_view: &TextureView,
        width: u32,
        height: u32,
        view_proj: Mat4,
        eye: Vec3,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        let hiz = match &mut self.hiz_pyramid {
            Some(existing) => {
                existing.resize_if_needed(&self.device, width, height);
                existing
            }
            None => self
                .hiz_pyramid
                .insert(NaniteHiZPyramid::new(&self.device, width, height)),
        };

        let hiz_id = hiz.id();
        for batch in self.meshes.values_mut() {
            if let Some(nanite) = &mut batch.nanite_active
                && nanite.culler.bound_hiz_id() != Some(hiz_id)
            {
                nanite.culler.bind_hiz(&self.device, hiz);
            }
        }

        hiz.encode_build(&self.device, enc, depth_view);
        self.hiz_view_proj = Some(view_proj);
        self.hiz_eye = Some(eye);
    }

    /// Clear cached Hi-Z temporal history (call on camera teleport or scene cut to prevent
    /// single-frame stale occlusion culling).
    pub fn reset_hiz(&mut self) {
        self.hiz_view_proj = None;
        self.hiz_eye = None;
    }

    /// Whether a valid GPU Hi-Z depth pyramid is primed for the next [`Self::encode_nanite_cull`].
    #[inline]
    #[must_use]
    pub const fn has_valid_hiz(&self) -> bool {
        self.hiz_pyramid.is_some() && self.hiz_view_proj.is_some()
    }

    /// Run GPU compute frustum + backface normal-cone + watertight LOD + optional Hi-Z occlusion
    /// culling across main (`1.35 px`) & shadow (`3.2 px`) Nanite passes.
    pub fn encode_nanite_cull(
        &self,
        queue: &Queue,
        enc: &mut CommandEncoder,
        view_proj: Mat4,
        projection: Mat4,
        eye: Vec3,
        viewport_width: u32,
        viewport_height: u32,
        light_view_proj: Mat4,
        shadow_eye: Vec3,
    ) {
        if let Ok(mut guard) = self.last_cull_camera.lock() {
            *guard = Some((viewport_width, viewport_height, view_proj, eye));
        }

        let main_params = NaniteCullParams {
            view_proj,
            projection,
            camera_pos: eye,
            near_plane: 0.15,
            viewport_width,
            viewport_height,
            pixel_error_threshold: 1.35,
            cull_flags: DEFAULT_CULL_FLAGS,
        };
        let shadow_params = NaniteCullParams {
            view_proj: light_view_proj,
            projection,
            camera_pos: shadow_eye,
            near_plane: 1.0,
            viewport_width: SHADOW_MAP_SIZE,
            viewport_height: SHADOW_MAP_SIZE,
            pixel_error_threshold: 3.2,
            cull_flags: CULL_FLAG_FRUSTUM | CULL_FLAG_LOD,
        };

        // Enable conservative temporal Hi-Z occlusion culling when previous frame's Hi-Z pyramid
        // is valid and camera did not teleport (> 3.0m discontinuity).
        let active_hiz = self.hiz_pyramid.as_ref().and_then(|hiz| {
            let hiz_vp = self.hiz_view_proj?;
            let hiz_eye = self.hiz_eye?;
            if eye.distance(hiz_eye) < 3.0 {
                Some((hiz, hiz_vp))
            } else {
                None
            }
        });

        for batch in self.meshes.values() {
            if let Some(nanite) = &batch.nanite_active {
                if let Some((hiz, hiz_vp)) = active_hiz {
                    nanite.culler.encode_cull_bound_hiz(
                        queue,
                        enc,
                        &main_params,
                        hiz,
                        Some(hiz_vp),
                        0.0015,
                        true,
                    );
                } else {
                    nanite.culler.encode_cull(queue, enc, &main_params);
                }
                nanite.shadow_culler.encode_cull(queue, enc, &shadow_params);
            }
        }
    }

    /// Read back live GPU Nanite cluster survival & Hi-Z occlusion counts for telemetry reporting.
    pub fn readback_nanite_visible_clusters(&mut self, device: &Device, queue: &Queue) -> usize {
        let mut vis = 0usize;
        let mut hiz_culled = 0usize;
        for batch in self.meshes.values() {
            if let Some(nanite) = &batch.nanite_active {
                if let Ok(st) = nanite.culler.stats_readback(device, queue) {
                    vis += st.visible_draws as usize;
                }
                if let Ok(hst) = nanite.culler.hiz_stats_readback(device, queue) {
                    hiz_culled += hst.culled_hiz as usize;
                }
            }
        }
        self.nanite_clusters_visible = vis;
        self.nanite_clusters_hiz_culled = hiz_culled;
        vis
    }

    pub fn draw_shadow_pass<'a>(&'a self, rp: &mut RenderPass<'a>) {
        // 1) Nanite GPU-culled shadow casters (10x fewer shadow triangles on 1.235M-tri cliffs!)
        rp.set_pipeline(&self.nanite_shadow_pipe);
        rp.set_bind_group(0, &self.shadow_frame_bg, &[]);
        for batch in self.meshes.values() {
            if batch.instance_count == 0 {
                continue;
            }
            if let Some(nanite) = &batch.nanite_active {
                rp.set_bind_group(1, &batch.mat_bg, &[]);
                rp.set_bind_group(2, &nanite.shadow_pull_bg, &[]);
                rp.draw_indirect(nanite.shadow_culler.single_draw_indirect_buffer(), 0);
            }
        }

        // 2) Lightweight props (< 2K tris) via standard instancing
        rp.set_pipeline(&self.shadow_pipe);
        rp.set_bind_group(0, &self.shadow_frame_bg, &[]);
        for batch in self.meshes.values() {
            if batch.instance_count == 0 || batch.nanite_active.is_some() {
                continue;
            }
            rp.set_vertex_buffer(0, batch.vb.slice(..));
            rp.set_vertex_buffer(1, batch.instance_buf.slice(..));
            rp.set_index_buffer(batch.ib.slice(..), IndexFormat::Uint32);
            rp.draw_indexed(0..batch.index_count, 0, 0..batch.instance_count);
        }
    }

    pub fn draw_pbr_pass<'a>(&'a self, rp: &mut RenderPass<'a>) {
        // 1) Draw all Nanite-accelerated high-poly cliffs & boulders via 1 GPU-culled draw_indirect per material!
        rp.set_pipeline(&self.nanite_pbr_pipe);
        rp.set_bind_group(0, &self.frame_bg, &[]);
        for batch in self.meshes.values() {
            if batch.instance_count == 0 {
                continue;
            }
            if let Some(nanite) = &batch.nanite_active {
                rp.set_bind_group(1, &batch.mat_bg, &[]);
                rp.set_bind_group(2, &nanite.pull_bg, &[]);
                rp.draw_indirect(nanite.culler.single_draw_indirect_buffer(), 0);
            }
        }

        // 2) Draw lightweight props (< 2K tris: boat, crate, palms) via standard GPU instancing
        rp.set_pipeline(&self.pbr_pipe);
        rp.set_bind_group(0, &self.frame_bg, &[]);
        for batch in self.meshes.values() {
            if batch.instance_count == 0 || batch.nanite_active.is_some() {
                continue;
            }
            rp.set_bind_group(1, &batch.mat_bg, &[]);
            rp.set_vertex_buffer(0, batch.vb.slice(..));
            rp.set_vertex_buffer(1, batch.instance_buf.slice(..));
            rp.set_index_buffer(batch.ib.slice(..), IndexFormat::Uint32);
            rp.draw_indexed(0..batch.index_count, 0, 0..batch.instance_count);
        }
    }

    /// Compute an orthographic directional sun light view-projection matrix centered on `focus`.
    #[must_use]
    pub fn compute_sun_light_view_proj(focus: Vec3, sun_dir: Vec3, half_extent: f32) -> Mat4 {
        let dir = sun_dir.normalize_or(Vec3::new(0.4, 0.8, 0.4));
        let eye = focus + dir * (half_extent * 1.8);
        let up = if dir.y.abs() > 0.96 { Vec3::Z } else { Vec3::Y };
        let f = (focus - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        let view = Mat4::from_cols(
            bevy_math::Vec4::new(s.x, u.x, -f.x, 0.0),
            bevy_math::Vec4::new(s.y, u.y, -f.y, 0.0),
            bevy_math::Vec4::new(s.z, u.z, -f.z, 0.0),
            bevy_math::Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        );
        let proj = bevy_math::proj::orthographic(
            -half_extent,
            half_extent,
            -half_extent,
            half_extent,
            1.0,
            half_extent * 4.0,
        );
        proj * view
    }

    #[allow(clippy::too_many_arguments)]
    fn create_frame_bg(
        device: &Device,
        layout: &BindGroupLayout,
        frame_buf: &Buffer,
        shadow_view: &TextureView,
        shadow_sampler: &Sampler,
        detail_rock_n_view: &TextureView,
        pbr_sampler: &Sampler,
        caustics_view: &TextureView,
        flux_wet_view: &TextureView,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("FluidFlux Props Frame BG"),
            layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(shadow_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(shadow_sampler),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(detail_rock_n_view),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Sampler(pbr_sampler),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::TextureView(caustics_view),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: BindingResource::TextureView(flux_wet_view),
                },
            ],
        })
    }

    /// Bind a live `FluidFluxExactGpu` `HeightWet` or `flux_foam_tex` (`Rgba16Float`, `.g` = wetness,
    /// `.r` = foam splash) onto all PBR cliff rocks, ledges, and boulders.
    pub fn set_flux_wet_texture(
        &mut self,
        device: &wgpu::Device,
        wet_view: &wgpu::TextureView,
        center_xz: [f32; 2],
        size_xz: [f32; 2],
        u_along_neg_z: bool,
        top_y_m: f32,
    ) {
        self.flux_wet_domain = [
            center_xz[0],
            center_xz[1],
            size_xz[0].max(1e-3),
            size_xz[1].max(1e-3),
        ];
        self.flux_wet_meta = [1.0, if u_along_neg_z { 1.0 } else { 0.0 }, top_y_m, 0.0];
        self.frame_bg = Self::create_frame_bg(
            device,
            &self.frame_bgl,
            &self.frame_buf,
            &self.shadow_view,
            &self.shadow_sampler,
            &self.detail_rock_n_view,
            &self.pbr_sampler,
            &self.caustics_view,
            wet_view,
        );
    }

    /// Reset the live wetness map binding back to the 1×1 zero fallback texture (`enabled = 0.0`).
    pub fn clear_flux_wet_texture(&mut self, device: &wgpu::Device) {
        self.flux_wet_domain = [0.0, 0.0, 1.0, 1.0];
        self.flux_wet_meta = [0.0, 0.0, 0.0, 0.0];
        self.frame_bg = Self::create_frame_bg(
            device,
            &self.frame_bgl,
            &self.frame_buf,
            &self.shadow_view,
            &self.shadow_sampler,
            &self.detail_rock_n_view,
            &self.pbr_sampler,
            &self.caustics_view,
            &self.dummy_wet_view,
        );
    }

    /// Prevent dead-code warning on owned shadow texture handle.
    #[allow(dead_code)]
    pub fn shadow_texture(&self) -> &Texture {
        &self.shadow_tex
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sun_light_view_proj_maps_focus_into_clip_space() {
        let focus = Vec3::new(-12.0, 4.5, 18.0);
        let sun_dir = Vec3::new(0.54, 0.72, 0.43);
        let vp = FluidFluxFullPbrProps::compute_sun_light_view_proj(focus, sun_dir, 95.0);
        let clip = vp * focus.extend(1.0);
        assert!(clip.w.abs() > 0.5);
        let ndc = clip.truncate() / clip.w;
        assert!(
            ndc.x.abs() < 1e-4,
            "expected focus ndc.x ≈ 0, got {}",
            ndc.x
        );
        assert!(
            ndc.y.abs() < 1e-4,
            "expected focus ndc.y ≈ 0, got {}",
            ndc.y
        );
        assert!(
            (0.0..1.0).contains(&ndc.z),
            "expected focus ndc.z in [0, 1), got {}",
            ndc.z
        );
    }

    #[test]
    fn gpu_pbr_pipeline_and_live_wet_binding_validate() {
        let instance = Instance::default();
        let Some(adapter) = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok() else {
            return;
        };
        let Ok((device, _queue)) =
            pollster::block_on(adapter.request_device(&DeviceDescriptor::default()))
        else {
            return;
        };

        let make_1x1 = |label: &str, format: TextureFormat| {
            let tex = device.create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            (tex, view)
        };

        let (_n_tex, n_view) = make_1x1("test_detail_n", TextureFormat::Rgba8Unorm);
        let (_c_tex, c_view) = make_1x1("test_caustics", TextureFormat::Rgba8Unorm);
        let (_w_tex, w_view) = make_1x1("test_height_wet", TextureFormat::Rgba16Float);

        let mut props = FluidFluxFullPbrProps::new(
            &device,
            TextureFormat::Rgba16Float,
            TextureFormat::Depth32Float,
            &n_view,
            &c_view,
        );
        assert_eq!(props.flux_wet_meta[0], 0.0);

        props.set_flux_wet_texture(&device, &w_view, [12.0, -34.0], [160.0, 40.0], true, 24.0);
        assert_eq!(props.flux_wet_domain, [12.0, -34.0, 160.0, 40.0]);
        assert_eq!(props.flux_wet_meta, [1.0, 1.0, 24.0, 0.0]);

        props.clear_flux_wet_texture(&device);
        assert_eq!(props.flux_wet_meta[0], 0.0);
    }

    #[test]
    fn lumen_hemisphere_gi_and_cavity_ao_floor_present_in_wgsl() {
        assert!(FULL_PBR_PROPS_WGSL.contains("sky_horizon"));
        assert!(FULL_PBR_PROPS_WGSL.contains("ground_bounce = vec3<f32>(0.28, 0.24, 0.18)"));
        assert!(FULL_PBR_PROPS_WGSL.contains("water_caustic_bounce"));
        assert!(FULL_PBR_PROPS_WGSL.contains("detail_crevice * 0.45), 0.20, 1.0)"));
        assert!(!FULL_PBR_PROPS_WGSL.contains("detail_crevice * 0.54), 0.08, 1.0)"));
    }

    #[test]
    fn triplanar_micro_detail_lichen_and_manny_materials_present() {
        assert!(FULL_PBR_PROPS_WGSL.contains("1.0 / 0.45"));
        assert!(FULL_PBR_PROPS_WGSL.contains("1.0 / 0.11"));
        assert!(FULL_PBR_PROPS_WGSL.contains("rock_micro_alb"));
        assert!(FULL_PBR_PROPS_WGSL.contains("rock_micro_rough"));
        assert!(FULL_PBR_PROPS_WGSL.contains("lichen_mask"));
        assert!(FULL_PBR_PROPS_WGSL.contains("is_manny_shell"));
        assert!(FULL_PBR_PROPS_WGSL.contains("is_manny_joints"));
        assert!(FULL_PBR_PROPS_WGSL.contains("flags >= 2.5 && flags < 3.5"));

        let (_, _, shell_tint, shell_fb) = prop_material_spec(MESH_ID_MANNY_SHELL);
        assert_eq!(shell_tint, [0.82, 0.83, 0.85, 4.0]);
        assert_eq!(shell_fb, [255, 255, 255, 255]);

        let (_, _, joint_tint, joint_fb) = prop_material_spec(MESH_ID_MANNY_JOINTS);
        assert_eq!(joint_tint, [0.16, 0.17, 0.19, 5.0]);
        assert_eq!(joint_fb, [255, 255, 255, 255]);
    }

    #[test]
    fn cliff_normal_resolves_to_2k_export_when_present() {
        if let Some(path) = find_fluidflux_texture_file(&[
            "Demo__Environment__Landscape__Rocks__T_CliffRock_03_N.png",
            "84_T_CliffRock_03_N.png",
        ]) {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            assert_eq!(
                name,
                "Demo__Environment__Landscape__Rocks__T_CliffRock_03_N.png"
            );
        }
    }
}
