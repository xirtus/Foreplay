// SPDX-License-Identifier: MPL-2.0
//! Standalone Playable 1:1 FluidFlux Rust Rewrite Sandbox (`fluid_flux`).
//!
//! Run directly with:
//!   `cargo run --release -p foreplay-player --bin fluid_flux`
//!
//! Features:
//! - Hardware `wgpu 30` Metal `Rgba16Float` HDR + `Depth32Float` pipeline with AgX HDR grade
//!   and non-overlapping Obsidian/Emerald `egui` HUD.
//! - Reuses `FluidFluxGpu` (conservative virtual-pipe 2D SWE + wet-sand drainage + foam advection),
//!   `FluidParticlesGpu` (`24,576` GPU-indirect curl-turbulent mist, waterfall streams, plunge spray,
//!   surf foam & wade splash droplets), `IfftOceanGpu` (3-cascade JONSWAP/Hasselmann Stockham IFFT ocean),
//!   `FernbankWorldPropsPass` (cooked FluidFlux `.fpm` rocks, boat, palm + triplanar basalt gorge),
//!   and `WaterfallCliffSite` / `WaterfallCascadeMesh` / `FloodPulseState`.
//! - 4 switchable FluidFlux domain presets (`1`–`4`):
//!   1. `FluxWaterfallMap` — basalt gorge, `.fpm` boulders, braided waterfall curtain & plunge boil
//!   2. `FluxCoastlineMap` — coastal shoaling breakers, `IfftOceanGpu`, `29.fpm` boat & `102.fpm` palm
//!   3. `FluxBeachMap` — crystal-clear shallow lagoon, RGB caustics, wading ripples & wet-sand drain
//!   4. `FluxRiverDynamicMap` — fast mountain rapids, `FloodRapids` emitters & `Y` Flood Surge pulse

#![forbid(unsafe_code)]

#[allow(dead_code)]
#[path = "../fernbank_grade.rs"]
mod fernbank_grade;
#[allow(dead_code)]
#[path = "../fernbank_waterfall.rs"]
mod fernbank_waterfall;
#[allow(dead_code)]
#[path = "../fernbank_world_props.rs"]
mod fernbank_world_props;

use std::collections::{HashMap, HashSet, VecDeque};
use std::f32::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3, proj};
use bytemuck::{Pod, Zeroable};
use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use fernbank_grade::{CHROMATIC_ABERRATION_STRENGTH, FernbankGradeParams, VIGNETTE_STRENGTH};
use fernbank_waterfall::{
    FloodPulseState, GorgePropBox, GorgePropKind, WaterfallCascadeMesh, WaterfallCliffSite,
    WaterfallGorgeGeometry,
};
use fernbank_world_props::{
    CookedMeshId, CookedPropMesh, FernbankWorldPropsPass, material_kind, parse_fpm_static,
};
use foreplay_player::fernbank_brand::FernbankBrandTokens;
use foreplay_render::fluid_flux_gpu::{
    CoastalWaveForcing, FloodSource, FluidFluxCausticsParams, FluidFluxGpu, FluidFluxGpuConfig,
    FluidFluxPhysicsParams, FluxWaveEdge, GpuFluxCell, GpuFluxImpulse, WaterfallSpillway,
};
use foreplay_render::fluid_particles_gpu::{
    DEFAULT_FLUID_PARTICLE_COUNT, FluidParticleEmitter, FluidParticleKind, FluidParticlesConfig,
    FluidParticlesGpu, FluidParticlesNiagaraParams, build_initial_fluid_particles,
};
use foreplay_render::ifft_ocean::{IfftCascadeParams, IfftGridSize, IfftOceanConfig, IfftOceanGpu};
use serde::Deserialize;
#[cfg(test)]
use wgpu::PollType;
use wgpu::util::DeviceExt;
use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, BlendState,
    Buffer, BufferBindingType, BufferDescriptor, BufferUsages, Color, ColorTargetState,
    ColorWrites, CommandEncoder, CommandEncoderDescriptor, CompareFunction, ComputePassDescriptor,
    ComputePipeline, ComputePipelineDescriptor, CurrentSurfaceTexture, DepthBiasState,
    DepthStencilState, Device, DeviceDescriptor, ErrorFilter, Extent3d, Face, Features, FilterMode,
    FrontFace, IndexFormat, Instance, InstanceDescriptor, LoadOp, MapMode, MipmapFilterMode,
    MultisampleState, Operations, Origin3d, PipelineLayoutDescriptor, PowerPreference, PresentMode,
    PrimitiveState, PrimitiveTopology, QuerySet, QuerySetDescriptor, QueryType, Queue,
    RenderPassColorAttachment, RenderPassDepthStencilAttachment, RenderPassDescriptor,
    RenderPipeline, RenderPipelineDescriptor, RequestAdapterOptions, Sampler, SamplerBindingType,
    SamplerDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages, StencilState,
    StorageTextureAccess, StoreOp, Surface, SurfaceConfiguration, TexelCopyTextureInfo, Texture,
    TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension, VertexAttribute,
    VertexBufferLayout, VertexFormat, VertexState, VertexStepMode,
};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

// ============================================================================
// 1. Constants & Shared Math Helpers
// ============================================================================

const APP_TITLE: &str = "Foreplay — FluidFlux 1:1 Sandbox";
const HDR_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
const DEPTH_FORMAT: TextureFormat = TextureFormat::Depth32Float;

const FLUX_DIM: u32 = 128;
const FLUX_CELL_SIZE: f32 = 0.5;
const FLUX_DOMAIN_SIZE: f32 = (FLUX_DIM as f32) * FLUX_CELL_SIZE; // 64.0 m
const FLUX_HALF: f32 = FLUX_DOMAIN_SIZE * 0.5; // 32.0 m

const TERRAIN_RES: u32 = 160;
const WATER_RES: u32 = 192;
const FIXED_SIM_DT: f32 = 1.0 / 60.0;
const FLUX_SUBSTEPS: u32 = 4;
const SANDBOX_PARTICLE_COUNT: u32 = DEFAULT_FLUID_PARTICLE_COUNT;

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn hash21(x: f32, z: f32) -> f32 {
    let h = (x * 127.1 + z * 311.7).sin() * 43758.547;
    h.fract().abs()
}

#[inline]
fn vnoise(x: f32, z: f32) -> f32 {
    let ix = x.floor();
    let iz = z.floor();
    let fx = x - ix;
    let fz = z - iz;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let a = hash21(ix, iz);
    let b = hash21(ix + 1.0, iz);
    let c = hash21(ix, iz + 1.0);
    let d = hash21(ix + 1.0, iz + 1.0);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uz
}

#[inline]
fn fbm2(x: f32, z: f32) -> f32 {
    0.55 * vnoise(x, z)
        + 0.30 * vnoise(x * 2.13 + 3.1, z * 2.13 - 1.7)
        + 0.15 * vnoise(x * 4.4 - 5.2, z * 4.4 + 2.9)
}

#[inline]
#[allow(dead_code)]
fn world_to_cell(x: f32, z: f32) -> (f32, f32) {
    let cx = (x + FLUX_HALF) / FLUX_CELL_SIZE - 0.5;
    let cz = (z + FLUX_HALF) / FLUX_CELL_SIZE - 0.5;
    (cx, cz)
}

#[inline]
#[allow(dead_code)]
fn cell_to_world(cx: u32, cz: u32) -> (f32, f32) {
    let x = (cx as f32 + 0.5) * FLUX_CELL_SIZE - FLUX_HALF;
    let z = (cz as f32 + 0.5) * FLUX_CELL_SIZE - FLUX_HALF;
    (x, z)
}

fn perspective_mat4(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    proj::perspective(fov_y_rad, aspect.max(0.1), near, far)
}

fn look_at_mat4(eye: Vec3, forward: Vec3) -> Mat4 {
    let f = forward.try_normalize().unwrap_or(Vec3::NEG_Z);
    let r = f.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
    let u = r.cross(f);
    Mat4::from_cols_array_2d(&[
        [r.x, u.x, -f.x, 0.0],
        [r.y, u.y, -f.y, 0.0],
        [r.z, u.z, -f.z, 0.0],
        [-r.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
    ])
}

fn discover_fluid_flux_meshes_dir() -> Option<PathBuf> {
    let candidates = [
        PathBuf::from("port_mounts/port-archives/fluid-flux/scene/meshes"),
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/fluid-flux/scene/meshes"),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

// ---------------------------------------------------------------------------
// 1b. Extracted FluidFlux scene cache: world.json + .fpl Landscapes + 38 .fpm meshes
// ---------------------------------------------------------------------------

fn discover_fluid_flux_scene_dir() -> Option<PathBuf> {
    let candidates = [
        PathBuf::from("port_mounts/port-archives/fluid-flux/scene"),
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/fluid-flux/scene"),
    ];
    candidates
        .into_iter()
        .find(|p| p.is_dir() && p.join("world.json").is_file())
}

#[derive(Clone, Debug)]
struct FplHeightfield {
    width: u32,
    height: u32,
    origin: [f64; 3],
    spacing: [f64; 3],
    values: Vec<u16>,
    #[allow(dead_code)]
    min_y: f32,
    #[allow(dead_code)]
    max_y: f32,
    x_min: f32,
    x_max: f32,
    z_min: f32,
    z_max: f32,
    hole_fallback_y: Option<f32>,
}

impl FplHeightfield {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 64 || &bytes[0..8] != b"FPUE5LND" {
            return None;
        }
        let f64_at = |off: usize| -> Option<f64> {
            let slice: [u8; 8] = bytes.get(off..off + 8)?.try_into().ok()?;
            Some(f64::from_le_bytes(slice))
        };
        let u32_at = |off: usize| -> Option<u32> {
            let slice: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
            Some(u32::from_le_bytes(slice))
        };
        let ux = f64_at(8)?;
        let uy = f64_at(16)?;
        let uz = f64_at(24)?;
        let sx_ue = f64_at(32)?;
        let sy_ue = f64_at(40)?;
        let sz_ue = f64_at(48)?;
        // Convert UE5 cm Z-up -> Foreplay meters Y-up: [UE.Y*0.01, UE.Z*0.01, -UE.X*0.01]
        // UE Landscape height units: (u16 - 32768) * (sz_ue / 128) * 0.01 m
        let origin = [uy * 0.01, uz * 0.01, -ux * 0.01];
        let spacing = [sx_ue * 0.01, sy_ue * 0.01, sz_ue * 0.01 / 128.0];
        let width = u32_at(56)?;
        let height = u32_at(60)?;
        if width < 2
            || height < 2
            || !spacing[0].is_finite()
            || spacing[0] <= 0.0
            || spacing[1] <= 0.0
        {
            return None;
        }
        let count = (width as usize).checked_mul(height as usize)?;
        let data_bytes = bytes.get(64..64 + count * 2)?;
        let mut values = Vec::with_capacity(count);
        let mut has_zero = false;
        let mut min_nonzero = u16::MAX;
        let mut max_raw = 0u16;
        for chunk in data_bytes.chunks_exact(2) {
            let v = u16::from_le_bytes([chunk[0], chunk[1]]);
            if v == 0 {
                has_zero = true;
            } else if v < min_nonzero {
                min_nonzero = v;
            }
            if v > max_raw {
                max_raw = v;
            }
            values.push(v);
        }
        let raw_to_y =
            |raw: u16| -> f32 { (origin[1] + ((raw as f64) - 32768.0) * spacing[2]) as f32 };
        let hole_fallback_y = if has_zero && min_nonzero < u16::MAX {
            let y0 = raw_to_y(0);
            let y_nz = raw_to_y(min_nonzero);
            if y0 < y_nz - 20.0 { Some(y_nz) } else { None }
        } else {
            None
        };
        let min_y = if has_zero && hole_fallback_y.is_none() {
            raw_to_y(0)
        } else if min_nonzero < u16::MAX {
            raw_to_y(min_nonzero)
        } else {
            raw_to_y(0)
        };
        let max_y = raw_to_y(max_raw);
        let x_a = origin[0] as f32;
        let x_b = (origin[0] + ((height - 1) as f64) * spacing[1]) as f32;
        let z_a = origin[2] as f32;
        let z_b = (origin[2] - ((width - 1) as f64) * spacing[0]) as f32;
        Some(Self {
            width,
            height,
            origin,
            spacing,
            values,
            min_y,
            max_y,
            x_min: x_a.min(x_b),
            x_max: x_a.max(x_b),
            z_min: z_a.min(z_b),
            z_max: z_a.max(z_b),
            hole_fallback_y,
        })
    }

    #[inline]
    fn elevation_at_idx(&self, ix: usize, iy: usize) -> f32 {
        let raw = self.values[iy * (self.width as usize) + ix];
        if raw == 0 {
            if let Some(fallback) = self.hole_fallback_y {
                return fallback;
            }
        }
        (self.origin[1] + ((raw as f64) - 32768.0) * self.spacing[2]) as f32
    }

    fn sample_clamped(&self, x: f32, z: f32) -> f32 {
        let fx =
            ((x as f64 - self.origin[0]) / self.spacing[1]).clamp(0.0, (self.height - 1) as f64);
        let fz =
            ((self.origin[2] - z as f64) / self.spacing[0]).clamp(0.0, (self.width - 1) as f64);
        let iy0 = (fx.floor() as usize).min(self.height as usize - 2);
        let ix0 = (fz.floor() as usize).min(self.width as usize - 2);
        let iy1 = iy0 + 1;
        let ix1 = ix0 + 1;
        let ty = (fx - iy0 as f64) as f32;
        let tx = (fz - ix0 as f64) as f32;
        let h00 = self.elevation_at_idx(ix0, iy0);
        let h10 = self.elevation_at_idx(ix1, iy0);
        let h01 = self.elevation_at_idx(ix0, iy1);
        let h11 = self.elevation_at_idx(ix1, iy1);
        if tx + ty <= 1.0 {
            h00 + tx * (h10 - h00) + ty * (h01 - h00)
        } else {
            h11 + (1.0 - tx) * (h01 - h11) + (1.0 - ty) * (h10 - h11)
        }
    }

    fn gpu_rect_for_center(
        &self,
        center_x: f32,
        center_z: f32,
        half_extent: f32,
        max_dim: u32,
    ) -> ([f32; 4], u32, u32) {
        let x0 = (center_x - half_extent).max(self.x_min);
        let x1 = (center_x + half_extent).min(self.x_max);
        let z0 = (center_z - half_extent).max(self.z_min);
        let z1 = (center_z + half_extent).min(self.z_max);
        let (x0, x1) = if x1 - x0 < 16.0 {
            (self.x_min, self.x_max)
        } else {
            (x0, x1)
        };
        let (z0, z1) = if z1 - z0 < 16.0 {
            (self.z_min, self.z_max)
        } else {
            (z0, z1)
        };
        let sx = self.spacing[1].abs().max(0.25) as f32;
        let sz = self.spacing[0].abs().max(0.25) as f32;
        let tex_w = (((x1 - x0) / sx).round() as u32 + 1).clamp(64, max_dim);
        let tex_h = (((z1 - z0) / sz).round() as u32 + 1).clamp(64, max_dim);
        ([x0, x1, z0, z1], tex_w, tex_h)
    }

    fn build_gpu_height_tex_data(&self, bounds: [f32; 4], tex_w: u32, tex_h: u32) -> Vec<f32> {
        let [x0, x1, z0, z1] = bounds;
        let mut out = Vec::with_capacity((tex_w * tex_h) as usize);
        let inv_w = 1.0 / (tex_w.saturating_sub(1).max(1) as f32);
        let inv_h = 1.0 / (tex_h.saturating_sub(1).max(1) as f32);
        for iz in 0..tex_h {
            let z = z0 + (iz as f32) * inv_h * (z1 - z0);
            for ix in 0..tex_w {
                let x = x0 + (ix as f32) * inv_w * (x1 - x0);
                out.push(self.sample_clamped(x, z));
            }
        }
        out
    }
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
struct ExtractedWorldJson {
    schema: String,
    counts: ExtractedCountsJson,
    maps: Vec<ExtractedMapJson>,
    #[serde(default)]
    mesh_catalog: HashMap<String, MeshCatalogEntryJson>,
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
struct MeshCatalogEntryJson {
    file: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    triangles: usize,
    #[serde(default)]
    vertices: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
struct ExtractedCountsJson {
    actors: usize,
    coastline_domains: usize,
    flux_modifiers: usize,
    flux_surfaces: usize,
    ism_components: usize,
    ism_instances: usize,
    landscapes: usize,
    maps: usize,
    mesh_parts: usize,
    niagara_actors: usize,
    ocean_waves: usize,
    simulation_domains: usize,
    spline_mesh_components: usize,
    static_mesh_actors: usize,
}

#[derive(Clone, Debug, Deserialize)]
struct ExtractedMapJson {
    name: String,
    #[serde(default)]
    terrain: Option<ExtractedTerrainRefJson>,
    #[serde(default)]
    actors: Vec<ExtractedActorJson>,
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
struct ExtractedTerrainRefJson {
    fpl_file: String,
    width: u32,
    height: u32,
    #[serde(default)]
    has_holes: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
struct ExtractedTransformJson {
    matrix_fp: [f32; 16],
    position_m: [f32; 3],
    #[serde(default)]
    scale_fp: [f32; 3],
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
struct ExtractedActorJson {
    #[serde(rename = "class")]
    class_name: String,
    name: String,
    #[serde(default)]
    hidden: bool,
    transform: ExtractedTransformJson,
    #[serde(default)]
    parts: Vec<ExtractedPartJson>,
    #[serde(default)]
    flux: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
struct ExtractedIsmInstanceJson {
    matrix_fp: [f32; 16],
    position_m: [f32; 3],
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
struct ExtractedSplineJson {
    start_pos_m: [f32; 3],
    end_pos_m: [f32; 3],
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
struct ExtractedPartJson {
    name: String,
    #[serde(default)]
    hidden: bool,
    #[serde(default)]
    mesh_id: Option<u32>,
    #[serde(default)]
    mesh_file: Option<String>,
    #[serde(default)]
    mesh_source: Option<String>,
    #[serde(default)]
    materials: Vec<u32>,
    transform: ExtractedTransformJson,
    #[serde(default)]
    instances: Option<Vec<ExtractedIsmInstanceJson>>,
    #[serde(default)]
    spline: Option<ExtractedSplineJson>,
}

#[derive(Clone, Debug, Deserialize, Default)]
#[allow(dead_code)]
struct ExtractedTextureMetaJson {
    #[serde(default)]
    format: String,
    #[serde(default)]
    color_space: String,
    #[serde(default)]
    size: [u32; 2],
}

#[derive(Clone, Debug, Deserialize, Default)]
#[allow(dead_code)]
struct ExtractedMaterialEntryJson {
    #[serde(default)]
    id: u32,
    #[serde(default)]
    name: String,
    #[serde(default)]
    albedo_tex: Option<String>,
    #[serde(default)]
    normal_tex: Option<String>,
    #[serde(default)]
    orm_tex: Option<String>,
    #[serde(default = "default_mat_base_color")]
    base_color: [f32; 4],
    #[serde(default = "default_mat_roughness")]
    roughness: f32,
    #[serde(default)]
    metallic: f32,
    #[serde(default)]
    masked: bool,
    #[serde(default)]
    two_sided: bool,
    #[serde(default)]
    unlit: bool,
    #[serde(default)]
    scalars: HashMap<String, f32>,
    #[serde(default)]
    vectors: HashMap<String, Vec<f32>>,
    #[serde(default)]
    textures: HashMap<String, String>,
}

fn default_mat_base_color() -> [f32; 4] {
    [1.0, 1.0, 1.0, 1.0]
}

fn default_mat_roughness() -> f32 {
    0.6
}

#[derive(Clone, Debug, Deserialize, Default)]
#[allow(dead_code)]
struct ExtractedMaterialsFileJson {
    #[serde(default)]
    materials_by_id: HashMap<String, ExtractedMaterialEntryJson>,
    #[serde(default)]
    textures: HashMap<String, ExtractedTextureMetaJson>,
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
struct MeshIndexEntryJson {
    #[serde(default)]
    name: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    triangles: usize,
    #[serde(default)]
    vertices: usize,
    #[serde(default)]
    sections: usize,
}

fn style_fpm_mesh_by_id(mesh: &mut CookedPropMesh, mesh_id: u32) {
    let n = mesh.positions.len();
    let (tint, rough, metal, kind) = match mesh_id {
        // Boats & wood crates & foliage & marine life & tunnel frame
        29 => ([0.42, 0.22, 0.10], 0.56, 0.04, material_kind::GENERIC_PBR),
        40 => ([0.34, 0.20, 0.10], 0.78, 0.02, material_kind::GENERIC_PBR),
        101 | 102 | 115 => ([0.08, 0.22, 0.06], 0.80, 0.08, material_kind::GENERIC_PBR),
        // Deep volcanic basalt + moss patinas (metal = 0.08 cleanly avoids hardcoded y < 8.0 wet glaze)
        132 | 136 => (
            [0.056, 0.059, 0.064],
            0.88,
            0.08,
            material_kind::GENERIC_PBR,
        ),
        140 => (
            [0.062, 0.064, 0.058],
            0.86,
            0.08,
            material_kind::GENERIC_PBR,
        ),
        52 => ([0.52, 0.28, 0.10], 0.34, 0.10, material_kind::GENERIC_PBR),
        60 => ([0.72, 0.16, 0.10], 0.42, 0.0, material_kind::CAR_PAINT),
        61 => ([0.16, 0.38, 0.22], 0.20, 0.08, material_kind::GENERIC_PBR),
        226 | 238 | 239 => ([0.11, 0.11, 0.10], 0.86, 0.08, material_kind::GENERIC_PBR),
        463 => ([0.20, 0.22, 0.24], 0.35, 0.85, material_kind::BRUSHED_STEEL),
        _ => ([0.12, 0.12, 0.13], 0.84, 0.08, material_kind::GENERIC_PBR),
    };
    mesh.colors.resize(n, tint);
    mesh.roughness.resize(n, rough);
    mesh.metallic.resize(n, metal);
    mesh.emissive.resize(n, 0.0);
    mesh.material_kinds.resize(n, kind);
    let is_rock = matches!(mesh_id, 132 | 136 | 140);
    for idx in 0..n {
        let p = mesh.positions[idx];
        let ny = mesh.normals.get(idx).map_or(0.0, |nv| nv[1]);
        let hash = ((p[0] * 1.9 + p[2] * 2.3).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
        let var = 0.78 + 0.44 * hash;
        let mut c = [
            (tint[0] * var).clamp(0.015, 0.90),
            (tint[1] * var).clamp(0.015, 0.90),
            (tint[2] * var).clamp(0.015, 0.90),
        ];
        if is_rock && ny > 0.42 {
            let moss_w = ((ny - 0.42) * 1.5).clamp(0.0, 0.65) * hash;
            c[0] = c[0] * (1.0 - moss_w) + 0.055 * moss_w;
            c[1] = c[1] * (1.0 - moss_w) + 0.115 * moss_w;
            c[2] = c[2] * (1.0 - moss_w) + 0.038 * moss_w;
        }
        mesh.colors[idx] = c;
        mesh.roughness[idx] = rough;
        mesh.metallic[idx] = metal;
        mesh.emissive[idx] = 0.0;
        mesh.material_kinds[idx] = kind;
    }
}

fn decimate_cooked_mesh_for_batch(mesh: &CookedPropMesh, max_tris: usize) -> CookedPropMesh {
    let total_tris = mesh.indices.len() / 3;
    if total_tris <= max_tris || max_tris == 0 || mesh.positions.is_empty() {
        return mesh.clone();
    }
    // Watertight Rossignac-Borrel spatial vertex-clustering simplification (zero swiss-cheese holes)
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for &p in &mesh.positions {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k]);
            bmax[k] = bmax[k].max(p[k]);
        }
    }
    let extent = [
        (bmax[0] - bmin[0]).max(1e-3),
        (bmax[1] - bmin[1]).max(1e-3),
        (bmax[2] - bmin[2]).max(1e-3),
    ];
    let grid_n = ((max_tris as f32 * 0.55).cbrt().round() as u32).clamp(8, 28);
    let mut cluster_map: HashMap<u64, usize> = HashMap::new();
    struct Acc {
        pos: [f32; 3],
        nrm: [f32; 3],
        uv: [f32; 2],
        col: [f32; 3],
        rough: f32,
        metal: f32,
        emis: f32,
        kind: f32,
        cnt: f32,
    }
    let mut accs: Vec<Acc> = Vec::new();
    let mut remap: Vec<u32> = Vec::with_capacity(mesh.positions.len());

    for vi in 0..mesh.positions.len() {
        let p = mesh.positions[vi];
        let gx = (((p[0] - bmin[0]) / extent[0]) * (grid_n - 1) as f32).round() as u64;
        let gy = (((p[1] - bmin[1]) / extent[1]) * (grid_n - 1) as f32).round() as u64;
        let gz = (((p[2] - bmin[2]) / extent[2]) * (grid_n - 1) as f32).round() as u64;
        let key = (gx << 40) | (gy << 20) | gz;
        let nrm = *mesh.normals.get(vi).unwrap_or(&[0.0, 1.0, 0.0]);
        let uv = *mesh.uvs.get(vi).unwrap_or(&[0.0; 2]);
        let col = *mesh.colors.get(vi).unwrap_or(&[0.24; 3]);
        let rough = *mesh.roughness.get(vi).unwrap_or(&0.85);
        let metal = *mesh.metallic.get(vi).unwrap_or(&0.02);
        let emis = *mesh.emissive.get(vi).unwrap_or(&0.0);
        let kind = *mesh
            .material_kinds
            .get(vi)
            .unwrap_or(&material_kind::GENERIC_PBR);
        let cid = if let Some(&existing) = cluster_map.get(&key) {
            let a = &mut accs[existing];
            a.pos[0] += p[0];
            a.pos[1] += p[1];
            a.pos[2] += p[2];
            a.nrm[0] += nrm[0];
            a.nrm[1] += nrm[1];
            a.nrm[2] += nrm[2];
            a.uv[0] += uv[0];
            a.uv[1] += uv[1];
            a.col[0] += col[0];
            a.col[1] += col[1];
            a.col[2] += col[2];
            a.rough += rough;
            a.metal += metal;
            a.emis += emis;
            a.cnt += 1.0;
            existing
        } else {
            let existing = accs.len();
            cluster_map.insert(key, existing);
            accs.push(Acc {
                pos: p,
                nrm,
                uv,
                col,
                rough,
                metal,
                emis,
                kind,
                cnt: 1.0,
            });
            existing
        };
        remap.push(cid as u32);
    }

    let n_out = accs.len();
    let mut positions = Vec::with_capacity(n_out);
    let mut normals = Vec::with_capacity(n_out);
    let mut uvs = Vec::with_capacity(n_out);
    let mut colors = Vec::with_capacity(n_out);
    let mut roughness = Vec::with_capacity(n_out);
    let mut metallic = Vec::with_capacity(n_out);
    let mut emissive = Vec::with_capacity(n_out);
    let mut material_kinds = Vec::with_capacity(n_out);
    for a in &accs {
        let inv = 1.0 / a.cnt;
        positions.push([a.pos[0] * inv, a.pos[1] * inv, a.pos[2] * inv]);
        let n = Vec3::from_array(a.nrm).try_normalize().unwrap_or(Vec3::Y);
        normals.push(n.to_array());
        uvs.push([a.uv[0] * inv, a.uv[1] * inv]);
        colors.push([a.col[0] * inv, a.col[1] * inv, a.col[2] * inv]);
        roughness.push(a.rough * inv);
        metallic.push(a.metal * inv);
        emissive.push(a.emis * inv);
        material_kinds.push(a.kind);
    }

    let mut seen_tris: HashSet<[u32; 3]> = HashSet::new();
    let mut indices = Vec::with_capacity(max_tris * 3);
    for tri in mesh.indices.chunks_exact(3) {
        let c0 = remap[tri[0] as usize];
        let c1 = remap[tri[1] as usize];
        let c2 = remap[tri[2] as usize];
        if c0 == c1 || c1 == c2 || c2 == c0 {
            continue;
        }
        let mut sorted = [c0, c1, c2];
        sorted.sort_unstable();
        if seen_tris.insert(sorted) {
            indices.extend_from_slice(&[c0, c1, c2]);
        }
    }

    CookedPropMesh {
        positions,
        normals,
        uvs,
        indices,
        submeshes: Vec::new(),
        colors,
        roughness,
        metallic,
        emissive,
        material_kinds,
        aabb_min: mesh.aabb_min,
        aabb_max: mesh.aabb_max,
    }
}

fn should_render_extracted_actor_part(
    actor: &ExtractedActorJson,
    part: &ExtractedPartJson,
) -> bool {
    if actor.hidden || part.hidden {
        return false;
    }
    if part
        .materials
        .iter()
        .any(|&id| matches!(id, 260 | 261 | 262 | 400 | 593))
    {
        return false;
    }
    let cls = actor.class_name.as_str();
    if cls.starts_with("BP_FluxSurface")
        || cls.starts_with("BP_FluxSimulationDomain")
        || cls.starts_with("BP_FluxCoastlineDomain")
        || cls.starts_with("BP_FluxWorldBrush")
        || cls.starts_with("BP_FluxWorldPainter")
        || cls.starts_with("BP_FluxInteraction")
        || cls.starts_with("BP_FluxOceanWave")
        || cls.starts_with("BP_FluxPointLight")
        || cls.starts_with("BP_FluxSpotLight")
        || cls.starts_with("BP_FluxDecal")
        || cls.starts_with("BP_SDF")
        || cls.starts_with("BP_FluxGlass")
    {
        // Note: tunnel frame (463) on BP_FluxGlassSplineActor is structural metal frame
        if cls == "BP_FluxGlassSplineActor_C" && part.mesh_id == Some(463) {
            return true;
        }
        return false;
    }
    let Some(mid) = part.mesh_id else {
        return false;
    };
    if matches!(
        mid,
        272 | 273 | 464 | 465 | 488 | 489 | 490 | 613..=621 | 1000002 | 1000005
    ) {
        return false;
    }
    if part.name.contains("Debug") || part.name.contains("Volume") {
        return false;
    }
    true
}

#[derive(Clone, Debug)]
struct PlacedStaticMesh {
    mesh_id: u32,
    model: Mat4,
    #[allow(dead_code)]
    actor_name: String,
    class_name: String,
    material_override: Option<u32>,
    tint: [f32; 4],
}

#[derive(Clone, Debug)]
struct DecodedGpuTextureData {
    width: u32,
    height: u32,
    is_srgb: bool,
    mip_levels: Vec<Vec<u8>>,
}

/// Synchronous wavefront BFS seam dilation over a packed `1 B/px` state grid
/// (vs a full `4 B/px` image clone + full-canvas rescan per pass): bitwise identical output.
fn dilate_zero_alpha_rgb(rgba: &mut [u8], w: u32, h: u32, passes: usize) {
    if w == 0 || h == 0 || passes == 0 {
        return;
    }
    const EMPTY: u8 = 0;
    const QUEUED: u8 = 1;
    const FILLED: u8 = 2;
    let wu = w as usize;
    let hu = h as usize;
    let wi = w as i32;
    let hi = h as i32;
    let total = wu * hu;
    let mut state = vec![EMPTY; total];
    for (k, s) in state.iter_mut().enumerate() {
        if rgba[k * 4 + 3] > 2 {
            *s = FILLED;
        }
    }
    let mut frontier: Vec<u32> = Vec::with_capacity(wu.max(hu) * 4);
    let mut next: Vec<u32> = Vec::with_capacity(wu.max(hu) * 4);
    let mut updates: Vec<[u8; 4]> = Vec::with_capacity(wu.max(hu) * 4);
    for y in 0..hi {
        let row = y as usize * wu;
        for x in 0..wi {
            let k = row + x as usize;
            if state[k] != FILLED {
                continue;
            }
            for dy in -1..=1 {
                let ny = y + dy;
                if ny < 0 || ny >= hi {
                    continue;
                }
                for dx in -1..=1 {
                    let nx = x + dx;
                    if nx < 0 || nx >= wi {
                        continue;
                    }
                    let nk = ny as usize * wu + nx as usize;
                    if state[nk] == EMPTY {
                        state[nk] = QUEUED;
                        frontier.push(nk as u32);
                    }
                }
            }
        }
    }
    for _ in 0..passes {
        if frontier.is_empty() {
            break;
        }
        updates.clear();
        next.clear();
        for &ku in &frontier {
            let k = ku as usize;
            let x = (k % wu) as i32;
            let y = (k / wu) as i32;
            let (mut sr, mut sg, mut sb, mut sa, mut cnt) = (0u32, 0u32, 0u32, 0u32, 0u32);
            for dy in -1..=1 {
                let ny = y + dy;
                if ny < 0 || ny >= hi {
                    continue;
                }
                for dx in -1..=1 {
                    let nx = x + dx;
                    if nx < 0 || nx >= wi {
                        continue;
                    }
                    let nk = ny as usize * wu + nx as usize;
                    match state[nk] {
                        FILLED => {
                            let nidx = nk * 4;
                            sr += u32::from(rgba[nidx]);
                            sg += u32::from(rgba[nidx + 1]);
                            sb += u32::from(rgba[nidx + 2]);
                            sa += u32::from(rgba[nidx + 3]);
                            cnt += 1;
                        }
                        EMPTY => {
                            state[nk] = QUEUED;
                            next.push(nk as u32);
                        }
                        _ => {}
                    }
                }
            }
            updates.push([
                (sr / cnt) as u8,
                (sg / cnt) as u8,
                (sb / cnt) as u8,
                (sa / cnt) as u8,
            ]);
        }
        for (&ku, &px) in frontier.iter().zip(updates.iter()) {
            let k = ku as usize;
            let idx = k * 4;
            rgba[idx..idx + 4].copy_from_slice(&px);
            state[k] = FILLED;
        }
        std::mem::swap(&mut frontier, &mut next);
    }
}

fn build_decoded_mip_chain(
    mut base: image::RgbaImage,
    swap_bgra: bool,
    is_srgb: bool,
    is_normal: bool,
    dilate_uv_seams: bool,
) -> DecodedGpuTextureData {
    if base.width() > 1024 || base.height() > 1024 {
        let scale = 1024.0 / (base.width().max(base.height()) as f32);
        let nw = ((base.width() as f32) * scale).round().max(1.0) as u32;
        let nh = ((base.height() as f32) * scale).round().max(1.0) as u32;
        base = image::imageops::resize(&base, nw, nh, image::imageops::FilterType::Triangle);
    }
    let width = base.width().max(1);
    let height = base.height().max(1);
    let mut level0 = base.into_raw();
    if swap_bgra {
        // Exported TSF_BGRA8 PNGs store B and R channels swapped in raw RGBA bytes.
        for px in level0.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
    }
    if dilate_uv_seams {
        dilate_zero_alpha_rgb(&mut level0, width, height, 8);
    }

    let mip_count = (width.max(height).ilog2() + 1) as usize;
    let mut mip_levels = Vec::with_capacity(mip_count);
    mip_levels.push(level0);

    let lut = fernbank_world_props::srgb_mip_lut();
    let srgb_to_lin = &lut.to_lin;

    let mut pw = width;
    let mut ph = height;
    for _ in 1..mip_count {
        let nw = (pw / 2).max(1);
        let nh = (ph / 2).max(1);
        let prev = mip_levels.last().expect("base mip exists");
        let mut next = vec![0u8; (nw * nh * 4) as usize];
        if is_srgb && pw & 1 == 0 && ph & 1 == 0 {
            let row_bytes = (pw * 4) as usize;
            for y in 0..nh as usize {
                let row0 = &prev[(y * 2) * row_bytes..(y * 2 + 1) * row_bytes];
                let row1 = &prev[(y * 2 + 1) * row_bytes..(y * 2 + 2) * row_bytes];
                let dst_row = &mut next[y * (nw as usize * 4)..(y + 1) * (nw as usize * 4)];
                for x in 0..nw as usize {
                    let s0 = x * 8;
                    let s1 = s0 + 4;
                    let lr = srgb_to_lin[row0[s0] as usize]
                        + srgb_to_lin[row0[s1] as usize]
                        + srgb_to_lin[row1[s0] as usize]
                        + srgb_to_lin[row1[s1] as usize];
                    let lg = srgb_to_lin[row0[s0 + 1] as usize]
                        + srgb_to_lin[row0[s1 + 1] as usize]
                        + srgb_to_lin[row1[s0 + 1] as usize]
                        + srgb_to_lin[row1[s1 + 1] as usize];
                    let lb = srgb_to_lin[row0[s0 + 2] as usize]
                        + srgb_to_lin[row0[s1 + 2] as usize]
                        + srgb_to_lin[row1[s0 + 2] as usize]
                        + srgb_to_lin[row1[s1 + 2] as usize];
                    let la = f32::from(row0[s0 + 3]) * (1.0 / 255.0)
                        + f32::from(row0[s1 + 3]) * (1.0 / 255.0)
                        + f32::from(row1[s0 + 3]) * (1.0 / 255.0)
                        + f32::from(row1[s1 + 3]) * (1.0 / 255.0);
                    let d = x * 4;
                    dst_row[d] = lut.lin_to_srgb(lr * 0.25);
                    dst_row[d + 1] = lut.lin_to_srgb(lg * 0.25);
                    dst_row[d + 2] = lut.lin_to_srgb(lb * 0.25);
                    dst_row[d + 3] = ((la * 0.25 * 255.0) + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
            mip_levels.push(next);
            pw = nw;
            ph = nh;
            continue;
        }
        for y in 0..nh {
            let sy0 = (y * 2).min(ph - 1);
            let sy1 = (y * 2 + 1).min(ph - 1);
            for x in 0..nw {
                let sx0 = (x * 2).min(pw - 1);
                let sx1 = (x * 2 + 1).min(pw - 1);
                let out_off = ((y * nw + x) * 4) as usize;
                if is_srgb {
                    let (mut lr, mut lg, mut lb, mut la) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    for (px, py) in [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)] {
                        let off = ((py * pw + px) * 4) as usize;
                        lr += srgb_to_lin[prev[off] as usize];
                        lg += srgb_to_lin[prev[off + 1] as usize];
                        lb += srgb_to_lin[prev[off + 2] as usize];
                        la += f32::from(prev[off + 3]) * (1.0 / 255.0);
                    }
                    next[out_off] = lut.lin_to_srgb(lr * 0.25);
                    next[out_off + 1] = lut.lin_to_srgb(lg * 0.25);
                    next[out_off + 2] = lut.lin_to_srgb(lb * 0.25);
                    next[out_off + 3] = ((la * 0.25 * 255.0) + 0.5).clamp(0.0, 255.0) as u8;
                } else if is_normal {
                    let (mut nx, mut ny, mut nz, mut na) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    for (px, py) in [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)] {
                        let off = ((py * pw + px) * 4) as usize;
                        nx += f32::from(prev[off]) * (2.0 / 255.0) - 1.0;
                        ny += f32::from(prev[off + 1]) * (2.0 / 255.0) - 1.0;
                        nz += f32::from(prev[off + 2]) * (2.0 / 255.0) - 1.0;
                        na += f32::from(prev[off + 3]);
                    }
                    let n = Vec3::new(nx, ny, nz).try_normalize().unwrap_or(Vec3::Z);
                    next[out_off] = ((n.x * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                    next[out_off + 1] = ((n.y * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                    next[out_off + 2] = ((n.z * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                    next[out_off + 3] = (na * 0.25).round().clamp(0.0, 255.0) as u8;
                } else {
                    let (mut sr, mut sg, mut sb, mut sa) = (0u32, 0u32, 0u32, 0u32);
                    for (px, py) in [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)] {
                        let off = ((py * pw + px) * 4) as usize;
                        sr += u32::from(prev[off]);
                        sg += u32::from(prev[off + 1]);
                        sb += u32::from(prev[off + 2]);
                        sa += u32::from(prev[off + 3]);
                    }
                    next[out_off] = (sr / 4) as u8;
                    next[out_off + 1] = (sg / 4) as u8;
                    next[out_off + 2] = (sb / 4) as u8;
                    next[out_off + 3] = (sa / 4) as u8;
                }
            }
        }
        mip_levels.push(next);
        pw = nw;
        ph = nh;
    }

    DecodedGpuTextureData {
        width,
        height,
        is_srgb,
        mip_levels,
    }
}

#[allow(dead_code)]
fn unit_cylinder_cooked_mesh(segs: u32) -> CookedPropMesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    let r = 0.5_f32;
    let hy = 0.5_f32;
    for i in 0..=segs {
        let frac = i as f32 / segs as f32;
        let a = frac * TAU;
        let (sa, ca) = a.sin_cos();
        positions.push([ca * r, -hy, sa * r]);
        normals.push([ca, 0.0, sa]);
        uvs.push([frac, 0.0]);
        positions.push([ca * r, hy, sa * r]);
        normals.push([ca, 0.0, sa]);
        uvs.push([frac, 1.0]);
    }
    for i in 0..segs {
        let b = i * 2;
        indices.extend_from_slice(&[b, b + 1, b + 2, b + 2, b + 1, b + 3]);
    }
    let top_center = positions.len() as u32;
    positions.push([0.0, hy, 0.0]);
    normals.push([0.0, 1.0, 0.0]);
    uvs.push([0.5, 0.5]);
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * TAU;
        let p0 = positions.len() as u32;
        positions.push([a0.cos() * r, hy, a0.sin() * r]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([0.5, 0.5]);
        let p1 = positions.len() as u32;
        positions.push([a1.cos() * r, hy, a1.sin() * r]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([0.5, 0.5]);
        indices.extend_from_slice(&[top_center, p1, p0]);
    }
    let n = positions.len();
    CookedPropMesh {
        positions,
        normals,
        uvs,
        indices,
        submeshes: Vec::new(),
        colors: vec![[0.050, 0.053, 0.058]; n],
        roughness: vec![0.88; n],
        metallic: vec![0.08; n],
        emissive: vec![0.0; n],
        material_kinds: vec![material_kind::GENERIC_PBR; n],
        aabb_min: [-r, -hy, -r],
        aabb_max: [r, hy, r],
    }
}

#[derive(Clone, Debug)]
struct ColliderEntry {
    x_min: f32,
    x_max: f32,
    z_min: f32,
    z_max: f32,
    y_max: f32,
    tris: Vec<[[f32; 3]; 3]>,
}

#[derive(Clone, Debug, Default)]
struct StaticPropColliders {
    entries: Vec<ColliderEntry>,
}

impl StaticPropColliders {
    fn push_mesh(&mut self, mesh: &CookedPropMesh, model: Mat4) {
        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        let mut y_max = f32::NEG_INFINITY;
        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        let mut tris = Vec::with_capacity(mesh.indices.len() / 6);
        for tri in mesh.indices.chunks_exact(3) {
            let p0 = model.transform_point3(Vec3::from_array(mesh.positions[tri[0] as usize]));
            let p1 = model.transform_point3(Vec3::from_array(mesh.positions[tri[1] as usize]));
            let p2 = model.transform_point3(Vec3::from_array(mesh.positions[tri[2] as usize]));
            let ny = (p1 - p0).cross(p2 - p0).y;
            if ny <= 1e-5 {
                continue;
            }
            for p in [p0, p1, p2] {
                x_min = x_min.min(p.x);
                x_max = x_max.max(p.x);
                y_max = y_max.max(p.y);
                z_min = z_min.min(p.z);
                z_max = z_max.max(p.z);
            }
            tris.push([p0.to_array(), p1.to_array(), p2.to_array()]);
        }
        if !tris.is_empty() {
            self.entries.push(ColliderEntry {
                x_min,
                x_max,
                z_min,
                z_max,
                y_max,
                tris,
            });
        }
    }

    fn push_unit_box(&mut self, model: Mat4) {
        let corners = [
            Vec3::new(-0.5, 0.5, -0.5),
            Vec3::new(0.5, 0.5, -0.5),
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::new(-0.5, 0.5, 0.5),
        ];
        let p: Vec<Vec3> = corners
            .into_iter()
            .map(|c| model.transform_point3(c))
            .collect();
        let x_min = p.iter().map(|v| v.x).fold(f32::INFINITY, f32::min);
        let x_max = p.iter().map(|v| v.x).fold(f32::NEG_INFINITY, f32::max);
        let z_min = p.iter().map(|v| v.z).fold(f32::INFINITY, f32::min);
        let z_max = p.iter().map(|v| v.z).fold(f32::NEG_INFINITY, f32::max);
        let y_max = p.iter().map(|v| v.y).fold(f32::NEG_INFINITY, f32::max);
        self.entries.push(ColliderEntry {
            x_min,
            x_max,
            z_min,
            z_max,
            y_max,
            tris: vec![
                [p[0].to_array(), p[1].to_array(), p[2].to_array()],
                [p[0].to_array(), p[2].to_array(), p[3].to_array()],
            ],
        });
    }

    fn highest_floor_at(&self, x: f32, z: f32, max_ceiling: f32) -> Option<f32> {
        let mut best: Option<f32> = None;
        for entry in &self.entries {
            if x < entry.x_min || x > entry.x_max || z < entry.z_min || z > entry.z_max {
                continue;
            }
            if best.is_some_and(|cur| entry.y_max <= cur) {
                continue;
            }
            for tri in &entry.tris {
                let (a, b, c) = (tri[0], tri[1], tri[2]);
                let denom = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
                if denom.abs() < 1e-6 {
                    continue;
                }
                let u = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / denom;
                let v = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / denom;
                let w = 1.0 - u - v;
                if u >= -0.002 && v >= -0.002 && w >= -0.002 {
                    let y = u * a[1] + v * b[1] + w * c[1];
                    if y <= max_ceiling {
                        best = Some(best.map_or(y, |cur| cur.max(y)));
                    }
                }
            }
        }
        best
    }
}

struct ExtractedSceneCache {
    scene_dir: PathBuf,
    world: ExtractedWorldJson,
    mesh_index: HashMap<String, MeshIndexEntryJson>,
    materials_by_id: HashMap<u32, ExtractedMaterialEntryJson>,
    texture_meta: HashMap<String, ExtractedTextureMetaJson>,
    terrains: HashMap<String, Arc<FplHeightfield>>,
    batch_meshes: Mutex<HashMap<u32, Arc<CookedPropMesh>>>,
    exact_meshes: Mutex<HashMap<u32, Arc<CookedPropMesh>>>,
    decoded_textures: Mutex<HashMap<String, Arc<DecodedGpuTextureData>>>,
}

impl std::fmt::Debug for ExtractedSceneCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtractedSceneCache")
            .field("scene_dir", &self.scene_dir)
            .field("maps", &self.world.maps.len())
            .field("materials", &self.materials_by_id.len())
            .field("terrains", &self.terrains.len())
            .finish()
    }
}

impl ExtractedSceneCache {
    fn get() -> Option<&'static Self> {
        static CACHE: OnceLock<Option<ExtractedSceneCache>> = OnceLock::new();
        CACHE.get_or_init(Self::load).as_ref()
    }

    fn load() -> Option<Self> {
        let scene_dir = discover_fluid_flux_scene_dir()?;
        let world_bytes = std::fs::read(scene_dir.join("world.json")).ok()?;
        let world: ExtractedWorldJson = serde_json::from_slice(&world_bytes).ok()?;
        let index_bytes = std::fs::read(scene_dir.join("meshes/mesh-index.json")).ok()?;
        let mesh_index: HashMap<String, MeshIndexEntryJson> =
            serde_json::from_slice(&index_bytes).ok()?;
        let mats_file: ExtractedMaterialsFileJson = std::fs::read(scene_dir.join("materials.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        let materials_by_id: HashMap<u32, ExtractedMaterialEntryJson> = mats_file
            .materials_by_id
            .into_iter()
            .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
            .collect();
        let mut terrains = HashMap::new();
        for fpl_name in [
            "terrain.fpl",
            "terrain_beach.fpl",
            "terrain_island.fpl",
            "terrain_coastline.fpl",
        ] {
            let path = scene_dir.join(fpl_name);
            if let Ok(bytes) = std::fs::read(&path) {
                if let Some(hf) = FplHeightfield::parse(&bytes) {
                    terrains.insert(fpl_name.to_string(), Arc::new(hf));
                }
            }
        }
        Some(Self {
            scene_dir,
            world,
            mesh_index,
            materials_by_id,
            texture_meta: mats_file.textures,
            terrains,
            batch_meshes: Mutex::new(HashMap::new()),
            exact_meshes: Mutex::new(HashMap::new()),
            decoded_textures: Mutex::new(HashMap::new()),
        })
    }

    fn map_by_name(&self, name: &str) -> Option<&ExtractedMapJson> {
        self.world.maps.iter().find(|m| m.name == name)
    }

    fn terrain_for_map(&self, map_name: &str) -> Option<Arc<FplHeightfield>> {
        let map = self.map_by_name(map_name)?;
        let fpl_file = map.terrain.as_ref()?.fpl_file.as_str();
        self.terrains.get(fpl_file).cloned()
    }

    fn batch_mesh(&self, mesh_id: u32) -> Option<Arc<CookedPropMesh>> {
        if let Ok(guard) = self.batch_meshes.lock() {
            if let Some(cached) = guard.get(&mesh_id) {
                return Some(cached.clone());
            }
        }
        let fpm_path = self.scene_dir.join(format!("meshes/{mesh_id}.fpm"));
        let bytes = std::fs::read(&fpm_path).ok()?;
        let mut raw = parse_fpm_static(&bytes)?;
        style_fpm_mesh_by_id(&mut raw, mesh_id);
        let decimated = Arc::new(decimate_cooked_mesh_for_batch(&raw, 3500));
        if let Ok(mut guard) = self.batch_meshes.lock() {
            guard.insert(mesh_id, decimated.clone());
        }
        Some(decimated)
    }

    fn exact_mesh_cached(&self, mesh_id: u32) -> Option<Arc<CookedPropMesh>> {
        if let Ok(guard) = self.exact_meshes.lock() {
            if let Some(cached) = guard.get(&mesh_id) {
                return Some(cached.clone());
            }
        }
        let fpm_path = self.scene_dir.join(format!("meshes/{mesh_id}.fpm"));
        let bytes = std::fs::read(&fpm_path).ok()?;
        let mut mesh = parse_fpm_static(&bytes)?;
        style_fpm_mesh_by_id(&mut mesh, mesh_id);
        let arc = Arc::new(mesh);
        if let Ok(mut guard) = self.exact_meshes.lock() {
            guard.insert(mesh_id, arc.clone());
        }
        Some(arc)
    }

    fn load_decoded_texture(
        &self,
        rel_path: &str,
        force_srgb: Option<bool>,
        is_normal: bool,
        dilate_uv_seams: bool,
    ) -> Option<Arc<DecodedGpuTextureData>> {
        let key = format!("{rel_path}|{}", u8::from(dilate_uv_seams));
        if let Ok(guard) = self.decoded_textures.lock() {
            if let Some(cached) = guard.get(&key) {
                return Some(cached.clone());
            }
        }
        if rel_path.contains("..") {
            return None;
        }
        let full_path = self.scene_dir.join(rel_path);
        let bytes = std::fs::read(&full_path).ok()?;
        let img = image::load_from_memory(&bytes).ok()?.to_rgba8();
        let meta = self.texture_meta.get(rel_path);
        let swap_bgra = meta.map_or_else(
            || !rel_path.ends_with("DirtyGlass_01.png") && !rel_path.ends_with("SpotLight.png"),
            |m| m.format == "TSF_BGRA8",
        );
        let is_srgb =
            force_srgb.unwrap_or_else(|| meta.map_or(!is_normal, |m| m.color_space == "srgb"));
        let decoded = Arc::new(build_decoded_mip_chain(
            img,
            swap_bgra,
            is_srgb,
            is_normal,
            dilate_uv_seams,
        ));
        if let Ok(mut guard) = self.decoded_textures.lock() {
            guard.insert(key, decoded.clone());
        }
        Some(decoded)
    }

    fn material_entry(&self, mat_id: u32) -> Option<&ExtractedMaterialEntryJson> {
        self.materials_by_id.get(&mat_id)
    }

    #[allow(dead_code)]
    fn parse_exact_fpm(&self, mesh_id: u32) -> Option<CookedPropMesh> {
        let fpm_path = self.scene_dir.join(format!("meshes/{mesh_id}.fpm"));
        let bytes = std::fs::read(&fpm_path).ok()?;
        let mut mesh = parse_fpm_static(&bytes)?;
        style_fpm_mesh_by_id(&mut mesh, mesh_id);
        Some(mesh)
    }

    fn catalog_mesh_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self
            .mesh_index
            .keys()
            .filter_map(|k| k.parse::<u32>().ok())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

// ============================================================================
// 2. Four Switchable FluidFlux Domain Presets (1..4)
// ============================================================================

/// The 4 playable FluidFlux domain presets selectable with keys `1`–`4`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FluidFluxPreset {
    /// `1` Basalt gorge, cooked `.fpm` boulders, animated waterfall curtain, plunge SWE + 8,192 mist/spray.
    #[default]
    Waterfall = 0,
    /// `2` Coastal shoaling breakers, 3-cascade `IfftOceanGpu`, `29.fpm` boat & `102.fpm` palm.
    Coastline = 1,
    /// `3` Crystal-clear shallow lagoon (`0.05..1.2 m`), RGB caustics, wading ripples & wet-sand drain.
    Beach = 2,
    /// `4` Fast mountain river rapids, `FloodRapids` emitters & `Y` Flood Surge wave pulse.
    RiverDynamic = 3,
}

impl FluidFluxPreset {
    pub const ALL: [Self; 4] = [
        Self::Waterfall,
        Self::Coastline,
        Self::Beach,
        Self::RiverDynamic,
    ];

    #[must_use]
    pub const fn key_num(self) -> u8 {
        match self {
            Self::Waterfall => 1,
            Self::Coastline => 2,
            Self::Beach => 3,
            Self::RiverDynamic => 4,
        }
    }

    #[must_use]
    pub const fn map_name(self) -> &'static str {
        match self {
            Self::Waterfall => "FluxWaterfallMap",
            Self::Coastline => "FluxCoastlineMap",
            Self::Beach => "FluxBeachMap",
            Self::RiverDynamic => "FluxRiverDynamicMap",
        }
    }

    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Waterfall => "1 Waterfall Gorge",
            Self::Coastline => "2 Coastline IFFT",
            Self::Beach => "3 Shallow Lagoon",
            Self::RiverDynamic => "4 River Rapids",
        }
    }

    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Waterfall => {
                "Basalt gorge · .fpm boulders · braided cascade · plunge boil & 24k mist"
            }
            Self::Coastline => {
                "3-cascade IFFT ocean · shoaling breakers · 29.fpm boat & 102.fpm palm"
            }
            Self::Beach => {
                "Crystal lagoon (0.05-1.2 m) · RGB caustics · wading ripples & wet-sand drain"
            }
            Self::RiverDynamic => {
                "Mountain canyon rapids · boulder wakes · FloodRapids & [Y] Flood Surge"
            }
        }
    }

    #[must_use]
    pub const fn from_key(num: u8) -> Option<Self> {
        match num {
            1 => Some(Self::Waterfall),
            2 => Some(Self::Coastline),
            3 => Some(Self::Beach),
            4 => Some(Self::RiverDynamic),
            _ => None,
        }
    }

    /// Canonical waterfall cliff site anchored inside the `64 m × 64 m` domain for Preset 1.
    #[must_use]
    pub fn waterfall_site() -> WaterfallCliffSite {
        WaterfallCliffSite::new([0.0, 22.0, -16.0], [0.0, 0.0, 1.0], 22.0, 8.5, 4.4)
    }

    /// Preset-specific sun direction (unit vector pointing toward sun).
    #[must_use]
    pub fn sun_dir(self) -> Vec3 {
        match self {
            Self::Waterfall => Vec3::new(0.48, 0.72, 0.50).normalize(),
            Self::Coastline => Vec3::new(-0.42, 0.62, 0.66).normalize(),
            Self::Beach => Vec3::new(0.28, 0.86, 0.42).normalize(),
            Self::RiverDynamic => Vec3::new(0.55, 0.66, 0.51).normalize(),
        }
    }

    /// Preset-authentic Beer-Lambert RGB absorption coefficients `(sigma_r, sigma_g, sigma_b, density)`
    /// and scattering tint derived from FluidFlux `PDA_FluxSurfacePreset_C`.
    #[must_use]
    pub const fn optical_params(self) -> ([f32; 4], [f32; 4]) {
        match self {
            // Deep mountain gorge olive-emerald Beer-Lambert absorption & rich olive-emerald scattering
            Self::Waterfall => ([1.36, 0.44, 0.98, 1.0], [0.022, 0.072, 0.038, 0.56]),
            // CP_OceanBlue_07 + CP_ShoreGreen_06
            Self::Coastline => ([1.15, 0.34, 0.24, 1.0], [0.03, 0.22, 0.28, 0.68]),
            // Crystal-clear shallow lagoon (CP_ShoreGreen_01 / CP_ShoreDirt_02)
            Self::Beach => ([0.62, 0.18, 0.16, 1.0], [0.04, 0.34, 0.36, 0.38]),
            // CP_RiverBlue + CP_RiverGrey_03 (deep olive-emerald canyon rapids)
            Self::RiverDynamic => ([1.32, 0.58, 0.92, 1.0], [0.016, 0.062, 0.048, 0.64]),
        }
    }

    #[must_use]
    pub fn flux_config(self) -> FluidFluxGpuConfig {
        let mut cfg = FluidFluxGpuConfig {
            width: FLUX_DIM,
            height: FLUX_DIM,
            cell_size: FLUX_CELL_SIZE,
            gravity: 9.81,
            flux_damping: 0.20,
            max_velocity: 10.0,
            wet_depth_threshold: 0.005,
            wetness_dry_rate: 0.08,
            breaking_steepness_threshold: 0.22,
            shoreline_foam_depth: 0.42,
            foam_wave_generate: 2.4,
            foam_shallow_generate: 1.8,
            foam_decay: 0.45,
        };
        match self {
            Self::Waterfall => {
                cfg.flux_damping = 0.22;
                cfg.foam_wave_generate = 2.8;
                cfg.foam_decay = 0.40;
            }
            Self::Coastline => {
                cfg.flux_damping = 0.15;
                cfg.breaking_steepness_threshold = 0.18;
                cfg.shoreline_foam_depth = 0.48;
                cfg.foam_shallow_generate = 2.1;
                cfg.foam_decay = 0.38;
            }
            Self::Beach => {
                cfg.flux_damping = 0.12;
                cfg.wetness_dry_rate = 0.11;
                cfg.shoreline_foam_depth = 0.26;
                cfg.foam_shallow_generate = 1.4;
                cfg.foam_decay = 0.55;
            }
            Self::RiverDynamic => {
                cfg.flux_damping = 0.10;
                cfg.max_velocity = 12.0;
                cfg.breaking_steepness_threshold = 0.20;
                cfg.foam_wave_generate = 2.7;
                cfg.foam_decay = 0.42;
            }
        }
        cfg
    }

    #[must_use]
    pub fn physics_params(self) -> FluidFluxPhysicsParams {
        let cfg = self.flux_config();
        let mut p = FluidFluxPhysicsParams::from_config(&cfg);
        match self {
            Self::Beach => {
                p.bed_friction = 0.0012;
                p.foam_advect_speed = 1.1;
                p.wet_sand_drain_rate = 0.12;
            }
            Self::RiverDynamic => {
                p.foam_advect_speed = 1.6;
                p.bed_friction = 0.0010;
            }
            _ => {}
        }
        p
    }

    #[must_use]
    pub fn caustics_params(self) -> FluidFluxCausticsParams {
        match self {
            Self::Beach => FluidFluxCausticsParams {
                light_direction_shift: 0.009,
                advection_velocity_scale: 1.35,
                caustics_intensity_scale: 5.2,
                depth_falloff: 0.28,
                foam_shadow_cover: 1.5,
                foam_shadow_dark: 0.22,
                wet_sand_darken: 0.55,
            },
            _ => FluidFluxCausticsParams::default(),
        }
    }

    #[must_use]
    pub fn particle_config(self) -> FluidParticlesConfig {
        let mut cfg = FluidParticlesConfig {
            particle_count: SANDBOX_PARTICLE_COUNT.max(24_576),
            gravity: -9.81,
            water_level_y: 0.0,
            wind_velocity: [1.4, 0.12, 0.5],
            curl_frequency: 0.40,
            curl_amplitude: 4.8,
            mist_drag: 2.0,
            droplet_drag: 0.40,
            water_restitution: 0.34,
            impact_radial_expand: 3.8,
            mist_growth_rate: 1.0,
            mist_updraft: 2.4,
            respawn_enabled: true,
        };
        if self == Self::Waterfall {
            cfg.wind_velocity = [0.02, 0.0, 0.28];
            cfg.curl_frequency = 0.55;
            cfg.curl_amplitude = 2.2;
            cfg.mist_drag = 3.4;
            cfg.droplet_drag = 0.35;
            cfg.water_restitution = 0.30;
            cfg.mist_growth_rate = 0.16;
            cfg.mist_updraft = 0.22;
            cfg.impact_radial_expand = 2.2;
        } else if self == Self::Coastline {
            // Cut airborne surf mist density/alpha ~83% so crisp ocean rollers & wet sand shine through
            cfg.particle_count = 4_096;
            cfg.wind_velocity = [-0.85, 0.02, -0.65];
            cfg.curl_amplitude = 1.6;
            cfg.mist_drag = 4.2;
            cfg.mist_growth_rate = 0.02;
            cfg.mist_updraft = 0.02;
            cfg.impact_radial_expand = 1.4;
        } else if self == Self::Beach {
            cfg.curl_amplitude = 2.4;
            cfg.impact_radial_expand = 2.0;
        } else if self == Self::RiverDynamic {
            cfg.water_level_y = 0.4;
            cfg.wind_velocity = [0.6, 0.20, 2.8];
            cfg.curl_amplitude = 5.4;
        }
        cfg
    }

    /// Exact analytical riverbed/seabed/gorge terrain height in meters at `(x, z)`.
    #[must_use]
    pub fn terrain_height(self, x: f32, z: f32) -> f32 {
        match self {
            Self::Waterfall => {
                // Upper spillway river channel (|x| <= 5.0, z <= -15.5) sits cleanly beneath the
                // SpillwayBed basalt slab so SWE spillway water flows at y = 22.02..22.98 m.
                let spill_bed_y = 21.60 + ((-18.0 - z).max(0.0) / 24.0);
                let in_spill_z = 1.0 - smoothstep(-16.1, -15.5, z);
                let in_spill_x = 1.0 - smoothstep(4.4, 5.1, x.abs());
                let spill_mask = in_spill_z * in_spill_x;

                // Basalt plunge bowl centered at (0, -6.68), draining out down a gentle gorge channel toward +Z.
                let px = x;
                let pz = z + 6.68;
                let bowl_r = (px * px * 0.85 + pz * pz * 0.72).sqrt();
                let bowl = -2.65 * (1.0 - smoothstep(4.0, 15.5, bowl_r));
                // Downstream river chute along x near 0 for z > -4
                let river_half = 8.0 + 0.12 * (z + 6.0).max(0.0);
                let channel_profile = 1.0 - smoothstep(river_half * 0.6, river_half + 4.5, x.abs());
                let down_slope = -0.025 * (z + 6.68).max(0.0);
                let river_bed = (-1.15 + down_slope) * channel_profile * smoothstep(-8.0, 2.0, z);

                // Keep the cascade alcove strictly BEHIND the parabolic waterfall curtain (z < -14.2)
                // so all 22 m of WaterfallCascadeMesh hangs cleanly in open air in front of wet rock!
                let domain_strata = (fbm2(x * 0.11 + 2.3, z * 0.11 - 1.7) - 0.5) * 3.8
                    + (fbm2(x * 0.28 - 4.1, z * 0.28 + 3.2) - 0.5) * 1.4;
                let cascade_alcove = 1.0 - smoothstep(3.6, 5.1, x.abs());
                let alcove_drop = 1.0 - smoothstep(-16.5, -14.2, z);
                let flank_drop = 1.0 - smoothstep(-15.8, -10.2, z);
                let back_drop = alcove_drop * cascade_alcove + flank_drop * (1.0 - cascade_alcove);

                let flank_canyon =
                    smoothstep(4.5, 11.5, x.abs()) * (1.0 - smoothstep(-15.5, 4.5, z));
                let outer_walls = smoothstep(11.0, 27.0, x.abs())
                    * 11.0
                    * (1.0 - smoothstep(4.0, 24.0, z) * 0.45);
                let cliff_rim_h = 24.0 + domain_strata;
                let back_wall =
                    back_drop * (21.3 * cascade_alcove + cliff_rim_h * (1.0 - cascade_alcove));
                let gorge_flank_walls = flank_canyon * (15.5 + domain_strata * 0.8);

                // Keep scenic front-right viewing terrace (x ~ 6..12, z ~ 6..16) natural & unobstructed
                let view_terrace = (1.0 - smoothstep(2.5, 6.0, (x - 8.5).abs()))
                    * (1.0 - smoothstep(3.5, 8.0, (z - 11.5).abs()));
                let micro = (fbm2(x * 0.22, z * 0.22) - 0.5) * 0.50;
                let mut gorged =
                    bowl.min(river_bed) + back_wall.max(gorge_flank_walls) + outer_walls + micro;
                gorged = gorged * (1.0 - view_terrace * 0.72)
                    + (1.35 + micro * 0.4) * (view_terrace * 0.72);
                gorged * (1.0 - spill_mask) + spill_bed_y * spill_mask
            }
            Self::Coastline => {
                // Coastal headland / sandy shore on z < -4 sloping down into open ocean z > -4.
                let curve = 2.8 * (x * 0.085).sin() + 1.6 * (x * 0.21 + 1.1).cos();
                let shore_z = -4.0 + curve;
                let rel_z = z - shore_z;
                let beach_slope = if rel_z < 0.0 {
                    // Gently rising sandy berm + palm dune
                    (-rel_z * 0.16).min(3.8) + 0.35 * smoothstep(8.0, 22.0, -rel_z)
                } else {
                    // Seabed sloping down to -4.2 m offshore
                    -4.2 * smoothstep(0.0, 32.0, rel_z) - 0.03 * rel_z
                };
                // Rocky basalt headland spur on left side (x < -16)
                let headland = smoothstep(-15.0, -26.0, x) * (1.0 - smoothstep(2.0, 16.0, z)) * 3.8;
                let ripple = (fbm2(x * 0.22, z * 0.22) - 0.5) * 0.25;
                beach_slope + headland + ripple
            }
            Self::Beach => {
                // Broad, gently sloping shallow lagoon (depth 0.05..1.2 m over z in [-6, +26])
                // with sculpted golden sandbars so caustics & wading wakes shine.
                let shore_curve = 1.8 * (x * 0.11).sin();
                let rel_z = z - (-7.5 + shore_curve);
                let base = if rel_z < 0.0 {
                    (-rel_z * 0.095).min(2.2)
                } else {
                    // Max lagoon depth ~1.22 m, with shallow 0.25 m sandbar ridge around z = +10
                    let deep = -1.25 * smoothstep(0.0, 26.0, rel_z);
                    let sandbar = 0.58
                        * (-((rel_z - 15.0) / 5.8).powi(2)).exp()
                        * (0.6 + 0.4 * (x * 0.14).cos());
                    (deep + sandbar).min(-0.04)
                };
                let sand_ripples =
                    0.04 * (x * 0.8 + z * 0.4).sin() + (fbm2(x * 0.25, z * 0.25) - 0.5) * 0.10;
                base + sand_ripples
            }
            Self::RiverDynamic => {
                // Winding sloped mountain river canyon from z = -30 (+5.2 m) down to z = +30 (-1.2 m).
                let center_x = 4.2 * (z * 0.095).sin() + 1.8 * (z * 0.21).cos();
                let dist = (x - center_x).abs();
                let channel_half = 6.2 + 1.1 * (z * 0.15).cos();
                let bank = smoothstep(channel_half * 0.55, channel_half + 3.2, dist);
                let canyon_wall = smoothstep(channel_half + 3.0, channel_half + 12.0, dist) * 6.5;
                let river_slope = 2.0 - z * 0.105; // +5.36 m at z=-32 -> -1.36 m at z=+32
                let pool_step = 0.35 * (z * 0.25).sin() * (1.0 - bank);
                let bank_elevation = 2.1 * bank + canyon_wall;
                let rock_detail = (fbm2(x * 0.24, z * 0.24) - 0.5) * 0.32;
                river_slope - 1.1 * (1.0 - bank) + bank_elevation + pool_step + rock_detail
            }
        }
    }

    /// Solid obstacle mask (`0.0` fluid, `1.0` solid obstacle wall) for `FluidFluxGpu`.
    #[must_use]
    pub fn obstacle_mask(self, x: f32, z: f32) -> f32 {
        match self {
            Self::Waterfall => {
                // Solid basalt cliff drop (-16.2 < z < -13.2) cleanly separates the upper spillway
                // SWE river (y ~ 22 m) from the lower plunge pool & gorge river (y = 0 m).
                if z > -16.2 && z < -13.2 {
                    return 1.0;
                }
                if z <= -16.2 {
                    if x.abs() > 4.25 {
                        return 1.0;
                    }
                    // Two mossy crest splitter rocks + mid-spillway river boulder
                    let spill_rocks = [
                        (-1.75, -16.55, 0.95),
                        (1.65, -16.65, 0.95),
                        (-0.2, -22.8, 0.80),
                    ];
                    for (rx, rz, rad) in spill_rocks {
                        if (x - rx).hypot(z - rz) < rad {
                            return 1.0;
                        }
                    }
                    return 0.0;
                }
                // Plunge-pool rim & downstream gorge .fpm river boulder obstacles
                let rocks = [
                    (-6.8, -1.8, 1.5),
                    (7.0, -1.2, 1.5),
                    (-4.4, -0.6, 1.25),
                    (4.6, 0.4, 1.25),
                    (-5.6, 6.4, 1.6),
                    (5.8, 10.2, 1.6),
                ];
                for (rx, rz, rad) in rocks {
                    if (x - rx).hypot(z - rz) < rad {
                        return 1.0;
                    }
                }
                0.0
            }
            Self::Coastline => {
                // Headland cliff boulders on left edge
                if (x + 21.0).hypot(z + 2.0) < 2.6 || (x + 17.5).hypot(z - 5.0) < 2.0 {
                    return 1.0;
                }
                0.0
            }
            Self::Beach => {
                // Shallow lagoon decorative river boulder
                if (x - 9.5).hypot(z - 4.0) < 1.5 || (x + 11.0).hypot(z - 9.0) < 1.7 {
                    return 1.0;
                }
                0.0
            }
            Self::RiverDynamic => {
                // Mid-stream river boulders splitting the mountain rapids flow!
                let boulders = [
                    (-1.2, -14.0, 1.75),
                    (2.8, -4.5, 1.95),
                    (-2.4, 6.5, 1.85),
                    (1.9, 17.0, 1.65),
                ];
                for (bx, bz, rad) in boulders {
                    if (x - bx).hypot(z - bz) < rad {
                        return 1.0;
                    }
                }
                0.0
            }
        }
    }

    /// Initial water depth in meters at `(x, z)` when resetting or switching to this preset.
    #[must_use]
    pub fn initial_water_depth(self, x: f32, z: f32) -> f32 {
        if self.obstacle_mask(x, z) >= 0.5 {
            return 0.0;
        }
        let h = self.terrain_height(x, z);
        match self {
            Self::Waterfall => {
                if z <= -16.2 {
                    let spill_surf = 22.02 + ((-18.0 - z).max(0.0) / 24.0) * 0.96;
                    (spill_surf - h).max(0.0)
                } else {
                    (0.0 - h).max(0.0)
                }
            }
            Self::Coastline | Self::Beach => (0.0 - h).max(0.0),
            Self::RiverDynamic => {
                let river_surface = 2.0 - z * 0.105 - 0.15;
                (river_surface - h).max(0.0)
            }
        }
    }

    /// Build the `128 × 128` initial `GpuFluxCell` grid for `FluidFluxGpu`.
    #[must_use]
    pub fn build_initial_cells(self) -> Vec<GpuFluxCell> {
        let mut cells = Vec::with_capacity((FLUX_DIM * FLUX_DIM) as usize);
        for cz in 0..FLUX_DIM {
            for cx in 0..FLUX_DIM {
                let (x, z) = cell_to_world(cx, cz);
                let terrain_height = self.terrain_height(x, z);
                let obstacle_mask = self.obstacle_mask(x, z);
                let water_depth = self.initial_water_depth(x, z);
                let (vel_x, vel_z, foam_density) = if self == Self::Waterfall && water_depth > 0.02
                {
                    if z <= -16.2 {
                        let lip_foam = 0.14 + 0.38 * smoothstep(-20.5, -16.2, z);
                        (0.0, 2.8, lip_foam)
                    } else {
                        let plunge_d = x.hypot(z + 6.68);
                        (0.0, 0.35, (1.0 - smoothstep(2.0, 9.5, plunge_d)) * 0.65)
                    }
                } else if self == Self::RiverDynamic && water_depth > 0.02 {
                    (0.25 * (z * 0.095).cos(), 2.2, 0.0)
                } else {
                    (0.0, 0.0, 0.0)
                };
                let wetness_mask = if water_depth > 0.005 { 1.0 } else { 0.0 };
                cells.push(GpuFluxCell {
                    terrain_height,
                    water_depth,
                    vel_x,
                    vel_z,
                    foam_density,
                    wetness_mask,
                    obstacle_mask,
                    breaking_crest: 0.0,
                });
            }
        }
        cells
    }

    /// Analytical solid floor height for player clamping (includes basalt overlook platform in Preset 1).
    #[must_use]
    pub fn floor_height_at(self, x: f32, z: f32) -> f32 {
        let ground = self.terrain_height(x, z);
        if self == Self::Waterfall {
            let site = Self::waterfall_site();
            if let Some(cliff_h) = site.cliff_floor_height_at(x, z) {
                return cliff_h.max(ground);
            }
        }
        ground
    }

    /// Approximate water surface elevation in meters (used for raycasting / buoyancy / swimming).
    #[must_use]
    pub fn approx_water_surface_y(self, x: f32, z: f32) -> f32 {
        match self {
            Self::Waterfall => {
                if z <= -15.8 && x.abs() <= 4.4 {
                    22.02 + ((-18.0 - z).max(0.0) / 24.0) * 0.96
                } else {
                    0.0
                }
            }
            Self::Coastline | Self::Beach => 0.0,
            Self::RiverDynamic => 2.0 - z * 0.105 - 0.15 + 0.01 * x.sin(),
        }
    }

    /// Initial camera/player spawn pose `(stand_pos, yaw_rad, pitch_rad)`.
    #[must_use]
    pub fn spawn_pose(self) -> ([f32; 3], f32, f32) {
        match self {
            Self::Waterfall => {
                // Unobstructed panoramic gorge terrace overlooking the plunge pool, rim boulders,
                // full 22 m braided waterfall, mid-fall rock shelves, and mossy crest splitters.
                let x = 8.4;
                let z = 11.8;
                let y = self.floor_height_at(x, z);
                let target = Vec3::new(-0.3, 10.6, -12.2);
                let eye = Vec3::new(x, y + 1.65, z);
                let dir = (target - eye).normalize();
                let yaw = dir.x.atan2(-dir.z);
                let pitch = dir.y.asin();
                ([x, y, z], yaw, pitch)
            }
            Self::Coastline => {
                let x = 8.5;
                let z = -14.0;
                let y = self.floor_height_at(x, z);
                // Look toward breaking waves, boat (29.fpm), and coastal horizon (+Z slightly left)
                ([x, y, z], -2.85, -0.18)
            }
            Self::Beach => {
                let x = 0.0;
                let z = -8.2;
                let y = self.floor_height_at(x, z);
                ([x, y, z], PI, -0.22)
            }
            Self::RiverDynamic => {
                let x = 8.2;
                let z = -8.5;
                let y = self.floor_height_at(x, z);
                // Look across the foaming whitewater rapids & headwater flood gate
                ([x, y, z], -2.60, -0.22)
            }
        }
    }

    /// Build preset-specific `FluidParticleEmitter` array for `FluidParticlesGpu`.
    #[must_use]
    pub fn emitters(
        self,
        flood_surge: f32,
        wade_pos: [f32; 3],
        wade_vel_xz: [f32; 2],
        wade_active: bool,
    ) -> Vec<FluidParticleEmitter> {
        let mut emitters = Vec::with_capacity(10);
        match self {
            Self::Waterfall => {
                let site = Self::waterfall_site();
                let exit_scale = 1.0 + 0.65 * flood_surge;
                let width_scale = 1.0 + 0.55 * flood_surge;
                let lip = site.cliff_lip_pos;
                let impact = site.ballistic_point(1.0, 0.0, exit_scale);
                let half_w = 0.5 * site.cascade_width_m * width_scale;

                // 4 braided falling water stream sheets aligned with the 4 gaps around the two crest splitters.
                // Lifetime 2.20..2.85 s exceeds full 2.12 s fall duration so droplets never vanish mid-air.
                for (lat_frac, dir_x) in [
                    (-0.78_f32, -0.05_f32),
                    (-0.21, -0.02),
                    (0.21, 0.02),
                    (0.78, 0.05),
                ] {
                    let mut stream = FluidParticleEmitter::waterfall_sheet_stream(
                        [lip[0] + lat_frac * half_w, lip[1] + 0.02, lip[2] + 0.14],
                        [0.52 * width_scale, 0.22, 0.16],
                        [dir_x, -0.26, 0.96],
                        3.6 + 1.6 * flood_surge,
                        6.8 + 3.0 * flood_surge,
                        0.28,
                    );
                    stream.size_life_bias = [0.09, 2.20, 2.85, 0.94];
                    stream.flags[1] = FluidParticleKind::PlungeSpray as u32;
                    stream.flags[2] = FluidParticleKind::WaterfallStream as u32;
                    emitters.push(stream);
                }
                // Staggered asymmetric rock-ledge shatter sprays tucked cleanly against cliff outcrops
                let mut ledge_l = FluidParticleEmitter::ledge_impact(
                    [-1.70, 17.60, -14.20],
                    [0.45, 0.35, 0.25],
                    [-0.14, 0.05, 0.99],
                    3.2 + 1.8 * flood_surge,
                    0.20,
                );
                ledge_l.extent_spread[3] = 1.8 + 1.1 * flood_surge;
                ledge_l.size_life_bias = [0.09, 0.45, 0.95, 0.02];
                emitters.push(ledge_l);

                let mut ledge_r = FluidParticleEmitter::ledge_impact(
                    [1.75, 12.20, -13.80],
                    [0.48, 0.35, 0.25],
                    [0.14, 0.05, 0.99],
                    3.4 + 1.8 * flood_surge,
                    0.22,
                );
                ledge_r.extent_spread[3] = 1.9 + 1.1 * flood_surge;
                ledge_r.size_life_bias = [0.09, 0.45, 0.95, 0.02];
                emitters.push(ledge_r);

                // 3 plunge-pool boil splash & low-lying translucent mist plumes right at the impact basin
                for (bx, br, mist_f) in [
                    (-2.0_f32, 2.1_f32, 0.20_f32),
                    (0.0, 2.7, 0.24),
                    (2.0, 2.1, 0.20),
                ] {
                    let mut boil = FluidParticleEmitter::plunge_pool_boil(
                        [impact[0] + bx, 0.15, impact[2] + 0.2],
                        br + 1.8 * flood_surge,
                        2.5 + 2.0 * flood_surge,
                        mist_f,
                    );
                    boil.size_life_bias = [0.14, 0.70, 1.40, mist_f];
                    emitters.push(boil);
                }
            }
            Self::Coastline => {
                let boost = 1.0 + 0.55 * flood_surge;
                emitters.push(coastline_surf_crest_emitter(
                    [-8.0, 0.18, -1.5],
                    [10.0, 0.0, 0.0],
                    [0.10, 0.30, -0.94],
                    2.1 * boost,
                    0.70,
                ));
                emitters.push(coastline_surf_crest_emitter(
                    [8.0, 0.20, 2.5],
                    [11.0, 0.0, 0.0],
                    [-0.08, 0.32, -0.94],
                    2.3 * boost,
                    0.75,
                ));
                emitters.push(coastline_surf_crest_emitter(
                    [-16.0, 0.22, 1.5],
                    [2.0, 0.0, 3.0],
                    [0.72, 0.30, 0.20],
                    2.4 * boost,
                    0.65,
                ));
            }
            Self::Beach => {
                let boost = 1.0 + 0.55 * flood_surge;
                emitters.push(FluidParticleEmitter::surf_roller(
                    [0.0, 0.14, -5.8],
                    [16.0, 0.0, 0.0],
                    [0.0, 0.55, -0.82],
                    1.8 * boost,
                    0.55,
                ));
            }
            Self::RiverDynamic => {
                let speed = 5.2 + 5.5 * flood_surge;
                let z_pts: [f32; 4] = [-22.0, -10.0, 2.0, 14.0];
                for z in z_pts {
                    let cx = 4.2 * (z * 0.095).sin() + 1.8 * (z * 0.21).cos();
                    let wy = Self::RiverDynamic.approx_water_surface_y(cx, z);
                    emitters.push(FluidParticleEmitter::flood_rapids(
                        [cx, wy + 0.25, z],
                        [2.8, 0.0, 3.0],
                        [0.15 * (z * 0.1).cos(), 0.25, 0.94],
                        speed,
                        1.1 + 0.6 * flood_surge,
                    ));
                }
            }
        }
        let mut wade = FluidParticleEmitter::wade_splash(
            wade_pos,
            wade_vel_xz,
            if wade_active { 4.2 } else { 0.4 },
            0.48,
        );
        if !wade_active {
            wade.flags[3] = 0;
        }
        emitters.push(wade);
        emitters
    }

    /// Queue continuous FluidFlux shallow-water forcing impulses for one simulation tick.
    pub fn collect_continuous_impulses(
        self,
        time_s: f32,
        dt: f32,
        flood_pulse: &FloodPulseState,
        out: &mut Vec<GpuFluxImpulse>,
    ) {
        let surge = flood_pulse.surge_intensity();
        match self {
            Self::Waterfall => {
                let site = Self::waterfall_site();
                let impact = site.ballistic_point(1.0, 0.0, flood_pulse.exit_speed_scale());
                let (px, pz) = world_to_cell(impact[0], impact[2]);
                let spillway = WaterfallSpillway {
                    lip_x: 64.0,
                    lip_z: 32.0,
                    cliff_drop_elevation_m: site.drop_height_m,
                    spillway_width_cells: 17.0,
                    plunge_x: px,
                    plunge_z: pz,
                    plunge_radius_cells: 7.5 + 4.5 * surge,
                };
                out.push(spillway.plunge_impulse(
                    flood_pulse.current_discharge_m3_s(),
                    dt,
                    FLUX_CELL_SIZE,
                    9.81,
                ));
                if surge > 0.02 {
                    let flood = FloodSource {
                        source_x: px,
                        source_z: pz + 2.0,
                        radius_cells: 7.0,
                        discharge_rate_m3_s: 36.0 * surge,
                        surge_pulse_duration_s: -1.0,
                        flow_dir_x: 0.0,
                        flow_dir_z: 1.0,
                        exit_speed_mps: 4.5,
                        foam_boost: 0.35 * surge,
                    };
                    out.push(flood.to_impulse(dt, FLUX_CELL_SIZE, 0.0));
                }
                // Upper spillway headwater inflow & cliff-lip overpour drain keeping SWE river flowing
                let (sx, sz) = world_to_cell(0.0, -30.5);
                let spill_source = FloodSource {
                    source_x: sx,
                    source_z: sz,
                    radius_cells: 7.5,
                    discharge_rate_m3_s: 14.0 + 30.0 * surge,
                    surge_pulse_duration_s: -1.0,
                    flow_dir_x: 0.0,
                    flow_dir_z: 1.0,
                    exit_speed_mps: 3.4 + 3.2 * surge,
                    foam_boost: 0.10 + 0.24 * surge,
                };
                let head_imp = spill_source.to_impulse(dt, FLUX_CELL_SIZE, 0.0);
                out.push(head_imp);
                let (lx, lz) = world_to_cell(0.0, -16.6);
                out.push(GpuFluxImpulse::waterfall(
                    lx,
                    lz,
                    8.5,
                    -head_imp.shape[3] * 0.88,
                    0.0,
                    3.8 + 2.8 * surge,
                    0.28 + 0.34 * surge,
                ));
                // Downstream boundary gentle outflow drain at z = +32 m so surge volume drains naturally
                out.push(GpuFluxImpulse::coastal_wave_maker(
                    FluxWaveEdge::Bottom,
                    5.0,
                    -0.025 * (0.2 + surge) * (dt * 60.0),
                    -0.4,
                    0.0,
                ));
            }
            Self::Coastline => {
                let forcing = CoastalWaveForcing {
                    wave_height_m: 0.72 + 0.70 * surge,
                    period_s: 5.2,
                    dir_x: 0.0,
                    dir_z: -1.0,
                    breaking_steepness_ratio: 0.78,
                    reference_depth_m: 3.8,
                };
                out.push(forcing.to_impulse(time_s, dt));
                // Wave-maker along deep bottom edge (z = height - 1) sending swells shoreward (-Z)
                let wave_pulse = (time_s * (TAU / 5.2)).sin().max(0.0);
                out.push(GpuFluxImpulse::coastal_wave_maker(
                    FluxWaveEdge::Bottom,
                    8.0,
                    (0.035 + 0.055 * surge) * wave_pulse * (dt * 60.0),
                    (1.35 + 1.45 * surge) * wave_pulse,
                    0.06 * wave_pulse,
                ));
            }
            Self::Beach => {
                let forcing = CoastalWaveForcing {
                    wave_height_m: 0.18 + 0.36 * surge,
                    period_s: 6.4,
                    dir_x: 0.0,
                    dir_z: -1.0,
                    breaking_steepness_ratio: 0.82,
                    reference_depth_m: 1.3,
                };
                out.push(forcing.to_impulse(time_s, dt));
                let gentle_tide = (time_s * (TAU / 6.4)).sin();
                out.push(GpuFluxImpulse::coastal_wave_maker(
                    FluxWaveEdge::Bottom,
                    6.0,
                    (0.014 * gentle_tide + 0.038 * surge) * (dt * 60.0),
                    0.45 * gentle_tide.max(0.0) + 0.85 * surge,
                    0.02,
                ));
            }
            Self::RiverDynamic => {
                let (sx, sz) = world_to_cell(0.0, -28.0);
                let base_head = FloodSource {
                    source_x: sx,
                    source_z: sz,
                    radius_cells: 8.0,
                    discharge_rate_m3_s: 28.0 + 78.0 * surge,
                    surge_pulse_duration_s: -1.0,
                    flow_dir_x: 0.05,
                    flow_dir_z: 1.0,
                    exit_speed_mps: 3.8 + 4.2 * surge,
                    foam_boost: 0.22 + 0.42 * surge,
                };
                out.push(base_head.to_impulse(dt, FLUX_CELL_SIZE, 0.0));
                // Outflow drain at bottom of canyon (z = +32 m)
                out.push(GpuFluxImpulse::coastal_wave_maker(
                    FluxWaveEdge::Bottom,
                    7.0,
                    -0.06 * (1.0 + 2.2 * surge) * (dt * 60.0),
                    -0.9,
                    0.0,
                ));
            }
        }
    }

    /// Populate static & dynamic 3D world props + `.fpm` cooked assets + waterfall curtain.
    pub fn populate_props(
        self,
        props: &mut FernbankWorldPropsPass,
        flood: &FloodPulseState,
        time_s: f32,
        boat_pose: Option<(Vec3, Quat)>,
        has_fpm: bool,
    ) {
        let surge = flood.surge_intensity();
        match self {
            Self::Waterfall => {
                let site = Self::waterfall_site();
                let gorge: WaterfallGorgeGeometry = site.gorge_geometry();
                for box_prop in &gorge.prop_boxes {
                    push_gorge_prop_box(props, box_prop, has_fpm);
                }
                // Animated braided waterfall curtain (full 22 m drop, zero rectangular sub-sheets)
                let cascade = WaterfallCascadeMesh::generate(&site, flood, 48, 32);
                let wf_pos: Vec<[f32; 3]> = cascade.vertices.iter().map(|v| v.position).collect();
                let wf_nrm: Vec<[f32; 3]> = cascade.vertices.iter().map(|v| v.normal).collect();
                let wf_uvs: Vec<[f32; 2]> = cascade.vertices.iter().map(|v| v.uv).collect();
                let wf_foam: Vec<f32> = cascade.vertices.iter().map(|v| v.foam_weight).collect();
                props.push_waterfall_indexed(
                    &wf_pos,
                    &wf_nrm,
                    &wf_uvs,
                    &wf_foam,
                    &cascade.indices,
                    0.92,
                );

                // Real cooked FluidFlux .fpm boulders (132.fpm, 136.fpm, 140.fpm):
                // Solid 140.fpm outcrops embedded straight into the backing cliff wall (z ~ -15.8..-16.5)
                // and rounded basin boulders grounded cleanly into the plunge pool floor.
                let rock_placements: [(CookedMeshId, [f32; 3], f32, [f32; 3], Option<[f32; 3]>);
                    29] = [
                    // Two prominent mossy crest splitters at the spillway lip (y ~ 22 m, z ~ -16.2 m)
                    (
                        CookedMeshId::FluidFluxRevealRock2,
                        [-1.75, 21.55, -16.20],
                        1.10,
                        [0.42, 0.12, -0.08],
                        Some([0.82, 0.88, 0.80]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [-1.60, 21.50, -15.95],
                        4.40,
                        [-0.55, 0.12, 0.08],
                        Some([0.76, 0.82, 0.78]),
                    ),
                    (
                        CookedMeshId::FluidFluxRevealRock1,
                        [1.65, 21.60, -16.30],
                        1.15,
                        [-0.65, 0.14, 0.10],
                        Some([0.82, 0.88, 0.80]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [1.72, 21.45, -16.00],
                        4.50,
                        [0.85, 0.10, -0.08],
                        Some([0.76, 0.82, 0.78]),
                    ),
                    // Spillway jaw cliffs & upstream river boulders
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [-4.90, 21.25, -16.60],
                        4.80,
                        [0.35, 0.12, -0.15],
                        Some([0.70, 0.76, 0.74]),
                    ),
                    (
                        CookedMeshId::FluidFluxRevealRock1,
                        [-5.25, 22.10, -21.50],
                        1.65,
                        [1.20, 0.10, -0.10],
                        None,
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [-4.35, 21.65, -25.50],
                        4.80,
                        [0.40, 0.10, 0.06],
                        Some([0.72, 0.78, 0.76]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [4.85, 21.35, -16.30],
                        4.60,
                        [-0.90, 0.10, 0.08],
                        Some([0.74, 0.80, 0.76]),
                    ),
                    (
                        CookedMeshId::FluidFluxRevealRock2,
                        [4.95, 21.85, -28.00],
                        1.35,
                        [0.70, 0.10, 0.12],
                        None,
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [4.65, 21.75, -24.80],
                        4.80,
                        [-0.35, 0.08, 0.05],
                        Some([0.74, 0.80, 0.76]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [-0.20, 21.55, -22.80],
                        2.75,
                        [0.25, 0.08, -0.06],
                        Some([0.72, 0.76, 0.78]),
                    ),
                    // Solid 140.fpm cliff-face outcrops deeply embedded into Waterfall Wet Basalt Backing Cliff (z ~ -15.8..-16.5)
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [-1.80, 17.50, -15.80],
                        5.60,
                        [0.35, 0.18, -0.12],
                        Some([0.62, 0.68, 0.70]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [0.40, 16.80, -16.05],
                        5.20,
                        [-0.50, 0.15, 0.10],
                        Some([0.60, 0.66, 0.68]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [-4.75, 15.20, -16.45],
                        6.40,
                        [0.55, 0.18, -0.18],
                        Some([0.60, 0.64, 0.66]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [4.75, 14.80, -16.45],
                        6.40,
                        [-0.60, 0.18, 0.18],
                        Some([0.60, 0.64, 0.66]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [1.85, 11.40, -15.80],
                        5.80,
                        [-0.35, 0.20, 0.10],
                        Some([0.62, 0.68, 0.70]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [-1.95, 10.60, -15.90],
                        5.60,
                        [0.45, 0.18, -0.12],
                        Some([0.60, 0.66, 0.68]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [0.00, 9.20, -16.10],
                        6.20,
                        [1.10, 0.16, -0.08],
                        Some([0.58, 0.64, 0.66]),
                    ),
                    // Lower basalt cliff outcrops firmly embedded at cliff foot (z ~ -15.5..-16.0)
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [-3.20, 3.80, -15.60],
                        6.40,
                        [0.30, 0.22, -0.12],
                        Some([0.58, 0.64, 0.66]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [3.30, 3.60, -15.60],
                        6.40,
                        [-0.40, 0.20, 0.12],
                        Some([0.58, 0.64, 0.66]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [0.00, 4.40, -15.95],
                        6.80,
                        [0.15, 0.24, 0.05],
                        Some([0.56, 0.62, 0.64]),
                    ),
                    // Plunge-pool rim & submerged gorge river boulders resting solidly on the basin floor
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [-7.20, -1.15, -9.50],
                        5.60,
                        [0.85, 0.10, -0.08],
                        None,
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [-8.00, -1.10, -4.80],
                        5.80,
                        [0.45, 0.08, -0.08],
                        None,
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [-6.80, -1.05, -1.80],
                        5.80,
                        [0.60, 0.10, -0.08],
                        Some([0.70, 0.74, 0.76]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [7.40, -1.10, -9.20],
                        5.50,
                        [-0.95, 0.10, 0.08],
                        None,
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [8.10, -1.10, -4.40],
                        5.60,
                        [-0.65, 0.08, 0.08],
                        None,
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [7.00, -1.05, -1.20],
                        5.60,
                        [-1.10, 0.12, 0.08],
                        Some([0.70, 0.74, 0.76]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [-4.40, -1.25, -0.60],
                        4.80,
                        [0.95, 0.08, -0.06],
                        Some([0.68, 0.72, 0.74]),
                    ),
                    (
                        CookedMeshId::FluidFluxRiverRock,
                        [4.60, -1.25, 0.40],
                        4.60,
                        [-1.20, 0.10, 0.05],
                        Some([0.68, 0.72, 0.74]),
                    ),
                ];
                for (id, pos, scale, [yaw, pitch, roll], tint) in rock_placements {
                    let rot = Quat::from_rotation_y(yaw)
                        * Quat::from_rotation_x(pitch)
                        * Quat::from_rotation_z(roll);
                    let model = Mat4::from_scale_rotation_translation(
                        Vec3::splat(scale),
                        rot,
                        Vec3::from_array(pos),
                    );
                    props.push_cooked_instance(id, model, tint, None);
                }
                // Downstream gorge river boulders anchored directly in riverbed / bank
                for (id, rx, rz, scale, yaw) in [
                    (CookedMeshId::FluidFluxRiverRock, -5.6, 6.4, 5.4, 0.95),
                    (CookedMeshId::FluidFluxRiverRock, 5.8, 10.2, 5.2, -1.20),
                    (CookedMeshId::FluidFluxRiverRock, -9.8, -1.2, 5.4, 0.65),
                    (CookedMeshId::FluidFluxRiverRock, 10.2, -1.0, 5.2, -0.85),
                    (CookedMeshId::FluidFluxRiverRock, -12.2, 4.0, 5.0, 0.25),
                    (CookedMeshId::FluidFluxRiverRock, 15.8, 16.0, 4.6, -0.45),
                ] {
                    let ry = self
                        .terrain_height(rx, rz)
                        .min(self.terrain_height(rx * 0.85, rz + 1.2))
                        - 1.05;
                    let model = Mat4::from_scale_rotation_translation(
                        Vec3::splat(scale),
                        Quat::from_rotation_y(yaw),
                        Vec3::new(rx, ry, rz),
                    );
                    props.push_cooked_instance(id, model, None, None);
                }
            }
            Self::Coastline => {
                // Real cooked 29.fpm wooden boat riding live waves
                let (b_pos, b_rot) = boat_pose
                    .unwrap_or_else(|| (Vec3::new(1.5, 0.02, 11.5), Quat::from_rotation_y(0.65)));
                props.push_cooked_instance(
                    CookedMeshId::FluidFluxBoat,
                    Mat4::from_scale_rotation_translation(Vec3::splat(1.05), b_rot, b_pos),
                    None,
                    None,
                );

                // Real cooked 102.fpm palm trees swaying softly in coastal breeze on the sandy bluff
                let palms = [
                    (-4.5, -16.5, 0.92, 0.4),
                    (12.5, -18.0, 1.05, 1.8),
                    (19.0, -14.2, 0.86, 2.9),
                    (-13.2, -19.5, 0.98, 4.1),
                ];
                for (px, pz, sc, yaw) in palms {
                    let py = self.terrain_height(px, pz) - 0.15;
                    let sway = (time_s * 1.3 + px * 0.4).sin() * 0.028;
                    let rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_z(sway);
                    props.push_cooked_instance(
                        CookedMeshId::FluidFluxPalm,
                        Mat4::from_scale_rotation_translation(
                            Vec3::splat(sc),
                            rot,
                            Vec3::new(px, py, pz),
                        ),
                        None,
                        None,
                    );
                }

                // Real cooked .fpm headland & surf boulders
                let rocks = [
                    (CookedMeshId::FluidFluxRevealRock1, -21.0, -2.0, 1.85, 0.4),
                    (CookedMeshId::FluidFluxRevealRock2, -17.5, 5.0, 1.35, 1.5),
                    (CookedMeshId::FluidFluxRiverRock, -15.5, -6.5, 3.1, -0.7),
                    (CookedMeshId::FluidFluxRiverRock, 17.5, -2.0, 2.4, 2.1),
                    (CookedMeshId::FluidFluxRevealRock2, -23.5, -10.0, 2.1, -1.1),
                ];
                for (id, rx, rz, scale, yaw) in rocks {
                    let ry = self.terrain_height(rx, rz) - 0.18;
                    props.push_cooked_instance(
                        id,
                        Mat4::from_scale_rotation_translation(
                            Vec3::splat(scale),
                            Quat::from_rotation_y(yaw),
                            Vec3::new(rx, ry, rz),
                        ),
                        None,
                        None,
                    );
                }
            }
            Self::Beach => {
                // Moored 29.fpm boat gently bobbing in the shallow turquoise lagoon
                let (b_pos, b_rot) = boat_pose
                    .unwrap_or_else(|| (Vec3::new(-7.5, 0.02, 5.5), Quat::from_rotation_y(1.1)));
                props.push_cooked_instance(
                    CookedMeshId::FluidFluxBoat,
                    Mat4::from_scale_rotation_translation(Vec3::splat(0.95), b_rot, b_pos),
                    None,
                    None,
                );

                // Palms along the sunlit golden sand berm
                for (px, pz, sc, yaw) in [(-12.5, -16.5, 0.95, 0.8), (13.0, -15.0, 1.02, 2.3)] {
                    let py = self.terrain_height(px, pz) - 0.12;
                    let sway = (time_s * 1.1 + px).sin() * 0.02;
                    props.push_cooked_instance(
                        CookedMeshId::FluidFluxPalm,
                        Mat4::from_scale_rotation_translation(
                            Vec3::splat(sc),
                            Quat::from_rotation_y(yaw) * Quat::from_rotation_z(sway),
                            Vec3::new(px, py, pz),
                        ),
                        None,
                        None,
                    );
                }
                // Shallow lagoon rocks with caustics shimmering around them
                for (id, rx, rz, sc, yaw) in [
                    (CookedMeshId::FluidFluxRiverRock, 9.5, 4.0, 2.8, 0.5),
                    (CookedMeshId::FluidFluxRiverRock, -11.0, 9.0, 3.1, -1.2),
                    (CookedMeshId::FluidFluxRevealRock2, 16.5, -7.5, 1.1, 0.9),
                ] {
                    let ry = self.terrain_height(rx, rz) - 0.12;
                    props.push_cooked_instance(
                        id,
                        Mat4::from_scale_rotation_translation(
                            Vec3::splat(sc),
                            Quat::from_rotation_y(yaw),
                            Vec3::new(rx, ry, rz),
                        ),
                        None,
                        None,
                    );
                }
            }
            Self::RiverDynamic => {
                // Mid-stream river boulders deflecting rapids + canyon flank outcrops
                let rocks = [
                    (CookedMeshId::FluidFluxRevealRock1, -1.2, -14.0, 1.25, 0.6),
                    (CookedMeshId::FluidFluxRevealRock2, 2.8, -4.5, 1.35, -0.4),
                    (CookedMeshId::FluidFluxRiverRock, -2.4, 6.5, 3.4, 1.2),
                    (CookedMeshId::FluidFluxRiverRock, 1.9, 17.0, 3.1, -0.9),
                    (CookedMeshId::FluidFluxRevealRock1, -12.5, -18.0, 2.2, 0.2),
                    (CookedMeshId::FluidFluxRevealRock2, 13.8, -2.0, 1.9, 2.4),
                    (CookedMeshId::FluidFluxRevealRock1, -13.2, 12.0, 2.0, -1.5),
                ];
                for (id, rx, rz, sc, yaw) in rocks {
                    let ry = self.terrain_height(rx, rz) - 0.20;
                    props.push_cooked_instance(
                        id,
                        Mat4::from_scale_rotation_translation(
                            Vec3::splat(sc),
                            Quat::from_rotation_y(yaw),
                            Vec3::new(rx, ry, rz),
                        ),
                        None,
                        None,
                    );
                }
                // Wooden headwater flood-gate sluice arch at z = -28
                let gate_y = self.terrain_height(0.0, -28.0);
                let gate_open = 0.4 + 2.2 * surge;
                props.push_box(
                    Vec3::new(-6.2, gate_y + 2.8, -28.0),
                    Vec3::new(0.7, 3.2, 0.7),
                    Quat::IDENTITY,
                    [0.32, 0.24, 0.17],
                    0.75,
                    0.05,
                    0.0,
                    material_kind::GENERIC_PBR,
                );
                props.push_box(
                    Vec3::new(6.2, gate_y + 2.8, -28.0),
                    Vec3::new(0.7, 3.2, 0.7),
                    Quat::IDENTITY,
                    [0.32, 0.24, 0.17],
                    0.75,
                    0.05,
                    0.0,
                    material_kind::GENERIC_PBR,
                );
                props.push_box(
                    Vec3::new(0.0, gate_y + 4.4 + gate_open, -28.0),
                    Vec3::new(6.6, 0.85, 0.45),
                    Quat::IDENTITY,
                    [0.24, 0.26, 0.28],
                    0.55,
                    0.45,
                    0.0,
                    material_kind::BRUSHED_STEEL,
                );
            }
        }
    }
}

fn push_gorge_prop_box(props: &mut FernbankWorldPropsPass, b: &GorgePropBox, has_fpm: bool) {
    // NEVER draw PlungeLagoon or SpillwayWater as glowing EMISSIVE_TECH cyan boxes:
    // the real FluidFluxGpu water surface mesh covers both the plunge pool and spillway!
    // When cooked .fpm volcanic boulders & contoured canyon terrain are active, keep the dark wet
    // waterfall backing cliff and spillway channel walls, skipping sharp Lego outer cliff/ramp boxes.
    match b.kind {
        GorgePropKind::PlungeLagoon | GorgePropKind::SpillwayWater => return,
        GorgePropKind::PlungeBoulder | GorgePropKind::RockLedge | GorgePropKind::ApproachRamp
            if has_fpm =>
        {
            return;
        }
        GorgePropKind::GorgeCliffWall
            if has_fpm && b.label != "Waterfall Wet Basalt Backing Cliff" =>
        {
            return;
        }
        _ => {}
    }
    let center = Vec3::from_array(b.center);
    let half = Vec3::from_array(b.half_extents);
    let rot = Quat::from_rotation_y(b.yaw_rad) * Quat::from_rotation_x(b.pitch_rad);
    let col = [b.color_rgba[0], b.color_rgba[1], b.color_rgba[2]];
    let mat = match b.kind {
        GorgePropKind::OverlookPlatform | GorgePropKind::StoneParapet => material_kind::CONCRETE,
        _ => material_kind::BASALT_ROCK,
    };
    if b.is_ramp {
        props.push_ramp(center, half, rot, col, b.roughness, b.metallic, 0.0, mat);
    } else {
        props.push_box(center, half, rot, col, b.roughness, b.metallic, 0.0, mat);
    }
}

fn coastline_surf_crest_emitter(
    origin: [f32; 3],
    half_extent: [f32; 3],
    dir: [f32; 3],
    speed: f32,
    band_radius: f32,
) -> FluidParticleEmitter {
    let mut em = FluidParticleEmitter::surf_roller(origin, half_extent, dir, speed, band_radius);
    // Crisp low-lying crest spray droplets + delicate lacy SurfFoam wisps only (no tall mist fog wall)
    em.size_life_bias = [0.048, 0.22, 0.52, 0.62];
    em.flags[1] = FluidParticleKind::WadeSplash as u32;
    em.flags[2] = FluidParticleKind::SurfFoam as u32;
    em
}

fn waterfall_adjusted_height(
    fpl: f32,
    x: f32,
    z: f32,
    lip_x: f32,
    lip_z: f32,
    lower_y: f32,
) -> f32 {
    if z <= lip_z + 1.4 && z >= -160.0 {
        let dx = (x - lip_x).abs();
        let bank_w = 1.0 - smoothstep(10.0, 38.0, dx);
        let z_w = 1.0 - smoothstep(lip_z - 0.8, lip_z + 1.2, z);
        let w_tot = bank_w * z_w;
        if w_tot > 0.001 {
            let ch_w = 1.0 - smoothstep(5.2, 7.6, dx);
            let lip_bed = 6.95 + (-2.0 - z).max(0.0) * 0.015;
            let shoulder = smoothstep(7.2, 22.0, dx);
            let bank_rim = 8.45 + shoulder * 2.2 + (fbm2(x * 0.14, z * 0.14) - 0.5) * 1.4;
            let target = bank_rim + (lip_bed - bank_rim) * ch_w;
            return fpl + (fpl.max(target) - fpl) * w_tot;
        }
    }
    let mut out_h = fpl;
    let cx = lip_x - 0.5;
    let cz = 29.0_f32;
    let rx = 16.2_f32;
    let rz = if z < cz { 17.0_f32 } else { 21.5_f32 };
    let n_org = (fbm2(x * 0.09 + 1.7, z * 0.09 - 2.3) - 0.5) * 0.14;
    let dx_n = (x - cx) / rx;
    let dz_n = (z - cz) / rz;
    let r4 = dx_n * dx_n * dx_n * dx_n + dz_n * dz_n * dz_n * dz_n;
    let r = r4.sqrt().sqrt() + n_org;
    let cliff_gate = smoothstep(lip_z + 8.8, lip_z + 11.4, z);
    let basin_w = (1.0 - smoothstep(0.80, 1.14, r)) * cliff_gate;
    if basin_w > 0.001 {
        let depth_m = 1.85
            + 1.55 * (1.0 - smoothstep(0.28, 0.92, r))
            + (fbm2(x * 0.18, z * 0.18) - 0.5) * 0.24;
        let target_bed = lower_y - depth_m;
        out_h = out_h.min(out_h + (target_bed - out_h) * basin_w);
    }
    if z > 51.0 {
        let apron_x = 1.0 - smoothstep(14.0, 26.0, (x - cx).abs());
        let apron_z = smoothstep(51.5, 55.0, z) * (1.0 - smoothstep(64.0, 74.0, z));
        let apron_w = apron_x * apron_z;
        if apron_w > 0.001 {
            let apron_y = lower_y
                + 0.65
                + 0.65 * smoothstep(53.0, 58.0, z)
                + (fbm2(x * 0.16, z * 0.16) - 0.5) * 0.30;
            out_h = out_h.max(out_h + (apron_y - out_h) * apron_w);
        }
    }
    out_h
}

// ============================================================================
// 2b. Active Preset World (Extracted world.json + .fpl/.fpm OR Wave 38 Fallback)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct FluxDomainBounds {
    center_x: f32,
    center_z: f32,
    cell_size: f32,
    dim: u32,
    play_x_min: f32,
    play_x_max: f32,
    play_z_min: f32,
    play_z_max: f32,
}

impl FluxDomainBounds {
    const fn fallback() -> Self {
        Self {
            center_x: 0.0,
            center_z: 0.0,
            cell_size: FLUX_CELL_SIZE,
            dim: FLUX_DIM,
            play_x_min: -30.5,
            play_x_max: 30.5,
            play_z_min: -30.5,
            play_z_max: 30.5,
        }
    }

    #[inline]
    fn size(self) -> f32 {
        (self.dim as f32) * self.cell_size
    }

    #[inline]
    fn half(self) -> f32 {
        self.size() * 0.5
    }

    #[inline]
    fn x_min(self) -> f32 {
        self.center_x - self.half()
    }

    #[inline]
    fn x_max(self) -> f32 {
        self.center_x + self.half()
    }

    #[inline]
    fn z_min(self) -> f32 {
        self.center_z - self.half()
    }

    #[inline]
    fn z_max(self) -> f32 {
        self.center_z + self.half()
    }

    #[inline]
    fn world_to_cell(self, x: f32, z: f32) -> (f32, f32) {
        let cx = (x - self.x_min()) / self.cell_size - 0.5;
        let cz = (z - self.z_min()) / self.cell_size - 0.5;
        (cx, cz)
    }

    #[inline]
    fn cell_to_world(self, cx: u32, cz: u32) -> (f32, f32) {
        let x = self.x_min() + (cx as f32 + 0.5) * self.cell_size;
        let z = self.z_min() + (cz as f32 + 0.5) * self.cell_size;
        (x, z)
    }

    #[inline]
    fn in_domain(self, x: f32, z: f32) -> bool {
        let margin = self.cell_size;
        (x - self.center_x).abs() <= self.half() - margin
            && (z - self.center_z).abs() <= self.half() - margin
    }
}

#[derive(Clone, Debug)]
struct ActivePresetWorld {
    preset: FluidFluxPreset,
    extracted_map: Option<&'static str>,
    domain: FluxDomainBounds,
    terrain: Option<Arc<FplHeightfield>>,
    land_gpu_bounds: [f32; 4],
    land_tex_w: u32,
    land_tex_h: u32,
    static_meshes: Vec<PlacedStaticMesh>,
    colliders: StaticPropColliders,
    waterfall_site: WaterfallCliffSite,
    waterfall_lower_water_y: f32,
    waterfall_upper_water_y: f32,
    sea_level_y: f32,
    spawn_pos: [f32; 3],
    spawn_yaw: f32,
    spawn_pitch: f32,
    boat_anchor: Option<([f32; 3], Quat)>,
    crate_anchors: Vec<([f32; 3], Quat, [f32; 3])>,
    dam_anchor: Option<Mat4>,
    rotator_anchor: Option<([f32; 3], Vec3)>,
    #[allow(dead_code)]
    ism_instance_count: usize,
    #[allow(dead_code)]
    spline_part_count: usize,
    #[allow(dead_code)]
    loaded_mesh_ids: Vec<u32>,
}

impl ActivePresetWorld {
    fn from_preset(preset: FluidFluxPreset) -> Self {
        if let Some(cache) = ExtractedSceneCache::get() {
            if let Some(extracted) = Self::try_from_extracted(preset, cache) {
                return extracted;
            }
        }
        Self::fallback_world(preset)
    }

    fn fallback_world(preset: FluidFluxPreset) -> Self {
        let (spawn_pos, spawn_yaw, spawn_pitch) = preset.spawn_pose();
        Self {
            preset,
            extracted_map: None,
            domain: FluxDomainBounds::fallback(),
            terrain: None,
            land_gpu_bounds: [-32.0, 32.0, -32.0, 32.0],
            land_tex_w: 2,
            land_tex_h: 2,
            static_meshes: Vec::new(),
            colliders: StaticPropColliders::default(),
            waterfall_site: FluidFluxPreset::waterfall_site(),
            waterfall_lower_water_y: 0.0,
            waterfall_upper_water_y: 22.02,
            sea_level_y: 0.0,
            spawn_pos,
            spawn_yaw,
            spawn_pitch,
            boat_anchor: None,
            crate_anchors: Vec::new(),
            dam_anchor: None,
            rotator_anchor: None,
            ism_instance_count: 0,
            spline_part_count: 0,
            loaded_mesh_ids: Vec::new(),
        }
    }

    fn try_from_extracted(
        preset: FluidFluxPreset,
        cache: &'static ExtractedSceneCache,
    ) -> Option<Self> {
        let map_name: &'static str = match preset {
            FluidFluxPreset::Waterfall => "FluxWaterfallMap",
            FluidFluxPreset::Coastline => "FluxCoastlineMap",
            FluidFluxPreset::Beach => "FluxBeachMap",
            FluidFluxPreset::RiverDynamic => "FluxRiverDynamicMap",
        };
        let map = cache.map_by_name(map_name)?;
        let terrain = cache.terrain_for_map(map_name);

        let mut static_meshes = Vec::new();
        let mut colliders = StaticPropColliders::default();
        let mut boat_anchor: Option<([f32; 3], Quat)> = None;
        let mut crate_anchors: Vec<([f32; 3], Quat, [f32; 3])> = Vec::new();
        let mut dam_anchor: Option<Mat4> = None;
        let mut rotator_anchor: Option<([f32; 3], Vec3)> = None;
        let mut sim_domain_pos: Option<[f32; 3]> = None;
        let mut splash_top: Option<[f32; 3]> = None;
        let mut splash_bot: Option<[f32; 3]> = None;
        let mut source_lower_y: Option<f32> = None;
        let mut ocean_wave_y: Option<f32> = None;
        let mut player_starts: Vec<(String, [f32; 3])> = Vec::new();
        let mut ism_instance_count = 0usize;
        let mut spline_part_count = 0usize;
        let mut mesh_id_set: Vec<u32> = Vec::new();

        for actor in &map.actors {
            let cls = actor.class_name.as_str();
            if cls == "BP_FluxSimulationDomain_C" && !actor.hidden {
                sim_domain_pos = Some(actor.transform.position_m);
            } else if cls == "BP_FluxOceanWave_C" {
                ocean_wave_y = Some(actor.transform.position_m[1]);
            } else if cls == "PlayerStart" {
                player_starts.push((actor.name.clone(), actor.transform.position_m));
            } else if cls == "BP_FluxNiagaraActor_C" {
                if actor.name == "BP_FluxSplashes" {
                    splash_top = Some(actor.transform.position_m);
                } else if actor.name == "BP_FluxSplashes2" {
                    splash_bot = Some(actor.transform.position_m);
                }
            } else if cls == "BP_FluxModifierSourceActor_C"
                && actor.name == "BP_FluxModifierSourceActor_2"
            {
                source_lower_y = Some(actor.transform.position_m[1]);
            }

            if cls == "BP_FluxBoatPawn_C" && !actor.hidden {
                if boat_anchor.is_none()
                    || actor.name.ends_with("_C_1")
                    || actor.name.ends_with("2")
                {
                    let m = Mat4::from_cols_array(&actor.transform.matrix_fp);
                    let (_, rot, tr) = m.to_scale_rotation_translation();
                    boat_anchor = Some((tr.to_array(), rot));
                }
                continue;
            }
            if cls == "BP_FluxCrate_C" && !actor.hidden {
                let m = Mat4::from_cols_array(&actor.transform.matrix_fp);
                let (sc, rot, tr) = m.to_scale_rotation_translation();
                crate_anchors.push((tr.to_array(), rot, sc.to_array()));
                continue;
            }
            if cls == "BP_BreakableDam_C" && !actor.hidden {
                if let Some(p) = actor.parts.first() {
                    dam_anchor = Some(Mat4::from_cols_array(&p.transform.matrix_fp));
                }
                continue;
            }
            if cls == "BP_FluxRotatorActor_C" && !actor.hidden {
                rotator_anchor = Some((actor.transform.position_m, Vec3::ZERO));
                // Include its structural leg support boxes (Cube3/Cube4) as static props
                for p in &actor.parts {
                    if p.name == "Cube3" || p.name == "Cube4" {
                        let m = Mat4::from_cols_array(&p.transform.matrix_fp);
                        static_meshes.push(PlacedStaticMesh {
                            mesh_id: 1000001,
                            model: m,
                            actor_name: actor.name.clone(),
                            class_name: actor.class_name.clone(),
                            material_override: p.materials.first().copied().filter(|&id| id > 0),
                            tint: [1.0; 4],
                        });
                    }
                }
                continue;
            }

            for part in &actor.parts {
                if let Some(inst) = &part.instances {
                    ism_instance_count += inst.len();
                }
                if part.spline.is_some() {
                    spline_part_count += 1;
                }
                if !should_render_extracted_actor_part(actor, part) {
                    continue;
                }
                let Some(mid) = part.mesh_id else {
                    continue;
                };
                if !mesh_id_set.contains(&mid) {
                    mesh_id_set.push(mid);
                }
                let model = Mat4::from_cols_array(&part.transform.matrix_fp);
                if mid < 1_000_000 {
                    if let Some(mesh) = cache.batch_mesh(mid) {
                        if matches!(mid, 132 | 136 | 140 | 226 | 238 | 239) {
                            colliders.push_mesh(&mesh, model);
                        }
                    }
                } else if mid == 1000001 {
                    colliders.push_unit_box(model);
                }
                static_meshes.push(PlacedStaticMesh {
                    mesh_id: mid,
                    model,
                    actor_name: actor.name.clone(),
                    class_name: actor.class_name.clone(),
                    material_override: part.materials.first().copied().filter(|&id| id > 0),
                    tint: [1.0; 4],
                });
            }
        }
        // Frame Waterfall & RiverDynamic gorges with real SM_PlantBending (115), SM_Leaf (101) & SM_Palm (102)
        if preset == FluidFluxPreset::Waterfall {
            let lip_x = splash_top.map_or(-37.10, |p| p[0]);
            let lip_z = 1.50_f32;
            let lower_y = source_lower_y.unwrap_or(-28.52);
            let ground_or_rock = |x: f32, z: f32, max_ceil: f32| -> f32 {
                let raw_g = terrain
                    .as_ref()
                    .map_or(lower_y, |hf| hf.sample_clamped(x, z));
                let g = waterfall_adjusted_height(raw_g, x, z, lip_x, lip_z, lower_y);
                colliders
                    .highest_floor_at(x, z, max_ceil)
                    .unwrap_or(g)
                    .max(g)
            };
            // Tropical cliff palms framing upper gorge rim & mossy bank boulders (avoiding camera lines)
            let palms: [([f32; 2], f32, f32); 6] = [
                ([lip_x - 16.5, -4.5], 0.72, 0.8),
                ([lip_x + 15.8, -3.5], 0.78, 2.1),
                ([lip_x - 19.5, 16.0], 0.84, 3.6),
                ([lip_x + 19.2, 19.0], 0.76, 4.9),
                ([lip_x - 22.0, 38.0], 0.90, 1.3),
                ([lip_x + 27.5, 32.0], 0.82, 5.4),
            ];
            for (i, ([px, pz], sc, yaw)) in palms.into_iter().enumerate() {
                let py = ground_or_rock(px, pz, 14.0) - 0.45;
                let model = Mat4::from_scale_rotation_translation(
                    Vec3::splat(sc),
                    Quat::from_rotation_y(yaw),
                    Vec3::new(px, py, pz),
                );
                static_meshes.push(PlacedStaticMesh {
                    mesh_id: 102,
                    model,
                    actor_name: format!("GorgePalm_{i}"),
                    class_name: "StaticMeshActor".to_string(),
                    material_override: None,
                    tint: [0.84, 0.84, 0.82, 0.35 + (i as f32) * 0.7],
                });
            }
            // Lush tropical SM_Leaf (101) & clustered SM_PlantBending (115) strictly on dry mossy rock banks & rims
            let foliage_spots: [(u32, f32, f32, f32, f32); 32] = [
                // Left & right spillway rim ferns (wide 101 fronds + grass clumps)
                (101, lip_x - 8.2, -2.5, 2.2, 0.4),
                (101, lip_x - 8.6, -2.8, 2.0, 2.5),
                (101, lip_x - 9.2, -8.5, 2.4, 1.7),
                (101, lip_x - 8.4, -15.5, 2.1, 2.9),
                (101, lip_x + 8.0, -3.0, 2.2, 4.1),
                (101, lip_x + 8.5, -3.4, 2.0, 1.1),
                (101, lip_x + 9.2, -10.0, 2.3, 0.9),
                (101, lip_x + 8.4, -18.0, 2.1, 5.2),
                (115, lip_x - 7.8, -5.0, 2.5, 1.2),
                (115, lip_x + 8.0, -6.0, 2.6, 3.8),
                // Mid-cliff mossy rock ledge foliage framing the falls
                (101, lip_x - 10.5, 4.5, 2.5, 2.2),
                (101, lip_x + 11.2, 5.2, 2.5, 4.7),
                (101, lip_x - 11.8, 7.0, 2.4, 0.6),
                (101, lip_x + 12.0, 7.5, 2.3, 3.1),
                // Dry mossy gorge banks, boulder shelves & foreground shore apron (never mid-pool water!)
                (101, lip_x - 21.8, 12.4, 2.0, 1.1),
                (101, lip_x - 19.8, 11.4, 1.9, 3.4),
                (115, lip_x - 23.6, 39.7, 2.1, 1.5),
                (101, lip_x - 23.2, 40.2, 1.9, 4.3),
                (101, lip_x - 18.5, 11.2, 2.0, 0.5),
                (101, lip_x + 18.2, 11.5, 2.0, 2.1),
                (101, lip_x + 18.8, 18.5, 2.1, 5.1),
                (101, lip_x + 20.5, 20.0, 2.0, 1.9),
                (115, lip_x + 19.6, 19.2, 2.1, 4.0),
                (101, lip_x + 22.5, 22.8, 2.0, 0.8),
                (115, lip_x - 20.2, 12.0, 2.0, 2.7),
                (115, lip_x + 17.6, 10.2, 2.0, 3.9),
                (101, -46.5, 55.2, 2.1, 2.8),
                (101, -34.0, 56.0, 2.0, 3.9),
                (101, -41.48, 56.5, 2.1, 1.4),
                (101, -40.20, 58.5, 2.0, 3.7),
                (115, -42.90, 59.0, 2.2, 5.5),
                (101, -41.10, 57.8, 2.0, 0.9),
            ];
            for (i, (mid, fx, fz, sc, yaw)) in foliage_spots.into_iter().enumerate() {
                let fy = if fz <= 2.0 {
                    ground_or_rock(fx, fz, 12.0).max(8.2) - 0.14
                } else {
                    let bank_y = ground_or_rock(fx, fz, if fz <= 12.0 { 12.0 } else { 4.5 });
                    if bank_y < lower_y - 0.04 {
                        continue;
                    }
                    bank_y - 0.30
                };
                let model = Mat4::from_scale_rotation_translation(
                    Vec3::new(sc, sc * 1.10, sc),
                    Quat::from_rotation_y(yaw),
                    Vec3::new(fx, fy, fz),
                );
                static_meshes.push(PlacedStaticMesh {
                    mesh_id: mid,
                    model,
                    actor_name: format!("GorgeFoliage_{i}"),
                    class_name: "StaticMeshActor".to_string(),
                    material_override: None,
                    tint: [0.68, 0.78, 0.56, 0.25 + (i as f32) * 0.55],
                });
            }
        } else if preset == FluidFluxPreset::RiverDynamic {
            for i in 0..14 {
                let z = -20.0 + (i as f32) * 4.5;
                let center_x = -33.5 + 8.5 * ((z + 6.0) * 0.055).sin();
                let side = if i % 2 == 0 { -1.0 } else { 1.0 };
                let fx = center_x + side * (12.5 + ((i * 7) % 5) as f32 * 0.9);
                let fy = Self::canyon_terrain_height(fx, z) - 0.08;
                let sc = 2.6 + ((i * 3) % 4) as f32 * 0.35;
                let model = Mat4::from_scale_rotation_translation(
                    Vec3::splat(sc),
                    Quat::from_rotation_y((i as f32) * 1.1),
                    Vec3::new(fx, fy, z),
                );
                static_meshes.push(PlacedStaticMesh {
                    mesh_id: 115,
                    model,
                    actor_name: format!("RiverFern_{i}"),
                    class_name: "StaticMeshActor".to_string(),
                    material_override: None,
                    tint: [0.90, 1.0, 0.82, (i as f32) * 0.6],
                });
            }
        }
        mesh_id_set.sort_unstable();

        let (domain, lower_y, upper_y, sea_y, wf_site, (spawn_pos, spawn_yaw, spawn_pitch)) =
            match preset {
                FluidFluxPreset::Waterfall => {
                    let sim_x = sim_domain_pos.map_or(-39.072949, |p| p[0]);
                    let domain = FluxDomainBounds {
                        center_x: sim_x,
                        center_z: 12.0,
                        cell_size: 1.0,
                        dim: FLUX_DIM,
                        play_x_min: -94.0,
                        play_x_max: 16.0,
                        play_z_min: -56.0,
                        play_z_max: 78.0,
                    };
                    let lip_x = splash_top.map_or(-37.10, |p| p[0]);
                    let lip_z = 1.50_f32;
                    let lip_y = 7.20_f32;
                    let lower_y = source_lower_y.unwrap_or(-28.52);
                    let upper_y = 7.80_f32;
                    let drop_h = (lip_y - lower_y).max(12.0);
                    let site = WaterfallCliffSite::new(
                        [lip_x, lip_y, lip_z],
                        [0.0, 0.0, 1.0],
                        drop_h,
                        11.0,
                        splash_bot.map_or(5.3, |_| 5.35),
                    );
                    // Panoramic gorge overlook framing BOTH the dark olive-emerald plunge pool & full 35.7m braided falls
                    let sx = -21.2_f32;
                    let sz = 55.2_f32;
                    let ground_t = terrain
                        .as_ref()
                        .map_or(-30.0, |hf| hf.sample_clamped(sx, sz));
                    let rock_y = colliders
                        .highest_floor_at(sx, sz, 10.0)
                        .unwrap_or(lower_y + 5.6)
                        .max(ground_t)
                        .max(lower_y + 5.6);
                    let eye = Vec3::new(sx, rock_y + 1.65, sz);
                    let target = Vec3::new(lip_x - 0.5, lower_y + 9.2, 13.0);
                    let dir = (target - eye).normalize();
                    let yaw = dir.x.atan2(-dir.z);
                    let pitch = dir.y.asin();
                    (
                        domain,
                        lower_y,
                        upper_y,
                        lower_y,
                        site,
                        ([sx, rock_y, sz], yaw, pitch),
                    )
                }
                FluidFluxPreset::Coastline => {
                    let domain = FluxDomainBounds {
                        center_x: 36.0,
                        center_z: 42.0,
                        cell_size: 1.0,
                        dim: FLUX_DIM,
                        play_x_min: -24.0,
                        play_x_max: 230.0,
                        play_z_min: -70.0,
                        play_z_max: 110.0,
                    };
                    let sea_y = ocean_wave_y.unwrap_or(10.0);
                    let ps = player_starts
                        .iter()
                        .find(|(n, _)| n == "PlayerStart_2")
                        .map(|(_, p)| *p)
                        .unwrap_or([55.17, 10.44, 61.10]);
                    let ground = terrain
                        .as_ref()
                        .map_or(ps[1], |hf| hf.sample_clamped(ps[0], ps[2]));
                    let eye = Vec3::new(ps[0], ground + 1.65, ps[2]);
                    let boat_p = boat_anchor
                        .map_or(Vec3::new(45.35, sea_y + 0.5, 34.70), |(p, _)| {
                            Vec3::from_array(p)
                        });
                    let dir = (boat_p - eye).normalize();
                    let yaw = dir.x.atan2(-dir.z);
                    let pitch = dir.y.asin().clamp(-0.6, 0.3);
                    (
                        domain,
                        sea_y,
                        sea_y,
                        sea_y,
                        FluidFluxPreset::waterfall_site(),
                        ([ps[0], ground, ps[2]], yaw, pitch),
                    )
                }
                FluidFluxPreset::Beach => {
                    let sim_x = sim_domain_pos.map_or(-4.724762, |p| p[0]);
                    let domain = FluxDomainBounds {
                        center_x: sim_x,
                        center_z: 24.0,
                        cell_size: 0.625,
                        dim: FLUX_DIM,
                        play_x_min: -60.0,
                        play_x_max: 55.0,
                        play_z_min: -45.0,
                        play_z_max: 75.0,
                    };
                    let sea_y = 0.15_f32;
                    let sx = -18.84_f32;
                    let sz = 45.88_f32;
                    let ground = terrain
                        .as_ref()
                        .map_or(0.25, |hf| hf.sample_clamped(sx, sz))
                        .max(sea_y + 0.12);
                    let eye = Vec3::new(sx, ground + 1.65, sz);
                    let boat_p = boat_anchor
                        .map_or(Vec3::new(28.27, 0.80, 29.00), |(p, _)| Vec3::from_array(p));
                    let dir = (boat_p - eye).normalize();
                    let yaw = dir.x.atan2(-dir.z);
                    let pitch = dir.y.asin().clamp(-0.6, 0.3);
                    (
                        domain,
                        sea_y,
                        sea_y,
                        sea_y,
                        FluidFluxPreset::waterfall_site(),
                        ([sx, ground, sz], yaw, pitch),
                    )
                }
                FluidFluxPreset::RiverDynamic => {
                    let center_x = sim_domain_pos.map_or(-37.6, |p| p[0]);
                    let center_z = sim_domain_pos.map_or(25.3, |p| p[2]);
                    let domain = FluxDomainBounds {
                        center_x,
                        center_z,
                        cell_size: 0.80,
                        dim: FLUX_DIM,
                        play_x_min: center_x - 48.0,
                        play_x_max: center_x + 48.0,
                        play_z_min: center_z - 50.0,
                        play_z_max: center_z + 50.0,
                    };
                    let ps = player_starts
                        .iter()
                        .find(|(n, _)| n == "PlayerStart_2")
                        .map(|(_, p)| *p)
                        .unwrap_or([-46.94, 5.42, -22.61]);
                    let ground = Self::canyon_terrain_height(ps[0], ps[2]);
                    let stand_y = ps[1].max(ground);
                    let eye = Vec3::new(ps[0], stand_y + 1.65, ps[2]);
                    let target = Vec3::new(-32.0, -0.5, 14.0);
                    let dir = (target - eye).normalize();
                    let yaw = dir.x.atan2(-dir.z);
                    let pitch = dir.y.asin();
                    (
                        domain,
                        -2.0,
                        1.4,
                        -1.5,
                        FluidFluxPreset::waterfall_site(),
                        ([ps[0], stand_y, ps[2]], yaw, pitch),
                    )
                }
            };

        let (land_gpu_bounds, land_tex_w, land_tex_h) = if let Some(hf) = &terrain {
            let (b, tw, th) = hf.gpu_rect_for_center(domain.center_x, domain.center_z, 320.0, 512);
            if preset == FluidFluxPreset::Waterfall {
                (b, (tw * 2).min(512), (th * 2).min(512))
            } else {
                (b, tw, th)
            }
        } else {
            (
                [
                    domain.x_min(),
                    domain.x_max(),
                    domain.z_min(),
                    domain.z_max(),
                ],
                2,
                2,
            )
        };

        Some(Self {
            preset,
            extracted_map: Some(map_name),
            domain,
            terrain,
            land_gpu_bounds,
            land_tex_w,
            land_tex_h,
            static_meshes,
            colliders,
            waterfall_site: wf_site,
            waterfall_lower_water_y: lower_y,
            waterfall_upper_water_y: upper_y,
            sea_level_y: sea_y,
            spawn_pos,
            spawn_yaw,
            spawn_pitch,
            boat_anchor,
            crate_anchors,
            dam_anchor,
            rotator_anchor,
            ism_instance_count,
            spline_part_count,
            loaded_mesh_ids: mesh_id_set,
        })
    }

    fn canyon_terrain_height(x: f32, z: f32) -> f32 {
        // Channel winds from upper inlet (-34, -25.9) past dam (-46, 8.7) and boat (-27.8, 23) to outlet (-35, 76.5)
        let center_x = -33.5 + 8.5 * ((z + 6.0) * 0.055).sin();
        let half_w = 13.5 + 2.5 * (z * 0.04).cos();
        let dist = (x - center_x).abs();
        let bank = smoothstep(half_w - 4.0, half_w + 11.0, dist);
        let slope = -1.6 - (z + 25.9) * 0.022;
        let bed = slope + fbm2(x * 0.14, z * 0.14) * 0.55;
        let rim = 5.4 + fbm2(x * 0.10 + 4.1, z * 0.10 - 2.3) * 2.4;
        bed + bank * (rim - bed)
    }

    fn flux_config(&self) -> FluidFluxGpuConfig {
        let mut cfg = self.preset.flux_config();
        cfg.cell_size = self.domain.cell_size;
        cfg
    }

    fn particle_config(&self) -> FluidParticlesConfig {
        let mut cfg = self.preset.particle_config();
        if self.extracted_map.is_some() {
            cfg.water_level_y = match self.preset {
                FluidFluxPreset::Waterfall => self.waterfall_lower_water_y,
                FluidFluxPreset::Coastline | FluidFluxPreset::Beach => self.sea_level_y,
                FluidFluxPreset::RiverDynamic => -1.5,
            };
        }
        cfg
    }

    fn terrain_height(&self, x: f32, z: f32) -> f32 {
        if self.extracted_map.is_none() {
            return self.preset.terrain_height(x, z);
        }
        match self.preset {
            FluidFluxPreset::RiverDynamic => Self::canyon_terrain_height(x, z),
            FluidFluxPreset::Waterfall => {
                let fpl = self
                    .terrain
                    .as_ref()
                    .map_or(0.0, |hf| hf.sample_clamped(x, z));
                let lip = self.waterfall_site.cliff_lip_pos;
                waterfall_adjusted_height(fpl, x, z, lip[0], lip[2], self.waterfall_lower_water_y)
            }
            _ => self
                .terrain
                .as_ref()
                .map_or(0.0, |hf| hf.sample_clamped(x, z)),
        }
    }

    fn obstacle_mask(&self, x: f32, z: f32) -> f32 {
        if self.extracted_map.is_none() {
            return self.preset.obstacle_mask(x, z);
        }
        match self.preset {
            FluidFluxPreset::Waterfall => {
                let lip = self.waterfall_site.cliff_lip_pos;
                if z > lip[2] - 0.5 && z < lip[2] + 9.0 {
                    return 1.0;
                }
                if z <= lip[2] + 0.5 && (x - lip[0]).abs() > 6.2 {
                    return 1.0;
                }
                0.0
            }
            FluidFluxPreset::Coastline => {
                if self.terrain_height(x, z) > self.sea_level_y + 1.8 {
                    1.0
                } else {
                    0.0
                }
            }
            FluidFluxPreset::Beach => 0.0,
            FluidFluxPreset::RiverDynamic => {
                let center_x = -33.5 + 8.5 * ((z + 6.0) * 0.055).sin();
                if (x - center_x).abs() > 21.0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    fn approx_water_surface_y(&self, x: f32, z: f32) -> f32 {
        if self.extracted_map.is_none() {
            return self.preset.approx_water_surface_y(x, z);
        }
        match self.preset {
            FluidFluxPreset::Waterfall => {
                let lip = self.waterfall_site.cliff_lip_pos;
                if z <= lip[2] + 0.2 && (x - lip[0]).abs() <= 6.2 {
                    self.waterfall_upper_water_y + (lip[2] - z).max(0.0) * 0.012
                } else {
                    self.waterfall_lower_water_y
                }
            }
            FluidFluxPreset::Coastline | FluidFluxPreset::Beach => self.sea_level_y,
            FluidFluxPreset::RiverDynamic => 0.4 - (z + 25.9) * 0.024,
        }
    }

    fn floor_height_at(&self, x: f32, z: f32) -> f32 {
        if self.extracted_map.is_none() {
            return self.preset.floor_height_at(x, z);
        }
        let ground = if self.preset == FluidFluxPreset::Waterfall {
            self.terrain_height(x, z)
        } else {
            self.terrain.as_ref().map_or_else(
                || Self::canyon_terrain_height(x, z),
                |hf| hf.sample_clamped(x, z),
            )
        };
        let ceil = match self.preset {
            FluidFluxPreset::Waterfall => 22.0,
            FluidFluxPreset::Coastline => 45.0,
            FluidFluxPreset::Beach => 10.0,
            FluidFluxPreset::RiverDynamic => 15.0,
        };
        if let Some(prop_h) = self.colliders.highest_floor_at(x, z, ceil) {
            return prop_h.max(ground);
        }
        ground
    }

    fn build_initial_cells(&self) -> Vec<GpuFluxCell> {
        if self.extracted_map.is_none() {
            return self.preset.build_initial_cells();
        }
        let dim = self.domain.dim;
        let mut cells = Vec::with_capacity((dim * dim) as usize);
        for cz in 0..dim {
            for cx in 0..dim {
                let (x, z) = self.domain.cell_to_world(cx, cz);
                let terrain_height = self.terrain_height(x, z);
                let obstacle_mask = self.obstacle_mask(x, z);
                let surf = self.approx_water_surface_y(x, z);
                let water_depth = if obstacle_mask > 0.5 {
                    0.0
                } else if self.preset == FluidFluxPreset::Waterfall {
                    let lip = self.waterfall_site.cliff_lip_pos;
                    if z <= lip[2] + 0.1 {
                        (surf - terrain_height).max(0.0)
                    } else if z >= lip[2] + 9.0 {
                        (self.waterfall_lower_water_y - terrain_height).max(0.0)
                    } else {
                        0.0
                    }
                } else {
                    (surf - terrain_height).max(0.0)
                };
                let (vel_x, vel_z, foam_density) = match self.preset {
                    FluidFluxPreset::Waterfall if water_depth > 0.02 => {
                        let lip = self.waterfall_site.cliff_lip_pos;
                        if z <= lip[2] + 0.1 {
                            (0.0, 2.8, 0.14 + 0.38 * smoothstep(lip[2] - 6.0, lip[2], z))
                        } else {
                            let impact = self.waterfall_site.ballistic_point(1.0, 0.0, 1.0);
                            let d = (x - impact[0]).hypot(z - impact[2]);
                            (0.0, 0.35, (1.0 - smoothstep(2.5, 11.0, d)) * 0.68)
                        }
                    }
                    FluidFluxPreset::RiverDynamic if water_depth > 0.02 => (0.2, 2.1, 0.05),
                    _ => (0.0, 0.0, 0.0),
                };
                cells.push(GpuFluxCell {
                    terrain_height,
                    water_depth,
                    vel_x,
                    vel_z,
                    foam_density,
                    wetness_mask: if water_depth > 0.005 { 1.0 } else { 0.0 },
                    obstacle_mask,
                    breaking_crest: 0.0,
                });
            }
        }
        cells
    }

    fn build_landscape_tex_data(&self) -> Vec<f32> {
        let Some(hf) = &self.terrain else {
            return vec![0.0; (self.land_tex_w * self.land_tex_h) as usize];
        };
        if self.preset != FluidFluxPreset::Waterfall || self.extracted_map.is_none() {
            return hf.build_gpu_height_tex_data(
                self.land_gpu_bounds,
                self.land_tex_w,
                self.land_tex_h,
            );
        }
        let [x0, x1, z0, z1] = self.land_gpu_bounds;
        let w = self.land_tex_w.max(2);
        let h = self.land_tex_h.max(2);
        let inv_w = 1.0 / (w - 1) as f32;
        let inv_h = 1.0 / (h - 1) as f32;
        let lip_x = self.waterfall_site.cliff_lip_pos[0];
        let lip_z = self.waterfall_site.cliff_lip_pos[2];
        let mut out = Vec::with_capacity((w * h) as usize);
        for iz in 0..h {
            let z = z0 + (iz as f32) * inv_h * (z1 - z0);
            for ix in 0..w {
                let x = x0 + (ix as f32) * inv_w * (x1 - x0);
                let fpl = hf.sample_clamped(x, z);
                out.push(waterfall_adjusted_height(
                    fpl,
                    x,
                    z,
                    lip_x,
                    lip_z,
                    self.waterfall_lower_water_y,
                ));
            }
        }
        out
    }

    fn emitters(
        &self,
        flood_surge: f32,
        wade_pos: [f32; 3],
        wade_vel_xz: [f32; 2],
        wade_active: bool,
    ) -> Vec<FluidParticleEmitter> {
        if self.extracted_map.is_none() {
            return self
                .preset
                .emitters(flood_surge, wade_pos, wade_vel_xz, wade_active);
        }
        let mut emitters = Vec::with_capacity(10);
        match self.preset {
            FluidFluxPreset::Waterfall => {
                let site = &self.waterfall_site;
                let exit_scale = 1.0 + 0.65 * flood_surge;
                let width_scale = 1.0 + 0.55 * flood_surge;
                let lip = site.cliff_lip_pos;
                let impact = site.ballistic_point(1.0, 0.0, exit_scale);
                let half_w = 0.5 * site.cascade_width_m * width_scale;
                for (lat_frac, dir_x) in [
                    (-0.78_f32, -0.05_f32),
                    (-0.21, -0.02),
                    (0.21, 0.02),
                    (0.78, 0.05),
                ] {
                    let mut stream = FluidParticleEmitter::waterfall_sheet_stream(
                        [lip[0] + lat_frac * half_w, lip[1] + 0.05, lip[2] + 0.14],
                        [0.65 * width_scale, 0.25, 0.20],
                        [dir_x, -0.22, 0.97],
                        3.8 + 1.8 * flood_surge,
                        7.4 + 3.2 * flood_surge,
                        0.28,
                    );
                    // Exceeds ~2.7s fall duration for 35.7m FluxWaterfallMap drop
                    stream.size_life_bias = [0.11, 2.85, 3.60, 0.94];
                    stream.flags[1] = FluidParticleKind::PlungeSpray as u32;
                    stream.flags[2] = FluidParticleKind::WaterfallStream as u32;
                    emitters.push(stream);
                }
                let mut ledge_l = FluidParticleEmitter::ledge_impact(
                    [lip[0] - 2.3, lip[1] - 6.5, lip[2] + 3.2],
                    [0.6, 0.4, 0.3],
                    [-0.14, 0.05, 0.99],
                    3.4 + 1.8 * flood_surge,
                    0.22,
                );
                ledge_l.size_life_bias = [0.10, 0.55, 1.15, 0.02];
                emitters.push(ledge_l);

                let mut ledge_r = FluidParticleEmitter::ledge_impact(
                    [lip[0] + 2.4, lip[1] - 14.5, lip[2] + 6.4],
                    [0.65, 0.4, 0.3],
                    [0.14, 0.05, 0.99],
                    3.6 + 1.8 * flood_surge,
                    0.24,
                );
                ledge_r.size_life_bias = [0.10, 0.55, 1.15, 0.02];
                emitters.push(ledge_r);

                for (bx, br, mist_f) in [
                    (-2.6_f32, 2.6_f32, 0.22_f32),
                    (0.0, 3.3, 0.26),
                    (2.6, 2.6, 0.22),
                ] {
                    let mut boil = FluidParticleEmitter::plunge_pool_boil(
                        [
                            impact[0] + bx,
                            self.waterfall_lower_water_y + 0.18,
                            impact[2] + 0.2,
                        ],
                        br + 2.0 * flood_surge,
                        2.8 + 2.2 * flood_surge,
                        mist_f,
                    );
                    boil.size_life_bias = [0.16, 0.85, 1.65, mist_f];
                    emitters.push(boil);
                }
            }
            FluidFluxPreset::Coastline => {
                let boost = 1.0 + 0.55 * flood_surge;
                emitters.push(coastline_surf_crest_emitter(
                    [29.0, self.sea_level_y + 0.14, 24.0],
                    [2.4, 0.0, 18.0],
                    [0.86, 0.24, -0.08],
                    1.7 * boost,
                    1.8,
                ));
                emitters.push(coastline_surf_crest_emitter(
                    [39.0, self.sea_level_y + 0.14, 42.0],
                    [2.2, 0.0, 16.0],
                    [0.86, 0.22, 0.10],
                    1.8 * boost,
                    1.9,
                ));
                emitters.push(coastline_surf_crest_emitter(
                    [19.0, self.sea_level_y + 0.16, 16.0],
                    [2.6, 0.0, 14.0],
                    [0.88, 0.24, 0.05],
                    1.8 * boost,
                    1.7,
                ));
            }
            FluidFluxPreset::Beach => {
                let boost = 1.0 + 0.55 * flood_surge;
                emitters.push(FluidParticleEmitter::surf_roller(
                    [4.32, self.sea_level_y + 0.16, 22.90],
                    [2.5, 0.0, 26.0],
                    [-0.82, 0.55, 0.0],
                    2.1 * boost,
                    0.60,
                ));
            }
            FluidFluxPreset::RiverDynamic => {
                let speed = 5.2 + 5.5 * flood_surge;
                for z in [-14.0_f32, 2.0, 18.0, 36.0] {
                    let cx = -33.5 + 8.5 * ((z + 6.0) * 0.055).sin();
                    let wy = self.approx_water_surface_y(cx, z);
                    emitters.push(FluidParticleEmitter::flood_rapids(
                        [cx, wy + 0.28, z],
                        [3.2, 0.0, 3.2],
                        [0.15, 0.25, 0.94],
                        speed,
                        1.1 + 0.6 * flood_surge,
                    ));
                }
            }
        }
        let mut wade = FluidParticleEmitter::wade_splash(
            wade_pos,
            wade_vel_xz,
            if wade_active { 4.2 } else { 0.4 },
            0.48,
        );
        if !wade_active {
            wade.flags[3] = 0;
        }
        emitters.push(wade);
        emitters
    }

    fn collect_continuous_impulses(
        &self,
        time_s: f32,
        dt: f32,
        flood_pulse: &FloodPulseState,
        out: &mut Vec<GpuFluxImpulse>,
    ) {
        if self.extracted_map.is_none() {
            self.preset
                .collect_continuous_impulses(time_s, dt, flood_pulse, out);
            return;
        }
        let surge = flood_pulse.surge_intensity();
        let cs = self.domain.cell_size;
        match self.preset {
            FluidFluxPreset::Waterfall => {
                let site = &self.waterfall_site;
                let impact = site.ballistic_point(1.0, 0.0, flood_pulse.exit_speed_scale());
                let (px, pz) = self.domain.world_to_cell(impact[0], impact[2]);
                let (lx, lz) = self
                    .domain
                    .world_to_cell(site.cliff_lip_pos[0], site.cliff_lip_pos[2]);
                let spillway = WaterfallSpillway {
                    lip_x: lx,
                    lip_z: lz,
                    cliff_drop_elevation_m: site.drop_height_m,
                    spillway_width_cells: 12.0,
                    plunge_x: px,
                    plunge_z: pz,
                    plunge_radius_cells: 7.5 + 4.5 * surge,
                };
                out.push(spillway.plunge_impulse(
                    flood_pulse.current_discharge_m3_s(),
                    dt,
                    cs,
                    9.81,
                ));
                let (sx, sz) = self
                    .domain
                    .world_to_cell(site.cliff_lip_pos[0], self.domain.z_min() + 4.0);
                let head = FloodSource {
                    source_x: sx,
                    source_z: sz,
                    radius_cells: 6.5,
                    discharge_rate_m3_s: 18.0 + 34.0 * surge,
                    surge_pulse_duration_s: -1.0,
                    flow_dir_x: 0.0,
                    flow_dir_z: 1.0,
                    exit_speed_mps: 3.6 + 3.2 * surge,
                    foam_boost: 0.12 + 0.24 * surge,
                };
                let head_imp = head.to_impulse(dt, cs, 0.0);
                out.push(head_imp);
                out.push(GpuFluxImpulse::waterfall(
                    lx,
                    lz,
                    7.5,
                    -head_imp.shape[3] * 0.88,
                    0.0,
                    3.8 + 2.8 * surge,
                    0.28 + 0.34 * surge,
                ));
                out.push(GpuFluxImpulse::coastal_wave_maker(
                    FluxWaveEdge::Bottom,
                    5.0,
                    -0.025 * (0.2 + surge) * (dt * 60.0),
                    -0.4,
                    0.0,
                ));
            }
            FluidFluxPreset::Coastline => {
                let forcing = CoastalWaveForcing {
                    wave_height_m: 0.72 + 0.70 * surge,
                    period_s: 5.2,
                    dir_x: 1.0,
                    dir_z: 0.0,
                    breaking_steepness_ratio: 0.78,
                    reference_depth_m: 4.0,
                };
                out.push(forcing.to_impulse(time_s, dt));
                let wave_pulse = (time_s * (TAU / 5.2)).sin().max(0.0);
                out.push(GpuFluxImpulse::coastal_wave_maker(
                    FluxWaveEdge::Left,
                    8.0,
                    (0.035 + 0.055 * surge) * wave_pulse * (dt * 60.0),
                    (1.35 + 1.45 * surge) * wave_pulse,
                    0.06 * wave_pulse,
                ));
            }
            FluidFluxPreset::Beach => {
                let forcing = CoastalWaveForcing {
                    wave_height_m: 0.22 + 0.38 * surge,
                    period_s: 6.4,
                    dir_x: -1.0,
                    dir_z: 0.0,
                    breaking_steepness_ratio: 0.82,
                    reference_depth_m: 1.8,
                };
                out.push(forcing.to_impulse(time_s, dt));
                let gentle_tide = (time_s * (TAU / 6.4)).sin();
                out.push(GpuFluxImpulse::coastal_wave_maker(
                    FluxWaveEdge::Right,
                    6.0,
                    (0.014 * gentle_tide + 0.038 * surge) * (dt * 60.0),
                    0.45 * gentle_tide.max(0.0) + 0.85 * surge,
                    0.02,
                ));
            }
            FluidFluxPreset::RiverDynamic => {
                let (sx, sz) = self
                    .domain
                    .world_to_cell(self.domain.center_x + 4.0, self.domain.z_min() + 5.0);
                let head = FloodSource {
                    source_x: sx,
                    source_z: sz,
                    radius_cells: 7.0,
                    discharge_rate_m3_s: 32.0 + 78.0 * surge,
                    surge_pulse_duration_s: -1.0,
                    flow_dir_x: 0.05,
                    flow_dir_z: 1.0,
                    exit_speed_mps: 3.8 + 4.2 * surge,
                    foam_boost: 0.24 + 0.42 * surge,
                };
                out.push(head.to_impulse(dt, cs, 0.0));
                out.push(GpuFluxImpulse::coastal_wave_maker(
                    FluxWaveEdge::Bottom,
                    7.0,
                    -0.06 * (1.0 + 2.2 * surge) * (dt * 60.0),
                    -0.9,
                    0.0,
                ));
            }
        }
    }

    fn populate_static_props(&self, props: &mut FernbankWorldPropsPass, _has_fpm: bool) {
        props.clear_static_opaque();
        if self.extracted_map.is_none() {
            return;
        }
        let cyl_mesh = unit_cylinder_cooked_mesh(18);
        let mut pushed_any = false;
        for placed in &self.static_meshes {
            if placed.mesh_id == 1000004 {
                props.push_cooked_mesh(&cyl_mesh, placed.model, Some([0.38, 0.25, 0.14]), None);
                pushed_any = true;
            } else if placed.mesh_id == 1000001 {
                let mat = if placed.class_name == "BP_FluxRotatorActor_C" {
                    material_kind::GENERIC_PBR
                } else {
                    material_kind::CONCRETE
                };
                let col = if placed.class_name == "BP_FluxRotatorActor_C"
                    || placed.material_override == Some(39)
                {
                    [0.38, 0.25, 0.14]
                } else {
                    [0.24, 0.24, 0.25]
                };
                let (sc, rot, tr) = placed.model.to_scale_rotation_translation();
                props.push_box(tr, sc * 0.5, rot, col, 0.80, 0.04, 0.0, mat);
                pushed_any = true;
            }
            // Real .fpm meshes (id < 1_000_000) are rendered via TexturedFpmPropsPass with UE Texture2D PBR maps.
        }
        if pushed_any {
            props.commit_static_opaque();
        }
    }

    fn collect_dynamic_fpm_instances(
        &self,
        flood: &FloodPulseState,
        time_s: f32,
        boat_pose: Option<(Vec3, Quat)>,
    ) -> Vec<PlacedStaticMesh> {
        let mut out = Vec::new();
        if self.extracted_map.is_none() {
            return out;
        }
        let surge = flood.surge_intensity();
        match self.preset {
            FluidFluxPreset::Waterfall => {
                if let Some((pos, rot)) = self.boat_anchor {
                    let bob = (time_s * 2.1).sin() * 0.06;
                    let model = Mat4::from_rotation_translation(
                        rot * Quat::from_rotation_z((time_s * 1.4).sin() * 0.03),
                        Vec3::new(pos[0], pos[1] + bob, pos[2]),
                    );
                    out.push(PlacedStaticMesh {
                        mesh_id: 29,
                        model,
                        actor_name: "DynamicBoat_Waterfall".to_string(),
                        class_name: "BP_FluxBoat_C".to_string(),
                        material_override: None,
                        tint: [1.0; 4],
                    });
                }
            }
            FluidFluxPreset::Coastline | FluidFluxPreset::Beach => {
                let (b_pos, b_rot) = boat_pose.unwrap_or_else(|| {
                    self.boat_anchor.map_or(
                        (Vec3::new(45.35, self.sea_level_y, 34.7), Quat::IDENTITY),
                        |(p, r)| (Vec3::from_array(p), r),
                    )
                });
                out.push(PlacedStaticMesh {
                    mesh_id: 29,
                    model: Mat4::from_rotation_translation(b_rot, b_pos),
                    actor_name: "DynamicBoat_Ocean".to_string(),
                    class_name: "BP_FluxBoat_C".to_string(),
                    material_override: None,
                    tint: [1.0; 4],
                });
                for (i, &(cp, cr, cs)) in self.crate_anchors.iter().enumerate() {
                    let bob = (time_s * 2.2 + i as f32).sin() * 0.07;
                    let model = Mat4::from_scale_rotation_translation(
                        Vec3::from_array(cs),
                        cr * Quat::from_rotation_x((time_s * 1.7 + i as f32).cos() * 0.04),
                        Vec3::new(cp[0], self.sea_level_y + bob - 0.12, cp[2]),
                    );
                    out.push(PlacedStaticMesh {
                        mesh_id: 40,
                        model,
                        actor_name: format!("DynamicCrate_{i}"),
                        class_name: "BP_FluxCrate_C".to_string(),
                        material_override: None,
                        tint: [1.0; 4],
                    });
                }
            }
            FluidFluxPreset::RiverDynamic => {
                let (b_pos, b_rot) = boat_pose.unwrap_or_else(|| {
                    self.boat_anchor.map_or(
                        (Vec3::new(-27.76, -1.51, 22.99), Quat::IDENTITY),
                        |(p, r)| (Vec3::from_array(p), r),
                    )
                });
                out.push(PlacedStaticMesh {
                    mesh_id: 29,
                    model: Mat4::from_rotation_translation(b_rot, b_pos),
                    actor_name: "DynamicBoat_River".to_string(),
                    class_name: "BP_FluxBoat_C".to_string(),
                    material_override: None,
                    tint: [1.0; 4],
                });
                if let Some(dam_m) = self.dam_anchor {
                    let open_shift = Vec3::new(surge * 3.5, 0.0, 0.0);
                    out.push(PlacedStaticMesh {
                        mesh_id: 140,
                        model: Mat4::from_translation(open_shift) * dam_m,
                        actor_name: "DynamicDamRock".to_string(),
                        class_name: "StaticMeshActor".to_string(),
                        material_override: Some(139),
                        tint: [1.0; 4],
                    });
                }
            }
        }
        out
    }

    fn populate_dynamic_props(
        &self,
        props: &mut FernbankWorldPropsPass,
        flood: &FloodPulseState,
        time_s: f32,
        boat_pose: Option<(Vec3, Quat)>,
        has_fpm: bool,
    ) {
        if self.extracted_map.is_none() {
            self.preset
                .populate_props(props, flood, time_s, boat_pose, has_fpm);
            return;
        }

        let surge = flood.surge_intensity();
        match self.preset {
            FluidFluxPreset::Waterfall => {
                let cascade = WaterfallCascadeMesh::generate(&self.waterfall_site, flood, 48, 32);
                let wf_pos: Vec<[f32; 3]> = cascade.vertices.iter().map(|v| v.position).collect();
                let wf_nrm: Vec<[f32; 3]> = cascade.vertices.iter().map(|v| v.normal).collect();
                let wf_uvs: Vec<[f32; 2]> = cascade.vertices.iter().map(|v| v.uv).collect();
                let wf_foam: Vec<f32> = cascade.vertices.iter().map(|v| v.foam_weight).collect();
                props.push_waterfall_indexed(
                    &wf_pos,
                    &wf_nrm,
                    &wf_uvs,
                    &wf_foam,
                    &cascade.indices,
                    0.92,
                );
            }
            FluidFluxPreset::Coastline | FluidFluxPreset::Beach => {}
            FluidFluxPreset::RiverDynamic => {
                if let Some((wheel_pos, _)) = self.rotator_anchor {
                    let spin = time_s * (2.2 + 2.4 * surge);
                    let hub_c = Vec3::from_array(wheel_pos);
                    props.push_cylinder(
                        hub_c,
                        0.32,
                        1.8,
                        Quat::from_rotation_z(PI * 0.5),
                        16,
                        [0.36, 0.24, 0.14],
                        0.76,
                        0.04,
                        0.0,
                        material_kind::GENERIC_PBR,
                    );
                    for i in 0..8 {
                        let ang = spin + (i as f32) * (TAU / 8.0);
                        let rot = Quat::from_rotation_x(ang);
                        let offset = rot * Vec3::new(0.0, 0.0, 1.8);
                        props.push_box(
                            hub_c + offset,
                            Vec3::new(1.5, 0.06, 0.42),
                            rot,
                            [0.44, 0.29, 0.17],
                            0.74,
                            0.02,
                            0.0,
                            material_kind::GENERIC_PBR,
                        );
                    }
                }
            }
        }
    }

    fn boat_buoyancy_pose(&self, elapsed_s: f32, flood_surge: f32) -> Option<(Vec3, Quat)> {
        if self.extracted_map.is_none() {
            return match self.preset {
                FluidFluxPreset::Coastline => {
                    let bx = 1.5 + (elapsed_s * 0.38).sin() * 0.65;
                    let bz = 11.5 + (elapsed_s * 0.28).cos() * 0.45;
                    let swell = (elapsed_s * 1.45 + bz * 0.14).sin() * (0.28 + 0.16 * flood_surge);
                    let pitch = (elapsed_s * 1.45 + bz * 0.14).cos() * 0.075;
                    let roll = (elapsed_s * 1.12 + bx * 0.20).sin() * 0.055;
                    Some((
                        Vec3::new(bx, swell + 0.16, bz),
                        Quat::from_rotation_y(0.65)
                            * Quat::from_rotation_x(pitch)
                            * Quat::from_rotation_z(roll),
                    ))
                }
                FluidFluxPreset::Beach => {
                    let bx = -7.5;
                    let bz = 5.5;
                    let bob = (elapsed_s * 1.15).sin() * 0.08;
                    let pitch = (elapsed_s * 1.15).cos() * 0.025;
                    Some((
                        Vec3::new(bx, bob + 0.10, bz),
                        Quat::from_rotation_y(1.1) * Quat::from_rotation_x(pitch),
                    ))
                }
                _ => None,
            };
        }

        let (base_pos, base_rot) = self.boat_anchor?;
        match self.preset {
            FluidFluxPreset::Coastline => {
                let swell =
                    (elapsed_s * 1.45 + base_pos[2] * 0.14).sin() * (0.28 + 0.16 * flood_surge);
                let pitch = (elapsed_s * 1.45 + base_pos[2] * 0.14).cos() * 0.075;
                let roll = (elapsed_s * 1.12 + base_pos[0] * 0.20).sin() * 0.055;
                Some((
                    Vec3::new(base_pos[0], self.sea_level_y + swell + 0.05, base_pos[2]),
                    base_rot * Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll),
                ))
            }
            FluidFluxPreset::Beach => {
                let bob = (elapsed_s * 1.15).sin() * 0.08;
                let pitch = (elapsed_s * 1.15).cos() * 0.025;
                Some((
                    Vec3::new(base_pos[0], self.sea_level_y + bob + 0.05, base_pos[2]),
                    base_rot * Quat::from_rotation_x(pitch),
                ))
            }
            FluidFluxPreset::RiverDynamic => {
                let wy = self.approx_water_surface_y(base_pos[0], base_pos[2]);
                let bob = (elapsed_s * 2.1).sin() * 0.09;
                let roll = (elapsed_s * 1.9).cos() * 0.05;
                Some((
                    Vec3::new(base_pos[0], wy + bob - 0.10, base_pos[2]),
                    base_rot * Quat::from_rotation_z(roll),
                ))
            }
            FluidFluxPreset::Waterfall => None,
        }
    }
}

// ============================================================================
// 3. Player Locomotion, Floor Clamping, Wading & Swimming
// ============================================================================

#[derive(Clone, Debug, Default)]
struct InputState {
    forward: bool,
    backward: bool,
    left: bool,
    right: bool,
    sprint: bool,
    jump: bool,
    dive: bool,
    mouse_dx: f32,
    mouse_dy: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocomotionKind {
    Overlook,
    Ground,
    Wading,
    Swimming,
}

impl LocomotionKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Overlook => "CLIFF OVERLOOK",
            Self::Ground => "SOLID GROUND",
            Self::Wading => "WADING",
            Self::Swimming => "SWIMMING",
        }
    }
}

#[derive(Clone, Debug)]
struct PlayerController {
    pos: Vec3,
    vel: Vec3,
    yaw: f32,
    pitch: f32,
    grounded: bool,
    locomotion: LocomotionKind,
    wade_accum: f32,
    water_depth_here: f32,
}

impl PlayerController {
    fn from_world(world: &ActivePresetWorld) -> Self {
        Self {
            pos: Vec3::from_array(world.spawn_pos),
            vel: Vec3::ZERO,
            yaw: world.spawn_yaw,
            pitch: world.spawn_pitch,
            grounded: true,
            locomotion: if world.preset == FluidFluxPreset::Waterfall {
                LocomotionKind::Overlook
            } else {
                LocomotionKind::Ground
            },
            wade_accum: 0.0,
            water_depth_here: 0.0,
        }
    }

    fn eye_pos(&self) -> Vec3 {
        let eye_offset = if self.locomotion == LocomotionKind::Swimming {
            0.55
        } else {
            1.65
        };
        self.pos + Vec3::Y * eye_offset
    }

    fn forward_dir(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(sy * cp, sp, -cy * cp).normalize()
    }

    fn step(
        &mut self,
        dt: f32,
        input: &InputState,
        world: &ActivePresetWorld,
    ) -> Option<GpuFluxImpulse> {
        let sens = 0.0022;
        self.yaw -= input.mouse_dx * sens;
        self.pitch = (self.pitch - input.mouse_dy * sens).clamp(-1.42, 1.42);

        let (sy, cy) = self.yaw.sin_cos();
        let fwd_xz = Vec3::new(sy, 0.0, -cy);
        let right_xz = Vec3::new(cy, 0.0, sy);

        let mut wish = Vec3::ZERO;
        if input.forward {
            wish += fwd_xz;
        }
        if input.backward {
            wish -= fwd_xz;
        }
        if input.right {
            wish += right_xz;
        }
        if input.left {
            wish -= right_xz;
        }
        let wish_dir = if wish.length_squared() > 1e-5 {
            wish.normalize()
        } else {
            Vec3::ZERO
        };

        let floor_y = world.floor_height_at(self.pos.x, self.pos.z);
        let water_y = world.approx_water_surface_y(self.pos.x, self.pos.z);
        let depth = if world.domain.in_domain(self.pos.x, self.pos.z) {
            (water_y - floor_y).max(0.0)
        } else {
            0.0
        };
        self.water_depth_here = depth;
        let in_swim_water = depth > 1.15 && self.pos.y <= water_y + 0.35;
        let in_wade_water = !in_swim_water && depth > 0.03 && self.pos.y <= water_y + 0.30;

        if in_swim_water {
            self.locomotion = LocomotionKind::Swimming;
            let max_spd = if input.sprint { 7.4 } else { 4.6 };
            let target_vx = wish_dir.x * max_spd;
            let target_vz = wish_dir.z * max_spd;
            let blend = 1.0 - (-dt * 7.5).exp();
            self.vel.x += (target_vx - self.vel.x) * blend;
            self.vel.z += (target_vz - self.vel.z) * blend;

            // Swim buoyancy + Space swim up + Dive down
            let target_surf = water_y - 0.28;
            let buoy = (target_surf - self.pos.y).clamp(-2.5, 2.5) * 9.5;
            let vert_ctrl = if input.jump {
                5.5
            } else if input.dive {
                -4.2
            } else {
                0.0
            };
            self.vel.y += (buoy + vert_ctrl - self.vel.y * 4.2) * dt;
            self.pos += self.vel * dt;
            if self.pos.y < floor_y + 0.05 {
                self.pos.y = floor_y + 0.05;
                self.vel.y = self.vel.y.max(0.0);
            }
            self.grounded = false;
        } else {
            let max_spd = if in_wade_water {
                if input.sprint { 6.2 } else { 3.8 }
            } else if input.sprint {
                10.5
            } else {
                5.4
            };
            let target_vx = wish_dir.x * max_spd;
            let target_vz = wish_dir.z * max_spd;
            let accel = if self.grounded { 14.0 } else { 5.0 };
            let blend = 1.0 - (-dt * accel).exp();
            self.vel.x += (target_vx - self.vel.x) * blend;
            self.vel.z += (target_vz - self.vel.z) * blend;

            if self.grounded && input.jump {
                self.vel.y = 6.2;
                self.grounded = false;
            }
            self.vel.y -= 18.0 * dt;
            self.pos += self.vel * dt;

            // Clamp smoothly to solid floor (cliff overlook terrace / beach / canyon rim)
            let new_floor = world.floor_height_at(self.pos.x, self.pos.z);
            if self.pos.y <= new_floor + 0.04 && self.vel.y <= 0.5 {
                self.pos.y = new_floor;
                self.vel.y = 0.0;
                self.grounded = true;
            } else if self.pos.y > new_floor + 0.25 {
                self.grounded = false;
            }

            self.locomotion = if in_wade_water {
                LocomotionKind::Wading
            } else if world.preset == FluidFluxPreset::Waterfall
                && self.pos.y > world.waterfall_lower_water_y + 4.0
            {
                LocomotionKind::Overlook
            } else {
                LocomotionKind::Ground
            };
        }

        // Keep player within playable scenic arena bounds
        self.pos.x = self
            .pos
            .x
            .clamp(world.domain.play_x_min, world.domain.play_x_max);
        self.pos.z = self
            .pos
            .z
            .clamp(world.domain.play_z_min, world.domain.play_z_max);

        // Emit wading/swimming radial wake impulses into FluidFluxGpu
        let horiz_speed = self.vel.x.hypot(self.vel.z);
        if (in_wade_water || in_swim_water)
            && horiz_speed > 0.35
            && world.domain.in_domain(self.pos.x, self.pos.z)
        {
            self.wade_accum += dt * horiz_speed;
            if self.wade_accum >= 0.42 {
                self.wade_accum = 0.0;
                let (cx, cz) = world.domain.world_to_cell(self.pos.x, self.pos.z);
                return Some(GpuFluxImpulse::radial_splash(
                    cx,
                    cz,
                    3.2,
                    0.06,
                    1.9 + horiz_speed * 0.25,
                    0.18,
                ));
            }
        }
        None
    }

    /// Raymarch from camera eye along look ray to hit the FluidFlux water surface.
    fn raycast_water(&self, world: &ActivePresetWorld) -> Option<Vec3> {
        let origin = self.eye_pos();
        let dir = self.forward_dir();
        let mut t = 0.5_f32;
        let mut prev_diff = origin.y - world.approx_water_surface_y(origin.x, origin.z);
        while t <= 125.0 {
            let p = origin + dir * t;
            let wy = world.approx_water_surface_y(p.x, p.z);
            let diff = p.y - wy;
            if prev_diff > 0.0 && diff <= 0.0 {
                let mut lo = (t - 0.6).max(0.1);
                let mut hi = t;
                for _ in 0..5 {
                    let mid = 0.5 * (lo + hi);
                    let mp = origin + dir * mid;
                    if mp.y > world.approx_water_surface_y(mp.x, mp.z) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let hit = origin + dir * (0.5 * (lo + hi));
                if world.domain.in_domain(hit.x, hit.z) {
                    return Some(hit);
                }
            }
            prev_diff = diff;
            t += 0.6;
        }
        None
    }
}

// ============================================================================
// 4. GPU Shaders (WGSL) for FluidFlux Surface, Sky, Terrain, Water & AgX Grade
// ============================================================================

const FLUX_SURFACE_BLIT_WGSL: &str = r#"
struct FluxCell {
    terrain_height: f32,
    water_depth: f32,
    vel_x: f32,
    vel_z: f32,
    foam_density: f32,
    wetness_mask: f32,
    obstacle_mask: f32,
    breaking_crest: f32,
};

struct FluxTelemetry {
    max_depth_mm: atomic<u32>,
    max_speed_mms: atomic<u32>,
    foam_cells: atomic<u32>,
    wet_cells: atomic<u32>,
};

@group(0) @binding(0) var<storage, read> cells: array<FluxCell>;
@group(0) @binding(1) var flux_state_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var flux_foam_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<storage, read_write> telemetry: FluxTelemetry;

const GRID_DIM: u32 = 128u;

@compute @workgroup_size(8, 8, 1)
fn cs_flux_surface_blit(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID_DIM || gid.y >= GRID_DIM) {
        return;
    }
    let idx = gid.y * GRID_DIM + gid.x;
    let c = cells[idx];
    textureStore(
        flux_state_out,
        vec2<u32>(gid.x, gid.y),
        vec4<f32>(c.terrain_height, max(c.water_depth, 0.0), c.vel_x, c.vel_z)
    );
    textureStore(
        flux_foam_out,
        vec2<u32>(gid.x, gid.y),
        vec4<f32>(
            clamp(c.foam_density, 0.0, 1.0),
            clamp(c.wetness_mask, 0.0, 1.0),
            clamp(c.breaking_crest, 0.0, 1.0),
            clamp(c.obstacle_mask, 0.0, 1.0)
        )
    );
}

@compute @workgroup_size(8, 8, 1)
fn cs_flux_telemetry(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x == 0u && lid.y == 0u) {
        atomicStore(&telemetry.max_depth_mm, 0u);
        atomicStore(&telemetry.max_speed_mms, 0u);
        atomicStore(&telemetry.foam_cells, 0u);
        atomicStore(&telemetry.wet_cells, 0u);
    }
    workgroupBarrier();

    // Stride 16 across 128x128 (4 cells per thread = 256 samples total, ultra fast)
    var local_max_d = 0u;
    var local_max_s = 0u;
    var local_foam = 0u;
    var local_wet = 0u;

    for (var sy = 0u; sy < 2u; sy = sy + 1u) {
        for (var sx = 0u; sx < 2u; sx = sx + 1u) {
            let cx = lid.x * 16u + sx * 8u;
            let cz = lid.y * 16u + sy * 8u;
            let idx = cz * GRID_DIM + cx;
            let c = cells[idx];
            if (c.obstacle_mask < 0.5) {
                let d_mm = u32(clamp(c.water_depth * 1000.0, 0.0, 100000.0));
                let spd = sqrt(c.vel_x * c.vel_x + c.vel_z * c.vel_z);
                let s_mms = u32(clamp(spd * 1000.0, 0.0, 100000.0));
                local_max_d = max(local_max_d, d_mm);
                local_max_s = max(local_max_s, s_mms);
                if (c.foam_density > 0.08) {
                    local_foam = local_foam + 1u;
                }
                if (c.wetness_mask > 0.15) {
                    local_wet = local_wet + 1u;
                }
            }
        }
    }

    atomicMax(&telemetry.max_depth_mm, local_max_d);
    atomicMax(&telemetry.max_speed_mms, local_max_s);
    if (local_foam > 0u) {
        atomicAdd(&telemetry.foam_cells, local_foam);
    }
    if (local_wet > 0u) {
        atomicAdd(&telemetry.wet_cells, local_wet);
    }
}
"#;

const FLUID_DOMAIN_SCENE_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct SceneUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,       // xyz = camera eye, w = time_s
    sun_surge: vec4<f32>,      // xyz = sun dir, w = flood_surge [0..1]
    preset_meta: vec4<f32>,    // x = preset_id (0..3), y = ifft_blend, z = caustics_scale, w = wet_darken
    absorption: vec4<f32>,     // rgb = Beer-Lambert absorption, w = foam_shadow_cover
    scatter: vec4<f32>,        // rgb = scatter tint, w = clarity
    screen_dim: vec4<f32>,     // x = width, y = height, z = 1/width, w = 1/height
    flux_domain: vec4<f32>,    // x = x_min, y = z_min, z = domain_size, w = cell_size
    land_bounds: vec4<f32>,    // x = x_min, y = x_max, z = z_min, w = z_max
    land_meta: vec4<f32>,      // x = has_landscape, y = sea_level_y, z = wf_lip_z, w = wf_lip_x
    wf_levels: vec4<f32>,      // x = upper_water_y, y = lower_water_y, z = unused, w = lower_thresh_y
};

@group(0) @binding(0) var<uniform> u: SceneUniform;
@group(0) @binding(1) var flux_state_tex: texture_2d<f32>;
@group(0) @binding(2) var flux_foam_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var ifft_disp_tex: texture_2d_array<f32>;
@group(0) @binding(5) var ifft_nf_tex: texture_2d_array<f32>;
@group(0) @binding(6) var repeat_samp: sampler;
@group(0) @binding(7) var refract_color_tex: texture_2d<f32>;
@group(0) @binding(8) var landscape_tex: texture_2d<f32>;

@group(1) @binding(0) var tex_samp: sampler;
@group(1) @binding(1) var cliff_albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var cliff_normal_tex: texture_2d<f32>;
@group(1) @binding(3) var grass_albedo_tex: texture_2d<f32>;
@group(1) @binding(4) var grass_normal_tex: texture_2d<f32>;
@group(1) @binding(5) var sand_nac_tex: texture_2d<f32>;
@group(1) @binding(6) var sand_detail_n_tex: texture_2d<f32>;
@group(1) @binding(7) var water_wave_n_tex: texture_2d<f32>;
@group(1) @binding(8) var water_detail_tex: texture_2d<f32>;
@group(1) @binding(9) var water_foam_nsh_tex: texture_2d<f32>;
@group(1) @binding(10) var water_turb_tex: texture_2d<f32>;

fn unpack_ue_normal(s: vec4<f32>) -> vec3<f32> {
    let x = s.x * 2.0 - 1.0;
    let y = -(s.y * 2.0 - 1.0);
    let z = max(s.z * 2.0 - 1.0, 0.05);
    return safe_normalize(vec3<f32>(x, y, z), vec3<f32>(0.0, 0.0, 1.0));
}

fn sample_landscape_h(xz: vec2<f32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(landscape_tex, 0));
    let ux = clamp((xz.x - u.land_bounds.x) / max(u.land_bounds.y - u.land_bounds.x, 1e-3), 0.0, 1.0);
    let uz = clamp((xz.y - u.land_bounds.z) / max(u.land_bounds.w - u.land_bounds.z, 1e-3), 0.0, 1.0);
    let fx = ux * f32(max(dims.x - 1, 1));
    let fz = uz * f32(max(dims.y - 1, 1));
    let i0 = vec2<i32>(min(i32(floor(fx)), dims.x - 1), min(i32(floor(fz)), dims.y - 1));
    let i1 = min(i0 + vec2<i32>(1, 1), dims - vec2<i32>(1, 1));
    let f = vec2<f32>(fx - f32(i0.x), fz - f32(i0.y));
    let h00 = textureLoad(landscape_tex, vec2<i32>(i0.x, i0.y), 0).r;
    let h10 = textureLoad(landscape_tex, vec2<i32>(i1.x, i0.y), 0).r;
    let h01 = textureLoad(landscape_tex, vec2<i32>(i0.x, i1.y), 0).r;
    let h11 = textureLoad(landscape_tex, vec2<i32>(i1.x, i1.y), 0).r;
    return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

fn safe_normalize(v: vec3<f32>, fb: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(fb, v * inverseSqrt(l2), l2 > 1e-8);
}

fn hash21(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453);
}

fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u2 = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u2.x), mix(c, d, u2.x), u2.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
    return 0.55 * vnoise(p)
         + 0.30 * vnoise(p * 2.13 + vec2<f32>(3.1, -1.7))
         + 0.15 * vnoise(p * 4.41 + vec2<f32>(-5.2, 2.9));
}

fn eval_sky_linear(rd: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(rd.y, -0.2, 1.0);
    let zenith = vec3<f32>(0.11, 0.32, 0.72);
    let horizon = vec3<f32>(0.54, 0.74, 0.90);
    let ground_bounce = vec3<f32>(0.16, 0.22, 0.26);
    var sky = mix(horizon, zenith, pow(clamp(up, 0.0, 1.0), 0.55));
    if (up < 0.0) {
        sky = mix(horizon, ground_bounce, clamp(-up * 4.0, 0.0, 1.0));
    }

    let sun_dot = max(dot(rd, sun_dir), 0.0);
    // Mie forward scatter + golden horizon warmth
    let mie = pow(sun_dot, 8.0) * 0.38 + pow(sun_dot, 64.0) * 0.95;
    let sun_disc = smoothstep(0.9985, 0.9996, sun_dot) * 14.0;
    let sun_col = vec3<f32>(1.08, 0.96, 0.80);

    // Soft coastal cirrus wisps
    let cloud_uv = rd.xz / max(rd.y + 0.18, 0.08) * 0.65 + vec2<f32>(u.eye_time.w * 0.008, 0.0);
    let cirrus = smoothstep(0.48, 0.84, fbm2(cloud_uv)) * smoothstep(0.02, 0.24, up) * 0.45;
    sky = mix(sky, vec3<f32>(0.92, 0.96, 1.02) * (0.65 + 0.45 * max(sun_dir.y, 0.2)), cirrus);

    return max(sky + sun_col * (mie + sun_disc), vec3<f32>(0.0));
}

// ----------------------------------------------------------------------------
// 1. Atmospheric Sky Dome
// ----------------------------------------------------------------------------
struct SkyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) idx: u32) -> SkyOut {
    let xy = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u)) * 2.0 - 1.0;
    return SkyOut(vec4<f32>(xy, 0.99999, 1.0), xy);
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let far_w = u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let far_p = far_w.xyz / max(far_w.w, 1e-5);
    let rd = safe_normalize(far_p - u.eye_time.xyz, vec3<f32>(0.0, 0.3, -1.0));
    let sun_dir = safe_normalize(u.sun_surge.xyz, vec3<f32>(0.4, 0.8, 0.4));
    return vec4<f32>(eval_sky_linear(rd, sun_dir), 1.0);
}

// ----------------------------------------------------------------------------
// 2. FluidFlux Terrain, Beach Sand, Seabed & Chromatic Caustics
// ----------------------------------------------------------------------------
struct GridVertexIn {
    @location(0) xz_meta: vec4<f32>, // xy = world xz, z = skirt_flag (0 domain, 1 outer), w = edge_y_bias
};

struct TerrainOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) domain_uv: vec2<f32>,
    @location(3) skirt_info: vec2<f32>, // x = skirt_flag, y = edge_y_bias
};

fn world_to_domain_uv(xz: vec2<f32>) -> vec2<f32> {
    return (xz - u.flux_domain.xy) / u.flux_domain.z;
}

@vertex
fn vs_terrain(in: GridVertexIn) -> TerrainOut {
    let xz = in.xz_meta.xy;
    let uv = world_to_domain_uv(xz);
    let clamped_uv = clamp(uv, vec2<f32>(0.004), vec2<f32>(0.996));
    var y = 0.0;
    var n = vec3<f32>(0.0, 1.0, 0.0);

    if (u.land_meta.x > 0.5) {
        let dims = vec2<f32>(textureDimensions(landscape_tex, 0));
        let step_x = (u.land_bounds.y - u.land_bounds.x) / max(dims.x - 1.0, 1.0);
        let step_z = (u.land_bounds.w - u.land_bounds.z) / max(dims.y - 1.0, 1.0);
        y = sample_landscape_h(xz);
        let hl = sample_landscape_h(xz - vec2<f32>(step_x, 0.0));
        let hr = sample_landscape_h(xz + vec2<f32>(step_x, 0.0));
        let ht = sample_landscape_h(xz - vec2<f32>(0.0, step_z));
        let hb = sample_landscape_h(xz + vec2<f32>(0.0, step_z));
        n = safe_normalize(vec3<f32>((hl - hr) / (2.0 * step_x), 1.0, (ht - hb) / (2.0 * step_z)), vec3<f32>(0.0, 1.0, 0.0));
    } else {
        let s = textureSampleLevel(flux_state_tex, lin_samp, clamped_uv, 0.0);
        let texel = 1.0 / 128.0;
        let hl = textureSampleLevel(flux_state_tex, lin_samp, clamp(clamped_uv - vec2<f32>(texel, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
        let hr = textureSampleLevel(flux_state_tex, lin_samp, clamp(clamped_uv + vec2<f32>(texel, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
        let ht = textureSampleLevel(flux_state_tex, lin_samp, clamp(clamped_uv - vec2<f32>(0.0, texel), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
        let hb = textureSampleLevel(flux_state_tex, lin_samp, clamp(clamped_uv + vec2<f32>(0.0, texel), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;

        y = s.r;
        n = safe_normalize(vec3<f32>(hl - hr, 2.0 * u.flux_domain.w, ht - hb), vec3<f32>(0.0, 1.0, 0.0));
        if (in.xz_meta.z > 0.5) {
            y = s.r + in.xz_meta.w;
            n = vec3<f32>(0.0, 1.0, 0.0);
        }
    }
    let world_pos = vec3<f32>(xz.x, y, xz.y);
    return TerrainOut(
        u.view_proj * vec4<f32>(world_pos, 1.0),
        world_pos,
        n,
        uv,
        vec2<f32>(in.xz_meta.z, in.xz_meta.w),
    );
}

fn caustic_pattern(p: vec2<f32>, t: f32) -> f32 {
    let a = vnoise(p * 1.45 + vec2<f32>(t * 0.48, -t * 0.36));
    let b = vnoise(p * 2.35 - vec2<f32>(t * 0.32, t * 0.54) + vec2<f32>(a * 1.25));
    let ridge = 1.0 - abs(a - b) * 2.5;
    return pow(clamp(ridge, 0.0, 1.0), 3.0);
}

@fragment
fn fs_terrain(in: TerrainOut) -> @location(0) vec4<f32> {
    let sun_dir = safe_normalize(u.sun_surge.xyz, vec3<f32>(0.4, 0.8, 0.4));
    let V = safe_normalize(u.eye_time.xyz - in.world_pos, vec3<f32>(0.0, 1.0, 0.0));
    let preset_id = u32(u.preset_meta.x + 0.5);
    let t = u.eye_time.w;

    // Sample domain textures unconditionally in uniform control flow for clean mipmapping
    let geom_n = safe_normalize(in.normal, vec3<f32>(0.0, 1.0, 0.0));
    let abs_n = abs(geom_n);
    var tri_w = pow(abs_n, vec3<f32>(4.5));
    tri_w /= max(tri_w.x + tri_w.y + tri_w.z, 1e-4);

    let uv_x0 = in.world_pos.zy * 0.145;
    let uv_y0 = in.world_pos.xz * 0.145;
    let uv_z0 = in.world_pos.xy * 0.145;
    let uv_x1 = in.world_pos.zy * 0.52 + vec2<f32>(0.37, 0.61);
    let uv_y1 = in.world_pos.xz * 0.52 + vec2<f32>(0.37, 0.61);
    let uv_z1 = in.world_pos.xy * 0.52 + vec2<f32>(0.37, 0.61);

    let ca_x0 = textureSample(cliff_albedo_tex, tex_samp, uv_x0).rgb;
    let ca_y0 = textureSample(cliff_albedo_tex, tex_samp, uv_y0).rgb;
    let ca_z0 = textureSample(cliff_albedo_tex, tex_samp, uv_z0).rgb;
    let ca_x1 = textureSample(cliff_albedo_tex, tex_samp, uv_x1).rgb;
    let ca_y1 = textureSample(cliff_albedo_tex, tex_samp, uv_y1).rgb;
    let ca_z1 = textureSample(cliff_albedo_tex, tex_samp, uv_z1).rgb;

    let cn_x0 = textureSample(cliff_normal_tex, tex_samp, uv_x0);
    let cn_y0 = textureSample(cliff_normal_tex, tex_samp, uv_y0);
    let cn_z0 = textureSample(cliff_normal_tex, tex_samp, uv_z0);
    let cn_x1 = textureSample(cliff_normal_tex, tex_samp, uv_x1);
    let cn_y1 = textureSample(cliff_normal_tex, tex_samp, uv_y1);
    let cn_z1 = textureSample(cliff_normal_tex, tex_samp, uv_z1);

    let g_uv0 = in.world_pos.xz * 0.32;
    let g_uv1 = in.world_pos.xz * 0.88 + vec2<f32>(0.29, 0.71);
    let ga0 = textureSample(grass_albedo_tex, tex_samp, g_uv0);
    let ga1 = textureSample(grass_albedo_tex, tex_samp, g_uv1);
    let gn0 = textureSample(grass_normal_tex, tex_samp, g_uv0);

    let s_uv0 = in.world_pos.xz * 0.30;
    let s_uv1 = in.world_pos.xz * 1.45;
    let sand_nac = textureSample(sand_nac_tex, tex_samp, s_uv0);
    let sand_det = textureSample(sand_detail_n_tex, tex_samp, s_uv1);

    let in_dom = in.domain_uv.x >= 0.0 && in.domain_uv.x <= 1.0 && in.domain_uv.y >= 0.0 && in.domain_uv.y <= 1.0;
    let uv = clamp(in.domain_uv, vec2<f32>(0.004), vec2<f32>(0.996));
    let state = textureSample(flux_state_tex, lin_samp, uv);
    let foam_s = textureSample(flux_foam_tex, lin_samp, uv);

    let depth = select(0.0, max(state.g, 0.0), in_dom);
    let vel = select(vec2<f32>(0.0), state.ba, in_dom);
    let foam = select(0.0, foam_s.r, in_dom);
    let wetness = select(0.0, foam_s.g, in_dom);

    let macro_rock = fbm2(in.world_pos.xz * 0.045 + vec2<f32>(in.world_pos.y * 0.03, -in.world_pos.y * 0.02));
    let steep = 1.0 - smoothstep(0.30, 0.82, geom_n.y);

    let cliff_macro = ca_x0 * tri_w.x + ca_y0 * tri_w.y + ca_z0 * tri_w.z;
    let cliff_fine = ca_x1 * tri_w.x + ca_y1 * tri_w.y + ca_z1 * tri_w.z;
    let cliff_cavity = cn_x1.a * tri_w.x + cn_y1.a * tri_w.y + cn_z1.a * tri_w.z;
    let cliff_contrast = pow(clamp(mix(cliff_macro, cliff_fine, 0.58) * 2.25, vec3<f32>(0.0), vec3<f32>(1.8)), vec3<f32>(1.28)) * 0.44;
    let cliff_raw = cliff_contrast * mix(0.65, 1.24, macro_rock) * mix(0.52, 1.08, cliff_cavity);

    let sx = select(-1.0, 1.0, geom_n.x >= 0.0);
    let sy = select(-1.0, 1.0, geom_n.y >= 0.0);
    let sz = select(-1.0, 1.0, geom_n.z >= 0.0);
    let un_x = safe_normalize(unpack_ue_normal(cn_x0) + unpack_ue_normal(cn_x1) * 0.85, vec3<f32>(0.0, 0.0, 1.0));
    let un_y = safe_normalize(unpack_ue_normal(cn_y0) + unpack_ue_normal(cn_y1) * 0.85, vec3<f32>(0.0, 0.0, 1.0));
    let un_z = safe_normalize(unpack_ue_normal(cn_z0) + unpack_ue_normal(cn_z1) * 0.85, vec3<f32>(0.0, 0.0, 1.0));
    let wn_x = vec3<f32>(0.0, un_x.y, un_x.x * sx);
    let wn_y = vec3<f32>(un_y.x, 0.0, un_y.y * sy);
    let wn_z = vec3<f32>(un_z.x * sz, un_z.y, 0.0);
    let cliff_n_offset = wn_x * tri_w.x + wn_y * tri_w.y + wn_z * tri_w.z;

    let blade_mask = clamp(ga0.a * 1.35 + ga1.a * 0.45, 0.0, 1.0);
    let moss_soil = vec3<f32>(0.036, 0.068, 0.022) * mix(0.70, 1.20, macro_rock);
    let grass_rgb = mix(moss_soil, mix(ga0.rgb, ga1.rgb, 0.40) * vec3<f32>(0.50, 0.64, 0.40), blade_mask);
    let gn_u = unpack_ue_normal(gn0);
    let grass_n_offset = vec3<f32>(gn_u.x, 0.0, gn_u.y) * 0.45;

    var albedo = cliff_raw * vec3<f32>(0.72, 0.74, 0.76);
    var roughness = mix(0.88, 0.56, clamp(cliff_fine.r * 2.2, 0.0, 1.0));
    var N = safe_normalize(geom_n + cliff_n_offset * (0.76 + 0.68 * steep), geom_n);

    if (preset_id == 0u || preset_id == 3u) {
        // Textured basalt/granite gorge cliffs + mossy forest slopes + dark wet splash zone + warm submerged river cobbles
        let basalt_tint = mix(vec3<f32>(0.56, 0.59, 0.63), vec3<f32>(0.70, 0.68, 0.65), smoothstep(0.30, 0.72, macro_rock));
        albedo = cliff_raw * basalt_tint;
        // Lush canyon slope moss & forest grass (covers sloping canyon hills, leaves vertical crags exposed)
        let up_slope = smoothstep(0.52, 0.84, geom_n.y);
        let crevice_moss = smoothstep(0.28, 0.72, 1.0 - cliff_cavity) * smoothstep(0.36, 0.72, macro_rock);
        let slope_patch = mix(0.45, 1.0, smoothstep(0.20, 0.65, macro_rock));
        let moss_mask = clamp(up_slope * slope_patch + crevice_moss * 0.32, 0.0, 1.0)
            * (1.0 - smoothstep(0.0, 0.20, depth));
        albedo = mix(albedo, grass_rgb, moss_mask * 0.84);
        N = safe_normalize(N + grass_n_offset * moss_mask, N);
        roughness = mix(roughness, 0.86, moss_mask * 0.65);

        // Submerged riverbed / plunge floor olive-brown stone sediment (clear through glass refraction)
        if (in_dom && depth > 0.015) {
            let sub_tint = mix(vec3<f32>(0.58, 0.56, 0.46), vec3<f32>(0.42, 0.46, 0.38), smoothstep(0.4, 2.5, depth));
            albedo = mix(albedo, cliff_fine * sub_tint * 0.85, smoothstep(0.015, 0.35, depth));
        }

        // Wet darkened glossy rock alcove & splash zone rim around waterfall impact
        let spray_d = length(vec2<f32>(in.world_pos.x - u.land_meta.w, in.world_pos.z - (u.land_meta.z + 6.5)));
        if (preset_id == 0u && spray_d < 13.5 && in.world_pos.y < u.wf_levels.x + 0.5) {
            let spray_w = (1.0 - smoothstep(6.0, 13.5, spray_d)) * smoothstep(0.15, 0.85, cliff_cavity + 0.35);
            albedo *= mix(1.0, 0.36, spray_w);
            roughness = mix(roughness, 0.12, spray_w);
        }
    } else {
        // Real Sand_NAC + Detail_N golden coastal sand, grassy dunes, and textured rock headlands
        let sand_ao = mix(0.66, 1.08, sand_nac.z);
        let sand_dry = vec3<f32>(0.68, 0.56, 0.39) * sand_ao;
        let sand_shell = vec3<f32>(0.76, 0.67, 0.50) * sand_ao;
        albedo = mix(sand_dry, sand_shell, clamp(cliff_fine.r * 1.4, 0.0, 1.0));
        let sn = unpack_ue_normal(vec4<f32>(sand_nac.x, sand_nac.y, 1.0, 1.0));
        let dn = unpack_ue_normal(sand_det);
        N = safe_normalize(geom_n + vec3<f32>(sn.x * 0.28 + dn.x * 0.24, 0.0, sn.y * 0.28 + dn.y * 0.24), geom_n);
        roughness = 0.84;

        if (u.land_meta.x > 0.5) {
            let h_above = in.world_pos.y - u.land_meta.y;
            let cliff_w = smoothstep(0.55, 2.5, h_above) * steep;
            let grass_w = smoothstep(1.1, 3.8, h_above) * (1.0 - steep);
            albedo = mix(albedo, grass_rgb, grass_w * 0.80);
            albedo = mix(albedo, cliff_raw * vec3<f32>(0.78, 0.76, 0.73), cliff_w * 0.90);
            N = safe_normalize(N + grass_n_offset * grass_w + cliff_n_offset * cliff_w * 0.75, N);
            roughness = mix(roughness, 0.78, cliff_w * 0.5 + grass_w * 0.3);
        } else if (preset_id == 1u && in.world_pos.x < -14.0 && in.world_pos.y > 0.6) {
            let head_w = smoothstep(-14.0, -21.0, in.world_pos.x);
            albedo = mix(albedo, cliff_raw * vec3<f32>(0.72, 0.73, 0.75), head_w);
            N = safe_normalize(N + cliff_n_offset * head_w * 0.75, N);
        }
    }

    // Persistent wet-sand / wet-rock darkening & glossy water-film sheen from FluidFluxGpu
    let wet_dark = mix(1.0, 1.0 - u.preset_meta.w, wetness);
    albedo *= wet_dark;
    roughness = mix(roughness, 0.10, wetness * 0.92);

    // Chromatic RGB-dispersed caustics projected onto submerged terrain (FluidFluxCausticsParams parity)
    var caustic_light = vec3<f32>(0.0);
    if (depth > 0.005) {
        let texel = 1.0 / 128.0;
        let sl = textureSampleLevel(flux_state_tex, lin_samp, clamp(uv - vec2<f32>(texel, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
        let sr = textureSampleLevel(flux_state_tex, lin_samp, clamp(uv + vec2<f32>(texel, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
        let st = textureSampleLevel(flux_state_tex, lin_samp, clamp(uv - vec2<f32>(0.0, texel), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
        let sb = textureSampleLevel(flux_state_tex, lin_samp, clamp(uv + vec2<f32>(0.0, texel), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
        let eta_c = state.r + state.g;
        let eta_l = sl.r + sl.g;
        let eta_r = sr.r + sr.g;
        let eta_t = st.r + st.g;
        let eta_b = sb.r + sb.g;
        let lap = (eta_l + eta_r + eta_t + eta_b - 4.0 * eta_c) * 4.0;
        let grad_eta = vec2<f32>(eta_r - eta_l, eta_b - eta_t);
        let wave_focus = 1.0 + clamp((-lap) * 0.45 + length(grad_eta) * 1.4, 0.0, 2.2) * u.preset_meta.z;

        let adv_uv = in.world_pos.xz * 0.65 - vel * 0.28 + sun_dir.xz * (depth * 0.25);
        let disp = sun_dir.xz * (0.018 * (1.0 + depth * 0.8));
        let cr = caustic_pattern(adv_uv + disp, t);
        let cg = caustic_pattern(adv_uv, t);
        let cb = caustic_pattern(adv_uv - disp, t);
        let depth_fade = smoothstep(0.005, 0.07, depth) * exp(-0.30 * depth);
        let foam_shadow = max(exp(-foam * u.absorption.w), 0.25);
        caustic_light = vec3<f32>(cr, cg, cb) * wave_focus * depth_fade * foam_shadow * 0.95;
    }

    let ndotl = max(dot(N, sun_dir), 0.0);
    let H = safe_normalize(sun_dir + V, N);
    let ndoth = max(dot(N, H), 0.0);
    let sun_col = vec3<f32>(1.25, 1.15, 0.98);
    let sky_amb = vec3<f32>(0.22, 0.31, 0.42) * (0.58 + 0.42 * N.y);

    let spec_pow = mix(14.0, 210.0, 1.0 - roughness);
    let fresnel = 0.03 + 0.97 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    let wet_gloss = max(wetness, smoothstep(0.42, 0.10, roughness));
    let spec = sun_col * pow(ndoth, spec_pow) * (0.035 + 0.68 * wet_gloss) * ndotl;
    let wet_sky_refl = eval_sky_linear(reflect(-V, N), sun_dir) * fresnel * wetness * 0.48;

    var col = albedo * (sky_amb + sun_col * ndotl) + caustic_light * sun_col + spec + wet_sky_refl;

    // Gentle aerial distance haze
    let dist = length(u.eye_time.xyz - in.world_pos);
    let fog_t = 1.0 - exp(-0.0018 * max(dist - 18.0, 0.0));
    let fog_col = vec3<f32>(0.50, 0.68, 0.84);
    col = mix(col, fog_col, clamp(fog_t, 0.0, 0.85));

    return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}

// ----------------------------------------------------------------------------
// 3. FluidFlux Shallow-Water + 3-Cascade IFFT Ocean Surface
// ----------------------------------------------------------------------------
struct WaterOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) domain_uv: vec2<f32>,
    @location(3) flow_depth: vec4<f32>, // x = water_depth, y = vel_x, z = vel_z, w = foam_density
    @location(4) crest_meta: vec4<f32>, // x = breaking_crest, y = ifft_foam, z = skirt_flag, w = wave_elev
};

fn sample_ifft_displacement(xz: vec2<f32>) -> vec4<f32> {
    let uv0 = xz / 250.0;
    let uv1 = xz / 67.0;
    let uv2 = xz / 17.0;
    let d0 = textureSampleLevel(ifft_disp_tex, repeat_samp, uv0, 0, 0.0);
    let d1 = textureSampleLevel(ifft_disp_tex, repeat_samp, uv1, 1, 0.0);
    let d2 = textureSampleLevel(ifft_disp_tex, repeat_samp, uv2, 2, 0.0);
    return d0 + d1 * 0.85 + d2 * 0.55;
}

fn sample_ifft_normal_foam(xz: vec2<f32>) -> vec4<f32> {
    let uv0 = xz / 250.0;
    let uv1 = xz / 67.0;
    let uv2 = xz / 17.0;
    let nf0 = textureSampleLevel(ifft_nf_tex, repeat_samp, uv0, 0, 0.0);
    let nf1 = textureSampleLevel(ifft_nf_tex, repeat_samp, uv1, 1, 0.0);
    let nf2 = textureSampleLevel(ifft_nf_tex, repeat_samp, uv2, 2, 0.0);
    let n = safe_normalize(
        vec3<f32>(nf0.x + nf1.x * 0.9 + nf2.x * 0.7, 1.0, nf0.z + nf1.z * 0.9 + nf2.z * 0.7),
        vec3<f32>(0.0, 1.0, 0.0),
    );
    let foam = clamp(max(nf0.w, max(nf1.w, nf2.w)), 0.0, 1.0);
    return vec4<f32>(n, foam);
}

@vertex
fn vs_water(in: GridVertexIn) -> WaterOut {
    let xz = in.xz_meta.xy;
    let skirt = in.xz_meta.z;
    let uv = world_to_domain_uv(xz);
    let clamped_uv = clamp(uv, vec2<f32>(0.004), vec2<f32>(0.996));
    let s = textureSampleLevel(flux_state_tex, lin_samp, clamped_uv, 0.0);
    let f = textureSampleLevel(flux_foam_tex, lin_samp, clamped_uv, 0.0);

    let texel = 1.0 / 128.0;
    let sl = textureSampleLevel(flux_state_tex, lin_samp, clamp(clamped_uv - vec2<f32>(texel, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
    let sr = textureSampleLevel(flux_state_tex, lin_samp, clamp(clamped_uv + vec2<f32>(texel, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
    let st = textureSampleLevel(flux_state_tex, lin_samp, clamp(clamped_uv - vec2<f32>(0.0, texel), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
    let sb = textureSampleLevel(flux_state_tex, lin_samp, clamp(clamped_uv + vec2<f32>(0.0, texel), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);

    var depth = max(s.g, 0.0);
    var surface_y = s.r + depth;
    var n = safe_normalize(
        vec3<f32>((sl.r + sl.g) - (sr.r + sr.g), 2.0 * u.flux_domain.w, (st.r + st.g) - (sb.r + sb.g)),
        vec3<f32>(0.0, 1.0, 0.0),
    );
    var world_pos = vec3<f32>(xz.x, surface_y, xz.y);
    var ifft_foam = 0.0;
    var wave_elev = 0.0;

    if (skirt > 2.5) {
        // Downstream lake apron extending past the SWE domain in extracted FluxWaterfallMap
        let surf_y = u.wf_levels.y;
        depth = 4.5;
        world_pos = vec3<f32>(xz.x, surf_y, xz.y);
        n = vec3<f32>(0.0, 1.0, 0.0);
        return WaterOut(
            u.view_proj * vec4<f32>(world_pos, 1.0),
            world_pos,
            n,
            uv,
            vec4<f32>(depth, 0.0, 0.25, 0.02),
            vec4<f32>(0.0, 0.0, skirt, 0.0),
        );
    } else if (skirt > 1.5) {
        // Upper spillway upstream extension seamlessly feeding SWE domain
        var surf_y = 22.02 + (max(-18.0 - xz.y, 0.0) / 24.0) * 0.96;
        if (u.land_meta.x > 0.5) {
            surf_y = u.wf_levels.x + max(u.flux_domain.y - xz.y, 0.0) * 0.03;
        }
        depth = 1.4;
        world_pos = vec3<f32>(xz.x, surf_y, xz.y);
        n = safe_normalize(vec3<f32>(0.0, 1.0, -0.04), vec3<f32>(0.0, 1.0, 0.0));
        let surge = clamp(u.sun_surge.w, 0.0, 1.0);
        return WaterOut(
            u.view_proj * vec4<f32>(world_pos, 1.0),
            world_pos,
            n,
            uv,
            vec4<f32>(depth, 0.0, 2.8 + 2.2 * surge, 0.14 + 0.16 * surge),
            vec4<f32>(0.05, 0.0, skirt, 0.0),
        );
    } else if (skirt > 0.5) {
        // Outer ocean skirt: pure IfftOceanGpu waves shifted to preset sea_level_y
        depth = 8.0;
        let disp = sample_ifft_displacement(xz);
        let nf = sample_ifft_normal_foam(xz);
        world_pos = vec3<f32>(xz.x + disp.x * 0.45, u.land_meta.y + disp.y * 0.55, xz.y + disp.z * 0.45);
        n = nf.xyz;
        ifft_foam = nf.w;
        wave_elev = disp.y * 0.55;
    } else {
        // Sink dry cells and bilinear-interpolated vertical cliff edges cleanly beneath terrain
        let min_d = min(depth, min(min(sl.g, sr.g), min(st.g, sb.g)));
        let max_r = max(s.r, max(max(sl.r, sr.r), max(st.r, sb.r)));
        let min_r = min(s.r, min(min(sl.r, sr.r), min(st.r, sb.r)));
        let is_waterfall_lower = u.preset_meta.x < 0.5 && xz.y > u.land_meta.z && surface_y > u.wf_levels.w;
        if (depth <= 0.002 || (min_d < 0.045 && (max_r - min_r) > 0.65) || is_waterfall_lower) {
            depth = 0.0;
            world_pos.y = s.r - 0.20;
        } else if (u.preset_meta.y > 0.01) {
            // Blend IFFT spectral swell into offshore portion of SWE domain
            let offshore = smoothstep(0.35, 2.8, depth) * u.preset_meta.y;
            let disp = sample_ifft_displacement(xz);
            let nf = sample_ifft_normal_foam(xz);
            world_pos.x += disp.x * 0.35 * offshore;
            world_pos.z += disp.z * 0.35 * offshore;
            world_pos.y += disp.y * 0.45 * offshore;
            n = safe_normalize(mix(n, nf.xyz, offshore * 0.65), n);
            ifft_foam = nf.w * offshore;
            wave_elev = disp.y * 0.45 * offshore;
        }
    }

    return WaterOut(
        u.view_proj * vec4<f32>(world_pos, 1.0),
        world_pos,
        n,
        uv,
        vec4<f32>(depth, s.b, s.a, f.r),
        vec4<f32>(f.b, ifft_foam, skirt, wave_elev),
    );
}

fn trace_env_reflection(
    origin: vec3<f32>,
    rd: vec3<f32>,
    sun_dir: vec3<f32>,
    preset_id: u32,
    t: f32,
) -> vec3<f32> {
    var col = eval_sky_linear(rd, sun_dir);
    if (u.land_meta.x < 0.5 || rd.y > 0.78) {
        return col;
    }
    let steps = array<f32, 10>(1.8, 3.8, 6.6, 10.2, 14.8, 20.5, 27.5, 36.5, 48.0, 64.0);
    let sun_col = vec3<f32>(1.20, 1.10, 0.94);
    var prev_d = 0.0;
    for (var i = 0u; i < 10u; i++) {
        let d = steps[i];
        let p = origin + rd * d;
        // Reflect the shimmering white waterfall column in FluxWaterfallMap with feathered edges
        let wf_dx = abs(p.x - u.land_meta.w);
        if (preset_id == 0u
            && wf_dx < 6.4
            && p.z >= u.land_meta.z - 0.6
            && p.z <= u.land_meta.z + 13.5
            && p.y >= u.wf_levels.y + 0.1
            && p.y <= u.wf_levels.x + 1.2)
        {
            let wf_uv = vec2<f32>((p.x - u.land_meta.w) * 0.14, p.y * 0.06 + t * 0.65);
            let streak = textureSampleLevel(water_turb_tex, tex_samp, wf_uv, 0.0).r;
            let edge_w = 1.0 - smoothstep(3.2, 6.4, wf_dx);
            let wf_col = vec3<f32>(0.78, 0.86, 0.85) * (0.72 + 0.42 * streak);
            let fog_t = 1.0 - exp(-0.0014 * max(d - 14.0, 0.0));
            let wf_lit = mix(wf_col, vec3<f32>(0.50, 0.68, 0.84), clamp(fog_t, 0.0, 0.65));
            if (edge_w > 0.85) {
                return wf_lit;
            }
            let h_bg = sample_landscape_h(p.xz);
            let bg_col = select(
                col,
                vec3<f32>(0.18, 0.24, 0.22) * (0.5 + 0.5 * max(sun_dir.y, 0.2)),
                p.y < h_bg + 0.3,
            );
            return mix(bg_col, wf_lit, edge_w);
        }
        let h = sample_landscape_h(p.xz);
        if (p.y < h + 0.12) {
            let d_mid = 0.5 * (prev_d + d);
            let p_mid = origin + rd * d_mid;
            let h_mid = sample_landscape_h(p_mid.xz);
            let p_hit = select(p, p_mid, p_mid.y < h_mid + 0.12);
            let hit_d = select(d, d_mid, p_mid.y < h_mid + 0.12);
            let h0 = sample_landscape_h(p_hit.xz);
            let hx = sample_landscape_h(p_hit.xz + vec2<f32>(1.2, 0.0));
            let hz = sample_landscape_h(p_hit.xz + vec2<f32>(0.0, 1.2));
            let n_cliff = safe_normalize(vec3<f32>(h0 - hx, 1.2, h0 - hz), vec3<f32>(0.0, 1.0, 0.0));
            let ndl = max(dot(n_cliff, sun_dir), 0.0);
            let rock_s = textureSampleLevel(
                cliff_albedo_tex,
                tex_samp,
                vec2<f32>(p_hit.x * 0.09 + p_hit.z * 0.07, p_hit.y * 0.12),
                2.0,
            ).rgb;
            let base_rock = rock_s * vec3<f32>(0.76, 0.75, 0.74);
            let sky_amb = vec3<f32>(0.22, 0.31, 0.42) * (0.52 + 0.48 * n_cliff.y);
            let cliff_col = base_rock * (sky_amb + sun_col * (ndl * 0.85));
            let fog_t = 1.0 - exp(-0.0012 * max(hit_d - 28.0, 0.0));
            return mix(cliff_col, vec3<f32>(0.42, 0.58, 0.70), clamp(fog_t, 0.0, 0.42));
        }
        prev_d = d;
    }
    return col;
}

@fragment
fn fs_water(in: WaterOut) -> @location(0) vec4<f32> {
    let depth = in.flow_depth.x;
    let t = u.eye_time.w;
    let vel = in.flow_depth.yz;
    let p0 = fract(t * 0.22);
    let p1 = fract(t * 0.22 + 0.5);
    let blend_p = abs(2.0 * p0 - 1.0);
    let adv_vel = clamp(vel, vec2<f32>(-4.5), vec2<f32>(4.5)) * 0.28;

    let w_uv0 = in.world_pos.xz * 0.085 - adv_vel * 0.65 * p0;
    let w_uv1 = in.world_pos.xz * 0.085 - adv_vel * 0.65 * p1;
    let det0 = textureSample(water_detail_tex, tex_samp, w_uv0 + vec2<f32>(t * 0.018, -t * 0.014));
    let det1 = textureSample(water_detail_tex, tex_samp, w_uv1 + vec2<f32>(-t * 0.015, t * 0.020));
    let wn0 = textureSample(water_wave_n_tex, tex_samp, w_uv0 * 1.65 + vec2<f32>(-t * 0.030, t * 0.022));
    let wn1 = textureSample(water_wave_n_tex, tex_samp, w_uv1 * 1.65 + vec2<f32>(t * 0.026, -t * 0.028));

    let f_uv0 = in.world_pos.xz * 0.24 - adv_vel * 0.90 * p0;
    let f_uv1 = in.world_pos.xz * 0.24 - adv_vel * 0.90 * p1;
    let seafoam0 = textureSample(water_foam_nsh_tex, tex_samp, f_uv0);
    let seafoam1 = textureSample(water_foam_nsh_tex, tex_samp, f_uv1);
    let turb0 = textureSample(water_turb_tex, tex_samp, f_uv0 * 0.65);
    let turb1 = textureSample(water_turb_tex, tex_samp, f_uv1 * 0.65);

    if (in.crest_meta.z < 0.5 && depth <= 0.004) {
        discard;
    }

    let sun_dir = safe_normalize(u.sun_surge.xyz, vec3<f32>(0.4, 0.8, 0.4));
    let V = safe_normalize(u.eye_time.xyz - in.world_pos, vec3<f32>(0.0, 1.0, 0.0));
    let preset_id = u32(u.preset_meta.x + 0.5);
    let swe_foam = in.flow_depth.w;
    let breaking = in.crest_meta.x;
    let ifft_foam = in.crest_meta.y;

    let det_mix = mix(det0, det1, blend_p);
    let wn_mix = mix(wn0, wn1, blend_p);
    let cap_n = det_mix.xy * 2.0 - 1.0;
    let micro_n = wn_mix.xy * 2.0 - 1.0;
    let ripple_h = det_mix.a;

    let flow_spd = length(vel);
    let chop_gain = 1.0 + clamp(flow_spd * 0.22 + breaking * 0.70, 0.0, 1.15);
    let slope_x = (cap_n.x * 0.105 - micro_n.x * 0.045) * chop_gain;
    let slope_z = (-cap_n.y * 0.105 + micro_n.y * 0.045) * chop_gain;

    var N = safe_normalize(in.normal + vec3<f32>(slope_x, 0.0, slope_z), vec3<f32>(0.0, 1.0, 0.0));
    if (dot(N, V) < 0.0) {
        N = safe_normalize(vec3<f32>(N.x, abs(N.y), N.z), vec3<f32>(0.0, 1.0, 0.0));
    }

    // Screen-space refraction of submerged .fpm rocks, boat hull & caustic-lit seabed
    let screen_uv = in.clip.xy * u.screen_dim.zw;
    let refract_scale = 0.016 * clamp(depth, 0.04, 1.35);
    let refr_uv = clamp(screen_uv + N.xz * refract_scale, vec2<f32>(0.002), vec2<f32>(0.998));
    let bg_center = textureSampleLevel(refract_color_tex, lin_samp, clamp(screen_uv, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
    let bg_refr = textureSampleLevel(refract_color_tex, lin_samp, refr_uv, 0.0).rgb;
    let refracted_bg = mix(bg_center, bg_refr, smoothstep(0.03, 0.28, depth));

    // Beer-Lambert olive-emerald / coastal depth absorption + deep submerged clarity
    let optical_d = depth / max(abs(V.y), 0.30);
    let transmittance = exp(-u.absorption.rgb * optical_d * u.scatter.w);
    let volume_col = u.scatter.rgb * (0.20 + 0.56 * max(sun_dir.y, 0.18));
    var water_body = mix(volume_col, refracted_bg, transmittance);

    // Subtle backlit SSS only through wave crests & choppy rollers (never washing out deep calm pools)
    let back_sun = pow(max(dot(-V, sun_dir), 0.0), 3.0);
    let crest_h = clamp(breaking * 0.8 + max(in.crest_meta.w, 0.0) * 1.2, 0.0, 1.1);
    let sss_tint = mix(
        vec3<f32>(0.04, 0.26, 0.16),
        vec3<f32>(0.07, 0.58, 0.54),
        clamp((u.scatter.b - u.scatter.g * 0.5) * 2.2, 0.0, 1.0),
    );
    water_body += sss_tint * (crest_h * (0.16 + 0.52 * back_sun) * 0.28);

    // Glossy Fresnel reflection of gorge cliffs, waterfall column & sky + GGX sun glint
    let ndotv = max(dot(N, V), 1e-4);
    let fresnel = 0.025 + 0.975 * pow(1.0 - ndotv, 5.0);
    let refl_dir = reflect(-V, N);
    let env_refl = trace_env_reflection(in.world_pos, refl_dir, sun_dir, preset_id, t);
    let sky_sheen = eval_sky_linear(safe_normalize(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.16), refl_dir.z), vec3<f32>(0.0, 1.0, 0.0)), sun_dir);
    let pool_refl = select(env_refl, mix(env_refl, sky_sheen, 0.16 + 0.14 * fresnel), preset_id == 0u);
    let H = safe_normalize(sun_dir + V, N);
    let ndoth = max(dot(N, H), 0.0);
    let ndotl = max(dot(N, sun_dir), 0.0);
    let sparkle = (pow(ndoth, 460.0) * 5.2 + pow(ndoth, 48.0) * 0.30) * ndotl;
    let sun_col = vec3<f32>(1.25, 1.14, 0.96);

    let refl_w = select(clamp(fresnel * 0.96, 0.025, 0.96), clamp(0.12 + fresnel * 0.84, 0.12, 0.96), preset_id == 0u);
    var color = mix(water_body, pool_refl, refl_w) + sun_col * sparkle;

    // Dual-phase lacy cellular seafoam & concentric plunge-pool breaking foam rings
    let seafoam = mix(seafoam0, seafoam1, blend_p);
    let turb = mix(turb0, turb1, blend_p);
    let cell_web = clamp(seafoam.b * 0.72 + turb.r * 0.42 + ripple_h * 0.18, 0.0, 1.0);
    let lacy = smoothstep(0.32, 0.80, cell_web);

    var ring_foam = 0.0;
    if (preset_id == 0u) {
        let plunge_d = length(vec2<f32>(in.world_pos.x - u.land_meta.w, in.world_pos.z - (u.land_meta.z + 14.4)));
        let ring_wave = 0.5 + 0.5 * sin(plunge_d * 1.85 - t * 3.4 + turb.g * 3.0);
        let ring_env = (1.0 - smoothstep(6.0, 18.0, plunge_d)) * smoothstep(1.8, 4.8, plunge_d);
        ring_foam = ring_env * smoothstep(0.45, 0.88, ring_wave * (0.48 + 0.72 * cell_web)) * 0.42;
    }

    let shore_ring = (1.0 - smoothstep(0.005, 0.085, depth)) * smoothstep(0.0, 0.014, depth);
    let vel_foam = smoothstep(1.3, 4.2, flow_spd) * lacy * 0.46;
    let raw_foam = clamp(
        swe_foam * (0.58 + 0.56 * lacy)
        + breaking * lacy * 0.88
        + ifft_foam * (0.38 + 0.62 * lacy)
        + shore_ring * lacy * 0.52
        + ring_foam
        + vel_foam,
        0.0,
        1.0,
    );
    let foam_lit = vec3<f32>(0.90, 0.94, 0.96) * (0.36 + 0.84 * ndotl);
    color = mix(color, foam_lit, smoothstep(0.10, 0.88, raw_foam) * 0.92);

    // Soft shoreline feathering
    let edge_alpha = select(smoothstep(0.004, 0.045, depth), 1.0, in.crest_meta.z > 0.5 && in.crest_meta.z < 1.5);
    let final_alpha = clamp(max(edge_alpha, raw_foam * 0.95), 0.0, 1.0);

    // Distance atmospheric haze
    let dist = length(u.eye_time.xyz - in.world_pos);
    let fog_t = 1.0 - exp(-0.0014 * max(dist - 24.0, 0.0));
    color = mix(color, vec3<f32>(0.50, 0.68, 0.84), clamp(fog_t, 0.0, 0.85));

    return vec4<f32>(max(color, vec3<f32>(0.0)), final_alpha);
}
"#;

const AGX_HDR_GRADE_WGSL: &str = r#"
struct AgxGradeUniform {
    lens_tone: vec4<f32>, // x: fisheye_k1, y: exposure, z: wetness, w: dst_is_srgb
    optics: vec4<f32>,    // x: ca_strength, y: vignette, z: underwater_depth, w: time_s
};

@group(0) @binding(0) var<uniform> params: AgxGradeUniform;
@group(0) @binding(1) var scene_tex: texture_2d<f32>;
@group(0) @binding(2) var scene_sampler: sampler;

struct VertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_grade(@builtin(vertex_index) idx: u32) -> VertexOut {
    let uv = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u));
    let pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return VertexOut(pos, uv);
}

fn to_output(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(pow(clamped, vec3<f32>(1.0 / 2.2)), clamped, params.lens_tone.w > 0.5);
}

fn remap_fisheye(uv: vec2<f32>, k1: f32) -> vec2<f32> {
    let p = uv * 2.0 - 1.0;
    let r2 = dot(p, p);
    let k = max(k1, 0.0);
    let distorted = p * ((1.0 + k * r2) / (1.0 + 2.0 * k));
    return clamp(distorted * 0.5 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    let p3s = p3 + dot(p3, vec3<f32>(p3.y, p3.z, p3.x) + 33.33);
    return fract((vec2<f32>(p3s.x, p3s.x) + vec2<f32>(p3s.y, p3s.z)) * vec2<f32>(p3s.z, p3s.y));
}

fn eval_lens_droplets(uv: vec2<f32>, centered: vec2<f32>, r: f32, wetness: f32) -> vec4<f32> {
    let wet_act = smoothstep(0.05, 0.65, wetness);
    let rim_mask = smoothstep(0.52, 0.86, r);
    if (wet_act <= 0.001 || rim_mask <= 0.001) {
        return vec4<f32>(0.0);
    }
    let grid_uv = uv * vec2<f32>(16.0, 9.0);
    let cell = floor(grid_uv);
    let local = fract(grid_uv) - 0.5;
    let rnd = hash22(cell);
    if (rnd.x > 0.22 + 0.58 * wet_act) {
        return vec4<f32>(0.0);
    }
    let delta = local - (rnd - 0.5) * 0.48;
    let radius = mix(0.12, 0.28, rnd.y) * (0.75 + 0.25 * wet_act);
    let dist = length(delta);
    if (dist >= radius) {
        return vec4<f32>(0.0);
    }
    let d_norm = dist / max(radius, 0.001);
    let edge = 1.0 - smoothstep(0.72, 1.0, d_norm);
    let dome = sqrt(max(1.0 - d_norm * d_norm, 0.0));
    let n2 = delta / max(radius, 0.001);
    let refract_off = -n2 * (0.020 * dome * rim_mask * wet_act);
    let to_sun = normalize(vec2<f32>(0.0, -0.65) - centered * 0.35);
    let shimmer = pow(max(dot(n2, to_sun), 0.0), 6.0) * edge * rim_mask * wet_act * 0.50;
    return vec4<f32>(refract_off.x, refract_off.y, edge * rim_mask * wet_act, shimmer);
}

fn apply_cas_5tap(
    center: vec3<f32>,
    n: vec3<f32>,
    s: vec3<f32>,
    e: vec3<f32>,
    w: vec3<f32>,
    sharpness: f32,
) -> vec3<f32> {
    let mn = min(center, min(min(n, s), min(e, w)));
    let mx = max(center, max(max(n, s), max(e, w)));
    let luma_mn = dot(mn, vec3<f32>(0.2126, 0.7152, 0.0722));
    let luma_mx = dot(mx, vec3<f32>(0.2126, 0.7152, 0.0722));
    let norm_peak = max(luma_mx, 1.0);
    let amp = clamp(min(luma_mn / norm_peak, max(1.0 - luma_mx / norm_peak, 0.0)) / max(luma_mx / norm_peak, 1e-4), 0.0, 1.0);
    let weight = -sqrt(amp) * mix(0.0, 0.155, clamp(sharpness, 0.0, 1.0));
    let sharpened = (center + (n + s + e + w) * weight) / max(1.0 + 4.0 * weight, 0.25);
    return clamp(sharpened, mn, mx);
}

fn agx_curve(x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    let u = pow(v, vec3<f32>(1.14));
    return (u * (2.40 * u + 0.08)) / (u * (2.35 * u + 0.62) + 0.18);
}

fn agx_grade(rgb_in: vec3<f32>, exposure: f32, wetness: f32) -> vec3<f32> {
    var c = max(rgb_in, vec3<f32>(0.0)) * exposure;
    let luma_in = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let shadow_w = 1.0 - smoothstep(0.0, 0.34, luma_in);
    let hi_w = smoothstep(0.30, 0.95, luma_in);
    c *= mix(vec3<f32>(1.0), vec3<f32>(0.93, 0.98, 1.08), shadow_w * 0.45);
    c *= mix(vec3<f32>(1.0), vec3<f32>(1.06, 1.01, 0.94), hi_w * 0.45);

    let inset = mat3x3<f32>(
        vec3<f32>(0.842479, 0.042328, 0.042376),
        vec3<f32>(0.078434, 0.878469, 0.078434),
        vec3<f32>(0.079224, 0.079166, 0.879143),
    );
    let outset = mat3x3<f32>(
        vec3<f32>( 1.196879, -0.052897, -0.052972),
        vec3<f32>(-0.098021,  1.151903, -0.098043),
        vec3<f32>(-0.099030, -0.098961,  1.151074),
    );
    c = max(outset * agx_curve(inset * c), vec3<f32>(0.0));

    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
    let vibrance = 1.0 + 0.16 * (1.0 - sat * 0.35);
    c = max(mix(vec3<f32>(luma), c, vibrance), vec3<f32>(0.0));

    let rain_t = smoothstep(0.2, 1.0, wetness);
    if (rain_t > 0.0) {
        c = max((c - 0.36) * (1.0 + 0.07 * rain_t) + 0.36, vec3<f32>(0.0));
    }
    return c;
}

@fragment
fn fs_grade(in: VertexOut) -> @location(0) vec4<f32> {
    let k1 = params.lens_tone.x;
    let exposure = params.lens_tone.y;
    let wetness = params.lens_tone.z;
    let ca_strength = params.optics.x;
    let vignette_strength = params.optics.y;
    let under_depth = params.optics.z;
    let time_s = params.optics.w;

    var uv_base = remap_fisheye(in.uv, k1);
    if (under_depth > 0.0) {
        let wobble = sin(uv_base.y * 18.0 + time_s * 3.8) * 0.0045 * clamp(under_depth * 2.0, 0.0, 1.0);
        uv_base.x = clamp(uv_base.x + wobble, 0.0, 1.0);
    }

    let centered = in.uv * 2.0 - 1.0;
    let r2 = dot(centered, centered);
    let r = sqrt(r2);

    let droplet = eval_lens_droplets(uv_base, centered, r, wetness);
    let uv_lens = clamp(uv_base + droplet.xy, vec2<f32>(0.0), vec2<f32>(1.0));

    let ca_shift = centered * (ca_strength * r2 * 0.5 + select(0.0, 0.0025, under_depth > 0.0));
    let raw_r = textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + ca_shift, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
    let raw_g = textureSampleLevel(scene_tex, scene_sampler, uv_lens, 0.0).g;
    let raw_b = textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens - ca_shift, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).b;
    var linear = max(vec3<f32>(raw_r, raw_g, raw_b), vec3<f32>(0.0));

    let dim = vec2<f32>(textureDimensions(scene_tex, 0));
    let px1 = 1.0 / max(dim, vec2<f32>(1.0));
    let n_lin = textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2<f32>(0.0, -px1.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let s_lin = textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2<f32>(0.0,  px1.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let e_lin = textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2<f32>( px1.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let w_lin = textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2<f32>(-px1.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    linear = apply_cas_5tap(linear, n_lin, s_lin, e_lin, w_lin, 1.0 - droplet.z * 0.85);

    let texel = 2.5 / max(dim, vec2<f32>(1.0));
    let b0 = textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2<f32>( texel.x,  texel.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let b1 = textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2<f32>(-texel.x,  texel.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let b2 = textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2<f32>( texel.x, -texel.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let b3 = textureSampleLevel(scene_tex, scene_sampler, clamp(uv_lens + vec2<f32>(-texel.x, -texel.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let avg_nb = (b0 + b1 + b2 + b3) * 0.25;
    linear += max(avg_nb - vec3<f32>(0.85), vec3<f32>(0.0)) * 0.14;
    linear += vec3<f32>(1.05, 1.02, 0.96) * droplet.w;

    if (under_depth > 0.0) {
        let u_t = smoothstep(0.0, 0.35, under_depth);
        linear = mix(linear, linear * vec3<f32>(0.42, 0.84, 0.92) + vec3<f32>(0.01, 0.06, 0.08), u_t * 0.72);
    }

    var graded = agx_grade(linear, exposure, wetness);
    graded *= 1.0 - vignette_strength * smoothstep(0.32, 1.85, r2);
    return vec4<f32>(to_output(graded), 1.0);
}
"#;

// ============================================================================
// 5. Uniform Layouts & Geometry Buffers
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GridVertex {
    xz_meta: [f32; 4],
}

impl GridVertex {
    const ATTRIBS: [VertexAttribute; 1] = [VertexAttribute {
        offset: 0,
        shader_location: 0,
        format: VertexFormat::Float32x4,
    }];
    const LAYOUT: VertexBufferLayout<'static> = VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as u64,
        step_mode: VertexStepMode::Vertex,
        attributes: &Self::ATTRIBS,
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SceneUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    eye_time: [f32; 4],
    sun_surge: [f32; 4],
    preset_meta: [f32; 4],
    absorption: [f32; 4],
    scatter: [f32; 4],
    screen_dim: [f32; 4],
    flux_domain: [f32; 4],
    land_bounds: [f32; 4],
    land_meta: [f32; 4],
    wf_levels: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct AgxGradeUniform {
    lens_tone: [f32; 4],
    optics: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct FluxTelemetryRaw {
    max_depth_mm: u32,
    max_speed_mms: u32,
    foam_cells: u32,
    wet_cells: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct TelemetrySnapshot {
    flux: FluxTelemetryRaw,
    alive_particles: u32,
    _pad: [u32; 3],
}

fn append_rect_grid(
    verts: &mut Vec<GridVertex>,
    indices: &mut Vec<u32>,
    x0: f32,
    x1: f32,
    z0: f32,
    z1: f32,
    nx: u32,
    nz: u32,
    skirt_flag: f32,
) {
    let nx = nx.max(2);
    let nz = nz.max(2);
    let stride = nx + 1;
    let base = verts.len() as u32;
    for gz in 0..=nz {
        let tz = gz as f32 / nz as f32;
        let z = z0 + tz * (z1 - z0);
        for gx in 0..=nx {
            let tx = gx as f32 / nx as f32;
            let x = x0 + tx * (x1 - x0);
            verts.push(GridVertex {
                xz_meta: [x, z, skirt_flag, 0.0],
            });
        }
    }
    for gz in 0..nz {
        for gx in 0..nx {
            let i0 = base + gz * stride + gx;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            // CCW outward (+Y up)
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
}

fn build_terrain_grid_mesh(world: &ActivePresetWorld) -> (Vec<GridVertex>, Vec<u32>) {
    let d = world.domain;
    let mut verts = Vec::with_capacity(((TERRAIN_RES + 1) * (TERRAIN_RES + 1) + 12_000) as usize);
    let mut indices = Vec::with_capacity((TERRAIN_RES * TERRAIN_RES * 6 + 60_000) as usize);
    let inner_res = if world.terrain.is_some() {
        256
    } else {
        TERRAIN_RES
    };
    append_rect_grid(
        &mut verts,
        &mut indices,
        d.x_min(),
        d.x_max(),
        d.z_min(),
        d.z_max(),
        inner_res,
        inner_res,
        0.0,
    );
    if world.terrain.is_some() {
        let [lx0, lx1, lz0, lz1] = world.land_gpu_bounds;
        if lx0 < d.x_min() - 1.0 {
            append_rect_grid(
                &mut verts,
                &mut indices,
                lx0,
                d.x_min(),
                d.z_min(),
                d.z_max(),
                48,
                48,
                1.0,
            );
        }
        if lx1 > d.x_max() + 1.0 {
            append_rect_grid(
                &mut verts,
                &mut indices,
                d.x_max(),
                lx1,
                d.z_min(),
                d.z_max(),
                48,
                48,
                1.0,
            );
        }
        if lz0 < d.z_min() - 1.0 {
            append_rect_grid(
                &mut verts,
                &mut indices,
                lx0,
                lx1,
                lz0,
                d.z_min(),
                80,
                48,
                1.0,
            );
        }
        if lz1 > d.z_max() + 1.0 {
            append_rect_grid(
                &mut verts,
                &mut indices,
                lx0,
                lx1,
                d.z_max(),
                lz1,
                80,
                48,
                1.0,
            );
        }
    }
    (verts, indices)
}

fn build_water_grid_mesh(world: &ActivePresetWorld) -> (Vec<GridVertex>, Vec<u32>) {
    let d = world.domain;
    let mut verts = Vec::with_capacity(((WATER_RES + 1) * (WATER_RES + 1) + 4096) as usize);
    let mut indices = Vec::with_capacity((WATER_RES * WATER_RES * 6 + 20_000) as usize);
    append_rect_grid(
        &mut verts,
        &mut indices,
        d.x_min(),
        d.x_max(),
        d.z_min(),
        d.z_max(),
        WATER_RES,
        WATER_RES,
        0.0,
    );
    if world.extracted_map.is_none() {
        match world.preset {
            FluidFluxPreset::Waterfall => {
                // Wave 38 upstream spillway extension
                append_rect_grid(
                    &mut verts,
                    &mut indices,
                    -4.35,
                    4.35,
                    -42.0,
                    -31.8,
                    20,
                    24,
                    2.0,
                );
            }
            FluidFluxPreset::Coastline => {
                // Wave 38 outer ocean skirt on +Z
                let s_n = 32_u32;
                let s_stride = s_n + 1;
                let base = verts.len() as u32;
                for gz in 0..=s_n {
                    let tz = gz as f32 / s_n as f32;
                    let z = 31.5 + tz * tz * 388.5;
                    for gx in 0..=s_n {
                        let tx = (gx as f32 / s_n as f32) * 2.0 - 1.0;
                        let x = tx * tx.abs() * 420.0;
                        verts.push(GridVertex {
                            xz_meta: [x, z, 1.0, 0.0],
                        });
                    }
                }
                for gz in 0..s_n {
                    for gx in 0..s_n {
                        let i0 = base + gz * s_stride + gx;
                        let i1 = i0 + 1;
                        let i2 = i0 + s_stride;
                        let i3 = i2 + 1;
                        indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
                    }
                }
            }
            FluidFluxPreset::Beach | FluidFluxPreset::RiverDynamic => {}
        }
        return (verts, indices);
    }

    match world.preset {
        FluidFluxPreset::Waterfall => {
            let lip_x = world.waterfall_site.cliff_lip_pos[0];
            append_rect_grid(
                &mut verts,
                &mut indices,
                lip_x - 6.0,
                lip_x + 6.0,
                -140.0,
                d.z_min() + 0.5,
                20,
                32,
                2.0,
            );
            append_rect_grid(
                &mut verts,
                &mut indices,
                d.x_min() - 12.0,
                d.x_max() + 12.0,
                d.z_max() - 0.5,
                d.z_max() + 260.0,
                28,
                32,
                3.0,
            );
        }
        FluidFluxPreset::Coastline => {
            // Deep ocean on -X plus -Z/+Z coastal flanks (natural terrain depth occludes inland areas)
            append_rect_grid(
                &mut verts,
                &mut indices,
                -420.0,
                d.x_min() + 0.5,
                -420.0,
                420.0,
                32,
                40,
                1.0,
            );
            append_rect_grid(
                &mut verts,
                &mut indices,
                d.x_min(),
                220.0,
                -420.0,
                d.z_min() + 0.5,
                24,
                28,
                1.0,
            );
            append_rect_grid(
                &mut verts,
                &mut indices,
                d.x_min(),
                220.0,
                d.z_max() - 0.5,
                420.0,
                24,
                28,
                1.0,
            );
        }
        FluidFluxPreset::Beach => {
            // Open lagoon & ocean on +X plus -Z/+Z
            append_rect_grid(
                &mut verts,
                &mut indices,
                d.x_max() - 0.5,
                420.0,
                -420.0,
                420.0,
                32,
                40,
                1.0,
            );
            append_rect_grid(
                &mut verts,
                &mut indices,
                -90.0,
                d.x_max(),
                -420.0,
                d.z_min() + 0.5,
                20,
                24,
                1.0,
            );
            append_rect_grid(
                &mut verts,
                &mut indices,
                -90.0,
                d.x_max(),
                d.z_max() - 0.5,
                420.0,
                20,
                24,
                1.0,
            );
        }
        FluidFluxPreset::RiverDynamic => {}
    }
    (verts, indices)
}

// ============================================================================
// 6. Clean Linear-HDR AgX Post-Process Pass
// ============================================================================

#[derive(Debug)]
struct AgxHdrGradePass {
    dst_format: TextureFormat,
    pipeline: RenderPipeline,
    bgl: BindGroupLayout,
    uniform: Buffer,
    sampler: Sampler,
}

impl AgxHdrGradePass {
    fn new(device: &Device, dst_format: TextureFormat) -> Result<Self, String> {
        let guard = device.push_error_scope(ErrorFilter::Validation);
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("FluidFlux AgX HDR Grade"),
            source: ShaderSource::Wgsl(AGX_HDR_GRADE_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("FluidFlux AgX BGL"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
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
        let pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("FluidFlux AgX PL"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("FluidFlux AgX Pipeline"),
            layout: Some(&pl),
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs_grade"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_grade"),
                targets: &[Some(ColorTargetState {
                    format: dst_format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        if let Some(err) = pollster::block_on(guard.pop()) {
            return Err(err.to_string());
        }
        let uniform = device.create_buffer(&BufferDescriptor {
            label: Some("FluidFlux AgX Uniform"),
            size: std::mem::size_of::<AgxGradeUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("FluidFlux AgX Sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Nearest,
            ..Default::default()
        });
        Ok(Self {
            dst_format,
            pipeline,
            bgl,
            uniform,
            sampler,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn render(
        &self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        src_view: &TextureView,
        dst_view: &TextureView,
        params: FernbankGradeParams,
        underwater_depth: f32,
        time_s: f32,
    ) {
        let u = AgxGradeUniform {
            lens_tone: [
                params.fisheye_strength.max(0.0),
                params.exposure.max(0.05),
                params.wetness.clamp(0.0, 1.0),
                f32::from(self.dst_format.is_srgb()),
            ],
            optics: [
                CHROMATIC_ABERRATION_STRENGTH,
                VIGNETTE_STRENGTH,
                underwater_depth.max(0.0),
                time_s,
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let bg = device.create_bind_group(&BindGroupDescriptor {
            label: Some("FluidFlux AgX BG"),
            layout: &self.bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(src_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("FluidFlux AgX Grade Pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

// Render pass helpers above use direct FragmentState structs.

// ============================================================================
// 7. Complete FluidFlux GPU Simulation & HDR Scene Renderer
// ============================================================================

#[derive(Debug)]
struct RenderTargets {
    width: u32,
    height: u32,
    hdr_tex: Texture,
    hdr_view: TextureView,
    refract_tex: Texture,
    _refract_view: TextureView,
    _depth_tex: Texture,
    depth_view: TextureView,
    scene_bg: BindGroup,
}

#[derive(Debug)]
struct TelemetryRingSlot {
    staging: Buffer,
    pending: bool,
    has_gpu_ts: bool,
}

#[derive(Debug)]
struct LiveStats {
    max_depth_m: f32,
    max_speed_mps: f32,
    foam_pct: f32,
    wet_pct: f32,
    alive_particles: u32,
    gpu_sim_ms: f32,
    gpu_ts_hardware: bool,
}

impl Default for LiveStats {
    fn default() -> Self {
        Self {
            max_depth_m: 0.0,
            max_speed_mps: 0.0,
            foam_pct: 0.0,
            wet_pct: 0.0,
            alive_particles: DEFAULT_FLUID_PARTICLE_COUNT,
            gpu_sim_ms: 0.0,
            gpu_ts_hardware: false,
        }
    }
}

const TEXTURED_FPM_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct SceneUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    sun_surge: vec4<f32>,
    preset_meta: vec4<f32>,
    absorption: vec4<f32>,
    scatter: vec4<f32>,
    screen_dim: vec4<f32>,
    flux_domain: vec4<f32>,
    land_bounds: vec4<f32>,
    land_meta: vec4<f32>,
    wf_levels: vec4<f32>,
};

struct FpmMaterialUniform {
    base_color: vec4<f32>, // linear RGB tint, w = metallic
    params: vec4<f32>,     // x = roughness, y = masked (0/1), z = is_rock (0/1), w = is_foliage (0/1)
    detail: vec4<f32>,     // x = alpha_cutoff, y = detail_normal_strength, z = triplanar_blend, w = has_orm_ao
};

@group(0) @binding(0) var<uniform> u: SceneUniform;
@group(0) @binding(1) var flux_state_tex: texture_2d<f32>;
@group(0) @binding(2) var flux_foam_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;

@group(1) @binding(0) var<uniform> mat: FpmMaterialUniform;
@group(1) @binding(1) var mat_samp: sampler;
@group(1) @binding(2) var albedo_tex: texture_2d<f32>;
@group(1) @binding(3) var normal_tex: texture_2d<f32>;
@group(1) @binding(4) var detail_normal_tex: texture_2d<f32>;
@group(1) @binding(5) var orm_tex: texture_2d<f32>;
@group(1) @binding(6) var world_rock_tex: texture_2d<f32>;

struct FpmVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) model_0: vec4<f32>,
    @location(5) model_1: vec4<f32>,
    @location(6) model_2: vec4<f32>,
    @location(7) model_3: vec4<f32>,
    @location(8) normal_0: vec4<f32>,  // xyz = normal col 0, w = inv_local_height
    @location(9) normal_1: vec4<f32>,  // xyz = normal col 1, w = scale_mag
    @location(10) normal_2: vec4<f32>, // xyz = normal col 2, w = phase
    @location(11) inst_tint: vec4<f32>,
};

struct FpmVertOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    @location(2) world_t: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) fpm_meta: vec4<f32>,      // x = b_sign, y = scale_mag, z = h_frac, w = phase
    @location(5) inst_tint: vec4<f32>,
};

fn safe_norm(v: vec3<f32>, fb: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(fb, v * inverseSqrt(l2), l2 > 1e-8);
}

fn eval_sky_simple(rd: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(rd.y, 0.0, 1.0);
    let zenith = vec3<f32>(0.11, 0.32, 0.72);
    let horizon = vec3<f32>(0.54, 0.74, 0.90);
    var sky = mix(horizon, zenith, pow(up, 0.55));
    let sun_dot = max(dot(rd, sun_dir), 0.0);
    sky += vec3<f32>(1.05, 0.94, 0.78) * (pow(sun_dot, 12.0) * 0.28 + pow(sun_dot, 96.0) * 0.55);
    return sky;
}

fn unpack_ue_n(s: vec4<f32>) -> vec3<f32> {
    let x = s.x * 2.0 - 1.0;
    let y = -(s.y * 2.0 - 1.0);
    let z = max(s.z * 2.0 - 1.0, 0.05);
    return safe_norm(vec3<f32>(x, y, z), vec3<f32>(0.0, 0.0, 1.0));
}

@vertex
fn vs_fpm(in: FpmVertIn) -> FpmVertOut {
    let model = mat4x4<f32>(in.model_0, in.model_1, in.model_2, in.model_3);
    let nmat = mat3x3<f32>(in.normal_0.xyz, in.normal_1.xyz, in.normal_2.xyz);
    var wp = (model * vec4<f32>(in.pos, 1.0)).xyz;
    let h_frac = clamp(in.pos.y * in.normal_0.w, 0.0, 1.0);
    if (mat.params.w > 0.5) {
        let t = u.eye_time.w;
        let phase = in.normal_2.w + wp.x * 0.35 + wp.z * 0.28;
        let gust = sin(t * 1.9 + phase) + 0.45 * sin(t * 4.3 + phase * 1.7);
        let amp = (0.045 + 0.035 * u.sun_surge.w) * clamp(in.normal_1.w, 0.6, 4.0) * h_frac * h_frac;
        wp.x += gust * amp;
        wp.z += gust * amp * 0.55;
    }
    let wn = safe_norm(nmat * in.normal, vec3<f32>(0.0, 1.0, 0.0));
    let wt_raw = (model * vec4<f32>(in.tangent.xyz, 0.0)).xyz;
    let wt = safe_norm(wt_raw - wn * dot(wn, wt_raw), vec3<f32>(1.0, 0.0, 0.0));
    return FpmVertOut(
        u.view_proj * vec4<f32>(wp, 1.0),
        wp,
        wn,
        wt,
        in.uv,
        vec4<f32>(in.tangent.w, in.normal_1.w, h_frac, in.normal_2.w),
        in.inst_tint,
    );
}

@fragment
fn fs_fpm(
    in: FpmVertOut,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    // Unconditional texture sampling in uniform control flow (required before alpha discard)
    let alb_s = textureSample(albedo_tex, mat_samp, in.uv);
    let n_uv = textureSample(normal_tex, mat_samp, in.uv);
    let orm_s = textureSample(orm_tex, mat_samp, in.uv);

    let geom_n0 = safe_norm(in.world_n, vec3<f32>(0.0, 1.0, 0.0));
    let geom_n = select(-geom_n0, geom_n0, front_facing || mat.params.w < 0.5);
    var tri_w = pow(abs(geom_n), vec3<f32>(4.5));
    tri_w /= max(tri_w.x + tri_w.y + tri_w.z, 1e-4);

    let det_sc = 0.42;
    let det_n_x = textureSample(detail_normal_tex, mat_samp, in.world_pos.zy * det_sc);
    let det_n_y = textureSample(detail_normal_tex, mat_samp, in.world_pos.xz * det_sc);
    let det_n_z = textureSample(detail_normal_tex, mat_samp, in.world_pos.xy * det_sc);

    let wr_x = textureSample(world_rock_tex, mat_samp, in.world_pos.zy * 0.24).rgb;
    let wr_y = textureSample(world_rock_tex, mat_samp, in.world_pos.xz * 0.24).rgb;
    let wr_z = textureSample(world_rock_tex, mat_samp, in.world_pos.xy * 0.24).rgb;
    let wr_micro_x = textureSample(world_rock_tex, mat_samp, in.world_pos.zy * 0.88 + vec2<f32>(0.3, 0.7)).rgb;
    let wr_micro_y = textureSample(world_rock_tex, mat_samp, in.world_pos.xz * 0.88 + vec2<f32>(0.3, 0.7)).rgb;
    let wr_micro_z = textureSample(world_rock_tex, mat_samp, in.world_pos.xy * 0.88 + vec2<f32>(0.3, 0.7)).rgb;

    let dom_uv_raw = (in.world_pos.xz - u.flux_domain.xy) / max(u.flux_domain.z, 1e-3);
    let in_dom = dom_uv_raw.x >= 0.0 && dom_uv_raw.x <= 1.0 && dom_uv_raw.y >= 0.0 && dom_uv_raw.y <= 1.0;
    let dom_uv = clamp(dom_uv_raw, vec2<f32>(0.004), vec2<f32>(0.996));
    let state = textureSample(flux_state_tex, lin_samp, dom_uv);
    let foam_s = textureSample(flux_foam_tex, lin_samp, dom_uv);

    if (mat.params.y > 0.5 && alb_s.a < mat.detail.x) {
        discard;
    }

    let sun_dir = safe_norm(u.sun_surge.xyz, vec3<f32>(0.4, 0.8, 0.4));
    let V = safe_norm(u.eye_time.xyz - in.world_pos, vec3<f32>(0.0, 1.0, 0.0));
    let preset_id = u32(u.preset_meta.x + 0.5);
    let t = u.eye_time.w;

    // Reconstruct orthonormal TBN basis in world space
    let T = safe_norm(in.world_t - geom_n * dot(geom_n, in.world_t), vec3<f32>(1.0, 0.0, 0.0));
    let B = safe_norm(cross(geom_n, T), vec3<f32>(0.0, 0.0, 1.0)) * in.fpm_meta.x;
    let tn = unpack_ue_n(n_uv);
    var N = safe_norm(T * tn.x + B * tn.y + geom_n * tn.z, geom_n);

    var albedo = alb_s.rgb * mat.base_color.rgb * in.inst_tint.rgb;
    var roughness = clamp(mat.params.x, 0.08, 0.98);
    let metallic = clamp(mat.base_color.a, 0.0, 1.0);
    let orm_ao = mix(1.0, clamp(orm_s.r * 1.15, 0.28, 1.0), mat.detail.w);

    if (mat.params.z > 0.5) {
        // Boulders: photoscan UV albedo + world-space triplanar detail rock & normal micro-fractures
        let wr_macro = wr_x * tri_w.x + wr_y * tri_w.y + wr_z * tri_w.z;
        let wr_micro = wr_micro_x * tri_w.x + wr_micro_y * tri_w.y + wr_micro_z * tri_w.z;
        let world_rock = mix(wr_macro, wr_micro, 0.52);

        let scale_mag = in.fpm_meta.y;
        let detail_w = clamp(mat.detail.z + (scale_mag - 1.2) * 0.09, 0.18, 0.52);
        // Preserve UV moss & warm rock patches while injecting crisp micro rock contrast
        let detail_mod = world_rock * vec3<f32>(2.15) + vec3<f32>(0.18);
        albedo = mix(albedo, albedo * detail_mod, detail_w);

        // Crevice cavity & upward-slope moss accent
        let cavity = clamp(det_n_x.a * tri_w.x + det_n_y.a * tri_w.y + det_n_z.a * tri_w.z, 0.2, 1.0);
        albedo *= mix(0.62, 1.08, cavity);

        let sx = select(-1.0, 1.0, geom_n.x >= 0.0);
        let sy = select(-1.0, 1.0, geom_n.y >= 0.0);
        let sz = select(-1.0, 1.0, geom_n.z >= 0.0);
        let dnx = unpack_ue_n(det_n_x);
        let dny = unpack_ue_n(det_n_y);
        let dnz = unpack_ue_n(det_n_z);
        let world_det_off = vec3<f32>(0.0, dnx.y, dnx.x * sx) * tri_w.x
            + vec3<f32>(dny.x, 0.0, dny.y * sy) * tri_w.y
            + vec3<f32>(dnz.x * sz, dnz.y, 0.0) * tri_w.z;
        N = safe_norm(N + world_det_off * mat.detail.y, N);
        roughness = clamp(mix(roughness, 0.55, 1.0 - alb_s.a) * mix(0.75, 1.10, cavity), 0.18, 0.96);
    }

    // Wetness & underwater caustics from FluidFluxGpu (live plunge pool & river shore interaction)
    let water_depth = select(0.0, max(state.g, 0.0), in_dom);
    let surface_y = state.r + water_depth;
    let height_above_water = in.world_pos.y - surface_y;
    let sim_wet = select(0.0, foam_s.g, in_dom) * (1.0 - smoothstep(0.0, 0.85, max(height_above_water, 0.0)));
    var wet_mask = sim_wet;
    if (preset_id == 0u && mat.params.w < 0.5) {
        let spray_d = length(vec2<f32>(in.world_pos.x - u.land_meta.w, in.world_pos.z - (u.land_meta.z + 6.5)));
        if (spray_d < 14.0 && in.world_pos.y < u.wf_levels.x + 1.0) {
            wet_mask = max(wet_mask, (1.0 - smoothstep(5.5, 14.0, spray_d)) * 0.88);
        }
    }
    if (mat.params.w < 0.5) {
        albedo *= mix(1.0, 0.42, wet_mask);
        roughness = mix(roughness, 0.12, wet_mask * 0.90);
    }

    var caustic = vec3<f32>(0.0);
    if (in_dom && water_depth > 0.02 && height_above_water < 0.0) {
        let sub_d = -height_above_water;
        let c0 = sin(in.world_pos.x * 3.1 + t * 2.2) * cos(in.world_pos.z * 2.7 - t * 1.8);
        let c1 = sin((in.world_pos.x + in.world_pos.z) * 4.2 - t * 2.6);
        let c_peak = pow(clamp(0.5 + 0.5 * (c0 * 0.6 + c1 * 0.4), 0.0, 1.0), 4.0);
        caustic = vec3<f32>(1.0, 0.96, 0.84) * (c_peak * exp(-0.32 * sub_d) * 0.65);
    }

    let ndotl = max(dot(N, sun_dir), 0.0);
    let ndotv = max(dot(N, V), 1e-4);
    let H = safe_norm(sun_dir + V, N);
    let ndoth = max(dot(N, H), 0.0);
    let sun_col = vec3<f32>(1.25, 1.15, 0.98);
    let sky_amb = vec3<f32>(0.22, 0.31, 0.42) * (0.56 + 0.44 * N.y);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndotv, 5.0);
    let spec_pow = mix(16.0, 220.0, 1.0 - roughness);
    let spec_gain = mix(0.14, 1.25, max(metallic, 1.0 - roughness));
    let spec = sun_col * pow(ndoth, spec_pow) * spec_gain * ndotl * fresnel;
    let env_spec = eval_sky_simple(reflect(-V, N), sun_dir) * fresnel * mix(0.08, 0.72, max(wet_mask, metallic));

    var diff = albedo * (1.0 - metallic * 0.85) * orm_ao * (sky_amb + sun_col * ndotl);

    // Lush translucent foliage wrap + backlit SSS (keep palm trunk u < 0.50 as natural brown bark!)
    if (mat.params.w > 0.5) {
        let is_palm_bark = mat.params.y > 0.5 && in.uv.x < 0.50;
        if (is_palm_bark) {
            diff = albedo * vec3<f32>(0.88, 0.74, 0.60) * (sky_amb + sun_col * ndotl);
            roughness = 0.88;
        } else {
            let rich_leaf = albedo * vec3<f32>(0.62, 0.74, 0.48);
            let wrap = clamp((dot(N, sun_dir) + 0.42) / 1.42, 0.0, 1.0);
            let back = pow(max(dot(-V, sun_dir), 0.0), 3.0);
            let sss = vec3<f32>(0.12, 0.24, 0.05) * (wrap * 0.36 + back * 0.52) * sun_col;
            diff = rich_leaf * (sky_amb + sun_col * wrap) + sss;
        }
    }

    var col = diff + caustic + spec + env_spec;

    let dist = length(u.eye_time.xyz - in.world_pos);
    let fog_t = 1.0 - exp(-0.0018 * max(dist - 18.0, 0.0));
    col = mix(col, vec3<f32>(0.50, 0.68, 0.84), clamp(fog_t, 0.0, 0.85));

    return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FpmVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    tangent: [f32; 4],
}

impl FpmVertex {
    const ATTRS: [VertexAttribute; 4] = [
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
        VertexAttribute {
            offset: 32,
            shader_location: 3,
            format: VertexFormat::Float32x4,
        },
    ];

    const LAYOUT: VertexBufferLayout<'static> = VertexBufferLayout {
        array_stride: std::mem::size_of::<FpmVertex>() as u64,
        step_mode: VertexStepMode::Vertex,
        attributes: &Self::ATTRS,
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FpmInstanceRaw {
    model_0: [f32; 4],
    model_1: [f32; 4],
    model_2: [f32; 4],
    model_3: [f32; 4],
    normal_0: [f32; 4],
    normal_1: [f32; 4],
    normal_2: [f32; 4],
    tint: [f32; 4],
}

impl FpmInstanceRaw {
    const ATTRS: [VertexAttribute; 8] = [
        VertexAttribute {
            offset: 0,
            shader_location: 4,
            format: VertexFormat::Float32x4,
        },
        VertexAttribute {
            offset: 16,
            shader_location: 5,
            format: VertexFormat::Float32x4,
        },
        VertexAttribute {
            offset: 32,
            shader_location: 6,
            format: VertexFormat::Float32x4,
        },
        VertexAttribute {
            offset: 48,
            shader_location: 7,
            format: VertexFormat::Float32x4,
        },
        VertexAttribute {
            offset: 64,
            shader_location: 8,
            format: VertexFormat::Float32x4,
        },
        VertexAttribute {
            offset: 80,
            shader_location: 9,
            format: VertexFormat::Float32x4,
        },
        VertexAttribute {
            offset: 96,
            shader_location: 10,
            format: VertexFormat::Float32x4,
        },
        VertexAttribute {
            offset: 112,
            shader_location: 11,
            format: VertexFormat::Float32x4,
        },
    ];

    const LAYOUT: VertexBufferLayout<'static> = VertexBufferLayout {
        array_stride: std::mem::size_of::<FpmInstanceRaw>() as u64,
        step_mode: VertexStepMode::Instance,
        attributes: &Self::ATTRS,
    };

    fn from_model(model: Mat4, inv_local_h: f32, tint: [f32; 4]) -> Self {
        let cols = model.to_cols_array_2d();
        let m3 = Mat3::from_mat4(model);
        let det = m3.determinant();
        let n3 = if det.abs() > 1e-8 {
            m3.inverse().transpose()
        } else {
            Mat3::IDENTITY
        };
        let scale_mag = (m3.x_axis.length() + m3.y_axis.length() + m3.z_axis.length()) / 3.0;
        let phase = (cols[3][0] * 0.73 + cols[3][2] * 1.19 + tint[3]).sin() * std::f32::consts::PI;
        Self {
            model_0: cols[0],
            model_1: cols[1],
            model_2: cols[2],
            model_3: cols[3],
            normal_0: [n3.x_axis.x, n3.x_axis.y, n3.x_axis.z, inv_local_h],
            normal_1: [n3.y_axis.x, n3.y_axis.y, n3.y_axis.z, scale_mag],
            normal_2: [n3.z_axis.x, n3.z_axis.y, n3.z_axis.z, phase],
            tint: [tint[0], tint[1], tint[2], 1.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FpmMaterialUniform {
    base_color: [f32; 4],
    params: [f32; 4],
    detail: [f32; 4],
}

#[derive(Debug)]
struct GpuUploadedTexture {
    _tex: Texture,
    view: TextureView,
}

fn upload_decoded_gpu_texture(
    device: &Device,
    queue: &Queue,
    label: &str,
    data: &DecodedGpuTextureData,
) -> GpuUploadedTexture {
    let format = if data.is_srgb {
        TextureFormat::Rgba8UnormSrgb
    } else {
        TextureFormat::Rgba8Unorm
    };
    let mip_level_count = data.mip_levels.len().max(1) as u32;
    let tex = device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: data.width.max(1),
            height: data.height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut mw = data.width.max(1);
    let mut mh = data.height.max(1);
    for (mip, bytes) in data.mip_levels.iter().enumerate() {
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &tex,
                mip_level: mip as u32,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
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
    let view = tex.create_view(&TextureViewDescriptor::default());
    GpuUploadedTexture { _tex: tex, view }
}

fn create_solid_1x1_texture(
    device: &Device,
    queue: &Queue,
    label: &str,
    rgba: [u8; 4],
    is_srgb: bool,
) -> GpuUploadedTexture {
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
        format: if is_srgb {
            TextureFormat::Rgba8UnormSrgb
        } else {
            TextureFormat::Rgba8Unorm
        },
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        &rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&TextureViewDescriptor::default());
    GpuUploadedTexture { _tex: tex, view }
}

fn load_scene_gpu_texture(
    device: &Device,
    queue: &Queue,
    cache: Option<&'static ExtractedSceneCache>,
    rel_path: &str,
    force_srgb: Option<bool>,
    is_normal: bool,
    dilate_uv_seams: bool,
    fallback: &GpuUploadedTexture,
) -> Option<Arc<GpuUploadedTexture>> {
    let c = cache?;
    let decoded = c.load_decoded_texture(rel_path, force_srgb, is_normal, dilate_uv_seams)?;
    let _ = fallback;
    Some(Arc::new(upload_decoded_gpu_texture(
        device, queue, rel_path, &decoded,
    )))
}

#[derive(Debug)]
struct FpmGpuSubmesh {
    material_id: u32,
    first_index: u32,
    index_count: u32,
}

#[derive(Debug)]
struct FpmGpuMesh {
    vb: Buffer,
    ib: Buffer,
    inv_local_h: f32,
    submeshes: Vec<FpmGpuSubmesh>,
}

#[derive(Debug)]
struct FpmGpuMaterial {
    _uniform_buf: Buffer,
    bg: BindGroup,
    two_sided: bool,
}

#[derive(Debug)]
struct FpmDrawBatch {
    mesh_id: u32,
    submesh_idx: usize,
    mat_id: u32,
    two_sided: bool,
    instance_range: std::ops::Range<u32>,
}

fn build_fpm_gpu_mesh(device: &Device, mesh_id: u32, mesh: &CookedPropMesh) -> FpmGpuMesh {
    let n = mesh.positions.len();
    let mut tan_acc = vec![Vec3::ZERO; n];
    let mut bit_acc = vec![Vec3::ZERO; n];
    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= n || i1 >= n || i2 >= n {
            continue;
        }
        let p0 = Vec3::from_array(mesh.positions[i0]);
        let p1 = Vec3::from_array(mesh.positions[i1]);
        let p2 = Vec3::from_array(mesh.positions[i2]);
        let uv0 = Vec2::from_array(mesh.uvs[i0]);
        let uv1 = Vec2::from_array(mesh.uvs[i1]);
        let uv2 = Vec2::from_array(mesh.uvs[i2]);
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let duv1 = uv1 - uv0;
        let duv2 = uv2 - uv0;
        let det = duv1.x * duv2.y - duv2.x * duv1.y;
        if det.abs() > 1e-8 {
            let inv_det = 1.0 / det;
            let t = (e1 * duv2.y - e2 * duv1.y) * inv_det;
            let b = (e2 * duv1.x - e1 * duv2.x) * inv_det;
            tan_acc[i0] += t;
            tan_acc[i1] += t;
            tan_acc[i2] += t;
            bit_acc[i0] += b;
            bit_acc[i1] += b;
            bit_acc[i2] += b;
        }
    }

    let mut verts = Vec::with_capacity(n);
    for i in 0..n {
        let norm = Vec3::from_array(mesh.normals[i])
            .try_normalize()
            .unwrap_or(Vec3::Y);
        let t_raw = tan_acc[i];
        let ortho = t_raw - norm * norm.dot(t_raw);
        let tangent = ortho.try_normalize().unwrap_or_else(|| {
            let up = if norm.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            norm.cross(up).normalize()
        });
        let w = if norm.cross(tangent).dot(bit_acc[i]) < 0.0 {
            -1.0
        } else {
            1.0
        };
        verts.push(FpmVertex {
            pos: mesh.positions[i],
            normal: norm.to_array(),
            uv: mesh.uvs[i],
            tangent: [tangent.x, tangent.y, tangent.z, w],
        });
    }

    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("FpmMesh_{mesh_id}_VB")),
        contents: bytemuck::cast_slice(&verts),
        usage: BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("FpmMesh_{mesh_id}_IB")),
        contents: bytemuck::cast_slice(&mesh.indices),
        usage: BufferUsages::INDEX,
    });
    let submeshes = if mesh.submeshes.is_empty() {
        vec![FpmGpuSubmesh {
            material_id: 0,
            first_index: 0,
            index_count: mesh.indices.len() as u32,
        }]
    } else {
        mesh.submeshes
            .iter()
            .filter_map(|sm| {
                if sm.index_range.end <= sm.index_range.start {
                    None
                } else {
                    Some(FpmGpuSubmesh {
                        material_id: sm.material_id,
                        first_index: sm.index_range.start as u32,
                        index_count: (sm.index_range.end - sm.index_range.start) as u32,
                    })
                }
            })
            .collect()
    };
    let inv_local_h = 1.0 / mesh.aabb_max[1].max(0.5);
    FpmGpuMesh {
        vb,
        ib,
        inv_local_h,
        submeshes,
    }
}

#[derive(Debug)]
struct TexturedFpmPropsPass {
    mat_bgl: BindGroupLayout,
    mat_samp: Sampler,
    opaque_pipe: RenderPipeline,
    foliage_pipe: RenderPipeline,
    fallback_white: Arc<GpuUploadedTexture>,
    fallback_normal: Arc<GpuUploadedTexture>,
    fallback_orm: Arc<GpuUploadedTexture>,
    tex_cache: HashMap<String, Arc<GpuUploadedTexture>>,
    meshes: HashMap<u32, FpmGpuMesh>,
    materials: HashMap<u32, FpmGpuMaterial>,
    static_meshes: Vec<PlacedStaticMesh>,
    instance_buf: Buffer,
    instance_cap: usize,
    draw_batches: Vec<FpmDrawBatch>,
}

impl TexturedFpmPropsPass {
    fn new(
        device: &Device,
        queue: &Queue,
        scene_bgl: &BindGroupLayout,
        hdr_format: TextureFormat,
        depth_format: TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("FluidFlux Textured .fpm WGSL"),
            source: ShaderSource::Wgsl(TEXTURED_FPM_WGSL.into()),
        });
        let tex_entry = |binding: u32| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: true },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mat_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("FpmMaterial BGL"),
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
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                tex_entry(5),
                tex_entry(6),
            ],
        });
        let pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("TexturedFpm PL"),
            bind_group_layouts: &[Some(scene_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });
        let make_pipe = |cull: Option<Face>, label: &'static str| {
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: VertexState {
                    module: &shader,
                    entry_point: Some("vs_fpm"),
                    buffers: &[Some(FpmVertex::LAYOUT), Some(FpmInstanceRaw::LAYOUT)],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_fpm"),
                    targets: &[Some(ColorTargetState {
                        format: hdr_format,
                        blend: None,
                        write_mask: ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: PrimitiveState {
                    topology: PrimitiveTopology::TriangleList,
                    front_face: FrontFace::Ccw,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(CompareFunction::Less),
                    stencil: StencilState::default(),
                    bias: DepthBiasState::default(),
                }),
                multisample: MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let opaque_pipe = make_pipe(Some(Face::Back), "TexturedFpm Opaque Pipeline");
        let foliage_pipe = make_pipe(None, "TexturedFpm TwoSided Foliage Pipeline");
        let mat_samp = device.create_sampler(&SamplerDescriptor {
            label: Some("FpmMaterial Repeat Sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });
        let fallback_white = Arc::new(create_solid_1x1_texture(
            device,
            queue,
            "Fpm Fallback White",
            [255, 255, 255, 255],
            true,
        ));
        let fallback_normal = Arc::new(create_solid_1x1_texture(
            device,
            queue,
            "Fpm Fallback Normal",
            [128, 128, 255, 255],
            false,
        ));
        let fallback_orm = Arc::new(create_solid_1x1_texture(
            device,
            queue,
            "Fpm Fallback ORM",
            [255, 160, 0, 255],
            false,
        ));
        let initial_cap = 256;
        let instance_buf = device.create_buffer(&BufferDescriptor {
            label: Some("TexturedFpm Instance Buffer"),
            size: (initial_cap * std::mem::size_of::<FpmInstanceRaw>()) as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            mat_bgl,
            mat_samp,
            opaque_pipe,
            foliage_pipe,
            fallback_white,
            fallback_normal,
            fallback_orm,
            tex_cache: HashMap::new(),
            meshes: HashMap::new(),
            materials: HashMap::new(),
            static_meshes: Vec::new(),
            instance_buf,
            instance_cap: initial_cap,
            draw_batches: Vec::new(),
        }
    }

    fn set_static_meshes(&mut self, meshes: Vec<PlacedStaticMesh>) {
        self.static_meshes = meshes
            .into_iter()
            .filter(|m| m.mesh_id < 1_000_000)
            .collect();
    }

    fn get_or_upload_tex(
        &mut self,
        device: &Device,
        queue: &Queue,
        cache: Option<&'static ExtractedSceneCache>,
        rel_path: &str,
        force_srgb: Option<bool>,
        is_normal: bool,
        dilate_uv_seams: bool,
        fallback: &Arc<GpuUploadedTexture>,
    ) -> Arc<GpuUploadedTexture> {
        let key = format!("{rel_path}|{}", u8::from(dilate_uv_seams));
        if let Some(t) = self.tex_cache.get(&key) {
            return t.clone();
        }
        let uploaded = load_scene_gpu_texture(
            device,
            queue,
            cache,
            rel_path,
            force_srgb,
            is_normal,
            dilate_uv_seams,
            fallback,
        )
        .unwrap_or_else(|| fallback.clone());
        self.tex_cache.insert(key, uploaded.clone());
        uploaded
    }

    fn ensure_mesh(
        &mut self,
        device: &Device,
        cache: &'static ExtractedSceneCache,
        mesh_id: u32,
    ) -> bool {
        if self.meshes.contains_key(&mesh_id) {
            return true;
        }
        let Some(cooked) = cache.exact_mesh_cached(mesh_id) else {
            return false;
        };
        let gpu = build_fpm_gpu_mesh(device, mesh_id, &cooked);
        self.meshes.insert(mesh_id, gpu);
        true
    }

    fn ensure_material(
        &mut self,
        device: &Device,
        queue: &Queue,
        cache: Option<&'static ExtractedSceneCache>,
        mat_id: u32,
    ) {
        if self.materials.contains_key(&mat_id) {
            return;
        }
        let entry = cache.and_then(|c| c.material_entry(mat_id));
        let alb_path = entry.and_then(|m| m.albedo_tex.as_deref());
        let nrm_path = entry.and_then(|m| m.normal_tex.as_deref());
        let orm_path = entry.and_then(|m| m.orm_tex.as_deref());
        let det_nrm_path = entry
            .and_then(|m| m.textures.get("DetailNormal").map(String::as_str))
            .or(if matches!(mat_id, 131 | 135 | 139 | 143) {
                Some("textures/84_T_CliffRock_03_N.png")
            } else {
                None
            });

        let is_rock = matches!(mat_id, 131 | 135 | 139 | 143 | 78);
        let is_foliage = matches!(mat_id, 97 | 98 | 100 | 112 | 114);
        let mut two_sided = entry.is_some_and(|m| m.two_sided) || is_foliage;
        let mut masked = entry.is_some_and(|m| m.masked);
        let mut metallic = entry.map_or(0.0, |m| m.metallic);
        let mut roughness = entry.map_or(0.75, |m| m.roughness.clamp(0.10, 0.96));

        let base_rgb: [f32; 3] = match mat_id {
            131 => {
                roughness = 0.84;
                [0.88, 0.78, 0.74]
            }
            135 => {
                roughness = 0.86;
                [0.82, 0.82, 0.84]
            }
            139 => {
                roughness = 0.82;
                [0.86, 0.88, 0.85]
            }
            39 => {
                roughness = 0.74;
                [0.92, 0.88, 0.84]
            }
            97 => {
                masked = true;
                two_sided = true;
                roughness = 0.52;
                [0.96, 0.80, 0.68]
            }
            98 | 100 => {
                masked = true;
                two_sided = true;
                roughness = 0.62;
                [1.0, 1.0, 1.0]
            }
            112 | 114 => {
                masked = false;
                two_sided = true;
                roughness = 0.58;
                [0.68, 0.80, 0.56]
            }
            25 => {
                metallic = 1.0;
                roughness = 0.28;
                [0.80, 0.80, 0.80]
            }
            26 => {
                metallic = 0.12;
                roughness = 0.34;
                [0.52, 0.36, 0.085]
            }
            27 => {
                metallic = 0.04;
                roughness = 0.22;
                [0.62, 0.64, 0.68]
            }
            28 => {
                metallic = 0.0;
                roughness = 0.42;
                [1.0, 1.0, 1.0]
            }
            78 | 79 => {
                roughness = 0.84;
                [0.62, 0.54, 0.42]
            }
            _ => {
                let raw = entry.map_or([0.65, 0.65, 0.65, 1.0], |m| m.base_color);
                let mx = raw[0].max(raw[1]).max(raw[2]);
                if alb_path.is_some() && mx <= 0.55 && mx > 0.05 {
                    [raw[0] * 1.85, raw[1] * 1.85, raw[2] * 1.85]
                } else {
                    [raw[0], raw[1], raw[2]]
                }
            }
        };

        let albedo_gpu = if let Some(p) = alb_path {
            let dilate = p.contains("_D_CC_R");
            self.get_or_upload_tex(
                device,
                queue,
                cache,
                p,
                Some(true),
                false,
                dilate,
                &self.fallback_white.clone(),
            )
        } else {
            self.fallback_white.clone()
        };
        let normal_gpu = if let Some(p) = nrm_path {
            self.get_or_upload_tex(
                device,
                queue,
                cache,
                p,
                Some(false),
                true,
                false,
                &self.fallback_normal.clone(),
            )
        } else {
            self.fallback_normal.clone()
        };
        let detail_gpu = if let Some(p) = det_nrm_path {
            self.get_or_upload_tex(
                device,
                queue,
                cache,
                p,
                Some(false),
                true,
                false,
                &self.fallback_normal.clone(),
            )
        } else {
            self.fallback_normal.clone()
        };
        let orm_gpu = if let Some(p) = orm_path {
            self.get_or_upload_tex(
                device,
                queue,
                cache,
                p,
                Some(false),
                false,
                false,
                &self.fallback_orm.clone(),
            )
        } else {
            self.fallback_orm.clone()
        };
        let world_rock_gpu = if is_rock {
            self.get_or_upload_tex(
                device,
                queue,
                cache,
                "textures/83_T_CliffRockTile_03_D.png",
                Some(true),
                false,
                false,
                &self.fallback_white.clone(),
            )
        } else {
            self.fallback_white.clone()
        };

        let uniform = FpmMaterialUniform {
            base_color: [base_rgb[0], base_rgb[1], base_rgb[2], metallic],
            params: [
                roughness,
                if masked { 1.0 } else { 0.0 },
                if is_rock { 1.0 } else { 0.0 },
                if is_foliage { 1.0 } else { 0.0 },
            ],
            detail: [
                0.36,
                if is_rock { 0.78 } else { 0.0 },
                if is_rock { 0.24 } else { 0.0 },
                if orm_path.is_some() { 1.0 } else { 0.0 },
            ],
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("FpmMat_{mat_id}_UBO")),
            contents: bytemuck::bytes_of(&uniform),
            usage: BufferUsages::UNIFORM,
        });
        let bg = device.create_bind_group(&BindGroupDescriptor {
            label: Some(&format!("FpmMat_{mat_id}_BG")),
            layout: &self.mat_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(&self.mat_samp),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(&albedo_gpu.view),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(&normal_gpu.view),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::TextureView(&detail_gpu.view),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::TextureView(&orm_gpu.view),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: BindingResource::TextureView(&world_rock_gpu.view),
                },
            ],
        });
        self.materials.insert(
            mat_id,
            FpmGpuMaterial {
                _uniform_buf: uniform_buf,
                bg,
                two_sided,
            },
        );
    }

    fn upload_and_draw<'a>(
        &'a mut self,
        device: &Device,
        queue: &Queue,
        rp: &mut wgpu::RenderPass<'a>,
        scene_bg: &'a BindGroup,
        dynamic_meshes: &[PlacedStaticMesh],
    ) {
        let Some(cache) = ExtractedSceneCache::get() else {
            return;
        };
        if self.static_meshes.is_empty() && dynamic_meshes.is_empty() {
            return;
        }

        // Collect (two_sided, mat_id, mesh_id, submesh_idx, instance_raw) tuples
        let mut records: Vec<(bool, u32, u32, usize, FpmInstanceRaw)> =
            Vec::with_capacity(self.static_meshes.len() * 2 + dynamic_meshes.len() * 5);

        let static_len = self.static_meshes.len();
        let total = static_len + dynamic_meshes.len();
        for idx in 0..total {
            let (mesh_id, model, material_override, tint) = if idx < static_len {
                let p = &self.static_meshes[idx];
                (p.mesh_id, p.model, p.material_override, p.tint)
            } else {
                let p = &dynamic_meshes[idx - static_len];
                (p.mesh_id, p.model, p.material_override, p.tint)
            };
            if mesh_id >= 1_000_000 || !self.ensure_mesh(device, cache, mesh_id) {
                continue;
            }
            let (inv_h, sub_ids): (f32, Vec<u32>) = {
                let gm = &self.meshes[&mesh_id];
                (
                    gm.inv_local_h,
                    gm.submeshes.iter().map(|s| s.material_id).collect(),
                )
            };
            let inst = FpmInstanceRaw::from_model(model, inv_h, tint);
            let sub_count = sub_ids.len();
            for (sub_idx, default_mat) in sub_ids.into_iter().enumerate() {
                // Skip M_FluxSurfaceInvisible (593, section 5 on SM_Boat)
                if default_mat == 593 {
                    continue;
                }
                let mat_id = if sub_count <= 1 {
                    material_override.filter(|&m| m > 0).unwrap_or(default_mat)
                } else {
                    default_mat
                };
                if mat_id == 593 || matches!(mat_id, 260 | 261 | 262 | 400) {
                    continue;
                }
                self.ensure_material(device, queue, Some(cache), mat_id);
                let two_sided = self.materials.get(&mat_id).is_some_and(|m| m.two_sided);
                records.push((two_sided, mat_id, mesh_id, sub_idx, inst));
            }
        }

        if records.is_empty() {
            return;
        }
        records.sort_unstable_by_key(|r| (r.0, r.1, r.2, r.3));

        let mut instances = Vec::with_capacity(records.len());
        self.draw_batches.clear();
        let mut i = 0;
        while i < records.len() {
            let (two_sided, mat_id, mesh_id, sub_idx, _) = records[i];
            let start = instances.len() as u32;
            while i < records.len()
                && records[i].0 == two_sided
                && records[i].1 == mat_id
                && records[i].2 == mesh_id
                && records[i].3 == sub_idx
            {
                instances.push(records[i].4);
                i += 1;
            }
            let end = instances.len() as u32;
            self.draw_batches.push(FpmDrawBatch {
                mesh_id,
                submesh_idx: sub_idx,
                mat_id,
                two_sided,
                instance_range: start..end,
            });
        }

        if instances.len() > self.instance_cap {
            self.instance_cap = instances.len().next_power_of_two();
            self.instance_buf = device.create_buffer(&BufferDescriptor {
                label: Some("TexturedFpm Instance Buffer"),
                size: (self.instance_cap * std::mem::size_of::<FpmInstanceRaw>()) as u64,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&instances));

        let mut cur_two_sided: Option<bool> = None;
        for batch in &self.draw_batches {
            if cur_two_sided != Some(batch.two_sided) {
                if batch.two_sided {
                    rp.set_pipeline(&self.foliage_pipe);
                } else {
                    rp.set_pipeline(&self.opaque_pipe);
                }
                rp.set_bind_group(0, scene_bg, &[]);
                cur_two_sided = Some(batch.two_sided);
            }
            let Some(gm) = self.meshes.get(&batch.mesh_id) else {
                continue;
            };
            let Some(sm) = gm.submeshes.get(batch.submesh_idx) else {
                continue;
            };
            let Some(mat) = self.materials.get(&batch.mat_id) else {
                continue;
            };
            rp.set_bind_group(1, &mat.bg, &[]);
            rp.set_vertex_buffer(0, gm.vb.slice(..));
            rp.set_vertex_buffer(1, self.instance_buf.slice(..));
            rp.set_index_buffer(gm.ib.slice(..), IndexFormat::Uint32);
            rp.draw_indexed(
                sm.first_index..(sm.first_index + sm.index_count),
                0,
                batch.instance_range.clone(),
            );
        }
    }
}

#[derive(Debug)]
struct FluidFluxSandboxRenderer {
    preset: FluidFluxPreset,
    active_world: ActivePresetWorld,
    elapsed_s: f32,
    flood_pulse: FloodPulseState,
    last_splash_pos: Option<[f32; 3]>,
    last_splash_timer: f32,

    // Real GPU physics/render engines from foreplay-render & foreplay-player
    fluid_flux: FluidFluxGpu,
    flux_parity: usize,
    fluid_particles: FluidParticlesGpu,
    ifft_ocean: IfftOceanGpu,
    world_props: FernbankWorldPropsPass,
    fpm_props: TexturedFpmPropsPass,
    loaded_fpm_count: usize,
    grade_pass: AgxHdrGradePass,

    // Flux blit -> Rgba16Float textures + GPU telemetry
    blit_pipe: ComputePipeline,
    telemetry_pipe: ComputePipeline,
    blit_bgl: BindGroupLayout,
    blit_bgs: [BindGroup; 2],
    _flux_state_tex: Texture,
    flux_state_view: TextureView,
    _flux_foam_tex: Texture,
    flux_foam_view: TextureView,
    _landscape_tex: Texture,
    landscape_view: TextureView,
    telemetry_buf: Buffer,

    // Scene pipelines & geometry
    scene_uniform_buf: Buffer,
    scene_bgl: BindGroupLayout,
    _domain_textures: Vec<GpuUploadedTexture>,
    _domain_tex_samp: Sampler,
    domain_tex_bg: BindGroup,
    lin_sampler: Sampler,
    repeat_sampler: Sampler,
    sky_pipe: RenderPipeline,
    terrain_pipe: RenderPipeline,
    water_pipe_flat: RenderPipeline,
    water_pipe_coast: RenderPipeline,
    terrain_vb: Buffer,
    terrain_ib: Buffer,
    terrain_index_count: u32,
    water_vb: Buffer,
    water_ib: Buffer,
    water_index_count: u32,
    targets: RenderTargets,

    // Non-blocking GPU telemetry + timestamp ring buffer
    ring_slots: Vec<TelemetryRingSlot>,
    ring_cursor: usize,
    timestamp_query: Option<(QuerySet, Buffer, f32)>,
    live_stats: LiveStats,
    pending_impulses: VecDeque<GpuFluxImpulse>,
}

impl FluidFluxSandboxRenderer {
    fn build_domain_textures(
        device: &Device,
        queue: &Queue,
    ) -> (BindGroupLayout, Sampler, BindGroup, Vec<GpuUploadedTexture>) {
        let tex_entry = |binding: u32| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: true },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("FluidFlux Domain Texture BGL"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                tex_entry(5),
                tex_entry(6),
                tex_entry(7),
                tex_entry(8),
                tex_entry(9),
                tex_entry(10),
            ],
        });
        let samp = device.create_sampler(&SamplerDescriptor {
            label: Some("FluidFlux Domain Texture Sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });
        let cache = ExtractedSceneCache::get();
        let load_or = |path: &str, srgb: bool, normal: bool, fb: [u8; 4]| -> GpuUploadedTexture {
            if let Some(decoded) =
                cache.and_then(|c| c.load_decoded_texture(path, Some(srgb), normal, false))
            {
                upload_decoded_gpu_texture(device, queue, path, &decoded)
            } else {
                create_solid_1x1_texture(device, queue, path, fb, srgb)
            }
        };
        let textures = vec![
            load_or(
                "textures/83_T_CliffRockTile_03_D.png",
                true,
                false,
                [110, 112, 116, 255],
            ),
            load_or(
                "textures/84_T_CliffRock_03_N.png",
                false,
                true,
                [128, 128, 255, 200],
            ),
            load_or(
                "textures/73_T_GroundGrass_D.png",
                true,
                false,
                [56, 90, 40, 255],
            ),
            load_or(
                "textures/74_T_GroundGrass_N.png",
                false,
                true,
                [128, 128, 255, 255],
            ),
            load_or(
                "textures/90_T_Sand_NAC.png",
                false,
                false,
                [128, 128, 220, 255],
            ),
            load_or(
                "textures/88_T_Detail_N_01.png",
                false,
                true,
                [128, 128, 255, 255],
            ),
            load_or(
                "textures/152_T_WaveFoam_N.png",
                false,
                true,
                [128, 128, 255, 255],
            ),
            load_or(
                "textures/597_T_DetailWaveTexture_01.png",
                false,
                false,
                [128, 128, 255, 128],
            ),
            load_or(
                "textures/601_T_Seafoam_03_NSH.png",
                false,
                false,
                [128, 128, 100, 128],
            ),
            load_or(
                "textures/605_T_Turbulence.png",
                false,
                false,
                [128, 128, 128, 255],
            ),
        ];
        let bg = device.create_bind_group(&BindGroupDescriptor {
            label: Some("FluidFlux Domain Texture BG"),
            layout: &bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Sampler(&samp),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&textures[0].view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(&textures[1].view),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(&textures[2].view),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::TextureView(&textures[3].view),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::TextureView(&textures[4].view),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: BindingResource::TextureView(&textures[5].view),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: BindingResource::TextureView(&textures[6].view),
                },
                BindGroupEntry {
                    binding: 8,
                    resource: BindingResource::TextureView(&textures[7].view),
                },
                BindGroupEntry {
                    binding: 9,
                    resource: BindingResource::TextureView(&textures[8].view),
                },
                BindGroupEntry {
                    binding: 10,
                    resource: BindingResource::TextureView(&textures[9].view),
                },
            ],
        });
        (bgl, samp, bg, textures)
    }

    fn build_landscape_texture(
        device: &Device,
        queue: &Queue,
        world: &ActivePresetWorld,
    ) -> (Texture, TextureView) {
        let w = world.land_tex_w.max(2);
        let h = world.land_tex_h.max(2);
        let tex = device.create_texture(&TextureDescriptor {
            label: Some("FluidFlux Landscape R32Float"),
            size: Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R32Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let data = world.build_landscape_tex_data();
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            bytemuck::cast_slice(&data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&Default::default());
        (tex, view)
    }

    fn build_terrain_and_water_buffers(
        device: &Device,
        world: &ActivePresetWorld,
    ) -> (Buffer, Buffer, u32, Buffer, Buffer, u32) {
        let (t_verts, t_idx) = build_terrain_grid_mesh(world);
        let terrain_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("FluidFlux Terrain VB"),
            contents: bytemuck::cast_slice(&t_verts),
            usage: BufferUsages::VERTEX,
        });
        let terrain_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("FluidFlux Terrain IB"),
            contents: bytemuck::cast_slice(&t_idx),
            usage: BufferUsages::INDEX,
        });
        let (w_verts, w_idx) = build_water_grid_mesh(world);
        let water_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("FluidFlux Water VB"),
            contents: bytemuck::cast_slice(&w_verts),
            usage: BufferUsages::VERTEX,
        });
        let water_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("FluidFlux Water IB"),
            contents: bytemuck::cast_slice(&w_idx),
            usage: BufferUsages::INDEX,
        });
        (
            terrain_vb,
            terrain_ib,
            t_idx.len() as u32,
            water_vb,
            water_ib,
            w_idx.len() as u32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn make_blit_bgs(
        device: &Device,
        queue: &Queue,
        blit_bgl: &BindGroupLayout,
        fluid_flux: &mut FluidFluxGpu,
        init_cells: &[GpuFluxCell],
        flux_state_view: &TextureView,
        flux_foam_view: &TextureView,
        telemetry_buf: &Buffer,
    ) -> [BindGroup; 2] {
        let make_one = |buf: &Buffer| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("FluidFlux Blit BG"),
                layout: blit_bgl,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::TextureView(flux_state_view),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::TextureView(flux_foam_view),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: telemetry_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let bg0 = make_one(fluid_flux.active_cell_buffer());
        fluid_flux.step_gpu(device, queue, 1.0 / 120.0);
        let bg1 = make_one(fluid_flux.active_cell_buffer());
        // Step once more so even parity returns active_cell_buffer to index 0 matching bg0
        fluid_flux.step_gpu(device, queue, 1.0 / 120.0);
        fluid_flux.upload_cells(queue, init_cells);
        [bg0, bg1]
    }

    fn new(
        device: &Device,
        queue: &Queue,
        surface_format: TextureFormat,
        width: u32,
        height: u32,
        initial_preset: FluidFluxPreset,
    ) -> Result<Self, String> {
        let guard = device.push_error_scope(ErrorFilter::Validation);
        let active_world = ActivePresetWorld::from_preset(initial_preset);

        // 1. Core FluidFluxGpu (128x128 SWE), FluidParticlesGpu (24,576), IfftOceanGpu (3-cascade)
        let init_cells = active_world.build_initial_cells();
        let mut fluid_flux =
            FluidFluxGpu::new(device, active_world.flux_config(), Some(&init_cells))
                .with_physics_params(initial_preset.physics_params());

        let init_emitters = active_world.emitters(0.0, [0.0, 0.1, 0.0], [0.0, 0.0], false);
        let mut fluid_particles =
            FluidParticlesGpu::new(device, active_world.particle_config(), &init_emitters)
                .with_niagara_params(FluidParticlesNiagaraParams {
                    mist_max_radius_m: 0.90,
                })
                .with_render_pipeline(device, HDR_FORMAT, DEPTH_FORMAT);

        let ifft_cfg = IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            wind_speed_mps: 11.5,
            wind_dir_rad: -1.35,
            choppiness: 0.92,
            foam_threshold: 0.62,
            depth_m: 42.0,
            cascades: IfftCascadeParams::default_three_cascades(),
            ..IfftOceanConfig::default()
        };
        let ifft_ocean = IfftOceanGpu::new(device, queue, ifft_cfg);
        ifft_ocean.step_gpu(device, queue, 0.0, FIXED_SIM_DT);

        // 2. FernbankWorldPropsPass + extracted 38/38 FluidFlux .fpm scene props (or curated 5-mesh fallback)
        let mut world_props = FernbankWorldPropsPass::new(device, HDR_FORMAT, DEPTH_FORMAT)?;
        let loaded_fpm_count = if let Some(cache) = ExtractedSceneCache::get() {
            active_world.populate_static_props(&mut world_props, true);
            cache.catalog_mesh_ids().len()
        } else if let Some(dir) = discover_fluid_flux_meshes_dir() {
            world_props.load_cooked_props_from_dir(device, &dir)
        } else {
            0
        };

        let grade_pass = AgxHdrGradePass::new(device, surface_format)?;

        // 3. Flux blit & telemetry compute pipelines
        let blit_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("FluidFlux Surface Blit WGSL"),
            source: ShaderSource::Wgsl(FLUX_SURFACE_BLIT_WGSL.into()),
        });
        let tex_extent = Extent3d {
            width: FLUX_DIM,
            height: FLUX_DIM,
            depth_or_array_layers: 1,
        };
        let flux_state_tex = device.create_texture(&TextureDescriptor {
            label: Some("FluidFlux State Rgba16Float"),
            size: tex_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let flux_state_view = flux_state_tex.create_view(&Default::default());
        let flux_foam_tex = device.create_texture(&TextureDescriptor {
            label: Some("FluidFlux Foam/Wet Rgba16Float"),
            size: tex_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let flux_foam_view = flux_foam_tex.create_view(&Default::default());

        let telemetry_buf = device.create_buffer(&BufferDescriptor {
            label: Some("FluidFlux Telemetry Buf"),
            size: std::mem::size_of::<FluxTelemetryRaw>() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let blit_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("FluidFlux Blit BGL"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: TextureFormat::Rgba16Float,
                        view_dimension: TextureViewDimension::D2,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: TextureFormat::Rgba16Float,
                        view_dimension: TextureViewDimension::D2,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let blit_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("FluidFlux Blit PL"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });
        let blit_pipe = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("cs_flux_surface_blit"),
            layout: Some(&blit_pl),
            module: &blit_shader,
            entry_point: Some("cs_flux_surface_blit"),
            compilation_options: Default::default(),
            cache: None,
        });
        let telemetry_pipe = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("cs_flux_telemetry"),
            layout: Some(&blit_pl),
            module: &blit_shader,
            entry_point: Some("cs_flux_telemetry"),
            compilation_options: Default::default(),
            cache: None,
        });

        let blit_bgs = Self::make_blit_bgs(
            device,
            queue,
            &blit_bgl,
            &mut fluid_flux,
            &init_cells,
            &flux_state_view,
            &flux_foam_view,
            &telemetry_buf,
        );

        // 4. Scene pipelines (Sky, Terrain, Water)
        let scene_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("FluidFlux Scene WGSL"),
            source: ShaderSource::Wgsl(FLUID_DOMAIN_SCENE_WGSL.into()),
        });

        let scene_uniform_buf = device.create_buffer(&BufferDescriptor {
            label: Some("FluidFlux Scene Uniform"),
            size: std::mem::size_of::<SceneUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lin_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("FluidFlux Clamp Linear"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });
        let repeat_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("FluidFlux IFFT Repeat"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });

        let tex2d_entry = |binding: u32| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::VERTEX_FRAGMENT,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: true },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let tex_arr_entry = |binding: u32| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::VERTEX_FRAGMENT,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: true },
                view_dimension: TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        };
        let samp_entry = |binding: u32| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::VERTEX_FRAGMENT,
            ty: BindingType::Sampler(SamplerBindingType::Filtering),
            count: None,
        };

        let scene_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("FluidFlux Scene BGL"),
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
                tex2d_entry(1),
                tex2d_entry(2),
                samp_entry(3),
                tex_arr_entry(4),
                tex_arr_entry(5),
                samp_entry(6),
                tex2d_entry(7),
                BindGroupLayoutEntry {
                    binding: 8,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: false },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let scene_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("FluidFlux Scene PL"),
            bind_group_layouts: &[Some(&scene_bgl)],
            immediate_size: 0,
        });
        let (domain_tex_bgl, domain_tex_samp, domain_tex_bg, domain_textures) =
            Self::build_domain_textures(device, queue);
        let scene_textured_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("FluidFlux Scene Textured PL"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&domain_tex_bgl)],
            immediate_size: 0,
        });
        let mut fpm_props =
            TexturedFpmPropsPass::new(device, queue, &scene_bgl, HDR_FORMAT, DEPTH_FORMAT);
        fpm_props.set_static_meshes(active_world.static_meshes.clone());

        let sky_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("FluidFlux Sky Pipeline"),
            layout: Some(&scene_pl),
            vertex: VertexState {
                module: &scene_shader,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &scene_shader,
                entry_point: Some("fs_sky"),
                targets: &[Some(ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let terrain_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("FluidFlux Terrain Pipeline"),
            layout: Some(&scene_textured_pl),
            vertex: VertexState {
                module: &scene_shader,
                entry_point: Some("vs_terrain"),
                buffers: &[Some(GridVertex::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &scene_shader,
                entry_point: Some("fs_terrain"),
                targets: &[Some(ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                front_face: FrontFace::Ccw,
                cull_mode: Some(Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Less),
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let make_water_pipe = |cull: Option<Face>, label: &'static str| {
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&scene_textured_pl),
                vertex: VertexState {
                    module: &scene_shader,
                    entry_point: Some("vs_water"),
                    buffers: &[Some(GridVertex::LAYOUT)],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &scene_shader,
                    entry_point: Some("fs_water"),
                    targets: &[Some(ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(BlendState::ALPHA_BLENDING),
                        write_mask: ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: PrimitiveState {
                    topology: PrimitiveTopology::TriangleList,
                    front_face: FrontFace::Ccw,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(CompareFunction::LessEqual),
                    stencil: StencilState::default(),
                    bias: DepthBiasState::default(),
                }),
                multisample: MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let water_pipe_flat = make_water_pipe(None, "FluidFlux Water Pipeline");
        let water_pipe_coast = make_water_pipe(None, "FluidFlux Coast Water Pipeline");

        // 5. Real .fpl Landscape Texture + Terrain & Water Meshes
        let (_landscape_tex, landscape_view) =
            Self::build_landscape_texture(device, queue, &active_world);
        let (terrain_vb, terrain_ib, terrain_index_count, water_vb, water_ib, water_index_count) =
            Self::build_terrain_and_water_buffers(device, &active_world);

        let targets = Self::create_targets(
            device,
            width,
            height,
            &scene_bgl,
            &scene_uniform_buf,
            &flux_state_view,
            &flux_foam_view,
            &lin_sampler,
            ifft_ocean.displacement_view(),
            ifft_ocean.normal_foam_view(),
            &repeat_sampler,
            &landscape_view,
        );

        let features = device.features();
        let timestamp_query = if features.contains(Features::TIMESTAMP_QUERY)
            && features.contains(Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
        {
            let qs = device.create_query_set(&QuerySetDescriptor {
                label: Some("FluidFlux GPU Timestamp QuerySet"),
                ty: QueryType::Timestamp,
                count: 2,
            });
            let resolve = device.create_buffer(&BufferDescriptor {
                label: Some("FluidFlux Timestamp Resolve"),
                size: 16,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            Some((qs, resolve, queue.get_timestamp_period()))
        } else {
            None
        };

        let slot_size = (std::mem::size_of::<TelemetrySnapshot>() + 16) as u64;
        let ring_slots = (0..3)
            .map(|_| TelemetryRingSlot {
                staging: device.create_buffer(&BufferDescriptor {
                    label: Some("FluidFlux Telemetry Ring Staging"),
                    size: slot_size,
                    usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                pending: false,
                has_gpu_ts: false,
            })
            .collect();

        // Warm-up 150 particle steps (~5.0 s = >2 full waterfall cycles) for steady-state flow
        fluid_particles.step_substeps(device, queue, 1.0 / 30.0, 150);

        if let Some(err) = pollster::block_on(guard.pop()) {
            return Err(err.to_string());
        }

        let mut renderer = Self {
            preset: initial_preset,
            active_world,
            elapsed_s: 0.0,
            flood_pulse: FloodPulseState::default(),
            last_splash_pos: None,
            last_splash_timer: 0.0,
            fluid_flux,
            flux_parity: 0,
            fluid_particles,
            ifft_ocean,
            world_props,
            fpm_props,
            loaded_fpm_count,
            grade_pass,
            blit_pipe,
            telemetry_pipe,
            blit_bgl,
            blit_bgs,
            _flux_state_tex: flux_state_tex,
            flux_state_view,
            _flux_foam_tex: flux_foam_tex,
            flux_foam_view,
            _landscape_tex,
            landscape_view,
            telemetry_buf,
            scene_uniform_buf,
            scene_bgl,
            _domain_textures: domain_textures,
            _domain_tex_samp: domain_tex_samp,
            domain_tex_bg,
            lin_sampler,
            repeat_sampler,
            sky_pipe,
            terrain_pipe,
            water_pipe_flat,
            water_pipe_coast,
            terrain_vb,
            terrain_ib,
            terrain_index_count,
            water_vb,
            water_ib,
            water_index_count,
            targets,
            ring_slots,
            ring_cursor: 0,
            timestamp_query,
            live_stats: LiveStats {
                gpu_ts_hardware: features.contains(Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
                ..Default::default()
            },
            pending_impulses: VecDeque::with_capacity(8),
        };
        renderer.warmup_preset_simulation(device, queue);
        Ok(renderer)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_targets(
        device: &Device,
        width: u32,
        height: u32,
        scene_bgl: &BindGroupLayout,
        scene_uniform_buf: &Buffer,
        flux_state_view: &TextureView,
        flux_foam_view: &TextureView,
        lin_sampler: &Sampler,
        ifft_disp_view: &TextureView,
        ifft_nf_view: &TextureView,
        repeat_sampler: &Sampler,
        landscape_view: &TextureView,
    ) -> RenderTargets {
        let w = width.max(1);
        let h = height.max(1);
        let size = Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let hdr_tex = device.create_texture(&TextureDescriptor {
            label: Some("FluidFlux HDR Scene"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: HDR_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&Default::default());

        let refract_tex = device.create_texture(&TextureDescriptor {
            label: Some("FluidFlux Refract Color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: HDR_FORMAT,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let refract_view = refract_tex.create_view(&Default::default());

        let depth_tex = device.create_texture(&TextureDescriptor {
            label: Some("FluidFlux Depth32Float"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let scene_bg = device.create_bind_group(&BindGroupDescriptor {
            label: Some("FluidFlux Scene BG"),
            layout: scene_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: scene_uniform_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(flux_state_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(flux_foam_view),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Sampler(lin_sampler),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::TextureView(ifft_disp_view),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::TextureView(ifft_nf_view),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: BindingResource::Sampler(repeat_sampler),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: BindingResource::TextureView(&refract_view),
                },
                BindGroupEntry {
                    binding: 8,
                    resource: BindingResource::TextureView(landscape_view),
                },
            ],
        });

        RenderTargets {
            width: w,
            height: h,
            hdr_tex,
            hdr_view,
            refract_tex,
            _refract_view: refract_view,
            _depth_tex: depth_tex,
            depth_view,
            scene_bg,
        }
    }

    fn resize(&mut self, device: &Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.targets.width == w && self.targets.height == h {
            return;
        }
        self.targets = Self::create_targets(
            device,
            w,
            h,
            &self.scene_bgl,
            &self.scene_uniform_buf,
            &self.flux_state_view,
            &self.flux_foam_view,
            &self.lin_sampler,
            self.ifft_ocean.displacement_view(),
            self.ifft_ocean.normal_foam_view(),
            &self.repeat_sampler,
            &self.landscape_view,
        );
    }

    fn switch_preset(&mut self, device: &Device, queue: &Queue, preset: FluidFluxPreset) {
        self.preset = preset;
        self.active_world = ActivePresetWorld::from_preset(preset);
        self.flood_pulse = FloodPulseState::default();
        self.last_splash_pos = None;
        self.last_splash_timer = 0.0;
        self.pending_impulses.clear();

        let cells = self.active_world.build_initial_cells();
        self.fluid_flux = FluidFluxGpu::new(device, self.active_world.flux_config(), Some(&cells))
            .with_physics_params(preset.physics_params());
        self.blit_bgs = Self::make_blit_bgs(
            device,
            queue,
            &self.blit_bgl,
            &mut self.fluid_flux,
            &cells,
            &self.flux_state_view,
            &self.flux_foam_view,
            &self.telemetry_buf,
        );
        self.flux_parity = 0;

        let (lt, lv) = Self::build_landscape_texture(device, queue, &self.active_world);
        self._landscape_tex = lt;
        self.landscape_view = lv;
        let (tvb, tib, tic, wvb, wib, wic) =
            Self::build_terrain_and_water_buffers(device, &self.active_world);
        self.terrain_vb = tvb;
        self.terrain_ib = tib;
        self.terrain_index_count = tic;
        self.water_vb = wvb;
        self.water_ib = wib;
        self.water_index_count = wic;
        self.world_props.clear();
        self.active_world
            .populate_static_props(&mut self.world_props, self.loaded_fpm_count > 0);
        self.fpm_props
            .set_static_meshes(self.active_world.static_meshes.clone());
        self.targets = Self::create_targets(
            device,
            self.targets.width,
            self.targets.height,
            &self.scene_bgl,
            &self.scene_uniform_buf,
            &self.flux_state_view,
            &self.flux_foam_view,
            &self.lin_sampler,
            self.ifft_ocean.displacement_view(),
            self.ifft_ocean.normal_foam_view(),
            &self.repeat_sampler,
            &self.landscape_view,
        );

        let mut p_cfg = self.active_world.particle_config();
        let buf_cap = (self.fluid_particles.particle_buffer().size() / 64) as u32;
        if buf_cap > 0 {
            p_cfg.particle_count = p_cfg.particle_count.min(buf_cap);
        }
        *self.fluid_particles.config_mut() = p_cfg;
        let emitters = self
            .active_world
            .emitters(0.0, [0.0, 0.1, 0.0], [0.0, 0.0], false);
        self.fluid_particles.update_emitters(queue, &emitters);
        let seeded =
            build_initial_fluid_particles(p_cfg.particle_count, &emitters, p_cfg.water_level_y);
        self.fluid_particles.upload_particles(queue, &seeded);
        self.fluid_particles
            .step_substeps(device, queue, 1.0 / 30.0, 150);

        self.warmup_preset_simulation(device, queue);
    }

    fn warmup_preset_simulation(&mut self, device: &Device, queue: &Queue) {
        // Run warm-up substeps with initial preset forcing so spillway, plunge boil, and foam look alive on frame 1
        let mut imps = Vec::with_capacity(8);
        let sub_dt = FIXED_SIM_DT / FLUX_SUBSTEPS as f32;
        for i in 0..10 {
            imps.clear();
            let t = i as f32 * 0.08;
            self.active_world.collect_continuous_impulses(
                t,
                FIXED_SIM_DT,
                &self.flood_pulse,
                &mut imps,
            );
            self.fluid_flux.upload_uniforms(queue, sub_dt);
            let mut enc = device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("FluidFlux Warmup Encoder"),
            });
            self.fluid_flux.encode_impulses(queue, &mut enc, &imps);
            for _ in 0..FLUX_SUBSTEPS {
                self.fluid_flux.encode_substep(&mut enc);
                self.flux_parity ^= 1;
            }
            {
                let mut pass = enc.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("FluidFlux Warmup Blit"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.blit_pipe);
                pass.set_bind_group(0, &self.blit_bgs[self.flux_parity], &[]);
                pass.dispatch_workgroups(FLUX_DIM.div_ceil(8), FLUX_DIM.div_ceil(8), 1);
            }
            queue.submit(Some(enc.finish()));
        }
    }

    fn trigger_flood_surge(&mut self) {
        self.flood_pulse.trigger();
    }

    fn queue_splash_at(&mut self, world_pos: Vec3) {
        if !self.active_world.domain.in_domain(world_pos.x, world_pos.z) {
            return;
        }
        let (cx, cz) = self
            .active_world
            .domain
            .world_to_cell(world_pos.x, world_pos.z);
        self.pending_impulses
            .push_back(GpuFluxImpulse::radial_splash(cx, cz, 5.5, 0.34, 4.6, 0.55));
        self.last_splash_pos = Some([world_pos.x, world_pos.y + 0.08, world_pos.z]);
        self.last_splash_timer = 0.75;
    }

    fn queue_impulse(&mut self, imp: GpuFluxImpulse) {
        self.pending_impulses.push_back(imp);
    }

    fn poll_ring_telemetry(&mut self) {
        let read_idx = (self.ring_cursor + 1) % self.ring_slots.len();
        let slot = &mut self.ring_slots[read_idx];
        if !slot.pending {
            return;
        }
        let slice = slot.staging.slice(..);
        let mapped = slice.get_mapped_range();
        if let Ok(view) = mapped {
            if view.len() >= std::mem::size_of::<TelemetrySnapshot>() {
                let snap: &TelemetrySnapshot =
                    bytemuck::from_bytes(&view[..std::mem::size_of::<TelemetrySnapshot>()]);
                self.live_stats.max_depth_m = snap.flux.max_depth_mm as f32 * 0.001;
                self.live_stats.max_speed_mps = snap.flux.max_speed_mms as f32 * 0.001;
                self.live_stats.foam_pct = (snap.flux.foam_cells as f32 / 256.0) * 100.0;
                self.live_stats.wet_pct = (snap.flux.wet_cells as f32 / 256.0) * 100.0;
                self.live_stats.alive_particles = snap.alive_particles;
                if slot.has_gpu_ts && view.len() >= std::mem::size_of::<TelemetrySnapshot>() + 16 {
                    let ts_bytes = &view[std::mem::size_of::<TelemetrySnapshot>()
                        ..std::mem::size_of::<TelemetrySnapshot>() + 16];
                    let ts: &[u64; 2] = bytemuck::from_bytes(ts_bytes);
                    let delta = ts[1].saturating_sub(ts[0]);
                    if let Some((_, _, period_ns)) = self.timestamp_query {
                        let ms = (delta as f64 * f64::from(period_ns) * 1e-6) as f32;
                        if ms.is_finite() && ms > 0.0 && ms < 100.0 {
                            self.live_stats.gpu_sim_ms = if self.live_stats.gpu_sim_ms == 0.0 {
                                ms
                            } else {
                                self.live_stats.gpu_sim_ms * 0.85 + ms * 0.15
                            };
                        }
                    }
                }
            }
            drop(view);
            slot.staging.unmap();
            slot.pending = false;
        }
    }

    fn compute_boat_buoyancy_pose(&self) -> (Vec3, Quat) {
        let t = self.elapsed_s;
        let surge = self.flood_pulse.surge_intensity();
        match self.preset {
            FluidFluxPreset::Coastline => {
                let base_x = 1.5;
                let base_z = 11.5;
                let wave_amp = 0.24 + 0.26 * surge;
                let phase = base_z * 0.38 + t * 2.1;
                let heave = wave_amp * phase.sin() + 0.06 * (t * 3.4 + 0.8).cos();
                let pitch = 0.08 * (1.0 + surge) * phase.cos();
                let roll = 0.045 * (t * 1.7 + base_x * 0.3).sin();
                (
                    Vec3::new(base_x, heave, base_z),
                    Quat::from_rotation_y(0.65)
                        * Quat::from_rotation_x(pitch)
                        * Quat::from_rotation_z(roll),
                )
            }
            _ => {
                let base_x = -7.5;
                let base_z = 5.5;
                let heave = 0.04 * (t * 1.8).sin();
                let pitch = 0.015 * (t * 1.8).cos();
                let roll = 0.012 * (t * 1.3).sin();
                (
                    Vec3::new(base_x, heave, base_z),
                    Quat::from_rotation_y(1.1)
                        * Quat::from_rotation_x(pitch)
                        * Quat::from_rotation_z(roll),
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_frame(
        &mut self,
        device: &Device,
        queue: &Queue,
        surface_view: &TextureView,
        dt: f32,
        player: &PlayerController,
    ) -> f32 {
        let cpu_t0 = Instant::now();
        self.poll_ring_telemetry();

        let sim_dt = dt.clamp(0.001, 0.033);
        self.elapsed_s += sim_dt;
        self.flood_pulse.update(sim_dt);
        if self.last_splash_timer > 0.0 {
            self.last_splash_timer = (self.last_splash_timer - sim_dt).max(0.0);
        }
        let surge = self.flood_pulse.surge_intensity();

        // Update particle emitters (wade splash follows either LMB splash or player wading)
        let (wade_pos, wade_active) = if self.last_splash_timer > 0.01 {
            (self.last_splash_pos.unwrap_or([0.0, 0.1, 0.0]), true)
        } else if player.locomotion == LocomotionKind::Wading
            || player.locomotion == LocomotionKind::Swimming
        {
            (
                [player.pos.x, player.pos.y + 0.12, player.pos.z],
                player.vel.x.hypot(player.vel.z) > 0.4,
            )
        } else {
            ([0.0, 0.1, 0.0], false)
        };
        let emitters =
            self.active_world
                .emitters(surge, wade_pos, [player.vel.x, player.vel.z], wade_active);
        self.fluid_particles.update_emitters(queue, &emitters);
        self.fluid_particles.upload_uniforms(queue, sim_dt);

        // Gather continuous + interactive FluidFlux impulses (batched <= 8)
        let mut impulses = Vec::with_capacity(8);
        self.active_world.collect_continuous_impulses(
            self.elapsed_s,
            sim_dt,
            &self.flood_pulse,
            &mut impulses,
        );
        while impulses.len() < 8 {
            if let Some(imp) = self.pending_impulses.pop_front() {
                impulses.push(imp);
            } else {
                break;
            }
        }
        let sub_dt = sim_dt / (FLUX_SUBSTEPS as f32);
        self.fluid_flux.upload_uniforms(queue, sub_dt);

        // Prepare Scene Uniforms & 3D World Props
        let aspect = self.targets.width as f32 / self.targets.height.max(1) as f32;
        let eye = player.eye_pos();
        let fwd = player.forward_dir();
        let right = fwd.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
        let cam_up = right.cross(fwd).try_normalize().unwrap_or(Vec3::Y);
        let view = look_at_mat4(eye, fwd);
        let proj = perspective_mat4(62.0_f32.to_radians(), aspect, 0.12, 950.0);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();
        let sun_dir = self.preset.sun_dir();
        let (absorption, scatter) = self.preset.optical_params();
        let caustics = self.preset.caustics_params();
        let d = self.active_world.domain;
        let lip = self.active_world.waterfall_site.cliff_lip_pos;
        let has_land = if self.active_world.terrain.is_some() {
            1.0
        } else {
            0.0
        };
        let use_ifft_coast = self.preset == FluidFluxPreset::Coastline
            || (self.active_world.extracted_map.is_some() && self.preset == FluidFluxPreset::Beach);

        let scene_uniform = SceneUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            eye_time: [eye.x, eye.y, eye.z, self.elapsed_s],
            sun_surge: [sun_dir.x, sun_dir.y, sun_dir.z, surge],
            preset_meta: [
                self.preset.key_num().saturating_sub(1) as f32,
                if use_ifft_coast { 1.0 } else { 0.0 },
                caustics.caustics_intensity_scale * 0.25,
                caustics.wet_sand_darken,
            ],
            absorption: [
                absorption[0],
                absorption[1],
                absorption[2],
                caustics.foam_shadow_cover,
            ],
            scatter,
            screen_dim: [
                self.targets.width as f32,
                self.targets.height as f32,
                1.0 / self.targets.width.max(1) as f32,
                1.0 / self.targets.height.max(1) as f32,
            ],
            flux_domain: [d.x_min(), d.z_min(), d.size(), d.cell_size],
            land_bounds: self.active_world.land_gpu_bounds,
            land_meta: [has_land, self.active_world.sea_level_y, lip[2], lip[0]],
            wf_levels: [
                self.active_world.waterfall_upper_water_y,
                self.active_world.waterfall_lower_water_y,
                0.0,
                if self.active_world.extracted_map.is_some() {
                    self.active_world.waterfall_lower_water_y + 2.5
                } else {
                    1.35
                },
            ],
        };
        queue.write_buffer(
            &self.scene_uniform_buf,
            0,
            bytemuck::bytes_of(&scene_uniform),
        );

        self.world_props.clear();
        let boat_pose = self
            .active_world
            .boat_buoyancy_pose(self.elapsed_s, surge)
            .or_else(|| Some(self.compute_boat_buoyancy_pose()));
        self.active_world.populate_dynamic_props(
            &mut self.world_props,
            &self.flood_pulse,
            self.elapsed_s,
            boat_pose,
            self.loaded_fpm_count > 0,
        );
        let dynamic_fpm = self.active_world.collect_dynamic_fpm_instances(
            &self.flood_pulse,
            self.elapsed_s,
            boat_pose,
        );

        // --------------------------------------------------------------------
        // Encode Compute + Render Passes
        // --------------------------------------------------------------------
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("FluidFlux Frame Encoder"),
        });

        if let Some((qs, _, _)) = &self.timestamp_query {
            encoder.write_timestamp(qs, 0);
        }

        // Compute A: FluidFluxGpu impulses + substeps + surface texture blit + telemetry
        self.fluid_flux
            .encode_impulses(queue, &mut encoder, &impulses);
        for _ in 0..FLUX_SUBSTEPS {
            self.fluid_flux.encode_substep(&mut encoder);
            self.flux_parity ^= 1;
        }
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("FluidFlux Blit & Telemetry"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.blit_pipe);
            pass.set_bind_group(0, &self.blit_bgs[self.flux_parity], &[]);
            pass.dispatch_workgroups(FLUX_DIM.div_ceil(8), FLUX_DIM.div_ceil(8), 1);

            pass.set_pipeline(&self.telemetry_pipe);
            pass.set_bind_group(0, &self.blit_bgs[self.flux_parity], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // Compute B: IfftOceanGpu (Coastline preset)
        if self.preset == FluidFluxPreset::Coastline {
            self.ifft_ocean
                .encode_step(&mut encoder, queue, self.elapsed_s, sim_dt);
        }

        // Compute C: FluidParticlesGpu (8,192 particles)
        self.fluid_particles.encode_step(&mut encoder);

        if let Some((qs, resolve_buf, _)) = &self.timestamp_query {
            encoder.write_timestamp(qs, 1);
            encoder.resolve_query_set(qs, 0..2, resolve_buf, 0);
        }

        // Copy telemetry + alive indirect args (+ timestamps) into current ring staging slot
        let write_idx = self.ring_cursor;
        if !self.ring_slots[write_idx].pending {
            let dst_buf = &self.ring_slots[write_idx].staging;
            encoder.copy_buffer_to_buffer(&self.telemetry_buf, 0, dst_buf, 0, 16);
            // Copy instance_count (offset 4, 4 bytes) from indirect_args_buffer
            encoder.copy_buffer_to_buffer(
                self.fluid_particles.indirect_args_buffer(),
                4,
                dst_buf,
                16,
                4,
            );
            let mut has_ts = false;
            if let Some((_, resolve_buf, _)) = &self.timestamp_query {
                encoder.copy_buffer_to_buffer(
                    resolve_buf,
                    0,
                    dst_buf,
                    std::mem::size_of::<TelemetrySnapshot>() as u64,
                    16,
                );
                has_ts = true;
            }
            self.ring_slots[write_idx].has_gpu_ts = has_ts;
            self.ring_slots[write_idx].pending = true;
        }
        let sim_cpu_ms = cpu_t0.elapsed().as_secs_f32() * 1000.0;
        if !self.live_stats.gpu_ts_hardware {
            self.live_stats.gpu_sim_ms = if self.live_stats.gpu_sim_ms == 0.0 {
                sim_cpu_ms
            } else {
                self.live_stats.gpu_sim_ms * 0.9 + sim_cpu_ms * 0.1
            };
        }

        // Render Stage 1: Sky + Terrain + Opaque Props + Cooked .fpm Props + Waterfall Curtain
        {
            let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("FluidFlux Opaque + Waterfall Pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &self.targets.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.0),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            // Sky dome
            rp.set_pipeline(&self.sky_pipe);
            rp.set_bind_group(0, &self.targets.scene_bg, &[]);
            rp.draw(0..3, 0..1);

            // Terrain / Beach / Riverbed / Caustics
            rp.set_pipeline(&self.terrain_pipe);
            rp.set_bind_group(0, &self.targets.scene_bg, &[]);
            rp.set_bind_group(1, &self.domain_tex_bg, &[]);
            rp.set_vertex_buffer(0, self.terrain_vb.slice(..));
            rp.set_index_buffer(self.terrain_ib.slice(..), IndexFormat::Uint32);
            rp.draw_indexed(0..self.terrain_index_count, 0, 0..1);

            // Real Texture2D-mapped .fpm boulders, foliage, boat & crates (opaque + cutout foliage before waterfall curtain)
            self.fpm_props.upload_and_draw(
                device,
                queue,
                &mut rp,
                &self.targets.scene_bg,
                &dynamic_fpm,
            );

            // World boxes, waterwheel & translucent waterfall curtain
            self.world_props.upload_and_draw(
                device,
                queue,
                &mut rp,
                view_proj,
                eye,
                sun_dir,
                self.elapsed_s,
                surge,
            );
        }

        // Copy pre-water HDR scene into refract_tex for true submerged rock/boat/caustic refraction
        encoder.copy_texture_to_texture(
            TexelCopyTextureInfo {
                texture: &self.targets.hdr_tex,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            TexelCopyTextureInfo {
                texture: &self.targets.refract_tex,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            Extent3d {
                width: self.targets.width,
                height: self.targets.height,
                depth_or_array_layers: 1,
            },
        );

        // Render Stage 2: FluidFlux Water / IFFT Ocean Surface + 8,192 GPU Indirect FluidParticles
        {
            let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("FluidFlux Water + Particles Pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &self.targets.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            if use_ifft_coast {
                rp.set_pipeline(&self.water_pipe_coast);
            } else {
                rp.set_pipeline(&self.water_pipe_flat);
            }
            rp.set_bind_group(0, &self.targets.scene_bg, &[]);
            rp.set_bind_group(1, &self.domain_tex_bg, &[]);
            rp.set_vertex_buffer(0, self.water_vb.slice(..));
            rp.set_index_buffer(self.water_ib.slice(..), IndexFormat::Uint32);
            rp.draw_indexed(0..self.water_index_count, 0, 0..1);

            // 24,576 GPU-indirect volumetric mist, plunge spray, surf foam & wade droplets
            self.fluid_particles.encode_draw(
                &mut rp,
                queue,
                view_proj.to_cols_array_2d(),
                right.to_array(),
                cam_up.to_array(),
                sun_dir.to_array(),
                HDR_FORMAT,
                DEPTH_FORMAT,
            );
        }

        // Render Stage 3: Clean AgX Linear-HDR -> Surface Blit (with lens mist wetness & underwater tint)
        let water_y = self.active_world.approx_water_surface_y(eye.x, eye.z);
        let underwater_depth =
            if self.active_world.domain.in_domain(eye.x, eye.z) && eye.y < water_y {
                water_y - eye.y
            } else {
                0.0
            };
        let mist_wetness = match self.preset {
            FluidFluxPreset::Waterfall => {
                let impact = self
                    .active_world
                    .waterfall_site
                    .ballistic_point(1.0, 0.0, 1.0);
                let plunge_dist = Vec3::new(eye.x, eye.y, eye.z).distance(Vec3::new(
                    impact[0],
                    impact[1] + 2.0,
                    impact[2],
                ));
                (0.45 * (1.0 - smoothstep(3.0, 11.5, plunge_dist)) + 0.20 * surge).clamp(0.0, 0.85)
            }
            FluidFluxPreset::Coastline => (0.03 + 0.14 * surge).clamp(0.0, 0.45),
            FluidFluxPreset::RiverDynamic => (0.16 + 0.35 * surge).clamp(0.0, 0.75),
            FluidFluxPreset::Beach => 0.06,
        };
        let mut grade_params = FernbankGradeParams::for_view(true, mist_wetness);
        grade_params.fisheye_strength = 0.016;
        grade_params.exposure = 1.10;
        self.grade_pass.render(
            device,
            queue,
            &mut encoder,
            &self.targets.hdr_view,
            surface_view,
            grade_params,
            underwater_depth,
            self.elapsed_s,
        );

        queue.submit(Some(encoder.finish()));

        // Schedule non-blocking map_async on the slot we just wrote
        let slot = &mut self.ring_slots[write_idx];
        if slot.pending {
            slot.staging.slice(..).map_async(MapMode::Read, |_| {});
        }
        self.ring_cursor = (self.ring_cursor + 1) % self.ring_slots.len();
        sim_cpu_ms
    }
}

// ============================================================================
// 8. Obsidian / Emerald HUD Overlay (egui + egui_wgpu)
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
struct HudButtonRects {
    preset_pills: [Option<Rect>; 4],
    surge_btn: Option<Rect>,
    reset_btn: Option<Rect>,
}

fn with_alpha(c: Color32, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}

#[allow(clippy::too_many_arguments)]
fn paint_fluid_flux_hud(
    ui: &egui::Ui,
    preset: FluidFluxPreset,
    stats: &LiveStats,
    flood_pulse: &FloodPulseState,
    player: &PlayerController,
    fps: f32,
    cursor_grabbed: bool,
    loaded_fpm_count: usize,
    particle_capacity: u32,
) -> HudButtonRects {
    let mut rects = HudButtonRects::default();
    let rect = ui.max_rect();
    if !rect.is_finite() || rect.width() < 240.0 || rect.height() < 180.0 {
        return rects;
    }
    let painter = ui.painter();
    let tokens = FernbankBrandTokens::default();
    let surge = flood_pulse.surge_intensity();

    // 1. Top-Left Obsidian Domain & Telemetry Card
    let card_w = 438.0_f32.min(rect.width() - 32.0);
    let card_h = 166.0;
    let card_rect = Rect::from_min_size(
        pos2(rect.left() + 16.0, rect.top() + 14.0),
        vec2(card_w, card_h),
    );

    painter.rect_filled(
        card_rect.translate(vec2(0.0, 2.5)),
        12.0,
        Color32::from_black_alpha(96),
    );
    painter.rect_filled(card_rect, 12.0, tokens.surface_glass);
    painter.rect_stroke(
        card_rect,
        12.0,
        Stroke::new(1.0, with_alpha(tokens.accent_fern, 145)),
        StrokeKind::Inside,
    );

    let pad_x = card_rect.left() + 14.0;
    let mut y = card_rect.top() + 12.0;

    // Header row: Brand + Active Map Name + GPU MS
    painter.circle_filled(pos2(pad_x + 4.0, y + 8.0), 3.6, tokens.accent_fern);
    painter.text(
        pos2(pad_x + 14.0, y),
        Align2::LEFT_TOP,
        "FLUIDFLUX 1:1",
        FontId::proportional(13.0),
        tokens.accent_fern,
    );
    painter.text(
        pos2(pad_x + 114.0, y),
        Align2::LEFT_TOP,
        preset.map_name(),
        FontId::monospace(12.5),
        tokens.text_primary,
    );
    let ts_tag = if stats.gpu_ts_hardware { "GPU" } else { "SIM" };
    painter.text(
        pos2(card_rect.right() - 14.0, y),
        Align2::RIGHT_TOP,
        format!(
            "{ts_tag} {:.2} ms · {:.0} FPS",
            stats.gpu_sim_ms,
            fps.max(1.0)
        ),
        FontId::monospace(11.5),
        tokens.accent_amber,
    );
    y += 20.0;

    painter.text(
        pos2(pad_x, y),
        Align2::LEFT_TOP,
        preset.description(),
        FontId::proportional(11.5),
        tokens.text_muted,
    );
    y += 20.0;

    // 4 Switchable Preset Pills ([1]..[4])
    let pill_gap = 6.0;
    let pill_w = (card_w - 28.0 - pill_gap * 3.0) / 4.0;
    let pill_h = 24.0;
    for (idx, &p) in FluidFluxPreset::ALL.iter().enumerate() {
        let px = pad_x + (idx as f32) * (pill_w + pill_gap);
        let pr = Rect::from_min_size(pos2(px, y), vec2(pill_w, pill_h));
        rects.preset_pills[idx] = Some(pr);
        let active = p == preset;
        let fill = if active {
            with_alpha(tokens.accent_fern, 58)
        } else {
            with_alpha(tokens.bg_obsidian, 195)
        };
        let border = if active {
            tokens.accent_fern
        } else {
            with_alpha(tokens.text_muted, 75)
        };
        painter.rect_filled(pr, 6.0, fill);
        painter.rect_stroke(pr, 6.0, Stroke::new(1.0, border), StrokeKind::Inside);
        painter.text(
            pr.center(),
            Align2::CENTER_CENTER,
            p.short_label(),
            FontId::monospace(10.0),
            if active {
                tokens.text_primary
            } else {
                tokens.text_muted
            },
        );
    }
    y += 32.0;

    // Telemetry grid line 1: FluidFluxGpu SWE stats + Particles
    painter.text(
        pos2(pad_x, y),
        Align2::LEFT_TOP,
        format!(
            "SWE 128×128  MaxDepth {:.2}m  Flow {:.1}m/s  Foam {:.0}%  Wet {:.0}%",
            stats.max_depth_m, stats.max_speed_mps, stats.foam_pct, stats.wet_pct
        ),
        FontId::monospace(11.0),
        tokens.text_primary,
    );
    y += 17.0;

    let fpm_total = if loaded_fpm_count > 5 {
        loaded_fpm_count
    } else {
        5
    };
    painter.text(
        pos2(pad_x, y),
        Align2::LEFT_TOP,
        format!(
            "Particles {}/{} GPU-Indirect   Cooked .fpm Meshes: {}/{}",
            stats.alive_particles, particle_capacity, loaded_fpm_count, fpm_total
        ),
        FontId::monospace(11.0),
        tokens.text_muted,
    );
    y += 22.0;

    // Surge State Bar + Action Buttons ([Y] Surge, [R] Reset)
    let btn_h = 24.0;
    let reset_w = 72.0;
    let surge_w = 112.0;
    let reset_rect = Rect::from_min_size(
        pos2(card_rect.right() - 14.0 - reset_w, y),
        vec2(reset_w, btn_h),
    );
    let surge_rect = Rect::from_min_size(
        pos2(reset_rect.left() - 8.0 - surge_w, y),
        vec2(surge_w, btn_h),
    );
    rects.surge_btn = Some(surge_rect);
    rects.reset_btn = Some(reset_rect);

    let bar_w = (surge_rect.left() - pad_x - 10.0).max(80.0);
    let bar_rect = Rect::from_min_size(pos2(pad_x, y + 6.0), vec2(bar_w, 12.0));
    painter.rect_filled(bar_rect, 6.0, with_alpha(tokens.bg_obsidian, 215));
    if surge > 0.01 {
        let fill_w = (bar_w * surge).max(8.0);
        let fill_rect = Rect::from_min_size(bar_rect.min, vec2(fill_w, 12.0));
        painter.rect_filled(fill_rect, 6.0, tokens.accent_amber);
    }
    painter.rect_stroke(
        bar_rect,
        6.0,
        Stroke::new(1.0, with_alpha(tokens.text_muted, 90)),
        StrokeKind::Inside,
    );
    painter.text(
        pos2(bar_rect.left() + 8.0, bar_rect.center().y),
        Align2::LEFT_CENTER,
        if flood_pulse.active {
            format!(
                "FLOOD SURGE {:.0}% · {:.1} m³/s",
                surge * 100.0,
                flood_pulse.current_discharge_m3_s()
            )
        } else {
            format!(
                "SURGE IDLE · {:.1} m³/s",
                flood_pulse.current_discharge_m3_s()
            )
        },
        FontId::monospace(9.5),
        if surge > 0.25 {
            tokens.bg_obsidian
        } else {
            tokens.text_primary
        },
    );

    let surge_col = if flood_pulse.active {
        tokens.accent_amber
    } else {
        tokens.accent_fern
    };
    painter.rect_filled(surge_rect, 6.0, with_alpha(surge_col, 42));
    painter.rect_stroke(
        surge_rect,
        6.0,
        Stroke::new(1.0, surge_col),
        StrokeKind::Inside,
    );
    painter.text(
        surge_rect.center(),
        Align2::CENTER_CENTER,
        "[Y] Flood Surge",
        FontId::monospace(10.5),
        surge_col,
    );

    painter.rect_filled(reset_rect, 6.0, with_alpha(tokens.bg_obsidian, 210));
    painter.rect_stroke(
        reset_rect,
        6.0,
        Stroke::new(1.0, with_alpha(tokens.text_muted, 110)),
        StrokeKind::Inside,
    );
    painter.text(
        reset_rect.center(),
        Align2::CENTER_CENTER,
        "[R] Reset",
        FontId::monospace(10.5),
        tokens.text_primary,
    );

    // 2. Top-Right Player / Cursor Status Pill (never overlaps Top-Left card)
    if rect.width() >= 760.0 {
        let mode_str = if cursor_grabbed {
            "MOUSE LOCKED"
        } else {
            "CLICK VIEW TO LOOK"
        };
        let status_text = format!(
            "{} · {} · Alt {:.1}m · Depth {:.2}m",
            mode_str,
            player.locomotion.label(),
            player.pos.y,
            player.water_depth_here
        );
        let galley = painter.layout_no_wrap(
            status_text.clone(),
            FontId::monospace(11.0),
            tokens.text_primary,
        );
        let tr_w = (galley.size().x + 28.0)
            .min(rect.right() - card_rect.right() - 28.0)
            .max(120.0);
        if tr_w >= 140.0 {
            let tr_rect = Rect::from_min_size(
                pos2(rect.right() - 16.0 - tr_w, rect.top() + 14.0),
                vec2(tr_w, 30.0),
            );
            painter.rect_filled(tr_rect, 15.0, tokens.surface_glass);
            painter.rect_stroke(
                tr_rect,
                15.0,
                Stroke::new(
                    1.0,
                    with_alpha(
                        if cursor_grabbed {
                            tokens.accent_fern
                        } else {
                            tokens.accent_amber
                        },
                        140,
                    ),
                ),
                StrokeKind::Inside,
            );
            painter.text(
                tr_rect.center(),
                Align2::CENTER_CENTER,
                status_text,
                FontId::monospace(11.0),
                tokens.text_primary,
            );
        }
    }

    // 3. Center Tactical Crosshair (when cursor grabbed)
    if cursor_grabbed {
        let c = rect.center();
        let g = 5.0;
        let l = 6.5;
        let bg_s = Stroke::new(2.5, with_alpha(tokens.bg_obsidian, 180));
        let fg_s = Stroke::new(1.3, with_alpha(tokens.text_primary, 225));
        for (a, b) in [
            (pos2(c.x - g - l, c.y), pos2(c.x - g, c.y)),
            (pos2(c.x + g, c.y), pos2(c.x + g + l, c.y)),
            (pos2(c.x, c.y - g - l), pos2(c.x, c.y - g)),
            (pos2(c.x, c.y + g), pos2(c.x, c.y + g + l)),
        ] {
            painter.line_segment([a, b], bg_s);
            painter.line_segment([a, b], fg_s);
        }
        painter.circle_filled(c, 1.6, tokens.accent_fern);
    }

    // 4. Bottom-Center Non-Overlapping Controls Strip
    let hint = "[1-4] Switch Preset   [Y] Flood Surge   [LMB] Splash / Grab   [WASD + Shift + Space] Move / Jump / Swim   [R] Reset   [Esc] Release/Exit";
    let hint_galley =
        painter.layout_no_wrap(hint.to_owned(), FontId::monospace(10.5), tokens.text_muted);
    let hint_w = (hint_galley.size().x + 28.0).min(rect.width() - 32.0);
    let hint_rect = Rect::from_center_size(
        pos2(rect.center().x, rect.bottom() - 24.0),
        vec2(hint_w, 26.0),
    );
    painter.rect_filled(hint_rect, 13.0, with_alpha(tokens.surface_glass, 220));
    painter.rect_stroke(
        hint_rect,
        13.0,
        Stroke::new(1.0, with_alpha(tokens.text_muted, 85)),
        StrokeKind::Inside,
    );
    painter.text(
        hint_rect.center(),
        Align2::CENTER_CENTER,
        hint,
        FontId::monospace(10.5),
        tokens.text_primary,
    );

    rects
}

// ============================================================================
// 9. Standalone Windowed wgpu 30 + winit Application
// ============================================================================

struct FluidFluxApp {
    window: Option<Arc<Window>>,
    surface: Option<Surface<'static>>,
    device: Option<Device>,
    queue: Option<Queue>,
    config: Option<SurfaceConfiguration>,
    renderer: Option<FluidFluxSandboxRenderer>,
    egui_ctx: egui::Context,
    egui_renderer: Option<egui_wgpu::Renderer>,
    hud_rects: HudButtonRects,

    preset: FluidFluxPreset,
    active_world: ActivePresetWorld,
    player: PlayerController,
    input: InputState,
    cursor_grabbed: bool,
    pointer_pos_logical: Pos2,
    last_frame: Instant,
    fps_smooth: f32,
    smoke_frames: Option<u32>,
    presented_frames: u32,
}

impl std::fmt::Debug for FluidFluxApp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FluidFluxApp")
            .field("preset", &self.preset)
            .field("presented_frames", &self.presented_frames)
            .finish_non_exhaustive()
    }
}

impl FluidFluxApp {
    fn new(smoke_frames: Option<u32>) -> Self {
        let preset = FluidFluxPreset::Waterfall;
        let active_world = ActivePresetWorld::from_preset(preset);
        let player = PlayerController::from_world(&active_world);
        Self {
            window: None,
            surface: None,
            device: None,
            queue: None,
            config: None,
            renderer: None,
            egui_ctx: egui::Context::default(),
            egui_renderer: None,
            hud_rects: HudButtonRects::default(),
            preset,
            active_world,
            player,
            input: InputState::default(),
            cursor_grabbed: false,
            pointer_pos_logical: Pos2::ZERO,
            last_frame: Instant::now(),
            fps_smooth: 60.0,
            smoke_frames,
            presented_frames: 0,
        }
    }

    fn switch_to(&mut self, preset: FluidFluxPreset) {
        self.preset = preset;
        if let (Some(device), Some(queue), Some(renderer)) =
            (&self.device, &self.queue, &mut self.renderer)
        {
            renderer.switch_preset(device, queue, preset);
            self.active_world = renderer.active_world.clone();
        } else {
            self.active_world = ActivePresetWorld::from_preset(preset);
        }
        self.player = PlayerController::from_world(&self.active_world);
    }

    fn grab_cursor(&mut self, grab: bool) {
        self.cursor_grabbed = grab;
        if let Some(win) = &self.window {
            if grab {
                let _ = win
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined));
                win.set_cursor_visible(false);
            } else {
                let _ = win.set_cursor_grab(CursorGrabMode::None);
                win.set_cursor_visible(true);
            }
        }
    }

    fn trigger_lmb_splash(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            if let Some(hit) = self.player.raycast_water(&renderer.active_world) {
                renderer.queue_splash_at(hit);
            } else {
                // Fallback splash slightly ahead of player if standing near water
                let ahead = self.player.pos + self.player.forward_dir() * 4.5;
                if renderer.active_world.domain.in_domain(ahead.x, ahead.z) {
                    let wy = renderer
                        .active_world
                        .approx_water_surface_y(ahead.x, ahead.z);
                    if (ahead.y - wy).abs() < 6.0 {
                        renderer.queue_splash_at(Vec3::new(ahead.x, wy, ahead.z));
                    }
                }
            }
        }
    }
}

impl ApplicationHandler for FluidFluxApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title(APP_TITLE)
            .with_inner_size(winit::dpi::LogicalSize::new(1440.0, 900.0));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("create winit window"),
        );
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(Arc::clone(&window))
            .expect("create wgpu surface");
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("acquire Metal/wgpu adapter");

        let requested_features = adapter.features()
            & (Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("FluidFlux Metal Device"),
            required_features: requested_features,
            ..Default::default()
        }))
        .expect("acquire Metal/wgpu device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&PresentMode::Mailbox) {
            PresentMode::Mailbox
        } else if caps.present_modes.contains(&PresentMode::Immediate) {
            PresentMode::Immediate
        } else {
            PresentMode::Fifo
        };
        let config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&device, &config);

        let renderer =
            FluidFluxSandboxRenderer::new(&device, &queue, format, width, height, self.preset)
                .expect("FluidFluxSandboxRenderer init");
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, Default::default());

        self.window = Some(window);
        self.surface = Some(surface);
        self.device = Some(device);
        self.queue = Some(queue);
        self.config = Some(config);
        self.renderer = Some(renderer);
        self.egui_renderer = Some(egui_renderer);
        self.last_frame = Instant::now();
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && self.cursor_grabbed
        {
            self.input.mouse_dx += dx as f32;
            self.input.mouse_dy += dy as f32;
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let (Some(surface), Some(device), Some(config), Some(renderer)) = (
                    &self.surface,
                    &self.device,
                    &mut self.config,
                    &mut self.renderer,
                ) {
                    config.width = new_size.width.max(1);
                    config.height = new_size.height.max(1);
                    surface.configure(device, config);
                    renderer.resize(device, config.width, config.height);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let scale = self
                    .window
                    .as_ref()
                    .map_or(1.0, |w| w.scale_factor() as f32);
                self.pointer_pos_logical =
                    pos2(position.x as f32 / scale, position.y as f32 / scale);
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !self.cursor_grabbed {
                    // Check clickable HUD pills when cursor is free
                    let pos = self.pointer_pos_logical;
                    for (idx, opt_rect) in self.hud_rects.preset_pills.iter().enumerate() {
                        if opt_rect.is_some_and(|r| r.contains(pos)) {
                            self.switch_to(FluidFluxPreset::ALL[idx]);
                            return;
                        }
                    }
                    if self.hud_rects.surge_btn.is_some_and(|r| r.contains(pos)) {
                        if let Some(r) = &mut self.renderer {
                            r.trigger_flood_surge();
                        }
                        return;
                    }
                    if self.hud_rects.reset_btn.is_some_and(|r| r.contains(pos)) {
                        self.switch_to(self.preset);
                        return;
                    }
                    self.grab_cursor(true);
                    self.trigger_lmb_splash();
                } else {
                    self.trigger_lmb_splash();
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                let down = state == ElementState::Pressed;
                match code {
                    KeyCode::KeyW | KeyCode::ArrowUp => self.input.forward = down,
                    KeyCode::KeyS | KeyCode::ArrowDown => self.input.backward = down,
                    KeyCode::KeyA | KeyCode::ArrowLeft => self.input.left = down,
                    KeyCode::KeyD | KeyCode::ArrowRight => self.input.right = down,
                    KeyCode::ShiftLeft | KeyCode::ShiftRight => self.input.sprint = down,
                    KeyCode::Space => self.input.jump = down,
                    KeyCode::KeyC | KeyCode::ControlLeft => self.input.dive = down,
                    KeyCode::Digit1 if down => self.switch_to(FluidFluxPreset::Waterfall),
                    KeyCode::Digit2 if down => self.switch_to(FluidFluxPreset::Coastline),
                    KeyCode::Digit3 if down => self.switch_to(FluidFluxPreset::Beach),
                    KeyCode::Digit4 if down => self.switch_to(FluidFluxPreset::RiverDynamic),
                    KeyCode::KeyY if down => {
                        if let Some(renderer) = &mut self.renderer {
                            renderer.trigger_flood_surge();
                        }
                    }
                    KeyCode::KeyR if down => self.switch_to(self.preset),
                    KeyCode::Escape if down => {
                        if self.cursor_grabbed {
                            self.grab_cursor(false);
                        } else {
                            event_loop.exit();
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().clamp(0.0005, 0.05);
                self.last_frame = now;
                self.fps_smooth = self.fps_smooth * 0.92 + (1.0 / dt) * 0.08;

                let step_imp = self.player.step(dt, &self.input, &self.active_world);
                self.input.mouse_dx = 0.0;
                self.input.mouse_dy = 0.0;

                if let (
                    Some(window),
                    Some(surface),
                    Some(device),
                    Some(queue),
                    Some(config),
                    Some(renderer),
                    Some(egui_renderer),
                ) = (
                    &self.window,
                    &self.surface,
                    &self.device,
                    &self.queue,
                    &self.config,
                    &mut self.renderer,
                    &mut self.egui_renderer,
                ) {
                    if let Some(imp) = step_imp {
                        renderer.queue_impulse(imp);
                    }
                    match surface.get_current_texture() {
                        CurrentSurfaceTexture::Success(frame)
                        | CurrentSurfaceTexture::Suboptimal(frame) => {
                            let surface_view =
                                frame.texture.create_view(&TextureViewDescriptor::default());
                            renderer.render_frame(device, queue, &surface_view, dt, &self.player);

                            // Paint Obsidian HUD overlay directly onto swapchain surface
                            let scale = window.scale_factor() as f32;
                            let pixels = [config.width, config.height];
                            let logical_w = pixels[0] as f32 / scale;
                            let logical_h = pixels[1] as f32 / scale;
                            let mut raw = egui::RawInput {
                                time: Some(f64::from(renderer.elapsed_s)),
                                screen_rect: Some(Rect::from_min_size(
                                    Pos2::ZERO,
                                    vec2(logical_w, logical_h),
                                )),
                                ..Default::default()
                            };
                            raw.viewports
                                .get_mut(&egui::ViewportId::ROOT)
                                .unwrap()
                                .native_pixels_per_point = Some(scale);
                            let mut new_rects = HudButtonRects::default();
                            let mut full_output = self.egui_ctx.run_ui(raw, |ui| {
                                new_rects = paint_fluid_flux_hud(
                                    ui,
                                    self.preset,
                                    &renderer.live_stats,
                                    &renderer.flood_pulse,
                                    &self.player,
                                    self.fps_smooth,
                                    self.cursor_grabbed,
                                    renderer.loaded_fpm_count,
                                    renderer.fluid_particles.config().particle_count,
                                );
                            });
                            self.hud_rects = new_rects;

                            for (id, deltas) in &full_output.textures_delta.set {
                                for delta in deltas {
                                    egui_renderer.update_texture(device, queue, *id, delta);
                                }
                            }
                            let desc = egui_wgpu::ScreenDescriptor {
                                size_in_pixels: pixels,
                                pixels_per_point: full_output.pixels_per_point,
                            };
                            let jobs = self
                                .egui_ctx
                                .tessellate(full_output.shapes, full_output.pixels_per_point);
                            let mut hud_encoder =
                                device.create_command_encoder(&CommandEncoderDescriptor {
                                    label: Some("FluidFlux HUD Encoder"),
                                });
                            let extra_cmds = egui_renderer.update_buffers(
                                device,
                                queue,
                                &mut hud_encoder,
                                &jobs,
                                &desc,
                            );
                            {
                                let pass = hud_encoder.begin_render_pass(&RenderPassDescriptor {
                                    label: Some("FluidFlux HUD Pass"),
                                    color_attachments: &[Some(RenderPassColorAttachment {
                                        view: &surface_view,
                                        depth_slice: None,
                                        resolve_target: None,
                                        ops: Operations {
                                            load: LoadOp::Load,
                                            store: StoreOp::Store,
                                        },
                                    })],
                                    ..Default::default()
                                });
                                egui_renderer.render(&mut pass.forget_lifetime(), &jobs, &desc);
                            }
                            queue.submit(extra_cmds.into_iter().chain([hud_encoder.finish()]));
                            for id in &full_output.textures_delta.free {
                                egui_renderer.free_texture(id);
                            }
                            full_output.textures_delta.clear();

                            queue.present(frame);
                            self.presented_frames += 1;
                        }
                        CurrentSurfaceTexture::Lost | CurrentSurfaceTexture::Outdated => {
                            surface.configure(device, config);
                        }
                        _ => {}
                    }
                }

                if let Some(limit) = self.smoke_frames
                    && self.presented_frames >= limit
                {
                    println!(
                        "[SMOKE PASS] FluidFlux presented {} live frames ({:.0} FPS)",
                        self.presented_frames, self.fps_smooth
                    );
                    event_loop.exit();
                    return;
                }

                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn run_headless_capture(
    out_dir: &Path,
    width: u32,
    height: u32,
    warmup_frames: u32,
) -> Result<(), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create capture dir {}: {e}", out_dir.display()))?;

    let instance = Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
        power_preference: PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|e| format!("Metal/wgpu adapter error: {e:?}"))?;
    let requested = adapter.features()
        & (Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
        label: Some("FluidFlux headless capture device"),
        required_features: requested,
        ..Default::default()
    }))
    .map_err(|e| format!("wgpu device error: {e:?}"))?;

    let surface_format = TextureFormat::Rgba8UnormSrgb;
    let out_tex = device.create_texture(&TextureDescriptor {
        label: Some("FluidFlux Capture Surface"),
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: surface_format,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&Default::default());

    let bytes_per_pixel = 4_u32;
    let unpadded_bpr = width * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let readback_buf = device.create_buffer(&BufferDescriptor {
        label: Some("FluidFlux Capture Readback"),
        size: u64::from(padded_bpr) * u64::from(height),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut renderer = FluidFluxSandboxRenderer::new(
        &device,
        &queue,
        surface_format,
        width,
        height,
        FluidFluxPreset::Waterfall,
    )?;

    for preset in FluidFluxPreset::ALL {
        renderer.switch_preset(&device, &queue, preset);
        let player = PlayerController::from_world(&renderer.active_world);
        let t0 = Instant::now();
        for _ in 0..warmup_frames {
            renderer.render_frame(&device, &queue, &out_view, 1.0 / 60.0, &player);
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(10)),
            });
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(warmup_frames.max(1));

        let mut enc = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("FluidFlux Capture Copy"),
        });
        enc.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(10)),
        });
        rx.recv()
            .map_err(|e| format!("Readback channel error: {e}"))?
            .map_err(|e| format!("Buffer map error: {e:?}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Mapped range error: {e:?}"))?;
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height as usize {
            let start = row * padded_bpr as usize;
            rgba.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
        }
        drop(mapped);
        readback_buf.unmap();

        let out_path = out_dir.join(format!("foreplay_{}.png", preset.map_name()));
        image::save_buffer(&out_path, &rgba, width, height, image::ColorType::Rgba8)
            .map_err(|e| format!("Failed to save {}: {e}", out_path.display()))?;
        println!(
            "[CAPTURE] {} ({}x{}, avg {:.2} ms/frame over {} frames, eye={:?}, yaw={:.2}, pitch={:.2})",
            out_path.display(),
            width,
            height,
            elapsed_ms,
            warmup_frames,
            player.eye_pos(),
            player.yaw,
            player.pitch
        );
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let mut smoke_frames = None;
    let mut capture_dir: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--smoke" => smoke_frames = Some(5),
            "--capture" => {
                let dir = args
                    .next()
                    .ok_or_else(|| "--capture requires an output directory".to_string())?;
                capture_dir = Some(PathBuf::from(dir));
            }
            "-h" | "--help" => {
                println!(
                    "{APP_TITLE}\n\
                     Usage: fluid_flux [--smoke] [--capture <DIR>]\n\
                     Controls:\n\
                       1..4 : Switch FluidFlux preset (Waterfall, Coastline, Beach, RiverDynamic)\n\
                       Y    : Trigger Mountain Flood Surge / Storm Swell\n\
                       LMB  : Grab mouse-look & inject radial FluidFlux splash impulse\n\
                       WASD : Move  |  Shift: Sprint  |  Space: Jump / Swim Up\n\
                       R    : Reset active preset  |  Esc: Release cursor / Exit"
                );
                return Ok(());
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    if let Some(dir) = capture_dir {
        return run_headless_capture(&dir, 1280, 720, 45);
    }

    let event_loop = EventLoop::new().map_err(|e| format!("EventLoop error: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = FluidFluxApp::new(smoke_frames);
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("Run error: {e}"))?;
    Ok(())
}

// ============================================================================
// 10. Headless Unit Tests (All 4 Presets + Metal WGSL & Pipeline Validation)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_four_presets_have_finite_terrain_and_valid_spawns() {
        for preset in FluidFluxPreset::ALL {
            let cells = preset.build_initial_cells();
            assert_eq!(cells.len(), (FLUX_DIM * FLUX_DIM) as usize);
            assert!(
                cells.iter().all(|c| c.terrain_height.is_finite()
                    && c.water_depth.is_finite()
                    && c.water_depth >= 0.0),
                "non-finite or negative cell depth in {:?}",
                preset
            );
            let wet_count = cells.iter().filter(|c| c.water_depth > 0.02).count();
            assert!(
                wet_count > 100,
                "{preset:?} must have active water cells, got {wet_count}"
            );

            let (spawn, yaw, pitch) = preset.spawn_pose();
            assert!(spawn.iter().all(|v| v.is_finite()) && yaw.is_finite() && pitch.is_finite());
            let floor_y = preset.floor_height_at(spawn[0], spawn[2]);
            assert!(
                (spawn[1] - floor_y).abs() <= 2.5,
                "{preset:?} spawn must sit cleanly on floor (spawn={}, floor={floor_y})",
                spawn[1]
            );

            // Beach preset verifies shallow lagoon depth in [0.05, 1.35 m]
            if preset == FluidFluxPreset::Beach {
                let shallow_cells = cells
                    .iter()
                    .filter(|c| c.water_depth >= 0.05 && c.water_depth <= 1.35)
                    .count();
                assert!(
                    shallow_cells > 2000,
                    "Beach lagoon should have broad 0.05..1.2m shallow zone"
                );
            }
        }
    }

    #[test]
    fn all_four_presets_compile_and_render_with_zero_metal_validation_errors() {
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let requested = adapter.features()
            & (Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("FluidFlux headless test device"),
            required_features: requested,
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let surface_format = TextureFormat::Bgra8UnormSrgb;
        let test_w = 256_u32;
        let test_h = 144_u32;
        let out_tex = device.create_texture(&TextureDescriptor {
            label: Some("FluidFlux Test Output Surface"),
            size: Extent3d {
                width: test_w,
                height: test_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: surface_format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&Default::default());

        let guard = device.push_error_scope(ErrorFilter::Validation);
        let mut renderer = FluidFluxSandboxRenderer::new(
            &device,
            &queue,
            surface_format,
            test_w,
            test_h,
            FluidFluxPreset::Waterfall,
        )
        .expect("FluidFluxSandboxRenderer must initialize cleanly on Metal");
        let mut egui_renderer =
            egui_wgpu::Renderer::new(&device, surface_format, Default::default());
        let egui_ctx = egui::Context::default();

        if discover_fluid_flux_scene_dir().is_some() {
            assert_eq!(
                renderer.loaded_fpm_count, 38,
                "all 38 FluidFlux catalog .fpm meshes should be indexed"
            );
        } else if discover_fluid_flux_meshes_dir().is_some() {
            assert_eq!(
                renderer.loaded_fpm_count, 5,
                "all 5 curated FluidFlux .fpm meshes should load"
            );
        }

        for preset in FluidFluxPreset::ALL {
            renderer.switch_preset(&device, &queue, preset);
            let mut player = PlayerController::from_world(&renderer.active_world);

            // Trigger Flood Surge (Y) & interactive radial splash (LMB)
            renderer.trigger_flood_surge();
            let d = renderer.active_world.domain;
            let sy = renderer
                .active_world
                .approx_water_surface_y(d.center_x, d.center_z);
            renderer.queue_splash_at(Vec3::new(d.center_x, sy, d.center_z));
            let _ = player.step(
                1.0 / 60.0,
                &InputState {
                    forward: true,
                    ..Default::default()
                },
                &renderer.active_world,
            );

            for _ in 0..4 {
                renderer.render_frame(&device, &queue, &out_view, 1.0 / 60.0, &player);
                let _ = device.poll(PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(5)),
                });
            }
            renderer.poll_ring_telemetry();
            assert!(
                renderer.live_stats.max_depth_m > 0.1,
                "{preset:?} live SWE telemetry should report non-zero depth, got {}",
                renderer.live_stats.max_depth_m
            );
            assert!(
                renderer.live_stats.alive_particles > 100,
                "{preset:?} GPU indirect particles should be alive, got {}",
                renderer.live_stats.alive_particles
            );

            // Exercise egui HUD render + textures_delta.clear()
            let raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    Pos2::ZERO,
                    vec2(test_w as f32, test_h as f32),
                )),
                ..Default::default()
            };
            let mut full_out = egui_ctx.run_ui(raw, |ui| {
                let _ = paint_fluid_flux_hud(
                    ui,
                    preset,
                    &renderer.live_stats,
                    &renderer.flood_pulse,
                    &player,
                    60.0,
                    true,
                    renderer.loaded_fpm_count,
                    renderer.fluid_particles.config().particle_count,
                );
            });
            for (id, deltas) in &full_out.textures_delta.set {
                for delta in deltas {
                    egui_renderer.update_texture(&device, &queue, *id, delta);
                }
            }
            let desc = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [test_w, test_h],
                pixels_per_point: full_out.pixels_per_point,
            };
            let jobs = egui_ctx.tessellate(full_out.shapes, full_out.pixels_per_point);
            let mut enc = device.create_command_encoder(&Default::default());
            let extra = egui_renderer.update_buffers(&device, &queue, &mut enc, &jobs, &desc);
            {
                let pass = enc.begin_render_pass(&RenderPassDescriptor {
                    label: Some("FluidFlux Test HUD Pass"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &out_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                egui_renderer.render(&mut pass.forget_lifetime(), &jobs, &desc);
            }
            queue.submit(extra.into_iter().chain([enc.finish()]));
            for id in &full_out.textures_delta.free {
                egui_renderer.free_texture(id);
            }
            full_out.textures_delta.clear();
        }

        let _ = device.poll(PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(5)),
        });
        assert!(
            pollster::block_on(guard.pop()).is_none(),
            "All 4 FluidFlux presets + Metal WGSL pipelines + HUD must render with 0 validation errors"
        );
    }

    #[test]
    fn flux_waterfall_map_eliminates_cyan_boxes_and_renders_braided_falls_on_metal() {
        // 1. Verify FluidFluxGpu grid covers BOTH the lower plunge pool AND upper spillway channel.
        let cells = FluidFluxPreset::Waterfall.build_initial_cells();
        let mut spillway_wet = 0usize;
        let mut plunge_wet = 0usize;
        let mut barrier_dry = 0usize;
        for cz in 0..FLUX_DIM {
            for cx in 0..FLUX_DIM {
                let (x, z) = cell_to_world(cx, cz);
                let c = &cells[(cz * FLUX_DIM + cx) as usize];
                if z <= -16.5 && x.abs() <= 3.5 && c.obstacle_mask < 0.5 && c.water_depth > 0.20 {
                    spillway_wet += 1;
                }
                if z >= -11.0 && z <= 6.0 && x.abs() <= 6.0 && c.water_depth > 0.25 {
                    plunge_wet += 1;
                }
                if z > -15.9 && z < -13.5 && c.obstacle_mask >= 0.5 && c.water_depth == 0.0 {
                    barrier_dry += 1;
                }
            }
        }
        assert!(
            spillway_wet > 120,
            "upper spillway channel must have live SWE water, got {spillway_wet}"
        );
        assert!(
            plunge_wet > 400,
            "plunge pool must have live SWE water, got {plunge_wet}"
        );
        assert!(
            barrier_dry > 300,
            "cliff barrier must isolate spillway & plunge pool, got {barrier_dry}"
        );

        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let requested = adapter.features()
            & (Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("FluxWaterfallMap inspection device"),
            required_features: requested,
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        // 2. Verify zero EMISSIVE_TECH cyan boxes are emitted in FluxWaterfallMap props.
        let mut probe_props = FernbankWorldPropsPass::new(&device, HDR_FORMAT, DEPTH_FORMAT)
            .expect("props pass should compile");
        let has_fpm = discover_fluid_flux_meshes_dir()
            .is_some_and(|dir| probe_props.load_cooked_props_from_dir(&device, &dir) > 0);
        let flood = FloodPulseState::default();
        FluidFluxPreset::Waterfall.populate_props(&mut probe_props, &flood, 1.0, None, has_fpm);
        assert!(
            probe_props.waterfall_vertex_count() > 100,
            "braided waterfall ribbon must be emitted"
        );
        assert!(
            !probe_props
                .opaque_vertices()
                .iter()
                .any(|v| (v.metal_emissive[2] - material_kind::EMISSIVE_TECH).abs() < 0.25),
            "FluxWaterfallMap must emit zero EMISSIVE_TECH cyan boxes"
        );

        // 3. Render FluxWaterfallMap on live Metal across 3 viewpoints & validate readback pixels.
        let out_fmt = TextureFormat::Rgba8Unorm;
        let w = 960_u32;
        let h = 540_u32;
        let out_tex = device.create_texture(&TextureDescriptor {
            label: Some("FluxWaterfallMap Readback Texture"),
            size: Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: out_fmt,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&Default::default());

        let mut renderer = FluidFluxSandboxRenderer::new(
            &device,
            &queue,
            out_fmt,
            w,
            h,
            FluidFluxPreset::Waterfall,
        )
        .expect("renderer should initialize cleanly");

        let readback_view =
            |r: &mut FluidFluxSandboxRenderer, player: &PlayerController| -> Vec<u8> {
                for _ in 0..3 {
                    r.render_frame(&device, &queue, &out_view, 1.0 / 60.0, player);
                }
                let bytes_per_row = (w * 4).div_ceil(256) * 256;
                let staging = device.create_buffer(&BufferDescriptor {
                    label: Some("Waterfall Pixel Staging"),
                    size: (bytes_per_row * h) as u64,
                    usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut enc = device.create_command_encoder(&Default::default());
                enc.copy_texture_to_buffer(
                    TexelCopyTextureInfo {
                        texture: &out_tex,
                        mip_level: 0,
                        origin: Origin3d::ZERO,
                        aspect: TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(bytes_per_row),
                            rows_per_image: Some(h),
                        },
                    },
                    Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
                queue.submit([enc.finish()]);
                let slice = staging.slice(..);
                slice.map_async(MapMode::Read, |_| {});
                let _ = device.poll(PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(5)),
                });
                let mapped = slice.get_mapped_range().expect("map readback slice");
                let mut rgba = Vec::with_capacity((w * h * 4) as usize);
                for row in 0..h as usize {
                    let start = row * bytes_per_row as usize;
                    rgba.extend_from_slice(&mapped[start..start + (w as usize) * 4]);
                }
                drop(mapped);
                staging.unmap();
                rgba
            };

        let renderer_check_no_cyan = |props: &FernbankWorldPropsPass| {
            assert!(
                !props
                    .opaque_vertices()
                    .iter()
                    .any(|v| (v.metal_emissive[2] - material_kind::EMISSIVE_TECH).abs() < 0.25),
                "FluxWaterfallMap must emit zero EMISSIVE_TECH cyan boxes"
            );
        };
        renderer_check_no_cyan(&renderer.world_props);

        let overlook = PlayerController::from_world(&renderer.active_world);
        let (front_gorge, spillway_view) = if renderer.active_world.extracted_map.is_some() {
            let lip = renderer.active_world.waterfall_site.cliff_lip_pos;
            let low = renderer.active_world.waterfall_lower_water_y;
            let fg_pos = Vec3::new(lip[0] + 0.5, low + 2.2, 49.0);
            let fg_target = Vec3::new(lip[0], low + 6.5, 14.0);
            let fg_dir = (fg_target - (fg_pos + Vec3::Y * 1.65)).normalize();
            let fg = PlayerController {
                pos: fg_pos,
                vel: Vec3::ZERO,
                yaw: fg_dir.x.atan2(-fg_dir.z),
                pitch: fg_dir.y.asin(),
                grounded: true,
                locomotion: LocomotionKind::Ground,
                wade_accum: 0.0,
                water_depth_here: 0.0,
            };
            let sp_pos = Vec3::new(lip[0] - 9.0, lip[1] + 4.5, -24.0);
            let sp_target = Vec3::new(lip[0], lip[1] - 1.0, lip[2] + 3.0);
            let sp_dir = (sp_target - (sp_pos + Vec3::Y * 1.65)).normalize();
            let sp = PlayerController {
                pos: sp_pos,
                vel: Vec3::ZERO,
                yaw: sp_dir.x.atan2(-sp_dir.z),
                pitch: sp_dir.y.asin(),
                grounded: true,
                locomotion: LocomotionKind::Ground,
                wade_accum: 0.0,
                water_depth_here: 0.0,
            };
            (fg, sp)
        } else {
            let fg = PlayerController {
                pos: Vec3::new(1.2, 1.2, 8.5),
                vel: Vec3::ZERO,
                yaw: -0.06,
                pitch: 0.24,
                grounded: true,
                locomotion: LocomotionKind::Ground,
                wade_accum: 0.0,
                water_depth_here: 0.0,
            };
            let sp = PlayerController {
                pos: Vec3::new(0.0, 23.0, -28.0),
                vel: Vec3::ZERO,
                yaw: PI,
                pitch: -0.24,
                grounded: true,
                locomotion: LocomotionKind::Ground,
                wade_accum: 0.0,
                water_depth_here: 0.0,
            };
            (fg, sp)
        };

        let dump_dir = std::env::var_os("FLUID_FLUX_DUMP_DIR").map(PathBuf::from);
        for (name, cam) in [
            ("overlook", &overlook),
            ("front_gorge", &front_gorge),
            ("spillway", &spillway_view),
        ] {
            let rgba = readback_view(&mut renderer, cam);
            if let Some(dir) = &dump_dir {
                std::fs::create_dir_all(dir).expect("create dump dir");
                let img = image::RgbaImage::from_raw(w, h, rgba.clone()).expect("rgba buffer");
                img.save(dir.join(format!("fluid_flux_{name}.png")))
                    .expect("save png");
            }
            if name == "front_gorge" {
                let mut whitewater_px = 0usize;
                let mut neon_cyan_px = 0usize;
                for px in rgba.chunks_exact(4) {
                    let (r, g, b) = (px[0], px[1], px[2]);
                    if r > 155 && g > 155 && b > 155 {
                        whitewater_px += 1;
                    }
                    if g > 175 && b > 175 && r < 70 {
                        neon_cyan_px += 1;
                    }
                }
                assert!(
                    whitewater_px > 2_000,
                    "front gorge view must render rich sunlit aerated whitewater, got {whitewater_px} px"
                );
                assert!(
                    neon_cyan_px < 100,
                    "front gorge view must NOT render neon cyan hologram/boxes, got {neon_cyan_px} px"
                );
            }
        }
        renderer.poll_ring_telemetry();
        assert!(
            renderer.live_stats.alive_particles >= 24_000,
            "FluxWaterfallMap must drive ~24,576 live GPU particles, got {}",
            renderer.live_stats.alive_particles
        );
    }

    #[test]
    fn extracted_world_json_4_fpl_terrains_and_38_fpm_meshes_load_cleanly() {
        let Some(_scene_dir) = discover_fluid_flux_scene_dir() else {
            return;
        };
        let cache = ExtractedSceneCache::get().expect("ExtractedSceneCache must load scene/");
        let counts = &cache.world.counts;
        assert_eq!(counts.maps, 12);
        assert_eq!(cache.world.maps.len(), 12);
        assert_eq!(counts.actors, 957);
        assert_eq!(counts.mesh_parts, 974);
        assert_eq!(counts.ism_instances, 192);
        assert_eq!(counts.ism_components, 9);
        assert_eq!(counts.spline_mesh_components, 190);
        assert_eq!(counts.static_mesh_actors, 539);
        assert_eq!(counts.landscapes, 4);
        assert_eq!(counts.simulation_domains, 12);
        assert_eq!(counts.coastline_domains, 1);
        assert_eq!(counts.flux_surfaces, 15);
        assert_eq!(counts.flux_modifiers, 15);
        assert_eq!(counts.niagara_actors, 67);
        assert_eq!(counts.ocean_waves, 4);

        // Verify all 4 .fpl Landscape heightfields + dimensions + hole clamping + GPU upload arrays
        let expected_fpls = [
            ("terrain.fpl", 190_u32, 127_u32, -50.0_f32, 70.0_f32),
            ("terrain_beach.fpl", 442, 316, -60.0, 6.0),
            ("terrain_island.fpl", 316, 316, -32.0, 5.0),
            ("terrain_coastline.fpl", 2541, 2414, -28.0, 63.0),
        ];
        for (name, ew, eh, min_floor, max_ceil) in expected_fpls {
            let hf = cache
                .terrains
                .get(name)
                .unwrap_or_else(|| panic!("missing .fpl terrain {name}"));
            assert_eq!(
                (hf.width, hf.height),
                (ew, eh),
                "dimensions mismatch on {name}"
            );
            assert!(
                hf.min_y >= min_floor && hf.max_y <= max_ceil,
                "{name} elevation out of range: [{}, {}]",
                hf.min_y,
                hf.max_y
            );
            let h_sample = hf.sample_clamped(0.0, 0.0);
            assert!(h_sample.is_finite(), "{name} sample(0,0) not finite");
        }
        // Explicitly assert terrain_island.fpl hole sentinels are clamped instead of -256.3m drops
        let island_map = cache
            .map_by_name("FluxIslandMap")
            .expect("FluxIslandMap in world.json");
        assert!(island_map.terrain.as_ref().is_some_and(|t| t.has_holes));
        let island_hf = cache
            .terrain_for_map("FluxIslandMap")
            .expect("terrain_island.fpl");
        assert!(island_hf.hole_fallback_y.is_some());
        assert!(island_hf.sample_clamped(-95.0, 155.0) > -31.0);

        // Verify all 38/38 .fpm meshes parse cleanly via parse_fpm_static & push via push_cooked_mesh
        let ids = cache.catalog_mesh_ids();
        assert_eq!(ids.len(), 38, "mesh-index.json must catalog 38 .fpm meshes");
        assert_eq!(cache.world.mesh_catalog.len(), 38);

        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal adapter");
        let (device, _queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("FluidFlux 38-mesh test device"),
            ..Default::default()
        }))
        .expect("wgpu device");
        let mut props =
            FernbankWorldPropsPass::new(&device, HDR_FORMAT, DEPTH_FORMAT).expect("props pass");
        for &mid in &ids {
            let entry = cache
                .mesh_index
                .get(&mid.to_string())
                .unwrap_or_else(|| panic!("missing mesh-index entry for {mid}"));
            assert!(entry.triangles > 0 && entry.vertices > 0 && entry.sections >= 1);
            let cat = cache
                .world
                .mesh_catalog
                .get(&mid.to_string())
                .unwrap_or_else(|| panic!("missing world.json mesh_catalog entry for {mid}"));
            assert!(cat.file.ends_with(".fpm"));
            let _ = (
                &entry.name,
                &entry.path,
                &cat.name,
                &cat.path,
                cat.triangles,
                cat.vertices,
            );
            let mesh = cache
                .parse_exact_fpm(mid)
                .unwrap_or_else(|| panic!("failed to parse meshes/{mid}.fpm"));
            assert!(!mesh.positions.is_empty() && !mesh.indices.is_empty());
            assert!(
                mesh.positions
                    .iter()
                    .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
            );
            let batch = decimate_cooked_mesh_for_batch(&mesh, 400);
            props.push_cooked_mesh(&batch, Mat4::IDENTITY, None, None);
        }
        assert!(props.opaque_vertices().len() > 1_000);
        assert!(
            !props
                .opaque_vertices()
                .iter()
                .any(|v| (v.metal_emissive[2] - material_kind::EMISSIVE_TECH).abs() < 0.25),
            "No extracted .fpm mesh may emit neon cyan"
        );

        // Verify all 4 ActivePresetWorlds align cleanly to world.json + .fpl terrains
        for preset in FluidFluxPreset::ALL {
            let w = ActivePresetWorld::from_preset(preset);
            assert!(w.extracted_map.is_some());
            assert!(
                !w.static_meshes.is_empty(),
                "{preset:?} must load placed StaticMeshActors"
            );
            let cells = w.build_initial_cells();
            assert_eq!(cells.len(), (FLUX_DIM * FLUX_DIM) as usize);
            assert!(cells.iter().filter(|c| c.water_depth > 0.05).count() > 200);
            assert!(
                w.floor_height_at(w.spawn_pos[0], w.spawn_pos[2])
                    .is_finite()
            );
        }
        let wf = ActivePresetWorld::from_preset(FluidFluxPreset::Waterfall);
        assert_eq!(wf.ism_instance_count, 48);
        assert!((wf.domain.center_x - (-39.072949)).abs() < 0.05);
        assert!((wf.waterfall_site.cliff_lip_pos[0] - (-37.10)).abs() < 0.05);
        assert!((wf.waterfall_lower_water_y - (-28.52)).abs() < 0.1);
        let coast = ActivePresetWorld::from_preset(FluidFluxPreset::Coastline);
        assert_eq!(coast.spline_part_count, 50);
        assert!((coast.sea_level_y - 10.0).abs() < 0.1);
        let river = ActivePresetWorld::from_preset(FluidFluxPreset::RiverDynamic);
        assert_eq!(river.ism_instance_count, 96);
        assert!(river.dam_anchor.is_some() && river.rotator_anchor.is_some());
    }

    fn dilate_ref(rgba: &mut [u8], w: u32, h: u32, passes: usize) {
        let wi = w as i32;
        let hi = h as i32;
        let mut scratch = rgba.to_vec();
        for _ in 0..passes {
            scratch.copy_from_slice(rgba);
            for y in 0..hi {
                for x in 0..wi {
                    let idx = ((y * wi + x) * 4) as usize;
                    if scratch[idx + 3] > 2 {
                        continue;
                    }
                    let (mut sr, mut sg, mut sb, mut sa, mut cnt) = (0u32, 0u32, 0u32, 0u32, 0u32);
                    for dy in -1..=1 {
                        let ny = y + dy;
                        if ny < 0 || ny >= hi { continue; }
                        for dx in -1..=1 {
                            let nx = x + dx;
                            if nx < 0 || nx >= wi { continue; }
                            let nidx = ((ny * wi + nx) * 4) as usize;
                            if scratch[nidx + 3] > 2 {
                                sr += u32::from(scratch[nidx]);
                                sg += u32::from(scratch[nidx + 1]);
                                sb += u32::from(scratch[nidx + 2]);
                                sa += u32::from(scratch[nidx + 3]);
                                cnt += 1;
                            }
                        }
                    }
                    if cnt > 0 {
                        rgba[idx] = (sr / cnt) as u8;
                        rgba[idx + 1] = (sg / cnt) as u8;
                        rgba[idx + 2] = (sb / cnt) as u8;
                        rgba[idx + 3] = (sa / cnt) as u8;
                    }
                }
            }
        }
    }

    fn build_mip_ref(base: image::RgbaImage) -> Vec<Vec<u8>> {
        let w = base.width();
        let h = base.height();
        let mip_count = (w.max(h).ilog2() + 1) as usize;
        let mut mips = Vec::with_capacity(mip_count);
        mips.push(base.into_raw());
        let mut to_lin = [0.0_f32; 256];
        for (i, s) in to_lin.iter_mut().enumerate() {
            *s = (i as f32 / 255.0).powf(2.2);
        }
        let mut pw = w;
        let mut ph = h;
        for _ in 1..mip_count {
            let nw = (pw / 2).max(1);
            let nh = (ph / 2).max(1);
            let prev = mips.last().unwrap();
            let mut next = vec![0u8; (nw * nh * 4) as usize];
            for y in 0..nh {
                let sy0 = (y * 2).min(ph - 1);
                let sy1 = (y * 2 + 1).min(ph - 1);
                for x in 0..nw {
                    let sx0 = (x * 2).min(pw - 1);
                    let sx1 = (x * 2 + 1).min(pw - 1);
                    let (mut lr, mut lg, mut lb, mut la) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for (px, py) in [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)] {
                        let off = ((py * pw + px) * 4) as usize;
                        lr += to_lin[prev[off] as usize];
                        lg += to_lin[prev[off + 1] as usize];
                        lb += to_lin[prev[off + 2] as usize];
                        la += f32::from(prev[off + 3]) * (1.0 / 255.0);
                    }
                    let o = ((y * nw + x) * 4) as usize;
                    next[o] = ((lr * 0.25).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    next[o + 1] = ((lg * 0.25).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    next[o + 2] = ((lb * 0.25).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    next[o + 3] = ((la * 0.25 * 255.0) + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
            mips.push(next);
            pw = nw;
            ph = nh;
        }
        mips
    }

    #[test]
    fn dilate_and_mip_chain_match_reference_bitwise() {
        for (w, h) in [(64u32, 48u32), (37, 29)] {
            let mut a = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let dx = x as i32 - (w / 2) as i32;
                    let dy = y as i32 - (h / 2) as i32;
                    if dx * dx + dy * dy < ((w.min(h) / 3) as i32).pow(2) {
                        let o = ((y * w + x) * 4) as usize;
                        a[o] = (x * 7) as u8;
                        a[o + 1] = (y * 11) as u8;
                        a[o + 2] = ((x + y) * 5) as u8;
                        a[o + 3] = 200;
                    }
                }
            }
            let mut b = a.clone();
            dilate_ref(&mut a, w, h, 8);
            dilate_zero_alpha_rgb(&mut b, w, h, 8);
            assert_eq!(a, b, "dilate parity ({w},{h})");
        }
        let raw: Vec<u8> = (0..64 * 64 * 4usize).map(|i| (i.wrapping_mul(97) ^ (i >> 2)) as u8).collect();
        let img = image::RgbaImage::from_raw(64, 64, raw).unwrap();
        let r = build_mip_ref(img.clone());
        let o = build_decoded_mip_chain(img, false, true, false, false);
        assert_eq!(o.mip_levels, r);
    }
}
