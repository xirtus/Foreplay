// SPDX-License-Identifier: MPL-2.0
//! Foreplay FluidFlux v2 — Real Extracted 4K PBR + Shadow Map + Raymarched SSR + Depth-Tested
//! Refraction + Volumetric Soft-Depth Waterfall + 4×2 Flipbook Niagara Renderer (`MPL-2.0`).
//!
//! Usage:
//!   cargo run --release -p foreplay-player --bin fluid_flux_v2 -- --capture <DIR>
//!   cargo run --release -p foreplay-player --bin fluid_flux_v2

#![allow(deprecated)]

#[allow(dead_code)]
#[path = "../fernbank_waterfall.rs"]
mod fernbank_waterfall;
#[allow(dead_code)]
#[path = "../fernbank_world_props.rs"]
mod fernbank_world_props;
#[allow(dead_code)]
#[path = "../fluid_flux_mannequin.rs"]
mod fluid_flux_mannequin;
#[allow(dead_code)]
#[path = "../fluid_flux_pbr.rs"]
mod fluid_flux_pbr;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use fernbank_waterfall::WaterfallCliffSite;
use fernbank_world_props::{CookedPropMesh, parse_fpm_static};
use fluid_flux_mannequin::{MannyPose, build_manny_meshes};
use fluid_flux_pbr::{
    FluidFluxEnvTextures, FluidFluxFullPbrProps, MESH_ID_MANNY_JOINTS, MESH_ID_MANNY_SHELL,
    SHADOW_MAP_SIZE, load_png_rgba8,
};
use foreplay_audio::{
    AudioListener3D, CpalAudioDriver, FluidAudioCellSample, FluidAudioConfig, FluidFluxAudioBank,
    FluidFluxSpatialAudio,
};
use foreplay_physics::fluid_buoyancy::FloatingRigidBody;
use foreplay_render::fluid_flip_gpu::{
    FlipGridConfig, FlipParticlePhase, FluidFlipGpu, GpuFlipParticle,
};
use foreplay_render::fluid_flux_exact_gpu::{
    FluidFluxExactConfig, FluidFluxExactGpu, FluxAsyncQueryPoint, FluxAsyncQueryRing,
    FluxCausticsGpu, FluxExactModifier, FluxInteractionRippleConfig, FluxInteractionRippleGpu,
    FluxInverseMaskGpu, FluxInverseVolumePrimitive, FluxNormalMapGpu, eval_inverse_sdf_cpu,
};
use foreplay_render::fluid_flux_gpu::{
    CoastlineCurlConfig, CoastlineCurlGpu, FluidFluxGpu, FluidFluxGpuConfig, GpuFluxCell,
    bake_mesh_heights_into_swe_bed,
};
use foreplay_render::fluid_particles_gpu::{
    FluidParticle, FluidParticleEmitter, FluidParticleKind, FluidParticlesConfig,
    FluidParticlesGpu, FluidParticlesNiagaraParams, FluidRockLedgeCollider, SweSplashFieldDesc,
    build_initial_fluid_particles,
};
use foreplay_render::fluid_ssfr_gpu::{FluidSsfrCamera, FluidSsfrConfig, FluidSsfrGpu};
use foreplay_render::ifft_ocean::{
    IfftCascadeParams, IfftGridSize, IfftOceanConfig, IfftOceanGpu, IfftOceanReadback,
};
use foreplay_sim::fluid_ecs::{SwimmingAvatarController, SwimmingMode};
use serde::Deserialize;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const HDR_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
const DEPTH_FORMAT: TextureFormat = TextureFormat::Depth32Float;
const FLUX_DIM: u32 = 512;
const FLUX_SUBSTEPS: u32 = 4;
const FIXED_SIM_DT: f32 = 1.0 / 60.0;
/// Shader time of the still captures (`--capture`); `--verify-motion` then advances from it.
const CAPTURE_SIM_T: f32 = 2.4;

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn discover_scene_dir() -> Option<PathBuf> {
    for rel in [
        PathBuf::from("port_mounts/port-archives/fluid-flux/scene"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/fluid-flux/scene"),
    ] {
        if rel.join("world.json").is_file() {
            return Some(rel);
        }
    }
    None
}

// ============================================================================
// 1. Extracted UE5 Landscape (.fpl) + World JSON + Full-Detail .fpm Loader
// ============================================================================

#[derive(Clone, Debug)]
struct FplHeightfield {
    width: usize,
    height: usize,
    origin: [f64; 3],
    spacing: [f64; 3],
    heights: Vec<u16>,
    hole_fallback_y: Option<f32>,
    x_min: f32,
    x_max: f32,
    z_min: f32,
    z_max: f32,
}

impl FplHeightfield {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 64 || &bytes[0..8] != b"FPUE5LND" {
            return None;
        }
        let f64_at = |o: usize| -> Option<f64> {
            Some(f64::from_le_bytes(bytes.get(o..o + 8)?.try_into().ok()?))
        };
        let u32_at = |o: usize| -> Option<u32> {
            Some(u32::from_le_bytes(bytes.get(o..o + 4)?.try_into().ok()?))
        };
        let ux = f64_at(8)?;
        let uy = f64_at(16)?;
        let uz = f64_at(24)?;
        let sx_ue = f64_at(32)?;
        let sy_ue = f64_at(40)?;
        let sz_ue = f64_at(48)?;
        let origin = [uy * 0.01, uz * 0.01, -ux * 0.01];
        let spacing = [sx_ue * 0.01, sy_ue * 0.01, sz_ue * 0.01 / 128.0];
        let width = u32_at(56)? as usize;
        let height = u32_at(60)? as usize;
        if width < 2
            || height < 2
            || !spacing[0].is_finite()
            || spacing[0] <= 0.0
            || spacing[1] <= 0.0
        {
            return None;
        }
        let count = width.checked_mul(height)?;
        let data_bytes = bytes.get(64..64 + count * 2)?;
        let mut heights = Vec::with_capacity(count);
        let mut has_zero = false;
        let mut min_nonzero = u16::MAX;
        for chunk in data_bytes.chunks_exact(2) {
            let v = u16::from_le_bytes([chunk[0], chunk[1]]);
            if v == 0 {
                has_zero = true;
            } else if v < min_nonzero {
                min_nonzero = v;
            }
            heights.push(v);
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
        let x_a = origin[0] as f32;
        let x_b = (origin[0] + ((height - 1) as f64) * spacing[1]) as f32;
        let z_a = origin[2] as f32;
        let z_b = (origin[2] - ((width - 1) as f64) * spacing[0]) as f32;
        Some(Self {
            width,
            height,
            origin,
            spacing,
            heights,
            hole_fallback_y,
            x_min: x_a.min(x_b),
            x_max: x_a.max(x_b),
            z_min: z_a.min(z_b),
            z_max: z_a.max(z_b),
        })
    }

    fn elev_idx(&self, ix: usize, iy: usize) -> f32 {
        let cx = ix.min(self.width - 1);
        let cy = iy.min(self.height - 1);
        let raw = self.heights[cy * self.width + cx];
        if raw == 0 {
            if let Some(fb) = self.hole_fallback_y {
                return fb;
            }
        }
        (self.origin[1] + ((raw as f64) - 32768.0) * self.spacing[2]) as f32
    }

    fn sample_clamped(&self, x: f32, z: f32) -> f32 {
        if self.heights.is_empty() || self.width < 2 || self.height < 2 {
            return 0.0;
        }
        let fx =
            ((x as f64 - self.origin[0]) / self.spacing[1]).clamp(0.0, (self.height - 1) as f64);
        let fz =
            ((self.origin[2] - z as f64) / self.spacing[0]).clamp(0.0, (self.width - 1) as f64);
        let iy0 = (fx.floor() as usize).min(self.height - 2);
        let ix0 = (fz.floor() as usize).min(self.width - 2);
        let iy1 = iy0 + 1;
        let ix1 = ix0 + 1;
        let ty = (fx - iy0 as f64) as f32;
        let tx = (fz - ix0 as f64) as f32;
        let h00 = self.elev_idx(ix0, iy0);
        let h10 = self.elev_idx(ix1, iy0);
        let h01 = self.elev_idx(ix0, iy1);
        let h11 = self.elev_idx(ix1, iy1);
        if tx + ty <= 1.0 {
            h00 + tx * (h10 - h00) + ty * (h01 - h00)
        } else {
            h11 + (1.0 - tx) * (h01 - h11) + (1.0 - ty) * (h10 - h11)
        }
    }

    fn world_bounds(&self) -> [f32; 4] {
        [self.x_min, self.x_max, self.z_min, self.z_max]
    }

    fn build_gpu_grid(&self, bounds: [f32; 4], w: u32, h: u32) -> Vec<f32> {
        let [x0, x1, z0, z1] = bounds;
        let mut out = Vec::with_capacity((w * h) as usize);
        for iz in 0..h {
            let z = z0 + (iz as f32 / (h - 1).max(1) as f32) * (z1 - z0);
            for ix in 0..w {
                let x = x0 + (ix as f32 / (w - 1).max(1) as f32) * (x1 - x0);
                out.push(self.sample_clamped(x, z));
            }
        }
        out
    }
}

#[derive(Deserialize)]
struct WorldJson {
    maps: Vec<MapJson>,
}

#[derive(Deserialize)]
struct MapJson {
    name: String,
    terrain: Option<TerrainRefJson>,
    actors: Vec<ActorJson>,
}

#[derive(Deserialize)]
struct TerrainRefJson {
    fpl_file: String,
}

#[derive(Deserialize)]
struct ActorJson {
    #[serde(default)]
    class: String,
    #[serde(default)]
    parts: Vec<PartJson>,
}

#[derive(Deserialize)]
struct TransformJson {
    matrix_fp: [f32; 16],
}

#[derive(Deserialize)]
struct SplineJson {
    start_pos_m: [f32; 3],
    start_tangent_m: [f32; 3],
    end_pos_m: [f32; 3],
    end_tangent_m: [f32; 3],
    #[serde(default = "default_up_dir")]
    spline_up_dir_fp: [f32; 3],
}

fn default_up_dir() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

#[derive(Deserialize)]
struct PartJson {
    #[serde(default)]
    mesh_id: Option<u32>,
    #[serde(default)]
    hidden: bool,
    #[serde(default)]
    transform: Option<TransformJson>,
    #[serde(default)]
    instances: Option<Vec<IsmInstanceJson>>,
    #[serde(default)]
    spline: Option<SplineJson>,
}

#[derive(Deserialize)]
struct IsmInstanceJson {
    matrix_fp: [f32; 16],
}

fn is_glass_mesh(mesh_id: u32) -> bool {
    matches!(mesh_id, 454 | 456 | 458 | 464)
}

fn should_render_part(actor_class: &str, mesh_id: u32) -> bool {
    // Glass panes (454/456/458/464) render in the dedicated translucent M_FogVolumeGlass pass;
    // custom-depth / cutout helpers (455/465) and tunnel spline frames (463, deformed per spline) are handled separately.
    if mesh_id >= 1_000_000
        || matches!(
            mesh_id,
            272 | 273 | 454 | 455 | 456 | 458 | 463 | 464 | 465 | 488 | 489 | 490 | 612..=621
        )
    {
        return false;
    }
    if actor_class.starts_with("BP_FluxSurface")
        || actor_class.starts_with("BP_FluxSimulation")
        || actor_class.starts_with("BP_FluxCoastline")
        || actor_class.starts_with("BP_FluxInteraction")
        || actor_class.starts_with("BP_FluxModifier")
        || actor_class.starts_with("BP_FluxOceanWave")
        || actor_class.starts_with("BP_FluxNiagara")
    {
        return false;
    }
    true
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlassVert {
    pos: [f32; 3],
    _p0: f32,
    normal: [f32; 3],
    kind: f32, // 0.0 = underwater tunnel/sphere glass, 1.0 = aquarium cutaway section glass
}

impl GlassVert {
    const LAYOUT: VertexBufferLayout<'static> = VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as BufferAddress,
        step_mode: VertexStepMode::Vertex,
        attributes: &[
            VertexAttribute {
                format: VertexFormat::Float32x4,
                offset: 0,
                shader_location: 0,
            },
            VertexAttribute {
                format: VertexFormat::Float32x4,
                offset: 16,
                shader_location: 1,
            },
        ],
    };
}

/// Evaluate UE 5.9 Cubic Hermite Spline at parameter `t in [0, 1]`, returning `(world_pos, tangent, right, up)`.
fn eval_hermite_frame(actor_mat: Mat4, sp: &SplineJson, t: f32) -> (Vec3, Vec3, Vec3, Vec3) {
    let t = t.clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let p0 = Vec3::from_array(sp.start_pos_m);
    let m0 = Vec3::from_array(sp.start_tangent_m);
    let p1 = Vec3::from_array(sp.end_pos_m);
    let m1 = Vec3::from_array(sp.end_tangent_m);
    let local_p = p0 * (2.0 * t3 - 3.0 * t2 + 1.0)
        + m0 * (t3 - 2.0 * t2 + t)
        + p1 * (-2.0 * t3 + 3.0 * t2)
        + m1 * (t3 - t2);
    let local_dp = p0 * (6.0 * t2 - 6.0 * t)
        + m0 * (3.0 * t2 - 4.0 * t + 1.0)
        + p1 * (-6.0 * t2 + 6.0 * t)
        + m1 * (3.0 * t2 - 2.0 * t);
    let world_p = actor_mat.transform_point3(local_p);
    let fwd = actor_mat.transform_vector3(local_dp).normalize_or(Vec3::Z);
    let up_ref = actor_mat
        .transform_vector3(Vec3::from_array(sp.spline_up_dir_fp))
        .normalize_or(Vec3::Y);
    let right = up_ref.cross(fwd).normalize_or(Vec3::X);
    let up = fwd.cross(right).normalize_or(Vec3::Y);
    (world_p, fwd, right, up)
}

/// Deform an extracted `.fpm` tunnel mesh (`463` frame or `464` glass) along UE 5.9's Cubic Hermite Spline!
fn deform_spline_mesh_into(
    base: &CookedPropMesh,
    actor_mat: Mat4,
    sp: &SplineJson,
    out_pos: &mut Vec<[f32; 3]>,
    out_nrm: &mut Vec<[f32; 3]>,
    out_uv: &mut Vec<[f32; 2]>,
    out_idx: &mut Vec<u32>,
) {
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    for p in &base.positions {
        z_min = z_min.min(p[2]);
        z_max = z_max.max(p[2]);
    }
    let z_span = (z_max - z_min).max(1e-3);
    let v_base = out_pos.len() as u32;
    for i in 0..base.positions.len() {
        let lp = base.positions[i];
        let ln = base.normals[i];
        let t = ((lp[2] - z_min) / z_span).clamp(0.0, 1.0);
        let (c, fwd, right, up) = eval_hermite_frame(actor_mat, sp, t);
        let wp = c + right * lp[0] + up * lp[1];
        let wn = (right * ln[0] + up * ln[1] + fwd * ln[2]).normalize_or(up);
        out_pos.push(wp.to_array());
        out_nrm.push(wn.to_array());
        out_uv.push(base.uvs[i]);
    }
    for &ix in &base.indices {
        out_idx.push(v_base + ix);
    }
}

struct SceneCache {
    scene_dir: PathBuf,
    world: WorldJson,
    terrains: HashMap<String, Arc<FplHeightfield>>,
    meshes: HashMap<u32, Arc<CookedPropMesh>>,
}

impl SceneCache {
    fn load() -> Result<Self, String> {
        let scene_dir = discover_scene_dir().ok_or("fluid-flux scene/world.json not found")?;
        let text = std::fs::read_to_string(scene_dir.join("world.json"))
            .map_err(|e| format!("read world.json: {e}"))?;
        let world: WorldJson =
            serde_json::from_str(&text).map_err(|e| format!("parse world.json: {e}"))?;
        let mut terrains = HashMap::new();
        for fpl in [
            "terrain.fpl",
            "terrain_beach.fpl",
            "terrain_coastline.fpl",
            "terrain_island.fpl",
        ] {
            let p = scene_dir.join(fpl);
            if let Ok(bytes) = std::fs::read(&p)
                && let Some(hf) = FplHeightfield::parse(&bytes)
            {
                terrains.insert(fpl.to_string(), Arc::new(hf));
            }
        }
        Ok(Self {
            scene_dir,
            world,
            terrains,
            meshes: HashMap::new(),
        })
    }

    fn exact_mesh(&mut self, mesh_id: u32) -> Option<Arc<CookedPropMesh>> {
        if let Some(m) = self.meshes.get(&mesh_id) {
            return Some(Arc::clone(m));
        }
        let bytes = std::fs::read(self.scene_dir.join(format!("meshes/{mesh_id}.fpm"))).ok()?;
        let parsed = parse_fpm_static(&bytes)?;
        let arc = Arc::new(parsed);
        self.meshes.insert(mesh_id, Arc::clone(&arc));
        Some(arc)
    }
}

// ============================================================================
// 2. Four Canonical FluidFlux Showcase Presets
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Preset {
    Waterfall,
    Coastline,
    Beach,
    RiverDynamic,
    Underwater,
    Island,
    Ocean,
    RiverStatic,
    Section,
    Buoyancy,
    InverseTube,
}

/// Exact UE 5.9 `MI_WaterfallOver` & `CP_RiverGrey_01` physical optics constants (m / unitless).
#[cfg_attr(not(test), allow(dead_code))]
const MI_WF_SURF_ABSORPTION0_M: [f32; 3] = [0.80, 1.60, 3.50]; // SurfaceAbsorption0 = (80, 160, 350) cm
#[cfg_attr(not(test), allow(dead_code))]
const CP_RIVER_GREY_ABSORPTION_M: [f32; 4] = [2.15, 2.00, 1.50, 1.80]; // Absorption = (215, 200, 150, 1.8)
#[cfg_attr(not(test), allow(dead_code))]
const CP_RIVER_GREY_SCATTERING: [f32; 4] = [0.80, 1.00, 1.10, 0.00015]; // Scattering = (0.8, 1.0, 1.1, 0.00015)

impl Preset {
    const ALL: [Self; 11] = [
        Self::Waterfall,
        Self::Coastline,
        Self::Beach,
        Self::RiverDynamic,
        Self::Underwater,
        Self::Island,
        Self::Ocean,
        Self::RiverStatic,
        Self::Section,
        Self::Buoyancy,
        Self::InverseTube,
    ];

    const fn map_name(self) -> &'static str {
        match self {
            Self::Waterfall => "FluxWaterfallMap",
            Self::Coastline => "FluxCoastlineMap",
            Self::Beach => "FluxBeachMap",
            Self::RiverDynamic => "FluxRiverDynamicMap",
            Self::Underwater => "FluxUnderwaterMap",
            Self::Island => "FluxIslandMap",
            Self::Ocean => "FluxOceanMap",
            Self::RiverStatic => "FluxRiverStaticMeshMap",
            Self::Section => "FluxSectionMap",
            Self::Buoyancy => "UseCase_01_Buoyancy",
            Self::InverseTube => "UseCase_02_InverseTube",
        }
    }

    const fn world_map_name(self) -> &'static str {
        match self {
            Self::Underwater => "FluxBeachMap",
            _ => self.map_name(),
        }
    }

    const fn id_f32(self) -> f32 {
        match self {
            Self::Waterfall => 0.0,
            Self::Coastline => 1.0,
            Self::Beach | Self::Underwater | Self::Buoyancy | Self::InverseTube => 2.0,
            Self::RiverDynamic | Self::RiverStatic => 3.0,
            Self::Island | Self::Ocean => 1.0,
            Self::Section => 4.0,
        }
    }

    const fn uses_ocean_ifft(self) -> bool {
        matches!(
            self,
            Self::Coastline
                | Self::Beach
                | Self::Underwater
                | Self::Island
                | Self::Ocean
                | Self::InverseTube
        )
    }

    /// Per-map look selector carried in `cam_dry_flags.w` (sky / weather / open-water wave model):
    /// 0 = default, 1 = Ocean (storm sea, rain), 2 = Coastline (clear, coastline waves), 3 = Beach (storm fog,
    /// rain), 4 = RiverDynamic (haze, rain), 5 = Island (clear haze). Matches the oracle_mac_hq captures.
    const fn look_variant(self) -> f32 {
        match self {
            Self::Ocean => 1.0,
            Self::Coastline => 2.0,
            Self::Beach => 3.0,
            Self::RiverDynamic => 4.0,
            Self::Island => 5.0,
            _ => 0.0,
        }
    }

    fn sun_dir(self) -> Vec3 {
        match self {
            Self::Waterfall => Vec3::new(0.54, 0.72, 0.43).normalize(),
            Self::Coastline => Vec3::new(0.48, 0.76, -0.44).normalize(),
            Self::Beach | Self::Underwater => Vec3::new(0.54, 0.74, -0.41).normalize(),
            Self::RiverDynamic | Self::RiverStatic => Vec3::new(0.50, 0.74, 0.45).normalize(),
            Self::Island => Vec3::new(0.56, 0.72, -0.40).normalize(),
            Self::Ocean => Vec3::new(0.42, 0.68, -0.60).normalize(),
            Self::Section => Vec3::new(0.52, 0.76, 0.38).normalize(),
            Self::Buoyancy => Vec3::new(0.45, 0.78, 0.43).normalize(),
            Self::InverseTube => Vec3::new(0.44, 0.80, -0.40).normalize(),
        }
    }

    /// Natural FluidFlux `PDA_FluxSurfacePreset_C` + `MI_WaterfallOver` + `CP_RiverGrey_01` optics
    #[cfg_attr(not(test), allow(dead_code))]
    const fn optical_params(self) -> ([f32; 4], [f32; 4]) {
        match self {
            Self::Waterfall => (
                [
                    1.0 / MI_WF_SURF_ABSORPTION0_M[0],
                    1.0 / MI_WF_SURF_ABSORPTION0_M[1],
                    1.0 / MI_WF_SURF_ABSORPTION0_M[2],
                    CP_RIVER_GREY_ABSORPTION_M[3],
                ],
                [
                    CP_RIVER_GREY_SCATTERING[0] * 0.025,
                    CP_RIVER_GREY_SCATTERING[1] * 0.115,
                    CP_RIVER_GREY_SCATTERING[2] * 0.135,
                    0.72,
                ],
            ),
            Self::Coastline | Self::Island => {
                ([1.28, 0.42, 0.22, 1.90], [0.022, 0.148, 0.195, 0.86])
            }
            Self::Beach | Self::Underwater | Self::InverseTube => {
                ([0.92, 0.27, 0.18, 1.72], [0.024, 0.175, 0.195, 0.76])
            }
            Self::Ocean => ([1.42, 0.52, 0.26, 1.92], [0.008, 0.056, 0.118, 0.92]),
            Self::RiverDynamic | Self::RiverStatic => {
                ([1.08, 0.36, 0.22, 1.78], [0.022, 0.118, 0.145, 0.82])
            }
            Self::Section | Self::Buoyancy => {
                ([0.88, 0.26, 0.17, 1.65], [0.030, 0.195, 0.225, 0.80])
            }
        }
    }

    /// (`IterationsPerSecond`, `IterationsPerFrameMax`) of the map's `BP_FluxSimulationDomain`, from
    /// `oracle_mac_hq/<Map>_meta.json` `sim_audit`. Coastline and Ocean have no UE domain and Underwater /
    /// RiverStatic no meta file; they keep the rate of the config they borrow and the most common cap.
    const fn sim_clock(self) -> (u32, u32) {
        match self {
            Self::Waterfall
            | Self::Beach
            | Self::Section
            | Self::Coastline
            | Self::Ocean
            | Self::Underwater => (120, 3),
            Self::Island => (140, 3),
            Self::RiverDynamic | Self::RiverStatic => (150, 3),
            Self::Buoyancy => (166, 8),
            Self::InverseTube => (180, 4),
        }
    }

    /// SingleLayerWater inputs from the map's `PDA_FluxSurfacePreset` colour presets, converted from UE cm to
    /// metres (`MF_SingleLayerWater`: absorption distance = Absorption.rgb * a, sigma_s = Scattering.rgb * a,
    /// ColorScaleBehindWater = Behind.rgb * a). Values: `reports/params.md` sections 1, 4 and 5.
    const fn water_optics(self) -> WaterOptics {
        const NO_SHORE: Option<ShoreOptics> = None;
        match self {
            // CP_OceanBlue_02; MI_WaterfallOver SurfaceOverlayAlpha = 0.04.
            Self::Waterfall => WaterOptics {
                absorption_m: [4.9, 12.6, 24.5],
                sigma_s: [0.00075, 0.00375, 0.0045],
                color_behind: [0.65, 0.78, 0.7475],
                overlay: [0.15, 0.30, 0.45],
                overlay_alpha: 0.04,
                shore: NO_SHORE,
            },
            // CP_OceanBlue_07 with the CP_ShoreGreen_06 shoreline preset.
            Self::Coastline => WaterOptics {
                absorption_m: [2.86, 14.29, 33.33],
                sigma_s: [0.0007, 0.0021, 0.0025],
                color_behind: [0.45, 0.48, 0.50],
                overlay: [0.09, 0.18, 0.20],
                overlay_alpha: 0.1,
                shore: Some(ShoreOptics {
                    absorption_m: [11.7, 52.0, 117.0],
                    sigma_s: [0.0014, 0.0080, 0.0130],
                    color_behind: [1.152, 1.2, 1.056],
                    // FluxCoastlineMap BP_FluxOceanWave ShoreColorHeight = 1200 cm (FLUIDFLUX_EXHAUSTION_SPEC.md
                    // section 2). Negative = fs_water squares the weight (see shore_w there).
                    blend_depth_m: -12.0,
                }),
            },
            // CP_OceanBlue_07.
            Self::Ocean => WaterOptics {
                absorption_m: [2.86, 14.29, 33.33],
                sigma_s: [0.0007, 0.0021, 0.0025],
                color_behind: [0.45, 0.48, 0.50],
                overlay: [0.09, 0.18, 0.20],
                overlay_alpha: 0.1,
                shore: NO_SHORE,
            },
            // CP_OceanBlue_05.
            Self::Island => WaterOptics {
                absorption_m: [4.8, 10.0, 14.0],
                sigma_s: [0.0020, 0.0036, 0.0040],
                color_behind: [0.675, 0.75, 0.75],
                overlay: [0.09, 0.18, 0.20],
                overlay_alpha: 0.1,
                shore: NO_SHORE,
            },
            // The map lists only CP_ShoreDirt_02; it is taken as the shoreline preset over the MI_OceanOver_*
            // SurfaceAbsorption0 / SurfaceScattering0 overrides (which slot it fills is not recorded).
            Self::Beach | Self::Underwater | Self::InverseTube => WaterOptics {
                absorption_m: [7.2, 15.6, 42.0],
                sigma_s: [0.0010, 0.0022, 0.0030],
                color_behind: [0.63, 0.54, 0.45],
                overlay: [0.0, 0.0, 0.0],
                overlay_alpha: 0.1,
                shore: Some(ShoreOptics {
                    absorption_m: [2.5, 2.8, 2.2],
                    sigma_s: [0.0232, 0.0241, 0.0241],
                    color_behind: [0.35, 0.35, 0.28],
                    blend_depth_m: WaterOptics::SHORE_BLEND_DEPTH_M,
                }),
            },
            // CP_RiverGrey_03.
            Self::RiverDynamic | Self::RiverStatic => WaterOptics {
                absorption_m: [2.2, 2.2, 1.54],
                sigma_s: [0.0120, 0.0120, 0.0030],
                color_behind: [0.5225, 0.55, 0.4675],
                overlay: [0.20, 0.198, 0.137],
                overlay_alpha: 0.1,
                shore: NO_SHORE,
            },
            // No preset recorded for these maps: M_FluxSurfaceOver graph defaults (SurfaceAbsorption0 etc.).
            Self::Section | Self::Buoyancy => WaterOptics {
                absorption_m: [2.1, 5.4, 9.9],
                sigma_s: [0.0060, 0.0090, 0.0120],
                color_behind: [0.63, 0.54, 0.45],
                overlay: [0.0, 0.0, 0.0],
                overlay_alpha: 0.1,
                shore: NO_SHORE,
            },
        }
    }

    /// Canonical scenic camera (eye, target) framing each FluidFlux map's real UE 5.9 landmarks!
    fn camera_pose(self) -> (Vec3, Vec3) {
        match self {
            Self::Waterfall => (Vec3::new(-31.5, -18.5, 68.5), Vec3::new(-37.1, -9.5, 16.0)),
            // oracle_mac_hq/FluxCoastlineMap_meta.json: eye_ue_cm / tgt_ue_cm -> (y, z, -x) / 100.
            Self::Coastline => (Vec3::new(56.0, 15.5, 62.0), Vec3::new(38.0, 9.5, 28.0)),
            Self::Beach => (Vec3::new(-18.8, 2.2, 45.9), Vec3::new(14.0, -0.4, 24.0)),
            Self::RiverDynamic => (Vec3::new(-29.5, 9.2, -10.0), Vec3::new(-19.5, -1.8, 14.0)),
            Self::Underwater => (Vec3::new(0.5, -1.65, 34.5), Vec3::new(10.5, 1.35, 22.0)),
            Self::Island => (Vec3::new(-68.0, 18.0, 62.0), Vec3::new(-24.0, 0.5, 12.0)),
            Self::Ocean => (Vec3::new(-22.0, 6.5, 11.0), Vec3::new(6.0, -0.5, 22.0)),
            Self::RiverStatic => (Vec3::new(-34.2, 4.8, -5.5), Vec3::new(-36.8, -0.4, 34.0)),
            Self::Section => (Vec3::new(15.5, 5.8, -21.5), Vec3::new(0.0, 2.7, 0.0)),
            Self::Buoyancy => (Vec3::new(23.5, 9.6, 26.5), Vec3::new(23.5, 2.0, 7.5)),
            Self::InverseTube => (
                Vec3::new(10.062, 3.396, 30.449),
                Vec3::new(14.463, 2.114, 21.618),
            ),
        }
    }

    /// Domain center, cell size, sea/water level, waterfall site (exact UE 5.9 world.json coordinates)
    fn domain_spec(self) -> ([f32; 2], f32, f32, Option<WaterfallCliffSite>) {
        match self {
            Self::Waterfall => {
                let site = WaterfallCliffSite {
                    cliff_lip_pos: [-37.1, 7.6, 3.0],
                    plunge_pool_pos: [-37.1, -28.6, 34.8],
                    drop_height_m: 36.2,
                    cascade_width_m: 14.0,
                    outward_dir: [0.0, 0.0, 1.0],
                    lip_exit_speed_mps: 6.2,
                    gravity_mps2: 9.81,
                };
                ([-37.1, 38.0], 0.24, -28.6, Some(site))
            }
            Self::Coastline => ([62.0, 34.0], 0.25, 9.65, None),
            // Beach: the oracle shore shot shows the foreground sand bar dry between swash surges.
            Self::Beach => ([4.0, 24.0], 0.20, -0.42, None),
            Self::Underwater => ([4.0, 24.0], 0.20, 0.0, None),
            Self::RiverDynamic => ([-30.0, 12.0], 0.22, -0.05, None),
            Self::Island => ([-29.3, 14.0], 0.36, 0.0, None),
            Self::Ocean => ([-4.0, 4.0], 0.28, 0.0, None),
            Self::RiverStatic => ([-37.6, 25.3], 0.22, 0.10, None),
            Self::Section => ([0.0, 0.0], 0.05, 4.7, None),
            Self::Buoyancy => ([23.5, 8.5], 0.11, 2.65, None),
            Self::InverseTube => ([-6.5, 23.3], 0.24, 5.8, None),
        }
    }
}

// ============================================================================
// 3. WGSL Shaders: Shadows + Triplanar PBR Terrain + Depth-Tested SSR Water +
//    Volumetric Soft-Depth Refracting Waterfall + AgX HDR Post
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GridVert {
    xz_meta: [f32; 4],
}

impl GridVert {
    const LAYOUT: VertexBufferLayout<'static> = VertexBufferLayout {
        array_stride: 16,
        step_mode: VertexStepMode::Vertex,
        attributes: &[VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: VertexFormat::Float32x4,
        }],
    };
}

/// `*Shoreline` colour slots of `MF_SingleLayerWater` (`MF_Lerp3Vecto3` blends them in by the Shoreline weight).
#[derive(Clone, Copy, Debug)]
struct ShoreOptics {
    absorption_m: [f32; 3],
    sigma_s: [f32; 3],
    color_behind: [f32; 3],
    /// Water depth (m) over which the shoreline preset fades out; a negative value asks the shader for the
    /// squared (faster) falloff over `-blend_depth_m`.
    blend_depth_m: f32,
}

/// Per-map water volume and overlay colours fed to `fs_water`.
#[derive(Clone, Copy, Debug)]
struct WaterOptics {
    absorption_m: [f32; 3],
    sigma_s: [f32; 3],
    color_behind: [f32; 3],
    overlay: [f32; 3],
    overlay_alpha: f32,
    shore: Option<ShoreOptics>,
}

impl WaterOptics {
    /// Default water depth over which the shoreline preset fades out. UE drives the Shoreline weight from the baked
    /// coastline distance map (ShoreColorDistance / ShoreColorHeight); depth is the stand-in available here.
    const SHORE_BLEND_DEPTH_M: f32 = 3.0;

    const fn absorption(self) -> [f32; 4] {
        [
            self.absorption_m[0],
            self.absorption_m[1],
            self.absorption_m[2],
            0.0,
        ]
    }

    const fn scatter(self) -> [f32; 4] {
        [
            self.sigma_s[0],
            self.sigma_s[1],
            self.sigma_s[2],
            self.overlay_alpha,
        ]
    }

    const fn color_behind(self) -> [f32; 4] {
        [
            self.color_behind[0],
            self.color_behind[1],
            self.color_behind[2],
            0.0,
        ]
    }

    const fn overlay(self) -> [f32; 4] {
        [self.overlay[0], self.overlay[1], self.overlay[2], 0.0]
    }

    const fn shore_absorption(self) -> [f32; 4] {
        match self.shore {
            Some(sh) => [
                sh.absorption_m[0],
                sh.absorption_m[1],
                sh.absorption_m[2],
                sh.blend_depth_m,
            ],
            None => [1.0, 1.0, 1.0, 0.0],
        }
    }

    const fn shore_scatter(self) -> [f32; 4] {
        match self.shore {
            Some(sh) => [sh.sigma_s[0], sh.sigma_s[1], sh.sigma_s[2], 0.0],
            None => [0.0; 4],
        }
    }

    const fn shore_behind(self) -> [f32; 4] {
        match self.shore {
            Some(sh) => [
                sh.color_behind[0],
                sh.color_behind[1],
                sh.color_behind[2],
                0.0,
            ],
            None => [0.0; 4],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SceneUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    eye_time: [f32; 4],
    sun_surge: [f32; 4],
    preset_meta: [f32; 4], // x=preset, y=ifft_blend, z=has_landscape, w=water_y
    absorption: [f32; 4],  // rgb=absorption distance (m)
    scatter: [f32; 4],     // rgb=sigma_s (1/m), w=SurfaceOverlayAlpha
    screen_dim: [f32; 4],  // xy=w,h zw=1/w,1/h
    flux_domain: [f32; 4], // x=x_min, y=z_min, z=size, w=cell_size
    land_bounds: [f32; 4], // x0, x1, z0, z1
    wf_meta: [f32; 4],     // xyz=plunge_pos, w=shadow_texel
    flux_domain_ext: [f32; 4], // [center_x, center_z, size_x, size_z]
    flux_flags: [f32; 4],  // [u_along_neg_z, cell_size_m, top_y_m, frame_idx]
    ripple_window: [f32; 4], // [origin_x, origin_z, inv_area_size_m, resolution]
    cam_dry_flags: [f32; 4], // [eye_in_dry_volume, has_inverse_volumes, section_mode, 0.0]
    color_behind: [f32; 4], // rgb=ColorScaleBehindWater
    overlay: [f32; 4],     // rgb=SurfaceOverlay colour
    shore_absorption: [f32; 4], // rgb=shoreline absorption distance (m), w=shore blend depth (m, 0 = none, <0 = squared)
    shore_scatter: [f32; 4],    // rgb=shoreline sigma_s (1/m)
    shore_behind: [f32; 4],     // rgb=shoreline ColorScaleBehindWater
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TaaUniform {
    inv_curr_vp: [[f32; 4]; 4],
    prev_vp: [[f32; 4]; 4],
    params: [f32; 4],     // [width, height, blend_alpha, is_first_frame]
    flux_meta0: [f32; 4], // [center_x, center_z, size_x, size_z]
    flux_meta1: [f32; 4], // [u_along_neg_z, preset_id, water_y, flow_taa_gain]
}

const HALTON_8: [[f32; 2]; 8] = [
    [0.0000, -0.1667],
    [-0.2500, 0.1667],
    [0.2500, -0.3889],
    [-0.3750, -0.0556],
    [0.1250, 0.2778],
    [-0.1250, -0.2778],
    [0.3750, 0.0556],
    [-0.4375, 0.3889],
];

fn jitter_proj(proj: Mat4, frame_idx: u64, width: u32, height: u32) -> Mat4 {
    let [jx, jy] = HALTON_8[(frame_idx as usize) % HALTON_8.len()];
    let mut j = proj;
    j.z_axis.x += jx * 2.0 / (width.max(1) as f32);
    j.z_axis.y += jy * 2.0 / (height.max(1) as f32);
    j
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BlitExactUniform {
    dims: [u32; 4],   // [W, H, 0, 0]
    params: [f32; 4], // [capture_height_cm, state_wet_height_offset, vel_to_mps, u_along_neg_z]
}

const FLUX_BLIT_WGSL: &str = r#"
struct BlitExactUniform {
    dims: vec4<u32>,
    params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> bu: BlitExactUniform;
@group(0) @binding(1) var<storage, read> ground_cm: array<f32>;
@group(0) @binding(2) var<storage, read> vel_state: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> wet_state: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> obstacle_mask: array<f32>;
@group(0) @binding(5) var state_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var foam_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var nh_out: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_blit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = bu.dims.x;
    let h = bu.dims.y;
    if (gid.x >= w || gid.y >= h) { return; }
    let ic = gid.y * w + gid.x;
    let capture_z_cm = bu.params.x;
    let wet_offset_cm = bu.params.y;
    let vel_to_mps = bu.params.z;
    let u_neg_z = bu.params.w > 0.5;

    let g_cm = ground_cm[ic];
    let terrain_m = (capture_z_cm - g_cm) * 0.01;
    let s = vel_state[ic];
    let depth_m = max(s.z * 0.01, 0.0);
    let vx_mps = select(s.x, s.y, u_neg_z) * vel_to_mps;
    let vz_mps = select(s.y, -s.x, u_neg_z) * vel_to_mps;

    // Exact UE 5.9 M_HeightWetUpdate outputs:
    //   wet_state[ic].x = NormalHeight (smoothed surface elevation relative to wet_offset_cm)
    //   wet_state[ic].y = Wetness (wet shoreline height relative to wet_offset_cm)
    let wet_xy = wet_state[ic];
    let smooth_surf_m = (wet_xy.x + wet_offset_cm) * 0.01;
    let wet_world_z_cm = wet_xy.y + wet_offset_cm;
    let ground_world_z_cm = capture_z_cm - g_cm;
    let wet_margin = clamp((wet_world_z_cm - ground_world_z_cm) / 22.0, 0.0, 1.0);
    let wetness = select(wet_margin, 1.0, depth_m > 0.015);

    let xm = select(0u, gid.x - 1u, gid.x > 0u);
    let xp = min(gid.x + 1u, w - 1u);
    let ym = select(0u, gid.y - 1u, gid.y > 0u);
    let yp = min(gid.y + 1u, h - 1u);
    let s_l = vel_state[gid.y * w + xm];
    let s_r = vel_state[gid.y * w + xp];
    let s_t = vel_state[ym * w + gid.x];
    let s_b = vel_state[yp * w + gid.x];
    // MF_SurfaceFlux_State foam term StateFoamDivergence(0.001) * |Divergence|, where MF_FluxVelocity's
    // Divergence is the staggered face difference (left/top minus centre) of the decoded velocity in cm/s.
    let div_cm_s = abs((s_l.x - s.x) + (s_t.y - s.y)) * vel_to_mps * 100.0;
    let breaking = clamp(div_cm_s * 0.001, 0.0, 1.0) * step(0.015, depth_m);
    let foam = clamp(s.w, 0.0, 1.0);

    let raw_surf_m = terrain_m + depth_m;
    let valid_nh_m = select(raw_surf_m, smooth_surf_m, abs(smooth_surf_m - raw_surf_m) < 4.5);
    let max5_depth_m = max(depth_m, max(max(s_l.z, s_r.z), max(s_t.z, s_b.z)) * 0.01);

    textureStore(state_out, vec2<u32>(gid.x, gid.y), vec4<f32>(terrain_m, depth_m, vx_mps, vz_mps));
    textureStore(foam_out, vec2<u32>(gid.x, gid.y), vec4<f32>(foam, wetness, breaking, obstacle_mask[ic]));
    textureStore(nh_out, vec2<u32>(gid.x, gid.y), vec4<f32>(valid_nh_m, max5_depth_m, raw_surf_m, valid_nh_m - terrain_m));
}
"#;

const TAA_RESOLVE_WGSL: &str = r#"
struct TaaUniform {
    inv_curr_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
    params: vec4<f32>,     // [width, height, blend_alpha, is_first_frame]
    flux_meta0: vec4<f32>, // [center_x, center_z, size_x, size_z]
    flux_meta1: vec4<f32>, // [u_along_neg_z, preset_id, water_y, flow_taa_gain]
};
@group(0) @binding(0) var<uniform> tu: TaaUniform;
@group(0) @binding(1) var curr_hdr: texture_2d<f32>;
@group(0) @binding(2) var prev_hist: texture_2d<f32>;
@group(0) @binding(3) var depth_tex: texture_depth_2d;
@group(0) @binding(4) var lin_samp: sampler;
@group(0) @binding(5) var taa_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var pre_water_depth_tex: texture_depth_2d;
@group(0) @binding(7) var flux_state_tex: texture_2d<f32>;

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    let y  =  0.25 * c.r + 0.5 * c.g + 0.25 * c.b;
    let co =  0.5  * c.r             - 0.5  * c.b;
    let cg = -0.25 * c.r + 0.5 * c.g - 0.25 * c.b;
    return vec3<f32>(y, co, cg);
}

fn ycocg_to_rgb(ycc: vec3<f32>) -> vec3<f32> {
    let r = ycc.x + ycc.y - ycc.z;
    let g = ycc.x         + ycc.z;
    let b = ycc.x - ycc.y - ycc.z;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn tonemap_karis(c: vec3<f32>) -> vec3<f32> {
    let l = max(c.r, max(c.g, c.b));
    return c / (1.0 + l);
}

fn inv_tonemap_karis(c: vec3<f32>) -> vec3<f32> {
    let l = min(max(c.r, max(c.g, c.b)), 0.995);
    return c / max(1.0 - l, 0.005);
}

@compute @workgroup_size(8, 8, 1)
fn cs_taa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(tu.params.x + 0.5);
    let h = u32(tu.params.y + 0.5);
    if (gid.x >= w || gid.y >= h) { return; }
    let p = vec2<i32>(gid.xy);
    let curr = textureLoad(curr_hdr, p, 0).rgb;
    if (tu.params.w > 0.5) {
        textureStore(taa_out, p, vec4<f32>(curr, 1.0));
        return;
    }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
    let final_z = textureLoad(depth_tex, p, 0);
    let pre_z = textureLoad(pre_water_depth_tex, p, 0);
    let is_water_px = final_z < pre_z - 1.5e-5;

    var best_z = final_z;
    let max_p = vec2<i32>(i32(w) - 1, i32(h) - 1);
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let sp = clamp(p + vec2<i32>(ox, oy), vec2<i32>(0), max_p);
            best_z = min(best_z, textureLoad(depth_tex, sp, 0));
        }
    }
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    let wp4 = tu.inv_curr_vp * vec4<f32>(ndc, min(best_z, 0.99999), 1.0);
    let wp = wp4.xyz / max(abs(wp4.w), 1e-6) * sign(wp4.w);
    let prev_clip = tu.prev_vp * vec4<f32>(wp, 1.0);
    let prev_ndc = prev_clip.xyz / max(abs(prev_clip.w), 1e-6);
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);

    if (prev_clip.w <= 0.0 || prev_uv.x < 0.001 || prev_uv.x > 0.999 || prev_uv.y < 0.001 || prev_uv.y > 0.999) {
        textureStore(taa_out, p, vec4<f32>(curr, 1.0));
        return;
    }

    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let sp = clamp(p + vec2<i32>(ox, oy), vec2<i32>(0), max_p);
            let s_ycc = rgb_to_ycocg(tonemap_karis(textureLoad(curr_hdr, sp, 0).rgb));
            m1 += s_ycc;
            m2 += s_ycc * s_ycc;
        }
    }
    let mean = m1 / 9.0;
    let stddev = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));

    // Water-flow-aware TAA reactivity: look up GPU SWE water speed + depth at the world pixel
    // so falling waterfall chutes, rapids, and splashing Niagara plumes NEVER freeze into blurred sludge!
    var water_speed = 0.0;
    var in_wet_water = false;
    if (tu.flux_meta0.z > 0.5 && tu.flux_meta0.w > 0.5) {
        var fuv = vec2<f32>(0.0);
        if (tu.flux_meta1.x > 0.5) {
            fuv = vec2<f32>(
                0.5 - (wp.z - tu.flux_meta0.y) / tu.flux_meta0.w,
                0.5 + (wp.x - tu.flux_meta0.x) / tu.flux_meta0.z,
            );
        } else {
            fuv = (wp.xz - tu.flux_meta0.xy) / tu.flux_meta0.zw + vec2<f32>(0.5);
        }
        if (fuv.x > 0.002 && fuv.x < 0.998 && fuv.y > 0.002 && fuv.y < 0.998) {
            let st = textureSampleLevel(flux_state_tex, lin_samp, fuv, 0.0);
            if (st.g > 0.025) {
                in_wet_water = true;
                water_speed = length(st.ba);
            }
        }
    }

    let hist_raw = textureSampleLevel(prev_hist, lin_samp, prev_uv, 0.0).rgb;
    let hist_tonemapped = rgb_to_ycocg(tonemap_karis(hist_raw));
    let curr_ycc = rgb_to_ycocg(tonemap_karis(curr));
    let luma_diff = abs(curr_ycc.x - hist_tonemapped.x);
    let spray_motion = select(0.0, 0.48 * smoothstep(0.055, 0.22, luma_diff), luma_diff > max(stddev.x * 1.4, 0.055));
    let water_motion = select(
        spray_motion,
        clamp(0.28 + smoothstep(0.15, 2.8, water_speed) * 0.62 + smoothstep(0.015, 0.12, luma_diff) * 0.35, 0.28, 1.0),
        is_water_px || in_wet_water,
    ) * max(tu.flux_meta1.w, 0.0);

    let gamma = mix(1.15, 0.62, clamp(water_motion, 0.0, 1.0));
    let box_min = mean - stddev * gamma;
    let box_max = mean + stddev * gamma;
    let hist_ycc = clamp(hist_tonemapped, box_min, box_max);
    let eff_alpha = clamp(max(tu.params.z, mix(tu.params.z, 0.88, clamp(water_motion, 0.0, 1.0))), 0.05, 1.0);
    let blended_ycc = mix(hist_ycc, curr_ycc, eff_alpha);
    let resolved = inv_tonemap_karis(ycocg_to_rgb(blended_ycc));
    textureStore(taa_out, p, vec4<f32>(max(resolved, vec3<f32>(0.0)), 1.0));
}
"#;

fn load_ue59_waterfall_ground_cm() -> Option<Vec<f32>> {
    let candidates = [
        PathBuf::from("port_mounts/oracle-runs/ue59-fluidflux/exports/tensors/FluxWaterfallMap/ground_height_map.f32"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/oracle-runs/ue59-fluidflux/exports/tensors/FluxWaterfallMap/ground_height_map.f32"),
    ];
    for p in candidates {
        if let Ok(bytes) = std::fs::read(&p)
            && bytes.len() == 1024 * 256 * 4
        {
            let mut out = Vec::with_capacity(1024 * 256);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            return Some(out);
        }
    }
    None
}

struct FluxDomainSetup {
    solver: FluidFluxExactGpu,
    blit_bgs: [BindGroup; 2],
    base_mods: Vec<FluxExactModifier>,
    _flux_state_tex: Texture,
    flux_state_view: TextureView,
    _flux_foam_tex: Texture,
    flux_foam_view: TextureView,
    _flux_nh_tex: Texture,
    flux_nh_view: TextureView,
    grid_w: u32,
    grid_h: u32,
    center_xz: [f32; 2],
    size_xz: [f32; 2],
    u_along_neg_z: bool,
    top_y_m: f32,
    cell_size_m: f32,
    warmup_iters: u32,
    /// `BP_FluxSimulationDomain` `IterationsPerFrameMax`.
    iters_per_frame_max: u32,
}

fn create_blit_bgl(device: &Device) -> BindGroupLayout {
    let ro_storage = |binding: u32| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let wo_storage_tex = |binding: u32, format: TextureFormat| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::StorageTexture {
            access: StorageTextureAccess::WriteOnly,
            format,
            view_dimension: TextureViewDimension::D2,
        },
        count: None,
    };
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("Blit Exact BGL"),
        entries: &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            ro_storage(1),
            ro_storage(2),
            ro_storage(3),
            ro_storage(4),
            wo_storage_tex(5, TextureFormat::Rgba16Float),
            wo_storage_tex(6, TextureFormat::Rgba16Float),
            wo_storage_tex(7, TextureFormat::Rgba32Float),
        ],
    })
}

fn create_scene_bgl(device: &Device) -> BindGroupLayout {
    let tex2d = |b: u32, vis: ShaderStages| BindGroupLayoutEntry {
        binding: b,
        visibility: vis,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let tex2d_unfilt = |b: u32, vis: ShaderStages| BindGroupLayoutEntry {
        binding: b,
        visibility: vis,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: false },
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let tex_arr = |b: u32| BindGroupLayoutEntry {
        binding: b,
        visibility: ShaderStages::VERTEX_FRAGMENT,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("Scene BGL"),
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
            tex2d(1, ShaderStages::VERTEX_FRAGMENT),
            tex2d(2, ShaderStages::VERTEX_FRAGMENT),
            BindGroupLayoutEntry {
                binding: 3,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
            tex_arr(4),
            tex_arr(5),
            BindGroupLayoutEntry {
                binding: 6,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
            tex2d(7, ShaderStages::FRAGMENT),
            BindGroupLayoutEntry {
                binding: 8,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Depth,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            tex2d_unfilt(9, ShaderStages::VERTEX_FRAGMENT),
            tex2d(10, ShaderStages::VERTEX_FRAGMENT),
            tex2d(11, ShaderStages::FRAGMENT),
            BindGroupLayoutEntry {
                binding: 12,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            tex2d(13, ShaderStages::FRAGMENT),
            tex2d(14, ShaderStages::FRAGMENT),
            tex2d_unfilt(15, ShaderStages::VERTEX_FRAGMENT),
        ],
    })
}

fn create_scene_bind_group(
    device: &Device,
    label: &str,
    scene_bgl: &BindGroupLayout,
    scene_u_buf: &Buffer,
    flux: &FluxDomainSetup,
    lin_samp: &Sampler,
    ifft_ocean: &IfftOceanGpu,
    repeat_samp: &Sampler,
    refract_view: &TextureView,
    refract_depth_view: &TextureView,
    land_view: &TextureView,
    coast_curl_view: &TextureView,
    inverse_mask_gpu: &FluxInverseMaskGpu,
    ripple_gpu: &FluxInteractionRippleGpu,
    flux_normal_gpu: &FluxNormalMapGpu,
    flux_caustics_gpu: &FluxCausticsGpu,
) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label: Some(label),
        layout: scene_bgl,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: scene_u_buf.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::TextureView(&flux.flux_state_view),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(&flux.flux_foam_view),
            },
            BindGroupEntry {
                binding: 3,
                resource: BindingResource::Sampler(lin_samp),
            },
            BindGroupEntry {
                binding: 4,
                resource: BindingResource::TextureView(ifft_ocean.displacement_view()),
            },
            BindGroupEntry {
                binding: 5,
                resource: BindingResource::TextureView(ifft_ocean.normal_foam_view()),
            },
            BindGroupEntry {
                binding: 6,
                resource: BindingResource::Sampler(repeat_samp),
            },
            BindGroupEntry {
                binding: 7,
                resource: BindingResource::TextureView(refract_view),
            },
            BindGroupEntry {
                binding: 8,
                resource: BindingResource::TextureView(refract_depth_view),
            },
            BindGroupEntry {
                binding: 9,
                resource: BindingResource::TextureView(land_view),
            },
            BindGroupEntry {
                binding: 10,
                resource: BindingResource::TextureView(coast_curl_view),
            },
            BindGroupEntry {
                binding: 11,
                resource: BindingResource::TextureView(inverse_mask_gpu.mask_view()),
            },
            BindGroupEntry {
                binding: 12,
                resource: ripple_gpu.normal_height_buffer().as_entire_binding(),
            },
            BindGroupEntry {
                binding: 13,
                resource: BindingResource::TextureView(flux_normal_gpu.normal_view()),
            },
            BindGroupEntry {
                binding: 14,
                resource: BindingResource::TextureView(flux_caustics_gpu.caustics_view()),
            },
            BindGroupEntry {
                binding: 15,
                resource: BindingResource::TextureView(&flux.flux_nh_view),
            },
        ],
    })
}

fn create_flux_output_targets(
    device: &Device,
    tag: &str,
    w: u32,
    h: u32,
    capture_height_cm: f32,
    wet_offset: f32,
    vel_to_mps: f32,
    u_along_neg_z: bool,
    obstacles: &[f32],
    solver: &FluidFluxExactGpu,
    blit_bgl: &BindGroupLayout,
) -> (
    Texture,
    TextureView,
    Texture,
    TextureView,
    Texture,
    TextureView,
    [BindGroup; 2],
) {
    let mk_out = |suffix: &str, format: TextureFormat| {
        let tex = device.create_texture(&TextureDescriptor {
            label: Some(&format!("Flux{suffix} {w}x{h} {tag}")),
            size: Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        (tex, view)
    };
    let (state_tex, state_view) = mk_out("State", TextureFormat::Rgba16Float);
    let (foam_tex, foam_view) = mk_out("Foam", TextureFormat::Rgba16Float);
    let (nh_tex, nh_view) = mk_out("NormalHeight", TextureFormat::Rgba32Float);

    let blit_u = BlitExactUniform {
        dims: [w, h, 0, 0],
        params: [
            capture_height_cm,
            wet_offset,
            vel_to_mps,
            if u_along_neg_z { 1.0 } else { 0.0 },
        ],
    };
    let blit_u_buf = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(&format!("BlitExactUniform {tag}")),
        contents: bytemuck::bytes_of(&blit_u),
        usage: BufferUsages::UNIFORM,
    });
    let obs_buf = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(&format!("FluxExactObstacleMask {tag}")),
        contents: bytemuck::cast_slice(obstacles),
        usage: BufferUsages::STORAGE,
    });
    let make_bg = |wet_buf: &Buffer| {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some(&format!("BlitExactBG {tag}")),
            layout: blit_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: blit_u_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: solver.ground_buffer().as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: solver.velocity_state_buffer().as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: wet_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: obs_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::TextureView(&state_view),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: BindingResource::TextureView(&foam_view),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: BindingResource::TextureView(&nh_view),
                },
            ],
        })
    };
    let blit_bgs = [
        make_bg(solver.wet_ping_buffer()),
        make_bg(solver.wet_pong_buffer()),
    ];
    (
        state_tex, state_view, foam_tex, foam_view, nh_tex, nh_view, blit_bgs,
    )
}

fn blit_flux_outputs_sync(
    device: &Device,
    queue: &Queue,
    blit_pipe: &ComputePipeline,
    flux: &FluxDomainSetup,
) {
    let mut enc = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("Blit Flux"),
    });
    let wet_idx = if flux.solver.wet_ping_is_current() {
        0
    } else {
        1
    };
    {
        let mut cp = enc.begin_compute_pass(&ComputePassDescriptor {
            label: Some("cs_blit"),
            timestamp_writes: None,
        });
        cp.set_pipeline(blit_pipe);
        cp.set_bind_group(0, &flux.blit_bgs[wet_idx], &[]);
        cp.dispatch_workgroups(flux.grid_w.div_ceil(8), flux.grid_h.div_ceil(8), 1);
    }
    queue.submit([enc.finish()]);
}

/// Apply wave-border animation time, live ±12% unsteady upstream waterfall surge,
/// and optional manual `Y`-key flood surge so physical chutes never stagnate at `dh/dt == 0`.
fn prepare_frame_modifiers(
    base_mods: &[FluxExactModifier],
    preset: Preset,
    sim_t: f32,
    u_along_neg_z: bool,
    dom_size: f32,
    surge_timer: f32,
) -> Vec<FluxExactModifier> {
    let mut mods = base_mods.to_vec();
    let surge_harmonic = 0.08 * (sim_t * 2.15).sin() + 0.04 * (sim_t * 4.70 + 1.1).sin();
    let cross_lip_sway = 0.022 * (sim_t * 1.35).sin();
    for m in &mut mods {
        if (m.meta[0] - 1.0).abs() < 0.2 {
            // WaveBorder active time
            m.meta[2] = sim_t;
        } else if preset == Preset::Waterfall
            && (m.meta[0] - 0.0).abs() < 0.2
            && m.uv_rect[0] > 0.65
        {
            // Natural ±12% upstream discharge pulsation + subtle cross-lip sway
            let discharge = 1.0 + surge_harmonic;
            m.params0[0] *= discharge;
            m.params0[2] += 18.0 * surge_harmonic;
            m.uv_rect[1] = (m.uv_rect[1] + cross_lip_sway).clamp(0.15, 0.85);
        }
    }
    if surge_timer > 0.0 {
        if u_along_neg_z {
            mods.push(FluxExactModifier::source_add(
                [0.76, 0.50],
                [0.04, 0.26],
                45.0,
                [-3.8, 0.0],
                2.5,
                0.92,
                false,
            ));
        } else {
            mods.push(FluxExactModifier::source_add(
                [0.50, 0.08],
                [16.0 / dom_size.max(1.0), 10.0 / dom_size.max(1.0)],
                38.0,
                [0.0, 3.6],
                2.5,
                0.90,
                false,
            ));
        }
    }
    mods
}

#[inline]
fn f32_to_f16_fast(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x03ff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

struct LiveCoastlineCurl {
    active_state: Option<(FluidFluxGpu, CoastlineCurlGpu, Vec<u16>)>,
    sdf_cells: Option<Vec<[f32; 3]>>,
    tex: Texture,
    view: TextureView,
}

impl LiveCoastlineCurl {
    fn new(
        device: &Device,
        queue: &Queue,
        preset: Preset,
        unbaked_cells: &[GpuFluxCell],
        cell_size: f32,
        water_y: f32,
        init_time_s: f32,
    ) -> Self {
        let tex = device.create_texture(&TextureDescriptor {
            label: Some("Coastline Curl Wave Field"),
            size: Extent3d {
                width: FLUX_DIM,
                height: FLUX_DIM,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let mut scratch = vec![0u16; (FLUX_DIM * FLUX_DIM * 4) as usize];
        let mut sdf_cells: Option<Vec<[f32; 3]>> = None;
        let active_state = if matches!(
            preset,
            Preset::Coastline | Preset::Beach | Preset::Underwater
        ) {
            let unbaked_flux = FluidFluxGpu::new(
                device,
                FluidFluxGpuConfig {
                    width: FLUX_DIM,
                    height: FLUX_DIM,
                    cell_size,
                    ..FluidFluxGpuConfig::default()
                },
                Some(unbaked_cells),
            );
            let curl_gpu = CoastlineCurlGpu::new(
                device,
                CoastlineCurlConfig {
                    width: FLUX_DIM,
                    height: FLUX_DIM,
                    cell_size,
                    sea_level_y: water_y,
                    wave_height_m: if preset == Preset::Coastline {
                        0.88
                    } else {
                        0.24
                    },
                    wave_period_s: 5.5,
                    wave_wavelength_m: 15.0,
                    surf_zone_width_m: 32.0,
                    swash_runup_m: if preset == Preset::Coastline {
                        8.5
                    } else {
                        3.0
                    },
                    breaking_distance_m: 7.0,
                },
            );
            curl_gpu.compute_sdf_from_flux(device, queue, &unbaked_flux);
            if matches!(preset, Preset::Coastline | Preset::Beach) {
                // Coastline / Beach looks: the shader evaluates the shore waves from the shoreline distance field.
                let sdf = curl_gpu.readback_sdf(device, queue).unwrap_or_default();
                let mut cpu_sdf = Vec::with_capacity(sdf.len());
                for (i, c) in sdf.iter().enumerate() {
                    cpu_sdf.push([c.signed_distance_m, c.shore_dir_x, c.shore_dir_z]);
                    let o = i * 4;
                    if o + 3 < scratch.len() {
                        scratch[o] = f32_to_f16_fast(c.signed_distance_m);
                        scratch[o + 1] = f32_to_f16_fast(c.shore_dir_x);
                        scratch[o + 2] = f32_to_f16_fast(c.shore_dir_z);
                        scratch[o + 3] = f32_to_f16_fast(c.wave_scale);
                    }
                }
                sdf_cells = Some(cpu_sdf);
                queue.write_texture(
                    tex.as_image_copy(),
                    bytemuck::cast_slice(&scratch),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(FLUX_DIM * 8),
                        rows_per_image: Some(FLUX_DIM),
                    },
                    Extent3d {
                        width: FLUX_DIM,
                        height: FLUX_DIM,
                        depth_or_array_layers: 1,
                    },
                );
                None
            } else {
                Some((unbaked_flux, curl_gpu, scratch))
            }
        } else {
            queue.write_texture(
                tex.as_image_copy(),
                bytemuck::cast_slice(&scratch),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(FLUX_DIM * 8),
                    rows_per_image: Some(FLUX_DIM),
                },
                Extent3d {
                    width: FLUX_DIM,
                    height: FLUX_DIM,
                    depth_or_array_layers: 1,
                },
            );
            None
        };
        let mut out = Self {
            active_state,
            sdf_cells,
            tex,
            view,
        };
        out.step_and_upload(device, queue, init_time_s);
        out
    }

    fn sample_coast_surface_y_cpu(
        &self,
        x: f32,
        z: f32,
        t: f32,
        terrain: Option<&FplHeightfield>,
        dom_x0: f32,
        dom_z0: f32,
        dom_size: f32,
        sea: f32,
        is_storm: bool,
    ) -> Option<(f32, f32)> {
        let cells = self.sdf_cells.as_ref()?;
        let n = FLUX_DIM as usize;
        if cells.len() < n * n {
            return None;
        }
        let u = ((x - dom_x0) / dom_size.max(1.0)).clamp(0.002, 0.998);
        let v = ((z - dom_z0) / dom_size.max(1.0)).clamp(0.002, 0.998);
        let fx = (u * (n as f32) - 0.5).clamp(0.0, (n - 1) as f32);
        let fz = (v * (n as f32) - 0.5).clamp(0.0, (n - 1) as f32);
        let ix0 = (fx.floor() as usize).min(n - 2);
        let iz0 = (fz.floor() as usize).min(n - 2);
        let tx = fx - ix0 as f32;
        let tz = fz - iz0 as f32;
        let d00 = cells[iz0 * n + ix0][0];
        let d10 = cells[iz0 * n + ix0 + 1][0];
        let d01 = cells[(iz0 + 1) * n + ix0][0];
        let d11 = cells[(iz0 + 1) * n + ix0 + 1][0];
        let d = (d00 * (1.0 - tx) + d10 * tx) * (1.0 - tz) + (d01 * (1.0 - tx) + d11 * tx) * tz;

        let bed = terrain.map_or(sea - 3.5, |hf| hf.sample_clamped(x, z));
        let storm = if is_storm { 1.0_f32 } else { 0.0_f32 };
        let wob = 0.11 * (x * 0.093 + z * 0.031 + 1.3).sin()
            + 0.06 * (x * 0.041 - z * 0.117 - t * 0.2).sin()
            + 0.04 * (x * 0.23 + z * 0.19 + 0.7).sin();
        let wave_len = 13.0 + (9.0 - 13.0) * storm;
        let period = 5.2 + (4.2 - 5.2) * storm;
        let crest_s = 0.35_f32;
        let s = (d.max(0.0) / wave_len + t / period + wob).rem_euclid(1.0);
        let shoal = 1.0 - smoothstep(12.0, 45.0, d);
        let deep = smoothstep(28.0, 62.0, d);
        let off_ifft = smoothstep(14.0, 42.0, d);
        let w_front = 0.26 + (0.085 - 0.26) * shoal;
        let ds = s - crest_s;
        let w_sig = if ds < 0.0 { w_front } else { 0.30 };
        let peaked = (-(ds * ds) / (w_sig * w_sig)).exp();
        let p = (0.5 + 0.5 * (std::f32::consts::TAU * ds).cos()) * (1.0 - shoal) + peaked * shoal;
        let still_depth = (sea - bed).max(0.0);
        let amp = ((0.85 + (0.55 - 0.85) * storm)
            * (0.42 + 0.58 * shoal)
            * smoothstep(-0.5, 7.0, d)
            * (1.0 - deep * 0.85))
            .min(0.75 * still_depth + 0.08);
        let h = amp * (p - 0.22);
        let q = (t / period + wob - crest_s).rem_euclid(1.0);
        let along = x * 0.71 + z * 0.53;
        let runup_max = (6.5 + (2.6 - 6.5) * storm)
            + 1.6 * (along * 0.19 + 2.0).sin()
            + 0.7 * (along * 0.47).sin();
        let rise = ((q / 0.28).clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2).sin();
        let run_shape = rise + (0.10 - rise) * smoothstep(0.28, 1.0, q);
        let runup = (runup_max * run_shape).max(0.05);
        let inland = (-d).max(0.0);
        let film_t = (1.0 - inland / runup).clamp(0.0, 1.0);
        let film = 0.14 * film_t.powf(0.78) * smoothstep(0.0, 0.14, film_t);
        let surf = (sea + h).max(bed + film);
        Some((surf, off_ifft.max(deep)))
    }

    fn step_and_upload(&mut self, device: &Device, queue: &Queue, time_s: f32) {
        let Some((unbaked_flux, curl_gpu, scratch)) = self.active_state.as_mut() else {
            return;
        };
        curl_gpu.evaluate_waves(device, queue, unbaked_flux, time_s);
        let waves = curl_gpu.readback_waves(device, queue).unwrap_or_default();
        for (i, wv) in waves.iter().enumerate() {
            let o = i * 4;
            if o + 3 < scratch.len() {
                scratch[o] = f32_to_f16_fast(wv.disp_x);
                scratch[o + 1] = f32_to_f16_fast(wv.disp_y);
                scratch[o + 2] = f32_to_f16_fast(wv.disp_z);
                scratch[o + 3] = f32_to_f16_fast(wv.foam_intensity);
            }
        }
        queue.write_texture(
            self.tex.as_image_copy(),
            bytemuck::cast_slice(scratch),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(FLUX_DIM * 8),
                rows_per_image: Some(FLUX_DIM),
            },
            Extent3d {
                width: FLUX_DIM,
                height: FLUX_DIM,
                depth_or_array_layers: 1,
            },
        );
    }
}

fn waterfall_rock_ledges(site: WaterfallCliffSite) -> Vec<FluidRockLedgeCollider> {
    let lip = site.cliff_lip_pos;
    vec![
        FluidRockLedgeCollider::new([lip[0], -5.8, 11.2], 1.5, [0.0, 0.35, 0.94], 9.0),
        FluidRockLedgeCollider::new([lip[0], -13.6, 17.6], 1.6, [0.0, 0.38, 0.92], 9.0),
        FluidRockLedgeCollider::new([lip[0], -20.8, 23.5], 1.5, [0.0, 0.32, 0.95], 9.0),
    ]
}

fn build_preset_emitters(
    preset: Preset,
    water_y: f32,
    dom_center: [f32; 2],
    wf_site: Option<WaterfallCliffSite>,
) -> Vec<FluidParticleEmitter> {
    let mut emitters = Vec::new();
    match preset {
        Preset::Waterfall => {
            let site = wf_site.expect("waterfall site");
            let lip = site.cliff_lip_pos;
            let imp = site.plunge_pool_pos;
            // 1) Delicate upper-lip aerated spray droplets (BP_FluxSplashes — 3 emitters tucked below crest)
            for lat in [-0.55_f32, 0.0, 0.55] {
                let mut st = FluidParticleEmitter::waterfall_sheet_stream(
                    [lip[0] + lat * 4.8, lip[1] - 0.85, lip[2] + 1.0],
                    [0.9, 0.3, 0.4],
                    [lat * 0.06, -0.35, 0.94],
                    4.5,
                    6.0,
                    0.10,
                );
                st.size_life_bias = [0.22, 0.72, 1.20, 0.14];
                st.flags[1] = FluidParticleKind::PlungeSpray as u32;
                st.flags[2] = FluidParticleKind::PlungeSpray as u32;
                emitters.push(st);
            }
            // 2) Mid-cliff wispy ledge mist veil (BP_FluxSplashes2 — 3 emitters along lower rock ledge)
            for mx in [-4.0_f32, 0.0, 4.0] {
                let mut mid = FluidParticleEmitter::plunge_pool_boil(
                    [lip[0] + mx, -13.6, 17.6],
                    2.2,
                    2.0,
                    0.22,
                );
                mid.size_life_bias = [0.42, 0.95, 1.55, 0.24];
                mid.flags[1] = FluidParticleKind::WaterfallMist as u32;
                mid.flags[2] = FluidParticleKind::PlungeSpray as u32;
                emitters.push(mid);
            }
            // 3) Lower plunge pool billowing sunlit mist cushion (4 emitters across impact zone)
            for bx in [-6.0_f32, -2.0, 2.0, 6.0] {
                let mut boil = FluidParticleEmitter::plunge_pool_boil(
                    [imp[0] + bx, water_y + 0.48, imp[2] + 0.55],
                    3.6,
                    2.5,
                    0.36,
                );
                boil.extent_spread = [1.5, 0.35, 0.9, 1.6];
                boil.size_life_bias = [0.64, 1.35, 2.40, 0.32];
                boil.flags[1] = FluidParticleKind::WaterfallMist as u32;
                boil.flags[2] = FluidParticleKind::PlungeSpray as u32;
                emitters.push(boil);
            }
        }
        Preset::Coastline => {
            // UE5 FluxCoastlineMap uses pure shoreline wave shaders without an offshore billboard particle strip.
        }
        Preset::Beach | Preset::Underwater => {
            let mut surf = FluidParticleEmitter::surf_roller(
                [11.2, water_y + 0.04, 31.0],
                [1.2, 0.0, 1.2],
                [-0.18, 0.12, 0.10],
                0.75,
                0.08,
            );
            surf.size_life_bias = [0.18, 0.35, 0.75, 0.10];
            surf.flags[1] = FluidParticleKind::SurfFoam as u32;
            surf.flags[2] = FluidParticleKind::SurfFoam as u32;
            emitters.push(surf);
        }
        Preset::RiverDynamic | Preset::RiverStatic => {
            let mut sp = FluidParticleEmitter::surf_roller(
                [dom_center[0] - 1.8, water_y - 0.62, dom_center[1] - 2.0],
                [1.2, 0.02, 1.8],
                [0.0, 0.14, 0.98],
                0.9,
                0.04,
            );
            sp.size_life_bias = [0.16, 0.32, 0.65, 0.08];
            emitters.push(sp);
        }
        Preset::Island
        | Preset::Ocean
        | Preset::Section
        | Preset::Buoyancy
        | Preset::InverseTube => {}
    }
    emitters
}

fn init_preset_particles_and_flip(
    device: &Device,
    queue: &Queue,
    preset: Preset,
    water_y: f32,
    dom_center: [f32; 2],
    dom_x0: f32,
    dom_z0: f32,
    cell_size: f32,
    wf_site: Option<WaterfallCliffSite>,
    init_cells: &[GpuFluxCell],
    flux: &FluxDomainSetup,
    splash_rgba: Option<&(Vec<u8>, u32, u32)>,
    foam_rgba: Option<&(Vec<u8>, u32, u32)>,
    refract_depth_view: Option<&TextureView>,
    flip_width: u32,
    flip_height: u32,
    flip_jacobi_iters: u32,
    flip_warmup_steps: u32,
) -> (
    FluidParticlesGpu,
    Option<(FluidFlipGpu, FluidSsfrGpu, u32)>,
    usize,
) {
    let emitters = build_preset_emitters(preset, water_y, dom_center, wf_site);
    let p_cfg = FluidParticlesConfig {
        particle_count: if preset == Preset::Waterfall {
            10_240
        } else if emitters.is_empty() {
            256
        } else {
            4_096
        },
        water_level_y: water_y,
        ..FluidParticlesConfig::default()
    };
    let mut particles = FluidParticlesGpu::new(device, p_cfg, &emitters)
        .with_niagara_params(FluidParticlesNiagaraParams {
            mist_max_radius_m: 1.45,
        })
        .with_render_pipeline(device, HDR_FORMAT, DEPTH_FORMAT);
    if let (Preset::Waterfall, Some(site)) = (preset, wf_site) {
        particles = particles.with_rock_ledges(&waterfall_rock_ledges(site));
    }
    if let Some(rp_pass) = particles.render_pass_mut() {
        rp_pass.set_niagara_textures(
            device,
            queue,
            splash_rgba.map(|(b, w, h)| (b.as_slice(), *w, *h)),
            foam_rgba.map(|(b, w, h)| (b.as_slice(), *w, *h)),
            refract_depth_view,
        );
    }
    if preset == Preset::Waterfall && flux.u_along_neg_z {
        particles.set_swe_field(
            device,
            queue,
            flux.solver.velocity_state_buffer(),
            flux.solver.ground_buffer(),
            SweSplashFieldDesc {
                width: flux.grid_w,
                height: flux.grid_h,
                origin_xz: flux.center_xz,
                size_xz: flux.size_xz,
                top_y_m: flux.top_y_m,
                u_along_neg_z: true,
                slope_threshold: 1.55,
                speed_threshold: 4.8,
            },
        );
    }
    let mut seeded = build_initial_fluid_particles(p_cfg.particle_count, &emitters, water_y);
    let mut flip_splashed = 0usize;
    let mut flip_ssfr: Option<(FluidFlipGpu, FluidSsfrGpu, u32)> = None;
    if let (Preset::Waterfall, Some(site)) = (preset, wf_site) {
        let imp = site.plunge_pool_pos;
        let flip_cfg = FlipGridConfig {
            dims: [48, 36, 48],
            voxel_size: 0.35,
            grid_origin: [imp[0] - 8.4, water_y - 1.4, imp[2] - 8.4],
            particle_count: 4_096,
            jacobi_iterations: flip_jacobi_iters,
            bed_floor_y: water_y - 1.2,
            ..FlipGridConfig::default()
        };
        let mut flip_init = Vec::with_capacity(4_096);
        for i in 0..4_096u32 {
            let fi = i as f32;
            let ang = fi * 2.399_963;
            let rad = ((i % 64) as f32 / 64.0).sqrt() * 5.2;
            let h = ((i / 64) as f32 / 64.0) * 6.5;
            flip_init.push(GpuFlipParticle::new_liquid(
                [
                    imp[0] + ang.cos() * rad,
                    water_y + 0.5 + h,
                    imp[2] + ang.sin() * rad * 0.7,
                ],
                [
                    ang.cos() * 1.4,
                    -10.5 - (i % 7) as f32 * 0.6,
                    2.2 + ang.sin() * 1.2,
                ],
                0.26,
                i.wrapping_mul(2_654_435_761) ^ 0x9E37_79B9,
            ));
        }
        let mut flip = FluidFlipGpu::new(device, flip_cfg, Some(&flip_init));
        flip.sync_bed_from_flux_cells(
            queue, init_cells, FLUX_DIM, FLUX_DIM, dom_x0, dom_z0, cell_size,
        );
        flip.step_substeps(device, queue, 1.0 / 60.0, flip_warmup_steps);
        let flip_out = flip.readback_particles(device, queue).unwrap_or_default();
        let mut dst = 0usize;
        for (idx, fp) in flip_out.iter().enumerate() {
            if dst >= 2_400 || dst >= seeded.len() {
                break;
            }
            let phase = fp.phase();
            if matches!(phase, FlipParticlePhase::Spray | FlipParticlePhase::Foam)
                && fp.pos_age[1] >= water_y - 0.1
            {
                let kind = if phase == FlipParticlePhase::Spray {
                    FluidParticleKind::PlungeSpray
                } else {
                    FluidParticleKind::SurfFoam
                };
                seeded[dst] = FluidParticle::new(
                    [fp.pos_age[0], fp.pos_age[1], fp.pos_age[2]],
                    [fp.vel_mass[0], fp.vel_mass[1], fp.vel_mass[2]],
                    if phase == FlipParticlePhase::Spray {
                        0.36
                    } else {
                        0.48
                    },
                    [0.95, 0.97, 1.0, 0.52],
                    kind,
                    0,
                    idx as u32 ^ 0x517C_C1B7,
                    1.8,
                );
                dst += 1;
            }
        }
        flip_splashed = dst;
        if let Ok(ssfr) = FluidSsfrGpu::new(
            device,
            FluidSsfrConfig {
                width: flip_width.max(640),
                height: flip_height.max(360),
                color_format: HDR_FORMAT,
                particle_radius_scale: 1.05,
                min_particle_radius_m: 0.10,
                narrow_range_threshold_m: 0.45,
                filter_world_radius_m: 0.18,
                max_filter_radius_px: 6,
                blur_iterations: 1,
                thickness_scale: 0.55,
                absorption_rgb: [0.38, 0.14, 0.08],
                scatter_color: [0.05, 0.22, 0.28],
                refraction_strength: 0.028,
                edge_softness: 3.2,
                sun_direction: preset.sun_dir().to_array(),
                ..FluidSsfrConfig::default()
            },
        ) {
            flip_ssfr = Some((flip, ssfr, flip_cfg.particle_count));
        }
    }
    particles.upload_particles(queue, &seeded);
    particles.step_substeps(device, queue, 1.0 / 30.0, 45);
    (particles, flip_ssfr, flip_splashed)
}

fn build_exact_flux_for_preset(
    device: &Device,
    queue: &Queue,
    preset: Preset,
    init_cells: &[GpuFluxCell],
    cell_size: f32,
    dom_x0: f32,
    dom_z0: f32,
    dom_size: f32,
    water_y: f32,
    _wf_site: Option<WaterfallCliffSite>,
    blit_bgl: &BindGroupLayout,
) -> FluxDomainSetup {
    // 100% REAL UE 5.9 FluxWaterfallMap 1024x256 SWE over captured 62.5m basalt cliff heightfield (ZERO FAKE CARDS!)
    if preset == Preset::Waterfall
        && let Some(ground_cm) = load_ue59_waterfall_ground_cm()
    {
        let cfg = FluidFluxExactConfig::ue59_waterfall(); // 1024x256, 50 cm/px, 6250 cm height, cap=1990.76 cm
        let w = cfg.width;
        let h = cfg.height;
        let cap_cm = cfg.capture_height_cm;
        let wet_offset = cfg.state_wet_height_offset();
        // Sim velocity is cells per sim-time unit; features travel v * pixel size * dt * IterationsPerSecond.
        let vel_to_mps = cfg.area_world_pixel_size
            * 0.01
            * cfg.simulation_delta_time
            * cfg.iterations_per_second as f32;

        let mut init_rgba = Vec::with_capacity((w * h) as usize);
        let mut init_wet = Vec::with_capacity((w * h) as usize);
        let obstacles = vec![0.0_f32; (w * h) as usize];

        for iy in 0..h {
            for ix in 0..w {
                let ic = (iy * w + ix) as usize;
                let u = (ix as f32 + 0.5) / w as f32;
                let g = ground_cm[ic];
                let ground_y_m = (cap_cm - g) * 0.01;
                let (h_cm, vx, foam) = if u < 0.708 {
                    let d = ((-28.52 - ground_y_m) * 100.0).max(0.0);
                    (d, if d > 1.0 { -0.25 } else { 0.0 }, 0.0)
                } else if u >= 0.722 {
                    // Exact 5-notch headwater elevation (+7.32m): feeds ALL 5 rock notches (+5.8..+6.85m)
                    // while keeping ALL 4 protruding basalt spires (+8.42..+11.12m) crisp and completely dry!
                    let d = ((7.32 - ground_y_m) * 100.0).max(0.0);
                    (
                        d,
                        if d > 1.0 { -2.4 } else { 0.0 },
                        if d > 1.0 { 0.08 } else { 0.0 },
                    )
                } else {
                    let d = ((7.12 - ground_y_m).clamp(0.0, 0.95) * 100.0).max(0.0);
                    (
                        d,
                        if d > 1.0 { -2.7 } else { 0.0 },
                        if d > 1.0 { 0.24 } else { 0.0 },
                    )
                };
                let surf_rel = (cap_cm - g + h_cm) - wet_offset;
                init_rgba.push([vx, 0.0, h_cm, foam]);
                init_wet.push([surf_rel, surf_rel]);
            }
        }

        let mut solver = FluidFluxExactGpu::new(device, cfg, &ground_cm)
            .expect("FluidFluxExactGpu 1024x256 Waterfall initialization");
        solver.upload_height_state(queue, &init_rgba);
        solver.upload_velocity_state(queue, &init_rgba);
        solver.upload_wet_ping(queue, &init_wet);

        let base_mods = vec![
            FluxExactModifier::source_fill(
                [0.94, 0.48],
                [0.06, 0.24],
                810.0,
                [-2.4, 0.0],
                2.5,
                0.90,
                false,
            ),
            FluxExactModifier::source_fill(
                [0.775, 0.50],
                [0.036, 0.25],
                745.0,
                [-2.6, 0.0],
                2.5,
                0.88,
                false,
            ),
            FluxExactModifier::source_fill(
                [0.30, 0.48],
                [0.08, 0.34],
                -2852.0,
                [-0.6, 0.0],
                2.0,
                0.70,
                false,
            ),
        ];
        solver.set_modifiers(queue, &base_mods);

        let (
            flux_state_tex,
            flux_state_view,
            flux_foam_tex,
            flux_foam_view,
            flux_nh_tex,
            flux_nh_view,
            blit_bgs,
        ) = create_flux_output_targets(
            device,
            "Waterfall",
            w,
            h,
            cap_cm,
            wet_offset,
            vel_to_mps,
            true,
            &obstacles,
            &solver,
            blit_bgl,
        );
        return FluxDomainSetup {
            solver,
            blit_bgs,
            base_mods,
            _flux_state_tex: flux_state_tex,
            flux_state_view,
            _flux_foam_tex: flux_foam_tex,
            flux_foam_view,
            _flux_nh_tex: flux_nh_tex,
            flux_nh_view,
            grid_w: w,
            grid_h: h,
            center_xz: [-39.07294921875, 115.16341796875],
            size_xz: [128.0, 512.0],
            u_along_neg_z: true,
            top_y_m: cap_cm * 0.01,
            cell_size_m: 0.5,
            warmup_iters: 220,
            iters_per_frame_max: preset.sim_clock().1,
        };
    }

    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for c in init_cells {
        min_y = min_y.min(c.terrain_height);
        max_y = max_y.max(c.terrain_height);
    }
    let capture_height_cm = (max_y + 15.0) * 100.0;
    let area_world_height = ((max_y - min_y) + 30.0).max(25.0) * 100.0;
    let mut cfg = match preset {
        Preset::Waterfall => FluidFluxExactConfig::ue59_waterfall(),
        Preset::RiverDynamic | Preset::RiverStatic => FluidFluxExactConfig::ue59_river_dynamic(),
        _ => FluidFluxExactConfig::ue59_beach(),
    };
    cfg.width = FLUX_DIM;
    cfg.height = FLUX_DIM;
    cfg.iterations_per_second = preset.sim_clock().0;
    // Maintain strict CFL stability (dx >= 22 cm) even on fine-scale Section (5 cm) & Buoyancy (11 cm) tanks!
    cfg.area_world_pixel_size = (cell_size * 100.0).max(22.0);
    cfg.area_world_height = area_world_height;
    cfg.capture_height_cm = capture_height_cm;
    let vel_to_mps = (cell_size * 2.4).clamp(0.45, 2.6);
    let mps_to_vel = 1.0 / vel_to_mps;

    let mut ground_cm = Vec::with_capacity(init_cells.len());
    let mut init_rgba = Vec::with_capacity(init_cells.len());
    let mut init_wet = Vec::with_capacity(init_cells.len());
    let mut obstacles = Vec::with_capacity(init_cells.len());
    let wet_offset = cfg.state_wet_height_offset();
    for c in init_cells {
        let g = (capture_height_cm - c.terrain_height * 100.0).clamp(1.0, area_world_height);
        let h_cm = (c.water_depth * 100.0).max(0.0);
        let surf_rel = (capture_height_cm - g + h_cm) - wet_offset;
        ground_cm.push(g);
        init_rgba.push([
            (c.vel_x * mps_to_vel).clamp(-cfg.velocity_limit, cfg.velocity_limit),
            (c.vel_z * mps_to_vel).clamp(-cfg.velocity_limit, cfg.velocity_limit),
            h_cm,
            c.foam_density.clamp(0.0, 1.0),
        ]);
        init_wet.push([surf_rel, surf_rel]);
        obstacles.push(c.obstacle_mask);
    }

    let mut solver =
        FluidFluxExactGpu::new(device, cfg, &ground_cm).expect("FluidFluxExactGpu initialization");
    solver.upload_height_state(queue, &init_rgba);
    solver.upload_velocity_state(queue, &init_rgba);
    solver.upload_wet_ping(queue, &init_wet);

    let mut base_mods = Vec::new();
    match preset {
        Preset::Waterfall | Preset::RiverDynamic | Preset::RiverStatic => {
            base_mods.push(FluxExactModifier::source_fill(
                [0.50, 0.06],
                [14.0 / dom_size, 8.0 / dom_size],
                (water_y + 0.15) * 100.0,
                [0.10, 2.8],
                2.5,
                0.85,
                false,
            ));
        }
        Preset::Coastline | Preset::Island => {
            base_mods.push(FluxExactModifier::wave_border(
                water_y * 100.0,
                0.085,
                42.0,
                1.0,
                [0.0, 0.0, 0.08, 0.0],
                0.0,
            ));
        }
        Preset::Buoyancy => {
            base_mods.push(FluxExactModifier::wave_border(
                water_y * 100.0,
                0.08,
                22.0,
                1.0,
                [0.0, 0.0, 0.0, 0.08],
                0.0,
            ));
        }
        Preset::Section => {
            base_mods.push(FluxExactModifier::wave_border(
                water_y * 100.0,
                0.032,
                22.0,
                0.75,
                [0.0, 0.0, 0.08, 0.0],
                0.0,
            ));
        }
        Preset::Beach | Preset::Underwater | Preset::Ocean | Preset::InverseTube => {
            base_mods.push(FluxExactModifier::wave_border(
                water_y * 100.0,
                0.045,
                16.0,
                1.0,
                [0.0, 0.0, 0.07, 0.0],
                0.0,
            ));
        }
    }
    solver.set_modifiers(queue, &base_mods);

    let (
        flux_state_tex,
        flux_state_view,
        flux_foam_tex,
        flux_foam_view,
        flux_nh_tex,
        flux_nh_view,
        blit_bgs,
    ) = create_flux_output_targets(
        device,
        "Default",
        FLUX_DIM,
        FLUX_DIM,
        capture_height_cm,
        wet_offset,
        vel_to_mps,
        false,
        &obstacles,
        &solver,
        blit_bgl,
    );
    FluxDomainSetup {
        solver,
        blit_bgs,
        base_mods,
        _flux_state_tex: flux_state_tex,
        flux_state_view,
        _flux_foam_tex: flux_foam_tex,
        flux_foam_view,
        _flux_nh_tex: flux_nh_tex,
        flux_nh_view,
        grid_w: FLUX_DIM,
        grid_h: FLUX_DIM,
        center_xz: [dom_x0 + dom_size * 0.5, dom_z0 + dom_size * 0.5],
        size_xz: [dom_size, dom_size],
        u_along_neg_z: false,
        top_y_m: capture_height_cm * 0.01,
        cell_size_m: cell_size,
        warmup_iters: 36,
        iters_per_frame_max: preset.sim_clock().1,
    }
}

const SCENE_V2_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct SceneUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    sun_surge: vec4<f32>,
    preset_meta: vec4<f32>,
    absorption: vec4<f32>,
    scatter: vec4<f32>,
    screen_dim: vec4<f32>,
    flux_domain: vec4<f32>,
    land_bounds: vec4<f32>,
    wf_meta: vec4<f32>,
    flux_domain_ext: vec4<f32>,
    flux_flags: vec4<f32>,
    ripple_window: vec4<f32>,
    cam_dry_flags: vec4<f32>,
    color_behind: vec4<f32>,
    overlay: vec4<f32>,
    shore_absorption: vec4<f32>,
    shore_scatter: vec4<f32>,
    shore_behind: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SceneUniform;
@group(0) @binding(1) var flux_state_tex: texture_2d<f32>;
@group(0) @binding(2) var flux_foam_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var ifft_disp_tex: texture_2d_array<f32>;
@group(0) @binding(5) var ifft_nf_tex: texture_2d_array<f32>;
@group(0) @binding(6) var repeat_samp: sampler;
@group(0) @binding(7) var refract_color_tex: texture_2d<f32>;
@group(0) @binding(8) var refract_depth_tex: texture_depth_2d;
@group(0) @binding(9) var landscape_tex: texture_2d<f32>;
@group(0) @binding(10) var coast_curl_tex: texture_2d<f32>;
@group(0) @binding(11) var inverse_mask_tex: texture_2d<f32>;
@group(0) @binding(12) var<storage, read> ripple_nh_buf: array<vec4<f32>>;
@group(0) @binding(13) var flux_normal_tex: texture_2d<f32>;
@group(0) @binding(14) var live_caustics_tex: texture_2d<f32>;
@group(0) @binding(15) var flux_nh_tex: texture_2d<f32>;

@group(1) @binding(0) var cliff_d_tex: texture_2d<f32>;
@group(1) @binding(1) var cliff_n_tex: texture_2d<f32>;
@group(1) @binding(2) var sand_d_tex: texture_2d<f32>;
@group(1) @binding(3) var sand_n_tex: texture_2d<f32>;
@group(1) @binding(4) var grass_d_tex: texture_2d<f32>;
@group(1) @binding(5) var grass_n_tex: texture_2d<f32>;
@group(1) @binding(6) var detail_wave_n_tex: texture_2d<f32>;
@group(1) @binding(7) var seafoam_nsh_tex: texture_2d<f32>;
@group(1) @binding(8) var wave_foam_tex: texture_2d<f32>;
@group(1) @binding(9) var wave_foam_n_tex: texture_2d<f32>;
@group(1) @binding(10) var caustics_tex: texture_2d<f32>;
@group(1) @binding(11) var pbr_samp: sampler;
@group(1) @binding(12) var shadow_tex: texture_depth_2d;
@group(1) @binding(13) var shadow_samp: sampler_comparison;
@group(1) @binding(14) var sand_detail_n_tex: texture_2d<f32>;
@group(1) @binding(15) var flux_noise_tex: texture_2d<f32>;

fn safe_norm(v: vec3<f32>, fb: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(fb, v * inverseSqrt(l2), l2 > 1e-8);
}

fn hash21(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), s.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), s.x),
        s.y,
    );
}

fn fbm2(p: vec2<f32>) -> f32 {
    return 0.55 * vnoise(p) + 0.30 * vnoise(p * 2.13 + vec2<f32>(3.1, -1.7)) + 0.15 * vnoise(p * 4.41 - vec2<f32>(5.2, -2.9));
}

fn linearize_z(ndc_z: f32) -> f32 {
    let near_p = 0.15;
    let far_p = 2500.0;
    return (near_p * far_p) / max(far_p - ndc_z * (far_p - near_p), 1e-4);
}

fn sample_pcf_shadow(world_pos: vec3<f32>, N: vec3<f32>, ndotl: f32) -> f32 {
    let sp = u.light_view_proj * vec4<f32>(world_pos + N * 0.10, 1.0);
    let proj = sp.xyz / max(sp.w, 1e-5);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }
    let bias = max(0.0022 * (1.0 - ndotl), 0.0006);
    let texel = u.wf_meta.w;
    var acc = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            acc += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(f32(dx), f32(dy)) * texel, proj.z - bias);
        }
    }
    return acc * (1.0 / 9.0);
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

fn eval_sky_linear(rd: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(rd.y, -0.2, 1.0);
    // Rich cobalt-azure UE5 sky + sculptural sunlit cumulus clouds (matches win_waterfall_140s & win_waterfall_170s.png!)
    let zenith = vec3<f32>(0.024, 0.145, 0.56);
    let mid_sky = vec3<f32>(0.11, 0.36, 0.78);
    let horizon = vec3<f32>(0.42, 0.68, 0.92);
    let ground_bounce = vec3<f32>(0.06, 0.09, 0.12);
    var sky = mix(horizon, mid_sky, smoothstep(0.0, 0.28, up));
    sky = mix(sky, zenith, pow(clamp(up, 0.0, 1.0), 0.62));
    if (up < 0.0) {
        sky = mix(horizon, ground_bounce, clamp(-up * 4.8, 0.0, 1.0));
    }
    let sun_dot = max(dot(rd, sun_dir), 0.0);
    let mie = pow(sun_dot, 7.0) * 0.32 + pow(sun_dot, 64.0) * 1.15;
    let sun_disc = smoothstep(0.9985, 0.9996, sun_dot) * 22.0;
    let sun_col = vec3<f32>(1.32, 1.14, 0.88);
    // Multi-octave billowing cumulus deck with sunlit warm tops and cool sky-shaded bellies
    let cloud_uv = rd.xz / max(rd.y + 0.16, 0.08) * 0.44 + vec2<f32>(u.eye_time.w * 0.005 + 1.4, -0.65);
    let c1 = fbm2(cloud_uv);
    let c2 = fbm2(cloud_uv * 2.35 + vec2<f32>(3.7, -2.1));
    let c3 = fbm2(cloud_uv * 5.10 - vec2<f32>(1.9, 4.3));
    let c_base = c1 * 0.56 + c2 * 0.29 + c3 * 0.15;
    let is_wf_sky = u32(u.preset_meta.x + 0.5) == 0u;
    let cloud_cov = select(0.90, 0.04, is_wf_sky);
    let cumulus = smoothstep(0.42, 0.72, c_base) * smoothstep(0.015, 0.16, up) * cloud_cov;
    // Directional light-side puff sampling for realistic 3D cloud self-shadowing
    let c_sun = fbm2(cloud_uv + sun_dir.xz * 0.14);
    let puff_lit = clamp(0.45 + (c_base - c_sun) * 2.2 + 0.35 * sun_dot, 0.0, 1.0);
    let cloud_shadow_col = vec3<f32>(0.44, 0.58, 0.76);
    let cloud_bright_col = vec3<f32>(1.82, 1.78, 1.70);
    let cloud_lit = mix(cloud_shadow_col, cloud_bright_col, puff_lit);
    if (is_wf_sky) {
        // Crisp Nordic sunlit azure sky matching UE 5.9 FluxWaterfallMap oracle!
        // Colours tuned so the AgX output matches the oracle cascade frame's sky (sRGB ~ (144,204,230) low to
        // (114,183,221) high); AgX desaturates, hence the low red.
        let wf_horizon = vec3<f32>(0.40, 1.02, 1.32);
        let wf_mid = vec3<f32>(0.13, 0.68, 1.16);
        let wf_zenith = vec3<f32>(0.05, 0.36, 0.88);
        sky = mix(wf_horizon, wf_mid, smoothstep(0.0, 0.26, up));
        sky = mix(sky, wf_zenith, pow(clamp(up, 0.0, 1.0), 0.72));
        if (up < 0.0) {
            sky = mix(wf_horizon, ground_bounce, clamp(-up * 4.8, 0.0, 1.0));
        }
    }
    sky = mix(sky, cloud_lit, cumulus);
    // Per-map oracle weather (cam_dry_flags.w, see Preset::look_variant): cloudless gradients / storm overcast.
    let look_s = u32(u.cam_dry_flags.w + 0.5);
    if (look_s != 0u) {
        var l_hor = vec3<f32>(0.30, 0.52, 0.82);
        var l_zen = vec3<f32>(0.02, 0.12, 0.52);
        var l_sun = 1.0;
        if (look_s == 1u) { l_hor = vec3<f32>(0.28, 0.44, 0.74); l_zen = vec3<f32>(0.17, 0.38, 0.80); l_sun = 0.10; }
        // FluxCoastlineMap (look 2): crisp clear coastal azure sky dome matching Mac HQ (Sat ~ 0.287).
        if (look_s == 2u) { l_hor = vec3<f32>(0.36, 0.70, 1.06); l_zen = vec3<f32>(0.005, 0.14, 0.82); }
        if (look_s == 3u) { l_hor = vec3<f32>(0.060, 0.085, 0.14); l_zen = vec3<f32>(0.11, 0.15, 0.24); l_sun = 0.0; }
        if (look_s == 4u) { l_hor = vec3<f32>(0.55, 0.68, 0.86); l_zen = vec3<f32>(0.16, 0.34, 0.70); l_sun = 0.5; }
        if (look_s == 5u) { l_hor = vec3<f32>(0.32, 0.52, 0.82); l_zen = vec3<f32>(0.04, 0.17, 0.58); }
        let sky_pow = select(0.5, 0.36, look_s == 2u);
        var l_sky = mix(l_hor, l_zen, pow(clamp(up, 0.0, 1.0), sky_pow));
        if (look_s == 1u) {
            // FluxOceanMap: dark storm band on the horizon under a brighter overcast dome.
            l_sky = mix(vec3<f32>(0.09, 0.15, 0.32), l_sky, smoothstep(-0.02, 0.09, up));
        }
        if (up < 0.0) {
            l_sky = mix(l_sky, l_hor * 0.6, clamp(-up * 4.8, 0.0, 1.0));
        }
        return max(l_sky + sun_col * (mie + sun_disc) * l_sun, vec3<f32>(0.0));
    }
    return max(sky + sun_col * (mie + sun_disc), vec3<f32>(0.0));
}

// ----------------------------------------------------------------------------
// 1. Sky Pass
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
    let rd = safe_norm(far_p - u.eye_time.xyz, vec3<f32>(0.0, 0.3, -1.0));
    let sun_dir = safe_norm(u.sun_surge.xyz, vec3<f32>(0.4, 0.8, 0.4));
    return vec4<f32>(eval_sky_linear(rd, sun_dir), 1.0);
}

// ----------------------------------------------------------------------------
// 2. Terrain Shadow + Real Triplanar PBR Terrain + Chromatic Caustics
// ----------------------------------------------------------------------------
struct GridIn {
    @location(0) xz_meta: vec4<f32>,
};

struct TerrainOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) domain_uv: vec2<f32>,
};

fn world_to_dom(xz: vec2<f32>) -> vec2<f32> {
    if (u.flux_flags.x > 0.5) {
        return vec2<f32>(
            0.5 - (xz.y - u.flux_domain_ext.y) / max(u.flux_domain_ext.w, 1.0),
            0.5 + (xz.x - u.flux_domain_ext.x) / max(u.flux_domain_ext.z, 1.0),
        );
    }
    return (xz - u.flux_domain.xy) / u.flux_domain.z;
}

fn terrain_pos_norm(xz: vec2<f32>) -> array<vec3<f32>, 2> {
    var y = 0.0;
    var n = vec3<f32>(0.0, 1.0, 0.0);
    if (u.preset_meta.z > 0.5) {
        let dims = vec2<f32>(textureDimensions(landscape_tex, 0));
        let sx = (u.land_bounds.y - u.land_bounds.x) / max(dims.x - 1.0, 1.0);
        let sz = (u.land_bounds.w - u.land_bounds.z) / max(dims.y - 1.0, 1.0);
        y = sample_landscape_h(xz);
        let hl = sample_landscape_h(xz - vec2<f32>(sx, 0.0));
        let hr = sample_landscape_h(xz + vec2<f32>(sx, 0.0));
        let ht = sample_landscape_h(xz - vec2<f32>(0.0, sz));
        let hb = sample_landscape_h(xz + vec2<f32>(0.0, sz));
        n = safe_norm(vec3<f32>((hl - hr) / (2.0 * sx), 1.0, (ht - hb) / (2.0 * sz)), vec3<f32>(0.0, 1.0, 0.0));
    } else {
        let uv = clamp(world_to_dom(xz), vec2<f32>(0.004), vec2<f32>(0.996));
        let s = textureSampleLevel(flux_state_tex, lin_samp, uv, 0.0);
        let dims_f = vec2<f32>(textureDimensions(flux_state_tex, 0));
        let txl = 1.0 / max(dims_f.x, 128.0);
        let hl = textureSampleLevel(flux_state_tex, lin_samp, clamp(uv - vec2<f32>(txl, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
        let hr = textureSampleLevel(flux_state_tex, lin_samp, clamp(uv + vec2<f32>(txl, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
        let ht = textureSampleLevel(flux_state_tex, lin_samp, clamp(uv - vec2<f32>(0.0, txl), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
        let hb = textureSampleLevel(flux_state_tex, lin_samp, clamp(uv + vec2<f32>(0.0, txl), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
        y = s.r;
        n = safe_norm(vec3<f32>(hl - hr, 2.0 * u.flux_domain.w, ht - hb), vec3<f32>(0.0, 1.0, 0.0));
    }
    return array<vec3<f32>, 2>(vec3<f32>(xz.x, y, xz.y), n);
}

@vertex
fn vs_terrain_shadow(in: GridIn) -> @builtin(position) vec4<f32> {
    let pn = terrain_pos_norm(in.xz_meta.xy);
    return u.light_view_proj * vec4<f32>(pn[0], 1.0);
}

@vertex
fn vs_terrain(in: GridIn) -> TerrainOut {
    let pn = terrain_pos_norm(in.xz_meta.xy);
    let wp = pn[0];
    return TerrainOut(u.view_proj * vec4<f32>(wp, 1.0), wp, pn[1], world_to_dom(in.xz_meta.xy));
}

fn triplanar_sample(tex: texture_2d<f32>, wp: vec3<f32>, n: vec3<f32>, scale: f32) -> vec4<f32> {
    let w = pow(abs(n), vec3<f32>(4.0));
    let wn = w / max(w.x + w.y + w.z, 1e-4);
    let sx = textureSample(tex, pbr_samp, wp.zy * scale);
    let sy = textureSample(tex, pbr_samp, wp.xz * scale);
    let sz = textureSample(tex, pbr_samp, wp.xy * scale);
    return sx * wn.x + sy * wn.y + sz * wn.z;
}

// The decal writes caustics into the DBuffer base colour; here they are added as sunlight on the bed.
const CAUSTICS_LIGHT_GAIN: f32 = 1.0;
// Graph default is -2 with unknown W units; -0.5 (one 16-slice loop per 2 s) is the visually matched rate.
const CAUSTICS_ANIMATION_SPEED: f32 = -0.5;
// AdvectionUVScale is 0.0045 /cm in the graph; the oracle's cell size on the river bed matches about three quarters of
// that once the atlas is read as 16 slices instead of one tile.
const CAUSTICS_UV_SCALE: f32 = 0.0034;


// VT_CausticsAnimation_01: the 2D source is a 4x4 atlas of 16 tileable 256^2 slices that loop along W.
// Samples the two neighbouring slices with a half-texel inset per mip so bilinear taps never cross a slice edge.
fn caustics_slice(uv: vec2<f32>, slice: f32, lod: f32) -> vec3<f32> {
    let inset = 0.5 * exp2(lod) / 256.0;
    let cell = clamp(fract(uv), vec2<f32>(inset), vec2<f32>(1.0 - inset));
    let origin = vec2<f32>(slice % 4.0, floor(slice * 0.25));
    return textureSampleLevel(caustics_tex, pbr_samp, (origin + cell) * 0.25, lod).rgb;
}

fn caustics_volume(uv: vec2<f32>, w: f32, lod_in: f32) -> vec3<f32> {
    let lod = clamp(lod_in, 0.0, 4.0);
    let fw = fract(w) * 16.0;
    let s0 = floor(fw);
    let s1 = (s0 + 1.0) % 16.0;
    return mix(caustics_slice(uv, s0, lod), caustics_slice(uv, s1, lod), fw - s0);
}

const US_SAND_WEIGHT: f32 = 0.3;

@fragment
fn fs_terrain(in: TerrainOut) -> @location(0) vec4<f32> {
    let sun_dir = safe_norm(u.sun_surge.xyz, vec3<f32>(0.4, 0.8, 0.4));
    let V = safe_norm(u.eye_time.xyz - in.world_pos, vec3<f32>(0.0, 1.0, 0.0));
    let preset_id = u32(u.preset_meta.x + 0.5);
    let t = u.eye_time.w;
    let geom_N = safe_norm(in.normal, vec3<f32>(0.0, 1.0, 0.0));

    let in_dom = in.domain_uv.x >= 0.0 && in.domain_uv.x <= 1.0 && in.domain_uv.y >= 0.0 && in.domain_uv.y <= 1.0;
    let uv = clamp(in.domain_uv, vec2<f32>(0.004), vec2<f32>(0.996));
    let state = textureSample(flux_state_tex, lin_samp, uv);
    let foam_s = textureSample(flux_foam_tex, lin_samp, uv);

    let depth = select(max(u.preset_meta.w - in.world_pos.y, 0.0), max(state.g, 0.0), in_dom);
    let vel = select(vec2<f32>(0.0), state.ba, in_dom);
    let foam = select(0.0, foam_s.r, in_dom);
    let swe_wet = select(0.0, foam_s.g, in_dom);

    // Real extracted UE 5.9 2K Landscape PBR textures (Cliff Rock + Grass + Sand)
    // Exact UE5 MI_LandscapeWorld parameters: SandColor=[0.359,0.310,0.252] on grayscale T_Sand_D,
    // T_GroundGrass_D alpha-composited over rich dark forest loam so white PNG background never leaks.
    let cliff_alb = triplanar_sample(cliff_d_tex, in.world_pos, geom_N, 0.10).rgb;
    let cliff_nrm = triplanar_sample(cliff_n_tex, in.world_pos, geom_N, 0.10).rgb * 2.0 - vec3<f32>(1.0);
    let grass_s = textureSample(grass_d_tex, pbr_samp, in.world_pos.xz * 0.22);
    let soil_base = vec3<f32>(0.10, 0.085, 0.062) * (0.85 + 0.30 * fbm2(in.world_pos.xz * 0.15));
    // Waterfall map (preset 0): the oracle ground is pale sand and grey rock with only dull, dry grass far from
    // the river, so the grass tint is a muted olive there (guess from the capture); other maps keep the lush tint.
    let grass_tint = select(vec3<f32>(0.42, 0.56, 0.24), vec3<f32>(0.40, 0.44, 0.26), u32(u.preset_meta.x + 0.5) == 0u);
    let grass_alb = mix(soil_base, grass_s.rgb * grass_tint, clamp(grass_s.a * 1.15, 0.0, 1.0));
    let grass_nrm = textureSample(grass_n_tex, pbr_samp, in.world_pos.xz * 0.22).rgb * 2.0 - vec3<f32>(1.0);
    let sand_luma = textureSample(sand_d_tex, pbr_samp, in.world_pos.xz * 0.24).r;
    let sand_nac = textureSample(sand_n_tex, pbr_samp, in.world_pos.xz * 0.24);
    let sand_micro = textureSample(sand_detail_n_tex, pbr_samp, in.world_pos.xz * 1.45).rgb * 2.0 - vec3<f32>(1.0);
    // Fine warm sunlit powdery coastal sand matching Windows FluidFlux 3.0!
    let sand_ao = mix(0.72, 1.05, sand_nac.b);
    let sand_grain = 0.94 + 0.12 * fbm2(in.world_pos.xz * 2.6);
    let sand_alb = vec3<f32>(0.62, 0.54, 0.42) * mix(0.84, 1.16, sand_luma) * sand_ao * sand_grain;
    let sand_nrm = safe_norm(
        vec3<f32>((sand_nac.r * 2.0 - 1.0) * 0.32 + sand_micro.x * 0.42, (sand_nac.g * 2.0 - 1.0) * 0.32 + sand_micro.y * 0.42, 1.0),
        vec3<f32>(0.0, 0.0, 1.0),
    );

    // Coast looks (2 FluxCoastlineMap, 3 FluxBeachMap) use the UE sand layer as extracted, M_Landscape.ps.hlsl
    // Local17-46 / Local119-140 (MF_Sand) with the MI_LandscapeWorld values:
    //   UV        = world_cm.xy * SandTileSize (0.0015 -> 0.15 / m)
    //   BaseColor = SandColor (0.359, 0.310, 0.252) * (T_Sand_NAC.a * 2)
    //   Normal.xy = (T_Sand_NAC.rg - 0.5) + 0.2 * T_Detail_N_01.rg sampled at world_cm * 0.00008 (0.008 / m: broad
    //               dune undulation, not grain), both scaled by the dry mask (wet sand is smooth)
    //   Roughness = 0.8 - saturate((2a - 1.1) * 3.5), AO = T_Sand_NAC.b
    // The GroundCobbleBumpOffset parallax (Local23-27) is left out. Other maps keep the earlier sand.
    let look_t = u32(u.cam_dry_flags.w + 0.5);
    let ue_sand = look_t == 2u || look_t == 3u;
    let us_nac = textureSample(sand_n_tex, pbr_samp, in.world_pos.xz * 0.15);
    let us_dune = textureSample(sand_detail_n_tex, pbr_samp, in.world_pos.xz * 0.008).rg * 2.0 - vec2<f32>(1.0);
    let us_h = us_nac.a * 2.0;
    // US_SAND_WEIGHT stands for Local15's landscape layer weight (weightmap . mask), which is not in the extract:
    // 0.3 is a guess that matches the smooth oracle beach (1.0 gave a dimpled surface).
    let us_alb = vec3<f32>(0.359375, 0.310114, 0.251563) * us_h * mix(1.0, us_nac.b, US_SAND_WEIGHT);
    let us_nxy = (us_nac.rg - vec2<f32>(0.5)) * US_SAND_WEIGHT + us_dune * 0.2;
    let us_rough = 0.8 - clamp((us_h - 1.1) * 3.5, 0.0, 1.0);

    let steep = 1.0 - smoothstep(0.35, 0.82, geom_N.y);
    let h_above = in.world_pos.y - u.preset_meta.w;
    var albedo = cliff_alb;
    var n_detail = cliff_nrm;
    var roughness = 0.84;

    if (preset_id == 0u) {
        // FluxWaterfallMap landscape (oracle cliff_lip / overlook shots): grey rock river bed, pale sand banks,
        // grass only as sparse patches away from the water.
        let flat_w = smoothstep(0.62, 0.88, geom_N.y);
        let bank_w = flat_w * (1.0 - smoothstep(0.0, 0.25, depth));
        // No green carpets on the flat ground beside the river (oracle cliff_lip): grass needs a much rarer noise
        // band, is cut 70% inside the simulation domain, and blends in at half strength. Thresholds are guesses.
        let river_band = select(0.0, 1.0, in_dom);
        let grass_w = bank_w * smoothstep(2.0, 9.0, h_above) * smoothstep(0.68, 0.84, fbm2(in.world_pos.xz * 0.012))
                    * (1.0 - swe_wet) * (1.0 - 0.7 * river_band);
        albedo = mix(cliff_alb * 0.65, sand_alb, bank_w * 0.80);
        albedo = mix(albedo, grass_alb, grass_w * 0.50);
        n_detail = mix(mix(cliff_nrm, sand_nrm, bank_w * 0.80), grass_nrm, grass_w * 0.50);
    } else if (preset_id == 3u) {
        let grass_w = smoothstep(0.62, 0.88, geom_N.y) * smoothstep(2.0, 9.0, h_above) * (1.0 - smoothstep(0.0, 0.25, depth));
        albedo = mix(cliff_alb * 0.65, grass_alb, grass_w * 0.85);
        n_detail = mix(cliff_nrm, grass_nrm, grass_w * 0.80);
    } else {
        let cliff_w = smoothstep(1.2, 4.5, h_above) * steep;
        let grass_w = smoothstep(2.2, 6.0, h_above) * (1.0 - steep);
        let sand_a = select(sand_alb, us_alb, ue_sand);
        let sand_nn = select(sand_nrm, safe_norm(vec3<f32>(us_nxy, 1.0), vec3<f32>(0.0, 0.0, 1.0)), ue_sand);
        albedo = mix(sand_a, grass_alb, grass_w * 0.82);
        albedo = mix(albedo, cliff_alb * 0.72, cliff_w * 0.90);
        n_detail = mix(sand_nn, grass_nrm, grass_w * 0.82);
        n_detail = mix(n_detail, cliff_nrm, cliff_w * 0.90);
        roughness = mix(select(0.82, us_rough, ue_sand), 0.88, cliff_w);
    }

    // Wet shoreline swash strip (crisp mirror-wet swash right by surf, dry powdery sand above!)
    let shore_wet = 1.0 - smoothstep(-0.04, 0.42, h_above);
    let d_plunge = length(in.world_pos - u.wf_meta.xyz);
    let spray_wet = select(0.0, 1.0 - smoothstep(8.0, 24.0, d_plunge), preset_id == 0u);
    var wetness = clamp(max(max(swe_wet * smoothstep(-0.2, 0.45, 0.45 - h_above), shore_wet), spray_wet * 0.92), 0.0, 1.0);
    if (u32(u.cam_dry_flags.w + 0.5) == 2u && in_dom) {
        // FluxCoastlineMap: the sand is wet exactly as far as the swash tongue of coast_surface reaches (its
        // maximum run-up at this alongshore position), which gives the oracle's sharp wet / dry boundary instead
        // of a height-based gradient. Just below the line the sand has started to dry (slightly lighter).
        let c_sd = textureSampleLevel(coast_curl_tex, lin_samp, uv, 0.0).x;
        let run_max = coast_runup_max(in.world_pos.xz, 0.0);
        let inland_t = -c_sd;
        let wet_line = 1.0 - smoothstep(run_max - 0.10, run_max + 0.12, inland_t);
        wetness = max(spray_wet * 0.92, wet_line * mix(1.0, 0.78, smoothstep(run_max - 3.0, run_max, inland_t)));
    }
    if (look_t == 3u) {
        // FluxBeachMap: MF_FluxWetCoastline (M_Landscape Local7-13), dry mask = saturate((z - (WaterHeight +
        // WetOffset)) / WetBlend)^2 with MI_LandscapeWorld WetOffset = 15 cm, WetBlend = 60 cm; the simulation's
        // wet map (MF_FluxSampleWet) keeps the swash strip wet where the surge has just retreated.
        let dry_l = clamp((h_above - 0.15) / 0.60, 0.0, 1.0);
        wetness = clamp(max(1.0 - dry_l * dry_l, swe_wet * (1.0 - smoothstep(0.3, 1.2, h_above))), 0.0, 1.0);
    }
    if (ue_sand) {
        // Wet layer: BaseColor * CoastlineColor.a (0.65; reading the alpha as the darkening is a guess),
        // Roughness -> CoastlineRoughness (0.35), sand normal scaled by max(dry, 0.05) (Local14).
        albedo *= mix(1.0, 0.65, wetness);
        roughness = mix(roughness, 0.35, wetness);
        n_detail = mix(vec3<f32>(0.0, 0.0, 1.0), n_detail, max((1.0 - wetness) * (1.0 - wetness), 0.05));
    } else {
        albedo *= mix(1.0, 0.38, wetness);
        roughness = mix(roughness, 0.13, wetness * 0.86);
    }

    // Perturb terrain normal using extracted tangent-space normal maps
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(geom_N.y) > 0.95);
    let T = safe_norm(cross(up_ref, geom_N), vec3<f32>(1.0, 0.0, 0.0));
    let B = safe_norm(cross(geom_N, T), vec3<f32>(0.0, 0.0, 1.0));
    let N = safe_norm(geom_N + (T * n_detail.x + B * n_detail.y) * 0.82, geom_N);

    // M_FluxCausticsDecal Local277-400 with graph defaults (reports/params.md section 6; UE cm): sun-projected,
    // 3-phase flow-advected caustics, shaped C * (C + CausticsIntensityAdd) * CausticsIntensityScale, visibility
    // rising with flow speed, depth fade-in/out and foam shadow. T_CausticsAnimation_01 is the 4x4 slice atlas
    // of the volume texture (caustics_volume).
    var caustics_rgb = vec3<f32>(0.0);
    if (depth > 0.02 && depth < 11.0) {
        let d_cm = depth * 100.0;
        let c_uv0 = sun_dir.xz * (0.008 * d_cm) + in.world_pos.xz * 100.0 * CAUSTICS_UV_SCALE;
        let c_wob = sin((c_uv0 * 0.7 + vec2<f32>(t * 0.30000001)) * 6.28318548).yx * 0.03;
        let c_base = c_uv0 + c_wob;
        let cph3 = fract(vec3<f32>(fract(t * -0.8)) + vec3<f32>(0.0, 0.33333334, 0.66666669));
        let cw3 = (vec3<f32>(1.0) - cos(cph3 * 6.28318548)) * 0.33333334;
        let c_flow = vel * 100.0 * (0.005625 * CAUSTICS_UV_SCALE / 0.0045);
        let c_lod = (0.003 * d_cm) * (0.003 * d_cm);
        // MF_CausticsSample: W = Time * CausticsAnimationSpeed + ZBasedAnimationSpeed * Depth + per-layer offset.
        let c_w = t * CAUSTICS_ANIMATION_SPEED + 0.02 * d_cm;
        let cc = caustics_volume(c_base + (cph3.x - 0.5) * c_flow, c_w + 0.112, c_lod) * cw3.x
               + caustics_volume(c_base + vec2<f32>(0.66000003, 0.33000001) + (cph3.y - 0.5) * c_flow, c_w + 0.323, c_lod) * cw3.y
               + caustics_volume(c_base + vec2<f32>(0.33000001, 0.66000003) + (cph3.z - 0.5) * c_flow, c_w + 0.6345, c_lod) * cw3.z;
        let c_shaped = cc * (cc + vec3<f32>(0.3)) * 4.0;
        let c_face = clamp(dot(safe_norm(N + vec3<f32>(0.0, 0.5, 0.0), N), sun_dir) + 0.3, 0.0, 1.0);
        // VisibilityBase + |v| * VisibilityVelocityScale / 1000; ocean presets add a wave-motion allowance
        // because their orbital velocity is not in the SWE field.
        let c_vis = clamp(length(vel) * 100.0 * 0.001 + 0.1 + u.preset_meta.y * 0.4, 0.0, 1.0);
        let c_out = 1.0 - clamp(d_cm * 0.000909091, 0.0, 1.0);
        let c_depth = c_out * c_out * clamp((d_cm - 2.0) * 0.0333333, 0.0, 1.0);
        let c_foam = clamp(3.0 - 6.0 * foam * clamp(d_cm * 0.035, 0.0, 1.0), 0.0, 1.0);
        caustics_rgb = c_shaped * (c_face * c_vis * c_depth * c_foam * CAUSTICS_LIGHT_GAIN);
    }

    let ndotl = max(dot(N, sun_dir), 0.0);
    let shadow = sample_pcf_shadow(in.world_pos, geom_N, max(dot(geom_N, sun_dir), 0.0));
    // FluxBeachMap storm (look 3): the sun is hidden as in fs_water (x0.03) and the overcast dome is the key
    // light. Its level / blue cast are fitted so UE-albedo sand lands on the oracle sand after the storm grade
    // of fs_post (not extracted: the SkyLight intensity is not recorded per map).
    let storm_t = look_t == 3u;
    // Look 2: x1.30 fits the UE-albedo sand to the oracle's sunlit beach (exposure stand-in, guess).
    let sun_col = vec3<f32>(3.85, 3.55, 2.98) * select(select(1.0, 1.30, look_t == 2u), 0.03, storm_t);
    let sky_amb = select(mix(vec3<f32>(0.045, 0.055, 0.065), vec3<f32>(0.16, 0.30, 0.54), 0.5 + 0.5 * N.y) * 0.48,
                         vec3<f32>(1.94, 1.95, 2.35) * mix(0.55, 1.0, 0.5 + 0.5 * N.y), storm_t);

    // Physical Beer-Lambert sunlight extinction down through the water column onto submerged sand/seabed!
    // Keeps underwater seafloor in deep moody ocean teal-blue with crisp glowing caustic webs!
    let eye_sub = u.eye_time.y < u.preset_meta.w - 0.04;
    let sub_d = max(u.preset_meta.w - in.world_pos.y, 0.0);
    let sun_water_trans = select(
        vec3<f32>(1.0),
        exp(-vec3<f32>(0.26, 0.12, 0.08) * (sub_d / max(sun_dir.y, 0.30))),
        sub_d > 0.02 && eye_sub,
    );
    let eff_sky_amb = select(
        sky_amb,
        mix(sky_amb, vec3<f32>(0.010, 0.045, 0.068), smoothstep(0.05, 1.4, sub_d)),
        eye_sub,
    );

    let H = safe_norm(sun_dir + V, N);
    let ndoth = max(dot(N, H), 0.0);
    let fresnel = 0.03 + 0.97 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    let spec = sun_col * sun_water_trans * pow(ndoth, mix(18.0, 220.0, 1.0 - roughness)) * (0.06 + 0.65 * wetness) * ndotl * shadow;
    let wet_refl = eval_sky_linear(reflect(-V, N), sun_dir) * fresnel * wetness * select(0.52, 0.05, eye_sub);

    // Coast looks: a submerged bed has no air interface, so the wet-sand sky mirror / sun gloss stop at the
    // waterline, and the caustic light is reflected by the sand albedo (x2: guess for the decal's gain) instead
    // of being added as white light; both otherwise veil the shallows milky white at grazing view angles.
    let bed_sub = select(0.0, smoothstep(0.0, 0.06, u.preset_meta.w - in.world_pos.y), ue_sand);
    let caus_alb = select(vec3<f32>(1.0), albedo * 2.0, ue_sand);
    let uw_caus_gain = select(1.0, 1.65, eye_sub);
    var col = albedo * (eff_sky_amb + sun_col * sun_water_trans * (1.0 / PI) * ndotl * shadow)
            + caustics_rgb * caus_alb * sun_col * mix(vec3<f32>(1.0), vec3<f32>(0.88, 1.32, 1.18), select(0.0, 1.0, eye_sub)) * (select(0.30, 0.14, eye_sub) + select(0.70, 0.86, eye_sub) * shadow) * uw_caus_gain
            + (spec + wet_refl) * (1.0 - bed_sub);

    let dist = length(u.eye_time.xyz - in.world_pos);
    let fog_t = 1.0 - exp(-0.00042 * max(dist - 85.0, 0.0));
    let far_fog_col = select(vec3<f32>(0.36, 0.56, 0.78), vec3<f32>(0.010, 0.055, 0.088), eye_sub);
    col = mix(col, far_fog_col, clamp(fog_t, 0.0, 0.58));
    return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}

// ----------------------------------------------------------------------------
// 3. FluidFlux Water: Depth-Tested Refraction + 18-Step Verbatim SSR +
//    Real T_DetailWaveTexture_01 + T_Seafoam_03_NSH + T_WaveFoam + Shadows
// ----------------------------------------------------------------------------
struct WaterOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) flow_depth: vec4<f32>, // x=depth, y=vx, z=vz, w=swe_foam
    @location(3) crest_meta: vec4<f32>, // x=breaking, y=ifft_foam, z=skirt, w=wave_y
    @location(4) wf_mask_meta: vec4<f32>, // x=water_mask, y=valid_4, z=steep_raw, w=above_pool_v
    @location(5) coast_meta: vec4<f32>, // x=signed shoreline distance (m), yz=onshore dir, w=1 on coast-wave vertices
    @location(6) raw_xz: vec2<f32>, // undisplaced grid XZ for exact domain-skirt clipping
};

fn sample_ifft_disp(xz: vec2<f32>) -> vec4<f32> {
    let d0 = textureSampleLevel(ifft_disp_tex, repeat_samp, xz / 250.0, 0, 0.0);
    let d1 = textureSampleLevel(ifft_disp_tex, repeat_samp, xz / 67.0, 1, 0.0);
    let d2 = textureSampleLevel(ifft_disp_tex, repeat_samp, xz / 17.0, 2, 0.0);
    return d0 + d1 * 0.85 + d2 * 0.55;
}

fn sample_ifft_nf(xz: vec2<f32>) -> vec4<f32> {
    let n0 = textureSampleLevel(ifft_nf_tex, repeat_samp, xz / 250.0, 0, 0.0);
    let n1 = textureSampleLevel(ifft_nf_tex, repeat_samp, xz / 67.0, 1, 0.0);
    let n2 = textureSampleLevel(ifft_nf_tex, repeat_samp, xz / 17.0, 2, 0.0);
    let n = safe_norm(vec3<f32>(n0.x + n1.x * 0.9 + n2.x * 0.7, 1.0, n0.z + n1.z * 0.9 + n2.z * 0.7), vec3<f32>(0.0, 1.0, 0.0));
    return vec4<f32>(n, clamp(max(n0.w, max(n1.w, n2.w)), 0.0, 1.0));
}

// Exact obstacle-aware wet-only bilinear surface sampling from 512x512 SWE textures:
// NEVER blends rock_top_y (+5m) into adjacent wet water vertices (100% eliminates spiky boulder skirts!).
struct WetSample {
    surf_y: f32,
    depth: f32,
    vel: vec2<f32>,
    foam: f32,
    breaking: f32,
    valid: f32,
    bed_y: f32,
    max_depth_5: f32,
};

fn dom_texel_to_xz(p: vec2<i32>, dims: vec2<i32>) -> vec2<f32> {
    let uv = (vec2<f32>(p) + vec2<f32>(0.5)) / vec2<f32>(dims);
    if (u.flux_flags.x > 0.5) {
        return vec2<f32>(
            u.flux_domain_ext.x + (uv.y - 0.5) * u.flux_domain_ext.z,
            u.flux_domain_ext.y + (0.5 - uv.x) * u.flux_domain_ext.w,
        );
    }
    return u.flux_domain.xy + uv * u.flux_domain.z;
}

fn is_valid_wet_cell(p: vec2<i32>, dims: vec2<i32>, s: vec4<f32>, f: vec4<f32>, preset_id: u32) -> bool {
    if (preset_id == 0u && u.flux_flags.x > 0.5) {
        return s.g > 0.025;
    }
    if (f.a >= 0.15 || s.g <= 0.015) {
        return false;
    }
    let xz = dom_texel_to_xz(p, dims);
    let w_cap = select(u.preset_meta.w, u.preset_meta.w - max(xz.y + 25.0, 0.0) * 0.022, preset_id == 3u);
    if (s.r > w_cap + 0.10) {
        return false;
    }
    if (preset_id != 3u) {
        let land_h = sample_landscape_h(xz);
        if (s.r > land_h + 0.18) {
            return false;
        }
    }
    return true;
}

fn sample_wet_swe(uv: vec2<f32>, preset_id: u32) -> WetSample {
    let dims = vec2<i32>(textureDimensions(flux_state_tex, 0));
    let fcoord = clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998)) * vec2<f32>(dims - vec2<i32>(1));
    let i0 = vec2<i32>(floor(fcoord));
    let i1 = min(i0 + vec2<i32>(1, 1), dims - vec2<i32>(1));
    let frac = fcoord - vec2<f32>(i0);

    let pts = array<vec2<i32>, 4>(
        vec2<i32>(i0.x, i0.y),
        vec2<i32>(i1.x, i0.y),
        vec2<i32>(i0.x, i1.y),
        vec2<i32>(i1.x, i1.y),
    );
    let wts = array<f32, 4>(
        (1.0 - frac.x) * (1.0 - frac.y),
        frac.x * (1.0 - frac.y),
        (1.0 - frac.x) * frac.y,
        frac.x * frac.y,
    );

    var w_sum = 0.0;
    var surf_acc = 0.0;
    var depth_acc = 0.0;
    var vel_acc = vec2<f32>(0.0);
    var foam_acc = 0.0;
    var brk_acc = 0.0;
    var bed_acc = 0.0;
    var max_d5 = 0.0;

    for (var k = 0; k < 4; k = k + 1) {
        let s = textureLoad(flux_state_tex, pts[k], 0);
        let f = textureLoad(flux_foam_tex, pts[k], 0);
        let nh = textureLoad(flux_nh_tex, pts[k], 0);
        max_d5 = max(max_d5, max(s.g, nh.g));
        bed_acc += s.r * wts[k];
        if (is_valid_wet_cell(pts[k], dims, s, f, preset_id)) {
            let w = wts[k];
            w_sum += w;
            // Preserve exact UE 5.9 M_HeightWetUpdate NormalHeight smoothed surface (eliminates cliff stair-steps!)
            let raw_h = s.r + s.g;
            let smooth_h = select(raw_h, nh.r, abs(nh.r - raw_h) < 3.5);
            surf_acc += smooth_h * w;
            depth_acc += s.g * w;
            vel_acc += s.ba * w;
            foam_acc += f.r * w;
            brk_acc += f.b * w;
        }
    }

    if (w_sum < 0.001) {
        if (preset_id == 0u && u.flux_flags.x > 0.5) {
            return WetSample(bed_acc, 0.0, vec2<f32>(0.0), 0.0, 0.0, 0.0, bed_acc, max_d5);
        }
        let c = clamp(vec2<i32>(round(fcoord)), vec2<i32>(1), dims - vec2<i32>(2));
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let p = c + vec2<i32>(dx, dy);
                let s = textureLoad(flux_state_tex, p, 0);
                let f = textureLoad(flux_foam_tex, p, 0);
                let nh = textureLoad(flux_nh_tex, p, 0);
                max_d5 = max(max_d5, max(s.g, nh.g));
                if (is_valid_wet_cell(p, dims, s, f, preset_id)) {
                    w_sum += 1.0;
                    let raw_h = s.r + s.g;
                    let smooth_h = select(raw_h, nh.r, abs(nh.r - raw_h) < 3.5);
                    surf_acc += smooth_h;
                    depth_acc += s.g;
                    vel_acc += s.ba;
                    foam_acc += f.r;
                    brk_acc += f.b;
                }
            }
        }
        if (w_sum > 0.0) {
            return WetSample(surf_acc / w_sum, max(depth_acc / w_sum, 0.04), vel_acc / w_sum, foam_acc / w_sum, brk_acc / w_sum, 0.5, bed_acc, max_d5);
        }
        return WetSample(bed_acc, 0.0, vec2<f32>(0.0), 0.0, 0.0, 0.0, bed_acc, max_d5);
    }

    let inv_w = 1.0 / w_sum;
    let out_valid = select(1.0, clamp(w_sum, 0.0, 1.0), preset_id == 0u && u.flux_flags.x > 0.5);
    return WetSample(surf_acc * inv_w, depth_acc * inv_w, vel_acc * inv_w, foam_acc * inv_w, brk_acc * inv_w, out_valid, bed_acc, max_d5);
}

// FluxCoastlineMap shore waves (look 2). UE has no shallow-water domain on this map: BP_FluxCoastlineDomain bakes a
// jump-flood shoreline distance + direction map (M_CombineCoastlineData) and the surface material indexes a wave
// profile by that distance. Here coast_curl_tex carries (signed distance m, onshore dir xz, envelope) and the
// profile is analytic: shoaling crest -> steep breaking front -> bore -> swash film running up the dry sand.
struct CoastSurf {
    y: f32,
    depth: f32,
    foam: f32,
    lean: f32,
    dir: vec2<f32>,
    vel: f32,
    deep: f32,
    sd: f32,
};

// Phase helpers shared by coast_surface (vertex) and the per-pixel surf foam / wet-sand line, so all three agree.
const COAST_CREST_S: f32 = 0.35;
// Look 2 (FluxCoastlineMap) shore-wave length (m) / period (s) of coast_surface.
const COAST_WAVE_LEN_M: f32 = 13.0;
const COAST_PERIOD_S: f32 = 5.2;
// MI_OceanOver_* CoastlineFoamDistance = 400 cm, CoastlineFoamScale = 2.0 (FLUIDFLUX_EXHAUSTION_SPEC.md 5.2).
const COASTLINE_FOAM_DISTANCE_M: f32 = 4.0;
const COASTLINE_FOAM_SCALE: f32 = 2.0;

// Alongshore phase wobble from smooth world-space waves (the jump-flood direction is piecewise constant).
fn coast_wob(xz: vec2<f32>, t: f32) -> f32 {
    return 0.11 * sin(xz.x * 0.093 + xz.y * 0.031 + 1.3) + 0.06 * sin(xz.x * 0.041 - xz.y * 0.117 - t * 0.2)
         + 0.04 * sin(xz.x * 0.23 + xz.y * 0.19 + 0.7);
}

// Furthest swash run-up (m inland of the still-water line) at this alongshore position.
fn coast_runup_max(xz: vec2<f32>, storm: f32) -> f32 {
    let along = xz.x * 0.71 + xz.y * 0.53;
    return mix(6.5, 2.6, storm) + 1.6 * sin(along * 0.19 + 2.0) + 0.7 * sin(along * 0.47);
}

// Run-up tongue extent (0..1 of coast_runup_max) against the swash phase q (periods since the crest landed).
fn coast_run_shape(q: f32) -> f32 {
    let rise = sin(clamp(q / 0.28, 0.0, 1.0) * 1.5707963);
    return mix(rise, 0.10, smoothstep(0.28, 1.0, q));
}

fn coast_surface(xz: vec2<f32>, t: f32) -> CoastSurf {
    let uv = clamp(world_to_dom(xz), vec2<f32>(0.002), vec2<f32>(0.998));
    let sd = textureSampleLevel(coast_curl_tex, lin_samp, uv, 0.0);
    let d = sd.x;
    let dl = max(length(sd.yz), 1e-4);
    let dir = sd.yz / dl;
    let bed = sample_landscape_h(xz);
    let sea = u.preset_meta.w;
    let storm = f32(u32(u.cam_dry_flags.w + 0.5) == 3u);
    let wob = coast_wob(xz, t);
    let wave_len = mix(COAST_WAVE_LEN_M, 9.0, storm);
    let period = mix(COAST_PERIOD_S, 4.2, storm);
    let crest_s = COAST_CREST_S;
    let dpos = max(d, 0.0);
    let s = fract(dpos / wave_len + t / period + wob);
    let shoal = 1.0 - smoothstep(12.0, 45.0, d);
    let deep = smoothstep(28.0, 62.0, d);
    // Asymmetric crest: the shoreward face (s < crest) steepens as the wave shoals.
    let w_front = mix(0.26, 0.085, shoal);
    let ds = s - crest_s;
    let peaked = exp(-(ds * ds) / select(0.30 * 0.30, w_front * w_front, ds < 0.0));
    let p = mix(0.5 + 0.5 * cos(6.2831853 * ds), peaked, shoal);
    let still_depth = max(sea - bed, 0.0);
    let amp = min(mix(0.85, 0.55, storm) * (0.42 + 0.58 * shoal) * smoothstep(-0.5, 7.0, d) * (1.0 - deep * 0.85), 0.75 * still_depth + 0.08);
    let h = amp * (p - 0.22);
    // Swash: time (in periods) since the crest reached the shoreline drives the run-up tongue.
    let q = fract(t / period + wob - crest_s);
    let runup = max(coast_runup_max(xz, storm) * coast_run_shape(q), 0.05);
    let inland = max(-d, 0.0);
    let film_t = clamp(1.0 - inland / runup, 0.0, 1.0);
    let film = 0.14 * pow(film_t, 0.78) * smoothstep(0.0, 0.14, film_t);
    let dry_dip = 0.035 * smoothstep(0.0, 0.45, inland - runup);
    let surf = max(sea + h, bed + film - dry_dip);
    let depth = max(surf - bed, 0.0);
    // Breaking foam: spilling crest in the surf zone, turbulent bore behind it, lace over the swash film.
    let surf_zone = 1.0 - smoothstep(9.0, 17.0, d);
    let crest_foam = smoothstep(0.45, 0.85, p) * surf_zone;
    let bore = exp(-max(ds, 0.0) / mix(0.30, 0.55, storm)) * step(0.0, ds) * (1.0 - smoothstep(5.0, mix(12.0, 20.0, storm), d)) * mix(0.75, 0.85, storm);
    let swash_w = 1.0 - smoothstep(0.0, mix(3.5, 7.0, storm), d);
    let swash_foam = (mix(0.90, 0.40, smoothstep(0.20, 0.95, q)) + 0.5 * smoothstep(0.55, 1.0, 1.0 - film_t)) * swash_w;
    let foam = clamp(max(max(crest_foam, bore), swash_foam), 0.0, 1.0);
    let vel = mix(2.2 * p * shoal, mix(3.2, -1.6, smoothstep(0.22, 0.45, q)), swash_w);
    let lean = amp * p * (0.25 + 1.1 * shoal * surf_zone);
    return CoastSurf(surf, depth, foam, lean, dir, vel, deep, d);
}

@vertex
fn vs_water(in: GridIn) -> WaterOut {
    let xz = in.xz_meta.xy;
    let skirt = in.xz_meta.z;
    let uv = clamp(world_to_dom(xz), vec2<f32>(0.004), vec2<f32>(0.996));
    let dims_w = vec2<f32>(textureDimensions(flux_state_tex, 0));
    let txl_x = 1.0 / max(dims_w.x, 128.0);
    let txl_y = 1.0 / max(dims_w.y, 128.0);
    let preset_id_v = u32(u.preset_meta.x + 0.5);
    let u_neg_z = u.flux_flags.x > 0.5;
    let cell_m = max(u.flux_flags.y, u.flux_domain.w);
    let ws = sample_wet_swe(uv, preset_id_v);
    let wsl = sample_wet_swe(clamp(uv - vec2<f32>(txl_x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), preset_id_v);
    let wsr = sample_wet_swe(clamp(uv + vec2<f32>(txl_x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), preset_id_v);
    let wst = sample_wet_swe(clamp(uv - vec2<f32>(0.0, txl_y), vec2<f32>(0.0), vec2<f32>(1.0)), preset_id_v);
    let wsb = sample_wet_swe(clamp(uv + vec2<f32>(0.0, txl_y), vec2<f32>(0.0), vec2<f32>(1.0)), preset_id_v);
    let curl = textureSampleLevel(coast_curl_tex, lin_samp, uv, 0.0);

    var depth = ws.depth;
    var wp = vec3<f32>(xz.x, ws.surf_y, xz.y);
    let hl = select(ws.surf_y, wsl.surf_y, wsl.valid > 0.1);
    let hr = select(ws.surf_y, wsr.surf_y, wsr.valid > 0.1);
    let ht = select(ws.surf_y, wst.surf_y, wst.valid > 0.1);
    let hb = select(ws.surf_y, wsb.surf_y, wsb.valid > 0.1);
    var n = select(
        safe_norm(vec3<f32>(hl - hr, 2.0 * cell_m, ht - hb), vec3<f32>(0.0, 1.0, 0.0)),
        safe_norm(vec3<f32>(ht - hb, 2.0 * cell_m, hr - hl), vec3<f32>(0.0, 1.0, 0.0)),
        u_neg_z,
    );
    var ifft_foam = 0.0;
    var wave_y = 0.0;
    var curl_foam = 0.0;
    let valid_4 = (step(0.1, wsl.valid) + step(0.1, wsr.valid) + step(0.1, wst.valid) + step(0.1, wsb.valid)) * 0.25;
    let steep_raw = clamp(1.0 - max(n.y, 0.0), 0.0, 1.0);
    let above_pool_v = smoothstep(u.preset_meta.w + 1.0, u.preset_meta.w + 4.5, wp.y);
    let land_h_wf = select(wp.y, sample_landscape_h(xz), preset_id_v == 0u && u.preset_meta.z > 0.5);
    let above_pool_cliff = smoothstep(u.preset_meta.w + 1.0, u.preset_meta.w + 4.5, min(wp.y, land_h_wf));
    var water_mask = 1.0;

    let look_v = u32(u.cam_dry_flags.w + 0.5);
    let is_coast_look = (look_v == 2u) || (look_v == 3u);
    // Gate hardware NaN dry-triangle discard strictly to elevated Waterfall cliff rock (above_pool_v > 0.35),
    // River, or steep non-coast terrain. Never NaN-punch Waterfall plunge-pool / river boulders!
    let max_depth_5tap = max(
        max(ws.depth, ws.max_depth_5),
        max(max(wsl.depth, wsr.depth), max(wst.depth, wsb.depth)),
    );
    let dry_thresh = select(0.018, 0.024, preset_id_v == 0u && u_neg_z);
    let allow_dry_discard = (preset_id_v == 0u && above_pool_cliff > 0.35)
        || (preset_id_v == 3u)
        || (!is_coast_look && preset_id_v != 0u && steep_raw > 0.35);
    let dry_discard = (skirt < 0.5) && allow_dry_discard && (max_depth_5tap < dry_thresh);

    let local_water_cap = select(u.preset_meta.w, u.preset_meta.w - max(xz.y + 25.0, 0.0) * 0.022, preset_id_v == 3u);
    let dom_min_v = u.flux_domain.xy;
    let dom_max_v = u.flux_domain.xy + vec2<f32>(u.flux_domain.z);
    let edge_dist = min(min(xz.x - dom_min_v.x, dom_max_v.x - xz.x), min(xz.y - dom_min_v.y, dom_max_v.y - xz.y));
    let is_isl_v = look_v == 5u;
    let dom_border = 1.0 - smoothstep(0.0, select(14.0, 6.0, is_isl_v), edge_dist);
    // Unified Poseidon IFFT displacement scale shared identically between inner offshore & outer skirt (zero border step!)
    let sea_xz = select(select(0.40, 0.42, is_isl_v), 0.95, look_v == 1u);
    let sea_y = select(select(0.50, 0.52, is_isl_v), 1.0, look_v == 1u);
    let sea_n_mix = select(0.88, 1.0, look_v == 1u || look_v == 2u);
    var coast_vel = vec2<f32>(0.0);
    var coast_on = false;
    var coast_meta = vec4<f32>(0.0);

    if ((look_v == 2u || look_v == 3u) && skirt < 0.5) {
        let tc = u.eye_time.w;
        let ce = 0.45;
        let cs = coast_surface(xz, tc);
        let cl = coast_surface(xz - vec2<f32>(ce, 0.0), tc);
        let cr = coast_surface(xz + vec2<f32>(ce, 0.0), tc);
        let ct = coast_surface(xz - vec2<f32>(0.0, ce), tc);
        let cb = coast_surface(xz + vec2<f32>(0.0, ce), tc);
        coast_on = true;
        let off_border = dom_border * smoothstep(2.0, 10.0, cs.sd);
        let shore_wave_fade = 1.0 - off_border;
        let sea_lvl = u.preset_meta.w;
        let faded_y = mix(sea_lvl, cs.y, shore_wave_fade);
        depth = max(faded_y - sample_landscape_h(xz), 0.0);
        if (cs.depth <= 0.002) {
            depth = 0.0;
        }
        wp = vec3<f32>(xz.x + cs.dir.x * cs.lean * shore_wave_fade, faded_y, xz.y + cs.dir.y * cs.lean * shore_wave_fade);
        let shore_n = safe_norm(vec3<f32>(cl.y - cr.y, 2.0 * ce, ct.y - cb.y), vec3<f32>(0.0, 1.0, 0.0));
        n = safe_norm(mix(vec3<f32>(0.0, 1.0, 0.0), shore_n, shore_wave_fade), vec3<f32>(0.0, 1.0, 0.0));
        curl_foam = cs.foam * shore_wave_fade;
        coast_vel = cs.dir * (cs.vel * shore_wave_fade);
        coast_meta = vec4<f32>(cs.sd, cs.dir, 1.0);
        wave_y = faded_y - sea_lvl;
        if (depth <= 0.002) {
            water_mask = 0.0;
            depth = 0.0;
        }
        // Ramp cleanly to full Poseidon open-sea IFFT swells outside the surf zone & seamlessly at the domain border!
        let off_ifft = select(max(cs.deep, off_border), max(cs.deep, max(smoothstep(10.0, 34.0, cs.sd), off_border)), look_v == 2u);
        let disp = sample_ifft_disp(xz) * off_ifft;
        let nf = sample_ifft_nf(xz);
        wp += vec3<f32>(disp.x * sea_xz, disp.y * sea_y, disp.z * sea_xz);
        let n_blend = mix(off_ifft * 0.90, sea_n_mix, off_border);
        n = safe_norm(mix(n, nf.xyz, n_blend), n);
        ifft_foam = nf.w * off_ifft * 0.45;
        wave_y += disp.y * sea_y;
    } else if (skirt > 0.5) {
        depth = 18.0;
        let dom_min = u.flux_domain.xy + vec2<f32>(1.5);
        let dom_max = u.flux_domain.xy + vec2<f32>(u.flux_domain.z - 1.5);
        let inside_inner = xz.x > dom_min.x && xz.x < dom_max.x && xz.y > dom_min.y && xz.y < dom_max.y;
        let land_h = sample_landscape_h(xz);
        if ((look_v == 2u || look_v == 3u || look_v == 5u) && u.preset_meta.z > 0.5) {
            // Exact seabed depth continuity across the inner-domain border for Coastline, Beach & Island.
            depth = clamp(u.preset_meta.w - land_h, 0.0, 60.0);
        }
        let sk_out = max(max(dom_min_v.x - xz.x, xz.x - dom_max_v.x), max(dom_min_v.y - xz.y, xz.y - dom_max_v.y));
        let d2_sk = 0.55 * (1.0 - smoothstep(18.0, 90.0, max(sk_out, 0.0)));
        let disp = (textureSampleLevel(ifft_disp_tex, repeat_samp, xz / 250.0, 0, 0.0)
                  + textureSampleLevel(ifft_disp_tex, repeat_samp, xz / 67.0, 1, 0.0) * 0.85
                  + textureSampleLevel(ifft_disp_tex, repeat_samp, xz / 17.0, 2, 0.0) * d2_sk) * u.preset_meta.y;
        let nf = sample_ifft_nf(xz);
        wp = vec3<f32>(xz.x + disp.x * sea_xz, u.preset_meta.w + disp.y * sea_y, xz.y + disp.z * sea_xz);
        n = safe_norm(mix(vec3<f32>(0.0, 1.0, 0.0), nf.xyz, u.preset_meta.y * sea_n_mix), vec3<f32>(0.0, 1.0, 0.0));
        ifft_foam = nf.w * u.preset_meta.y * select(1.0, 0.72, is_isl_v);
        wave_y = disp.y * sea_y;
        if (inside_inner || (u.preset_meta.z > 0.5 && land_h > u.preset_meta.w + 0.08)) {
            water_mask = 0.0;
        }
    } else if (ws.valid < 0.25 || depth <= 0.025) {
        if (preset_id_v == 0u && u_neg_z) {
            let near_pool_water = (above_pool_cliff <= 0.35)
                && (max_depth_5tap > 0.024 || (u.preset_meta.z > 0.5 && land_h_wf < u.preset_meta.w - 0.02));
            if (near_pool_water) {
                var pool_y_acc = 0.0;
                var pool_w_acc = 0.0;
                if (wsl.valid > 0.1 && abs(wsl.surf_y - u.preset_meta.w) < 0.8) { pool_y_acc += wsl.surf_y; pool_w_acc += 1.0; }
                if (wsr.valid > 0.1 && abs(wsr.surf_y - u.preset_meta.w) < 0.8) { pool_y_acc += wsr.surf_y; pool_w_acc += 1.0; }
                if (wst.valid > 0.1 && abs(wst.surf_y - u.preset_meta.w) < 0.8) { pool_y_acc += wst.surf_y; pool_w_acc += 1.0; }
                if (wsb.valid > 0.1 && abs(wsb.surf_y - u.preset_meta.w) < 0.8) { pool_y_acc += wsb.surf_y; pool_w_acc += 1.0; }
                let raw_pool_y = select(u.preset_meta.w + 0.08, pool_y_acc / max(pool_w_acc, 1.0), pool_w_acc > 0.5);
                let pool_y = clamp(raw_pool_y, u.preset_meta.w - 0.35, u.preset_meta.w + 0.45);
                wp.y = pool_y;
                n = vec3<f32>(0.0, 1.0, 0.0);
                water_mask = 1.0;
                depth = max(pool_y - land_h_wf, 0.12);
            } else {
                wp.y = ws.bed_y - 0.14;
                water_mask = 0.0;
                depth = 0.0;
            }
        } else if (preset_id_v == 4u || is_isl_v) {
            let land_h_v = sample_landscape_h(xz);
            let is_dry_island = is_isl_v && (u.preset_meta.z > 0.5) && (land_h_v >= u.preset_meta.w + 0.02);
            if (is_dry_island) {
                wp.y = local_water_cap;
                n = vec3<f32>(0.0, 1.0, 0.0);
                water_mask = 0.0;
                depth = 0.0;
            } else {
                // Full continuous Poseidon 3-cascade ocean surface across the entire Island tunnel ceiling & flanks!
                let min_d = select(1.0, 2.0, is_isl_v && (u.eye_time.y < u.preset_meta.w - 0.04));
                wp.y = u.preset_meta.w;
                n = vec3<f32>(0.0, 1.0, 0.0);
                depth = max(u.preset_meta.w - land_h_v, min_d);
                water_mask = 1.0;
                if (u.preset_meta.y > 0.01) {
                    let off = smoothstep(0.35, 2.2, depth) * u.preset_meta.y;
                    let disp = sample_ifft_disp(xz);
                    let nf = sample_ifft_nf(xz);
                    wp += vec3<f32>(disp.x * sea_xz, disp.y * sea_y, disp.z * sea_xz) * off;
                    n = safe_norm(mix(n, nf.xyz, off * sea_n_mix), n);
                    ifft_foam = nf.w * off * 0.45;
                    wave_y += disp.y * sea_y * off;
                }
            }
        } else {
            wp.y = local_water_cap;
            n = vec3<f32>(0.0, 1.0, 0.0);
            water_mask = 0.0;
            depth = 0.0;
        }
    } else if (preset_id_v == 0u && u_neg_z) {
        // Verbatim M_FluxSurfaceOver.vs.hlsl:275-475 + MI_WaterfallOver:
        // 1) Outward XY cliff push (Local993 + Local1002) arching water cleanly IN FRONT of basalt cliff
        // 2) Continuous 3D flow-advected wave billows (DetailWaveHeight=0.33, Length=12.0, Choppiness=-0.20)
        let wet_cov = smoothstep(0.24, 0.94, ws.valid) * smoothstep(0.025, 0.18, depth);
        water_mask = wet_cov * mix(1.0, smoothstep(0.22, 0.94, valid_4), smoothstep(0.18, 0.45, steep_raw));

        let thickness_gain = clamp(depth * 5.0, 0.0, 1.0); // StateSteepnessFromHeight = 0.05 cm^-1
        let steep_push = smoothstep(0.12, 0.46, steep_raw) * above_pool_v * smoothstep(0.20, 0.88, valid_4);
        let normal_push_xz = n.xz * (0.44 * thickness_gain * steep_push);
        let vel_len = length(ws.vel);
        let vel_dir = select(vec2<f32>(0.0, 1.0), ws.vel / max(vel_len, 1e-4), vel_len > 0.08);
        let vel_push_xz = vel_dir * (min(vel_len, 1.90 * 2.8) * 0.065 * thickness_gain * steep_push);
        wp.x += normal_push_xz.x + vel_push_xz.x;
        wp.z += normal_push_xz.y + vel_push_xz.y;

        // 3D flow-advected wave billows (DetailWaveHeight=0.33 m, DetailWaveLength=12.0 m, Choppiness=-0.20)
        let v_adv = clamp(vel_len * 0.72 + steep_raw * 2.6, 0.6, 4.2);
        let fall_s = dot(xz, vel_dir) - wp.y * (1.15 * steep_raw);
        let cross_s = dot(xz, vec2<f32>(-vel_dir.y, vel_dir.x));
        let k1 = 6.2831853 / 12.0;
        let k2 = 6.2831853 / 5.4;
        let ph1 = fall_s * k1 - u.eye_time.w * (v_adv * k1) + sin(cross_s * 0.35 + u.eye_time.w * 0.6) * 0.85;
        let ph2 = fall_s * k2 - u.eye_time.w * (v_adv * k2 * 1.12) + cross_s * 0.55;
        let billow_mask = smoothstep(0.12, 0.55, depth) * smoothstep(0.32, 0.90, valid_4) * (0.28 + 0.72 * steep_raw) * above_pool_v;
        let billow_amp = 0.33 * 0.58 * billow_mask;
        let billow_h = (0.68 * sin(ph1) + 0.32 * sin(ph2)) * billow_amp;
        let chop_s = (0.68 * cos(ph1) + 0.32 * cos(ph2)) * (-0.20) * 0.33 * billow_mask;
        let flow_tan3 = safe_norm(vec3<f32>(vel_dir.x, -steep_raw * 1.1, vel_dir.y), vec3<f32>(0.0, -1.0, 0.0));
        wp += n * billow_h + flow_tan3 * chop_s;
        let cross_tan3 = vec3<f32>(-vel_dir.y, 0.0, vel_dir.x);
        let d_billow = (0.68 * k1 * cos(ph1) + 0.32 * k2 * cos(ph2)) * billow_amp * 2.2;
        let d_cross = (0.68 * cos(ph1) * 0.30 * cos(cross_s * 0.35 + u.eye_time.w * 0.6) + 0.32 * 0.55 * cos(ph2)) * billow_amp * 2.4;
        n = safe_norm(n - flow_tan3 * d_billow - cross_tan3 * d_cross, n);
        wave_y += billow_h;
    } else {
        let max_crest = select(select(0.24, 0.72, preset_id_v == 1u), 0.18, preset_id_v == 3u);
        wp.y = min(wp.y, local_water_cap + max_crest);
        if (is_isl_v) {
            if (u.preset_meta.z > 0.5) {
                let land_h_e = sample_landscape_h(xz);
                if (land_h_e < u.preset_meta.w - 0.02) {
                    let min_tunnel_d = select(0.0, 1.8, u.eye_time.y < u.preset_meta.w - 0.04);
                    depth = max(max(depth, u.preset_meta.w - land_h_e), min_tunnel_d);
                }
            }
            wp.y = mix(wp.y, u.preset_meta.w, dom_border);
            n = safe_norm(mix(n, vec3<f32>(0.0, 1.0, 0.0), dom_border), vec3<f32>(0.0, 1.0, 0.0));
        }
        if (u.preset_meta.y > 0.01) {
            let curl_cl = textureSampleLevel(coast_curl_tex, lin_samp, clamp(uv - vec2<f32>(txl_x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
            let curl_cr = textureSampleLevel(coast_curl_tex, lin_samp, clamp(uv + vec2<f32>(txl_x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
            let curl_ct = textureSampleLevel(coast_curl_tex, lin_samp, clamp(uv - vec2<f32>(0.0, txl_y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
            let curl_cb = textureSampleLevel(coast_curl_tex, lin_samp, clamp(uv + vec2<f32>(0.0, txl_y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
            let curl_n = safe_norm(vec3<f32>(curl_cl.y - curl_cr.y, 2.0 * cell_m, curl_ct.y - curl_cb.y), vec3<f32>(0.0, 1.0, 0.0));
            let curl_strength = select(0.14, 1.0, preset_id_v == 1u);
            let border_damp = select(1.0, 1.0 - dom_border, is_isl_v);
            let curl_mask = smoothstep(0.05, 0.35, depth) * curl_strength * border_damp;
            wp += curl.xyz * curl_mask;
            n = safe_norm(mix(n, curl_n, clamp(length(curl.xyz) * 1.5 * curl_strength * border_damp, 0.0, 0.68)), n);
            curl_foam = curl.w * select(0.04, 0.54, preset_id_v == 1u) * border_damp;
            wave_y += curl.y * curl_mask;

            let off = smoothstep(0.45, 3.2, depth) * u.preset_meta.y;
            let disp = sample_ifft_disp(xz);
            let nf = sample_ifft_nf(xz);
            wp += vec3<f32>(disp.x * sea_xz, disp.y * sea_y, disp.z * sea_xz) * off;
            n = safe_norm(mix(n, nf.xyz, off * sea_n_mix), n);
            ifft_foam = nf.w * off * select(0.35, 0.72, preset_id_v == 1u);
            wave_y += disp.y * sea_y * off;
        }
    }

    let swe_foam_scale = select(1.0, 0.35, preset_id_v == 2u);
    let on_skirt_v = skirt > 0.5;
    let out_vx = select(select(ws.vel.x, coast_vel.x, coast_on), 0.0, on_skirt_v);
    let out_vz = select(select(ws.vel.y, coast_vel.y, coast_on), 0.0, on_skirt_v);
    let out_foam = select(select(max(ws.foam * swe_foam_scale, curl_foam), curl_foam, coast_on), 0.0, on_skirt_v);
    let out_brk = select(select(max(ws.breaking * swe_foam_scale, curl_foam * 0.72), 0.0, coast_on), 0.0, on_skirt_v);
    let clip_ok = u.view_proj * vec4<f32>(wp, 1.0);
    let qnan = bitcast<f32>(0x7fc00000u ^ u32(max_depth_5tap < -1.0));
    let final_clip = select(clip_ok, vec4<f32>(qnan, qnan, qnan, qnan), dry_discard);
    let steep_out = clamp(1.0 - max(n.y, 0.0), 0.0, 1.0);
    return WaterOut(
        final_clip,
        wp,
        n,
        vec4<f32>(depth, out_vx, out_vz, out_foam),
        vec4<f32>(out_brk, ifft_foam, skirt, wave_y),
        vec4<f32>(water_mask, valid_4, steep_out, above_pool_v),
        coast_meta,
        xz,
    );
}

// High-speed 12-step IGN-jittered clip-space adaptive Screen-Space Reflection raymarch
fn trace_ssr(world_pos: vec3<f32>, refl_dir: vec3<f32>, clip_xy: vec2<f32>) -> vec4<f32> {
    let depth_dims = vec2<i32>(textureDimensions(refract_depth_tex, 0));
    let clip0 = u.view_proj * vec4<f32>(world_pos, 1.0);
    let clip_d = u.view_proj * vec4<f32>(refl_dir, 0.0);
    let jitter = fract(52.9829189 * fract(dot(floor(clip_xy) + vec2<f32>(u.flux_flags.w * 5.588, u.flux_flags.w * 3.141), vec2<f32>(0.06711056, 0.00583715))));
    var prev_uv = vec2<f32>(0.0);
    var prev_diff = -1.0;
    for (var i = 1; i <= 12; i = i + 1) {
        let fi = f32(i) - 0.35 + jitter * 0.55;
        let step_dist = 0.38 * fi + 0.24 * fi * fi;
        let clip = clip0 + clip_d * step_dist;
        if (clip.w <= 0.1) { break; }
        let ndc = clip.xyz / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (uv.x < 0.005 || uv.x > 0.995 || uv.y < 0.005 || uv.y > 0.995 || ndc.z <= 0.0 || ndc.z >= 0.9999) {
            break;
        }
        let px = clamp(vec2<i32>(uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - vec2<i32>(1));
        let scene_ndc_z = textureLoad(refract_depth_tex, px, 0);
        if (scene_ndc_z >= 0.99995) {
            prev_uv = uv;
            prev_diff = -1.0;
            continue;
        }
        let ray_lin = linearize_z(ndc.z);
        let scene_lin = linearize_z(scene_ndc_z);
        let diff = ray_lin - scene_lin;
        let max_thick = 0.95 + step_dist * 0.16;
        if (diff > 0.0 && diff < max_thick) {
            let hit_uv = select(uv, mix(prev_uv, uv, clamp(-prev_diff / max(diff - prev_diff, 1e-4), 0.0, 1.0)), prev_diff < 0.0 && i > 1);
            let edge_fade = smoothstep(0.005, 0.08, hit_uv.x) * (1.0 - smoothstep(0.92, 0.995, hit_uv.x))
                          * smoothstep(0.005, 0.08, hit_uv.y) * (1.0 - smoothstep(0.92, 0.995, hit_uv.y));
            let col = textureSampleLevel(refract_color_tex, lin_samp, hit_uv, 0.0).rgb;
            return vec4<f32>(col, edge_fade * 0.94);
        }
        prev_uv = uv;
        prev_diff = diff;
    }
    return vec4<f32>(0.0);
}

// MF_FluidDetailWave graph defaults (M_FluxSurfaceOver PB[12].w, PB[13].x, PB[13].w).
const DETAIL_WAVE_UV_SWITCHING: f32 = 1.0;
const DETAIL_WAVE_RANGE: f32 = 25000.0;
const DETAIL_WAVE_UV_OFFSET: f32 = -0.3;

// (1 / DetailWaveLength [1/cm], DetailWaveHeight) per material instance: MI_WaterfallOver 1200/33,
// MI_RiverSurfaceOver 800/18, MI_WaterOver 900/22, MI_OceanOver_* 1000..2100 / 25..50 (mid values).
fn detail_wave_params(preset_id: u32) -> vec2<f32> {
    if (preset_id == 0u) { return vec2<f32>(1.0 / 1200.0, 33.0); }
    if (preset_id == 3u) { return vec2<f32>(1.0 / 800.0, 18.0); }
    if (preset_id == 4u) { return vec2<f32>(1.0 / 900.0, 22.0); }
    return vec2<f32>(1.0 / 1500.0, 35.0);
}

// M_FluxSurfaceOver graph defaults (reports/params.md section 2-3); UE lengths are cm.
const WATER_DEPTH_UPWARD_BLEND: f32 = 1.0;
const WATER_SHALLOW_BLEND: f32 = 1.0;
const FOAM_UV_VELOCITY: f32 = 1.0;
const FOAM_UV_ADVECTION_OFFSET: f32 = -0.5;
const FOAM_DISTORTION_SCALE: f32 = 0.002;
const FOAM_DISTORTION_SPEED: f32 = 0.1;
const FOAM_DISTORTION_INTENSITY: f32 = 40.0;
const FOAM_SHALLOW_OFFSET: f32 = 0.05;
const FOAM_SHALLOW_SCALE: f32 = 1.0;
const WAVE_DETAIL_FAST_FOAM: f32 = 1.5;
const FOAM_HARDNESS_WIDTH: f32 = -1.0;
const FOAM_HARDNESS_INTENSITY: f32 = 0.0;
const FOAM_EROSION_CONTRAST: f32 = 3.0;
const AER_FR2_ONSET: f32 = 8.0;
const AER_FR2_FULL: f32 = 80.0;
const AER_ALBEDO: f32 = 0.92;
const FOAM_NORMAL_BLEND: f32 = 2.0;
const FOAM_NORMAL_SCALE: f32 = 2.0;
const FOAM_SOFT_BASE: f32 = 0.5;
const FOAM_SOFT_MAX: f32 = 2.0;
const FOAM_SOFT_INTENSITY: f32 = 2.0;
const FOAM_COLOR_BASE: vec3<f32> = vec3<f32>(0.6, 0.6, 0.6);
const FOAM_COLOR_DETAIL: f32 = 0.5;
const FOAM_SPECULAR: f32 = 0.4;
const FOAM_ROUGHNESS: f32 = 0.3;
const FOAM_SCATTERING_SCALE: f32 = 4.0;
const STATE_FOAM_SLOPE: f32 = 2.0;
const CHEAP_SCATTERING_DETAILS: f32 = 0.5;
const CHEAP_SCATTERING_POWER: f32 = 2.0;
const CHEAP_SCATTERING_SCALE: f32 = 10.0;
const PHASE_G_DEEP_SUN_LOW: f32 = -0.7;
const PHASE_G_DEEP_SUN_HIGH: f32 = 0.5;

// (FoamUVSpeed, FoamUVScale [1/cm]): MI_RiverSurfaceOver 0.8 / 0.0015, graph default 1.5 / 0.0022,
// MI_WaterOver (parent of MI_WaterfallOver) 0.8 / 0.0012.
fn foam_uv_params(preset_id: u32) -> vec2<f32> {
    if (preset_id == 0u) { return vec2<f32>(0.8, 0.0012); }
    if (preset_id == 3u) { return vec2<f32>(0.8, 0.0015); }
    return vec2<f32>(1.5, 0.0022);
}

// MI_WaterfallOver and its parent MI_WaterOver (rea_data_assets.json), the foam overrides of the falls material.
const WF_FOAM_UV_ADVECTION_OFFSET: f32 = -0.4;
const WF_FOAM_SHALLOW_OFFSET: f32 = 0.01;
const WF_FOAM_SHALLOW_SCALE: f32 = 0.02;
const WF_FOAM_HARDNESS_WIDTH: f32 = 0.35;
const WF_FOAM_HARDNESS_INTENSITY: f32 = 0.05;
const WF_FOAM_SOFT_BASE: f32 = 0.3;
const WF_FOAM_SOFT_VELOCITY: f32 = 0.3;
const WF_FOAM_NORMAL_SCALE: f32 = 1.0;
const WF_FOAM_COLOR_BASE: f32 = 0.5;
const WF_FOAM_SPECULAR: f32 = 0.1;
const WF_FOAM_SCATTERING_SCALE: f32 = 10.0;
const WF_DETAIL_WAVE_UV_SWITCHING: f32 = 0.9;
// Soft billowing 3D waterfall foam gain & gentle cloud shading matching UE5 MI_WaterfallOver.
const WF_FOAM_GAIN: f32 = 5.50;
const WF_SHEET_DEPTH_GAIN: f32 = 1.0;
const WF_STREAK_MIP_BIAS: f32 = 0.15;
const WF_STREAK_COVER: f32 = 0.32;
const WF_STREAK_SHADE: f32 = 0.38;
// Share of the real UE stipple (Local946-957: (mod(x + 2y, 5) + noise) * 0.16665) kept visible in the resolved
// coverage; UE's TAA leaves the pattern partly unresolved in the oracle frames (guess 0.5).
const WF_STIPPLE: f32 = 0.5;
// MI_WaterfallOver StateVelocityMax (clamp of the velocity interpolator) and StateFoamScale. UE's value is 0;
// 0.06 keeps subtle concentrated foam wisps near turbulence while keeping 75-85% of the pool/river crystal clear.
const WF_STATE_VELOCITY_MAX: f32 = 1.9;
const WF_STATE_FOAM_SCALE: f32 = 0.06;

// WaterRoughnessMin: MI_WaterOver 0.02, MI_OceanOver_* 0.055, Waterfall plunge pool 0.028, River 0.04.
fn water_roughness_min(preset_id: u32) -> f32 {
    if (preset_id == 4u) { return 0.02; }
    if (preset_id == 1u || preset_id == 2u) { return 0.055; }
    if (preset_id == 0u) { return 0.028; }
    return 0.04;
}

// (WaterDitherSlope, WaterDitherMasking): MI_WaterfallOver 50 / 0.3, graph default 0 / 0.
fn water_dither_params(preset_id: u32) -> vec2<f32> {
    if (preset_id == 0u) { return vec2<f32>(50.0, 0.3); }
    return vec2<f32>(0.0, 0.0);
}

// Per-pixel bilinear read of the simulated foam (r) / breaking (b) channels. The surface mesh is far coarser than
// the sim grid away from the fall, so vertex interpolation turns the advected foam streaks into a soft veil.
fn sample_foam_px(xz: vec2<f32>) -> vec2<f32> {
    let uv = world_to_dom(xz);
    if (uv.x < 0.004 || uv.x > 0.996 || uv.y < 0.004 || uv.y > 0.996) { return vec2<f32>(-1.0); }
    let dims = vec2<i32>(textureDimensions(flux_foam_tex, 0));
    let fc = uv * vec2<f32>(dims - vec2<i32>(1));
    let i0 = vec2<i32>(floor(fc));
    let i1 = min(i0 + vec2<i32>(1), dims - vec2<i32>(1));
    let fr = fc - vec2<f32>(i0);
    let a = textureLoad(flux_foam_tex, vec2<i32>(i0.x, i0.y), 0).rb;
    let b = textureLoad(flux_foam_tex, vec2<i32>(i1.x, i0.y), 0).rb;
    let c = textureLoad(flux_foam_tex, vec2<i32>(i0.x, i1.y), 0).rb;
    let d = textureLoad(flux_foam_tex, vec2<i32>(i1.x, i1.y), 0).rb;
    return mix(mix(a, b, fr.x), mix(c, d, fr.x), fr.y);
}

// Poseidon 4-direction micro-capillary wavelets for razor-sharp liquid-glass shimmer
fn sample_capillary_grad(p: vec2<f32>, t: f32) -> vec2<f32> {
    let k0 = vec2<f32>(11.2, 10.6);
    let k1 = vec2<f32>(-18.4, 15.2);
    let k2 = vec2<f32>(26.5, -25.8);
    let k3 = vec2<f32>(-35.2, -35.6);
    let g0 = k0 * cos(dot(p, k0) - t * 6.8) * 0.0052;
    let g1 = k1 * cos(dot(p, k1) - t * 9.4) * 0.0034;
    let g2 = k2 * cos(dot(p, k2) - t * 12.6) * 0.0021;
    let g3 = k3 * cos(dot(p, k3) - t * 15.8) * 0.0013;
    return g0 + g1 + g2 + g3;
}

// Verbatim M_FluxSurfaceOver.hlsl:99-111 Crytek Spheremap inverse decode of FluxNormalMapGpu
fn decode_flux_normal(uv: vec2<f32>) -> vec4<f32> {
    let s = textureSampleLevel(flux_normal_tex, lin_samp, clamp(uv, vec2<f32>(0.003), vec2<f32>(0.997)), 0.0);
    if (s.a < 0.25) {
        return vec4<f32>(0.0, 1.0, 0.0, 0.0);
    }
    let fenc = s.rg * 4.0 - vec2<f32>(2.0);
    let f = dot(fenc, fenc);
    let g = sqrt(max(1.0 - f * 0.25, 1e-5));
    let n_xz = fenc * g;
    let n_y = 1.0 - f * 0.5;
    return vec4<f32>(safe_norm(vec3<f32>(n_xz.x, n_y, n_xz.y), vec3<f32>(0.0, 1.0, 0.0)), s.a);
}

// Suprasurfer AC3 3-density de-tiled Worley+fbm foam:
// 110 m macro domain warp + 17 m mid cells + 3.6812 m cellular lace rotated golden-angle 31.72 deg
fn hash22_ac3(p: vec2<f32>) -> vec2<f32> {
    let q = vec2<f32>(dot(p, vec2<f32>(127.1, 311.7)), dot(p, vec2<f32>(269.5, 183.3)));
    return fract(sin(q) * 43758.5453);
}

fn worley_f2_f1(p: vec2<f32>) -> vec2<f32> {
    let i = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let g = vec2<f32>(f32(x), f32(y));
            let o = hash22_ac3(i + g);
            let r = g + o - f;
            let d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    return vec2<f32>(sqrt(d1), sqrt(d2) - sqrt(d1));
}

fn ac3_foam_density(p_xz: vec2<f32>, flow_vel: vec2<f32>, t: f32) -> vec2<f32> {
    let warp = vec2<f32>(
        fbm2(p_xz * (1.0 / 110.0) + vec2<f32>(0.17, 0.43)),
        fbm2(p_xz * (1.0 / 110.0) + vec2<f32>(-0.51, 0.29)),
    ) - vec2<f32>(0.5);
    let wp = p_xz + warp * 9.5 - flow_vel * (0.28 * t);
    let w17 = worley_f2_f1(wp * (1.0 / 17.0));
    let med_mask = fbm2(wp * (1.0 / 17.0) + vec2<f32>(2.4, -1.3)) * 0.65
        + (1.0 - smoothstep(0.08, 0.45, w17.y)) * 0.35;
    // Rotate 3.6812 m cellular lace by golden angle 31.72 deg (cos=0.850630, sin=0.525765)
    let rot_p = vec2<f32>(wp.x * 0.850630 - wp.y * 0.525765, wp.x * 0.525765 + wp.y * 0.850630) * (1.0 / 3.6812);
    let w3 = worley_f2_f1(rot_p);
    let cell_lace = 1.0 - smoothstep(0.025, 0.22, w3.y);
    let fine_erode = fbm2(rot_p * 2.15 + vec2<f32>(t * 0.06, -t * 0.05));
    let crisp_lace = clamp(cell_lace * smoothstep(0.28, 0.72, fine_erode + med_mask * 0.35), 0.0, 1.0);
    let bubble_core = clamp((1.0 - smoothstep(0.10, 0.62, w3.x)) * (0.45 + 0.55 * med_mask), 0.0, 1.0);
    return vec2<f32>(crisp_lace, bubble_core);
}

@fragment
fn fs_water(in: WaterOut) -> @location(0) vec4<f32> {
    let depth_swe = in.flow_depth.x;
    let look_early = u32(u.cam_dry_flags.w + 0.5);
    let min_depth_cut = select(0.025, 0.005, look_early == 2u || look_early == 3u);
    if (in.crest_meta.z > 0.5) {
        let dom_min_f = u.flux_domain.xy;
        let dom_max_f = u.flux_domain.xy + vec2<f32>(u.flux_domain.z);
        if (in.raw_xz.x > dom_min_f.x && in.raw_xz.x < dom_max_f.x
            && in.raw_xz.y > dom_min_f.y && in.raw_xz.y < dom_max_f.y)
        {
            discard;
        }
    } else if (depth_swe <= min_depth_cut) {
        discard;
    }
    // Exact UE 5.9 M_InverseCopySDF / M_FluxSurfaceInvisible dry-volume cutout:
    // carves water cleanly out of underwater glass tunnels, domes & cutaway dry volumes!
    if (u.cam_dry_flags.y > 0.5) {
        let inv_uv = world_to_dom(in.world_pos.xz);
        if (inv_uv.x > 0.002 && inv_uv.x < 0.998 && inv_uv.y > 0.002 && inv_uv.y < 0.998) {
            let im = textureSampleLevel(inverse_mask_tex, lin_samp, inv_uv, 0.0);
            if (im.a > 0.45 && in.world_pos.y >= im.x - 0.15 && in.world_pos.y <= im.y + 0.15) {
                discard;
            }
        }
    }
    let t = u.eye_time.w;
    let sun_dir = safe_norm(u.sun_surge.xyz, vec3<f32>(0.4, 0.8, 0.4));
    let to_eye = u.eye_time.xyz - in.world_pos;
    let dist_w = length(to_eye);
    let V = to_eye / max(dist_w, 1e-4);
    let vel = in.flow_depth.yz;
    let speed = length(vel);
    var swe_foam = in.flow_depth.w;
    var breaking = in.crest_meta.x;
    if (in.crest_meta.z < 0.5 && u32(u.preset_meta.x + 0.5) == 0u) {
        let fpx = sample_foam_px(in.world_pos.xz);
        if (fpx.x >= 0.0) {
            swe_foam = fpx.x;
            breaking = fpx.y;
        }
    }
    let look_c = u32(u.cam_dry_flags.w + 0.5);
    // Dense surf whitewater weight (look 2): drives the bright matte whitewater shading further down.
    var surf_w = 0.0;
    // Translucent wave face just ahead of the breaker (look 2), lit from behind through the thin crest.
    var face_w = 0.0;
    if (look_c == 3u && in.coast_meta.w > 0.5) {
        // FluxBeachMap storm surf. In UE this is the shallow-water simulation's advected foam map under
        // BP_FluxModifierWaveActor surges; here the coverage comes from the shoreline distance plus the vertex
        // surf foam, and the churned streak pattern is a reconstruction from the oracle shore frame (guess):
        // warped noise stretched along the crests, drifting shoreward, later eroded by T_Seafoam_03_NSH.
        let cd = in.coast_meta.x;
        let cdl = max(length(in.coast_meta.yz), 1e-4);
        let c_dir = in.coast_meta.yz / cdl;
        let pxz = in.world_pos.xz;
        let warp = vec2<f32>(vnoise(pxz * 0.16 + vec2<f32>(t * 0.05, 3.1)), vnoise(pxz * 0.16 + vec2<f32>(17.0, -t * 0.04))) * 4.0;
        let p0 = pxz + c_dir * cd + warp;
        let e_c = vec2<f32>(0.61, 0.79);
        let ca = cd + 0.55 * t;
        let streak = vnoise(p0 * 0.085 + e_c * (ca * 0.40)) * 0.50
                   + vnoise(p0 * 0.23 + e_c.yx * (ca * 0.95) + vec2<f32>(7.3, 1.9)) * 0.32
                   + vnoise(pxz * 0.85 + warp * 0.6) * 0.18;
        let cov = clamp(max(swe_foam, 0.90 * (1.0 - smoothstep(14.0, 42.0, cd))), 0.0, 1.0);
        swe_foam = cov * (0.26 + 1.0 * smoothstep(0.60 - 0.30 * cov, 0.88 - 0.30 * cov, streak));
        surf_w = smoothstep(0.55, 1.0, swe_foam);
    }
    if (look_c == 2u && in.coast_meta.w > 0.5) {
        // FluxCoastlineMap surf band, rebuilt per pixel from the shoreline distance (the 0.5 m vertex grid turns
        // it into a soft veil). The UE graph of MF_CoastlineWater is not in the extraction, only its parameters,
        // so the foam SHAPES below are a reconstruction from the oracle frame; UE values used are named.
        let cd = in.coast_meta.x;
        let cdl = max(length(in.coast_meta.yz), 1e-4);
        let c_dir = in.coast_meta.yz / cdl;
        let pxz = in.world_pos.xz;
        let c_wob = coast_wob(pxz, t);
        // Ragged breaker line: the front position is jittered per pixel alongshore (+-1 m at ~5 m scale, +-0.3 m
        // at ~1 m scale; sizes are guesses from the oracle frame) so the crest does not break as one ruled line.
        let p_sh = pxz + c_dir * cd;
        let c_jit = (vnoise(p_sh * 0.21 + vec2<f32>(t * 0.07, 0.0)) - 0.5) * 0.16 + (vnoise(p_sh * 0.95) - 0.5) * 0.05;
        let c_ds = fract(max(cd, 0.0) / COAST_WAVE_LEN_M + t / COAST_PERIOD_S + c_wob) - COAST_CREST_S + c_jit * smoothstep(0.0, 2.0, cd);
        let c_q = fract(t / COAST_PERIOD_S + c_wob - COAST_CREST_S);
        // Wave sets: the breaker is stronger / weaker along the shore (guess).
        let c_set = mix(0.30, 1.0, smoothstep(0.30, 0.62, vnoise(p_sh * 0.05 + vec2<f32>(t * 0.03, 1.7))));
        // (a) Breaker: crisp front on the crest, whitewater trail left behind it. The trail is a short whitecap
        // where the wave starts to spill and grows to half a wavelength (~6.5 m) as the bore nears the beach.
        // Inland (cd < 0) c_ds equals the time since the bore landed, so the same term fades the swash foam.
        let inner = 1.0 - smoothstep(2.5, 9.0, cd);
        let brk_zone = 1.0 - smoothstep(7.0, 11.5, cd);
        let front = smoothstep(-0.030, -0.012, c_ds);
        let trail = front * exp(-max(c_ds, 0.0) / mix(0.05, 0.24, inner)) * (1.0 - smoothstep(0.38, 0.62, c_ds)) * brk_zone
                  * mix(c_set, 1.0, inner * 0.6);
        face_w = smoothstep(-0.17, -0.05, c_ds) * (1.0 - front) * brk_zone * smoothstep(1.0, 4.0, cd);
        // (b) Coastline foam band, always present at the waterline: saturate((1 - d / CoastlineFoamDistance)
        // * CoastlineFoamScale) (formula is a guess from the parameter names), thinning on the backwash.
        // Inland of the still-water line the band thins with the same distance law, leaving the run-up film
        // mostly clear with foam trails (oracle swash) instead of a solid white sheet up to the rim.
        let band = clamp((1.0 - abs(cd) / COASTLINE_FOAM_DISTANCE_M) * COASTLINE_FOAM_SCALE, 0.0, 1.0)
                 * mix(0.85, 0.40, smoothstep(0.25, 0.80, c_q)) * mix(0.55, 1.0, smoothstep(-1.5, 0.5, cd));
        // (c) Foam rim pushed ahead of the run-up tongue.
        let inland = max(-cd, 0.0);
        let runup = max(coast_runup_max(pxz, 0.0) * coast_run_shape(c_q), 0.05);
        let film_t = clamp(1.0 - inland / runup, 0.0, 1.0);
        let rim = (1.0 - smoothstep(0.0, 0.22, film_t)) * step(0.001, inland) * mix(1.0, 0.5, smoothstep(0.30, 0.80, c_q));
        let white = max(max(trail, band), rim);
        // Streaks in shoreline-anchored coordinates: p0 is the nearest shoreline point (constant across the shore),
        // so noise(p0 * f + e * cd * g) is stretched ALONG the crest when g > f and dragged UP / DOWN the beach
        // when g < f. Offshore the bore leaves along-crest streaks; in the swash they turn into cross-shore drags
        // that slide with the run-up.
        let p0 = pxz + c_dir * cd;
        let e_c = vec2<f32>(0.61, 0.79);
        let cross_a = cd + 0.3 * t;
        // Streak sizes (guess, sized to stay several pixels wide from the oracle camera): ~6 m x 0.9 m and
        // 2.2 m x 0.4 m along the crest, 0.7 m / 0.3 m wide drags in the swash.
        let s_along = vnoise(p0 * 0.16 + e_c * (cross_a * 1.1)) * 0.62
                    + vnoise(p0 * 0.45 + e_c.yx * (cross_a * 2.4) + vec2<f32>(7.3, 1.9)) * 0.38;
        let cross_s = cd + coast_run_shape(c_q) * 2.0;
        // Swash drags: oblique and only ~2:1 stretched (the earlier 0.7 m cross-shore comb read as ruled stripes),
        // warped so neighbouring drags merge and split.
        let w_sw = vec2<f32>(vnoise(pxz * 0.35 + vec2<f32>(1.3, t * 0.05)), vnoise(pxz * 0.35 + vec2<f32>(9.1, 4.2))) * 1.6;
        let p_w = p0 + w_sw;
        let s_cross = vnoise(p_w * 0.55 + e_c * (cross_s * 0.30)) * 0.45
                    + vnoise(p_w * 1.30 + e_c.yx * (cross_s * 0.75) + vec2<f32>(3.1, 5.7)) * 0.30
                    + vnoise(pxz * 2.6 + w_sw) * 0.25;
        // Fine along-crest threads (~1.1 m x 0.3 m) break the large patches into streaky lace.
        let s_fine = vnoise(p_w * 0.90 + e_c * (cross_a * 3.3) + vec2<f32>(2.2, 8.4));
        let c_streak = mix(mix(s_cross, s_along, 0.60 + 0.40 * smoothstep(-2.5, 1.0, cd)), s_fine, 0.38);
        let edge_d_c = min(min(in.raw_xz.x - u.flux_domain.x, u.flux_domain.x + u.flux_domain.z - in.raw_xz.x),
                           min(in.raw_xz.y - u.flux_domain.y, u.flux_domain.y + u.flux_domain.z - in.raw_xz.y));
        let coast_dom_fade = 1.0 - (1.0 - smoothstep(0.0, 14.0, edge_d_c)) * smoothstep(2.0, 10.0, cd);
        swe_foam = white * (0.12 + 1.18 * smoothstep(0.30, 0.72, c_streak)) * coast_dom_fade;
        // Frothy lace-eroded whitewater behind breaking front (eliminates artificial smooth pale diagonal bands!)
        let dense = trail * exp(-max(c_ds, 0.0) / 0.06);
        let dense_lace = smoothstep(0.18, 0.68, c_streak * 0.65 + vnoise(pxz * 1.45 + w_sw * 0.8) * 0.35);
        swe_foam = max(swe_foam, dense * dense_lace * coast_dom_fade);
        surf_w = smoothstep(0.55, 1.0, swe_foam);
    }
    var ifft_foam = in.crest_meta.y;

    let preset_id = u32(u.preset_meta.x + 0.5);
    let look_f = u32(u.cam_dry_flags.w + 0.5);
    let edge_dist_f = min(min(in.raw_xz.x - u.flux_domain.x, u.flux_domain.x + u.flux_domain.z - in.raw_xz.x),
                          min(in.raw_xz.y - u.flux_domain.y, u.flux_domain.y + u.flux_domain.z - in.raw_xz.y));
    let dom_border_f = select(0.0, 1.0 - smoothstep(0.0, select(14.0, 6.0, look_f == 5u), edge_dist_f), in.crest_meta.z < 0.5);
    var nrm_in = in.normal;
    if (look_f == 1u
        || (look_f == 2u && (in.crest_meta.z > 0.5 || in.coast_meta.x > 8.0 || dom_border_f > 0.01))
        || (look_f == 5u && (in.crest_meta.z > 0.5 || dom_border_f > 0.01)))
    {
        // Open sea, offshore Coastline & Island outer ocean: unified per-fragment IFFT slopes across inner & skirt!
        let nf_px = sample_ifft_nf(in.world_pos.xz);
        let coast_nf_w = max(smoothstep(8.0, 24.0, in.coast_meta.x), dom_border_f * smoothstep(2.0, 10.0, in.coast_meta.x));
        let isl_nf_w = select(dom_border_f, 1.0, in.crest_meta.z > 0.5) * u.preset_meta.y * 0.88;
        let nf_blend = select(select(coast_nf_w * 0.90, 0.90, look_f == 1u || in.crest_meta.z > 0.5), isl_nf_w, look_f == 5u);
        nrm_in = safe_norm(mix(in.normal, nf_px.xyz, nf_blend), in.normal);
        ifft_foam = max(ifft_foam, smoothstep(0.08, 0.50, nf_px.w) * f32(look_f == 1u));
    }
    let geom_n = safe_norm(nrm_in, vec3<f32>(0.0, 1.0, 0.0));
    let steep = clamp(1.0 - max(geom_n.y, 0.0), 0.0, 1.0);

    let from_below = (u.eye_time.y < u.preset_meta.w - 0.02) && (u.eye_time.y < in.world_pos.y - 0.015);
    let view_dy = max(abs(V.y), 0.03);
    let footprint = (dist_w * 0.0016) / view_dy;

    // 1. Live GPU Sobel normal from FluxNormalMapGpu (M_GenerateNormalMap.hlsl) on non-coast, non-chute SWE domains
    let dom_uv = world_to_dom(in.world_pos.xz);
    if (in.crest_meta.z < 0.5 && in.coast_meta.w < 0.5 && dom_uv.x > 0.005 && dom_uv.x < 0.995 && dom_uv.y > 0.005 && dom_uv.y < 0.995) {
        let fn_s = decode_flux_normal(dom_uv);
        if (fn_s.w > 0.5 && !(preset_id == 0u && u.flux_flags.x > 0.5)) {
            let fn_mix = select(0.55, 0.66, preset_id == 3u || look_f == 5u) * select(1.0, 1.0 - dom_border_f, u.preset_meta.y > 0.5);
            nrm_in = safe_norm(mix(nrm_in, fn_s.xyz, fn_mix), nrm_in);
        }
    }

    // 2. POSEIDON PER-PIXEL 3-CASCADE MIPMAPPED IFFT NORMALS + PARALLAX CAPILLARY MICRO-RIPPLES!
    var poseidon_slope = vec2<f32>(0.0);
    if (u.preset_meta.y > 0.01) {
        let ifft_mask = select(smoothstep(0.35, 2.2, depth_swe) * u.preset_meta.y, u.preset_meta.y, in.crest_meta.z > 0.5 || (look_f == 5u && from_below));
        let p_par = in.world_pos.xz + V.xz * (in.crest_meta.w / max(0.28, abs(V.y)));
        let lod0 = (1.0 - smoothstep(950.0, 2800.0, dist_w)) * (1.0 - smoothstep(14.0, 44.0, footprint));
        let lod1 = (1.0 - smoothstep(380.0, 1050.0, dist_w)) * (1.0 - smoothstep(4.2, 16.0, footprint));
        let lod2 = (1.0 - smoothstep(130.0, 360.0, dist_w)) * (1.0 - smoothstep(0.85, 3.8, footprint));
        let nf0 = textureSample(ifft_nf_tex, repeat_samp, p_par / 250.0, 0);
        let nf1 = textureSample(ifft_nf_tex, repeat_samp, p_par / 67.0, 1);
        let nf2 = textureSample(ifft_nf_tex, repeat_samp, p_par / 17.0, 2);
        let chop_boost = select(select(1.18, 1.45, look_f == 5u), select(1.85, 1.78, look_f == 1u), look_f == 1u || look_f == 2u);
        let s0 = clamp(nf0.xz / max(nf0.y, 0.36), vec2<f32>(-1.2), vec2<f32>(1.2)) * lod0;
        let s1 = clamp(nf1.xz / max(nf1.y, 0.36), vec2<f32>(-1.2), vec2<f32>(1.2)) * (0.96 * lod1 * chop_boost);
        let s2 = clamp(nf2.xz / max(nf2.y, 0.36), vec2<f32>(-1.2), vec2<f32>(1.2)) * (0.86 * lod2 * chop_boost);
        let poseidon_gain = select(select(select(1.08, 1.18, look_f == 5u), 0.38, look_f == 3u), select(1.22, 1.18, look_f == 1u), look_f == 1u || look_f == 2u);
        let coast_off = select(1.0, max(smoothstep(7.0, 21.0, in.coast_meta.x), dom_border_f * smoothstep(2.0, 10.0, in.coast_meta.x)), look_f == 2u && in.crest_meta.z < 0.5);
        poseidon_slope = (s0 + s1 + s2) * (ifft_mask * poseidon_gain * coast_off);
        if (look_f != 2u && look_f != 3u) {
            let px_foam = clamp(max(nf0.w * lod0, max(nf1.w * lod1, nf2.w * lod2)), 0.0, 1.0) * ifft_mask;
            ifft_foam = max(ifft_foam, px_foam * select(0.55, 1.05, look_f == 1u || preset_id == 1u));
        }
    }

    let is_ocean_map = u.preset_meta.y > 0.5 && (preset_id == 1u || preset_id == 2u || preset_id == 5u || preset_id == 6u);
    let cap_vis = (1.0 - smoothstep(0.05, 0.45, footprint)) * select(0.65, 1.0, is_ocean_map) * select(1.0, 0.0, from_below) * (1.0 - steep);
    let cap_grad = select(vec2<f32>(0.0), sample_capillary_grad(in.world_pos.xz, t) * cap_vis, cap_vis > 0.01);

    // M_FluxSurfaceOver Local674-756 (MF_FluidDetailWave): 3-phase flow map on plain world-planar UVs,
    // seamlessly transitioning to isotropic 3D biplanar / arc-length waterfall coordinates (UE5 MF_BiplanarTopUV)
    // on steep waterfall chutes (steep > 0.18 -> 0.25) so vertical drops have 0% UV stretching!
    let dw = detail_wave_params(preset_id);
    let ue_xy = in.world_pos.xz * 100.0;
    let wf = preset_id == 0u;
    let flow_dir = select(vec2<f32>(0.0, 1.0), vel / max(speed, 1e-4), speed > 0.08);
    let vis_speed = select(min(speed, 4.50), clamp(speed * 0.52 + steep * 2.55, 0.18, 4.50), wf || preset_id == 3u);
    let flow_vel = flow_dir * (vis_speed * 100.0);
    let dw_switch = select(DETAIL_WAVE_UV_SWITCHING, WF_DETAIL_WAVE_UV_SWITCHING, wf);
    let ph3 = fract(vec3<f32>(fract(t * dw_switch)) + vec3<f32>(0.0, 0.33333334, 0.66666669));
    let w3 = (vec3<f32>(1.0) - cos(ph3 * 6.28318548)) * 0.33333334;
    let lod = clamp(1.0 - dist_w * 100.0 / DETAIL_WAVE_RANGE, 0.0, 1.0);
    let d_flow = lod * flow_vel * (-dw.x / dw_switch);
    let d_base = ue_xy * dw.x;
    let uv_a = d_base + (ph3.x + DETAIL_WAVE_UV_OFFSET) * d_flow;
    let uv_b = d_base + vec2<f32>(0.66000003, 0.33000001) + (ph3.y + DETAIL_WAVE_UV_OFFSET) * d_flow;
    let uv_c = d_base + vec2<f32>(0.33000001, 0.66000003) + (ph3.z + DETAIL_WAVE_UV_OFFSET) * d_flow;
    var dw_a = textureSample(detail_wave_n_tex, pbr_samp, uv_a);
    var dw_b = textureSample(detail_wave_n_tex, pbr_samp, uv_b);
    var dw_c = textureSample(detail_wave_n_tex, pbr_samp, uv_c);

    let wf_fall_uv = select(0.0, smoothstep(0.18, 0.25, steep), wf);
    let fall_uv_z = vec2<f32>(in.world_pos.x, in.world_pos.z * 0.7 - in.world_pos.y * 1.15);
    let nx_sign = clamp(geom_n.x * 4.0, -1.0, 1.0);
    let fall_uv_x = vec2<f32>(in.world_pos.z, in.world_pos.x * (0.7 * nx_sign) - in.world_pos.y * 1.15);
    let bi_n2 = geom_n.xz * geom_n.xz;
    let bi_w = bi_n2 / max(bi_n2.x + bi_n2.y, 1e-4);
    let fall_uv_3d = select(fall_uv_z, fall_uv_x, bi_w.x > bi_w.y);
    let fall_speed = clamp(speed * 0.58 + steep * 3.05, 1.4, 4.50);
    let fall_vel_z = vec2<f32>(vel.x * 0.22, fall_speed);
    let fall_vel_x = vec2<f32>(vel.y * 0.22, fall_speed);
    if (wf) {
        let dw_z_base = fall_uv_z * (100.0 * dw.x);
        let dw_x_base_ref = vec2<f32>(in.world_pos.z, -in.world_pos.y * 1.15) * (100.0 * dw.x);
        let dw_z_ddx = dpdx(dw_z_base);
        let dw_z_ddy = dpdy(dw_z_base);
        let dw_x_ddx = dpdx(dw_x_base_ref);
        let dw_x_ddy = dpdy(dw_x_base_ref);
        if (wf_fall_uv > 0.005) {
            let d_flow_z = lod * (fall_vel_z * 100.0) * (-dw.x / dw_switch);
            var dw_fa = textureSampleGrad(detail_wave_n_tex, pbr_samp, dw_z_base + (ph3.x + DETAIL_WAVE_UV_OFFSET) * d_flow_z, dw_z_ddx, dw_z_ddy);
            var dw_fb = textureSampleGrad(detail_wave_n_tex, pbr_samp, dw_z_base + vec2<f32>(0.66000003, 0.33000001) + (ph3.y + DETAIL_WAVE_UV_OFFSET) * d_flow_z, dw_z_ddx, dw_z_ddy);
            var dw_fc = textureSampleGrad(detail_wave_n_tex, pbr_samp, dw_z_base + vec2<f32>(0.33000001, 0.66000003) + (ph3.z + DETAIL_WAVE_UV_OFFSET) * d_flow_z, dw_z_ddx, dw_z_ddy);
            if (bi_w.x > 0.03) {
                let dw_x_base = fall_uv_x * (100.0 * dw.x);
                let d_flow_x = lod * (fall_vel_x * 100.0) * (-dw.x / dw_switch);
                let dxa = textureSampleGrad(detail_wave_n_tex, pbr_samp, dw_x_base + (ph3.x + DETAIL_WAVE_UV_OFFSET) * d_flow_x, dw_x_ddx, dw_x_ddy);
                let dxb = textureSampleGrad(detail_wave_n_tex, pbr_samp, dw_x_base + vec2<f32>(0.66000003, 0.33000001) + (ph3.y + DETAIL_WAVE_UV_OFFSET) * d_flow_x, dw_x_ddx, dw_x_ddy);
                let dxc = textureSampleGrad(detail_wave_n_tex, pbr_samp, dw_x_base + vec2<f32>(0.33000001, 0.66000003) + (ph3.z + DETAIL_WAVE_UV_OFFSET) * d_flow_x, dw_x_ddx, dw_x_ddy);
                dw_fa = mix(dw_fa, dxa, bi_w.x);
                dw_fb = mix(dw_fb, dxb, bi_w.x);
                dw_fc = mix(dw_fc, dxc, bi_w.x);
            }
            dw_a = mix(dw_a, dw_fa, wf_fall_uv);
            dw_b = mix(dw_b, dw_fb, wf_fall_uv);
            dw_c = mix(dw_c, dw_fc, wf_fall_uv);
        }
    }
    // MF_SimulationStateDivergence: min((1 - N.z) + |vel cm/s| * 0.006 + StateDivergenceBase, StateDivergenceMax)
    // * saturate(depth cm / StateDivergenceVolumeMin). Open-ocean presets run at full detail height via IFFT blend.
    let agitation = max(min(steep + speed * 0.6 + 0.1, 1.5) * clamp(depth_swe / 0.30, 0.0, 1.0), u.preset_meta.y);
    // MF_WaveSampleDecode: slopes = (rg - 0.50196) * WaveTextureDecodeHeight(26.666666) / wavelength * height.
    let d_strength = dw.x * 26.66666603 * min(lod * 2.0, 1.0) * agitation * dw.y;
    let d_sum = ((dw_a.rg - vec2<f32>(0.50196081)) * w3.x
               + (dw_b.rg - vec2<f32>(0.50196081)) * w3.y
               + (dw_c.rg - vec2<f32>(0.50196081)) * w3.z) * d_strength;

    // Live camera-snapped FluxInteractionRippleGpu Sobel concentric ripples (boats, crates, avatar wake, splashes!)
    var rip_n_xz = vec2<f32>(0.0);
    if (u.ripple_window.w > 1.0 && !from_below) {
        let ruv = (in.world_pos.xz - u.ripple_window.xy) * u.ripple_window.z;
        if (ruv.x > 0.01 && ruv.x < 0.99 && ruv.y > 0.01 && ruv.y < 0.99) {
            let res_i = i32(u.ripple_window.w + 0.5);
            let rf = ruv * f32(res_i - 1);
            let rx0 = clamp(i32(floor(rf.x)), 0, res_i - 1);
            let ry0 = clamp(i32(floor(rf.y)), 0, res_i - 1);
            let rx1 = min(rx0 + 1, res_i - 1);
            let ry1 = min(ry0 + 1, res_i - 1);
            let fx = fract(rf.x);
            let fy = fract(rf.y);
            let r00 = ripple_nh_buf[u32(ry0 * res_i + rx0)].xy;
            let r10 = ripple_nh_buf[u32(ry0 * res_i + rx1)].xy;
            let r01 = ripple_nh_buf[u32(ry1 * res_i + rx0)].xy;
            let r11 = ripple_nh_buf[u32(ry1 * res_i + rx1)].xy;
            let r_bi = mix(mix(r00, r10, fx), mix(r01, r11, fx), fy);
            let edge_r = smoothstep(0.01, 0.14, ruv.x) * (1.0 - smoothstep(0.86, 0.99, ruv.x))
                       * smoothstep(0.01, 0.14, ruv.y) * (1.0 - smoothstep(0.86, 0.99, ruv.y));
            rip_n_xz = r_bi * (0.52 * edge_r);
        }
    }
    // Local669-673 interaction normal + Poseidon IFFT + capillary shimmer, then Local757-762: detail slopes in 3D tangent frame.
    let n_base = safe_norm(nrm_in + vec3<f32>(rip_n_xz.x + poseidon_slope.x + cap_grad.x, 0.0, rip_n_xz.y + poseidon_slope.y + cap_grad.y), vec3<f32>(0.0, 1.0, 0.0));
    let T_across_wf = safe_norm(vec3<f32>(geom_n.z, 0.0, -geom_n.x), vec3<f32>(1.0, 0.0, 0.0));
    let T_up_wf = safe_norm(cross(geom_n, T_across_wf), vec3<f32>(0.0, 1.0, 0.0));
    let d_off_flat = vec3<f32>(n_base.y * d_sum.x, 0.0, n_base.y * d_sum.y);
    let d_off_fall = (T_across_wf * d_sum.x - T_up_wf * d_sum.y) * 0.45;
    let n_det = safe_norm(n_base + mix(d_off_flat, d_off_fall, wf_fall_uv), n_base);
    var N = mix(n_base, n_det, clamp(mix(n_base.y * 8.0, 1.0, wf_fall_uv), 0.0, 1.0));
    // Local762: the detail-wave normal before the foam normal, used by the OpacityMask dither slope.
    let n_762 = N;

    // Scene depth behind the water at this pixel (UE SceneDepthWithoutWater - PixelDepth, Local822-825).
    let screen_uv = in.clip.xy * u.screen_dim.zw;
    let depth_dims = vec2<i32>(textureDimensions(refract_depth_tex, 0));
    let cur_px = clamp(vec2<i32>(in.clip.xy), vec2<i32>(0), depth_dims - vec2<i32>(1));
    let raw_scene_z = textureLoad(refract_depth_tex, cur_px, 0);
    let lin_water = linearize_z(in.clip.z);
    let true_thickness = max(linearize_z(raw_scene_z) - lin_water, 0.0);
    let depth_va = true_thickness * 100.0 * (abs(V.y) * WATER_DEPTH_UPWARD_BLEND + 1.0);

    // Foam, M_FluxSurfaceOver Local763-874 (MF_FluidFoamAdvect / MF_FluidFoamDistortion / MF_FluidFoam):
    // own 3-phase clock, T_Turbulence-distorted world UVs, height-eroded hard foam plus soft foam.
    // On Waterfall steep drops (wf_fall_uv > 0), sample biplanarly with isotropic 3D arc-length coordinates
    // and +0.15 mip bias so falling foam forms soft, round billowing clouds instead of vertical paint strings!
    let fp = foam_uv_params(preset_id);
    let fph3 = fract(vec3<f32>(fract(t * fp.x)) + vec3<f32>(0.0, 0.33333334, 0.66666669));
    let fw3 = (vec3<f32>(1.0) - cos(fph3 * 6.28318548)) * 0.33333334;
    let f_flow = flow_vel * (-FOAM_UV_VELOCITY * fp.y);
    let f_noise = textureSample(flux_noise_tex, pbr_samp, ue_xy * FOAM_DISTORTION_SCALE + vec2<f32>(t * FOAM_DISTORTION_SPEED)).rg
                - vec2<f32>(0.5);
    let f_base = (ue_xy + f_noise * FOAM_DISTORTION_INTENSITY) * fp.y;
    let f_adv = select(FOAM_UV_ADVECTION_OFFSET, WF_FOAM_UV_ADVECTION_OFFSET, wf);
    var fsum = textureSample(seafoam_nsh_tex, pbr_samp, (fph3.x + f_adv) * f_flow + f_base) * fw3.x
             + textureSample(seafoam_nsh_tex, pbr_samp, (fph3.y + f_adv) * f_flow + f_base + vec2<f32>(0.124905, 0.836666)) * fw3.y
             + textureSample(seafoam_nsh_tex, pbr_samp, (fph3.z + f_adv) * f_flow + f_base + vec2<f32>(0.500952, 0.887143)) * fw3.z;
    if (wf) {
        let bias_scale = exp2(WF_STREAK_MIP_BIAS);
        let n_z_uv = fall_uv_z * (100.0 * FOAM_DISTORTION_SCALE);
        let n_x_uv_ref = vec2<f32>(in.world_pos.z, -in.world_pos.y * 1.15) * (100.0 * FOAM_DISTORTION_SCALE);
        let n_z_ddx = dpdx(n_z_uv);
        let n_z_ddy = dpdy(n_z_uv);
        let n_x_ddx = dpdx(n_x_uv_ref);
        let n_x_ddy = dpdy(n_x_uv_ref);
        let f_z_uv = fall_uv_z * (100.0 * fp.y);
        let f_x_uv_ref = vec2<f32>(in.world_pos.z, -in.world_pos.y * 1.15) * (100.0 * fp.y);
        let f_z_ddx = dpdx(f_z_uv) * bias_scale;
        let f_z_ddy = dpdy(f_z_uv) * bias_scale;
        let f_x_ddx = dpdx(f_x_uv_ref) * bias_scale;
        let f_x_ddy = dpdy(f_x_uv_ref) * bias_scale;
        if (wf_fall_uv > 0.005) {
            let n_z_s = textureSampleGrad(flux_noise_tex, pbr_samp, n_z_uv + vec2<f32>(0.0, -t * FOAM_DISTORTION_SPEED * 2.5), n_z_ddx, n_z_ddy).rg
                      - vec2<f32>(0.5);
            let f_flow_z = (fall_vel_z * 100.0) * (-FOAM_UV_VELOCITY * fp.y);
            let f_base_z = (fall_uv_z * 100.0 + n_z_s * (FOAM_DISTORTION_INTENSITY * 0.85)) * fp.y;
            var fsum_fall = textureSampleGrad(seafoam_nsh_tex, pbr_samp, (fph3.x + f_adv) * f_flow_z + f_base_z, f_z_ddx, f_z_ddy) * fw3.x
                          + textureSampleGrad(seafoam_nsh_tex, pbr_samp, (fph3.y + f_adv) * f_flow_z + f_base_z + vec2<f32>(0.124905, 0.836666), f_z_ddx, f_z_ddy) * fw3.y
                          + textureSampleGrad(seafoam_nsh_tex, pbr_samp, (fph3.z + f_adv) * f_flow_z + f_base_z + vec2<f32>(0.500952, 0.887143), f_z_ddx, f_z_ddy) * fw3.z;
            if (bi_w.x > 0.03) {
                let n_x_uv = fall_uv_x * (100.0 * FOAM_DISTORTION_SCALE);
                let n_x_s = textureSampleGrad(flux_noise_tex, pbr_samp, n_x_uv + vec2<f32>(0.0, -t * FOAM_DISTORTION_SPEED * 2.5), n_x_ddx, n_x_ddy).rg
                          - vec2<f32>(0.5);
                let f_flow_x = (fall_vel_x * 100.0) * (-FOAM_UV_VELOCITY * fp.y);
                let f_base_x = (fall_uv_x * 100.0 + n_x_s * (FOAM_DISTORTION_INTENSITY * 0.85)) * fp.y;
                let fsum_x = textureSampleGrad(seafoam_nsh_tex, pbr_samp, (fph3.x + f_adv) * f_flow_x + f_base_x, f_x_ddx, f_x_ddy) * fw3.x
                           + textureSampleGrad(seafoam_nsh_tex, pbr_samp, (fph3.y + f_adv) * f_flow_x + f_base_x + vec2<f32>(0.124905, 0.836666), f_x_ddx, f_x_ddy) * fw3.y
                           + textureSampleGrad(seafoam_nsh_tex, pbr_samp, (fph3.z + f_adv) * f_flow_x + f_base_x + vec2<f32>(0.500952, 0.887143), f_x_ddx, f_x_ddy) * fw3.z;
                fsum_fall = mix(fsum_fall, fsum_x, bi_w.x);
            }
            fsum = mix(fsum, fsum_fall, wf_fall_uv);
        }
    }
    let fn_xy = fsum.rg * 2.0 - vec2<f32>(1.0);
    let fn_z = sqrt(clamp(1.0 - dot(fn_xy, fn_xy), 0.0, 1.0));
    let f_shallow = clamp((fsum.a + select(FOAM_SHALLOW_OFFSET, WF_FOAM_SHALLOW_OFFSET, wf)) * depth_va
                          * select(FOAM_SHALLOW_SCALE, WF_FOAM_SHALLOW_SCALE, wf), 0.0, 1.0);
    // MF_SurfaceFlux_State foam interpolator: saturate((1 - N.z)^2 * StateFoamSlope + simulated foam).
    // On Waterfall flat pool/river, gate simulated foam tightly near plunge impact so 75-85% stays crystal-clear Poseidon water.
    let d_plunge_w = length(in.world_pos - u.wf_meta.xyz);
    let wf_impact_zone = select(0.0, 1.0 - smoothstep(4.5, 16.5, d_plunge_w), wf);
    let wf_state_gain = mix(WF_STATE_FOAM_SCALE, 0.34, wf_impact_zone);
    let state_foam = (max(swe_foam, ifft_foam) + breaking) * select(1.0, wf_state_gain, wf);
    let sim_foam = clamp(steep * steep * STATE_FOAM_SLOPE + state_foam, 0.0, 1.0);
    let det_a = dot(w3, vec3<f32>(dw_a.a, dw_b.a, dw_c.a));
    let det_fast_gain = select(1.0, mix(0.14, 1.0, max(wf_fall_uv, wf_impact_zone)), wf);
    let foam_in = clamp(sim_foam + det_a * max(agitation - 0.64999998, 0.0) * WAVE_DETAIL_FAST_FOAM * det_fast_gain, 0.0, 1.0);
    // Self-aeration of supercritical chute flow: air entrainment sets in once the Froude number of the sheet
    // (true along-slope speed over gravity x sheet thickness) is well above critical, so the lip (Fr ~ 1) stays
    // glossy and the sheet whitens as it accelerates and thins down the drop.
    let v_slope = speed / max(geom_n.y, 0.12);
    let froude2 = v_slope * v_slope / (9.81 * max(depth_swe * geom_n.y, 0.01));
    let aer_gate = smoothstep(0.30, 0.60, steep);
    // The Waterfall preset uses the material's own foam path instead (see `wf` below), so `aer` is off there.
    let aer = select(smoothstep(AER_FR2_ONSET, AER_FR2_FULL, froude2) * aer_gate, 0.0, wf);
    // Falling strands: foam height projected on the two vertical planes, stretched ~15:1 along the drop and
    // scrolled at two fall speeds; only evaluated on the chutes.
    var strand = 0.5;
    if (aer_gate > 0.001 && !wf) {
        let hw = geom_n.xz * geom_n.xz / max(dot(geom_n.xz, geom_n.xz), 1e-4);
        let sy = in.world_pos.y;
        let s_zx = textureSample(seafoam_nsh_tex, pbr_samp, vec2<f32>(in.world_pos.x * 1.10, sy * 0.070 + t * 0.62)).a * hw.y
                 + textureSample(seafoam_nsh_tex, pbr_samp, vec2<f32>(in.world_pos.z * 1.10, sy * 0.070 + t * 0.62)).a * hw.x;
        let s_zx2 = textureSample(seafoam_nsh_tex, pbr_samp, vec2<f32>(in.world_pos.x * 0.43 + 0.37, sy * 0.041 + t * 0.41)).a * hw.y
                  + textureSample(seafoam_nsh_tex, pbr_samp, vec2<f32>(in.world_pos.z * 0.43 + 0.37, sy * 0.041 + t * 0.41)).a * hw.x;
        strand = s_zx * 0.6 + s_zx2 * 0.4;
    }
    let foam_amt = max(f_shallow * foam_in, aer);
    // Height erosion: threshold (I + 1) * (1 + amount / (W - 1)). The graph defaults (W = -1, I = 1) pin the
    // threshold at 1 and kill the hard foam; FOAM_HARDNESS_* below (W = -1, I = 0) erode from 1 down to 0.5, so even saturated foam stays a lace of height peaks.
    let fh_w = select(FOAM_HARDNESS_WIDTH, WF_FOAM_HARDNESS_WIDTH, wf);
    let fh_i = select(FOAM_HARDNESS_INTENSITY, WF_FOAM_HARDNESS_INTENSITY, wf);
    let f_thresh = clamp((fh_i + 1.0) / (fh_w - 1.0) * (fh_w - 1.0 + foam_amt), 0.0, 1.0);
    let f_erode = clamp(fsum.a - f_thresh, 0.0, 1.0);
    let foam_mask = max(clamp(f_erode * FOAM_NORMAL_BLEND, 0.0, 1.0), aer);
    let f_nstr = foam_mask * select(FOAM_NORMAL_SCALE, WF_FOAM_NORMAL_SCALE, wf) * select(N.y, max(N.y, 0.80), wf);
    let fn_world_flat = vec3<f32>(fn_xy.x, 0.0, fn_xy.y);
    let fn_world_fall = T_across_wf * fn_xy.x - T_up_wf * fn_xy.y;
    let fn_world = mix(fn_world_flat, fn_world_fall, wf_fall_uv);
    N = safe_norm(N + fn_world * f_nstr, N);
    // Local863-871: soft foam = soft(b) * amount * (foam + 1) * min(FoamSoftBase + |velocity| * FoamSoftVelocity,
    // FoamSoftMax).
    let f_soft_k = select(min(FOAM_SOFT_BASE, FOAM_SOFT_MAX),
                          min(WF_FOAM_SOFT_BASE + min(speed, WF_STATE_VELOCITY_MAX) * WF_FOAM_SOFT_VELOCITY, FOAM_SOFT_MAX), wf);
    let f_soft = fsum.b * foam_amt * (foam_in + 1.0) * f_soft_k;
    // Aerated sheet: opaque bubbly water, with the stretched foam height leaving fine darker strands.
    let aer_tex = mix(fsum.a, strand, 0.7);
    let aer_cover = aer * mix(0.40, 1.0, smoothstep(0.30, 0.70, aer_tex + (aer - 0.6) * 0.5));
    var foam_opacity = clamp(max(max(clamp(f_erode * FOAM_EROSION_CONTRAST, 0.0, 1.0), f_soft), aer_cover), 0.0, 1.0);
    // Compute Suprasurfer AC3 foam early (using 3D biplanar arc-length coordinates on steep waterfall chutes)
    // and evaluate fwidth(ci_pre) in uniform control flow for Snell's window!
    var ac3_surf = ac3_foam_density(in.world_pos.xz + d_sum * 0.14, flow_dir * vis_speed, t);
    if (wf && wf_fall_uv > 0.005) {
        var ac3_fall = ac3_foam_density(fall_uv_z + d_sum * 0.14, fall_vel_z, t);
        if (bi_w.x > 0.03) {
            let ac3_x = ac3_foam_density(fall_uv_x + d_sum * 0.14, fall_vel_x, t);
            ac3_fall = mix(ac3_fall, ac3_x, bi_w.x);
        }
        ac3_surf = mix(ac3_surf, ac3_fall, wf_fall_uv);
    }
    let wf_fall = select(0.0, smoothstep(0.25, 0.60, steep) * smoothstep(3.0, 24.0, froude2), wf);
    if (wf) {
        let foam_raw = clamp(FOAM_EROSION_CONTRAST * max(f_erode, f_soft), 0.0, 1.0);
        // Flat pool & downstream river (wf_fall < 0.15): strip away ~70% of cobweb foam so 75-85% of the pool
        // and river is crystal-clear Poseidon glass while keeping the plunge boil and delicate wispy wake streaks!
        let pool_flat = 1.0 - smoothstep(0.08, 0.25, wf_fall);
        let wake_wisps = clamp(swe_foam * (0.34 + 0.60 * ac3_surf.x) * (0.40 + 0.60 * fsum.a)
                             + wf_impact_zone * (0.44 + 0.56 * fsum.a) * 0.85, 0.0, 1.0);
        let foam_cov = clamp(max(foam_raw, wake_wisps), 0.0, 1.0);
        let pool_foam = pow(clamp((foam_cov - 0.32) / 0.68, 0.0, 1.0), 1.85) * 0.65;
        let chute_clouds = clamp(foam_raw * (0.72 + 0.48 * ac3_surf.y), 0.0, 1.0);
        foam_opacity = mix(chute_clouds, pool_foam, pool_flat);
    }
    let N_down_pre = safe_norm(vec3<f32>(-N.x * 1.45, -abs(N.y), -N.z * 1.45), vec3<f32>(0.0, -1.0, 0.0));
    let ci_pre = clamp(dot(N_down_pre, V), 0.0, 1.0);
    let fw_snell = clamp(fwidth(ci_pre) * 1.5, 0.010, 0.065);

    if (look_f >= 1u && look_f <= 3u) {
        // Breaking surf / swash / whitecaps (looks 1-3): opaque white foam eroded into lace by the foam texture.
        foam_opacity = max(foam_opacity, clamp((fsum.a * 0.6 + fsum.b * 0.6 + state_foam * 1.6 - 1.0) * 2.5, 0.0, 1.0));
    }
    if (look_f == 1u) {
        // FluxOceanMap crisp lacy whitecaps concentrated on steep breaking storm swell crests!
        let storm_crest = clamp(ifft_foam * 1.65 + smoothstep(0.45, 1.25, in.crest_meta.w) * 0.55 + steep * steep * 0.90, 0.0, 1.0);
        let ocean_lace = smoothstep(0.28, 0.72, fsum.a * 0.48 + fsum.b * 0.22 + ac3_surf.x * 0.50);
        let ocean_foam = clamp((storm_crest - 0.19) * 2.15, 0.0, 1.0) * (0.20 + 0.80 * ocean_lace);
        foam_opacity = max(foam_opacity, ocean_foam);
        surf_w = max(surf_w, smoothstep(0.22, 0.76, ocean_foam));
    }

    // ========================================================================
    // UNDERWATER UNDERSIDE: SUPRASURFER 3-TAP fwidth(ci) SNELL'S WINDOW + TIR!
    // Matches UE 5.9 FluxIslandMap_tunnel & Windows FluidFlux 3.0 (win_tunnel_70s/190s.png)
    // ========================================================================
    if (from_below) {
        let N_down = N_down_pre;
        let cos_i = ci_pre;
        let eta = 1.333;
        let cos_crit = 0.661; // cos(48.6 deg)
        let sin2_t = eta * eta * max(1.0 - cos_i * cos_i, 0.0);

        let sw0 = smoothstep(cos_crit - fw_snell, cos_crit + fw_snell, cos_i);
        let sw1 = smoothstep(cos_crit - fw_snell * 0.45, cos_crit + fw_snell * 0.45, cos_i);
        let sw2 = smoothstep(cos_crit - fw_snell * 1.45, cos_crit + fw_snell * 1.45, cos_i);
        let window_mask = (sw0 + sw1 + sw2) * 0.33333334;

        let R_tir = reflect(-V, N_down);
        let ssr_uw = select(vec4<f32>(0.0), trace_ssr(in.world_pos, R_tir, in.clip.xy), window_mask < 0.96);
        let uw_abyss = mix(
            vec3<f32>(0.002, 0.014, 0.032),
            vec3<f32>(0.006, 0.038, 0.068),
            smoothstep(-0.75, -0.02, R_tir.y),
        );
        let streak_f = pow(clamp(1.0 - cos_i, 0.0, 1.0), 3.6);
        let tir_sky_hint = vec3<f32>(0.018, 0.095, 0.175) * streak_f * smoothstep(0.02, 0.22, abs(N_down.x) + abs(N_down.z));
        let tir_col = mix(uw_abyss + tir_sky_hint, ssr_uw.rgb * vec3<f32>(0.18, 0.46, 0.62), ssr_uw.a * 0.88);

        let foam_u = foam_opacity;
        let sun_col_u = vec3<f32>(3.95, 3.62, 3.04);

        var uw_surf = tir_col;
        if (window_mask > 0.002) {
            let cos_t = sqrt(max(1.0 - sin2_t, 0.025));
            let T_air = safe_norm(-V * eta + N_down * (eta * cos_i - cos_t), vec3<f32>(0.0, 1.0, 0.0));
            let raw_sky = eval_sky_linear(vec3<f32>(T_air.x, max(T_air.y, 0.08), T_air.z), sun_dir);
            let cobalt_sky = mix(raw_sky, vec3<f32>(0.035, 0.26, 0.88) * (0.65 + 0.55 * clamp(T_air.y, 0.0, 1.0)), 0.35) * 1.48;
            var sky_through = cobalt_sky;
            let H_uw = safe_norm(vec3<f32>(sun_dir.x, -sun_dir.y, sun_dir.z) + V, N_down);
            let sun_denom = max(1.0 - dot(H_uw, N_down) - 0.014, 0.005);
            let uw_sun_bloom = min(vec3<f32>(0.0030, 0.0032, 0.0026) / (sun_denom * sun_denom), vec3<f32>(6.0));
            sky_through += uw_sun_bloom;
            let backlit_foam = vec3<f32>(0.55, 0.82, 0.92) * (0.65 + 0.55 * max(sun_dir.y, 0.25)) * 1.15;
            sky_through = mix(sky_through, backlit_foam, smoothstep(0.22, 0.72, foam_u) * 0.55);
            let f_int = clamp(0.02 + 0.98 * pow(1.0 - cos_t, 5.0), 0.02, 0.94);
            uw_surf = mix(tir_col, sky_through, (1.0 - f_int) * window_mask);
        }
        let uw_glint = pow(max(dot(R_tir, -sun_dir), 0.0), 56.0) * 0.42;
        uw_surf += sun_col_u * vec3<f32>(0.24, 0.72, 0.92) * uw_glint;
        return vec4<f32>(max(uw_surf, vec3<f32>(0.0)), 0.99);
    }

    // Local854-862 (HorizonCorrectionNormalIntensity = 1): tilt N toward the camera when the reflection dips below the horizon.
    let R_chk = reflect(-V, N);
    N = safe_norm(N + V * clamp(-R_chk.y, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0));

    // Depth-tested screen-space refraction with MI_WaterfallOver distance IOR attenuation (1.025 -> 1.01 over 50 m).
    let refr_ior = mix(1.025, 1.01, clamp(dist_w * (1.0 / 50.0), 0.0, 1.0));
    let refr_ior_gain = (refr_ior - 1.0) * 40.0;
    let refr_scale = 0.028 * refr_ior_gain * clamp(true_thickness * 0.64, 0.0, 1.0) * smoothstep(0.015, 0.18, depth_swe);
    let cand_uv = clamp(screen_uv + N.xz * refr_scale, vec2<f32>(0.002), vec2<f32>(0.998));
    let cand_px = clamp(vec2<i32>(cand_uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - vec2<i32>(1));
    let cand_scene_z = textureLoad(refract_depth_tex, cand_px, 0);
    let refr_ok = cand_scene_z > in.clip.z + 1e-5;
    let final_refr_uv = select(screen_uv, cand_uv, refr_ok);
    let refr_bg = textureSampleLevel(refract_color_tex, lin_samp, final_refr_uv, 0.0).rgb;
    let refr_thickness = select(true_thickness, max(linearize_z(cand_scene_z) - lin_water, 0.0), refr_ok);

    // SingleLayerWater volume (MF_SingleLayerWater + engine SingleLayerWaterCommon.ush): coefficients from the
    // map's PDA_FluxSurfacePreset, cheap wave scattering, HG phase from the sun elevation, ColorScaleBehindWater.
    let shadow = sample_pcf_shadow(in.world_pos, N, max(dot(N, sun_dir), 0.0));
    // Overcast maps (look 1 Ocean, look 3 Beach): the directional sun is mostly / fully hidden.
    let look_sun = select(select(1.0, 0.22, look_f == 1u), 0.03, look_f == 3u);
    let sun_col = vec3<f32>(3.95, 3.62, 3.04) * look_sun;
    // Under the storm overcast the sky dome is the key light for foam (the post pass applies the storm exposure).
    let sky_amb = select(select(vec3<f32>(0.16, 0.24, 0.35), vec3<f32>(0.42, 0.52, 0.68), look_f == 1u), vec3<f32>(0.95, 1.05, 1.22), look_f == 3u);
    let wave_scatter = clamp(pow(clamp(mix(dot(geom_n, V), abs(dot(N, V)), CHEAP_SCATTERING_DETAILS) - V.y, 0.0, 1.0), CHEAP_SCATTERING_POWER)
                     * CHEAP_SCATTERING_SCALE, 0.0, 1.0);
    // MF_Lerp3Vecto3: base preset -> shoreline preset by the Shoreline weight (depth-driven here).
    // w < 0 (Coastline): fade over |w| = ShoreColorHeight (1200 cm on FluxCoastlineMap) with the weight squared,
    // and also on the ocean skirt. UE additionally fades over ShoreColorDistance (200 m), wider than our domain.
    let shore_lin = 1.0 - smoothstep(0.0, max(abs(u.shore_absorption.w), 1e-3), depth_swe);
    let shore_w = select(select(0.0, shore_lin, u.shore_absorption.w > 0.0 && in.crest_meta.z < 0.5),
                         pow(shore_lin, 8.0), u.shore_absorption.w < 0.0);
    let sigma_s = mix(u.scatter.rgb, u.shore_scatter.rgb, shore_w)
                * (1.0 + wave_scatter + select(FOAM_SCATTERING_SCALE, WF_FOAM_SCATTERING_SCALE, wf) * clamp(foam_in, 0.0, 1.0));
    let sigma_a = vec3<f32>(1.0) / (mix(u.absorption.rgb, u.shore_absorption.rgb, shore_w) * (1.0 + wave_scatter));
    let color_behind = mix(u.color_behind.rgb, u.shore_behind.rgb, shore_w);
    let sigma_e = sigma_a + sigma_s;
    let path_m = refr_thickness * dist_w / max(lin_water, 1e-3);
    let transmittance = exp(-sigma_e * path_m);
    let phase_g = mix(PHASE_G_DEEP_SUN_LOW, PHASE_G_DEEP_SUN_HIGH, clamp(sun_dir.y, 0.0, 1.0));
    let phase_den = 1.0 + phase_g * phase_g + 2.0 * phase_g * dot(V, sun_dir);
    let phase_hg = (1.0 - phase_g * phase_g) / (4.0 * PI * phase_den * sqrt(max(phase_den, 1e-4)));
    let in_scatter = sigma_s / max(sigma_e, vec3<f32>(1e-5)) * (sun_col * phase_hg * shadow + sky_amb * 0.25);
    var water_vol = in_scatter * (vec3<f32>(1.0) - transmittance) + refr_bg * transmittance * color_behind;
    if (look_f == 1u) {
        // Sky-lit multiple scattering of the deep water column (UE SingleLayerWater ambient term), per oracle map.
        water_vol += vec3<f32>(0.004, 0.022, 0.085) * (vec3<f32>(1.0) - transmittance);
    } else if (look_f == 2u) {
        let s0 = mix(u.scatter.rgb, u.shore_scatter.rgb, shore_w);
        let a0 = vec3<f32>(1.0) / mix(u.absorption.rgb, u.shore_absorption.rgb, shore_w);
        water_vol += s0 / (a0 + s0) * mix(1.7, 0.8, shore_w) * (vec3<f32>(1.0) - transmittance);
        // Back-lit translucent wave face (colour fitted to the oracle breaker, not extracted).
        water_vol += vec3<f32>(0.03, 0.26, 0.27) * face_w;
    }

    let sea_look = look_f == 1u || look_f == 2u;
    let wf_pool_aer = f32(wf) * (1.0 - wf_fall) * wf_impact_zone;
    // Suprasurfer AC3 3-density Worley+fbm foam + 0.12 m parallax subsurface bubble plume
    let flow_adv_vel = flow_dir * vis_speed;
    let par_step = -V.xz * (0.12 / max(abs(dot(N, V)), 0.35));
    var ac3_sub = ac3_foam_density(in.world_pos.xz + par_step + d_sum * 0.08, flow_adv_vel * 0.72, t);
    if (wf && wf_fall_uv > 0.005) {
        var ac3_sub_f = ac3_foam_density(fall_uv_z + par_step * 0.5 + d_sum * 0.08, fall_vel_z * 0.72, t);
        if (bi_w.x > 0.03) {
            let ac3_sub_x = ac3_foam_density(fall_uv_x + par_step * 0.5 + d_sum * 0.08, fall_vel_x * 0.72, t);
            ac3_sub_f = mix(ac3_sub_f, ac3_sub_x, bi_w.x);
        }
        ac3_sub = mix(ac3_sub, ac3_sub_f, wf_fall_uv);
    }
    let sub_swe_in = select(swe_foam, swe_foam * mix(WF_STATE_FOAM_SCALE, 0.52, wf_impact_zone), wf);
    let sub_turb = clamp(
        pow(clamp(sub_swe_in * 0.52 + breaking * 0.55 + foam_amt * 0.40, 0.0, 1.0), 1.45) * (0.30 + 0.70 * ac3_sub.y),
        0.0,
        0.68,
    ) * select(select(1.0, 0.52, wf_pool_aer > 0.1), 0.20, sea_look || look_f == 3u || (wf && wf_fall >= 0.25));
    let pool_jade = mix(u.scatter.rgb * 12.0, vec3<f32>(0.36, 0.58, 0.65), 0.52);
    let sub_bubble = mix(pool_jade, vec3<f32>(0.10, 0.48, 0.54), wf_pool_aer * 0.65)
        * (sky_amb * 0.45 + sun_col * (0.85 / PI) * max(dot(N, sun_dir), 0.14) * (0.28 + 0.72 * shadow));
    water_vol = mix(water_vol, sub_bubble, sub_turb * 0.38);

    // Local878-898: lit coverage layer (overlay tint + foam) on top of the volume.
    let wl_fade = clamp(depth_va * WATER_SHALLOW_BLEND, 0.0, 1.0);
    let wf_clear_damp = select(1.0, mix(0.28, 1.0, max(wf_impact_zone, wf_fall)), wf);
    let wl_opacity = u.scatter.w * wl_fade * wf_clear_damp;
    let overlay_col = u.overlay.rgb;
    let foam_base_c = select(FOAM_COLOR_BASE, vec3<f32>(WF_FOAM_COLOR_BASE), wf);
    let foam_tint = mix(overlay_col, foam_base_c, clamp(FOAM_SOFT_INTENSITY * foam_in, 0.0, 1.0));
    let river_lace = mix(1.0, 0.72 + 0.56 * ac3_surf.x, f32(preset_id == 3u));
    // Saturated foam is brighter (multiple scattering) and keeps the height texture as visible bubble clumps.
    // Waterfall preset: exact Local888-891, FoamColorBase * (foamNormal.z + height) * FoamColorDetail.
    let foam_col = foam_base_c * ((fn_z + fsum.a) * FOAM_COLOR_DETAIL) * river_lace
                 * select(1.0 + smoothstep(0.55, 0.95, foam_amt) * mix(-0.15, 0.75, smoothstep(0.35, 0.85, fsum.a)), 1.0, wf);
    let aer_col = vec3<f32>(AER_ALBEDO) * mix(0.48, 1.0, smoothstep(0.25, 0.75, aer_tex));
    // Surf whitewater (look 2) is as bright as the aerated chute water (AER_ALBEDO), keeping the foam height
    // texture as bubble clumps; thin lace between the streaks keeps the FoamColorBase tint.
    let surf_bright = select(1.0, select(1.36, 1.72, look_f == 1u), look_f == 1u || look_f == 2u);
    let surf_col = vec3<f32>(AER_ALBEDO) * surf_bright * mix(0.65, 1.0, smoothstep(0.2, 0.8, fsum.a));
    let top_pm = mix(wl_opacity * overlay_col * 0.1,
                     mix(mix(mix(foam_tint, foam_col, foam_mask), surf_col, surf_w), aer_col, aer), foam_opacity);
    let top_opacity = wl_opacity + foam_opacity - wl_opacity * foam_opacity;
    let top_base = top_pm / max(top_opacity, 0.0001);
    let wf_streak = smoothstep(0.14, 0.74, fsum.a * 0.46 + fsum.b * 0.30 + mix(ac3_surf.x, ac3_surf.y, wf_fall_uv) * 0.32);
    let wf_ndotl = max(dot(N, sun_dir), 0.0);
    let wf_dir_wrap = clamp(pow(wf_ndotl, 1.25) * 0.96 + 0.02, 0.02, 1.0);
    let top_wrap_base = mix(clamp(dot(N, sun_dir) * 0.5 + 0.5, 0.0, 1.0), 0.80, max(aer, surf_w) * 0.7);
    let top_wrap = mix(top_wrap_base, wf_dir_wrap, wf_fall);
    let top_shadow = mix(shadow, 1.0, wf_fall * 0.04);
    let wf_amb = mix(mix(sky_amb, vec3<f32>(0.26), aer * 0.6), vec3<f32>(0.042, 0.075, 0.135), wf_fall);
    let wf_sun_gain = mix(1.0, WF_FOAM_GAIN * mix(1.0 - WF_STREAK_SHADE, 1.0, wf_streak), wf_fall);
    let wf_amb_gain = mix(1.0, mix(0.76, 1.24, wf_streak), wf_fall);
    let top_lit = top_base * (wf_amb * wf_amb_gain + sun_col * (1.0 / PI) * top_wrap * top_shadow * wf_sun_gain);
    let water_body = mix(water_vol, top_lit, top_opacity);

    // Local899-922: Specular and Roughness pins (WaterSpecular = (0.07, 1, 5, 0), horizon distance 100000 cm).
    let cam_rel = (in.world_pos - u.eye_time.xyz) * 100.0;
    let s_range = 100000.0 - 10.0 * cam_rel.y;
    let s_f0 = clamp((s_range - length(cam_rel)) / (s_range * 0.89999998), 0.0, 1.0);
    let ndotv = clamp(dot(N, V), 0.0, 1.0);
    let s_fres = clamp(0.07 + pow(1.0 - ndotv, 5.0), 0.0, 1.0);
    let specular = mix(s_f0 * s_f0 * s_fres * wl_fade, select(FOAM_SPECULAR, WF_FOAM_SPECULAR, wf), max(foam_mask, surf_w * foam_opacity));
    // Dense whitewater (saturated foam) is matte; only thin lace keeps the FoamRoughness sheen.
    let dense_foam = max(smoothstep(0.55, 0.95, foam_amt) * foam_mask, surf_w * foam_opacity);
    let roughness = mix(mix(water_roughness_min(preset_id), FOAM_ROUGHNESS, foam_mask), 0.65, max(aer, dense_foam));

    // Engine side: dielectric F0 = 0.08 * Specular, Schlick Fresnel, EnvBRDFApprox on open sea & rough waterfall foam.
    let f0 = 0.08 * specular;
    let slope_sigma_k = select(0.2, 0.10, sea_look);
    let slope_sigma = select(0.0, slope_sigma_k * smoothstep(10.0, 85.0, dist_w), sea_look);
    let nov_env = min(sqrt(ndotv * ndotv + slope_sigma * slope_sigma), 1.0);
    let eb_r = roughness * vec4<f32>(-1.0, -0.0275, -0.572, 0.022) + vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let eb_a = min(eb_r.x * eb_r.x, exp2(-9.28 * nov_env)) * eb_r.x + eb_r.y;
    let eb_ab = vec2<f32>(-1.04, 1.04) * eb_a + eb_r.zw;
    let env_brdf = clamp(f0 * eb_ab.x + clamp(50.0 * f0, 0.0, 1.0) * eb_ab.y, 0.0, 1.0);
    let fresnel_bare = f0 + (1.0 - f0) * pow(1.0 - ndotv, 5.0);
    let fresnel = select(mix(fresnel_bare, env_brdf * mix(1.0, 0.3, wf_fall), select(0.0, foam_opacity, wf)), env_brdf, sea_look);
    let R_raw = reflect(-V, N);
    // The same facet tilt lifts the mean reflected ray off the horizon into the bluer sky.
    let R_sky = safe_norm(vec3<f32>(R_raw.x, max(R_raw.y + slope_sigma, 0.025), R_raw.z), vec3<f32>(0.0, 0.2, 1.0));
    // Sky reflections come from the SkyLight capture: Intensity 0.6 is the median of the extracted
    // SkyLightComponent.Intensity values (surface-recipes.json); the per-map value is not recorded (guess).
    let sky_refl = eval_sky_linear(R_sky, sun_dir) * select(1.0, 0.6, sea_look);
    let need_ssr = fresnel > 0.04 && !(preset_id == 0u && steep > 0.34);
    let ssr = select(vec4<f32>(0.0), trace_ssr(in.world_pos, R_raw, in.clip.xy), need_ssr);
    let env_refl = mix(sky_refl, ssr.rgb, ssr.a);

    // ENERGY-CONSERVING COOK-TORRANCE GGX-SMITH + HORIZON-CORRECTED SKY REFLECTION
    let H = safe_norm(sun_dir + V, N);
    let ndoth = max(dot(N, H), 0.0);
    let ndotl = max(dot(N, sun_dir), 0.0);
    let vdoth = max(dot(V, H), 0.0);
    // Razor-sharp specular highlight floor on open ocean, Coastline, Island & Waterfall plunge pool
    let alpha_floor = select(select(0.0022, 0.007, look_f == 5u), 0.0014, sea_look);
    let alpha = max(roughness * roughness, alpha_floor);
    let a2 = alpha * alpha;
    let d_den = (ndoth * a2 - ndoth) * ndoth + 1.0;
    let ggx_d = a2 / (PI * d_den * d_den);
    let ggx_vis = 0.5 / max(ndotl * (ndotv * (1.0 - alpha) + alpha) + ndotv * (ndotl * (1.0 - alpha) + alpha), 1e-4);
    let f_h = f0 + (1.0 - f0) * pow(1.0 - vdoth, 5.0);
    let spec_boost = select(select(1.0, 1.48 * (1.0 - wf_fall), wf), select(2.45, 3.2, look_f == 1u), sea_look);
    let sun_spec = min(sun_col * spec_boost * (ggx_d * ggx_vis * f_h) * ndotl * shadow, vec3<f32>(8.0));

    var color = mix(water_body, env_refl, fresnel) + sun_spec;

    // Local923-947 OpacityMask: Mask (5-tap max water depth, cm) minus the temporal dither scaled by
    // max((1 - N.z) * WaterDitherSlope, WaterDitherMasking). Evaluated analytically as smooth TAA-resolved
    // alpha (with soft WF_STREAK_COVER modulation on waterfall drops, free of static screen-door dots).
    let dm = water_dither_params(preset_id);
    // Local958-961 take the slope from Local762 (detail-wave normal before the foam normal and horizon fix).
    let dither_scale = max((1.0 - select(N.y, n_762.y, wf)) * dm.x, dm.y) * 0.83325;
    let dither_cover = select(max(clamp(depth_swe * 100.0 / max(dither_scale, 1e-3), 0.0, 1.0),
                                  aer * smoothstep(0.025, 0.09, depth_swe)),
                              clamp(depth_swe * 100.0 * WF_SHEET_DEPTH_GAIN * mix(1.0, mix(1.0 - WF_STREAK_COVER, 1.0 + WF_STREAK_COVER, wf_streak), wf_fall)
                                    / max(dither_scale, 1e-3), 0.0, 1.0), wf);
    let wet_cover = select(1.0, clamp(in.wf_mask_meta.x, 0.0, 1.0), preset_id == 0u);
    let shore_fade = select(select(smoothstep(0.02, 0.10, depth_swe), smoothstep(0.005, 0.055, depth_swe), look_f == 2u || look_f == 3u), 1.0, preset_id == 0u);
    let wf_collar_m = mix(0.03, 0.12, f32(wf) * (1.0 - smoothstep(0.10, 0.35, wf_fall)));
    let edge_alpha = smoothstep(0.0, wf_collar_m, true_thickness) * dither_cover * wet_cover * shore_fade;
    // Coast looks: swash foam stays opaque on the thin run-up film, feathering softly into wet sand.
    let foam_alpha = select(0.0, foam_opacity * smoothstep(0.005, 0.042, depth_swe), look_f == 2u || look_f == 3u);
    let final_alpha = select(max(edge_alpha, foam_alpha), 1.0, in.crest_meta.z > 0.5);

    // Directional sky-matched horizon haze (eliminates grey fog seam; ocean melts seamlessly into sunlit sky!)
    let to_surf = safe_norm(in.world_pos - u.eye_time.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let fog_sky = eval_sky_linear(safe_norm(vec3<f32>(to_surf.x, 0.022, to_surf.z), vec3<f32>(0.0, 0.022, 1.0)), sun_dir);
    // Coastline look: the oracle sea stays dark and saturated right up to a crisp horizon, so only a trace of
    // haze is kept there (density / cap tuned to the oracle frame, not extracted).
    let fog_kc = select(vec2<f32>(0.00038, 0.62), vec2<f32>(0.00005, 0.14), look_f == 2u);
    let fog_t = 1.0 - exp(-fog_kc.x * max(dist_w - 95.0, 0.0));
    color = mix(color, fog_sky, clamp(fog_t, 0.0, fog_kc.y));
    return vec4<f32>(max(color, vec3<f32>(0.0)), final_alpha);
}

// ----------------------------------------------------------------------------
// 4. Verbatim UE 5.9 M_FogVolumeGlass — Curved Underwater Glass Tunnel,
//    Glass Viewing Sphere & Cutaway Aquarium Section (CustomExpression8 + 9!)
// ----------------------------------------------------------------------------
struct GlassIn {
    @location(0) pos_pad: vec4<f32>,
    @location(1) nrm_kind: vec4<f32>,
};

struct GlassOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_nrm: vec3<f32>,
    @location(2) glass_kind: f32,
};

@vertex
fn vs_glass(in: GlassIn) -> GlassOut {
    let wp = in.pos_pad.xyz;
    return GlassOut(
        u.view_proj * vec4<f32>(wp, 1.0),
        wp,
        safe_norm(in.nrm_kind.xyz, vec3<f32>(0.0, 1.0, 0.0)),
        in.nrm_kind.w,
    );
}

// Verbatim M_FogVolumeGlass.hlsl CustomExpression8: Schlick anisotropic phase function
fn glass_schlick_phase(cos_theta: f32, k: f32) -> f32 {
    let inner = 1.0 + k * cos_theta;
    return (1.0 - k * k) / max(4.0 * PI * inner * inner, 1e-4);
}

@fragment
fn fs_glass(in: GlassOut) -> @location(0) vec4<f32> {
    let sun_dir = safe_norm(u.sun_surge.xyz, vec3<f32>(0.4, 0.8, 0.4));
    let V = safe_norm(u.eye_time.xyz - in.world_pos, vec3<f32>(0.0, 1.0, 0.0));
    let raw_n = safe_norm(in.world_nrm, vec3<f32>(0.0, 1.0, 0.0));
    // For cutaway aquarium walls (glass_kind > 0.5), discard far back-facing walls so only front cutaway glass renders!
    if (in.glass_kind > 0.5 && dot(raw_n, V) < -0.02) {
        discard;
    }
    var N = select(raw_n, -raw_n, dot(raw_n, V) < 0.0);
    let screen_uv = in.clip.xy * u.screen_dim.zw;
    let depth_dims = vec2<i32>(textureDimensions(refract_depth_tex, 0));
    let cur_px = clamp(vec2<i32>(in.clip.xy), vec2<i32>(0), depth_dims - vec2<i32>(1));
    let raw_scene_z = textureLoad(refract_depth_tex, cur_px, 0);
    let lin_glass = linearize_z(in.clip.z);
    let lin_scene = select(linearize_z(raw_scene_z), 45.0, raw_scene_z >= 0.9999);
    let behind_depth = max(lin_scene - lin_glass, 0.0);

    var local_water_y = u.preset_meta.w;
    if (in.glass_kind > 0.5) {
        let uv_s = clamp(world_to_dom(in.world_pos.xz), vec2<f32>(0.008), vec2<f32>(0.992));
        let st = textureSampleLevel(flux_state_tex, lin_samp, uv_s, 0.0);
        if (st.g > 0.01) {
            local_water_y = st.r + st.g;
        }
    }
    let sub_h = local_water_y - in.world_pos.y;
    let ndv = max(dot(N, V), 0.04);
    let fresnel = 0.04 + 0.96 * pow(1.0 - ndv, 4.6);

    let refr_uv = clamp(screen_uv + N.xz * 0.008, vec2<f32>(0.002), vec2<f32>(0.998));
    let bg_col = textureSampleLevel(refract_color_tex, lin_samp, refr_uv, 0.0).rgb;

    let H = safe_norm(sun_dir + V, N);
    let spec = vec3<f32>(3.6, 3.5, 3.2) * pow(max(dot(N, H), 0.0), 190.0) * 0.45;
    let R_g = reflect(-V, N);
    let sky_r = eval_sky_linear(vec3<f32>(R_g.x, max(R_g.y, 0.03), R_g.z), sun_dir);

    if (sub_h <= -0.015) {
        let dry_a = select(clamp(0.10 + fresnel * 0.34, 0.08, 0.54), clamp(0.04 + fresnel * 0.18, 0.04, 0.24), in.glass_kind > 0.5);
        let dry_glass = mix(bg_col * vec3<f32>(0.97, 0.99, 1.0), sky_r * 0.65, fresnel * 0.42) + spec;
        return vec4<f32>(dry_glass, dry_a);
    }

    // Verbatim M_FogVolumeGlass.hlsl + M_FluxBaseLight Volumetric Golden Sunbeam Shafts (win_tunnel_70s.png!)
    let rd = -V;
    let is_sec = in.glass_kind > 0.5;
    // Deep rich moody ocean teal-blue underwater scatter outside tunnel glass (CP_OceanBlue_05 + M_FogVolumeGlass!)
    let scatter_c = select(vec3<f32>(0.009, 0.036, 0.052), vec3<f32>(0.012, 0.082, 0.095), is_sec);
    let absorb_c = select(vec3<f32>(0.17, 0.068, 0.048), vec3<f32>(0.14, 0.045, 0.040), is_sec);
    let ext_c = max(scatter_c + absorb_c, vec3<f32>(1e-5));
    let up_shorten = select(mix(1.0, 0.12, smoothstep(0.05, 0.36, rd.y)), 1.0, is_sec);
    let eff_d = min(behind_depth, select(11.5, 8.5, is_sec)) * up_shorten;
    let trans = exp(-ext_c * eff_d);
    let dir_phase = glass_schlick_phase(dot(rd, sun_dir), -0.58);
    let amb_phase = 0.25 / PI;
    let sun_illum = vec3<f32>(4.25, 3.85, 3.02) * PI * select(0.28, 0.46, is_sec);
    let amb_illum = select(vec3<f32>(0.042, 0.125, 0.175), vec3<f32>(0.16, 0.38, 0.50), is_sec);
    let lum_coeff = (scatter_c / ext_c) * (vec3<f32>(1.0) - trans);
    let scattered = lum_coeff * (amb_illum + (amb_phase + dir_phase) * sun_illum);

    // 10-step smooth volumetric diagonal golden-cyan sunbeam shafts piercing outside the underwater tunnel (M_FluxBaseLight!)
    let t = u.eye_time.w;
    var ray_glow = vec3<f32>(0.0);
    if (!is_sec && behind_depth > 0.35) {
        let march_d = min(behind_depth, 18.0);
        let step_d = march_d / 10.0;
        var shaft_acc = 0.0;
        for (var si = 0; si < 10; si = si + 1) {
            let sd = (f32(si) + 0.5) * step_d;
            let sp = in.world_pos + rd * sd;
            let depth_s = max(local_water_y - sp.y, 0.0);
            if (sp.y > local_water_y + 0.1) { break; }
            let surf_xz = sp.xz + sun_dir.xz * (depth_s / max(sun_dir.y, 0.28));
            let c1 = textureSampleLevel(caustics_tex, pbr_samp, surf_xz * 0.11 + vec2<f32>(t * 0.028, -t * 0.022), 0.0).r;
            let c2 = textureSampleLevel(caustics_tex, pbr_samp, surf_xz * 0.19 - vec2<f32>(t * 0.020, t * 0.030), 0.0).r;
            let beam = pow(clamp((c1 * 0.62 + c2 * 0.55) * 1.55, 0.0, 2.0), 2.0);
            // Diagonal sunbeam column focused near sunlit side of tunnel (win_tunnel_70s.png!)
            let atten = exp(-0.12 * depth_s) * exp(-0.08 * sd);
            shaft_acc += (0.06 + 1.45 * beam) * atten * step_d;
        }
        let hg_g = 0.34 + 1.75 * pow(max(dot(rd, sun_dir) * 0.5 + 0.5, 0.0), 2.8);
        let shaft_env = smoothstep(0.5, 4.5, behind_depth) * (1.0 - smoothstep(14.0, 26.0, lin_scene));
        let up_clear = 1.0 - smoothstep(0.14, 0.44, rd.y);
        ray_glow = vec3<f32>(0.78, 1.02, 0.92) * shaft_acc * hg_g * (0.085 * (0.35 + 0.65 * shaft_env)) * up_clear;
    } else {
        let c_uv = in.world_pos.xz * 0.16 + vec2<f32>(in.world_pos.y * 0.06, -t * 0.04);
        let c_ray = textureSampleLevel(caustics_tex, pbr_samp, c_uv, 0.0).r;
        ray_glow = vec3<f32>(0.24, 0.72, 0.78) * pow(clamp(c_ray * 1.4, 0.0, 1.6), 1.8) * exp(-0.18 * max(sub_h, 0.0)) * 0.14;
    }

    let meniscus = exp(-pow(sub_h * 22.0, 2.0));
    let meniscus_col = vec3<f32>(0.55, 0.96, 1.0) * meniscus * select(0.45, 0.95, is_sec);

    let vol_through_raw = bg_col * trans + scattered + ray_glow + meniscus_col;
    // Blend distant horizontal underwater rays smoothly into rich deep ocean teal-blue
    let horiz_abyss = select(
        smoothstep(22.0, 40.0, lin_scene) * (1.0 - smoothstep(0.05, 0.24, rd.y)),
        0.0,
        is_sec,
    );
    let abyss_col = vec3<f32>(0.008, 0.048, 0.082) * (0.45 + 0.55 * max(sun_dir.y, 0.25));
    let vol_through = mix(vol_through_raw, abyss_col + ray_glow * 0.25, horiz_abyss);
    // Curved acrylic glass interior reflection (win_tunnel_70s.png: reflective curved floor mirrors rippled water ceiling!)
    let floor_refl = select(smoothstep(0.55, 0.92, raw_n.y) * 0.28, 0.0, is_sec);
    let glass_refl_col = mix(vec3<f32>(0.018, 0.082, 0.125), sky_r * 0.48, 0.52);
    let glass_final = mix(vol_through, glass_refl_col, clamp(fresnel * 0.24 + floor_refl, 0.0, 0.52)) + spec;
    let out_a_base = select(
        clamp(0.42 + fresnel * 0.32, 0.36, 0.80),
        clamp(0.76 + fresnel * 0.18, 0.68, 0.94),
        is_sec,
    );
    let out_a = mix(out_a_base, 0.98, horiz_abyss);
    return vec4<f32>(max(glass_final, vec3<f32>(0.0)), out_a);
}
"#;

const AGX_POST_WGSL: &str = r#"
struct SceneUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    sun_surge: vec4<f32>,
    preset_meta: vec4<f32>,
    absorption: vec4<f32>,
    scatter: vec4<f32>,
    screen_dim: vec4<f32>,
    flux_domain: vec4<f32>,
    land_bounds: vec4<f32>,
    wf_meta: vec4<f32>,
    flux_domain_ext: vec4<f32>,
    flux_flags: vec4<f32>,
    ripple_window: vec4<f32>,
    cam_dry_flags: vec4<f32>,
    color_behind: vec4<f32>,
    overlay: vec4<f32>,
    shore_absorption: vec4<f32>,
    shore_scatter: vec4<f32>,
    shore_behind: vec4<f32>,
};

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var hdr_samp: sampler;
@group(0) @binding(2) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(3) var<uniform> u: SceneUniform;
@group(0) @binding(4) var caustics_tex: texture_2d<f32>;
@group(0) @binding(5) var pbr_samp: sampler;
@group(0) @binding(6) var shadow_tex: texture_depth_2d;
@group(0) @binding(7) var shadow_samp: sampler_comparison;
@group(0) @binding(8) var final_depth_tex: texture_depth_2d;

struct PostOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn lin_z(ndc_z: f32) -> f32 {
    let near_p = 0.15;
    let far_p = 2500.0;
    return (near_p * far_p) / max(far_p - ndc_z * (far_p - near_p), 1e-4);
}

fn post_shadow_at(wp: vec3<f32>) -> f32 {
    let sp = u.light_view_proj * vec4<f32>(wp, 1.0);
    let proj = sp.xyz / max(sp.w, 1e-5);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }
    return textureSampleCompareLevel(shadow_tex, shadow_samp, uv, proj.z - 0.0025);
}

fn reconstruct_world_pos(uv: vec2<f32>, ndc_z: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    let clip = u.inv_view_proj * vec4<f32>(ndc, ndc_z, 1.0);
    return clip.xyz / max(clip.w, 1e-5);
}

// 8-direction multi-radius Screen-Space GTAO (Ground-Truth Ambient Occlusion)
// darkens rock crevices, boulder contacts, and overhangs just like UE5 Lumen/GTAO!
fn compute_ss_gtao(uv: vec2<f32>, dims: vec2<i32>) -> f32 {
    let px = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let z0 = textureLoad(scene_depth_tex, px, 0);
    if (z0 >= 0.9999) {
        return 1.0;
    }
    let d0 = lin_z(z0);
    if (d0 > 220.0) {
        return 1.0;
    }
    let radius_px = clamp(24.0 / max(d0 * 0.08, 0.5), 3.0, 22.0);
    let rot_a = fract(52.9829189 * fract(dot(vec2<f32>(px), vec2<f32>(0.06711056, 0.00583715)))) * 1.5707963;
    let ca = cos(rot_a);
    let sa = sin(rot_a);
    let dirs = array<vec2<f32>, 4>(
        vec2<f32>(ca, sa),
        vec2<f32>(-sa, ca),
        vec2<f32>(-ca, -sa),
        vec2<f32>(sa, -ca),
    );
    var occ = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let dir = dirs[i];
        var max_elev = 0.0;
        for (var s = 1; s <= 2; s = s + 1) {
            let off = vec2<i32>(round(dir * radius_px * (f32(s) * 0.5)));
            let spx = clamp(px + off, vec2<i32>(0), dims - vec2<i32>(1));
            let ds = lin_z(textureLoad(scene_depth_tex, spx, 0));
            let dz = d0 - ds;
            let world_r = max(d0 * (radius_px * f32(s) * 0.5 / f32(dims.y)) * 1.1, 0.08);
            if (dz > 0.04 && dz < world_r * 3.2) {
                let elev = dz / sqrt(dz * dz + world_r * world_r);
                let falloff = 1.0 - smoothstep(world_r * 1.4, world_r * 3.2, dz);
                max_elev = max(max_elev, elev * falloff);
            }
        }
        occ += max_elev;
    }
    let ao = 1.0 - clamp((occ * 0.25) * 0.85, 0.0, 0.58);
    let dist_fade = 1.0 - smoothstep(110.0, 220.0, d0);
    return mix(1.0, ao, dist_fade);
}

fn rain_hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

// Screen-space rain streaks (three parallax layers of short slanted lines) for the stormy oracle maps.
fn rain_streaks(uv: vec2<f32>, dim: vec2<f32>, t: f32) -> f32 {
    var acc = 0.0;
    for (var i = 0; i < 3; i = i + 1) {
        let fi = f32(i);
        let cols = 13.0 + fi * 9.0;
        let p = vec2<f32>((uv.x * dim.x / dim.y + uv.y * (0.16 - fi * 0.05)) * cols + fi * 0.37, uv.y * (5.5 + fi * 3.0) - t * (2.6 + fi));
        let cell = floor(p);
        let f = fract(p);
        let r = rain_hash(cell + vec2<f32>(fi * 17.0, 3.0));
        let r2 = rain_hash(cell.yx + vec2<f32>(5.0, fi * 31.0));
        let w = cols / dim.y;
        let line_m = 1.0 - smoothstep(w * 0.45, w * 1.35, abs(f.x - (0.15 + 0.7 * r2)));
        let len_m = smoothstep(0.0, 0.10, f.y) * (1.0 - smoothstep(0.22 + 0.30 * r2, 0.34 + 0.30 * r2, f.y));
        acc += step(0.80, r) * line_m * len_m * (0.60 - fi * 0.14) * (0.4 + 0.6 * fract(r * 37.0));
    }
    return acc;
}

@vertex
fn vs_post(@builtin(vertex_index) idx: u32) -> PostOut {
    let uv = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u));
    return PostOut(vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0), vec2<f32>(uv.x, 1.0 - uv.y));
}

fn agx_default_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx_tonemap(val: vec3<f32>) -> vec3<f32> {
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let c = max(val, vec3<f32>(1e-6));
    var v = agx_mat * c;
    v = clamp((log2(max(v, vec3<f32>(1e-6))) + 12.47393) / (4.026069 + 12.47393), vec3<f32>(0.0), vec3<f32>(1.0));
    v = agx_default_contrast(v);
    v = max(agx_mat_inv * v, vec3<f32>(0.0));
    // Note: agx_default_contrast ALREADY outputs sRGB-encoded [0, 1]! Do NOT double-gamma with pow(1/2.2)!
    // Finish: mild power toe for shadow depth + 18% vibrance (oracle sky / water saturation).
    v = pow(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.05));
    let luma = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
    v = mix(vec3<f32>(luma), v, 1.18);
    return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn mist_hash3(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
}

fn mist_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let a = mix(mix(mist_hash3(i), mist_hash3(i + vec3<f32>(1.0, 0.0, 0.0)), w.x),
                mix(mist_hash3(i + vec3<f32>(0.0, 1.0, 0.0)), mist_hash3(i + vec3<f32>(1.0, 1.0, 0.0)), w.x), w.y);
    let b = mix(mix(mist_hash3(i + vec3<f32>(0.0, 0.0, 1.0)), mist_hash3(i + vec3<f32>(1.0, 0.0, 1.0)), w.x),
                mix(mist_hash3(i + vec3<f32>(0.0, 1.0, 1.0)), mist_hash3(i + vec3<f32>(1.0, 1.0, 1.0)), w.x), w.y);
    return mix(a, b, w.z);
}

fn rcas_luma(c: vec3<f32>) -> f32 {
    return max(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
}

fn rcas_compress(c: vec3<f32>) -> vec3<f32> {
    return max(c, vec3<f32>(0.0)) / (1.0 + rcas_luma(c));
}

fn rcas_decompress(ck: vec3<f32>) -> vec3<f32> {
    let l = min(rcas_luma(ck), 0.995);
    return max(ck, vec3<f32>(0.0)) / max(1.0 - l, 0.005);
}

// AMD FidelityFX RCAS (Robust Contrast-Adaptive Sharpening) 5-tap cross kernel
// in Karis-compressed HDR space: limit = 0.25 anti-ringing clamp, sharpness = 0.62.
fn ffx_rcas_hdr(p: vec2<i32>, max_p: vec2<i32>) -> array<vec3<f32>, 2> {
    let e_raw = textureLoad(hdr_tex, p, 0).rgb;
    let b_raw = textureLoad(hdr_tex, clamp(p + vec2<i32>(0, 1), vec2<i32>(0), max_p), 0).rgb;
    let h_raw = textureLoad(hdr_tex, clamp(p + vec2<i32>(0, -1), vec2<i32>(0), max_p), 0).rgb;
    let f_raw = textureLoad(hdr_tex, clamp(p + vec2<i32>(1, 0), vec2<i32>(0), max_p), 0).rgb;
    let d_raw = textureLoad(hdr_tex, clamp(p + vec2<i32>(-1, 0), vec2<i32>(0), max_p), 0).rgb;
    let avg4 = (b_raw + h_raw + f_raw + d_raw) * 0.25;

    let b = rcas_compress(b_raw);
    let d = rcas_compress(d_raw);
    let e = rcas_compress(e_raw);
    let f = rcas_compress(f_raw);
    let h = rcas_compress(h_raw);

    let bL = rcas_luma(b);
    let dL = rcas_luma(d);
    let eL = rcas_luma(e);
    let fL = rcas_luma(f);
    let hL = rcas_luma(h);

    let mn4L = min(min(bL, dL), min(fL, hL));
    let mx4L = max(max(bL, dL), max(fL, hL));
    let hit_min = min(mn4L, eL) / max(4.0 * mx4L, 1e-5);
    let hit_max = (1.0 - max(mx4L, eL)) / min(4.0 * mn4L - 4.0, -1e-5);
    let lobe = max(-hit_min, hit_max);
    let rcas_limit = 0.25;
    let rcas_sharpness = 0.62;
    let w = max(-rcas_limit, min(lobe, 0.0)) * rcas_sharpness;
    let out_k = (w * (b + d + f + h) + e) / (4.0 * w + 1.0);
    return array<vec3<f32>, 2>(rcas_decompress(out_k), avg4);
}

@fragment
fn fs_post(in: PostOut) -> @location(0) vec4<f32> {
    let dim_i = vec2<i32>(textureDimensions(hdr_tex, 0));
    let dim = vec2<f32>(dim_i);
    let max_p = max(dim_i - vec2<i32>(1), vec2<i32>(0));
    let p_hdr = clamp(vec2<i32>(in.uv * dim), vec2<i32>(0), max_p);
    let rcas_res = ffx_rcas_hdr(p_hdr, max_p);
    var c = rcas_res[0];
    let avg4 = rcas_res[1];
    // Apply 8-direction Screen-Space GTAO crevice occlusion
    let depth_dims = vec2<i32>(textureDimensions(scene_depth_tex, 0));
    let gtao = compute_ss_gtao(in.uv, depth_dims);
    c *= gtao;

    // ========================================================================
    // UNDERWATER VOLUME: BEER-LAMBERT EXTINCTION + SHADOWED VOLUMETRIC GOD RAYS
    // + WATERLINE MENISCUS (matching Windows UE5 win_tunnel_70s/190s.png!)
    // ========================================================================
    let eye = u.eye_time.xyz;
    let t = u.eye_time.w;
    let water_y = u.preset_meta.w;
    let wave_meniscus = sin(in.uv.x * 14.0 + t * 2.4) * 0.025 + cos(in.uv.x * 29.0 - t * 3.1) * 0.012;
    let local_eye_sub = (water_y + wave_meniscus) - eye.y;
    // Exact UE 5.9 M_FogVolumePostprocess dry-volume cutout: if the camera is INSIDE a dry glass tunnel/dome
    // (cam_dry_flags.x > 0.5) or viewing a cutaway aquarium section (cam_dry_flags.z > 0.5), keep air 100% DRY!
    if (local_eye_sub > -0.12 && u.cam_dry_flags.x < 0.5 && u.cam_dry_flags.z < 0.5) {
        let p_px = clamp(vec2<i32>(in.uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - vec2<i32>(1));
        let z_final = textureLoad(final_depth_tex, p_px, 0);
        let far_p = reconstruct_world_pos(in.uv, 1.0);
        let rd = normalize(far_p - eye);
        let hit_wp = reconstruct_world_pos(in.uv, min(z_final, 0.9999));
        let hit_dist = select(length(hit_wp - eye), 48.0, z_final >= 0.9999);

        // Compute submerged portion of the ray (stops cleanly at the water surface ceiling for Snell's Window!)
        var uw_dist = hit_dist;
        if (rd.y > 0.01 && eye.y < water_y) {
            let t_surf = (water_y - eye.y) / rd.y;
            uw_dist = min(hit_dist, t_surf);
        }
        let sub_mask = smoothstep(-0.08, 0.06, local_eye_sub);

        // 1) Physical Beer-Lambert underwater depth absorption & deep moody ocean teal-blue volume scatter
        //    (matches Windows UE5 win_waterfall_170s.png & win_tunnel_190s.png: deep teal-blue abyss + clear Snell window!)
        let uw_sigma = vec3<f32>(0.34, 0.135, 0.088);
        let uw_up_shorten = mix(1.0, 0.45, smoothstep(0.14, 0.55, rd.y));
        let trans = exp(-uw_sigma * (clamp(uw_dist, 0.0, 55.0) * uw_up_shorten));
        let sun_dir = normalize(u.sun_surge.xyz);
        let fwd_phase = 0.28 + 0.72 * pow(max(dot(rd, sun_dir), 0.0), 4.0);
        let uw_scatter = mix(vec3<f32>(0.002, 0.018, 0.034), vec3<f32>(0.008, 0.052, 0.084), clamp(0.40 + 0.60 * rd.y, 0.0, 1.0)) * fwd_phase;
        let abyss_fade = smoothstep(9.0, 21.0, uw_dist) * (1.0 - smoothstep(0.06, 0.30, rd.y));
        let uw_absorbed = mix(c * trans + uw_scatter * (vec3<f32>(1.0) - trans), uw_scatter * 0.85, abyss_fade);

        // 2) 14-step smooth noise-free volumetric underwater sun god-ray shafts (ZERO salt-and-pepper grain!)
        let march_max = min(uw_dist, 24.0);
        let step_len = march_max / 14.0;
        var god_rays = 0.0;
        for (var i = 0; i < 14; i = i + 1) {
            let d = (f32(i) + 0.5) * step_len + 0.30;
            if (d >= march_max) { break; }
            let pm = eye + rd * d;
            if (pm.y > water_y) { break; }
            let depth_below = max(water_y - pm.y, 0.0);
            let surf_xz = pm.xz + sun_dir.xz * (depth_below / max(sun_dir.y, 0.22));
            let c1 = textureSampleLevel(caustics_tex, pbr_samp, surf_xz * 0.13 + vec2<f32>(t * 0.04, -t * 0.03), 0.0).r;
            let c2 = textureSampleLevel(caustics_tex, pbr_samp, surf_xz * 0.21 + vec2<f32>(-t * 0.03, t * 0.05), 0.0).r;
            let beam = pow(clamp((c1 * 0.65 + c2 * 0.55) * 1.55, 0.0, 2.0), 2.1);
            let lit = post_shadow_at(pm);
            let atten = exp(-0.12 * depth_below) * exp(-0.055 * d);
            god_rays += (0.10 + 1.85 * beam) * lit * atten * step_len;
        }
        let hg = 0.32 + 1.85 * pow(max(dot(rd, sun_dir), 0.0), 3.4);
        let ray_col = vec3<f32>(0.34, 0.86, 0.92) * god_rays * hg * 0.14;

        c = mix(c, uw_absorbed + ray_col, sub_mask);

        // 3) Refractive waterline meniscus shimmer ribbon when straddling the surface
        let meniscus_band = exp(-pow(local_eye_sub * 26.0, 2.0));
        c = mix(c, c * vec3<f32>(0.75, 0.95, 1.05) + vec3<f32>(0.18, 0.32, 0.36), meniscus_band * 0.55);
    }

    // Sunlit Volumetric Gorge Mist around Waterfall Plunge Pool (shadow-modulated!)
    let preset_id_p = u32(u.preset_meta.x + 0.5);
    if (preset_id_p == 0u && local_eye_sub <= -0.05) {
        let p_px = clamp(vec2<i32>(in.uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - vec2<i32>(1));
        let z_f = textureLoad(final_depth_tex, p_px, 0);
        let far_p = reconstruct_world_pos(in.uv, 1.0);
        let rd = normalize(far_p - eye);
        let hit_wp = reconstruct_world_pos(in.uv, min(z_f, 0.9999));
        let hit_d = select(length(hit_wp - eye), 140.0, z_f >= 0.9999);
        // Plunge mist: a low spray bank hugging the pool under the falls. Density falls off exponentially with
        // height, is broken up by two octaves of rising value noise, and is lit with a forward-scattering
        // Henyey-Greenstein lobe so it glows when backlit instead of reading as a flat grey haze.
        let plunge_c = u.wf_meta.xyz + vec3<f32>(0.0, 0.0, -2.0);
        let sun_dir_m = normalize(u.sun_surge.xyz);
        let cos_m = dot(rd, sun_dir_m);
        let g_m = 0.62;
        let hg_m = (1.0 - g_m * g_m) / pow(1.0 + g_m * g_m - 2.0 * g_m * cos_m, 1.5);
        let phase_m = 0.55 + 0.45 * hg_m;
        let dither_m = fract(sin(dot(in.uv * dim, vec2<f32>(12.9898, 78.233))) * 43758.5453);
        let t_near = max(length(plunge_c - eye) - 22.0, 2.0);
        let t_far = min(hit_d, t_near + 40.0);
        if (t_far > t_near) {
            let step_m = (t_far - t_near) / 12.0;
            let t_m = u.eye_time.w;
            var mist_acc = vec3<f32>(0.0);
            var mist_op = 0.0;
            for (var i = 0; i < 12; i = i + 1) {
                let dm = t_near + (f32(i) + dither_m) * step_m;
                let pm = eye + rd * dm;
                let h_m = pm.y - u.preset_meta.w;
                // Oracle (FluxWaterfallMap front shot): only light spray at the impact line; the white plunge pool
                // and the lower rocks stay visible. Footprint, scale height and optical depth below are eyeballed
                // guesses against that capture (UE has no fog volume here, the look is NS_FluxSplashArea sprites).
                let rel = (pm.xz - plunge_c.xz) / vec2<f32>(11.0, 4.5);
                let foot = exp(-dot(rel, rel) * 1.6);
                let dens0 = foot * exp(-max(h_m, 0.0) / 1.3) * smoothstep(-0.6, 0.5, h_m);
                if (dens0 > 0.01) {
                    let q = pm * 0.33 + vec3<f32>(0.0, -t_m * 0.22, t_m * 0.07);
                    let n_m = mist_noise3(q) * 0.65 + mist_noise3(q * 2.7 + vec3<f32>(7.1, -t_m * 0.3, 3.3)) * 0.35;
                    let dens = dens0 * smoothstep(0.28, 0.80, n_m + dens0 * 0.35);
                    let lit_m = post_shadow_at(pm);
                    let m_col = vec3<f32>(0.30, 0.38, 0.50) + vec3<f32>(1.10, 1.06, 0.98) * (phase_m * lit_m);
                    let w_m = min(dens * step_m * 0.020, 1.0) * (1.0 - mist_op);
                    mist_acc += m_col * w_m;
                    mist_op = mist_op + w_m;
                }
            }
            // Cap (guess): thin veil, never an opaque bank. Scale the in-scatter with the cap so colour stays matched.
            let mist_cap = min(mist_op, 0.16);
            mist_acc = mist_acc * (mist_cap / max(mist_op, 1e-4));
            mist_op = mist_cap;
            c = c * (1.0 - mist_op) + mist_acc;
        }
    }

    // Per-map oracle weather (cam_dry_flags.w): storm exposure, distance fog and rain for Ocean / Beach / River.
    let look_p = u32(u.cam_dry_flags.w + 0.5);
    if ((look_p == 1u || look_p == 3u || look_p == 4u) && local_eye_sub <= -0.05) {
        let w_px = clamp(vec2<i32>(in.uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - vec2<i32>(1));
        let w_z = textureLoad(final_depth_tex, w_px, 0);
        let w_hit = reconstruct_world_pos(in.uv, min(w_z, 0.9999));
        let w_dist = length(w_hit - eye);
        var w_grade = vec3<f32>(1.0);
        var w_fog_col = vec3<f32>(0.0);
        var w_fog_k = 0.0;
        var w_rain = 0.20;
        if (look_p == 1u) { w_grade = vec3<f32>(0.80, 0.84, 0.92); w_fog_col = vec3<f32>(0.10, 0.17, 0.36); w_fog_k = 0.0016; w_rain = 0.20; }
        if (look_p == 3u) { w_grade = vec3<f32>(0.40, 0.45, 0.56); w_fog_col = vec3<f32>(0.070, 0.095, 0.155); w_fog_k = 0.017; w_rain = 0.16; }
        if (w_z < 0.9999) {
            c = mix(w_fog_col, c * w_grade, exp(-w_fog_k * w_dist));
        }
        c += vec3<f32>(0.62, 0.68, 0.76) * rain_streaks(in.uv, dim, t) * w_rain;
    }

    // Subtle highlight bloom
    c += max(avg4 - vec3<f32>(1.35), vec3<f32>(0.0)) * 0.07;
    return vec4<f32>(agx_tonemap(c * 1.15), 1.0);
}
"#;

// ============================================================================
// 4. Geometry Builders (Terrain, Water, Multi-Layer Volumetric Waterfall)
// ============================================================================

fn build_rect_grid(
    x0: f32,
    x1: f32,
    z0: f32,
    z1: f32,
    nx: u32,
    nz: u32,
    skirt: f32,
) -> (Vec<GridVert>, Vec<u32>) {
    let mut verts = Vec::with_capacity(((nx + 1) * (nz + 1)) as usize);
    let mut indices = Vec::with_capacity((nx * nz * 6) as usize);
    let stride = nx + 1;
    for gz in 0..=nz {
        let z = z0 + (gz as f32 / nz as f32) * (z1 - z0);
        for gx in 0..=nx {
            let x = x0 + (gx as f32 / nx as f32) * (x1 - x0);
            verts.push(GridVert {
                xz_meta: [x, z, skirt, 0.0],
            });
        }
    }
    for gz in 0..nz {
        for gx in 0..nx {
            let i0 = gz * stride + gx;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    (verts, indices)
}

/// High-resolution ocean skirt grid outside `[dom_x0, dom_x1] x [dom_z0, dom_z1]`:
/// concentrates triangles smoothly near the SWE domain boundary (~1-2 m spacing) while
/// reaching outer `land_bounds` / horizon, omitting interior quads with a 1.0 m safety
/// overlap so `fs_water` clips cleanly at `raw_xz` with zero gap or double-blending.
fn build_ocean_skirt_grid(
    x0: f32,
    x1: f32,
    z0: f32,
    z1: f32,
    dom_x0: f32,
    dom_x1: f32,
    dom_z0: f32,
    dom_z1: f32,
    nx: u32,
    nz: u32,
) -> (Vec<GridVert>, Vec<u32>) {
    let build_skirt_axis = |a0: f32, a1: f32, da0: f32, da1: f32, n: u32| -> (Vec<f32>, u32, u32) {
        let hole0 = (da0 + 1.5).min((da0 + da1) * 0.5);
        let hole1 = (da1 - 1.5).max((da0 + da1) * 0.5);
        let n_mid = (n / 3).max(48);
        let side_n = ((n.saturating_sub(n_mid)) / 2).max(32);
        let mut pts = Vec::with_capacity((side_n * 2 + n_mid + 1) as usize);
        let stretch = |s: f32| 0.04 * s + 0.96 * s.powf(3.4);
        for i in 0..side_n {
            let s = 1.0 - (i as f32 / side_n as f32);
            pts.push(hole0 - stretch(s) * (hole0 - a0));
        }
        for i in 0..=n_mid {
            pts.push(hole0 + (i as f32 / n_mid as f32) * (hole1 - hole0));
        }
        for i in 1..=side_n {
            let s = i as f32 / side_n as f32;
            pts.push(hole1 + stretch(s) * (a1 - hole1));
        }
        (pts, side_n, side_n + n_mid)
    };
    let (xs, ix_h0, ix_h1) = build_skirt_axis(x0, x1, dom_x0, dom_x1, nx);
    let (zs, iz_h0, iz_h1) = build_skirt_axis(z0, z1, dom_z0, dom_z1, nz);
    let mx = (xs.len() - 1) as u32;
    let mz = (zs.len() - 1) as u32;
    let stride = mx + 1;
    let mut verts = Vec::with_capacity(xs.len() * zs.len());
    let mut indices = Vec::with_capacity((mx * mz * 6) as usize);
    for &z in &zs {
        for &x in &xs {
            verts.push(GridVert {
                xz_meta: [x, z, 1.0, 0.0],
            });
        }
    }
    for gz in 0..mz {
        for gx in 0..mx {
            if gx >= ix_h0 && gx < ix_h1 && gz >= iz_h0 && gz < iz_h1 {
                continue;
            }
            let i0 = gz * stride + gx;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    (verts, indices)
}

fn build_preset_water_grid(
    preset: Preset,
    u_along_neg_z: bool,
    dom_x0: f32,
    dom_z0: f32,
    dom_size: f32,
    land_bounds: [f32; 4],
) -> (Vec<GridVert>, Vec<u32>) {
    let (mut w_verts, mut w_idx) = if preset == Preset::Waterfall && u_along_neg_z {
        build_waterfall_adaptive_grid()
    } else if preset == Preset::Section {
        build_rect_grid(-12.60, 12.60, -12.60, 12.60, 192, 192, 0.0)
    } else {
        let wn = if matches!(preset, Preset::Coastline | Preset::Beach) {
            448
        } else {
            256
        };
        build_rect_grid(
            dom_x0,
            dom_x0 + dom_size,
            dom_z0,
            dom_z0 + dom_size,
            wn,
            wn,
            0.0,
        )
    };
    if preset.uses_ocean_ifft() {
        let sk_n = if matches!(preset, Preset::Ocean | Preset::Island) {
            224
        } else {
            192
        };
        let (sk_v, sk_i) = build_ocean_skirt_grid(
            land_bounds[0].min(dom_x0 - 260.0),
            land_bounds[1].max(dom_x0 + dom_size + 260.0),
            land_bounds[2].min(dom_z0 - 260.0),
            land_bounds[3].max(dom_z0 + dom_size + 260.0),
            dom_x0,
            dom_x0 + dom_size,
            dom_z0,
            dom_z0 + dom_size,
            sk_n,
            sk_n,
        );
        let base = w_verts.len() as u32;
        w_verts.extend(sk_v);
        w_idx.extend(sk_i.into_iter().map(|i| i + base));
    }
    (w_verts, w_idx)
}

/// Cliff-concentrated adaptive `BP_FluxSurface` grid for `FluxWaterfallMap`:
/// places ~0.18 m vertex spacing across the 5 waterfall chutes, 3 basalt spires,
/// curved cliff lip, and plunge impact (`x ∈ [-70, +2]`, `z ∈ [-16, +42]`) while
/// transitioning seamlessly to coarser outer river & plunge-lake rings.
fn build_waterfall_adaptive_grid() -> (Vec<GridVert>, Vec<u32>) {
    let build_axis = |segments: &[(f32, f32, u32)]| -> Vec<f32> {
        let mut pts = Vec::new();
        for (si, &(a, b, steps)) in segments.iter().enumerate() {
            let start = if si == 0 { 0 } else { 1 };
            for i in start..=steps {
                pts.push(a + (i as f32 / steps as f32) * (b - a));
            }
        }
        pts
    };
    let xs = build_axis(&[(-92.0, -70.0, 20), (-70.0, 2.0, 240), (2.0, 14.0, 16)]);
    let zs = build_axis(&[(-95.0, -16.0, 48), (-16.0, 42.0, 240), (42.0, 290.0, 64)]);
    let nx = (xs.len() - 1) as u32;
    let nz = (zs.len() - 1) as u32;
    let stride = nx + 1;
    let mut verts = Vec::with_capacity(xs.len() * zs.len());
    let mut indices = Vec::with_capacity((nx * nz * 6) as usize);
    for &z in &zs {
        for &x in &xs {
            verts.push(GridVert {
                xz_meta: [x, z, 0.0, 0.0],
            });
        }
    }
    for gz in 0..nz {
        for gx in 0..nx {
            let i0 = gz * stride + gx;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    (verts, indices)
}

// ============================================================================
// 4B. Extracted Glass Tunnel/Sphere/Aquarium + Inverse-SDF Volumes +
//     Analytical 6-DOF Buoyancy + Swimming Fish Schools + Avatar Mesh
// ============================================================================

struct ExtractedGlassScene {
    frame_mesh: Option<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>)>,
    glass_verts: Vec<GlassVert>,
    glass_idx: Vec<u32>,
    inverse_prims: Vec<FluxInverseVolumePrimitive>,
}

/// Extract curved Hermite-spline underwater glass tunnels (`463` ribs + `464` curved acrylic),
/// viewing domes (`458`), and cutaway aquarium sections (`454`) + exact `FluxInverseVolumePrimitive`s
/// + exact spline-centerline camera pose!
fn extract_glass_and_inverse_volumes(
    cache: &mut SceneCache,
    map_idx: usize,
    preset: Preset,
    water_y: f32,
) -> ExtractedGlassScene {
    let mut frame_pos: Vec<[f32; 3]> = Vec::new();
    let mut frame_nrm: Vec<[f32; 3]> = Vec::new();
    let mut frame_uv: Vec<[f32; 2]> = Vec::new();
    let mut frame_idx: Vec<u32> = Vec::new();
    let mut glass_verts: Vec<GlassVert> = Vec::new();
    let mut glass_idx: Vec<u32> = Vec::new();
    let mut inverse_prims: Vec<FluxInverseVolumePrimitive> = Vec::new();
    let mut seen_spline_glass: HashSet<([i32; 3], [i32; 3])> = HashSet::new();
    let mut seen_spline_frame: HashSet<([i32; 3], [i32; 3])> = HashSet::new();
    let _ = water_y;

    // Snapshot glass/spline part metadata to avoid borrowing cache.world while calling cache.exact_mesh
    struct GlassTask {
        actor_class: String,
        mesh_id: u32,
        mat: Mat4,
        spline: Option<([f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3])>,
    }
    let mut tasks = Vec::new();
    for act in &cache.world.maps[map_idx].actors {
        for part in &act.parts {
            if part.hidden {
                continue;
            }
            let Some(mid) = part.mesh_id else { continue };
            // Skip raw 456 (sm_fludsectionmesh_512x512 un-displaced curtain); FluxSectionMap uses clean 4-wall cutaway glass!
            if !matches!(mid, 454 | 458 | 463 | 464) {
                continue;
            }
            let Some(tr) = &part.transform else { continue };
            let mat = Mat4::from_cols_array(&tr.matrix_fp);
            let sp = part.spline.as_ref().map(|s| {
                (
                    s.start_pos_m,
                    s.start_tangent_m,
                    s.end_pos_m,
                    s.end_tangent_m,
                    s.spline_up_dir_fp,
                )
            });
            tasks.push(GlassTask {
                actor_class: act.class.clone(),
                mesh_id: mid,
                mat,
                spline: sp,
            });
        }
    }

    let q_key = |v: [f32; 3]| -> [i32; 3] {
        [
            (v[0] * 100.0).round() as i32,
            (v[1] * 100.0).round() as i32,
            (v[2] * 100.0).round() as i32,
        ]
    };

    for t in &tasks {
        if let Some((sp0, sm0, sp1, sm1, sup)) = t.spline {
            let key = (q_key(sp0), q_key(sp1));
            let sp = SplineJson {
                start_pos_m: sp0,
                start_tangent_m: sm0,
                end_pos_m: sp1,
                end_tangent_m: sm1,
                spline_up_dir_fp: sup,
            };
            if t.mesh_id == 463 && seen_spline_frame.insert(key) {
                if let Some(base) = cache.exact_mesh(463) {
                    deform_spline_mesh_into(
                        &base,
                        t.mat,
                        &sp,
                        &mut frame_pos,
                        &mut frame_nrm,
                        &mut frame_uv,
                        &mut frame_idx,
                    );
                }
            } else if t.mesh_id == 464 && seen_spline_glass.insert(key) {
                if let Some(base) = cache.exact_mesh(464) {
                    let mut gp = Vec::new();
                    let mut gn = Vec::new();
                    let mut gu = Vec::new();
                    let mut gi = Vec::new();
                    deform_spline_mesh_into(&base, t.mat, &sp, &mut gp, &mut gn, &mut gu, &mut gi);
                    let vb = glass_verts.len() as u32;
                    for i in 0..gp.len() {
                        glass_verts.push(GlassVert {
                            pos: gp[i],
                            _p0: 0.0,
                            normal: gn[i],
                            kind: 0.0,
                        });
                    }
                    glass_idx.extend(gi.into_iter().map(|ix| vb + ix));
                }
                // Subdivide spline curve into 4 tight dry capsule volumes matching tunnel arch (radius ~2.85m)
                for s in 0..4 {
                    let t0 = s as f32 * 0.25;
                    let t1 = (s + 1) as f32 * 0.25;
                    let (p0, _, _, u0) = eval_hermite_frame(t.mat, &sp, t0);
                    let (p1, _, _, u1) = eval_hermite_frame(t.mat, &sp, t1);
                    inverse_prims.push(FluxInverseVolumePrimitive::capsule_tunnel(
                        (p0 + u0 * 2.10).to_array(),
                        (p1 + u1 * 2.10).to_array(),
                        2.60,
                        0.12,
                    ));
                }
            }
        } else if is_glass_mesh(t.mesh_id) {
            let (scale, _, tr) = t.mat.to_scale_rotation_translation();
            if tr.length() > 2_000.0 {
                continue;
            }
            if t.mesh_id == 458 {
                let r = (scale.x.abs().max(scale.y.abs()).max(scale.z.abs()) * 0.5).max(1.5);
                inverse_prims.push(FluxInverseVolumePrimitive::glass_sphere(
                    tr.to_array(),
                    r,
                    0.12,
                ));
            } else if t.mesh_id == 454 {
                inverse_prims.push(FluxInverseVolumePrimitive::glass_box(
                    tr.to_array(),
                    [
                        scale.x.abs() * 0.5,
                        scale.y.abs() * 0.5,
                        scale.z.abs() * 0.5,
                    ],
                    0.12,
                ));
            }
            if let Some(base) = cache.exact_mesh(t.mesh_id) {
                let kind = if t.actor_class.contains("Section") {
                    1.0
                } else {
                    0.0
                };
                let vb = glass_verts.len() as u32;
                for i in 0..base.positions.len() {
                    let wp = t.mat.transform_point3(Vec3::from_array(base.positions[i]));
                    let wn = t
                        .mat
                        .transform_vector3(Vec3::from_array(base.normals[i]))
                        .normalize_or(Vec3::Y);
                    glass_verts.push(GlassVert {
                        pos: wp.to_array(),
                        _p0: 0.0,
                        normal: wn.to_array(),
                        kind,
                    });
                }
                glass_idx.extend(base.indices.iter().map(|&ix| vb + ix));
            }
        }
    }

    // For FluxSectionMap, build crisp 4-wall cutaway aquarium glass panes + dark steel corner/base frame!
    if preset == Preset::Section {
        let half = 12.65_f32;
        let y0 = 0.0_f32;
        let y1 = 5.95_f32;
        let walls = [
            (
                [-half, y0, half],
                [half, y0, half],
                [half, y1, half],
                [-half, y1, half],
                [0.0, 0.0, 1.0],
            ),
            (
                [half, y0, -half],
                [-half, y0, -half],
                [-half, y1, -half],
                [half, y1, -half],
                [0.0, 0.0, -1.0],
            ),
            (
                [-half, y0, -half],
                [-half, y0, half],
                [-half, y1, half],
                [-half, y1, -half],
                [-1.0, 0.0, 0.0],
            ),
            (
                [half, y0, half],
                [half, y0, -half],
                [half, y1, -half],
                [half, y1, half],
                [1.0, 0.0, 0.0],
            ),
        ];
        for (p0, p1, p2, p3, n) in walls {
            let vb = glass_verts.len() as u32;
            for p in [p0, p1, p2, p3] {
                glass_verts.push(GlassVert {
                    pos: p,
                    _p0: 0.0,
                    normal: n,
                    kind: 1.0,
                });
            }
            glass_idx.extend_from_slice(&[vb, vb + 1, vb + 2, vb, vb + 2, vb + 3]);
        }
        // Thin architectural brushed-steel corner posts + bottom sill rim
        let mut push_box = |mn: [f32; 3], mx: [f32; 3]| {
            let faces = [
                (
                    [mn[0], mn[1], mx[2]],
                    [mx[0], mn[1], mx[2]],
                    [mx[0], mx[1], mx[2]],
                    [mn[0], mx[1], mx[2]],
                    [0.0, 0.0, 1.0],
                ),
                (
                    [mx[0], mn[1], mn[2]],
                    [mn[0], mn[1], mn[2]],
                    [mn[0], mx[1], mn[2]],
                    [mx[0], mx[1], mn[2]],
                    [0.0, 0.0, -1.0],
                ),
                (
                    [mn[0], mn[1], mn[2]],
                    [mn[0], mn[1], mx[2]],
                    [mn[0], mx[1], mx[2]],
                    [mn[0], mx[1], mn[2]],
                    [-1.0, 0.0, 0.0],
                ),
                (
                    [mx[0], mn[1], mx[2]],
                    [mx[0], mn[1], mn[2]],
                    [mx[0], mx[1], mn[2]],
                    [mx[0], mx[1], mx[2]],
                    [1.0, 0.0, 0.0],
                ),
                (
                    [mn[0], mx[1], mx[2]],
                    [mx[0], mx[1], mx[2]],
                    [mx[0], mx[1], mn[2]],
                    [mn[0], mx[1], mn[2]],
                    [0.0, 1.0, 0.0],
                ),
            ];
            for (a, b, c, d, n) in faces {
                let vb = frame_pos.len() as u32;
                for (p, uv) in [
                    (a, [0.0, 0.0]),
                    (b, [1.0, 0.0]),
                    (c, [1.0, 1.0]),
                    (d, [0.0, 1.0]),
                ] {
                    frame_pos.push(p);
                    frame_nrm.push(n);
                    frame_uv.push(uv);
                }
                frame_idx.extend_from_slice(&[vb, vb + 1, vb + 2, vb, vb + 2, vb + 3]);
            }
        };
        let post = 0.14;
        for &(sx, sz) in &[(-half, -half), (half, -half), (-half, half), (half, half)] {
            push_box(
                [sx - post, y0 - 0.15, sz - post],
                [sx + post, y1 + 0.05, sz + post],
            );
        }
        push_box(
            [-half - post, y0 - 0.20, half - post],
            [half + post, y0 + 0.12, half + post],
        );
        push_box(
            [-half - post, y0 - 0.20, -half - post],
            [half + post, y0 + 0.12, -half + post],
        );
        push_box(
            [-half - post, y0 - 0.20, -half - post],
            [-half + post, y0 + 0.12, half + post],
        );
        push_box(
            [half - post, y0 - 0.20, -half - post],
            [half + post, y0 + 0.12, half + post],
        );
    }

    let frame_mesh = if !frame_idx.is_empty() {
        Some((frame_pos, frame_nrm, frame_uv, frame_idx))
    } else {
        None
    };
    ExtractedGlassScene {
        frame_mesh,
        glass_verts,
        glass_idx,
        inverse_prims,
    }
}

/// Clean procedural riverbed / basin floor height for maps without a UE5 Landscape actor.
fn procedural_basin_floor(preset: Preset, x: f32, z: f32, water_y: f32) -> f32 {
    match preset {
        Preset::RiverDynamic => {
            // BP_FluxSimulation / BP_FluxSurface volume of the UE map (51.2 x 102.4 m at (-37.6, 25.3); wall top ~5 m, read off the oracle):
            // the oracle shows it as a dark box wall that bounds the water; nothing is simulated outside it.
            if !(-63.2..=-12.0).contains(&x) || !(-25.9..=76.5).contains(&z) {
                return 5.0;
            }
            let cx_ch = -31.5 + 5.0 * ((z + 6.0) * 0.055).sin();
            let bank = smoothstep(16.0, 32.0, (x - cx_ch).abs());
            -2.5 - (z + 25.0) * 0.022 + bank * 1.4
        }
        Preset::RiverStatic => {
            let cx_ch = -37.2 + 4.5 * ((z - 12.0) * 0.05).sin();
            let bank = smoothstep(14.0, 26.0, (x - cx_ch).abs());
            (water_y - 2.4) - (z + 10.0) * 0.025 + bank * 2.2
        }
        Preset::Ocean => water_y - 18.0,
        Preset::Section => 0.0,
        Preset::Buoyancy => {
            // 4 parallel buoyancy test channels at x = 7.1, 18.0, 28.7, 40.4
            let in_z = z >= -5.2 && z <= 21.8;
            let in_pool = [7.07_f32, 18.0, 28.7, 40.41]
                .iter()
                .any(|&cx| (x - cx).abs() < 4.3);
            if in_z && in_pool {
                0.20
            } else {
                water_y + 0.55
            }
        }
        Preset::InverseTube => -10.71,
        _ => water_y - 3.5,
    }
}

/// Canonical Manny Mannequin placement & pose for iconic Windows FluidFlux 3.0 oracle shots!
fn preset_manny_placement(
    preset: Preset,
    terrain: Option<&FplHeightfield>,
    water_y: f32,
) -> Option<(MannyPose, Mat4, Option<[f32; 2]>)> {
    let (pose, pos, yaw, wake_xz) = match preset {
        // Wading waist-deep in the plunge pool facing the waterfall (1:1 win_waterfall_140s / 110s framing!)
        Preset::Waterfall => (
            MannyPose::Wading,
            Vec3::new(-35.80, water_y - 1.02, 70.6),
            std::f32::consts::PI,
            Some([-35.80_f32, 70.6_f32]),
        ),
        // Sprinting along the sunlit mossy basalt rock ledge next to the churning rapids (win_waterfall_15s!)
        Preset::RiverDynamic => {
            let x = -38.2_f32;
            let z = -8.6_f32;
            let ty = terrain
                .map_or(water_y + 1.25, |hf| hf.sample_clamped(x, z))
                .max(water_y + 0.65);
            (MannyPose::Running, Vec3::new(x, ty, z), 0.92_f32, None)
        }
        // Walking calmly on the clean curved glass floor inside the dry underwater tunnel (win_tunnel_70s!)
        Preset::Island => (
            MannyPose::TunnelWalk,
            Vec3::new(16.25, -7.10, 2.15),
            0.25_f32,
            None,
        ),
        // Standing on the sunlit caustic seafloor looking up toward Snell's window (win_tunnel_190s!)
        Preset::Underwater => {
            let x = 2.9_f32;
            let z = 31.5_f32;
            let ty = terrain
                .map_or(water_y - 2.65, |hf| hf.sample_clamped(x, z))
                .min(water_y - 2.05);
            (
                MannyPose::UnderwaterStand,
                Vec3::new(x, ty, z),
                2.48_f32,
                None,
            )
        }
        _ => return None,
    };
    let mat = Mat4::from_rotation_translation(bevy_math::Quat::from_rotation_y(yaw), pos);
    Some((pose, mat, wake_xz))
}

/// Map world `(x, z)` into exact `FluidFluxExactGpu` normalized `(u, v)` coordinates.
fn world_xz_to_flux_uv(
    flux: &FluxDomainSetup,
    dom_x0: f32,
    dom_z0: f32,
    dom_size: f32,
    x: f32,
    z: f32,
) -> Option<[f32; 2]> {
    let (u, v) = if flux.u_along_neg_z {
        (
            0.5 - (z - flux.center_xz[1]) / flux.size_xz[1].max(1.0),
            0.5 + (x - flux.center_xz[0]) / flux.size_xz[0].max(1.0),
        )
    } else {
        (
            (x - dom_x0) / dom_size.max(1.0),
            (z - dom_z0) / dom_size.max(1.0),
        )
    };
    if (0.01..=0.99).contains(&u) && (0.01..=0.99).contains(&v) {
        Some([u, v])
    } else {
        None
    }
}

/// Exact CPU mirror of WGSL `sample_ifft_disp(xz)` for coupling boat/crate buoyancy to live IFFT ocean swells.
fn sample_ifft_disp_cpu(rb: &IfftOceanReadback, x: f32, z: f32) -> [f32; 3] {
    let n = rb.grid_size as usize;
    if n < 2 {
        return [0.0; 3];
    }
    let nf = n as f32;
    let sample_c = |cascade: usize, period_m: f32| -> [f32; 3] {
        let slice = rb.cascade_displacement(cascade);
        let u = (x / period_m).rem_euclid(1.0);
        let v = (z / period_m).rem_euclid(1.0);
        let fx = u * nf - 0.5;
        let fz = v * nf - 0.5;
        let ix0 = (fx.floor() as isize).rem_euclid(n as isize) as usize;
        let iz0 = (fz.floor() as isize).rem_euclid(n as isize) as usize;
        let ix1 = (ix0 + 1) % n;
        let iz1 = (iz0 + 1) % n;
        let tx = fx - fx.floor();
        let tz = fz - fz.floor();
        let a = slice[iz0 * n + ix0];
        let b = slice[iz0 * n + ix1];
        let c = slice[iz1 * n + ix0];
        let d = slice[iz1 * n + ix1];
        let mut out = [0.0_f32; 3];
        for k in 0..3 {
            let ab = a[k] * (1.0 - tx) + b[k] * tx;
            let cd = c[k] * (1.0 - tx) + d[k] * tx;
            out[k] = ab * (1.0 - tz) + cd * tz;
        }
        out
    };
    let d0 = sample_c(0, 250.0);
    let d1 = sample_c(1, 67.0);
    let d2 = sample_c(2, 17.0);
    [
        d0[0] + d1[0] * 0.85 + d2[0] * 0.55,
        d0[1] + d1[1] * 0.85 + d2[1] * 0.55,
        d0[2] + d1[2] * 0.85 + d2[2] * 0.55,
    ]
}

/// Live physical wave height + current velocity sampler feeding `FloatingRigidBody::step_with_sampler`.
fn sample_water_for_buoyancy(
    preset: Preset,
    water_y: f32,
    t: f32,
    x: f32,
    z: f32,
) -> (f32, [f32; 2]) {
    let amp = match preset {
        Preset::Ocean => 0.42,
        Preset::Coastline | Preset::Island => 0.26,
        Preset::Buoyancy => 0.22,
        Preset::Section => 0.14,
        Preset::RiverDynamic | Preset::RiverStatic => 0.10,
        _ => 0.16,
    };
    let h = water_y
        + amp * (x * 0.24 - t * 1.45).sin() * (z * 0.14 + t * 0.60).cos()
        + (amp * 0.44) * (z * 0.42 + x * 0.18 - t * 2.30).sin();
    let vel = match preset {
        Preset::RiverDynamic | Preset::RiverStatic => [0.15, 2.2],
        Preset::Buoyancy => [0.0, 0.85],
        Preset::Ocean => [0.35, -0.45],
        _ => [0.12, 0.15],
    };
    (h, vel)
}

/// Generate animated swimming fish school transforms (`SM_Fish_01`, mesh_id = 52) orbiting in clear coves/pools/tunnels,
/// strictly outside dry glass tunnel/dome volumes (`eval_inverse_sdf_cpu > 1.3 m`).
fn build_fish_school_transforms(
    preset: Preset,
    water_y: f32,
    t: f32,
    inverse_prims: &[FluxInverseVolumePrimitive],
) -> Vec<Mat4> {
    let (center, count, rad_x, rad_z, depth_min, depth_max) = match preset {
        Preset::Underwater => (
            Vec3::new(3.5, water_y, 25.5),
            26usize,
            6.5_f32,
            4.5_f32,
            0.45_f32,
            2.2_f32,
        ),
        Preset::Beach => (Vec3::new(2.0, water_y, 29.0), 18usize, 6.0, 4.0, 0.35, 1.4),
        Preset::Waterfall => (
            Vec3::new(-37.0, water_y, 48.0),
            14usize,
            5.5,
            4.5,
            0.40,
            1.6,
        ),
        Preset::Island => (Vec3::new(15.5, water_y, 2.0), 34usize, 13.0, 13.0, 1.5, 5.2),
        Preset::Section => (Vec3::new(0.0, water_y, 0.0), 18usize, 7.5, 7.5, 0.7, 3.2),
        Preset::InverseTube => (
            Vec3::new(10.0, water_y, 24.0),
            34usize,
            14.5,
            14.5,
            0.8,
            4.4,
        ),
        _ => return Vec::new(),
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let fi = i as f32;
        let orbit_speed = 0.28 + 0.08 * (fi * 1.7).sin();
        let angle = fi * 0.6283 + t * orbit_speed;
        let r_scale = 0.42 + 0.58 * ((fi * 2.31).sin() * 0.5 + 0.5);
        let rx = rad_x * r_scale;
        let rz = rad_z * r_scale;
        let x = center.x + angle.cos() * rx;
        let z = center.z + angle.sin() * rz;
        let depth = depth_min + (depth_max - depth_min) * ((fi * 1.37 + t * 0.4).sin() * 0.5 + 0.5);
        let y = water_y - depth;
        if !inverse_prims.is_empty() && eval_inverse_sdf_cpu([x, y, z], inverse_prims) < 1.35 {
            continue;
        }
        let vx = -angle.sin() * rx;
        let vz = angle.cos() * rz;
        let yaw = vx.atan2(vz);
        let scale = 0.85 + 0.45 * ((fi * 3.13).cos() * 0.5 + 0.5);
        let m = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            bevy_math::Quat::from_rotation_y(yaw),
            Vec3::new(x, y, z),
        );
        out.push(m);
    }
    out
}

/// Generate swaying underwater kelp/sea-plant placements (`SM_Plant`, mesh_id = 115) anchored on the sandy floor.
fn build_underwater_kelp_transforms(
    preset: Preset,
    terrain: Option<&FplHeightfield>,
    water_y: f32,
) -> Vec<Mat4> {
    if !matches!(preset, Preset::Underwater | Preset::Beach) {
        return Vec::new();
    }
    let seeds = [
        (-1.2_f32, 27.5_f32),
        (1.8, 26.2),
        (4.6, 25.0),
        (7.2, 23.8),
        (-3.5, 25.0),
        (0.5, 22.8),
        (5.8, 21.5),
        (9.5, 24.5),
        (-2.0, 29.8),
        (3.2, 30.5),
        (8.4, 28.2),
        (11.5, 26.5),
        (-5.2, 28.0),
        (6.0, 27.4),
        (10.2, 21.8),
        (2.4, 24.0),
    ];
    let mut out = Vec::new();
    for (idx, &(x, z)) in seeds.iter().enumerate() {
        let floor_y = terrain.map_or(water_y - 2.2, |hf| hf.sample_clamped(x, z));
        if floor_y < water_y - 1.15 && floor_y > water_y - 4.5 {
            let fi = idx as f32;
            let yaw = fi * 1.17;
            let max_h = ((water_y - floor_y) * 0.55).clamp(0.45, 0.95);
            let s = max_h * (0.75 + 0.25 * ((fi * 2.1).sin() * 0.5 + 0.5));
            out.push(Mat4::from_scale_rotation_translation(
                Vec3::new(s, s, s),
                bevy_math::Quat::from_rotation_y(yaw),
                Vec3::new(x, floor_y - 0.15, z),
            ));
        }
    }
    out
}

// ============================================================================
// 5. Headless Capture Runner (Renders All 5 FluidFlux Views at 1280×720)
// ============================================================================

struct TaaState {
    taa_bgl: BindGroupLayout,
    taa_pipe: ComputePipeline,
    taa_u_buf: Buffer,
    _dummy_flux_tex: Texture,
    dummy_flux_view: TextureView,
    flux_state_view: TextureView,
    _hist_tex: [Texture; 2],
    hist_view: [TextureView; 2],
    taa_bgs: [BindGroup; 2],
    ping: usize,
    prev_vp: Mat4,
    frame_idx: u64,
    width: u32,
    height: u32,
}

impl TaaState {
    fn new(
        device: &Device,
        width: u32,
        height: u32,
        hdr_view: &TextureView,
        final_depth_view: &TextureView,
        pre_water_depth_view: &TextureView,
        lin_samp: &Sampler,
    ) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("TAA Resolve Shader"),
            source: ShaderSource::Wgsl(TAA_RESOLVE_WGSL.into()),
        });
        let taa_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("TAA BGL"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: TextureViewDimension::D2,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 6,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 7,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let taa_pipe = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("TAA Resolve Pipe"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&taa_bgl)],
                immediate_size: 0,
            })),
            module: &shader,
            entry_point: Some("cs_taa"),
            compilation_options: Default::default(),
            cache: None,
        });
        let taa_u_buf = device.create_buffer(&BufferDescriptor {
            label: Some("TAA U"),
            size: std::mem::size_of::<TaaUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_flux_tex = device.create_texture(&TextureDescriptor {
            label: Some("TAA Dummy FluxState"),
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
        let dummy_flux_view = dummy_flux_tex.create_view(&Default::default());
        let flux_state_view = dummy_flux_tex.create_view(&Default::default());
        let (hist_tex, hist_view, taa_bgs) = Self::build_targets(
            device,
            &taa_bgl,
            &taa_u_buf,
            width,
            height,
            hdr_view,
            final_depth_view,
            pre_water_depth_view,
            &flux_state_view,
            lin_samp,
        );
        Self {
            taa_bgl,
            taa_pipe,
            taa_u_buf,
            _dummy_flux_tex: dummy_flux_tex,
            dummy_flux_view,
            flux_state_view,
            _hist_tex: hist_tex,
            hist_view,
            taa_bgs,
            ping: 0,
            prev_vp: Mat4::IDENTITY,
            frame_idx: 0,
            width,
            height,
        }
    }

    fn build_bind_groups(
        device: &Device,
        taa_bgl: &BindGroupLayout,
        taa_u_buf: &Buffer,
        hdr_view: &TextureView,
        final_depth_view: &TextureView,
        pre_water_depth_view: &TextureView,
        flux_state_view: &TextureView,
        lin_samp: &Sampler,
        hist_view: &[TextureView; 2],
    ) -> [BindGroup; 2] {
        let mk_bg = |prev: &TextureView, out: &TextureView| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("TAA BG"),
                layout: taa_bgl,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: taa_u_buf.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::TextureView(hdr_view),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::TextureView(prev),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::TextureView(final_depth_view),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::Sampler(lin_samp),
                    },
                    BindGroupEntry {
                        binding: 5,
                        resource: BindingResource::TextureView(out),
                    },
                    BindGroupEntry {
                        binding: 6,
                        resource: BindingResource::TextureView(pre_water_depth_view),
                    },
                    BindGroupEntry {
                        binding: 7,
                        resource: BindingResource::TextureView(flux_state_view),
                    },
                ],
            })
        };
        [
            mk_bg(&hist_view[0], &hist_view[1]),
            mk_bg(&hist_view[1], &hist_view[0]),
        ]
    }

    fn build_targets(
        device: &Device,
        taa_bgl: &BindGroupLayout,
        taa_u_buf: &Buffer,
        width: u32,
        height: u32,
        hdr_view: &TextureView,
        final_depth_view: &TextureView,
        pre_water_depth_view: &TextureView,
        flux_state_view: &TextureView,
        lin_samp: &Sampler,
    ) -> ([Texture; 2], [TextureView; 2], [BindGroup; 2]) {
        let size = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let mk = |lbl| {
            let t = device.create_texture(&TextureDescriptor {
                label: Some(lbl),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: HDR_FORMAT,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let v = t.create_view(&Default::default());
            (t, v)
        };
        let (t0, v0) = mk("TAA Hist 0");
        let (t1, v1) = mk("TAA Hist 1");
        let hv = [v0, v1];
        let bgs = Self::build_bind_groups(
            device,
            taa_bgl,
            taa_u_buf,
            hdr_view,
            final_depth_view,
            pre_water_depth_view,
            flux_state_view,
            lin_samp,
            &hv,
        );
        ([t0, t1], hv, bgs)
    }

    fn rebind_flux_state(
        &mut self,
        device: &Device,
        hdr_view: &TextureView,
        final_depth_view: &TextureView,
        pre_water_depth_view: &TextureView,
        flux_state_view: &TextureView,
        lin_samp: &Sampler,
    ) {
        self.flux_state_view = flux_state_view.clone();
        self.taa_bgs = Self::build_bind_groups(
            device,
            &self.taa_bgl,
            &self.taa_u_buf,
            hdr_view,
            final_depth_view,
            pre_water_depth_view,
            &self.flux_state_view,
            lin_samp,
            &self.hist_view,
        );
    }

    fn resize(
        &mut self,
        device: &Device,
        width: u32,
        height: u32,
        hdr_view: &TextureView,
        final_depth_view: &TextureView,
        pre_water_depth_view: &TextureView,
        lin_samp: &Sampler,
    ) {
        let _ = &self.dummy_flux_view;
        let (t, v, bgs) = Self::build_targets(
            device,
            &self.taa_bgl,
            &self.taa_u_buf,
            width,
            height,
            hdr_view,
            final_depth_view,
            pre_water_depth_view,
            &self.flux_state_view,
            lin_samp,
        );
        self._hist_tex = t;
        self.hist_view = v;
        self.taa_bgs = bgs;
        self.width = width;
        self.height = height;
        self.reset();
    }

    fn reset(&mut self) {
        self.frame_idx = 0;
        self.ping = 0;
    }

    fn encode_resolve(
        &mut self,
        queue: &Queue,
        enc: &mut CommandEncoder,
        curr_vp_unjittered: Mat4,
        blend_alpha: f32,
        flux_center_xz: [f32; 2],
        flux_size_xz: [f32; 2],
        u_along_neg_z: bool,
        preset_id: f32,
        water_y: f32,
        flow_taa_gain: f32,
    ) -> usize {
        let is_first = if self.frame_idx == 0 { 1.0 } else { 0.0 };
        let tu = TaaUniform {
            inv_curr_vp: curr_vp_unjittered.inverse().to_cols_array_2d(),
            prev_vp: self.prev_vp.to_cols_array_2d(),
            params: [self.width as f32, self.height as f32, blend_alpha, is_first],
            flux_meta0: [
                flux_center_xz[0],
                flux_center_xz[1],
                flux_size_xz[0],
                flux_size_xz[1],
            ],
            flux_meta1: [
                if u_along_neg_z { 1.0 } else { 0.0 },
                preset_id,
                water_y,
                flow_taa_gain,
            ],
        };
        queue.write_buffer(&self.taa_u_buf, 0, bytemuck::bytes_of(&tu));
        let out_idx = 1 - self.ping;
        {
            let mut cp = enc.begin_compute_pass(&ComputePassDescriptor {
                label: Some("TAA Resolve"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.taa_pipe);
            cp.set_bind_group(0, &self.taa_bgs[self.ping], &[]);
            cp.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
        self.prev_vp = curr_vp_unjittered;
        self.ping = out_idx;
        self.frame_idx = self.frame_idx.wrapping_add(1);
        out_idx
    }
}

fn capture_all_presets(
    out_dir: &Path,
    width: u32,
    height: u32,
    filter: Option<&str>,
    verify_motion: bool,
) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let mut cache = SceneCache::load()?;

    let instance = Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
        power_preference: PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|e| format!("adapter: {e:?}"))?;
    let mut limits = Limits::default();
    let adapter_limits = adapter.limits();
    limits.max_sampled_textures_per_shader_stage =
        adapter_limits.max_sampled_textures_per_shader_stage.min(32);
    let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
        label: Some("FluidFlux v2 Device"),
        required_limits: limits,
        ..Default::default()
    }))
    .map_err(|e| format!("device: {e:?}"))?;

    let env_tex = FluidFluxEnvTextures::load(&device, &queue);
    println!(
        "[FluidFlux v2] Loaded {}/14 real extracted UE 5.9 2K env/water/foam/caustics textures",
        env_tex.loaded_real_count
    );

    let splash_rgba = load_png_rgba8(
        &[
            "Interaction__Splash__Materials__T_Splash_N.png",
            "361_T_Splash_N.png",
        ],
        1024,
    );
    let foam_rgba = load_png_rgba8(
        &["Demo__Environment__Splash__Materials__T_WaveFoam.png"],
        512,
    );
    println!(
        "[FluidFlux v2] Niagara textures: T_Splash_N={} T_WaveFoam={}",
        splash_rgba.is_some(),
        foam_rgba.is_some()
    );

    let mut full_pbr_props = FluidFluxFullPbrProps::new(
        &device,
        HDR_FORMAT,
        DEPTH_FORMAT,
        &env_tex.cliff_n,
        &env_tex.caustics_anim,
    );

    // Pipelines & shared resources
    let blit_shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("Flux Blit"),
        source: ShaderSource::Wgsl(FLUX_BLIT_WGSL.into()),
    });
    let scene_shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("FluidFlux v2 Scene"),
        source: ShaderSource::Wgsl(SCENE_V2_WGSL.into()),
    });
    let post_shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("AgX Post"),
        source: ShaderSource::Wgsl(AGX_POST_WGSL.into()),
    });

    let blit_bgl = create_blit_bgl(&device);
    let blit_pipe = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some("cs_blit"),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        })),
        module: &blit_shader,
        entry_point: Some("cs_blit"),
        compilation_options: Default::default(),
        cache: None,
    });

    let lin_samp = device.create_sampler(&SamplerDescriptor {
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..Default::default()
    });
    let repeat_samp = device.create_sampler(&SamplerDescriptor {
        address_mode_u: AddressMode::Repeat,
        address_mode_v: AddressMode::Repeat,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: MipmapFilterMode::Linear,
        ..Default::default()
    });

    let tex2d = |b: u32, vis: ShaderStages| BindGroupLayoutEntry {
        binding: b,
        visibility: vis,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let scene_bgl = create_scene_bgl(&device);
    let env_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("Env PBR BGL"),
        entries: &[
            tex2d(0, ShaderStages::FRAGMENT),
            tex2d(1, ShaderStages::FRAGMENT),
            tex2d(2, ShaderStages::FRAGMENT),
            tex2d(3, ShaderStages::FRAGMENT),
            tex2d(4, ShaderStages::FRAGMENT),
            tex2d(5, ShaderStages::FRAGMENT),
            tex2d(6, ShaderStages::FRAGMENT),
            tex2d(7, ShaderStages::FRAGMENT),
            tex2d(8, ShaderStages::FRAGMENT),
            tex2d(9, ShaderStages::FRAGMENT),
            tex2d(10, ShaderStages::FRAGMENT),
            BindGroupLayoutEntry {
                binding: 11,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 12,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Depth,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 13,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Comparison),
                count: None,
            },
            tex2d(14, ShaderStages::FRAGMENT),
            tex2d(15, ShaderStages::FRAGMENT),
        ],
    });

    let env_bg = device.create_bind_group(&BindGroupDescriptor {
        label: Some("Env PBR BG"),
        layout: &env_bgl,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(&env_tex.cliff_d),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::TextureView(&env_tex.cliff_n),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(&env_tex.sand_d),
            },
            BindGroupEntry {
                binding: 3,
                resource: BindingResource::TextureView(&env_tex.sand_n),
            },
            BindGroupEntry {
                binding: 4,
                resource: BindingResource::TextureView(&env_tex.grass_d),
            },
            BindGroupEntry {
                binding: 5,
                resource: BindingResource::TextureView(&env_tex.grass_n),
            },
            BindGroupEntry {
                binding: 6,
                resource: BindingResource::TextureView(&env_tex.detail_wave_n),
            },
            BindGroupEntry {
                binding: 7,
                resource: BindingResource::TextureView(&env_tex.seafoam_nsh),
            },
            BindGroupEntry {
                binding: 8,
                resource: BindingResource::TextureView(&env_tex.wave_foam),
            },
            BindGroupEntry {
                binding: 9,
                resource: BindingResource::TextureView(&env_tex.wave_foam_n),
            },
            BindGroupEntry {
                binding: 10,
                resource: BindingResource::TextureView(&env_tex.caustics_anim),
            },
            BindGroupEntry {
                binding: 11,
                resource: BindingResource::Sampler(&env_tex.pbr_sampler),
            },
            BindGroupEntry {
                binding: 12,
                resource: BindingResource::TextureView(&full_pbr_props.shadow_view),
            },
            BindGroupEntry {
                binding: 13,
                resource: BindingResource::Sampler(&full_pbr_props.shadow_sampler),
            },
            BindGroupEntry {
                binding: 14,
                resource: BindingResource::TextureView(&env_tex.sand_detail_n),
            },
            BindGroupEntry {
                binding: 15,
                resource: BindingResource::TextureView(&env_tex.flux_noise),
            },
        ],
    });

    let scene_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("Scene PL"),
        bind_group_layouts: &[Some(&scene_bgl), Some(&env_bgl)],
        immediate_size: 0,
    });
    let shadow_terrain_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("Terrain Shadow PL"),
        bind_group_layouts: &[Some(&scene_bgl)],
        immediate_size: 0,
    });

    let sky_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Sky"),
        layout: Some(&scene_pl),
        vertex: VertexState {
            module: &scene_shader,
            entry_point: Some("vs_sky"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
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
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let terrain_shadow_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Terrain Shadow"),
        layout: Some(&shadow_terrain_pl),
        vertex: VertexState {
            module: &scene_shader,
            entry_point: Some("vs_terrain_shadow"),
            buffers: &[Some(GridVert::LAYOUT)],
            compilation_options: Default::default(),
        },
        fragment: None,
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let terrain_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Terrain PBR"),
        layout: Some(&scene_pl),
        vertex: VertexState {
            module: &scene_shader,
            entry_point: Some("vs_terrain"),
            buffers: &[Some(GridVert::LAYOUT)],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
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
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let water_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Water SSR PBR"),
        layout: Some(&scene_pl),
        vertex: VertexState {
            module: &scene_shader,
            entry_point: Some("vs_water"),
            buffers: &[Some(GridVert::LAYOUT)],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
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
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let glass_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("M_FogVolumeGlass"),
        layout: Some(&scene_pl),
        vertex: VertexState {
            module: &scene_shader,
            entry_point: Some("vs_glass"),
            buffers: &[Some(GlassVert::LAYOUT)],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
            module: &scene_shader,
            entry_point: Some("fs_glass"),
            targets: &[Some(ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(BlendState::ALPHA_BLENDING),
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
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let post_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("Post BGL"),
        entries: &[
            tex2d(0, ShaderStages::FRAGMENT),
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Depth,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 3,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            tex2d(4, ShaderStages::FRAGMENT),
            BindGroupLayoutEntry {
                binding: 5,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 6,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Depth,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 7,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Comparison),
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 8,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Depth,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    });
    let post_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("AgX Post"),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&post_bgl)],
            immediate_size: 0,
        })),
        vertex: VertexState {
            module: &post_shader,
            entry_point: Some("vs_post"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
            module: &post_shader,
            entry_point: Some("fs_post"),
            targets: &[Some(ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    let size = Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let hdr_tex = device.create_texture(&TextureDescriptor {
        label: Some("HDR"),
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
        label: Some("Refract Color"),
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
        label: Some("Depth"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&Default::default());
    let refract_depth_tex = device.create_texture(&TextureDescriptor {
        label: Some("Refract Depth"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let refract_depth_view = refract_depth_tex.create_view(&Default::default());
    let final_depth_tex = device.create_texture(&TextureDescriptor {
        label: Some("Final Post-Water Depth"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let final_depth_view = final_depth_tex.create_view(&Default::default());
    let out_tex = device.create_texture(&TextureDescriptor {
        label: Some("Out LDR"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&Default::default());

    let scene_u_buf = device.create_buffer(&BufferDescriptor {
        label: Some("Scene U"),
        size: std::mem::size_of::<SceneUniform>() as u64,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut taa = TaaState::new(
        &device,
        width,
        height,
        &hdr_view,
        &final_depth_view,
        &refract_depth_view,
        &lin_samp,
    );
    let mk_post_bg = |src_view: &TextureView| {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Post BG"),
            layout: &post_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(src_view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(&lin_samp),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(&refract_depth_view),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: scene_u_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::TextureView(&env_tex.caustics_anim),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::Sampler(&env_tex.pbr_sampler),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: BindingResource::TextureView(&full_pbr_props.shadow_view),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: BindingResource::Sampler(&full_pbr_props.shadow_sampler),
                },
                BindGroupEntry {
                    binding: 8,
                    resource: BindingResource::TextureView(&final_depth_view),
                },
            ],
        })
    };
    let post_bgs = [mk_post_bg(&taa.hist_view[0]), mk_post_bg(&taa.hist_view[1])];

    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let readback_buf = device.create_buffer(&BufferDescriptor {
        label: Some("Readback"),
        size: u64::from(padded_bpr) * u64::from(height),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let ifft_ocean = IfftOceanGpu::new(
        &device,
        &queue,
        IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            wind_speed_mps: 11.5,
            wind_dir_rad: -1.35,
            choppiness: 0.92,
            foam_threshold: 0.62,
            depth_m: 42.0,
            cascades: IfftCascadeParams::default_three_cascades(),
            ..IfftOceanConfig::default()
        },
    );
    ifft_ocean.step_gpu(&device, &queue, 1.2, FIXED_SIM_DT);
    // FluxOceanMap (MI_OceanOver_Waves_Large): a second, wind-sea spectrum for the storm ocean look.
    let ifft_storm = IfftOceanGpu::new(
        &device,
        &queue,
        IfftOceanConfig {
            grid_size: IfftGridSize::Size256,
            wind_speed_mps: 9.0,
            wind_dir_rad: 2.75,
            fetch_km: 40.0,
            choppiness: 1.0,
            foam_threshold: 0.30,
            depth_m: 120.0,
            cascades: {
                let mut c = IfftCascadeParams::default_three_cascades();
                c[0].amplitude_scale = 2.6;
                c[1].amplitude_scale = 2.2;
                c[2].amplitude_scale = 1.2;
                c
            },
            ..IfftOceanConfig::default()
        },
    );
    ifft_storm.step_gpu(&device, &queue, 1.2, FIXED_SIM_DT);

    let mut inverse_mask_gpu = FluxInverseMaskGpu::new(&device, 256, 256)
        .map_err(|e| format!("FluxInverseMaskGpu: {e}"))?;
    let mut ripple_gpu =
        FluxInteractionRippleGpu::new(&device, FluxInteractionRippleConfig::default())
            .map_err(|e| format!("FluxInteractionRippleGpu: {e}"))?;

    for preset in Preset::ALL {
        if let Some(f) = filter {
            if !preset.map_name().to_lowercase().contains(&f.to_lowercase()) {
                continue;
            }
        }
        let map_idx = cache
            .world
            .maps
            .iter()
            .position(|m| m.name == preset.world_map_name())
            .ok_or_else(|| format!("missing map {}", preset.world_map_name()))?;
        let terrain = cache.world.maps[map_idx]
            .terrain
            .as_ref()
            .and_then(|tr| cache.terrains.get(&tr.fpl_file).cloned());

        let (dom_center, cell_size, water_y, wf_site) = preset.domain_spec();
        let glass_scene = extract_glass_and_inverse_volumes(&mut cache, map_idx, preset, water_y);

        // Gather all full-detail .fpm static mesh placements + buoyant bodies (coupled to live GPU SWE after warmup!)
        let mut placements: Vec<(u32, Mat4)> = Vec::new();
        let mut wake_ripples: Vec<([f32; 2], f32, f32)> = Vec::new();
        let mut buoyant_boats: Vec<FloatingRigidBody> = Vec::new();
        let mut buoyant_crates: Vec<FloatingRigidBody> = Vec::new();
        // Beached / dry-volume boats and crates keep their placed transform when the floating ones are re-uploaded.
        let mut resting_boat_mats: Vec<Mat4> = Vec::new();
        let mut resting_crate_mats: Vec<Mat4> = Vec::new();
        for act in &cache.world.maps[map_idx].actors {
            for part in &act.parts {
                if part.hidden {
                    continue;
                }
                let Some(mid) = part.mesh_id else { continue };
                if !should_render_part(&act.class, mid) {
                    continue;
                }
                if let Some(insts) = &part.instances {
                    for inst in insts {
                        let m = Mat4::from_cols_array(&inst.matrix_fp);
                        match mid {
                            29 => resting_boat_mats.push(m),
                            40 => resting_crate_mats.push(m),
                            _ => {}
                        }
                        placements.push((mid, m));
                    }
                } else if let Some(tr) = &part.transform {
                    let m = Mat4::from_cols_array(&tr.matrix_fp);
                    let pos0 = m.w_axis.truncate();
                    if pos0.length() > 2_000.0 {
                        continue;
                    }
                    let in_dry_vol = !glass_scene.inverse_prims.is_empty()
                        && eval_inverse_sdf_cpu(pos0.to_array(), &glass_scene.inverse_prims) < 1.0;
                    let beached_dry = preset == Preset::Island && pos0.y > water_y + 0.25;
                    let floats = !in_dry_vol && !beached_dry;
                    match (mid, floats) {
                        (29, true) => {
                            buoyant_boats.push(FloatingRigidBody::boat_from_matrix(m, water_y))
                        }
                        (40, true) => {
                            buoyant_crates.push(FloatingRigidBody::crate_from_matrix(m, water_y))
                        }
                        (29, false) => resting_boat_mats.push(m),
                        (40, false) => resting_crate_mats.push(m),
                        _ => {}
                    }
                    placements.push((mid, m));
                }
            }
        }
        for fm in build_fish_school_transforms(preset, water_y, 2.4, &glass_scene.inverse_prims) {
            placements.push((52, fm));
        }
        for km in build_underwater_kelp_transforms(preset, terrain.as_deref(), water_y) {
            placements.push((115, km));
        }

        full_pbr_props.clear_instances();
        full_pbr_props.remove_mesh(9000);
        full_pbr_props.remove_mesh(MESH_ID_MANNY_SHELL);
        full_pbr_props.remove_mesh(MESH_ID_MANNY_JOINTS);
        if let Some((fp, fn_, fu, fi)) = &glass_scene.frame_mesh {
            full_pbr_props.ensure_mesh_uploaded(&device, &queue, 9000, fp, fn_, fu, fi);
            full_pbr_props.push_instance(9000, Mat4::IDENTITY);
        }
        if let Some((pose, manny_mat, wake_xz)) =
            preset_manny_placement(preset, terrain.as_deref(), water_y)
        {
            let manny = build_manny_meshes(pose);
            full_pbr_props.ensure_mesh_uploaded(
                &device,
                &queue,
                MESH_ID_MANNY_SHELL,
                &manny.shell.positions,
                &manny.shell.normals,
                &manny.shell.uvs,
                &manny.shell.indices,
            );
            full_pbr_props.ensure_mesh_uploaded(
                &device,
                &queue,
                MESH_ID_MANNY_JOINTS,
                &manny.joints.positions,
                &manny.joints.normals,
                &manny.joints.uvs,
                &manny.joints.indices,
            );
            full_pbr_props.push_instance(MESH_ID_MANNY_SHELL, manny_mat);
            full_pbr_props.push_instance(MESH_ID_MANNY_JOINTS, manny_mat);
            if let Some(wxz) = wake_xz {
                wake_ripples.push((wxz, 0.95, 0.45));
            }
        }
        for &(mid, mat) in &placements {
            if let Some(exact) = cache.exact_mesh(mid) {
                full_pbr_props.ensure_mesh_uploaded(
                    &device,
                    &queue,
                    mid,
                    &exact.positions,
                    &exact.normals,
                    &exact.uvs,
                    &exact.indices,
                );
                full_pbr_props.push_instance(mid, mat);
            }
        }

        let glass_vb = if !glass_scene.glass_verts.is_empty() {
            Some(device.create_buffer_init(&BufferInitDescriptor {
                label: Some("Glass VB"),
                contents: bytemuck::cast_slice(&glass_scene.glass_verts),
                usage: BufferUsages::VERTEX,
            }))
        } else {
            None
        };
        let glass_ib = if !glass_scene.glass_idx.is_empty() {
            Some(device.create_buffer_init(&BufferInitDescriptor {
                label: Some("Glass IB"),
                contents: bytemuck::cast_slice(&glass_scene.glass_idx),
                usage: BufferUsages::INDEX,
            }))
        } else {
            None
        };
        let glass_ic = glass_scene.glass_idx.len() as u32;

        let dom_size = (FLUX_DIM as f32) * cell_size;
        let dom_x0 = dom_center[0] - dom_size * 0.5;
        let dom_z0 = dom_center[1] - dom_size * 0.5;

        let land_bounds = if let Some(hf) = &terrain {
            hf.world_bounds()
        } else if matches!(preset, Preset::Ocean | Preset::InverseTube) {
            [
                dom_center[0] - 240.0,
                dom_center[0] + 240.0,
                dom_center[1] - 240.0,
                dom_center[1] + 240.0,
            ]
        } else {
            [dom_x0, dom_x0 + dom_size, dom_z0, dom_z0 + dom_size]
        };
        let (lw, lh) = if terrain.is_some() {
            (512u32, 512u32)
        } else {
            (256u32, 256u32)
        };
        let land_data = if let Some(hf) = &terrain {
            hf.build_gpu_grid(land_bounds, lw, lh)
        } else {
            let [x0, x1, z0, z1] = land_bounds;
            let mut out = Vec::with_capacity((lw * lh) as usize);
            for iz in 0..lh {
                let z = z0 + (iz as f32 / (lh - 1).max(1) as f32) * (z1 - z0);
                for ix in 0..lw {
                    let x = x0 + (ix as f32 / (lw - 1).max(1) as f32) * (x1 - x0);
                    out.push(procedural_basin_floor(preset, x, z, water_y));
                }
            }
            out
        };
        let land_tex = device.create_texture(&TextureDescriptor {
            label: Some("Landscape R32F"),
            size: Extent3d {
                width: lw,
                height: lh,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R32Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            land_tex.as_image_copy(),
            bytemuck::cast_slice(&land_data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(lw * 4),
                rows_per_image: Some(lh),
            },
            Extent3d {
                width: lw,
                height: lh,
                depth_or_array_layers: 1,
            },
        );
        let land_view = land_tex.create_view(&Default::default());

        // Build initial SWE cells from actual terrain heightfield or procedural basin floor
        let mut init_cells = Vec::with_capacity((FLUX_DIM * FLUX_DIM) as usize);
        for cz in 0..FLUX_DIM {
            for cx in 0..FLUX_DIM {
                let x = dom_x0 + (cx as f32 + 0.5) * cell_size;
                let z = dom_z0 + (cz as f32 + 0.5) * cell_size;
                let th = if let Some(hf) = &terrain {
                    hf.sample_clamped(x, z)
                } else {
                    procedural_basin_floor(preset, x, z, water_y)
                };
                let (wd, vx, vz, fm) = match preset {
                    Preset::Waterfall => {
                        let site = wf_site.expect("waterfall site");
                        let in_chute = (x - site.cliff_lip_pos[0]).abs() <= 8.5;
                        if z <= site.cliff_lip_pos[2] + 0.5 && in_chute {
                            let chute_env =
                                1.0 - smoothstep(4.5, 8.5, (x - site.cliff_lip_pos[0]).abs());
                            let raw_wd =
                                (site.cliff_lip_pos[1] + 0.45 - th).clamp(0.0, 2.2) * chute_env;
                            (
                                raw_wd,
                                0.0,
                                if raw_wd > 0.04 { 3.2 } else { 0.0 },
                                0.28 * chute_env,
                            )
                        } else if z > site.cliff_lip_pos[2] + 4.0 {
                            let d_pl =
                                (x - site.plunge_pool_pos[0]).hypot(z - site.plunge_pool_pos[2]);
                            let plunge_fm = (1.0 - smoothstep(2.0, 14.0, d_pl)) * 0.85;
                            ((water_y - th).max(0.0), 0.0, 0.45, plunge_fm)
                        } else {
                            (0.0, 0.0, 0.0, 0.0)
                        }
                    }
                    Preset::RiverDynamic | Preset::RiverStatic => {
                        let surf = water_y - (z + 25.0) * 0.022;
                        let wd = (surf - th).max(0.0);
                        let fm = if wd > 0.02 {
                            0.10 + 0.14 * smoothstep(0.0, 0.6, 0.6 - wd)
                        } else {
                            0.0
                        };
                        (wd, 0.15, if wd > 0.02 { 2.4 } else { 0.0 }, fm)
                    }
                    _ => {
                        let wd = (water_y - th).max(0.0);
                        let fm = if wd > 0.01 && wd < 0.45 {
                            (1.0 - wd / 0.45) * 0.35
                        } else {
                            0.0
                        };
                        (wd, 0.0, 0.0, fm)
                    }
                };
                init_cells.push(GpuFluxCell {
                    terrain_height: th,
                    water_depth: wd,
                    vel_x: vx,
                    vel_z: vz,
                    foam_density: fm,
                    wetness_mask: if wd > 0.01 { 1.0 } else { 0.0 },
                    obstacle_mask: 0.0,
                    breaking_crest: 0.0,
                });
            }
        }

        // Continuous live CoastlineCurlGpu stepping state (Underwater) + JFA shoreline SDF (Coastline/Beach)
        // initialized against UNBAKED terrain cells so boulders never create artificial shore rings.
        let mut coast_curl = LiveCoastlineCurl::new(
            &device,
            &queue,
            preset,
            &init_cells,
            cell_size,
            water_y,
            CAPTURE_SIM_T,
        );

        // Bake real world-space .fpm rock triangles directly into the 512x512 SWE bed & obstacle mask!
        let mut rock_tris: Vec<([f32; 3], [f32; 3], [f32; 3])> = Vec::new();
        for &(mid, mat) in &placements {
            if !matches!(mid, 132 | 136 | 140 | 226) {
                continue;
            }
            let Some(exact) = cache.exact_mesh(mid) else {
                continue;
            };
            // Quick AABB overlap check against SWE domain before transforming triangles
            let center = mat.transform_point3(Vec3::ZERO);
            let max_s = mat
                .x_axis
                .truncate()
                .length()
                .max(mat.y_axis.truncate().length())
                .max(mat.z_axis.truncate().length());
            let r_est = max_s * 4.5 + 12.0;
            if center.x + r_est < dom_x0
                || center.x - r_est > dom_x0 + dom_size
                || center.z + r_est < dom_z0
                || center.z - r_est > dom_z0 + dom_size
            {
                continue;
            }
            // Stride large 40k-tri cliffs by 2 triangles during bed bake for fast <40ms baking while preserving exact rock silhouettes
            let tri_count = exact.indices.len() / 3;
            let step_t = if tri_count > 12_000 { 2 } else { 1 };
            let mut ti = 0;
            while ti < tri_count {
                let i0 = exact.indices[ti * 3] as usize;
                let i1 = exact.indices[ti * 3 + 1] as usize;
                let i2 = exact.indices[ti * 3 + 2] as usize;
                let p0 = mat.transform_point3(Vec3::from_array(exact.positions[i0]));
                let p1 = mat.transform_point3(Vec3::from_array(exact.positions[i1]));
                let p2 = mat.transform_point3(Vec3::from_array(exact.positions[i2]));
                let min_x = p0.x.min(p1.x).min(p2.x);
                let max_x = p0.x.max(p1.x).max(p2.x);
                let min_z = p0.z.min(p1.z).min(p2.z);
                let max_z = p0.z.max(p1.z).max(p2.z);
                if max_x >= dom_x0
                    && min_x <= dom_x0 + dom_size
                    && max_z >= dom_z0
                    && min_z <= dom_z0 + dom_size
                {
                    rock_tris.push((p0.to_array(), p1.to_array(), p2.to_array()));
                }
                ti += step_t;
            }
        }
        let baked_rock_tris = rock_tris.len();
        if !rock_tris.is_empty() {
            bake_mesh_heights_into_swe_bed(
                &mut init_cells,
                FLUX_DIM,
                FLUX_DIM,
                dom_x0,
                dom_z0,
                cell_size,
                &rock_tris,
            );
        }

        let mut flux_setup = build_exact_flux_for_preset(
            &device,
            &queue,
            preset,
            &init_cells,
            cell_size,
            dom_x0,
            dom_z0,
            dom_size,
            water_y,
            wf_site,
            &blit_bgl,
        );
        // Warmup exact UE 5.9 FluidFlux MAC-grid SWE with unsteady multi-harmonic upstream surge
        for step in 0..flux_setup.warmup_iters {
            let t = step as f32 * 0.08;
            let frame_mods = prepare_frame_modifiers(
                &flux_setup.base_mods,
                preset,
                t,
                flux_setup.u_along_neg_z,
                dom_size,
                0.0,
            );
            flux_setup.solver.set_modifiers(&queue, &frame_mods);
            flux_setup
                .solver
                .step(&device, &queue, FLUX_SUBSTEPS, step % 12 == 0);
        }
        blit_flux_outputs_sync(&device, &queue, &blit_pipe, &flux_setup);
        // Bind live SWE HeightWet texture directly onto all cliff rocks & boulders (M_Photoscan_Master + M_HeightWetUpdate)!
        full_pbr_props.set_flux_wet_texture(
            &device,
            &flux_setup.flux_foam_view,
            flux_setup.center_xz,
            flux_setup.size_xz,
            flux_setup.u_along_neg_z,
            flux_setup.top_y_m,
        );

        let ifft_sel = if preset == Preset::Ocean {
            &ifft_storm
        } else {
            &ifft_ocean
        };
        // REAL GPU SWE-COUPLED BUOYANCY: Query exact GPU SWE surface height + flow velocity via FluxAsyncQueryRing
        // + exact capture-frame IFFT / CoastlineCurl wave elevation so boats sit physically in the true waterline!
        let sim_t_final = CAPTURE_SIM_T + 7.0 * FIXED_SIM_DT;
        let mut solved_boat_mats: Vec<Mat4> = Vec::new();
        let mut solved_crate_mats: Vec<Mat4> = Vec::new();
        if !buoyant_boats.is_empty() || !buoyant_crates.is_empty() {
            let ifft_rb = if preset.uses_ocean_ifft() {
                ifft_sel.step_gpu(&device, &queue, sim_t_final, FIXED_SIM_DT);
                ifft_sel.readback_cascade_fields(&device, &queue).ok()
            } else {
                None
            };
            let mut gpu_samples: Vec<(f32, [f32; 2])> = Vec::new();
            let mut qpts: Vec<FluxAsyncQueryPoint> = Vec::new();
            let total_b = buoyant_boats.len();
            for (i, b) in buoyant_boats.iter().enumerate() {
                let p = b.state.position;
                let uv = world_xz_to_flux_uv(&flux_setup, dom_x0, dom_z0, dom_size, p.x, p.z)
                    .unwrap_or([0.5, 0.5]);
                qpts.push(FluxAsyncQueryPoint {
                    uv,
                    tag: i as u32,
                    pad: 0,
                });
                gpu_samples.push(sample_water_for_buoyancy(
                    preset,
                    water_y,
                    sim_t_final,
                    p.x,
                    p.z,
                ));
            }
            for (i, c) in buoyant_crates.iter().enumerate() {
                let p = c.state.position;
                let uv = world_xz_to_flux_uv(&flux_setup, dom_x0, dom_z0, dom_size, p.x, p.z)
                    .unwrap_or([0.5, 0.5]);
                qpts.push(FluxAsyncQueryPoint {
                    uv,
                    tag: (total_b + i) as u32,
                    pad: 0,
                });
                gpu_samples.push(sample_water_for_buoyancy(
                    preset,
                    water_y,
                    sim_t_final,
                    p.x,
                    p.z,
                ));
            }
            if let Ok(mut b_ring) = FluxAsyncQueryRing::new(&device, &flux_setup.solver) {
                b_ring.submit_queries(&device, &queue, &flux_setup.solver, &qpts, 1);
                let _ = device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(2)),
                });
                if let Some(res) = b_ring.poll_nonblocking(&device) {
                    for (idx, r) in res.iter().enumerate() {
                        if idx < gpu_samples.len() && r.water_depth_cm > 2.5 {
                            let h_gpu = (r.surface_z_cm * 0.01).clamp(water_y - 1.5, water_y + 1.5);
                            let vel_gpu = if flux_setup.u_along_neg_z {
                                [r.vel_xy[1] * cell_size, -r.vel_xy[0] * cell_size]
                            } else {
                                [r.vel_xy[0] * cell_size, r.vel_xy[1] * cell_size]
                            };
                            gpu_samples[idx] = (h_gpu, vel_gpu);
                        }
                    }
                }
            }
            let sample_exact_surface =
                |x: f32, z: f32, tt: f32, h_swe: f32, v_swe: [f32; 2]| -> (f32, [f32; 2]) {
                    if matches!(preset, Preset::Coastline | Preset::Beach) {
                        if let Some((cy, off_ifft)) = coast_curl.sample_coast_surface_y_cpu(
                            x,
                            z,
                            tt,
                            terrain.as_deref(),
                            dom_x0,
                            dom_z0,
                            dom_size,
                            water_y,
                            preset == Preset::Beach,
                        ) {
                            let mut y = cy;
                            if let Some(rb) = &ifft_rb {
                                let d = sample_ifft_disp_cpu(rb, x, z);
                                y += d[1] * 0.5 * off_ifft;
                            }
                            return (y, v_swe);
                        }
                    } else if preset == Preset::Ocean {
                        if let Some(rb) = &ifft_rb {
                            let d = sample_ifft_disp_cpu(rb, x, z);
                            return (water_y + d[1], [0.35, -0.45]);
                        }
                    } else if preset.uses_ocean_ifft() {
                        if let Some(rb) = &ifft_rb {
                            let d = sample_ifft_disp_cpu(rb, x, z);
                            let bed = terrain
                                .as_ref()
                                .map_or(water_y - 3.5, |hf| hf.sample_clamped(x, z));
                            let off = smoothstep(0.45, 3.2, (h_swe - bed).max(0.0));
                            return (h_swe + d[1] * 0.40 * off, v_swe);
                        }
                    }
                    let (hf, vf) = sample_water_for_buoyancy(preset, water_y, tt, x, z);
                    (
                        h_swe + (hf - water_y) * 0.35,
                        [
                            v_swe[0] * 0.75 + vf[0] * 0.25,
                            v_swe[1] * 0.75 + vf[1] * 0.25,
                        ],
                    )
                };
            if !buoyant_boats.is_empty() {
                for (i, boat) in buoyant_boats.iter_mut().enumerate() {
                    let (h_swe, v_swe) = gpu_samples[i];
                    let (h0, _) = sample_exact_surface(
                        boat.state.position.x,
                        boat.state.position.z,
                        sim_t_final,
                        h_swe,
                        v_swe,
                    );
                    // Start near hydrostatic draft equilibrium so arbitrary UE5 spawn elevation never leaves boat hovering!
                    boat.state.position.y = h0 - 0.40;
                    boat.state.linear_velocity = Vec3::ZERO;
                    boat.state.angular_velocity = Vec3::ZERO;
                    let mut m = Mat4::IDENTITY;
                    for _ in 0..120 {
                        m = boat.step_with_sampler(0.016, |x, z| {
                            let (h, _) = sample_exact_surface(x, z, sim_t_final, h_swe, v_swe);
                            (h, [0.0, 0.0])
                        });
                    }
                    // Sink keel draft cleanly ~0.39 m below waterline (SM_Boat_01 local_y keel = +0.045 m)
                    m.w_axis.y -= 0.04;
                    let (wp, _, str_w) = boat.wake_impulses();
                    wake_ripples.push(([wp[0], wp[2]], 1.25, (str_w * 0.65).max(0.22)));
                    solved_boat_mats.push(m);
                }
            }
            if !buoyant_crates.is_empty() {
                for (i, cr) in buoyant_crates.iter_mut().enumerate() {
                    let (h_swe, v_swe) = gpu_samples[total_b + i];
                    let (h0, _) = sample_exact_surface(
                        cr.state.position.x,
                        cr.state.position.z,
                        sim_t_final,
                        h_swe,
                        v_swe,
                    );
                    cr.state.position.y = h0 - 0.10;
                    cr.state.linear_velocity = Vec3::ZERO;
                    cr.state.angular_velocity = Vec3::ZERO;
                    let mut m = Mat4::IDENTITY;
                    for _ in 0..90 {
                        m = cr.step_with_sampler(0.016, |x, z| {
                            let (h, _) = sample_exact_surface(x, z, sim_t_final, h_swe, v_swe);
                            (h, [0.0, 0.0])
                        });
                    }
                    let (wp, _, str_w) = cr.wake_impulses();
                    wake_ripples.push(([wp[0], wp[2]], 0.85, (str_w * 0.55).max(0.18)));
                    solved_crate_mats.push(m);
                }
            }
        }

        // Niagara FluidParticlesGpu + explicit rock-ledge colliders + FLIP plunge solver via shared helper
        let (mut particles, flip_ssfr, flip_splashed) = init_preset_particles_and_flip(
            &device,
            &queue,
            preset,
            water_y,
            dom_center,
            dom_x0,
            dom_z0,
            cell_size,
            wf_site,
            &init_cells,
            &flux_setup,
            splash_rgba.as_ref(),
            foam_rgba.as_ref(),
            Some(&refract_depth_view),
            width,
            height,
            16,
            20,
        );

        // Terrain & high-density continuous BP_FluxSurface water grid (ZERO fake waterfall cards!)
        let tn = if terrain.is_some() { 256 } else { 192 };
        let (t_verts, t_idx) = build_rect_grid(
            land_bounds[0],
            land_bounds[1],
            land_bounds[2],
            land_bounds[3],
            tn,
            tn,
            0.0,
        );
        let t_vb = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&t_verts),
            usage: BufferUsages::VERTEX,
        });
        let t_ib = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&t_idx),
            usage: BufferUsages::INDEX,
        });

        let (w_verts, w_idx) = build_preset_water_grid(
            preset,
            flux_setup.u_along_neg_z,
            dom_x0,
            dom_z0,
            dom_size,
            land_bounds,
        );
        let w_vb = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&w_verts),
            usage: BufferUsages::VERTEX,
        });
        let w_ib = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&w_idx),
            usage: BufferUsages::INDEX,
        });

        // Rasterize FluxInverseMaskGpu dry volumes (underwater glass tunnel, dome, box) & warm up concentric ripples!
        inverse_mask_gpu.update_volumes(
            &queue,
            flux_setup.center_xz,
            flux_setup.size_xz,
            flux_setup.u_along_neg_z,
            &glass_scene.inverse_prims,
        );
        {
            let mut inv_enc = device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Inverse SDF Raster"),
            });
            inverse_mask_gpu.encode_rasterize(&mut inv_enc);
            queue.submit([inv_enc.finish()]);
        }
        let ripple_focus = if let Some(site) = wf_site {
            [site.plunge_pool_pos[0], site.plunge_pool_pos[2] + 8.0]
        } else {
            wake_ripples.first().map_or(dom_center, |&(p, _, _)| p)
        };
        ripple_gpu.update_focus(ripple_focus);
        for s in 0..24 {
            if s % 4 == 0 {
                for &(pos, rad, strength) in &wake_ripples {
                    ripple_gpu.inject_sphere_ripple(pos, rad, strength, 0.35);
                }
                if let Some(site) = wf_site {
                    let imp = site.plunge_pool_pos;
                    for (ci, &bx) in [-10.0_f32, -4.5, 0.0, 5.2, 10.2].iter().enumerate() {
                        let phase = s as f32 * 0.65 + ci as f32 * 1.4;
                        ripple_gpu.inject_sphere_ripple(
                            [
                                imp[0] + bx + phase.sin() * 1.2,
                                imp[2] + 3.0 + phase.cos() * 2.5,
                            ],
                            1.85,
                            0.62,
                            0.38,
                        );
                    }
                }
            }
            ripple_gpu.step(&device, &queue);
        }
        let rip_orig = ripple_gpu.world_origin_xy();
        let rip_inv_area = 1.0 / ripple_gpu.world_area_size_m().max(1.0);
        let rip_res = ripple_gpu.config().resolution as f32;

        // Build verbatim UE 5.9 FluxNormalMapGpu (M_GenerateNormalMap) + FluxCausticsGpu (M_CausticsGenerator + ProcessFrame)!
        let mut flux_normal_gpu =
            FluxNormalMapGpu::new(&device, flux_setup.grid_w, flux_setup.grid_h)
                .map_err(|e| format!("FluxNormalMapGpu: {e}"))?;
        flux_normal_gpu.bind_state(&device, &flux_setup.flux_state_view);
        let mut flux_caustics_gpu =
            FluxCausticsGpu::new(&device, 256).map_err(|e| format!("FluxCausticsGpu: {e}"))?;
        flux_caustics_gpu.bind_normal_map(&device, flux_normal_gpu.normal_view());
        {
            let mut nc_enc = device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Init Normal+Caustics"),
            });
            flux_normal_gpu.encode_generate(&queue, &mut nc_enc, 1.0, flux_setup.cell_size_m);
            flux_caustics_gpu.encode_step(
                &queue,
                &mut nc_enc,
                preset.sun_dir().to_array(),
                CAPTURE_SIM_T,
                2.2,
                1.45,
            );
            queue.submit([nc_enc.finish()]);
        }
        let scene_bg = create_scene_bind_group(
            &device,
            "Scene BG",
            &scene_bgl,
            &scene_u_buf,
            &flux_setup,
            &lin_samp,
            ifft_sel,
            &repeat_samp,
            &refract_view,
            &refract_depth_view,
            &land_view,
            &coast_curl.view,
            &inverse_mask_gpu,
            &ripple_gpu,
            &flux_normal_gpu,
            &flux_caustics_gpu,
        );
        taa.rebind_flux_state(
            &device,
            &hdr_view,
            &final_depth_view,
            &refract_depth_view,
            &flux_setup.flux_state_view,
            &lin_samp,
        );
        let _ = (baked_rock_tris, flip_splashed);

        let (mut eye, target) = preset.camera_pose();
        if preset == Preset::Underwater
            && let Some(hf) = &terrain
        {
            let floor_y = hf.sample_clamped(eye.x, eye.z);
            eye.y = eye.y.max(floor_y + 0.72).min(water_y - 0.85);
        }
        let aspect = width as f32 / height as f32;
        let proj_unjittered = Mat4::perspective_rh(58.0_f32.to_radians(), aspect, 0.15, 2500.0);
        let sun_dir = preset.sun_dir();
        let light_vp = FluidFluxFullPbrProps::compute_sun_light_view_proj(target, sun_dir, 95.0);
        // Bind directional shadow map into Niagara mist/spray particles (M_SplashFlipbook shadowed mist)!
        particles.set_shadow_map(
            &device,
            &queue,
            &full_pbr_props.shadow_view,
            &full_pbr_props.shadow_sampler,
            light_vp.to_cols_array_2d(),
        );

        let optics = preset.water_optics();
        let plunge_pos = wf_site.map_or(Vec3::ZERO, |s| Vec3::from_array(s.plunge_pool_pos));
        let pbr_water_y = if preset == Preset::RiverDynamic {
            water_y - 0.72
        } else {
            water_y
        };
        let initial_vp = proj_unjittered * Mat4::look_at_rh(eye, target, Vec3::Y);
        full_pbr_props.upload_frame(
            &device,
            &queue,
            initial_vp,
            light_vp,
            eye,
            2.4,
            sun_dir,
            pbr_water_y,
            plunge_pos,
            if preset == Preset::Waterfall {
                22.0
            } else {
                0.0
            },
        );
        // Apply live GPU SWE-coupled buoyancy transforms AFTER upload_frame so they are never overwritten by raw UE5 spawn heights!
        if !solved_boat_mats.is_empty() {
            solved_boat_mats.extend_from_slice(&resting_boat_mats);
            full_pbr_props.update_dynamic_instances(&device, &queue, 29, &solved_boat_mats);
        }
        if !solved_crate_mats.is_empty() {
            solved_crate_mats.extend_from_slice(&resting_crate_mats);
            full_pbr_props.update_dynamic_instances(&device, &queue, 40, &solved_crate_mats);
        }

        let shadow_eye = target + sun_dir * (95.0 * 1.8);
        taa.reset();

        let encode_full_frame = |enc: &mut CommandEncoder,
                                 jitter_idx: u64,
                                 sim_t: f32,
                                 taa_state: &mut TaaState,
                                 pbr: &mut FluidFluxFullPbrProps,
                                 ptcl: &FluidParticlesGpu,
                                 cam_eye: Vec3,
                                 cam_target: Vec3| {
            let view = Mat4::look_at_rh(cam_eye, cam_target, Vec3::Y);
            let vp_unjittered = proj_unjittered * view;
            let forward = (cam_target - cam_eye).normalize();
            let cam_right = forward.cross(Vec3::Y).normalize();
            let cam_up = cam_right.cross(forward).normalize();
            let proj = jitter_proj(proj_unjittered, jitter_idx, width, height);
            let view_proj = proj * view;
            let eye_in_dry = !glass_scene.inverse_prims.is_empty()
                && eval_inverse_sdf_cpu(cam_eye.to_array(), &glass_scene.inverse_prims) < 0.35;
            let su = SceneUniform {
                view_proj: view_proj.to_cols_array_2d(),
                inv_view_proj: view_proj.inverse().to_cols_array_2d(),
                light_view_proj: light_vp.to_cols_array_2d(),
                eye_time: [cam_eye.x, cam_eye.y, cam_eye.z, sim_t],
                sun_surge: [sun_dir.x, sun_dir.y, sun_dir.z, 0.15],
                preset_meta: [
                    preset.id_f32(),
                    if preset.uses_ocean_ifft() { 1.0 } else { 0.0 },
                    1.0,
                    water_y,
                ],
                absorption: optics.absorption(),
                scatter: optics.scatter(),
                color_behind: optics.color_behind(),
                overlay: optics.overlay(),
                shore_absorption: optics.shore_absorption(),
                shore_scatter: optics.shore_scatter(),
                shore_behind: optics.shore_behind(),
                screen_dim: [
                    width as f32,
                    height as f32,
                    1.0 / width as f32,
                    1.0 / height as f32,
                ],
                flux_domain: [dom_x0, dom_z0, dom_size, cell_size],
                land_bounds,
                wf_meta: [
                    plunge_pos.x,
                    plunge_pos.y,
                    plunge_pos.z,
                    1.0 / SHADOW_MAP_SIZE as f32,
                ],
                flux_domain_ext: [
                    flux_setup.center_xz[0],
                    flux_setup.center_xz[1],
                    flux_setup.size_xz[0],
                    flux_setup.size_xz[1],
                ],
                flux_flags: [
                    if flux_setup.u_along_neg_z { 1.0 } else { 0.0 },
                    flux_setup.cell_size_m,
                    flux_setup.top_y_m,
                    (jitter_idx % 16) as f32,
                ],
                ripple_window: [rip_orig[0], rip_orig[1], rip_inv_area, rip_res],
                cam_dry_flags: [
                    if eye_in_dry { 1.0 } else { 0.0 },
                    if glass_scene.inverse_prims.is_empty() {
                        0.0
                    } else {
                        1.0
                    },
                    if preset == Preset::Section { 1.0 } else { 0.0 },
                    preset.look_variant(),
                ],
            };
            queue.write_buffer(&scene_u_buf, 0, bytemuck::bytes_of(&su));
            pbr.update_frame_uniforms(
                &queue,
                view_proj,
                light_vp,
                cam_eye,
                sim_t,
                sun_dir,
                pbr_water_y,
                plunge_pos,
                if preset == Preset::Waterfall {
                    22.0
                } else {
                    0.0
                },
            );
            flux_normal_gpu.encode_generate(&queue, enc, 1.0, flux_setup.cell_size_m);
            flux_caustics_gpu.encode_step(&queue, enc, sun_dir.to_array(), sim_t, 2.2, 1.45);

            // Stage -1: Nanite GPU Cluster-DAG Frustum + Backface Normal-Cone + Watertight LOD + Hi-Z Occlusion Culling (Main + Shadow!)
            pbr.encode_nanite_cull(
                &queue, enc, view_proj, proj, cam_eye, width, height, light_vp, shadow_eye,
            );

            // Stage 0: 2048x2048 Directional Shadow Map Pass (Terrain + Nanite GPU-Culled Shadow Casters)
            {
                let mut rp = enc.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Shadow Pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &pbr.shadow_view,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(1.0),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(&terrain_shadow_pipe);
                rp.set_bind_group(0, &scene_bg, &[]);
                rp.set_vertex_buffer(0, t_vb.slice(..));
                rp.set_index_buffer(t_ib.slice(..), IndexFormat::Uint32);
                rp.draw_indexed(0..t_idx.len() as u32, 0, 0..1);

                pbr.draw_shadow_pass(&mut rp);
            }

            // Stage 1: Sky + Real Triplanar PBR Terrain + Full-Detail 4K PBR Nanite Props
            {
                let mut rp = enc.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Opaque PBR Pass"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Clear(Color::BLACK),
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(1.0),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(&sky_pipe);
                rp.set_bind_group(0, &scene_bg, &[]);
                rp.set_bind_group(1, &env_bg, &[]);
                rp.draw(0..3, 0..1);

                rp.set_pipeline(&terrain_pipe);
                rp.set_bind_group(0, &scene_bg, &[]);
                rp.set_bind_group(1, &env_bg, &[]);
                rp.set_vertex_buffer(0, t_vb.slice(..));
                rp.set_index_buffer(t_ib.slice(..), IndexFormat::Uint32);
                rp.draw_indexed(0..t_idx.len() as u32, 0, 0..1);

                pbr.draw_pbr_pass(&mut rp);
            }

            // Copy pre-water Color + Depth for depth-tested Snell refraction, 32-step SSR, soft waterfall, soft Niagara & GPU Hi-Z!
            enc.copy_texture_to_texture(hdr_tex.as_image_copy(), refract_tex.as_image_copy(), size);
            enc.copy_texture_to_texture(
                depth_tex.as_image_copy(),
                refract_depth_tex.as_image_copy(),
                size,
            );
            pbr.update_hiz(enc, &refract_depth_view);

            // Stage 2: FluidFlux Water (SSR + Depth-Tested Refraction + Underwater Snell's Window) + Waterfall + Niagara
            {
                let mut rp = enc.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Water + Waterfall + Niagara Pass"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(Operations {
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });

                rp.set_pipeline(&water_pipe);
                rp.set_bind_group(0, &scene_bg, &[]);
                rp.set_bind_group(1, &env_bg, &[]);
                rp.set_vertex_buffer(0, w_vb.slice(..));
                rp.set_index_buffer(w_ib.slice(..), IndexFormat::Uint32);
                rp.draw_indexed(0..w_idx.len() as u32, 0, 0..1);

                ptcl.encode_draw(
                    &mut rp,
                    &queue,
                    view_proj.to_cols_array_2d(),
                    cam_right.to_array(),
                    cam_up.to_array(),
                    sun_dir.to_array(),
                    HDR_FORMAT,
                    DEPTH_FORMAT,
                );
            }

            // Stage 2b: Verbatim M_FogVolumeGlass Translucent Underwater Tunnel / Dome / Cutaway Aquarium Glass!
            if let (Some(gvb), Some(gib)) = (&glass_vb, &glass_ib) {
                enc.copy_texture_to_texture(
                    hdr_tex.as_image_copy(),
                    refract_tex.as_image_copy(),
                    size,
                );
                enc.copy_texture_to_texture(
                    depth_tex.as_image_copy(),
                    refract_depth_tex.as_image_copy(),
                    size,
                );
                let mut rp = enc.begin_render_pass(&RenderPassDescriptor {
                    label: Some("M_FogVolumeGlass Pass"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(Operations {
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(&glass_pipe);
                rp.set_bind_group(0, &scene_bg, &[]);
                rp.set_bind_group(1, &env_bg, &[]);
                rp.set_vertex_buffer(0, gvb.slice(..));
                rp.set_index_buffer(gib.slice(..), IndexFormat::Uint32);
                rp.draw_indexed(0..glass_ic, 0, 0..1);
            }

            // Stage 2c: Narrow-Range Bilateral SSFR 3D Refractive Liquid Droplets over Waterfall Plunge Pool!
            if let Some((flip, ssfr, p_count)) = &flip_ssfr {
                enc.copy_texture_to_texture(
                    hdr_tex.as_image_copy(),
                    refract_tex.as_image_copy(),
                    size,
                );
                let ssfr_cam = FluidSsfrCamera::from_view_proj(view, proj, 0.15, 2500.0);
                ssfr.encode_ssfr_pass(
                    &device,
                    &queue,
                    enc,
                    flip.particle_buffer(),
                    *p_count,
                    &ssfr_cam,
                    &refract_view,
                    Some(&refract_depth_view),
                    &hdr_view,
                );
            }

            // Copy post-water Depth for TAA Reprojection, Underwater Beer-Lambert Volume & Volumetric God-Ray raymarch!
            enc.copy_texture_to_texture(
                depth_tex.as_image_copy(),
                final_depth_tex.as_image_copy(),
                size,
            );

            // Stage 2c: Halton-Jittered Flow-Aware YCoCg Variance-Clamped TAA Resolve!
            let taa_out_idx = taa_state.encode_resolve(
                &queue,
                enc,
                vp_unjittered,
                0.18,
                flux_setup.center_xz,
                flux_setup.size_xz,
                flux_setup.u_along_neg_z,
                preset.id_f32(),
                water_y,
                1.0,
            );

            // Stage 3: Gorge Volumetric Mist + Underwater Volume + Shadowed God Rays + GTAO + RCAS + AgX Filmic Tonemap -> Rgba8Unorm
            {
                let mut rp = enc.begin_render_pass(&RenderPassDescriptor {
                    label: Some("AgX Post"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &out_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Clear(Color::BLACK),
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                rp.set_pipeline(&post_pipe);
                rp.set_bind_group(0, &post_bgs[taa_out_idx], &[]);
                rp.draw(0..3, 0..1);
            }
        };

        // Accumulate 7 Halton-jittered LIVE-STEPPING flow-aware TAA frames (advancing sim_t, particles, IFFT, curl),
        // then benchmark the 8th warmed-up GPU frame cleanly!
        for j in 0..7u64 {
            let sim_t = CAPTURE_SIM_T + (j as f32) * FIXED_SIM_DT;
            coast_curl.step_and_upload(&device, &queue, sim_t);
            particles.step_substeps(&device, &queue, FIXED_SIM_DT, 1);
            if preset.uses_ocean_ifft() {
                ifft_sel.step_gpu(&device, &queue, sim_t, FIXED_SIM_DT);
            }
            let mut warm = device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("TAA Warmup"),
            });
            encode_full_frame(
                &mut warm,
                j,
                sim_t,
                &mut taa,
                &mut full_pbr_props,
                &particles,
                eye,
                target,
            );
            queue.submit([warm.finish()]);
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(15)),
            });
        }

        let t0 = Instant::now();
        let sim_t_final = CAPTURE_SIM_T + 7.0 * FIXED_SIM_DT;
        coast_curl.step_and_upload(&device, &queue, sim_t_final);
        if preset.uses_ocean_ifft() {
            ifft_sel.step_gpu(&device, &queue, sim_t_final, FIXED_SIM_DT);
        }
        let mut enc = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("FluidFlux v2 Frame"),
        });
        encode_full_frame(
            &mut enc,
            7,
            sim_t_final,
            &mut taa,
            &mut full_pbr_props,
            &particles,
            eye,
            target,
        );
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(15)),
        });
        let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut copy_enc = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Readback"),
        });
        copy_enc.copy_texture_to_buffer(
            out_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            size,
        );
        queue.submit([copy_enc.finish()]);
        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(15)),
        });
        rx.recv()
            .map_err(|e| format!("{e}"))?
            .map_err(|e| format!("{e:?}"))?;
        let mapped = slice.get_mapped_range().map_err(|e| format!("{e:?}"))?;
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height as usize {
            let start = row * padded_bpr as usize;
            rgba.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
        }
        drop(mapped);
        readback_buf.unmap();

        // Live non-blocking 10x10 FluxAsyncQueryRing + 12-WAV FluidFluxSpatialAudio verification!
        let mut audio_wavs_loaded = 0usize;
        let mut audio_rms = 0.0_f32;
        if let Ok(mut async_ring) = FluxAsyncQueryRing::new(&device, &flux_setup.solver) {
            let mut qpts = Vec::with_capacity(100);
            let mut qpos = Vec::with_capacity(100);
            let span = 60.0_f32;
            for gy in 0..10 {
                for gx in 0..10 {
                    let wx = eye.x + ((gx as f32 + 0.5) / 10.0 - 0.5) * span;
                    let wz = eye.z + ((gy as f32 + 0.5) / 10.0 - 0.5) * span;
                    let (u, v) = if flux_setup.u_along_neg_z {
                        (
                            (0.5 - (wz - flux_setup.center_xz[1]) / flux_setup.size_xz[1])
                                .clamp(0.0, 1.0),
                            (0.5 + (wx - flux_setup.center_xz[0]) / flux_setup.size_xz[0])
                                .clamp(0.0, 1.0),
                        )
                    } else {
                        (
                            ((wx - dom_x0) / dom_size).clamp(0.0, 1.0),
                            ((wz - dom_z0) / dom_size).clamp(0.0, 1.0),
                        )
                    };
                    qpts.push(FluxAsyncQueryPoint {
                        uv: [u, v],
                        tag: (gy * 10 + gx) as u32,
                        pad: 0,
                    });
                    qpos.push(Vec3::new(wx, water_y, wz));
                }
            }
            async_ring.submit_queries(&device, &queue, &flux_setup.solver, &qpts, 1);
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(2)),
            });
            if let Some(res) = async_ring.poll_nonblocking(&device) {
                let mut mixer = FluidFluxSpatialAudio::with_default_bank();
                audio_wavs_loaded = mixer.bank.loaded_from_disk.iter().filter(|&&b| b).count();
                mixer.set_listener(
                    AudioListener3D {
                        position: eye,
                        forward: (target - eye).normalize_or(Vec3::NEG_Z),
                        up: Vec3::Y,
                        velocity: Vec3::ZERO,
                    },
                    eye.y - water_y,
                );
                let cells: Vec<FluidAudioCellSample> = res
                    .iter()
                    .zip(qpos.iter())
                    .map(|(r, &wp)| {
                        let spd_mps = r.vel_xy[0].hypot(r.vel_xy[1]) * cell_size;
                        let depth_m = (r.water_depth_cm * 0.01).max(0.0);
                        let wf = if preset == Preset::Waterfall {
                            1.0 - smoothstep(4.0, 24.0, wp.distance(plunge_pos))
                        } else {
                            0.0
                        };
                        FluidAudioCellSample {
                            world_pos: Vec3::new(wp.x, r.surface_z_cm * 0.01, wp.z),
                            flow_speed_mps: spd_mps,
                            foam_density: (spd_mps * 0.25).clamp(0.0, 1.0),
                            depth_m,
                            waterfall_factor: wf,
                        }
                    })
                    .collect();
                mixer.update_from_grid(&cells);
                let mut pcm = vec![[0.0_f32; 2]; 512];
                mixer.render_stereo(&mut pcm);
                let energy: f32 = pcm.iter().map(|[l, r]| l * l + r * r).sum();
                audio_rms = (energy / (pcm.len() as f32 * 2.0)).sqrt();
            }
        }

        let nanite_vis = full_pbr_props.readback_nanite_visible_clusters(&device, &queue);
        let out_path = out_dir.join(format!("v2_{}.png", preset.map_name()));
        image::save_buffer(&out_path, &rgba, width, height, image::ColorType::Rgba8)
            .map_err(|e| format!("save {}: {e}", out_path.display()))?;
        println!(
            "[CAPTURE v2] {} ({}x{}, gpu={:.2} ms / {:.0} FPS, full_pbr_tris={}, nanite_clusters={}/{}, real_mat_pairs={}, flip_ssfr={}, audio_wavs={}/12 rms={:.4})",
            out_path.display(),
            width,
            height,
            gpu_ms,
            1000.0 / gpu_ms.max(0.01),
            full_pbr_props.total_triangles_drawn,
            nanite_vis,
            full_pbr_props.nanite_clusters_total,
            full_pbr_props.real_material_pairs_loaded,
            flip_ssfr.is_some(),
            audio_wavs_loaded,
            audio_rms,
        );

        // Multi-angle UE 5.9 & Windows FluidFlux 3.0 oracle captures:
        // - `FluxWaterfallMap_cliff_lip` (exact UE 5.9 cliff_lip camera pose)
        // - `FluxWaterfallMap_plunge_pool` (Windows win_waterfall_140s / 110s low-angle glassy plunge-pool reflection!)
        // - `FluxIslandMap_tunnel` (exact UE 5.9 dry underwater glass tunnel)
        let extra_poses: Vec<(&str, Vec3, Vec3)> = match preset {
            Preset::Waterfall => vec![
                (
                    "v2_FluxWaterfallMap_cliff_lip.png",
                    Vec3::new(-56.0, 22.0, -18.0),
                    Vec3::new(-30.0, -14.0, 28.0),
                ),
                (
                    "v2_FluxWaterfallMap_plunge_pool.png",
                    Vec3::new(-35.5, -26.8, 76.2),
                    Vec3::new(-37.1, -21.0, 18.0),
                ),
            ],
            Preset::Island => vec![(
                "v2_FluxIslandMap_tunnel.png",
                Vec3::new(14.757, -5.631, -4.121),
                Vec3::new(17.226, -5.434, 5.522),
            )],
            _ => Vec::new(),
        };
        for (extra_name, lip_eye, lip_target) in extra_poses {
            taa.reset();
            for j in 0..8u64 {
                let mut lip_enc = device.create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("Dual-Angle Frame"),
                });
                encode_full_frame(
                    &mut lip_enc,
                    j,
                    CAPTURE_SIM_T,
                    &mut taa,
                    &mut full_pbr_props,
                    &particles,
                    lip_eye,
                    lip_target,
                );
                queue.submit([lip_enc.finish()]);
                let _ = device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(15)),
                });
            }
            let mut copy_lip = device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Dual-Angle Readback"),
            });
            copy_lip.copy_texture_to_buffer(
                out_tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(height),
                    },
                },
                size,
            );
            queue.submit([copy_lip.finish()]);
            let slice_l = readback_buf.slice(..);
            let (tx_l, rx_l) = std::sync::mpsc::channel();
            slice_l.map_async(MapMode::Read, move |r| {
                let _ = tx_l.send(r);
            });
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(15)),
            });
            rx_l.recv()
                .map_err(|e| format!("{e}"))?
                .map_err(|e| format!("{e:?}"))?;
            let mapped_l = slice_l.get_mapped_range().map_err(|e| format!("{e:?}"))?;
            let mut rgba_l = Vec::with_capacity((width * height * 4) as usize);
            for row in 0..height as usize {
                let start = row * padded_bpr as usize;
                rgba_l.extend_from_slice(&mapped_l[start..start + unpadded_bpr as usize]);
            }
            drop(mapped_l);
            readback_buf.unmap();
            let lip_path = out_dir.join(extra_name);
            image::save_buffer(&lip_path, &rgba_l, width, height, image::ColorType::Rgba8)
                .map_err(|e| format!("save {}: {e}", lip_path.display()))?;
            println!(
                "[CAPTURE v2] {} ({}x{}, multi-angle oracle)",
                lip_path.display(),
                width,
                height
            );
        }

        // Real-time multi-frame motion proof (`--verify-motion`): step 30 real GPU frames (0.50 s) of
        // SWE + IFFT + Niagara particles + plunge-pool ripples
        // and prove vigorous non-frozen real-time liquid motion!
        if verify_motion && matches!(preset, Preset::Waterfall | Preset::Ocean) {
            taa.reset();
            for step_m in 0..30u32 {
                let sim_t_m = CAPTURE_SIM_T + (8.0 + step_m as f32) * FIXED_SIM_DT;
                let frame_mods = prepare_frame_modifiers(
                    &flux_setup.base_mods,
                    preset,
                    sim_t_m,
                    flux_setup.u_along_neg_z,
                    dom_size,
                    0.0,
                );
                flux_setup.solver.set_modifiers(&queue, &frame_mods);
                flux_setup.solver.step(&device, &queue, 3, step_m % 10 == 0);
                coast_curl.step_and_upload(&device, &queue, sim_t_m);
                if preset.uses_ocean_ifft() {
                    ifft_sel.step_gpu(&device, &queue, sim_t_m, FIXED_SIM_DT);
                }
                particles.step_substeps(&device, &queue, 1.0 / 60.0, 1);
                if let Some(site) = wf_site {
                    let imp = site.plunge_pool_pos;
                    let phase = sim_t_m * 3.1;
                    for (ci, cx) in [-6.8_f32, -3.2, 0.0, 3.4, 6.8].iter().enumerate() {
                        let pulse = 0.28 + 0.16 * (phase + ci as f32 * 1.4).sin().abs();
                        ripple_gpu.inject_sphere_ripple(
                            [imp[0] + *cx, imp[2] + 0.8],
                            1.55,
                            pulse,
                            0.24,
                        );
                    }
                }
                let mut m_enc = device.create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("Motion Step"),
                });
                let wet_idx = if flux_setup.solver.wet_ping_is_current() {
                    0
                } else {
                    1
                };
                {
                    let mut cp = m_enc.begin_compute_pass(&Default::default());
                    cp.set_pipeline(&blit_pipe);
                    cp.set_bind_group(0, &flux_setup.blit_bgs[wet_idx], &[]);
                    cp.dispatch_workgroups(
                        flux_setup.grid_w.div_ceil(8),
                        flux_setup.grid_h.div_ceil(8),
                        1,
                    );
                }
                ripple_gpu.encode_step(&queue, &mut m_enc);
                flux_normal_gpu.encode_generate(&queue, &mut m_enc, 1.0, flux_setup.cell_size_m);
                flux_caustics_gpu.encode_step(
                    &queue,
                    &mut m_enc,
                    sun_dir.to_array(),
                    sim_t_m,
                    2.2,
                    1.45,
                );
                if step_m >= 22 {
                    encode_full_frame(
                        &mut m_enc,
                        (step_m - 22) as u64,
                        sim_t_m,
                        &mut taa,
                        &mut full_pbr_props,
                        &particles,
                        eye,
                        target,
                    );
                }
                queue.submit([m_enc.finish()]);
                let _ = device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(15)),
                });
            }
            let mut copy_m = device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Motion Readback"),
            });
            copy_m.copy_texture_to_buffer(
                out_tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(height),
                    },
                },
                size,
            );
            queue.submit([copy_m.finish()]);
            let slice_m = readback_buf.slice(..);
            let (tx_m, rx_m) = std::sync::mpsc::channel();
            slice_m.map_async(MapMode::Read, move |r| {
                let _ = tx_m.send(r);
            });
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(15)),
            });
            rx_m.recv()
                .map_err(|e| format!("{e}"))?
                .map_err(|e| format!("{e:?}"))?;
            let mapped_m = slice_m.get_mapped_range().map_err(|e| format!("{e:?}"))?;
            let mut rgba_m = Vec::with_capacity((width * height * 4) as usize);
            for row in 0..height as usize {
                let start = row * padded_bpr as usize;
                rgba_m.extend_from_slice(&mapped_m[start..start + unpadded_bpr as usize]);
            }
            drop(mapped_m);
            readback_buf.unmap();
            let mut sq_sum = 0.0_f64;
            let mut changed_px = 0u64;
            let total_px = (width * height) as u64;
            for px_i in 0..total_px as usize {
                let o = px_i * 4;
                let dr = (rgba_m[o] as f64 - rgba[o] as f64) / 255.0;
                let dg = (rgba_m[o + 1] as f64 - rgba[o + 1] as f64) / 255.0;
                let db = (rgba_m[o + 2] as f64 - rgba[o + 2] as f64) / 255.0;
                let d2 = (dr * dr + dg * dg + db * db) / 3.0;
                sq_sum += d2;
                if d2.sqrt() > 0.025 {
                    changed_px += 1;
                }
            }
            let rms_delta = (sq_sum / total_px.max(1) as f64).sqrt();
            let pct_changed = (changed_px as f64 / total_px.max(1) as f64) * 100.0;
            let motion_path = out_dir.join(format!("v2_{}_t050.png", preset.map_name()));
            image::save_buffer(
                &motion_path,
                &rgba_m,
                width,
                height,
                image::ColorType::Rgba8,
            )
            .map_err(|e| format!("save {}: {e}", motion_path.display()))?;
            println!(
                "[MOTION VERIFY] {} dt=0.50s (30 real GPU steps): rms_delta={:.4}, active_px={:.1}% -> {}",
                preset.map_name(),
                rms_delta,
                pct_changed,
                motion_path.display(),
            );
            if rms_delta < 0.012 {
                return Err(format!(
                    "Motion verification failed on {}: rms_delta={:.4} < 0.012 (water looks frozen!)",
                    preset.map_name(),
                    rms_delta,
                ));
            }
        }
    }

    Ok(())
}

// ============================================================================
// 6. Live Interactive 60-120 FPS Metal Windowed Showcase (`--interactive`)
//    Controls: WASD + Q/E move (dive underwater!), Shift sprint, LMB-drag look,
//    1-5 switch maps (Waterfall/Coastline/Beach/River/Underwater), Y Flood Surge,
//    Space interactive SWE splash impulse.
// ============================================================================

struct InteractiveSceneState {
    preset: Preset,
    dom_x0: f32,
    dom_z0: f32,
    dom_size: f32,
    cell_size: f32,
    water_y: f32,
    wf_site: Option<WaterfallCliffSite>,
    land_bounds: [f32; 4],
    terrain: Option<Arc<FplHeightfield>>,
    flux: FluxDomainSetup,
    coast_curl: LiveCoastlineCurl,
    async_ring: Option<FluxAsyncQueryRing>,
    audio_qpos: Vec<Vec3>,
    particles: FluidParticlesGpu,
    flip_ssfr: Option<(FluidFlipGpu, FluidSsfrGpu, u32)>,
    flip_frame_counter: u32,
    boats: Vec<FloatingRigidBody>,
    crates: Vec<FloatingRigidBody>,
    gpu_boat_samples: Vec<(f32, [f32; 2])>,
    gpu_crate_samples: Vec<(f32, [f32; 2])>,
    gpu_avatar_sample: Option<(f32, [f32; 2])>,
    buoyancy_qtags: Vec<u32>,
    static_manny_mat: Option<Mat4>,
    inverse_prims: Vec<FluxInverseVolumePrimitive>,
    _inverse_mask_gpu: FluxInverseMaskGpu,
    ripple_gpu: FluxInteractionRippleGpu,
    flux_normal_gpu: FluxNormalMapGpu,
    flux_caustics_gpu: FluxCausticsGpu,
    glass_vb: Option<Buffer>,
    glass_ib: Option<Buffer>,
    glass_ic: u32,
    t_vb: Buffer,
    t_ib: Buffer,
    t_ic: u32,
    w_vb: Buffer,
    w_ib: Buffer,
    w_ic: u32,
    scene_bg: BindGroup,
}

struct InteractiveApp {
    cache: SceneCache,
    window: Option<Arc<Window>>,
    surface: Option<Surface<'static>>,
    surface_cfg: Option<SurfaceConfiguration>,
    device: Option<Device>,
    queue: Option<Queue>,
    env_tex: Option<FluidFluxEnvTextures>,
    splash_rgba: Option<(Vec<u8>, u32, u32)>,
    foam_rgba: Option<(Vec<u8>, u32, u32)>,
    full_pbr_props: Option<FluidFluxFullPbrProps>,
    ifft_ocean: Option<IfftOceanGpu>,
    blit_bgl: Option<BindGroupLayout>,
    blit_pipe: Option<ComputePipeline>,
    scene_bgl: Option<BindGroupLayout>,
    env_bg: Option<BindGroup>,
    sky_pipe: Option<RenderPipeline>,
    terrain_shadow_pipe: Option<RenderPipeline>,
    terrain_pipe: Option<RenderPipeline>,
    water_pipe: Option<RenderPipeline>,
    glass_pipe: Option<RenderPipeline>,
    post_bgl: Option<BindGroupLayout>,
    post_pipe: Option<RenderPipeline>,
    post_bgs: Option<[BindGroup; 2]>,
    taa: Option<TaaState>,
    lin_samp: Option<Sampler>,
    repeat_samp: Option<Sampler>,
    hdr_tex: Option<Texture>,
    hdr_view: Option<TextureView>,
    refract_tex: Option<Texture>,
    refract_view: Option<TextureView>,
    depth_tex: Option<Texture>,
    depth_view: Option<TextureView>,
    refract_depth_tex: Option<Texture>,
    refract_depth_view: Option<TextureView>,
    final_depth_tex: Option<Texture>,
    final_depth_view: Option<TextureView>,
    scene_u_buf: Option<Buffer>,
    scene: Option<InteractiveSceneState>,
    eye: Vec3,
    yaw: f32,
    pitch: f32,
    avatar: SwimmingAvatarController,
    third_person_avatar: bool,
    keys: HashSet<KeyCode>,
    lmb_down: bool,
    last_cursor: Option<(f64, f64)>,
    sim_time: f32,
    surge_timer: f32,
    pending_splash: bool,
    last_frame: Instant,
    fps_accum: f32,
    fps_frames: u32,
    audio_driver: Option<CpalAudioDriver>,
    spatial_audio: Option<FluidFluxSpatialAudio>,
    audio_frame_id: u64,
    was_underwater: bool,
}

impl InteractiveApp {
    fn new(cache: SceneCache) -> Self {
        let (eye, target) = Preset::Waterfall.camera_pose();
        let d = (target - eye).normalize();
        Self {
            cache,
            window: None,
            surface: None,
            surface_cfg: None,
            device: None,
            queue: None,
            env_tex: None,
            splash_rgba: None,
            foam_rgba: None,
            full_pbr_props: None,
            ifft_ocean: None,
            blit_bgl: None,
            blit_pipe: None,
            scene_bgl: None,
            env_bg: None,
            sky_pipe: None,
            terrain_shadow_pipe: None,
            terrain_pipe: None,
            water_pipe: None,
            glass_pipe: None,
            post_bgl: None,
            post_pipe: None,
            post_bgs: None,
            taa: None,
            lin_samp: None,
            repeat_samp: None,
            hdr_tex: None,
            hdr_view: None,
            refract_tex: None,
            refract_view: None,
            depth_tex: None,
            depth_view: None,
            refract_depth_tex: None,
            refract_depth_view: None,
            final_depth_tex: None,
            final_depth_view: None,
            scene_u_buf: None,
            scene: None,
            eye,
            yaw: d.x.atan2(d.z),
            pitch: d.y.asin(),
            avatar: SwimmingAvatarController::new(eye),
            third_person_avatar: false,
            keys: HashSet::new(),
            lmb_down: false,
            last_cursor: None,
            sim_time: 2.4,
            surge_timer: 0.0,
            pending_splash: false,
            last_frame: Instant::now(),
            fps_accum: 0.0,
            fps_frames: 0,
            audio_driver: None,
            spatial_audio: None,
            audio_frame_id: 0,
            was_underwater: false,
        }
    }

    fn load_preset(&mut self, preset: Preset) {
        let (Some(device), Some(queue)) = (self.device.as_ref(), self.queue.as_ref()) else {
            return;
        };
        let Some(full_pbr_props) = self.full_pbr_props.as_mut() else {
            return;
        };
        let Some(map_idx) = self
            .cache
            .world
            .maps
            .iter()
            .position(|m| m.name == preset.world_map_name())
        else {
            return;
        };
        let terrain = self.cache.world.maps[map_idx]
            .terrain
            .as_ref()
            .and_then(|tr| self.cache.terrains.get(&tr.fpl_file).cloned());
        let (dom_center, cell_size, water_y, wf_site) = preset.domain_spec();
        let dom_size = (FLUX_DIM as f32) * cell_size;
        let dom_x0 = dom_center[0] - dom_size * 0.5;
        let dom_z0 = dom_center[1] - dom_size * 0.5;

        let glass_scene =
            extract_glass_and_inverse_volumes(&mut self.cache, map_idx, preset, water_y);
        let mut placements: Vec<(u32, Mat4)> = Vec::new();
        let mut boats: Vec<FloatingRigidBody> = Vec::new();
        let mut crates: Vec<FloatingRigidBody> = Vec::new();
        for act in &self.cache.world.maps[map_idx].actors {
            for part in &act.parts {
                if part.hidden {
                    continue;
                }
                let Some(mid) = part.mesh_id else { continue };
                if !should_render_part(&act.class, mid) {
                    continue;
                }
                if let Some(insts) = &part.instances {
                    for inst in insts {
                        placements.push((mid, Mat4::from_cols_array(&inst.matrix_fp)));
                    }
                } else if let Some(tr) = &part.transform {
                    let m = Mat4::from_cols_array(&tr.matrix_fp);
                    let pos0 = m.w_axis.truncate();
                    if pos0.length() > 2_000.0 {
                        continue;
                    }
                    let in_dry_vol = !glass_scene.inverse_prims.is_empty()
                        && eval_inverse_sdf_cpu(pos0.to_array(), &glass_scene.inverse_prims) < 1.0;
                    let beached_dry = preset == Preset::Island && pos0.y > water_y + 0.25;
                    if mid == 29 && !in_dry_vol && !beached_dry {
                        let mut b = FloatingRigidBody::boat_from_matrix(m, water_y);
                        b.state.position.y = water_y - 0.39;
                        boats.push(b);
                    } else if mid == 40 && !in_dry_vol && !beached_dry {
                        let mut c = FloatingRigidBody::crate_from_matrix(m, water_y);
                        c.state.position.y = water_y - 0.10;
                        crates.push(c);
                    }
                    placements.push((mid, m));
                }
            }
        }
        for fm in
            build_fish_school_transforms(preset, water_y, self.sim_time, &glass_scene.inverse_prims)
        {
            placements.push((52, fm));
        }
        for km in build_underwater_kelp_transforms(preset, terrain.as_deref(), water_y) {
            placements.push((115, km));
        }
        full_pbr_props.clear_instances();
        full_pbr_props.remove_mesh(9000);
        full_pbr_props.remove_mesh(MESH_ID_MANNY_SHELL);
        full_pbr_props.remove_mesh(MESH_ID_MANNY_JOINTS);
        if let Some((fp, fn_, fu, fi)) = &glass_scene.frame_mesh {
            full_pbr_props.ensure_mesh_uploaded(device, queue, 9000, fp, fn_, fu, fi);
            full_pbr_props.push_instance(9000, Mat4::IDENTITY);
        }
        let manny_pose_init = preset_manny_placement(preset, terrain.as_deref(), water_y);
        let manny_meshes =
            build_manny_meshes(manny_pose_init.map_or(MannyPose::Wading, |(p, _, _)| p));
        full_pbr_props.ensure_mesh_uploaded(
            device,
            queue,
            MESH_ID_MANNY_SHELL,
            &manny_meshes.shell.positions,
            &manny_meshes.shell.normals,
            &manny_meshes.shell.uvs,
            &manny_meshes.shell.indices,
        );
        full_pbr_props.ensure_mesh_uploaded(
            device,
            queue,
            MESH_ID_MANNY_JOINTS,
            &manny_meshes.joints.positions,
            &manny_meshes.joints.normals,
            &manny_meshes.joints.uvs,
            &manny_meshes.joints.indices,
        );
        let static_manny_mat = manny_pose_init.map(|(_, m, _)| m);
        let init_manny =
            static_manny_mat.unwrap_or_else(|| Mat4::from_translation(Vec3::new(0.0, -500.0, 0.0)));
        full_pbr_props.push_instance(MESH_ID_MANNY_SHELL, init_manny);
        full_pbr_props.push_instance(MESH_ID_MANNY_JOINTS, init_manny);
        for &(mid, mat) in &placements {
            if let Some(exact) = self.cache.exact_mesh(mid) {
                full_pbr_props.ensure_mesh_uploaded(
                    device,
                    queue,
                    mid,
                    &exact.positions,
                    &exact.normals,
                    &exact.uvs,
                    &exact.indices,
                );
                full_pbr_props.push_instance(mid, mat);
            }
        }

        let glass_vb = if !glass_scene.glass_verts.is_empty() {
            Some(device.create_buffer_init(&BufferInitDescriptor {
                label: Some("Interactive Glass VB"),
                contents: bytemuck::cast_slice(&glass_scene.glass_verts),
                usage: BufferUsages::VERTEX,
            }))
        } else {
            None
        };
        let glass_ib = if !glass_scene.glass_idx.is_empty() {
            Some(device.create_buffer_init(&BufferInitDescriptor {
                label: Some("Interactive Glass IB"),
                contents: bytemuck::cast_slice(&glass_scene.glass_idx),
                usage: BufferUsages::INDEX,
            }))
        } else {
            None
        };
        let glass_ic = glass_scene.glass_idx.len() as u32;

        let land_bounds = if let Some(hf) = &terrain {
            hf.world_bounds()
        } else if matches!(preset, Preset::Ocean | Preset::InverseTube) {
            [
                dom_center[0] - 240.0,
                dom_center[0] + 240.0,
                dom_center[1] - 240.0,
                dom_center[1] + 240.0,
            ]
        } else {
            [dom_x0, dom_x0 + dom_size, dom_z0, dom_z0 + dom_size]
        };
        let (lw, lh) = if terrain.is_some() {
            (512u32, 512u32)
        } else {
            (256u32, 256u32)
        };
        let land_data = if let Some(hf) = &terrain {
            hf.build_gpu_grid(land_bounds, lw, lh)
        } else {
            let [x0, x1, z0, z1] = land_bounds;
            let mut out = Vec::with_capacity((lw * lh) as usize);
            for iz in 0..lh {
                let z = z0 + (iz as f32 / (lh - 1).max(1) as f32) * (z1 - z0);
                for ix in 0..lw {
                    let x = x0 + (ix as f32 / (lw - 1).max(1) as f32) * (x1 - x0);
                    out.push(procedural_basin_floor(preset, x, z, water_y));
                }
            }
            out
        };
        let land_tex = device.create_texture(&TextureDescriptor {
            label: Some("Interactive Land R32F"),
            size: Extent3d {
                width: lw,
                height: lh,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R32Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            land_tex.as_image_copy(),
            bytemuck::cast_slice(&land_data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(lw * 4),
                rows_per_image: Some(lh),
            },
            Extent3d {
                width: lw,
                height: lh,
                depth_or_array_layers: 1,
            },
        );
        let land_view = land_tex.create_view(&Default::default());

        let mut init_cells = Vec::with_capacity((FLUX_DIM * FLUX_DIM) as usize);
        for cz in 0..FLUX_DIM {
            for cx in 0..FLUX_DIM {
                let x = dom_x0 + (cx as f32 + 0.5) * cell_size;
                let z = dom_z0 + (cz as f32 + 0.5) * cell_size;
                let th = if let Some(hf) = &terrain {
                    hf.sample_clamped(x, z)
                } else {
                    procedural_basin_floor(preset, x, z, water_y)
                };
                let (wd, vx, vz, fm) = match preset {
                    Preset::Waterfall => {
                        let site = wf_site.expect("site");
                        if z > site.cliff_lip_pos[2] + 4.0 {
                            let d_pl =
                                (x - site.plunge_pool_pos[0]).hypot(z - site.plunge_pool_pos[2]);
                            let plunge_fm = (1.0 - smoothstep(2.0, 14.0, d_pl)) * 0.85;
                            ((water_y - th).max(0.0), 0.0, 0.45, plunge_fm)
                        } else {
                            (0.0, 0.0, 0.0, 0.0)
                        }
                    }
                    Preset::RiverDynamic | Preset::RiverStatic => {
                        let surf = water_y - (z + 25.0) * 0.022;
                        let wd = (surf - th).max(0.0);
                        let fm = if wd > 0.02 {
                            0.10 + 0.14 * smoothstep(0.0, 0.6, 0.6 - wd)
                        } else {
                            0.0
                        };
                        (wd, 0.15, if wd > 0.02 { 2.4 } else { 0.0 }, fm)
                    }
                    _ => {
                        let wd = (water_y - th).max(0.0);
                        let fm = if wd > 0.01 && wd < 0.45 {
                            (1.0 - wd / 0.45) * 0.35
                        } else {
                            0.0
                        };
                        (wd, 0.0, 0.0, fm)
                    }
                };
                init_cells.push(GpuFluxCell {
                    terrain_height: th,
                    water_depth: wd,
                    vel_x: vx,
                    vel_z: vz,
                    foam_density: fm,
                    wetness_mask: if wd > 0.01 { 1.0 } else { 0.0 },
                    obstacle_mask: 0.0,
                    breaking_crest: 0.0,
                });
            }
        }

        let mut coast_curl = LiveCoastlineCurl::new(
            device,
            queue,
            preset,
            &init_cells,
            cell_size,
            water_y,
            self.sim_time,
        );

        let mut rock_tris = Vec::new();
        for &(mid, mat) in &placements {
            if !matches!(mid, 132 | 136 | 140 | 226) {
                continue;
            }
            let Some(exact) = self.cache.exact_mesh(mid) else {
                continue;
            };
            let tri_count = exact.indices.len() / 3;
            let step_t = if tri_count > 12_000 { 2 } else { 1 };
            let mut ti = 0;
            while ti < tri_count {
                let p0 = mat.transform_point3(Vec3::from_array(
                    exact.positions[exact.indices[ti * 3] as usize],
                ));
                let p1 = mat.transform_point3(Vec3::from_array(
                    exact.positions[exact.indices[ti * 3 + 1] as usize],
                ));
                let p2 = mat.transform_point3(Vec3::from_array(
                    exact.positions[exact.indices[ti * 3 + 2] as usize],
                ));
                if p0.x.max(p1.x).max(p2.x) >= dom_x0
                    && p0.x.min(p1.x).min(p2.x) <= dom_x0 + dom_size
                    && p0.z.max(p1.z).max(p2.z) >= dom_z0
                    && p0.z.min(p1.z).min(p2.z) <= dom_z0 + dom_size
                {
                    rock_tris.push((p0.to_array(), p1.to_array(), p2.to_array()));
                }
                ti += step_t;
            }
        }
        if !rock_tris.is_empty() {
            bake_mesh_heights_into_swe_bed(
                &mut init_cells,
                FLUX_DIM,
                FLUX_DIM,
                dom_x0,
                dom_z0,
                cell_size,
                &rock_tris,
            );
        }

        let blit_bgl = self.blit_bgl.as_ref().unwrap();
        let mut flux = build_exact_flux_for_preset(
            device,
            queue,
            preset,
            &init_cells,
            cell_size,
            dom_x0,
            dom_z0,
            dom_size,
            water_y,
            wf_site,
            blit_bgl,
        );
        // Warm up live SWE with unsteady upstream waterfall surge & blit NormalHeight/State/Foam immediately!
        for step in 0..flux.warmup_iters {
            let t = step as f32 * 0.08;
            let frame_mods = prepare_frame_modifiers(
                &flux.base_mods,
                preset,
                t,
                flux.u_along_neg_z,
                dom_size,
                0.0,
            );
            flux.solver.set_modifiers(queue, &frame_mods);
            flux.solver
                .step(device, queue, FLUX_SUBSTEPS, step % 12 == 0);
        }
        blit_flux_outputs_sync(device, queue, self.blit_pipe.as_ref().unwrap(), &flux);
        coast_curl.step_and_upload(device, queue, self.sim_time);
        full_pbr_props.set_flux_wet_texture(
            device,
            &flux.flux_foam_view,
            flux.center_xz,
            flux.size_xz,
            flux.u_along_neg_z,
            flux.top_y_m,
        );

        let (surf_w, surf_h) = self
            .surface_cfg
            .as_ref()
            .map_or((1280, 720), |c| (c.width.max(640), c.height.max(360)));
        let (mut particles, flip_ssfr, flip_splashed) = init_preset_particles_and_flip(
            device,
            queue,
            preset,
            water_y,
            dom_center,
            dom_x0,
            dom_z0,
            cell_size,
            wf_site,
            &init_cells,
            &flux,
            self.splash_rgba.as_ref(),
            self.foam_rgba.as_ref(),
            self.refract_depth_view.as_ref(),
            surf_w,
            surf_h,
            12,
            12,
        );
        let _ = flip_splashed;

        let tn = if terrain.is_some() { 256 } else { 192 };
        let (t_verts, t_idx) = build_rect_grid(
            land_bounds[0],
            land_bounds[1],
            land_bounds[2],
            land_bounds[3],
            tn,
            tn,
            0.0,
        );
        let t_vb = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&t_verts),
            usage: BufferUsages::VERTEX,
        });
        let t_ib = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&t_idx),
            usage: BufferUsages::INDEX,
        });
        let (w_verts, w_idx) = build_preset_water_grid(
            preset,
            flux.u_along_neg_z,
            dom_x0,
            dom_z0,
            dom_size,
            land_bounds,
        );
        let w_vb = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&w_verts),
            usage: BufferUsages::VERTEX,
        });
        let w_ib = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&w_idx),
            usage: BufferUsages::INDEX,
        });

        let mut inverse_mask_gpu =
            FluxInverseMaskGpu::new(device, 256, 256).expect("FluxInverseMaskGpu");
        inverse_mask_gpu.update_volumes(
            queue,
            flux.center_xz,
            flux.size_xz,
            flux.u_along_neg_z,
            &glass_scene.inverse_prims,
        );
        {
            let mut inv_enc = device.create_command_encoder(&Default::default());
            inverse_mask_gpu.encode_rasterize(&mut inv_enc);
            queue.submit([inv_enc.finish()]);
        }
        let mut ripple_gpu =
            FluxInteractionRippleGpu::new(device, FluxInteractionRippleConfig::default())
                .expect("FluxInteractionRippleGpu");
        ripple_gpu.update_focus(wf_site.map_or(dom_center, |s| {
            [s.plunge_pool_pos[0], s.plunge_pool_pos[2] + 8.0]
        }));
        ripple_gpu.step(device, queue);

        let mut flux_normal_gpu =
            FluxNormalMapGpu::new(device, flux.grid_w, flux.grid_h).expect("FluxNormalMapGpu");
        flux_normal_gpu.bind_state(device, &flux.flux_state_view);
        let mut flux_caustics_gpu = FluxCausticsGpu::new(device, 256).expect("FluxCausticsGpu");
        flux_caustics_gpu.bind_normal_map(device, flux_normal_gpu.normal_view());
        {
            let mut nc_enc = device.create_command_encoder(&Default::default());
            flux_normal_gpu.encode_generate(queue, &mut nc_enc, 1.0, flux.cell_size_m);
            flux_caustics_gpu.encode_step(
                queue,
                &mut nc_enc,
                preset.sun_dir().to_array(),
                self.sim_time,
                2.2,
                1.45,
            );
            queue.submit([nc_enc.finish()]);
        }
        let scene_bg = create_scene_bind_group(
            device,
            "Interactive Scene BG",
            self.scene_bgl.as_ref().unwrap(),
            self.scene_u_buf.as_ref().unwrap(),
            &flux,
            self.lin_samp.as_ref().unwrap(),
            self.ifft_ocean.as_ref().unwrap(),
            self.repeat_samp.as_ref().unwrap(),
            self.refract_view.as_ref().unwrap(),
            self.refract_depth_view.as_ref().unwrap(),
            &land_view,
            &coast_curl.view,
            &inverse_mask_gpu,
            &ripple_gpu,
            &flux_normal_gpu,
            &flux_caustics_gpu,
        );

        let (mut eye, target) = preset.camera_pose();
        if preset == Preset::Underwater
            && let Some(hf) = &terrain
        {
            let floor_y = hf.sample_clamped(eye.x, eye.z);
            eye.y = eye.y.max(floor_y + 0.72).min(water_y - 0.85);
        }
        let d = (target - eye).normalize();
        self.eye = eye;
        self.yaw = d.x.atan2(d.z);
        self.pitch = d.y.asin().clamp(-1.45, 1.45);

        let sun_dir = preset.sun_dir();
        let light_vp = FluidFluxFullPbrProps::compute_sun_light_view_proj(target, sun_dir, 95.0);
        particles.set_shadow_map(
            device,
            queue,
            &full_pbr_props.shadow_view,
            &full_pbr_props.shadow_sampler,
            light_vp.to_cols_array_2d(),
        );
        let pbr_water_y = if preset == Preset::RiverDynamic {
            water_y - 0.72
        } else {
            water_y
        };
        let plunge_pos = wf_site.map_or(Vec3::ZERO, |s| Vec3::from_array(s.plunge_pool_pos));
        full_pbr_props.upload_frame(
            device,
            queue,
            Mat4::IDENTITY,
            light_vp,
            eye,
            self.sim_time,
            sun_dir,
            pbr_water_y,
            plunge_pos,
            if preset == Preset::Waterfall {
                22.0
            } else {
                0.0
            },
        );

        let async_ring = FluxAsyncQueryRing::new(device, &flux.solver).ok();
        self.avatar = SwimmingAvatarController::new(eye);
        self.was_underwater = eye.y < water_y;
        if let (Some(taa), Some(hdr_v), Some(fd_v), Some(rd_v), Some(ls)) = (
            self.taa.as_mut(),
            self.hdr_view.as_ref(),
            self.final_depth_view.as_ref(),
            self.refract_depth_view.as_ref(),
            self.lin_samp.as_ref(),
        ) {
            taa.rebind_flux_state(device, hdr_v, fd_v, rd_v, &flux.flux_state_view, ls);
            taa.reset();
        }
        self.scene = Some(InteractiveSceneState {
            preset,
            dom_x0,
            dom_z0,
            dom_size,
            cell_size,
            water_y,
            wf_site,
            land_bounds,
            terrain,
            flux,
            coast_curl,
            async_ring,
            audio_qpos: Vec::with_capacity(100),
            particles,
            flip_ssfr,
            flip_frame_counter: 0,
            boats,
            crates,
            gpu_boat_samples: Vec::new(),
            gpu_crate_samples: Vec::new(),
            gpu_avatar_sample: None,
            buoyancy_qtags: Vec::new(),
            static_manny_mat,
            inverse_prims: glass_scene.inverse_prims,
            _inverse_mask_gpu: inverse_mask_gpu,
            ripple_gpu,
            flux_normal_gpu,
            flux_caustics_gpu,
            glass_vb,
            glass_ib,
            glass_ic,
            t_vb,
            t_ib,
            t_ic: t_idx.len() as u32,
            w_vb,
            w_ib,
            w_ic: w_idx.len() as u32,
            scene_bg,
        });
    }
}

impl ApplicationHandler for InteractiveApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let win = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Foreplay FluidFlux — Live Metal 512² SWE + Nanite + Underwater Snell's Window")
                        .with_inner_size(LogicalSize::new(1280u32, 720u32)),
                )
                .expect("create window"),
        );
        let instance = Instance::default();
        let surface = instance.create_surface(Arc::clone(&win)).expect("surface");
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("adapter");
        let mut limits = Limits::default();
        limits.max_sampled_textures_per_shader_stage = adapter
            .limits()
            .max_sampled_textures_per_shader_stage
            .min(32);
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("FluidFlux Interactive Device"),
            required_limits: limits,
            ..Default::default()
        }))
        .expect("device");
        let sz = win.inner_size();
        let (width, height) = (sz.width.max(640), sz.height.max(360));
        let caps = surface.get_capabilities(&adapter);
        let swap_fmt = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let mut cfg = surface
            .get_default_config(&adapter, width, height)
            .expect("surface config");
        cfg.format = swap_fmt;
        cfg.present_mode = PresentMode::AutoVsync;
        surface.configure(&device, &cfg);

        let env_tex = FluidFluxEnvTextures::load(&device, &queue);
        let splash_rgba = load_png_rgba8(
            &[
                "Interaction__Splash__Materials__T_Splash_N.png",
                "361_T_Splash_N.png",
            ],
            1024,
        );
        let foam_rgba = load_png_rgba8(
            &["Demo__Environment__Splash__Materials__T_WaveFoam.png"],
            512,
        );
        let full_pbr_props = FluidFluxFullPbrProps::new(
            &device,
            HDR_FORMAT,
            DEPTH_FORMAT,
            &env_tex.cliff_n,
            &env_tex.caustics_anim,
        );
        let blit_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Blit"),
            source: ShaderSource::Wgsl(FLUX_BLIT_WGSL.into()),
        });
        let scene_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Scene"),
            source: ShaderSource::Wgsl(SCENE_V2_WGSL.into()),
        });
        let post_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Post"),
            source: ShaderSource::Wgsl(AGX_POST_WGSL.into()),
        });

        let blit_bgl = create_blit_bgl(&device);
        let blit_pipe = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&blit_bgl)],
                immediate_size: 0,
            })),
            module: &blit_shader,
            entry_point: Some("cs_blit"),
            compilation_options: Default::default(),
            cache: None,
        });
        let lin_samp = device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let repeat_samp = device.create_sampler(&SamplerDescriptor {
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });
        let tex2d = |b: u32, vis: ShaderStages| BindGroupLayoutEntry {
            binding: b,
            visibility: vis,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: true },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let scene_bgl = create_scene_bgl(&device);
        let env_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                tex2d(0, ShaderStages::FRAGMENT),
                tex2d(1, ShaderStages::FRAGMENT),
                tex2d(2, ShaderStages::FRAGMENT),
                tex2d(3, ShaderStages::FRAGMENT),
                tex2d(4, ShaderStages::FRAGMENT),
                tex2d(5, ShaderStages::FRAGMENT),
                tex2d(6, ShaderStages::FRAGMENT),
                tex2d(7, ShaderStages::FRAGMENT),
                tex2d(8, ShaderStages::FRAGMENT),
                tex2d(9, ShaderStages::FRAGMENT),
                tex2d(10, ShaderStages::FRAGMENT),
                BindGroupLayoutEntry {
                    binding: 11,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 12,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 13,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Comparison),
                    count: None,
                },
                tex2d(14, ShaderStages::FRAGMENT),
                tex2d(15, ShaderStages::FRAGMENT),
            ],
        });
        let env_bg = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &env_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&env_tex.cliff_d),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&env_tex.cliff_n),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(&env_tex.sand_d),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(&env_tex.sand_n),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::TextureView(&env_tex.grass_d),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::TextureView(&env_tex.grass_n),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: BindingResource::TextureView(&env_tex.detail_wave_n),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: BindingResource::TextureView(&env_tex.seafoam_nsh),
                },
                BindGroupEntry {
                    binding: 8,
                    resource: BindingResource::TextureView(&env_tex.wave_foam),
                },
                BindGroupEntry {
                    binding: 9,
                    resource: BindingResource::TextureView(&env_tex.wave_foam_n),
                },
                BindGroupEntry {
                    binding: 10,
                    resource: BindingResource::TextureView(&env_tex.caustics_anim),
                },
                BindGroupEntry {
                    binding: 11,
                    resource: BindingResource::Sampler(&env_tex.pbr_sampler),
                },
                BindGroupEntry {
                    binding: 12,
                    resource: BindingResource::TextureView(&full_pbr_props.shadow_view),
                },
                BindGroupEntry {
                    binding: 13,
                    resource: BindingResource::Sampler(&full_pbr_props.shadow_sampler),
                },
                BindGroupEntry {
                    binding: 14,
                    resource: BindingResource::TextureView(&env_tex.sand_detail_n),
                },
                BindGroupEntry {
                    binding: 15,
                    resource: BindingResource::TextureView(&env_tex.flux_noise),
                },
            ],
        });
        let scene_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&scene_bgl), Some(&env_bgl)],
            immediate_size: 0,
        });
        let shadow_terrain_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&scene_bgl)],
            immediate_size: 0,
        });
        let sky_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: Some(&scene_pl),
            vertex: VertexState {
                module: &scene_shader,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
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
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let terrain_shadow_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: Some(&shadow_terrain_pl),
            vertex: VertexState {
                module: &scene_shader,
                entry_point: Some("vs_terrain_shadow"),
                buffers: &[Some(GridVert::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let terrain_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: Some(&scene_pl),
            vertex: VertexState {
                module: &scene_shader,
                entry_point: Some("vs_terrain"),
                buffers: &[Some(GridVert::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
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
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let water_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: Some(&scene_pl),
            vertex: VertexState {
                module: &scene_shader,
                entry_point: Some("vs_water"),
                buffers: &[Some(GridVert::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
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
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let glass_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Interactive M_FogVolumeGlass"),
            layout: Some(&scene_pl),
            vertex: VertexState {
                module: &scene_shader,
                entry_point: Some("vs_glass"),
                buffers: &[Some(GlassVert::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &scene_shader,
                entry_point: Some("fs_glass"),
                targets: &[Some(ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(BlendState::ALPHA_BLENDING),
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
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let post_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                tex2d(0, ShaderStages::FRAGMENT),
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex2d(4, ShaderStages::FRAGMENT),
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 6,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 7,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Comparison),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 8,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let post_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&post_bgl)],
                immediate_size: 0,
            })),
            vertex: VertexState {
                module: &post_shader,
                entry_point: Some("vs_post"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &post_shader,
                entry_point: Some("fs_post"),
                targets: &[Some(ColorTargetState {
                    format: swap_fmt,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let size = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let mk_tex = |fmt: TextureFormat, usage: TextureUsages| {
            let t = device.create_texture(&TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: fmt,
                usage,
                view_formats: &[],
            });
            let v = t.create_view(&Default::default());
            (t, v)
        };
        let (hdr_tex, hdr_view) = mk_tex(
            HDR_FORMAT,
            TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC,
        );
        let (refract_tex, refract_view) = mk_tex(
            HDR_FORMAT,
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        );
        let (depth_tex, depth_view) = mk_tex(
            DEPTH_FORMAT,
            TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        );
        let (refract_depth_tex, refract_depth_view) = mk_tex(
            DEPTH_FORMAT,
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        );
        let (final_depth_tex, final_depth_view) = mk_tex(
            DEPTH_FORMAT,
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        );
        let scene_u_buf = device.create_buffer(&BufferDescriptor {
            label: None,
            size: std::mem::size_of::<SceneUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let taa = TaaState::new(
            &device,
            width,
            height,
            &hdr_view,
            &final_depth_view,
            &refract_depth_view,
            &lin_samp,
        );
        let mk_post_bg = |src_view: &TextureView| {
            device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &post_bgl,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(src_view),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(&lin_samp),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::TextureView(&refract_depth_view),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: scene_u_buf.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::TextureView(&env_tex.caustics_anim),
                    },
                    BindGroupEntry {
                        binding: 5,
                        resource: BindingResource::Sampler(&env_tex.pbr_sampler),
                    },
                    BindGroupEntry {
                        binding: 6,
                        resource: BindingResource::TextureView(&full_pbr_props.shadow_view),
                    },
                    BindGroupEntry {
                        binding: 7,
                        resource: BindingResource::Sampler(&full_pbr_props.shadow_sampler),
                    },
                    BindGroupEntry {
                        binding: 8,
                        resource: BindingResource::TextureView(&final_depth_view),
                    },
                ],
            })
        };
        let post_bgs = [mk_post_bg(&taa.hist_view[0]), mk_post_bg(&taa.hist_view[1])];
        let ifft_ocean = IfftOceanGpu::new(
            &device,
            &queue,
            IfftOceanConfig {
                grid_size: IfftGridSize::Size128,
                wind_speed_mps: 11.5,
                wind_dir_rad: -1.35,
                choppiness: 0.92,
                foam_threshold: 0.62,
                depth_m: 42.0,
                cascades: IfftCascadeParams::default_three_cascades(),
                ..IfftOceanConfig::default()
            },
        );

        self.window = Some(win);
        self.surface = Some(surface);
        self.surface_cfg = Some(cfg);
        self.device = Some(device);
        self.queue = Some(queue);
        self.env_tex = Some(env_tex);
        self.splash_rgba = splash_rgba;
        self.foam_rgba = foam_rgba;
        self.full_pbr_props = Some(full_pbr_props);
        self.ifft_ocean = Some(ifft_ocean);
        self.blit_bgl = Some(blit_bgl);
        self.blit_pipe = Some(blit_pipe);
        self.scene_bgl = Some(scene_bgl);
        self.env_bg = Some(env_bg);
        self.sky_pipe = Some(sky_pipe);
        self.terrain_shadow_pipe = Some(terrain_shadow_pipe);
        self.terrain_pipe = Some(terrain_pipe);
        self.water_pipe = Some(water_pipe);
        self.glass_pipe = Some(glass_pipe);
        self.post_bgl = Some(post_bgl);
        self.post_pipe = Some(post_pipe);
        self.post_bgs = Some(post_bgs);
        self.taa = Some(taa);
        self.lin_samp = Some(lin_samp);
        self.repeat_samp = Some(repeat_samp);
        self.hdr_tex = Some(hdr_tex);
        self.hdr_view = Some(hdr_view);
        self.refract_tex = Some(refract_tex);
        self.refract_view = Some(refract_view);
        self.depth_tex = Some(depth_tex);
        self.depth_view = Some(depth_view);
        self.refract_depth_tex = Some(refract_depth_tex);
        self.refract_depth_view = Some(refract_depth_view);
        self.final_depth_tex = Some(final_depth_tex);
        self.final_depth_view = Some(final_depth_view);
        let audio_driver = CpalAudioDriver::try_start_default_output(48_000);
        let audio_bank = FluidFluxAudioBank::discover_default(audio_driver.sample_rate());
        let loaded_wavs = audio_bank.loaded_from_disk.iter().filter(|&&b| b).count();
        println!(
            "[Audio] FluidFluxSpatialAudio initialized: {loaded_wavs}/12 extracted WAVs loaded (backend={:?}, {} Hz)",
            audio_driver.backend(),
            audio_driver.sample_rate(),
        );
        self.audio_driver = Some(audio_driver);
        self.spatial_audio = Some(FluidFluxSpatialAudio::new(
            audio_bank,
            FluidAudioConfig::default(),
        ));
        self.scene_u_buf = Some(scene_u_buf);
        self.load_preset(Preset::Waterfall);
        println!(
            "[Interactive] Ready ({width}x{height}, format={swap_fmt:?}, scene_loaded={})",
            self.scene.is_some()
        );
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                let (w, h) = (new_size.width, new_size.height);
                if w > 0 && h > 0 {
                    if let (Some(surface), Some(cfg), Some(device)) = (
                        self.surface.as_ref(),
                        self.surface_cfg.as_mut(),
                        self.device.as_ref(),
                    ) {
                        if cfg.width != w || cfg.height != h {
                            cfg.width = w;
                            cfg.height = h;
                            surface.configure(device, cfg);
                            let size = Extent3d {
                                width: w,
                                height: h,
                                depth_or_array_layers: 1,
                            };
                            let mk_tex = |fmt: TextureFormat, usage: TextureUsages| {
                                let t = device.create_texture(&TextureDescriptor {
                                    label: None,
                                    size,
                                    mip_level_count: 1,
                                    sample_count: 1,
                                    dimension: TextureDimension::D2,
                                    format: fmt,
                                    usage,
                                    view_formats: &[],
                                });
                                let v = t.create_view(&Default::default());
                                (t, v)
                            };
                            let (hdr_tex, hdr_view) = mk_tex(
                                HDR_FORMAT,
                                TextureUsages::RENDER_ATTACHMENT
                                    | TextureUsages::TEXTURE_BINDING
                                    | TextureUsages::COPY_SRC,
                            );
                            let (refract_tex, refract_view) = mk_tex(
                                HDR_FORMAT,
                                TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                            );
                            let (depth_tex, depth_view) = mk_tex(
                                DEPTH_FORMAT,
                                TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                            );
                            let (refract_depth_tex, refract_depth_view) = mk_tex(
                                DEPTH_FORMAT,
                                TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                            );
                            let (final_depth_tex, final_depth_view) = mk_tex(
                                DEPTH_FORMAT,
                                TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                            );
                            if let (
                                Some(post_bgl),
                                Some(lin_samp),
                                Some(scene_u_buf),
                                Some(env_tex),
                                Some(full_pbr_props),
                                Some(taa),
                            ) = (
                                self.post_bgl.as_ref(),
                                self.lin_samp.as_ref(),
                                self.scene_u_buf.as_ref(),
                                self.env_tex.as_ref(),
                                self.full_pbr_props.as_ref(),
                                self.taa.as_mut(),
                            ) {
                                taa.resize(
                                    device,
                                    w,
                                    h,
                                    &hdr_view,
                                    &final_depth_view,
                                    &refract_depth_view,
                                    lin_samp,
                                );
                                let mk_pbg = |src_view: &TextureView| {
                                    device.create_bind_group(&BindGroupDescriptor {
                                        label: None,
                                        layout: post_bgl,
                                        entries: &[
                                            BindGroupEntry {
                                                binding: 0,
                                                resource: BindingResource::TextureView(src_view),
                                            },
                                            BindGroupEntry {
                                                binding: 1,
                                                resource: BindingResource::Sampler(lin_samp),
                                            },
                                            BindGroupEntry {
                                                binding: 2,
                                                resource: BindingResource::TextureView(
                                                    &refract_depth_view,
                                                ),
                                            },
                                            BindGroupEntry {
                                                binding: 3,
                                                resource: scene_u_buf.as_entire_binding(),
                                            },
                                            BindGroupEntry {
                                                binding: 4,
                                                resource: BindingResource::TextureView(
                                                    &env_tex.caustics_anim,
                                                ),
                                            },
                                            BindGroupEntry {
                                                binding: 5,
                                                resource: BindingResource::Sampler(
                                                    &env_tex.pbr_sampler,
                                                ),
                                            },
                                            BindGroupEntry {
                                                binding: 6,
                                                resource: BindingResource::TextureView(
                                                    &full_pbr_props.shadow_view,
                                                ),
                                            },
                                            BindGroupEntry {
                                                binding: 7,
                                                resource: BindingResource::Sampler(
                                                    &full_pbr_props.shadow_sampler,
                                                ),
                                            },
                                            BindGroupEntry {
                                                binding: 8,
                                                resource: BindingResource::TextureView(
                                                    &final_depth_view,
                                                ),
                                            },
                                        ],
                                    })
                                };
                                self.post_bgs =
                                    Some([mk_pbg(&taa.hist_view[0]), mk_pbg(&taa.hist_view[1])]);
                            }
                            self.hdr_tex = Some(hdr_tex);
                            self.hdr_view = Some(hdr_view);
                            self.refract_tex = Some(refract_tex);
                            self.refract_view = Some(refract_view);
                            self.depth_tex = Some(depth_tex);
                            self.depth_view = Some(depth_view);
                            self.refract_depth_tex = Some(refract_depth_tex);
                            self.refract_depth_view = Some(refract_depth_view);
                            self.final_depth_tex = Some(final_depth_tex);
                            self.final_depth_view = Some(final_depth_view);
                            if let Some(preset) = self.scene.as_ref().map(|s| s.preset) {
                                self.load_preset(preset);
                            }
                        }
                    }
                }
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if event.state == ElementState::Pressed {
                        self.keys.insert(code);
                        match code {
                            KeyCode::Escape => event_loop.exit(),
                            KeyCode::Digit1 => self.load_preset(Preset::Waterfall),
                            KeyCode::Digit2 => self.load_preset(Preset::Coastline),
                            KeyCode::Digit3 => self.load_preset(Preset::Beach),
                            KeyCode::Digit4 => self.load_preset(Preset::RiverDynamic),
                            KeyCode::Digit5 => self.load_preset(Preset::Underwater),
                            KeyCode::Digit6 => self.load_preset(Preset::Island),
                            KeyCode::Digit7 => self.load_preset(Preset::Ocean),
                            KeyCode::Digit8 => self.load_preset(Preset::RiverStatic),
                            KeyCode::Digit9 => self.load_preset(Preset::Section),
                            KeyCode::Digit0 => self.load_preset(Preset::Buoyancy),
                            KeyCode::Minus => self.load_preset(Preset::InverseTube),
                            KeyCode::KeyV => self.third_person_avatar = !self.third_person_avatar,
                            KeyCode::KeyY => self.surge_timer = 5.0,
                            KeyCode::Space => self.pending_splash = true,
                            _ => {}
                        }
                    } else {
                        self.keys.remove(&code);
                    }
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                self.lmb_down = state == ElementState::Pressed;
                if !self.lmb_down {
                    self.last_cursor = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.lmb_down {
                    if let Some((lx, ly)) = self.last_cursor {
                        self.yaw -= (position.x - lx) as f32 * 0.0045;
                        self.pitch =
                            (self.pitch - (position.y - ly) as f32 * 0.0045).clamp(-1.45, 1.45);
                    }
                    self.last_cursor = Some((position.x, position.y));
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().clamp(0.001, 0.05);
                self.last_frame = now;
                self.sim_time += dt;
                self.surge_timer = (self.surge_timer - dt).max(0.0);

                let fwd = Vec3::new(
                    self.yaw.sin() * self.pitch.cos(),
                    self.pitch.sin(),
                    self.yaw.cos() * self.pitch.cos(),
                )
                .normalize();
                let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
                let spd = if self.keys.contains(&KeyCode::ShiftLeft) {
                    26.0
                } else {
                    11.0
                } * dt;
                if self.keys.contains(&KeyCode::KeyW) {
                    self.eye += fwd * spd;
                }
                if self.keys.contains(&KeyCode::KeyS) {
                    self.eye -= fwd * spd;
                }
                if self.keys.contains(&KeyCode::KeyD) {
                    self.eye += right * spd;
                }
                if self.keys.contains(&KeyCode::KeyA) {
                    self.eye -= right * spd;
                }
                if self.keys.contains(&KeyCode::KeyE) {
                    self.eye.y += spd;
                }
                if self.keys.contains(&KeyCode::KeyQ) {
                    self.eye.y -= spd;
                }

                let (
                    Some(surface),
                    Some(cfg),
                    Some(device),
                    Some(queue),
                    Some(scene),
                    Some(full_pbr_props),
                ) = (
                    self.surface.as_ref(),
                    self.surface_cfg.as_ref(),
                    self.device.as_ref(),
                    self.queue.as_ref(),
                    self.scene.as_mut(),
                    self.full_pbr_props.as_mut(),
                )
                else {
                    return;
                };

                let frame = match surface.get_current_texture() {
                    CurrentSurfaceTexture::Success(f) | CurrentSurfaceTexture::Suboptimal(f) => f,
                    CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
                        surface.configure(device, cfg);
                        if let Some(w) = &self.window {
                            w.request_redraw();
                        }
                        return;
                    }
                    _ => {
                        if let Some(w) = &self.window {
                            w.request_redraw();
                        }
                        return;
                    }
                };
                if self.audio_frame_id == 0 {
                    println!(
                        "[Interactive] Presenting first live Metal frame ({}x{}, preset={})",
                        cfg.width,
                        cfg.height,
                        scene.preset.map_name()
                    );
                }
                let swap_view = frame.texture.create_view(&Default::default());
                let (width, height) = (cfg.width, cfg.height);
                let size = Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                };

                // Step live ocean + coastal curl waves + unsteady SWE + Niagara + 5-pontoon boat buoyancy!
                self.ifft_ocean.as_ref().unwrap().step_gpu(
                    device,
                    queue,
                    self.sim_time,
                    FIXED_SIM_DT,
                );
                scene
                    .coast_curl
                    .step_and_upload(device, queue, self.sim_time);
                let mut frame_mods = prepare_frame_modifiers(
                    &scene.flux.base_mods,
                    scene.preset,
                    self.sim_time,
                    scene.flux.u_along_neg_z,
                    scene.dom_size,
                    self.surge_timer,
                );
                let splash_triggered = self.pending_splash;
                if self.pending_splash {
                    self.pending_splash = false;
                    let drop_p = self.eye + fwd * 8.0;
                    if let Some(mixer) = self.spatial_audio.as_mut() {
                        mixer.trigger_splash(Vec3::new(drop_p.x, scene.water_y, drop_p.z), 1.0);
                    }
                    let (u, v) = if scene.flux.u_along_neg_z {
                        (
                            (0.5 - (drop_p.z - scene.flux.center_xz[1]) / scene.flux.size_xz[1])
                                .clamp(0.04, 0.96),
                            (0.5 + (drop_p.x - scene.flux.center_xz[0]) / scene.flux.size_xz[0])
                                .clamp(0.04, 0.96),
                        )
                    } else {
                        (
                            ((drop_p.x - scene.dom_x0) / scene.dom_size).clamp(0.04, 0.96),
                            ((drop_p.z - scene.dom_z0) / scene.dom_size).clamp(0.04, 0.96),
                        )
                    };
                    frame_mods.push(FluxExactModifier::radial_force(
                        [u, v],
                        6.0 / scene.flux.size_xz[0].max(32.0),
                        [0.0, 2.2],
                        120.0,
                        0.75,
                        1.0,
                    ));
                }
                scene.flux.solver.set_modifiers(queue, &frame_mods);
                // Live analytical 6-DOF spherical-cap buoyancy for ALL boats & wooden crates + wake ripples!
                scene.ripple_gpu.update_focus([self.eye.x, self.eye.z]);
                if splash_triggered {
                    let drop_p = self.eye + fwd * 8.0;
                    scene
                        .ripple_gpu
                        .inject_sphere_ripple([drop_p.x, drop_p.z], 1.4, 0.85, 0.40);
                }
                let preset_cur = scene.preset;
                let water_y_cur = scene.water_y;
                let sim_t = self.sim_time;
                if !scene.boats.is_empty() {
                    let mut boat_mats = Vec::with_capacity(scene.boats.len());
                    for (i, b) in scene.boats.iter_mut().enumerate() {
                        let gpu_s = scene.gpu_boat_samples.get(i).copied();
                        let mut bm = b.step_with_sampler(dt, |x, z| {
                            let (hf, vf) =
                                sample_water_for_buoyancy(preset_cur, water_y_cur, sim_t, x, z);
                            if let Some((h_swe, v_swe)) = gpu_s {
                                (
                                    h_swe + (hf - water_y_cur) * 0.30,
                                    [
                                        v_swe[0] * 0.75 + vf[0] * 0.25,
                                        v_swe[1] * 0.75 + vf[1] * 0.25,
                                    ],
                                )
                            } else {
                                (hf, vf)
                            }
                        });
                        bm.w_axis.y -= 0.04;
                        boat_mats.push(bm);
                        let (wp, _, sw) = b.wake_impulses();
                        if sw > 0.02 {
                            scene.ripple_gpu.inject_sphere_ripple(
                                [wp[0], wp[2]],
                                1.25,
                                (sw * 0.6).min(0.65),
                                0.35,
                            );
                        }
                    }
                    full_pbr_props.update_dynamic_instances(device, queue, 29, &boat_mats);
                }
                if !scene.crates.is_empty() {
                    let mut crate_mats = Vec::with_capacity(scene.crates.len());
                    for (i, c) in scene.crates.iter_mut().enumerate() {
                        let gpu_s = scene.gpu_crate_samples.get(i).copied();
                        crate_mats.push(c.step_with_sampler(dt, |x, z| {
                            let (hf, vf) =
                                sample_water_for_buoyancy(preset_cur, water_y_cur, sim_t, x, z);
                            if let Some((h_swe, v_swe)) = gpu_s {
                                (
                                    h_swe + (hf - water_y_cur) * 0.30,
                                    [
                                        v_swe[0] * 0.75 + vf[0] * 0.25,
                                        v_swe[1] * 0.75 + vf[1] * 0.25,
                                    ],
                                )
                            } else {
                                (hf, vf)
                            }
                        }));
                        let (wp, _, sw) = c.wake_impulses();
                        if sw > 0.02 {
                            scene.ripple_gpu.inject_sphere_ripple(
                                [wp[0], wp[2]],
                                0.85,
                                (sw * 0.5).min(0.55),
                                0.35,
                            );
                        }
                    }
                    full_pbr_props.update_dynamic_instances(device, queue, 40, &crate_mats);
                }
                // Live SwimmingAvatarController wading/swimming/diving state & wake ripples coupled to live GPU SWE!
                let floor_here = scene.terrain.as_ref().map_or_else(
                    || procedural_basin_floor(preset_cur, self.eye.x, self.eye.z, water_y_cur),
                    |hf| hf.sample_clamped(self.eye.x, self.eye.z),
                );
                let (surf_here, wvel_here) = scene.gpu_avatar_sample.unwrap_or_else(|| {
                    sample_water_for_buoyancy(
                        preset_cur,
                        water_y_cur,
                        sim_t,
                        self.eye.x,
                        self.eye.z,
                    )
                });
                self.avatar.position = self.eye - Vec3::new(0.0, 1.55, 0.0);
                let move_in = Vec3::new(
                    (if self.keys.contains(&KeyCode::KeyD) {
                        1.0
                    } else {
                        0.0
                    }) - (if self.keys.contains(&KeyCode::KeyA) {
                        1.0
                    } else {
                        0.0
                    }),
                    0.0,
                    (if self.keys.contains(&KeyCode::KeyW) {
                        1.0
                    } else {
                        0.0
                    }) - (if self.keys.contains(&KeyCode::KeyS) {
                        1.0
                    } else {
                        0.0
                    }),
                );
                let av_fb = self
                    .avatar
                    .step(dt, move_in, surf_here, floor_here, wvel_here);
                if let Some(rp) = av_fb.wake_ripple_pos {
                    scene.ripple_gpu.inject_sphere_ripple(
                        [rp[0], rp[2]],
                        0.75,
                        av_fb.wake_ripple_strength.clamp(0.1, 0.7),
                        0.4,
                    );
                }
                let av_mat = if self.third_person_avatar {
                    Mat4::from_rotation_translation(
                        bevy_math::Quat::from_rotation_y(self.yaw),
                        self.eye + fwd * 3.8 - Vec3::new(0.0, 1.4, 0.0),
                    )
                } else {
                    scene
                        .static_manny_mat
                        .unwrap_or_else(|| Mat4::from_translation(Vec3::new(0.0, -500.0, 0.0)))
                };
                full_pbr_props.update_dynamic_instances(
                    device,
                    queue,
                    MESH_ID_MANNY_SHELL,
                    &[av_mat],
                );
                full_pbr_props.update_dynamic_instances(
                    device,
                    queue,
                    MESH_ID_MANNY_JOINTS,
                    &[av_mat],
                );
                let fish_mats = build_fish_school_transforms(
                    scene.preset,
                    scene.water_y,
                    self.sim_time,
                    &scene.inverse_prims,
                );
                if !fish_mats.is_empty() {
                    full_pbr_props.update_dynamic_instances(device, queue, 52, &fish_mats);
                }
                scene
                    .particles
                    .step_substeps(device, queue, dt.min(1.0 / 30.0), 1);
                if let (Some((flip, _, _)), Some(site)) = (scene.flip_ssfr.as_mut(), scene.wf_site)
                {
                    scene.flip_frame_counter = scene.flip_frame_counter.wrapping_add(1);
                    // Continuously recycle plunge-impact liquid stream every 90 frames so live 3D splashes stay vigorous
                    if scene.flip_frame_counter % 90 == 0 {
                        let imp = site.plunge_pool_pos;
                        let mut reseed = Vec::with_capacity(4_096);
                        let phase = self.sim_time * 1.7;
                        for i in 0..4_096u32 {
                            let fi = i as f32;
                            let ang = fi * 2.399_963 + phase;
                            let rad = ((i % 64) as f32 / 64.0).sqrt() * 5.2;
                            let h = ((i / 64) as f32 / 64.0) * 6.5;
                            reseed.push(GpuFlipParticle::new_liquid(
                                [
                                    imp[0] + ang.cos() * rad,
                                    scene.water_y + 0.5 + h,
                                    imp[2] + ang.sin() * rad * 0.7,
                                ],
                                [
                                    ang.cos() * 1.4,
                                    -10.5 - (i % 7) as f32 * 0.6,
                                    2.2 + ang.sin() * 1.2,
                                ],
                                0.26,
                                i.wrapping_mul(2_654_435_761) ^ scene.flip_frame_counter,
                            ));
                        }
                        flip.upload_particles(queue, &reseed);
                    }
                    flip.step_substeps(device, queue, dt.min(1.0 / 60.0), 1);
                }

                let target = self.eye + fwd * 12.0;
                let view = Mat4::look_at_rh(self.eye, target, Vec3::Y);
                let proj_unjittered = Mat4::perspective_rh(
                    58.0_f32.to_radians(),
                    width as f32 / height as f32,
                    0.15,
                    2500.0,
                );
                let vp_unjittered = proj_unjittered * view;
                let taa_idx = self.taa.as_ref().map_or(0, |t| t.frame_idx);
                let proj = jitter_proj(proj_unjittered, taa_idx, width, height);
                let view_proj = proj * view;
                let sun_dir = scene.preset.sun_dir();
                let light_vp =
                    FluidFluxFullPbrProps::compute_sun_light_view_proj(target, sun_dir, 95.0);
                scene
                    .particles
                    .update_shadow_matrix(queue, light_vp.to_cols_array_2d());
                let shadow_eye = target + sun_dir * (95.0 * 1.8);
                let optics = scene.preset.water_optics();
                let plunge_pos = scene
                    .wf_site
                    .map_or(Vec3::ZERO, |s| Vec3::from_array(s.plunge_pool_pos));
                let eye_in_dry = !scene.inverse_prims.is_empty()
                    && eval_inverse_sdf_cpu(self.eye.to_array(), &scene.inverse_prims) < 0.35;
                let rip_orig = scene.ripple_gpu.world_origin_xy();
                let rip_inv_area = 1.0 / scene.ripple_gpu.world_area_size_m().max(1.0);
                let rip_res = scene.ripple_gpu.config().resolution as f32;
                let su = SceneUniform {
                    view_proj: view_proj.to_cols_array_2d(),
                    inv_view_proj: view_proj.inverse().to_cols_array_2d(),
                    light_view_proj: light_vp.to_cols_array_2d(),
                    eye_time: [self.eye.x, self.eye.y, self.eye.z, self.sim_time],
                    sun_surge: [
                        sun_dir.x,
                        sun_dir.y,
                        sun_dir.z,
                        if self.surge_timer > 0.0 { 0.85 } else { 0.15 },
                    ],
                    preset_meta: [
                        scene.preset.id_f32(),
                        if scene.preset.uses_ocean_ifft() {
                            1.0
                        } else {
                            0.0
                        },
                        1.0,
                        scene.water_y,
                    ],
                    absorption: optics.absorption(),
                    scatter: optics.scatter(),
                    color_behind: optics.color_behind(),
                    overlay: optics.overlay(),
                    shore_absorption: optics.shore_absorption(),
                    shore_scatter: optics.shore_scatter(),
                    shore_behind: optics.shore_behind(),
                    screen_dim: [
                        width as f32,
                        height as f32,
                        1.0 / width as f32,
                        1.0 / height as f32,
                    ],
                    flux_domain: [scene.dom_x0, scene.dom_z0, scene.dom_size, scene.cell_size],
                    land_bounds: scene.land_bounds,
                    wf_meta: [
                        plunge_pos.x,
                        plunge_pos.y,
                        plunge_pos.z,
                        1.0 / SHADOW_MAP_SIZE as f32,
                    ],
                    flux_domain_ext: [
                        scene.flux.center_xz[0],
                        scene.flux.center_xz[1],
                        scene.flux.size_xz[0],
                        scene.flux.size_xz[1],
                    ],
                    flux_flags: [
                        if scene.flux.u_along_neg_z { 1.0 } else { 0.0 },
                        scene.flux.cell_size_m,
                        scene.flux.top_y_m,
                        (taa_idx % 16) as f32,
                    ],
                    ripple_window: [rip_orig[0], rip_orig[1], rip_inv_area, rip_res],
                    cam_dry_flags: [
                        if eye_in_dry { 1.0 } else { 0.0 },
                        if scene.inverse_prims.is_empty() {
                            0.0
                        } else {
                            1.0
                        },
                        if scene.preset == Preset::Section {
                            1.0
                        } else {
                            0.0
                        },
                        scene.preset.look_variant(),
                    ],
                };
                queue.write_buffer(
                    self.scene_u_buf.as_ref().unwrap(),
                    0,
                    bytemuck::bytes_of(&su),
                );
                let pbr_water_y = if scene.preset == Preset::RiverDynamic {
                    scene.water_y - 0.72
                } else {
                    scene.water_y
                };
                full_pbr_props.update_frame_uniforms(
                    queue,
                    view_proj,
                    light_vp,
                    self.eye,
                    self.sim_time,
                    sun_dir,
                    pbr_water_y,
                    plunge_pos,
                    if scene.preset == Preset::Waterfall {
                        22.0
                    } else {
                        0.0
                    },
                );

                // Live continuous 5-chute waterfall plunge-pool impact ripples radiating across the glassy lake!
                if let Some(site) = scene.wf_site {
                    let imp = site.plunge_pool_pos;
                    let fi = self.audio_frame_id as usize;
                    let bx = [-10.0_f32, -4.5, 0.0, 5.2, 10.2][fi % 5];
                    let ph = self.sim_time * 3.1 + bx;
                    scene.ripple_gpu.inject_sphere_ripple(
                        [imp[0] + bx + ph.sin() * 1.1, imp[2] + 3.0 + ph.cos() * 2.2],
                        1.85,
                        0.62,
                        0.38,
                    );
                }

                let cam_up = right.cross(fwd).normalize();
                let mut enc = device.create_command_encoder(&Default::default());
                // Fixed-rate sim clock; the 12-frame drying pulse keeps the batch warm-up cadence.
                scene.flux.solver.encode_frame(
                    queue,
                    &mut enc,
                    dt,
                    scene.flux.iters_per_frame_max,
                    self.audio_frame_id % 12 == 0,
                );
                scene.ripple_gpu.encode_step(queue, &mut enc);
                let wet_idx = if scene.flux.solver.wet_ping_is_current() {
                    0
                } else {
                    1
                };
                {
                    let mut cp = enc.begin_compute_pass(&Default::default());
                    cp.set_pipeline(self.blit_pipe.as_ref().unwrap());
                    cp.set_bind_group(0, &scene.flux.blit_bgs[wet_idx], &[]);
                    cp.dispatch_workgroups(
                        scene.flux.grid_w.div_ceil(8),
                        scene.flux.grid_h.div_ceil(8),
                        1,
                    );
                }
                scene
                    .flux_normal_gpu
                    .encode_generate(queue, &mut enc, 1.0, scene.flux.cell_size_m);
                scene.flux_caustics_gpu.encode_step(
                    queue,
                    &mut enc,
                    sun_dir.to_array(),
                    self.sim_time,
                    2.2,
                    1.45,
                );
                full_pbr_props.encode_nanite_cull(
                    queue, &mut enc, view_proj, proj, self.eye, width, height, light_vp, shadow_eye,
                );
                {
                    let mut rp = enc.begin_render_pass(&RenderPassDescriptor {
                        label: None,
                        color_attachments: &[],
                        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                            view: &full_pbr_props.shadow_view,
                            depth_ops: Some(Operations {
                                load: LoadOp::Clear(1.0),
                                store: StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    rp.set_pipeline(self.terrain_shadow_pipe.as_ref().unwrap());
                    rp.set_bind_group(0, &scene.scene_bg, &[]);
                    rp.set_vertex_buffer(0, scene.t_vb.slice(..));
                    rp.set_index_buffer(scene.t_ib.slice(..), IndexFormat::Uint32);
                    rp.draw_indexed(0..scene.t_ic, 0, 0..1);
                    full_pbr_props.draw_shadow_pass(&mut rp);
                }
                {
                    let mut rp = enc.begin_render_pass(&RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: self.hdr_view.as_ref().unwrap(),
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations {
                                load: LoadOp::Clear(Color::BLACK),
                                store: StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                            view: self.depth_view.as_ref().unwrap(),
                            depth_ops: Some(Operations {
                                load: LoadOp::Clear(1.0),
                                store: StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    rp.set_pipeline(self.sky_pipe.as_ref().unwrap());
                    rp.set_bind_group(0, &scene.scene_bg, &[]);
                    rp.set_bind_group(1, self.env_bg.as_ref().unwrap(), &[]);
                    rp.draw(0..3, 0..1);
                    rp.set_pipeline(self.terrain_pipe.as_ref().unwrap());
                    rp.set_bind_group(0, &scene.scene_bg, &[]);
                    rp.set_bind_group(1, self.env_bg.as_ref().unwrap(), &[]);
                    rp.set_vertex_buffer(0, scene.t_vb.slice(..));
                    rp.set_index_buffer(scene.t_ib.slice(..), IndexFormat::Uint32);
                    rp.draw_indexed(0..scene.t_ic, 0, 0..1);
                    full_pbr_props.draw_pbr_pass(&mut rp);
                }
                enc.copy_texture_to_texture(
                    self.hdr_tex.as_ref().unwrap().as_image_copy(),
                    self.refract_tex.as_ref().unwrap().as_image_copy(),
                    size,
                );
                enc.copy_texture_to_texture(
                    self.depth_tex.as_ref().unwrap().as_image_copy(),
                    self.refract_depth_tex.as_ref().unwrap().as_image_copy(),
                    size,
                );
                full_pbr_props.update_hiz(&mut enc, self.refract_depth_view.as_ref().unwrap());
                {
                    let mut rp = enc.begin_render_pass(&RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: self.hdr_view.as_ref().unwrap(),
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations {
                                load: LoadOp::Load,
                                store: StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                            view: self.depth_view.as_ref().unwrap(),
                            depth_ops: Some(Operations {
                                load: LoadOp::Load,
                                store: StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    rp.set_pipeline(self.water_pipe.as_ref().unwrap());
                    rp.set_bind_group(0, &scene.scene_bg, &[]);
                    rp.set_bind_group(1, self.env_bg.as_ref().unwrap(), &[]);
                    rp.set_vertex_buffer(0, scene.w_vb.slice(..));
                    rp.set_index_buffer(scene.w_ib.slice(..), IndexFormat::Uint32);
                    rp.draw_indexed(0..scene.w_ic, 0, 0..1);
                    scene.particles.encode_draw(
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
                if let (Some(gvb), Some(gib)) = (&scene.glass_vb, &scene.glass_ib) {
                    enc.copy_texture_to_texture(
                        self.hdr_tex.as_ref().unwrap().as_image_copy(),
                        self.refract_tex.as_ref().unwrap().as_image_copy(),
                        size,
                    );
                    enc.copy_texture_to_texture(
                        self.depth_tex.as_ref().unwrap().as_image_copy(),
                        self.refract_depth_tex.as_ref().unwrap().as_image_copy(),
                        size,
                    );
                    let mut rp = enc.begin_render_pass(&RenderPassDescriptor {
                        label: Some("Interactive Glass Pass"),
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: self.hdr_view.as_ref().unwrap(),
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations {
                                load: LoadOp::Load,
                                store: StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                            view: self.depth_view.as_ref().unwrap(),
                            depth_ops: Some(Operations {
                                load: LoadOp::Load,
                                store: StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    rp.set_pipeline(self.glass_pipe.as_ref().unwrap());
                    rp.set_bind_group(0, &scene.scene_bg, &[]);
                    rp.set_bind_group(1, self.env_bg.as_ref().unwrap(), &[]);
                    rp.set_vertex_buffer(0, gvb.slice(..));
                    rp.set_index_buffer(gib.slice(..), IndexFormat::Uint32);
                    rp.draw_indexed(0..scene.glass_ic, 0, 0..1);
                }
                if let Some((flip, ssfr, p_count)) = &scene.flip_ssfr {
                    enc.copy_texture_to_texture(
                        self.hdr_tex.as_ref().unwrap().as_image_copy(),
                        self.refract_tex.as_ref().unwrap().as_image_copy(),
                        size,
                    );
                    let ssfr_cam = FluidSsfrCamera::from_view_proj(view, proj, 0.15, 2500.0);
                    ssfr.encode_ssfr_pass(
                        device,
                        queue,
                        &mut enc,
                        flip.particle_buffer(),
                        *p_count,
                        &ssfr_cam,
                        self.refract_view.as_ref().unwrap(),
                        Some(self.refract_depth_view.as_ref().unwrap()),
                        self.hdr_view.as_ref().unwrap(),
                    );
                }
                enc.copy_texture_to_texture(
                    self.depth_tex.as_ref().unwrap().as_image_copy(),
                    self.final_depth_tex.as_ref().unwrap().as_image_copy(),
                    size,
                );
                let taa_out_idx = self.taa.as_mut().unwrap().encode_resolve(
                    queue,
                    &mut enc,
                    vp_unjittered,
                    0.14,
                    scene.flux.center_xz,
                    scene.flux.size_xz,
                    scene.flux.u_along_neg_z,
                    scene.preset.id_f32(),
                    scene.water_y,
                    1.0,
                );
                {
                    let mut rp = enc.begin_render_pass(&RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: &swap_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations {
                                load: LoadOp::Clear(Color::BLACK),
                                store: StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    rp.set_pipeline(self.post_pipe.as_ref().unwrap());
                    rp.set_bind_group(0, &self.post_bgs.as_ref().unwrap()[taa_out_idx], &[]);
                    rp.draw(0..3, 0..1);
                }
                // Non-blocking GPU->CPU fluid query for live 12-WAV spatial audio + live GPU SWE buoyancy!
                let mut async_slot = None;
                if let Some(ring) = scene.async_ring.as_mut() {
                    if let Some(results) = ring.poll_nonblocking(device) {
                        let audio_n = scene.audio_qpos.len().min(results.len());
                        if let Some(mixer) = self.spatial_audio.as_mut()
                            && audio_n > 0
                        {
                            let cells: Vec<FluidAudioCellSample> = results[..audio_n]
                                .iter()
                                .zip(scene.audio_qpos[..audio_n].iter())
                                .map(|(r, &wp)| {
                                    let spd_mps = r.vel_xy[0].hypot(r.vel_xy[1]) * scene.cell_size;
                                    let wf = if scene.preset == Preset::Waterfall {
                                        1.0 - smoothstep(4.0, 24.0, wp.distance(plunge_pos))
                                    } else {
                                        0.0
                                    };
                                    FluidAudioCellSample {
                                        world_pos: Vec3::new(wp.x, r.surface_z_cm * 0.01, wp.z),
                                        flow_speed_mps: spd_mps,
                                        foam_density: (spd_mps * 0.25).clamp(0.0, 1.0),
                                        depth_m: (r.water_depth_cm * 0.01).max(0.0),
                                        waterfall_factor: wf,
                                    }
                                })
                                .collect();
                            mixer.update_from_grid(&cells);
                        }
                        // Decode live GPU SWE buoyancy samples tagged 1000+i (boats), 2000+i (crates), 3000 (avatar)!
                        if scene.gpu_boat_samples.len() != scene.boats.len() {
                            scene
                                .gpu_boat_samples
                                .resize(scene.boats.len(), (scene.water_y, [0.0, 0.0]));
                        }
                        if scene.gpu_crate_samples.len() != scene.crates.len() {
                            scene
                                .gpu_crate_samples
                                .resize(scene.crates.len(), (scene.water_y, [0.0, 0.0]));
                        }
                        for (r, &tag) in results[audio_n..].iter().zip(scene.buoyancy_qtags.iter())
                        {
                            if r.water_depth_cm <= 2.0 {
                                continue;
                            }
                            let h_gpu = (r.surface_z_cm * 0.01)
                                .clamp(scene.water_y - 2.0, scene.water_y + 3.0);
                            let vel_gpu = if scene.flux.u_along_neg_z {
                                [
                                    r.vel_xy[1] * scene.cell_size,
                                    -r.vel_xy[0] * scene.cell_size,
                                ]
                            } else {
                                [r.vel_xy[0] * scene.cell_size, r.vel_xy[1] * scene.cell_size]
                            };
                            if (1000..2000).contains(&tag) {
                                let bi = (tag - 1000) as usize;
                                if bi < scene.gpu_boat_samples.len() {
                                    scene.gpu_boat_samples[bi] = (h_gpu, vel_gpu);
                                }
                            } else if (2000..3000).contains(&tag) {
                                let ci = (tag - 2000) as usize;
                                if ci < scene.gpu_crate_samples.len() {
                                    scene.gpu_crate_samples[ci] = (h_gpu, vel_gpu);
                                }
                            } else if tag == 3000 {
                                scene.gpu_avatar_sample = Some((h_gpu, vel_gpu));
                            }
                        }
                    }
                    let mut qpts =
                        Vec::with_capacity(100 + scene.boats.len() + scene.crates.len() + 1);
                    scene.audio_qpos.clear();
                    scene.buoyancy_qtags.clear();
                    for gy in 0..10 {
                        for gx in 0..10 {
                            let wx = self.eye.x + ((gx as f32 + 0.5) / 10.0 - 0.5) * 60.0;
                            let wz = self.eye.z + ((gy as f32 + 0.5) / 10.0 - 0.5) * 60.0;
                            let (u, v) = if scene.flux.u_along_neg_z {
                                (
                                    (0.5 - (wz - scene.flux.center_xz[1]) / scene.flux.size_xz[1])
                                        .clamp(0.0, 1.0),
                                    (0.5 + (wx - scene.flux.center_xz[0]) / scene.flux.size_xz[0])
                                        .clamp(0.0, 1.0),
                                )
                            } else {
                                (
                                    ((wx - scene.dom_x0) / scene.dom_size).clamp(0.0, 1.0),
                                    ((wz - scene.dom_z0) / scene.dom_size).clamp(0.0, 1.0),
                                )
                            };
                            qpts.push(FluxAsyncQueryPoint {
                                uv: [u, v],
                                tag: (gy * 10 + gx) as u32,
                                pad: 0,
                            });
                            scene.audio_qpos.push(Vec3::new(wx, scene.water_y, wz));
                        }
                    }
                    for (i, b) in scene.boats.iter().enumerate() {
                        if let Some(uv) = world_xz_to_flux_uv(
                            &scene.flux,
                            scene.dom_x0,
                            scene.dom_z0,
                            scene.dom_size,
                            b.state.position.x,
                            b.state.position.z,
                        ) {
                            let tag = 1000 + i as u32;
                            qpts.push(FluxAsyncQueryPoint { uv, tag, pad: 0 });
                            scene.buoyancy_qtags.push(tag);
                        }
                    }
                    for (i, c) in scene.crates.iter().enumerate() {
                        if let Some(uv) = world_xz_to_flux_uv(
                            &scene.flux,
                            scene.dom_x0,
                            scene.dom_z0,
                            scene.dom_size,
                            c.state.position.x,
                            c.state.position.z,
                        ) {
                            let tag = 2000 + i as u32;
                            qpts.push(FluxAsyncQueryPoint { uv, tag, pad: 0 });
                            scene.buoyancy_qtags.push(tag);
                        }
                    }
                    if let Some(uv) = world_xz_to_flux_uv(
                        &scene.flux,
                        scene.dom_x0,
                        scene.dom_z0,
                        scene.dom_size,
                        self.eye.x,
                        self.eye.z,
                    ) {
                        qpts.push(FluxAsyncQueryPoint {
                            uv,
                            tag: 3000,
                            pad: 0,
                        });
                        scene.buoyancy_qtags.push(3000);
                    }
                    ring.prepare_queries(queue, &scene.flux.solver, &qpts);
                    async_slot = ring.encode_gather(&mut enc);
                }

                queue.submit([enc.finish()]);
                if let (Some(ring), Some(slot)) = (scene.async_ring.as_mut(), async_slot) {
                    self.audio_frame_id = self.audio_frame_id.wrapping_add(1);
                    ring.notify_submitted(slot, self.audio_frame_id);
                }
                if let (Some(mixer), Some(driver)) =
                    (self.spatial_audio.as_mut(), self.audio_driver.as_ref())
                {
                    let is_uw = self.eye.y < scene.water_y;
                    if is_uw != self.was_underwater && !splash_triggered {
                        mixer
                            .trigger_splash(Vec3::new(self.eye.x, scene.water_y, self.eye.z), 0.75);
                    }
                    self.was_underwater = is_uw;
                    mixer.set_listener(
                        AudioListener3D {
                            position: self.eye,
                            forward: fwd,
                            up: cam_up,
                            velocity: Vec3::ZERO,
                        },
                        self.eye.y - scene.water_y,
                    );
                    let rb = driver.ring_buffer();
                    let need = rb.available_write().min(1024);
                    if need > 0 {
                        let mut pcm = vec![[0.0_f32; 2]; need];
                        mixer.render_stereo(&mut pcm);
                        let _ = rb.push_slice(&pcm);
                    }
                }
                queue.present(frame);

                self.fps_accum += dt;
                self.fps_frames += 1;
                if self.fps_accum >= 0.5
                    && let Some(w) = &self.window
                {
                    let fps = self.fps_frames as f32 / self.fps_accum;
                    let state_tag = if eye_in_dry {
                        " [DRY TUNNEL]"
                    } else {
                        match av_fb.state {
                            SwimmingMode::Dry => "",
                            SwimmingMode::Wading => " [WADING]",
                            SwimmingMode::Swimming => " [SWIMMING]",
                            SwimmingMode::Diving => " [DIVING]",
                        }
                    };
                    w.set_title(&format!(
                        "Foreplay FluidFlux — {} | {:.0} FPS ({:.1} ms){} | [1-0,-] 11 Maps [V] Avatar [WASD/QE] Move [Y] Surge [Space] Splash",
                        scene.preset.map_name(), fps, 1000.0 / fps.max(1.0), state_tag,
                    ));
                    self.fps_accum = 0.0;
                    self.fps_frames = 0;
                }
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn run_interactive_window() -> Result<(), String> {
    let cache = SceneCache::load()?;
    let event_loop = EventLoop::new().map_err(|e| format!("event loop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = InteractiveApp::new(cache);
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("run_app: {e}"))
}

fn main() -> Result<(), String> {
    let mut out_dir = PathBuf::from("port_mounts/oracle-runs/ue59-fluidflux/captures_v2");
    let mut interactive = false;
    let mut verify_motion = false;
    let mut filter: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--capture" {
            if let Some(d) = args.next() {
                out_dir = PathBuf::from(d);
            }
        } else if a == "--presets" {
            filter = args.next();
        } else if a == "--interactive" {
            interactive = true;
        } else if a == "--verify-motion" {
            verify_motion = true;
        }
    }
    if interactive {
        run_interactive_window()
    } else {
        capture_all_presets(&out_dir, 1280, 720, filter.as_deref(), verify_motion)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waterfall_optics_match_ue59_mi_and_cp_rivergrey() {
        let (abs, scat) = Preset::Waterfall.optical_params();
        assert!((abs[0] - 1.0 / 0.80).abs() < 1e-5);
        assert!((abs[1] - 1.0 / 1.60).abs() < 1e-5);
        assert!((abs[2] - 1.0 / 3.50).abs() < 1e-5);
        assert!((abs[3] - 1.80).abs() < 1e-5);
        assert!((scat[0] / 0.025 - 0.80).abs() < 1e-5);
        assert!((scat[1] / 0.115 - 1.00).abs() < 1e-5);
        assert!((scat[2] / 0.135 - 1.10).abs() < 1e-5);
        assert!((scat[3] - 0.72).abs() < 1e-5);
    }

    #[test]
    fn waterfall_unsteady_surge_varies_discharge_and_cross_lip() {
        let base = vec![
            FluxExactModifier::source_fill(
                [0.94, 0.48],
                [0.06, 0.24],
                810.0,
                [-2.4, 0.0],
                2.5,
                0.90,
                false,
            ),
            FluxExactModifier::source_fill(
                [0.775, 0.50],
                [0.036, 0.25],
                745.0,
                [-2.6, 0.0],
                2.5,
                0.88,
                false,
            ),
            FluxExactModifier::source_fill(
                [0.30, 0.48],
                [0.08, 0.34],
                -2852.0,
                [-0.6, 0.0],
                2.0,
                0.70,
                false,
            ),
        ];
        let m_a = prepare_frame_modifiers(&base, Preset::Waterfall, 0.70, true, 512.0, 0.0);
        let m_b = prepare_frame_modifiers(&base, Preset::Waterfall, 2.20, true, 512.0, 0.0);
        // Upstream sources (u > 0.65) oscillate dynamically in velocity, headwater target, and lateral uv
        assert!((m_a[0].params0[0] - m_b[0].params0[0]).abs() > 0.20);
        assert!((m_a[1].params0[2] - m_b[1].params0[2]).abs() > 1.00);
        assert!((m_a[0].uv_rect[1] - m_b[0].uv_rect[1]).abs() > 1e-2);
        // Downstream plunge sink stays unaffected
        assert!((m_a[2].params0[2] - base[2].params0[2]).abs() < 1e-6);

        let m_surge = prepare_frame_modifiers(&base, Preset::Waterfall, 1.35, true, 512.0, 2.0);
        assert_eq!(m_surge.len(), base.len() + 1);
    }

    #[test]
    fn waterfall_emitters_and_rock_ledges_parity() {
        let (dom_center, _, water_y, wf_site) = Preset::Waterfall.domain_spec();
        let site = wf_site.expect("waterfall site");
        let emitters = build_preset_emitters(Preset::Waterfall, water_y, dom_center, Some(site));
        assert_eq!(
            emitters.len(),
            10,
            "expected 3 lip + 3 mid-cliff + 4 plunge-pool emitters"
        );
        assert!(
            emitters[..3]
                .iter()
                .all(|e| e.flags[1] == FluidParticleKind::PlungeSpray as u32),
            "upper cliff lip must emit fine PlungeSpray droplets (no floating skyline mist cotton balls)"
        );
        assert!(
            emitters[3..]
                .iter()
                .all(|e| e.flags[1] == FluidParticleKind::WaterfallMist as u32
                    && e.size_life_bias[3] >= 0.20),
            "mid-cliff and plunge-pool tiers must emit balanced vaporizing WaterfallMist plumes"
        );
        let ledges = waterfall_rock_ledges(site);
        assert_eq!(ledges.len(), 3);
        assert!(
            ledges
                .iter()
                .all(|l| l.radius_m > 0.5 && l.half_width_m > 4.0)
        );
    }

    #[test]
    fn shaders_compile_and_contain_ue59_and_ac3_features() {
        assert!(FLUX_BLIT_WGSL.contains("wet_state[ic].x"));
        assert!(FLUX_BLIT_WGSL.contains("nh_out"));
        assert!(TAA_RESOLVE_WGSL.contains("pre_water_depth_tex"));
        assert!(TAA_RESOLVE_WGSL.contains("flux_state_tex"));
        assert!(SCENE_V2_WGSL.contains("ac3_foam_density"));
        assert!(SCENE_V2_WGSL.contains("3.6812"));
        assert!(SCENE_V2_WGSL.contains("0.12 / max(abs(dot(N, V)), 0.35)"));
        assert!(SCENE_V2_WGSL.contains("0x7fc00000u"));
        assert!(SCENE_V2_WGSL.contains("WF_FOAM_NORMAL_SCALE: f32 = 1.0"));
        assert!(SCENE_V2_WGSL.contains("WF_STREAK_SHADE: f32 = 0.38"));
        assert!(SCENE_V2_WGSL.contains("WF_STREAK_MIP_BIAS: f32 = 0.15"));
        assert!(SCENE_V2_WGSL.contains("WF_STATE_FOAM_SCALE: f32 = 0.06"));
        assert!(SCENE_V2_WGSL.contains("above_pool_cliff > 0.35"));
        assert!(
            SCENE_V2_WGSL.contains("pow(clamp((foam_cov - 0.32) / 0.68, 0.0, 1.0), 1.85) * 0.65")
        );

        let instance = Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })) else {
            return;
        };
        let mut limits = Limits::default();
        limits.max_sampled_textures_per_shader_stage = adapter
            .limits()
            .max_sampled_textures_per_shader_stage
            .min(32);
        let Ok((device, _queue)) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Shader Validation Test Device"),
            required_limits: limits,
            ..Default::default()
        })) else {
            return;
        };

        let blit_mod = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Test FluxBlit"),
            source: ShaderSource::Wgsl(FLUX_BLIT_WGSL.into()),
        });
        let _ = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Test TaaResolve"),
            source: ShaderSource::Wgsl(TAA_RESOLVE_WGSL.into()),
        });
        let _ = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Test SceneV2"),
            source: ShaderSource::Wgsl(SCENE_V2_WGSL.into()),
        });
        let _ = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Test AgxPost"),
            source: ShaderSource::Wgsl(AGX_POST_WGSL.into()),
        });
        let blit_bgl = create_blit_bgl(&device);
        let _ = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("Test cs_blit Pipeline"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&blit_bgl)],
                immediate_size: 0,
            })),
            module: &blit_mod,
            entry_point: Some("cs_blit"),
            compilation_options: Default::default(),
            cache: None,
        });
        let _ = create_scene_bgl(&device);

        // Validate TaaState pipeline + flow-aware bindings end-to-end on Metal
        let mk_tex = |fmt: TextureFormat, usage: TextureUsages| {
            let t = device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: fmt,
                usage,
                view_formats: &[],
            });
            let v = t.create_view(&Default::default());
            (t, v)
        };
        let (_hdr_t, hdr_v) = mk_tex(
            HDR_FORMAT,
            TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
        );
        let (_fd_t, fd_v) = mk_tex(DEPTH_FORMAT, TextureUsages::TEXTURE_BINDING);
        let (_rd_t, rd_v) = mk_tex(DEPTH_FORMAT, TextureUsages::TEXTURE_BINDING);
        let ls = device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let _taa = TaaState::new(&device, 64, 64, &hdr_v, &fd_v, &rd_v, &ls);
    }
}
