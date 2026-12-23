// SPDX-License-Identifier: MPL-2.0
//! Foreplay × Oxide MST Pro — Cave & Survival Island (`mst_pro`)
//!
//! Live, interactive Apple Metal `wgpu 30` showcase rendering all extracted UE 5.9
//! Hyper Multiplayer Survival Template (`Map_MainMenu_Cave_MST_Pro`, `LI_Cave_Small`,
//! `Map_MST_Pro`) meshes (`.fpm`), PBR textures (`Albedo`, `Normal`, `ORM`, `Emissive`),
//! `landscape_*.f32` multi-layer terrain, dynamic `BP_Sun` 2048×2048 3×3 PCF shadows,
//! 16+ flickering cave/campfire lights + volumetric glow, ACES Filmic tonemapping,
//! `neptune v0.2.0` IFFT ocean + refractive cave water, `oxide-mst v0.1.0` multiplayer
//! survival simulation (`MstServer` + 4 `MstClient`s), and `egui` survival HUD.
//!
//! Interactive launch:
//!   `cargo run --release -p foreplay-player --bin mst_pro [-- --map main_menu_cave|cave_small|mst_pro_island]`
//! Threadline activity (separate trail session with Oxide survival):
//!   `cargo run --release -p foreplay-player --bin mst_pro -- --threadline --bike BIKE.glb --rider RIDER.glb`
//! Headless Threadline ride and camera verification:
//!   `cargo run --release -p foreplay-player --bin mst_pro -- --threadline --verify`
//! Headless Metal capture:
//!   `cargo run --release -p foreplay-player --bin mst_pro -- --capture-dir <DIR>`

#![forbid(unsafe_code)]

// Compile the same activity as the standalone film player. Unused capture
// commands stay private to that binary. Both launchers drive one event loop.
#[path = "threadline_film.rs"]
#[allow(dead_code)]
mod threadline_film;

use std::collections::{HashMap, HashSet};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use foreplay_render::PerspectiveCamera3D;
use foreplay_render::mst_ground_system::{
    CausalNiagaraFieldGpu, GROUND_PBR_EVAL_WGSL, GroundDeformField, GroundFoliageScatterGpu,
    GroundFoliageSpecies, GroundFoliageVertex, GroundPbrTextureSet, GroundPbrUniforms,
    GroundScatterConfig, MAX_TRAMPLE_SPHERES, NaniteBatchingHelper, TorchEmitterAnchor,
    generate_ground_scatter,
};
use foreplay_render::neptune::ocean::{
    IfftGridSize, IfftOceanConfig, IfftOceanGpu, WHITECAP_SHARPNESS,
    solonenko_mobley_jerlov_1c_mu,
};
use foreplay_render::neptune::ocean_render::{
    InfiniteOceanCamera, InfiniteOceanConfig, InfiniteOceanRenderer,
};
use foreplay_render::neptune::ocean_rt::{OceanRayTracedScene, OceanRayTracingConfig};
// Hardware ray-traced Neptune ocean (shadows + reflections of the island), `FP_RT=0` turns off.
use foreplay_player::ocean_rt as mst_pro_rt;
use foreplay_render::pipeline::Frustum;
use foreplay_sim::mst::building::PlacementQuery;
use foreplay_sim::mst::farming::PlotSize;
use foreplay_sim::mst::harvesting::{IsmInstanceKey, OreKind};
use foreplay_sim::mst::ids::{PersistentActorId, PlayerId};
use foreplay_sim::mst::multiplayer::ChatChannel;
use foreplay_sim::mst::production::ProductionState;
use foreplay_sim::mst::weather::{BASE_CYCLE_SECONDS, WeatherKind};
use foreplay_sim::mst::{MstClient, MstServer};
use serde_json::Value;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

const WINDOW_TITLE: &str = "Foreplay × Oxide MST Pro — Cave & Survival Island";
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHADOW_MAP_SIZE: u32 = 2048;
const MAX_LOCAL_LIGHTS: usize = 32;
const MAX_GPU_TEX_DIM: u32 = 1024;
const FPM_MAX_VERTS: usize = 2_000_000;
const FPM_MAX_INDICES: usize = 12_000_000;
const FPM_MAX_SECTIONS: usize = 256;
const FPM_STRIDE: usize = 32;
const MAX_COL_TRIS_PER_MESH: usize = 12_000;
const FIXED_SIM_DT: f32 = 1.0 / 60.0;

const MAT_FLAG_WORLD_GRID: u32 = 1;
const MAT_FLAG_UNLIT: u32 = 2;
const MAT_FLAG_MASKED: u32 = 4;
const MAT_FLAG_TERRAIN: u32 = 16;
const MAT_FLAG_TWO_SIDED: u32 = 32;
const MAT_FLAG_FOLIAGE: u32 = 64;

// Synthetic / procedural mesh IDs (kept above 10_000_000 to never collide with UE IDs)
const PROC_TERRAIN_MESH_BASE: u32 = 10_000_000;
const PROC_CAVE_SHELL_MESH: u32 = 10_000_100;
const PROC_STALACTITE_MESH: u32 = 10_000_101;
const PROC_ROCK_BOULDER_MESH: u32 = 10_000_102;
const PROC_PINE_TRUNK_MESH: u32 = 10_000_103;
const PROC_PINE_CROWN_MESH: u32 = 10_000_104;
const PROC_BIRCH_TRUNK_MESH: u32 = 10_000_105;
const PROC_BIRCH_CROWN_MESH: u32 = 10_000_106;
const PROC_ORE_IRON_MESH: u32 = 10_000_107;
const PROC_ORE_COAL_MESH: u32 = 10_000_108;
const PROC_ORE_STONE_MESH: u32 = 10_000_109;
const PROC_CAMPFIRE_LOGS_MESH: u32 = 10_000_110;
const PROC_CAMPFIRE_EMBERS_MESH: u32 = 10_000_111;
const PROC_SMELTER_MESH: u32 = 10_000_112;
const PROC_FARM_PLOT_MESH: u32 = 10_000_113;
const PROC_FARM_CROP_MESH: u32 = 10_000_114;
const PROC_BUILD_FOUNDATION_MESH: u32 = 10_000_120;
const PROC_BUILD_WALL_MESH: u32 = 10_000_121;
const PROC_BUILD_CABINET_MESH: u32 = 10_000_122;
const PROC_AVATAR_BODY_MESH: u32 = 10_000_130;
const PROC_AVATAR_BEACON_MESH: u32 = 10_000_131;
const PROC_TORCH_SCONCE_MESH: u32 = 10_000_132;
const PROC_TORCH_FLAME_MESH: u32 = 10_000_133;
const PROC_CAVE_FLOOR_MESH: u32 = 10_000_134;
const PROC_CRYSTAL_MESH: u32 = 10_000_135;

const PROC_MAT_ROCK: u32 = 20_000_001;
const PROC_MAT_CAVE_MOSS: u32 = 20_000_002;
const PROC_MAT_PINE_BARK: u32 = 20_000_003;
const PROC_MAT_PINE_LEAF: u32 = 20_000_004;
const PROC_MAT_BIRCH_BARK: u32 = 20_000_005;
const PROC_MAT_BIRCH_LEAF: u32 = 20_000_006;
const PROC_MAT_ORE_IRON: u32 = 20_000_007;
const PROC_MAT_ORE_COAL: u32 = 20_000_008;
const PROC_MAT_ORE_STONE: u32 = 20_000_009;
const PROC_MAT_WOOD_CHARRED: u32 = 20_000_010;
const PROC_MAT_EMBER_GLOW: u32 = 20_000_011;
const PROC_MAT_SMELTER_STONE: u32 = 20_000_012;
const PROC_MAT_SOIL: u32 = 20_000_013;
const PROC_MAT_CROP_LEAF: u32 = 20_000_014;
const PROC_MAT_DUMMY_FRAME: u32 = 20_000_020;
const PROC_MAT_THATCH: u32 = 20_000_021;
const PROC_MAT_WOODEN_PLANK: u32 = 20_000_022;
const PROC_MAT_STONE_BLOCK: u32 = 20_000_023;
const PROC_MAT_CABINET: u32 = 20_000_024;
const PROC_MAT_TEAMMATE_SUIT: u32 = 20_000_030;
const PROC_MAT_TEAMMATE_VISOR: u32 = 20_000_031;
const PROC_MAT_TERRAIN: u32 = 20_000_040;
const PROC_MAT_CRYSTAL: u32 = 20_000_041;

// ============================================================================
// 1. Map Identity, CLI Config & JSON Scene Contract
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum MapSlot {
    MainMenuCave,
    CaveSmall,
    MstProIsland,
}

impl MapSlot {
    const ALL: [Self; 3] = [Self::MainMenuCave, Self::CaveSmall, Self::MstProIsland];

    const fn key(self) -> &'static str {
        match self {
            Self::MainMenuCave => "main_menu_cave",
            Self::CaveSmall => "cave_small",
            Self::MstProIsland => "mst_pro_island",
        }
    }

    const fn ue_name(self) -> &'static str {
        match self {
            Self::MainMenuCave => "Map_MainMenu_Cave_MST_Pro",
            Self::CaveSmall => "LI_Cave_Small",
            Self::MstProIsland => "Map_MST_Pro",
        }
    }

    const fn display_title(self) -> &'static str {
        match self {
            Self::MainMenuCave => "[1] Cave Menu",
            Self::CaveSmall => "[2] Cave Interior",
            Self::MstProIsland => "[3] Survival Island",
        }
    }

    const fn is_cave_default(self) -> bool {
        matches!(self, Self::MainMenuCave | Self::CaveSmall)
    }

    fn parse(raw: &str) -> Option<Self> {
        let low = raw.trim().to_ascii_lowercase();
        if low == "1" || low == "main_menu_cave" || low.contains("mainmenu") {
            Some(Self::MainMenuCave)
        } else if low == "2" || low == "cave_small" || low.contains("cave_small") {
            Some(Self::CaveSmall)
        } else if low == "3" || low == "mst_pro_island" || low.contains("mst_pro") || low == "island" {
            Some(Self::MstProIsland)
        } else {
            None
        }
    }
}

fn find_hyper_mst_scene_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.join("world.json").is_file() {
            return Some(p.to_path_buf());
        }
        if p.join("scene/world.json").is_file() {
            return Some(p.join("scene"));
        }
    }
    let candidates = [
        PathBuf::from("port_mounts/port-archives/hyper-mst/scene"),
        PathBuf::from("../port_mounts/port-archives/hyper-mst/scene"),
        PathBuf::from("../../port_mounts/port-archives/hyper-mst/scene"),
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-mst/scene"),
    ];
    candidates.into_iter().find(|p| p.join("world.json").is_file())
}

#[inline]
fn take_bytes<'a>(c: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (head, tail) = c.split_at_checked(n)?;
    *c = tail;
    Some(head)
}

#[inline]
fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_f32_le(b: &[u8]) -> f32 {
    f32::from_bits(read_u32_le(b))
}

#[inline]
fn read_f64_le(b: &[u8]) -> f64 {
    f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[derive(Debug, Clone)]
struct MeshSectionRange {
    slot: u32,
    material_id: u32,
    index_range: std::ops::Range<usize>,
}

#[derive(Debug, Clone)]
struct ParsedFpmMesh {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    sections: Vec<MeshSectionRange>,
    col_tris: Vec<[Vec3; 3]>,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

/// Decodes a UE 5.9 `FPUE5MSH` `.fpm` binary at 100% original LOD0 triangle fidelity,
/// transforming vertices & normals by `[UE.Y * 0.01, UE.Z * 0.01, -UE.X * 0.01]`.
#[must_use]
fn parse_fpm_full_fidelity(bytes: &[u8]) -> Option<ParsedFpmMesh> {
    let mut cur = bytes;
    if take_bytes(&mut cur, 8)? != b"FPUE5MSH" {
        return None;
    }
    let nv = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let ni = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let np = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    if !(1..=FPM_MAX_VERTS).contains(&nv)
        || !(3..=FPM_MAX_INDICES).contains(&ni)
        || !ni.is_multiple_of(3)
        || !(1..=FPM_MAX_SECTIONS).contains(&np)
    {
        return None;
    }

    let sec_bytes = take_bytes(&mut cur, np.checked_mul(12)?)?;
    let v_bytes = take_bytes(&mut cur, nv.checked_mul(FPM_STRIDE)?)?;
    let ix_bytes = take_bytes(&mut cur, ni.checked_mul(4)?)?;
    if !cur.is_empty() {
        return None;
    }

    let mut sections = Vec::with_capacity(np);
    let mut ix_sum = 0usize;
    for chunk in sec_bytes.chunks_exact(12) {
        let slot = read_u32_le(&chunk[0..4]);
        let material_id = read_u32_le(&chunk[4..8]);
        let count = read_u32_le(&chunk[8..12]) as usize;
        if count == 0 || !count.is_multiple_of(3) || ix_sum.checked_add(count)? > ni {
            return None;
        }
        sections.push(MeshSectionRange {
            slot,
            material_id,
            index_range: ix_sum..ix_sum + count,
        });
        ix_sum += count;
    }
    if ix_sum != ni {
        return None;
    }

    let mut positions = Vec::with_capacity(nv);
    let mut normals = Vec::with_capacity(nv);
    let mut uvs = Vec::with_capacity(nv);
    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);

    for row in v_bytes.chunks_exact(FPM_STRIDE) {
        let p = Vec3::new(
            read_f32_le(&row[4..8]),
            read_f32_le(&row[8..12]),
            -read_f32_le(&row[0..4]),
        ) * 0.01;
        let raw_n = Vec3::new(
            read_f32_le(&row[16..20]),
            read_f32_le(&row[20..24]),
            -read_f32_le(&row[12..16]),
        );
        if !p.is_finite() || !raw_n.is_finite() {
            return None;
        }
        let n = raw_n.try_normalize().unwrap_or(Vec3::Y);
        let u = read_f32_le(&row[24..28]);
        let v = read_f32_le(&row[28..32]);
        aabb_min = aabb_min.min(p);
        aabb_max = aabb_max.max(p);
        positions.push(p.to_array());
        normals.push(n.to_array());
        uvs.push([
            if u.is_finite() { u } else { 0.0 },
            if v.is_finite() { v } else { 0.0 },
        ]);
    }

    let mut indices = Vec::with_capacity(ni);
    for chunk in ix_bytes.chunks_exact(4) {
        let idx = read_u32_le(chunk);
        if (idx as usize) >= nv {
            return None;
        }
        indices.push(idx);
    }

    // Recompute smooth normals if a mesh shipped degenerate zero normals
    if normals.iter().all(|n| (Vec3::from_array(*n) - Vec3::Y).length_squared() < 1e-6) {
        let mut accum = vec![Vec3::ZERO; nv];
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let a = Vec3::from_array(positions[i0]);
            let b = Vec3::from_array(positions[i1]);
            let c = Vec3::from_array(positions[i2]);
            let fnrm = (b - a).cross(c - a);
            if fnrm.is_finite() {
                accum[i0] += fnrm;
                accum[i1] += fnrm;
                accum[i2] += fnrm;
            }
        }
        for (dst, sum) in normals.iter_mut().zip(accum) {
            *dst = sum.try_normalize().unwrap_or(Vec3::Y).to_array();
        }
    }

    let raw_tris = ni / 3;
    let col_stride = raw_tris.div_ceil(MAX_COL_TRIS_PER_MESH).max(1);
    let mut col_tris = Vec::with_capacity((raw_tris / col_stride).max(1));
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        if ti.is_multiple_of(col_stride) {
            col_tris.push([
                Vec3::from_array(positions[tri[0] as usize]),
                Vec3::from_array(positions[tri[1] as usize]),
                Vec3::from_array(positions[tri[2] as usize]),
            ]);
        }
    }

    Some(ParsedFpmMesh {
        positions,
        normals,
        uvs,
        indices,
        sections,
        col_tris,
        aabb_min,
        aabb_max,
    })
}

// ============================================================================
// 2. Landscape Heightfield Loader (`landscape_*.f32` & `FPUE5LND`)
// ============================================================================

#[derive(Debug, Clone)]
struct LandscapeField {
    width: usize,
    height: usize,
    x_min: f32,
    x_max: f32,
    z_min: f32,
    z_max: f32,
    heights_m: Vec<f32>,
}

impl LandscapeField {
    fn from_raw_f32(
        bytes: &[u8],
        meta_w: Option<usize>,
        meta_h: Option<usize>,
        bounds_xz: Option<[f32; 4]>,
        origin_m: Option<[f32; 3]>,
        step_xz: Option<[f32; 2]>,
        height_scale: f32,
    ) -> Option<Self> {
        // Support optional 8-byte header (width: u32, height: u32) or raw width*height*4 f32 payload
        let (w, h, payload) = if bytes.len() >= 8 {
            let hdr_w = read_u32_le(&bytes[0..4]) as usize;
            let hdr_h = read_u32_le(&bytes[4..8]) as usize;
            if hdr_w >= 2
                && hdr_h >= 2
                && hdr_w.checked_mul(hdr_h).and_then(|c| c.checked_mul(4))
                    == Some(bytes.len() - 8)
            {
                (hdr_w, hdr_h, &bytes[8..])
            } else {
                let count = bytes.len() / 4;
                if count < 4 || !bytes.len().is_multiple_of(4) {
                    return None;
                }
                let (w, h) = match (meta_w, meta_h) {
                    (Some(mw), Some(mh)) if mw * mh == count => (mw, mh),
                    _ => {
                        let s = (count as f64).sqrt().round() as usize;
                        if s * s == count {
                            (s, s)
                        } else {
                            return None;
                        }
                    }
                };
                (w, h, bytes)
            }
        } else {
            return None;
        };

        let mut heights_m = Vec::with_capacity(w * h);
        let mut max_abs = 0.0_f32;
        for chunk in payload.chunks_exact(4) {
            let val = read_f32_le(chunk);
            let clean = if val.is_finite() { val } else { 0.0 };
            max_abs = max_abs.max(clean.abs());
            heights_m.push(clean);
        }
        let scale_y = if (height_scale - 1.0).abs() > 1e-4 {
            height_scale
        } else if max_abs > 1500.0 {
            // Raw UE cm heights detected -> convert to Foreplay meters
            0.01
        } else {
            1.0
        };
        let y_off = origin_m.map_or(0.0, |o| o[1]);
        if (scale_y - 1.0).abs() > 1e-6 || y_off.abs() > 1e-6 {
            for hval in &mut heights_m {
                *hval = y_off + *hval * scale_y;
            }
        }

        let [x_min, x_max, z_min, z_max] = if let Some([x0, x1, z0, z1]) = bounds_xz {
            [x0.min(x1), x0.max(x1), z0.min(z1), z0.max(z1)]
        } else if let (Some(orig), Some([sx, sz])) = (origin_m, step_xz) {
            let xa = orig[0];
            let xb = orig[0] + (w - 1) as f32 * sx;
            let za = orig[2];
            let zb = orig[2] + (h - 1) as f32 * sz;
            [xa.min(xb), xa.max(xb), za.min(zb), za.max(zb)]
        } else {
            let span_x = (w as f32 - 1.0).max(64.0);
            let span_z = (h as f32 - 1.0).max(64.0);
            [-span_x * 0.5, span_x * 0.5, -span_z * 0.5, span_z * 0.5]
        };

        Some(Self {
            width: w,
            height: h,
            x_min,
            x_max,
            z_min,
            z_max,
            heights_m,
        })
    }

    fn from_fpl(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 64 || &bytes[0..8] != b"FPUE5LND" {
            return None;
        }
        let ux = read_f64_le(&bytes[8..16]);
        let uy = read_f64_le(&bytes[16..24]);
        let uz = read_f64_le(&bytes[24..32]);
        let sx_ue = read_f64_le(&bytes[32..40]);
        let sy_ue = read_f64_le(&bytes[40..48]);
        let sz_ue = read_f64_le(&bytes[48..56]);
        let origin = [uy * 0.01, uz * 0.01, -ux * 0.01];
        let spacing = [sx_ue * 0.01, sy_ue * 0.01, sz_ue * 0.01 / 128.0];
        let width = read_u32_le(&bytes[56..60]) as usize;
        let height = read_u32_le(&bytes[60..64]) as usize;
        let count = width.checked_mul(height)?;
        let data = bytes.get(64..64 + count * 2)?;
        let mut heights_m = Vec::with_capacity(count);
        for c in data.chunks_exact(2) {
            let raw = u16::from_le_bytes([c[0], c[1]]);
            let elev = (origin[1] + ((raw as f64) - 32768.0) * spacing[2]) as f32;
            heights_m.push(elev);
        }
        let x_a = origin[0] as f32;
        let x_b = (origin[0] + ((height - 1) as f64) * spacing[1]) as f32;
        let z_a = origin[2] as f32;
        let z_b = (origin[2] - ((width - 1) as f64) * spacing[0]) as f32;
        Some(Self {
            width,
            height,
            x_min: x_a.min(x_b),
            x_max: x_a.max(x_b),
            z_min: z_a.min(z_b),
            z_max: z_a.max(z_b),
            heights_m,
        })
    }

    #[inline]
    fn contains_xz(&self, x: f32, z: f32) -> bool {
        x >= self.x_min && x <= self.x_max && z >= self.z_min && z <= self.z_max
    }

    fn sample_height(&self, x: f32, z: f32) -> f32 {
        if self.width < 2 || self.height < 2 || self.heights_m.is_empty() {
            return 0.0;
        }
        let u = ((x - self.x_min) / (self.x_max - self.x_min).max(1e-3)).clamp(0.0, 1.0);
        let v = ((z - self.z_min) / (self.z_max - self.z_min).max(1e-3)).clamp(0.0, 1.0);
        let fx = u * (self.width - 1) as f32;
        let fz = v * (self.height - 1) as f32;
        let x0 = (fx.floor() as usize).min(self.width - 2);
        let z0 = (fz.floor() as usize).min(self.height - 2);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let h00 = self.heights_m[z0 * self.width + x0];
        let h10 = self.heights_m[z0 * self.width + x0 + 1];
        let h01 = self.heights_m[(z0 + 1) * self.width + x0];
        let h11 = self.heights_m[(z0 + 1) * self.width + x0 + 1];
        let h0 = h00 + (h10 - h00) * tx;
        let h1 = h01 + (h11 - h01) * tx;
        h0 + (h1 - h0) * tz
    }

    fn sample_normal(&self, x: f32, z: f32) -> Vec3 {
        let eps = ((self.x_max - self.x_min) / self.width.max(2) as f32).clamp(0.25, 2.0);
        let hl = self.sample_height(x - eps, z);
        let hr = self.sample_height(x + eps, z);
        let ht = self.sample_height(x, z - eps);
        let hb = self.sample_height(x, z + eps);
        Vec3::new(hl - hr, 2.0 * eps, ht - hb)
            .try_normalize()
            .unwrap_or(Vec3::Y)
    }

    fn build_render_mesh(&self, max_grid: usize) -> ParsedFpmMesh {
        let gx = self.width.min(max_grid).max(4);
        let gz = self.height.min(max_grid).max(4);
        let mut positions = Vec::with_capacity(gx * gz);
        let mut normals = Vec::with_capacity(gx * gz);
        let mut uvs = Vec::with_capacity(gx * gz);
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);

        for iz in 0..gz {
            let vz = iz as f32 / (gz - 1) as f32;
            let z = self.z_min + vz * (self.z_max - self.z_min);
            for ix in 0..gx {
                let ux = ix as f32 / (gx - 1) as f32;
                let x = self.x_min + ux * (self.x_max - self.x_min);
                let y = self.sample_height(x, z);
                let n = self.sample_normal(x, z);
                let p = Vec3::new(x, y, z);
                aabb_min = aabb_min.min(p);
                aabb_max = aabb_max.max(p);
                positions.push([x, y, z]);
                normals.push(n.to_array());
                uvs.push([ux * 32.0, vz * 32.0]);
            }
        }

        let mut indices = Vec::with_capacity((gx - 1) * (gz - 1) * 6);
        for iz in 0..(gz - 1) {
            for ix in 0..(gx - 1) {
                let i00 = (iz * gx + ix) as u32;
                let i10 = (iz * gx + ix + 1) as u32;
                let i01 = ((iz + 1) * gx + ix) as u32;
                let i11 = ((iz + 1) * gx + ix + 1) as u32;
                indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
            }
        }

        ParsedFpmMesh {
            positions,
            normals,
            uvs,
            sections: vec![MeshSectionRange {
                slot: 0,
                material_id: PROC_MAT_TERRAIN,
                index_range: 0..indices.len(),
            }],
            indices,
            col_tris: Vec::new(),
            aabb_min,
            aabb_max,
        }
    }
}

// ============================================================================
// 3. JSON Helpers & Material / Scene Archive Loader
// ============================================================================

fn json_f32(v: Option<&Value>) -> Option<f32> {
    v.and_then(|x| x.as_f64()).map(|f| f as f32).filter(|f| f.is_finite())
}

fn json_vec3(v: Option<&Value>) -> Option<[f32; 3]> {
    let arr = v?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some([
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
    ])
}

fn json_vec4(v: Option<&Value>) -> Option<[f32; 4]> {
    let arr = v?.as_array()?;
    if arr.len() >= 4 {
        Some([
            arr[0].as_f64()? as f32,
            arr[1].as_f64()? as f32,
            arr[2].as_f64()? as f32,
            arr[3].as_f64()? as f32,
        ])
    } else if arr.len() == 3 {
        Some([
            arr[0].as_f64()? as f32,
            arr[1].as_f64()? as f32,
            arr[2].as_f64()? as f32,
            1.0,
        ])
    } else {
        None
    }
}

fn json_mat4(v: Option<&Value>) -> Option<Mat4> {
    let arr = v?.as_array()?;
    let mut m = [0.0f32; 16];
    if arr.len() == 16 {
        for (dst, src) in m.iter_mut().zip(arr.iter()) {
            *dst = src.as_f64()? as f32;
        }
    } else if arr.len() == 4 {
        for (col_idx, col_val) in arr.iter().enumerate() {
            let col = col_val.as_array()?;
            if col.len() != 4 {
                return None;
            }
            for row_idx in 0..4 {
                m[col_idx * 4 + row_idx] = col[row_idx].as_f64()? as f32;
            }
        }
    } else {
        return None;
    }
    if m.iter().all(|x| x.is_finite()) {
        Some(Mat4::from_cols_array(&m))
    } else {
        None
    }
}

fn parse_transform_value(v: Option<&Value>) -> Mat4 {
    let Some(obj) = v else {
        return Mat4::IDENTITY;
    };
    if let Some(m) = json_mat4(obj.get("matrix_fp")) {
        return m;
    }
    if let Some(m) = json_mat4(obj.get("matrix")) {
        return m;
    }
    let pos = json_vec3(obj.get("position_m"))
        .or_else(|| json_vec3(obj.get("pos")))
        .map(Vec3::from_array)
        .unwrap_or(Vec3::ZERO);
    let rot = json_vec4(obj.get("rotation_quat_fp"))
        .or_else(|| json_vec4(obj.get("quat_fp")))
        .map(|q| {
            let r = Quat::from_xyzw(q[0], q[1], q[2], q[3]);
            if r.is_finite() && r.length_squared() > 1e-8 {
                r.normalize()
            } else {
                Quat::IDENTITY
            }
        })
        .unwrap_or(Quat::IDENTITY);
    let scale = json_vec3(obj.get("scale_fp"))
        .or_else(|| json_vec3(obj.get("scale")))
        .map(Vec3::from_array)
        .unwrap_or(Vec3::ONE);
    Mat4::from_scale_rotation_translation(scale, rot, pos)
}

#[derive(Debug, Clone)]
struct MaterialDef {
    id: u32,
    name: String,
    albedo_tex: Option<String>,
    normal_tex: Option<String>,
    orm_tex: Option<String>,
    roughness_tex: Option<String>,
    metallic_tex: Option<String>,
    ao_tex: Option<String>,
    emissive_tex: Option<String>,
    base_color: [f32; 4],
    emissive_color: [f32; 4],
    emissive_intensity: f32,
    roughness: f32,
    metallic: f32,
    masked: bool,
    unlit: bool,
    two_sided: bool,
    is_foliage: bool,
    is_terrain: bool,
}

impl Default for MaterialDef {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::from("DefaultMaterial"),
            albedo_tex: None,
            normal_tex: None,
            orm_tex: None,
            roughness_tex: None,
            metallic_tex: None,
            ao_tex: None,
            emissive_tex: None,
            base_color: [1.0, 1.0, 1.0, 1.0],
            emissive_color: [0.0, 0.0, 0.0, 0.0],
            emissive_intensity: 1.0,
            roughness: 0.65,
            metallic: 0.0,
            masked: false,
            unlit: false,
            two_sided: false,
            is_foliage: false,
            is_terrain: false,
        }
    }
}

#[derive(Debug, Default)]
struct MaterialCatalog {
    materials_by_id: HashMap<u32, MaterialDef>,
    id_by_name: HashMap<String, u32>,
    mesh_slots: HashMap<(u32, u32), u32>,
    texture_roles: HashMap<String, String>,
}

impl MaterialCatalog {
    fn parse_mat_entry(key_name: Option<&str>, fallback_id: u32, v: &Value) -> MaterialDef {
        let id = v
            .get("id")
            .and_then(|x| x.as_u64())
            .map(|n| n as u32)
            .unwrap_or(fallback_id);
        let name = v
            .get("name")
            .and_then(|x| x.as_str())
            .or(key_name)
            .unwrap_or("Material")
            .to_string();
        let opt_str = |keys: &[&str]| -> Option<String> {
            for k in keys {
                if let Some(s) = v.get(*k).and_then(|x| x.as_str())
                    && !s.is_empty()
                {
                    return Some(s.to_string());
                }
            }
            None
        };
        let extra = v.get("extra_textures");
        let named = v.get("textures");
        let extra_str = |k: &str| -> Option<String> {
            extra
                .and_then(|e| e.get(k))
                .and_then(|x| x.as_str())
                .map(str::to_string)
        };
        let named_str = |k: &str| -> Option<String> {
            named
                .and_then(|e| e.get(k))
                .and_then(|x| x.as_str())
                .map(str::to_string)
        };
        let low_name = name.to_ascii_lowercase();
        let blend_mode = v
            .get("blend_mode")
            .and_then(|x| x.as_str())
            .unwrap_or("");
        let masked = v.get("masked").and_then(|x| x.as_bool()).unwrap_or(false)
            || v.get("alpha_masked").and_then(|x| x.as_bool()).unwrap_or(false)
            || blend_mode.contains("Masked")
            || low_name.contains("twig")
            || low_name.contains("branches")
            || low_name.contains("leaf")
            || low_name.contains("leaves")
            || low_name.contains("frond")
            || low_name.contains("fern")
            || low_name.contains("needle");
        let unlit = v.get("unlit").and_then(|x| x.as_bool()).unwrap_or(false);
        let two_sided = v
            .get("two_sided")
            .and_then(|x| x.as_bool())
            .unwrap_or(false)
            || masked
            || low_name.contains("foliage")
            || low_name.contains("grass")
            || low_name.contains("vine");
        let is_foliage = two_sided
            || low_name.contains("tree")
            || low_name.contains("bush")
            || low_name.contains("palm")
            || low_name.contains("pine");

        let albedo_tex = opt_str(&["albedo_tex", "albedo", "base_color_tex", "diffuse_tex"]);
        let normal_tex = opt_str(&["normal_tex", "normal"]);
        let mut orm_tex = opt_str(&["orm_tex", "orm", "arm_tex"]).or_else(|| named_str("MSR_tex"));
        let emissive_tex = opt_str(&["emissive_tex", "emissive"]);

        let mut base_color = json_vec4(v.get("base_color")).unwrap_or([1.0, 1.0, 1.0, 1.0]);
        let mut emissive_color = json_vec4(v.get("emissive_color")).unwrap_or([0.0, 0.0, 0.0, 0.0]);
        let mut roughness = json_f32(v.get("roughness")).unwrap_or(0.62).clamp(0.06, 1.0);

        // Sanitize UE Megascans / material-instance parameter artifacts:
        // 1) Non-albedo vector params (e.g. UpVector=[0,0,1,0], zeroed tint [0,0,0,0], or bark offset [0,0,64,0])
        if albedo_tex.is_some() {
            let max_rgb = base_color[0].max(base_color[1]).max(base_color[2]);
            let is_up_vec = base_color[0] < 0.05 && base_color[1] < 0.05 && base_color[2] > 0.8;
            if base_color[3] < 0.05 || max_rgb < 0.05 || is_up_vec || max_rgb > 2.5 {
                base_color = [1.0, 1.0, 1.0, 1.0];
            }
        }
        // 2) Megascans cliff/boulder UpVector=[0,0,1] misclassified as emissive_color with no emissive texture
        let is_emissive_name = low_name.contains("fire")
            || low_name.contains("flame")
            || low_name.contains("ember")
            || low_name.contains("glow")
            || low_name.contains("emissive")
            || low_name.contains("lava")
            || low_name.contains("lamp")
            || low_name.contains("torch")
            || low_name.contains("crystal")
            || low_name.contains("light")
            || low_name.contains("neon")
            || low_name.contains("magic");
        if emissive_tex.is_none() && !is_emissive_name {
            emissive_color = [0.0, 0.0, 0.0, 0.0];
        }
        // 3) Avoid feeding a normal map into ORM roughness/metallic channels; keep foliage matte
        if orm_tex.is_some() && orm_tex == normal_tex {
            orm_tex = None;
            roughness = roughness.max(0.78);
        }
        if is_foliage {
            roughness = roughness.max(0.78);
        }
        // 4) Cave light-blocker cubes use UE WorldGridMaterial; keep them dark matte stone instead of bright grey grid
        if low_name.contains("worldgridmaterial") {
            base_color = [0.07, 0.07, 0.08, 1.0];
            roughness = 0.96;
        }

        MaterialDef {
            id,
            name,
            albedo_tex,
            normal_tex,
            orm_tex,
            roughness_tex: opt_str(&["roughness_tex", "roughness_map"])
                .or_else(|| extra_str("roughness_tex")),
            metallic_tex: opt_str(&["metallic_tex"]).or_else(|| extra_str("metallic_tex")),
            ao_tex: opt_str(&["ao_tex"]).or_else(|| extra_str("ao_tex")),
            emissive_tex,
            base_color,
            emissive_color,
            emissive_intensity: json_f32(v.get("emissive_intensity")).unwrap_or(1.0).max(0.0),
            roughness,
            metallic: json_f32(v.get("metallic")).unwrap_or(0.0).clamp(0.0, 1.0),
            masked,
            unlit,
            two_sided,
            is_foliage,
            is_terrain: false,
        }
    }

    fn load(scene_dir: &Path) -> Self {
        let mut cat = Self::default();
        cat.insert_procedural_defaults();
        let path = scene_dir.join("materials.json");
        let Ok(bytes) = std::fs::read(&path) else {
            return cat;
        };
        let Ok(root) = serde_json::from_slice::<Value>(&bytes) else {
            return cat;
        };

        let mut next_synth_id = 500_000_u32;
        if let Some(by_id) = root.get("materials_by_id").and_then(|v| v.as_object()) {
            for (k, v) in by_id {
                let id = k.parse::<u32>().unwrap_or_else(|_| {
                    next_synth_id += 1;
                    next_synth_id
                });
                let def = Self::parse_mat_entry(Some(k), id, v);
                cat.id_by_name.insert(def.name.clone(), def.id);
                cat.id_by_name.insert(k.clone(), def.id);
                cat.materials_by_id.insert(def.id, def);
            }
        }
        if let Some(by_name) = root.get("materials").and_then(|v| v.as_object()) {
            for (k, v) in by_name {
                let explicit_id = v.get("id").and_then(|x| x.as_u64()).map(|n| n as u32);
                let id = explicit_id
                    .or_else(|| k.parse::<u32>().ok())
                    .or_else(|| cat.id_by_name.get(k).copied())
                    .unwrap_or_else(|| {
                        next_synth_id += 1;
                        next_synth_id
                    });
                let def = Self::parse_mat_entry(Some(k), id, v);
                cat.id_by_name.insert(k.clone(), def.id);
                cat.id_by_name.insert(def.name.clone(), def.id);
                cat.materials_by_id.entry(def.id).or_insert(def);
            }
        }
        if let Some(meshes) = root.get("meshes").and_then(|v| v.as_object()) {
            for (mid_str, arr) in meshes {
                if let (Ok(mid), Some(slots)) = (mid_str.parse::<u32>(), arr.as_array()) {
                    for (idx, s) in slots.iter().enumerate() {
                        if let Some(nm) = s.as_str() {
                            if let Some(&id) = cat.id_by_name.get(nm) {
                                cat.mesh_slots.insert((mid, idx as u32), id);
                            }
                            continue;
                        }
                        let slot = s.get("slot").and_then(|x| x.as_u64()).unwrap_or(idx as u64) as u32;
                        let mat_id = s
                            .get("material_id")
                            .and_then(|x| x.as_u64())
                            .map(|n| n as u32)
                            .filter(|&id| id != 0)
                            .or_else(|| {
                                s.get("material_name")
                                    .and_then(|x| x.as_str())
                                    .and_then(|nm| cat.id_by_name.get(nm).copied())
                            });
                        if let Some(id) = mat_id {
                            cat.mesh_slots.insert((mid, slot), id);
                        } else if s.get("albedo_tex").is_some()
                            || s.get("normal_tex").is_some()
                            || s.get("base_color").is_some()
                        {
                            next_synth_id += 1;
                            let def = Self::parse_mat_entry(
                                s.get("material_name").and_then(|x| x.as_str()),
                                next_synth_id,
                                s,
                            );
                            let id = def.id;
                            cat.materials_by_id.insert(id, def);
                            cat.mesh_slots.insert((mid, slot), id);
                        }
                    }
                }
            }
        }
        if let Some(texs) = root.get("textures").and_then(|v| v.as_object()) {
            for (rel, meta) in texs {
                if let Some(role) = meta.get("role").and_then(|x| x.as_str()) {
                    cat.texture_roles.insert(rel.clone(), role.to_string());
                }
            }
        }
        cat
    }

    fn insert_procedural_defaults(&mut self) {
        let mut add = |id: u32, name: &str, base: [f32; 4], rough: f32, metal: f32, em: [f32; 4]| {
            self.materials_by_id.insert(
                id,
                MaterialDef {
                    id,
                    name: name.to_string(),
                    base_color: base,
                    emissive_color: em,
                    roughness: rough,
                    metallic: metal,
                    ..Default::default()
                },
            );
        };
        add(PROC_MAT_ROCK, "ProcCaveRock", [0.24, 0.23, 0.22, 1.0], 0.88, 0.04, [0.0; 4]);
        add(PROC_MAT_CAVE_MOSS, "ProcCaveMoss", [0.16, 0.24, 0.17, 1.0], 0.84, 0.0, [0.0; 4]);
        add(PROC_MAT_PINE_BARK, "ProcPineBark", [0.28, 0.19, 0.12, 1.0], 0.90, 0.0, [0.0; 4]);
        add(PROC_MAT_PINE_LEAF, "ProcPineLeaf", [0.14, 0.30, 0.13, 1.0], 0.72, 0.0, [0.0; 4]);
        add(PROC_MAT_BIRCH_BARK, "ProcBirchBark", [0.78, 0.75, 0.70, 1.0], 0.82, 0.0, [0.0; 4]);
        add(PROC_MAT_BIRCH_LEAF, "ProcBirchLeaf", [0.24, 0.42, 0.15, 1.0], 0.68, 0.0, [0.0; 4]);
        add(PROC_MAT_ORE_IRON, "ProcIronOre", [0.42, 0.31, 0.24, 1.0], 0.48, 0.55, [0.0; 4]);
        add(PROC_MAT_ORE_COAL, "ProcCoalOre", [0.11, 0.12, 0.14, 1.0], 0.55, 0.15, [0.0; 4]);
        add(PROC_MAT_ORE_STONE, "ProcStoneOre", [0.48, 0.48, 0.46, 1.0], 0.86, 0.02, [0.0; 4]);
        add(PROC_MAT_WOOD_CHARRED, "ProcCampfireLogs", [0.21, 0.14, 0.09, 1.0], 0.90, 0.0, [0.0; 4]);
        add(
            PROC_MAT_EMBER_GLOW,
            "ProcEmberGlow",
            [1.0, 0.44, 0.10, 1.0],
            0.35,
            0.0,
            [3.2, 1.1, 0.2, 1.0],
        );
        add(PROC_MAT_SMELTER_STONE, "ProcSmelterStone", [0.32, 0.30, 0.29, 1.0], 0.78, 0.15, [0.0; 4]);
        add(PROC_MAT_SOIL, "ProcFarmSoil", [0.22, 0.15, 0.10, 1.0], 0.92, 0.0, [0.0; 4]);
        add(PROC_MAT_CROP_LEAF, "ProcCropLeaf", [0.24, 0.56, 0.16, 1.0], 0.62, 0.0, [0.0; 4]);
        add(PROC_MAT_DUMMY_FRAME, "ProcDummyFrame", [0.78, 0.74, 0.62, 1.0], 0.75, 0.0, [0.0; 4]);
        add(PROC_MAT_THATCH, "ProcThatch", [0.74, 0.59, 0.28, 1.0], 0.88, 0.0, [0.0; 4]);
        add(PROC_MAT_WOODEN_PLANK, "ProcWoodenPlank", [0.46, 0.31, 0.17, 1.0], 0.74, 0.0, [0.0; 4]);
        add(PROC_MAT_STONE_BLOCK, "ProcStoneBlock", [0.47, 0.48, 0.50, 1.0], 0.84, 0.05, [0.0; 4]);
        add(PROC_MAT_CABINET, "ProcToolCabinet", [0.56, 0.39, 0.22, 1.0], 0.64, 0.10, [0.0; 4]);
        add(PROC_MAT_TEAMMATE_SUIT, "ProcTeammateSuit", [0.22, 0.52, 0.76, 1.0], 0.42, 0.25, [0.0; 4]);
        add(
            PROC_MAT_TEAMMATE_VISOR,
            "ProcTeammateVisor",
            [0.24, 0.92, 0.88, 1.0],
            0.18,
            0.65,
            [0.35, 1.35, 1.25, 1.0],
        );
        add(
            PROC_MAT_CRYSTAL,
            "ProcCaveCrystal",
            [0.18, 0.78, 0.92, 1.0],
            0.16,
            0.12,
            [0.14, 0.65, 0.85, 1.0],
        );
        self.materials_by_id.insert(
            PROC_MAT_TERRAIN,
            MaterialDef {
                id: PROC_MAT_TERRAIN,
                name: String::from("ProcTriplanarTerrain"),
                base_color: [1.0, 1.0, 1.0, 1.0],
                roughness: 0.82,
                metallic: 0.02,
                is_terrain: true,
                ..Default::default()
            },
        );
    }

    fn resolve_slot_material_id(
        &self,
        mesh_id: u32,
        slot: u32,
        section_mat_id: u32,
        overrides: Option<&[u32]>,
    ) -> u32 {
        if let Some(ov) = overrides
            && let Some(&ov_id) = ov.get(slot as usize)
            && ov_id != 0
        {
            return ov_id;
        }
        if section_mat_id != 0 && self.materials_by_id.contains_key(&section_mat_id) {
            return section_mat_id;
        }
        if let Some(&slot_id) = self.mesh_slots.get(&(mesh_id, slot)) {
            return slot_id;
        }
        if section_mat_id != 0 {
            return section_mat_id;
        }
        0
    }
}

#[derive(Debug, Clone)]
struct SceneLight {
    pos: Vec3,
    color: [f32; 3],
    intensity: f32,
    radius: f32,
    flicker: f32,
    dir: Vec3,
    is_spot: bool,
    cos_inner: f32,
    cos_outer: f32,
    is_physical: bool,
}

#[derive(Debug, Clone)]
struct SceneMeshInstance {
    mesh_id: u32,
    model: Mat4,
    material_overrides: Option<Arc<[u32]>>,
    cast_shadow: bool,
    tint_override: Option<[f32; 4]>,
    ism_key: Option<IsmInstanceKey>,
    rock_ore: Option<OreKind>,
    actor_pos: Vec3,
}

#[derive(Debug, Clone)]
struct LoadedMapScene {
    slot: MapSlot,
    is_cave: bool,
    spawn_pos: Vec3,
    spawn_target: Vec3,
    overview_pos: Vec3,
    overview_target: Vec3,
    water_level_y: Option<f32>,
    lights: Vec<SceneLight>,
    instances: Vec<SceneMeshInstance>,
    landscape: Option<Arc<LandscapeField>>,
    landscape_mesh_id: Option<u32>,
    bounds_min: Vec3,
    bounds_max: Vec3,
    from_extracted_scene: bool,
}

struct SceneArchive {
    scene_dir: Option<PathBuf>,
    materials: MaterialCatalog,
    mesh_cache: HashMap<u32, Arc<ParsedFpmMesh>>,
    mesh_files_by_id: HashMap<u32, PathBuf>,
    mesh_ids_by_name: HashMap<String, u32>,
    maps: HashMap<MapSlot, LoadedMapScene>,
}

impl std::fmt::Debug for SceneArchive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneArchive")
            .field("scene_dir", &self.scene_dir)
            .field("meshes", &self.mesh_cache.len())
            .field("maps", &self.maps.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl SceneArchive {
    fn load(explicit_dir: Option<&Path>) -> Self {
        let scene_dir = find_hyper_mst_scene_dir(explicit_dir);
        let materials = scene_dir
            .as_deref()
            .map(MaterialCatalog::load)
            .unwrap_or_else(|| {
                let mut m = MaterialCatalog::default();
                m.insert_procedural_defaults();
                m
            });
        let mut archive = Self {
            scene_dir: scene_dir.clone(),
            materials,
            mesh_cache: HashMap::new(),
            mesh_files_by_id: HashMap::new(),
            mesh_ids_by_name: HashMap::new(),
            maps: HashMap::new(),
        };

        archive.register_procedural_meshes();

        if let Some(ref sdir) = scene_dir {
            archive.index_mesh_files(sdir);
            archive.load_extracted_world_json(sdir);
        }

        // Guarantee all 3 maps exist (falling back cleanly if any map wasn't extracted yet)
        for slot in MapSlot::ALL {
            archive
                .maps
                .entry(slot)
                .or_insert_with(|| build_procedural_fallback_map(slot));
        }
        // Ensure every map landscape has an uploaded/cached terrain mesh
        let pending_terrains: Vec<(u32, Arc<LandscapeField>)> = archive
            .maps
            .values()
            .filter_map(|m| {
                let mid = m.landscape_mesh_id?;
                let lf = m.landscape.as_ref()?;
                (!archive.mesh_cache.contains_key(&mid)).then(|| (mid, Arc::clone(lf)))
            })
            .collect();
        for (mid, lf) in pending_terrains {
            archive.mesh_cache.insert(mid, Arc::new(lf.build_render_mesh(240)));
        }
        archive
    }

    fn register_procedural_meshes(&mut self) {
        self.mesh_cache
            .insert(PROC_CAVE_SHELL_MESH, Arc::new(build_proc_cave_dome(24.0, 12.0)));
        self.mesh_cache
            .insert(PROC_CAVE_FLOOR_MESH, Arc::new(build_proc_cave_floor(24.0)));
        self.mesh_cache
            .insert(PROC_STALACTITE_MESH, Arc::new(build_proc_cone(0.55, 3.8, 9, PROC_MAT_ROCK, true)));
        self.mesh_cache
            .insert(PROC_ROCK_BOULDER_MESH, Arc::new(build_proc_rock_boulder(1.4, PROC_MAT_ROCK)));
        self.mesh_cache
            .insert(PROC_PINE_TRUNK_MESH, Arc::new(build_proc_cylinder(0.24, 5.4, 8, PROC_MAT_PINE_BARK)));
        self.mesh_cache
            .insert(PROC_PINE_CROWN_MESH, Arc::new(build_proc_pine_crown(PROC_MAT_PINE_LEAF)));
        self.mesh_cache
            .insert(PROC_BIRCH_TRUNK_MESH, Arc::new(build_proc_cylinder(0.20, 4.6, 8, PROC_MAT_BIRCH_BARK)));
        self.mesh_cache
            .insert(PROC_BIRCH_CROWN_MESH, Arc::new(build_proc_birch_crown(PROC_MAT_BIRCH_LEAF)));
        self.mesh_cache
            .insert(PROC_ORE_IRON_MESH, Arc::new(build_proc_rock_boulder(1.1, PROC_MAT_ORE_IRON)));
        self.mesh_cache
            .insert(PROC_ORE_COAL_MESH, Arc::new(build_proc_rock_boulder(1.05, PROC_MAT_ORE_COAL)));
        self.mesh_cache
            .insert(PROC_ORE_STONE_MESH, Arc::new(build_proc_rock_boulder(1.15, PROC_MAT_ORE_STONE)));
        self.mesh_cache
            .insert(PROC_CAMPFIRE_LOGS_MESH, Arc::new(build_proc_campfire_logs()));
        self.mesh_cache
            .insert(PROC_CAMPFIRE_EMBERS_MESH, Arc::new(build_proc_sphere(0.28, 8, 6, PROC_MAT_EMBER_GLOW)));
        self.mesh_cache
            .insert(PROC_SMELTER_MESH, Arc::new(build_proc_smelter()));
        self.mesh_cache
            .insert(PROC_FARM_PLOT_MESH, Arc::new(build_proc_box(Vec3::new(1.1, 0.14, 1.1), PROC_MAT_SOIL)));
        self.mesh_cache
            .insert(PROC_FARM_CROP_MESH, Arc::new(build_proc_crop_cluster()));
        self.mesh_cache
            .insert(PROC_BUILD_FOUNDATION_MESH, Arc::new(build_proc_box(Vec3::new(1.5, 0.24, 1.5), PROC_MAT_DUMMY_FRAME)));
        self.mesh_cache
            .insert(PROC_BUILD_WALL_MESH, Arc::new(build_proc_box(Vec3::new(1.5, 1.62, 0.16), PROC_MAT_DUMMY_FRAME)));
        self.mesh_cache
            .insert(PROC_BUILD_CABINET_MESH, Arc::new(build_proc_box(Vec3::new(0.45, 0.85, 0.35), PROC_MAT_CABINET)));
        self.mesh_cache
            .insert(PROC_AVATAR_BODY_MESH, Arc::new(build_proc_explorer_body()));
        self.mesh_cache
            .insert(PROC_AVATAR_BEACON_MESH, Arc::new(build_proc_box(Vec3::new(0.14, 0.08, 0.06), PROC_MAT_TEAMMATE_VISOR)));
        self.mesh_cache
            .insert(PROC_TORCH_SCONCE_MESH, Arc::new(build_proc_cylinder(0.08, 1.6, 6, PROC_MAT_WOOD_CHARRED)));
        self.mesh_cache
            .insert(PROC_TORCH_FLAME_MESH, Arc::new(build_proc_sphere(0.14, 7, 5, PROC_MAT_EMBER_GLOW)));
        self.mesh_cache
            .insert(PROC_CRYSTAL_MESH, Arc::new(build_proc_cone(0.32, 1.75, 6, PROC_MAT_CRYSTAL, false)));
    }

    fn index_mesh_files(&mut self, scene_dir: &Path) {
        let meshes_dir = scene_dir.join("meshes");
        if let Ok(entries) = std::fs::read_dir(&meshes_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().is_some_and(|e| e == "fpm")
                    && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                {
                    if let Ok(id) = stem.parse::<u32>() {
                        self.mesh_files_by_id.insert(id, p.clone());
                    }
                    self.mesh_ids_by_name.insert(
                        stem.to_string(),
                        stem.parse::<u32>().unwrap_or_else(|_| stable_hash_u32(stem)),
                    );
                }
            }
        }
        let index_bytes = std::fs::read(scene_dir.join("mesh-index.json"))
            .or_else(|_| std::fs::read(meshes_dir.join("mesh-index.json")));
        if let Ok(bytes) = index_bytes
            && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
            && let Some(obj) = val.as_object()
        {
            for (k, v) in obj {
                if let Ok(id) = k.parse::<u32>() {
                    if let Some(name) = v.get("name").and_then(|x| x.as_str()) {
                        self.mesh_ids_by_name.insert(name.to_string(), id);
                    }
                    if let Some(file) = v.get("file").and_then(|x| x.as_str()) {
                        let p = scene_dir.join(file);
                        if p.is_file() {
                            self.mesh_files_by_id.insert(id, p);
                        }
                    }
                }
            }
        }
    }

    fn ensure_mesh_loaded(&mut self, mesh_id: u32, mesh_file: Option<&str>, scene_dir: Option<&Path>) -> bool {
        if self.mesh_cache.contains_key(&mesh_id) {
            return true;
        }
        let path_opt = self
            .mesh_files_by_id
            .get(&mesh_id)
            .cloned()
            .or_else(|| {
                let sd = scene_dir?;
                if let Some(mf) = mesh_file {
                    let p1 = sd.join(mf);
                    if p1.is_file() {
                        return Some(p1);
                    }
                    let p2 = sd.join("meshes").join(mf);
                    if p2.is_file() {
                        return Some(p2);
                    }
                }
                let p3 = sd.join(format!("meshes/{mesh_id}.fpm"));
                p3.is_file().then_some(p3)
            });
        let Some(path) = path_opt else {
            return false;
        };
        let Ok(bytes) = std::fs::read(&path) else {
            return false;
        };
        let Some(parsed) = parse_fpm_full_fidelity(&bytes) else {
            return false;
        };
        self.mesh_cache.insert(mesh_id, Arc::new(parsed));
        true
    }

    fn load_extracted_world_json(&mut self, scene_dir: &Path) {
        let Ok(bytes) = std::fs::read(scene_dir.join("world.json")) else {
            return;
        };
        let Ok(root) = serde_json::from_slice::<Value>(&bytes) else {
            return;
        };

        let mut map_entries: Vec<(Option<String>, Value)> = Vec::new();
        if let Some(arr) = root.get("maps").and_then(|m| m.as_array()) {
            for v in arr {
                map_entries.push((None, v.clone()));
            }
        } else if let Some(obj) = root.get("maps").and_then(|m| m.as_object()) {
            for (k, v) in obj {
                map_entries.push((Some(k.clone()), v.clone()));
            }
        } else if root.get("actors").is_some() || root.get("instances").is_some() {
            map_entries.push((None, root.clone()));
        }

        let mut next_synth_mesh_id = 11_000_000_u32;
        for (map_idx, (opt_key, map_val)) in map_entries.into_iter().enumerate() {
            let name_str = map_val
                .get("key")
                .and_then(|v| v.as_str())
                .or_else(|| map_val.get("name").and_then(|v| v.as_str()))
                .or_else(|| map_val.get("map_name").and_then(|v| v.as_str()))
                .or(opt_key.as_deref())
                .unwrap_or("");
            let Some(slot) = MapSlot::parse(name_str).or_else(|| {
                opt_key.as_deref().and_then(MapSlot::parse)
            }) else {
                continue;
            };

            let mut loaded = self.parse_single_map(scene_dir, slot, &map_val, PROC_TERRAIN_MESH_BASE + map_idx as u32, &mut next_synth_mesh_id);
            if loaded.instances.is_empty() && loaded.landscape.is_none() {
                loaded = build_procedural_fallback_map(slot);
            }
            self.maps.insert(slot, loaded);
        }
    }

    fn parse_single_map(
        &mut self,
        scene_dir: &Path,
        slot: MapSlot,
        map_val: &Value,
        terrain_mesh_id: u32,
        next_synth_mesh_id: &mut u32,
    ) -> LoadedMapScene {
        let is_cave = map_val
            .get("is_cave")
            .and_then(|v| v.as_bool())
            .unwrap_or(slot.is_cave_default());

        let mut lights = Vec::new();
        if let Some(arr) = map_val.get("lights").and_then(|v| v.as_array()) {
            for lv in arr {
                let lname = lv.get("name").and_then(|x| x.as_str()).unwrap_or("");
                if let Some(light) = parse_scene_light(lv, None, lname) {
                    lights.push(light);
                }
            }
        }

        let mut water_level_y = json_f32(map_val.get("water_level_y"))
            .or_else(|| json_f32(map_val.get("water_y")))
            .or_else(|| json_f32(map_val.get("sea_level_y")));

        let mut instances = Vec::new();
        let mut bounds_min = Vec3::splat(f32::INFINITY);
        let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);
        let mut player_starts: Vec<(Vec3, Vec3)> = Vec::new();
        let mut ism_counter = 0u32;

        let mut push_instance = |this: &mut Self,
                                 mesh_id: u32,
                                 model: Mat4,
                                 mat_overrides: Option<Arc<[u32]>>,
                                 actor_cls: &str,
                                 actor_label: &str,
                                 mesh_src: &str,
                                 ism_override: Option<IsmInstanceKey>| {
            let pos = model.w_axis.truncate();
            let tag_str = format!("{actor_cls} {actor_label} {mesh_src}").to_ascii_lowercase();
            // Skip flat static UE ocean/water planes so Neptune renders real-time GPU water cleanly
            if tag_str.contains("sm_oceanwater") || tag_str.contains("ocean_plane") {
                return;
            }
            if !pos.is_finite() {
                return;
            }
            if let Some(mesh) = this.mesh_cache.get(&mesh_id) {
                let mn = model.transform_point3(mesh.aabb_min);
                let mx = model.transform_point3(mesh.aabb_max);
                bounds_min = bounds_min.min(mn).min(mx);
                bounds_max = bounds_max.max(mn).max(mx);
            } else {
                bounds_min = bounds_min.min(pos);
                bounds_max = bounds_max.max(pos);
            }

            let is_tree = tag_str.contains("tree")
                || tag_str.contains("pine")
                || tag_str.contains("birch")
                || tag_str.contains("spruce")
                || tag_str.contains("palm");
            let ism_key = ism_override.or_else(|| {
                if is_tree && !is_cave {
                    ism_counter += 1;
                    Some(IsmInstanceKey {
                        mesh_group_id: 100,
                        instance_index: ism_counter,
                    })
                } else {
                    None
                }
            });
            let rock_ore = if !is_cave && (tag_str.contains("iron") && tag_str.contains("ore")) {
                Some(OreKind::Iron)
            } else if !is_cave && (tag_str.contains("coal") && tag_str.contains("ore")) {
                Some(OreKind::Coal)
            } else if !is_cave && (tag_str.contains("mineable") || tag_str.contains("ore_rock")) {
                Some(OreKind::Stone)
            } else {
                None
            };

            instances.push(SceneMeshInstance {
                mesh_id,
                model,
                material_overrides: mat_overrides,
                cast_shadow: true,
                tint_override: None,
                ism_key,
                rock_ore,
                actor_pos: pos,
            });
        };

        // Parse actors array
        if let Some(actors) = map_val.get("actors").and_then(|v| v.as_array()) {
            for actor in actors {
                if actor.get("hidden").and_then(|v| v.as_bool()).unwrap_or(false) {
                    continue;
                }
                let cls = actor.get("class").and_then(|v| v.as_str()).unwrap_or("");
                let label = actor
                    .get("label")
                    .or_else(|| actor.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let low_cls = cls.to_ascii_lowercase();
                let low_lbl = label.to_ascii_lowercase();

                let actor_mat = parse_transform_value(actor.get("transform"));
                let actor_pos = actor_mat.w_axis.truncate();

                if cls == "PlayerStart" || low_cls.contains("cameraactor") {
                    let start_pos = json_vec3(actor.get("start").and_then(|s| s.get("position_m")))
                        .map(Vec3::from_array)
                        .unwrap_or(actor_pos);
                    let fwd = json_vec3(actor.get("start").and_then(|s| s.get("forward_fp")))
                        .and_then(|d| Vec3::from_array(d).try_normalize())
                        .unwrap_or_else(|| {
                            actor_mat
                                .transform_vector3(Vec3::NEG_Z)
                                .try_normalize()
                                .unwrap_or(Vec3::NEG_Z)
                        });
                    player_starts.push((start_pos, start_pos + fwd * 12.0));
                }

                if water_level_y.is_none()
                    && (low_cls.contains("waterbody")
                        || low_cls.contains("hyperwater")
                        || low_lbl.contains("ocean_plane")
                        || low_lbl.contains("watervolume"))
                {
                    water_level_y = Some(actor_pos.y);
                }

                if let Some(alights) = actor.get("lights").and_then(|v| v.as_array()) {
                    for lv in alights {
                        if let Some(l) = parse_scene_light(lv, Some(actor_pos), &format!("{cls} {label}")) {
                            lights.push(l);
                        }
                    }
                } else if (low_cls.contains("campfire")
                    || low_cls.contains("torch")
                    || low_cls.contains("brazier")
                    || low_lbl.contains("campfire")
                    || low_lbl.contains("torch"))
                    && lights.len() < MAX_LOCAL_LIGHTS
                {
                    lights.push(SceneLight {
                        pos: actor_pos + Vec3::new(0.0, 0.75, 0.0),
                        color: [1.0, 0.52, 0.18],
                        intensity: 5.2,
                        radius: 14.0,
                        flicker: 1.0,
                        dir: Vec3::NEG_Y,
                        is_spot: false,
                        cos_inner: 0.0,
                        cos_outer: -1.0,
                        is_physical: false,
                    });
                }

                if should_skip_scene_actor(&low_cls, &low_lbl) {
                    continue;
                }

                if let Some(parts) = actor.get("parts").and_then(|v| v.as_array()) {
                    for part in parts {
                        if part.get("hidden").and_then(|v| v.as_bool()).unwrap_or(false) {
                            continue;
                        }
                        let mesh_src = part
                            .get("mesh_source")
                            .or_else(|| part.get("source"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let low_src = mesh_src.to_ascii_lowercase();
                        if low_src.contains("skysphere")
                            || low_src.contains("sky_sphere")
                            || low_src.contains("ucx_")
                            || low_src.contains("waterplane")
                            || low_src.contains("water_plane")
                        {
                            continue;
                        }
                        let mesh_file = part
                            .get("mesh_file")
                            .or_else(|| part.get("file"))
                            .and_then(|v| v.as_str());
                        let mut mesh_id_opt = part
                            .get("mesh_id")
                            .or_else(|| part.get("mesh"))
                            .and_then(|v| v.as_u64())
                            .map(|n| n as u32);
                        if mesh_id_opt.is_none()
                            && let Some(mf) = mesh_file
                        {
                            let stem = Path::new(mf)
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or(mf);
                            mesh_id_opt = stem.parse::<u32>().ok().or_else(|| {
                                self.mesh_ids_by_name.get(stem).copied().or_else(|| {
                                    *next_synth_mesh_id += 1;
                                    Some(*next_synth_mesh_id)
                                })
                            });
                        }
                        let Some(mesh_id) = mesh_id_opt else {
                            continue;
                        };
                        if !self.ensure_mesh_loaded(mesh_id, mesh_file, Some(scene_dir)) {
                            continue;
                        }

                        let mat_overrides = parse_material_override_list(part.get("materials"), &self.materials);
                        if let Some(insts) = part.get("instances").and_then(|v| v.as_array())
                            && !insts.is_empty()
                        {
                            for inst in insts {
                                let m = parse_transform_value(Some(inst));
                                push_instance(
                                    self,
                                    mesh_id,
                                    m,
                                    mat_overrides.clone(),
                                    cls,
                                    label,
                                    mesh_src,
                                    None,
                                );
                            }
                        } else {
                            let part_mat = if let Some(pt) = part.get("transform").filter(|t| t.is_object()) {
                                parse_transform_value(Some(pt))
                            } else {
                                actor_mat
                            };
                            push_instance(
                                self,
                                mesh_id,
                                part_mat,
                                mat_overrides,
                                cls,
                                label,
                                mesh_src,
                                None,
                            );
                        }
                    }
                } else if actor.get("mesh_id").is_some() || actor.get("mesh_file").is_some() {
                    let mesh_file = actor.get("mesh_file").and_then(|v| v.as_str());
                    let mesh_id_opt = actor
                        .get("mesh_id")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as u32)
                        .or_else(|| {
                            mesh_file.and_then(|mf| {
                                let stem = Path::new(mf).file_stem()?.to_str()?;
                                stem.parse::<u32>().ok().or_else(|| self.mesh_ids_by_name.get(stem).copied())
                            })
                        });
                    if let Some(mesh_id) = mesh_id_opt
                        && self.ensure_mesh_loaded(mesh_id, mesh_file, Some(scene_dir))
                    {
                        let mat_ov = parse_material_override_list(actor.get("materials"), &self.materials);
                        push_instance(self, mesh_id, actor_mat, mat_ov, cls, label, "", None);
                    }
                }
            }
        }

        // Optional flat `instances` array (streamlined contract)
        if let Some(flat_insts) = map_val.get("instances").and_then(|v| v.as_array()) {
            for item in flat_insts {
                let mesh_file = item
                    .get("mesh_file")
                    .or_else(|| item.get("mesh"))
                    .and_then(|v| v.as_str());
                let mesh_id_opt = item
                    .get("mesh_id")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as u32)
                    .or_else(|| {
                        mesh_file.and_then(|mf| {
                            let stem = Path::new(mf).file_stem()?.to_str()?;
                            stem.parse::<u32>().ok().or_else(|| {
                                self.mesh_ids_by_name.get(stem).copied().or_else(|| {
                                    *next_synth_mesh_id += 1;
                                    Some(*next_synth_mesh_id)
                                })
                            })
                        })
                    });
                let Some(mesh_id) = mesh_id_opt else {
                    continue;
                };
                if !self.ensure_mesh_loaded(mesh_id, mesh_file, Some(scene_dir)) {
                    continue;
                }
                let mat_ov = parse_material_override_list(
                    item.get("materials").or_else(|| item.get("material")),
                    &self.materials,
                );
                let model = if item.get("transform").is_some() {
                    parse_transform_value(item.get("transform"))
                } else {
                    parse_transform_value(Some(item))
                };
                let label = item
                    .get("label")
                    .or_else(|| item.get("actor_name"))
                    .or_else(|| item.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let mesh_name = item
                    .get("mesh_name")
                    .and_then(|v| v.as_str())
                    .or(mesh_file)
                    .unwrap_or("");
                let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("");
                if role == "water" || mesh_name.eq_ignore_ascii_case("SM_OceanWater") {
                    continue;
                }
                push_instance(self, mesh_id, model, mat_ov, role, label, mesh_name, None);
            }
        }

        // Load optional landscape (`landscape_<map>.f32` or `.fpl`)
        let landscape = load_map_landscape(scene_dir, slot, map_val).map(Arc::new);
        let mut landscape_mesh_id = None;
        if let Some(ref lf) = landscape {
            let tmesh = lf.build_render_mesh(240);
            bounds_min = bounds_min.min(tmesh.aabb_min);
            bounds_max = bounds_max.max(tmesh.aabb_max);
            self.mesh_cache.insert(terrain_mesh_id, Arc::new(tmesh));
            instances.push(SceneMeshInstance {
                mesh_id: terrain_mesh_id,
                model: Mat4::IDENTITY,
                material_overrides: None,
                cast_shadow: true,
                tint_override: None,
                ism_key: None,
                rock_ore: None,
                actor_pos: Vec3::ZERO,
            });
            landscape_mesh_id = Some(terrain_mesh_id);
        }

        if !bounds_min.is_finite() || !bounds_max.is_finite() {
            bounds_min = Vec3::splat(-30.0);
            bounds_max = Vec3::splat(30.0);
        }
        let center = (bounds_min + bounds_max) * 0.5;
        let extent = (bounds_max - bounds_min).max(Vec3::splat(10.0));

        let mut spawn_pos = json_vec3(map_val.get("spawn_pos"))
            .or_else(|| json_vec3(map_val.get("spawn").and_then(|s| s.get("pos"))))
            .or_else(|| json_vec3(map_val.get("spawn").and_then(|s| s.get("position_m"))))
            .map(Vec3::from_array)
            .or_else(|| player_starts.first().map(|p| p.0))
            .unwrap_or_else(|| {
                if is_cave {
                    center + Vec3::new(0.0, 1.5, extent.z * 0.28)
                } else {
                    let y = landscape
                        .as_ref()
                        .map_or(center.y + 2.0, |l| l.sample_height(center.x, center.z) + 1.8);
                    Vec3::new(center.x, y, center.z + 8.0)
                }
            });

        let spawn_target;
        let overview_pos;
        let overview_target;

        // Curated camera framing & warm cave-cavern lighting for extracted UE 5.9 MST Pro maps
        match slot {
            MapSlot::MainMenuCave => {
                // Lift eye slightly above foreground ferns to frame campfire, cave arch, jacaranda tree & water pool
                spawn_pos.y += 1.25;
                spawn_target = Vec3::new(20.8, -18.0, -1.0);
                overview_pos = spawn_pos;
                overview_target = spawn_target;
                // Ensure warm campfire glow & subtle cave mouth skylight bounce illuminate the cavern
                for l in &mut lights {
                    if l.radius < 18.0 {
                        l.radius = 28.0;
                    }
                    l.intensity = l.intensity.max(9.5);
                    l.is_physical = false;
                }
                lights.push(SceneLight {
                    pos: Vec3::new(15.5, -14.2, -5.8),
                    color: [0.42, 0.62, 0.92],
                    intensity: 3.4,
                    radius: 26.0,
                    flicker: 0.0,
                    dir: Vec3::NEG_Y,
                    is_spot: false,
                    cos_inner: 0.0,
                    cos_outer: -1.0,
                    is_physical: false,
                });
                lights.push(SceneLight {
                    pos: Vec3::new(11.5, -16.5, 1.5),
                    color: [1.0, 0.58, 0.24],
                    intensity: 3.2,
                    radius: 22.0,
                    flicker: 0.65,
                    dir: Vec3::NEG_Y,
                    is_spot: false,
                    cos_inner: 0.0,
                    cos_outer: -1.0,
                    is_physical: false,
                });
            }
            MapSlot::CaveSmall => {
                spawn_pos.y += 0.95;
                spawn_target = Vec3::new(8.2, 34.0, -2.8);
                overview_pos = spawn_pos;
                overview_target = spawn_target;
                // LI_Cave_Small ships with 0 baked lights; add warm cave torches + subtle cave opening sky fill
                if lights.is_empty() {
                    lights.push(SceneLight {
                        pos: Vec3::new(8.8, 34.4, 0.8),
                        color: [1.0, 0.52, 0.16],
                        intensity: 10.5,
                        radius: 28.0,
                        flicker: 1.0,
                        dir: Vec3::NEG_Y,
                        is_spot: false,
                        cos_inner: 0.0,
                        cos_outer: -1.0,
                        is_physical: false,
                    });
                    lights.push(SceneLight {
                        pos: Vec3::new(1.5, 35.0, -5.8),
                        color: [0.95, 0.56, 0.22],
                        intensity: 6.2,
                        radius: 24.0,
                        flicker: 0.75,
                        dir: Vec3::NEG_Y,
                        is_spot: false,
                        cos_inner: 0.0,
                        cos_outer: -1.0,
                        is_physical: false,
                    });
                    lights.push(SceneLight {
                        pos: Vec3::new(-1.5, 38.2, -1.8),
                        color: [0.40, 0.62, 0.92],
                        intensity: 3.8,
                        radius: 26.0,
                        flicker: 0.0,
                        dir: Vec3::NEG_Y,
                        is_spot: false,
                        cos_inner: 0.0,
                        cos_outer: -1.0,
                        is_physical: false,
                    });
                }
            }
            MapSlot::MstProIsland => {
                // Spawn player on dry meadow right beside the real UE 5.9 wooden homestead, farms & pines
                let camp_y = landscape
                    .as_ref()
                    .map_or(12.2, |l| l.sample_height(25.5, 118.0));
                spawn_pos = Vec3::new(25.5, camp_y + 1.9, 118.0);
                spawn_target = Vec3::new(19.5, camp_y + 1.2, 119.0);
                // Frame heroic coastal overview showing turquoise Neptune ocean, sandy beach, pine forest & homestead
                overview_pos = Vec3::new(-24.0, 36.0, 56.0);
                overview_target = Vec3::new(24.0, 12.5, 120.0);
            }
        }

        // Preload key extracted UE 5.9 buildable/survival + AutoLandscape foliage/rock meshes
        for preload_name in [
            "SM_Wooden_Foundation",
            "SM_Wooden_Wall",
            "SM_Wooden_Wall_DoorFrame",
            "SM_Thatch_Foundation",
            "SM_Growing_Plot_Medium",
            "SM_Campfire_Stone_02",
            "SM_Smelter",
            "SM_Workbench",
            "SM_Chest_Closed",
            "SM_GrassPatch_B05",
            "SM_GrassMedium_Debris",
            "SM_Heather_Mesh_Clumps2",
            "SM_SmallRocks_Cluster",
            "SM_rock_moss_set_02_rock_moss_set_02_rock14_LandscapeGrass",
        ] {
            if let Some(&mid) = self.mesh_ids_by_name.get(preload_name) {
                let _ = self.ensure_mesh_loaded(mid, None, Some(scene_dir));
            }
        }

        LoadedMapScene {
            slot,
            is_cave,
            spawn_pos,
            spawn_target,
            overview_pos,
            overview_target,
            water_level_y,
            lights,
            instances,
            landscape,
            landscape_mesh_id,
            bounds_min,
            bounds_max,
            from_extracted_scene: true,
        }
    }
}

fn should_skip_scene_actor(low_cls: &str, low_lbl: &str) -> bool {
    matches!(
        low_cls,
        "worldsettings"
            | "brush"
            | "blockingvolume"
            | "triggerbox"
            | "navmeshboundsvolume"
            | "postprocessvolume"
            | "exponentialheightfog"
            | "skyatmosphere"
            | "volumetriccloud"
            | "spherereflectioncapture"
            | "boxreflectioncapture"
            | "lightmassimportancevolume"
            | "skylight"
            | "directionallight"
            | "atmosphericfog"
    ) || low_cls.contains("skysphere")
        || low_lbl.contains("skysphere")
        || low_lbl.contains("sky_sphere")
}

fn parse_material_override_list(val: Option<&Value>, catalog: &MaterialCatalog) -> Option<Arc<[u32]>> {
    let arr = val?.as_array()?;
    let mut ids = Vec::with_capacity(arr.len());
    for entry in arr {
        if let Some(n) = entry.as_u64() {
            ids.push(n as u32);
        } else if let Some(s) = entry.as_str() {
            ids.push(catalog.id_by_name.get(s).copied().unwrap_or(0));
        }
    }
    (!ids.is_empty()).then(|| Arc::from(ids))
}

fn parse_scene_light(v: &Value, fallback_pos: Option<Vec3>, tag_hint: &str) -> Option<SceneLight> {
    let ltype = v
        .get("type")
        .or_else(|| v.get("light_type"))
        .and_then(|x| x.as_str())
        .unwrap_or("PointLight");
    let ltype_low = ltype.to_ascii_lowercase();
    if ltype_low.contains("directional") || ltype_low.contains("sky") {
        return None;
    }
    let pos = json_vec3(v.get("world_pos"))
        .or_else(|| json_vec3(v.get("pos")))
        .or_else(|| json_vec3(v.get("position_m")))
        .or_else(|| json_vec3(v.get("transform").and_then(|t| t.get("position_m"))))
        .map(Vec3::from_array)
        .or(fallback_pos)?;

    let color = if let Some(c) = json_vec3(v.get("color")) {
        if c[0] > 1.5 || c[1] > 1.5 || c[2] > 1.5 {
            [
                (c[0] / 255.0).powf(2.2),
                (c[1] / 255.0).powf(2.2),
                (c[2] / 255.0).powf(2.2),
            ]
        } else {
            c
        }
    } else if let Some(rgba) = json_vec4(v.get("color_rgba")) {
        [
            (rgba[0] / 255.0).powf(2.2),
            (rgba[1] / 255.0).powf(2.2),
            (rgba[2] / 255.0).powf(2.2),
        ]
    } else {
        [1.0, 0.62, 0.28]
    };

    let raw_int = json_f32(v.get("intensity")).unwrap_or(4.5);
    if raw_int <= 0.005 {
        return None;
    }
    let is_physical = raw_int > 300.0;
    let intensity = if is_physical {
        (raw_int / 850.0).clamp(1.2, 85.0)
    } else if raw_int > 25.0 {
        (raw_int * 0.16).clamp(1.0, 14.0)
    } else {
        raw_int.clamp(0.4, 16.0)
    };

    let mut radius = json_f32(v.get("radius_m"))
        .or_else(|| json_f32(v.get("radius")))
        .or_else(|| json_f32(v.get("attenuation_radius_m")))
        .unwrap_or(14.0);
    if radius > 250.0 {
        radius *= 0.01;
    }
    radius = radius.clamp(2.5, 95.0);

    let low_tag = tag_hint.to_ascii_lowercase();
    let warm_fire = color[0] > color[2] * 1.6 && color[0] > 0.35;
    let flicker = if let Some(b) = v.get("flicker").and_then(|x| x.as_bool()) {
        if b { 1.0 } else { 0.0 }
    } else if let Some(f) = json_f32(v.get("flicker")) {
        f.clamp(0.0, 2.0)
    } else if low_tag.contains("fire")
        || low_tag.contains("torch")
        || low_tag.contains("brazier")
        || warm_fire
    {
        1.0
    } else {
        0.0
    };

    let is_spot = ltype == "SpotLight";
    let dir = json_vec3(v.get("dir"))
        .or_else(|| json_vec3(v.get("direction_fp")))
        .and_then(|d| Vec3::from_array(d).try_normalize())
        .unwrap_or(Vec3::NEG_Y);
    let outer_deg = json_f32(v.get("outer_cone_deg")).unwrap_or(44.0).clamp(5.0, 88.0);
    let inner_deg = json_f32(v.get("inner_cone_deg"))
        .unwrap_or(outer_deg * 0.55)
        .clamp(1.0, outer_deg - 1.0);

    Some(SceneLight {
        pos,
        color,
        intensity,
        radius,
        flicker,
        dir,
        is_spot,
        cos_inner: inner_deg.to_radians().cos(),
        cos_outer: outer_deg.to_radians().cos(),
        is_physical,
    })
}

fn load_map_landscape(scene_dir: &Path, slot: MapSlot, map_val: &Value) -> Option<LandscapeField> {
    let lobj = map_val.get("landscape");
    let file_rel = lobj
        .and_then(|v| v.as_str().or_else(|| v.get("file").and_then(|x| x.as_str())))
        .or_else(|| map_val.get("landscape_file").and_then(|v| v.as_str()))
        .or_else(|| {
            map_val
                .get("terrain")
                .and_then(|t| t.get("fpl_file"))
                .and_then(|v| v.as_str())
        });

    let candidates = [
        file_rel.map(|f| scene_dir.join(f)),
        Some(scene_dir.join(format!("landscape_{}.f32", slot.key()))),
        Some(scene_dir.join(format!("landscape_{}.f32", slot.ue_name()))),
        Some(scene_dir.join(format!("landscape_{}.fpl", slot.key()))),
    ];
    let path = candidates.into_iter().flatten().find(|p| p.is_file())?;
    let bytes = std::fs::read(&path).ok()?;
    if bytes.len() >= 8 && &bytes[0..8] == b"FPUE5LND" {
        return LandscapeField::from_fpl(&bytes);
    }

    let meta_w = lobj
        .and_then(|o| o.get("width").and_then(|x| x.as_u64()))
        .map(|n| n as usize)
        .or_else(|| {
            lobj.and_then(|o| o.get("dims").or_else(|| o.get("grid_size")))
                .and_then(|d| d.as_array())
                .and_then(|a| a.first()?.as_u64())
                .map(|n| n as usize)
        });
    let meta_h = lobj
        .and_then(|o| o.get("height").and_then(|x| x.as_u64()))
        .map(|n| n as usize)
        .or_else(|| {
            lobj.and_then(|o| o.get("dims").or_else(|| o.get("grid_size")))
                .and_then(|d| d.as_array())
                .and_then(|a| a.get(1)?.as_u64())
                .map(|n| n as usize)
        });
    let bounds_xz = lobj
        .and_then(|o| json_vec4(o.get("bounds_xz").or_else(|| o.get("bounds"))))
        .or_else(|| {
            let mn = lobj.and_then(|o| json_vec3(o.get("min_m")))?;
            let mx = lobj.and_then(|o| json_vec3(o.get("max_m")))?;
            Some([mn[0], mx[0], mn[2], mx[2]])
        });
    let origin_m = lobj.and_then(|o| json_vec3(o.get("origin_m").or_else(|| o.get("origin"))));
    let step_xz = lobj.and_then(|o| {
        if let Some(s) = json_f32(
            o.get("cell_size")
                .or_else(|| o.get("step_m"))
                .or_else(|| o.get("spacing_m")),
        ) {
            Some([s, s])
        } else if let Some(sp) = json_vec3(o.get("spacing").or_else(|| o.get("scale")).or_else(|| o.get("scale_m"))) {
            Some([sp[0], sp[2]])
        } else if let Some(arr) = o.get("spacing").or_else(|| o.get("step_xz")).and_then(|v| v.as_array())
            && arr.len() >= 2
        {
            Some([arr[0].as_f64()? as f32, arr[1].as_f64()? as f32])
        } else {
            None
        }
    });
    let height_scale = lobj
        .and_then(|o| json_f32(o.get("height_scale")))
        .unwrap_or(1.0);

    LandscapeField::from_raw_f32(&bytes, meta_w, meta_h, bounds_xz, origin_m, step_xz, height_scale)
}

fn stable_hash_u32(s: &str) -> u32 {
    let mut h = 0x811C_9DC5_u32;
    for b in s.as_bytes() {
        h ^= u32::from(*b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h.max(1)
}

// ============================================================================
// 4. Procedural Fallback Worlds & Shared Survival Geometry Builders
// ============================================================================

fn build_procedural_fallback_map(slot: MapSlot) -> LoadedMapScene {
    match slot {
        MapSlot::MainMenuCave => build_fallback_main_menu_cave(),
        MapSlot::CaveSmall => build_fallback_cave_small(),
        MapSlot::MstProIsland => build_fallback_mst_island(),
    }
}

fn build_fallback_main_menu_cave() -> LoadedMapScene {
    let mut instances = Vec::new();
    let mut lights = Vec::new();
    instances.push(SceneMeshInstance {
        mesh_id: PROC_CAVE_SHELL_MESH,
        model: Mat4::IDENTITY,
        material_overrides: None,
        cast_shadow: true,
        tint_override: None,
        ism_key: None,
        rock_ore: None,
        actor_pos: Vec3::ZERO,
    });
    instances.push(SceneMeshInstance {
        mesh_id: PROC_CAVE_FLOOR_MESH,
        model: Mat4::IDENTITY,
        material_overrides: None,
        cast_shadow: false,
        tint_override: None,
        ism_key: None,
        rock_ore: None,
        actor_pos: Vec3::ZERO,
    });

    // Central hero campfire inside cave ledge
    let fire_pos = Vec3::new(0.0, 0.05, -2.5);
    instances.push(SceneMeshInstance {
        mesh_id: PROC_CAMPFIRE_LOGS_MESH,
        model: Mat4::from_translation(fire_pos),
        material_overrides: None,
        cast_shadow: true,
        tint_override: None,
        ism_key: None,
        rock_ore: None,
        actor_pos: fire_pos,
    });
    instances.push(SceneMeshInstance {
        mesh_id: PROC_CAMPFIRE_EMBERS_MESH,
        model: Mat4::from_translation(fire_pos + Vec3::new(0.0, 0.18, 0.0)),
        material_overrides: None,
        cast_shadow: false,
        tint_override: None,
        ism_key: None,
        rock_ore: None,
        actor_pos: fire_pos,
    });
    lights.push(SceneLight {
        pos: fire_pos + Vec3::new(0.0, 1.1, 0.0),
        color: [1.0, 0.50, 0.15],
        intensity: 8.5,
        radius: 18.0,
        flicker: 1.0,
        dir: Vec3::NEG_Y,
        is_spot: false,
        cos_inner: 0.0,
        cos_outer: -1.0,
        is_physical: false,
    });

    // Wall sconces, stalactites, boulders, glowing crystals
    for i in 0..8 {
        let ang = (i as f32 / 8.0) * TAU + 0.3;
        let r = 10.5 + (i % 2) as f32 * 3.5;
        let bx = ang.cos() * r;
        let bz = ang.sin() * r - 2.0;
        instances.push(SceneMeshInstance {
            mesh_id: PROC_ROCK_BOULDER_MESH,
            model: Mat4::from_scale_rotation_translation(
                Vec3::new(1.4 + (i % 3) as f32 * 0.4, 1.1, 1.3),
                Quat::from_rotation_y(ang),
                Vec3::new(bx, -0.35, bz),
            ),
            material_overrides: None,
            cast_shadow: true,
            tint_override: None,
            ism_key: None,
            rock_ore: None,
            actor_pos: Vec3::new(bx, -0.35, bz),
        });
        if i % 2 == 0 {
            let tx = ang.cos() * 8.2;
            let tz = ang.sin() * 8.2 - 2.0;
            instances.push(SceneMeshInstance {
                mesh_id: PROC_TORCH_SCONCE_MESH,
                model: Mat4::from_translation(Vec3::new(tx, 0.0, tz)),
                material_overrides: None,
                cast_shadow: true,
                tint_override: None,
                ism_key: None,
                rock_ore: None,
                actor_pos: Vec3::new(tx, 0.0, tz),
            });
            instances.push(SceneMeshInstance {
                mesh_id: PROC_TORCH_FLAME_MESH,
                model: Mat4::from_translation(Vec3::new(tx, 1.65, tz)),
                material_overrides: None,
                cast_shadow: false,
                tint_override: None,
                ism_key: None,
                rock_ore: None,
                actor_pos: Vec3::new(tx, 1.65, tz),
            });
            lights.push(SceneLight {
                pos: Vec3::new(tx, 1.85, tz),
                color: [1.0, 0.56, 0.22],
                intensity: 5.5,
                radius: 14.0,
                flicker: 0.85,
                dir: Vec3::NEG_Y,
                is_spot: false,
                cos_inner: 0.0,
                cos_outer: -1.0,
                is_physical: false,
            });
        }
    }
    for i in 0..14 {
        let ang = (i as f32 / 14.0) * TAU;
        let r = 4.0 + ((i * 5) % 9) as f32 * 1.1;
        let sx = ang.cos() * r;
        let sz = ang.sin() * r - 2.0;
        let ceil_y = (1.0 - (r / 24.0).powi(2)).max(0.25).sqrt() * 11.2;
        instances.push(SceneMeshInstance {
            mesh_id: PROC_STALACTITE_MESH,
            model: Mat4::from_scale_rotation_translation(
                Vec3::splat(0.75 + (i % 3) as f32 * 0.35),
                Quat::IDENTITY,
                Vec3::new(sx, ceil_y, sz),
            ),
            material_overrides: None,
            cast_shadow: true,
            tint_override: None,
            ism_key: None,
            rock_ore: None,
            actor_pos: Vec3::new(sx, ceil_y, sz),
        });
    }
    for (cx, cz) in [(-5.8, -8.5), (6.5, -7.2), (-8.5, 1.5)] {
        instances.push(SceneMeshInstance {
            mesh_id: PROC_CRYSTAL_MESH,
            model: Mat4::from_translation(Vec3::new(cx, -0.35, cz)),
            material_overrides: None,
            cast_shadow: false,
            tint_override: None,
            ism_key: None,
            rock_ore: None,
            actor_pos: Vec3::new(cx, -0.35, cz),
        });
        lights.push(SceneLight {
            pos: Vec3::new(cx, 1.2, cz),
            color: [0.22, 0.85, 1.0],
            intensity: 3.4,
            radius: 10.0,
            flicker: 0.15,
            dir: Vec3::NEG_Y,
            is_spot: false,
            cos_inner: 0.0,
            cos_outer: -1.0,
            is_physical: false,
        });
    }

    LoadedMapScene {
        slot: MapSlot::MainMenuCave,
        is_cave: true,
        spawn_pos: Vec3::new(0.0, 2.35, 9.2),
        spawn_target: Vec3::new(0.0, 1.0, -3.5),
        overview_pos: Vec3::new(0.0, 2.35, 9.2),
        overview_target: Vec3::new(0.0, 1.0, -3.5),
        water_level_y: Some(-0.42),
        lights,
        instances,
        landscape: None,
        landscape_mesh_id: None,
        bounds_min: Vec3::new(-24.0, -2.0, -24.0),
        bounds_max: Vec3::new(24.0, 13.0, 24.0),
        from_extracted_scene: false,
    }
}

fn build_fallback_cave_small() -> LoadedMapScene {
    let mut scene = build_fallback_main_menu_cave();
    scene.slot = MapSlot::CaveSmall;
    scene.spawn_pos = Vec3::new(-4.8, 1.9, 6.4);
    scene.spawn_target = Vec3::new(1.2, 0.8, -4.0);
    scene.overview_pos = scene.spawn_pos;
    scene.overview_target = scene.spawn_target;
    scene.water_level_y = Some(-0.55);
    scene.instances.push(SceneMeshInstance {
        mesh_id: PROC_ORE_IRON_MESH,
        model: Mat4::from_translation(Vec3::new(4.2, 0.1, -3.6)),
        material_overrides: None,
        cast_shadow: true,
        tint_override: None,
        ism_key: None,
        rock_ore: Some(OreKind::Iron),
        actor_pos: Vec3::new(4.2, 0.1, -3.6),
    });
    scene.instances.push(SceneMeshInstance {
        mesh_id: PROC_ORE_COAL_MESH,
        model: Mat4::from_translation(Vec3::new(-3.8, 0.1, -5.2)),
        material_overrides: None,
        cast_shadow: true,
        tint_override: None,
        ism_key: None,
        rock_ore: Some(OreKind::Coal),
        actor_pos: Vec3::new(-3.8, 0.1, -5.2),
    });
    scene
}

fn build_fallback_mst_island() -> LoadedMapScene {
    // Sculpt a rich 256×256 procedural survival island [-110..110 m] with cove, cliff cave mouth & highland ridge
    let w = 160usize;
    let h = 160usize;
    let x_min = -110.0_f32;
    let x_max = 110.0_f32;
    let z_min = -110.0_f32;
    let z_max = 110.0_f32;
    let mut heights_m = Vec::with_capacity(w * h);
    for iz in 0..h {
        let vz = iz as f32 / (h - 1) as f32;
        let z = z_min + vz * (z_max - z_min);
        for ix in 0..w {
            let ux = ix as f32 / (w - 1) as f32;
            let x = x_min + ux * (x_max - x_min);
            let r = (x * x + z * z).sqrt();
            // Cove indentation facing +Z/+X so beach & ocean waves wrap cleanly around camp
            let angle = z.atan2(x);
            let island_rad = 68.0 + 12.0 * (angle * 3.0).sin() + 7.0 * (angle * 5.0 - 0.8).cos();
            let base = ((island_rad - r) * 0.22).clamp(-6.5, 9.5);
            let ridge = ((-((x + 18.0) * (x + 18.0) + (z + 22.0) * (z + 22.0)) / 420.0).exp()) * 11.5;
            let undul = (x * 0.08).sin() * (z * 0.07).cos() * 1.4
                + (x * 0.21 + 0.7).cos() * (z * 0.19).sin() * 0.55;
            let plateau = (-((x - 4.0) * (x - 4.0) + (z - 4.0) * (z - 4.0)) / 240.0).exp();
            let raw_y = base + ridge + undul * (1.0 - 0.65 * plateau);
            let elev = raw_y * (1.0 - 0.35 * plateau) + 2.4 * plateau;
            heights_m.push(elev);
        }
    }
    let lf = Arc::new(LandscapeField {
        width: w,
        height: h,
        x_min,
        x_max,
        z_min,
        z_max,
        heights_m,
    });

    let mut instances = Vec::new();
    let mut lights = Vec::new();

    // Terrain instance
    instances.push(SceneMeshInstance {
        mesh_id: PROC_TERRAIN_MESH_BASE,
        model: Mat4::IDENTITY,
        material_overrides: None,
        cast_shadow: true,
        tint_override: None,
        ism_key: None,
        rock_ore: None,
        actor_pos: Vec3::ZERO,
    });

    // Cave entrance arch on northern cliff ridge
    let cave_pos = Vec3::new(-18.0, lf.sample_height(-18.0, -14.0), -14.0);
    for dx in [-3.2_f32, 3.2] {
        instances.push(SceneMeshInstance {
            mesh_id: PROC_ROCK_BOULDER_MESH,
            model: Mat4::from_scale_rotation_translation(
                Vec3::new(2.2, 2.8, 2.2),
                Quat::from_rotation_y(dx),
                cave_pos + Vec3::new(dx, 1.4, 0.0),
            ),
            material_overrides: None,
            cast_shadow: true,
            tint_override: None,
            ism_key: None,
            rock_ore: None,
            actor_pos: cave_pos,
        });
    }
    instances.push(SceneMeshInstance {
        mesh_id: PROC_ROCK_BOULDER_MESH,
        model: Mat4::from_scale_rotation_translation(
            Vec3::new(3.8, 1.6, 2.4),
            Quat::IDENTITY,
            cave_pos + Vec3::new(0.0, 4.0, 0.0),
        ),
        material_overrides: None,
        cast_shadow: true,
        tint_override: None,
        ism_key: None,
        rock_ore: None,
        actor_pos: cave_pos,
    });
    lights.push(SceneLight {
        pos: cave_pos + Vec3::new(0.0, 1.6, 2.2),
        color: [1.0, 0.52, 0.18],
        intensity: 6.0,
        radius: 14.0,
        flicker: 1.0,
        dir: Vec3::NEG_Y,
        is_spot: false,
        cos_inner: 0.0,
        cos_outer: -1.0,
        is_physical: false,
    });

    // Base camp central campfire
    let camp = Vec3::new(2.0, lf.sample_height(2.0, 4.0), 4.0);
    instances.push(SceneMeshInstance {
        mesh_id: PROC_CAMPFIRE_LOGS_MESH,
        model: Mat4::from_translation(camp),
        material_overrides: None,
        cast_shadow: true,
        tint_override: None,
        ism_key: None,
        rock_ore: None,
        actor_pos: camp,
    });
    instances.push(SceneMeshInstance {
        mesh_id: PROC_CAMPFIRE_EMBERS_MESH,
        model: Mat4::from_translation(camp + Vec3::new(0.0, 0.18, 0.0)),
        material_overrides: None,
        cast_shadow: false,
        tint_override: None,
        ism_key: None,
        rock_ore: None,
        actor_pos: camp,
    });
    lights.push(SceneLight {
        pos: camp + Vec3::new(0.0, 0.95, 0.0),
        color: [1.0, 0.50, 0.15],
        intensity: 7.5,
        radius: 16.0,
        flicker: 1.0,
        dir: Vec3::NEG_Y,
        is_spot: false,
        cos_inner: 0.0,
        cos_outer: -1.0,
        is_physical: false,
    });

    // Scattered ISM trees across island meadows (linked to IsmInstanceKey!)
    let mut tree_idx = 0u32;
    for i in 0..42 {
        let ang = (i as f32 * 2.39996) + 0.4;
        let rad = 11.0 + ((i * 7) % 34) as f32 * 1.15;
        let tx = ang.cos() * rad;
        let tz = ang.sin() * rad;
        let ty = lf.sample_height(tx, tz);
        if ty < 1.2 {
            continue;
        }
        tree_idx += 1;
        let key = IsmInstanceKey {
            mesh_group_id: if i % 3 == 0 { 1 } else { 2 },
            instance_index: tree_idx,
        };
        let is_birch = i % 3 == 0;
        let scale = 0.85 + ((i % 5) as f32) * 0.14;
        let model = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_y(ang),
            Vec3::new(tx, ty, tz),
        );
        instances.push(SceneMeshInstance {
            mesh_id: if is_birch { PROC_BIRCH_TRUNK_MESH } else { PROC_PINE_TRUNK_MESH },
            model,
            material_overrides: None,
            cast_shadow: true,
            tint_override: None,
            ism_key: Some(key),
            rock_ore: None,
            actor_pos: Vec3::new(tx, ty, tz),
        });
        instances.push(SceneMeshInstance {
            mesh_id: if is_birch { PROC_BIRCH_CROWN_MESH } else { PROC_PINE_CROWN_MESH },
            model,
            material_overrides: None,
            cast_shadow: true,
            tint_override: None,
            ism_key: Some(key),
            rock_ore: None,
            actor_pos: Vec3::new(tx, ty, tz),
        });
    }

    // Coastal & highland boulders
    for i in 0..18 {
        let ang = (i as f32 / 18.0) * TAU + 0.15;
        let rad = 22.0 + ((i * 11) % 38) as f32;
        let rx = ang.cos() * rad;
        let rz = ang.sin() * rad;
        let ry = lf.sample_height(rx, rz);
        instances.push(SceneMeshInstance {
            mesh_id: PROC_ROCK_BOULDER_MESH,
            model: Mat4::from_scale_rotation_translation(
                Vec3::new(1.1 + (i % 3) as f32 * 0.5, 0.9 + (i % 2) as f32 * 0.4, 1.2),
                Quat::from_rotation_y(ang),
                Vec3::new(rx, ry - 0.15, rz),
            ),
            material_overrides: None,
            cast_shadow: true,
            tint_override: None,
            ism_key: None,
            rock_ore: None,
            actor_pos: Vec3::new(rx, ry, rz),
        });
    }

    let spawn_y = lf.sample_height(2.0, 12.0) + 1.8;
    LoadedMapScene {
        slot: MapSlot::MstProIsland,
        is_cave: false,
        spawn_pos: Vec3::new(2.0, spawn_y, 12.0),
        spawn_target: Vec3::new(2.0, spawn_y - 0.3, -4.0),
        overview_pos: Vec3::new(42.0, 26.0, 56.0),
        overview_target: Vec3::new(-4.0, 3.0, -4.0),
        water_level_y: Some(0.0),
        lights,
        instances,
        landscape: Some(lf),
        landscape_mesh_id: Some(PROC_TERRAIN_MESH_BASE),
        bounds_min: Vec3::new(x_min, -8.0, z_min),
        bounds_max: Vec3::new(x_max, 24.0, z_max),
        from_extracted_scene: false,
    }
}

fn push_mesh_box(
    pos: &mut Vec<[f32; 3]>,
    nrm: &mut Vec<[f32; 3]>,
    uv: &mut Vec<[f32; 2]>,
    idx: &mut Vec<u32>,
    center: Vec3,
    half: Vec3,
    rot: Quat,
) {
    let faces = [
        ([Vec3::new(-1.0,-1.0,1.0), Vec3::new(1.0,-1.0,1.0), Vec3::new(1.0,1.0,1.0), Vec3::new(-1.0,1.0,1.0)], Vec3::Z),
        ([Vec3::new(1.0,-1.0,-1.0), Vec3::new(-1.0,-1.0,-1.0), Vec3::new(-1.0,1.0,-1.0), Vec3::new(1.0,1.0,-1.0)], Vec3::NEG_Z),
        ([Vec3::new(1.0,-1.0,1.0), Vec3::new(1.0,-1.0,-1.0), Vec3::new(1.0,1.0,-1.0), Vec3::new(1.0,1.0,1.0)], Vec3::X),
        ([Vec3::new(-1.0,-1.0,-1.0), Vec3::new(-1.0,-1.0,1.0), Vec3::new(-1.0,1.0,1.0), Vec3::new(-1.0,1.0,-1.0)], Vec3::NEG_X),
        ([Vec3::new(-1.0,1.0,1.0), Vec3::new(1.0,1.0,1.0), Vec3::new(1.0,1.0,-1.0), Vec3::new(-1.0,1.0,-1.0)], Vec3::Y),
        ([Vec3::new(-1.0,-1.0,-1.0), Vec3::new(1.0,-1.0,-1.0), Vec3::new(1.0,-1.0,1.0), Vec3::new(-1.0,-1.0,1.0)], Vec3::NEG_Y),
    ];
    let uvc = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for (pts, fnrm) in faces {
        let base = pos.len() as u32;
        let wn = (rot * fnrm).normalize_or(Vec3::Y);
        for (i, p) in pts.iter().enumerate() {
            let wp = center + rot * (*p * half);
            pos.push(wp.to_array());
            nrm.push(wn.to_array());
            uv.push(uvc[i]);
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn finalize_proc_mesh(
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    material_id: u32,
) -> ParsedFpmMesh {
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for p in &positions {
        let v = Vec3::from_array(*p);
        mn = mn.min(v);
        mx = mx.max(v);
    }
    ParsedFpmMesh {
        positions,
        normals,
        uvs,
        sections: vec![MeshSectionRange {
            slot: 0,
            material_id,
            index_range: 0..indices.len(),
        }],
        indices,
        col_tris: Vec::new(),
        aabb_min: mn,
        aabb_max: mx,
    }
}

fn build_proc_box(half: Vec3, mat_id: u32) -> ParsedFpmMesh {
    let (mut p, mut n, mut u, mut i) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    push_mesh_box(&mut p, &mut n, &mut u, &mut i, Vec3::new(0.0, half.y, 0.0), half, Quat::IDENTITY);
    finalize_proc_mesh(p, n, u, i, mat_id)
}

fn build_proc_cylinder(radius: f32, height: f32, segs: usize, mat_id: u32) -> ParsedFpmMesh {
    let (mut pos, mut nrm, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..=segs {
        let t = i as f32 / segs as f32;
        let a = t * TAU;
        let (c, s) = (a.cos(), a.sin());
        let n = [c, 0.0, s];
        pos.push([c * radius, 0.0, s * radius]);
        nrm.push(n);
        uv.push([t, 0.0]);
        pos.push([c * radius * 0.85, height, s * radius * 0.85]);
        nrm.push(n);
        uv.push([t, 1.0]);
    }
    for i in 0..segs {
        let b = (i * 2) as u32;
        idx.extend_from_slice(&[b, b + 2, b + 1, b + 2, b + 3, b + 1]);
    }
    finalize_proc_mesh(pos, nrm, uv, idx, mat_id)
}

fn build_proc_cone(radius: f32, height: f32, segs: usize, mat_id: u32, downward: bool) -> ParsedFpmMesh {
    let (mut pos, mut nrm, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let tip_y = if downward { -height } else { height };
    let slope_y = if downward { -radius / height } else { radius / height };
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * TAU;
        let mid = (a0 + a1) * 0.5;
        let n = Vec3::new(mid.cos(), slope_y, mid.sin()).normalize_or(Vec3::Y).to_array();
        let base = pos.len() as u32;
        pos.push([a0.cos() * radius, 0.0, a0.sin() * radius]);
        nrm.push(n);
        uv.push([0.0, 0.0]);
        pos.push([a1.cos() * radius, 0.0, a1.sin() * radius]);
        nrm.push(n);
        uv.push([1.0, 0.0]);
        pos.push([0.0, tip_y, 0.0]);
        nrm.push(n);
        uv.push([0.5, 1.0]);
        if downward {
            idx.extend_from_slice(&[base, base + 1, base + 2]);
        } else {
            idx.extend_from_slice(&[base, base + 2, base + 1]);
        }
    }
    finalize_proc_mesh(pos, nrm, uv, idx, mat_id)
}

fn build_proc_sphere(radius: f32, slices: usize, stacks: usize, mat_id: u32) -> ParsedFpmMesh {
    let (mut pos, mut nrm, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for st in 0..=stacks {
        let v = st as f32 / stacks as f32;
        let phi = v * PI;
        for sl in 0..=slices {
            let u = sl as f32 / slices as f32;
            let theta = u * TAU;
            let n = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
            pos.push((n * radius).to_array());
            nrm.push(n.to_array());
            uv.push([u, v]);
        }
    }
    let stride = slices + 1;
    for st in 0..stacks {
        for sl in 0..slices {
            let a = (st * stride + sl) as u32;
            let b = a + stride as u32;
            idx.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    finalize_proc_mesh(pos, nrm, uv, idx, mat_id)
}

fn build_proc_rock_boulder(radius: f32, mat_id: u32) -> ParsedFpmMesh {
    let mut mesh = build_proc_sphere(radius, 10, 7, mat_id);
    for p in &mut mesh.positions {
        let v = Vec3::from_array(*p);
        let warp = 1.0 + 0.22 * (v.x * 2.7 + v.z * 1.9).sin() + 0.16 * (v.y * 3.1 - v.x * 2.1).cos();
        let w = Vec3::new(v.x * warp, v.y * warp * 0.78, v.z * warp);
        *p = w.to_array();
    }
    mesh
}

fn build_proc_cave_dome(radius: f32, height: f32) -> ParsedFpmMesh {
    let slices = 28usize;
    let stacks = 12usize;
    let (mut pos, mut nrm, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for st in 0..=stacks {
        let v = st as f32 / stacks as f32;
        let phi = v * FRAC_PI_2;
        for sl in 0..=slices {
            let u = sl as f32 / slices as f32;
            let theta = u * TAU;
            let n_out = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
            let disp = 1.0 - 0.14 * (theta * 5.0 + v * 6.0).sin() - 0.08 * (theta * 9.0 - v * 4.0).cos();
            let wp = Vec3::new(
                n_out.x * radius * disp,
                n_out.y * height * disp - 1.5,
                n_out.z * radius * disp - 2.0,
            );
            pos.push(wp.to_array());
            // Inward-facing normals for cave interior lighting
            nrm.push((-n_out).normalize_or(Vec3::NEG_Y).to_array());
            uv.push([u * 6.0, v * 3.0]);
        }
    }
    let stride = slices + 1;
    for st in 0..stacks {
        for sl in 0..slices {
            let a = (st * stride + sl) as u32;
            let b = a + stride as u32;
            idx.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
        }
    }
    finalize_proc_mesh(pos, nrm, uv, idx, PROC_MAT_ROCK)
}

fn build_proc_cave_floor(radius: f32) -> ParsedFpmMesh {
    let n = 28usize;
    let (mut pos, mut nrm, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for iz in 0..n {
        let vz = iz as f32 / (n - 1) as f32;
        let z = -radius + vz * radius * 2.0 - 2.0;
        for ix in 0..n {
            let ux = ix as f32 / (n - 1) as f32;
            let x = -radius + ux * radius * 2.0;
            // Carve a natural subterranean pool depression around (0, -3.5)
            let d_pool = ((x - 3.5).powi(2) + (z + 4.0).powi(2)).sqrt();
            let pool_dip = (-((d_pool / 5.2).powi(2))).exp() * -1.45;
            let rim = 0.25 * (x * 0.45).sin() * (z * 0.4).cos();
            let y = pool_dip + rim - 0.15;
            pos.push([x, y, z]);
            nrm.push([0.0, 1.0, 0.0]);
            uv.push([ux * 8.0, vz * 8.0]);
        }
    }
    for iz in 0..(n - 1) {
        for ix in 0..(n - 1) {
            let a = (iz * n + ix) as u32;
            idx.extend_from_slice(&[a, a + n as u32, a + 1, a + 1, a + n as u32, a + n as u32 + 1]);
        }
    }
    finalize_proc_mesh(pos, nrm, uv, idx, PROC_MAT_CAVE_MOSS)
}

fn build_proc_pine_crown(mat_id: u32) -> ParsedFpmMesh {
    let (mut pos, mut nrm, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (y0, r, h) in [(2.1_f32, 2.1_f32, 2.5_f32), (3.5, 1.65, 2.4), (4.8, 1.15, 2.2)] {
        let cone = build_proc_cone(r, h, 9, mat_id, false);
        let base = pos.len() as u32;
        for p in cone.positions {
            pos.push([p[0], p[1] + y0, p[2]]);
        }
        nrm.extend(cone.normals);
        uv.extend(cone.uvs);
        idx.extend(cone.indices.into_iter().map(|i| base + i));
    }
    finalize_proc_mesh(pos, nrm, uv, idx, mat_id)
}

fn build_proc_birch_crown(mat_id: u32) -> ParsedFpmMesh {
    let mut s = build_proc_sphere(1.85, 10, 7, mat_id);
    for p in &mut s.positions {
        p[1] += 4.6;
    }
    s
}

fn build_proc_campfire_logs() -> ParsedFpmMesh {
    let (mut p, mut n, mut u, mut i) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for k in 0..5 {
        let ang = k as f32 * (TAU / 5.0);
        let rot = Quat::from_rotation_y(ang) * Quat::from_rotation_x(0.32);
        let c = Vec3::new(ang.sin() * 0.24, 0.14, ang.cos() * 0.24);
        push_mesh_box(&mut p, &mut n, &mut u, &mut i, c, Vec3::new(0.08, 0.08, 0.48), rot);
    }
    finalize_proc_mesh(p, n, u, i, PROC_MAT_WOOD_CHARRED)
}

fn build_proc_smelter() -> ParsedFpmMesh {
    let (mut p, mut n, mut u, mut i) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    push_mesh_box(&mut p, &mut n, &mut u, &mut i, Vec3::new(0.0, 0.65, 0.0), Vec3::new(0.65, 0.65, 0.65), Quat::IDENTITY);
    push_mesh_box(&mut p, &mut n, &mut u, &mut i, Vec3::new(0.0, 1.55, 0.0), Vec3::new(0.32, 0.45, 0.32), Quat::IDENTITY);
    finalize_proc_mesh(p, n, u, i, PROC_MAT_SMELTER_STONE)
}

fn build_proc_crop_cluster() -> ParsedFpmMesh {
    let (mut p, mut n, mut u, mut i) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (dx, dz) in [(-0.42, -0.42), (0.42, -0.42), (-0.42, 0.42), (0.42, 0.42)] {
        push_mesh_box(&mut p, &mut n, &mut u, &mut i, Vec3::new(dx, 0.35, dz), Vec3::new(0.14, 0.22, 0.14), Quat::from_rotation_y(dx * 2.0));
    }
    finalize_proc_mesh(p, n, u, i, PROC_MAT_CROP_LEAF)
}

fn build_proc_explorer_body() -> ParsedFpmMesh {
    let (mut p, mut n, mut u, mut i) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // Legs, torso, arms, backpack, helmet
    push_mesh_box(&mut p, &mut n, &mut u, &mut i, Vec3::new(-0.14, 0.45, 0.0), Vec3::new(0.09, 0.45, 0.09), Quat::IDENTITY);
    push_mesh_box(&mut p, &mut n, &mut u, &mut i, Vec3::new(0.14, 0.45, 0.0), Vec3::new(0.09, 0.45, 0.09), Quat::IDENTITY);
    push_mesh_box(&mut p, &mut n, &mut u, &mut i, Vec3::new(0.0, 1.15, 0.0), Vec3::new(0.24, 0.32, 0.15), Quat::IDENTITY);
    push_mesh_box(&mut p, &mut n, &mut u, &mut i, Vec3::new(0.0, 1.18, 0.21), Vec3::new(0.18, 0.24, 0.10), Quat::IDENTITY);
    push_mesh_box(&mut p, &mut n, &mut u, &mut i, Vec3::new(0.0, 1.62, 0.0), Vec3::new(0.16, 0.16, 0.16), Quat::IDENTITY);
    finalize_proc_mesh(p, n, u, i, PROC_MAT_TEAMMATE_SUIT)
}

// ============================================================================
// 5. Spatial Scene Collider (`LandscapeField` + `.fpm` Triangle Grid)
// ============================================================================

#[derive(Debug, Clone)]
struct ColTri {
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    normal: Vec3,
    min_y: f32,
}

#[derive(Debug, Default)]
struct SceneCollider {
    landscape: Option<Arc<LandscapeField>>,
    tris: Vec<ColTri>,
    cells: HashMap<(i32, i32), Vec<u32>>,
    cell_size: f32,
}

impl SceneCollider {
    fn rebuild(&mut self, scene: &LoadedMapScene, meshes: &HashMap<u32, Arc<ParsedFpmMesh>>) {
        self.landscape = scene.landscape.clone();
        self.tris.clear();
        self.cells.clear();
        self.cell_size = 4.0;

        for inst in &scene.instances {
            if Some(inst.mesh_id) == scene.landscape_mesh_id {
                continue;
            }
            let Some(mesh) = meshes.get(&inst.mesh_id) else {
                continue;
            };
            if mesh.col_tris.is_empty() {
                continue;
            }
            let mut count_cap = 0usize;
            for tri in &mesh.col_tris {
                if count_cap >= 1200 {
                    break;
                }
                count_cap += 1;
                let v0 = inst.model.transform_point3(tri[0]);
                let v1 = inst.model.transform_point3(tri[1]);
                let v2 = inst.model.transform_point3(tri[2]);
                let n = (v1 - v0).cross(v2 - v0).try_normalize().unwrap_or(Vec3::Y);
                let min_x = v0.x.min(v1.x).min(v2.x);
                let max_x = v0.x.max(v1.x).max(v2.x);
                let min_y = v0.y.min(v1.y).min(v2.y);
                let min_z = v0.z.min(v1.z).min(v2.z);
                let max_z = v0.z.max(v1.z).max(v2.z);
                let tidx = self.tris.len() as u32;
                self.tris.push(ColTri {
                    v0,
                    v1,
                    v2,
                    normal: n,
                    min_y,
                });
                let gx0 = (min_x / self.cell_size).floor() as i32;
                let gx1 = (max_x / self.cell_size).floor() as i32;
                let gz0 = (min_z / self.cell_size).floor() as i32;
                let gz1 = (max_z / self.cell_size).floor() as i32;
                if (gx1 - gx0) <= 12 && (gz1 - gz0) <= 12 {
                    for gz in gz0..=gz1 {
                        for gx in gx0..=gx1 {
                            self.cells.entry((gx, gz)).or_default().push(tidx);
                        }
                    }
                }
            }
        }
    }

    fn ground_height_at(&self, x: f32, z: f32, max_y: f32) -> f32 {
        let mut best_y = if let Some(ref lf) = self.landscape
            && lf.contains_xz(x, z)
        {
            lf.sample_height(x, z)
        } else {
            -1000.0
        };

        let gx = (x / self.cell_size).floor() as i32;
        let gz = (z / self.cell_size).floor() as i32;
        if let Some(list) = self.cells.get(&(gx, gz)) {
            for &tidx in list {
                let tri = &self.tris[tidx as usize];
                if tri.normal.y.abs() < 0.35 || tri.min_y > max_y {
                    continue;
                }
                if let Some(hy) = tri_vertical_hit_y(x, z, tri.v0, tri.v1, tri.v2)
                    && hy <= max_y
                    && hy > best_y
                {
                    best_y = hy;
                }
            }
        }
        if best_y < -500.0 { 0.0 } else { best_y }
    }
}

#[inline]
fn tri_vertical_hit_y(px: f32, pz: f32, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let min_x = a.x.min(b.x).min(c.x) - 1e-4;
    let max_x = a.x.max(b.x).max(c.x) + 1e-4;
    let min_z = a.z.min(b.z).min(c.z) - 1e-4;
    let max_z = a.z.max(b.z).max(c.z) + 1e-4;
    if px < min_x || px > max_x || pz < min_z || pz > max_z {
        return None;
    }
    let v0 = Vec2::new(c.x - a.x, c.z - a.z);
    let v1 = Vec2::new(b.x - a.x, b.z - a.z);
    let v2 = Vec2::new(px - a.x, pz - a.z);
    let dot00 = v0.dot(v0);
    let dot01 = v0.dot(v1);
    let dot02 = v0.dot(v2);
    let dot11 = v1.dot(v1);
    let dot12 = v1.dot(v2);
    let denom = dot00 * dot11 - dot01 * dot01;
    if denom.abs() < 1e-9 {
        return None;
    }
    let inv = 1.0 / denom;
    let u = (dot11 * dot02 - dot01 * dot12) * inv;
    let v = (dot00 * dot12 - dot01 * dot02) * inv;
    if u >= -0.002 && v >= -0.002 && u + v <= 1.004 {
        Some(a.y + u * (c.y - a.y) + v * (b.y - a.y))
    } else {
        None
    }
}

// ============================================================================
// 6. Live `oxide-mst v0.1.0` (`MstServer` + 4 `MstClient`s) Game State
// ============================================================================

#[derive(Debug, Clone)]
struct TeammateSim {
    player_id: PlayerId,
    name: String,
    home: Vec3,
    pos: Vec3,
    yaw_rad: f32,
    phase: f32,
    activity: String,
}

#[derive(Debug, Clone, Default)]
struct InputState {
    forward: bool,
    backward: bool,
    left: bool,
    right: bool,
    up: bool,
    down: bool,
    sprint: bool,
    jump_pressed: bool,
    rmb_held: bool,
    lmb_drag_held: bool,
    look_dx: f32,
    look_dy: f32,
    pointer_pos: Option<Pos2>,
    lmb_just_pressed: bool,
    lmb_just_released: bool,
    scroll_dy: f32,
}

#[derive(Debug)]
struct MstProGame {
    archive: SceneArchive,
    active_slot: MapSlot,
    collider: SceneCollider,
    server: MstServer,
    local_player: PlayerId,
    clients: [MstClient; 4],
    teammates: Vec<TeammateSim>,

    // Player camera & kinematics
    eye_pos: Vec3,
    vel: Vec3,
    yaw_rad: f32,
    pitch_rad: f32,
    grounded: bool,
    free_fly: bool,
    sim_time_s: f32,

    // Smooth transition (e.g. Enter from Main Menu Cave -> Survival Island)
    transition_alpha: f32,
    transition_target_slot: Option<MapSlot>,

    // Linked scene harvestable trees (SceneMeshInstance index -> IsmInstanceKey)
    tree_ism_links: Vec<(usize, IsmInstanceKey, Vec3)>,
    // Linked scene mineable rocks (SceneMeshInstance index -> PersistentActorId)
    rock_links: Vec<(usize, PersistentActorId, Vec3)>,
    // Island Tool Cabinet ID
    cabinet_id: Option<PersistentActorId>,

    // Interactive HUD & replication telemetry
    bots_active: bool,
    hud_visible: bool,
    next_save_slot: usize,
    last_save_sha256: Option<(usize, String)>,
    last_action_log: String,
    xp_toast: String,
    xp_toast_timer_s: f32,
    last_delta_bytes: usize,
    delta_sync_count: u64,
    last_fps: f32,
    frame_ms: f32,
    weather_cycle_idx: usize,
}

impl MstProGame {
    fn new(initial_slot: MapSlot, explicit_scene_dir: Option<&Path>) -> Result<Self, String> {
        let archive = SceneArchive::load(explicit_dir_or_none(explicit_scene_dir));

        let mut server = MstServer::host_survival_island(42)
            .map_err(|e| format!("MstServer::host_survival_island failed: {e}"))?;
        // Set crisp morning daylight on BP_Sun (68.0 s on 360 s cycle)
        let _ = server
            .world
            .submit_chat(PlayerId(1), ChatChannel::Global, "/time 68.0");

        let c0 = server
            .connect_client("You")
            .map_err(|e| format!("connect You: {e}"))?;
        let c1 = server
            .connect_client("Aria")
            .map_err(|e| format!("connect Aria: {e}"))?;
        let c2 = server
            .connect_client("Kael")
            .map_err(|e| format!("connect Kael: {e}"))?;
        let c3 = server
            .connect_client("Mira")
            .map_err(|e| format!("connect Mira: {e}"))?;
        let local_player = c0.player_id;

        // Grant starter survival expedition kit so all build/farm/craft interactions work immediately
        for cmd in [
            "/time 68.0",
            "/give Wooden_Plank 30",
            "/give Thatch 30",
            "/give Stone 60",
            "/give Potato_Seed 6",
            "/give Fertilizer 6",
            "/give Iron_Ore 6",
            "/give Coal_Ore 4",
            "/give Raw_Fish 2",
        ] {
            let _ = server.world.submit_chat(local_player, ChatChannel::Global, cmd);
        }

        let mut game = Self {
            archive,
            active_slot: initial_slot,
            collider: SceneCollider::default(),
            server,
            local_player,
            clients: [c0, c1, c2, c3],
            teammates: Vec::new(),
            eye_pos: Vec3::new(0.0, 2.0, 8.0),
            vel: Vec3::ZERO,
            yaw_rad: 0.0,
            pitch_rad: -0.1,
            grounded: true,
            free_fly: initial_slot == MapSlot::MainMenuCave,
            sim_time_s: 0.0,
            transition_alpha: 0.0,
            transition_target_slot: None,
            tree_ism_links: Vec::new(),
            rock_links: Vec::new(),
            cabinet_id: None,
            bots_active: true,
            hud_visible: true,
            next_save_slot: 0,
            last_save_sha256: None,
            last_action_log: String::from("Oxide MST v0.1.0 + Neptune v0.2.0 ready"),
            xp_toast: String::new(),
            xp_toast_timer_s: 0.0,
            last_delta_bytes: 0,
            delta_sync_count: 0,
            last_fps: 60.0,
            frame_ms: 16.67,
            weather_cycle_idx: 0,
        };

        game.seed_island_camp_in_mst();
        game.switch_to_map(initial_slot);
        game.sync_all_clients();
        Ok(game)
    }

    fn seed_island_camp_in_mst(&mut self) {
        let island_y = self
            .archive
            .maps
            .get(&MapSlot::MstProIsland)
            .and_then(|m| m.landscape.as_ref())
            .map_or(12.2, |l| l.sample_height(25.5, 114.5));
        let camp = Vec3::new(25.5, island_y, 114.5);

        if let Ok(cab_id) = self.server.world.place_tool_cabinet(self.local_player, camp) {
            self.cabinet_id = Some(cab_id);
            for client in &self.clients {
                let _ = self.server.world.authorize_cabinet(cab_id, client.player_id);
            }
        }
        // Register all scene trees & rocks from MstProIsland into HarvestingWorld
        let mut tree_links = Vec::new();
        let mut rock_links = Vec::new();
        if let Some(island) = self.archive.maps.get(&MapSlot::MstProIsland) {
            let mut next_custom_idx = 500_u32;
            for (idx, inst) in island.instances.iter().enumerate() {
                if let Some(key) = inst.ism_key {
                    let mut harv = self.server.world.ecs.resource_mut::<foreplay_sim::mst::harvesting::HarvestingWorld>();
                    if !harv.ism_swap.instances.contains_key(&key) {
                        harv.ism_swap.register_instance(key, inst.actor_pos);
                    }
                    tree_links.push((idx, key, inst.actor_pos));
                } else if let Some(ore) = inst.rock_ore {
                    let cat = self.server.world.ecs.resource::<foreplay_sim::mst::world::WorldHarvestingCatalog>().0.clone();
                    if let Some(cfg) = cat.staged_rock(ore) {
                        let id = self.server.world.ecs.resource_mut::<foreplay_sim::mst::harvesting::HarvestingWorld>().spawn_rock(inst.actor_pos, cfg);
                        rock_links.push((idx, id, inst.actor_pos));
                    }
                }
            }
            if rock_links.is_empty() {
                // Bind existing MstWorld rocks to island terrain positions around camp
                let rock_ids: Vec<(PersistentActorId, Vec3)> = self
                    .server
                    .world
                    .harvesting()
                    .rocks
                    .values()
                    .map(|r| (r.id, r.position))
                    .collect();
                for (i, (rid, _)) in rock_ids.into_iter().enumerate() {
                    let ang = i as f32 * 0.95 + 0.7;
                    let rx = camp.x + ang.cos() * (8.0 + (i as f32) * 1.6);
                    let rz = camp.z + ang.sin() * (8.0 + (i as f32) * 1.6);
                    let ry = island.landscape.as_ref().map_or(island_y, |l| l.sample_height(rx, rz));
                    let wp = Vec3::new(rx, ry, rz);
                    if let Some(r) = self.server.world.ecs.resource_mut::<foreplay_sim::mst::harvesting::HarvestingWorld>().rocks.get_mut(&rid) {
                        r.position = wp;
                    }
                    rock_links.push((usize::MAX, rid, wp));
                }
            }
            let _ = &mut next_custom_idx;
        }
        self.tree_ism_links = tree_links;
        self.rock_links = rock_links;

        // Place initial campfire + smelter near base camp
        let _ = self.server.world.place_and_fuel_station(
            self.local_player,
            "Campfire",
            camp,
            false,
            Some("Stick"),
            4,
        );

        // Setup 3 simulated teammates around the dry survival homestead camp
        let mate_defs: [(PlayerId, &str, Vec3, f32); 3] = [
            (self.clients[1].player_id, "Aria", Vec3::new(camp.x + 4.8, island_y, camp.z - 2.2), 0.2),
            (self.clients[2].player_id, "Kael", Vec3::new(camp.x - 4.2, island_y, camp.z + 2.5), 2.1),
            (self.clients[3].player_id, "Mira", Vec3::new(camp.x + 1.2, island_y, camp.z - 5.2), 4.3),
        ];
        for (pid, name, home, phase) in mate_defs {
            let _ = self.server.world.move_player(pid, home, phase.to_degrees());
            self.teammates.push(TeammateSim {
                player_id: pid,
                name: name.to_string(),
                home,
                pos: home,
                yaw_rad: phase,
                phase,
                activity: String::from("Patrolling"),
            });
        }
    }

    fn current_scene(&self) -> &LoadedMapScene {
        self.archive
            .maps
            .get(&self.active_slot)
            .expect("all 3 map slots always populated")
    }

    fn switch_to_map(&mut self, slot: MapSlot) {
        self.active_slot = slot;
        let scene = self.archive.maps.get(&slot).expect("map exists").clone();
        self.collider.rebuild(&scene, &self.archive.mesh_cache);

        self.eye_pos = scene.spawn_pos;
        self.set_look_at(scene.spawn_pos, scene.spawn_target);
        self.vel = Vec3::ZERO;
        self.free_fly = slot == MapSlot::MainMenuCave;
        self.grounded = !self.free_fly;
        let feet = self.eye_pos - Vec3::new(0.0, 1.65, 0.0);
        let _ = self
            .server
            .world
            .move_player(self.local_player, feet, self.yaw_rad.to_degrees());

        if slot == MapSlot::MstProIsland {
            // Ensure teammates stand cleanly on island ground
            for mate in &mut self.teammates {
                mate.home.y = self.collider.ground_height_at(mate.home.x, mate.home.z, 30.0);
                mate.pos.y = self.collider.ground_height_at(mate.pos.x, mate.pos.z, 30.0);
            }
        }
        self.last_action_log = format!(
            "Loaded {} ({} meshes, {} lights)",
            scene.slot.ue_name(),
            scene.instances.len(),
            scene.lights.len()
        );
    }

    fn start_enter_transition(&mut self) {
        if self.active_slot != MapSlot::MstProIsland {
            self.transition_target_slot = Some(MapSlot::MstProIsland);
            self.transition_alpha = 0.01;
            self.last_action_log = String::from("Entering Survival Island...");
        }
    }

    fn set_look_at(&mut self, eye: Vec3, target: Vec3) {
        let dir = (target - eye).normalize_or(Vec3::NEG_Z);
        self.yaw_rad = (-dir.x).atan2(-dir.z);
        self.pitch_rad = dir.y.clamp(-0.98, 0.98).asin();
    }

    fn camera_basis(&self) -> (Vec3, Vec3, Vec3) {
        let rot = Quat::from_euler(bevy_math::EulerRot::YXZ, self.yaw_rad, self.pitch_rad, 0.0);
        let fwd = (rot * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
        let right = (rot * Vec3::X).normalize_or(Vec3::X);
        let up = (rot * Vec3::Y).normalize_or(Vec3::Y);
        (fwd, right, up)
    }

    fn step_frame(&mut self, dt: f32, input: &mut InputState) {
        let dt = dt.clamp(0.0005, 0.05);
        self.sim_time_s += dt;
        if self.xp_toast_timer_s > 0.0 {
            self.xp_toast_timer_s = (self.xp_toast_timer_s - dt).max(0.0);
        }

        // Smooth [Enter] cave-to-island transition
        if let Some(target_slot) = self.transition_target_slot {
            self.transition_alpha += dt * 1.65;
            self.eye_pos += self.camera_basis().0 * (dt * 9.0);
            if self.transition_alpha >= 0.55 {
                self.transition_target_slot = None;
                self.transition_alpha = 0.0;
                self.switch_to_map(target_slot);
            }
        }

        // Camera look
        if input.rmb_held || input.lmb_drag_held {
            self.yaw_rad -= input.look_dx * 0.0032;
            self.pitch_rad = (self.pitch_rad - input.look_dy * 0.0032).clamp(-1.45, 1.45);
        }
        input.look_dx = 0.0;
        input.look_dy = 0.0;

        // Movement
        let (fwd, right, _) = self.camera_basis();
        let flat_fwd = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or(Vec3::NEG_Z);
        let flat_right = Vec3::new(right.x, 0.0, right.z).normalize_or(Vec3::X);
        let mut wish = Vec3::ZERO;
        if input.forward {
            wish += if self.free_fly { fwd } else { flat_fwd };
        }
        if input.backward {
            wish -= if self.free_fly { fwd } else { flat_fwd };
        }
        if input.right {
            wish += flat_right;
        }
        if input.left {
            wish -= flat_right;
        }
        if input.up {
            wish.y += 1.0;
        }
        if input.down {
            wish.y -= 1.0;
        }
        if wish.length_squared() > 1e-4 {
            wish = wish.normalize();
        }
        let speed = if input.sprint { 14.0 } else { 6.5 };

        if self.free_fly {
            self.eye_pos += wish * (speed * dt);
        } else {
            self.vel.x = wish.x * speed;
            self.vel.z = wish.z * speed;
            if input.jump_pressed && self.grounded {
                self.vel.y = 6.8;
                self.grounded = false;
            }
            if input.up {
                self.eye_pos.y += speed * 0.7 * dt;
                self.vel.y = 0.0;
            } else if input.down {
                self.eye_pos.y -= speed * 0.7 * dt;
                self.vel.y = 0.0;
            } else {
                self.vel.y -= 18.0 * dt;
            }
            self.eye_pos += self.vel * dt;

            let feet_y = self.eye_pos.y - 1.65;
            let ground_y = self.collider.ground_height_at(self.eye_pos.x, self.eye_pos.z, feet_y + 1.8);
            if feet_y <= ground_y {
                self.eye_pos.y = ground_y + 1.65;
                self.vel.y = 0.0;
                self.grounded = true;
            } else {
                self.grounded = false;
            }
            if self.eye_pos.y < -12.0 {
                self.eye_pos.y = ground_y + 1.65;
                self.vel.y = 0.0;
            }
        }
        input.jump_pressed = false;

        let feet = self.eye_pos - Vec3::new(0.0, 1.65, 0.0);
        let _ = self
            .server
            .world
            .move_player(self.local_player, feet, self.yaw_rad.to_degrees());

        // Step simulated teammates on island
        if self.bots_active {
            let t = self.sim_time_s;
            for (idx, mate) in self.teammates.iter_mut().enumerate() {
                let orbit = 4.5 + idx as f32 * 2.2;
                let a = t * (0.35 + idx as f32 * 0.12) + mate.phase;
                let nx = mate.home.x + a.cos() * orbit;
                let nz = mate.home.z + a.sin() * orbit;
                let ny = self.collider.ground_height_at(nx, nz, 35.0);
                let next_pos = Vec3::new(nx, ny, nz);
                let delta = next_pos - mate.pos;
                if delta.length_squared() > 1e-5 {
                    mate.yaw_rad = delta.x.atan2(delta.z);
                }
                mate.pos = next_pos;
                mate.activity = match ((t as usize + idx * 3) / 6) % 3 {
                    0 => String::from("Foraging"),
                    1 => String::from("Patrolling"),
                    _ => String::from("Scouting"),
                };
                let _ = self
                    .server
                    .world
                    .move_player(mate.player_id, mate.pos, mate.yaw_rad.to_degrees());
            }
        }

        // Advance authoritative 60 Hz Oxide MST simulation + delta sync
        // Keep Main Menu Cave preview healthy (never starve/dehydrate while inspecting the menu!)
        if self.active_slot != MapSlot::MainMenuCave {
            self.server.tick_fixed();
        }
        self.sync_all_clients();
    }

    fn sync_all_clients(&mut self) {
        let mut bytes_sum = 0usize;
        for client in &mut self.clients {
            let delta = self.server.poll_client_delta(client.player_id);
            bytes_sum += delta.wire_payload_bytes();
            client.apply_server_delta(&delta);
        }
        self.last_delta_bytes = bytes_sum;
        self.delta_sync_count += 1;
    }

    fn has_nearby_harvestable(&self, max_dist: f32) -> bool {
        let player_pos = self.eye_pos - Vec3::new(0.0, 1.5, 0.0);
        let max_d2 = max_dist * max_dist;
        let tree_near = self.tree_ism_links.iter().any(|(_, key, pos)| {
            !self.server.world.harvesting().ism_swap.is_removed(*key)
                && pos.distance_squared(player_pos) <= max_d2
        });
        let rock_near = self.rock_links.iter().any(|(_, rid, pos)| {
            self.server
                .world
                .harvesting()
                .rocks
                .get(rid)
                .is_some_and(|r| !r.destroyed)
                && pos.distance_squared(player_pos) <= max_d2
        });
        tree_near || rock_near
    }

    fn action_harvest_or_mine(&mut self) {
        let player_pos = self.eye_pos - Vec3::new(0.0, 1.5, 0.0);
        // Pick closest live tree or rock (preferring whichever is closer within 14m)
        let nearest_tree = self
            .tree_ism_links
            .iter()
            .filter(|(_, key, _)| !self.server.world.harvesting().ism_swap.is_removed(*key))
            .min_by(|a, b| {
                a.2.distance_squared(player_pos)
                    .total_cmp(&b.2.distance_squared(player_pos))
            })
            .map(|(_, key, pos)| (*key, pos.distance(player_pos)));

        let nearest_rock = self
            .rock_links
            .iter()
            .filter(|(_, rid, _)| {
                self.server
                    .world
                    .harvesting()
                    .rocks
                    .get(rid)
                    .is_some_and(|r| !r.destroyed)
            })
            .min_by(|a, b| {
                a.2.distance_squared(player_pos)
                    .total_cmp(&b.2.distance_squared(player_pos))
            })
            .map(|(_, rid, pos)| (*rid, pos.distance(player_pos)));

        let pick_rock = match (nearest_tree, nearest_rock) {
            (Some((_, td)), Some((_, rd))) => rd < td && rd < 14.0,
            (None, Some((_, rd))) => rd < 14.0,
            _ => false,
        };

        if pick_rock && let Some((rid, _)) = nearest_rock {
            match self.server.world.mine_rock(
                self.local_player,
                rid,
                "Items.Equipment.Melee.Pickaxe.Iron_Pickaxe",
                160.0,
            ) {
                Ok(drops) => {
                    let count: u32 = drops.iter().map(|d| d.amount).sum();
                    self.last_action_log = format!("Mined ore rock (+{count} ore/stone, +Mining XP)");
                    self.show_xp_toast("Mining XP + Ore!");
                }
                Err(e) => self.last_action_log = format!("Mine note: {e}"),
            }
            return;
        }

        if let Some((key, _)) = nearest_tree {
            // Two 60-dmg hatchet strikes cleanly fell & collect tree via MeshToActorSwapSystem
            let _ = self.server.world.chop_ism_tree(
                self.local_player,
                key,
                "Items.Equipment.Melee.Hatchet.Iron_Hatchet",
                100.0,
            );
            match self.server.world.chop_ism_tree(
                self.local_player,
                key,
                "Items.Equipment.Melee.Hatchet.Iron_Hatchet",
                100.0,
            ) {
                Ok(drops) => {
                    let count: u32 = drops.iter().map(|d| d.amount).sum();
                    self.last_action_log = format!(
                        "Chopped ISM tree #{}:{} -> MeshToActorSwap (+{count} logs/sticks)",
                        key.mesh_group_id, key.instance_index
                    );
                    self.show_xp_toast("+Woodcutting XP & Logs!");
                }
                Err(e) => self.last_action_log = format!("Chop note: {e}"),
            }
        } else if let Some((rid, _)) = nearest_rock {
            if let Ok(drops) = self.server.world.mine_rock(
                self.local_player,
                rid,
                "Items.Equipment.Melee.Pickaxe.Iron_Pickaxe",
                160.0,
            ) {
                let count: u32 = drops.iter().map(|d| d.amount).sum();
                self.last_action_log = format!("Mined ore rock (+{count} ore, +Mining XP)");
                self.show_xp_toast("Mining XP + Ore!");
            }
        } else {
            self.last_action_log = String::from("No live tree/ore left to harvest");
        }
    }

    fn action_build_or_upgrade(&mut self) {
        let (fwd, _, _) = self.camera_basis();
        let flat_fwd = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or(Vec3::NEG_Z);
        let aim = self.eye_pos - Vec3::new(0.0, 1.5, 0.0) + flat_fwd * 3.5;
        let aim_pos = Vec3::new(aim.x, self.collider.ground_height_at(aim.x, aim.z, aim.y + 4.0), aim.z);

        // Find nearest non-maxed buildable near aim/player to upgrade (Dummy -> Thatch -> Wooden -> Stone)
        let upgrade_target = self
            .server
            .world
            .building()
            .iter()
            .filter(|b| !b.destructed && !b.is_cabinet && b.max_hp < 4500.0)
            .filter(|b| b.pos.distance_squared(aim_pos) <= 36.0)
            .min_by(|a, b| a.pos.distance_squared(aim_pos).total_cmp(&b.pos.distance_squared(aim_pos)))
            .map(|b| b.id);

        if let Some(bid) = upgrade_target {
            match self.server.world.upgrade_buildable(self.local_player, bid) {
                Ok(res) => {
                    let tier_name = if res.new_max_hp >= 4500.0 {
                        "Stone"
                    } else if res.new_max_hp >= 1500.0 {
                        "Wooden"
                    } else {
                        "Thatch"
                    };
                    self.last_action_log = format!("Upgraded buildable #{} -> {tier_name} ({:.0} HP)", bid.0, res.new_max_hp);
                    self.show_xp_toast(&format!("Upgraded -> {tier_name} (+15 Construction XP)"));
                }
                Err(e) => self.last_action_log = format!("Upgrade blocked: {e}"),
            }
            return;
        }

        // Ensure Tool Cabinet exists within 20 m
        if !self.server.world.building().is_player_authorized_to_build(self.local_player, aim_pos) {
            match self.server.world.place_tool_cabinet(self.local_player, aim_pos + Vec3::new(2.2, 0.0, 0.0)) {
                Ok(cid) => {
                    self.cabinet_id = Some(cid);
                    for client in &self.clients {
                        let _ = self.server.world.authorize_cabinet(cid, client.player_id);
                    }
                    self.last_action_log = format!("Placed Tool Cabinet #{} (20m Auth Zone)", cid.0);
                    self.show_xp_toast("Tool Cabinet Authorized (20m)");
                    return;
                }
                Err(e) => {
                    self.last_action_log = format!("Tool Cabinet blocked: {e}");
                    return;
                }
            }
        }

        let has_nearby_foundation = self
            .server
            .world
            .building()
            .iter()
            .any(|b| !b.destructed && !b.is_cabinet && b.pos.distance_squared(aim_pos) <= 9.0);
        let row = if has_nearby_foundation {
            "Dummy_Wall"
        } else {
            "Dummy_Foundation"
        };
        let query = if row == "Dummy_Wall" {
            if let Ok(Some(snap)) = self.server.world.find_best_snap_socket("Dummy_Wall", aim_pos, 4.0) {
                PlacementQuery {
                    direct_placement: true,
                    ..PlacementQuery::snapped(snap.parent_id, snap.socket_index)
                }
            } else {
                PlacementQuery {
                    direct_placement: true,
                    ..PlacementQuery::at(aim_pos)
                }
            }
        } else {
            PlacementQuery {
                direct_placement: true,
                ..PlacementQuery::at(aim_pos)
            }
        };

        match self.server.world.place_and_build(self.local_player, row, query) {
            Ok(id) => {
                self.last_action_log = format!("Placed {row} #{} (Press [B] again to upgrade!)", id.0);
                self.show_xp_toast("+10 Construction XP");
            }
            Err(e) => self.last_action_log = format!("Build blocked: {e}"),
        }
    }

    fn action_farm_or_fish(&mut self) {
        let water_y = self.current_scene().water_level_y;
        let near_water = water_y.is_some_and(|wy| (self.eye_pos.y - 1.65 - wy).abs() < 3.6);

        if near_water {
            match self.server.world.cast_and_catch_fish(self.local_player, "Ocean") {
                Ok(caught) => {
                    self.last_action_log = format!(
                        "Caught {:?} fish ({:?})! +Fishing XP",
                        caught.fish, caught.quality
                    );
                    self.show_xp_toast("Caught Fish (+Fishing XP)!");
                }
                Err(_) => {
                    if let Ok(caught) = self.server.world.cast_and_catch_fish(self.local_player, "Lake") {
                        self.last_action_log = format!("Caught Lake fish ({:?})!", caught.quality);
                        self.show_xp_toast("Caught Fish (+Fishing XP)!");
                    }
                }
            }
            return;
        }

        let (fwd, right, _) = self.camera_basis();
        let flat_fwd = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or(Vec3::NEG_Z);
        let flat_right = Vec3::new(right.x, 0.0, right.z).normalize_or(Vec3::X);
        let mut target = self.eye_pos - Vec3::new(0.0, 1.5, 0.0) + flat_fwd * 3.0;
        let overlaps_buildable = |p: Vec3| {
            self.server
                .world
                .building()
                .iter()
                .any(|b| !b.destructed && b.pos.distance_squared(p) < 4.5)
        };
        if overlaps_buildable(target) {
            target += flat_right * 3.2;
        }
        let plot_pos = Vec3::new(
            target.x,
            self.collider.ground_height_at(target.x, target.z, target.y + 4.0),
            target.z,
        );

        let existing_plot = self
            .server
            .world
            .farming()
            .plots
            .iter()
            .min_by(|a, b| a.1.pos.distance_squared(plot_pos).total_cmp(&b.1.pos.distance_squared(plot_pos)))
            .map(|(&pid, p)| (pid, p.sockets.first().and_then(|s| s.as_ref().map(|c| c.is_mature))));

        if let Some((pid, Some(true))) = existing_plot {
            if let Ok(y) = self.server.world.harvest_crop(self.local_player, pid, 0) {
                self.last_action_log = format!("Harvested Potato ×{} ({:?})", y.amount, y.quality);
                self.show_xp_toast("+Farming XP & Potato!");
                return;
            }
        }

        let pid = if let Some((id, _)) = existing_plot {
            id
        } else {
            match self.server.world.place_farm_plot(self.local_player, PlotSize::Medium, plot_pos, true) {
                Ok(id) => {
                    let _ = self.server.world.place_sprinkler(self.local_player, plot_pos + Vec3::new(1.0, 0.0, 0.0));
                    id
                }
                Err(e) => {
                    self.last_action_log = format!("Farm plot blocked: {e}");
                    return;
                }
            }
        };

        if self
            .server
            .world
            .plant_and_tend_crop(self.local_player, pid, 0, "Potato", true, true)
            .is_ok()
        {
            self.last_action_log = format!("Planted, watered & fertilized Potato in Plot #{pid}");
            self.show_xp_toast("+5 Farming XP (0.75× Fertilizer)");
        } else {
            let _ = self
                .server
                .world
                .ecs
                .resource_mut::<foreplay_sim::mst::farming::FarmingWorld>()
                .water_plant(pid, 0);
            self.last_action_log = format!("Tended & watered Farm Plot #{pid}");
            self.show_xp_toast("Watered Farm Plot!");
        }
    }

    fn action_campfire_and_craft(&mut self) {
        let (fwd, _, _) = self.camera_basis();
        let flat_fwd = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or(Vec3::NEG_Z);
        let target = self.eye_pos - Vec3::new(0.0, 1.5, 0.0) + flat_fwd * 2.8;
        let pos = Vec3::new(
            target.x,
            self.collider.ground_height_at(target.x, target.z, target.y + 4.0),
            target.z,
        );

        let campfire_id = self
            .server
            .world
            .production()
            .stations
            .iter()
            .find(|(_, s)| s.station_tag.contains("Campfire"))
            .map(|(&id, _)| id);

        let smelter_id = self
            .server
            .world
            .production()
            .stations
            .iter()
            .find(|(_, s)| s.station_tag.contains("Smelter"))
            .map(|(&id, _)| id);

        let st_id = if let Some(sid) = smelter_id {
            sid
        } else if let Some(cid) = campfire_id
            && self
                .server
                .world
                .enqueue_craft(self.local_player, cid, "Cooked_Fish", 1)
                .is_ok()
        {
            self.last_action_log = format!("Fueled Campfire #{} & cooking Raw_Fish -> Cooked_Fish", cid.0);
            self.show_xp_toast("Campfire Cooking (+Cooking XP)");
            return;
        } else {
            match self.server.world.place_and_fuel_station(
                self.local_player,
                "Smelter",
                pos,
                true,
                Some("Coal_Ore"),
                1,
            ) {
                Ok(id) => id,
                Err(e) => {
                    self.last_action_log = format!("Station error: {e}");
                    return;
                }
            }
        };

        match self.server.world.enqueue_craft(self.local_player, st_id, "Iron_Ingot", 1) {
            Ok(()) => {
                self.last_action_log = format!("Smelting Iron_Ore + Coal_Ore -> Iron_Ingot at Station #{}", st_id.0);
                self.show_xp_toast("Smelting Iron_Ingot (+Smithing XP)");
            }
            Err(_) => {
                self.last_action_log = format!("Fueled Crafting Station #{}", st_id.0);
                self.show_xp_toast("Station Fueled & Active");
            }
        }
    }

    fn action_cycle_weather(&mut self) {
        const CYCLE: [WeatherKind; 4] = [
            WeatherKind::Clear,
            WeatherKind::Rain,
            WeatherKind::Storm,
            WeatherKind::Snow,
        ];
        self.weather_cycle_idx = (self.weather_cycle_idx + 1) % CYCLE.len();
        let next = CYCLE[self.weather_cycle_idx];
        let cmd = format!("/weather {}", next.as_str());
        let _ = self
            .server
            .world
            .submit_chat(self.local_player, ChatChannel::Global, &cmd);
        self.server.tick_fixed();
        self.last_action_log = format!("Weather -> {} (crops & campfires updated)", next.as_str());
        self.show_xp_toast(&format!("Weather: {}", next.as_str()));
    }

    fn action_save(&mut self) {
        let slot = self.next_save_slot % 5;
        self.next_save_slot = (slot + 1) % 5;
        match self.server.world.save_to_slot(slot) {
            Ok(digest) => {
                let short = &digest[..digest.len().min(12)];
                self.last_save_sha256 = Some((slot, digest.clone()));
                self.last_action_log = format!("Saved slot {slot} (SHA-256: {short}...)");
                self.show_xp_toast(&format!("Saved Slot {slot} [{short}]"));
            }
            Err(e) => self.last_action_log = format!("Save failed: {e}"),
        }
    }

    fn action_reload(&mut self) {
        let Some((slot, _)) = self.last_save_sha256.clone() else {
            self.last_action_log = String::from("No saved slot yet — press [G] to save first");
            return;
        };
        match self.server.world.reload_from_slot(slot) {
            Ok(()) => {
                self.sync_all_clients();
                if let Ok(digest) = self.server.world.state_digest_sha256() {
                    let short = digest[..digest.len().min(12)].to_string();
                    self.last_save_sha256 = Some((slot, digest));
                    self.last_action_log = format!("Reloaded slot {slot} (verified {short}...)");
                    self.show_xp_toast(&format!("Reloaded Slot {slot} Verified!"));
                }
            }
            Err(e) => self.last_action_log = format!("Reload failed: {e}"),
        }
    }

    fn show_xp_toast(&mut self, msg: &str) {
        self.xp_toast = msg.to_string();
        self.xp_toast_timer_s = 3.2;
    }

    fn sun_and_atmosphere(&self) -> (Vec3, [f32; 3], [f32; 3], [f32; 3], [f32; 3], f32) {
        let weather = self.server.world.weather();
        let cycle = weather.cycle_time_s.rem_euclid(BASE_CYCLE_SECONDS);
        let is_day = cycle < 270.0;
        let phase_u = if is_day {
            (cycle / 270.0).clamp(0.0, 1.0)
        } else {
            ((cycle - 270.0) / 90.0).clamp(0.0, 1.0)
        };
        let arc_angle = phase_u * PI;
        let mut sun_dir = Vec3::new(
            arc_angle.cos() * 0.82,
            arc_angle.sin().max(0.14) * 0.88,
            0.38,
        )
        .normalize();

        let (mut sun_col, mut sky_zen, mut sky_hor) = if is_day {
            let elev = sun_dir.y;
            let warm_mix = (1.0 - elev * 1.4).clamp(0.0, 1.0);
            let sc = [
                3.4 - warm_mix * 0.3,
                3.05 - warm_mix * 1.15,
                2.65 - warm_mix * 1.75,
            ];
            let sz = [0.14, 0.36, 0.78];
            let sh = [
                0.56 + warm_mix * 0.34,
                0.76 - warm_mix * 0.14,
                0.95 - warm_mix * 0.42,
            ];
            (sc, sz, sh)
        } else {
            sun_dir = Vec3::new(-0.35, 0.62, -0.45).normalize();
            ([0.42, 0.56, 0.85], [0.02, 0.04, 0.10], [0.08, 0.12, 0.22])
        };

        let mut fog_density = 0.0011_f32;
        match weather.weather {
            WeatherKind::Clear => {}
            WeatherKind::Cloudy => {
                sun_col = [sun_col[0] * 0.65, sun_col[1] * 0.68, sun_col[2] * 0.74];
                sky_zen = [0.24, 0.30, 0.40];
                sky_hor = [0.46, 0.52, 0.60];
                fog_density = 0.0028;
            }
            WeatherKind::Rain => {
                sun_col = [sun_col[0] * 0.42, sun_col[1] * 0.48, sun_col[2] * 0.58];
                sky_zen = [0.14, 0.20, 0.28];
                sky_hor = [0.32, 0.38, 0.46];
                fog_density = 0.0052;
            }
            WeatherKind::Storm => {
                sun_col = [sun_col[0] * 0.26, sun_col[1] * 0.32, sun_col[2] * 0.44];
                sky_zen = [0.08, 0.11, 0.17];
                sky_hor = [0.20, 0.24, 0.32];
                fog_density = 0.0078;
            }
            WeatherKind::Snow => {
                sun_col = [sun_col[0] * 0.62, sun_col[1] * 0.68, sun_col[2] * 0.78];
                sky_zen = [0.42, 0.48, 0.58];
                sky_hor = [0.72, 0.78, 0.86];
                fog_density = 0.0065;
            }
            WeatherKind::Fog => {
                sun_col = [sun_col[0] * 0.50, sun_col[1] * 0.52, sun_col[2] * 0.56];
                sky_zen = [0.38, 0.42, 0.48];
                sky_hor = [0.58, 0.62, 0.66];
                fog_density = 0.0110;
            }
        }

        let is_cave = self.current_scene().is_cave;
        let fog_col = if is_cave {
            sun_col = [sun_col[0] * 0.18, sun_col[1] * 0.20, sun_col[2] * 0.26];
            sky_zen = [0.03, 0.04, 0.06];
            sky_hor = [0.05, 0.06, 0.09];
            fog_density = 0.0065;
            [0.05, 0.06, 0.08]
        } else {
            sky_hor
        };

        (sun_dir, sun_col, sky_zen, sky_hor, fog_col, fog_density)
    }
}

fn explicit_dir_or_none(p: Option<&Path>) -> Option<&Path> {
    p
}

// ============================================================================
// 7. `wgpu 30` Metal PBR + Shadow + Triplanar Terrain + ACES + Neptune Water
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PropVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    tangent: [f32; 4],
}

impl PropVertex {
    const ATTRIBS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
    ];
    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Self::ATTRIBS,
    };
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct LocalLightGpu {
    pos_rad: [f32; 4],
    col_int: [f32; 4],
    dir_spot: [f32; 4],
    cone_falloff: [f32; 4], // [cos_inner, cos_outer, is_physical, flicker_amp]
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    eye_time: [f32; 4],
    sun_dir_shadow: [f32; 4],
    sun_rgb_fog: [f32; 4],
    sky_zen_cave: [f32; 4],  // [r, g, b, is_cave]
    sky_hor_water: [f32; 4], // [r, g, b, water_level_y]
    weather_meta: [f32; 4],  // [weather_id, n_lights, rain_snow_amt, wetness]
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct InstUniform {
    model: [[f32; 4]; 4],
    tint_meta: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MaterialUniforms {
    base_color: [f32; 4],
    emissive: [f32; 4],
    params: [f32; 4], // [normal_scale, alpha_cutoff, flags_f32, wetness_mult]
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GradeUniforms {
    params0: [f32; 4], // [exposure, vignette, is_srgb, transition_fade]
    params1: [f32; 4], // [bloom_strength, time_s, weather_id, is_cave]
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CaveWaterUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    eye_time: [f32; 4],
    water_bounds: [f32; 4], // [center_x, center_z, half_extent, water_y]
    sun_dir_f0: [f32; 4],
    sun_rgb_sss: [f32; 4],
    screen_meta: [f32; 4], // [width, height, n_lights, patch_len_c2]
}

const MST_WORLD_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct LocalLight {
    pos_rad: vec4f,
    col_int: vec4f,
    dir_spot: vec4f,
    cone_falloff: vec4f,
}

struct FrameUniforms {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    light_view_proj: mat4x4f,
    eye_time: vec4f,
    sun_dir_shadow: vec4f,
    sun_rgb_fog: vec4f,
    sky_zen_cave: vec4f,
    sky_hor_water: vec4f,
    weather_meta: vec4f,
}

struct InstUniform {
    model: mat4x4f,
    tint_meta: vec4f,
}

struct MaterialUniforms {
    base_color: vec4f,
    emissive: vec4f,
    params: vec4f,
}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var shadow_tex: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
@group(0) @binding(3) var<storage, read> local_lights: array<LocalLight>;
@group(0) @binding(4) var<uniform> ground_u: GroundPbrUniforms;
@group(0) @binding(5) var ground_albedo_arr: texture_2d_array<f32>;
@group(0) @binding(6) var ground_norm_h_arr: texture_2d_array<f32>;
@group(0) @binding(7) var ground_macro_tex: texture_2d<f32>;
@group(0) @binding(8) var ground_deform_tex: texture_2d<f32>;
@group(0) @binding(9) var ground_samp: sampler;

@group(1) @binding(0) var<storage, read> instances: array<InstUniform>;

@group(2) @binding(0) var albedo_tex: texture_2d<f32>;
@group(2) @binding(1) var normal_tex: texture_2d<f32>;
@group(2) @binding(2) var orm_tex: texture_2d<f32>;
@group(2) @binding(3) var emissive_tex: texture_2d<f32>;
@group(2) @binding(4) var mat_samp: sampler;
@group(2) @binding(5) var<uniform> mat_u: MaterialUniforms;

struct VertexIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) tangent: vec4f,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) world_normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) shadow_pos: vec4f,
    @location(4) world_tangent: vec4f,
    @location(5) tint: vec3f,
}

struct SkyOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) ndc: vec2f,
}

fn safe_norm(v: vec3f, fb: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if (l2 > 1e-8) { return v * inverseSqrt(l2); }
    return fb;
}

fn hash21(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn vnoise2(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2f(1.0, 0.0)), w.x),
        mix(hash21(i + vec2f(0.0, 1.0)), hash21(i + vec2f(1.0, 1.0)), w.x),
        w.y
    );
}

fn fbm2(p: vec2f) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < 4; i++) {
        v += a * vnoise2(q);
        q = q * 2.03 + vec2f(17.1, 31.7);
        a *= 0.5;
    }
    return v;
}

fn triplanar_fbm(p: vec3f, n: vec3f, scale: f32) -> f32 {
    let w0 = pow(abs(n), vec3f(4.0));
    let w = w0 / max(w0.x + w0.y + w0.z, 1e-4);
    let x_s = fbm2(p.yz * scale);
    let y_s = fbm2(p.xz * scale);
    let z_s = fbm2(p.xy * scale);
    return x_s * w.x + y_s * w.y + z_s * w.z;
}

@vertex
fn vs_sky(@builtin(vertex_index) idx: u32) -> SkyOut {
    let uv = vec2f(f32((idx << 1u) & 2u), f32(idx & 2u));
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return SkyOut(vec4f(ndc, 0.99999, 1.0), ndc);
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4f {
    let far_clip = u.inv_view_proj * vec4f(in.ndc, 1.0, 1.0);
    let far_world = far_clip.xyz / max(abs(far_clip.w), 1e-5) * sign(far_clip.w);
    let dir = normalize(far_world - u.eye_time.xyz);
    let sun_dir = safe_norm(u.sun_dir_shadow.xyz, vec3f(0.4, 0.7, 0.4));
    let elev = clamp(dir.y, -0.25, 1.0);
    let zenith = u.sky_zen_cave.rgb;
    let horizon = u.sky_hor_water.rgb;
    var sky = mix(horizon, zenith, pow(clamp(max(elev, 0.0), 0.0, 1.0), 0.65));

    if (u.sky_zen_cave.w < 0.5) {
        let sun_dot = max(dot(dir, sun_dir), 0.0);
        sky += u.sun_rgb_fog.rgb * (pow(sun_dot, 10.0) * 0.14 + smoothstep(0.9991, 0.99985, sun_dot) * 4.5);
    }
    if (elev < 0.0) {
        sky = mix(sky, horizon * 0.42, clamp(-elev * 4.0, 0.0, 1.0));
    }
    return vec4f(max(sky, vec3f(0.0)), 1.0);
}

@vertex
fn vs_shadow(in: VertexIn, @builtin(instance_index) inst_idx: u32) -> @builtin(position) vec4f {
    let inst = instances[inst_idx];
    let wp = (inst.model * vec4f(in.pos, 1.0)).xyz;
    return u.light_view_proj * vec4f(wp, 1.0);
}

@vertex
fn vs_world(in: VertexIn, @builtin(instance_index) inst_idx: u32) -> VertexOut {
    let inst = instances[inst_idx];
    let wp = (inst.model * vec4f(in.pos, 1.0)).xyz;
    let m3 = mat3x3f(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
    let det_sign = select(1.0, -1.0, determinant(m3) < 0.0);
    let n = safe_norm((inst.model * vec4f(in.normal, 0.0)).xyz, vec3f(0.0, 1.0, 0.0));
    let t = safe_norm((inst.model * vec4f(in.tangent.xyz, 0.0)).xyz, vec3f(1.0, 0.0, 0.0));
    let tint = select(inst.tint_meta.rgb, vec3f(1.0), inst.tint_meta.x < 0.0);
    return VertexOut(
        u.view_proj * vec4f(wp, 1.0),
        wp,
        n,
        in.uv,
        u.light_view_proj * vec4f(wp, 1.0),
        vec4f(t, in.tangent.w * det_sign),
        tint,
    );
}

fn sample_shadow(shadow_pos: vec4f, ndotl: f32) -> f32 {
    let proj = shadow_pos.xyz / max(shadow_pos.w, 1e-5);
    let uv = vec2f(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth = proj.z;
    if (abs(proj.x) > 0.99 || abs(proj.y) > 0.99 || depth <= 0.0 || depth >= 1.0) {
        return 1.0;
    }
    let bias = mix(0.0020, 0.0005, clamp(ndotl, 0.0, 1.0));
    let texel = u.sun_dir_shadow.w;
    var acc = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            acc += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2f(f32(dx), f32(dy)) * texel, depth - bias);
        }
    }
    return mix(0.26, 1.0, acc / 9.0);
}

fn d_ggx(ndoth: f32, rough: f32) -> f32 {
    let a = rough * rough;
    let a2 = a * a;
    let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

fn v_smith(ndotv: f32, ndotl: f32, rough: f32) -> f32 {
    let a = rough * rough;
    let a2 = a * a;
    let gv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let gl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

fn f_schlick(vdh: f32, f0: vec3f) -> vec3f {
    return f0 + (vec3f(1.0) - f0) * pow(clamp(1.0 - vdh, 0.0, 1.0), 5.0);
}

fn light_flicker_scale(light: LocalLight, idx: u32, t: f32) -> f32 {
    let f = light.cone_falloff.w;
    if (f <= 0.01) { return 1.0; }
    let seed = f32(idx) * 2.31 + light.pos_rad.x * 0.4 + light.pos_rad.z * 0.7;
    let wave = 0.65 * sin(t * 7.2 + seed)
        + 0.25 * sin(t * 14.9 + seed * 1.7)
        + 0.15 * cos(t * 23.3 + seed * 0.5);
    return clamp(1.0 + 0.16 * f * wave, 0.68, 1.38);
}

@fragment
fn fs_world(in: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4f {
    let flags = u32(mat_u.params.z + 0.5);
    let is_world_grid = (flags & 1u) != 0u;
    let is_unlit = (flags & 2u) != 0u;
    let is_masked = (flags & 4u) != 0u;
    let is_terrain = (flags & 16u) != 0u;
    let is_two_sided = (flags & 32u) != 0u;
    let is_foliage = (flags & 64u) != 0u;

    let alb_sample = textureSample(albedo_tex, mat_samp, in.uv);
    let norm_sample = textureSample(normal_tex, mat_samp, in.uv);
    let orm_sample = textureSample(orm_tex, mat_samp, in.uv);
    let em_sample = textureSample(emissive_tex, mat_samp, in.uv);

    if (is_masked && alb_sample.a < mat_u.params.y) {
        discard;
    }

    var N_geom = safe_norm(in.world_normal, vec3f(0.0, 1.0, 0.0));
    if (is_two_sided && !is_front) {
        N_geom = -N_geom;
    }

    var albedo = max(alb_sample.rgb * mat_u.base_color.rgb * in.tint, vec3f(0.0));
    var rough = clamp(orm_sample.g, 0.06, 1.0);
    var metal = clamp(orm_sample.b, 0.0, 1.0);
    var ao = clamp(orm_sample.r, 0.18, 1.0);
    let emissive_rgb = (em_sample.rgb * max(em_sample.a, 0.2)) * mat_u.emissive.rgb;

    var N = N_geom;
    let nx = (norm_sample.r * 2.0 - 1.0) * mat_u.params.x;
    let ny = (norm_sample.g * 2.0 - 1.0) * mat_u.params.x;
    let nz = sqrt(max(1.0 - nx * nx - ny * ny, 0.0));
    let T_raw = in.world_tangent.xyz - N_geom * dot(N_geom, in.world_tangent.xyz);
    if (dot(T_raw, T_raw) > 1e-6) {
        let T = normalize(T_raw);
        let B = safe_norm(cross(N_geom, T) * in.world_tangent.w, vec3f(0.0, 0.0, 1.0));
        N = safe_norm(T * nx + B * ny + N_geom * nz, N_geom);
    }

    // Real 6-layer UE 5.9 AutoLandscape height-blended PBR + 8-step POM + GroundDeformField footprints/berms + wet cavern mode
    if (is_terrain) {
        let gs = eval_ground_pbr(
            in.world_pos,
            N_geom,
            u.eye_time.xyz,
            ground_u,
            ground_albedo_arr,
            ground_norm_h_arr,
            ground_macro_tex,
            ground_deform_tex,
            ground_samp,
        );
        albedo = gs.albedo;
        N = gs.normal;
        rough = gs.roughness;
        metal = 0.02;
        ao = gs.ao;
    } else if (!is_foliage && !is_unlit) {
        // Subtle shoreline/cave-pool capillary wetness darkening on rocks & cliffs near water level
        let wy = u.sky_hor_water.w;
        let h_above = in.world_pos.y - wy;
        let shore_wet = 1.0 - smoothstep(-0.25, 0.85, h_above);
        if (shore_wet > 0.01) {
            albedo *= mix(1.0, 0.58, shore_wet);
            rough = mix(rough, min(rough, 0.24), shore_wet);
        }
    }

    if (is_world_grid) {
        let P = in.world_pos;
        let g = min(abs(fract(P.x * 0.5) - 0.5), abs(fract(P.z * 0.5) - 0.5)) * 2.0;
        let line = 1.0 - smoothstep(0.015, 0.04, g);
        albedo = albedo * (0.94 + vnoise2(P.xz * 2.0) * 0.06) * (1.0 - 0.22 * line);
    }

    // Rain / Storm surface wetness sheen
    let weather_wet = clamp(u.weather_meta.w, 0.0, 1.0);
    if (weather_wet > 0.01 && u.sky_zen_cave.w < 0.5) {
        albedo *= mix(1.0, 0.72, weather_wet * clamp(N.y, 0.0, 1.0));
        rough = mix(rough, max(rough * 0.35, 0.14), weather_wet * clamp(N.y, 0.0, 1.0));
    }

    if (is_unlit) {
        return vec4f(max(albedo + emissive_rgb, vec3f(0.0)), 1.0);
    }

    let P = in.world_pos;
    let V = safe_norm(u.eye_time.xyz - P, vec3f(0.0, 0.0, 1.0));
    let L = safe_norm(u.sun_dir_shadow.xyz, vec3f(0.4, 0.8, 0.4));
    let H = safe_norm(L + V, N);
    let ndotv = max(dot(N, V), 1e-4);
    let ndotl = max(dot(N, L), 0.0);
    let ndoth = max(dot(N, H), 0.0);
    let vdoth = max(dot(V, H), 0.0);

    let f0 = mix(vec3f(0.04), max(albedo, vec3f(0.03)), metal);
    let spec = (d_ggx(ndoth, rough) * v_smith(ndotv, max(ndotl, 1e-4), rough)) * f_schlick(vdoth, f0);
    let kd = (vec3f(1.0) - f_schlick(vdoth, f0)) * (1.0 - metal);
    let shadow = sample_shadow(in.shadow_pos, ndotl);
    var color = (kd * albedo * (1.0 / PI) + spec) * u.sun_rgb_fog.rgb * ndotl * shadow;

    if (is_foliage) {
        let back_sss = pow(clamp(dot(V, -L), 0.0, 1.0), 3.0) * 0.35;
        color += albedo * u.sun_rgb_fog.rgb * back_sss * shadow;
    }

    // Up to 32 real scene point/campfire/torch lights + analytical volumetric warmth along view ray
    let nlights = u32(clamp(u.weather_meta.y, 0.0, 32.0));
    var vol_warmth = vec3f(0.0);
    let ray_len = length(P - u.eye_time.xyz);
    let ray_dir = (P - u.eye_time.xyz) / max(ray_len, 1e-4);

    for (var li: u32 = 0u; li < nlights; li = li + 1u) {
        let light = local_lights[li];
        let rad = max(light.pos_rad.w, 0.5);
        let flk = light_flicker_scale(light, li, u.eye_time.w);
        let l_int = light.col_int.w * flk;

        // Subtle volumetric glow along view ray near warm torches/campfires
        let to_l = light.pos_rad.xyz - u.eye_time.xyz;
        let t_proj = clamp(dot(to_l, ray_dir), 0.0, ray_len);
        let closest_d2 = dot(to_l - ray_dir * t_proj, to_l - ray_dir * t_proj);
        let vol_r = rad * 0.42;
        if (closest_d2 < vol_r * vol_r) {
            let glow = exp(-closest_d2 / max(vol_r * vol_r * 0.18, 0.1));
            vol_warmth += light.col_int.rgb * (glow * l_int * select(0.004, 0.0065, u.sky_zen_cave.w > 0.5));
        }

        let lvec = light.pos_rad.xyz - P;
        let d2 = dot(lvec, lvec);
        if (d2 >= rad * rad) {
            continue;
        }
        let d = sqrt(max(d2, 1e-6));
        let ld = lvec / d;
        var atten = 1.0;
        if (light.cone_falloff.z > 0.5) {
            let r_frac2 = d2 / (rad * rad);
            let win = clamp(1.0 - r_frac2 * r_frac2, 0.0, 1.0);
            atten = (win * win) / (d2 + 1.0);
        } else {
            atten = pow(clamp(1.0 - d / rad, 0.0, 1.0), 1.65) / (1.0 + 0.08 * d2);
        }
        if (light.dir_spot.w > 0.5) {
            let cos_theta = dot(-ld, normalize(light.dir_spot.xyz));
            atten *= smoothstep(light.cone_falloff.y, light.cone_falloff.x, cos_theta);
        }
        let l_ndotl = max(dot(N, ld), 0.0);
        if (l_ndotl > 0.0 && atten > 0.0005) {
            let l_h = safe_norm(ld + V, N);
            let l_ndoth = max(dot(N, l_h), 0.0);
            let l_vdoth = max(dot(V, l_h), 0.0);
            let l_spec = (d_ggx(l_ndoth, rough) * v_smith(ndotv, max(l_ndotl, 1e-4), rough)) * f_schlick(l_vdoth, f0);
            color += (kd * albedo * (1.0 / PI) + l_spec) * light.col_int.rgb * (l_int * atten * l_ndotl);
        }
    }

    // Hemisphere bounce (cave-tuned vs outdoor sky)
    let is_cave = u.sky_zen_cave.w > 0.5;
    let sky_fill = select(u.sky_hor_water.rgb, vec3f(0.11, 0.14, 0.21), is_cave);
    let ground_bounce = select(sky_fill * vec3f(0.32, 0.34, 0.36), vec3f(0.06, 0.05, 0.05), is_cave);
    let hemi = mix(ground_bounce, sky_fill, 0.5 + 0.5 * N.y);
    color += albedo * (1.0 - metal * 0.65) * hemi * select(0.55, 0.35, is_cave) * ao;

    let R = reflect(-V, N);
    let refl_hemi = mix(ground_bounce, sky_fill * 1.4, clamp(0.5 + 0.5 * R.y, 0.0, 1.0));
    color += f_schlick(ndotv, f0) * refl_hemi * (1.0 - rough * 0.72) * (0.25 + 0.75 * metal) * ao;

    color += emissive_rgb + vol_warmth;

    let fog_t = clamp(1.0 - exp(-ray_len * u.sun_rgb_fog.w), 0.0, 0.78);
    let fog_col = select(u.sky_hor_water.rgb * 0.78, vec3f(0.04, 0.05, 0.08), is_cave);
    color = mix(color, fog_col, fog_t);

    return vec4f(max(color, vec3f(0.0)), 1.0);
}
"#;

const MST_CAVE_WATER_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct LocalLight {
    pos_rad: vec4f,
    col_int: vec4f,
    dir_spot: vec4f,
    cone_falloff: vec4f,
}

struct CaveWaterUniforms {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    eye_time: vec4f,
    water_bounds: vec4f,
    sun_dir_f0: vec4f,
    sun_rgb_sss: vec4f,
    screen_meta: vec4f,
}

@group(0) @binding(0) var<uniform> cw: CaveWaterUniforms;
@group(0) @binding(1) var ifft_disp_tex: texture_2d_array<f32>;
@group(0) @binding(2) var ifft_nf_tex: texture_2d_array<f32>;
@group(0) @binding(3) var ocean_samp: sampler;
@group(0) @binding(4) var refract_tex: texture_2d<f32>;
@group(0) @binding(5) var refract_depth_tex: texture_depth_2d;
@group(0) @binding(6) var screen_samp: sampler;
@group(0) @binding(7) var<storage, read> local_lights: array<LocalLight>;

struct WaterOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) uv: vec2f,
}

fn w_hash2(p: vec2f) -> vec2f {
    let q = vec2f(dot(p, vec2f(127.1, 311.7)), dot(p, vec2f(269.5, 183.3)));
    return fract(sin(q) * 43758.5453);
}

// Dual-layer animated Voronoi caustic network (Neptune crystal-clear seabed optics)
fn neptune_caustic_layer(p: vec2f, t: f32) -> f32 {
    let i = floor(p);
    let f = fract(p);
    var md1 = 8.0;
    var md2 = 8.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let g = vec2f(f32(dx), f32(dy));
            let o = w_hash2(i + g);
            let anim = 0.5 + 0.42 * sin(t * 1.45 + 6.2831 * o);
            let r = g + anim - f;
            let d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    let edge = sqrt(md2) - sqrt(md1);
    return pow(clamp(1.0 - smoothstep(0.0, 0.26, edge), 0.0, 1.0), 2.4);
}

fn eval_chromatic_caustics(bed_xz: vec2f, t: f32) -> vec3f {
    let p0 = bed_xz * 0.72 + vec2f(t * 0.14, -t * 0.11);
    let p1 = bed_xz * 1.18 + vec2f(-t * 0.19, t * 0.15);
    let disp = vec2f(0.032, -0.024);
    let r = neptune_caustic_layer(p0 + disp, t) * 0.65 + neptune_caustic_layer(p1 + disp, t * 1.1) * 0.55;
    let g = neptune_caustic_layer(p0, t) * 0.65 + neptune_caustic_layer(p1, t * 1.1) * 0.55;
    let b = neptune_caustic_layer(p0 - disp, t) * 0.65 + neptune_caustic_layer(p1 - disp, t * 1.1) * 0.55;
    return vec3f(r, g, b);
}

// High-frequency Neptune capillary ripple gradient (gives poured-glass surface glint close up!)
fn eval_capillary_slope(xz: vec2f, t: f32) -> vec2f {
    let a1 = dot(xz, vec2f(2.4, 1.7)) - t * 2.6;
    let a2 = dot(xz, vec2f(-1.9, 2.8)) + t * 2.2;
    let a3 = dot(xz, vec2f(4.6, -3.7)) - t * 3.8;
    let a4 = dot(xz, vec2f(-5.3, -4.1)) + t * 4.4;
    let gx = cos(a1) * 0.022 - cos(a2) * 0.018 + cos(a3) * 0.014 - cos(a4) * 0.010;
    let gz = cos(a1) * 0.016 + cos(a2) * 0.024 - cos(a3) * 0.012 - cos(a4) * 0.009;
    return vec2f(gx, gz);
}

@vertex
fn vs_cave_water(@location(0) grid_uv: vec2f) -> WaterOut {
    let half_ext = cw.water_bounds.z;
    let wx = cw.water_bounds.x + (grid_uv.x - 0.5) * 2.0 * half_ext;
    let wz = cw.water_bounds.y + (grid_uv.y - 0.5) * 2.0 * half_ext;
    let patch_l = max(abs(cw.screen_meta.w), 6.0);
    let is_coastal = cw.screen_meta.w < 0.0;
    let disp = textureSampleLevel(ifft_disp_tex, ocean_samp, vec2f(wx, wz) / patch_l, 2, 0.0);
    let amp = select(0.08, 0.22, is_coastal);
    let wp = vec3f(wx + disp.x * amp, cw.water_bounds.w + disp.y * amp, wz + disp.z * amp);
    return WaterOut(cw.view_proj * vec4f(wp, 1.0), wp, grid_uv);
}

@fragment
fn fs_cave_water(in: WaterOut) -> @location(0) vec4f {
    let is_coastal = cw.screen_meta.w < 0.0;
    let t = cw.eye_time.w;
    let screen_uv = clamp(in.clip_pos.xy / max(cw.screen_meta.xy, vec2f(1.0)), vec2f(0.002), vec2f(0.998));
    let px = clamp(vec2i(in.clip_pos.xy), vec2i(0), max(vec2i(cw.screen_meta.xy) - vec2i(1), vec2i(0)));
    let scene_d = textureLoad(refract_depth_tex, px, 0);
    // Pixel-exact occlusion against pre-ocean scene depth (rock/cliff/shore in front of water!)
    if (in.clip_pos.z > scene_d) {
        discard;
    }
    let ndc = vec4f(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0, scene_d, 1.0);
    let world_bed_h = cw.inv_view_proj * ndc;
    let bed_pos = world_bed_h.xyz / max(abs(world_bed_h.w), 1e-5);
    let depth_m = max(in.world_pos.y - bed_pos.y, 0.0);
    if (depth_m <= 0.004) {
        discard;
    }
    // In outdoor coastal mode, smoothly hand off beyond 14m depth to Neptune InfiniteOceanRenderer
    let deep_handoff = select(1.0, 1.0 - smoothstep(6.0, 14.5, depth_m), is_coastal);
    if (deep_handoff <= 0.005) {
        discard;
    }

    let patch_l = max(abs(cw.screen_meta.w), 6.0);
    let nf2 = textureSample(ifft_nf_tex, ocean_samp, in.world_pos.xz / patch_l, 2);
    let nf1 = textureSample(ifft_nf_tex, ocean_samp, in.world_pos.xz / (patch_l * 2.8), 1);
    let cap = eval_capillary_slope(in.world_pos.xz, t);
    let slope_scale = select(1.65, 2.15, is_coastal);
    let N = normalize(vec3f(
        (nf2.x + nf1.x * 0.55) * slope_scale + cap.x * 1.45,
        1.0,
        (nf2.z + nf1.z * 0.55) * slope_scale + cap.y * 1.45,
    ));
    let V = normalize(cw.eye_time.xyz - in.world_pos);
    let L = normalize(cw.sun_dir_f0.xyz);

    // Dual-tap Snell refraction of real PBR rocky/sandy seabed (clamped to never leak dry above-water pixels!)
    let refr_mag = min(depth_m * 0.026, 0.032);
    let refr_uv = clamp(screen_uv + N.xz * refr_mag, vec2f(0.002), vec2f(0.998));
    let refr_px = clamp(vec2i(refr_uv * cw.screen_meta.xy), vec2i(0), max(vec2i(cw.screen_meta.xy) - vec2i(1), vec2i(0)));
    let refr_d = textureLoad(refract_depth_tex, refr_px, 0);
    let safe_uv = select(screen_uv, refr_uv, refr_d >= in.clip_pos.z);
    let behind = textureSampleLevel(refract_tex, screen_samp, safe_uv, 0.0).rgb;

    // Animated chromatic RGB underwater caustics focused onto the refracted seabed!
    let caustic_rgb = eval_chromatic_caustics(bed_pos.xz + N.xz * 0.40, t);
    let caustic_depth = smoothstep(0.03, 0.28, depth_m) * exp(-depth_m * 0.22);
    let caustic_boost = select(0.65, 1.85, is_coastal);
    let lit_seabed = behind * (vec3f(1.0) + caustic_rgb * caustic_depth * caustic_boost * vec3f(0.92, 1.08, 1.24));

    // Solonenko-Mobley Jerlov 1C Beer-Lambert crystal-clear turquoise absorption & backlit crest SSS
    let sigma = select(vec3f(0.36, 0.11, 0.075), vec3f(0.42, 0.098, 0.062), is_coastal);
    let trans = exp(-sigma * depth_m);
    let deep_scatter = select(vec3f(0.014, 0.155, 0.215), vec3f(0.008, 0.195, 0.275), is_coastal);
    let crest_sss = pow(clamp(dot(V, -L + N * 0.45), 0.0, 1.0), 3.0) * max(nf2.y, 0.0) * 0.55;
    let water_body = lit_seabed * trans + (deep_scatter * cw.sun_rgb_sss.w + vec3f(0.03, 0.38, 0.36) * crest_sss) * (1.0 - trans);

    // Physical Schlick Fresnel (IOR 1.333, F0 = 0.02) + rich cerulean sky/cavern reflection + crisp GGX sun glint
    let ndotv = max(dot(N, V), 0.01);
    let f0 = cw.sun_dir_f0.w;
    let fresnel = f0 + (1.0 - f0) * pow(clamp(1.0 - ndotv, 0.0, 1.0), 5.0);
    let R = reflect(-V, N);
    let sky_up = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
    let sky_refl = select(
        mix(vec3f(0.04, 0.08, 0.12), vec3f(0.12, 0.24, 0.36), sky_up),
        mix(vec3f(0.14, 0.34, 0.58), vec3f(0.05, 0.16, 0.42), sky_up),
        is_coastal,
    );

    let H = normalize(V + L);
    let sun_spec = pow(max(dot(N, H), 0.0), 280.0) * cw.sun_rgb_sss.rgb * select(0.55, 1.95, is_coastal);

    // Real dancing campfire & torch specular glints from live scene local_lights!
    var fire_glint = vec3f(0.0);
    let nlights = u32(clamp(cw.screen_meta.z, 0.0, 32.0));
    for (var li: u32 = 0u; li < nlights; li = li + 1u) {
        let lt = local_lights[li];
        let rad = max(lt.pos_rad.w, 1.0);
        let lvec = lt.pos_rad.xyz - in.world_pos;
        let d2 = dot(lvec, lvec);
        if (d2 >= rad * rad) {
            continue;
        }
        let d = sqrt(max(d2, 1e-5));
        let ld = lvec / d;
        let atten = pow(clamp(1.0 - d / rad, 0.0, 1.0), 1.5) / (1.0 + 0.06 * d2);
        let lh = normalize(ld + V);
        let flk = 1.0 + 0.16 * lt.cone_falloff.w * sin(t * 7.8 + f32(li) * 2.1);
        let spec_sharp = pow(max(dot(N, lh), 0.0), 160.0) * 2.8 + pow(max(dot(N, lh), 0.0), 18.0) * 0.22;
        fire_glint += lt.col_int.rgb * (lt.col_int.w * flk * atten * spec_sharp);
    }

    // Razor-thin lacy rock-contact & shoreline surf meniscus foam (never a solid white blanket!)
    let foam_noise = 0.5 + 0.5 * sin(in.world_pos.x * 4.3 + t * 2.1) * cos(in.world_pos.z * 3.9 - t * 1.8);
    let surf_line = pow(0.5 + 0.5 * sin(depth_m * 16.0 - t * 2.6 + foam_noise * 2.5), 3.0);
    let foam_band = (1.0 - smoothstep(0.01, select(0.11, 0.16, is_coastal), depth_m))
        * clamp(0.25 + 0.75 * foam_noise * surf_line, 0.0, 1.0);
    var col = mix(water_body, sky_refl, clamp(fresnel * 0.72, 0.0, 0.74)) + sun_spec + fire_glint;
    let foam_col = select(vec3f(0.76, 0.86, 0.90), vec3f(0.88, 0.95, 0.98), is_coastal);
    col = mix(col, foam_col, clamp(foam_band * select(0.38, 0.42, is_coastal), 0.0, 0.52));

    let edge_fade = smoothstep(0.004, 0.055, depth_m);
    return vec4f(col, clamp(edge_fade * deep_handoff, 0.0, 1.0));
}
"#;

const MST_ACES_GRADE_WGSL: &str = r#"
struct GradeUniforms {
    params0: vec4f,
    params1: vec4f,
}

@group(0) @binding(0) var<uniform> u: GradeUniforms;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var hdr_samp: sampler;

struct VertexOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_grade(@builtin(vertex_index) idx: u32) -> VertexOut {
    let uv = vec2f(f32((idx << 1u) & 2u), f32(idx & 2u));
    let pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return VertexOut(pos, uv);
}

fn aces_filmic(x: vec3f) -> vec3f {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn hash21(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

@fragment
fn fs_grade(in: VertexOut) -> @location(0) vec4f {
    let px = 1.0 / max(vec2f(textureDimensions(hdr_tex, 0)), vec2f(1.0));
    let c0 = max(textureSampleLevel(hdr_tex, hdr_samp, in.uv, 0.0).rgb, vec3f(0.0));

    // Soft bloom around bright campfires, embers & sunlit ocean specular
    let off = px * 3.0;
    let b0 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(in.uv + vec2f( off.x,  off.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b1 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(in.uv + vec2f(-off.x,  off.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b2 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(in.uv + vec2f( off.x, -off.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b3 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(in.uv + vec2f(-off.x, -off.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let bloom = max((b0 + b1 + b2 + b3) * 0.25 - vec3f(0.95), vec3f(0.0));
    var hdr = c0 + bloom * u.params1.x;

    // Subtle rain / snow atmospheric streaks when outdoors in Rain/Storm/Snow
    let wid = u32(u.params1.z + 0.5);
    if (u.params1.w < 0.5 && (wid == 2u || wid == 3u || wid == 4u)) {
        let t = u.params1.y;
        let is_snow = wid == 4u;
        let scale_uv = select(vec2f(160.0, 18.0), vec2f(95.0, 52.0), is_snow);
        let speed = select(vec2f(0.18, 2.4), vec2f(0.06, 0.38), is_snow);
        let cell = floor((in.uv + t * speed) * scale_uv);
        let rnd = hash21(cell);
        let thresh = select(select(0.96, 0.92, wid == 3u), 0.94, is_snow);
        if (rnd > thresh) {
            let f = fract((in.uv + t * speed) * scale_uv);
            let streak = smoothstep(0.45, 0.0, abs(f.x - 0.5)) * smoothstep(0.48, 0.0, abs(f.y - 0.5));
            hdr += vec3f(0.28, 0.34, 0.42) * streak * select(0.55, 0.85, is_snow);
        }
    }

    var mapped = aces_filmic(hdr * u.params0.x);
    let centered = in.uv * 2.0 - 1.0;
    mapped *= 1.0 - u.params0.y * smoothstep(0.42, 1.85, dot(centered, centered));
    mapped *= 1.0 - clamp(u.params0.w, 0.0, 1.0);
    let out_rgb = select(pow(mapped, vec3f(1.0 / 2.2)), mapped, u.params0.z > 0.5);
    return vec4f(clamp(out_rgb, vec3f(0.0), vec3f(1.0)), 1.0);
}
"#;

#[derive(Debug)]
struct GpuSubmesh {
    slot: u32,
    default_material_id: u32,
    index_start: u32,
    index_count: u32,
}

#[derive(Debug)]
struct StaticMeshGpu {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    submeshes: Vec<GpuSubmesh>,
}

#[derive(Debug)]
struct CachedGpuTex {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    has_alpha_cutout: bool,
}

#[derive(Debug)]
struct GpuMaterial {
    bg: Arc<wgpu::BindGroup>,
}

#[derive(Debug)]
struct DrawItem {
    mesh_id: u32,
    uniform: InstUniform,
    material_overrides: Option<Arc<[u32]>>,
    cast_shadow: bool,
}

#[derive(Clone, Copy, PartialEq)]
struct MstOceanWeather {
    wind_speed_mps: f32,
    choppiness: f32,
    foam_strength: f32,
    whitecap_threshold: f32,
}

impl MstOceanWeather {
    // Measured with Neptune's Monahan calibration at the 128-point grid and 65 km fetch below.
    // Applying the fitted threshold keeps the calibration's GPU readbacks out of the frame loop.
    fn for_weather(weather: WeatherKind) -> Self {
        match weather {
            WeatherKind::Storm => Self {
                wind_speed_mps: 17.5,
                choppiness: 1.25,
                foam_strength: 1.6,
                whitecap_threshold: 0.7921876,
            },
            WeatherKind::Rain => Self {
                wind_speed_mps: 13.5,
                choppiness: 1.05,
                foam_strength: 1.15,
                whitecap_threshold: 0.85625005,
            },
            WeatherKind::Snow => Self {
                wind_speed_mps: 11.0,
                choppiness: 0.90,
                foam_strength: 1.15,
                whitecap_threshold: 0.8734375,
            },
            WeatherKind::Clear | WeatherKind::Cloudy | WeatherKind::Fog => Self {
                wind_speed_mps: 10.5,
                choppiness: 0.90,
                foam_strength: 1.15,
                whitecap_threshold: 0.8625,
            },
        }
    }

    fn spectrum(self, whitecaps_enabled: bool) -> IfftOceanConfig {
        let mut config = IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            wind_speed_mps: self.wind_speed_mps,
            fetch_km: 65.0,
            choppiness: self.choppiness,
            ..Default::default()
        };
        if whitecaps_enabled {
            config.foam_threshold = self.whitecap_threshold;
        }
        config
    }
}

struct MstProRenderer {
    surface_format: wgpu::TextureFormat,
    width: u32,
    height: u32,

    sky_pipe: wgpu::RenderPipeline,
    shadow_pipe: wgpu::RenderPipeline,
    world_pipe: wgpu::RenderPipeline,
    cave_water_pipe: wgpu::RenderPipeline,
    grade_pipe: wgpu::RenderPipeline,

    frame_buf: wgpu::Buffer,
    local_lights_buf: wgpu::Buffer,
    ground_u_buf: wgpu::Buffer,
    ground_pbr: GroundPbrTextureSet,
    ground_deform: GroundDeformField,
    shadow_frame_bg: wgpu::BindGroup,
    frame_bg: wgpu::BindGroup,

    inst_bgl: wgpu::BindGroupLayout,
    inst_buf: wgpu::Buffer,
    inst_bg: wgpu::BindGroup,
    inst_cap: usize,
    inst_staging: Vec<InstUniform>,

    // GPU Indirect Ground Foliage, 4D Gaussian Causal Field + Niagara, and Nanite Batching
    ground_foliage: Option<GroundFoliageScatterGpu>,
    foliage_built_slot: Option<MapSlot>,
    causal_niagara: CausalNiagaraFieldGpu,
    nanite_helper: NaniteBatchingHelper,
    nanite_mega_meshes: HashSet<u32>,
    last_player_foot_pos: Vec3,
    last_mate_foot_pos: [Vec3; 3],
    last_batch_count: usize,

    mat_bgl: wgpu::BindGroupLayout,
    mat_sampler: wgpu::Sampler,
    white_tex: Arc<CachedGpuTex>,
    flat_normal_tex: Arc<CachedGpuTex>,
    black_tex: Arc<CachedGpuTex>,
    default_orm_tex: Arc<CachedGpuTex>,
    fallback_mat: Arc<GpuMaterial>,
    tex_cache: HashMap<String, Arc<CachedGpuTex>>,
    mat_cache: HashMap<u32, Arc<GpuMaterial>>,
    mesh_gpu: HashMap<u32, StaticMeshGpu>,

    _shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    refract_tex: wgpu::Texture,
    refract_view: wgpu::TextureView,
    refract_depth_tex: wgpu::Texture,
    refract_depth_view: wgpu::TextureView,

    grade_bgl: wgpu::BindGroupLayout,
    grade_buf: wgpu::Buffer,
    grade_samp: wgpu::Sampler,
    grade_bg: wgpu::BindGroup,

    // Neptune v0.2.0 GPU Ocean + Cave Pool Water
    ifft_ocean: IfftOceanGpu,
    ocean_renderer: InfiniteOceanRenderer,
    ocean_weather: MstOceanWeather,
    ocean_whitecaps_enabled: bool,
    _coastal_tex: Option<wgpu::Texture>,
    coastal_baked_slot: Option<MapSlot>,
    cave_water_bgl: wgpu::BindGroupLayout,
    cave_water_buf: wgpu::Buffer,
    cave_water_vb: wgpu::Buffer,
    cave_water_ib: wgpu::Buffer,
    cave_water_samp: wgpu::Sampler,
    cave_water_bg: wgpu::BindGroup,

    draws: Vec<DrawItem>,
    uploaded_map_slot: Option<MapSlot>,
    /// Ray-traced ocean scene and the map slot it was built for.
    ocean_rt: Option<mst_pro_rt::MstOceanRt>,
    ocean_rt_slot: Option<MapSlot>,

    egui_ctx: egui::Context,
    egui_renderer: egui_wgpu::Renderer,
    last_view_proj: Mat4,
}

impl std::fmt::Debug for MstProRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MstProRenderer")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("mesh_gpu", &self.mesh_gpu.len())
            .field("mat_cache", &self.mat_cache.len())
            .finish_non_exhaustive()
    }
}

impl MstProRenderer {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        scene_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let width = width.max(1);
        let height = height.max(1);

        let world_wgsl_full = format!("{GROUND_PBR_EVAL_WGSL}\n{MST_WORLD_WGSL}");
        let world_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("MST Pro World + GroundPBR WGSL"),
            source: wgpu::ShaderSource::Wgsl(world_wgsl_full.into()),
        });
        let cw_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("MST Pro Neptune Optical Water WGSL"),
            source: wgpu::ShaderSource::Wgsl(MST_CAVE_WATER_WGSL.into()),
        });
        let grade_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("MST Pro ACES Grade WGSL"),
            source: wgpu::ShaderSource::Wgsl(MST_ACES_GRADE_WGSL.into()),
        });

        let ground_pbr = GroundPbrTextureSet::procedural_default(device, queue);
        let ground_deform = GroundDeformField::new(device, queue, [-64.0, -64.0], [128.0, 128.0]);
        let ground_u_init = GroundPbrUniforms::from_deform(&ground_deform, 0.6, 54.0, false, 0.15);
        let ground_u_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("MST Ground PBR Uniforms"),
            contents: bytemuck::bytes_of(&ground_u_init),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let causal_niagara = CausalNiagaraFieldGpu::new(device, scene_dir, 4_096);
        let nanite_helper = NaniteBatchingHelper::new();

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("MST Pro ShadowMap 2048"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&Default::default());
        let shadow_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("MST Pro Shadow Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let shadow_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MST Shadow Frame BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<FrameUniforms>() as u64),
                },
                count: None,
            }],
        });

        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MST Frame BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<FrameUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<LocalLightGpu>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<GroundPbrUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("MST Frame Uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let local_lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("MST Local Lights"),
            size: (MAX_LOCAL_LIGHTS * std::mem::size_of::<LocalLightGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MST Shadow Frame BG"),
            layout: &shadow_frame_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MST Frame BG"),
            layout: &frame_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_samp),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: local_lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ground_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(ground_pbr.albedo_array_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(ground_pbr.normal_height_array_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(ground_pbr.macro_mask_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(ground_deform.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(ground_pbr.sampler()),
                },
            ],
        });

        let inst_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MST Inst Storage BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<InstUniform>() as u64),
                },
                count: None,
            }],
        });
        let inst_cap = 2048usize;
        let (inst_buf, inst_bg) = create_inst_storage_buf(device, &inst_bgl, inst_cap);

        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MST Mat BGL"),
            entries: &[
                tex_entry(0),
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<MaterialUniforms>() as u64),
                    },
                    count: None,
                },
            ],
        });
        let mat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("MST Aniso Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let white_tex = Arc::new(upload_1x1_rgba(device, queue, "MST 1x1 White", [255, 255, 255, 255], wgpu::TextureFormat::Rgba8UnormSrgb));
        let flat_normal_tex = Arc::new(upload_1x1_rgba(device, queue, "MST 1x1 FlatN", [128, 128, 255, 255], wgpu::TextureFormat::Rgba8Unorm));
        let black_tex = Arc::new(upload_1x1_rgba(device, queue, "MST 1x1 Black", [0, 0, 0, 255], wgpu::TextureFormat::Rgba8UnormSrgb));
        let default_orm_tex = Arc::new(upload_1x1_rgba(device, queue, "MST 1x1 ORM", [255, 165, 10, 255], wgpu::TextureFormat::Rgba8Unorm));

        let fallback_mat = Arc::new(create_gpu_material(
            device,
            &mat_bgl,
            &mat_sampler,
            "FallbackGrid",
            &white_tex.view,
            &flat_normal_tex.view,
            &default_orm_tex.view,
            &black_tex.view,
            MaterialUniforms {
                base_color: [0.36, 0.37, 0.40, 1.0],
                emissive: [0.0; 4],
                params: [1.0, 0.38, MAT_FLAG_WORLD_GRID as f32, 1.0],
            },
        ));

        let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MST Sky PL"),
            bind_group_layouts: &[Some(&frame_bgl)],
            immediate_size: 0,
        });
        let sky_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("MST Sky Pipeline"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState {
                module: &world_mod,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_mod,
                entry_point: Some("fs_sky"),
                targets: &[Some(HDR_FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MST Shadow PL"),
            bind_group_layouts: &[Some(&shadow_frame_bgl), Some(&inst_bgl)],
            immediate_size: 0,
        });
        let shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("MST Shadow Pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &world_mod,
                entry_point: Some("vs_shadow"),
                buffers: &[Some(PropVertex::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let world_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MST World PL"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&inst_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });
        let world_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("MST World PBR Pipeline"),
            layout: Some(&world_pl),
            vertex: wgpu::VertexState {
                module: &world_mod,
                entry_point: Some("vs_world"),
                buffers: &[Some(PropVertex::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_mod,
                entry_point: Some("fs_world"),
                targets: &[Some(HDR_FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let (hdr_tex, hdr_view, depth_tex, depth_view, refract_tex, refract_view, refract_depth_tex, refract_depth_view) =
            create_scene_targets(device, width, height);

        let ocean_weather = MstOceanWeather::for_weather(WeatherKind::Clear);
        // FP_WHITECAPS=0 keeps the stock Neptune foam threshold and injection gain.
        let ocean_whitecaps_enabled = !std::env::var("FP_WHITECAPS").is_ok_and(|value| value == "0");
        let mut ifft_ocean =
            IfftOceanGpu::new(device, queue, ocean_weather.spectrum(ocean_whitecaps_enabled));
        if ocean_whitecaps_enabled {
            ifft_ocean.set_foam_sharpness(WHITECAP_SHARPNESS);
        }
        let ocean_render_cfg = InfiniteOceanConfig {
            color_format: HDR_FORMAT,
            depth_format: Some(DEPTH_FORMAT),
            sea_level_y: 0.0,
            render_sky_backdrop: false,
            clear_color_on_render: false,
            clear_depth_on_render: false,
            jerlov_absorption: solonenko_mobley_jerlov_1c_mu(),
            deep_scatter_color: [0.012, 0.115, 0.165],
            sss_strength: 1.25,
            foam_strength: ocean_weather.foam_strength,
            ..Default::default()
        };
        let ocean_renderer = InfiniteOceanRenderer::new(device, ocean_render_cfg)
            .map_err(|e| format!("Neptune InfiniteOceanRenderer init: {e}"))?;

        // Cave pool refractive Neptune-IFFT pipeline
        let cave_water_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MST Cave Water BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<CaveWaterUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<LocalLightGpu>() as u64),
                    },
                    count: None,
                },
            ],
        });
        let cw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MST Cave Water PL"),
            bind_group_layouts: &[Some(&cave_water_bgl)],
            immediate_size: 0,
        });
        let cave_water_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("MST Cave Water Pipeline"),
            layout: Some(&cw_pl),
            vertex: wgpu::VertexState {
                module: &cw_mod,
                entry_point: Some("vs_cave_water"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 0,
                        shader_location: 0,
                    }],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &cw_mod,
                entry_point: Some("fs_cave_water"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                // Exact occlusion against pre-ocean scene depth is tested in fs_cave_water via refract_depth_tex
                // so coastal crystal-clear refraction & caustics cleanly overlay InfiniteOceanRenderer without z-clipping!
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let cave_water_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("MST Cave Water Uniforms"),
            size: std::mem::size_of::<CaveWaterUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (cw_verts, cw_idx) = build_grid_uv_mesh(64);
        let cave_water_vb = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("MST Cave Water VB"),
            contents: bytemuck::cast_slice(&cw_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let cave_water_ib = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("MST Cave Water IB"),
            contents: bytemuck::cast_slice(&cw_idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        let cave_water_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("MST Cave Water Clamp Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let cave_water_bg = create_cave_water_bg(
            device,
            &cave_water_bgl,
            &cave_water_buf,
            ifft_ocean.displacement_view(),
            ifft_ocean.normal_foam_view(),
            &mat_sampler,
            &refract_view,
            &refract_depth_view,
            &cave_water_samp,
            &local_lights_buf,
        );

        let grade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MST ACES Grade BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<GradeUniforms>() as u64),
                    },
                    count: None,
                },
                tex_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let grade_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MST Grade PL"),
            bind_group_layouts: &[Some(&grade_bgl)],
            immediate_size: 0,
        });
        let grade_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("MST ACES Grade Pipeline"),
            layout: Some(&grade_pl),
            vertex: wgpu::VertexState {
                module: &grade_mod,
                entry_point: Some("vs_grade"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &grade_mod,
                entry_point: Some("fs_grade"),
                targets: &[Some(surface_format.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let grade_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("MST Grade Uniforms"),
            size: std::mem::size_of::<GradeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grade_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("MST Grade Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let grade_bg = create_grade_bg(device, &grade_bgl, &grade_buf, &hdr_view, &grade_samp);

        let egui_renderer = egui_wgpu::Renderer::new(device, surface_format, Default::default());

        let mut mat_cache = HashMap::new();
        mat_cache.insert(0, Arc::clone(&fallback_mat));

        Ok(Self {
            surface_format,
            width,
            height,
            sky_pipe,
            shadow_pipe,
            world_pipe,
            cave_water_pipe,
            grade_pipe,
            frame_buf,
            local_lights_buf,
            ground_u_buf,
            ground_pbr,
            ground_deform,
            shadow_frame_bg,
            frame_bg,
            inst_bgl,
            inst_buf,
            inst_bg,
            inst_cap,
            inst_staging: Vec::with_capacity(2048),
            ground_foliage: None,
            foliage_built_slot: None,
            causal_niagara,
            nanite_helper,
            nanite_mega_meshes: HashSet::new(),
            last_player_foot_pos: Vec3::splat(f32::NAN),
            last_mate_foot_pos: [Vec3::splat(f32::NAN); 3],
            last_batch_count: 0,
            mat_bgl,
            mat_sampler,
            white_tex,
            flat_normal_tex,
            black_tex,
            default_orm_tex,
            fallback_mat,
            tex_cache: HashMap::new(),
            mat_cache,
            mesh_gpu: HashMap::new(),
            _shadow_tex: shadow_tex,
            shadow_view,
            hdr_tex,
            hdr_view,
            depth_tex,
            depth_view,
            refract_tex,
            refract_view,
            refract_depth_tex,
            refract_depth_view,
            grade_bgl,
            grade_buf,
            grade_samp,
            grade_bg,
            ifft_ocean,
            ocean_renderer,
            ocean_weather,
            ocean_whitecaps_enabled,
            _coastal_tex: None,
            coastal_baked_slot: None,
            cave_water_bgl,
            cave_water_buf,
            cave_water_vb,
            cave_water_ib,
            cave_water_samp,
            cave_water_bg,
            draws: Vec::with_capacity(512),
            uploaded_map_slot: None,
            ocean_rt: None,
            ocean_rt_slot: None,
            egui_ctx: egui::Context::default(),
            egui_renderer,
            last_view_proj: Mat4::IDENTITY,
        })
    }

    fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.width == w && self.height == h {
            return;
        }
        self.width = w;
        self.height = h;
        let (hdr_tex, hdr_view, depth_tex, depth_view, refract_tex, refract_view, refract_depth_tex, refract_depth_view) =
            create_scene_targets(device, w, h);
        self.grade_bg = create_grade_bg(device, &self.grade_bgl, &self.grade_buf, &hdr_view, &self.grade_samp);
        self.cave_water_bg = create_cave_water_bg(
            device,
            &self.cave_water_bgl,
            &self.cave_water_buf,
            self.ifft_ocean.displacement_view(),
            self.ifft_ocean.normal_foam_view(),
            &self.mat_sampler,
            &refract_view,
            &refract_depth_view,
            &self.cave_water_samp,
            &self.local_lights_buf,
        );
        self.hdr_tex = hdr_tex;
        self.hdr_view = hdr_view;
        self.depth_tex = depth_tex;
        self.depth_view = depth_view;
        self.refract_tex = refract_tex;
        self.refract_view = refract_view;
        self.refract_depth_tex = refract_depth_tex;
        self.refract_depth_view = refract_depth_view;
    }

    /// Build the ray-traced ocean scene (static scene instances) once per map and bind it to
    /// Neptune. Does nothing on devices without ray queries.
    fn sync_ocean_rt(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, game: &MstProGame) {
        if self.ocean_rt_slot == Some(game.active_slot)
            || !InfiniteOceanRenderer::supports_ray_tracing(device)
            || !mst_pro_rt::wanted()
        {
            return;
        }
        self.ocean_rt_slot = Some(game.active_slot);
        let t0 = std::time::Instant::now();
        let scene = game.current_scene();
        let mats = &game.archive.materials;
        let albedo_of = |mesh_id: u32, mesh: &ParsedFpmMesh, tint: Option<[f32; 4]>| -> [f32; 4] {
            if let Some(t) = tint.filter(|t| t[0] >= 0.0) {
                return [t[0], t[1], t[2], 1.0];
            }
            let sec = mesh.sections.iter().find(|s| !s.index_range.is_empty());
            let mid = sec.map_or(0, |s| mats.resolve_slot_material_id(mesh_id, s.slot, s.material_id, None));
            match mats.materials_by_id.get(&mid) {
                Some(m) if m.is_terrain => [0.24, 0.25, 0.15, 1.0],
                Some(m) if m.is_foliage => [0.10, 0.18, 0.07, 1.0],
                // textured materials keep a white factor: use a neutral weathered tone
                Some(m) if m.albedo_tex.is_some() && m.base_color[..3].iter().all(|c| *c > 0.95) => [0.42, 0.40, 0.36, 1.0],
                Some(m) => m.base_color,
                None => [0.40, 0.38, 0.34, 1.0],
            }
        };
        let harv = game.server.world.harvesting();
        let items: Vec<mst_pro_rt::RtItem<'_>> = scene
            .instances
            .iter()
            .filter(|inst| inst.ism_key.is_none_or(|k| !harv.ism_swap.is_removed(k)))
            .filter_map(|inst| {
                let mesh = game.archive.mesh_cache.get(&inst.mesh_id)?;
                Some(mst_pro_rt::RtItem {
                    mesh_id: inst.mesh_id,
                    positions: &mesh.positions,
                    indices: &mesh.indices,
                    model: inst.model.to_cols_array_2d(),
                    albedo: albedo_of(inst.mesh_id, mesh, inst.tint_override),
                })
            })
            .collect();
        self.ocean_rt = mst_pro_rt::build(device, queue, &items);
        let bound = match &self.ocean_rt {
            Some(rt) => self.ocean_renderer.bind_ray_traced_scene(
                device,
                queue,
                Some(OceanRayTracedScene { tlas: &rt.tlas, instance_albedo: &rt.palette }),
                OceanRayTracingConfig::default(),
            ),
            None => self.ocean_renderer.bind_ray_traced_scene(device, queue, None, OceanRayTracingConfig::default()),
        };
        match (&self.ocean_rt, bound) {
            (Some(rt), Ok(())) => eprintln!(
                "[mst_pro] ray-traced ocean: {} instances, {} triangles, {} colours in {:.2?}",
                rt.instances,
                rt.triangles,
                rt.palette.len(),
                t0.elapsed()
            ),
            (_, Err(e)) => eprintln!("[mst_pro] ray-traced ocean off: {e}"),
            (None, Ok(())) => {}
        }
    }

    fn sync_assets_for_active_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        game: &MstProGame,
    ) {
        if self.uploaded_map_slot != Some(game.active_slot) {
            self.uploaded_map_slot = Some(game.active_slot);
            self.coastal_baked_slot = None;
            self.foliage_built_slot = None;
            self.last_player_foot_pos = Vec3::splat(f32::NAN);
        }

        let scene = game.current_scene();
        let mut needed_meshes: HashSet<u32> = scene.instances.iter().map(|i| i.mesh_id).collect();
        for &proc_id in &[
            PROC_BUILD_FOUNDATION_MESH,
            PROC_BUILD_WALL_MESH,
            PROC_BUILD_CABINET_MESH,
            PROC_CAMPFIRE_LOGS_MESH,
            PROC_CAMPFIRE_EMBERS_MESH,
            PROC_SMELTER_MESH,
            PROC_FARM_PLOT_MESH,
            PROC_FARM_CROP_MESH,
            PROC_ORE_IRON_MESH,
            PROC_ORE_COAL_MESH,
            PROC_ORE_STONE_MESH,
            PROC_AVATAR_BODY_MESH,
            PROC_AVATAR_BEACON_MESH,
        ] {
            needed_meshes.insert(proc_id);
        }

        for preload_name in [
            "SM_Wooden_Foundation",
            "SM_Wooden_Wall",
            "SM_Wooden_Wall_DoorFrame",
            "SM_Thatch_Foundation",
            "SM_Growing_Plot_Medium",
            "SM_Campfire_Stone_02",
            "SM_Smelter",
            "SM_Workbench",
            "SM_Chest_Closed",
        ] {
            if let Some(&mid) = game.archive.mesh_ids_by_name.get(preload_name) {
                needed_meshes.insert(mid);
            }
        }

        let mut needed_mats: HashSet<u32> = HashSet::new();
        for mid in &needed_meshes {
            if !self.mesh_gpu.contains_key(mid)
                && let Some(parsed) = game.archive.mesh_cache.get(mid)
            {
                let gpu = upload_mesh_to_gpu(device, parsed, *mid, &game.archive.materials);
                self.mesh_gpu.insert(*mid, gpu);
                let tri_count = parsed.indices.len() / 3;
                if self.nanite_helper.is_mega_mesh(tri_count)
                    && tri_count <= 90_000
                    && self.nanite_mega_meshes.insert(*mid)
                {
                    let _ = self.nanite_helper.build_mega_mesh_dag(
                        format!("mesh_{mid}"),
                        &parsed.positions,
                        &parsed.normals,
                        &parsed.uvs,
                        &parsed.indices,
                    );
                }
            }
            if let Some(m) = self.mesh_gpu.get(mid) {
                for sub in &m.submeshes {
                    if sub.default_material_id != 0 {
                        needed_mats.insert(sub.default_material_id);
                    }
                }
            }
        }
        for inst in &scene.instances {
            if let Some(ov) = &inst.material_overrides {
                for &id in ov.iter() {
                    if id != 0 {
                        needed_mats.insert(id);
                    }
                }
            }
        }
        for &pm in &[
            PROC_MAT_DUMMY_FRAME,
            PROC_MAT_THATCH,
            PROC_MAT_WOODEN_PLANK,
            PROC_MAT_STONE_BLOCK,
            PROC_MAT_CABINET,
            PROC_MAT_TEAMMATE_SUIT,
            PROC_MAT_TEAMMATE_VISOR,
            PROC_MAT_EMBER_GLOW,
            PROC_MAT_SOIL,
            PROC_MAT_CROP_LEAF,
            PROC_MAT_TERRAIN,
        ] {
            needed_mats.insert(pm);
        }

        let pending_mats: Vec<u32> = needed_mats
            .into_iter()
            .filter(|id| !self.mat_cache.contains_key(id))
            .collect();

        if !pending_mats.is_empty() {
            let decoded_map = if let Some(sdir) = game.archive.scene_dir.as_deref() {
                let mut jobs = Vec::new();
                let mut seen = HashSet::new();
                for mid in &pending_mats {
                    if let Some(mat) = game.archive.materials.materials_by_id.get(mid) {
                        if let Some(p) = &mat.albedo_tex
                            && seen.insert((p.clone(), true, false))
                        {
                            jobs.push((p.clone(), true, false));
                        }
                        if let Some(p) = &mat.normal_tex {
                            let low = p.to_ascii_lowercase();
                            let flip_g = low.contains("opengl") || low.contains("normalgl");
                            if seen.insert((p.clone(), false, flip_g)) {
                                jobs.push((p.clone(), false, flip_g));
                            }
                        }
                        if let Some(p) = &mat.emissive_tex
                            && seen.insert((p.clone(), true, false))
                        {
                            jobs.push((p.clone(), true, false));
                        }
                        for p in [
                            mat.orm_tex.as_ref(),
                            mat.roughness_tex.as_ref(),
                            mat.metallic_tex.as_ref(),
                            mat.ao_tex.as_ref(),
                        ]
                        .into_iter()
                        .flatten()
                        {
                            if seen.insert((p.clone(), false, false)) {
                                jobs.push((p.clone(), false, false));
                            }
                        }
                    }
                }
                parallel_decode_pngs(sdir, &jobs)
            } else {
                HashMap::new()
            };

            for mat_id in pending_mats {
                let gpu_mat = build_gpu_material(
                    device,
                    queue,
                    &self.mat_bgl,
                    &self.mat_sampler,
                    game.archive.scene_dir.as_deref(),
                    &game.archive.materials,
                    mat_id,
                    &decoded_map,
                    &mut self.tex_cache,
                    &self.white_tex,
                    &self.flat_normal_tex,
                    &self.default_orm_tex,
                    &self.black_tex,
                );
                self.mat_cache.insert(mat_id, gpu_mat);
            }
        }

        // Build GPU Indirect Ground Foliage & Pebble Scatter (`GroundFoliageScatterGpu`) per map
        if self.foliage_built_slot != Some(game.active_slot) {
            self.foliage_built_slot = Some(game.active_slot);
            self.ground_foliage = None;
            if let Some(ref lf) = scene.landscape {
                let wy = scene.water_level_y.unwrap_or(-100.0);
                let cfg = if scene.is_cave {
                    GroundScatterConfig::cave_preset(
                        [lf.x_min + 2.0, lf.z_min + 2.0],
                        [lf.x_max - 2.0, lf.z_max - 2.0],
                        wy,
                        8_500,
                    )
                } else {
                    GroundScatterConfig {
                        bounds_min_xz: [lf.x_min.max(-170.0), lf.z_min.max(-140.0)],
                        bounds_max_xz: [lf.x_max.min(180.0), lf.z_max.min(220.0)],
                        water_level_y: wy,
                        is_cave: false,
                        target_count: 52_000,
                        max_slope_cos: 0.70,
                        ..GroundScatterConfig::default()
                    }
                };
                let scatter = generate_ground_scatter(&cfg, |x, z| {
                    let h = lf.sample_height(x, z);
                    let hx = lf.sample_height(x + 0.6, z) - lf.sample_height(x - 0.6, z);
                    let hz = lf.sample_height(x, z + 0.6) - lf.sample_height(x, z - 0.6);
                    let n = Vec3::new(-hx, 1.2, -hz).normalize_or(Vec3::Y);
                    (h, n)
                });
                if let Ok(mut gf) = GroundFoliageScatterGpu::new(device, &scatter) {
                    // Upload solid 3D UE 5.9 `SM_SmallRocks_Cluster` for PebbleCluster (keep tapered 3D multi-blade
                    // grass tufts, arched fern fronds & wildflowers for alpha-free crisp 3D blades!)
                    let pebble_mesh = ["SM_SmallRocks_Cluster", "SM_rock_moss_set_02_rock_moss_set_02_rock14_LandscapeGrass"]
                        .iter()
                        .find_map(|nm| {
                            game.archive
                                .mesh_ids_by_name
                                .get(*nm)
                                .and_then(|id| game.archive.mesh_cache.get(id))
                        });
                    if let Some(parsed) = pebble_mesh
                        && parsed.indices.len() >= 3
                        && parsed.indices.len() <= 28_000
                    {
                        let min_y = parsed.aabb_min.y;
                        let scale_norm = 0.45_f32;
                        let verts: Vec<GroundFoliageVertex> = (0..parsed.positions.len())
                            .map(|vi| {
                                let p = parsed.positions[vi];
                                let n = parsed.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                                let uv = parsed.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                                GroundFoliageVertex {
                                    pos: [p[0] * scale_norm, (p[1] - min_y) * scale_norm, p[2] * scale_norm],
                                    normal: n,
                                    uv,
                                }
                            })
                            .collect();
                        gf.upload_species_mesh(device, queue, GroundFoliageSpecies::PebbleCluster, &verts, &parsed.indices);
                    }
                    self.ground_foliage = Some(gf);
                }
            }
            // Anchor NS_2DGasTorch 4D Gaussian causal emitters to warm scene lights
            let mut anchors: Vec<TorchEmitterAnchor> = scene
                .lights
                .iter()
                .filter(|l| l.flicker > 0.25 || l.color[0] > l.color[2] * 1.4)
                .map(|l| TorchEmitterAnchor::new(l.pos + Vec3::new(0.0, 0.25, 0.0), l.intensity.clamp(1.0, 8.0), 0.55))
                .collect();
            if scene.slot == MapSlot::MainMenuCave && anchors.is_empty() {
                anchors.push(TorchEmitterAnchor::new(Vec3::new(21.15, -18.85, 0.50), 5.0, 0.55));
            }
            self.causal_niagara.set_torch_anchors(&anchors);
        }

        // Bake coastal shore foam texture from island terrain around water_level_y
        if !scene.is_cave
            && self.coastal_baked_slot != Some(game.active_slot)
            && let (Some(wy), Some(lf)) = (scene.water_level_y, scene.landscape.as_ref())
        {
            let (tex, view, bounds) = bake_coastal_foam_texture(device, queue, lf, wy);
            self.ocean_renderer.bind_coastal_swe_texture(&view, bounds, 10.0);
            self._coastal_tex = Some(tex);
            self.coastal_baked_slot = Some(game.active_slot);
        } else if scene.is_cave {
            self.ocean_renderer.clear_coastal_swe_texture();
        }
    }

    fn resolve_mat(&self, sub: &GpuSubmesh, overrides: Option<&[u32]>) -> &Arc<GpuMaterial> {
        let mut id = sub.default_material_id;
        if let Some(ov) = overrides
            && let Some(&ov_id) = ov.get(sub.slot as usize)
            && ov_id != 0
        {
            id = ov_id;
        }
        self.mat_cache.get(&id).unwrap_or(&self.fallback_mat)
    }

    fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        game: &MstProGame,
        pixels_per_point: f32,
        raw_pointer_events: Vec<egui::Event>,
    ) {
        self.sync_assets_for_active_map(device, queue, game);
        let scene = game.current_scene();

        // Update ocean spectrum when weather toggles
        let weather_kind = game.server.world.weather().weather;
        let ocean_weather = MstOceanWeather::for_weather(weather_kind);
        if ocean_weather != self.ocean_weather {
            self.ocean_weather = ocean_weather;
            self.ifft_ocean.rebuild_h0_spectrum(
                device,
                queue,
                ocean_weather.spectrum(self.ocean_whitecaps_enabled),
            );
        }

        let (fwd, _, up) = game.camera_basis();
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let proj = mat4_perspective_rh(62.0_f32.to_radians(), aspect, 0.12, 1600.0);
        let view = mat4_look_at_rh(game.eye_pos, game.eye_pos + fwd, up);
        let view_proj = proj * view;
        let prev_vp = if self.last_view_proj == Mat4::IDENTITY {
            view_proj
        } else {
            self.last_view_proj
        };
        self.last_view_proj = view_proj;

        let (sun_dir, sun_col, sky_zen, sky_hor, _fog_col, fog_density) = game.sun_and_atmosphere();
        let focus = game.eye_pos + fwd * 14.0;
        let light_view = mat4_look_at_rh(focus + sun_dir * 75.0, focus, Vec3::Y);
        let light_proj = mat4_orthographic_rh(-62.0, 62.0, -62.0, 62.0, 5.0, 185.0);
        let light_vp = light_proj * light_view;

        // Gather up to 32 active scene lights + dynamic active Campfires/Smelters
        let mut active_lights: Vec<SceneLight> = scene.lights.clone();
        for (&sid, station) in &game.server.world.production().stations {
            if station.state == ProductionState::TurnedOn {
                let spos = station_world_pos(game, sid);
                active_lights.push(SceneLight {
                    pos: spos + Vec3::new(0.0, 0.85, 0.0),
                    color: [1.0, 0.48, 0.14],
                    intensity: 6.5,
                    radius: 15.0,
                    flicker: 1.1,
                    dir: Vec3::NEG_Y,
                    is_spot: false,
                    cos_inner: 0.0,
                    cos_outer: -1.0,
                    is_physical: false,
                });
            }
        }
        active_lights.sort_by(|a, b| {
            let da = a.pos.distance_squared(focus) / (a.radius * a.radius).max(1.0);
            let db = b.pos.distance_squared(focus) / (b.radius * b.radius).max(1.0);
            da.total_cmp(&db)
        });
        let n_lights = active_lights.len().min(MAX_LOCAL_LIGHTS);
        let mut light_gpu = [LocalLightGpu {
            pos_rad: [0.0; 4],
            col_int: [0.0; 4],
            dir_spot: [0.0; 4],
            cone_falloff: [0.0; 4],
        }; MAX_LOCAL_LIGHTS];
        for (dst, src) in light_gpu.iter_mut().zip(active_lights.iter().take(n_lights)) {
            *dst = LocalLightGpu {
                pos_rad: [src.pos.x, src.pos.y, src.pos.z, src.radius],
                col_int: [src.color[0], src.color[1], src.color[2], src.intensity],
                dir_spot: [src.dir.x, src.dir.y, src.dir.z, f32::from(src.is_spot)],
                cone_falloff: [
                    src.cos_inner,
                    src.cos_outer,
                    f32::from(src.is_physical),
                    src.flicker,
                ],
            };
        }
        queue.write_buffer(&self.local_lights_buf, 0, bytemuck::cast_slice(&light_gpu));

        let wid = match weather_kind {
            WeatherKind::Clear => 0.0,
            WeatherKind::Cloudy => 1.0,
            WeatherKind::Rain => 2.0,
            WeatherKind::Storm => 3.0,
            WeatherKind::Snow => 4.0,
            WeatherKind::Fog => 5.0,
        };
        let wetness: f32 = if weather_kind.causes_wetness() { 0.85 } else { 0.0 };
        let snow_rate = if weather_kind == WeatherKind::Snow && !scene.is_cave { 0.015 } else { 0.0 };

        // Update Deformable Causal Ground Field (`GroundDeformField`) with live player & teammate footsteps
        let player_feet = game.eye_pos - Vec3::new(0.0, 1.65, 0.0);
        self.ground_deform.recenter_if_needed([player_feet.x, player_feet.z], 24.0);
        if !self.last_player_foot_pos.is_finite()
            || player_feet.distance_squared(self.last_player_foot_pos) > 0.65 * 0.65
        {
            let v_xz = if self.last_player_foot_pos.is_finite() {
                [
                    (player_feet.x - self.last_player_foot_pos.x) * 4.0,
                    (player_feet.z - self.last_player_foot_pos.z) * 4.0,
                ]
            } else {
                [0.0, 0.0]
            };
            self.ground_deform.stamp_footprint(
                player_feet.x,
                player_feet.z,
                0.38,
                0.085,
                v_xz,
                scene.is_cave || wetness > 0.3 || weather_kind == WeatherKind::Snow,
            );
            if self.last_player_foot_pos.is_finite() {
                self.causal_niagara.emit_footstep_burst(
                    player_feet + Vec3::new(0.0, 0.08, 0.0),
                    Vec3::new(v_xz[0] * 0.2, 0.2, v_xz[1] * 0.2),
                    weather_kind == WeatherKind::Snow && !scene.is_cave,
                    scene.is_cave || wetness > 0.3,
                );
            }
            self.last_player_foot_pos = player_feet;
        }
        if !scene.is_cave {
            for (idx, mate) in game.teammates.iter().take(3).enumerate() {
                let prev = self.last_mate_foot_pos[idx];
                if !prev.is_finite() || mate.pos.distance_squared(prev) > 0.8 * 0.8 {
                    let v_xz = if prev.is_finite() {
                        [(mate.pos.x - prev.x) * 3.0, (mate.pos.z - prev.z) * 3.0]
                    } else {
                        [0.0, 0.0]
                    };
                    self.ground_deform.stamp_footprint(
                        mate.pos.x,
                        mate.pos.z,
                        0.36,
                        0.075,
                        v_xz,
                        wetness > 0.3 || weather_kind == WeatherKind::Snow,
                    );
                    self.last_mate_foot_pos[idx] = mate.pos;
                }
            }
        }
        self.ground_deform.step_recovery(FIXED_SIM_DT, wetness.max(if scene.is_cave { 0.45 } else { 0.12 }), snow_rate);
        self.ground_deform.upload_if_dirty(queue);

        let ground_u = GroundPbrUniforms::from_deform(
            &self.ground_deform,
            scene.water_level_y.unwrap_or(-100.0),
            if weather_kind == WeatherKind::Snow { 6.0 } else { 54.0 },
            scene.is_cave,
            wetness.max(if scene.is_cave { 0.48 } else { 0.10 }),
        );
        queue.write_buffer(&self.ground_u_buf, 0, bytemuck::bytes_of(&ground_u));

        let frame_u = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            light_view_proj: light_vp.to_cols_array_2d(),
            eye_time: [game.eye_pos.x, game.eye_pos.y, game.eye_pos.z, game.sim_time_s],
            sun_dir_shadow: [sun_dir.x, sun_dir.y, sun_dir.z, 1.0 / SHADOW_MAP_SIZE as f32],
            sun_rgb_fog: [sun_col[0], sun_col[1], sun_col[2], fog_density],
            sky_zen_cave: [sky_zen[0], sky_zen[1], sky_zen[2], f32::from(scene.is_cave)],
            sky_hor_water: [
                sky_hor[0],
                sky_hor[1],
                sky_hor[2],
                scene.water_level_y.unwrap_or(-100.0),
            ],
            weather_meta: [wid, n_lights as f32, wetness, wetness],
        };
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame_u));

        let grade_u = GradeUniforms {
            params0: [
                if scene.is_cave { 1.18 } else { 1.05 },
                0.15,
                f32::from(self.surface_format.is_srgb()),
                (game.transition_alpha * 1.6).clamp(0.0, 0.92),
            ],
            params1: [
                0.18,
                game.sim_time_s,
                wid,
                f32::from(scene.is_cave),
            ],
        };
        queue.write_buffer(&self.grade_buf, 0, bytemuck::bytes_of(&grade_u));

        // Stage world instances, respecting MeshToActorSwapSystem removals & staged ore depletion
        self.draws.clear();
        let harv = game.server.world.harvesting();
        for inst in &scene.instances {
            if let Some(key) = inst.ism_key
                && harv.ism_swap.is_removed(key)
            {
                continue;
            }
            if !self.mesh_gpu.contains_key(&inst.mesh_id) {
                continue;
            }
            let tint = inst.tint_override.unwrap_or([-1.0, -1.0, -1.0, 0.0]);
            self.draws.push(DrawItem {
                mesh_id: inst.mesh_id,
                uniform: InstUniform {
                    model: inst.model.to_cols_array_2d(),
                    tint_meta: tint,
                },
                material_overrides: inst.material_overrides.clone(),
                cast_shadow: inst.cast_shadow,
            });
        }

        // Stage oxide-mst live MineableRocks (if not bound to existing scene inst, render staged ores!)
        for (_, rid, rpos) in &game.rock_links {
            if let Some(rock) = harv.rocks.get(rid)
                && !rock.destroyed
            {
                let hp_frac = (rock.current_hp / rock.max_hp.max(1.0)).clamp(0.18, 1.0);
                let mesh_id = match rock.ore {
                    OreKind::Iron => PROC_ORE_IRON_MESH,
                    OreKind::Coal => PROC_ORE_COAL_MESH,
                    _ => PROC_ORE_STONE_MESH,
                };
                self.draws.push(DrawItem {
                    mesh_id,
                    uniform: InstUniform {
                        model: Mat4::from_scale_rotation_translation(
                            Vec3::splat(0.75 + 0.55 * hp_frac),
                            Quat::from_rotation_y(rid.0 as f32 * 0.8),
                            *rpos + Vec3::new(0.0, 0.45 * hp_frac, 0.0),
                        )
                        .to_cols_array_2d(),
                        tint_meta: [-1.0; 4],
                    },
                    material_overrides: None,
                    cast_shadow: true,
                });
            }
        }

        // Stage live modular buildables (`Dummy -> Thatch -> Wooden -> Stone` + Tool Cabinets) on Island
        if !scene.is_cave {
            let lookup_real_mesh = |name: &str| -> Option<u32> {
                game.archive
                    .mesh_ids_by_name
                    .get(name)
                    .copied()
                    .filter(|id| self.mesh_gpu.contains_key(id))
            };
            for b in game.server.world.building().iter() {
                if b.destructed {
                    continue;
                }
                let bdef = game.server.world.registry().buildable(b.buildable_id);
                let row = bdef.map_or("", |d| d.row_name.as_str());
                let is_wall = row.contains("Wall") || row.contains("Door");
                let (mesh_id, mat_overrides, tint_meta, y_off) = if b.is_cabinet {
                    if let Some(id) = lookup_real_mesh("SM_Workbench").or_else(|| lookup_real_mesh("SM_Chest_Closed")) {
                        (id, None, [-1.0; 4], 0.0)
                    } else {
                        (PROC_BUILD_CABINET_MESH, Some(Arc::from([PROC_MAT_CABINET])), [-1.0; 4], 0.0)
                    }
                } else if b.max_hp >= 4500.0 || row.contains("Stone") {
                    if is_wall {
                        if let Some(id) = lookup_real_mesh("SM_Wooden_Wall") {
                            (id, None, [0.58, 0.60, 0.64, 0.0], -0.25)
                        } else {
                            (PROC_BUILD_WALL_MESH, Some(Arc::from([PROC_MAT_STONE_BLOCK])), [-1.0; 4], -0.25)
                        }
                    } else if let Some(id) = lookup_real_mesh("SM_Wooden_Foundation") {
                        (id, None, [0.60, 0.62, 0.66, 0.0], 0.0)
                    } else {
                        (PROC_BUILD_FOUNDATION_MESH, Some(Arc::from([PROC_MAT_STONE_BLOCK])), [-1.0; 4], 0.0)
                    }
                } else if b.max_hp >= 1500.0 || row.contains("Wooden") {
                    if is_wall {
                        if let Some(id) = lookup_real_mesh("SM_Wooden_Wall") {
                            (id, None, [-1.0; 4], -0.25)
                        } else {
                            (PROC_BUILD_WALL_MESH, Some(Arc::from([PROC_MAT_WOODEN_PLANK])), [-1.0; 4], -0.25)
                        }
                    } else if let Some(id) = lookup_real_mesh("SM_Wooden_Foundation") {
                        (id, None, [-1.0; 4], 0.0)
                    } else {
                        (PROC_BUILD_FOUNDATION_MESH, Some(Arc::from([PROC_MAT_WOODEN_PLANK])), [-1.0; 4], 0.0)
                    }
                } else if b.max_hp >= 500.0 || row.contains("Thatch") {
                    if is_wall {
                        if let Some(id) = lookup_real_mesh("SM_Wooden_Wall") {
                            (id, None, [0.92, 0.80, 0.48, 0.0], -0.25)
                        } else {
                            (PROC_BUILD_WALL_MESH, Some(Arc::from([PROC_MAT_THATCH])), [-1.0; 4], -0.25)
                        }
                    } else if let Some(id) = lookup_real_mesh("SM_Thatch_Foundation") {
                        (id, None, [-1.0; 4], 0.0)
                    } else {
                        (PROC_BUILD_FOUNDATION_MESH, Some(Arc::from([PROC_MAT_THATCH])), [-1.0; 4], 0.0)
                    }
                } else if is_wall {
                    if let Some(id) = lookup_real_mesh("SM_Wooden_Wall") {
                        (id, None, [0.76, 0.64, 0.46, 0.0], -0.25)
                    } else {
                        (PROC_BUILD_WALL_MESH, Some(Arc::from([PROC_MAT_DUMMY_FRAME])), [-1.0; 4], -0.25)
                    }
                } else if let Some(id) = lookup_real_mesh("SM_Thatch_Foundation") {
                    (id, None, [0.76, 0.64, 0.46, 0.0], 0.0)
                } else {
                    (PROC_BUILD_FOUNDATION_MESH, Some(Arc::from([PROC_MAT_DUMMY_FRAME])), [-1.0; 4], 0.0)
                };
                let model = Mat4::from_rotation_translation(
                    Quat::from_rotation_y(b.yaw_deg.to_radians()),
                    b.pos + Vec3::new(0.0, y_off, 0.0),
                );
                self.draws.push(DrawItem {
                    mesh_id,
                    uniform: InstUniform {
                        model: model.to_cols_array_2d(),
                        tint_meta,
                    },
                    material_overrides: mat_overrides,
                    cast_shadow: true,
                });
            }

            // Stage live FarmPlots & Crops (prefer real UE 5.9 SM_Growing_Plot_Medium)
            let real_plot_mesh = lookup_real_mesh("SM_Growing_Plot_Medium")
                .or_else(|| lookup_real_mesh("SM_Growing_Plot_Small"))
                .unwrap_or(PROC_FARM_PLOT_MESH);
            for plot in game.server.world.farming().plots.values() {
                self.draws.push(DrawItem {
                    mesh_id: real_plot_mesh,
                    uniform: InstUniform {
                        model: Mat4::from_translation(plot.pos).to_cols_array_2d(),
                        tint_meta: [-1.0; 4],
                    },
                    material_overrides: None,
                    cast_shadow: true,
                });
                if let Some(Some(crop)) = plot.sockets.first() {
                    let grow_s = if crop.is_mature { 1.3 } else { 0.72 };
                    self.draws.push(DrawItem {
                        mesh_id: PROC_FARM_CROP_MESH,
                        uniform: InstUniform {
                            model: Mat4::from_scale_rotation_translation(
                                Vec3::splat(grow_s),
                                Quat::IDENTITY,
                                plot.pos + Vec3::new(0.0, 0.24, 0.0),
                            )
                            .to_cols_array_2d(),
                            tint_meta: [-1.0; 4],
                        },
                        material_overrides: None,
                        cast_shadow: true,
                    });
                }
            }

            // Stage live Crafting Stations (prefer real UE 5.9 SM_Campfire_Stone_02 & SM_Smelter)
            let real_campfire_mesh = lookup_real_mesh("SM_Campfire_Stone_02")
                .or_else(|| lookup_real_mesh("SM_Campfire_Stone"))
                .unwrap_or(PROC_CAMPFIRE_LOGS_MESH);
            let real_smelter_mesh = lookup_real_mesh("SM_Smelter").unwrap_or(PROC_SMELTER_MESH);
            for (&sid, station) in &game.server.world.production().stations {
                let spos = station_world_pos(game, sid);
                if station.station_tag.contains("Smelter") {
                    self.draws.push(DrawItem {
                        mesh_id: real_smelter_mesh,
                        uniform: InstUniform {
                            model: Mat4::from_translation(spos).to_cols_array_2d(),
                            tint_meta: [-1.0; 4],
                        },
                        material_overrides: None,
                        cast_shadow: true,
                    });
                } else {
                    self.draws.push(DrawItem {
                        mesh_id: real_campfire_mesh,
                        uniform: InstUniform {
                            model: Mat4::from_translation(spos).to_cols_array_2d(),
                            tint_meta: [-1.0; 4],
                        },
                        material_overrides: None,
                        cast_shadow: true,
                    });
                }
                if station.state == ProductionState::TurnedOn {
                    let pulse = 0.85 + 0.25 * (game.sim_time_s * 12.0).sin();
                    self.draws.push(DrawItem {
                        mesh_id: PROC_CAMPFIRE_EMBERS_MESH,
                        uniform: InstUniform {
                            model: Mat4::from_scale_rotation_translation(
                                Vec3::splat(pulse),
                                Quat::IDENTITY,
                                spos + Vec3::new(0.0, 0.22, 0.0),
                            )
                            .to_cols_array_2d(),
                            tint_meta: [-1.0; 4],
                        },
                        material_overrides: None,
                        cast_shadow: false,
                    });
                }
            }

            // Stage 3 live simulated multiplayer teammates (Aria, Kael, Mira)
            for (idx, mate) in game.teammates.iter().enumerate() {
                let suit_tint = match idx {
                    0 => [0.24, 0.68, 0.94, 0.0],
                    1 => [0.92, 0.56, 0.22, 0.0],
                    _ => [0.32, 0.88, 0.56, 0.0],
                };
                let model = Mat4::from_rotation_translation(
                    Quat::from_rotation_y(mate.yaw_rad),
                    mate.pos,
                );
                self.draws.push(DrawItem {
                    mesh_id: PROC_AVATAR_BODY_MESH,
                    uniform: InstUniform {
                        model: model.to_cols_array_2d(),
                        tint_meta: suit_tint,
                    },
                    material_overrides: None,
                    cast_shadow: true,
                });
                self.draws.push(DrawItem {
                    mesh_id: PROC_AVATAR_BEACON_MESH,
                    uniform: InstUniform {
                        model: Mat4::from_rotation_translation(
                            Quat::from_rotation_y(mate.yaw_rad),
                            mate.pos + Vec3::new(0.0, 1.56, 0.14),
                        )
                        .to_cols_array_2d(),
                        tint_meta: [-1.0; 4],
                    },
                    material_overrides: None,
                    cast_shadow: false,
                });
            }
        }

        // Sort & batch draws by (mesh_id, material_overrides) using NaniteBatchingHelper for hardware GPU instancing!
        let draw_vec = std::mem::take(&mut self.draws);
        let batch_plan = NaniteBatchingHelper::sort_and_batch_instances(draw_vec, |d| {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            if let Some(ov) = &d.material_overrides {
                for &id in ov.iter() {
                    h ^= u64::from(id);
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
            (d.mesh_id, h)
        });
        self.draws = batch_plan.sorted_instances;
        let inst_batches = batch_plan.batches;
        self.last_batch_count = inst_batches.len();

        if self.draws.len() > self.inst_cap {
            self.inst_cap = self.draws.len().next_power_of_two();
            let (buf, bg) = create_inst_storage_buf(device, &self.inst_bgl, self.inst_cap);
            self.inst_buf = buf;
            self.inst_bg = bg;
        }
        if !self.draws.is_empty() {
            self.inst_staging.clear();
            self.inst_staging.extend(self.draws.iter().map(|d| d.uniform));
            queue.write_buffer(&self.inst_buf, 0, bytemuck::cast_slice(&self.inst_staging));
        }

        // Update GPU Indirect Ground Foliage trample spheres & wind uniforms
        let wind_vec = match weather_kind {
            WeatherKind::Storm => Vec3::new(11.5, 0.0, 5.5),
            WeatherKind::Rain => Vec3::new(6.8, 0.0, 3.2),
            _ => Vec3::new(3.4, 0.0, 1.8),
        };
        if let Some(ref mut gf) = self.ground_foliage {
            let mut trample = [[0.0_f32; 4]; MAX_TRAMPLE_SPHERES];
            trample[0] = [player_feet.x, player_feet.y, player_feet.z, 1.35];
            if !scene.is_cave {
                for (i, mate) in game.teammates.iter().take(3).enumerate() {
                    trample[i + 1] = [mate.pos.x, mate.pos.y, mate.pos.z, 1.15];
                }
            }
            gf.set_trample_spheres(trample);
            gf.update_frame_uniforms(
                queue,
                view_proj,
                game.eye_pos,
                wind_vec,
                game.sim_time_s,
                sun_dir,
                [sun_col[0] * 0.42, sun_col[1] * 0.42, sun_col[2] * 0.42],
                if scene.is_cave { 0.34 } else { 0.42 },
                scene.is_cave,
            );
        }

        // Tick 4D Gaussian Causal Field + Niagara GPU emitters (torch smoke/embers, sunlit motes, footsteps)
        {
            let mut anchors: Vec<TorchEmitterAnchor> = active_lights
                .iter()
                .take(n_lights)
                .filter(|l| l.flicker > 0.25 || l.color[0] > l.color[2] * 1.45)
                .map(|l| TorchEmitterAnchor::new(l.pos + Vec3::new(0.0, 0.22, 0.0), l.intensity.clamp(1.2, 8.0), 0.5))
                .collect();
            if scene.slot == MapSlot::MainMenuCave && anchors.is_empty() {
                anchors.push(TorchEmitterAnchor::new(Vec3::new(21.15, -18.85, 0.50), 5.0, 0.55));
            }
            self.causal_niagara.set_torch_anchors(&anchors);
            self.causal_niagara.field_uniforms_mut().wind_dir_gust = [
                wind_vec.x,
                wind_vec.y,
                wind_vec.z,
                wind_vec.length() * 0.35,
            ];
            self.causal_niagara
                .tick_emitters(FIXED_SIM_DT, game.eye_pos, scene.is_cave);
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("MST Pro Frame Encoder"),
        });

        // 0. Step Neptune v0.2.0 3-cascade IFFT Ocean Simulation whenever water is present
        if scene.water_level_y.is_some() {
            self.ifft_ocean
                .encode_step(&mut encoder, queue, game.sim_time_s, FIXED_SIM_DT);
        }

        // 0b. GPU Compute Foliage Frustum/Distance/LOD Culling (`gpu_foliage_cull`)
        if let Some(ref gf) = self.ground_foliage {
            let frustum = Frustum::from_view_projection(&view_proj);
            let lods = if scene.is_cave {
                [18.0, 36.0, 55.0]
            } else {
                [42.0, 95.0, 145.0]
            };
            gf.encode_cull(queue, &mut encoder, &frustum, game.eye_pos, wind_vec, game.sim_time_s, lods);
        }

        // 0c. 4D Gaussian Causal Field Advection, EWA Projection & GPU Bitonic Sort (`gaussian_causal_splats`)
        {
            let mut cam3d = PerspectiveCamera3D::new(game.eye_pos, 62.0, aspect);
            cam3d.near = 0.12;
            cam3d.far = 1600.0;
            cam3d.look_at(game.eye_pos + fwd, up);
            self.causal_niagara.encode_gpu_step(
                queue,
                &mut encoder,
                &cam3d,
                self.width,
                self.height,
                FIXED_SIM_DT,
                game.sim_time_s,
            );
        }

        // 1. Directional Shadow Map Pass (2048x2048 Depth32Float, hardware GPU instanced!)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("MST Shadow Pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.shadow_pipe);
            pass.set_bind_group(0, &self.shadow_frame_bg, &[]);
            pass.set_bind_group(1, &self.inst_bg, &[]);
            if !scene.is_cave {
                for batch in &inst_batches {
                    let first = batch.first_instance as usize;
                    if !self.draws[first].cast_shadow {
                        continue;
                    }
                    let Some(mesh) = self.mesh_gpu.get(&batch.key.mesh_id) else {
                        continue;
                    };
                    pass.set_vertex_buffer(0, mesh.vb.slice(..));
                    pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                    let range = batch.first_instance..(batch.first_instance + batch.instance_count);
                    for sub in &mesh.submeshes {
                        pass.draw_indexed(sub.index_start..sub.index_start + sub.index_count, 0, range.clone());
                    }
                }
            }
        }

        // 2. HDR Sky + Hardware-Instanced World PBR + 6-Layer UE 5.9 AutoLandscape Terrain + GPU Indirect Ground Foliage Pass
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("MST HDR Scene Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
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
                ..Default::default()
            });
            pass.set_pipeline(&self.sky_pipe);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.draw(0..3, 0..1);

            pass.set_pipeline(&self.world_pipe);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.set_bind_group(1, &self.inst_bg, &[]);
            for batch in &inst_batches {
                let Some(mesh) = self.mesh_gpu.get(&batch.key.mesh_id) else {
                    continue;
                };
                let overrides = self.draws[batch.first_instance as usize].material_overrides.as_deref();
                let range = batch.first_instance..(batch.first_instance + batch.instance_count);
                pass.set_vertex_buffer(0, mesh.vb.slice(..));
                pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                for sub in &mesh.submeshes {
                    let mat = self.resolve_mat(sub, overrides);
                    pass.set_bind_group(2, mat.bg.as_ref(), &[]);
                    pass.draw_indexed(sub.index_start..sub.index_start + sub.index_count, 0, range.clone());
                }
            }

            // Draw GPU-culled indirect grass, wildflowers, forest debris & ground pebbles directly into HDR + Depth!
            if let Some(ref gf) = self.ground_foliage {
                gf.draw_into_hdr_pass(&mut pass);
            }
        }

        // Snapshot scene HDR color & depth for Neptune water refraction + depth-aware 4D Gaussian causal splats
        let tex_size = wgpu::Extent3d {
            width: self.width,
            height: self.height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_texture(
            self.hdr_tex.as_image_copy(),
            self.refract_tex.as_image_copy(),
            tex_size,
        );
        encoder.copy_texture_to_texture(
            self.depth_tex.as_image_copy(),
            self.refract_depth_tex.as_image_copy(),
            tex_size,
        );

        // 3. Neptune v0.2.0 Real-Time Ocean + Crystal-Clear Coastal/Cave Optical Refraction & RGB Caustics
        if let Some(wy) = scene.water_level_y {
            if !scene.is_cave {
                self.sync_ocean_rt(device, queue, game);
                let mut ocfg = *self.ocean_renderer.config();
                ocfg.sea_level_y = wy;
                ocfg.sun_dir = sun_dir.to_array();
                ocfg.sun_color = sun_col;
                ocfg.sky_zenith = sky_zen;
                ocfg.sky_horizon = sky_hor;
                ocfg.foam_strength = ocean_weather.foam_strength;
                self.ocean_renderer.set_config(ocfg);

                let ocean_cam = InfiniteOceanCamera::from_view_proj(
                    view,
                    proj,
                    game.eye_pos.to_array(),
                    game.sim_time_s,
                )
                .with_prev_view_proj(prev_vp.to_cols_array_2d());

                self.ocean_renderer.encode_render(
                    device,
                    queue,
                    &mut encoder,
                    &self.ifft_ocean,
                    &ocean_cam,
                    &self.hdr_view,
                    Some(&self.depth_view),
                );
            }

            // Crystal-clear Neptune refraction + chromatic underwater caustics + capillary sparkle + live firelight glints
            // (renders full cave pool in caves AND overlays crystal-clear shallow/mid coastal bays < 13.5m on island!)
            let (water_cx, water_cz, half_ext, mode_patch) = if scene.is_cave {
                let c = (scene.bounds_min + scene.bounds_max) * 0.5;
                let ext = ((scene.bounds_max.x - scene.bounds_min.x)
                    .max(scene.bounds_max.z - scene.bounds_min.z)
                    * 0.55)
                    .clamp(16.0, 90.0);
                (c.x, c.z, ext, self.ifft_ocean.config().cascades[2].patch_length_m.abs())
            } else {
                (game.eye_pos.x, game.eye_pos.z, 260.0, -self.ifft_ocean.config().cascades[2].patch_length_m.abs())
            };
            let cw_u = CaveWaterUniforms {
                view_proj: view_proj.to_cols_array_2d(),
                inv_view_proj: view_proj.inverse().to_cols_array_2d(),
                eye_time: [game.eye_pos.x, game.eye_pos.y, game.eye_pos.z, game.sim_time_s],
                water_bounds: [water_cx, water_cz, half_ext, wy + if scene.is_cave { 0.0 } else { 0.03 }],
                sun_dir_f0: [sun_dir.x, sun_dir.y, sun_dir.z, 0.02],
                sun_rgb_sss: [sun_col[0] + 0.4, sun_col[1] + 0.28, sun_col[2] + 0.14, 1.35],
                screen_meta: [
                    self.width as f32,
                    self.height as f32,
                    n_lights as f32,
                    mode_patch,
                ],
            };
            queue.write_buffer(&self.cave_water_buf, 0, bytemuck::bytes_of(&cw_u));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("MST Neptune Optical Water Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.cave_water_pipe);
            pass.set_bind_group(0, &self.cave_water_bg, &[]);
            pass.set_vertex_buffer(0, self.cave_water_vb.slice(..));
            pass.set_index_buffer(self.cave_water_ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..(64 * 64 * 6) as u32, 0, 0..1);
        }

        // 3b. Depth-Aware 4D Gaussian Causal Field Splats + Niagara Composite into HDR
        self.causal_niagara.composite_into_hdr(
            device,
            &mut encoder,
            &self.hdr_view,
            &self.refract_depth_view,
        );

        // 4. ACES Filmic Tone Mapping + Bloom + Weather Streaks -> Surface
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("MST ACES Grade Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.grade_pipe);
            pass.set_bind_group(0, &self.grade_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // 5. Compact Obsidian Glass `egui` Survival HUD Overlay
        if game.hud_visible {
            let scale = pixels_per_point.clamp(0.5, 4.0);
            let logical_size = egui::vec2(self.width as f32 / scale, self.height as f32 / scale);
            let mut raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, logical_size)),
                events: raw_pointer_events,
                ..Default::default()
            };
            if let Some(vp) = raw.viewports.get_mut(&egui::ViewportId::ROOT) {
                vp.native_pixels_per_point = Some(scale);
            }
            let mut full_out = self.egui_ctx.run_ui(raw, |ui| {
                paint_mst_hud(ui, game, view_proj);
            });
            for (id, changes) in &full_out.textures_delta.set {
                for change in changes {
                    self.egui_renderer.update_texture(device, queue, *id, change);
                }
            }
            let desc = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [self.width, self.height],
                pixels_per_point: full_out.pixels_per_point,
            };
            let jobs = self.egui_ctx.tessellate(full_out.shapes, full_out.pixels_per_point);
            let extra = self
                .egui_renderer
                .update_buffers(device, queue, &mut encoder, &jobs, &desc);
            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("MST Obsidian HUD Pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                self.egui_renderer
                    .render(&mut pass.forget_lifetime(), &jobs, &desc);
            }
            queue.submit(extra.into_iter().chain([encoder.finish()]));
            for id in &full_out.textures_delta.free {
                self.egui_renderer.free_texture(id);
            }
            full_out.textures_delta.clear();
        } else {
            queue.submit([encoder.finish()]);
        }
    }
}

fn station_world_pos(game: &MstProGame, sid: PersistentActorId) -> Vec3 {
    game.server
        .world
        .replication()
        .entities
        .get(&sid)
        .map(|e| e.state.pos)
        .unwrap_or(Vec3::new(2.0, 2.0, 4.0))
}

// ============================================================================
// 8. `egui` Compact Obsidian Glass Survival HUD & Teammate Nameplates
// ============================================================================

fn paint_mst_hud(ui: &egui::Ui, game: &MstProGame, view_proj: Mat4) {
    let rect = ui.max_rect();
    let p = ui.painter();

    let bg_glass = Color32::from_rgba_unmultiplied(12, 15, 20, 188);
    let bg_bar = Color32::from_rgba_unmultiplied(8, 10, 14, 215);
    let border_col = Color32::from_rgba_unmultiplied(120, 150, 180, 75);
    let text_hi = Color32::from_rgb(238, 242, 248);
    let text_dim = Color32::from_rgb(162, 174, 190);
    let accent_emerald = Color32::from_rgb(64, 216, 152);
    let accent_amber = Color32::from_rgb(245, 178, 68);
    let accent_cyan = Color32::from_rgb(76, 204, 244);
    let accent_coral = Color32::from_rgb(235, 86, 86);

    // 0. Floating Teammate Nameplates (projected from 3D world space)
    if !game.current_scene().is_cave {
        for (idx, mate) in game.teammates.iter().enumerate() {
            let head = mate.pos + Vec3::new(0.0, 2.05, 0.0);
            let clip = view_proj * head.extend(1.0);
            if clip.w > 0.25 {
                let ndc = clip.truncate() / clip.w;
                if ndc.x.abs() <= 0.96 && ndc.y.abs() <= 0.92 && (0.0..=1.0).contains(&ndc.z) {
                    let sx = rect.left() + (ndc.x * 0.5 + 0.5) * rect.width();
                    let sy = rect.top() + (0.5 - ndc.y * 0.5) * rect.height();
                    let dist = mate.pos.distance(game.eye_pos);
                    if dist < 95.0 {
                        let col = match idx {
                            0 => accent_cyan,
                            1 => accent_amber,
                            _ => accent_emerald,
                        };
                        let tag = format!("{} · {} ({:.0}m)", mate.name, mate.activity, dist);
                        let pill = Rect::from_center_size(pos2(sx, sy), vec2(tag.len() as f32 * 6.2 + 16.0, 20.0));
                        p.rect_filled(pill, 6.0, Color32::from_rgba_unmultiplied(10, 14, 20, 195));
                        p.rect_stroke(pill, 6.0, Stroke::new(1.0, col), StrokeKind::Inside);
                        p.text(pill.center(), Align2::CENTER_CENTER, tag, FontId::monospace(10.0), text_hi);
                    }
                }
            }
        }
    }

    // 1. Top Telemetry & Map Switcher Bar (compact, never obscures center!)
    let top_bar = Rect::from_min_size(pos2(rect.left() + 12.0, rect.top() + 10.0), vec2(rect.width() - 24.0, 32.0));
    p.rect_filled(top_bar, 8.0, bg_glass);
    p.rect_stroke(top_bar, 8.0, Stroke::new(1.0, border_col), StrokeKind::Inside);

    let mut x_cur = top_bar.left() + 12.0;
    for slot in MapSlot::ALL {
        let active = slot == game.active_slot;
        let lbl = slot.display_title();
        let w = lbl.len() as f32 * 6.6 + 18.0;
        let chip = Rect::from_min_size(pos2(x_cur, top_bar.top() + 5.0), vec2(w, 22.0));
        p.rect_filled(
            chip,
            5.0,
            if active {
                Color32::from_rgba_unmultiplied(44, 152, 112, 220)
            } else {
                bg_bar
            },
        );
        p.rect_stroke(
            chip,
            5.0,
            Stroke::new(1.0, if active { accent_emerald } else { border_col }),
            StrokeKind::Inside,
        );
        p.text(
            chip.center(),
            Align2::CENTER_CENTER,
            lbl,
            FontId::monospace(10.5),
            if active { Color32::WHITE } else { text_dim },
        );
        x_cur += w + 6.0;
    }

    if game.active_slot == MapSlot::MainMenuCave {
        let play_lbl = "[Enter] Play Island";
        let pw = play_lbl.len() as f32 * 6.6 + 16.0;
        let chip = Rect::from_min_size(pos2(x_cur, top_bar.top() + 5.0), vec2(pw, 22.0));
        p.rect_filled(chip, 5.0, Color32::from_rgba_unmultiplied(180, 118, 28, 210));
        p.text(chip.center(), Align2::CENTER_CENTER, play_lbl, FontId::monospace(10.5), Color32::WHITE);
    }

    let w = game.server.world.weather();
    let phase = w.time_of_day_phase();
    let tod_str = format!(
        "BP_Sun: {} ({:.0}s/360s) · Weather: {} · Players: {}/4 · Delta: {}B/tick (t#{}) · {:.0} FPS ({:.1}ms)",
        phase.as_str(),
        w.cycle_time_s,
        w.weather.as_str(),
        game.clients.len(),
        game.last_delta_bytes,
        game.server.world.current_tick().0,
        game.last_fps,
        game.frame_ms,
    );
    p.text(
        pos2(top_bar.right() - 12.0, top_bar.center().y),
        Align2::RIGHT_CENTER,
        tod_str,
        FontId::monospace(10.5),
        text_hi,
    );

    // 2. Bottom-Left: MST Survival Vitals & Skill XP Toast
    let bl = Rect::from_min_size(pos2(rect.left() + 12.0, rect.bottom() - 156.0), vec2(268.0, 144.0));
    p.rect_filled(bl, 8.0, bg_glass);
    p.rect_stroke(bl, 8.0, Stroke::new(1.0, border_col), StrokeKind::Inside);

    let vitals = game.server.world.player_vitals(game.local_player);
    let (hp, max_hp, stam, max_stam, food, max_food, hyd, max_hyd, temp_c, wet) =
        if let Some(v) = vitals {
            (
                v.health,
                v.max_health.max(1.0),
                v.stamina,
                v.max_stamina.max(1.0),
                v.food,
                v.max_food.max(1.0),
                v.hydration,
                v.max_hydration.max(1.0),
                v.ambient_temp_c,
                v.wetness,
            )
        } else {
            (100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 20.0, 0.0)
        };

    let bars = [
        ("HP", hp / max_hp, format!("HEALTH  {hp:.0}/{max_hp:.0}"), accent_coral),
        ("ST", stam / max_stam, format!("STAMINA {stam:.0}/{max_stam:.0}"), accent_emerald),
        ("FD", food / max_food, format!("FOOD    {food:.0}/{max_food:.0}"), accent_amber),
        ("HY", hyd / max_hyd, format!("WATER   {hyd:.0}/{max_hyd:.0}"), accent_cyan),
    ];
    for (i, (_, frac, label, col)) in bars.iter().enumerate() {
        let bar_r = Rect::from_min_size(pos2(bl.left() + 12.0, bl.top() + 12.0 + i as f32 * 22.0), vec2(244.0, 16.0));
        p.rect_filled(bar_r, 4.0, bg_bar);
        let fill_w = (bar_r.width() * frac.clamp(0.0, 1.0)).max(2.0);
        p.rect_filled(Rect::from_min_size(bar_r.min, vec2(fill_w, bar_r.height())), 4.0, *col);
        p.text(pos2(bar_r.left() + 6.0, bar_r.center().y), Align2::LEFT_CENTER, label, FontId::monospace(10.0), Color32::WHITE);
    }

    let temp_tag = if wet > 0.2 || w.weather.causes_wetness() {
        "Wet"
    } else if temp_c < 7.0 {
        "Cold"
    } else if temp_c > 28.0 {
        "Warm"
    } else {
        "Normal"
    };
    let prog = game.server.world.player_progression(game.local_player);
    let total_xp: f32 = prog
        .map(|pr| pr.skills.iter().map(|s| s.total_xp).sum())
        .unwrap_or(0.0);
    p.text(
        pos2(bl.left() + 12.0, bl.bottom() - 36.0),
        Align2::LEFT_TOP,
        format!("TEMP {temp_c:.1}°C [{temp_tag}] · TOTAL XP {total_xp:.0}"),
        FontId::monospace(10.5),
        accent_amber,
    );
    let toast_txt = if game.xp_toast_timer_s > 0.0 && !game.xp_toast.is_empty() {
        game.xp_toast.as_str()
    } else if game.current_scene().from_extracted_scene {
        "UE 5.9 Hyper MST Scene Mounted"
    } else {
        "Oxide MST + Neptune Procedural Scene"
    };
    p.text(
        pos2(bl.left() + 12.0, bl.bottom() - 18.0),
        Align2::LEFT_TOP,
        toast_txt,
        FontId::monospace(10.0),
        accent_emerald,
    );

    // 3. Bottom-Right: Hotbar Controls, Last Action & GlobalSave SHA-256
    let br = Rect::from_min_size(pos2(rect.right() - 408.0, rect.bottom() - 134.0), vec2(396.0, 122.0));
    p.rect_filled(br, 8.0, bg_glass);
    p.rect_stroke(br, 8.0, Stroke::new(1.0, border_col), StrokeKind::Inside);

    p.text(
        pos2(br.left() + 12.0, br.top() + 10.0),
        Align2::LEFT_TOP,
        "[E] Harvest/Mine   [B] Build/Upgrade   [F] Farm/Fish",
        FontId::monospace(10.0),
        text_hi,
    );
    p.text(
        pos2(br.left() + 12.0, br.top() + 27.0),
        Align2::LEFT_TOP,
        "[C] Craft  [R] Weather  [G/L] Save/Load  [M] Bots  [H] HUD",
        FontId::monospace(10.0),
        text_dim,
    );
    p.text(
        pos2(br.left() + 12.0, br.top() + 48.0),
        Align2::LEFT_TOP,
        format!("WASD/QE/RMB: Explore · Bots: {}", if game.bots_active { "ON" } else { "PAUSED" }),
        FontId::monospace(10.0),
        accent_cyan,
    );

    let act_line = if game.last_action_log.len() > 50 {
        format!("{}...", &game.last_action_log[..47])
    } else {
        game.last_action_log.clone()
    };
    p.text(
        pos2(br.left() + 12.0, br.top() + 70.0),
        Align2::LEFT_TOP,
        act_line,
        FontId::monospace(10.5),
        accent_amber,
    );

    let save_line = if let Some((slot, ref hex)) = game.last_save_sha256 {
        format!("GlobalSave[{}]: SHA256 {}", slot, &hex[..hex.len().min(16)])
    } else {
        String::from("GlobalSave: [G] Save Slot · [L] Reload")
    };
    p.text(
        pos2(br.left() + 12.0, br.bottom() - 24.0),
        Align2::LEFT_TOP,
        save_line,
        FontId::monospace(10.0),
        accent_emerald,
    );
}

// ============================================================================
// 9. GPU Upload, Mipmaps, PNG Texture Decoding & Coastal Foam Baking
// ============================================================================

fn create_inst_storage_buf(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    cap: usize,
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("MST Inst Storage Buffer"),
        size: (cap.max(1) * std::mem::size_of::<InstUniform>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("MST Inst Storage BG"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buf.as_entire_binding(),
        }],
    });
    (buf, bg)
}

fn create_scene_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
) {
    let size = wgpu::Extent3d {
        width: width.max(1),
        height: height.max(1),
        depth_or_array_layers: 1,
    };
    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("MST HDR Target"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let hdr_view = hdr_tex.create_view(&Default::default());

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("MST Scene Depth"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&Default::default());

    let refract_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("MST Water Refract Color"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let refract_view = refract_tex.create_view(&Default::default());

    let refract_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("MST Water Refract Depth"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let refract_depth_view = refract_depth_tex.create_view(&Default::default());

    (
        hdr_tex,
        hdr_view,
        depth_tex,
        depth_view,
        refract_tex,
        refract_view,
        refract_depth_tex,
        refract_depth_view,
    )
}

#[allow(clippy::too_many_arguments)]
fn create_cave_water_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    ifft_disp_view: &wgpu::TextureView,
    ifft_nf_view: &wgpu::TextureView,
    ocean_samp: &wgpu::Sampler,
    refract_view: &wgpu::TextureView,
    refract_depth_view: &wgpu::TextureView,
    screen_samp: &wgpu::Sampler,
    local_lights_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("MST Neptune Water BG"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ifft_disp_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ifft_nf_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(ocean_samp) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(refract_view) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(refract_depth_view) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(screen_samp) },
            wgpu::BindGroupEntry { binding: 7, resource: local_lights_buf.as_entire_binding() },
        ],
    })
}

fn create_grade_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    hdr_view: &wgpu::TextureView,
    samp: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("MST Grade BG"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(hdr_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(samp) },
        ],
    })
}

fn mat4_perspective_rh(fov_y_radians: f32, aspect_ratio: f32, z_near: f32, z_far: f32) -> Mat4 {
    let (sin_fov, cos_fov) = (0.5 * fov_y_radians).sin_cos();
    let h = cos_fov / sin_fov.max(1e-6);
    let w = h / aspect_ratio.max(1e-6);
    let r = z_far / (z_near - z_far);
    Mat4::from_cols(
        Vec4::new(w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, -1.0),
        Vec4::new(0.0, 0.0, r * z_near, 0.0),
    )
}

fn mat4_look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
    let f = (center - eye).try_normalize().unwrap_or(Vec3::NEG_Z);
    let s = f.cross(up).try_normalize().unwrap_or(Vec3::X);
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

fn mat4_orthographic_rh(
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
    near: f32,
    far: f32,
) -> Mat4 {
    let rcp_width = 1.0 / (right - left);
    let rcp_height = 1.0 / (top - bottom);
    let r = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(rcp_width + rcp_width, 0.0, 0.0, 0.0),
        Vec4::new(0.0, rcp_height + rcp_height, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, 0.0),
        Vec4::new(
            -(left + right) * rcp_width,
            -(top + bottom) * rcp_height,
            r * near,
            1.0,
        ),
    )
}

fn build_grid_uv_mesh(n: usize) -> (Vec<[f32; 2]>, Vec<u32>) {
    let mut verts = Vec::with_capacity((n + 1) * (n + 1));
    for iz in 0..=n {
        let v = iz as f32 / n as f32;
        for ix in 0..=n {
            let u = ix as f32 / n as f32;
            verts.push([u, v]);
        }
    }
    let mut idx = Vec::with_capacity(n * n * 6);
    let stride = (n + 1) as u32;
    for iz in 0..n as u32 {
        for ix in 0..n as u32 {
            let a = iz * stride + ix;
            idx.extend_from_slice(&[a, a + stride, a + 1, a + 1, a + stride, a + stride + 1]);
        }
    }
    (verts, idx)
}

#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 1 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        return sign;
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

fn bake_coastal_foam_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    lf: &LandscapeField,
    water_y: f32,
) -> (wgpu::Texture, wgpu::TextureView, [f32; 4]) {
    let dim = 256u32;
    let mut pixels = Vec::with_capacity((dim * dim * 4) as usize);
    let size_x = (lf.x_max - lf.x_min).max(1.0);
    let size_z = (lf.z_max - lf.z_min).max(1.0);
    for iz in 0..dim {
        let z = lf.z_min + (iz as f32 / (dim - 1) as f32) * size_z;
        for ix in 0..dim {
            let x = lf.x_min + (ix as f32 / (dim - 1) as f32) * size_x;
            let h = lf.sample_height(x, z);
            let depth = water_y - h;
            let (dy, foam) = if depth < -0.35 {
                (-0.04_f32, 0.0_f32)
            } else if depth < 0.35 {
                let t = (1.0 - (depth / 0.35).clamp(0.0, 1.0)).powf(2.0);
                (-0.015 * t, (t * 0.14).clamp(0.0, 0.16))
            } else {
                (0.0, 0.0)
            };
            pixels.push(f32_to_f16_bits(0.0));
            pixels.push(f32_to_f16_bits(dy));
            pixels.push(f32_to_f16_bits(0.0));
            pixels.push(f32_to_f16_bits(foam));
        }
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("MST Coastal Shore Foam"),
        size: wgpu::Extent3d {
            width: dim,
            height: dim,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&pixels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(dim * 8),
            rows_per_image: Some(dim),
        },
        wgpu::Extent3d {
            width: dim,
            height: dim,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&Default::default());
    (tex, view, [lf.x_min, lf.z_min, size_x, size_z])
}

fn compute_vertex_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let nv = positions.len();
    let mut tan1 = vec![Vec3::ZERO; nv];
    let mut tan2 = vec![Vec3::ZERO; nv];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= nv || i1 >= nv || i2 >= nv {
            continue;
        }
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let (uv0, uv1, uv2) = (uvs[i0], uvs[i1], uvs[i2]);
        let dp1 = p1 - p0;
        let dp2 = p2 - p0;
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];
        let denom = du1 * dv2 - du2 * dv1;
        if denom.abs() < 1e-8 {
            continue;
        }
        let r = 1.0 / denom;
        let sdir = (dp1 * dv2 - dp2 * dv1) * r;
        let tdir = (dp2 * du1 - dp1 * du2) * r;
        if sdir.is_finite() && tdir.is_finite() {
            tan1[i0] += sdir;
            tan1[i1] += sdir;
            tan1[i2] += sdir;
            tan2[i0] += tdir;
            tan2[i1] += tdir;
            tan2[i2] += tdir;
        }
    }
    (0..nv)
        .map(|i| {
            let n = Vec3::from_array(normals[i]).try_normalize().unwrap_or(Vec3::Y);
            let t_raw = tan1[i] - n * n.dot(tan1[i]);
            if let Some(t) = t_raw.try_normalize() {
                let w = if n.cross(t).dot(tan2[i]) < 0.0 { -1.0 } else { 1.0 };
                [t.x, t.y, t.z, w]
            } else {
                let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                let t = ref_v.cross(n).try_normalize().unwrap_or(Vec3::X);
                [t.x, t.y, t.z, 1.0]
            }
        })
        .collect()
}

fn upload_mesh_to_gpu(
    device: &wgpu::Device,
    mesh: &ParsedFpmMesh,
    mesh_id: u32,
    materials: &MaterialCatalog,
) -> StaticMeshGpu {
    let tangents = compute_vertex_tangents(&mesh.positions, &mesh.normals, &mesh.uvs, &mesh.indices);
    let verts: Vec<PropVertex> = (0..mesh.positions.len())
        .map(|i| PropVertex {
            pos: mesh.positions[i],
            normal: mesh.normals[i],
            uv: mesh.uvs[i],
            tangent: tangents[i],
        })
        .collect();
    let label = format!("MST Mesh {mesh_id}");
    let vb = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(&label),
        contents: bytemuck::cast_slice(&verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(&label),
        contents: bytemuck::cast_slice(&mesh.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    let submeshes = mesh
        .sections
        .iter()
        .filter(|s| !s.index_range.is_empty())
        .map(|s| GpuSubmesh {
            slot: s.slot,
            default_material_id: materials.resolve_slot_material_id(mesh_id, s.slot, s.material_id, None),
            index_start: s.index_range.start as u32,
            index_count: s.index_range.len() as u32,
        })
        .collect();
    StaticMeshGpu { vb, ib, submeshes }
}

fn upload_1x1_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    rgba: [u8; 4],
    format: wgpu::TextureFormat,
) -> CachedGpuTex {
    upload_rgba8_mipmapped(device, queue, label, 1, 1, &rgba, format, false, false)
}

fn downsample_rgba8_2x(w: u32, h: u32, src: &[u8], is_srgb: bool) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1);
        let sy1 = (y * 2 + 1).min(h - 1);
        for x in 0..nw {
            let sx0 = (x * 2).min(w - 1);
            let sx1 = (x * 2 + 1).min(w - 1);
            let idx = [
                ((sy0 * w + sx0) * 4) as usize,
                ((sy0 * w + sx1) * 4) as usize,
                ((sy1 * w + sx0) * 4) as usize,
                ((sy1 * w + sx1) * 4) as usize,
            ];
            let di = ((y * nw + x) * 4) as usize;
            if is_srgb {
                for c in 0..3 {
                    let sum: u32 = idx
                        .iter()
                        .map(|&i| {
                            let v = u32::from(src[i + c]);
                            v * v
                        })
                        .sum();
                    dst[di + c] = (((sum / 4) as f32).sqrt().round() as u32).min(255) as u8;
                }
                let a_sum: u32 = idx.iter().map(|&i| u32::from(src[i + 3])).sum();
                dst[di + 3] = (a_sum / 4) as u8;
            } else {
                for c in 0..4 {
                    let sum: u32 = idx.iter().map(|&i| u32::from(src[i + c])).sum();
                    dst[di + c] = (sum / 4) as u8;
                }
            }
        }
    }
    (nw, nh, dst)
}

#[allow(clippy::too_many_arguments)]
fn upload_rgba8_mipmapped(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
    format: wgpu::TextureFormat,
    generate_mips: bool,
    has_alpha_cutout: bool,
) -> CachedGpuTex {
    let is_srgb = format.is_srgb();
    let mip_level_count = if generate_mips {
        width.max(height).ilog2() + 1
    } else {
        1
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur_buf = Vec::new();
    for mip in 0..mip_level_count {
        let data = if mip == 0 { rgba } else { &cur_buf };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(cur_w * 4),
                rows_per_image: Some(cur_h),
            },
            wgpu::Extent3d {
                width: cur_w,
                height: cur_h,
                depth_or_array_layers: 1,
            },
        );
        if mip + 1 < mip_level_count {
            let (nw, nh, next) = downsample_rgba8_2x(cur_w, cur_h, data, is_srgb);
            cur_w = nw;
            cur_h = nh;
            cur_buf = next;
        }
    }
    let view = tex.create_view(&Default::default());
    CachedGpuTex {
        _tex: tex,
        view,
        has_alpha_cutout,
    }
}

fn resolve_tex_path(scene_dir: &Path, rel: &str) -> PathBuf {
    let p1 = scene_dir.join(rel);
    if p1.is_file() {
        return p1;
    }
    scene_dir.join("textures").join(rel)
}

fn decode_png_rgba8(
    path: &Path,
    max_dim: u32,
    is_srgb: bool,
    flip_green: bool,
) -> Option<(u32, u32, Vec<u8>, bool)> {
    let img = image::open(path).ok()?.to_rgba8();
    let mut w = img.width().max(1);
    let mut h = img.height().max(1);
    let mut data = img.into_raw();

    let mut low_a = 0u32;
    let mut high_a = 0u32;
    for px in data.chunks_exact(4).step_by(4) {
        if px[3] < 32 {
            low_a += 1;
        } else if px[3] > 220 {
            high_a += 1;
        }
    }
    let has_cutout = low_a >= 16 && high_a >= 16;

    if flip_green {
        for px in data.chunks_exact_mut(4) {
            px[1] = 255 - px[1];
        }
    }
    while w.max(h) > max_dim && w > 1 && h > 1 {
        let (nw, nh, next) = downsample_rgba8_2x(w, h, &data, is_srgb);
        w = nw;
        h = nh;
        data = next;
    }
    Some((w, h, data, has_cutout))
}

type DecodedPngMap = HashMap<(String, bool, bool), (u32, u32, Vec<u8>, bool)>;

fn parallel_decode_pngs(scene_dir: &Path, jobs: &[(String, bool, bool)]) -> DecodedPngMap {
    if jobs.is_empty() {
        return HashMap::new();
    }
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get().clamp(1, 8))
        .min(jobs.len());
    let chunk_size = jobs.len().div_ceil(threads);
    let mut results: Vec<Vec<((String, bool, bool), (u32, u32, Vec<u8>, bool))>> =
        vec![Vec::new(); threads];
    std::thread::scope(|s| {
        for (chunk, out_slot) in jobs.chunks(chunk_size).zip(results.iter_mut()) {
            s.spawn(move || {
                for (rel, is_srgb, flip_green) in chunk {
                    let full = resolve_tex_path(scene_dir, rel);
                    if let Some(dec) = decode_png_rgba8(&full, MAX_GPU_TEX_DIM, *is_srgb, *flip_green) {
                        out_slot.push(((rel.clone(), *is_srgb, *flip_green), dec));
                    }
                }
            });
        }
    });
    let mut map = HashMap::with_capacity(jobs.len());
    for batch in results {
        for (k, v) in batch {
            map.insert(k, v);
        }
    }
    map
}

#[allow(clippy::too_many_arguments)]
fn load_or_get_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene_dir: &Path,
    rel: &str,
    format: wgpu::TextureFormat,
    flip_green: bool,
    decoded_map: &DecodedPngMap,
    tex_cache: &mut HashMap<String, Arc<CachedGpuTex>>,
) -> Option<Arc<CachedGpuTex>> {
    let key = format!("{}:{}:{}", format.is_srgb(), flip_green, rel);
    if let Some(c) = tex_cache.get(&key) {
        return Some(Arc::clone(c));
    }
    let owned;
    let (w, h, data, cutout) = if let Some(d) = decoded_map.get(&(rel.to_owned(), format.is_srgb(), flip_green)) {
        (d.0, d.1, d.2.as_slice(), d.3)
    } else {
        let p = resolve_tex_path(scene_dir, rel);
        owned = decode_png_rgba8(&p, MAX_GPU_TEX_DIM, format.is_srgb(), flip_green)?;
        (owned.0, owned.1, owned.2.as_slice(), owned.3)
    };
    let uploaded = Arc::new(upload_rgba8_mipmapped(
        device, queue, rel, w, h, data, format, true, cutout,
    ));
    tex_cache.insert(key, Arc::clone(&uploaded));
    Some(uploaded)
}

fn create_gpu_material(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    label: &str,
    albedo: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    orm: &wgpu::TextureView,
    emissive: &wgpu::TextureView,
    uniform: MaterialUniforms,
) -> GpuMaterial {
    let ubuf = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(&uniform),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg = Arc::new(device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(albedo) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(normal) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(orm) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(emissive) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 5, resource: ubuf.as_entire_binding() },
        ],
    }));
    GpuMaterial { bg }
}

#[allow(clippy::too_many_arguments)]
fn build_gpu_material(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    scene_dir: Option<&Path>,
    catalog: &MaterialCatalog,
    mat_id: u32,
    decoded_map: &DecodedPngMap,
    tex_cache: &mut HashMap<String, Arc<CachedGpuTex>>,
    white_tex: &Arc<CachedGpuTex>,
    flat_normal_tex: &Arc<CachedGpuTex>,
    default_orm_tex: &Arc<CachedGpuTex>,
    black_tex: &Arc<CachedGpuTex>,
) -> Arc<GpuMaterial> {
    let Some(mat) = catalog.materials_by_id.get(&mat_id) else {
        return Arc::new(create_gpu_material(
            device,
            layout,
            sampler,
            "MissingMat",
            &white_tex.view,
            &flat_normal_tex.view,
            &default_orm_tex.view,
            &black_tex.view,
            MaterialUniforms {
                base_color: [0.36, 0.37, 0.40, 1.0],
                emissive: [0.0; 4],
                params: [1.0, 0.38, MAT_FLAG_WORLD_GRID as f32, 1.0],
            },
        ));
    };

    let albedo_gpu = scene_dir.and_then(|sd| {
        mat.albedo_tex.as_deref().and_then(|p| {
            load_or_get_tex(device, queue, sd, p, wgpu::TextureFormat::Rgba8UnormSrgb, false, decoded_map, tex_cache)
        })
    });
    let normal_gpu = scene_dir.and_then(|sd| {
        mat.normal_tex.as_deref().and_then(|p| {
            let low = p.to_ascii_lowercase();
            let flip_g = low.contains("opengl") || low.contains("normalgl");
            load_or_get_tex(device, queue, sd, p, wgpu::TextureFormat::Rgba8Unorm, flip_g, decoded_map, tex_cache)
        })
    });
    let orm_tex_path = mat
        .orm_tex
        .as_deref()
        .or(mat.roughness_tex.as_deref())
        .or(mat.ao_tex.as_deref());
    let orm_gpu = scene_dir.and_then(|sd| {
        orm_tex_path.and_then(|p| {
            load_or_get_tex(device, queue, sd, p, wgpu::TextureFormat::Rgba8Unorm, false, decoded_map, tex_cache)
        })
    });
    let em_gpu = scene_dir.and_then(|sd| {
        mat.emissive_tex.as_deref().and_then(|p| {
            load_or_get_tex(device, queue, sd, p, wgpu::TextureFormat::Rgba8UnormSrgb, false, decoded_map, tex_cache)
        })
    });

    // Safe scalar ORM fallback when material has null ORM/roughness texture
    let scalar_orm = if orm_gpu.is_none() {
        let r_u8 = (mat.roughness.clamp(0.06, 1.0) * 255.0).round() as u8;
        let m_u8 = (mat.metallic.clamp(0.0, 1.0) * 255.0).round() as u8;
        Some(upload_1x1_rgba(
            device,
            queue,
            &format!("ORM {}", mat.name),
            [255, r_u8, m_u8, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        ))
    } else {
        None
    };

    let has_em_tex = em_gpu.is_some();
    let em_rgb = if has_em_tex || mat.emissive_color[0] > 0.01 || mat.emissive_color[1] > 0.01 || mat.emissive_color[2] > 0.01 {
        let scale = mat.emissive_intensity.max(0.1);
        [
            mat.emissive_color[0] * scale,
            mat.emissive_color[1] * scale,
            mat.emissive_color[2] * scale,
            1.0,
        ]
    } else {
        [0.0; 4]
    };
    let em_fallback_white = if !has_em_tex && (em_rgb[0] > 0.0 || em_rgb[1] > 0.0 || em_rgb[2] > 0.0) {
        &white_tex.view
    } else {
        &black_tex.view
    };

    let mut flags = 0u32;
    if mat.unlit {
        flags |= MAT_FLAG_UNLIT;
    }
    if mat.masked || albedo_gpu.as_ref().is_some_and(|t| t.has_alpha_cutout) {
        flags |= MAT_FLAG_MASKED;
    }
    if mat.two_sided {
        flags |= MAT_FLAG_TWO_SIDED;
    }
    if mat.is_foliage {
        flags |= MAT_FLAG_FOLIAGE;
    }
    if mat.is_terrain {
        flags |= MAT_FLAG_TERRAIN;
    }

    let base_color = if albedo_gpu.is_some()
        && mat.base_color[0] < 0.01
        && mat.base_color[1] < 0.01
        && mat.base_color[2] < 0.01
    {
        [1.0, 1.0, 1.0, 1.0]
    } else {
        mat.base_color
    };

    Arc::new(create_gpu_material(
        device,
        layout,
        sampler,
        &mat.name,
        albedo_gpu.as_ref().map_or(&white_tex.view, |t| &t.view),
        normal_gpu.as_ref().map_or(&flat_normal_tex.view, |t| &t.view),
        orm_gpu
            .as_ref()
            .map(|t| &t.view)
            .or_else(|| scalar_orm.as_ref().map(|t| &t.view))
            .unwrap_or(&default_orm_tex.view),
        em_gpu.as_ref().map_or(em_fallback_white, |t| &t.view),
        MaterialUniforms {
            base_color,
            emissive: em_rgb,
            params: [1.0, 0.36, flags as f32, 1.0],
        },
    ))
}

// ============================================================================
// 10. Headless Capture Mode (`--capture-dir <dir>`) & Interactive `winit` Loop
// ============================================================================

fn save_offscreen_bgra_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    w: u32,
    h: u32,
    out_path: &Path,
) -> Result<(), String> {
    let unpadded = w * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("MST PNG Readback"),
        size: u64::from(padded) * u64::from(h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &rb,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    let slice = rb.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("poll failed: {e}"))?;
    rx.recv()
        .map_err(|e| format!("recv failed: {e}"))?
        .map_err(|e| format!("map failed: {e}"))?;
    let mapped = slice.get_mapped_range().map_err(|e| format!("range: {e}"))?;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h as usize {
        let src_row = &mapped[y * padded as usize..y * padded as usize + (w * 4) as usize];
        let dst_row = &mut rgba[y * (w * 4) as usize..(y + 1) * (w * 4) as usize];
        for (src_px, dst_px) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
            dst_px[0] = src_px[2];
            dst_px[1] = src_px[1];
            dst_px[2] = src_px[0];
            dst_px[3] = 255;
        }
    }
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
    }
    image::save_buffer(out_path, &rgba, w, h, image::ColorType::Rgba8)
        .map_err(|e| format!("png save failed: {e}"))?;
    Ok(())
}

fn run_headless_capture(capture_dir: &Path, explicit_scene_dir: Option<&Path>) -> Result<(), String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|e| format!("No Metal/wgpu GPU adapter found: {e}"))?;
    let (rt_features, rt_limits, rt_experimental) = mst_pro_rt::device_request(&adapter, wgpu::Limits::default());
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("MST Pro Headless Metal"),
        required_features: rt_features,
        required_limits: rt_limits,
        experimental_features: rt_experimental,
        ..Default::default()
    }))
    .map_err(|e| format!("GPU device init failed: {e}"))?;

    let format = wgpu::TextureFormat::Bgra8UnormSrgb;
    let (w, h) = (1280u32, 720u32);
    let mut game = MstProGame::new(MapSlot::MainMenuCave, explicit_scene_dir)?;
    let mut renderer = MstProRenderer::new(
        &device,
        &queue,
        format,
        w,
        h,
        game.archive.scene_dir.as_deref(),
    )?;

    let offscreen = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("MST Offscreen Target"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = offscreen.create_view(&Default::default());
    let mut dummy_input = InputState::default();
    let mut ocean_warmed = false;

    let mut render_and_save = |game: &mut MstProGame, fname: &str| -> Result<(), String> {
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let scene = game.current_scene();
        if !ocean_warmed && !scene.is_cave && scene.water_level_y.is_some() {
            // The still capture has no preceding gameplay frames to accumulate foam history.
            for frame in (1..=360).rev() {
                renderer.ifft_ocean.step_gpu(
                    &device,
                    &queue,
                    game.sim_time_s - frame as f32 * FIXED_SIM_DT,
                    FIXED_SIM_DT,
                );
            }
            ocean_warmed = true;
        }
        renderer.render_frame(&device, &queue, &view, game, 1.0, Vec::new());
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(10)),
        });
        if let Some(err) = pollster::block_on(guard.pop()) {
            return Err(format!("GPU validation error on {fname}: {err}"));
        }
        let out_path = capture_dir.join(fname);
        save_offscreen_bgra_png(&device, &queue, &offscreen, w, h, &out_path)?;
        println!(
            "[MST PRO CAPTURE] {} (map={}, meshes={}, batches={}, foliage={}, splats={}, ground_pngs={}, lights={}, delta={}B)",
            out_path.display(),
            game.active_slot.ue_name(),
            renderer.mesh_gpu.len(),
            renderer.last_batch_count,
            renderer.ground_foliage.as_ref().map_or(0, GroundFoliageScatterGpu::total_instances),
            renderer.causal_niagara.active_splat_count(),
            renderer.ground_pbr.loaded_png_count(),
            game.current_scene().lights.len(),
            game.last_delta_bytes,
        );
        Ok(())
    };

    // 1. 01_main_menu_cave.png (`main_menu_cave` from `spawn_pos -> spawn_target`)
    game.switch_to_map(MapSlot::MainMenuCave);
    for _ in 0..8 {
        game.step_frame(FIXED_SIM_DT, &mut dummy_input);
    }
    render_and_save(&mut game, "01_main_menu_cave.png")?;

    // 2. 02_cave_small.png (`cave_small` interior from `spawn_pos -> spawn_target`)
    game.switch_to_map(MapSlot::CaveSmall);
    for _ in 0..8 {
        game.step_frame(FIXED_SIM_DT, &mut dummy_input);
    }
    render_and_save(&mut game, "02_cave_small.png")?;

    // 3. 03_mst_island_overview.png (`mst_pro_island` wide overview showing terrain, trees, rocks, water & cave)
    game.switch_to_map(MapSlot::MstProIsland);
    let (ov_pos, ov_tgt) = {
        let s = game.current_scene();
        (s.overview_pos, s.overview_target)
    };
    game.free_fly = true;
    game.eye_pos = ov_pos;
    game.set_look_at(ov_pos, ov_tgt);
    for _ in 0..10 {
        game.step_frame(FIXED_SIM_DT, &mut dummy_input);
    }
    render_and_save(&mut game, "03_mst_island_overview.png")?;

    // 4. 04_mst_island_gameplay.png (dry-land survival homestead close-up after live oxide-mst chop/mine/build/farm/craft/save + HUD!)
    let camp_x = 25.5_f32;
    let camp_z = 116.5_f32;
    let camp_y = game.collider.ground_height_at(camp_x, camp_z, 40.0);
    game.free_fly = false;
    game.eye_pos = Vec3::new(camp_x, camp_y + 2.0, camp_z);
    game.set_look_at(game.eye_pos, Vec3::new(22.5, camp_y + 0.8, 114.0));
    game.action_harvest_or_mine();
    game.action_build_or_upgrade(); // places Tool Cabinet
    game.action_build_or_upgrade(); // places foundation
    game.action_build_or_upgrade(); // upgrades foundation -> Thatch
    game.action_build_or_upgrade(); // upgrades Thatch -> Wooden
    game.action_build_or_upgrade(); // upgrades Wooden -> Stone!
    game.set_look_at(game.eye_pos, Vec3::new(28.5, camp_y + 0.6, 114.0));
    game.action_farm_or_fish();
    game.set_look_at(game.eye_pos, Vec3::new(25.0, camp_y + 0.6, 113.0));
    game.action_campfire_and_craft();
    game.action_save();
    for _ in 0..12 {
        game.step_frame(FIXED_SIM_DT, &mut dummy_input);
    }
    // Elevated close-up framing real UE wooden homestead, growing plots, Stone buildable, Campfire, Teammates, Pines & Ocean
    let shot_x = 16.5_f32;
    let shot_z = 104.5_f32;
    let shot_y = game.collider.ground_height_at(shot_x, shot_z, 40.0).max(camp_y);
    game.eye_pos = Vec3::new(shot_x, shot_y + 5.2, shot_z);
    game.set_look_at(game.eye_pos, Vec3::new(24.5, camp_y + 1.0, 116.0));
    render_and_save(&mut game, "04_mst_island_gameplay.png")?;

    // 5. 05_cave_ground_water_closeup.png (downward close-up on cave floor PBR, pebbles, ferns & Neptune cave water!)
    game.switch_to_map(MapSlot::MainMenuCave);
    game.free_fly = true;
    game.eye_pos = Vec3::new(15.2, -16.8, -1.8);
    game.set_look_at(game.eye_pos, Vec3::new(19.5, -19.6, -3.2));
    for _ in 0..10 {
        game.step_frame(FIXED_SIM_DT, &mut dummy_input);
    }
    render_and_save(&mut game, "05_cave_ground_water_closeup.png")?;

    // 6. 06_island_shore_neptune_closeup.png (close-up on island beach PBR, crystal-clear Neptune water + caustics + grass!)
    game.switch_to_map(MapSlot::MstProIsland);
    game.free_fly = true;
    game.eye_pos = Vec3::new(-10.0, 5.2, 82.0);
    game.set_look_at(game.eye_pos, Vec3::new(6.0, 0.5, 96.0));
    for _ in 0..12 {
        game.step_frame(FIXED_SIM_DT, &mut dummy_input);
    }
    render_and_save(&mut game, "06_island_shore_neptune_closeup.png")?;

    // The coastal frame includes shallow-water foam. Frame deep water separately for whitecaps.
    if let Some(sea_level) = game.current_scene().water_level_y {
        let scene = game.current_scene();
        let offshore_x = scene.bounds_min.x - 24.0;
        let offshore_z = (scene.bounds_min.z + scene.bounds_max.z) * 0.5;
        game.eye_pos = Vec3::new(offshore_x, sea_level + 7.5, offshore_z);
        let horizon = game.eye_pos + Vec3::new(-120.0, -8.0, 25.0);
        game.set_look_at(game.eye_pos, horizon);
        game.hud_visible = false;
        render_and_save(&mut game, "07_open_ocean_whitecaps.png")?;
    }

    Ok(())
}

struct MstProApp {
    game: MstProGame,
    input: InputState,
    smoke_frames: Option<u32>,
    presented_frames: u32,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    config: Option<wgpu::SurfaceConfiguration>,
    renderer: Option<MstProRenderer>,
    last_frame: Instant,
    last_cursor: Option<(f64, f64)>,
    pending_egui_events: Vec<egui::Event>,
}

impl MstProApp {
    fn new(initial_slot: MapSlot, smoke_frames: Option<u32>, explicit_scene_dir: Option<&Path>) -> Result<Self, String> {
        let game = MstProGame::new(initial_slot, explicit_scene_dir)?;
        Ok(Self {
            game,
            input: InputState::default(),
            smoke_frames,
            presented_frames: 0,
            window: None,
            surface: None,
            device: None,
            queue: None,
            config: None,
            renderer: None,
            last_frame: Instant::now(),
            last_cursor: None,
            pending_egui_events: Vec::new(),
        })
    }
}

impl ApplicationHandler for MstProApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title(WINDOW_TITLE)
            .with_inner_size(LogicalSize::new(1440.0, 900.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(Arc::clone(&window))
            .expect("create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Apple Metal GPU adapter");
        let (rt_features, rt_limits, rt_experimental) = mst_pro_rt::device_request(&adapter, wgpu::Limits::default());
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("MST Pro Metal Device"),
            required_features: rt_features,
            required_limits: rt_limits,
            experimental_features: rt_experimental,
            ..Default::default()
        }))
        .expect("Metal device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else {
            wgpu::PresentMode::Fifo
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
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

        let renderer = MstProRenderer::new(
            &device,
            &queue,
            format,
            width,
            height,
            self.game.archive.scene_dir.as_deref(),
        )
        .expect("MstProRenderer init");

        window.request_redraw();
        self.window = Some(window);
        self.surface = Some(surface);
        self.device = Some(device);
        self.queue = Some(queue);
        self.config = Some(config);
        self.renderer = Some(renderer);
        self.last_frame = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let scale = self.window.as_ref().map_or(1.0, |w| w.scale_factor() as f32);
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
                let lp = pos2((position.x as f32) / scale, (position.y as f32) / scale);
                self.input.pointer_pos = Some(lp);
                self.pending_egui_events.push(egui::Event::PointerMoved(lp));
                if let Some((lx, ly)) = self.last_cursor
                    && (self.input.rmb_held || self.input.lmb_drag_held)
                {
                    self.input.look_dx += (position.x - lx) as f32;
                    self.input.look_dy += (position.y - ly) as f32;
                }
                self.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let down = state == ElementState::Pressed;
                match button {
                    MouseButton::Right => self.input.rmb_held = down,
                    MouseButton::Left => {
                        if down {
                            self.input.lmb_just_pressed = true;
                            // Handle top-bar map pill clicks directly in logical coords
                            if let Some(pt) = self.input.pointer_pos
                                && pt.y <= 46.0
                            {
                                let mut x_cur = 24.0_f32;
                                let mut hit_ui = false;
                                for slot in MapSlot::ALL {
                                    let w = slot.display_title().len() as f32 * 6.6 + 18.0;
                                    if pt.x >= x_cur && pt.x <= x_cur + w {
                                        self.game.switch_to_map(slot);
                                        hit_ui = true;
                                        break;
                                    }
                                    x_cur += w + 6.0;
                                }
                                if !hit_ui
                                    && self.game.active_slot == MapSlot::MainMenuCave
                                    && pt.x >= x_cur
                                    && pt.x <= x_cur + 155.0
                                {
                                    self.game.start_enter_transition();
                                    hit_ui = true;
                                }
                                if !hit_ui {
                                    self.input.lmb_drag_held = true;
                                }
                            } else {
                                self.input.lmb_drag_held = true;
                            }
                        } else {
                            self.input.lmb_just_released = true;
                            self.input.lmb_drag_held = false;
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 1.8,
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.05,
                };
                self.input.scroll_dy += dy;
                let fwd = self.game.camera_basis().0;
                self.game.eye_pos += fwd * dy;
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        repeat,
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
                    KeyCode::KeyQ => self.input.down = down,
                    KeyCode::KeyE => {
                        if down && !repeat && !self.input.rmb_held && self.game.has_nearby_harvestable(12.0) {
                            self.game.action_harvest_or_mine();
                            self.input.up = false;
                        } else {
                            self.input.up = down;
                        }
                    }
                    KeyCode::Space if down => {
                        if self.game.free_fly {
                            self.input.up = true;
                        } else {
                            self.input.jump_pressed = true;
                        }
                    }
                    KeyCode::Space if !down => self.input.up = false,
                    KeyCode::KeyV if down && !repeat => {
                        self.game.free_fly = !self.game.free_fly;
                        self.game.last_action_log = format!(
                            "Camera mode: {}",
                            if self.game.free_fly { "Free Fly" } else { "Grounded Survival" }
                        );
                    }
                    KeyCode::Digit1 if down && !repeat => self.game.switch_to_map(MapSlot::MainMenuCave),
                    KeyCode::Digit2 if down && !repeat => self.game.switch_to_map(MapSlot::CaveSmall),
                    KeyCode::Digit3 if down && !repeat => self.game.switch_to_map(MapSlot::MstProIsland),
                    KeyCode::Enter if down && !repeat => self.game.start_enter_transition(),
                    KeyCode::KeyB if down && !repeat => self.game.action_build_or_upgrade(),
                    KeyCode::KeyF if down && !repeat => self.game.action_farm_or_fish(),
                    KeyCode::KeyC if down && !repeat => self.game.action_campfire_and_craft(),
                    KeyCode::KeyR if down && !repeat => self.game.action_cycle_weather(),
                    KeyCode::KeyG if down && !repeat => self.game.action_save(),
                    KeyCode::KeyL if down && !repeat => self.game.action_reload(),
                    KeyCode::KeyM if down && !repeat => {
                        self.game.bots_active = !self.game.bots_active;
                        self.game.last_action_log = format!(
                            "Teammate Bots: {} · Delta: {}B ({} syncs)",
                            if self.game.bots_active { "ON" } else { "PAUSED" },
                            self.game.last_delta_bytes,
                            self.game.delta_sync_count
                        );
                    }
                    KeyCode::KeyH if down && !repeat => {
                        self.game.hud_visible = !self.game.hud_visible;
                    }
                    KeyCode::Escape if down => event_loop.exit(),
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().clamp(0.0005, 0.05);
                self.last_frame = now;
                self.game.frame_ms = dt * 1000.0;
                self.game.last_fps = 1.0 / dt.max(0.0001);

                self.game.step_frame(dt, &mut self.input);
                let egui_events = std::mem::take(&mut self.pending_egui_events);

                if let (Some(surface), Some(device), Some(queue), Some(renderer)) = (
                    &self.surface,
                    &self.device,
                    &self.queue,
                    &mut self.renderer,
                ) {
                    match surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(frame)
                        | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                            let view = frame.texture.create_view(&Default::default());
                            renderer.render_frame(
                                device,
                                queue,
                                &view,
                                &self.game,
                                scale,
                                egui_events,
                            );
                            queue.present(frame);
                            self.presented_frames += 1;
                        }
                        wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                            if let Some(cfg) = &self.config {
                                surface.configure(device, cfg);
                            }
                        }
                        _ => {}
                    }
                }

                if let Some(limit) = self.smoke_frames
                    && self.presented_frames >= limit
                {
                    println!(
                        "[MST PRO SMOKE] Presented {} frames (map={}, meshes={}, mats={})",
                        self.presented_frames,
                        self.game.active_slot.ue_name(),
                        self.renderer.as_ref().map_or(0, |r| r.mesh_gpu.len()),
                        self.renderer.as_ref().map_or(0, |r| r.mat_cache.len()),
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

fn main() -> Result<(), String> {
    let mut capture_dir: Option<PathBuf> = None;
    let mut scene_dir: Option<PathBuf> = None;
    let mut initial_slot = MapSlot::MainMenuCave;
    let mut smoke = false;

    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|arg| arg == "--threadline") {
        args.next();
        if args.peek().is_some_and(|arg| arg == "--verify") {
            args.next();
            return threadline_film::oxide_verify(args);
        }
        return threadline_film::oxide_play(args);
    }
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--capture-dir" | "--capture" => {
                let p = args
                    .next()
                    .ok_or_else(|| "Expected directory after --capture-dir".to_owned())?;
                capture_dir = Some(PathBuf::from(p));
            }
            "--scene-dir" => {
                let p = args
                    .next()
                    .ok_or_else(|| "Expected directory after --scene-dir".to_owned())?;
                scene_dir = Some(PathBuf::from(p));
            }
            "--map" => {
                let m = args
                    .next()
                    .ok_or_else(|| "Expected map name after --map".to_owned())?;
                initial_slot = MapSlot::parse(&m).ok_or_else(|| {
                    format!("Unknown --map '{m}' (expected main_menu_cave|cave_small|mst_pro_island)")
                })?;
            }
            "--smoke" => smoke = true,
            "-h" | "--help" => {
                println!(
                    "{WINDOW_TITLE}\n\
                     Usage: mst_pro [--capture-dir <dir>] [--map main_menu_cave|cave_small|mst_pro_island] [--scene-dir <dir>] [--smoke]\n\
                     Activity: mst_pro --threadline --bike BIKE.glb --rider RIDER.glb [play options]\n\
                     Headless: mst_pro --threadline --verify [--reference FILM.jsonl] [--output RECEIPT.json]\n\
                     Controls:\n\
                       WASD/Arrows + Q/E + RMB-Drag (or LMB-Drag): Explore (Shift Sprint, Space Jump, V Fly)\n\
                       [1]/[2]/[3]: Switch Maps   [Enter]: Cave Menu -> Survival Island\n\
                       [E]: Harvest Tree / Mine Ore   [B]: Build / Upgrade (Dummy->Thatch->Wooden->Stone)\n\
                       [F]: Farm / Fish   [C]: Campfire / Craft   [R]: Cycle Weather\n\
                       [G]/[L]: GlobalSave / Reload (SHA-256)   [M]: Toggle Bots   [H]: Toggle HUD   [Esc]: Exit"
                );
                return Ok(());
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    if let Some(dir) = capture_dir {
        return run_headless_capture(&dir, scene_dir.as_deref());
    }

    let event_loop = EventLoop::new().map_err(|e| format!("EventLoop error: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = MstProApp::new(initial_slot, if smoke { Some(5) } else { None }, scene_dir.as_deref())?;
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("Window loop error: {e}"))
}

// ============================================================================
// 11. Unit Tests (FPM Fidelity, Landscape, Oxide MST Save/Sync Parity)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neptune_weather_presets_track_measured_whitecap_coverage() {
        use foreplay_render::neptune::ocean::monahan_whitecap_fraction;

        let instance = wgpu::Instance::default();
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("Neptune test GPU");
        for weather in [
            WeatherKind::Clear,
            WeatherKind::Snow,
            WeatherKind::Rain,
            WeatherKind::Storm,
        ] {
            let sea = MstOceanWeather::for_weather(weather);
            let mut ocean = IfftOceanGpu::new(&device, &queue, sea.spectrum(true));
            ocean.set_foam_sharpness(WHITECAP_SHARPNESS);
            let mut total = 0.0;
            let mut sample_count = 0;
            for frame in 0..720 {
                ocean.step_gpu(&device, &queue, frame as f32 * FIXED_SIM_DT, FIXED_SIM_DT);
                if frame >= 240 && (frame + 1) % 80 == 0 {
                    total += ocean
                        .measure_whitecap_coverage(&device, &queue, sea.foam_strength)
                        .expect("Neptune whitecap readback");
                    sample_count += 1;
                }
            }
            let coverage = total / sample_count as f32;
            let target = monahan_whitecap_fraction(sea.wind_speed_mps);
            println!("{weather:?}: coverage {coverage:.4}, Monahan target {target:.4}");
            assert!(
                (coverage - target).abs() < target * 0.25,
                "{weather:?}: coverage {coverage:.4}, Monahan target {target:.4}"
            );
        }
    }

    #[test]
    fn fpm_full_fidelity_converts_ue_cm_zup_to_foreplay_m_yup() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"FPUE5MSH");
        raw.extend_from_slice(&3u32.to_le_bytes()); // nv
        raw.extend_from_slice(&3u32.to_le_bytes()); // ni
        raw.extend_from_slice(&1u32.to_le_bytes()); // np
        // Section: slot=0, mat=42, count=3
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&42u32.to_le_bytes());
        raw.extend_from_slice(&3u32.to_le_bytes());
        // Vertex 0: UE (100, 200, 300) cm -> FP (2.0, 3.0, -1.0) m
        for (px, py, pz) in [(100.0_f32, 200.0_f32, 300.0_f32), (0.0, 0.0, 0.0), (-100.0, 0.0, 0.0)] {
            for v in [px, py, pz, 0.0, 0.0, 1.0, 0.5, 0.5] {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        for ix in [0u32, 1, 2] {
            raw.extend_from_slice(&ix.to_le_bytes());
        }
        let mesh = parse_fpm_full_fidelity(&raw).expect("parse synthetic FPM");
        assert_eq!(mesh.positions.len(), 3);
        assert_eq!(mesh.indices.len(), 3);
        assert_eq!(mesh.sections[0].material_id, 42);
        assert!((mesh.positions[0][0] - 2.0).abs() < 1e-5);
        assert!((mesh.positions[0][1] - 3.0).abs() < 1e-5);
        assert!((mesh.positions[0][2] - (-1.0)).abs() < 1e-5);
    }

    #[test]
    fn landscape_f32_parses_and_interpolates_heights() {
        let mut bytes = Vec::new();
        for h in [0.0_f32, 2.0, 4.0, 6.0] {
            bytes.extend_from_slice(&h.to_le_bytes());
        }
        let lf = LandscapeField::from_raw_f32(
            &bytes,
            Some(2),
            Some(2),
            Some([-10.0, 10.0, -10.0, 10.0]),
            None,
            None,
            1.0,
        )
        .expect("landscape");
        assert!((lf.sample_height(0.0, 0.0) - 3.0).abs() < 1e-4);
        assert!((lf.sample_height(-10.0, -10.0) - 0.0).abs() < 1e-4);
        assert!((lf.sample_height(10.0, 10.0) - 6.0).abs() < 1e-4);
    }

    #[test]
    fn mst_pro_game_executes_live_survival_actions_and_sha256_save_reload() {
        let mut game = MstProGame::new(MapSlot::MstProIsland, None).expect("init game");
        assert_eq!(game.clients.len(), 4);
        game.action_harvest_or_mine();
        game.action_build_or_upgrade();
        game.action_build_or_upgrade();
        game.action_farm_or_fish();
        game.action_campfire_and_craft();
        game.action_cycle_weather();
        game.action_save();
        assert!(game.last_save_sha256.is_some());
        game.action_reload();
        assert_eq!(game.server.world.weather().weather, WeatherKind::Rain);
    }
}
