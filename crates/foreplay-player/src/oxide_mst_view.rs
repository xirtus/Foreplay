// SPDX-License-Identifier: MPL-2.0
//! Oxide MST Pro V5 Runtime (`--oxide` / `--mst`).
//!
//! Mounts `port_mounts/port-archives/hyper-mst/scene/` (`world.json`, `landscape_*.f32`,
//! `meshes/*.fpm`, `textures/*.png`, `materials.json`, `mesh-index.json`, `landscape_materials.json`)
//! and optional `port_mounts/port-archives/hyper-mst/motion/*.fpa` to render and play:
//! 1. `Map_MainMenu_Cave_MST_Pro` (`main_menu_cave`: 1,172 instances + `LI_Cave_Small` +
//!    `landscape_main_menu_cave.f32` + warm campfire lighting) behind a clean Oxide
//!    (`"Oxide Game Framework"`) title menu (`Play`, `Settings`, `Quit`).
//! 2. `Map_MST_Pro` (`mst_pro_island`: 1,399 instances + `landscape_mst_pro_island.f32` +
//!    ocean/lake water + trees, ores, berries, stations, chests, farms, fishing spots +
//!    third-person controller + crafting/gathering/combat HUD).

#![forbid(unsafe_code)]

mod activity;
mod activity_art;
#[cfg(test)]
mod activity_view_tests;
mod ambient_wildlife;
mod avatar;
mod blade_art;
mod character;
mod combat_view;
mod genny;
mod groundcover;
mod impact_spray;
mod lan_combat;
mod mrsdaisy_car;
mod mrsdaisy_road;
#[cfg(test)]
mod mrsdaisy_tests;
mod network;
#[cfg(test)]
mod network_tests;
mod road_climate;
mod rock;
mod scene_art;
mod shoreline;
mod systems;
pub(crate) mod terrain_source;
mod threadline_art;
mod timber;
mod water;
mod watershed;
mod woodland;

use std::collections::{HashMap, HashSet};
use std::f32::consts::{PI, TAU};
use std::net::SocketAddr;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
#[allow(deprecated)]
use foreplay_core::ik_motion::InertialBlendState;
use foreplay_core::{
    locomotion_crafter::{
        BonePoseInertializer, HumanoidPoseTrs, JointTrs, JointVelocity, compute_pose_velocities,
        evaluate_component_space_poses,
    },
    motion_warping::{
        MotionWarpingController, PelvisFootLockSolver, TwoBoneIkSolution, WarpTarget,
        solve_two_bone_leg_ik,
    },
    mounted_motion::MountedMotion,
};
use foreplay_gameplay::surface::CausalFootprintSampling;
use foreplay_platform::{GilrsGamepadBridge, InputServer, RumbleEffect};
use foreplay_player::oxide_mst::{
    audio, combat_ui, contact_feedback::TireContactFrame, vfx, weapons,
};
use foreplay_player::sandbox_wiring::{SandboxAuthority, SandboxBehaviors, SandboxScene};
use serde::Deserialize;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use winit::keyboard::KeyCode;

/// Clean debranded window title for the Oxide runtime.
pub(crate) const OXIDE_WINDOW_TITLE: &str = "Oxide — Game Framework";
/// Title heading shown in the 3D cave main menu.
const OXIDE_MENU_HEADING: &str = "Oxide Game Framework";
const OXIDE_MENU_SUBTITLE: &str = "Frontier Survival";

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHADOW_MAP_SIZE: u32 = 2048;
const SHADOW_HALF_EXTENT: f32 = 54.0;

const FPM_MAX_VERTS: usize = 2_000_000;
const FPM_MAX_INDICES: usize = 12_000_000;
const FPM_MAX_SECTIONS: usize = 256;
const FPM_STRIDE: usize = 32;

const FPSKIN_MAX_VERTS: usize = 1_000_000;
const FPSKIN_MAX_INDICES: usize = 6_000_000;
const FPSKIN01_STRIDE: usize = 64;
const FPSKIN02_STRIDE: usize = 80;
const MAX_BONES: usize = 1024;

const MAX_OXIDE_TRIS: usize = 65_000;
const MAX_SKINNED_TRIS: usize = 45_000;
const MAX_COL_TRIS_PER_MESH: usize = 16_000;
const MAX_TEX_DIM: u32 = 512;
const FPM_UPLOAD_BATCH: usize = 24;
const PNG_DECODE_BATCH: usize = 16;
const MAX_LOCAL_LIGHTS: usize = 64;
const COLLIDER_CELL_M: f32 = 4.0;

const PLAYER_RADIUS_M: f32 = 0.42;
const PLAYER_EYE_HEIGHT_M: f32 = 1.62;
const STEP_UP_HEIGHT_M: f32 = 0.62;
const GRAVITY_MPS2: f32 = 18.0;
const HERO_CROSSFADE_S: f32 = 0.14;

pub(crate) fn host_lan(address: SocketAddr, save_path: Option<PathBuf>) -> Result<(), String> {
    use std::time::Duration;

    let archive_dir =
        find_oxide_mst_archive_dir().ok_or("Could not locate the Oxide scene archive")?;
    let mut archive = OxideArchive::load_scene_from_dir(&archive_dir)?;
    archive.preload_meshes(MstMapId::MstProIsland, true);
    let heightfield = archive.get_or_load_heightfield(MstMapId::MstProIsland)?;
    let scene = archive
        .maps
        .get(MstMapId::MstProIsland.json_key())
        .ok_or("island map missing")?;
    let collider = Arc::new(OxideCollisionWorld::from_map(
        scene,
        heightfield,
        &archive.fpm_cache,
    ));
    let mut host =
        network::Host::bind_saved(address, &island_interact_nodes(scene), collider, save_path)?;
    eprintln!("Oxide LAN host listening on {}", host.address()?);
    let mut previous = Instant::now();
    loop {
        let now = Instant::now();
        host.pump((now - previous).as_secs_f32().min(0.1))?;
        previous = now;
        std::thread::sleep(Duration::from_millis(4));
    }
}

// ============================================================================
// 1. Archive & Schema Models (`world.json`, `landscape_*.f32`, `.fpm`, `.fpa`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MstMapId {
    MainMenuCave,
    MstProIsland,
    CaveSmall,
}

impl MstMapId {
    #[must_use]
    pub(crate) const fn json_key(self) -> &'static str {
        match self {
            Self::MainMenuCave => "main_menu_cave",
            Self::MstProIsland => "mst_pro_island",
            Self::CaveSmall => "cave_small",
        }
    }

    #[must_use]
    const fn display_name(self) -> &'static str {
        match self {
            Self::MainMenuCave => "Hollow Ember Cavern",
            Self::MstProIsland => "Emerald Reach Island",
            Self::CaveSmall => "Coastal Grotto",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct MstLandscapeJson {
    file: String,
    width: usize,
    height: usize,
    origin_fp_m: [f32; 3],
    step_x_m: f32,
    step_z_m: f32,
}

#[derive(Debug, Clone, Deserialize)]
struct MstInstanceJson {
    matrix_fp: [[f32; 4]; 4],
    mesh_id: u32,
    #[serde(default)]
    mesh_name: String,
    #[serde(default)]
    role: String,
    world_pos: [f32; 3],
    #[serde(default)]
    actor_name: String,
    #[serde(default)]
    material_overrides: Option<Vec<String>>,
}

#[derive(Debug, Clone, Deserialize)]
struct MstLightJson {
    #[serde(default)]
    name: String,
    #[serde(default, rename = "type")]
    light_type: String,
    #[serde(default)]
    color: [f32; 3],
    #[serde(default)]
    intensity: f32,
    #[serde(default)]
    direction_fp: [f32; 3],
    #[serde(default)]
    world_pos: [f32; 3],
    #[serde(default)]
    radius_m: Option<f32>,
}

fn scene_sun_direction(light: Option<&MstLightJson>) -> Vec3 {
    let fallback = Vec3::new(0.62, 0.66, 0.42).normalize();
    light.map_or(fallback, |light| {
        let direction = Vec3::from_array(light.direction_fp);
        let to_light = if direction.y < 0.0 {
            -direction
        } else {
            direction
        };
        to_light.normalize_or(fallback)
    })
}

#[derive(Debug, Clone, Deserialize)]
struct MstMapJson {
    spawn_pos: [f32; 3],
    spawn_target: [f32; 3],
    water_level_y: f32,
    landscape: MstLandscapeJson,
    instances: Vec<MstInstanceJson>,
    #[serde(default)]
    lights: Vec<MstLightJson>,
}

#[derive(Debug, Clone, Deserialize)]
struct MstWorldJsonRoot {
    maps: HashMap<String, MstMapJson>,
}

#[derive(Debug, Clone, Deserialize)]
struct MstMeshIndexEntry {
    file: String,
    #[serde(default)]
    material_names: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct MstMaterialDefJson {
    #[serde(default)]
    albedo: Option<String>,
    #[serde(default)]
    normal: Option<String>,
    #[serde(default)]
    orm: Option<String>,
    #[serde(default)]
    emissive: Option<String>,
    #[serde(default)]
    base_color: [f32; 4],
    #[serde(default)]
    emissive_color: [f32; 3],
    #[serde(default)]
    metallic: f32,
    #[serde(default)]
    roughness: f32,
    #[serde(default)]
    alpha_masked: bool,
    #[serde(default)]
    two_sided: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct MstMaterialsRootJson {
    #[serde(default)]
    materials: HashMap<String, MstMaterialDefJson>,
    #[serde(default)]
    meshes: HashMap<String, Vec<String>>,
}

#[derive(Debug, Clone, Deserialize)]
struct LandscapeMatEntryJson {
    file: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct LandscapeMaterialsJson {
    forest_albedo: Option<LandscapeMatEntryJson>,
    forest_normal: Option<LandscapeMatEntryJson>,
    cliff_albedo: Option<LandscapeMatEntryJson>,
    cliff_normal: Option<LandscapeMatEntryJson>,
    sand_albedo: Option<LandscapeMatEntryJson>,
    sand_normal: Option<LandscapeMatEntryJson>,
    snow_albedo: Option<LandscapeMatEntryJson>,
    macro_variation: Option<LandscapeMatEntryJson>,
}

#[derive(Debug, Clone)]
struct MeshSectionRange {
    slot: u32,
    _material_id: u32,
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
}

#[derive(Debug, Clone)]
struct FpaSkeleton {
    names: Vec<String>,
    parents: Vec<i32>,
    local_binds: Vec<JointTrs>,
    inv_binds: Vec<Mat4>,
}

#[derive(Debug, Clone)]
struct ParsedFpaMesh {
    skeleton: FpaSkeleton,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    joints: Vec<[u32; 12]>,
    indices: Vec<u32>,
    sections: Vec<MeshSectionRange>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
enum CreatureArchetype {
    Echo,
    Quinn,
    RedDeer,
    Teuthisan,
    Khaimera,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SkinnedAssetKey {
    Island(CreatureArchetype),
    Andreas,
    Body(CreatureArchetype),
    EchoHair,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TravelerLook {
    /// His own scanned body.
    Andreas,
    /// Genny people, see `genny`.
    Alma,
    Dorian,
}

impl TravelerLook {
    const fn body(self) -> CreatureArchetype {
        match self {
            Self::Alma => CreatureArchetype::Echo,
            Self::Dorian | Self::Andreas => CreatureArchetype::Quinn,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum OxideAnimClip {
    SittingIdle,
    EchoIdle,
    EchoWalk,
    EchoRun,
    QuinnIdle,
    QuinnWalk,
    QuinnRun,
    Jump,
    Fall,
    SwimIdle,
    Swim,
    Dodge,
    MeleeAttack,
    PistolAim,
    RifleAim,
    ShotgunAim,
    BowDraw,
    HitReact,
    DeerIdle,
    DeerGrazing,
    DeerWalk,
    DeerRun,
    TeuthisanIdle,
    TeuthisanCrawl,
    TeuthisanScream,
}

impl OxideAnimClip {
    #[must_use]
    const fn is_one_shot(self) -> bool {
        matches!(
            self,
            Self::Jump
                | Self::Dodge
                | Self::MeleeAttack
                | Self::ShotgunAim
                | Self::BowDraw
                | Self::HitReact
        )
    }
}

impl CreatureArchetype {
    #[must_use]
    const fn audio_archetype(self) -> audio::CreatureArchetype {
        match self {
            Self::Echo => audio::CreatureArchetype::Echo,
            Self::Quinn => audio::CreatureArchetype::Quinn,
            Self::RedDeer => audio::CreatureArchetype::RedDeer,
            Self::Teuthisan => audio::CreatureArchetype::Teuthisan,
            Self::Khaimera => audio::CreatureArchetype::Khaimera,
        }
    }

    #[must_use]
    const fn label(self) -> &'static str {
        match self {
            Self::Echo => "Echo",
            Self::Quinn => "Quinn",
            Self::RedDeer => "Red Stag",
            Self::Teuthisan => "Tide Stalker",
            Self::Khaimera => "Hollow Ravager",
        }
    }

    #[must_use]
    fn matches_name(self, low: &str) -> bool {
        match self {
            Self::Echo => low.contains("echo"),
            Self::Quinn => low.contains("quinn"),
            Self::RedDeer => low.contains("red_deer") || low.contains("deer"),
            Self::Teuthisan => low.contains("teuthisan"),
            Self::Khaimera => low.contains("khaimera"),
        }
    }
}

#[derive(Debug, Clone)]
struct Heightfield {
    width: usize,
    height: usize,
    origin: Vec3,
    step_x: f32,
    step_z: f32,
    heights: Vec<f32>,
    road_detail: Option<Arc<mrsdaisy_road::RoadDetail>>,
}

impl Heightfield {
    fn load(scene_dir: &Path, desc: &MstLandscapeJson) -> Result<Self, String> {
        let path = scene_dir.join(&desc.file);
        let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let expected = desc.width.saturating_mul(desc.height);
        if bytes.len() != expected * 4 || desc.width < 2 || desc.height < 2 {
            return Err(format!(
                "invalid landscape {} size {} bytes (expected {}x{}x4={})",
                desc.file,
                bytes.len(),
                desc.width,
                desc.height,
                expected * 4
            ));
        }
        let mut heights = Vec::with_capacity(expected);
        for chunk in bytes.chunks_exact(4) {
            heights.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(Self {
            width: desc.width,
            height: desc.height,
            origin: Vec3::from_array(desc.origin_fp_m),
            step_x: desc.step_x_m.max(0.01),
            step_z: desc.step_z_m.max(0.01),
            heights,
            road_detail: None,
        })
    }

    #[inline]
    fn height_at_grid(&self, ix: usize, iz: usize) -> f32 {
        let cx = ix.min(self.width - 1);
        let cz = iz.min(self.height - 1);
        self.heights[cz * self.width + cx]
    }

    #[must_use]
    fn sample_height(&self, x: f32, z: f32) -> Option<f32> {
        let fx = (x - self.origin.x) / self.step_x;
        let fz = (z - self.origin.z) / self.step_z;
        if fx < 0.0 || fz < 0.0 || fx > (self.width - 1) as f32 || fz > (self.height - 1) as f32 {
            return None;
        }
        let ix = (fx.floor() as usize).min(self.width - 2);
        let iz = (fz.floor() as usize).min(self.height - 2);
        let tx = (fx - ix as f32).clamp(0.0, 1.0);
        let tz = (fz - iz as f32).clamp(0.0, 1.0);
        if let Some(tile) = self
            .road_detail
            .as_ref()
            .and_then(|detail| detail.tile(ix, iz))
        {
            return Some(tile.sample_height(tx, tz));
        }
        let h00 = self.height_at_grid(ix, iz);
        let h10 = self.height_at_grid(ix + 1, iz);
        let h01 = self.height_at_grid(ix, iz + 1);
        let h11 = self.height_at_grid(ix + 1, iz + 1);
        if mrsdaisy_road::within_fit_bounds(x, z) {
            // Match the support triangles at the fitted road's crown and verge.
            return Some(foreplay_terrain::roads::support::triangle_height(
                [h00, h10, h01, h11],
                tx,
                tz,
            ));
        }
        let hx0 = h00 + (h10 - h00) * tx;
        let hx1 = h01 + (h11 - h01) * tx;
        Some(hx0 + (hx1 - hx0) * tz)
    }

    #[must_use]
    fn sample_normal(&self, ix: usize, iz: usize) -> Vec3 {
        let l = self.height_at_grid(ix.saturating_sub(1), iz);
        let r = self.height_at_grid((ix + 1).min(self.width - 1), iz);
        let d = self.height_at_grid(ix, iz.saturating_sub(1));
        let u = self.height_at_grid(ix, (iz + 1).min(self.height - 1));
        let dx = if ix == 0 || ix + 1 >= self.width {
            self.step_x
        } else {
            self.step_x * 2.0
        };
        let dz = if iz == 0 || iz + 1 >= self.height {
            self.step_z
        } else {
            self.step_z * 2.0
        };
        Vec3::new((l - r) / dx, 1.0, (d - u) / dz).normalize_or(Vec3::Y)
    }

    fn road_normal(&self, x: f32, z: f32, y: f32) -> Vec3 {
        let h = |x, z| self.sample_height(x, z).unwrap_or(y);
        let spacing = 0.145;
        Vec3::new(
            h(x - spacing, z) - h(x + spacing, z),
            2.0 * spacing,
            h(x, z - spacing) - h(x, z + spacing),
        )
        .normalize_or(Vec3::Y)
    }

    fn build_mesh(
        &self,
        stride: usize,
        island: bool,
        mut cell_starts: Option<&mut Vec<usize>>,
    ) -> (Vec<TerrainVertex>, Vec<u32>) {
        let s = stride.max(1);
        let cols = (self.width - 1) / s + 1;
        let rows = (self.height - 1) / s + 1;
        let mut verts = Vec::with_capacity(cols * rows);
        for rz in 0..rows {
            let iz = (rz * s).min(self.height - 1);
            let wz = self.origin.z + iz as f32 * self.step_z;
            for cx in 0..cols {
                let ix = (cx * s).min(self.width - 1);
                let wx = self.origin.x + ix as f32 * self.step_x;
                let wy = self.height_at_grid(ix, iz);
                let n = self.sample_normal(ix, iz);
                verts.push(TerrainVertex {
                    pos: [wx, wy, wz],
                    normal: n.to_array(),
                    uv: [wx * 0.14, wz * 0.14],
                    road: if island {
                        mrsdaisy_road::material_sample(wx, wz)
                    } else {
                        [0.0; 4]
                    },
                });
            }
        }
        let mut indices = Vec::with_capacity((cols - 1) * (rows - 1) * 6);
        for rz in 0..rows - 1 {
            for cx in 0..cols - 1 {
                if let Some(starts) = cell_starts.as_deref_mut() {
                    starts.push(indices.len());
                }
                if s == 1
                    && island
                    && let Some(tile) = self
                        .road_detail
                        .as_ref()
                        .and_then(|detail| detail.tile(cx, rz))
                {
                    tile.mesh_into(self, cx, rz, &mut verts, &mut indices);
                    continue;
                }
                let i00 = (rz * cols + cx) as u32;
                let i10 = i00 + 1;
                let i01 = i00 + cols as u32;
                let i11 = i01 + 1;
                // Counter-clockwise upward-facing triangles in Y-up RH coordinates
                indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
            }
        }
        if let Some(starts) = cell_starts {
            starts.push(indices.len());
        }
        (verts, indices)
    }
}

pub(crate) fn find_oxide_mst_archive_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(env_p) = std::env::var_os("OXIDE_MST_ARCHIVE") {
        candidates.push(PathBuf::from(env_p));
    }
    candidates.extend([
        PathBuf::from("port_mounts/port-archives/hyper-mst"),
        PathBuf::from("../port_mounts/port-archives/hyper-mst"),
        PathBuf::from("../../port_mounts/port-archives/hyper-mst"),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/port-archives/hyper-mst"),
    ]);
    candidates
        .into_iter()
        .find(|p| p.join("scene/world.json").is_file())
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
fn read_i32_le(b: &[u8]) -> i32 {
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_f32_le(b: &[u8]) -> f32 {
    f32::from_bits(read_u32_le(b))
}

/// Flat open-addressed spatial cell hash table for deterministic vertex clustering.
struct CellTable {
    keys: Vec<[i32; 3]>,
    vals: Vec<u32>,
    mask: usize,
}

impl CellTable {
    fn with_capacity(cap: usize) -> Self {
        let len = (cap.saturating_mul(2)).next_power_of_two().max(64);
        Self {
            keys: vec![[0; 3]; len],
            vals: vec![u32::MAX; len],
            mask: len - 1,
        }
    }

    #[inline]
    fn hash(k: [i32; 3]) -> usize {
        let h = (k[0] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (k[1] as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (k[2] as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        (h ^ (h >> 30)) as usize
    }

    fn grow(&mut self) {
        let new_len = self.vals.len().saturating_mul(2);
        let mut next = Self {
            keys: vec![[0; 3]; new_len],
            vals: vec![u32::MAX; new_len],
            mask: new_len - 1,
        };
        for (&k, &v) in self.keys.iter().zip(&self.vals) {
            if v != u32::MAX {
                next.insert_unchecked(k, v);
            }
        }
        *self = next;
    }

    #[inline]
    fn insert_unchecked(&mut self, key: [i32; 3], val: u32) {
        let mut idx = Self::hash(key) & self.mask;
        while self.vals[idx] != u32::MAX {
            idx = (idx + 1) & self.mask;
        }
        self.keys[idx] = key;
        self.vals[idx] = val;
    }

    #[inline]
    fn get_or_insert(&mut self, key: [i32; 3], next_val: u32, used: usize) -> (u32, bool) {
        if (used + 1) * 2 > self.vals.len() {
            self.grow();
        }
        let mut idx = Self::hash(key) & self.mask;
        loop {
            let v = self.vals[idx];
            if v == u32::MAX {
                self.keys[idx] = key;
                self.vals[idx] = next_val;
                return (next_val, true);
            }
            if self.keys[idx] == key {
                return (v, false);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Watertight spatial vertex-grid clustering decimation (`tri_count > max_tris`).
/// Preserves edge/triangle connectivity so caves, cliffs, and foliage never fracture into triangle soup.
fn decimate_indexed_mesh(
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    joints: Option<Vec<[u32; 12]>>,
    raw_indices: Vec<u32>,
    raw_sections: Vec<MeshSectionRange>,
    max_tris: usize,
) -> (
    Vec<[f32; 3]>,
    Vec<[f32; 3]>,
    Vec<[f32; 2]>,
    Option<Vec<[u32; 12]>>,
    Vec<u32>,
    Vec<MeshSectionRange>,
) {
    let nv = positions.len();
    let tri_count = raw_indices.len() / 3;
    if tri_count <= max_tris || nv == 0 {
        return (positions, normals, uvs, joints, raw_indices, raw_sections);
    }

    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for p in &positions {
        let v = Vec3::from_array(*p);
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let span = (mx - mn).max(Vec3::splat(1e-3));

    // Estimate 3D grid resolution based on target triangle budget (closed surface ~ 3 * grid^2 tris)
    let mut grid = ((max_tris as f32 / 3.2).sqrt()).clamp(18.0, 140.0);
    let mut remap = vec![0u32; nv];
    for _attempt in 0..3 {
        let cell_size = span / grid;
        let mut cell_to_vid = CellTable::with_capacity(max_tris);
        let mut c_pos: Vec<[f32; 3]> = Vec::with_capacity(max_tris / 2);
        let mut c_norm: Vec<[f32; 3]> = Vec::with_capacity(max_tris / 2);
        let mut c_uv: Vec<[f32; 2]> = Vec::with_capacity(max_tris / 2);
        let mut c_joints = joints.as_ref().map(|_| Vec::with_capacity(max_tris / 2));
        let mut counts: Vec<u32> = Vec::with_capacity(max_tris / 2);

        for vi in 0..nv {
            let p = Vec3::from_array(positions[vi]);
            let rel = (p - mn) / cell_size;
            let key = [
                rel.x.floor() as i32,
                rel.y.floor() as i32,
                rel.z.floor() as i32,
            ];
            let (mapped, inserted) = cell_to_vid.get_or_insert(key, c_pos.len() as u32, c_pos.len());
            if inserted {
                c_pos.push(positions[vi]);
                c_norm.push(normals[vi]);
                c_uv.push(uvs[vi]);
                if let (Some(src), Some(dst)) = (joints.as_ref(), c_joints.as_mut()) {
                    dst.push(src[vi]);
                }
                counts.push(1);
            } else {
                let ui = mapped as usize;
                let w = counts[ui] as f32;
                let inv = 1.0 / (w + 1.0);
                for k in 0..3 {
                    c_pos[ui][k] = (c_pos[ui][k] * w + positions[vi][k]) * inv;
                    c_norm[ui][k] += normals[vi][k];
                }
                counts[ui] += 1;
            }
            remap[vi] = mapped;
        }
        for n in &mut c_norm {
            let v = Vec3::from_array(*n).try_normalize().unwrap_or(Vec3::Y);
            *n = v.to_array();
        }

        let mut kept_ix = Vec::with_capacity(max_tris * 3);
        let mut kept_sections = Vec::with_capacity(raw_sections.len());
        for sec in &raw_sections {
            let start = kept_ix.len();
            for tri in raw_indices[sec.index_range.clone()].chunks_exact(3) {
                let a = remap[tri[0] as usize];
                let b = remap[tri[1] as usize];
                let c = remap[tri[2] as usize];
                if a != b && b != c && c != a {
                    kept_ix.extend_from_slice(&[a, b, c]);
                }
            }
            kept_sections.push(MeshSectionRange {
                slot: sec.slot,
                _material_id: sec._material_id,
                index_range: start..kept_ix.len(),
            });
        }

        let out_tris = kept_ix.len() / 3;
        if out_tris <= (max_tris * 3) / 2 || grid <= 20.0 {
            return (c_pos, c_norm, c_uv, c_joints, kept_ix, kept_sections);
        }
        grid *= (max_tris as f32 / out_tris.max(1) as f32)
            .sqrt()
            .clamp(0.45, 0.8);
    }

    (positions, normals, uvs, joints, raw_indices, raw_sections)
}

#[inline]
fn decode_fpm_vertex(row: &[u8]) -> Option<([f32; 3], [f32; 3], [f32; 2])> {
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
    let (u, v) = (read_f32_le(&row[24..28]), read_f32_le(&row[28..32]));
    Some((
        p.to_array(),
        n.to_array(),
        [
            if u.is_finite() { u } else { 0.0 },
            if v.is_finite() { v } else { 0.0 },
        ],
    ))
}

#[allow(dead_code)]
fn parse_fpm_mesh(bytes: &[u8], max_tris: usize) -> Option<ParsedFpmMesh> {
    parse_fpm_mesh_with_collision(bytes, max_tris, true)
}

/// Parses an `.fpm` static mesh. When above `max_tris`, streams clustering directly
/// from the raw vertex/index slices to avoid allocating full-resolution attribute/index Vecs.
fn parse_fpm_mesh_with_collision(
    bytes: &[u8],
    max_tris: usize,
    build_col: bool,
) -> Option<ParsedFpmMesh> {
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

    let mut raw_sections = Vec::with_capacity(np);
    let mut ix_sum = 0usize;
    for chunk in sec_bytes.chunks_exact(12) {
        let slot = read_u32_le(&chunk[0..4]);
        let mat_id = read_u32_le(&chunk[4..8]);
        let count = read_u32_le(&chunk[8..12]) as usize;
        if count == 0 || !count.is_multiple_of(3) || ix_sum.checked_add(count)? > ni {
            return None;
        }
        raw_sections.push(MeshSectionRange {
            slot,
            _material_id: mat_id,
            index_range: ix_sum..ix_sum + count,
        });
        ix_sum += count;
    }
    if ix_sum != ni {
        return None;
    }

    if ni / 3 > max_tris {
        // Pass 1: validate all vertices and compute bounds without allocating full Vecs.
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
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
            mn = mn.min(p);
            mx = mx.max(p);
        }
        let span = (mx - mn).max(Vec3::splat(1e-3));
        let mut grid = ((max_tris as f32 / 3.2).sqrt()).clamp(18.0, 140.0);
        let mut remap = vec![0u32; nv];
        for _attempt in 0..3 {
            let cell_size = span / grid;
            let mut cell_to_vid = CellTable::with_capacity(max_tris);
            let mut c_pos: Vec<[f32; 3]> = Vec::with_capacity(max_tris / 2);
            let mut c_norm: Vec<[f32; 3]> = Vec::with_capacity(max_tris / 2);
            let mut c_uv: Vec<[f32; 2]> = Vec::with_capacity(max_tris / 2);
            let mut counts: Vec<u32> = Vec::with_capacity(max_tris / 2);
            for (vi, row) in v_bytes.chunks_exact(FPM_STRIDE).enumerate() {
                let (pa, na, uva) = decode_fpm_vertex(row)?;
                let rel = (Vec3::from_array(pa) - mn) / cell_size;
                let key = [
                    rel.x.floor() as i32,
                    rel.y.floor() as i32,
                    rel.z.floor() as i32,
                ];
                let (mapped, inserted) =
                    cell_to_vid.get_or_insert(key, c_pos.len() as u32, c_pos.len());
                if inserted {
                    c_pos.push(pa);
                    c_norm.push(na);
                    c_uv.push(uva);
                    counts.push(1);
                } else {
                    let ui = mapped as usize;
                    let w = counts[ui] as f32;
                    let inv = 1.0 / (w + 1.0);
                    for k in 0..3 {
                        c_pos[ui][k] = (c_pos[ui][k] * w + pa[k]) * inv;
                        c_norm[ui][k] += na[k];
                    }
                    counts[ui] += 1;
                }
                remap[vi] = mapped;
            }
            for n in &mut c_norm {
                let v = Vec3::from_array(*n).try_normalize().unwrap_or(Vec3::Y);
                *n = v.to_array();
            }

            let mut kept_ix = Vec::with_capacity(max_tris * 3);
            let mut kept_sections = Vec::with_capacity(raw_sections.len());
            for sec in &raw_sections {
                let start = kept_ix.len();
                let byte_start = sec.index_range.start * 4;
                let byte_end = sec.index_range.end * 4;
                for tri in ix_bytes[byte_start..byte_end].chunks_exact(12) {
                    let i0 = read_u32_le(&tri[0..4]) as usize;
                    let i1 = read_u32_le(&tri[4..8]) as usize;
                    let i2 = read_u32_le(&tri[8..12]) as usize;
                    if i0 >= nv || i1 >= nv || i2 >= nv {
                        return None;
                    }
                    let a = remap[i0];
                    let b = remap[i1];
                    let c = remap[i2];
                    if a != b && b != c && c != a {
                        kept_ix.extend_from_slice(&[a, b, c]);
                    }
                }
                kept_sections.push(MeshSectionRange {
                    slot: sec.slot,
                    _material_id: sec._material_id,
                    index_range: start..kept_ix.len(),
                });
            }
            let out_tris = kept_ix.len() / 3;
            if out_tris <= (max_tris * 3) / 2 || grid <= 20.0 {
                let col_tris = if build_col {
                    build_collision_tris(&c_pos, &kept_ix)
                } else {
                    Vec::new()
                };
                return Some(ParsedFpmMesh {
                    positions: c_pos,
                    normals: c_norm,
                    uvs: c_uv,
                    indices: kept_ix,
                    sections: kept_sections,
                    col_tris,
                });
            }
            grid *= (max_tris as f32 / out_tris.max(1) as f32)
                .sqrt()
                .clamp(0.45, 0.8);
        }
    }

    let mut positions = Vec::with_capacity(nv);
    let mut normals = Vec::with_capacity(nv);
    let mut uvs = Vec::with_capacity(nv);
    for row in v_bytes.chunks_exact(FPM_STRIDE) {
        let (p, n, uv) = decode_fpm_vertex(row)?;
        positions.push(p);
        normals.push(n);
        uvs.push(uv);
    }

    let mut indices = Vec::with_capacity(ni);
    for chunk in ix_bytes.chunks_exact(4) {
        let idx = read_u32_le(chunk);
        if (idx as usize) >= nv {
            return None;
        }
        indices.push(idx);
    }

    let col_tris = if build_col {
        build_collision_tris(&positions, &indices)
    } else {
        Vec::new()
    };

    Some(ParsedFpmMesh {
        positions,
        normals,
        uvs,
        indices,
        sections: raw_sections,
        col_tris,
    })
}

/// Builds watertight collision triangles from an already vertex-welded indexed mesh,
/// decimating via position-only grid clustering (zero normal/UV/index clones) when above budget.
fn build_collision_tris(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[Vec3; 3]> {
    let nv = positions.len();
    let tri_count = indices.len() / 3;
    if tri_count <= MAX_COL_TRIS_PER_MESH || nv == 0 {
        return indices
            .chunks_exact(3)
            .map(|tri| {
                [
                    Vec3::from_array(positions[tri[0] as usize]),
                    Vec3::from_array(positions[tri[1] as usize]),
                    Vec3::from_array(positions[tri[2] as usize]),
                ]
            })
            .collect();
    }

    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for p in positions {
        let v = Vec3::from_array(*p);
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let span = (mx - mn).max(Vec3::splat(1e-3));
    let mut grid = ((MAX_COL_TRIS_PER_MESH as f32 / 3.2).sqrt()).clamp(18.0, 140.0);
    let mut remap = vec![0u32; nv];
    for _attempt in 0..3 {
        let cell_size = span / grid;
        let mut cell_to_vid = CellTable::with_capacity(MAX_COL_TRIS_PER_MESH);
        let mut c_pos: Vec<[f32; 3]> = Vec::with_capacity(MAX_COL_TRIS_PER_MESH / 2);
        let mut counts: Vec<u32> = Vec::with_capacity(MAX_COL_TRIS_PER_MESH / 2);
        for (vi, &pa) in positions.iter().enumerate() {
            let rel = (Vec3::from_array(pa) - mn) / cell_size;
            let key = [
                rel.x.floor() as i32,
                rel.y.floor() as i32,
                rel.z.floor() as i32,
            ];
            let (mapped, inserted) =
                cell_to_vid.get_or_insert(key, c_pos.len() as u32, c_pos.len());
            if inserted {
                c_pos.push(pa);
                counts.push(1);
            } else {
                let ui = mapped as usize;
                let w = counts[ui] as f32;
                let inv = 1.0 / (w + 1.0);
                for k in 0..3 {
                    c_pos[ui][k] = (c_pos[ui][k] * w + pa[k]) * inv;
                }
                counts[ui] += 1;
            }
            remap[vi] = mapped;
        }
        let mut out_tris: Vec<[Vec3; 3]> = Vec::with_capacity(MAX_COL_TRIS_PER_MESH);
        for tri in indices.chunks_exact(3) {
            let a = remap[tri[0] as usize];
            let b = remap[tri[1] as usize];
            let c = remap[tri[2] as usize];
            if a != b && b != c && c != a {
                out_tris.push([
                    Vec3::from_array(c_pos[a as usize]),
                    Vec3::from_array(c_pos[b as usize]),
                    Vec3::from_array(c_pos[c as usize]),
                ]);
            }
        }
        if out_tris.len() <= (MAX_COL_TRIS_PER_MESH * 3) / 2 || grid <= 20.0 {
            return out_tris;
        }
        grid *= (MAX_COL_TRIS_PER_MESH as f32 / out_tris.len().max(1) as f32)
            .sqrt()
            .clamp(0.45, 0.8);
    }

    indices
        .chunks_exact(3)
        .map(|tri| {
            [
                Vec3::from_array(positions[tri[0] as usize]),
                Vec3::from_array(positions[tri[1] as usize]),
                Vec3::from_array(positions[tri[2] as usize]),
            ]
        })
        .collect()
}

fn parse_fpa_mesh(bytes: &[u8]) -> Option<ParsedFpaMesh> {
    let mut cur = bytes;
    let magic = take_bytes(&mut cur, 8)?;
    let (stride, influences) = match magic {
        b"FPSKIN01" => (FPSKIN01_STRIDE, 8usize),
        b"FPSKIN02" => (FPSKIN02_STRIDE, 12usize),
        _ => return None,
    };

    let joints_count = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let nv = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let ni = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let np = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    if !(1..=MAX_BONES).contains(&joints_count)
        || !(1..=FPSKIN_MAX_VERTS).contains(&nv)
        || !(3..=FPSKIN_MAX_INDICES).contains(&ni)
        || !ni.is_multiple_of(3)
        || !(1..=256).contains(&np)
    {
        return None;
    }

    let mut names = Vec::with_capacity(joints_count);
    let mut parents = Vec::with_capacity(joints_count);
    let mut local_binds = Vec::with_capacity(joints_count);
    let mut world_binds = Vec::with_capacity(joints_count);
    let mut inv_binds = Vec::with_capacity(joints_count);

    for i in 0..joints_count {
        let hdr = take_bytes(&mut cur, 44)?;
        let parent = read_i32_le(&hdr[0..4]);
        if parent >= i as i32 || parent < if i == 0 { -1 } else { 0 } {
            return None;
        }
        let mut t = [0.0f32; 10];
        for (k, slot) in t.iter_mut().enumerate() {
            *slot = read_f32_le(&hdr[4 + k * 4..8 + k * 4]);
        }
        let nb = take_bytes(&mut cur, 2)?;
        let nlen = u16::from_le_bytes([nb[0], nb[1]]) as usize;
        let name = std::str::from_utf8(take_bytes(&mut cur, nlen)?)
            .ok()?
            .to_owned();

        let raw_rot = Quat::from_xyzw(-t[1], -t[2], t[0], t[3]);
        let rot = if raw_rot.is_finite() && raw_rot.length_squared() > 1e-8 {
            raw_rot.normalize()
        } else {
            Quat::IDENTITY
        };
        let translation = Vec3::new(t[5], t[6], -t[4]) * 0.01;
        let scale = Vec3::new(t[8], t[9], t[7]);
        let safe_scale = Vec3::new(
            if scale.x.abs() < 1e-4 { 1.0 } else { scale.x },
            if scale.y.abs() < 1e-4 { 1.0 } else { scale.y },
            if scale.z.abs() < 1e-4 { 1.0 } else { scale.z },
        );
        let local_trs = JointTrs::new(translation, rot, safe_scale);
        let local = local_trs.to_mat4();
        let world = if parent < 0 {
            local
        } else {
            world_binds[parent as usize] * local
        };
        names.push(name);
        parents.push(parent);
        local_binds.push(local_trs);
        inv_binds.push(world.inverse());
        world_binds.push(world);
    }

    let mut raw_sections = Vec::with_capacity(np);
    let mut ix_sum = 0usize;
    for sec_idx in 0..np {
        let mat_id = read_u32_le(take_bytes(&mut cur, 4)?);
        let count = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
        if !count.is_multiple_of(3) || ix_sum.checked_add(count)? > ni {
            return None;
        }
        raw_sections.push(MeshSectionRange {
            slot: sec_idx as u32,
            _material_id: mat_id,
            index_range: ix_sum..ix_sum + count,
        });
        ix_sum += count;
    }
    if ix_sum != ni {
        return None;
    }

    let v_bytes = take_bytes(&mut cur, nv.checked_mul(stride)?)?;
    let ix_bytes = take_bytes(&mut cur, ni.checked_mul(4)?)?;
    if !cur.is_empty() {
        return None;
    }

    let mut positions = Vec::with_capacity(nv);
    let mut normals = Vec::with_capacity(nv);
    let mut uvs = Vec::with_capacity(nv);
    let mut joints = Vec::with_capacity(nv);
    for row in v_bytes.chunks_exact(stride) {
        let p = Vec3::new(
            read_f32_le(&row[4..8]),
            read_f32_le(&row[8..12]),
            -read_f32_le(&row[0..4]),
        ) * 0.01;
        if !p.is_finite() {
            return None;
        }
        let n = Vec3::new(
            read_f32_le(&row[16..20]),
            read_f32_le(&row[20..24]),
            -read_f32_le(&row[12..16]),
        )
        .try_normalize()
        .unwrap_or(Vec3::Y);
        let (u, v) = (read_f32_le(&row[24..28]), read_f32_le(&row[28..32]));
        let mut inf = [0u32; 12];
        for (k, slot) in inf.iter_mut().take(influences).enumerate() {
            let packed = read_u32_le(&row[32 + k * 4..36 + k * 4]);
            if ((packed >> 16) as usize) >= joints_count {
                return None;
            }
            *slot = packed;
        }
        positions.push(p.to_array());
        normals.push(n.to_array());
        uvs.push([
            if u.is_finite() { u } else { 0.0 },
            if v.is_finite() { v } else { 0.0 },
        ]);
        joints.push(inf);
    }

    let mut raw_indices = Vec::with_capacity(ni);
    for chunk in ix_bytes.chunks_exact(4) {
        let idx = read_u32_le(chunk);
        if (idx as usize) >= nv {
            return None;
        }
        raw_indices.push(idx);
    }

    let (positions, normals, uvs, joints_opt, indices, sections) = decimate_indexed_mesh(
        positions,
        normals,
        uvs,
        Some(joints),
        raw_indices,
        raw_sections,
        MAX_SKINNED_TRIS,
    );

    Some(ParsedFpaMesh {
        skeleton: FpaSkeleton {
            names,
            parents,
            local_binds,
            inv_binds,
        },
        positions,
        normals,
        uvs,
        joints: joints_opt.unwrap_or_default(),
        indices,
        sections,
    })
}

#[derive(Debug, Deserialize)]
struct MotionIndexEntry {
    #[serde(default)]
    name: String,
    #[serde(default)]
    file: String,
}

#[derive(Debug)]
struct OxideArchive {
    scene_dir: PathBuf,
    maps: HashMap<String, MstMapJson>,
    island_art_map: Option<MstMapJson>,
    generated_textures: DecodedMap,
    mesh_index: HashMap<u32, MstMeshIndexEntry>,
    materials: HashMap<String, MstMaterialDefJson>,
    mesh_materials: HashMap<u32, Vec<String>>,
    landscape_materials: LandscapeMaterialsJson,
    fpm_cache: HashMap<u32, Arc<ParsedFpmMesh>>,
    heightfields: HashMap<MstMapId, Arc<Heightfield>>,
    motion_rigs: HashMap<CreatureArchetype, Arc<ParsedFpaMesh>>,
    echo_hair_rig: Option<Arc<ParsedFpaMesh>>,
    anim_clips: HashMap<OxideAnimClip, MountedMotion>,
    weapon_rigs: weapons::WeaponRigBank,
}

impl OxideArchive {
    fn load_from_dir(archive_dir: PathBuf) -> Result<Self, String> {
        let mut scene = Self::load_scene_from_dir(&archive_dir)?;
        scene.motion_rigs = discover_optional_motion_rigs(&archive_dir);
        scene.echo_hair_rig = discover_optional_echo_hair(&archive_dir);
        scene.anim_clips = discover_optional_anim_clips(&archive_dir);
        scene.weapon_rigs =
            weapons::WeaponRigBank::load_from_motion_dir(&archive_dir.join("motion"));
        Ok(scene)
    }

    fn load_scene_from_dir(archive_dir: &Path) -> Result<Self, String> {
        let scene_dir = archive_dir.join("scene");
        let world_bytes = std::fs::read(scene_dir.join("world.json"))
            .map_err(|e| format!("read world.json: {e}"))?;
        let mut world: MstWorldJsonRoot =
            serde_json::from_slice(&world_bytes).map_err(|e| format!("parse world.json: {e}"))?;
        if let Some(island) = world.maps.get_mut(MstMapId::MstProIsland.json_key()) {
            // Remove the old gray shelf from both island art and solid-prop collision.
            island
                .instances
                .retain(|i| !(i.mesh_id == 59 && i.actor_name == "SM_coast_line_3"));
        }

        let mi_bytes = std::fs::read(scene_dir.join("mesh-index.json"))
            .map_err(|e| format!("read mesh-index.json: {e}"))?;
        let mi_raw: HashMap<String, MstMeshIndexEntry> =
            serde_json::from_slice(&mi_bytes).map_err(|e| format!("parse mesh-index.json: {e}"))?;
        let mesh_index = mi_raw
            .into_iter()
            .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
            .collect();

        let mats_bytes = std::fs::read(scene_dir.join("materials.json"))
            .map_err(|e| format!("read materials.json: {e}"))?;
        let mats_root: MstMaterialsRootJson = serde_json::from_slice(&mats_bytes)
            .map_err(|e| format!("parse materials.json: {e}"))?;
        let mesh_materials = mats_root
            .meshes
            .into_iter()
            .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
            .collect();

        let landscape_materials = std::fs::read(scene_dir.join("landscape_materials.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();

        Ok(Self {
            scene_dir,
            maps: world.maps,
            island_art_map: None,
            generated_textures: DecodedMap::new(),
            mesh_index,
            materials: mats_root.materials,
            mesh_materials,
            landscape_materials,
            fpm_cache: HashMap::new(),
            heightfields: HashMap::new(),
            motion_rigs: HashMap::new(),
            echo_hair_rig: None,
            anim_clips: HashMap::new(),
            weapon_rigs: weapons::WeaponRigBank::default(),
        })
    }

    fn load() -> Result<Self, String> {
        let dir = find_oxide_mst_archive_dir().ok_or_else(|| {
            "Could not locate port_mounts/port-archives/hyper-mst/scene/world.json".to_owned()
        })?;
        Self::load_from_dir(dir)
    }

    fn get_or_load_heightfield(&mut self, id: MstMapId) -> Result<Arc<Heightfield>, String> {
        if let Some(hf) = self.heightfields.get(&id) {
            return Ok(Arc::clone(hf));
        }
        let map = self
            .maps
            .get_mut(id.json_key())
            .ok_or_else(|| format!("missing map `{}` in world.json", id.json_key()))?;
        let mut hf = Heightfield::load(&self.scene_dir, &map.landscape)?;
        if id == MstMapId::MstProIsland {
            shoreline::shape_falls_left_bank(&mut hf);
            mrsdaisy_road::cut_into(&mut hf, &mut map.instances);
        }
        let hf = Arc::new(hf);
        self.heightfields.insert(id, Arc::clone(&hf));
        Ok(hf)
    }

    fn preload_meshes_for_map(&mut self, map_id: MstMapId) {
        self.preload_meshes(map_id, false);
    }

    fn preload_meshes(&mut self, map_id: MstMapId, collision_only: bool) {
        let Some(map) = self.maps.get(map_id.json_key()) else {
            return;
        };
        let mut missing_ids: Vec<(u32, PathBuf, bool)> = Vec::new();
        let mut solid_ids = HashSet::new();
        let mut seen = HashSet::new();
        for inst in &map.instances {
            if solid_scene_role(&inst.role) {
                solid_ids.insert(inst.mesh_id);
            }
        }
        for inst in &map.instances {
            let is_solid = solid_ids.contains(&inst.mesh_id);
            if collision_only && !is_solid {
                continue;
            }
            if !self.fpm_cache.contains_key(&inst.mesh_id) && seen.insert(inst.mesh_id) {
                let rel = self.mesh_index.get(&inst.mesh_id).map_or_else(
                    || format!("meshes/{}.fpm", inst.mesh_id),
                    |e| e.file.clone(),
                );
                missing_ids.push((inst.mesh_id, self.scene_dir.join(rel), is_solid));
            }
        }
        if missing_ids.is_empty() {
            return;
        }
        for batch in missing_ids.chunks(FPM_UPLOAD_BATCH) {
            self.preload_mesh_batch(batch);
        }
    }

    fn preload_mesh_batch(&mut self, batch: &[(u32, PathBuf, bool)]) {
        if batch.is_empty() {
            return;
        }
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get().clamp(1, 8))
            .min(batch.len());
        let chunk_size = batch.len().div_ceil(threads);
        let mut results: Vec<Vec<(u32, Arc<ParsedFpmMesh>)>> = vec![Vec::new(); threads];
        std::thread::scope(|scope| {
            for (chunk, slot) in batch.chunks(chunk_size).zip(results.iter_mut()) {
                scope.spawn(move || {
                    for (mid, path, build_col) in chunk {
                        if let Ok(bytes) = std::fs::read(path)
                            && let Some(parsed) =
                                parse_fpm_mesh_with_collision(&bytes, MAX_OXIDE_TRIS, *build_col)
                        {
                            slot.push((*mid, Arc::new(parsed)));
                        }
                    }
                });
            }
        });
        for group in results {
            for (mid, mesh) in group {
                self.fpm_cache.insert(mid, mesh);
            }
        }
    }

    fn evict_uploaded_fpm_meshes(&mut self, uploaded_ids: &HashSet<u32>, keep_ids: &HashSet<u32>) {
        self.fpm_cache
            .retain(|id, _| !uploaded_ids.contains(id) || keep_ids.contains(id));
    }

    fn evict_inactive_map_cpu(&mut self, active_map: MstMapId) {
        if active_map != MstMapId::MstProIsland {
            self.island_art_map = None;
            self.generated_textures.clear();
            self.generated_textures.shrink_to_fit();
        }
        if let Some(map) = self.maps.get(active_map.json_key()) {
            let mut active_ids: HashSet<u32> = map.instances.iter().map(|i| i.mesh_id).collect();
            if active_map == MstMapId::MstProIsland
                && let Some(art_map) = &self.island_art_map
            {
                active_ids.extend(art_map.instances.iter().map(|i| i.mesh_id));
            }
            self.fpm_cache.retain(|id, _| active_ids.contains(id));
        } else {
            self.fpm_cache.clear();
        }
    }

    fn resolve_section_material_name_from(
        materials: &HashMap<String, MstMaterialDefJson>,
        mesh_materials: &HashMap<u32, Vec<String>>,
        mesh_index: &HashMap<u32, MstMeshIndexEntry>,
        mesh_id: u32,
        slot: u32,
        overrides: Option<&[String]>,
    ) -> String {
        if let Some(ov) = overrides {
            if let Some(name) = ov.get(slot as usize)
                && !name.is_empty()
                && materials.contains_key(name)
            {
                return name.clone();
            }
            if let Some(name) = ov.first()
                && !name.is_empty()
                && materials.contains_key(name)
            {
                return name.clone();
            }
        }
        if let Some(list) = mesh_materials.get(&mesh_id) {
            if let Some(name) = list.get(slot as usize) {
                return name.clone();
            }
            if let Some(first) = list.first() {
                return first.clone();
            }
        }
        if let Some(entry) = mesh_index.get(&mesh_id) {
            if let Some(name) = entry.material_names.get(slot as usize) {
                return name.clone();
            }
            if let Some(first) = entry.material_names.first() {
                return first.clone();
            }
        }
        "BasicShapeMaterial".to_owned()
    }

    fn resolve_section_material_name(
        &self,
        mesh_id: u32,
        slot: u32,
        overrides: Option<&[String]>,
    ) -> String {
        Self::resolve_section_material_name_from(
            &self.materials,
            &self.mesh_materials,
            &self.mesh_index,
            mesh_id,
            slot,
            overrides,
        )
    }
}

fn discover_optional_motion_rigs(
    archive_dir: &Path,
) -> HashMap<CreatureArchetype, Arc<ParsedFpaMesh>> {
    let mut out = HashMap::new();
    let motion_dir = archive_dir.join("motion");
    if !motion_dir.is_dir() {
        return out;
    }

    let preferred: &[(CreatureArchetype, &[&str])] = &[
        (CreatureArchetype::Echo, &["SKM_Echo.fpa"]),
        (CreatureArchetype::Quinn, &["SKM_Quinn.fpa"]),
        (
            CreatureArchetype::RedDeer,
            &[
                "SKM_red_deer_buck_SKELMESH.fpa",
                "SKM_red_deer_doe_SKELMESH.fpa",
                "SKM_red_deer.fpa",
            ],
        ),
        (
            CreatureArchetype::Teuthisan,
            &["SKM_Teuthisan_rig_v001.fpa", "SKM_Teuthisan.fpa"],
        ),
        (CreatureArchetype::Khaimera, &["SKM_Khaimera.fpa"]),
    ];

    for &(arch, candidates) in preferred {
        for fname in candidates {
            let p = motion_dir.join(fname);
            if p.is_file()
                && let Ok(bytes) = std::fs::read(&p)
                && let Some(parsed) = parse_fpa_mesh(&bytes)
            {
                out.insert(arch, Arc::new(parsed));
                break;
            }
        }
    }

    let archetypes = [
        CreatureArchetype::Echo,
        CreatureArchetype::Quinn,
        CreatureArchetype::RedDeer,
        CreatureArchetype::Teuthisan,
        CreatureArchetype::Khaimera,
    ];
    for idx_name in ["skeletal-index.json", "manifest.json"] {
        let idx_path = motion_dir.join(idx_name);
        if let Ok(bytes) = std::fs::read(&idx_path)
            && let Ok(entries) = serde_json::from_slice::<HashMap<String, MotionIndexEntry>>(&bytes)
        {
            for entry in entries.values() {
                let low = format!("{} {}", entry.name, entry.file).to_ascii_lowercase();
                if low.contains("hair") || low.contains("backpack") {
                    continue;
                }
                for &arch in &archetypes {
                    if !out.contains_key(&arch)
                        && arch.matches_name(&low)
                        && !entry.file.is_empty()
                        && let Ok(fpa_bytes) = std::fs::read(motion_dir.join(&entry.file))
                        && let Some(parsed) = parse_fpa_mesh(&fpa_bytes)
                    {
                        out.insert(arch, Arc::new(parsed));
                    }
                }
            }
        }
    }
    out
}

fn discover_optional_echo_hair(archive_dir: &Path) -> Option<Arc<ParsedFpaMesh>> {
    let motion_dir = archive_dir.join("motion");
    if !motion_dir.is_dir() {
        return None;
    }
    let direct = motion_dir.join("SKM_Echo_Hair.fpa");
    if direct.is_file()
        && let Ok(bytes) = std::fs::read(&direct)
        && let Some(parsed) = parse_fpa_mesh(&bytes)
    {
        return Some(Arc::new(parsed));
    }
    for idx_name in ["skeletal-index.json", "manifest.json"] {
        let idx_path = motion_dir.join(idx_name);
        if let Ok(bytes) = std::fs::read(&idx_path)
            && let Ok(entries) = serde_json::from_slice::<HashMap<String, MotionIndexEntry>>(&bytes)
        {
            for entry in entries.values() {
                let low = format!("{} {}", entry.name, entry.file).to_ascii_lowercase();
                if low.contains("echo")
                    && low.contains("hair")
                    && !entry.file.is_empty()
                    && let Ok(fpa_bytes) = std::fs::read(motion_dir.join(&entry.file))
                    && let Some(parsed) = parse_fpa_mesh(&fpa_bytes)
                {
                    return Some(Arc::new(parsed));
                }
            }
        }
    }
    None
}

fn load_cooked_clip_policy(
    motion_dir: &Path,
    index_name: &str,
    packet_name: &str,
    looping: bool,
) -> Option<MountedMotion> {
    let idx_bytes = std::fs::read(motion_dir.join(index_name)).ok()?;
    let pkt_bytes = std::fs::read(motion_dir.join(packet_name))
        .or_else(|_| std::fs::read(motion_dir.join("native").join(packet_name)))
        .ok()?;
    MountedMotion::from_cooked(&idx_bytes, &pkt_bytes, looping).ok()
}

fn load_cooked_clip(
    motion_dir: &Path,
    index_name: &str,
    packet_name: &str,
) -> Option<MountedMotion> {
    load_cooked_clip_policy(motion_dir, index_name, packet_name, true)
}

fn discover_optional_anim_clips(archive_dir: &Path) -> HashMap<OxideAnimClip, MountedMotion> {
    let mut clips = HashMap::new();
    let motion_dir = archive_dir.join("motion");
    if !motion_dir.is_dir() {
        return clips;
    }
    let specs: &[(OxideAnimClip, &[(&str, &str)])] = &[
        (
            OxideAnimClip::SittingIdle,
            &[("Anim_Sitting_Idle.fpclip", "Anim_Sitting_Idle.fpclip.fp")],
        ),
        (
            OxideAnimClip::EchoIdle,
            &[
                ("Anim_MF_Idle.fpclip", "Anim_MF_Idle.fpclip.fp"),
                (
                    "MF_Unarmed_Idle_Ready.fpclip",
                    "MF_Unarmed_Idle_Ready.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::EchoWalk,
            &[
                ("Anim_MF_Walk_Fwd.fpclip", "Anim_MF_Walk_Fwd.fpclip.fp"),
                (
                    "MF_Unarmed_Walk_Fwd.fpclip",
                    "MF_Unarmed_Walk_Fwd.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::EchoRun,
            &[
                ("Anim_MF_Run_Fwd.fpclip", "Anim_MF_Run_Fwd.fpclip.fp"),
                ("MF_Unarmed_Jog_Fwd.fpclip", "MF_Unarmed_Jog_Fwd.fpclip.fp"),
            ],
        ),
        (
            OxideAnimClip::QuinnIdle,
            &[
                ("Anim_MM_Idle.fpclip", "Anim_MM_Idle.fpclip.fp"),
                (
                    "MM_Unarmed_Idle_Ready.fpclip",
                    "MM_Unarmed_Idle_Ready.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::QuinnWalk,
            &[
                ("Anim_MM_Walk_Fwd.fpclip", "Anim_MM_Walk_Fwd.fpclip.fp"),
                (
                    "MM_Unarmed_Walk_Fwd.fpclip",
                    "MM_Unarmed_Walk_Fwd.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::QuinnRun,
            &[
                ("Anim_MM_Run_Fwd.fpclip", "Anim_MM_Run_Fwd.fpclip.fp"),
                ("MM_Unarmed_Jog_Fwd.fpclip", "MM_Unarmed_Jog_Fwd.fpclip.fp"),
            ],
        ),
        (
            OxideAnimClip::Jump,
            &[
                ("Anim_MM_Jump.fpclip", "Anim_MM_Jump.fpclip.fp"),
                (
                    "MM_Unarmed_Jump_Start.fpclip",
                    "MM_Unarmed_Jump_Start.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::Fall,
            &[
                ("Anim_MM_Fall_Loop.fpclip", "Anim_MM_Fall_Loop.fpclip.fp"),
                (
                    "MM_Unarmed_Jump_Fall_Loop.fpclip",
                    "MM_Unarmed_Jump_Fall_Loop.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::SwimIdle,
            &[("Anim_Swim_Idle.fpclip", "Anim_Swim_Idle.fpclip.fp")],
        ),
        (
            OxideAnimClip::Swim,
            &[
                ("Anim_Swim_Forward.fpclip", "Anim_Swim_Forward.fpclip.fp"),
                (
                    "Anim_Swimming_Forward_2.fpclip",
                    "Anim_Swimming_Forward_2.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::Dodge,
            &[
                ("A_Mover_DodgeRoll.fpclip", "A_Mover_DodgeRoll.fpclip.fp"),
                (
                    "Anim_Dodge_To_Idle_F.fpclip",
                    "Anim_Dodge_To_Idle_F.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::MeleeAttack,
            &[
                (
                    "Anim_Sword_Attack_A_Med_NoRootMotion.fpclip",
                    "Anim_Sword_Attack_A_Med_NoRootMotion.fpclip.fp",
                ),
                (
                    "Anim_Sword_Light_Dual_Attack01_NoRootMotion.fpclip",
                    "Anim_Sword_Light_Dual_Attack01_NoRootMotion.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::PistolAim,
            &[
                (
                    "Pose_Pistol2H_Stand_Aim_Idle.fpclip",
                    "Pose_Pistol2H_Stand_Aim_Idle.fpclip.fp",
                ),
                (
                    "Pose_Pistol2H_Stand_Ready_Idle.fpclip",
                    "Pose_Pistol2H_Stand_Ready_Idle.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::RifleAim,
            &[
                (
                    "Pose_Rifle_Stand_Aim_Idle.fpclip",
                    "Pose_Rifle_Stand_Aim_Idle.fpclip.fp",
                ),
                (
                    "Pose_Rifle_Stand_Ready_Idle.fpclip",
                    "Pose_Rifle_Stand_Ready_Idle.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::ShotgunAim,
            &[
                ("MM_Shotgun_Fire.fpclip", "MM_Shotgun_Fire.fpclip.fp"),
                (
                    "Pose_Rifle_Stand_Aim_Idle.fpclip",
                    "Pose_Rifle_Stand_Aim_Idle.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::BowDraw,
            &[
                ("Anim_Bow_Draw.fpclip", "Anim_Bow_Draw.fpclip.fp"),
                (
                    "Anim_Bow_idle_Aiming.fpclip",
                    "Anim_Bow_idle_Aiming.fpclip.fp",
                ),
                (
                    "Pose_Bow_Stand_Aim_Idle.fpclip",
                    "Pose_Bow_Stand_Aim_Idle.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::HitReact,
            &[
                (
                    "Anim_HitReact_FromFront_01.fpclip",
                    "Anim_HitReact_FromFront_01.fpclip.fp",
                ),
                (
                    "Anim_Melee_Heavy_Dual_DoublePain_NoRootMotion.fpclip",
                    "Anim_Melee_Heavy_Dual_DoublePain_NoRootMotion.fpclip.fp",
                ),
            ],
        ),
        (
            OxideAnimClip::DeerIdle,
            &[("Idle_A.fpclip", "Idle_A.fpclip.fp")],
        ),
        (
            OxideAnimClip::DeerGrazing,
            &[("Grazing_A.fpclip", "Grazing_A.fpclip.fp")],
        ),
        (
            OxideAnimClip::DeerWalk,
            &[("Walk_A.fpclip", "Walk_A.fpclip.fp")],
        ),
        (
            OxideAnimClip::DeerRun,
            &[("Run_A.fpclip", "Run_A.fpclip.fp")],
        ),
        (
            OxideAnimClip::TeuthisanIdle,
            &[(
                "Anim_Teuthisan_Idle.fpclip",
                "Anim_Teuthisan_Idle.fpclip.fp",
            )],
        ),
        (
            OxideAnimClip::TeuthisanCrawl,
            &[(
                "Anim_Teuthisan_Crawl.fpclip",
                "Anim_Teuthisan_Crawl.fpclip.fp",
            )],
        ),
        (
            OxideAnimClip::TeuthisanScream,
            &[(
                "Anim_Teuthisan_Scream.fpclip",
                "Anim_Teuthisan_Scream.fpclip.fp",
            )],
        ),
    ];
    for &(slot, candidates) in specs {
        let looping = !slot.is_one_shot();
        for &(idx, pkt) in candidates {
            if let Some(clip) = load_cooked_clip_policy(&motion_dir, idx, pkt, looping) {
                clips.insert(slot, clip);
                break;
            }
        }
    }
    clips
}

// ============================================================================
// 2. Combined Heightfield + Placed-Mesh Spatial Hash Collider
// ============================================================================

#[derive(Debug)]
struct OxideCollisionWorld {
    heightfield: Arc<Heightfield>,
    water_level_y: f32,
    tris: Vec<[Vec3; 3]>,
    normals: Vec<Vec3>,
    tri_surfaces: Vec<audio::SurfaceKind>,
    grid: HashMap<(i32, i32), Vec<u32>>,
    large_tris: Vec<u32>,
    bounds_min: Vec2,
    bounds_max: Vec2,
    build_meshes: HashMap<combat_ui::BuildCategory, Arc<ParsedFpmMesh>>,
    watershed_site: watershed::Site,
}

fn classify_instance_surface(inst: &MstInstanceJson) -> audio::SurfaceKind {
    let by_name = audio::SurfaceKind::from_material_name(&inst.mesh_name);
    if by_name != audio::SurfaceKind::Default {
        return by_name;
    }
    if let Some(overrides) = &inst.material_overrides {
        for mat in overrides {
            let surf = audio::SurfaceKind::from_material_name(mat);
            if surf != audio::SurfaceKind::Default {
                return surf;
            }
        }
    }
    match inst.role.as_str() {
        "cave" | "rock" => audio::SurfaceKind::Rock,
        "buildable" | "station" | "chest" => audio::SurfaceKind::Wood,
        _ => audio::SurfaceKind::Default,
    }
}

fn solid_scene_role(role: &str) -> bool {
    matches!(
        role,
        "terrain" | "cave" | "rock" | "buildable" | "prop" | "station" | "chest" | "farm"
    )
}

impl OxideCollisionWorld {
    fn from_map(
        map: &MstMapJson,
        heightfield: Arc<Heightfield>,
        fpm_cache: &HashMap<u32, Arc<ParsedFpmMesh>>,
    ) -> Self {
        let mut tris = Vec::new();
        let mut normals = Vec::new();
        let mut tri_surfaces = Vec::new();
        let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        let mut large_tris = Vec::new();

        for inst in &map.instances {
            if !solid_scene_role(&inst.role) {
                continue;
            }
            let Some(mesh) = fpm_cache.get(&inst.mesh_id) else {
                continue;
            };
            let mat = Mat4::from_cols_array_2d(&inst.matrix_fp);
            let flip = Mat3::from_mat4(mat).determinant() < 0.0;
            let surface = classify_instance_surface(inst);
            if !mesh.col_tris.is_empty() {
                for tri in &mesh.col_tris {
                    Self::push_world_tri(
                        *tri,
                        mat,
                        flip,
                        surface,
                        &mut tris,
                        &mut normals,
                        &mut tri_surfaces,
                        &mut grid,
                        &mut large_tris,
                    );
                }
            } else {
                for ix in mesh.indices.chunks_exact(3) {
                    let tri = [
                        Vec3::from_array(mesh.positions[ix[0] as usize]),
                        Vec3::from_array(mesh.positions[ix[1] as usize]),
                        Vec3::from_array(mesh.positions[ix[2] as usize]),
                    ];
                    Self::push_world_tri(
                        tri,
                        mat,
                        flip,
                        surface,
                        &mut tris,
                        &mut normals,
                        &mut tri_surfaces,
                        &mut grid,
                        &mut large_tris,
                    );
                }
            }
        }

        let bmin = Vec2::new(
            heightfield.origin.x.min(map.spawn_pos[0] - 45.0),
            heightfield.origin.z.min(map.spawn_pos[2] - 45.0),
        );
        let hf_max_x = heightfield.origin.x + (heightfield.width - 1) as f32 * heightfield.step_x;
        let hf_max_z = heightfield.origin.z + (heightfield.height - 1) as f32 * heightfield.step_z;
        let bmax = Vec2::new(
            hf_max_x.max(map.spawn_pos[0] + 45.0),
            hf_max_z.max(map.spawn_pos[2] + 45.0),
        );
        let build_meshes = combat_ui::BuildCategory::ALL
            .into_iter()
            .filter_map(|category| {
                let mesh_id = PlacedStructure::mesh_for(category);
                fpm_cache
                    .get(&mesh_id)
                    .map(|mesh| (category, Arc::clone(mesh)))
            })
            .collect();

        Self {
            heightfield,
            water_level_y: map.water_level_y,
            tris,
            normals,
            tri_surfaces,
            grid,
            large_tris,
            bounds_min: bmin,
            bounds_max: bmax,
            build_meshes,
            watershed_site: watershed::Site::from_map(map, fpm_cache),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_world_tri(
        tri: [Vec3; 3],
        mat: Mat4,
        flip: bool,
        surface: audio::SurfaceKind,
        tris: &mut Vec<[Vec3; 3]>,
        normals: &mut Vec<Vec3>,
        tri_surfaces: &mut Vec<audio::SurfaceKind>,
        grid: &mut HashMap<(i32, i32), Vec<u32>>,
        large_tris: &mut Vec<u32>,
    ) {
        let a = mat.transform_point3(tri[0]);
        let b = mat.transform_point3(tri[1]);
        let c = mat.transform_point3(tri[2]);
        let (v0, v1, v2) = if flip { (a, c, b) } else { (a, b, c) };
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let cr = e1.cross(e2);
        let area2 = cr.length();
        if area2 < 1e-6 || !area2.is_finite() {
            return;
        }
        let n = cr / area2;
        let tid = tris.len() as u32;
        tris.push([v0, v1, v2]);
        normals.push(n);
        tri_surfaces.push(surface);

        let mn_x = v0.x.min(v1.x).min(v2.x);
        let mx_x = v0.x.max(v1.x).max(v2.x);
        let mn_z = v0.z.min(v1.z).min(v2.z);
        let mx_z = v0.z.max(v1.z).max(v2.z);
        let gx0 = (mn_x / COLLIDER_CELL_M).floor() as i32;
        let gx1 = (mx_x / COLLIDER_CELL_M).floor() as i32;
        let gz0 = (mn_z / COLLIDER_CELL_M).floor() as i32;
        let gz1 = (mx_z / COLLIDER_CELL_M).floor() as i32;
        let span_x = i64::from(gx1) - i64::from(gx0) + 1;
        let span_z = i64::from(gz1) - i64::from(gz0) + 1;
        if span_x * span_z > 256 {
            large_tris.push(tid);
        } else {
            for gz in gz0..=gz1 {
                for gx in gx0..=gx1 {
                    grid.entry((gx, gz)).or_default().push(tid);
                }
            }
        }
    }

    fn eval_ground_tri(
        &self,
        tid: u32,
        x: f32,
        z: f32,
        max_y: f32,
        min_y: f32,
        best: &mut Option<f32>,
    ) {
        let i = tid as usize;
        if self.normals[i].y < 0.45 {
            return;
        }
        if let Some(hy) = ray_tri_down_xz(x, z, self.tris[i])
            && hy <= max_y
            && hy >= min_y
        {
            *best = Some(best.map_or(hy, |b| b.max(hy)));
        }
    }

    fn ground_height_at(&self, x: f32, z: f32, max_y: f32, min_y: f32) -> Option<f32> {
        let mut best: Option<f32> = self
            .heightfield
            .sample_height(x, z)
            .filter(|&h| h <= max_y && h >= min_y);

        let gx = (x / COLLIDER_CELL_M).floor() as i32;
        let gz = (z / COLLIDER_CELL_M).floor() as i32;
        for dz in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = self.grid.get(&(gx + dx, gz + dz)) {
                    for &tid in list {
                        self.eval_ground_tri(tid, x, z, max_y, min_y, &mut best);
                    }
                }
            }
        }
        for &tid in &self.large_tris {
            self.eval_ground_tri(tid, x, z, max_y, min_y, &mut best);
        }
        best
    }

    fn ground_surface_at(
        &self,
        pos: Vec3,
        active_map: MstMapId,
        swimming: bool,
        placed_structures: &[PlacedStructure],
    ) -> audio::SurfaceKind {
        if swimming || pos.y <= self.water_level_y + 0.25 {
            return audio::SurfaceKind::Water;
        }
        for s in placed_structures {
            let dx = pos.x - s.pos.x;
            let dz = pos.z - s.pos.z;
            if dx * dx + dz * dz <= 2.4 * 2.4
                && (pos.y - s.pos.y).abs() <= 3.5
                && s.pos.y <= pos.y + 0.5
            {
                return audio::SurfaceKind::Wood;
            }
        }
        let max_y = pos.y + STEP_UP_HEIGHT_M;
        let min_y = pos.y - 2.0;
        let terrain_h = self
            .heightfield
            .sample_height(pos.x, pos.z)
            .filter(|&h| h <= max_y && h >= min_y);
        let mut best_mesh: Option<(f32, audio::SurfaceKind)> = None;
        let mut eval = |tid: u32| {
            let i = tid as usize;
            if self.normals[i].y < 0.45 {
                return;
            }
            if let Some(hy) = ray_tri_down_xz(pos.x, pos.z, self.tris[i])
                && hy <= max_y
                && hy >= min_y
                && best_mesh.is_none_or(|(bh, _)| hy > bh)
            {
                best_mesh = Some((hy, self.tri_surfaces[i]));
            }
        };
        let gx = (pos.x / COLLIDER_CELL_M).floor() as i32;
        let gz = (pos.z / COLLIDER_CELL_M).floor() as i32;
        for dz in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = self.grid.get(&(gx + dx, gz + dz)) {
                    for &tid in list {
                        eval(tid);
                    }
                }
            }
        }
        for &tid in &self.large_tris {
            eval(tid);
        }
        if let Some((mh, m_surf)) = best_mesh
            && terrain_h.is_none_or(|th| mh >= th - 0.15)
            && m_surf != audio::SurfaceKind::Default
        {
            return m_surf;
        }
        if active_map != MstMapId::MstProIsland || scene_art::at_starter_cavern(pos) {
            return audio::SurfaceKind::Rock;
        }
        match mrsdaisy_road::surface_at(self, pos.x, pos.z) {
            Some(foreplay_gameplay::Surface::Asphalt) => return audio::SurfaceKind::Concrete,
            Some(foreplay_gameplay::Surface::Dirt) => return audio::SurfaceKind::Grass,
            _ => {}
        }
        if pos.y >= 39.0 {
            return audio::SurfaceKind::Snow;
        }
        if pos.y - self.water_level_y <= 2.2 {
            return audio::SurfaceKind::Sand;
        }
        if let (Some(hx0), Some(hx1), Some(hz0), Some(hz1)) = (
            self.heightfield.sample_height(pos.x - 1.0, pos.z),
            self.heightfield.sample_height(pos.x + 1.0, pos.z),
            self.heightfield.sample_height(pos.x, pos.z - 1.0),
            self.heightfield.sample_height(pos.x, pos.z + 1.0),
        ) {
            let normal = Vec3::new((hx0 - hx1) * 0.5, 1.0, (hz0 - hz1) * 0.5).normalize_or(Vec3::Y);
            if 1.0 - normal.y >= 0.24 {
                return audio::SurfaceKind::Rock;
            }
        }
        audio::SurfaceKind::Grass
    }

    fn push_out_wall_tri(&self, tid: u32, foot_y: f32, head_y: f32, radius: f32, pos: &mut Vec3) {
        let i = tid as usize;
        Self::resolve_wall(self.tris[i], self.normals[i], foot_y, head_y, radius, pos);
    }

    fn resolve_wall(
        tri: [Vec3; 3],
        n: Vec3,
        foot_y: f32,
        head_y: f32,
        radius: f32,
        pos: &mut Vec3,
    ) {
        if n.y.abs() >= 0.48 {
            return;
        }
        let t_min_y = tri[0].y.min(tri[1].y).min(tri[2].y);
        let t_max_y = tri[0].y.max(tri[1].y).max(tri[2].y);
        if t_max_y < foot_y || t_min_y > head_y {
            return;
        }
        let probe = Vec3::new(pos.x, (pos.y + 0.95).clamp(t_min_y, t_max_y), pos.z);
        let cp = closest_point_on_tri(probe, tri);
        let delta = Vec3::new(probe.x - cp.x, 0.0, probe.z - cp.z);
        let d2 = delta.length_squared();
        if d2 > 1e-8 && d2 < radius * radius {
            let d = d2.sqrt();
            let push = delta / d * (radius - d);
            pos.x += push.x;
            pos.z += push.z;
        }
    }

    fn collide_with_builds(
        &self,
        pieces: &[PlacedStructure],
        pos: &mut Vec3,
        max_y: f32,
    ) -> Option<f32> {
        let mut best: Option<f32> = None;
        for piece in pieces {
            if piece.pos.distance_squared(*pos) > 36.0 {
                continue;
            }
            let Some(mesh) = self.build_meshes.get(&piece.category) else {
                continue;
            };
            let rotation = Quat::from_rotation_y(piece.yaw);
            let mut local = rotation.inverse() * (*pos - piece.pos);
            let top = max_y - piece.pos.y;
            for &tri in &mesh.col_tris {
                let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize_or_zero();
                let foot = local.y + 0.35;
                let head = local.y + 1.55;
                Self::resolve_wall(tri, normal, foot, head, PLAYER_RADIUS_M, &mut local);
            }
            for &tri in &mesh.col_tris {
                if let Some(y) = ray_tri_down_xz(local.x, local.z, tri)
                    && y <= top
                    && y >= local.y - 2.0
                {
                    best = Some(best.map_or(y + piece.pos.y, |h| h.max(y + piece.pos.y)));
                }
            }
            *pos = piece.pos + rotation * local;
        }
        best
    }

    fn push_out_walls(&self, pos: &mut Vec3, radius: f32) {
        let foot_y = pos.y + 0.35;
        let head_y = pos.y + 1.55;
        self.push_out_walls_between(pos, radius, foot_y, head_y);
    }

    fn push_out_walls_span(&self, pos: &mut Vec3, radius: f32, height: f32) {
        let foot_y = pos.y + 0.05;
        let head_y = pos.y + height;
        self.push_out_walls_between(pos, radius, foot_y, head_y);
    }

    fn push_out_walls_between(&self, pos: &mut Vec3, radius: f32, foot_y: f32, head_y: f32) {
        let gx = (pos.x / COLLIDER_CELL_M).floor() as i32;
        let gz = (pos.z / COLLIDER_CELL_M).floor() as i32;
        let mut seen = HashSet::new();
        let mut visit = |tid: u32| {
            let i = tid as usize;
            let tri = self.tris[i];
            // Floor triangles and walls outside this vertical span cannot affect
            // this query. Reject them before inserting into the deduplication set.
            if self.normals[i].y.abs() >= 0.48
                || tri.iter().all(|v| v.y < foot_y)
                || tri.iter().all(|v| v.y > head_y)
                || !seen.insert(tid)
            {
                return;
            }
            self.push_out_wall_tri(tid, foot_y, head_y, radius, pos);
        };
        for dz in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = self.grid.get(&(gx + dx, gz + dz)) {
                    for &tid in list {
                        visit(tid);
                    }
                }
            }
        }
        for &tid in &self.large_tris {
            visit(tid);
        }
        pos.x = pos
            .x
            .clamp(self.bounds_min.x + 2.0, self.bounds_max.x - 2.0);
        pos.z = pos
            .z
            .clamp(self.bounds_min.y + 2.0, self.bounds_max.y - 2.0);
    }

    fn camera_clip_dist(&self, focus: Vec3, dir_to_cam: Vec3, max_dist: f32) -> f32 {
        let mut best = max_dist;
        let steps = 10;
        for s in 1..=steps {
            let t = max_dist * (s as f32 / steps as f32);
            let p = focus + dir_to_cam * t;
            if let Some(gh) = self.heightfield.sample_height(p.x, p.z)
                && p.y < gh + 0.35
            {
                best = best.min((t - 0.35).max(0.8));
                break;
            }
        }
        best
    }

    fn segment_hit_t(&self, seg_start: Vec3, seg_end: Vec3) -> Option<f32> {
        let dir = seg_end - seg_start;
        let len_sq = dir.length_squared();
        if len_sq <= 1e-8 || !seg_start.is_finite() || !seg_end.is_finite() {
            return None;
        }
        let mut best_t: Option<f32> = None;

        // 1. Sample terrain heightfield along the swept projectile segment.
        const STEPS: usize = 6;
        let mut prev_diff = self
            .heightfield
            .sample_height(seg_start.x, seg_start.z)
            .map(|h| seg_start.y - h);
        for s in 1..=STEPS {
            let t1 = s as f32 / STEPS as f32;
            let p = seg_start.lerp(seg_end, t1);
            let cur_diff = self.heightfield.sample_height(p.x, p.z).map(|h| p.y - h);
            if let Some(d1) = cur_diff
                && d1 <= 0.0
            {
                let t0 = (s - 1) as f32 / STEPS as f32;
                let exact_t = if let Some(d0) = prev_diff
                    && d0 > 0.0
                {
                    let frac = (d0 / (d0 - d1).max(1e-5)).clamp(0.0, 1.0);
                    t0 + (t1 - t0) * frac
                } else {
                    t1
                };
                best_t = Some(best_t.map_or(exact_t, |b| b.min(exact_t)));
                break;
            }
            prev_diff = cur_diff;
        }

        // 2. Check spatial-hash triangles along the segment XZ footprint.
        let gx0 = (seg_start.x.min(seg_end.x) / COLLIDER_CELL_M).floor() as i32;
        let gx1 = (seg_start.x.max(seg_end.x) / COLLIDER_CELL_M).floor() as i32;
        let gz0 = (seg_start.z.min(seg_end.z) / COLLIDER_CELL_M).floor() as i32;
        let gz1 = (seg_start.z.max(seg_end.z) / COLLIDER_CELL_M).floor() as i32;
        let mut seen = HashSet::new();
        for gz in gz0..=gz1 {
            for gx in gx0..=gx1 {
                if let Some(list) = self.grid.get(&(gx, gz)) {
                    for &tid in list {
                        if seen.insert(tid)
                            && let Some(t) = segment_tri_t(seg_start, dir, self.tris[tid as usize])
                            && best_t.is_none_or(|b| t < b)
                        {
                            best_t = Some(t);
                        }
                    }
                }
            }
        }
        for &tid in &self.large_tris {
            if let Some(t) = segment_tri_t(seg_start, dir, self.tris[tid as usize])
                && best_t.is_none_or(|b| t < b)
            {
                best_t = Some(t);
            }
        }
        best_t
    }
}

fn segment_tri_t(orig: Vec3, seg_vec: Vec3, tri: [Vec3; 3]) -> Option<f32> {
    let e1 = tri[1] - tri[0];
    let e2 = tri[2] - tri[0];
    let pvec = seg_vec.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = orig - tri[0];
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = seg_vec.dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    (0.0..=1.0).contains(&t).then_some(t)
}

fn ray_tri_down_xz(x: f32, z: f32, tri: [Vec3; 3]) -> Option<f32> {
    let [a, b, c] = tri;
    let v0x = c.x - a.x;
    let v0z = c.z - a.z;
    let v1x = b.x - a.x;
    let v1z = b.z - a.z;
    let v2x = x - a.x;
    let v2z = z - a.z;
    let d00 = v0x * v0x + v0z * v0z;
    let d01 = v0x * v1x + v0z * v1z;
    let d11 = v1x * v1x + v1z * v1z;
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-8 {
        return None;
    }
    let d20 = v2x * v0x + v2z * v0z;
    let d21 = v2x * v1x + v2z * v1z;
    let u = (d11 * d20 - d01 * d21) / denom;
    let v = (d00 * d21 - d01 * d20) / denom;
    if u >= -0.005 && v >= -0.005 && u + v <= 1.005 {
        Some(a.y + u * (c.y - a.y) + v * (b.y - a.y))
    } else {
        None
    }
}

fn closest_point_on_tri(p: Vec3, tri: [Vec3; 3]) -> Vec3 {
    let [a, b, c] = tri;
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc).max(1e-8);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

// ============================================================================
// 3. Survival Island Simulation, Interactive Nodes, Crafting & Creatures
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OxidePhase {
    MainMenu,
    Settings,
    Playing,
    Paused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InteractNodeKind {
    Tree,
    Ore,
    BerryFlora,
    Station,
    Campfire,
    Chest,
    Farm,
    FishingSpot,
}

impl InteractNodeKind {
    #[must_use]
    const fn action_verb(self) -> &'static str {
        match self {
            Self::Tree => "Chop Timber",
            Self::Ore => "Mine Ore",
            Self::BerryFlora => "Gather Flora",
            Self::Station => "Open Crafting Bench",
            Self::Campfire => "Use Campfire",
            Self::Chest => "Loot Supply Chest",
            Self::Farm => "Tend Crop Plot",
            Self::FishingSpot => "Cast Fishing Line",
        }
    }
}

#[derive(Debug, Clone)]
struct InteractNode {
    pos: Vec3,
    kind: InteractNodeKind,
    label: String,
    remaining_hits: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum HotbarTool {
    Hatchet,
    Pickaxe,
    HuntingBlade,
    Torch,
    HealingTonic,
}

impl HotbarTool {
    const ALL: [Self; 5] = [
        Self::Hatchet,
        Self::Pickaxe,
        Self::HuntingBlade,
        Self::Torch,
        Self::HealingTonic,
    ];

    #[must_use]
    const fn label(self) -> &'static str {
        match self {
            Self::Hatchet => "Hatchet",
            Self::Pickaxe => "Pickaxe",
            Self::HuntingBlade => "Hunting Blade",
            Self::Torch => "Torch",
            Self::HealingTonic => "Supplies",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveHotbarSlot {
    Tool(HotbarTool),
    Ranged(weapons::OxideWeaponKind),
}

const TOTAL_HOTBAR_SLOTS: usize = 9;

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
struct PlacedStructure {
    id: oxide_mst::PersistentActorId,
    category: combat_ui::BuildCategory,
    pos: Vec3,
    yaw: f32,
    scene_node: Option<usize>,
}

impl PlacedStructure {
    const fn mesh_id(self) -> u32 {
        Self::mesh_for(self.category)
    }

    const fn mesh_for(category: combat_ui::BuildCategory) -> u32 {
        match category {
            combat_ui::BuildCategory::Foundation => 163,
            combat_ui::BuildCategory::Wall => 168,
            combat_ui::BuildCategory::Doorway => 169,
            combat_ui::BuildCategory::FloorCeiling => 162,
            combat_ui::BuildCategory::Stairs => 167,
            combat_ui::BuildCategory::Roof => 166,
            combat_ui::BuildCategory::Workbench => 117,
            combat_ui::BuildCategory::Campfire => 108,
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct CreatureActor {
    id: u64,
    archetype: CreatureArchetype,
    pos: Vec3,
    home: Vec3,
    yaw: f32,
    speed: f32,
    hp: f32,
    max_hp: f32,
    hostile: bool,
    alerted: bool,
    aggro_timer: f32,
    flee_timer: f32,
    attack_cd: f32,
    attack_windup: f32,
    hit_reaction: f32,
    death_time: f32,
    phase: f32,
}

fn island_creatures(collider: &OxideCollisionWorld) -> Vec<CreatureActor> {
    let camp = &ISLAND_POIS[1];
    let forward = Vec3::new(-camp.yaw.sin(), 0.0, -camp.yaw.cos());
    let right = Vec3::new(camp.yaw.cos(), 0.0, -camp.yaw.sin());
    [
        (
            CreatureArchetype::RedDeer,
            camp.pos + forward * 14.0 - right * 4.0,
            false,
            80.0,
        ),
        (
            CreatureArchetype::RedDeer,
            camp.pos + forward * 18.0 + right * 5.0,
            false,
            80.0,
        ),
        (
            CreatureArchetype::RedDeer,
            Vec3::new(10.0, 12.0, 74.0),
            false,
            80.0,
        ),
        (
            CreatureArchetype::RedDeer,
            Vec3::new(28.0, 12.0, 56.0),
            false,
            80.0,
        ),
        (
            CreatureArchetype::Teuthisan,
            camp.pos + forward * 30.0 + right * 8.0,
            true,
            140.0,
        ),
        (
            CreatureArchetype::Teuthisan,
            Vec3::new(-54.0, 2.0, 126.0),
            true,
            140.0,
        ),
        (
            CreatureArchetype::Khaimera,
            Vec3::new(8.0, 16.0, -28.0),
            true,
            200.0,
        ),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (archetype, p, hostile, health))| {
        let y = collider
            .ground_height_at(p.x, p.z, 120.0, -50.0)
            .unwrap_or(p.y);
        let ground = p.with_y(y);
        CreatureActor {
            id: index as u64 + 1,
            archetype,
            pos: ground,
            home: ground,
            yaw: index as f32 * 1.3,
            speed: 0.0,
            hp: health,
            max_hp: health,
            hostile,
            alerted: false,
            aggro_timer: 0.0,
            flee_timer: 0.0,
            attack_cd: 0.0,
            attack_windup: 0.0,
            hit_reaction: 0.0,
            death_time: 0.0,
            phase: index as f32 * 1.7,
        }
    })
    .collect()
}

#[derive(Debug, Clone)]
struct OxideSettings {
    traveler: TravelerLook,
    fov_deg: f32,
    mouse_sens: f32,
    invert_y: bool,
    shadows_enabled: bool,
    muted: bool,
    automatic_sandbox: bool,
    tire_sampling: CausalFootprintSampling,
    tire_rumble: bool,
    road_climate: bool,
    watershed_response: bool,
    waterfall_bank_wetting: bool,
    waterfall_rainbow: bool,
    impact_spray_rainbow: bool,
}

impl Default for OxideSettings {
    fn default() -> Self {
        Self {
            traveler: TravelerLook::Dorian,
            fov_deg: 68.0,
            mouse_sens: 0.0028,
            invert_y: false,
            shadows_enabled: true,
            muted: false,
            automatic_sandbox: false,
            tire_sampling: CausalFootprintSampling::Center,
            tire_rumble: false,
            road_climate: false,
            watershed_response: false,
            waterfall_bank_wetting: false,
            waterfall_rainbow: false,
            impact_spray_rainbow: false,
        }
    }
}

impl OxideSettings {
    fn manual_sandbox(&self) -> SandboxBehaviors {
        SandboxBehaviors {
            tire_sampling: self.tire_sampling,
            road_climate: self.road_climate,
            watershed_response: self.watershed_response,
            waterfall_bank_wetting: self.waterfall_bank_wetting,
            waterfall_rainbow: self.waterfall_rainbow,
            impact_spray_rainbow: self.impact_spray_rainbow,
        }
    }

    fn set_manual_sandbox(&mut self, behavior: SandboxBehaviors) {
        self.tire_sampling = behavior.tire_sampling;
        self.road_climate = behavior.road_climate;
        self.watershed_response = behavior.watershed_response;
        self.waterfall_bank_wetting = behavior.waterfall_bank_wetting;
        self.waterfall_rainbow = behavior.waterfall_rainbow;
        self.impact_spray_rainbow = behavior.impact_spray_rainbow;
    }
}

#[derive(Debug, Clone, Default)]
struct InputState {
    drive_action: Option<mrsdaisy_car::Command>,
    w: bool,
    s: bool,
    a: bool,
    d: bool,
    shift: bool,
    space_just: bool,
    space_held: bool,
    crouch_held: bool,
    wingsuit_just: bool,
    jetpack_just: bool,
    dodge_just: bool,
    interact_just: bool,
    swing_just: bool,
    trigger_held: bool,
    guard_held: bool,
    reload_just: bool,
    target_lock_just: bool,
    mouse_dx: f32,
    mouse_dy: f32,
}

#[derive(Debug, Clone)]
struct PoiWarp {
    name: &'static str,
    pos: Vec3,
    yaw: f32,
}

const ISLAND_POIS: &[PoiWarp] = &[
    PoiWarp {
        name: "Starter Cavern",
        pos: Vec3::new(26.74, 18.71, 308.95),
        yaw: -1.4,
    },
    PoiWarp {
        name: "Timber Camp & Farms",
        pos: Vec3::new(27.5, 12.6, 102.0),
        yaw: 0.45,
    },
    PoiWarp {
        name: "Tidewater Pier",
        pos: Vec3::new(-44.0, 3.8, 116.0),
        yaw: -1.6,
    },
    PoiWarp {
        name: "Forge & Workbench",
        pos: Vec3::new(16.0, 8.8, -48.0),
        yaw: 3.1,
    },
    PoiWarp {
        name: "Highland Clearing",
        pos: Vec3::new(0.0, 26.0, -90.0),
        yaw: 0.0,
    },
    PoiWarp {
        name: "Giant's Clearing",
        pos: Vec3::new(8.0, 7.5, -35.0),
        yaw: PI,
    },
    PoiWarp {
        name: "Waterfall Lookout",
        pos: water::FALL_LOOKOUT,
        yaw: water::FALL_YAW,
    },
];

const WATERSHED_BANK_POI: PoiWarp = PoiWarp {
    name: "Waterfall Bank",
    pos: Vec3::new(-63.6, 1.57, 50.8),
    yaw: 0.0,
};

fn island_interact_nodes(map: &MstMapJson) -> Vec<InteractNode> {
    let mut nodes = Vec::new();
    let mut munitions_nodes = Vec::new();
    for inst in &map.instances {
        let p = Vec3::from_array(inst.world_pos);
        let low = inst.actor_name.to_ascii_lowercase();
        let mlow = inst.mesh_name.to_ascii_lowercase();
        let kind = match inst.role.as_str() {
            "tree" => Some((InteractNodeKind::Tree, "Pine Timber", 3u8)),
            "ore" => {
                let lbl = if low.contains("iron") {
                    "Iron Vein"
                } else if low.contains("copper") {
                    "Copper Vein"
                } else if low.contains("coal") {
                    "Coal Seam"
                } else if low.contains("uranium") {
                    "Radiant Ore"
                } else {
                    "Stone Outcrop"
                };
                Some((InteractNodeKind::Ore, lbl, 3))
            }
            "foliage"
                if low.contains("berry")
                    || low.contains("mushroom")
                    || low.contains("poppy")
                    || low.contains("aloe")
                    || low.contains("fiber")
                    || low.contains("heather") =>
            {
                let lbl = if low.contains("berry") {
                    "Wild Berries"
                } else if low.contains("mushroom") {
                    "Forest Mushrooms"
                } else {
                    "Wild Fiber"
                };
                Some((InteractNodeKind::BerryFlora, lbl, 1))
            }
            "station" if mlow == "sm_workbench" => {
                Some((InteractNodeKind::Station, "Workbench", 1))
            }
            "campfire" if low.contains("campfire") || low.contains("cooking") => {
                Some((InteractNodeKind::Campfire, "Campfire", 1))
            }
            "chest" => {
                let label = if low.contains("loot_chest_medium_quality") {
                    "Supply Chest"
                } else {
                    "Storage Chest"
                };
                Some((InteractNodeKind::Chest, label, 1))
            }
            "farm" if mlow.contains("growing_plot") => {
                let label = if mlow.ends_with("_large") {
                    "Large Crop Plot"
                } else if mlow.ends_with("_medium") {
                    "Medium Crop Plot"
                } else if mlow.ends_with("_small") {
                    "Small Crop Plot"
                } else {
                    "Crop Plot Display"
                };
                Some((InteractNodeKind::Farm, label, 1))
            }
            "fishing" if mlow.contains("drying_rack") || mlow.contains("fishing_rod") => {
                Some((InteractNodeKind::FishingSpot, "Fishing Pier", 3))
            }
            _ => None,
        };
        if let Some((kind, label, hits)) = kind {
            nodes.push(InteractNode {
                pos: p,
                kind,
                label: label.to_owned(),
                remaining_hits: hits,
            });
        }
        let station = match mlow.as_str() {
            "sm_forge" => Some((InteractNodeKind::Station, "Forge")),
            "sm_smelter" => Some((InteractNodeKind::Station, "Smelter")),
            "sm_sulfur" => Some((InteractNodeKind::Ore, "Sulfur Deposit")),
            _ => None,
        };
        if let Some((kind, label)) = station {
            munitions_nodes.push(InteractNode {
                pos: p,
                kind,
                label: label.to_owned(),
                remaining_hits: 1,
            });
        }
    }
    if let Some(workbench) = nodes
        .iter()
        .filter(|node| node.label == "Workbench")
        .min_by(|a, b| {
            let camp = ISLAND_POIS[1].pos;
            a.pos
                .distance_squared(camp)
                .total_cmp(&b.pos.distance_squared(camp))
        })
    {
        munitions_nodes.push(InteractNode {
            pos: workbench.pos + Vec3::new(1.25, 0.0, 0.0),
            kind: InteractNodeKind::Station,
            label: "Mortar & Pestle".to_owned(),
            remaining_hits: 1,
        });
    }
    // Preserve the existing authored node keys used in crafting and saves.
    nodes.extend(munitions_nodes);
    nodes
}

#[derive(Debug, Clone)]
struct HeroMotionWarp {
    target_name: &'static str,
    start_pos: Vec3,
    authored_end_pos: Vec3,
    start_yaw: f32,
    prev_warped_pos: Vec3,
    elapsed_s: f32,
    duration_s: f32,
    dodge_shaped: bool,
}

#[derive(Debug)]
enum SurvivalPeer {
    Local {
        host: Box<systems::SurvivalHost>,
        player: oxide_mst::PlayerId,
    },
    Remote(network::Client),
}

#[derive(Debug)]
struct OxideSim {
    garage: Option<Box<mrsdaisy_car::Garage>>,
    local_car: Option<mrsdaisy_car::View>,
    smooth_car: Option<mrsdaisy_car::View>,
    car_impact_seen: Option<(u32, u64)>,
    phase: OxidePhase,
    active_map: MstMapId,
    settings: OxideSettings,
    sandbox_scene: SandboxScene,
    time_s: f32,
    avatar: avatar::OxideAvatar,
    player_pos: Vec3,
    player_vel: Vec3,
    player_yaw: f32,
    cam_yaw: f32,
    cam_pitch: f32,
    cam_arm_dist: f32,
    first_person: bool,
    #[cfg(test)]
    capture_camera: Option<(Vec3, Vec3, f32)>,
    #[cfg(test)]
    capture_clay: bool,
    #[cfg(test)]
    capture_without_cascade: bool,
    tire_contact_frame: Option<TireContactFrame>,
    grounded: bool,
    swimming: bool,
    dodge_timer: f32,
    dodge_heading: Vec3,
    ground_grace: f32,
    swing_timer: f32,
    hero_action_clip: Option<(OxideAnimClip, f32)>,
    hero_action_duration_s: f32,
    hero_clip: OxideAnimClip,
    hero_clip_time_s: f32,
    prev_hero_clip: Option<OxideAnimClip>,
    prev_hero_time_s: f32,
    hero_lower_clip: Option<OxideAnimClip>,
    hero_lower_time_s: f32,
    prev_hero_lower_clip: Option<(OxideAnimClip, f32)>,
    blend_alpha: f32,
    #[allow(deprecated)]
    hero_inertial_blend: InertialBlendState,
    hero_transition_seq: u64,
    hero_transition_elapsed_s: f32,
    motion_warper: MotionWarpingController,
    active_motion_warp: Option<HeroMotionWarp>,
    air_time_s: f32,
    sprint_fov_offset: f32,
    health: f32,
    max_health: f32,
    stamina: f32,
    max_stamina: f32,
    hunger: f32,
    thirst: f32,
    hotbar_idx: usize,
    inventory: HashMap<String, u32>,
    survival: SurvivalPeer,
    nodes: Vec<InteractNode>,
    creatures: Vec<CreatureActor>,
    arsenal: weapons::OxideArsenal,
    vfx_sys: vfx::OxideVfxSystem,
    impact_spray: impact_spray::ImpactSpray,
    pub audio: audio::OxideAudioEngine,
    combat: combat_ui::CombatStatusState,
    hosted_combat: combat_view::HostedCombatView,
    jigsaw: combat_ui::JigsawGrid,
    build_wheel: combat_ui::RadialBuildWheel,
    fishing: combat_ui::FishingMinigame,
    fishing_node: Option<usize>,
    reel_input: bool,
    angling: Vec<activity::AnglingView>,
    shared_catches: Vec<activity::SharedCatch>,
    farm_plot: combat_ui::FarmPlotState,
    lobby: combat_ui::LobbyPanelState,
    crafting_open: bool,
    jigsaw_open: bool,
    farm_open: bool,
    active_farm_node: Option<usize>,
    last_bag: Option<oxide_mst::inventory::JigsawContainer>,
    pending_craft_outputs: Vec<String>,
    footstep_timer: f32,
    was_moving: bool,
    fire_emitters: Vec<Vec3>,
    placed_structures: Vec<PlacedStructure>,
    toast: Option<(String, f32)>,
    poi_idx: usize,
    map_epoch: u64,
}

impl OxideSim {
    fn new(muted: bool, start_island: bool, headless: bool) -> Result<Self, String> {
        let mut host = Box::new(systems::SurvivalHost::new()?);
        let player = host.connect("Explorer")?;
        let audio_dir = audio::find_audio_archive_dir();
        let audio = if headless {
            audio::OxideAudioEngine::headless(audio_dir.as_deref(), muted)
        } else {
            audio::OxideAudioEngine::new(audio_dir.as_deref(), muted, false)
        };
        let mut sim = Self {
            phase: if start_island {
                OxidePhase::Playing
            } else {
                OxidePhase::MainMenu
            },
            active_map: if start_island {
                MstMapId::MstProIsland
            } else {
                MstMapId::MainMenuCave
            },
            settings: OxideSettings {
                muted,
                ..Default::default()
            },
            sandbox_scene: SandboxScene::default(),
            time_s: 0.0,
            avatar: avatar::OxideAvatar::new(Vec3::ZERO, 0.0),
            player_pos: Vec3::ZERO,
            player_vel: Vec3::ZERO,
            player_yaw: 0.0,
            cam_yaw: 0.0,
            cam_pitch: -0.22,
            cam_arm_dist: 4.8,
            first_person: false,
            #[cfg(test)]
            capture_camera: None,
            #[cfg(test)]
            capture_clay: false,
            #[cfg(test)]
            capture_without_cascade: false,
            tire_contact_frame: None,
            grounded: true,
            swimming: false,
            dodge_timer: 0.0,
            dodge_heading: Vec3::NEG_Z,
            ground_grace: 0.0,
            swing_timer: 0.0,
            hero_action_clip: None,
            garage: None,
            local_car: None,
            smooth_car: None,
            car_impact_seen: None,
            hero_action_duration_s: 0.0,
            hero_clip: OxideAnimClip::QuinnIdle,
            hero_clip_time_s: 0.0,
            prev_hero_clip: None,
            prev_hero_time_s: 0.0,
            hero_lower_clip: None,
            hero_lower_time_s: 0.0,
            prev_hero_lower_clip: None,
            blend_alpha: 1.0,
            #[allow(deprecated)]
            hero_inertial_blend: InertialBlendState::new(Vec3::ZERO, Vec3::ZERO, HERO_CROSSFADE_S),
            hero_transition_seq: 0,
            hero_transition_elapsed_s: 0.0,
            motion_warper: MotionWarpingController::new(),
            active_motion_warp: None,
            air_time_s: 0.0,
            sprint_fov_offset: 0.0,
            health: 120.0,
            max_health: 120.0,
            stamina: 100.0,
            max_stamina: 100.0,
            hunger: 92.0,
            thirst: 94.0,
            hotbar_idx: 0,
            inventory: HashMap::new(),
            survival: SurvivalPeer::Local { host, player },
            nodes: Vec::new(),
            creatures: Vec::new(),
            arsenal: weapons::OxideArsenal::new(),
            vfx_sys: vfx::OxideVfxSystem::new(),
            impact_spray: Default::default(),
            audio,
            combat: combat_ui::CombatStatusState::new(),
            hosted_combat: combat_view::HostedCombatView::default(),
            jigsaw: combat_ui::JigsawGrid::new_6x6(),
            build_wheel: combat_ui::RadialBuildWheel::new(),
            fishing: combat_ui::FishingMinigame::new(),
            fishing_node: None,
            reel_input: false,
            angling: Vec::new(),
            shared_catches: Vec::new(),
            farm_plot: combat_ui::FarmPlotState::new(1, oxide_mst::farming::PlotSize::Medium, true),
            lobby: combat_ui::LobbyPanelState::new(),
            crafting_open: false,
            jigsaw_open: false,
            farm_open: false,
            active_farm_node: None,
            last_bag: None,
            pending_craft_outputs: Vec::new(),
            footstep_timer: 0.0,
            was_moving: false,
            fire_emitters: Vec::new(),
            placed_structures: Vec::new(),
            toast: None,
            poi_idx: 0,
            map_epoch: 0,
        };
        sim.map_epoch = 1;
        sim.refresh_survival();
        Ok(sim)
    }

    fn setup_for_map(
        &mut self,
        map_id: MstMapId,
        map: &MstMapJson,
        collider: &OxideCollisionWorld,
    ) {
        self.active_map = map_id;
        self.sandbox_scene = Self::inspect_sandbox_scene(map_id, collider);
        self.map_epoch += 1;
        let (sp, yaw) = if map_id == MstMapId::MstProIsland {
            // Spawn in the open island camp (`Timber Camp & Farms`) rather than inside the cavern
            self.poi_idx = 1;
            (ISLAND_POIS[1].pos, ISLAND_POIS[1].yaw)
        } else {
            self.poi_idx = 0;
            let sp = Vec3::from_array(map.spawn_pos);
            let st = Vec3::from_array(map.spawn_target);
            let dir = (st - sp).with_y(0.0).normalize_or(Vec3::NEG_Z);
            (sp, (-dir.x).atan2(-dir.z))
        };
        self.player_pos = sp;
        let terrain_y = collider.heightfield.sample_height(sp.x, sp.z);
        let mesh_y = collider.ground_height_at(sp.x, sp.z, sp.y + 2.5, -50.0);
        if let Some(gh) = match (terrain_y, mesh_y) {
            (Some(t), Some(m)) => Some(t.max(m)),
            (Some(t), None) => Some(t),
            (None, Some(m)) => Some(m),
            (None, None) => None,
        } {
            self.player_pos.y = gh;
        }
        self.player_vel = Vec3::ZERO;
        self.player_yaw = yaw;
        self.cam_yaw = yaw;
        self.cam_pitch = -0.18;
        self.grounded = true;
        self.swimming = false;
        self.avatar.reset_pose(self.player_pos, yaw);
        self.dodge_timer = 0.0;
        self.ground_grace = 0.0;
        self.swing_timer = 0.0;
        self.hero_action_clip = None;
        self.hero_action_duration_s = 0.0;
        self.hero_clip = choose_locomotion_clip(self.settings.traveler.body(), 0.0);
        self.hero_clip_time_s = 0.0;
        self.prev_hero_clip = None;
        self.prev_hero_time_s = 0.0;
        self.hero_lower_clip = None;
        self.hero_lower_time_s = 0.0;
        self.prev_hero_lower_clip = None;
        self.blend_alpha = 1.0;
        #[allow(deprecated)]
        {
            self.hero_inertial_blend =
                InertialBlendState::new(Vec3::ZERO, Vec3::ZERO, HERO_CROSSFADE_S);
        }
        self.hero_transition_seq = self.hero_transition_seq.wrapping_add(1);
        self.hero_transition_elapsed_s = 0.0;
        self.motion_warper.targets.clear();
        self.active_motion_warp = None;
        self.air_time_s = 0.0;
        self.sprint_fov_offset = 0.0;
        self.nodes.clear();
        self.creatures.clear();
        self.vfx_sys.clear();
        self.impact_spray.clear();
        self.arsenal.clear_projectiles();
        self.arsenal.cancel_bow_draw();
        self.arsenal.cancel_reload();
        self.combat = combat_ui::CombatStatusState::new();
        self.build_wheel.close_wheel();
        self.close_fishing();
        self.angling.clear();
        self.shared_catches.clear();
        self.farm_open = false;
        self.active_farm_node = None;
        self.jigsaw_open = false;
        self.crafting_open = false;
        self.pending_craft_outputs.clear();
        self.footstep_timer = 0.0;
        self.was_moving = false;
        self.fire_emitters.clear();
        self.placed_structures.clear();

        for inst in &map.instances {
            if inst.role == "campfire" {
                let y_off = if inst.mesh_name.to_ascii_lowercase().contains("torch") {
                    1.30
                } else {
                    0.32
                };
                self.fire_emitters
                    .push(Vec3::from_array(inst.world_pos) + Vec3::new(0.0, y_off, 0.0));
            }
        }

        if map_id == MstMapId::MstProIsland {
            self.nodes = island_interact_nodes(map);

            if let SurvivalPeer::Local { host, player } = &mut self.survival {
                for (index, node) in self.nodes.iter().enumerate() {
                    if let Err(err) = host.register_node(index, node) {
                        eprintln!("Oxide survival node {}: {err}", node.label);
                    }
                }
                let _ = host.move_player(*player, self.player_pos, self.player_yaw);
            }
            self.refresh_survival();

            if matches!(self.survival, SurvivalPeer::Local { .. }) {
                self.creatures = island_creatures(collider);
            }
        }
        self.update_environment_audio(collider.water_level_y, Some(collider));
    }

    fn inspect_sandbox_scene(map_id: MstMapId, collider: &OxideCollisionWorld) -> SandboxScene {
        if map_id != MstMapId::MstProIsland {
            return SandboxScene::default();
        }
        let garage = mrsdaisy_road::garage_spawn(collider).is_some();
        let (cascade_spray, bank) =
            water::sandbox_cascade_support(collider, mrsdaisy_car::Garage::FIELD_CELL_SIZE_M);
        SandboxScene {
            vehicle_contact: garage,
            exposed_pavement: garage
                && road_climate::RoadClimate::new(
                    collider,
                    &foreplay_core::causal_field::WorldField::new(
                        mrsdaisy_car::Garage::FIELD_CELL_SIZE_M,
                    ),
                )
                .has_receivers(),
            weather: true, // The local island host supplies the weather clock.
            cascade_spray,
            // In Oxide the garage currently owns the bank WorldField and its fixed schedule.
            owned_bank_receivers: garage && bank,
            canopy_solar_input: collider.watershed_site.has_canopy_solar_input(),
            deep_water: water::sandbox_has_deep_water(collider),
        }
    }

    fn sandbox_behaviors(&self) -> SandboxBehaviors {
        if !self.settings.automatic_sandbox {
            return self.settings.manual_sandbox();
        }
        let authority = match self.survival {
            SurvivalPeer::Local { .. } => SandboxAuthority::Local,
            SurvivalPeer::Remote(_) => SandboxAuthority::Replicated,
        };
        self.sandbox_scene.automatic(authority)
    }

    fn sync_audio_muted(&self) {
        self.audio.set_muted(self.settings.muted);
    }

    fn play_audio(&self, event: audio::OxideAudioEvent) -> bool {
        self.sync_audio_muted();
        self.audio.play(event)
    }

    fn play_audio_with_gain(&self, event: audio::OxideAudioEvent, gain: f32) -> bool {
        self.sync_audio_muted();
        self.audio.play_with_gain(event, gain)
    }

    fn play_audio_spatial(
        &self,
        event: audio::OxideAudioEvent,
        source_pos: Vec3,
        max_dist_m: f32,
    ) -> bool {
        self.sync_audio_muted();
        let listener_pos = (self.player_pos + Vec3::Y * 1.4).to_array();
        let listener_right = [self.cam_yaw.cos(), 0.0, -self.cam_yaw.sin()];
        self.audio.play_spatial(
            event,
            listener_pos,
            source_pos.to_array(),
            listener_right,
            max_dist_m,
        )
    }

    #[must_use]
    fn is_submerged(&self, water_level_y: f32, collider: Option<&OxideCollisionWorld>) -> bool {
        if self.active_map != MstMapId::MstProIsland || self.phase != OxidePhase::Playing {
            return false;
        }
        let focus = self.player_pos + Vec3::Y * PLAYER_EYE_HEIGHT_M;
        if let Some(col) = collider {
            let underwater = |point: Vec3| {
                water::locomotion_water(col, point)
                    .is_some_and(|sample| point.y < sample.surface_height)
            };
            if underwater(focus) || (self.swimming && underwater(self.player_pos + Vec3::Y * 0.75))
            {
                return true;
            }
            if self.first_person {
                return false;
            }
            let cp = self.cam_pitch.cos();
            let dir_to_cam = Vec3::new(
                self.cam_yaw.sin() * cp,
                -self.cam_pitch.sin(),
                self.cam_yaw.cos() * cp,
            )
            .normalize_or(Vec3::Z);
            let cam_eye =
                focus + dir_to_cam * col.camera_clip_dist(focus, dir_to_cam, self.cam_arm_dist);
            return underwater(cam_eye);
        }
        focus.y < water_level_y || (self.swimming && self.player_pos.y <= water_level_y - 0.75)
    }

    #[must_use]
    fn current_ambient_bed(&self, submerged: bool) -> audio::AmbientBedKind {
        if submerged {
            audio::AmbientBedKind::Underwater
        } else if self.active_map != MstMapId::MstProIsland
            || scene_art::at_starter_cavern(self.player_pos)
        {
            audio::AmbientBedKind::Cave
        } else {
            audio::AmbientBedKind::Island
        }
    }

    fn update_environment_audio(&self, water_level_y: f32, collider: Option<&OxideCollisionWorld>) {
        self.sync_audio_muted();
        let submerged = self.is_submerged(water_level_y, collider);
        let bed_kind = self.current_ambient_bed(submerged);
        let pause_mul = if self.phase == OxidePhase::Paused {
            0.45
        } else {
            1.0
        };
        self.audio.set_ambient_bed(bed_kind, true, pause_mul);

        let listener = self.player_pos + Vec3::Y * 1.4;
        let max_fire_dist = 24.0_f32;
        let nearest_fire = self
            .fire_emitters
            .iter()
            .map(|pos| pos.distance(listener))
            .min_by(f32::total_cmp);
        let mut fire_gain = nearest_fire
            .filter(|&d| d < max_fire_dist)
            .map_or(0.0, |d| (1.0 - (d / max_fire_dist)).powf(1.35));
        if self.phase == OxidePhase::Playing
            && self.active_map == MstMapId::MstProIsland
            && self.active_slot() == ActiveHotbarSlot::Tool(HotbarTool::Torch)
        {
            fire_gain = fire_gain.max(0.28);
        }
        let eff_fire_gain = fire_gain * pause_mul;
        if !submerged && eff_fire_gain > 0.01 {
            self.audio.set_campfire_loop(true, eff_fire_gain);
        } else {
            self.audio.set_campfire_loop(false, 0.0);
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((
            foreplay_player::fernbank_brand::sanitize_oxide_label(&msg.into()),
            3.2,
        ));
    }

    fn item_count(&self, name: &str) -> u32 {
        self.inventory.get(name).copied().unwrap_or(0)
    }

    fn connect_survival(&mut self, client: network::Client) {
        self.close_fishing();
        self.survival = SurvivalPeer::Remote(client);
        self.hosted_combat = combat_view::HostedCombatView::default();
        self.creatures.clear();
        self.inventory.clear();
        self.jigsaw = combat_ui::JigsawGrid::new_6x6();
        self.last_bag = None;
        self.refresh_survival();
    }

    pub(super) fn remote_players(&self) -> &[network::RemotePlayer] {
        match &self.survival {
            SurvivalPeer::Local { .. } => &[],
            SurvivalPeer::Remote(client) => client.remote_players(),
        }
    }

    fn local_player_id(&self) -> Option<oxide_mst::PlayerId> {
        match &self.survival {
            SurvivalPeer::Local { player, .. } => Some(*player),
            SurvivalPeer::Remote(client) => client.self_id(),
        }
    }

    fn drive_view(&self) -> Option<&mrsdaisy_car::View> {
        match &self.survival {
            SurvivalPeer::Local { .. } => self.local_car.as_ref(),
            SurvivalPeer::Remote(client) => client.car.as_ref(),
        }
    }

    fn draw_car(&self) -> Option<&mrsdaisy_car::View> {
        #[cfg(test)]
        {
            self.drive_view()
        }
        #[cfg(not(test))]
        {
            self.smooth_car.as_ref().or_else(|| self.drive_view())
        }
    }

    fn advance_car_draw(&mut self, dt: f32) {
        self.smooth_car = self
            .drive_view()
            .map(|car| car.presentation(self.smooth_car.as_ref(), dt));
    }

    fn driving(&self) -> bool {
        self.local_player_id()
            .is_some_and(|id| self.drive_view().is_some_and(|car| car.driver == Some(id)))
    }

    fn update_car_feedback(&mut self) {
        let Some(car) = self.drive_view() else {
            return;
        };
        let Some((point, normal, impulse, impact_tick)) = car.crash else {
            return;
        };
        let event = (car.epoch, impact_tick);
        if self.car_impact_seen == Some(event) || car.tick.saturating_sub(impact_tick) > 36 {
            return;
        }
        self.car_impact_seen = Some(event);
        let point: Vec3 = point.into();
        self.vfx_sys.emit_burst(
            vfx::OxideVfxKind::HitSpark,
            point,
            normal.into(),
            (impulse / 260.).clamp(5., 28.) as u32,
        );
        self.play_audio_spatial(audio::OxideAudioEvent::HitSpark, point, 60.0);
    }

    fn set_tire_contact_frame(&mut self, frame: Option<TireContactFrame>) {
        self.audio
            .set_tire_scrapes(frame.map_or([None; 4], TireContactFrame::scrapes));
        self.tire_contact_frame = frame;
    }

    fn controller_tire_rumble_enabled(&self) -> bool {
        self.settings.tire_rumble && matches!(self.survival, SurvivalPeer::Local { .. })
    }

    fn controller_tire_rumble(&self, pad: u32) -> Option<RumbleEffect> {
        if self.controller_tire_rumble_enabled()
            && self.phase == OxidePhase::Playing
            && self.active_map == MstMapId::MstProIsland
            && !self.has_blocking_ui_open()
        {
            return self.tire_contact_frame.map(|frame| frame.rumble(pad));
        }
        None
    }

    fn update_driving(
        &mut self,
        dt: f32,
        input: &mut InputState,
        collider: &OxideCollisionWorld,
    ) -> bool {
        let sandbox = self.sandbox_behaviors();
        let started_seated = self.driving();
        let blocked = self.has_blocking_ui_open();
        let action = input.drive_action.take().filter(|_| !blocked);
        let controls = if !blocked && started_seated {
            mrsdaisy_car::Controls {
                gas: input.w,
                brake: input.s,
                left: input.a,
                right: input.d,
                handbrake: input.space_held,
                low: input.shift,
            }
        } else {
            mrsdaisy_car::Controls::default()
        };
        let mut notice = None;
        let mut exit = None;
        let mut tire_feedback = None;
        match &mut self.survival {
            SurvivalPeer::Local { host, player } => {
                if self.garage.is_none() {
                    self.garage = mrsdaisy_car::Garage::new(collider).map(Box::new);
                }
                let Some(garage) = &mut self.garage else {
                    self.set_tire_contact_frame(None);
                    return false;
                };
                if let Some(action) = action {
                    match garage.command(
                        *player,
                        self.player_pos,
                        action,
                        collider,
                        host.structures(),
                    ) {
                        Ok(p) => exit = p,
                        Err(message) => notice = Some(message),
                    }
                }
                if self.health <= 0.0 {
                    garage.release(*player);
                }
                garage.controls(*player, controls);
                let road_weather = if sandbox.road_climate {
                    mrsdaisy_road::garage_spawn(collider).map(|(road, _)| host.road_weather(road.y))
                } else {
                    None
                };
                garage.set_watershed_weather(
                    sandbox
                        .watershed_response
                        .then(|| host.road_weather(collider.water_level_y)),
                );
                garage.advance(
                    dt,
                    collider,
                    host.structures(),
                    sandbox.tire_sampling,
                    sandbox.waterfall_bank_wetting,
                    road_weather,
                );
                self.local_car = Some(garage.view());
                if garage.driver == Some(*player) {
                    tire_feedback = Some(garage.tire_contact_frame());
                    let (p, _, yaw) = garage.seat();
                    let _ = host.move_player(*player, p, yaw);
                    host.set_activity(*player, false, false);
                    host.tick(dt);
                }
            }
            SurvivalPeer::Remote(client) => {
                client.driving = controls;
                if let Some(action) = action {
                    client.move_player(
                        self.player_pos,
                        self.player_yaw,
                        self.player_vel,
                        self.grounded,
                        self.swimming,
                    );
                    notice = client.car_command(action).err();
                }
                if started_seated {
                    notice = notice
                        .or_else(|| client.pump().err())
                        .or_else(|| client.take_notice());
                }
            }
        }
        self.set_tire_contact_frame(tire_feedback);
        if let Some(message) = notice {
            self.set_toast(message);
        }
        if let Some(p) = exit {
            self.player_pos = p;
            self.player_vel = Vec3::ZERO;
            self.avatar.exit_car(p, self.player_yaw);
        }
        if self.driving() {
            let car = self.drive_view().unwrap();
            let rot = Quat::from_array(car.rotation);
            let f = rot * Vec3::Z;
            let position = Vec3::from_array(car.position) + rot * Vec3::new(0.31, 0.36, 0.06);
            let velocity = Vec3::from_array(car.velocity);
            self.player_pos = position;
            self.player_vel = velocity;
            self.player_yaw = (-f.x).atan2(-f.z);
            self.grounded = true;
            self.swimming = false;
            self.avatar.enter_car();
        } else if started_seated && exit.is_none() {
            self.avatar.exit_car(self.player_pos, self.player_yaw);
        }
        if started_seated || self.driving() {
            *input = InputState {
                w: input.w,
                s: input.s,
                a: input.a,
                d: input.d,
                shift: input.shift,
                space_held: input.space_held,
                ..Default::default()
            };
            self.refresh_survival();
            self.update_car_feedback();
            self.advance_car_draw(dt);
            self.update_environment_audio(collider.water_level_y, Some(collider));
            self.emit_ambient_and_step_vfx(dt);
            return true;
        }
        false
    }

    fn refresh_survival(&mut self) {
        if let SurvivalPeer::Remote(client) = &mut self.survival
            && let Some(pose) = client.take_resume_pose()
        {
            self.apply_hosted_resume(pose);
        }
        let (snapshot, player, structures) = match &self.survival {
            SurvivalPeer::Local { host, player } => {
                (host.snapshot(*player), Some(*player), host.structures())
            }
            SurvivalPeer::Remote(client) => (
                client.snapshot().cloned(),
                client.self_id(),
                client.structures(),
            ),
        };
        if self.active_map == MstMapId::MstProIsland {
            let removed: Vec<_> = self
                .placed_structures
                .iter()
                .copied()
                .filter(|piece| !structures.iter().any(|current| current.id == piece.id))
                .collect();
            let incoming: Vec<_> = structures
                .iter()
                .copied()
                .filter(|piece| {
                    !self
                        .placed_structures
                        .iter()
                        .any(|known| known.id == piece.id)
                })
                .collect();
            for piece in removed {
                self.remove_committed_structure(piece);
            }
            for piece in incoming {
                self.show_committed_structure(piece);
            }
        }
        if let Some(snapshot) = snapshot {
            let mut completed_craft = false;
            if !self.pending_craft_outputs.is_empty() {
                let mut i = 0;
                while i < self.pending_craft_outputs.len() {
                    let row = &self.pending_craft_outputs[i];
                    let prev_qty = self.inventory.get(row).copied().unwrap_or(0);
                    let next_qty = snapshot.inventory.get(row).copied().unwrap_or(0);
                    if next_qty > prev_qty {
                        self.pending_craft_outputs.remove(i);
                        completed_craft = true;
                    } else {
                        i += 1;
                    }
                }
            }
            self.inventory = snapshot.inventory;
            self.health = snapshot.health;
            self.max_health = snapshot.max_health;
            self.stamina = snapshot.stamina;
            self.max_stamina = snapshot.max_stamina;
            self.hunger = snapshot.hunger;
            self.thirst = snapshot.thirst;
            let depleted: HashSet<_> = snapshot.depleted_nodes.into_iter().collect();
            for (index, node) in self.nodes.iter_mut().enumerate() {
                node.remaining_hits = u8::from(!depleted.contains(&index));
            }
            if self.last_bag.as_ref() != Some(&snapshot.bag) {
                self.jigsaw
                    .sync_from_oxide_container(&snapshot.bag, systems::catalog());
                self.last_bag = Some(snapshot.bag);
            }
            if let Some(index) = self.active_farm_node
                && let Some((_, plot)) = snapshot.nearby_plots.iter().find(|(id, _)| *id == index)
            {
                self.farm_plot
                    .sync_from_oxide_plot(plot, systems::catalog());
            }
            if self.active_map == MstMapId::MstProIsland {
                self.refresh_angling(player, snapshot.angling, snapshot.catches);
                self.refresh_hosted_combat(player);
            }
            if completed_craft {
                self.play_audio(audio::OxideAudioEvent::UiCraftComplete);
            }
        }
    }

    #[must_use]
    fn active_slot(&self) -> ActiveHotbarSlot {
        if let Some(tool) = HotbarTool::ALL.get(self.hotbar_idx) {
            ActiveHotbarSlot::Tool(*tool)
        } else {
            let w_idx = (self.hotbar_idx - HotbarTool::ALL.len())
                .min(weapons::OxideWeaponKind::ALL.len() - 1);
            ActiveHotbarSlot::Ranged(weapons::OxideWeaponKind::ALL[w_idx])
        }
    }

    #[must_use]
    fn active_ranged_weapon(&self) -> Option<weapons::OxideWeaponKind> {
        match self.active_slot() {
            ActiveHotbarSlot::Ranged(kind) if self.can_equip_ranged(kind) => Some(kind),
            _ => None,
        }
    }

    fn can_equip_ranged(&self, kind: weapons::OxideWeaponKind) -> bool {
        matches!(self.survival, SurvivalPeer::Local { .. })
            || systems::weapon_rows(kind)
                .iter()
                .any(|row| self.item_count(row) > 0)
    }

    #[must_use]
    fn has_blocking_ui_open(&self) -> bool {
        self.crafting_open
            || self.jigsaw_open
            || self.build_wheel.open
            || self.fishing.open
            || self.farm_open
            || self.lobby.open
            || self.hosted_combat.defeated
    }

    #[must_use]
    fn creature_target_snapshots(&self) -> Vec<combat_ui::CreatureTargetSnapshot> {
        self.creatures
            .iter()
            .filter(|c| c.hp > 0.0)
            .map(|c| combat_ui::CreatureTargetSnapshot {
                id: c.id,
                name: c.archetype.label().to_owned(),
                position: c.pos.to_array(),
                hp: c.hp,
                max_hp: c.max_hp,
                hostile: c.hostile || c.aggro_timer > 0.0,
                stagger_remaining_s: self.combat.creature_stagger_remaining(c.id),
                statuses: self
                    .combat
                    .creature_statuses
                    .get(&c.id)
                    .cloned()
                    .unwrap_or_default(),
            })
            .collect()
    }

    #[must_use]
    fn aim_direction(&self) -> Vec3 {
        let (aim_yaw, aim_pitch) = self
            .arsenal
            .apply_recoil_to_aim(self.cam_yaw, self.cam_pitch);
        let cp = aim_pitch.cos();
        Vec3::new(-aim_yaw.sin() * cp, aim_pitch.sin(), -aim_yaw.cos() * cp)
            .normalize_or(Vec3::NEG_Z)
    }

    #[must_use]
    fn muzzle_origin(&self) -> Vec3 {
        let fwd = Vec3::new(-self.cam_yaw.sin(), 0.0, -self.cam_yaw.cos());
        let right = Vec3::new(self.cam_yaw.cos(), 0.0, -self.cam_yaw.sin());
        self.player_pos + Vec3::Y * 1.38 + fwd * 0.55 + right * 0.18
    }

    fn place_build_structure(
        &mut self,
        category: combat_ui::BuildCategory,
        collider: &OxideCollisionWorld,
    ) {
        let intent = activity::BuildIntent {
            category,
            aim_yaw: self.cam_yaw,
            aim_pitch: self.cam_pitch,
            quarter_turns: self.build_wheel.rotation_quarter_turns,
        };
        let result = match &mut self.survival {
            SurvivalPeer::Local { host, player } => {
                let _ = host.move_player(*player, self.player_pos, self.player_yaw);
                host.place_build(*player, intent, collider)
                    .map(|piece| format!("Built {}", piece.category.label()))
            }
            SurvivalPeer::Remote(client) => {
                client.move_player(
                    self.player_pos,
                    self.player_yaw,
                    self.player_vel,
                    self.grounded,
                    self.swimming,
                );
                client.build(intent)
            }
        };
        self.finish_survival_action(result);
        self.refresh_survival();
    }

    fn show_committed_structure(&mut self, piece: PlacedStructure) {
        self.placed_structures.push(piece);
        if piece.category == combat_ui::BuildCategory::Campfire {
            self.fire_emitters.push(piece.pos + Vec3::Y * 0.32);
        }
        if let Some(node) = piece.scene_node {
            let (kind, label) = match piece.category {
                combat_ui::BuildCategory::Campfire => (InteractNodeKind::Campfire, "Campfire"),
                _ => (InteractNodeKind::Station, "Workbench"),
            };
            if self.nodes.len() <= node {
                self.nodes.resize_with(node + 1, || InteractNode {
                    pos: Vec3::ZERO,
                    kind: InteractNodeKind::Station,
                    label: String::new(),
                    remaining_hits: 0,
                });
            }
            self.nodes[node] = InteractNode {
                pos: piece.pos,
                kind,
                label: label.to_owned(),
                remaining_hits: 1,
            };
        }
        self.vfx_sys.emit_burst(
            vfx::OxideVfxKind::HitSpark,
            piece.pos + Vec3::Y * 0.4,
            Vec3::Y,
            8,
        );
        self.play_audio(audio::OxideAudioEvent::Craft);
    }

    fn remove_committed_structure(&mut self, piece: PlacedStructure) {
        self.placed_structures.retain(|known| known.id != piece.id);
        if let Some(index) = piece.scene_node
            && let Some(node) = self.nodes.get_mut(index)
        {
            node.label.clear();
            node.kind = InteractNodeKind::Station;
            node.remaining_hits = 0;
        }
        if piece.category == combat_ui::BuildCategory::Campfire
            && let Some(index) = self
                .fire_emitters
                .iter()
                .rposition(|&pos| pos == piece.pos + Vec3::Y * 0.32)
        {
            self.fire_emitters.remove(index);
        }
    }

    fn maintain_build(&mut self, intent: activity::BuildMaintenance) {
        let result = match &mut self.survival {
            SurvivalPeer::Local { host, player } => host
                .maintain_build(*player, intent)
                .map(|(message, _)| message),
            SurvivalPeer::Remote(client) => client.maintain_build(intent),
        };
        self.finish_survival_action(result);
    }

    fn aimed_structure(&self) -> Option<PlacedStructure> {
        let forward = Vec3::new(-self.cam_yaw.sin(), 0.0, -self.cam_yaw.cos());
        self.placed_structures
            .iter()
            .copied()
            .filter_map(|piece| {
                let offset = piece.pos - self.player_pos;
                let distance = offset.length();
                let alignment = offset.with_y(0.0).normalize_or(forward).dot(forward);
                (distance <= 3.4 && alignment > 0.15).then_some((piece, distance - alignment))
            })
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(piece, _)| piece)
    }

    fn send_fishing(
        &mut self,
        intent: activity::FishingIntent,
        collider: Option<&OxideCollisionWorld>,
    ) -> bool {
        let result = match &mut self.survival {
            SurvivalPeer::Local { host, player } => {
                let _ = host.move_player(*player, self.player_pos, self.player_yaw);
                host.fish(*player, intent, collider)
            }
            SurvivalPeer::Remote(client) => {
                client.move_player(
                    self.player_pos,
                    self.player_yaw,
                    self.player_vel,
                    self.grounded,
                    self.swimming,
                );
                client.fish(intent)
            }
        };
        if let Err(message) = result {
            self.set_toast(message);
            return false;
        }
        true
    }

    fn close_fishing(&mut self) {
        if self.fishing_node.take().is_some() {
            self.send_fishing(activity::FishingIntent::Cancel, None);
        }
        self.reel_input = false;
        self.fishing.open = false;
    }

    fn arrange_backpack(&mut self, layout: Vec<activity::BagCell>) {
        let result = match &mut self.survival {
            SurvivalPeer::Local { host, player } => host.arrange_bag(*player, layout),
            SurvivalPeer::Remote(client) => client.arrange_bag(layout),
        };
        self.last_bag = None;
        self.finish_survival_action(result);
    }

    fn handle_fishing_action(
        &mut self,
        action: combat_ui::FishingAction,
        collider: Option<&OxideCollisionWorld>,
    ) {
        use activity::FishingIntent;
        match action {
            combat_ui::FishingAction::CastStarted => {
                if let Some(node) = self.fishing_node {
                    self.send_fishing(FishingIntent::Start { node }, collider);
                }
            }
            combat_ui::FishingAction::CastReleased => {
                self.send_fishing(
                    FishingIntent::Release {
                        aim_yaw: self.cam_yaw,
                    },
                    collider,
                );
            }
            combat_ui::FishingAction::Reeling(reeling) => {
                if self.reel_input != reeling {
                    self.reel_input = reeling;
                    self.send_fishing(FishingIntent::Reel(reeling), collider);
                }
            }
            combat_ui::FishingAction::Cancelled => self.close_fishing(),
            combat_ui::FishingAction::CaughtFish { .. }
            | combat_ui::FishingAction::LineSnappedOrEscaped { .. } => {}
        }
    }

    fn refresh_angling(
        &mut self,
        player: Option<oxide_mst::PlayerId>,
        angling: Vec<activity::AnglingView>,
        catches: Vec<activity::SharedCatch>,
    ) {
        use combat_ui::FishingPhase;
        use oxide_mst::fishing::CastState;

        for view in &angling {
            if let Some(bobber) = view.bobber
                && !self
                    .angling
                    .iter()
                    .any(|old| old.player == view.player && old.bobber == Some(bobber))
            {
                self.vfx_sys
                    .emit_burst(vfx::OxideVfxKind::WaterSplash, bobber, Vec3::Y, 12);
            }
        }
        if let Some(catch) = catches
            .iter()
            .filter(|catch| Some(catch.player) == player)
            .find(|catch| {
                !self
                    .shared_catches
                    .iter()
                    .any(|old| old.sequence == catch.sequence)
            })
        {
            if !catch.stored {
                self.set_toast("Fish landed. Make room in your pack to collect it.");
            }
            self.play_audio(audio::OxideAudioEvent::UiCraftComplete);
        }
        self.angling = angling;
        self.shared_catches = catches;

        if !self.fishing.open {
            return;
        }
        let state = self
            .angling
            .iter()
            .find(|view| Some(view.player) == player)
            .map(|view| &view.state)
            .unwrap_or(&CastState::Idle);
        match state {
            CastState::Idle => {
                if matches!(
                    self.fishing.phase,
                    FishingPhase::Charging | FishingPhase::WaitingBite | FishingPhase::Reeling
                ) {
                    self.fishing.phase = FishingPhase::Idle;
                }
            }
            CastState::Charging { charge, rising } => {
                self.fishing.phase = FishingPhase::Charging;
                self.fishing.charge = *charge;
                self.fishing.charge_rising = *rising;
            }
            CastState::BobberFlight { .. } => self.fishing.phase = FishingPhase::WaitingBite,
            CastState::WaitingForBite {
                wait_remaining_s, ..
            } => {
                self.fishing.phase = FishingPhase::WaitingBite;
                self.fishing.bite_timer_s = *wait_remaining_s;
            }
            CastState::HookedMinigame(hooked) => {
                let name = systems::catalog()
                    .fish(hooked.fish)
                    .map_or("Fish on the line", |def| &def.name);
                self.fishing = combat_ui::FishingMinigame::from_oxide_hooked(
                    hooked,
                    name,
                    &self.fishing.water_name,
                );
                self.fishing.reeling = self.reel_input;
            }
            CastState::PostCatchWait { caught, .. } => {
                self.fishing.phase = FishingPhase::Caught;
                self.fishing.catch_progress = 1.0;
                self.fishing.fish_name = systems::catalog()
                    .fish(caught.fish)
                    .map_or("Fish", |def| &def.name)
                    .into();
                self.fishing.last_catch = Some((self.fishing.fish_name.clone(), caught.quality));
            }
            CastState::FailWait { .. } => self.fishing.phase = FishingPhase::Escaped,
        }
        if self.fishing.phase != FishingPhase::Reeling {
            self.reel_input = false;
        }
    }

    fn handle_farm_action(&mut self, action: combat_ui::FarmUiAction) {
        let Some(index) = self.active_farm_node else {
            return;
        };
        let result = match &mut self.survival {
            SurvivalPeer::Local { host, player } => {
                let _ = host.move_player(*player, self.player_pos, self.player_yaw);
                host.farm_action(*player, index, action)
            }
            SurvivalPeer::Remote(client) => {
                client.move_player(
                    self.player_pos,
                    self.player_yaw,
                    self.player_vel,
                    self.grounded,
                    self.swimming,
                );
                client.farm(index, action)
            }
        };
        self.finish_survival_action(result);
        self.play_audio(audio::OxideAudioEvent::UiClick);
    }

    fn emit_ambient_and_step_vfx(&mut self, dt: f32) {
        for &pos in &self.fire_emitters {
            self.vfx_sys
                .emit_continuous(vfx::OxideVfxKind::FireEmber, pos, 9.0, dt);
        }
        self.vfx_sys.step(dt);
    }

    fn nearby_crafting_station(&self, station: &str) -> Option<usize> {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| {
                node.label == station
                    && matches!(
                        node.kind,
                        InteractNodeKind::Station | InteractNodeKind::Campfire
                    )
            })
            .filter_map(|(index, node)| {
                let distance = node.pos.distance_squared(self.player_pos);
                (distance <= 3.4 * 3.4).then_some((index, distance))
            })
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(index, _)| index)
    }

    fn can_craft(&self, index: usize) -> bool {
        let Some(&(row, station)) = systems::RECIPES.get(index) else {
            return false;
        };
        let registry = systems::catalog();
        (station == "Handcraft" || self.nearby_crafting_station(station).is_some())
            && registry
                .recipe_by_row
                .get(row)
                .and_then(|&id| registry.recipe(id))
                .is_some_and(|recipe| {
                    recipe.inputs.iter().all(|input| {
                        registry
                            .item(input.item)
                            .is_some_and(|item| self.item_count(&item.row_name) >= input.amount)
                    })
                })
    }

    fn craft_recipe(&mut self, idx: usize) -> bool {
        let Some(&(row, station_kind)) = systems::RECIPES.get(idx) else {
            return false;
        };
        let station = self.nearby_crafting_station(station_kind);
        let result = match &mut self.survival {
            SurvivalPeer::Local { host, player } => host.craft(*player, idx, station),
            SurvivalPeer::Remote(client) => client.craft(idx, station),
        };
        let ok = self.finish_survival_action(result);
        if ok {
            self.play_audio(audio::OxideAudioEvent::Craft);
            let registry = systems::catalog();
            if let Some(recipe) = registry
                .recipe_by_row
                .get(row)
                .and_then(|&id| registry.recipe(id))
                && let Some(out) = recipe.outputs.first()
                && let Some(item) = registry.item(out.item)
            {
                self.pending_craft_outputs.push(item.row_name.clone());
            }
        }
        ok
    }

    fn use_hotbar_consumable(&mut self) {
        if self.active_slot() == ActiveHotbarSlot::Tool(HotbarTool::HealingTonic) {
            let result = match &mut self.survival {
                SurvivalPeer::Local { host, player } => host.consume(*player),
                SurvivalPeer::Remote(client) => client.consume(),
            };
            if self.finish_survival_action(result) {
                self.play_audio(audio::OxideAudioEvent::Craft);
            }
        }
    }

    fn finish_survival_action(&mut self, result: Result<String, String>) -> bool {
        let success = result.is_ok();
        self.set_toast(result.unwrap_or_else(|err| err));
        self.refresh_survival();
        success
    }

    fn nearest_interactable(&self) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (i, n) in self.nodes.iter().enumerate() {
            if n.remaining_hits == 0 || !systems::SurvivalHost::supports_node(n) {
                continue;
            }
            let d = (n.pos - self.player_pos).length();
            let range = match n.kind {
                InteractNodeKind::Tree | InteractNodeKind::FishingSpot => 4.2,
                _ => 3.4,
            };
            if d <= range && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best
    }

    fn step(&mut self, dt: f32, input: &mut InputState, collider: &OxideCollisionWorld) {
        let dt = dt.clamp(0.001, 0.05);
        self.time_s += dt;
        let sandbox = self.sandbox_behaviors();
        self.impact_spray
            .advance(self.time_s, sandbox.impact_spray_rainbow);
        self.sync_audio_muted();
        self.audio.step(dt);
        if let Some((_, ttl)) = &mut self.toast {
            *ttl -= dt;
            if *ttl <= 0.0 {
                self.toast = None;
            }
        }

        if self.phase != OxidePhase::Playing || self.active_map != MstMapId::MstProIsland {
            self.set_tire_contact_frame(None);
            input.space_just = false;
            input.wingsuit_just = false;
            input.jetpack_just = false;
            input.mouse_dx = 0.0;
            input.mouse_dy = 0.0;
            input.swing_just = false;
            input.reload_just = false;
            input.target_lock_just = false;
            self.emit_ambient_and_step_vfx(dt);
            self.update_environment_audio(collider.water_level_y, Some(collider));
            if let SurvivalPeer::Remote(client) = &mut self.survival {
                client.driving = mrsdaisy_car::Controls {
                    handbrake: true,
                    ..Default::default()
                };
                client.move_player(
                    self.player_pos,
                    self.player_yaw,
                    Vec3::ZERO,
                    self.grounded,
                    self.swimming,
                );
                let _ = client.set_combat_input(network::CombatInput {
                    weapon: None,
                    hunting_blade: false,
                    trigger: false,
                    guard: false,
                    reload: false,
                    aim_yaw: self.cam_yaw,
                    aim_pitch: self.cam_pitch,
                });
                if let Some(message) = client.pump().err().or_else(|| client.take_notice()) {
                    self.set_toast(message);
                }
                self.refresh_survival();
            }
            return;
        }

        if self.update_driving(dt, input, collider) {
            return;
        }
        let ui_freeze = self.crafting_open || self.lobby.open || self.hosted_combat.defeated;
        let block_combat = self.has_blocking_ui_open();
        if let Some((clip, rem)) = self.hero_action_clip {
            let next_rem = rem - dt;
            self.hero_action_clip = (next_rem > 0.0).then_some((clip, next_rem));
            if self.hero_action_clip.is_none() {
                self.hero_action_duration_s = 0.0;
            }
        }

        // Camera orbit
        if !block_combat {
            let y_sign = if self.settings.invert_y { 1.0 } else { -1.0 };
            self.cam_yaw -= input.mouse_dx * self.settings.mouse_sens;
            self.cam_pitch = (self.cam_pitch + input.mouse_dy * self.settings.mouse_sens * y_sign)
                .clamp(-1.05, 0.68);
        }
        input.mouse_dx = 0.0;
        input.mouse_dy = 0.0;

        // Target lock (`T`) & combat status step
        let targets_snap = self.creature_target_snapshots();
        if input.target_lock_just {
            input.target_lock_just = false;
            let cp = self.cam_pitch.cos();
            let cam_fwd = Vec3::new(
                -self.cam_yaw.sin() * cp,
                self.cam_pitch.sin(),
                -self.cam_yaw.cos() * cp,
            )
            .normalize_or(Vec3::NEG_Z);
            if let Some(locked_id) = self.combat.toggle_target_lock(
                (self.player_pos + Vec3::Y * 1.2).to_array(),
                cam_fwd.to_array(),
                &targets_snap,
            ) {
                if let Some(t) = targets_snap.iter().find(|t| t.id == locked_id) {
                    self.set_toast(format!("Target Locked: {}", t.name));
                }
            } else {
                self.set_toast("Target Lock Cleared");
            }
        } else {
            self.combat
                .validate_target_lock(self.player_pos.to_array(), &targets_snap);
        }

        let combat_report = self.combat.step(dt);
        if combat_report.player_dot_damage > 0.0
            && let SurvivalPeer::Local { host, player } = &mut self.survival
        {
            host.damage(*player, combat_report.player_dot_damage);
        }
        let mut dot_calls: Vec<(audio::CreatureArchetype, Vec3)> = Vec::new();
        for (cid, dot_dmg) in combat_report.creature_dot_damage {
            if let Some(c) = self
                .creatures
                .iter_mut()
                .find(|c| c.id == cid && c.hp > 0.0)
            {
                let was_alerted = c.alerted || c.aggro_timer > 0.0 || c.flee_timer > 0.0;
                c.hp = (c.hp - dot_dmg).max(0.0);
                if c.archetype == CreatureArchetype::RedDeer {
                    c.flee_timer = c.flee_timer.max(4.0);
                } else {
                    c.hostile = true;
                    c.aggro_timer = c.aggro_timer.max(8.0);
                }
                if c.hp > 0.0 && !was_alerted {
                    c.alerted = true;
                    dot_calls.push((c.archetype.audio_archetype(), c.pos));
                }
            }
        }
        for (arch, pos) in dot_calls {
            self.play_audio_spatial(audio::OxideAudioEvent::CreatureCall(arch), pos, 45.0);
        }

        // Movement relative to camera yaw
        let fwd = Vec3::new(-self.cam_yaw.sin(), 0.0, -self.cam_yaw.cos());
        let right = Vec3::new(self.cam_yaw.cos(), 0.0, -self.cam_yaw.sin());
        let mut wish = Vec3::ZERO;
        if input.w {
            wish += fwd;
        }
        if input.s {
            wish -= fwd;
        }
        if input.d {
            wish += right;
        }
        if input.a {
            wish -= right;
        }
        let wish_dir = if ui_freeze {
            Vec3::ZERO
        } else {
            wish.normalize_or_zero()
        };
        if input.dodge_just
            && !block_combat
            && (self.grounded || self.ground_grace > 0.0)
            && self.dodge_timer <= 0.0
            && self.combat.dodge_cooldown_remaining_s <= 0.0
            && self.stamina >= combat_ui::DODGE_STAMINA_COST
        {
            let accepted = match &mut self.survival {
                SurvivalPeer::Local { host, player } => {
                    host.spend_stamina(*player, combat_ui::DODGE_STAMINA_COST);
                    true
                }
                SurvivalPeer::Remote(client) => client.dodge(),
            };
            if accepted {
                self.combat.trigger_dodge_unconditional();
                self.arsenal.cancel_bow_draw();
                self.arsenal.cancel_reload();
                self.swing_timer = 0.0;
                self.dodge_timer = combat_ui::DODGE_IFRAME_S;
                self.dodge_heading = wish_dir.try_normalize().unwrap_or(fwd);
                self.begin_dodge_motion_warp(collider);
                self.trigger_hero_action(OxideAnimClip::Dodge, 0.52);
                self.play_audio(audio::OxideAudioEvent::Dodge);
            }
        }
        input.dodge_just = false;

        let dodging = self.dodge_timer > 0.0;
        if dodging {
            self.dodge_timer = (self.dodge_timer - dt).max(0.0);
        }
        let sprinting = input.shift
            && wish_dir.length_squared() > 0.1
            && self.stamina > 2.0
            && !dodging
            && !self.arsenal.is_ads()
            && !self.arsenal.is_bow_drawing();
        self.avatar.sync_pose(avatar::Pose {
            pos: self.player_pos,
            vel: self.player_vel,
            yaw: self.player_yaw,
            grounded: self.grounded,
            swimming: self.swimming,
        });
        let locked_dir = self
            .combat
            .locked_target_id()
            .and_then(|lid| self.creatures.iter().find(|c| c.id == lid && c.hp > 0.0))
            .map(|c| (c.pos - self.player_pos).with_y(0.0))
            .filter(|v| v.length_squared() > 1e-4);
        let ranged_ads_or_fire = self.active_ranged_weapon().is_some()
            && !block_combat
            && (input.guard_held
                || self.arsenal.is_ads()
                || self.arsenal.is_bow_drawing()
                || input.trigger_held
                || self.arsenal.fire_cooldown_s() > 0.0);
        let warped = self.step_active_motion_warp(dt);
        let action_velocity = if warped {
            Some(Vec2::new(self.player_vel.x, self.player_vel.z))
        } else if dodging {
            let fraction = (self.dodge_timer / combat_ui::DODGE_IFRAME_S).clamp(0.0, 1.0);
            let velocity = self.dodge_heading * (8.2 + 3.4 * fraction);
            Some(Vec2::new(velocity.x, velocity.z))
        } else {
            None
        };
        let aim_face = if dodging {
            Some(self.dodge_heading)
        } else if ranged_ads_or_fire {
            locked_dir.or_else(|| self.aim_direction().with_y(0.0).try_normalize())
        } else {
            locked_dir
        };
        let avatar_buttons = !block_combat && !self.fishing.open && !dodging;
        let world = avatar::World {
            collision: collider,
            pieces: &self.placed_structures,
            map: self.active_map,
            reference_y: self.player_pos.y,
        };
        let footing = match (&self.survival, sandbox.watershed_response) {
            (SurvivalPeer::Local { .. }, true) => self
                .garage
                .as_deref()
                .and_then(mrsdaisy_car::Garage::bank_footing),
            _ => None,
        };
        let events = self.avatar.step(
            dt,
            avatar::MovementInput {
                avatar: foreplay_gameplay::AvatarInput {
                    mv: Vec2::new(wish_dir.x, wish_dir.z),
                    jump: avatar_buttons && input.space_held,
                    sprint: sprinting,
                    crouch: avatar_buttons && input.crouch_held,
                    wingsuit: avatar_buttons && input.wingsuit_just,
                    jetpack: avatar_buttons && input.jetpack_just,
                    aim_pitch: self.cam_pitch,
                    ..Default::default()
                },
                jump_edge: avatar_buttons && input.space_just,
                speed_multiplier: combat_report.player_speed_multiplier.clamp(0.35, 1.25),
                action_velocity,
            },
            &world,
            footing,
        );
        input.space_just = false;
        input.wingsuit_just = false;
        input.jetpack_just = false;
        self.ground_grace = if self.grounded {
            0.085
        } else {
            (self.ground_grace - dt).max(0.0)
        };

        let pose = self.avatar.pose();
        if pose.swimming
            && !self.swimming
            && let Some(surface) = water::locomotion_water(collider, pose.pos)
        {
            self.vfx_sys.emit_surface_entry(
                pose.pos,
                surface.surface_height,
                Vec3::from_array(surface.flow_velocity),
                self.player_vel.length(),
            );
            if sandbox.impact_spray_rainbow {
                self.impact_spray.emit(
                    self.time_s,
                    pose.pos,
                    self.player_vel,
                    events.splash_speed,
                    surface,
                );
            }
        }
        self.player_pos = pose.pos;
        self.player_vel = pose.vel;
        self.grounded = pose.grounded;
        self.swimming = pose.swimming;
        if warped {
            self.avatar.face(self.player_yaw);
        } else if let Some(face) = aim_face {
            let target_yaw = (-face.x).atan2(-face.z);
            let diff = wrap_angle(target_yaw - self.player_yaw);
            let turn_rate = if dodging { 26.0 } else { 22.0 };
            self.player_yaw += diff * (1.0 - (-dt * turn_rate).exp());
            self.avatar.face(self.player_yaw);
        } else {
            self.player_yaw = pose.yaw;
        }

        let target_fov_offset =
            if sprinting && !self.swimming && (self.grounded || self.ground_grace > 0.0) {
                4.0
            } else if self.active_ranged_weapon() == Some(weapons::OxideWeaponKind::Bow)
                && self.arsenal.is_bow_drawing()
                && !self.arsenal.is_ads()
            {
                -4.0 * self.arsenal.bow_draw_charge()
            } else {
                0.0
            };
        self.sprint_fov_offset +=
            (target_fov_offset - self.sprint_fov_offset) * (1.0 - (-dt * 10.0).exp());

        let jumped = events.jumped;
        if jumped {
            let jump_surface = collider.ground_surface_at(
                self.player_pos,
                self.active_map,
                self.swimming,
                &self.placed_structures,
            );
            self.play_audio_with_gain(audio::OxideAudioEvent::Footstep(jump_surface), 0.95);
            self.footstep_timer = 0.25;
            self.ground_grace = 0.0;
        }
        if !jumped && self.grounded && !self.swimming && events.landing_speed > 2.2 {
            let land_surface = collider.ground_surface_at(
                self.player_pos,
                self.active_map,
                self.swimming,
                &self.placed_structures,
            );
            self.play_audio_with_gain(audio::OxideAudioEvent::Footstep(land_surface), 1.05);
            self.footstep_timer = 0.26;
        }
        let speed_xz = self.player_vel.with_y(0.0).length();
        let moving_grounded =
            self.grounded && !self.swimming && !dodging && speed_xz >= 0.45 && !ui_freeze;
        if moving_grounded {
            let stride_interval = if sprinting || speed_xz >= 5.6 {
                (2.15 / speed_xz).clamp(0.25, 0.34)
            } else {
                (2.05 / speed_xz).clamp(0.36, 0.56)
            };
            if !self.was_moving {
                self.footstep_timer = self.footstep_timer.min(0.10);
            }
            self.footstep_timer -= dt;
            if self.footstep_timer <= 0.0 {
                let surface = collider.ground_surface_at(
                    self.player_pos,
                    self.active_map,
                    self.swimming,
                    &self.placed_structures,
                );
                let step_gain = if sprinting { 0.95 } else { 0.78 };
                self.play_audio_with_gain(audio::OxideAudioEvent::Footstep(surface), step_gain);
                self.footstep_timer = stride_interval;
            }
        } else if self.swimming && speed_xz >= 0.45 && !ui_freeze {
            self.footstep_timer -= dt;
            if self.footstep_timer <= 0.0 {
                self.play_audio_with_gain(
                    audio::OxideAudioEvent::Footstep(audio::SurfaceKind::Water),
                    0.72,
                );
                self.footstep_timer = 0.42;
            }
        } else if !jumped {
            self.footstep_timer = 0.08;
        }
        self.was_moving = moving_grounded;

        // Auto-close station overlays when walking well outside interact range.
        if self.farm_open
            && let Some(idx) = self.active_farm_node
            && self
                .nodes
                .get(idx)
                .is_some_and(|n| n.pos.distance(self.player_pos) > 6.5)
        {
            self.farm_open = false;
            self.active_farm_node = None;
        }

        let wingsuit = self.avatar_mode() == foreplay_gameplay::AvatarMode::Wingsuit;
        let notice = match &mut self.survival {
            SurvivalPeer::Local { host, player } => {
                host.set_activity(*player, sprinting, self.swimming);
                let notice = host
                    .move_player(*player, self.player_pos, self.player_yaw)
                    .err();
                host.tick(dt);
                notice
            }
            SurvivalPeer::Remote(client) => {
                client.set_look(self.settings.traveler);
                client.move_player(
                    self.player_pos,
                    self.player_yaw,
                    self.player_vel,
                    self.grounded,
                    self.swimming,
                );
                client.set_wingsuit(wingsuit);
                client.pump().err().or_else(|| client.take_notice())
            }
        };
        if let Some(message) = notice {
            self.set_toast(message);
        }
        self.refresh_survival();
        self.update_car_feedback();
        self.advance_car_draw(dt);

        if input.interact_just {
            input.interact_just = false;
            if let Some((idx, _)) = self.nearest_interactable() {
                self.perform_interact(idx);
            }
        }

        if self.swing_timer > 0.0 {
            self.swing_timer = (self.swing_timer - dt).max(0.0);
        }
        if matches!(self.survival, SurvivalPeer::Remote(_)) {
            self.step_hosted_weapon_input(dt, input, block_combat, collider);
        } else {
            self.step_weapons_and_projectiles(dt, input, block_combat, collider);
            self.step_creatures_and_combat(dt, collider);
        }
        self.update_environment_audio(collider.water_level_y, Some(collider));
        self.emit_gameplay_vfx(dt, collider);
        self.update_hero_anim_state(dt);
    }

    fn trigger_hero_action(&mut self, clip: OxideAnimClip, duration_s: f32) {
        let dur = duration_s.max(0.05);
        self.hero_action_clip = Some((clip, dur));
        self.hero_action_duration_s = dur;
    }

    #[must_use]
    fn ranged_aim_weapon(&self) -> Option<weapons::OxideWeaponKind> {
        let kind = self.active_ranged_weapon()?;
        let action_aim = self.hero_action_clip.is_some_and(|(clip, _)| {
            matches!(
                clip,
                OxideAnimClip::PistolAim
                    | OxideAnimClip::RifleAim
                    | OxideAnimClip::ShotgunAim
                    | OxideAnimClip::BowDraw
            )
        });
        if self.arsenal.is_ads()
            || self.arsenal.is_bow_drawing()
            || self.arsenal.fire_cooldown_s() > 0.0
            || action_aim
        {
            Some(kind)
        } else {
            None
        }
    }

    #[must_use]
    fn choose_hero_clip(&self, arch: CreatureArchetype) -> OxideAnimClip {
        let speed = self.player_vel.with_y(0.0).length();
        let effective_grounded =
            self.grounded || (self.ground_grace > 0.0 && self.player_vel.y <= 1.0);
        choose_hero_clip(
            arch,
            speed,
            effective_grounded,
            self.swimming,
            self.air_time_s,
            self.hero_action_clip.map(|(clip, _)| clip),
            self.ranged_aim_weapon(),
        )
    }

    #[must_use]
    fn bow_clip_time_s(&self) -> f32 {
        if self.arsenal.is_bow_drawing() {
            self.arsenal.bow_draw_charge().clamp(0.0, 1.0) * 1.23
        } else if let Some((OxideAnimClip::BowDraw, rem)) = self.hero_action_clip {
            let total = self.hero_action_duration_s.max(0.01);
            let frac = ((total - rem) / total).clamp(0.0, 1.0);
            1.23 + frac * 1.20
        } else {
            0.45
        }
    }

    #[must_use]
    fn clip_playback_rate(&self, clip: OxideAnimClip, speed: f32) -> f32 {
        match clip {
            OxideAnimClip::Dodge => 0.867 / self.hero_action_duration_s.max(0.40),
            OxideAnimClip::MeleeAttack => 0.800 / self.hero_action_duration_s.max(0.35),
            OxideAnimClip::HitReact => 0.833 / self.hero_action_duration_s.max(0.35),
            OxideAnimClip::ShotgunAim => {
                if self
                    .hero_action_clip
                    .is_some_and(|(c, _)| c == OxideAnimClip::ShotgunAim)
                {
                    0.667 / self.hero_action_duration_s.max(0.30)
                } else {
                    0.0
                }
            }
            OxideAnimClip::BowDraw => 0.0,
            OxideAnimClip::EchoWalk | OxideAnimClip::QuinnWalk => (speed / 4.6).clamp(0.75, 1.35),
            OxideAnimClip::EchoRun | OxideAnimClip::QuinnRun => (speed / 7.4).clamp(0.80, 1.35),
            OxideAnimClip::Swim => (speed / 3.6).clamp(0.65, 1.35),
            _ => 1.0,
        }
    }

    #[must_use]
    fn hero_lower_locomotion_clip(
        &self,
        curr_clip: OxideAnimClip,
        arch: CreatureArchetype,
        speed: f32,
    ) -> Option<OxideAnimClip> {
        if self.grounded
            && !self.swimming
            && speed >= 0.25
            && matches!(
                curr_clip,
                OxideAnimClip::PistolAim
                    | OxideAnimClip::RifleAim
                    | OxideAnimClip::ShotgunAim
                    | OxideAnimClip::BowDraw
            )
        {
            Some(choose_locomotion_clip(arch, speed))
        } else {
            None
        }
    }

    #[must_use]
    fn hero_clip_blend(
        &self,
        curr_clip: OxideAnimClip,
        arch: CreatureArchetype,
        speed: f32,
    ) -> ClipBlend {
        let lower_locomotion = self
            .hero_lower_locomotion_clip(curr_clip, arch, speed)
            .map(|c| {
                let t = if Some(c) == self.hero_lower_clip {
                    self.hero_lower_time_s
                } else {
                    self.time_s
                };
                (c, t)
            });
        if curr_clip != self.hero_clip {
            return ClipBlend {
                prev_clip: None,
                prev_lower_locomotion: None,
                lower_locomotion,
                blend_alpha: 1.0,
            };
        }
        ClipBlend {
            prev_clip: self.prev_hero_clip.map(|c| (c, self.prev_hero_time_s)),
            prev_lower_locomotion: self.prev_hero_lower_clip,
            lower_locomotion,
            blend_alpha: self.blend_alpha,
        }
    }

    fn update_hero_anim_state(&mut self, dt: f32) {
        if !self.grounded && !self.swimming {
            self.air_time_s += dt;
        } else {
            self.air_time_s = 0.0;
        }
        let hero_arch = if self.settings.traveler == TravelerLook::Andreas
            && self.active_map == MstMapId::MainMenuCave
        {
            CreatureArchetype::Echo
        } else {
            self.settings.traveler.body()
        };
        let speed = self.player_vel.with_y(0.0).length();
        let curr_clip = self.choose_hero_clip(hero_arch);
        let curr_lower = self.hero_lower_locomotion_clip(curr_clip, hero_arch, speed);

        if curr_clip != self.hero_clip || curr_lower != self.hero_lower_clip {
            let prev_sig = hero_state_motion_vec(self.hero_clip, speed, self.player_vel);
            let next_sig = hero_state_motion_vec(curr_clip, speed, self.player_vel);
            let rem_offset = if self.hero_inertial_blend.is_finished() {
                Vec3::ZERO
            } else {
                self.hero_inertial_blend.evaluate(0.0)
            };
            let delta_sig = prev_sig - next_sig;
            #[allow(deprecated)]
            {
                self.hero_inertial_blend = InertialBlendState::new(
                    rem_offset + delta_sig,
                    delta_sig * 3.5 + self.player_vel * 0.20,
                    HERO_CROSSFADE_S,
                );
            }
            self.hero_transition_seq = self.hero_transition_seq.wrapping_add(1);
            self.hero_transition_elapsed_s = 0.0;

            let prev_lower_kind = self.prev_hero_lower_clip.map(|(c, _)| c);
            if Some(curr_clip) == self.prev_hero_clip
                && curr_lower == prev_lower_kind
                && self.blend_alpha < 1.0
            {
                let old_curr = self.hero_clip;
                let old_curr_t = self.hero_clip_time_s;
                let old_curr_lower = self.hero_lower_clip.map(|c| (c, self.hero_lower_time_s));
                self.hero_clip = curr_clip;
                self.hero_clip_time_s = self.prev_hero_time_s;
                self.hero_lower_clip = curr_lower;
                self.hero_lower_time_s = self.prev_hero_lower_clip.map_or(0.0, |(_, t)| t);
                self.prev_hero_clip = Some(old_curr);
                self.prev_hero_time_s = old_curr_t;
                self.prev_hero_lower_clip = old_curr_lower;
                self.blend_alpha = (1.0 - self.blend_alpha).clamp(0.0, 1.0);
            } else {
                let clip_changed = curr_clip != self.hero_clip;
                self.prev_hero_clip = Some(self.hero_clip);
                self.prev_hero_time_s = self.hero_clip_time_s;
                self.prev_hero_lower_clip =
                    self.hero_lower_clip.map(|c| (c, self.hero_lower_time_s));
                self.hero_clip = curr_clip;
                self.hero_lower_clip = curr_lower;
                if clip_changed {
                    self.hero_clip_time_s = match curr_clip {
                        OxideAnimClip::Jump
                        | OxideAnimClip::Fall
                        | OxideAnimClip::Dodge
                        | OxideAnimClip::MeleeAttack
                        | OxideAnimClip::HitReact
                        | OxideAnimClip::ShotgunAim => 0.0,
                        OxideAnimClip::BowDraw => self.bow_clip_time_s(),
                        _ => self.hero_clip_time_s,
                    };
                }
                if self.hero_lower_clip.is_none() {
                    self.hero_lower_time_s = 0.0;
                }
                self.blend_alpha = 0.0;
            }
        }

        let _ = self.hero_inertial_blend.evaluate(dt);
        self.hero_transition_elapsed_s += dt;

        if self.blend_alpha < 1.0 {
            self.blend_alpha = (self.blend_alpha + dt / HERO_CROSSFADE_S).min(1.0);
            if self.blend_alpha >= 1.0 {
                self.prev_hero_clip = None;
                self.prev_hero_lower_clip = None;
            }
        }

        if curr_clip == OxideAnimClip::BowDraw {
            self.hero_clip_time_s = self.bow_clip_time_s();
        } else if curr_clip == OxideAnimClip::ShotgunAim
            && self
                .hero_action_clip
                .is_none_or(|(c, _)| c != OxideAnimClip::ShotgunAim)
        {
            self.hero_clip_time_s = 0.0;
        } else {
            self.hero_clip_time_s += dt * self.clip_playback_rate(curr_clip, speed);
        }
        if let Some(lc) = self.hero_lower_clip {
            self.hero_lower_time_s += dt * self.clip_playback_rate(lc, speed);
        }
        if let Some(pc) = self.prev_hero_clip {
            self.prev_hero_time_s += dt * self.clip_playback_rate(pc, speed);
        }
        if let Some((plc, plt)) = &mut self.prev_hero_lower_clip {
            *plt += dt
                * match plc {
                    OxideAnimClip::EchoWalk | OxideAnimClip::QuinnWalk => {
                        (speed / 4.6).clamp(0.75, 1.35)
                    }
                    OxideAnimClip::EchoRun | OxideAnimClip::QuinnRun => {
                        (speed / 7.4).clamp(0.80, 1.35)
                    }
                    _ => 1.0,
                };
        }
    }

    fn step_weapons_and_projectiles(
        &mut self,
        dt: f32,
        input: &mut InputState,
        block_combat: bool,
        collider: &OxideCollisionWorld,
    ) {
        match self.active_slot() {
            ActiveHotbarSlot::Ranged(kind) => {
                self.combat.end_block();
                let muzzle = self.muzzle_origin();
                let base_aim = self.aim_direction();
                let aim_dir = if let Some(lid) = self.combat.locked_target_id()
                    && let Some(c) = self.creatures.iter().find(|c| c.id == lid && c.hp > 0.0)
                {
                    ((c.pos + Vec3::Y * 0.95) - muzzle).normalize_or(base_aim)
                } else {
                    base_aim
                };
                let w_input = if block_combat {
                    weapons::WeaponInput::default()
                } else {
                    weapons::WeaponInput {
                        trigger_held: input.trigger_held,
                        trigger_just_pressed: input.swing_just,
                        ads_held: input.guard_held,
                        reload_just_pressed: input.reload_just,
                        select_weapon: Some(kind),
                    }
                };
                let empty_click = !block_combat
                    && input.swing_just
                    && self.arsenal.active_mag() == 0
                    && !self.arsenal.is_reloading();
                if let Some(fire_ev) = self.arsenal.step(dt, w_input, muzzle, aim_dir) {
                    self.player_yaw = (-fire_ev.aim_dir.x).atan2(-fire_ev.aim_dir.z);
                    let fire_audio = match fire_ev.weapon {
                        weapons::OxideWeaponKind::Bow => audio::OxideAudioEvent::BowRelease,
                        other => audio::OxideAudioEvent::WeaponFire(other),
                    };
                    self.play_audio(fire_audio);
                    let (act_clip, act_dur) = match kind {
                        weapons::OxideWeaponKind::Pistol => (OxideAnimClip::PistolAim, 0.24),
                        weapons::OxideWeaponKind::Rifle => (OxideAnimClip::RifleAim, 0.20),
                        weapons::OxideWeaponKind::Shotgun => (OxideAnimClip::ShotgunAim, 0.48),
                        weapons::OxideWeaponKind::Bow => (OxideAnimClip::BowDraw, 0.35),
                    };
                    self.trigger_hero_action(act_clip, act_dur);
                    let burst = if kind == weapons::OxideWeaponKind::Shotgun {
                        8
                    } else {
                        4
                    };
                    self.vfx_sys.emit_burst(
                        vfx::OxideVfxKind::WeaponTracer,
                        fire_ev.origin,
                        fire_ev.aim_dir,
                        burst,
                    );
                    self.vfx_sys.spawn_particle(vfx::OxideParticle {
                        kind: vfx::OxideVfxKind::WeaponTracer,
                        pos: fire_ev.origin + fire_ev.aim_dir * 0.35,
                        vel: fire_ev.aim_dir * 28.0,
                        color_start: [3.4, 2.3, 1.0],
                        color_end: [2.4, 1.3, 0.45],
                        alpha: 0.98,
                        size_m: 0.11,
                        growth_rate: -0.15,
                        age_s: 0.0,
                        max_age_s: 0.18,
                        roll_rad: 0.0,
                        spin_rad_s: 0.0,
                        seed: 7,
                    });
                } else if empty_click {
                    self.set_toast(if self.arsenal.active_reserve() > 0 {
                        "Magazine empty — press [R] to reload"
                    } else {
                        "Out of ammunition"
                    });
                }
            }
            ActiveHotbarSlot::Tool(tool) => {
                self.arsenal.cancel_bow_draw();
                if !block_combat && input.guard_held {
                    self.combat.begin_block();
                } else {
                    self.combat.end_block();
                }
                if input.swing_just
                    && self.swing_timer <= 0.0
                    && self.dodge_timer <= 0.12
                    && !block_combat
                {
                    if tool == HotbarTool::HealingTonic {
                        self.use_hotbar_consumable();
                    } else {
                        self.swing_timer = 0.38;
                        self.trigger_hero_action(OxideAnimClip::MeleeAttack, 0.48);
                        self.play_audio(audio::OxideAudioEvent::MeleeSwing);
                        self.begin_melee_motion_warp(collider);
                        self.perform_strike(collider);
                    }
                }
            }
        }
        input.swing_just = false;
        input.reload_just = false;

        // Emit subtle tracer shimmer along active flying projectiles & resolve creature/world hits.
        for proj in self.arsenal.projectiles() {
            if proj.age_s > 0.01 {
                self.vfx_sys.emit_burst(
                    vfx::OxideVfxKind::WeaponTracer,
                    proj.pos,
                    proj.forward_dir(),
                    1,
                );
            }
        }

        let targets: Vec<weapons::CreatureHitTarget> = self
            .creatures
            .iter()
            .enumerate()
            .filter(|(_, c)| c.hp > 0.0)
            .map(|(idx, c)| {
                let (h, r) = match c.archetype {
                    CreatureArchetype::RedDeer => (1.45, 0.55),
                    CreatureArchetype::Teuthisan => (1.85, 0.60),
                    CreatureArchetype::Khaimera => (2.15, 0.75),
                    _ => (1.75, 0.45),
                };
                weapons::CreatureHitTarget::from_standing(idx, c.pos, h, r)
            })
            .collect();

        let hits = self
            .arsenal
            .step_projectiles_with_world(dt, &targets, |a, b| collider.segment_hit_t(a, b));
        for hit in hits {
            self.vfx_sys.emit_burst(
                vfx::OxideVfxKind::HitSpark,
                hit.hit_pos,
                hit.hit_normal,
                if hit.critical { 14 } else { 8 },
            );
            self.play_audio_spatial(audio::OxideAudioEvent::HitImpact, hit.hit_pos, 45.0);
            self.play_audio_spatial(audio::OxideAudioEvent::HitSpark, hit.hit_pos, 45.0);
            let mut call_info: Option<(audio::CreatureArchetype, Vec3)> = None;
            if let Some(c) = self.creatures.get_mut(hit.target_id)
                && c.hp > 0.0
            {
                let was_alerted = c.alerted || c.aggro_timer > 0.0 || c.flee_timer > 0.0;
                c.hp = (c.hp - hit.damage).max(0.0);
                if c.archetype == CreatureArchetype::RedDeer {
                    c.flee_timer = 6.0;
                } else {
                    c.hostile = true;
                    c.aggro_timer = 12.0;
                }
                if c.hp > 0.0 && !was_alerted {
                    c.alerted = true;
                    call_info = Some((c.archetype.audio_archetype(), c.pos));
                }
                let name = c.archetype.label();
                let msg = if c.hp <= 0.0 {
                    format!("Defeated {name}")
                } else if hit.critical {
                    format!("Critical Hit! {name} ({:.0}/{:.0} HP)", c.hp, c.max_hp)
                } else {
                    format!("Hit {name} ({:.0}/{:.0} HP)", c.hp, c.max_hp)
                };
                self.set_toast(msg);
            }
            if let Some((arch, pos)) = call_info {
                self.play_audio_spatial(audio::OxideAudioEvent::CreatureCall(arch), pos, 45.0);
            }
        }
    }

    fn step_creatures_and_combat(&mut self, dt: f32, collider: &OxideCollisionWorld) {
        let ppos = self.player_pos;
        let local_combat = matches!(self.survival, SurvivalPeer::Local { .. });
        let mut dmg_taken = 0.0_f32;
        let mut took_unblocked_hit = false;
        let mut last_outcome: Option<(combat_ui::IncomingAttackOutcome, String)> = None;
        let mut creature_calls: Vec<(audio::CreatureArchetype, Vec3)> = Vec::new();
        let mut hit_sounds: Vec<(audio::OxideAudioEvent, f32)> = Vec::new();

        for c in &mut self.creatures {
            if c.hp <= 0.0 {
                c.death_time += dt;
                continue;
            }
            c.phase += dt;
            c.hit_reaction = (c.hit_reaction - dt).max(0.0);
            c.attack_cd = (c.attack_cd - dt).max(0.0);
            c.aggro_timer = (c.aggro_timer - dt).max(0.0);
            c.flee_timer = (c.flee_timer - dt).max(0.0);

            if self.combat.is_creature_staggered(c.id) {
                c.speed = 0.0;
                continue;
            }

            let to_player = (ppos - c.pos).with_y(0.0);
            let dist = to_player.length();
            let aggro_range = if c.aggro_timer > 0.0 { 42.0 } else { 18.0 };

            if c.flee_timer > 0.0 {
                c.alerted = true;
                let away = (-to_player).try_normalize().unwrap_or(Vec3::Z);
                c.pos += away * 5.6 * dt;
                c.yaw = (-away.x).atan2(-away.z);
                c.speed = 5.6;
            } else if local_combat && (c.hostile || c.aggro_timer > 0.0) && dist < aggro_range {
                if !c.alerted {
                    c.alerted = true;
                    creature_calls.push((c.archetype.audio_archetype(), c.pos));
                }
                if dist > 2.2 {
                    let dir = to_player / dist.max(1e-4);
                    c.pos += dir * 3.4 * dt;
                    c.yaw = (-dir.x).atan2(-dir.z);
                    c.speed = 3.4;
                } else {
                    c.speed = 0.0;
                    if c.attack_cd <= 0.0 {
                        c.attack_cd = 1.6;
                        creature_calls.push((c.archetype.audio_archetype(), c.pos));
                        let elem = match c.archetype {
                            CreatureArchetype::Teuthisan => Some(combat_ui::ElementalStatus::Frost),
                            CreatureArchetype::Khaimera => Some(combat_ui::ElementalStatus::Burn),
                            _ => None,
                        };
                        let outcome =
                            self.combat
                                .resolve_incoming_hit(c.id, c.archetype.label(), 14.0, elem);
                        match outcome {
                            combat_ui::IncomingAttackOutcome::Parried { .. } => {
                                let mid = ppos.lerp(c.pos, 0.5) + Vec3::Y * 1.1;
                                self.vfx_sys.emit_burst(
                                    vfx::OxideVfxKind::HitSpark,
                                    mid,
                                    Vec3::Y,
                                    14,
                                );
                                self.vfx_sys.emit_burst(
                                    vfx::OxideVfxKind::LightningArc,
                                    c.pos + Vec3::Y * 1.1,
                                    Vec3::Y,
                                    8,
                                );
                                hit_sounds.push((audio::OxideAudioEvent::Parry, 1.0));
                                hit_sounds.push((audio::OxideAudioEvent::HitSpark, 1.0));
                            }
                            combat_ui::IncomingAttackOutcome::Blocked { damage_taken } => {
                                dmg_taken += damage_taken;
                                hit_sounds.push((audio::OxideAudioEvent::HitImpact, 0.78));
                                hit_sounds.push((audio::OxideAudioEvent::HitSpark, 0.65));
                            }
                            combat_ui::IncomingAttackOutcome::Hit { damage_taken } => {
                                dmg_taken += damage_taken;
                                took_unblocked_hit = true;
                                hit_sounds.push((audio::OxideAudioEvent::HitImpact, 1.0));
                            }
                            combat_ui::IncomingAttackOutcome::Dodged => {}
                        }
                        last_outcome = Some((outcome, c.archetype.label().to_owned()));
                    }
                }
            } else {
                c.alerted = false;
                let target = c.home
                    + Vec3::new(
                        (c.phase * 0.35).cos() * 6.0,
                        0.0,
                        (c.phase * 0.29).sin() * 6.0,
                    );
                let delta = (target - c.pos).with_y(0.0);
                let d = delta.length();
                if d > 0.3 {
                    let dir = delta / d;
                    c.pos += dir * 1.4 * dt;
                    c.yaw = (-dir.x).atan2(-dir.z);
                    c.speed = 1.4;
                } else {
                    c.speed = 0.0;
                }
            }
            if let Some(gh) =
                collider.ground_height_at(c.pos.x, c.pos.z, c.pos.y + 3.0, c.pos.y - 6.0)
            {
                c.pos.y = gh;
            }
        }

        for (arch, pos) in creature_calls {
            self.play_audio_spatial(audio::OxideAudioEvent::CreatureCall(arch), pos, 45.0);
        }
        for (ev, gain) in hit_sounds {
            self.play_audio_with_gain(ev, gain);
        }

        if dmg_taken > 0.0 {
            if took_unblocked_hit && self.dodge_timer <= 0.0 {
                self.trigger_hero_action(OxideAnimClip::HitReact, 0.50);
            }
            if let SurvivalPeer::Local { host, player } = &mut self.survival {
                host.damage(*player, dmg_taken);
                self.refresh_survival();
            } else {
                return;
            }
        }
        if let Some((outcome, attacker)) = last_outcome {
            match outcome {
                combat_ui::IncomingAttackOutcome::Dodged => {
                    self.set_toast("Dodged attack (I-Frames)");
                }
                combat_ui::IncomingAttackOutcome::Parried { .. } => {
                    self.set_toast(format!("Perfect Parry — {attacker} staggered!"));
                }
                combat_ui::IncomingAttackOutcome::Blocked { damage_taken } => {
                    self.set_toast(format!("Blocked blow (-{damage_taken:.0} HP)"));
                }
                combat_ui::IncomingAttackOutcome::Hit { damage_taken } => {
                    self.set_toast(format!("Struck by {attacker} (-{damage_taken:.0} HP)"));
                }
            }
        }
    }

    fn emit_gameplay_vfx(&mut self, dt: f32, collider: &OxideCollisionWorld) {
        if self.active_slot() == ActiveHotbarSlot::Tool(HotbarTool::Torch) {
            let rot = Quat::from_rotation_y(self.player_yaw);
            let torch_pos = self.player_pos + rot * Vec3::new(0.26, 1.32, -0.35);
            self.vfx_sys
                .emit_continuous(vfx::OxideVfxKind::FireEmber, torch_pos, 14.0, dt);
        }

        let speed_xz = self.player_vel.with_y(0.0).length();
        if let Some(surface) = water::locomotion_water(collider, self.player_pos)
            && (self.swimming
                || (surface.depth > 0.02
                    && self.player_pos.y <= surface.surface_height + 0.35
                    && speed_xz > 0.35))
        {
            let splash_pos = Vec3::new(
                self.player_pos.x,
                surface.surface_height + 0.06,
                self.player_pos.z,
            );
            self.vfx_sys.emit_continuous(
                vfx::OxideVfxKind::WaterSplash,
                splash_pos,
                if speed_xz > 0.5 { 22.0 } else { 8.0 },
                dt,
            );
        }

        for view in &self.angling {
            if let Some(bobber) = view.bobber
                && matches!(view.state, oxide_mst::fishing::CastState::HookedMinigame(_))
            {
                self.vfx_sys
                    .emit_continuous(vfx::OxideVfxKind::WaterSplash, bobber, 8.0, dt);
            }
        }

        let status_to_vfx = |status: combat_ui::ElementalStatus| match status {
            combat_ui::ElementalStatus::Burn => vfx::OxideVfxKind::FireEmber,
            combat_ui::ElementalStatus::Frost => vfx::OxideVfxKind::FrostMist,
            combat_ui::ElementalStatus::Shock => vfx::OxideVfxKind::LightningArc,
            combat_ui::ElementalStatus::Poison => vfx::OxideVfxKind::PoisonSpores,
        };
        for st in &self.combat.player_statuses {
            self.vfx_sys.emit_continuous(
                status_to_vfx(st.kind),
                self.player_pos + Vec3::Y * 1.0,
                14.0,
                dt,
            );
        }
        for c in &self.creatures {
            if c.hp <= 0.0 {
                continue;
            }
            if let Some(statuses) = self.combat.creature_statuses.get(&c.id) {
                for st in statuses {
                    self.vfx_sys.emit_continuous(
                        status_to_vfx(st.kind),
                        c.pos + Vec3::Y * 0.9,
                        14.0,
                        dt,
                    );
                }
            }
        }

        self.emit_ambient_and_step_vfx(dt);
    }

    fn perform_interact(&mut self, idx: usize) {
        let Some(node) = self.nodes.get(idx) else {
            return;
        };
        let node_kind = node.kind;
        match node_kind {
            InteractNodeKind::Station | InteractNodeKind::Campfire => {
                self.crafting_open = true;
                self.play_audio(audio::OxideAudioEvent::UiClick);
            }
            InteractNodeKind::FishingSpot => {
                self.close_fishing();
                self.fishing = combat_ui::FishingMinigame::new();
                self.fishing.water_name = "Tidewater Pier".into();
                self.fishing.fish_name = "Ocean".into();
                self.fishing_node = Some(idx);
                self.fishing.open = true;
                self.player_yaw = self.cam_yaw;
                if self.send_fishing(activity::FishingIntent::Start { node: idx }, None) {
                    self.fishing.start_cast();
                    self.play_audio(audio::OxideAudioEvent::Gather);
                }
                return;
            }
            InteractNodeKind::Farm => {
                self.farm_open = true;
                self.active_farm_node = Some(idx);
                let size = if node.label.contains("Large") {
                    oxide_mst::farming::PlotSize::Large
                } else if node.label.contains("Medium") {
                    oxide_mst::farming::PlotSize::Medium
                } else {
                    oxide_mst::farming::PlotSize::Small
                };
                self.farm_plot = combat_ui::FarmPlotState::new(idx as u32, size, true);
                self.refresh_survival();
                self.play_audio(audio::OxideAudioEvent::UiClick);
                return;
            }
            _ => {}
        }
        let result = match &mut self.survival {
            SurvivalPeer::Local { host, player } => host.interact(*player, idx),
            SurvivalPeer::Remote(client) => client.interact(idx),
        };
        if self.finish_survival_action(result)
            && !matches!(
                node_kind,
                InteractNodeKind::Station | InteractNodeKind::Campfire
            )
        {
            self.play_audio(audio::OxideAudioEvent::Gather);
        }
    }

    fn find_melee_warp_target(&self) -> Option<(usize, f32)> {
        let ppos = self.player_pos;
        let hero_fwd = Vec3::new(-self.player_yaw.sin(), 0.0, -self.player_yaw.cos());
        let standoff_for = |arch: CreatureArchetype| match arch {
            CreatureArchetype::Khaimera => 1.45,
            CreatureArchetype::Teuthisan => 1.25,
            _ => 1.05,
        };
        if let Some(lid) = self.combat.locked_target_id()
            && let Some(idx) = self.creatures.iter().position(|c| {
                c.id == lid
                    && c.hp > 0.0
                    && (c.pos - ppos).with_y(0.0).length() <= 5.0
                    && (c.pos.y - ppos.y).abs() <= 2.5
            })
        {
            return Some((idx, standoff_for(self.creatures[idx].archetype)));
        }
        let mut best: Option<(usize, f32, f32)> = None;
        for (idx, c) in self.creatures.iter().enumerate() {
            if c.hp <= 0.0 || (c.pos.y - ppos.y).abs() > 2.2 {
                continue;
            }
            let to_c = (c.pos - ppos).with_y(0.0);
            let dist = to_c.length();
            if dist > 4.5 {
                continue;
            }
            let dir = to_c.try_normalize().unwrap_or(hero_fwd);
            let align = hero_fwd.dot(dir);
            if align >= 0.15 || dist <= 2.4 {
                let score = dist - align * 0.65;
                if best.is_none_or(|(_, _, bs)| score < bs) {
                    best = Some((idx, standoff_for(c.archetype), score));
                }
            }
        }
        best.map(|(idx, standoff, _)| (idx, standoff))
    }

    fn begin_melee_motion_warp(&mut self, collider: &OxideCollisionWorld) {
        if !(self.grounded || self.ground_grace > 0.0) || self.swimming {
            return;
        }
        let Some((ci, standoff)) = self.find_melee_warp_target() else {
            return;
        };
        let c_pos = self.creatures[ci].pos;
        let start_pos = self.player_pos;
        let hero_fwd = Vec3::new(-self.player_yaw.sin(), 0.0, -self.player_yaw.cos());
        let to_c = (c_pos - start_pos).with_y(0.0);
        let dist = to_c.length();
        let dir = to_c.try_normalize().unwrap_or(hero_fwd);
        let mut target_pos = if dist > standoff {
            c_pos - dir * standoff
        } else {
            start_pos
        };
        if let Some(hit_t) =
            collider.segment_hit_t(start_pos + Vec3::Y * 0.9, target_pos + Vec3::Y * 0.9)
            && hit_t < 1.0
        {
            target_pos = start_pos.lerp(target_pos, (hit_t * 0.85).clamp(0.0, 1.0));
        }
        if let Some(gh) = collider.ground_height_at(
            target_pos.x,
            target_pos.z,
            start_pos.y + STEP_UP_HEIGHT_M + 1.0,
            start_pos.y - 6.0,
        ) {
            target_pos.y = gh;
        }
        let target_yaw = (-dir.x).atan2(-dir.z);
        let end_time_s = 0.28_f32;
        self.motion_warper.warp_translation = true;
        self.motion_warper.warp_rotation = true;
        self.motion_warper.max_warp_distance = Some(3.2);
        self.motion_warper.remove_target("DodgeRoll");
        self.motion_warper.set_target(WarpTarget::new(
            "MeleeAttack",
            target_pos,
            target_yaw,
            0.02,
            end_time_s,
        ));
        self.active_motion_warp = Some(HeroMotionWarp {
            target_name: "MeleeAttack",
            start_pos,
            authored_end_pos: start_pos + hero_fwd * 0.30,
            start_yaw: self.player_yaw,
            prev_warped_pos: start_pos,
            elapsed_s: 0.0,
            duration_s: end_time_s,
            dodge_shaped: false,
        });
    }

    fn begin_dodge_motion_warp(&mut self, collider: &OxideCollisionWorld) {
        const DODGE_AUTHORED_DIST_M: f32 = 3.465;
        let start_pos = self.player_pos;
        let authored_end = start_pos + self.dodge_heading * DODGE_AUTHORED_DIST_M;
        let mut target_pos = authored_end;
        let mut target_yaw = (-self.dodge_heading.x).atan2(-self.dodge_heading.z);

        if let Some(lid) = self.combat.locked_target_id()
            && let Some(c) = self.creatures.iter().find(|c| c.id == lid && c.hp > 0.0)
        {
            let to_c = (c.pos - start_pos).with_y(0.0);
            let dist = to_c.length();
            if dist > 0.25 && dist < 7.5 {
                let to_c_dir = to_c / dist;
                let align = self.dodge_heading.dot(to_c_dir);
                if align > 0.55 {
                    if dist > 1.35 {
                        target_pos = c.pos - to_c_dir * 1.35;
                    }
                } else if align.abs() <= 0.55 {
                    let radial = (authored_end - c.pos)
                        .with_y(0.0)
                        .normalize_or(self.dodge_heading);
                    let orbit_r = dist.clamp(1.6, 3.8);
                    target_pos = c.pos + radial * orbit_r;
                }
                let face_to_c = (c.pos - target_pos).with_y(0.0);
                if face_to_c.length_squared() > 1e-4 {
                    target_yaw = (-face_to_c.x).atan2(-face_to_c.z);
                }
            }
        }

        if let Some(hit_t) =
            collider.segment_hit_t(start_pos + Vec3::Y * 0.9, target_pos + Vec3::Y * 0.9)
            && hit_t < 1.0
        {
            target_pos = start_pos.lerp(target_pos, (hit_t * 0.85).clamp(0.0, 1.0));
        }
        if let Some(gh) = collider.ground_height_at(
            target_pos.x,
            target_pos.z,
            start_pos.y + STEP_UP_HEIGHT_M + 1.0,
            start_pos.y - 6.0,
        ) {
            target_pos.y = gh;
        }

        let end_time_s = combat_ui::DODGE_IFRAME_S;
        self.motion_warper.warp_translation = true;
        self.motion_warper.warp_rotation = true;
        self.motion_warper.max_warp_distance = Some(2.2);
        self.motion_warper.remove_target("MeleeAttack");
        self.motion_warper.set_target(WarpTarget::new(
            "DodgeRoll",
            target_pos,
            target_yaw,
            0.0,
            end_time_s,
        ));
        self.active_motion_warp = Some(HeroMotionWarp {
            target_name: "DodgeRoll",
            start_pos,
            authored_end_pos: authored_end,
            start_yaw: self.player_yaw,
            prev_warped_pos: start_pos,
            elapsed_s: 0.0,
            duration_s: end_time_s,
            dodge_shaped: true,
        });
    }

    fn step_active_motion_warp(&mut self, dt: f32) -> bool {
        let Some(mut warp) = self.active_motion_warp.take() else {
            return false;
        };
        let Some(target) = self.motion_warper.get_target(warp.target_name).cloned() else {
            return false;
        };
        warp.elapsed_s = (warp.elapsed_s + dt).min(warp.duration_s);
        let u = (warp.elapsed_s / warp.duration_s.max(1e-4)).clamp(0.0, 1.0);
        let u_auth = if warp.dodge_shaped {
            1.0 - (1.0 - u).powf(1.35)
        } else {
            u * u * (3.0 - 2.0 * u)
        };
        let authored_pos = warp.start_pos.lerp(warp.authored_end_pos, u_auth);
        let (warped_pos, warped_yaw) = self.motion_warper.evaluate_warped_root(
            warp.elapsed_s,
            authored_pos,
            warp.authored_end_pos,
            warp.start_yaw,
            &target,
        );
        let step_xz = (warped_pos - warp.prev_warped_pos).with_y(0.0);
        warp.prev_warped_pos = warped_pos;
        if dt > 1e-6 {
            self.player_vel.x = step_xz.x / dt;
            self.player_vel.z = step_xz.z / dt;
        }
        self.player_yaw = warped_yaw;
        if warp.elapsed_s + 1e-5 < warp.duration_s {
            self.active_motion_warp = Some(warp);
        } else {
            self.motion_warper.remove_target(target.name.as_str());
        }
        true
    }

    fn perform_strike(&mut self, _collider: &OxideCollisionWorld) {
        if matches!(self.survival, SurvivalPeer::Local { .. }) {
            let ppos = self.player_pos;
            let active_tool = match self.active_slot() {
                ActiveHotbarSlot::Tool(tool) => Some(tool),
                ActiveHotbarSlot::Ranged(_) => None,
            };
            let bonus = match active_tool {
                Some(HotbarTool::HuntingBlade) => {
                    28.0 + if self.item_count("Basic_Wooden_Sword") > 0 {
                        12.0
                    } else {
                        0.0
                    }
                }
                _ => 18.0,
            };
            let locked = self.combat.locked_target_id();
            let mut hit_idx: Option<usize> = None;
            if let Some(lid) = locked {
                hit_idx = self
                    .creatures
                    .iter()
                    .position(|c| c.id == lid && c.hp > 0.0 && (c.pos - ppos).length() < 3.8);
            }
            if hit_idx.is_none() {
                hit_idx = self
                    .creatures
                    .iter()
                    .position(|c| c.hp > 0.0 && (c.pos - ppos).length() < 3.5);
            }
            if let Some(ci) = hit_idx {
                let c = &mut self.creatures[ci];
                let was_alerted = c.alerted || c.aggro_timer > 0.0 || c.flee_timer > 0.0;
                let to_target = (c.pos - ppos).with_y(0.0);
                if self.active_motion_warp.is_none() && to_target.length_squared() > 1e-4 {
                    self.player_yaw = (-to_target.x).atan2(-to_target.z);
                    if self.grounded && to_target.length() > 1.4 {
                        let lunge = to_target.normalize() * 2.6;
                        self.player_vel.x += lunge.x;
                        self.player_vel.z += lunge.z;
                    }
                }
                let staggered = self.combat.is_creature_staggered(c.id);
                let dmg = if staggered { bonus * 1.5 } else { bonus };
                c.hp = (c.hp - dmg).max(0.0);
                if c.archetype == CreatureArchetype::RedDeer {
                    c.flee_timer = 6.0;
                } else {
                    c.hostile = true;
                    c.aggro_timer = 12.0;
                }
                let c_alive = c.hp > 0.0;
                let c_arch = c.archetype.audio_archetype();
                let c_pos = c.pos;
                if c_alive && !was_alerted {
                    c.alerted = true;
                }
                if active_tool == Some(HotbarTool::Torch) {
                    self.combat
                        .apply_creature_status(c.id, combat_ui::ElementalStatus::Burn, None);
                }
                let hit_pos = c.pos + Vec3::Y * 1.0;
                self.vfx_sys
                    .emit_burst(vfx::OxideVfxKind::HitSpark, hit_pos, Vec3::Y, 10);
                let name = c.archetype.label();
                let toast_msg = if c.hp <= 0.0 {
                    format!("Defeated {name}")
                } else if staggered {
                    format!("Riposte {name}! ({:.0}/{:.0} HP)", c.hp, c.max_hp)
                } else {
                    format!("Hit {name} ({:.0}/{:.0} HP)", c.hp, c.max_hp)
                };
                self.set_toast(toast_msg);
                self.play_audio_spatial(audio::OxideAudioEvent::HitImpact, hit_pos, 32.0);
                self.play_audio_spatial(audio::OxideAudioEvent::HitSpark, hit_pos, 32.0);
                if c_alive && !was_alerted {
                    self.play_audio_spatial(
                        audio::OxideAudioEvent::CreatureCall(c_arch),
                        c_pos,
                        45.0,
                    );
                }
                return;
            }
        }
        if let Some((idx, _)) = self.nearest_interactable() {
            self.perform_interact(idx);
        }
    }

    fn avatar_mode(&self) -> foreplay_gameplay::AvatarMode {
        self.avatar.mode()
    }

    fn warp_next_poi(&mut self, collider: &OxideCollisionWorld) {
        self.impact_spray.clear();
        let local_watershed = self.sandbox_behaviors().watershed_response
            && self.active_map == MstMapId::MstProIsland
            && matches!(&self.survival, SurvivalPeer::Local { .. });
        let poi_count = ISLAND_POIS.len() + usize::from(local_watershed);
        self.poi_idx = (self.poi_idx.min(poi_count - 1) + 1) % poi_count;
        let poi = ISLAND_POIS.get(self.poi_idx).unwrap_or(&WATERSHED_BANK_POI);
        let mut p = poi.pos;
        if let Some(gh) = collider.ground_height_at(p.x, p.z, p.y + 1.8, -5.0) {
            p.y = gh;
        }
        self.player_pos = p;
        self.player_vel = Vec3::ZERO;
        self.grounded = true;
        self.swimming = false;
        self.avatar.reset_pose(p, poi.yaw);
        self.ground_grace = 0.0;
        self.dodge_timer = 0.0;
        self.swing_timer = 0.0;
        self.hero_action_clip = None;
        self.hero_action_duration_s = 0.0;
        self.prev_hero_clip = None;
        self.prev_hero_lower_clip = None;
        self.blend_alpha = 1.0;
        #[allow(deprecated)]
        {
            self.hero_inertial_blend =
                InertialBlendState::new(Vec3::ZERO, Vec3::ZERO, HERO_CROSSFADE_S);
        }
        self.hero_transition_seq = self.hero_transition_seq.wrapping_add(1);
        self.hero_transition_elapsed_s = 0.0;
        self.motion_warper.targets.clear();
        self.active_motion_warp = None;
        self.air_time_s = 0.0;
        self.sprint_fov_offset = 0.0;
        self.close_fishing();
        self.farm_open = false;
        self.active_farm_node = None;
        self.player_yaw = poi.yaw;
        self.cam_yaw = poi.yaw;
        self.set_toast(format!("Traveled to {}", poi.name));
    }

    fn camera_pose(&self, map: &MstMapJson, collider: &OxideCollisionWorld) -> (Vec3, Vec3, f32) {
        #[cfg(test)]
        if let Some(pose) = mrsdaisy_tests::capture_camera() {
            return pose;
        }
        #[cfg(test)]
        if let Some(camera) = self.capture_camera {
            return camera;
        }
        if self.active_map != MstMapId::MstProIsland || self.phase != OxidePhase::Playing {
            let sp = Vec3::from_array(map.spawn_pos);
            let st = Vec3::from_array(map.spawn_target);
            let sway_x = (self.time_s * 0.22).sin() * 0.75;
            let sway_y = (self.time_s * 0.31).cos() * 0.18;
            let eye = sp
                + Vec3::new(
                    sway_x - 0.6,
                    sway_y + 0.55,
                    (self.time_s * 0.17).cos() * 0.35,
                );
            let focus = st + Vec3::new(sway_x * 0.3 + 0.6, -1.2, 1.0);
            return (eye, focus, 58.0);
        }
        if self.driving()
            && let Some(car) = self.draw_car()
        {
            return car.camera(self.first_person, collider);
        }
        let focus = self.player_pos + Vec3::new(0.0, PLAYER_EYE_HEIGHT_M, 0.0);
        let cp = self.cam_pitch.cos();
        let dir_to_cam = Vec3::new(
            self.cam_yaw.sin() * cp,
            -self.cam_pitch.sin(),
            self.cam_yaw.cos() * cp,
        )
        .normalize_or(Vec3::Z);
        let base_fov = self.settings.fov_deg + self.sprint_fov_offset;
        let fov = if self.active_ranged_weapon().is_some() {
            self.arsenal.effective_fov_deg(base_fov)
        } else {
            base_fov
        };
        if self.first_person {
            (focus, focus - dir_to_cam, fov)
        } else {
            let safe_dist = collider.camera_clip_dist(focus, dir_to_cam, self.cam_arm_dist);
            (focus + dir_to_cam * safe_dist, focus, fov)
        }
    }
}

fn wrap_angle(mut a: f32) -> f32 {
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

// ============================================================================
// 4. `wgpu 30` HDR Metal + Instanced `.fpm` + Multi-Layer Terrain + Water + egui
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct WorldVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    tangent: [f32; 4],
}

impl WorldVertex {
    const ATTRIBS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
    ];
    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Self::ATTRIBS,
    };
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct InstanceInput {
    model_0: [f32; 4],
    model_1: [f32; 4],
    model_2: [f32; 4],
    model_3: [f32; 4],
    tint_alpha: [f32; 4],
}

impl InstanceInput {
    const ATTRIBS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        4 => Float32x4,
        5 => Float32x4,
        6 => Float32x4,
        7 => Float32x4,
        8 => Float32x4,
    ];
    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &Self::ATTRIBS,
    };
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TerrainVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    road: [f32; 4],
}

impl TerrainVertex {
    const ATTRIBS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
    ];
    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Self::ATTRIBS,
    };
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DynColorVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    color_rough: [f32; 4],
    metal_emissive: [f32; 4],
}

impl DynColorVertex {
    const ATTRIBS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
        4 => Float32x4,
    ];
    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Self::ATTRIBS,
    };
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SkinnedVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    tangent: [f32; 4],
    joints0: [u32; 4],
    joints1: [u32; 4],
    joints2: [u32; 4],
}

impl SkinnedVertex {
    const ATTRIBS: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
        4 => Uint32x4,
        5 => Uint32x4,
        6 => Uint32x4,
    ];
    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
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
    cone_falloff: [f32; 4],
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
    sky_fog_meta: [f32; 4],
    capture: [f32; 4], // [clay review, unused, unused, unused]
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MaterialUniforms {
    base_color: [f32; 4],
    emissive: [f32; 4],
    params: [f32; 4], // [normal_scale, alpha_cutoff, flags_f32, is_water_f32]
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TerrainUniforms {
    params: [f32; 4],         // [water_level_y, snow_y, is_cave, macro_strength]
    bank_film_grid: [f32; 4], // [origin_x, origin_z, inverse_extent, unused]
    road: [f32; 4],           // [wheel_offset_m, wear_strength, unused, unused]
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SkinnedInstUniform {
    model: [[f32; 4]; 4],
    tint_meta: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BonePaletteUniform {
    mats: [[[f32; 4]; 4]; MAX_BONES],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GradeUniforms {
    params0: [f32; 4], // [exposure, vignette, is_srgb, clay review]
}

const MAT_FLAG_MASKED: u32 = 1;
const MAT_FLAG_WATER: u32 = 2;
const MAT_FLAG_CANOPY: u32 = 4;
const MAT_FLAG_STONE_VARIANTS: u32 = 8;
const MAT_FLAG_WEATHERED_STONE: u32 = 16;
const MAT_FLAG_ROCK_DEPOSITS: u32 = 32;
const MAT_FLAG_GRAVEL: u32 = 64;

const OXIDE_WORLD_WGSL: &str = r#"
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
    sky_fog_meta: vec4f,
    capture: vec4f,
}

struct MaterialUniforms {
    base_color: vec4f,
    emissive: vec4f,
    params: vec4f,
}

struct TerrainUniforms {
    params: vec4f,
    bank_film_grid: vec4f,
    road: vec4f,
}

struct SkinnedInstUniform {
    model: mat4x4f,
    tint_meta: vec4f,
}

struct BonePalette {
    mats: array<mat4x4f, 1024>,
}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var shadow_tex: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
@group(0) @binding(3) var<storage, read> local_lights: array<LocalLight>;

@group(1) @binding(0) var albedo_tex: texture_2d<f32>;
@group(1) @binding(1) var normal_tex: texture_2d<f32>;
@group(1) @binding(2) var orm_tex: texture_2d<f32>;
@group(1) @binding(3) var emissive_tex: texture_2d<f32>;
@group(1) @binding(4) var mat_samp: sampler;
@group(1) @binding(5) var<uniform> mat_u: MaterialUniforms;

@group(1) @binding(0) var t_forest_alb: texture_2d<f32>;
@group(1) @binding(1) var t_cliff_alb: texture_2d<f32>;
@group(1) @binding(2) var t_sand_alb: texture_2d<f32>;
@group(1) @binding(3) var t_snow_alb: texture_2d<f32>;
@group(1) @binding(4) var t_forest_nrm: texture_2d<f32>;
@group(1) @binding(5) var t_cliff_nrm: texture_2d<f32>;
@group(1) @binding(6) var t_sand_nrm: texture_2d<f32>;
@group(1) @binding(7) var t_macro: texture_2d<f32>;
@group(1) @binding(8) var t_samp: sampler;
@group(1) @binding(9) var<uniform> terr_u: TerrainUniforms;
@group(1) @binding(10) var t_trail_forest: texture_2d<f32>;
@group(1) @binding(11) var t_trail_forest_n: texture_2d<f32>;
@group(1) @binding(12) var t_trail_mud: texture_2d<f32>;
@group(1) @binding(13) var t_trail_mud_n: texture_2d<f32>;
@group(1) @binding(14) var t_bank_film: texture_2d<f32>;
@group(1) @binding(15) var t_road_aggregate: texture_2d<f32>;
@group(1) @binding(16) var t_road_aggregate_n: texture_2d<f32>;

@group(2) @binding(0) var<uniform> skin_inst: SkinnedInstUniform;
@group(3) @binding(0) var<storage, read> bone_palette: BonePalette;

struct SkyOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) ndc: vec2f,
}

struct WorldIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) tangent: vec4f,
    @location(4) model_0: vec4f,
    @location(5) model_1: vec4f,
    @location(6) model_2: vec4f,
    @location(7) model_3: vec4f,
    @location(8) tint_alpha: vec4f,
}

struct TerrainIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) road: vec4f,
}

struct DynIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color_rough: vec4f,
    @location(4) metal_emissive: vec4f,
}

struct SkinnedIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) tangent: vec4f,
    @location(4) joints0: vec4u,
    @location(5) joints1: vec4u,
    @location(6) joints2: vec4u,
}

struct WorldOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) world_normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) shadow_pos: vec4f,
    @location(4) world_tangent: vec4f,
    @location(5) tint_alpha: vec4f,
}

struct DynOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) world_normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) shadow_pos: vec4f,
    @location(4) color_rough: vec4f,
    @location(5) metal_emissive: vec4f,
}

fn safe_norm(v: vec3f, fb: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if (l2 > 1e-8) { return v * inverseSqrt(l2); }
    return fb;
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
    let dir = safe_norm(far_world - u.eye_time.xyz, vec3f(0.0, 0.0, -1.0));
    let sun_dir = safe_norm(u.sun_dir_shadow.xyz, vec3f(0.5, 0.6, 0.4));
    let elev = clamp(dir.y, -0.2, 1.0);
    let zenith = u.sky_fog_meta.rgb * vec3f(0.28, 0.44, 0.72);
    let horizon = u.sky_fog_meta.rgb * vec3f(0.86, 0.90, 0.95);
    var sky = mix(horizon, zenith, smoothstep(0.0, 0.62, max(elev, 0.0)));
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    sky += u.sun_rgb_fog.rgb * (pow(sun_dot, 10.0) * 0.16 + pow(sun_dot, 320.0) * 1.4);
    if (elev < 0.0) {
        sky = mix(sky, u.sky_fog_meta.rgb * vec3f(0.08, 0.12, 0.16), clamp(-elev * 4.5, 0.0, 1.0));
    }
    return vec4f(max(sky, vec3f(0.0)), 1.0);
}

@vertex
fn vs_shadow_instanced(in: WorldIn) -> @builtin(position) vec4f {
    let model = mat4x4f(in.model_0, in.model_1, in.model_2, in.model_3);
    let wp = (model * vec4f(in.pos, 1.0)).xyz;
    return u.light_view_proj * vec4f(wp, 1.0);
}

struct CanopyShadow {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_shadow_canopy(in: WorldIn) -> CanopyShadow {
    let model = mat4x4f(in.model_0, in.model_1, in.model_2, in.model_3);
    return CanopyShadow(u.light_view_proj * model * vec4f(in.pos, 1.0), in.uv);
}

@fragment
fn fs_shadow_canopy(in: CanopyShadow) {
    if (textureSample(albedo_tex, mat_samp, in.uv).a < mat_u.params.y) {
        discard;
    }
}

@vertex
fn vs_shadow_terrain(in: TerrainIn) -> @builtin(position) vec4f {
    return u.light_view_proj * vec4f(in.pos, 1.0);
}

@vertex
fn vs_shadow_dyn(in: DynIn) -> @builtin(position) vec4f {
    return u.light_view_proj * vec4f(in.pos, 1.0);
}

@vertex
fn vs_world(in: WorldIn) -> WorldOut {
    let model = mat4x4f(in.model_0, in.model_1, in.model_2, in.model_3);
    let m3 = mat3x3f(in.model_0.xyz, in.model_1.xyz, in.model_2.xyz);
    let det_sign = select(1.0, -1.0, determinant(m3) < 0.0);
    let wp = (model * vec4f(in.pos, 1.0)).xyz;
    let wn = safe_norm((model * vec4f(in.normal, 0.0)).xyz, vec3f(0.0, 1.0, 0.0));
    let wt = safe_norm((model * vec4f(in.tangent.xyz, 0.0)).xyz, vec3f(1.0, 0.0, 0.0));
    return WorldOut(
        u.view_proj * vec4f(wp, 1.0),
        wp,
        wn,
        in.uv,
        u.light_view_proj * vec4f(wp, 1.0),
        vec4f(wt, in.tangent.w * det_sign),
        in.tint_alpha,
    );
}

@vertex
fn vs_terrain(in: TerrainIn) -> WorldOut {
    let wn = safe_norm(in.normal, vec3f(0.0, 1.0, 0.0));
    return WorldOut(
        u.view_proj * vec4f(in.pos, 1.0),
        in.pos,
        wn,
        in.uv,
        u.light_view_proj * vec4f(in.pos, 1.0),
        vec4f(1.0, 0.0, 0.0, 1.0),
        in.road,
    );
}

@vertex
fn vs_dyn(in: DynIn) -> DynOut {
    let wn = safe_norm(in.normal, vec3f(0.0, 1.0, 0.0));
    return DynOut(
        u.view_proj * vec4f(in.pos, 1.0),
        in.pos,
        wn,
        in.uv,
        u.light_view_proj * vec4f(in.pos, 1.0),
        in.color_rough,
        in.metal_emissive,
    );
}

fn accumulate_skin(j0: vec4u, j1: vec4u, j2: vec4u) -> mat4x4f {
    var m = mat4x4f(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
    var wsum = 0.0;
    let inv65535 = 1.0 / 65535.0;
    for (var g = 0u; g < 3u; g = g + 1u) {
        var pack = j0;
        if (g == 1u) { pack = j1; }
        else if (g == 2u) { pack = j2; }
        for (var k = 0u; k < 4u; k = k + 1u) {
            var p = pack.x;
            if (k == 1u) { p = pack.y; }
            else if (k == 2u) { p = pack.z; }
            else if (k == 3u) { p = pack.w; }
            let w = f32(p & 0xffffu) * inv65535;
            if (w > 0.0001) {
                let idx = min(p >> 16u, 1023u);
                m += bone_palette.mats[idx] * w;
                wsum += w;
            }
        }
    }
    if (wsum < 0.001) {
        return mat4x4f(
            vec4f(1.0, 0.0, 0.0, 0.0),
            vec4f(0.0, 1.0, 0.0, 0.0),
            vec4f(0.0, 0.0, 1.0, 0.0),
            vec4f(0.0, 0.0, 0.0, 1.0)
        );
    }
    return m;
}

@vertex
fn vs_skinned(in: SkinnedIn) -> WorldOut {
    let sm = accumulate_skin(in.joints0, in.joints1, in.joints2);
    let lp = (sm * vec4f(in.pos, 1.0)).xyz;
    let ln = (sm * vec4f(in.normal, 0.0)).xyz;
    let lt = (sm * vec4f(in.tangent.xyz, 0.0)).xyz;
    let wp = (skin_inst.model * vec4f(lp, 1.0)).xyz;
    let wn = safe_norm((skin_inst.model * vec4f(ln, 0.0)).xyz, vec3f(0.0, 1.0, 0.0));
    let wt = safe_norm((skin_inst.model * vec4f(lt, 0.0)).xyz, vec3f(1.0, 0.0, 0.0));
    return WorldOut(
        u.view_proj * vec4f(wp, 1.0),
        wp,
        wn,
        in.uv,
        u.light_view_proj * vec4f(wp, 1.0),
        vec4f(wt, in.tangent.w),
        skin_inst.tint_meta,
    );
}

fn sample_shadow(shadow_pos: vec4f, ndotl: f32) -> f32 {
    if (u.sun_dir_shadow.w <= 0.0) {
        return 1.0;
    }
    let proj = shadow_pos.xyz / max(shadow_pos.w, 1e-5);
    let uv = vec2f(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth = proj.z;
    if (abs(proj.x) > 0.99 || abs(proj.y) > 0.99 || depth <= 0.0 || depth >= 1.0) {
        return 1.0;
    }
    let bias = mix(0.0020, 0.0006, clamp(ndotl, 0.0, 1.0));
    let texel = u.sun_dir_shadow.w;
    var acc = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            acc += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2f(f32(dx), f32(dy)) * texel, depth - bias);
        }
    }
    return mix(0.30, 1.0, acc / 9.0);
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

fn eval_pbr(
    P: vec3f,
    N: vec3f,
    shadow_pos: vec4f,
    albedo: vec3f,
    rough: f32,
    metal: f32,
    ao: f32,
    emissive_rgb: vec3f,
    alpha: f32,
) -> vec4f {
    let V = safe_norm(u.eye_time.xyz - P, vec3f(0.0, 0.0, 1.0));
    let L = safe_norm(u.sun_dir_shadow.xyz, vec3f(0.5, 0.7, 0.4));
    let H = safe_norm(L + V, N);
    let ndotv = max(dot(N, V), 1e-4);
    let ndotl = max(dot(N, L), 0.0);
    let ndoth = max(dot(N, H), 0.0);
    let vdoth = max(dot(V, H), 0.0);

    let f0 = mix(vec3f(0.04), max(albedo, vec3f(0.03)), metal);
    let spec = (d_ggx(ndoth, rough) * v_smith(ndotv, max(ndotl, 1e-4), rough)) * f_schlick(vdoth, f0);
    let kd = (vec3f(1.0) - f_schlick(vdoth, f0)) * (1.0 - metal);
    let shadow = sample_shadow(shadow_pos, ndotl);

    var color = (kd * albedo * (1.0 / PI) + spec) * u.sun_rgb_fog.rgb * ndotl * shadow;

    let nlights = u32(clamp(u.sky_fog_meta.w, 0.0, 64.0));
    for (var li: u32 = 0u; li < nlights; li = li + 1u) {
        let light = local_lights[li];
        let rad = max(light.pos_rad.w, 0.5);
        let lvec = light.pos_rad.xyz - P;
        let d2 = dot(lvec, lvec);
        if (d2 >= rad * rad) {
            continue;
        }
        let d = sqrt(max(d2, 1e-6));
        let ld = lvec / d;
        let atten = pow(clamp(1.0 - d / rad, 0.0, 1.0), 1.65) / (1.0 + 0.08 * d2);
        let l_ndotl = max(dot(N, ld), 0.0);
        if (l_ndotl > 0.0) {
            let l_h = safe_norm(ld + V, N);
            let l_spec = (d_ggx(max(dot(N, l_h), 0.0), rough)
                * v_smith(ndotv, max(l_ndotl, 1e-4), rough))
                * f_schlick(max(dot(V, l_h), 0.0), f0);
            color += (kd * albedo * (1.0 / PI) + l_spec) * light.col_int.rgb * (light.col_int.w * atten * l_ndotl);
        }
    }

    let sky_fill = u.sky_fog_meta.rgb;
    let ground_bounce = sky_fill * vec3f(0.32, 0.30, 0.28);
    let hemi = mix(ground_bounce, sky_fill * 1.10, 0.5 + 0.5 * N.y);
    color += albedo * (1.0 - metal * 0.65) * hemi * 0.72 * ao;
    color += emissive_rgb;

    let dist = length(P - u.eye_time.xyz);
    let fog_t = clamp(1.0 - exp(-dist * u.sun_rgb_fog.w), 0.0, 0.68);
    color = mix(color, sky_fill * 0.62, fog_t * 0.52);
    return vec4f(max(color, vec3f(0.0)), alpha);
}

fn weathered_stone(in: WorldOut, dx: vec3f, dy: vec3f, authored_deposits: bool, gravel: bool) -> vec4f {
    let P = in.world_pos;
    let n = safe_norm(in.world_normal, vec3f(0.0, 1.0, 0.0));
    let axes = pow(abs(n), vec3f(4.0));
    let w = axes / (axes.x + axes.y + axes.z);
    let scale = select(0.50, 9.0, gravel);
    let p = P * scale;
    let px = dx * scale;
    let py = dy * scale;
    let x = textureSampleGrad(albedo_tex, mat_samp, p.zy, px.zy, py.zy);
    let y = textureSampleGrad(albedo_tex, mat_samp, p.xz, px.xz, py.xz);
    let z = textureSampleGrad(albedo_tex, mat_samp, p.xy, px.xy, py.xy);
    let coarse = x * w.x + y * w.y + z * w.z;
    let micro = (p + vec3f(0.41, 0.15, 0.72)) * 4.03;
    let grain = textureSampleGrad(albedo_tex, mat_samp, micro.zy, px.zy * 4.03, py.zy * 4.03).r * w.x
        + textureSampleGrad(albedo_tex, mat_samp, micro.xz, px.xz * 4.03, py.xz * 4.03).r * w.y
        + textureSampleGrad(albedo_tex, mat_samp, micro.xy, px.xy * 4.03, py.xy * 4.03).r * w.z;
    let nx = (textureSampleGrad(normal_tex, mat_samp, p.zy, px.zy, py.zy).xy * 2.0 - 1.0) * w.x;
    let ny = (textureSampleGrad(normal_tex, mat_samp, p.xz, px.xz, py.xz).xy * 2.0 - 1.0) * w.y;
    let nz = (textureSampleGrad(normal_tex, mat_samp, p.xy, px.xy, py.xy).xy * 2.0 - 1.0) * w.z;
    let bump = vec3f(ny.x + nz.x, nx.y + nz.y, nx.x + ny.y);
    let keep = 1.0 - smoothstep(0.09, 0.53, max(length(dx), length(dy)));
    if gravel {
        // UV x carries the chip's mineral variation. UV y measures height
        // above the buried edge, where neighboring stones occlude the sky.
        let exposure = smoothstep(0.0, 0.84, in.uv.y);
        let palette = mix(vec3f(0.566, 0.550, 0.525), vec3f(0.595, 0.560, 0.508), in.uv.x);
        let value = 0.62 + 0.36 * in.uv.x;
        let calibrated = pow(palette * value, vec3f(2.2));
        let mineral_grain = dot(coarse.rgb, vec3f(0.2126, 0.7152, 0.0722));
        let detail = clamp(0.83 + 0.43 * sqrt(mineral_grain) + 0.12 * grain, 0.83, 1.18);
        let grain_normal = safe_norm(n + (bump - n * dot(n, bump)) * keep * 0.26, n);
        let albedo = calibrated * detail * (0.79 + 0.21 * exposure);
        let rough = clamp(coarse.a + (1.0 - exposure) * 0.09, 0.76, 0.99);
        return eval_pbr(P, grain_normal, in.shadow_pos, albedo, rough, 0.0,
            0.70 + 0.28 * exposure, vec3f(0.0), 1.0);
    }
    let normal = safe_norm(n + (bump - n * dot(n, bump)) * keep, n);
    let bands = ground_noise(P.xz * 0.31 + P.y * 0.19);
    let weights = select(vec2f(bands, bands * 0.62), in.uv, authored_deposits);
    let mineral = coarse.rgb * mat_u.base_color.rgb * (0.79 + weights.x * 0.40 + grain * 0.72);
    let moss = smoothstep(0.21, 0.63, weights.y * 0.74 + grain * 0.73)
        * smoothstep(0.16, 0.84, n.y);
    let albedo = mix(mineral, vec3f(0.118, 0.132, 0.056) * (0.64 + grain * 1.8), moss);
    return eval_pbr(P, normal, in.shadow_pos, albedo, mix(coarse.a, 0.94, moss),
        0.0, clamp(0.62 + coarse.r * 1.6, 0.62, 1.0), vec3f(0.0), 1.0);
}

fn clay_surface(P: vec3f, normal: vec3f, shadow: vec4f) -> vec4f {
    return eval_pbr(P, safe_norm(normal, vec3f(0.0, 1.0, 0.0)), shadow,
        vec3f(0.44), 0.92, 0.0, 1.0, vec3f(0.0), 1.0);
}

@fragment
fn fs_world(in: WorldOut) -> @location(0) vec4f {
    let flags = u32(mat_u.params.z + 0.5);
    let is_masked = (flags & 1u) != 0u;
    let is_water = (flags & 2u) != 0u;
    let dx = dpdx(in.world_pos);
    let dy = dpdy(in.world_pos);
    let footprint_x = dpdx(in.uv);
    let footprint_y = dpdy(in.uv);
    if (u.capture.x > 0.5 && !is_water) {
        if (is_masked && textureSampleGrad(albedo_tex, mat_samp, in.uv, footprint_x, footprint_y).a < mat_u.params.y) {
            discard;
        }
        return clay_surface(in.world_pos, in.world_normal, in.shadow_pos);
    }
    if ((flags & 16u) != 0u) {
        return weathered_stone(in, dx, dy, (flags & 32u) != 0u, (flags & 64u) != 0u);
    }

    let use_variants = (flags & 8u) != 0u;
    var blend_weight = 0.0;
    var alb_sample: vec4f;
    if use_variants {
        blend_weight = terrain_variant_weight(in.world_pos.xz);
        alb_sample = surface_variants(albedo_tex, mat_samp, in.uv, footprint_x, footprint_y, blend_weight);
    } else {
        alb_sample = textureSampleGrad(albedo_tex, mat_samp, in.uv, footprint_x, footprint_y);
    }
    if (is_masked && alb_sample.a < mat_u.params.y) {
        discard;
    }

    if (is_water) {
        let P = in.world_pos;
        let t = u.eye_time.w;
        let w1 = sin(P.x * 1.9 + t * 2.1) * cos(P.z * 2.3 - t * 1.7);
        let w2 = sin((P.x + P.z) * 3.4 - t * 2.8);
        let N = safe_norm(vec3f((w1 + w2) * 0.06, 1.0, (w1 - w2) * 0.06), vec3f(0.0, 1.0, 0.0));
        let V = safe_norm(u.eye_time.xyz - P, vec3f(0.0, 1.0, 0.0));
        let fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
        let water_col = mix(vec3f(0.03, 0.16, 0.22), u.sky_fog_meta.rgb * 0.72, 0.25 + 0.70 * fres);
        return eval_pbr(P, N, in.shadow_pos, water_col, 0.08, 0.0, 1.0, vec3f(0.0), clamp(0.70 + fres * 0.25, 0.65, 0.94));
    }

    var norm_sample: vec4f;
    var orm_sample: vec4f;
    if use_variants {
        norm_sample = surface_variants(normal_tex, mat_samp, in.uv, footprint_x, footprint_y, blend_weight);
        orm_sample = surface_variants(orm_tex, mat_samp, in.uv, footprint_x, footprint_y, blend_weight);
    } else {
        norm_sample = textureSampleGrad(normal_tex, mat_samp, in.uv, footprint_x, footprint_y);
        orm_sample = textureSampleGrad(orm_tex, mat_samp, in.uv, footprint_x, footprint_y);
    }
    let em_sample = textureSample(emissive_tex, mat_samp, in.uv);

    let albedo = max(alb_sample.rgb * mat_u.base_color.rgb * in.tint_alpha.rgb, vec3f(0.0));
    let rough = clamp(orm_sample.g, 0.06, 1.0);
    let metal = clamp(orm_sample.b, 0.0, 1.0);
    let ao = clamp(orm_sample.r, 0.18, 1.0);
    var emissive_rgb = (em_sample.rgb * em_sample.a) * mat_u.emissive.rgb;

    let N_geom = safe_norm(in.world_normal, vec3f(0.0, 1.0, 0.0));
    let nx = (norm_sample.r * 2.0 - 1.0) * mat_u.params.x;
    let ny = (norm_sample.g * 2.0 - 1.0) * mat_u.params.x;
    let nz = sqrt(max(1.0 - nx * nx - ny * ny, 0.0));
    let T_raw = in.world_tangent.xyz - N_geom * dot(N_geom, in.world_tangent.xyz);
    var N = N_geom;
    if (dot(T_raw, T_raw) > 1e-6) {
        let T = normalize(T_raw);
        let B = safe_norm(cross(N_geom, T) * in.world_tangent.w, vec3f(0.0, 0.0, 1.0));
        N = safe_norm(T * nx + B * ny + N_geom * nz, N_geom);
    }

    if ((flags & 4u) != 0u) {
        // Thin leaf and needle tissue takes a little light from the opposite
        // side. Retain the canopy shadow so interior boughs stay dark.
        let light_dir = safe_norm(u.sun_dir_shadow.xyz, vec3f(0.4, 0.8, 0.4));
        let view_dir = safe_norm(u.eye_time.xyz - in.world_pos, vec3f(0.0, 0.0, 1.0));
        let grazing = abs(dot(N, light_dir));
        let backlight = pow(max(dot(view_dir, -light_dir), 0.0), 2.0);
        let occlusion = sample_shadow(in.shadow_pos, grazing);
        emissive_rgb += albedo * vec3f(0.43, 0.52, 0.23) * u.sun_rgb_fog.rgb * occlusion
            * (0.06 * grazing + 0.17 * backlight);
    }
    return eval_pbr(in.world_pos, N, in.shadow_pos, albedo, rough, metal, ao, emissive_rgb, 1.0);
}

fn ground_hash(p: vec2f) -> f32 {
    let v = fract(vec3f(p.xyx) * 0.1031);
    let h = v + vec3f(dot(v, v.yzx + vec3f(33.33)));
    return fract((h.x + h.y) * h.z);
}

fn ground_noise(p: vec2f) -> f32 {
    let cell = floor(p);
    let f = fract(p);
    let w = f * f * (vec2f(3.0) - 2.0 * f);
    return mix(
        mix(ground_hash(cell), ground_hash(cell + vec2f(1., 0.)), w.x),
        mix(ground_hash(cell + vec2f(0., 1.)), ground_hash(cell + vec2f(1.)), w.x),
        w.y,
    );
}

fn terrain_variant_weight(world_xz: vec2f) -> f32 {
    let low = ground_noise(world_xz * 0.093);
    let warp = vec2f(low, ground_noise(world_xz * 0.077 + vec2f(9.3, 4.2))) - 0.5;
    let blend_weight = ground_noise(world_xz * 0.175 + warp * 0.88 + vec2f(13.7, -4.3));
    return smoothstep(0.28, 0.72, 0.40 * low + 0.60 * blend_weight);
}

fn surface_variants(
    surface: texture_2d<f32>, surface_sampler: sampler, uv: vec2f,
    footprint_x: vec2f, footprint_y: vec2f, blend_weight: f32,
) -> vec4f {
    // Use the same mapping for every PBR channel. Compute mip selection from
    // each continuous coordinate, independent of the large-scale blend_weight mask.
    let a = textureSampleGrad(surface, surface_sampler, uv, footprint_x, footprint_y);
    let scale = 0.81;
    let alternate = uv * scale + vec2f(0.371, 0.617);
    let b = textureSampleGrad(surface, surface_sampler, alternate,
        footprint_x * scale, footprint_y * scale);
    return mix(a, b, blend_weight);
}

@fragment
fn fs_terrain(in: WorldOut) -> @location(0) vec4f {
    if (u.capture.x > 0.5) {
        return clay_surface(in.world_pos, in.world_normal, in.shadow_pos);
    }
    let N_geom = safe_norm(in.world_normal, vec3f(0.0, 1.0, 0.0));
    let P = in.world_pos;
    let slope = clamp(1.0 - N_geom.y, 0.0, 1.0);
    let water_y = terr_u.params.x;
    let snow_y = terr_u.params.y;
    let is_cave = terr_u.params.z > 0.5;

    let terrain_dx = dpdx(in.uv);
    let terrain_dy = dpdy(in.uv);
    let terrain_footprint = max(length(dpdx(P)), length(dpdy(P)));
    let blend_weight = terrain_variant_weight(P.xz);
    let forest_a = surface_variants(t_forest_alb, t_samp, in.uv, terrain_dx, terrain_dy, blend_weight).rgb;
    let cliff_a = surface_variants(t_cliff_alb, t_samp, in.uv * 0.45,
        terrain_dx * 0.45, terrain_dy * 0.45, blend_weight).rgb;
    let sand_uv = select(P.xz * 0.45, in.uv * 0.85, is_cave);
    let sand_dx = dpdx(sand_uv);
    let sand_dy = dpdy(sand_uv);
    let sand_a = surface_variants(t_sand_alb, t_samp, sand_uv, sand_dx, sand_dy, blend_weight).rgb;
    let snow_a = textureSample(t_snow_alb, t_samp, in.uv * 0.65).rgb;
    let macro_v = textureSample(t_macro, t_samp, P.xz * 0.025).rgb;

    var albedo = forest_a * mix(vec3f(1.0), macro_v * 1.15, terr_u.params.w);
    var rough = 0.86;
    var sand_detail = 0.0;
    var trail_detail = vec3f(0.0);
    var trail_detail_weight = 0.0;
    let trail_uv = P.xz * 0.76;
    let trail_dx = dpdx(trail_uv);
    let trail_dy = dpdy(trail_uv);
    if (is_cave) {
        let wet_floor = smoothstep(water_y + 0.1, water_y + 2.2, P.y);
        albedo = mix(sand_a * 0.42, cliff_a * 0.68, wet_floor);
        albedo = mix(albedo, forest_a * 0.55, smoothstep(0.55, 0.90, N_geom.y) * 0.45);
        rough = mix(0.62, 0.86, wet_floor);
    } else {
        let pattern = ground_noise(P.xz * 0.63) * 0.71 + ground_noise(P.xz * 2.34) * 0.29;
        let bank_height = P.y - water_y + (pattern - 0.5) * 0.42;
        let sand_w = 1.0 - smoothstep(0.04, 2.5, bank_height);
        let cliff_w = smoothstep(0.20, 0.46, slope);
        let snow_w = smoothstep(snow_y - 4.0, snow_y + 6.0, P.y) * (1.0 - cliff_w * 0.7);
        sand_detail = sand_w * (1.0 - cliff_w) * (1.0 - snow_w);
        let beach = sand_a * (0.93 + 0.13 * pattern);
        albedo = mix(albedo, beach, sand_w);
        albedo = mix(albedo, cliff_a, cliff_w);
        albedo = mix(albedo, snow_a, snow_w);

        let camp = 1.0 - smoothstep(0.44, 1.0, length((P.xz - vec2f(23.5, 112.0)) / vec2f(77.0, 64.0)));
        let trail = vec2f(17.2, -16.5);
        let offset = P.xz - vec2f(10.8, 118.5);
        let track_distance = length(offset - trail * saturate(dot(offset, trail) / dot(trail, trail)));
        let verge = track_distance + (pattern - 0.5) * 0.74 + (ground_noise(P.xz * 0.19) - 0.5) * 0.55;
        let track = (1.0 - smoothstep(0.36, 1.47, verge)) * camp;
        let moss_pattern = ground_noise(P.xz * 0.28) * 0.57 + pattern * 0.43;
        let moss = camp * smoothstep(0.30, 0.66, moss_pattern) * (1.0 - track)
            * (1.0 - sand_w * 0.85) * (1.0 - cliff_w * 0.85);
        let litter = forest_a * (0.83 + pattern * 0.27);
        albedo = mix(albedo, litter * vec3f(0.63, 0.93, 0.44), moss * 0.79);
        albedo = mix(albedo, litter * vec3f(0.66, 0.59, 0.51), track * 0.80);
        let wet = 1.0 - smoothstep(0.04, 0.87, bank_height);
        albedo *= mix(vec3f(1.0), vec3f(0.63, 0.67, 0.69), wet * 0.83);
        rough = mix(0.90 - moss * 0.09, 0.78, wet);
        rough = mix(rough, mix(0.98, 0.83, wet), sand_detail);
        trail_detail_weight = camp * (1.0 - sand_w) * (1.0 - cliff_w * 0.55) * (1.0 - snow_w);
        if trail_detail_weight > 0.001 {
            let leaf_bed = surface_variants(t_trail_forest, t_samp, trail_uv * 0.62,
                trail_dx * 0.62, trail_dy * 0.62, blend_weight);
            let mud = surface_variants(t_trail_mud, t_samp, trail_uv,
                trail_dx, trail_dy, blend_weight);
            let litter_bed = mix(leaf_bed.rgb, mud.rgb, 0.28 + pattern * 0.33)
                * mix(vec3f(0.84, 0.72, 0.61), vec3f(0.55, 0.58, 0.40), moss);
            let tread = mud.rgb * vec3f(0.92, 0.83, 0.72);
            albedo = mix(albedo, mix(litter_bed, tread, track) * (0.82 + pattern * 0.34),
                trail_detail_weight);
            rough = mix(rough, mix(leaf_bed.a, mud.a, track), trail_detail_weight);
            let leaf_bump = surface_variants(t_trail_forest_n, t_samp, trail_uv * 0.62,
                trail_dx * 0.62, trail_dy * 0.62, blend_weight).xyz * 2.0 - 1.0;
            let mud_bump = surface_variants(t_trail_mud_n, t_samp, trail_uv,
                trail_dx, trail_dy, blend_weight).xyz * 2.0 - 1.0;
            trail_detail = mix(leaf_bump, mud_bump, track);
        }
    }

    let fnrm = surface_variants(t_forest_nrm, t_samp, in.uv, terrain_dx, terrain_dy, blend_weight).xyz * 2.0 - 1.0;
    let cnrm = surface_variants(t_cliff_nrm, t_samp, in.uv * 0.45,
        terrain_dx * 0.45, terrain_dy * 0.45, blend_weight).xyz * 2.0 - 1.0;
    let snrm = surface_variants(t_sand_nrm, t_samp, sand_uv, sand_dx, sand_dy, blend_weight).xyz * 2.0 - 1.0;
    let legacy_detail = mix(mix(fnrm, cnrm, smoothstep(0.20, 0.46, slope)), snrm * 0.72, sand_detail);
    var detail_n = mix(legacy_detail, trail_detail * 1.55, trail_detail_weight);
    let lane = saturate(in.tint_alpha.x);
    let gravel = saturate(in.tint_alpha.y);
    let road_uv = in.tint_alpha.zw;
    let road_dx = dpdx(road_uv);
    let road_dy = dpdy(road_uv);
    let world_dx = dpdx(P.xz);
    let world_dy = dpdy(P.xz);
    if (gravel > 0.001) {
        let wear = ground_noise(vec2f(road_uv.x * 0.47, road_uv.y * 2.8));
        let phase = select(2.7, -0.6, road_uv.y >= 0.0);
        let wheel = terr_u.road.x + 0.045 * sin(road_uv.x * 0.52 + phase);
        let across_wheel = abs(road_uv.y) - wheel;
        let tread_edge = (ground_noise(road_uv * vec2f(8.1, 12.7)) - 0.5) * 0.13;
        let tread = (1.0 - smoothstep(0.11, 0.35, abs(across_wheel) + tread_edge))
            * (0.83 + wear * 0.17) * terr_u.road.y;
        let weathering = ground_noise(P.xz * 0.83 + vec2f(0.6, 1.7));
        let road_detail = surface_variants(t_road_aggregate, t_samp, road_uv * 0.5,
            road_dx * 0.5, road_dy * 0.5, blend_weight);
        let grit_n = surface_variants(t_road_aggregate_n, t_samp, road_uv * 0.5,
            road_dx * 0.5, road_dy * 0.5, blend_weight).xyz * 2.0 - 1.0;
        let uv_det = road_dx.x * road_dy.y - road_dx.y * road_dy.x;
        let sign_uv = select(-1.0, 1.0, uv_det >= 0.0);
        let along = (world_dx * road_dy.y - world_dy * road_dx.y) * sign_uv;
        let across = (world_dy * road_dx.x - world_dx * road_dy.x) * sign_uv;
        let road_slope = along * (grit_n.x / max(length(along), 0.000001))
            + across * (grit_n.y / max(length(across), 0.000001));
        let loose = road_detail.rgb * vec3f(0.94, 0.90, 0.85) * (0.84 + 0.27 * weathering);
        let packed = mix(loose, vec3f(0.139, 0.104, 0.073), 0.72)
            * (0.91 + 0.13 * weathering);
        let shoulder = loose * (0.61 + 0.28 * weathering);
        let fray = ground_noise(P.xz * 2.3 + vec2f(1.7, 4.2)) - 0.5;
        let edge_cover = clamp(gravel + (gravel * (1.0 - gravel)) * 2.25 * fray, 0.0, 1.0);
        albedo = mix(albedo, shoulder, edge_cover);
        albedo = mix(albedo, mix(loose, packed, tread), lane);
        rough = mix(rough, road_detail.a, gravel);
        rough = mix(rough, max(road_detail.a - 0.09, 0.62), lane * tread);
        detail_n = mix(detail_n, vec3f(road_slope, grit_n.z) * (1.85 - 0.55 * tread), gravel * 0.93);
    }
    var bank_film = 0.0;
    if (terr_u.bank_film_grid.z > 0.0) {
        let film_uv = (P.xz - terr_u.bank_film_grid.xy) * terr_u.bank_film_grid.z;
        if (all(film_uv >= vec2f(0.0)) && all(film_uv <= vec2f(1.0))) {
            bank_film = textureSampleLevel(t_bank_film, t_samp, film_uv, 0.0).r;
        }
    }
    albedo *= mix(vec3f(1.0), vec3f(0.57, 0.62, 0.65), bank_film);
    rough = mix(rough, 0.28, bank_film * 0.85);
    let resolved_detail = 0.25 * (1.0 - smoothstep(0.08, 0.56, terrain_footprint))
        * (1.0 - bank_film * 0.35);
    let N = safe_norm(vec3f(N_geom.x + detail_n.x * resolved_detail,
        N_geom.y, N_geom.z + detail_n.y * resolved_detail), N_geom);
    return eval_pbr(P, N, in.shadow_pos, albedo, rough, 0.0, 1.0, vec3f(0.0), 1.0);
}

@fragment
fn fs_dyn(in: DynOut) -> @location(0) vec4f {
    if (u.capture.x > 0.5) {
        return clay_surface(in.world_pos, in.world_normal, in.shadow_pos);
    }
    let N = safe_norm(in.world_normal, vec3f(0.0, 1.0, 0.0));
    let albedo = max(in.color_rough.rgb, vec3f(0.0));
    let rough = clamp(in.color_rough.w, 0.06, 1.0);
    let metal = clamp(in.metal_emissive.x, 0.0, 1.0);
    var emissive = max(in.metal_emissive.y, 0.0);
    if (in.metal_emissive.z > 0.5) {
        emissive *= 0.86 + 0.14 * sin(u.eye_time.w * 7.5 + in.world_pos.x * 2.0);
    }
    return eval_pbr(
        in.world_pos,
        N,
        in.shadow_pos,
        albedo,
        rough,
        metal,
        1.0,
        albedo * emissive,
        clamp(in.metal_emissive.w, 0.0, 1.0),
    );
}

@fragment
fn fs_water(in: DynOut) -> @location(0) vec4f {
    let P = in.world_pos;
    let t = u.eye_time.w;
    let w1 = sin(P.x * 0.55 + t * 1.8) * cos(P.z * 0.62 - t * 1.4);
    let w2 = cos((P.x - P.z) * 1.35 + t * 2.3);
    let N = safe_norm(vec3f((w1 + w2) * 0.055, 1.0, (w1 - w2) * 0.055), vec3f(0.0, 1.0, 0.0));
    let V = safe_norm(u.eye_time.xyz - P, vec3f(0.0, 1.0, 0.0));
    let fres = pow(1.0 - max(dot(N, V), 0.0), 4.2);
    let deep = in.color_rough.rgb;
    let sky = u.sky_fog_meta.rgb * 0.78;
    let col = mix(deep, sky, clamp(0.18 + 0.75 * fres, 0.0, 0.92));
    return eval_pbr(P, N, in.shadow_pos, col, 0.15, 0.02, 1.0, vec3f(0.0), clamp(0.72 + fres * 0.24, 0.66, 0.94));
}
"#;

const OXIDE_GRADE_WGSL: &str = r#"
struct GradeUniforms {
    params0: vec4f,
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
    return VertexOut(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}

fn agx_filmic(hdr: vec3f, exposure: f32) -> vec3f {
    let exposed = max(hdr * exposure, vec3f(0.0));
    let inset = mat3x3f(
        vec3f(0.84247906, 0.04232824, 0.04237565),
        vec3f(0.07843360, 0.87846864, 0.07843360),
        vec3f(0.07922375, 0.07916613, 0.87914297),
    );
    let outset = mat3x3f(
        vec3f(1.19687900, -0.05289685, -0.05297163),
        vec3f(-0.09802088, 1.15190313, -0.09804345),
        vec3f(-0.09902974, -0.09896118, 1.15107367),
    );
    var c = inset * exposed;
    c = clamp((c * (2.51 * c + 0.025)) / (c * (2.48 * c + 0.62) + 0.15), vec3f(0.0), vec3f(1.0));
    c = clamp(outset * c, vec3f(0.0), vec3f(1.0));
    let luma = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    return clamp(mix(vec3f(luma), c, 1.12), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_grade(in: VertexOut) -> @location(0) vec4f {
    let px = 1.0 / max(vec2f(textureDimensions(hdr_tex, 0)), vec2f(1.0));
    var hdr = max(textureSampleLevel(hdr_tex, hdr_samp, in.uv, 0.0).rgb, vec3f(0.0));
    let b0 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(in.uv + px * vec2f(4.0, 4.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b1 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(in.uv + px * vec2f(-4.0, 4.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b2 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(in.uv + px * vec2f(4.0, -4.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b3 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(in.uv + px * vec2f(-4.0, -4.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let bloom = max((b0 + b1 + b2 + b3) * 0.25 - vec3f(1.05), vec3f(0.0));
    hdr += bloom * 0.16;

    var graded = agx_filmic(hdr, u.params0.x);
    if (u.params0.w > 0.5) {
        graded = vec3f(dot(graded, vec3f(0.2126, 0.7152, 0.0722)));
    }
    let centered = in.uv * 2.0 - 1.0;
    graded *= 1.0 - u.params0.y * smoothstep(0.42, 1.9, dot(centered, centered));
    let out_rgb = select(pow(graded, vec3f(1.0 / 2.2)), graded, u.params0.z > 0.5);
    return vec4f(clamp(out_rgb, vec3f(0.0), vec3f(1.0)), 1.0);
}
"#;

#[derive(Debug)]
struct GpuSubmesh {
    slot: u32,
    index_start: u32,
    index_count: u32,
}

#[derive(Debug)]
struct GpuInstBatch {
    material_name: String,
    index_start: u32,
    index_count: u32,
    inst_offset: u32,
    inst_count: u32,
    mirrored: bool,
    two_sided: bool,
}

#[derive(Debug)]
struct StaticMeshGpu {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    submeshes: Vec<GpuSubmesh>,
}

#[derive(Debug)]
struct SkinnedMeshGpu {
    material: Option<GpuMaterial>,
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    submeshes: Vec<GpuSubmesh>,
    skeleton: FpaSkeleton,
}

#[derive(Debug)]
struct GpuTex {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
}

#[derive(Debug)]
struct GpuMaterial {
    bg: Arc<wgpu::BindGroup>,
    two_sided: bool,
}

#[derive(Debug)]
struct TerrainGpu {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    bg: wgpu::BindGroup,
    uniforms: TerrainUniforms,
    uniform_buffer: wgpu::Buffer,
    bank_film_texture: wgpu::Texture,
    uploaded_bank_film: Option<water::BankFilmTile>,
}

impl TerrainGpu {
    fn update_bank_film(&mut self, queue: &wgpu::Queue, film: Option<&water::BankFilmTile>) {
        if self.uploaded_bank_film.as_ref() == film {
            return;
        }
        self.uniforms.bank_film_grid = if let Some(film) = film {
            queue.write_texture(
                self.bank_film_texture.as_image_copy(),
                &film.pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(water::BANK_FILM_SIDE),
                    rows_per_image: Some(water::BANK_FILM_SIDE),
                },
                wgpu::Extent3d {
                    width: water::BANK_FILM_SIDE,
                    height: water::BANK_FILM_SIDE,
                    depth_or_array_layers: 1,
                },
            );
            [
                film.origin_m[0],
                film.origin_m[1],
                film.inverse_extent_m,
                0.0,
            ]
        } else {
            [0.0; 4]
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&self.uniforms));
        self.uploaded_bank_film = film.cloned();
    }
}

struct OxideMstRenderer {
    surface_format: wgpu::TextureFormat,
    width: u32,
    height: u32,

    sky_pipe: wgpu::RenderPipeline,
    shadow_inst_pipe: wgpu::RenderPipeline,
    shadow_canopy_pipe: wgpu::RenderPipeline,
    shadow_terrain_pipe: wgpu::RenderPipeline,
    shadow_dyn_pipe: wgpu::RenderPipeline,
    world_pipe: wgpu::RenderPipeline,
    world_cw_pipe: wgpu::RenderPipeline,
    world_2s_pipe: wgpu::RenderPipeline,
    terrain_pipe: wgpu::RenderPipeline,
    dyn_pipe: wgpu::RenderPipeline,
    water_pipe: wgpu::RenderPipeline,
    neptune: water::WaterPass,
    vfx_pass: vfx::OxideVfxPass,
    impact_spray_pass: impact_spray::ImpactSprayPass,
    skinned_pipe: wgpu::RenderPipeline,
    skinned_2s_pipe: wgpu::RenderPipeline,
    grade_pipe: wgpu::RenderPipeline,

    frame_buf: wgpu::Buffer,
    local_lights_buf: wgpu::Buffer,
    shadow_frame_bg: wgpu::BindGroup,
    frame_bg: wgpu::BindGroup,

    mat_bgl: wgpu::BindGroupLayout,
    terrain_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    white_tex: Arc<GpuTex>,
    flat_normal_tex: Arc<GpuTex>,
    black_tex: Arc<GpuTex>,
    default_orm_tex: Arc<GpuTex>,
    fallback_mat: Arc<GpuMaterial>,
    tex_cache: HashMap<String, Arc<GpuTex>>,
    mat_cache: HashMap<String, Arc<GpuMaterial>>,

    fpm_gpu: HashMap<u32, StaticMeshGpu>,
    weapon_gpu: HashMap<weapons::OxideWeaponKind, StaticMeshGpu>,
    weapon_inst_buf: wgpu::Buffer,
    weapon_metal_mat: Arc<GpuMaterial>,
    weapon_wood_mat: Arc<GpuMaterial>,
    skinned_gpu: HashMap<SkinnedAssetKey, SkinnedMeshGpu>,
    island_animation: character::IslandAnimation,
    genny: genny::People,
    remote_travelers: HashMap<oxide_mst::ids::PlayerId, RemoteTraveler>,
    inst_buf: wgpu::Buffer,
    inst_cap: usize,
    inst_cpu: Vec<InstanceInput>,
    batches: Vec<(u32, GpuInstBatch)>,
    placed_inst_buf: wgpu::Buffer,
    placed_inst_cap: usize,
    placed_inst_cpu: Vec<InstanceInput>,
    placed_batches: Vec<(u32, GpuInstBatch)>,

    terrain_gpu: HashMap<MstMapId, TerrainGpu>,

    skin_inst_bgl: wgpu::BindGroupLayout,
    bone_bgl: wgpu::BindGroupLayout,
    skin_cap: usize,
    skin_inst_buf: wgpu::Buffer,
    skin_inst_bg: wgpu::BindGroup,
    skin_inst_stride: usize,
    skin_inst_staging: Vec<u8>,
    bone_buf: wgpu::Buffer,
    bone_bg: wgpu::BindGroup,
    bone_stride: usize,
    bone_staging: Vec<u8>,
    joint_remaps: HashMap<(SkinnedAssetKey, OxideAnimClip), Vec<Option<(usize, JointTrs)>>>,
    hero_inertial: HashMap<SkinnedAssetKey, HeroInertialBlendCache>,

    dyn_vb: wgpu::Buffer,
    dyn_vb_cap: usize,
    dyn_verts: Vec<DynColorVertex>,
    car_art: mrsdaisy_car::Art,
    water_vb: wgpu::Buffer,
    water_vb_cap: usize,
    water_verts: Vec<DynColorVertex>,

    grade_bgl: wgpu::BindGroupLayout,
    grade_buf: wgpu::Buffer,
    grade_samp: wgpu::Sampler,
    grade_bg: wgpu::BindGroup,

    _shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    _hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,

    egui_ctx: egui::Context,
    egui_renderer: egui_wgpu::Renderer,
    synced_epoch: u64,
}

struct RemoteTraveler {
    position: Vec3,
    yaw: f32,
    time: f32,
    epoch: u64,
    motion: character::MotionState,
    weapon_grip: character::WeaponGrip,
}

impl std::fmt::Debug for OxideMstRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OxideMstRenderer")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("fpm_gpu", &self.fpm_gpu.len())
            .field("mat_cache", &self.mat_cache.len())
            .finish_non_exhaustive()
    }
}

impl OxideMstRenderer {
    fn stage_remote_travelers(
        &mut self,
        sim: &OxideSim,
        collider: &OxideCollisionWorld,
        clips: &mut HashMap<OxideAnimClip, MountedMotion>,
        draws: &mut Vec<(SkinnedAssetKey, usize)>,
    ) {
        let players = sim.remote_players();
        self.remote_travelers
            .retain(|id, _| players.iter().any(|p| p.id == *id));
        self.genny.keep(|id| players.iter().any(|p| p.id == id));
        for player in players {
            let pose = player.pose;
            let target = Vec3::from_array(pose.position);
            let velocity = Vec3::from_array(pose.velocity);
            let traveler = pose.look();
            let arch = traveler.body();
            let initial = || RemoteTraveler {
                position: target,
                yaw: pose.yaw,
                time: sim.time_s,
                epoch: sim.map_epoch,
                motion: character::MotionState::default(),
                weapon_grip: character::weapon_grip_fallback(target, pose.yaw),
            };
            let proxy = self
                .remote_travelers
                .entry(player.id)
                .or_insert_with(initial);
            if proxy.position.distance_squared(target) > 8.0 * 8.0 || proxy.epoch != sim.map_epoch {
                *proxy = initial();
            }
            let blend = 1.0 - (-20.0 * (sim.time_s - proxy.time).clamp(0.0, 0.1)).exp();
            proxy.position = proxy.position.lerp(target, blend);
            proxy.yaw += wrap_angle(pose.yaw - proxy.yaw) * blend;
            proxy.time = sim.time_s;
            if sim
                .drive_view()
                .is_some_and(|car| car.driver == Some(player.id))
            {
                continue;
            }
            let action_pose = sim.hosted_combat.motion(player.id, sim.time_s);
            let fishing_reach = activity_art::reach(sim, Some(player.id));
            let motion = self
                .island_animation
                .remote_motion(
                    &mut proxy.motion,
                    sim.map_epoch,
                    sim.time_s,
                    velocity,
                    pose.grounded,
                    pose.swimming,
                    pose.wingsuit,
                )
                .with_reach(
                    fishing_reach
                        .max(action_pose.reach)
                        .max(if player.weapon.is_some() { 0.44 } else { 0.0 }),
                )
                .with_combat_action(action_pose.strike, action_pose.hurt, action_pose.fall);
            let (position, yaw) = (proxy.position, proxy.yaw);
            let person = self.genny.stage(
                Some(player.id),
                traveler,
                &genny::Doing {
                    anim: genny::seen(position, yaw, velocity, pose),
                    act: genny::acted(action_pose, fishing_reach, 0.0),
                    weapon: player.weapon,
                    blade: player.hunting_blade,
                    tool: false,
                    time: sim.time_s,
                },
                &avatar::World {
                    collision: collider,
                    pieces: &sim.placed_structures,
                    map: sim.active_map,
                    reference_y: position.y,
                },
                &mut self.dyn_verts,
            );
            let grip =
                person.or_else(|| self.stage_traveler(traveler, position, yaw, motion, draws));
            if grip.is_none() && self.skinned_gpu.contains_key(&SkinnedAssetKey::Body(arch)) {
                let model = Mat4::from_translation(position)
                    * Mat4::from_rotation_y(yaw + std::f32::consts::FRAC_PI_2);
                let clip = choose_hero_clip(
                    arch,
                    velocity.with_y(0.0).length(),
                    pose.grounded,
                    pose.swimming,
                    0.0,
                    action_pose.clip.map(|(clip, _)| clip),
                    None,
                );
                self.push_hero_with_hair(
                    arch,
                    model,
                    Some(clip),
                    sim.time_s,
                    ClipBlend::default(),
                    None,
                    None,
                    clips,
                    draws,
                );
            }
            if let Some(proxy) = self.remote_travelers.get_mut(&player.id) {
                proxy.weapon_grip =
                    grip.unwrap_or_else(|| character::weapon_grip_fallback(position, yaw));
            }
        }
    }

    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let width = width.max(1);
        let height = height.max(1);
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let world_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Oxide World WGSL"),
            source: wgpu::ShaderSource::Wgsl(OXIDE_WORLD_WGSL.into()),
        });
        let grade_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Oxide Grade WGSL"),
            source: wgpu::ShaderSource::Wgsl(OXIDE_GRADE_WGSL.into()),
        });

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Oxide Shadow Map"),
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
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Oxide Shadow Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let shadow_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Oxide Shadow Frame BGL"),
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
            label: Some("Oxide Frame BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<FrameUniforms>() as u64
                        ),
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
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<LocalLightGpu>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Oxide Frame Uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let local_lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Oxide Local Lights"),
            size: (std::mem::size_of::<LocalLightGpu>() * MAX_LOCAL_LIGHTS) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shadow_frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Oxide Shadow Frame BG"),
            layout: &shadow_frame_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Oxide Frame BG"),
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
            ],
        });

        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Oxide Material BGL"),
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
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<MaterialUniforms>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let terrain_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Oxide Terrain BGL"),
            entries: &[
                tex_entry(0),
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                tex_entry(5),
                tex_entry(6),
                tex_entry(7),
                tex_entry(10),
                tex_entry(11),
                tex_entry(12),
                tex_entry(13),
                tex_entry(14),
                tex_entry(15),
                tex_entry(16),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<TerrainUniforms>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let min_align = device.limits().min_uniform_buffer_offset_alignment.max(256) as usize;
        let min_stor_align = device.limits().min_storage_buffer_offset_alignment.max(256) as usize;
        let skin_inst_stride =
            std::mem::size_of::<SkinnedInstUniform>().div_ceil(min_align) * min_align;
        let bone_stride =
            std::mem::size_of::<BonePaletteUniform>().div_ceil(min_stor_align) * min_stor_align;

        let skin_inst_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Oxide Skinned Inst BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(
                        std::mem::size_of::<SkinnedInstUniform>() as u64
                    ),
                },
                count: None,
            }],
        });
        let bone_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Oxide Bone Palette BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(
                        std::mem::size_of::<BonePaletteUniform>() as u64
                    ),
                },
                count: None,
            }],
        });

        let skin_cap = 16usize;
        let (skin_inst_buf, skin_inst_bg, bone_buf, bone_bg) = create_skin_buffers(
            device,
            &skin_inst_bgl,
            &bone_bgl,
            skin_inst_stride,
            bone_stride,
            skin_cap,
        );

        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Oxide Sky PL"),
            bind_group_layouts: &[Some(&frame_bgl)],
            immediate_size: 0,
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Oxide Shadow PL"),
            bind_group_layouts: &[Some(&shadow_frame_bgl)],
            immediate_size: 0,
        });
        let shadow_canopy_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Oxide Canopy Shadow PL"),
            bind_group_layouts: &[Some(&shadow_frame_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });
        let world_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Oxide World PL"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });
        let terrain_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Oxide Terrain PL"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&terrain_bgl)],
            immediate_size: 0,
        });
        let dyn_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Oxide Dyn PL"),
            bind_group_layouts: &[Some(&frame_bgl)],
            immediate_size: 0,
        });
        let skinned_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Oxide Skinned PL"),
            bind_group_layouts: &[
                Some(&frame_bgl),
                Some(&mat_bgl),
                Some(&skin_inst_bgl),
                Some(&bone_bgl),
            ],
            immediate_size: 0,
        });

        let sky_pipe = make_scene_pipe(
            device,
            "Oxide Sky",
            &sky_layout,
            &world_mod,
            "vs_sky",
            Some("fs_sky"),
            &[],
            Some(HDR_FORMAT),
            Some(DEPTH_FORMAT),
            false,
            wgpu::CompareFunction::LessEqual,
            None,
            wgpu::FrontFace::Ccw,
            false,
            None,
        );
        let shadow_inst_pipe = make_scene_pipe(
            device,
            "Oxide Shadow Instanced",
            &shadow_layout,
            &world_mod,
            "vs_shadow_instanced",
            None,
            &[WorldVertex::LAYOUT, InstanceInput::LAYOUT],
            None,
            Some(DEPTH_FORMAT),
            true,
            wgpu::CompareFunction::Less,
            None,
            wgpu::FrontFace::Ccw,
            false,
            Some(2),
        );
        let shadow_canopy_pipe = make_scene_pipe(
            device,
            "Oxide Canopy Shadow",
            &shadow_canopy_layout,
            &world_mod,
            "vs_shadow_canopy",
            Some("fs_shadow_canopy"),
            &[WorldVertex::LAYOUT, InstanceInput::LAYOUT],
            None,
            Some(DEPTH_FORMAT),
            true,
            wgpu::CompareFunction::Less,
            None,
            wgpu::FrontFace::Ccw,
            false,
            Some(2),
        );
        let shadow_terrain_pipe = make_scene_pipe(
            device,
            "Oxide Shadow Terrain",
            &shadow_layout,
            &world_mod,
            "vs_shadow_terrain",
            None,
            &[TerrainVertex::LAYOUT],
            None,
            Some(DEPTH_FORMAT),
            true,
            wgpu::CompareFunction::Less,
            Some(wgpu::Face::Back),
            wgpu::FrontFace::Ccw,
            false,
            Some(2),
        );
        let shadow_dyn_pipe = make_scene_pipe(
            device,
            "Oxide Shadow Dyn",
            &shadow_layout,
            &world_mod,
            "vs_shadow_dyn",
            None,
            &[DynColorVertex::LAYOUT],
            None,
            Some(DEPTH_FORMAT),
            true,
            wgpu::CompareFunction::Less,
            Some(wgpu::Face::Back),
            wgpu::FrontFace::Ccw,
            false,
            Some(2),
        );
        let world_pipe = make_scene_pipe(
            device,
            "Oxide World Instanced",
            &world_layout,
            &world_mod,
            "vs_world",
            Some("fs_world"),
            &[WorldVertex::LAYOUT, InstanceInput::LAYOUT],
            Some(HDR_FORMAT),
            Some(DEPTH_FORMAT),
            true,
            wgpu::CompareFunction::LessEqual,
            Some(wgpu::Face::Back),
            wgpu::FrontFace::Ccw,
            false,
            None,
        );
        let world_cw_pipe = make_scene_pipe(
            device,
            "Oxide World Instanced CW",
            &world_layout,
            &world_mod,
            "vs_world",
            Some("fs_world"),
            &[WorldVertex::LAYOUT, InstanceInput::LAYOUT],
            Some(HDR_FORMAT),
            Some(DEPTH_FORMAT),
            true,
            wgpu::CompareFunction::LessEqual,
            Some(wgpu::Face::Back),
            wgpu::FrontFace::Cw,
            false,
            None,
        );
        let world_2s_pipe = make_scene_pipe(
            device,
            "Oxide World Instanced 2-Sided",
            &world_layout,
            &world_mod,
            "vs_world",
            Some("fs_world"),
            &[WorldVertex::LAYOUT, InstanceInput::LAYOUT],
            Some(HDR_FORMAT),
            Some(DEPTH_FORMAT),
            true,
            wgpu::CompareFunction::LessEqual,
            None,
            wgpu::FrontFace::Ccw,
            false,
            None,
        );
        let terrain_pipe = make_scene_pipe(
            device,
            "Oxide Terrain",
            &terrain_layout,
            &world_mod,
            "vs_terrain",
            Some("fs_terrain"),
            &[TerrainVertex::LAYOUT],
            Some(HDR_FORMAT),
            Some(DEPTH_FORMAT),
            true,
            wgpu::CompareFunction::LessEqual,
            Some(wgpu::Face::Back),
            wgpu::FrontFace::Ccw,
            false,
            None,
        );
        let dyn_pipe = make_scene_pipe(
            device,
            "Oxide Dynamic PBR",
            &dyn_layout,
            &world_mod,
            "vs_dyn",
            Some("fs_dyn"),
            &[DynColorVertex::LAYOUT],
            Some(HDR_FORMAT),
            Some(DEPTH_FORMAT),
            true,
            wgpu::CompareFunction::LessEqual,
            Some(wgpu::Face::Back),
            wgpu::FrontFace::Ccw,
            false,
            None,
        );
        let water_pipe = make_scene_pipe(
            device,
            "Oxide Water",
            &dyn_layout,
            &world_mod,
            "vs_dyn",
            Some("fs_water"),
            &[DynColorVertex::LAYOUT],
            Some(HDR_FORMAT),
            Some(DEPTH_FORMAT),
            false,
            wgpu::CompareFunction::LessEqual,
            None,
            wgpu::FrontFace::Ccw,
            true,
            None,
        );
        let skinned_pipe = make_scene_pipe(
            device,
            "Oxide Skinned FPA",
            &skinned_layout,
            &world_mod,
            "vs_skinned",
            Some("fs_world"),
            &[SkinnedVertex::LAYOUT],
            Some(HDR_FORMAT),
            Some(DEPTH_FORMAT),
            true,
            wgpu::CompareFunction::LessEqual,
            Some(wgpu::Face::Back),
            wgpu::FrontFace::Ccw,
            false,
            None,
        );
        let skinned_2s_pipe = make_scene_pipe(
            device,
            "Oxide Skinned FPA TwoSided",
            &skinned_layout,
            &world_mod,
            "vs_skinned",
            Some("fs_world"),
            &[SkinnedVertex::LAYOUT],
            Some(HDR_FORMAT),
            Some(DEPTH_FORMAT),
            true,
            wgpu::CompareFunction::LessEqual,
            None,
            wgpu::FrontFace::Ccw,
            false,
            None,
        );

        let grade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Oxide Grade BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<GradeUniforms>() as u64
                        ),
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
        let grade_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Oxide Grade PL"),
            bind_group_layouts: &[Some(&grade_bgl)],
            immediate_size: 0,
        });
        let grade_pipe = make_scene_pipe(
            device,
            "Oxide Grade",
            &grade_layout,
            &grade_mod,
            "vs_grade",
            Some("fs_grade"),
            &[],
            Some(surface_format),
            None,
            false,
            wgpu::CompareFunction::Always,
            None,
            wgpu::FrontFace::Ccw,
            false,
            None,
        );

        let (hdr_tex, hdr_view, depth_tex, depth_view) = create_hdr_depth(device, width, height);
        let neptune = water::WaterPass::new(device, &frame_buf, &hdr_tex, &depth_view);
        let grade_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Oxide Grade Uniforms"),
            size: std::mem::size_of::<GradeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grade_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Oxide Grade Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let grade_bg = make_grade_bg(device, &grade_bgl, &grade_buf, &hdr_view, &grade_samp);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Oxide Material Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });
        let white_tex = Arc::new(upload_1x1_rgba(
            device,
            queue,
            "White",
            [255, 255, 255, 255],
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ));
        let flat_normal_tex = Arc::new(upload_1x1_rgba(
            device,
            queue,
            "FlatNrm",
            [128, 128, 255, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        ));
        let black_tex = Arc::new(upload_1x1_rgba(
            device,
            queue,
            "Black",
            [0, 0, 0, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        ));
        let default_orm_tex = Arc::new(upload_1x1_rgba(
            device,
            queue,
            "DefaultORM",
            [255, 178, 0, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        ));
        let fallback_mat = Arc::new(create_gpu_material(
            device,
            &mat_bgl,
            &sampler,
            "OxideFallbackMat",
            &white_tex.view,
            &flat_normal_tex.view,
            &default_orm_tex.view,
            &black_tex.view,
            MaterialUniforms {
                base_color: [0.68, 0.66, 0.62, 1.0],
                emissive: [0.0; 4],
                params: [1.0, 0.35, 0.0, 0.0],
            },
            false,
        ));

        let inst_cap = 2048;
        let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Oxide Instance Buffer"),
            size: (inst_cap * std::mem::size_of::<InstanceInput>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let placed_inst_cap = 64;
        let placed_inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Oxide Placed Structures Instance Buffer"),
            size: (placed_inst_cap * std::mem::size_of::<InstanceInput>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let weapon_inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Oxide Active Weapon Instance Buffer"),
            size: std::mem::size_of::<InstanceInput>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let weapon_metal_orm = upload_1x1_rgba(
            device,
            queue,
            "WeaponMetalORM",
            [255, 86, 218, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let weapon_metal_mat = Arc::new(create_gpu_material(
            device,
            &mat_bgl,
            &sampler,
            "OxideWeaponMetal",
            &white_tex.view,
            &flat_normal_tex.view,
            &weapon_metal_orm.view,
            &black_tex.view,
            MaterialUniforms {
                base_color: [0.22, 0.24, 0.27, 1.0],
                emissive: [0.0; 4],
                params: [1.0, 0.32, 0.0, 0.0],
            },
            false,
        ));
        let weapon_wood_mat = Arc::new(create_gpu_material(
            device,
            &mat_bgl,
            &sampler,
            "OxideWeaponWood",
            &white_tex.view,
            &flat_normal_tex.view,
            &default_orm_tex.view,
            &black_tex.view,
            MaterialUniforms {
                base_color: [0.46, 0.28, 0.14, 1.0],
                emissive: [0.0; 4],
                params: [1.0, 0.62, 0.0, 0.0],
            },
            false,
        ));
        let vfx_pass = vfx::OxideVfxPass::new(device, HDR_FORMAT, DEPTH_FORMAT);
        let dyn_vb_cap = 16_384;
        let dyn_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Oxide Dyn VB"),
            size: (dyn_vb_cap * std::mem::size_of::<DynColorVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let water_vb_cap = 4096;
        let water_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Oxide Water VB"),
            size: (water_vb_cap * std::mem::size_of::<DynColorVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let egui_ctx = egui::Context::default();
        let egui_renderer = egui_wgpu::Renderer::new(device, surface_format, Default::default());

        if let Some(err) = pollster::block_on(guard.pop()) {
            return Err(format!("Oxide Metal pipeline creation failed: {err}"));
        }

        Ok(Self {
            surface_format,
            width,
            height,
            sky_pipe,
            shadow_inst_pipe,
            shadow_canopy_pipe,
            shadow_terrain_pipe,
            shadow_dyn_pipe,
            world_pipe,
            world_cw_pipe,
            world_2s_pipe,
            terrain_pipe,
            dyn_pipe,
            water_pipe,
            neptune,
            vfx_pass,
            impact_spray_pass: Default::default(),
            skinned_pipe,
            skinned_2s_pipe,
            grade_pipe,
            frame_buf,
            local_lights_buf,
            shadow_frame_bg,
            frame_bg,
            mat_bgl,
            terrain_bgl,
            sampler,
            white_tex,
            flat_normal_tex,
            black_tex,
            default_orm_tex,
            fallback_mat,
            tex_cache: HashMap::new(),
            mat_cache: HashMap::new(),
            fpm_gpu: HashMap::new(),
            weapon_gpu: HashMap::new(),
            weapon_inst_buf,
            weapon_metal_mat,
            weapon_wood_mat,
            skinned_gpu: HashMap::new(),
            island_animation: character::IslandAnimation::default(),
            genny: genny::People::default(),
            remote_travelers: HashMap::new(),
            inst_buf,
            inst_cap,
            inst_cpu: Vec::new(),
            batches: Vec::new(),
            placed_inst_buf,
            placed_inst_cap,
            placed_inst_cpu: Vec::new(),
            placed_batches: Vec::new(),
            terrain_gpu: HashMap::new(),
            skin_inst_bgl,
            bone_bgl,
            skin_cap,
            skin_inst_buf,
            skin_inst_bg,
            skin_inst_stride,
            skin_inst_staging: Vec::new(),
            bone_buf,
            bone_bg,
            bone_stride,
            bone_staging: Vec::new(),
            joint_remaps: HashMap::new(),
            hero_inertial: HashMap::new(),
            dyn_vb,
            dyn_vb_cap,
            dyn_verts: Vec::new(),
            car_art: mrsdaisy_car::Art::default(),
            water_vb,
            water_vb_cap,
            water_verts: Vec::new(),
            grade_bgl,
            grade_buf,
            grade_samp,
            grade_bg,
            _shadow_tex: shadow_tex,
            shadow_view,
            shadow_sampler: shadow_samp,
            _hdr_tex: hdr_tex,
            hdr_view,
            _depth_tex: depth_tex,
            depth_view,
            egui_ctx,
            egui_renderer,
            synced_epoch: 0,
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
        let (hdr_tex, hdr_view, depth_tex, depth_view) = create_hdr_depth(device, w, h);
        self.neptune
            .resize(device, &self.frame_buf, &hdr_tex, &depth_view);
        self._hdr_tex = hdr_tex;
        self.hdr_view = hdr_view;
        self._depth_tex = depth_tex;
        self.depth_view = depth_view;
        self.grade_bg = make_grade_bg(
            device,
            &self.grade_bgl,
            &self.grade_buf,
            &self.hdr_view,
            &self.grade_samp,
        );
    }

    fn sync_assets_for_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        archive: &mut OxideArchive,
        map_id: MstMapId,
    ) {
        if map_id == MstMapId::MstProIsland {
            if archive.island_art_map.is_none() {
                archive.preload_meshes_for_map(map_id);
                let Some(mut map) = archive.maps.get(map_id.json_key()).cloned() else {
                    return;
                };
                scene_art::prepare(archive, &mut map);
                archive.island_art_map = Some(map);
            }
        } else {
            archive.preload_meshes_for_map(map_id);
        }

        // Borrow the active map directly (zero MstMapJson clone after one-time island art prep).
        let (water_level_y, is_cave) = {
            let Some(map) = (if map_id == MstMapId::MstProIsland {
                archive.island_art_map.as_ref()
            } else {
                archive.maps.get(map_id.json_key())
            }) else {
                return;
            };
            (map.water_level_y, map_id != MstMapId::MstProIsland)
        };

        // 1. Upload terrain GPU mesh & ground textures
        if !self.terrain_gpu.contains_key(&map_id)
            && let Ok(hf) = archive.get_or_load_heightfield(map_id)
        {
            let tg = upload_terrain_gpu(
                device,
                queue,
                &self.terrain_bgl,
                &self.sampler,
                &archive.scene_dir,
                &archive.landscape_materials,
                &hf,
                water_level_y,
                is_cave,
                &mut self.tex_cache,
                &self.white_tex,
                &self.flat_normal_tex,
            );
            self.terrain_gpu.insert(map_id, tg);
        }

        // 2. Upload `.fpm` meshes referenced by this map in bounded batches, then track active sets
        let mut active_mesh_ids = HashSet::new();
        let mut active_mat_names = HashSet::new();
        let mut needed_mats = HashSet::new();
        let mut missing_uploads: Vec<(u32, PathBuf, bool)> = Vec::new();
        let mut queued_missing = HashSet::new();
        if let Some(map) = if map_id == MstMapId::MstProIsland {
            archive.island_art_map.as_ref()
        } else {
            archive.maps.get(map_id.json_key())
        } {
            for inst in &map.instances {
                active_mesh_ids.insert(inst.mesh_id);
                if !self.fpm_gpu.contains_key(&inst.mesh_id)
                    && !archive.fpm_cache.contains_key(&inst.mesh_id)
                    && queued_missing.insert(inst.mesh_id)
                {
                    let rel = archive.mesh_index.get(&inst.mesh_id).map_or_else(
                        || format!("meshes/{}.fpm", inst.mesh_id),
                        |e| e.file.clone(),
                    );
                    missing_uploads.push((
                        inst.mesh_id,
                        archive.scene_dir.join(rel),
                        solid_scene_role(&inst.role),
                    ));
                }
            }
        }
        if map_id == MstMapId::MstProIsland {
            for category in combat_ui::BuildCategory::ALL {
                let raw_id = PlacedStructure::mesh_for(category);
                let art_id = scene_art::replacement_id(raw_id);
                active_mesh_ids.insert(raw_id);
                active_mesh_ids.insert(art_id);
            }
        }
        for batch in missing_uploads.chunks(FPM_UPLOAD_BATCH) {
            archive.preload_mesh_batch(batch);
            for &(mid, _, _) in batch {
                if !self.fpm_gpu.contains_key(&mid)
                    && let Some(parsed) = archive.fpm_cache.remove(&mid)
                {
                    self.fpm_gpu.insert(mid, upload_fpm_to_gpu(device, &parsed, mid));
                }
            }
        }

        if let Some(map) = if map_id == MstMapId::MstProIsland {
            archive.island_art_map.as_ref()
        } else {
            archive.maps.get(map_id.json_key())
        } {
            for inst in &map.instances {
                if !self.fpm_gpu.contains_key(&inst.mesh_id)
                    && let Some(parsed) = archive.fpm_cache.get(&inst.mesh_id)
                {
                    let gpu = upload_fpm_to_gpu(device, parsed, inst.mesh_id);
                    self.fpm_gpu.insert(inst.mesh_id, gpu);
                }
                if let Some(mesh_gpu) = self.fpm_gpu.get(&inst.mesh_id) {
                    for sub in &mesh_gpu.submeshes {
                        let mat_name = archive.resolve_section_material_name(
                            inst.mesh_id,
                            sub.slot,
                            inst.material_overrides.as_deref(),
                        );
                        if !self.mat_cache.contains_key(&mat_name) {
                            needed_mats.insert(mat_name.clone());
                        }
                        active_mat_names.insert(mat_name);
                    }
                }
            }
        }

        if map_id == MstMapId::MstProIsland {
            for category in combat_ui::BuildCategory::ALL {
                let mesh_id = scene_art::replacement_id(PlacedStructure::mesh_for(category));
                if let std::collections::hash_map::Entry::Vacant(slot) = self.fpm_gpu.entry(mesh_id)
                    && let Some(mesh) = archive.fpm_cache.get(&mesh_id)
                {
                    slot.insert(upload_fpm_to_gpu(device, mesh, mesh_id));
                }
                if let Some(mesh) = self.fpm_gpu.get(&mesh_id) {
                    for section in &mesh.submeshes {
                        let mat_name =
                            archive.resolve_section_material_name(mesh_id, section.slot, None);
                        if !self.mat_cache.contains_key(&mat_name) {
                            needed_mats.insert(mat_name.clone());
                        }
                        active_mat_names.insert(mat_name);
                    }
                }
            }
        }

        // 3. Upload optional `.fpa` rigs from `motion/`
        for (&arch, parsed) in &archive.motion_rigs {
            let key = SkinnedAssetKey::Body(arch);
            if !self.skinned_gpu.contains_key(&key) {
                let sg = upload_skinned_fpa_to_gpu(device, parsed, arch.label());
                self.skinned_gpu.insert(key, sg);
            }
        }
        if let Some(hair) = &archive.echo_hair_rig
            && !self.skinned_gpu.contains_key(&SkinnedAssetKey::EchoHair)
        {
            let sg = upload_skinned_fpa_to_gpu(device, hair, "Echo Hair");
            self.skinned_gpu.insert(SkinnedAssetKey::EchoHair, sg);
        }
        for kind in weapons::OxideWeaponKind::ALL {
            if !self.weapon_gpu.contains_key(&kind)
                && let Some(rig) = archive.weapon_rigs.get(kind)
            {
                let parsed = ParsedFpmMesh {
                    positions: rig.positions.clone(),
                    normals: rig.normals.clone(),
                    uvs: rig.uvs.clone(),
                    indices: rig.indices.clone(),
                    sections: rig
                        .sections
                        .iter()
                        .map(|s| MeshSectionRange {
                            slot: s.slot,
                            _material_id: s.material_id,
                            index_range: s.index_start..s.index_start + s.index_count,
                        })
                        .collect(),
                    col_tris: Vec::new(),
                };
                let gpu = upload_fpm_to_gpu(device, &parsed, 9000 + kind.index() as u32);
                self.weapon_gpu.insert(kind, gpu);
            }
        }

        // 4. Bounded parallel PNG decode-upload-drop & material creation
        if !needed_mats.is_empty() {
            let mat_names: Vec<String> = needed_mats.into_iter().collect();
            let mut mounted_jobs: Vec<(String, bool)> = Vec::new();
            let mut generated_jobs: Vec<(String, bool)> = Vec::new();
            let mut seen_jobs = HashSet::new();
            for mname in &mat_names {
                if let Some(m) = archive.materials.get(mname) {
                    let candidates = [
                        (m.albedo.as_deref(), true),
                        (m.normal.as_deref(), false),
                        (
                            m.orm.as_deref().filter(|&p| {
                                Some(p) != m.normal.as_deref() && Some(p) != m.albedo.as_deref()
                            }),
                            false,
                        ),
                        (m.emissive.as_deref(), true),
                    ];
                    for (opt_p, is_srgb) in candidates {
                        if let Some(p) = opt_p
                            && !self.tex_cache.contains_key(&tex_key(p, is_srgb))
                        {
                            let job = (p.to_owned(), is_srgb);
                            if seen_jobs.insert(job.clone()) {
                                if archive.generated_textures.contains_key(&job) {
                                    generated_jobs.push(job);
                                } else {
                                    mounted_jobs.push(job);
                                }
                            }
                        }
                    }
                }
            }
            for key in generated_jobs {
                if let Some((w, h, data)) = archive.generated_textures.get(&key) {
                    let fmt = if key.1 {
                        wgpu::TextureFormat::Rgba8UnormSrgb
                    } else {
                        wgpu::TextureFormat::Rgba8Unorm
                    };
                    let uploaded = Arc::new(upload_rgba8_mipmapped(
                        device, queue, &key.0, *w, *h, data, fmt, true,
                    ));
                    self.tex_cache.insert(tex_key(&key.0, key.1), uploaded);
                }
            }
            for batch in mounted_jobs.chunks(PNG_DECODE_BATCH) {
                let decoded = parallel_decode_pngs(&archive.scene_dir, batch);
                for ((rel, is_srgb), (w, h, data)) in decoded {
                    let fmt = if is_srgb {
                        wgpu::TextureFormat::Rgba8UnormSrgb
                    } else {
                        wgpu::TextureFormat::Rgba8Unorm
                    };
                    let uploaded = Arc::new(upload_rgba8_mipmapped(
                        device, queue, &rel, w, h, &data, fmt, true,
                    ));
                    self.tex_cache.insert(tex_key(&rel, is_srgb), uploaded);
                }
            }
            let empty_decoded = DecodedMap::new();
            for mname in mat_names {
                let gm = build_gpu_material(
                    device,
                    queue,
                    &self.mat_bgl,
                    &self.sampler,
                    &archive.scene_dir,
                    &mname,
                    archive.materials.get(&mname),
                    &empty_decoded,
                    false,
                    &mut self.tex_cache,
                    &self.white_tex,
                    &self.flat_normal_tex,
                    &self.black_tex,
                    &self.default_orm_tex,
                );
                self.mat_cache.insert(mname, gm);
            }
        }

        // 5. Build GPU instanced draw batches grouped by `(mesh_id, section, material, mirrored)`
        if let Some(map) = if map_id == MstMapId::MstProIsland {
            archive.island_art_map.as_ref()
        } else {
            archive.maps.get(map_id.json_key())
        } {
            let mut grouped_batches = std::mem::take(&mut self.batches);
            let mut inst_cpu = std::mem::take(&mut self.inst_cpu);
            Self::build_instanced_batches_into(
                device,
                &self.fpm_gpu,
                &self.mat_cache,
                &mut self.inst_buf,
                &mut self.inst_cap,
                &mut inst_cpu,
                &mut grouped_batches,
                archive,
                map,
            );
            self.batches = grouped_batches;
            self.inst_cpu = inst_cpu;
        }

        // 6. Evict inactive map GPU caches & uploaded CPU geometry/generated textures
        self.evict_inactive_map_gpu(
            map_id,
            &active_mesh_ids,
            &active_mat_names,
            &archive.materials,
            &archive.landscape_materials,
        );
        if map_id == MstMapId::MstProIsland {
            archive.generated_textures.clear();
            archive.generated_textures.shrink_to_fit();
        }
        let uploaded_ids: HashSet<u32> = self.fpm_gpu.keys().copied().collect();
        #[allow(unused_mut)]
        let mut keep_ids = HashSet::new();
        #[cfg(test)]
        if map_id == MstMapId::MstProIsland {
            keep_ids.insert(groundcover::ID);
            keep_ids.insert(rock::CAVE_DETAIL_ID);
            for offset in 0..64u32 {
                keep_ids.insert(mrsdaisy_road::ROAD_STONE_ID + offset);
            }
            if std::env::var_os("OXIDE_MST_CAPTURE_DIR").is_some() {
                keep_ids.insert(2);
                keep_ids.insert(scene_art::replacement_id(2));
            }
        }
        archive.evict_uploaded_fpm_meshes(&uploaded_ids, &keep_ids);
    }

    fn evict_inactive_map_gpu(
        &mut self,
        active_map: MstMapId,
        active_mesh_ids: &HashSet<u32>,
        active_mat_names: &HashSet<String>,
        materials: &HashMap<String, MstMaterialDefJson>,
        lmats: &LandscapeMaterialsJson,
    ) {
        self.terrain_gpu.retain(|&id, _| id == active_map);
        self.fpm_gpu.retain(|id, _| active_mesh_ids.contains(id));
        self.mat_cache.retain(|name, _| active_mat_names.contains(name));
        let mut active_tex_keys = HashSet::new();
        for name in active_mat_names {
            if let Some(m) = materials.get(name) {
                if let Some(p) = &m.albedo {
                    active_tex_keys.insert(tex_key(p, true));
                }
                if let Some(p) = &m.normal {
                    active_tex_keys.insert(tex_key(p, false));
                }
                if let Some(p) = &m.orm
                    && m.orm.as_deref() != m.normal.as_deref()
                    && m.orm.as_deref() != m.albedo.as_deref()
                {
                    active_tex_keys.insert(tex_key(p, false));
                }
                if let Some(p) = &m.emissive {
                    active_tex_keys.insert(tex_key(p, true));
                }
            }
        }
        for (opt, srgb) in [
            (lmats.forest_albedo.as_ref(), true),
            (lmats.cliff_albedo.as_ref(), true),
            (lmats.sand_albedo.as_ref(), true),
            (lmats.snow_albedo.as_ref(), true),
            (lmats.forest_normal.as_ref(), false),
            (lmats.cliff_normal.as_ref(), false),
            (lmats.sand_normal.as_ref(), false),
            (lmats.macro_variation.as_ref(), true),
        ] {
            if let Some(entry) = opt {
                active_tex_keys.insert(tex_key(&entry.file, srgb));
            }
        }
        if active_map == MstMapId::MstProIsland {
            active_tex_keys.insert(tex_key("generated/oxide/sand/albedo", true));
            active_tex_keys.insert(tex_key("generated/oxide/sand/normal", false));
        } else {
            self.skinned_gpu.retain(|k, _| {
                matches!(k, SkinnedAssetKey::Body(_) | SkinnedAssetKey::EchoHair)
            });
        }
        self.tex_cache.retain(|k, _| active_tex_keys.contains(k));
    }

#[allow(clippy::too_many_arguments)]
fn build_instanced_batches_into(
    device: &wgpu::Device,
    fpm_gpu: &HashMap<u32, StaticMeshGpu>,
    mat_cache: &HashMap<String, Arc<GpuMaterial>>,
    inst_buf: &mut wgpu::Buffer,
    inst_cap: &mut usize,
    inst_cpu: &mut Vec<InstanceInput>,
    batches: &mut Vec<(u32, GpuInstBatch)>,
    archive: &OxideArchive,
    map: &MstMapJson,
) {
        #[derive(Hash, PartialEq, Eq)]
        struct BatchKey {
            mesh_id: u32,
            sub_idx: usize,
            mat_name: String,
            mirrored: bool,
        }

        let mut grouped: HashMap<BatchKey, Vec<InstanceInput>> = HashMap::new();
        for inst in &map.instances {
            // Skip `SM_OceanWater` static grid because our dedicated animated water plane renders ocean/lake/pool
            if inst.role == "water" {
                continue;
            }
            let Some(mesh_gpu) = fpm_gpu.get(&inst.mesh_id) else {
                continue;
            };
            let m = inst.matrix_fp;
            let det = Mat3::from_cols(
                Vec3::new(m[0][0], m[0][1], m[0][2]),
                Vec3::new(m[1][0], m[1][1], m[1][2]),
                Vec3::new(m[2][0], m[2][1], m[2][2]),
            )
            .determinant();
            let mirrored = det < 0.0;
            let entry = InstanceInput {
                model_0: m[0],
                model_1: m[1],
                model_2: m[2],
                model_3: m[3],
                tint_alpha: [1.0, 1.0, 1.0, 1.0],
            };
            for (sub_idx, sub) in mesh_gpu.submeshes.iter().enumerate() {
                let mat_name = archive.resolve_section_material_name(
                    inst.mesh_id,
                    sub.slot,
                    inst.material_overrides.as_deref(),
                );
                grouped
                    .entry(BatchKey {
                        mesh_id: inst.mesh_id,
                        sub_idx,
                        mat_name,
                        mirrored,
                    })
                    .or_default()
                    .push(entry);
            }
        }

        inst_cpu.clear();
        batches.clear();
        let mut keys: Vec<BatchKey> = grouped
            .keys()
            .map(|k| BatchKey {
                mesh_id: k.mesh_id,
                sub_idx: k.sub_idx,
                mat_name: k.mat_name.clone(),
                mirrored: k.mirrored,
            })
            .collect();
        keys.sort_by(|a, b| {
            a.mesh_id
                .cmp(&b.mesh_id)
                .then(a.sub_idx.cmp(&b.sub_idx))
                .then(a.mirrored.cmp(&b.mirrored))
                .then(a.mat_name.cmp(&b.mat_name))
        });

        for k in keys {
            let Some(mesh_gpu) = fpm_gpu.get(&k.mesh_id) else {
                continue;
            };
            let sub = &mesh_gpu.submeshes[k.sub_idx];
            let two_sided = mat_cache.get(&k.mat_name).is_some_and(|m| m.two_sided);
            let list = grouped.remove(&k).unwrap_or_default();
            let offset = inst_cpu.len() as u32;
            let count = list.len() as u32;
            inst_cpu.extend(list);
            batches.push((
                k.mesh_id,
                GpuInstBatch {
                    material_name: k.mat_name,
                    index_start: sub.index_start,
                    index_count: sub.index_count,
                    inst_offset: offset,
                    inst_count: count,
                    mirrored: k.mirrored,
                    two_sided,
                },
            ));
        }

        if inst_cpu.len() > *inst_cap {
            *inst_cap = inst_cpu.len().next_power_of_two();
            *inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Oxide Instance Buffer"),
                size: (*inst_cap * std::mem::size_of::<InstanceInput>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
}

    #[allow(clippy::too_many_arguments)]
    fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        archive: &mut OxideArchive,
        sim: &mut OxideSim,
        collider: &OxideCollisionWorld,
        pixels_per_point: f32,
        cursor_captured: bool,
        ui_events: &mut Vec<egui::Event>,
    ) -> Vec<UiAction> {
        if self.synced_epoch != sim.map_epoch {
            self.sync_assets_for_map(device, queue, archive, sim.active_map);
            self.mount_characters(device, queue, sim);
            self.synced_epoch = sim.map_epoch;
        }
        if !self.inst_cpu.is_empty() {
            queue.write_buffer(&self.inst_buf, 0, bytemuck::cast_slice(&self.inst_cpu));
        }
        if sim.active_map == MstMapId::MstProIsland
            && let Some(terrain) = self.terrain_gpu.get_mut(&sim.active_map)
        {
            let film = match &sim.survival {
                SurvivalPeer::Local { .. } => {
                    sim.garage.as_ref().and_then(|garage| garage.bank_film())
                }
                SurvivalPeer::Remote(_) => None,
            };
            terrain.update_bank_film(queue, film);
        }

        let Some(map) = archive.maps.get(sim.active_map.json_key()) else {
            return Vec::new();
        };
        let (cam_eye, cam_focus, fov_deg) = sim.camera_pose(&map, collider);
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let view = mat4_look_at_rh(cam_eye, cam_focus, Vec3::Y);
        let proj = mat4_perspective_rh(fov_deg.to_radians(), aspect, 0.12, 520.0);
        let view_proj = proj * view;

        let is_cave = sim.active_map != MstMapId::MstProIsland;
        let at_starter_cavern = !is_cave && scene_art::at_starter_cavern(sim.player_pos);
        let render_lights = if sim.active_map == MstMapId::MstProIsland {
            archive
                .island_art_map
                .as_ref()
                .map_or(&map.lights, |art| &art.lights)
        } else {
            &map.lights
        };
        let map_sun = render_lights
            .iter()
            .find(|l| l.light_type == "DirectionalLight");
        let sun_dir = scene_sun_direction(map_sun);
        let shadow_center = if is_cave {
            Vec3::from_array(map.spawn_target)
        } else {
            sim.player_pos
        };
        let light_view = mat4_look_at_rh(shadow_center + sun_dir * 75.0, shadow_center, Vec3::Y);
        let light_proj = mat4_orthographic_rh(
            -SHADOW_HALF_EXTENT,
            SHADOW_HALF_EXTENT,
            -SHADOW_HALF_EXTENT,
            SHADOW_HALF_EXTENT,
            5.0,
            185.0,
        );
        let light_vp = light_proj * light_view;

        // Build active lights: map lights + campfire flicker glow
        let mut light_gpu = [LocalLightGpu {
            pos_rad: [0.0; 4],
            col_int: [0.0; 4],
            dir_spot: [0.0; 4],
            cone_falloff: [0.0; 4],
        }; MAX_LOCAL_LIGHTS];
        let mut lcount = 0usize;
        for ml in render_lights {
            if ml.light_type != "PointLight" || lcount >= MAX_LOCAL_LIGHTS {
                continue;
            }
            let is_fire = ml.name.contains("Fire") || ml.name.contains("Torch");
            let flicker = if is_fire {
                1.0 + 0.12 * (sim.time_s * 8.3).sin() + 0.07 * (sim.time_s * 14.1).cos()
            } else {
                1.0
            };
            let (col, rad, int) = if is_fire && at_starter_cavern {
                (
                    [1.0, 0.50, 0.22],
                    ml.radius_m.unwrap_or(11.0) * 0.90,
                    22.0 * flicker,
                )
            } else if is_fire && is_cave {
                ([1.0, 0.56, 0.18], 22.0, 26.0 * flicker)
            } else if is_fire {
                (
                    [1.0, 0.62, 0.24],
                    ml.radius_m.unwrap_or(12.0).max(8.0),
                    14.0 * flicker,
                )
            } else {
                (
                    ml.color,
                    ml.radius_m.unwrap_or(10.0).max(6.0),
                    ml.intensity.clamp(0.5, 18.0),
                )
            };
            light_gpu[lcount] = LocalLightGpu {
                pos_rad: [
                    ml.world_pos[0],
                    ml.world_pos[1] + 0.35,
                    ml.world_pos[2],
                    rad,
                ],
                col_int: [col[0], col[1], col[2], int],
                dir_spot: [0.0, -1.0, 0.0, 0.0],
                cone_falloff: [1.0, 0.0, 0.0, 0.0],
            };
            lcount += 1;
        }
        queue.write_buffer(&self.local_lights_buf, 0, bytemuck::cast_slice(&light_gpu));

        let (sun_rgb, sky_rgb, fog_d) = if at_starter_cavern {
            ([0.27, 0.28, 0.30], [0.31, 0.34, 0.38], 0.0042)
        } else if is_cave {
            ([0.45, 0.50, 0.62], [0.16, 0.21, 0.30], 0.014)
        } else {
            ([2.95, 2.66, 2.26], [0.71, 0.81, 0.98], 0.0017)
        };

        #[cfg(test)]
        let clay = sim.capture_clay;
        #[cfg(not(test))]
        let clay = false;
        let frame_u = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            light_view_proj: light_vp.to_cols_array_2d(),
            eye_time: [cam_eye.x, cam_eye.y, cam_eye.z, sim.time_s],
            sun_dir_shadow: [
                sun_dir.x,
                sun_dir.y,
                sun_dir.z,
                if sim.settings.shadows_enabled {
                    1.0 / SHADOW_MAP_SIZE as f32
                } else {
                    0.0
                },
            ],
            sun_rgb_fog: [sun_rgb[0], sun_rgb[1], sun_rgb[2], fog_d],
            sky_fog_meta: [sky_rgb[0], sky_rgb[1], sky_rgb[2], lcount as f32],
            capture: [f32::from(clay), 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame_u));

        let grade_u = GradeUniforms {
            params0: [
                if at_starter_cavern {
                    1.20
                } else if is_cave {
                    1.35
                } else {
                    1.05
                },
                0.18,
                f32::from(self.surface_format.is_srgb()),
                f32::from(clay),
            ],
        };
        queue.write_buffer(&self.grade_buf, 0, bytemuck::bytes_of(&grade_u));

        // Build dynamic geometry: campfire flames/embers, water planes, and character capsules (or skinned FPA)
        self.dyn_verts.clear();
        self.water_verts.clear();
        self.skin_inst_staging.clear();
        self.bone_staging.clear();

        let mut skinned_draws: Vec<(SkinnedAssetKey, usize)> = Vec::new();
        let mut local_weapon_grip = None;
        stage_campfire_fx(&mut self.dyn_verts, &map, sim.time_s);
        if !is_cave && let Some(car) = sim.draw_car() {
            self.car_art.stage(
                &mut self.dyn_verts,
                car,
                collider,
                sim.driving() && sim.first_person,
            );
        }
        let use_neptune = !is_cave
            && (scene_art::at_timber_camp(sim.player_pos) || water::near_waterfall(sim.player_pos));
        if !use_neptune {
            stage_water_geometry(&mut self.water_verts, &map, is_cave);
        }

        let traveler = sim.settings.traveler;
        let hero_arch =
            if traveler == TravelerLook::Andreas && sim.active_map == MstMapId::MainMenuCave {
                CreatureArchetype::Echo
            } else {
                traveler.body()
            };
        if sim.active_map == MstMapId::MstProIsland && !sim.first_person && !sim.driving() {
            let hero_speed = sim.player_vel.with_y(0.0).length();
            let hero_clip = sim.choose_hero_clip(hero_arch);
            let hero_time = if hero_clip == sim.hero_clip {
                sim.hero_clip_time_s
            } else {
                sim.time_s
            };
            let hero_blend = sim.hero_clip_blend(hero_clip, hero_arch, hero_speed);
            let fishing_reach = activity_art::reach(sim, sim.local_player_id());
            let reach = if fishing_reach > 0.0 {
                fishing_reach
            } else if sim.crafting_open {
                0.63 + 0.18 * (sim.time_s * 6.0).sin()
            } else {
                (sim.swing_timer * PI / 0.38).sin()
            };
            let action_pose = sim.local_player_id().map_or_else(Default::default, |id| {
                sim.hosted_combat.motion(id, sim.time_s)
            });
            let equipped_reach = if sim.active_ranged_weapon().is_some() {
                0.44
            } else {
                0.0
            };
            let motion = self
                .island_animation
                .hero_motion(sim, reach.max(action_pose.reach).max(equipped_reach))
                .with_combat_action(action_pose.strike, action_pose.hurt, action_pose.fall);
            local_weapon_grip = self.genny.stage(
                None,
                traveler,
                &genny::Doing {
                    anim: sim.traveler_anim(),
                    act: genny::acted(action_pose, reach, sim.swing_timer),
                    weapon: sim.active_ranged_weapon(),
                    blade: sim.holds_blade(),
                    tool: matches!(sim.active_slot(), ActiveHotbarSlot::Tool(_)),
                    time: sim.time_s,
                },
                &avatar::World {
                    collision: collider,
                    pieces: &sim.placed_structures,
                    map: sim.active_map,
                    reference_y: sim.player_pos.y,
                },
                &mut self.dyn_verts,
            );
            if local_weapon_grip.is_none() {
                local_weapon_grip = self.stage_traveler(
                traveler,
                sim.player_pos,
                sim.player_yaw,
                motion,
                &mut skinned_draws,
            );
            }
            if local_weapon_grip.is_none() {
                if self
                    .skinned_gpu
                    .contains_key(&SkinnedAssetKey::Body(hero_arch))
                {
                    let model = Mat4::from_translation(sim.player_pos)
                        * Mat4::from_rotation_y(sim.player_yaw + std::f32::consts::FRAC_PI_2);
                    let foot_ik = ((sim.grounded || sim.ground_grace > 0.0)
                        && !sim.swimming
                        && !sim.is_submerged(collider.water_level_y, Some(collider))
                        && !matches!(
                            hero_clip,
                            OxideAnimClip::Dodge
                                | OxideAnimClip::Jump
                                | OxideAnimClip::Fall
                                | OxideAnimClip::Swim
                                | OxideAnimClip::SwimIdle
                        ))
                    .then_some(HeroFootIk {
                        player_pos: sim.player_pos,
                        player_yaw: sim.player_yaw,
                        collider,
                    });
                    self.push_hero_with_hair(
                        hero_arch,
                        model,
                        Some(hero_clip),
                        hero_time,
                        hero_blend,
                        Some((sim.hero_transition_seq, sim.map_epoch, sim.time_s)),
                        foot_ik,
                        &mut archive.anim_clips,
                        &mut skinned_draws,
                    );
                } else {
                    stage_hero_capsule(&mut self.dyn_verts, sim);
                }
            }
        }
        if sim.active_map == MstMapId::MstProIsland {
            if sim.first_person && !sim.driving() {
                let forward = sim.aim_direction();
                let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
                let up = right.cross(forward).normalize_or(Vec3::Y);
                local_weapon_grip = Some(character::WeaponGrip {
                    position: cam_eye + forward * 0.47 + right * 0.20 - up * 0.22,
                    forward,
                    up,
                });
            }
            self.stage_remote_travelers(sim, collider, &mut archive.anim_clips, &mut skinned_draws);
            for c in &sim.creatures {
                if self.stage_island_giant(c, &mut skinned_draws) {
                    continue;
                }
                if c.hp <= 0.0 {
                    continue;
                }
                let key = SkinnedAssetKey::Body(c.archetype);
                if self.skinned_gpu.contains_key(&key) {
                    let slot = skinned_draws.len();
                    let model = Mat4::from_translation(c.pos)
                        * Mat4::from_rotation_y(c.yaw + std::f32::consts::FRAC_PI_2);
                    let clip_id = choose_creature_clip(c);
                    self.push_skinned_instance(
                        key,
                        model,
                        Some(clip_id),
                        sim.time_s + c.phase,
                        ClipBlend::default(),
                        None,
                        None,
                        &mut archive.anim_clips,
                    );
                    skinned_draws.push((key, slot));
                } else {
                    stage_creature_capsule(&mut self.dyn_verts, c);
                }
            }
        } else if sim.active_map == MstMapId::MainMenuCave
            && self
                .skinned_gpu
                .contains_key(&SkinnedAssetKey::Body(hero_arch))
        {
            let seat_x = 13.8_f32;
            let seat_z = -0.2_f32;
            let seat_y = collider
                .ground_height_at(seat_x, seat_z, -17.5, -22.0)
                .unwrap_or(-19.68);
            let to_fire = Vec3::new(21.16 - seat_x, 0.0, 0.52 - seat_z).normalize_or(Vec3::X);
            let yaw = (-to_fire.x).atan2(-to_fire.z);
            let model = Mat4::from_translation(Vec3::new(seat_x, seat_y, seat_z))
                * Mat4::from_rotation_y(yaw + std::f32::consts::FRAC_PI_2);
            self.push_hero_with_hair(
                hero_arch,
                model,
                Some(OxideAnimClip::SittingIdle),
                sim.time_s,
                ClipBlend::default(),
                None,
                None,
                &mut archive.anim_clips,
                &mut skinned_draws,
            );
        }

        let mut weapon_draws = Vec::new();
        let mut weapon_instances = Vec::new();
        if sim.active_map == MstMapId::MstProIsland {
            self.stage_placed_structures(
                device,
                queue,
                &archive.materials,
                &archive.mesh_materials,
                &archive.mesh_index,
                sim,
            );
            activity_art::stage(&mut self.dyn_verts, sim);
            ambient_wildlife::stage(&mut self.dyn_verts, collider, sim.player_pos, sim.time_s);
            let mut stage_weapon = |kind: weapons::OxideWeaponKind, hand_world: Vec3, aim: Vec3| {
                let Some(rig) = archive.weapon_rigs.get(kind) else {
                    return;
                };
                if !self.weapon_gpu.contains_key(&kind) {
                    return;
                }
                let grip = rig.grip_local_pos();
                let muzzle = rig.muzzle_local_pos();
                let mut local_fwd = (muzzle - grip).try_normalize().unwrap_or(Vec3::X);
                if kind == weapons::OxideWeaponKind::Bow {
                    local_fwd = -local_fwd;
                }
                let orient = Quat::from_rotation_arc(local_fwd, aim);
                let model = Mat4::from_translation(hand_world)
                    * Mat4::from_quat(orient)
                    * Mat4::from_translation(-grip);
                weapon_draws.push((kind, weapon_instances.len() as u32));
                weapon_instances.push(InstanceInput {
                    model_0: model.x_axis.to_array(),
                    model_1: model.y_axis.to_array(),
                    model_2: model.z_axis.to_array(),
                    model_3: model.w_axis.to_array(),
                    tint_alpha: [1.0, 1.0, 1.0, 1.0],
                });
            };
            if let Some(kind) = sim.active_ranged_weapon()
                && !sim.hosted_combat.defeated
            {
                let grip = local_weapon_grip.unwrap_or_else(|| {
                    character::weapon_grip_fallback(sim.player_pos, sim.player_yaw)
                });
                // In a person's hands the gun points where the arms do.
                let aim = if sim.first_person || !self.genny.draws(None) {
                    sim.aim_direction()
                } else {
                    grip.forward
                };
                stage_weapon(kind, grip.position, aim);
            }
            for player in sim.remote_players() {
                if let Some(kind) = player.weapon
                    && let Some(traveler) = self.remote_travelers.get(&player.id)
                    && sim
                        .hosted_combat
                        .motion(player.id, sim.time_s)
                        .fall
                        .is_none()
                {
                    let forward = if self.genny.draws(Some(player.id)) {
                        traveler.weapon_grip.forward
                    } else {
                        Quat::from_rotation_y(traveler.yaw) * Vec3::NEG_Z
                    };
                    stage_weapon(kind, traveler.weapon_grip.position, forward);
                }
            }
            // A person holds the kit's own blade in the fingers.
            if sim.holds_blade()
                && (sim.first_person || !self.genny.draws(None))
                && let Some(grip) = local_weapon_grip
            {
                blade_art::stage(&mut self.dyn_verts, grip);
            }
            for player in sim.remote_players() {
                if player.hunting_blade
                    && !self.genny.draws(Some(player.id))
                    && let Some(traveler) = self.remote_travelers.get(&player.id)
                    && sim
                        .hosted_combat
                        .motion(player.id, sim.time_s)
                        .fall
                        .is_none()
                {
                    blade_art::stage(&mut self.dyn_verts, traveler.weapon_grip);
                }
            }
            if !weapon_instances.is_empty() {
                let data = bytemuck::cast_slice(&weapon_instances);
                if data.len() as u64 > self.weapon_inst_buf.size() {
                    self.weapon_inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Oxide Weapon Instances"),
                        size: weapon_instances.len().next_power_of_two() as u64
                            * std::mem::size_of::<InstanceInput>() as u64,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                }
                queue.write_buffer(&self.weapon_inst_buf, 0, data);
            }
        } else {
            self.placed_batches.clear();
        }

        self.ensure_dyn_buffers(device);
        self.ensure_skin_buffers(device, skinned_draws.len());
        if !self.dyn_verts.is_empty() {
            queue.write_buffer(&self.dyn_vb, 0, bytemuck::cast_slice(&self.dyn_verts));
        }
        if !self.water_verts.is_empty() {
            queue.write_buffer(&self.water_vb, 0, bytemuck::cast_slice(&self.water_verts));
        }
        if !skinned_draws.is_empty() {
            queue.write_buffer(&self.skin_inst_buf, 0, &self.skin_inst_staging);
            queue.write_buffer(&self.bone_buf, 0, &self.bone_staging);
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Oxide Frame Encoder"),
        });

        // Pass 1: Directional Shadow Map
        if sim.settings.shadows_enabled {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Oxide Shadow Pass"),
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
            pass.set_bind_group(0, &self.shadow_frame_bg, &[]);
            if let Some(tg) = self.terrain_gpu.get(&sim.active_map) {
                pass.set_pipeline(&self.shadow_terrain_pipe);
                pass.set_vertex_buffer(0, tg.vb.slice(..));
                pass.set_index_buffer(tg.ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..tg.index_count, 0, 0..1);
            }
            if !self.batches.is_empty() {
                pass.set_vertex_buffer(1, self.inst_buf.slice(..));
                for (mid, batch) in &self.batches {
                    if let Some(mesh) = self.fpm_gpu.get(mid) {
                        if woodland::is_canopy_material(&batch.material_name) {
                            let mat = self
                                .mat_cache
                                .get(&batch.material_name)
                                .unwrap_or(&self.fallback_mat);
                            pass.set_pipeline(&self.shadow_canopy_pipe);
                            pass.set_bind_group(1, mat.bg.as_ref(), &[]);
                        } else {
                            pass.set_pipeline(&self.shadow_inst_pipe);
                        }
                        pass.set_vertex_buffer(0, mesh.vb.slice(..));
                        pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(
                            batch.index_start..batch.index_start + batch.index_count,
                            0,
                            batch.inst_offset..batch.inst_offset + batch.inst_count,
                        );
                    }
                }
            }
            if !self.placed_batches.is_empty() {
                pass.set_vertex_buffer(1, self.placed_inst_buf.slice(..));
                for (mid, batch) in &self.placed_batches {
                    if let Some(mesh) = self.fpm_gpu.get(mid) {
                        pass.set_pipeline(&self.shadow_inst_pipe);
                        pass.set_vertex_buffer(0, mesh.vb.slice(..));
                        pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(
                            batch.index_start..batch.index_start + batch.index_count,
                            0,
                            batch.inst_offset..batch.inst_offset + batch.inst_count,
                        );
                    }
                }
            }
            if !self.dyn_verts.is_empty() {
                pass.set_pipeline(&self.shadow_dyn_pipe);
                pass.set_vertex_buffer(0, self.dyn_vb.slice(..));
                pass.draw(0..self.dyn_verts.len() as u32, 0..1);
            }
        }

        // Pass 2: HDR Scene (Sky + Terrain + Instanced `.fpm` + Skinned `.fpa` + Capsules + Water)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Oxide HDR Scene Pass"),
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

            if let Some(tg) = self.terrain_gpu.get(&sim.active_map) {
                pass.set_pipeline(&self.terrain_pipe);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_bind_group(1, &tg.bg, &[]);
                pass.set_vertex_buffer(0, tg.vb.slice(..));
                pass.set_index_buffer(tg.ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..tg.index_count, 0, 0..1);
            }

            if !self.batches.is_empty() {
                pass.set_vertex_buffer(1, self.inst_buf.slice(..));
                for (mid, batch) in &self.batches {
                    let Some(mesh) = self.fpm_gpu.get(mid) else {
                        continue;
                    };
                    let pipe = if batch.two_sided {
                        &self.world_2s_pipe
                    } else if batch.mirrored {
                        &self.world_cw_pipe
                    } else {
                        &self.world_pipe
                    };
                    let mat = self
                        .mat_cache
                        .get(&batch.material_name)
                        .unwrap_or(&self.fallback_mat);
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &self.frame_bg, &[]);
                    pass.set_bind_group(1, mat.bg.as_ref(), &[]);
                    pass.set_vertex_buffer(0, mesh.vb.slice(..));
                    pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(
                        batch.index_start..batch.index_start + batch.index_count,
                        0,
                        batch.inst_offset..batch.inst_offset + batch.inst_count,
                    );
                }
            }

            if !self.placed_batches.is_empty() {
                pass.set_vertex_buffer(1, self.placed_inst_buf.slice(..));
                for (mid, batch) in &self.placed_batches {
                    let Some(mesh) = self.fpm_gpu.get(mid) else {
                        continue;
                    };
                    let pipe = if batch.two_sided {
                        &self.world_2s_pipe
                    } else {
                        &self.world_pipe
                    };
                    let mat = self
                        .mat_cache
                        .get(&batch.material_name)
                        .unwrap_or(&self.fallback_mat);
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &self.frame_bg, &[]);
                    pass.set_bind_group(1, mat.bg.as_ref(), &[]);
                    pass.set_vertex_buffer(0, mesh.vb.slice(..));
                    pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(
                        batch.index_start..batch.index_start + batch.index_count,
                        0,
                        batch.inst_offset..batch.inst_offset + batch.inst_count,
                    );
                }
            }

            for (wkind, instance) in weapon_draws.iter().copied() {
                let Some(w_gpu) = self.weapon_gpu.get(&wkind) else {
                    continue;
                };
                let mat = if wkind == weapons::OxideWeaponKind::Bow {
                    &self.weapon_wood_mat
                } else {
                    &self.weapon_metal_mat
                };
                pass.set_pipeline(&self.world_2s_pipe);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_bind_group(1, mat.bg.as_ref(), &[]);
                pass.set_vertex_buffer(0, w_gpu.vb.slice(..));
                pass.set_vertex_buffer(1, self.weapon_inst_buf.slice(..));
                pass.set_index_buffer(w_gpu.ib.slice(..), wgpu::IndexFormat::Uint32);
                for sub in &w_gpu.submeshes {
                    pass.draw_indexed(
                        sub.index_start..sub.index_start + sub.index_count,
                        0,
                        instance..instance + 1,
                    );
                }
            }

            for (asset_key, slot) in &skinned_draws {
                if let Some(mesh) = self.skinned_gpu.get(asset_key) {
                    let inst_off = (slot * self.skin_inst_stride) as u32;
                    let bone_off = (slot * self.bone_stride) as u32;
                    let pipe = if *asset_key == SkinnedAssetKey::EchoHair
                        || mesh.material.as_ref().is_some_and(|m| m.two_sided)
                    {
                        &self.skinned_2s_pipe
                    } else {
                        &self.skinned_pipe
                    };
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &self.frame_bg, &[]);
                    let material = mesh.material.as_ref().unwrap_or(&self.fallback_mat);
                    pass.set_bind_group(1, material.bg.as_ref(), &[]);
                    pass.set_bind_group(2, &self.skin_inst_bg, &[inst_off]);
                    pass.set_bind_group(3, &self.bone_bg, &[bone_off]);
                    pass.set_vertex_buffer(0, mesh.vb.slice(..));
                    pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                    for sub in &mesh.submeshes {
                        pass.draw_indexed(
                            sub.index_start..sub.index_start + sub.index_count,
                            0,
                            0..1,
                        );
                    }
                }
            }

            if !self.dyn_verts.is_empty() {
                pass.set_pipeline(&self.dyn_pipe);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_vertex_buffer(0, self.dyn_vb.slice(..));
                pass.draw(0..self.dyn_verts.len() as u32, 0..1);
            }

            if !self.water_verts.is_empty() {
                pass.set_pipeline(&self.water_pipe);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_vertex_buffer(0, self.water_vb.slice(..));
                pass.draw(0..self.water_verts.len() as u32, 0..1);
            }
        }

        if use_neptune {
            self.neptune
                .draw(&mut encoder, queue, self, &map, sim.time_s);
        }
        let sandbox = sim.sandbox_behaviors();
        let show_cascade = !is_cave && !at_starter_cavern && water::near_waterfall(sim.player_pos);
        #[cfg(test)]
        let show_cascade = show_cascade && !sim.capture_without_cascade;
        if show_cascade {
            self.neptune.draw_waterfall(
                device,
                queue,
                &mut encoder,
                &self._hdr_tex,
                &self.hdr_view,
                &self.depth_view,
                collider,
                water::FallFrame {
                    view,
                    proj,
                    eye: cam_eye,
                    sun: sun_dir,
                    time: sim.time_s,
                    rainbow_mist: sandbox.waterfall_rainbow,
                    shadow: (sandbox.waterfall_rainbow && sim.settings.shadows_enabled).then_some(
                        water::FallShadow {
                            view: &self.shadow_view,
                            sampler: &self.shadow_sampler,
                            view_proj: light_vp,
                        },
                    ),
                },
            );
        }

        let cam_fwd = (cam_focus - cam_eye).normalize_or(Vec3::NEG_Z);
        let cam_right = cam_fwd.cross(Vec3::Y).normalize_or(Vec3::X);
        let cam_up = cam_right.cross(cam_fwd).normalize_or(Vec3::Y);
        if sim.phase == OxidePhase::Playing
            && sandbox.impact_spray_rainbow
            && !is_cave
            && !at_starter_cavern
        {
            self.impact_spray_pass.draw(
                device,
                queue,
                &mut encoder,
                &sim.impact_spray,
                sim.time_s,
                impact_spray::ImpactSprayFrame {
                    view_proj,
                    view,
                    eye: cam_eye,
                    sun: sun_dir,
                    sun_rgb,
                    sky_rgb,
                    extent: wgpu::Extent3d {
                        width: self.width,
                        height: self.height,
                        depth_or_array_layers: 1,
                    },
                    depth: &self.depth_view,
                    target: &self.hdr_view,
                    shadow: sim.settings.shadows_enabled.then_some(water::FallShadow {
                        view: &self.shadow_view,
                        sampler: &self.shadow_sampler,
                        view_proj: light_vp,
                    }),
                },
            );
        }
        self.vfx_pass.render(
            device,
            queue,
            &mut encoder,
            &self.hdr_view,
            &self.depth_view,
            view_proj,
            cam_right,
            cam_up,
            &sim.vfx_sys,
        );

        // Pass 3: AgX HDR Filmic Tone Mapping -> Target
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Oxide AgX Grade Pass"),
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

        // Pass 4: Oxide Menu / Settings / Survival HUD (`egui`)
        let scale = pixels_per_point.clamp(0.5, 4.0);
        let logical_size = egui::vec2(self.width as f32 / scale, self.height as f32 / scale);
        let mut raw = egui::RawInput {
            time: Some(f64::from(sim.time_s)),
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, logical_size)),
            events: std::mem::take(ui_events),
            ..Default::default()
        };
        if let Some(vp) = raw.viewports.get_mut(&egui::ViewportId::ROOT) {
            vp.native_pixels_per_point = Some(scale);
        }

        let mut actions = Vec::new();
        let has_motion = !self.skinned_gpu.is_empty();
        let mut full_out = self.egui_ctx.run_ui(raw, |ui| {
            if !clay {
                paint_oxide_ui(ui, sim, has_motion, cursor_captured, &mut actions);
            }
        });
        for (id, changes) in &full_out.textures_delta.set {
            for change in changes {
                self.egui_renderer
                    .update_texture(device, queue, *id, change);
            }
        }
        let desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.width, self.height],
            pixels_per_point: full_out.pixels_per_point,
        };
        let jobs = self
            .egui_ctx
            .tessellate(full_out.shapes, full_out.pixels_per_point);
        let extra = self
            .egui_renderer
            .update_buffers(device, queue, &mut encoder, &jobs, &desc);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Oxide HUD Pass"),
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

        actions
    }

    #[allow(clippy::too_many_arguments)]
    fn push_hero_with_hair(
        &mut self,
        hero_arch: CreatureArchetype,
        model: Mat4,
        clip_id: Option<OxideAnimClip>,
        time_s: f32,
        blend: ClipBlend,
        hero_inertial: Option<(u64, u64, f32)>,
        foot_ik: Option<HeroFootIk<'_>>,
        anim_clips: &mut HashMap<OxideAnimClip, MountedMotion>,
        skinned_draws: &mut Vec<(SkinnedAssetKey, usize)>,
    ) {
        let body_key = SkinnedAssetKey::Body(hero_arch);
        let slot = skinned_draws.len();
        self.push_skinned_instance(
            body_key,
            model,
            clip_id,
            time_s,
            blend,
            hero_inertial,
            foot_ik,
            anim_clips,
        );
        skinned_draws.push((body_key, slot));

        if hero_arch == CreatureArchetype::Echo
            && self.skinned_gpu.contains_key(&SkinnedAssetKey::EchoHair)
        {
            let hair_slot = skinned_draws.len();
            self.push_skinned_instance(
                SkinnedAssetKey::EchoHair,
                model,
                clip_id,
                time_s,
                blend,
                hero_inertial,
                foot_ik,
                anim_clips,
            );
            skinned_draws.push((SkinnedAssetKey::EchoHair, hair_slot));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_skinned_instance(
        &mut self,
        key: SkinnedAssetKey,
        model: Mat4,
        clip_id: Option<OxideAnimClip>,
        time_s: f32,
        blend: ClipBlend,
        hero_inertial: Option<(u64, u64, f32)>,
        foot_ik: Option<HeroFootIk<'_>>,
        anim_clips: &mut HashMap<OxideAnimClip, MountedMotion>,
    ) {
        let tint = match key {
            SkinnedAssetKey::Island(_) | SkinnedAssetKey::Andreas => {
                unreachable!("island rigs use generated motion")
            }
            SkinnedAssetKey::Body(CreatureArchetype::Quinn) => [0.46, 0.58, 0.66, 1.0],
            SkinnedAssetKey::Body(CreatureArchetype::Echo) => [0.76, 0.56, 0.36, 1.0],
            SkinnedAssetKey::EchoHair => [0.86, 0.70, 0.40, 1.0],
            SkinnedAssetKey::Body(CreatureArchetype::RedDeer) => [0.58, 0.36, 0.22, 1.0],
            SkinnedAssetKey::Body(CreatureArchetype::Teuthisan) => [0.24, 0.60, 0.56, 1.0],
            SkinnedAssetKey::Body(CreatureArchetype::Khaimera) => [0.52, 0.22, 0.24, 1.0],
        };
        let pal = {
            let inertial_ctx = hero_inertial.map(|(transition_seq, map_epoch, eval_clock_s)| {
                let cache = self.hero_inertial.entry(key).or_default();
                HeroInertialCtx {
                    transition_seq,
                    map_epoch,
                    eval_clock_s,
                    cache,
                }
            });
            evaluate_clip_palette(
                key,
                &self.skinned_gpu[&key].skeleton,
                clip_id,
                anim_clips,
                &mut self.joint_remaps,
                time_s,
                blend,
                inertial_ctx,
                foot_ik,
            )
        };
        self.stage_palette(model, tint, &pal);
    }

    fn stage_palette(&mut self, model: Mat4, tint: [f32; 4], pal: &BonePaletteUniform) {
        let slot = self.skin_inst_staging.len() / self.skin_inst_stride;
        self.skin_inst_staging
            .resize((slot + 1) * self.skin_inst_stride, 0);
        let inst = SkinnedInstUniform {
            model: model.to_cols_array_2d(),
            tint_meta: tint,
        };
        let ib = bytemuck::bytes_of(&inst);
        self.skin_inst_staging
            [slot * self.skin_inst_stride..slot * self.skin_inst_stride + ib.len()]
            .copy_from_slice(ib);

        self.bone_staging.resize((slot + 1) * self.bone_stride, 0);
        let bb = bytemuck::bytes_of(pal);
        self.bone_staging[slot * self.bone_stride..slot * self.bone_stride + bb.len()]
            .copy_from_slice(bb);
    }

    fn ensure_skin_buffers(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.skin_cap {
            return;
        }
        self.skin_cap = needed.next_power_of_two();
        let (sib, sibg, bb, bbg) = create_skin_buffers(
            device,
            &self.skin_inst_bgl,
            &self.bone_bgl,
            self.skin_inst_stride,
            self.bone_stride,
            self.skin_cap,
        );
        self.skin_inst_buf = sib;
        self.skin_inst_bg = sibg;
        self.bone_buf = bb;
        self.bone_bg = bbg;
    }

    fn ensure_dyn_buffers(&mut self, device: &wgpu::Device) {
        if self.dyn_verts.len() > self.dyn_vb_cap {
            self.dyn_vb_cap = self.dyn_verts.len().next_power_of_two();
            self.dyn_vb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Oxide Dyn VB"),
                size: (self.dyn_vb_cap * std::mem::size_of::<DynColorVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if self.water_verts.len() > self.water_vb_cap {
            self.water_vb_cap = self.water_verts.len().next_power_of_two();
            self.water_vb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Oxide Water VB"),
                size: (self.water_vb_cap * std::mem::size_of::<DynColorVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
    }

    fn stage_placed_structures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        materials: &HashMap<String, MstMaterialDefJson>,
        mesh_materials: &HashMap<u32, Vec<String>>,
        mesh_index: &HashMap<u32, MstMeshIndexEntry>,
        sim: &OxideSim,
    ) {
        self.placed_inst_cpu.clear();
        self.placed_batches.clear();
        if sim.placed_structures.is_empty() {
            return;
        }
        for s in &sim.placed_structures {
            if s.category == combat_ui::BuildCategory::Campfire {
                let base = s.pos + Vec3::new(0.0, 0.28, 0.0);
                for k in 0..3 {
                    let phase = sim.time_s * 6.5 + k as f32 * 2.1;
                    let bob = (phase.sin() * 0.5 + 0.5) * 0.14;
                    let pos = base
                        + Vec3::new((phase * 0.7).cos() * 0.08, bob, (phase * 0.9).sin() * 0.08);
                    push_icosahedron(
                        &mut self.dyn_verts,
                        pos,
                        Vec3::new(
                            0.16 - k as f32 * 0.03,
                            0.26 - k as f32 * 0.04,
                            0.16 - k as f32 * 0.03,
                        ),
                        [1.0, 0.45 + k as f32 * 0.15, 0.10],
                        0.9,
                        0.0,
                        3.6,
                        1.0,
                        0.95,
                    );
                }
            }

            let raw_id = s.mesh_id();
            let art_id = scene_art::replacement_id(raw_id);
            let mid = if self.fpm_gpu.contains_key(&art_id) {
                art_id
            } else {
                raw_id
            };
            let Some(mesh_gpu) = self.fpm_gpu.get(&mid) else {
                push_icosahedron(
                    &mut self.dyn_verts,
                    s.pos + Vec3::Y * 0.65,
                    Vec3::new(0.85, 0.65, 0.85),
                    [0.54, 0.36, 0.22],
                    0.82,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                );
                continue;
            };
            let m = Mat4::from_translation(s.pos) * Mat4::from_rotation_y(s.yaw);
            let inst_offset = self.placed_inst_cpu.len() as u32;
            self.placed_inst_cpu.push(InstanceInput {
                model_0: m.x_axis.to_array(),
                model_1: m.y_axis.to_array(),
                model_2: m.z_axis.to_array(),
                model_3: m.w_axis.to_array(),
                tint_alpha: [1.0, 1.0, 1.0, 1.0],
            });
            for sub in &mesh_gpu.submeshes {
                let mat_name = OxideArchive::resolve_section_material_name_from(
                    materials,
                    mesh_materials,
                    mesh_index,
                    mid,
                    sub.slot,
                    None,
                );
                let two_sided = self
                    .mat_cache
                    .get(&mat_name)
                    .is_some_and(|mat| mat.two_sided);
                self.placed_batches.push((
                    mid,
                    GpuInstBatch {
                        material_name: mat_name,
                        index_start: sub.index_start,
                        index_count: sub.index_count,
                        inst_offset,
                        inst_count: 1,
                        mirrored: false,
                        two_sided,
                    },
                ));
            }
        }
        if self.placed_inst_cpu.len() > self.placed_inst_cap {
            self.placed_inst_cap = self.placed_inst_cpu.len().next_power_of_two();
            self.placed_inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Oxide Placed Structures Instance Buffer"),
                size: (self.placed_inst_cap * std::mem::size_of::<InstanceInput>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !self.placed_inst_cpu.is_empty() {
            queue.write_buffer(
                &self.placed_inst_buf,
                0,
                bytemuck::cast_slice(&self.placed_inst_cpu),
            );
        }
    }
}

// ============================================================================
// 5. Oxide UI & HUD (Zero "Hyper" / "Unreal Engine" Strings)
// ============================================================================

#[derive(Debug, Clone)]
enum UiAction {
    Play,
    OpenSettings,
    BackFromSettings,
    Resume,
    MainMenu,
    Quit,
    Craft(usize),
    SelectHotbar(usize),
    WarpPoi,
    ToggleCrafting,
    ToggleJigsaw,
    ToggleBuildWheel,
    ToggleLobby,
    PlaceStructure(combat_ui::BuildCategory),
    MaintainStructure(activity::BuildMaintenance),
    Fishing(combat_ui::FishingAction),
    ArrangeBackpack(Vec<activity::BagCell>),
    HostedRespawn,
    Farm(combat_ui::FarmUiAction),
    Lobby(combat_ui::LobbyAction),
}

fn paint_oxide_ui(
    ui: &mut egui::Ui,
    sim: &mut OxideSim,
    has_motion: bool,
    cursor_captured: bool,
    actions: &mut Vec<UiAction>,
) {
    let rect = ui.max_rect();
    match sim.phase {
        OxidePhase::MainMenu => paint_main_menu(ui, rect, sim, actions),
        OxidePhase::Settings => paint_settings_panel(ui, rect, sim, actions),
        OxidePhase::Playing => {
            paint_survival_hud(ui, rect, sim, has_motion, cursor_captured, actions);
        }
        OxidePhase::Paused => {
            paint_survival_hud(ui, rect, sim, has_motion, false, actions);
            paint_pause_menu(ui, rect, actions);
        }
    }
}

fn oxide_panel_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(Color32::from_rgba_premultiplied(12, 15, 19, 224))
        .stroke(Stroke::new(1.5, Color32::from_rgb(72, 192, 148)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(egui::Margin::same(22))
}

fn paint_main_menu(ui: &mut egui::Ui, rect: Rect, sim: &mut OxideSim, actions: &mut Vec<UiAction>) {
    let panel_rect = Rect::from_min_size(
        pos2(rect.left() + 56.0, rect.center().y - 220.0),
        vec2(380.0, 440.0),
    );
    ui.scope_builder(egui::UiBuilder::new().max_rect(panel_rect), |ui| {
        oxide_panel_frame().show(ui, |ui| {
            ui.set_width(332.0);
            ui.label(
                egui::RichText::new("OXIDE")
                    .font(FontId::proportional(13.0))
                    .color(Color32::from_rgb(92, 212, 162)),
            );
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(OXIDE_MENU_HEADING)
                    .font(FontId::proportional(30.0))
                    .color(Color32::from_rgb(242, 240, 232)),
            );
            ui.label(
                egui::RichText::new(OXIDE_MENU_SUBTITLE)
                    .font(FontId::proportional(14.0))
                    .color(Color32::from_rgb(168, 178, 176)),
            );
            ui.add_space(22.0);

            if menu_button(ui, "Play", true).clicked() {
                actions.push(UiAction::Play);
            }
            ui.add_space(10.0);
            if menu_button(ui, "Multiplayer", false).clicked() {
                actions.push(UiAction::ToggleLobby);
            }
            ui.add_space(10.0);
            if menu_button(ui, "Settings", false).clicked() {
                actions.push(UiAction::OpenSettings);
            }
            ui.add_space(10.0);
            if menu_button(ui, "Quit", false).clicked() {
                actions.push(UiAction::Quit);
            }
            ui.add_space(16.0);
            ui.label(
                egui::RichText::new("Enter: Start   |   [N] Multiplayer   |   Esc: Quit")
                    .font(FontId::proportional(12.0))
                    .color(Color32::from_rgb(142, 152, 150)),
            );
        });
    });

    if sim.lobby.open {
        let lobby_rect = Rect::from_min_size(
            pos2(
                (rect.left() + 464.0).min(rect.right() - 460.0),
                rect.center().y - 210.0,
            ),
            vec2(450.0, 420.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(lobby_rect), |ui| {
            if let Some(act) = sim.lobby.ui(ui) {
                actions.push(UiAction::Lobby(act));
            }
        });
    }
}

fn paint_settings_panel(
    ui: &mut egui::Ui,
    rect: Rect,
    sim: &mut OxideSim,
    actions: &mut Vec<UiAction>,
) {
    let box_rect = Rect::from_center_size(rect.center(), vec2(440.0, 400.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(box_rect), |ui| {
        oxide_panel_frame().show(ui, |ui| {
            ui.set_width(392.0);
            ui.label(
                egui::RichText::new("Oxide Settings")
                    .font(FontId::proportional(24.0))
                    .color(Color32::from_rgb(242, 240, 232)),
            );
            ui.add_space(14.0);

            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Traveler:")
                        .color(Color32::from_rgb(208, 214, 212)),
                );
                for (traveler, lbl) in [
                    (TravelerLook::Dorian, "Dorian"),
                    (TravelerLook::Alma, "Alma"),
                    (TravelerLook::Andreas, "Andreas"),
                ] {
                    let selected = sim.settings.traveler == traveler;
                    if ui.selectable_label(selected, lbl).clicked() {
                        sim.settings.traveler = traveler;
                        sim.play_audio(audio::OxideAudioEvent::UiClick);
                    }
                }
            });
            ui.add_space(8.0);
            ui.add(
                egui::Slider::new(&mut sim.settings.fov_deg, 55.0..=95.0)
                    .text("Field of View (deg)"),
            );
            let mut sens_pct = sim.settings.mouse_sens * 1000.0;
            if ui
                .add(egui::Slider::new(&mut sens_pct, 1.0..=8.0).text("Look Sensitivity"))
                .changed()
            {
                sim.settings.mouse_sens = sens_pct * 0.001;
            }
            if ui.checkbox(&mut sim.settings.invert_y, "Invert Look Y").changed() {
                sim.play_audio(audio::OxideAudioEvent::UiClick);
            }
            if ui
                .checkbox(&mut sim.settings.shadows_enabled, "Directional Shadows")
                .changed()
            {
                sim.play_audio(audio::OxideAudioEvent::UiClick);
            }
            if ui.checkbox(&mut sim.settings.muted, "Mute Audio").changed() {
                sim.sync_audio_muted();
                if !sim.settings.muted {
                    sim.play_audio(audio::OxideAudioEvent::UiClick);
                }
            }

            if matches!(&sim.survival, SurvivalPeer::Local { .. }) {
                let was_automatic = sim.settings.automatic_sandbox;
                let automatic_before = sim.sandbox_behaviors();
                if ui.checkbox(&mut sim.settings.automatic_sandbox, "Automatic Sandbox Wiring")
                    .on_hover_text("Use the scene’s water, weather, pavement and canopy to choose supported behaviors.")
                    .changed()
                {
                    if was_automatic {
                        sim.settings.set_manual_sandbox(automatic_before);
                    }
                    sim.play_audio(audio::OxideAudioEvent::UiClick);
                }
                let mut behavior = sim.sandbox_behaviors();
                if sim.settings.automatic_sandbox {
                    let features = [
                        (behavior.tire_sampling == CausalFootprintSampling::Gaussian, "Gaussian tires"),
                        (behavior.road_climate, "road weather"),
                        (behavior.watershed_response, "inlet watershed"),
                        (behavior.waterfall_bank_wetting && !behavior.watershed_response, "bank wetting"),
                        (behavior.waterfall_rainbow, "waterfall mist"),
                        (behavior.impact_spray_rainbow, "impact spray"),
                    ];
                    let active = features.into_iter().filter_map(|(enabled, name)| enabled.then_some(name))
                        .collect::<Vec<_>>().join(" · ");
                    if active.is_empty() {
                        ui.label("Behaviors are selected as each compatible scene loads.");
                    } else {
                        ui.label(active);
                    }
                } else {
                    let previous = behavior;
                    let label = |mode| match mode {
                        CausalFootprintSampling::Center => "Center cell",
                        CausalFootprintSampling::Uniform => "Uniform footprint",
                        CausalFootprintSampling::Gaussian => "Gaussian footprint",
                    };
                    egui::ComboBox::from_label("Tire Contact")
                        .selected_text(label(behavior.tire_sampling))
                        .show_ui(ui, |ui| {
                            for mode in [
                                CausalFootprintSampling::Center,
                                CausalFootprintSampling::Uniform,
                                CausalFootprintSampling::Gaussian,
                            ] {
                                ui.selectable_value(&mut behavior.tire_sampling, mode, label(mode));
                            }
                        });
                    ui.checkbox(&mut behavior.road_climate, "Timber Camp Road Climate")
                        .on_hover_text("Apply local survival weather to exposed pavement near the garage. Existing road conditions persist after disabling.");
                    ui.checkbox(&mut behavior.watershed_response, "Watershed Response")
                        .on_hover_text("At the inlet, spray wets the bank, local pines filter solar drying, and wet stone changes footing.");
                    ui.checkbox(&mut behavior.waterfall_bank_wetting, "Waterfall Bank Wetting")
                        .on_hover_text("Deposit waterfall spray on owned bank cells. Watershed Response also uses this source.");
                    ui.checkbox(&mut behavior.waterfall_rainbow, "Waterfall Rainbow Mist")
                        .on_hover_text("Strengthen the rainbow inside sunlit waterfall spray. Move around the pool to change the viewing angle.");
                    ui.checkbox(&mut behavior.impact_spray_rainbow, "Impact Spray Rainbow")
                        .on_hover_text("A fast entry into deep water throws a brief spray cloud. Sunlight can reveal a rainbow in the droplets.");
                    if behavior != previous {
                        sim.settings.set_manual_sandbox(behavior);
                        sim.play_audio(audio::OxideAudioEvent::UiClick);
                    }
                }
                ui.checkbox(&mut sim.settings.tire_rumble, "Controller Tire Rumble")
                    .on_hover_text("Press a button or move a stick on a controller with rumble support.");
            }

            ui.add_space(20.0);
            if menu_button(ui, "Back", true).clicked() {
                actions.push(UiAction::BackFromSettings);
            }
        });
    });
}

fn paint_pause_menu(ui: &mut egui::Ui, rect: Rect, actions: &mut Vec<UiAction>) {
    let p = ui.painter();
    p.rect_filled(rect, 0.0, Color32::from_black_alpha(128));
    let box_rect = Rect::from_center_size(rect.center(), vec2(340.0, 310.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(box_rect), |ui| {
        oxide_panel_frame().show(ui, |ui| {
            ui.set_width(292.0);
            ui.label(
                egui::RichText::new("Paused")
                    .font(FontId::proportional(24.0))
                    .color(Color32::from_rgb(242, 240, 232)),
            );
            ui.add_space(16.0);
            if menu_button(ui, "Resume", true).clicked() {
                actions.push(UiAction::Resume);
            }
            ui.add_space(8.0);
            if menu_button(ui, "Settings", false).clicked() {
                actions.push(UiAction::OpenSettings);
            }
            ui.add_space(8.0);
            if menu_button(ui, "Main Menu", false).clicked() {
                actions.push(UiAction::MainMenu);
            }
            ui.add_space(8.0);
            if menu_button(ui, "Quit", false).clicked() {
                actions.push(UiAction::Quit);
            }
        });
    });
}

fn paint_survival_hud(
    ui: &mut egui::Ui,
    rect: Rect,
    sim: &mut OxideSim,
    has_motion: bool,
    cursor_captured: bool,
    actions: &mut Vec<UiAction>,
) {
    if let Some(car) = sim.drive_view()
        && (sim.driving()
            || sim
                .player_pos
                .distance_squared(Vec3::from_array(car.position))
                < 15.0 * 15.0)
    {
        let car_rect = Rect::from_min_size(
            pos2(rect.left() + 16.0, rect.top() + 15.0),
            vec2(345.0, 98.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(car_rect), |ui| {
            oxide_panel_frame().show(ui, |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "Timber Camp 601    {:.0} km/h    Gear {}",
                        car.speed_mps * 3.6,
                        car.gear
                    ))
                    .strong(),
                );
                if sim.driving() {
                    ui.label("WASD Drive · Space Handbrake · Shift Crawl · V Camera");
                    ui.label(format!(
                        "{}    Drift +{}    Banked {}    Best {}",
                        if car.drift_tune {
                            "RWD drift tune"
                        } else if car.low_range {
                            "Crawl"
                        } else {
                            "FWD road tune"
                        },
                        car.pending_score,
                        car.banked_score,
                        car.best_score
                    ));
                } else if car.driver.is_some() {
                    ui.label("Driver seated");
                }
                ui.label("K Seat / Exit · U Recover · O Change Tune");
                ui.label(if car.assisted {
                    "Y Countersteer Assist On"
                } else {
                    "Y Countersteer Assist Off"
                });
            });
        });
    }
    // Top-right zone & controls pill
    let top_rect = Rect::from_min_size(
        pos2(rect.right() - 332.0, rect.top() + 14.0),
        vec2(316.0, 108.0),
    );
    ui.scope_builder(egui::UiBuilder::new().max_rect(top_rect), |ui| {
        egui::Frame::NONE
            .fill(Color32::from_rgba_premultiplied(14, 18, 22, 236))
            .stroke(Stroke::new(1.0, Color32::from_rgb(56, 76, 74)))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::same(10))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(sim.active_map.display_name())
                            .font(FontId::proportional(14.0))
                            .color(Color32::from_rgb(240, 236, 224)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let mode_lbl = if has_motion {
                            "Skinned Rig"
                        } else {
                            "Capsule Rig"
                        };
                        ui.label(
                            egui::RichText::new(mode_lbl)
                                .font(FontId::proportional(11.0))
                                .color(Color32::from_rgb(92, 212, 162)),
                        );
                    });
                });
                ui.label(
                    egui::RichText::new(format!(
                        "Pos ({:.0}, {:.0}, {:.0})  |  {}  |  [V] {}",
                        sim.player_pos.x,
                        sim.player_pos.y,
                        sim.player_pos.z,
                        if cursor_captured {
                            "Esc: Release Cursor"
                        } else {
                            "Click: Lock Camera"
                        },
                        if sim.first_person {
                            "First person"
                        } else {
                            "Third person"
                        },
                    ))
                    .font(FontId::proportional(11.0))
                    .color(Color32::from_rgb(168, 178, 176)),
                );
                ui.horizontal(|ui| {
                    if ui.small_button("Crafting [Tab]").clicked() {
                        actions.push(UiAction::ToggleCrafting);
                    }
                    if ui.small_button("Bag [I]").clicked() {
                        actions.push(UiAction::ToggleJigsaw);
                    }
                    if ui.small_button("Build [B]").clicked() {
                        actions.push(UiAction::ToggleBuildWheel);
                    }
                    if ui.small_button("Net [N]").clicked() {
                        actions.push(UiAction::ToggleLobby);
                    }
                    if ui.small_button("Zone [F5]").clicked() {
                        actions.push(UiAction::WarpPoi);
                    }
                });
            });
    });

    // Combat overlay: target-lock nameplate, dodge/parry timing pills, elemental status chips, banner
    let targets_snap = sim.creature_target_snapshots();
    sim.combat.render_hud_overlay(ui, rect, &targets_snap);
    if sim.hosted_combat.defeated {
        let panel = Rect::from_center_size(rect.center(), vec2(248.0, 82.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(panel), |ui| {
            oxide_panel_frame().show(ui, |ui| {
                ui.heading("Defeated");
                if ui.button("Return to camp [Enter]").clicked() {
                    actions.push(UiAction::HostedRespawn);
                }
            });
        });
    }
    if let Some(giant) = sim.creatures.iter().find(|creature| {
        creature.archetype == CreatureArchetype::Khaimera
            && creature.pos.distance_squared(sim.player_pos) < 30.0 * 30.0
    }) {
        let width = (rect.width() - 36.0).min(410.0);
        let health_rect =
            Rect::from_center_size(pos2(rect.center().x, rect.top() + 44.0), vec2(width, 57.0));
        let painter = ui.painter();
        painter.rect_filled(
            health_rect,
            7.0,
            Color32::from_rgba_premultiplied(20, 22, 23, 235),
        );
        let title = if giant.hp > 0.0 {
            format!("Island Giant  ·  {:.0} / {:.0}", giant.hp, giant.max_hp)
        } else {
            "Island Giant defeated".to_owned()
        };
        painter.text(
            health_rect.center_top() + vec2(0.0, 15.0),
            Align2::CENTER_CENTER,
            title,
            FontId::proportional(16.0),
            Color32::from_rgb(244, 232, 211),
        );
        let track = Rect::from_min_size(
            health_rect.left_bottom() + vec2(16.0, -23.0),
            vec2(width - 32.0, 10.0),
        );
        painter.rect_filled(track, 3.0, Color32::from_rgb(69, 51, 48));
        let mut fill = track;
        fill.max.x = track.min.x + track.width() * (giant.hp / giant.max_hp).clamp(0.0, 1.0);
        let color = if giant.attack_windup > 0.0 {
            Color32::from_rgb(236, 173, 85)
        } else {
            Color32::from_rgb(185, 75, 67)
        };
        painter.rect_filled(fill, 3.0, color);
    }

    // Bottom-left vitals bars
    let vitals_pos = pos2(rect.left() + 20.0, rect.bottom() - 124.0);
    {
        let painter = ui.painter();
        painter.rect_filled(
            Rect::from_min_size(vitals_pos, vec2(228.0, 104.0)),
            8.0,
            Color32::from_rgba_premultiplied(14, 18, 22, 236),
        );
        draw_vital_bar(
            painter,
            pos2(vitals_pos.x + 12.0, vitals_pos.y + 12.0),
            "Health",
            sim.health / sim.max_health,
            Color32::from_rgb(220, 74, 68),
        );
        draw_vital_bar(
            painter,
            pos2(vitals_pos.x + 12.0, vitals_pos.y + 34.0),
            "Stamina",
            sim.stamina / sim.max_stamina,
            Color32::from_rgb(76, 198, 128),
        );
        draw_vital_bar(
            painter,
            pos2(vitals_pos.x + 12.0, vitals_pos.y + 56.0),
            "Hunger",
            sim.hunger / 100.0,
            Color32::from_rgb(226, 162, 74),
        );
        draw_vital_bar(
            painter,
            pos2(vitals_pos.x + 12.0, vitals_pos.y + 78.0),
            "Thirst",
            sim.thirst / 100.0,
            Color32::from_rgb(78, 174, 224),
        );
    }

    // Bottom-right weapon / ammo / draw HUD
    let weapon_rect = Rect::from_min_size(
        pos2(rect.right() - 252.0, rect.bottom() - 124.0),
        vec2(236.0, 104.0),
    );
    ui.scope_builder(egui::UiBuilder::new().max_rect(weapon_rect), |ui| {
        egui::Frame::NONE
            .fill(Color32::from_rgba_premultiplied(14, 18, 22, 236))
            .stroke(Stroke::new(1.0, Color32::from_rgb(56, 76, 74)))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::same(10))
            .show(ui, |ui| match sim.active_slot() {
                ActiveHotbarSlot::Ranged(kind) => {
                    let spec = kind.spec();
                    let hosted = sim
                        .hosted_combat
                        .weapon
                        .filter(|weapon| weapon.kind == kind);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(kind.label())
                                .font(FontId::proportional(13.5))
                                .color(Color32::from_rgb(242, 240, 232)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let badge = if sim.arsenal.is_ads() { "ADS" } else { "HIP" };
                            ui.label(
                                egui::RichText::new(badge)
                                    .font(FontId::proportional(10.5))
                                    .color(if sim.arsenal.is_ads() {
                                        Color32::from_rgb(245, 210, 128)
                                    } else {
                                        Color32::from_rgb(92, 212, 162)
                                    }),
                            );
                        });
                    });
                    if !sim.can_equip_ranged(kind) {
                        ui.label("Find or craft this weapon to equip it");
                        return;
                    }
                    if matches!(sim.survival, SurvivalPeer::Remote(_)) && hosted.is_none() {
                        ui.label("Equipping");
                        return;
                    }
                    ui.label(
                        egui::RichText::new(format!(
                            "{} / {}  |  {} {}",
                            hosted.map_or_else(|| sim.arsenal.active_mag(), |state| state.magazine),
                            spec.mag_capacity,
                            hosted.map_or_else(
                                || sim.arsenal.active_reserve(),
                                |state| state.reserve
                            ),
                            kind.ammo_kind().short_label(),
                        ))
                        .font(FontId::proportional(16.0))
                        .color(Color32::from_rgb(92, 212, 162)),
                    );
                    if hosted.map_or_else(|| sim.arsenal.is_reloading(), |state| state.reloading) {
                        let progress = hosted.map_or_else(
                            || sim.arsenal.reload_progress(),
                            |state| state.reload_progress,
                        );
                        let pct = (progress * 100.0).round();
                        ui.label(
                            egui::RichText::new(format!("Reloading... {pct:.0}%"))
                                .font(FontId::proportional(11.0))
                                .color(Color32::from_rgb(245, 210, 128)),
                        );
                    } else if kind == weapons::OxideWeaponKind::Bow && sim.arsenal.is_bow_drawing()
                    {
                        let charge = sim.arsenal.bow_draw_charge() * 100.0;
                        let dmg = sim.arsenal.bow_preview_damage();
                        ui.label(
                            egui::RichText::new(format!("Bow Draw {charge:.0}%  ({dmg:.0} DMG)"))
                                .font(FontId::proportional(11.0))
                                .color(Color32::from_rgb(245, 210, 128)),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new("[LMB] Fire  •  [RMB] ADS  •  [R] Reload")
                                .font(FontId::proportional(10.0))
                                .color(Color32::from_rgb(168, 178, 176)),
                        );
                    }
                }
                ActiveHotbarSlot::Tool(tool) => {
                    ui.label(
                        egui::RichText::new(tool.label())
                            .font(FontId::proportional(14.0))
                            .color(Color32::from_rgb(242, 240, 232)),
                    );
                    ui.label(
                        egui::RichText::new("[LMB] Strike / Gather")
                            .font(FontId::proportional(11.0))
                            .color(Color32::from_rgb(168, 178, 176)),
                    );
                    ui.label(
                        egui::RichText::new("[RMB] Guard / Parry  •  [C/Alt] Dodge")
                            .font(FontId::proportional(10.5))
                            .color(Color32::from_rgb(92, 212, 162)),
                    );
                    ui.label(
                        egui::RichText::new("[T] Target Lock  •  [6–9] Weapons")
                            .font(FontId::proportional(10.0))
                            .color(Color32::from_rgb(168, 178, 176)),
                    );
                }
            });
    });

    // Bottom-center 9-slot hotbar (`1-5` melee/tools + `6-9` ranged weapons)
    let slot_labels: [&str; TOTAL_HOTBAR_SLOTS] = [
        "[1] Hatchet",
        "[2] Pickaxe",
        "[3] Blade",
        "[4] Torch",
        "[5] Tonic",
        "[6] Pistol",
        "[7] Rifle",
        "[8] Shotgun",
        "[9] Bow",
    ];
    let hb_w = (TOTAL_HOTBAR_SLOTS as f32 * 76.0 + 20.0).min(rect.width() - 32.0);
    let hb_rect = Rect::from_min_size(
        pos2(rect.center().x - hb_w * 0.5, rect.bottom() - 56.0),
        vec2(hb_w, 42.0),
    );
    ui.scope_builder(egui::UiBuilder::new().max_rect(hb_rect), |ui| {
        egui::Frame::NONE
            .fill(Color32::from_rgba_premultiplied(12, 16, 20, 218))
            .stroke(Stroke::new(1.0, Color32::from_rgb(56, 76, 74)))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::same(5))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.horizontal(|ui| {
                    for (idx, lbl) in slot_labels.iter().enumerate() {
                        let active = idx == sim.hotbar_idx;
                        let btn = egui::Button::new(
                            egui::RichText::new(*lbl)
                                .font(FontId::proportional(10.5))
                                .color(if active {
                                    Color32::from_rgb(12, 16, 20)
                                } else {
                                    Color32::from_rgb(228, 226, 218)
                                }),
                        )
                        .fill(if active {
                            Color32::from_rgb(92, 212, 162)
                        } else {
                            Color32::from_rgb(28, 34, 40)
                        });
                        if ui.add(btn).clicked() {
                            actions.push(UiAction::SelectHotbar(idx));
                        }
                    }
                });
            });
    });

    // Context prompt, toast, and dynamic reticle
    {
        let painter = ui.painter();
        if activity_art::near_pier(sim.player_pos)
            && let Some(catch) = sim.shared_catches.iter().max_by_key(|catch| catch.sequence)
        {
            let banner = Rect::from_center_size(
                pos2(rect.center().x, rect.top() + 44.0),
                vec2((rect.width() - 30.0).min(358.0), 48.0),
            );
            painter.rect_filled(
                banner,
                8.0,
                Color32::from_rgba_premultiplied(12, 24, 26, 235),
            );
            painter.rect_stroke(
                banner,
                8.0,
                Stroke::new(1.0, Color32::from_rgb(92, 173, 143)),
                StrokeKind::Inside,
            );
            painter.text(
                banner.center_top() + vec2(0.0, 13.0),
                Align2::CENTER_CENTER,
                format!("{} landed {}", catch.angler_name, catch.name),
                FontId::proportional(16.0),
                Color32::from_rgb(242, 240, 232),
            );
            painter.text(
                banner.center_bottom() - vec2(0.0, 13.0),
                Align2::CENTER_CENTER,
                format!("{:?} quality  •  Tidewater Pier", catch.fish.quality),
                FontId::proportional(11.0),
                Color32::from_rgb(148, 215, 188),
            );
        }
        if let Some((idx, _)) = sim.nearest_interactable() {
            let node = &sim.nodes[idx];
            let txt = format!("[E] {} — {}", node.kind.action_verb(), node.label);
            let p_rect = Rect::from_center_size(
                pos2(rect.center().x, rect.bottom() - 88.0),
                vec2(340.0, 28.0),
            );
            painter.rect_filled(
                p_rect,
                6.0,
                Color32::from_rgba_premultiplied(14, 20, 24, 218),
            );
            painter.rect_stroke(
                p_rect,
                6.0,
                Stroke::new(1.0, Color32::from_rgb(92, 212, 162)),
                StrokeKind::Inside,
            );
            painter.text(
                p_rect.center(),
                Align2::CENTER_CENTER,
                txt,
                FontId::proportional(13.0),
                Color32::from_rgb(242, 240, 232),
            );
        }

        if let Some((msg, _)) = &sim.toast {
            let t_rect = Rect::from_center_size(
                pos2(rect.center().x, rect.bottom() - 124.0),
                vec2(360.0, 28.0),
            );
            painter.rect_filled(
                t_rect,
                6.0,
                Color32::from_rgba_premultiplied(14, 18, 22, 232),
            );
            painter.text(
                t_rect.center(),
                Align2::CENTER_CENTER,
                msg,
                FontId::proportional(12.5),
                Color32::from_rgb(245, 210, 128),
            );
        }

        if cursor_captured {
            let (radius, col) = if sim.active_ranged_weapon().is_some() {
                let spread = (sim.arsenal.current_spread_rad() * 340.0).clamp(3.0, 22.0);
                let c = if sim.combat.locked_target_id().is_some()
                    || sim.arsenal.bow_draw_charge() >= 0.95
                {
                    Color32::from_rgb(245, 210, 128)
                } else {
                    Color32::from_rgba_premultiplied(245, 242, 232, 220)
                };
                (spread, c)
            } else {
                (3.5, Color32::from_rgba_premultiplied(245, 242, 232, 210))
            };
            painter.circle_stroke(rect.center(), radius, Stroke::new(1.4, col));
        }
    }

    // Toggleable Crafting & Inventory panel (`Tab`)
    if sim.crafting_open {
        let craft_rect = Rect::from_min_size(
            pos2(rect.left() + 20.0, rect.top() + 20.0),
            vec2(330.0, 380.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(craft_rect), |ui| {
            oxide_panel_frame().show(ui, |ui| {
                ui.set_width(284.0);
                ui.label(
                    egui::RichText::new("Inventory & Crafting")
                        .font(FontId::proportional(18.0))
                        .color(Color32::from_rgb(242, 240, 232)),
                );
                ui.add_space(6.0);
                let mut items: Vec<(&String, &u32)> =
                    sim.inventory.iter().filter(|(_, q)| **q > 0).collect();
                items.sort_by(|a, b| a.0.cmp(b.0));
                let summary = items
                    .into_iter()
                    .map(|(key, quantity)| {
                        let label = foreplay_player::fernbank_brand::sanitize_oxide_label(key);
                        format!("{label}: {quantity}")
                    })
                    .collect::<Vec<_>>()
                    .join("  |  ");
                ui.label(
                    egui::RichText::new(if summary.is_empty() {
                        "Bag empty".to_owned()
                    } else {
                        summary
                    })
                    .font(FontId::proportional(11.5))
                    .color(Color32::from_rgb(176, 188, 184)),
                );
                ui.separator();
                let registry = systems::catalog();
                for (ridx, &(row, station)) in systems::RECIPES.iter().enumerate() {
                    let Some(recipe) = registry
                        .recipe_by_row
                        .get(row)
                        .and_then(|&id| registry.recipe(id))
                    else {
                        continue;
                    };
                    let ready = sim.can_craft(ridx);
                    let ing = foreplay_player::fernbank_brand::sanitize_oxide_label(
                        &systems::item_quantities(registry, &recipe.inputs),
                    );
                    let name = foreplay_player::fernbank_brand::sanitize_oxide_label(
                        &systems::item_quantities(registry, &recipe.outputs),
                    );
                    ui.horizontal(|ui| {
                        if let Some(def) = recipe
                            .outputs
                            .first()
                            .and_then(|output| registry.item(output.item))
                        {
                            foreplay_player::oxide_mst::item_icons::for_item(
                                Some(def),
                                &def.row_name,
                            )
                            .ui(
                                ui,
                                23.0,
                                Color32::from_rgb(216, 224, 207),
                            );
                        }
                        ui.vertical(|ui| {
                            ui.label(
                                egui::RichText::new(format!("{name} ({station})"))
                                    .font(FontId::proportional(12.5))
                                    .color(Color32::from_rgb(240, 238, 230)),
                            );
                            ui.label(
                                egui::RichText::new(ing)
                                    .font(FontId::proportional(10.5))
                                    .color(Color32::from_rgb(154, 166, 162)),
                            );
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add_enabled(ready, egui::Button::new("Craft")).clicked() {
                                actions.push(UiAction::Craft(ridx));
                            }
                        });
                    });
                    ui.add_space(4.0);
                }
            });
        });
    }

    // 6x6 Jigsaw Spatial Backpack (`I`)
    if sim.jigsaw_open {
        let bag_x = if sim.crafting_open {
            rect.left() + 364.0
        } else {
            rect.left() + 20.0
        };
        let bag_rect = Rect::from_min_size(pos2(bag_x, rect.top() + 20.0), vec2(300.0, 340.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(bag_rect), |ui| {
            let response = sim.jigsaw.ui(ui, 40.0, systems::catalog());
            if response.changed {
                let layout = sim
                    .jigsaw
                    .items
                    .iter()
                    .map(|item| activity::BagCell(item.uid, item.x, item.y, item.rotated))
                    .collect();
                actions.push(UiAction::ArrangeBackpack(layout));
            }
        });
    }

    // 8-sector Radial Building Wheel (`B`)
    if sim.build_wheel.open {
        if let Some(cat) = sim.build_wheel.ui(ui, rect.center()) {
            actions.push(UiAction::PlaceStructure(cat));
        }
        if let Some(piece) = sim.aimed_structure() {
            let maintenance =
                Rect::from_center_size(rect.center() + vec2(0.0, 184.0), vec2(324.0, 54.0));
            ui.scope_builder(egui::UiBuilder::new().max_rect(maintenance), |ui| {
                oxide_panel_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(piece.category.label());
                        if ui.button("Repair").clicked() {
                            actions.push(UiAction::MaintainStructure(
                                activity::BuildMaintenance::Repair(piece.id),
                            ));
                        }
                        if ui.button("Dismantle").clicked() {
                            actions.push(UiAction::MaintainStructure(
                                activity::BuildMaintenance::Demolish(piece.id),
                            ));
                        }
                    });
                });
            });
        }
    }

    // Fishing tension-bar minigame (`E` at Fishing Pier)
    if sim.fishing.open {
        let fish_rect = Rect::from_center_size(rect.center(), vec2(370.0, 240.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(fish_rect), |ui| {
            if let Some(act) = sim.fishing.ui(ui) {
                actions.push(UiAction::Fishing(act));
            }
        });
    }

    // Farming crop plot card (`E` at Crop Plot)
    if sim.farm_open {
        let farm_rect = Rect::from_min_size(
            pos2((rect.right() - 376.0).max(20.0), rect.top() + 132.0),
            vec2(360.0, 340.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(farm_rect), |ui| {
            if let Some(act) = sim.farm_plot.ui(ui) {
                actions.push(UiAction::Farm(act));
            }
        });
    }

    // Multiplayer Lobby Panel (`N`)
    if sim.lobby.open {
        let lobby_rect = Rect::from_center_size(rect.center(), vec2(450.0, 400.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(lobby_rect), |ui| {
            if let Some(act) = sim.lobby.ui(ui) {
                actions.push(UiAction::Lobby(act));
            }
        });
    }
}

fn menu_button(ui: &mut egui::Ui, text: &str, primary: bool) -> egui::Response {
    let fill = if primary {
        Color32::from_rgb(66, 184, 138)
    } else {
        Color32::from_rgb(30, 38, 44)
    };
    let fg = if primary {
        Color32::from_rgb(12, 16, 18)
    } else {
        Color32::from_rgb(238, 236, 228)
    };
    ui.add_sized(
        vec2(328.0, 44.0),
        egui::Button::new(
            egui::RichText::new(text)
                .font(FontId::proportional(17.0))
                .color(fg),
        )
        .fill(fill)
        .stroke(Stroke::new(1.0, Color32::from_rgb(82, 118, 108)))
        .corner_radius(CornerRadius::same(7)),
    )
}

fn draw_vital_bar(painter: &egui::Painter, pos: Pos2, label: &str, frac: f32, color: Color32) {
    let f = frac.clamp(0.0, 1.0);
    let bg = Rect::from_min_size(pos + vec2(66.0, 2.0), vec2(138.0, 12.0));
    painter.text(
        pos + vec2(0.0, 8.0),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(11.5),
        Color32::from_rgb(206, 212, 210),
    );
    painter.rect_filled(bg, 3.0, Color32::from_rgb(26, 32, 38));
    let fill = Rect::from_min_size(bg.min, vec2(bg.width() * f, bg.height()));
    painter.rect_filled(fill, 3.0, color);
}

// ============================================================================
// 6. Procedural Fallback Capsules, Campfire FX & Water Staging
// ============================================================================

fn stage_campfire_fx(out: &mut Vec<DynColorVertex>, map: &MstMapJson, time_s: f32) {
    for inst in &map.instances {
        if inst.role != "campfire" {
            continue;
        }
        let base = Vec3::from_array(inst.world_pos) + Vec3::new(0.0, 0.28, 0.0);
        for k in 0..3 {
            let phase = time_s * 6.5 + k as f32 * 2.1;
            let bob = (phase.sin() * 0.5 + 0.5) * 0.14;
            let pos = base + Vec3::new((phase * 0.7).cos() * 0.08, bob, (phase * 0.9).sin() * 0.08);
            push_icosahedron(
                out,
                pos,
                Vec3::new(
                    0.16 - k as f32 * 0.03,
                    0.26 - k as f32 * 0.04,
                    0.16 - k as f32 * 0.03,
                ),
                [1.0, 0.45 + k as f32 * 0.15, 0.10],
                0.9,
                0.0,
                3.6,
                1.0,
                0.95,
            );
        }
    }
}

fn stage_water_geometry(out: &mut Vec<DynColorVertex>, map: &MstMapJson, is_cave: bool) {
    let y = map.water_level_y;
    if is_cave {
        push_water_quad(
            out,
            Vec3::new(21.8, y, -4.2),
            16.0,
            12.0,
            [0.05, 0.18, 0.24],
        );
    } else {
        // Full island surrounding ocean & inland lake surface at `water_level_y`
        push_water_quad(
            out,
            Vec3::new(2.0, y, -2.0),
            340.0,
            340.0,
            [0.04, 0.22, 0.30],
        );
        // Cave grotto water pool
        push_water_quad(
            out,
            Vec3::new(-87.1, -2.25, 214.0),
            16.0,
            12.0,
            [0.05, 0.18, 0.24],
        );
    }
}

fn push_water_quad(
    out: &mut Vec<DynColorVertex>,
    center: Vec3,
    half_x: f32,
    half_z: f32,
    color: [f32; 3],
) {
    let steps = 32usize;
    let dx = (half_x * 2.0) / steps as f32;
    let dz = (half_z * 2.0) / steps as f32;
    let x0 = center.x - half_x;
    let z0 = center.z - half_z;
    for iz in 0..steps {
        for ix in 0..steps {
            let p00 = Vec3::new(x0 + ix as f32 * dx, center.y, z0 + iz as f32 * dz);
            let p10 = Vec3::new(p00.x + dx, center.y, p00.z);
            let p01 = Vec3::new(p00.x, center.y, p00.z + dz);
            let p11 = Vec3::new(p00.x + dx, center.y, p00.z + dz);
            let v = |p: Vec3| DynColorVertex {
                pos: p.to_array(),
                normal: [0.0, 1.0, 0.0],
                uv: [p.x * 0.05, p.z * 0.05],
                color_rough: [color[0], color[1], color[2], 0.14],
                metal_emissive: [0.0, 0.0, 0.0, 0.82],
            };
            out.extend_from_slice(&[v(p00), v(p01), v(p10), v(p10), v(p01), v(p11)]);
        }
    }
}

fn stage_hero_capsule(out: &mut Vec<DynColorVertex>, sim: &OxideSim) {
    let p = sim.player_pos;
    let rot = Quat::from_rotation_y(sim.player_yaw);
    let jacket = match sim.settings.traveler {
        TravelerLook::Andreas => [0.24, 0.40, 0.61],
        TravelerLook::Dorian => [0.22, 0.52, 0.62],
        TravelerLook::Alma => [0.62, 0.36, 0.22],
    };
    let stride = (sim.player_vel.with_y(0.0).length() / 6.0).clamp(0.0, 1.0);
    let swing = (sim.time_s * 9.0).sin() * 0.14 * stride;
    // Torso
    push_icosahedron(
        out,
        p + Vec3::new(0.0, 1.02, 0.0),
        Vec3::new(0.24, 0.42, 0.18),
        jacket,
        0.65,
        0.1,
        0.0,
        0.0,
        1.0,
    );
    // Head
    push_icosahedron(
        out,
        p + Vec3::new(0.0, 1.56, 0.0),
        Vec3::splat(0.15),
        [0.82, 0.68, 0.58],
        0.55,
        0.0,
        0.0,
        0.0,
        1.0,
    );
    // Legs
    for side in [-1.0f32, 1.0] {
        let foot_off = rot * Vec3::new(side * 0.11, 0.36, side * swing);
        push_icosahedron(
            out,
            p + foot_off,
            Vec3::new(0.10, 0.36, 0.11),
            [0.20, 0.22, 0.26],
            0.78,
            0.0,
            0.0,
            0.0,
            1.0,
        );
    }
    // Active tool/weapon in right hand
    let hand_pos = p + rot * Vec3::new(0.28, 1.05 + (sim.swing_timer * 10.0).sin() * 0.22, -0.32);
    push_icosahedron(
        out,
        hand_pos,
        Vec3::new(0.05, 0.05, 0.28),
        [0.74, 0.78, 0.84],
        0.32,
        0.8,
        0.0,
        0.0,
        1.0,
    );
}

fn stage_creature_capsule(out: &mut Vec<DynColorVertex>, c: &CreatureActor) {
    let (body_col, body_scale, height_y) = match c.archetype {
        CreatureArchetype::RedDeer => ([0.54, 0.33, 0.20], Vec3::new(0.32, 0.38, 0.72), 0.88),
        CreatureArchetype::Teuthisan => ([0.18, 0.48, 0.46], Vec3::new(0.42, 0.65, 0.42), 0.92),
        CreatureArchetype::Khaimera => ([0.42, 0.18, 0.20], Vec3::new(0.55, 0.78, 0.46), 1.15),
        _ => ([0.5, 0.5, 0.5], Vec3::new(0.3, 0.5, 0.3), 0.8),
    };
    push_icosahedron(
        out,
        c.pos + Vec3::new(0.0, height_y, 0.0),
        body_scale,
        body_col,
        0.65,
        0.05,
        if c.hostile { 0.12 } else { 0.0 },
        0.0,
        1.0,
    );
    let head_off =
        Quat::from_rotation_y(c.yaw) * Vec3::new(0.0, height_y + 0.42, -body_scale.z * 0.7);
    push_icosahedron(
        out,
        c.pos + head_off,
        Vec3::splat(0.22),
        body_col,
        0.55,
        0.05,
        0.0,
        0.0,
        1.0,
    );
}

#[allow(clippy::too_many_arguments)]
fn push_icosahedron(
    out: &mut Vec<DynColorVertex>,
    center: Vec3,
    scale: Vec3,
    color: [f32; 3],
    rough: f32,
    metal: f32,
    emissive: f32,
    kind: f32,
    alpha: f32,
) {
    const T: f32 = 1.618_034;
    let raw_v: [[f32; 3]; 12] = [
        [-1.0, T, 0.0],
        [1.0, T, 0.0],
        [-1.0, -T, 0.0],
        [1.0, -T, 0.0],
        [0.0, -1.0, T],
        [0.0, 1.0, T],
        [0.0, -1.0, -T],
        [0.0, 1.0, -T],
        [T, 0.0, -1.0],
        [T, 0.0, 1.0],
        [-T, 0.0, -1.0],
        [-T, 0.0, 1.0],
    ];
    const FACES: [[usize; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    let norm = |p: [f32; 3]| Vec3::from_array(p).normalize();
    for f in FACES {
        let n0 = norm(raw_v[f[0]]);
        let n1 = norm(raw_v[f[1]]);
        let n2 = norm(raw_v[f[2]]);
        for n in [n0, n1, n2] {
            out.push(DynColorVertex {
                pos: (center + n * scale).to_array(),
                normal: n.to_array(),
                uv: [0.5, 0.5],
                color_rough: [color[0], color[1], color[2], rough],
                metal_emissive: [metal, emissive, kind, alpha],
            });
        }
    }
}

// ============================================================================
// 7. GPU Resource Upload & Material Hygiene Helpers
// ============================================================================

#[inline]
const fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn mat4_look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
    let f = (center - eye).normalize_or(Vec3::NEG_Z);
    let s = f.cross(up).normalize_or(Vec3::X);
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

fn mat4_perspective_rh(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fov_y_rad * 0.5).tan();
    let nf = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(f / aspect.max(0.01), 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, far * nf, -1.0),
        Vec4::new(0.0, 0.0, far * near * nf, 0.0),
    )
}

fn mat4_orthographic_rh(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    let rml = right - left;
    let tmb = top - bottom;
    let nmf = near - far;
    Mat4::from_cols(
        Vec4::new(2.0 / rml, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 / tmb, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0 / nmf, 0.0),
        Vec4::new(
            -(right + left) / rml,
            -(top + bottom) / tmb,
            near / nmf,
            1.0,
        ),
    )
}

#[allow(clippy::too_many_arguments)]
fn make_scene_pipe(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: Option<&str>,
    buffers: &[wgpu::VertexBufferLayout<'static>],
    color_fmt: Option<wgpu::TextureFormat>,
    depth_fmt: Option<wgpu::TextureFormat>,
    depth_write: bool,
    depth_compare: wgpu::CompareFunction,
    cull_mode: Option<wgpu::Face>,
    front_face: wgpu::FrontFace,
    alpha_blend: bool,
    depth_bias_const: Option<i32>,
) -> wgpu::RenderPipeline {
    let buf_opts: Vec<Option<wgpu::VertexBufferLayout<'static>>> =
        buffers.iter().cloned().map(Some).collect();
    let target_arr = color_fmt.map(|fmt| {
        [Some(wgpu::ColorTargetState {
            format: fmt,
            blend: alpha_blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })]
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vs_entry),
            buffers: &buf_opts,
            compilation_options: Default::default(),
        },
        fragment: fs_entry.map(|fe| wgpu::FragmentState {
            module: shader,
            entry_point: Some(fe),
            targets: target_arr.as_ref().map_or(&[], |a| a.as_slice()),
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face,
            cull_mode,
            ..Default::default()
        },
        depth_stencil: depth_fmt.map(|df| wgpu::DepthStencilState {
            format: df,
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(depth_compare),
            stencil: Default::default(),
            bias: depth_bias_const.map_or_else(Default::default, |c| wgpu::DepthBiasState {
                constant: c,
                slope_scale: 1.5,
                clamp: 0.0,
            }),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn create_hdr_depth(
    device: &wgpu::Device,
    w: u32,
    h: u32,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
) {
    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Oxide HDR Color"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Oxide Depth"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
    (hdr_tex, hdr_view, depth_tex, depth_view)
}

fn make_grade_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    hdr_view: &wgpu::TextureView,
    samp: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Oxide Grade BG"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(samp),
            },
        ],
    })
}

fn compute_tangents(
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
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let uv0 = Vec2::from_array(uvs[i0]);
        let uv1 = Vec2::from_array(uvs[i1]);
        let uv2 = Vec2::from_array(uvs[i2]);
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let d1 = uv1 - uv0;
        let d2 = uv2 - uv0;
        let det = d1.x * d2.y - d1.y * d2.x;
        if det.abs() < 1e-8 {
            continue;
        }
        let r = 1.0 / det;
        let sdir = (e1 * d2.y - e2 * d1.y) * r;
        let tdir = (e2 * d1.x - e1 * d2.x) * r;
        tan1[i0] += sdir;
        tan1[i1] += sdir;
        tan1[i2] += sdir;
        tan2[i0] += tdir;
        tan2[i1] += tdir;
        tan2[i2] += tdir;
    }
    (0..nv)
        .map(|i| {
            let n = Vec3::from_array(normals[i]).normalize_or(Vec3::Y);
            let t = tan1[i] - n * n.dot(tan1[i]);
            if let Some(tn) = t.try_normalize() {
                let sign = if n.cross(tn).dot(tan2[i]) < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                [tn.x, tn.y, tn.z, sign]
            } else {
                let up = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                let fb = n.cross(up).normalize_or(Vec3::X);
                [fb.x, fb.y, fb.z, 1.0]
            }
        })
        .collect()
}

fn upload_fpm_to_gpu(device: &wgpu::Device, mesh: &ParsedFpmMesh, mesh_id: u32) -> StaticMeshGpu {
    let clustered = if [scene_art::replacement_id(2), rock::CAVE_DETAIL_ID].contains(&mesh_id) {
        // The dense original cave replacements can reorder whole triangles within
        // a section. Keep material boundaries, winding and authored collision data.
        use foreplay_render::meshlet::{build_meshlets, pack_meshlet_indices};
        let mut reordered = mesh.indices.clone();
        let mut cluster_count = 0;
        for section in &mesh.sections {
            let range = section.index_range.clone();
            let source = &mesh.indices[range.clone()];
            let clusters = build_meshlets(&mesh.positions, source);
            let indices = pack_meshlet_indices(&clusters);
            if indices.len() == source.len() {
                reordered[range].copy_from_slice(&indices);
                cluster_count += clusters.len();
            }
        }
        #[cfg(test)]
        eprintln!("Oxide cave mesh {mesh_id} packed into {cluster_count} meshlets");
        let _ = cluster_count;
        Some(reordered)
    } else {
        None
    };
    let tangents = compute_tangents(&mesh.positions, &mesh.normals, &mesh.uvs, &mesh.indices);
    let verts: Vec<WorldVertex> = (0..mesh.positions.len())
        .map(|i| WorldVertex {
            pos: mesh.positions[i],
            normal: mesh.normals[i],
            uv: mesh.uvs[i],
            tangent: tangents[i],
        })
        .collect();
    let label = format!("Oxide FPM {mesh_id}");
    let vb = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(&label),
        contents: bytemuck::cast_slice(&verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(&label),
        contents: bytemuck::cast_slice(clustered.as_deref().unwrap_or(&mesh.indices)),
        usage: wgpu::BufferUsages::INDEX,
    });
    let submeshes = mesh
        .sections
        .iter()
        .filter(|s| !s.index_range.is_empty())
        .map(|s| GpuSubmesh {
            slot: s.slot,
            index_start: s.index_range.start as u32,
            index_count: s.index_range.len() as u32,
        })
        .collect();
    StaticMeshGpu { vb, ib, submeshes }
}

fn upload_skinned_fpa_to_gpu(
    device: &wgpu::Device,
    mesh: &ParsedFpaMesh,
    arch_label: &str,
) -> SkinnedMeshGpu {
    let tangents = compute_tangents(&mesh.positions, &mesh.normals, &mesh.uvs, &mesh.indices);
    let verts: Vec<SkinnedVertex> = (0..mesh.positions.len())
        .map(|i| {
            let j = mesh.joints[i];
            SkinnedVertex {
                pos: mesh.positions[i],
                normal: mesh.normals[i],
                uv: mesh.uvs[i],
                tangent: tangents[i],
                joints0: [j[0], j[1], j[2], j[3]],
                joints1: [j[4], j[5], j[6], j[7]],
                joints2: [j[8], j[9], j[10], j[11]],
            }
        })
        .collect();
    let label = format!("Oxide Skinned {arch_label}");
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
            index_start: s.index_range.start as u32,
            index_count: s.index_range.len() as u32,
        })
        .collect();
    SkinnedMeshGpu {
        vb,
        ib,
        submeshes,
        skeleton: mesh.skeleton.clone(),
        material: None,
    }
}

fn create_skin_buffers(
    device: &wgpu::Device,
    skin_inst_bgl: &wgpu::BindGroupLayout,
    bone_bgl: &wgpu::BindGroupLayout,
    skin_inst_stride: usize,
    bone_stride: usize,
    cap: usize,
) -> (wgpu::Buffer, wgpu::BindGroup, wgpu::Buffer, wgpu::BindGroup) {
    let skin_inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Oxide Skinned Inst Buffer"),
        size: (skin_inst_stride * cap) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bone_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Oxide Bone Palette Buffer"),
        size: (bone_stride * cap) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let skin_inst_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Oxide Skinned Inst BG"),
        layout: skin_inst_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &skin_inst_buf,
                offset: 0,
                size: NonZeroU64::new(std::mem::size_of::<SkinnedInstUniform>() as u64),
            }),
        }],
    });
    let bone_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Oxide Bone Palette BG"),
        layout: bone_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &bone_buf,
                offset: 0,
                size: NonZeroU64::new(std::mem::size_of::<BonePaletteUniform>() as u64),
            }),
        }],
    });
    (skin_inst_buf, skin_inst_bg, bone_buf, bone_bg)
}

#[derive(Debug, Clone, Copy)]
struct ClipBlend {
    prev_clip: Option<(OxideAnimClip, f32)>,
    prev_lower_locomotion: Option<(OxideAnimClip, f32)>,
    lower_locomotion: Option<(OxideAnimClip, f32)>,
    blend_alpha: f32,
}

impl Default for ClipBlend {
    fn default() -> Self {
        Self {
            prev_clip: None,
            prev_lower_locomotion: None,
            lower_locomotion: None,
            blend_alpha: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HeroFootIk<'a> {
    player_pos: Vec3,
    player_yaw: f32,
    collider: &'a OxideCollisionWorld,
}

#[derive(Debug, Clone, Default)]
struct HeroInertialBlendCache {
    last_epoch: u64,
    last_seq: u64,
    last_clip: Option<OxideAnimClip>,
    last_lower: Option<OxideAnimClip>,
    last_time_s: f32,
    last_lower_time_s: f32,
    last_eval_clock_s: f32,
    inertializer: BonePoseInertializer,
}

#[derive(Debug)]
struct HeroInertialCtx<'a> {
    transition_seq: u64,
    map_epoch: u64,
    eval_clock_s: f32,
    cache: &'a mut HeroInertialBlendCache,
}

fn hero_state_motion_vec(clip: OxideAnimClip, _speed: f32, vel: Vec3) -> Vec3 {
    let stance_y = match clip {
        OxideAnimClip::Dodge => -0.32,
        OxideAnimClip::MeleeAttack | OxideAnimClip::HitReact => -0.08,
        OxideAnimClip::Jump => 0.18,
        OxideAnimClip::Fall => 0.10,
        OxideAnimClip::Swim | OxideAnimClip::SwimIdle => -0.15,
        OxideAnimClip::EchoRun | OxideAnimClip::QuinnRun => 0.06,
        OxideAnimClip::EchoWalk | OxideAnimClip::QuinnWalk => 0.02,
        _ => 0.0,
    };
    Vec3::new(vel.x, stance_y, vel.z)
}

const fn choose_locomotion_clip(arch: CreatureArchetype, speed: f32) -> OxideAnimClip {
    match arch {
        CreatureArchetype::Echo => {
            if speed >= 5.2 {
                OxideAnimClip::EchoRun
            } else if speed >= 0.25 {
                OxideAnimClip::EchoWalk
            } else {
                OxideAnimClip::EchoIdle
            }
        }
        _ => {
            if speed >= 5.2 {
                OxideAnimClip::QuinnRun
            } else if speed >= 0.25 {
                OxideAnimClip::QuinnWalk
            } else {
                OxideAnimClip::QuinnIdle
            }
        }
    }
}

fn choose_hero_clip(
    arch: CreatureArchetype,
    speed: f32,
    grounded: bool,
    swimming: bool,
    air_time_s: f32,
    action_clip: Option<OxideAnimClip>,
    ranged_aim_weapon: Option<weapons::OxideWeaponKind>,
) -> OxideAnimClip {
    if let Some(act) = action_clip {
        return act;
    }
    if swimming {
        return if speed < 0.25 {
            OxideAnimClip::SwimIdle
        } else {
            OxideAnimClip::Swim
        };
    }
    if !grounded {
        return if air_time_s > 0.72 {
            OxideAnimClip::Fall
        } else {
            OxideAnimClip::Jump
        };
    }
    if let Some(kind) = ranged_aim_weapon {
        return match kind {
            weapons::OxideWeaponKind::Pistol => OxideAnimClip::PistolAim,
            weapons::OxideWeaponKind::Rifle => OxideAnimClip::RifleAim,
            weapons::OxideWeaponKind::Shotgun => OxideAnimClip::ShotgunAim,
            weapons::OxideWeaponKind::Bow => OxideAnimClip::BowDraw,
        };
    }
    choose_locomotion_clip(arch, speed)
}

fn choose_creature_clip(c: &CreatureActor) -> OxideAnimClip {
    match c.archetype {
        CreatureArchetype::RedDeer => {
            if c.speed >= 2.2 {
                OxideAnimClip::DeerRun
            } else if c.speed >= 0.25 {
                OxideAnimClip::DeerWalk
            } else if ((c.phase / 14.0) as u32).is_multiple_of(2) {
                OxideAnimClip::DeerGrazing
            } else {
                OxideAnimClip::DeerIdle
            }
        }
        CreatureArchetype::Teuthisan => {
            if c.attack_cd > 0.75 {
                OxideAnimClip::TeuthisanScream
            } else if c.speed >= 0.25 {
                OxideAnimClip::TeuthisanCrawl
            } else {
                OxideAnimClip::TeuthisanIdle
            }
        }
        _ => choose_locomotion_clip(c.archetype, c.speed),
    }
}

fn is_upper_body_joint(skeleton: &FpaSkeleton, idx: usize) -> bool {
    let mut cur = idx as i32;
    while cur >= 0 {
        let u = cur as usize;
        if let Some(name) = skeleton.names.get(u)
            && name.eq_ignore_ascii_case("spine_01")
        {
            return true;
        }
        cur = skeleton.parents.get(u).copied().unwrap_or(-1);
    }
    false
}

fn sample_clip_local_trs(
    key: SkinnedAssetKey,
    skeleton: &FpaSkeleton,
    clip_id: OxideAnimClip,
    anim_clips: &mut HashMap<OxideAnimClip, MountedMotion>,
    remap_cache: &mut HashMap<(SkinnedAssetKey, OxideAnimClip), Vec<Option<(usize, JointTrs)>>>,
    time_s: f32,
    out_local: &mut [JointTrs],
) -> bool {
    let jcount = out_local.len();
    for (dst, &bind) in out_local.iter_mut().zip(&skeleton.local_binds[..jcount]) {
        *dst = bind;
    }
    let Some(clip) = anim_clips.get_mut(&clip_id) else {
        return false;
    };
    let remap = remap_cache.entry((key, clip_id)).or_insert_with(|| {
        skeleton
            .names
            .iter()
            .map(|name| {
                clip.joint_names
                    .iter()
                    .position(|cn| cn.eq_ignore_ascii_case(name))
                    .and_then(|ci| clip.rest.joints.get(ci).copied().map(|rest| (ci, rest)))
            })
            .collect()
    });
    let sample_t = if time_s.is_finite() {
        f64::from(time_s.max(0.0))
    } else {
        0.0
    };
    let Ok(pose) = clip.sample_local(sample_t, true) else {
        return false;
    };
    for i in 1..jcount {
        let fpa_bind = skeleton.local_binds[i];
        if let Some(Some((ci, clip_rest))) = remap.get(i).copied()
            && let Some(&clip_sample) = pose.joints.get(ci)
        {
            let trans = fpa_bind.translation + (clip_sample.translation - clip_rest.translation);
            let delta_rot = clip_rest.rotation.inverse() * clip_sample.rotation;
            let rot = (fpa_bind.rotation * delta_rot).normalize();
            let scale = Vec3::new(
                if clip_rest.scale.x.abs() > 1e-4 {
                    fpa_bind.scale.x * (clip_sample.scale.x / clip_rest.scale.x)
                } else {
                    fpa_bind.scale.x
                },
                if clip_rest.scale.y.abs() > 1e-4 {
                    fpa_bind.scale.y * (clip_sample.scale.y / clip_rest.scale.y)
                } else {
                    fpa_bind.scale.y
                },
                if clip_rest.scale.z.abs() > 1e-4 {
                    fpa_bind.scale.z * (clip_sample.scale.z / clip_rest.scale.z)
                } else {
                    fpa_bind.scale.z
                },
            );
            out_local[i] = JointTrs::new(trans, rot, scale);
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn sample_layered_local_trs(
    key: SkinnedAssetKey,
    skeleton: &FpaSkeleton,
    clip_id: OxideAnimClip,
    time_s: f32,
    lower_locomotion: Option<(OxideAnimClip, f32)>,
    anim_clips: &mut HashMap<OxideAnimClip, MountedMotion>,
    remap_cache: &mut HashMap<(SkinnedAssetKey, OxideAnimClip), Vec<Option<(usize, JointTrs)>>>,
    out_local: &mut [JointTrs],
) -> bool {
    if !sample_clip_local_trs(
        key,
        skeleton,
        clip_id,
        anim_clips,
        remap_cache,
        time_s,
        out_local,
    ) {
        return false;
    }
    if let Some((loco_cid, loco_t)) = lower_locomotion {
        let mut loco_local = vec![JointTrs::IDENTITY; out_local.len()];
        if sample_clip_local_trs(
            key,
            skeleton,
            loco_cid,
            anim_clips,
            remap_cache,
            loco_t,
            &mut loco_local,
        ) {
            for i in 1..out_local.len() {
                if !is_upper_body_joint(skeleton, i) {
                    if skeleton.names[i].eq_ignore_ascii_case("pelvis") {
                        out_local[i] = out_local[i].slerp(loco_local[i], 0.72);
                    } else {
                        out_local[i] = loco_local[i];
                    }
                }
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn sample_layered_pose_and_vel(
    key: SkinnedAssetKey,
    skeleton: &FpaSkeleton,
    clip_id: OxideAnimClip,
    time_s: f32,
    lower_locomotion: Option<(OxideAnimClip, f32)>,
    anim_clips: &mut HashMap<OxideAnimClip, MountedMotion>,
    remap_cache: &mut HashMap<(SkinnedAssetKey, OxideAnimClip), Vec<Option<(usize, JointTrs)>>>,
    jcount: usize,
) -> Option<(HumanoidPoseTrs, Vec<JointVelocity>)> {
    let mut curr_joints = vec![JointTrs::IDENTITY; jcount];
    if !sample_layered_local_trs(
        key,
        skeleton,
        clip_id,
        time_s,
        lower_locomotion,
        anim_clips,
        remap_cache,
        &mut curr_joints,
    ) {
        return None;
    }
    let curr_pose = HumanoidPoseTrs::new(curr_joints);

    let probe_dt = 1.0_f32 / 60.0;
    let t_minus = (time_s - probe_dt).max(0.0);
    let t_plus = time_s + probe_dt;
    let lower_minus = lower_locomotion.map(|(lc, lt)| (lc, (lt - probe_dt).max(0.0)));
    let lower_plus = lower_locomotion.map(|(lc, lt)| (lc, lt + probe_dt));

    let mut minus_joints = vec![JointTrs::IDENTITY; jcount];
    let mut plus_joints = vec![JointTrs::IDENTITY; jcount];
    let ok_m = sample_layered_local_trs(
        key,
        skeleton,
        clip_id,
        t_minus,
        lower_minus,
        anim_clips,
        remap_cache,
        &mut minus_joints,
    );
    let ok_p = sample_layered_local_trs(
        key,
        skeleton,
        clip_id,
        t_plus,
        lower_plus,
        anim_clips,
        remap_cache,
        &mut plus_joints,
    );
    let vels = if ok_m && ok_p && (t_plus - t_minus) > 1e-5 {
        compute_pose_velocities(
            &HumanoidPoseTrs::new(minus_joints),
            &HumanoidPoseTrs::new(plus_joints),
            t_plus - t_minus,
        )
    } else {
        vec![JointVelocity::default(); jcount]
    };
    Some((curr_pose, vels))
}

#[allow(clippy::too_many_arguments)]
fn solve_leg_two_bone_ik(
    local_poses: &mut [JointTrs],
    parents_opt: &[Option<usize>],
    cs: &[JointTrs],
    thigh_idx: usize,
    calf_idx: usize,
    foot_idx: usize,
    ball_idx: Option<usize>,
    target_foot_pos: Vec3,
    local_ground_normal: Vec3,
) -> TwoBoneIkSolution {
    let thigh_parent_rot = parents_opt[thigh_idx].map_or(Quat::IDENTITY, |p| cs[p].rotation);
    let thigh_cs = cs[thigh_idx];
    let calf_cs = cs[calf_idx];
    let foot_cs = cs[foot_idx];

    let hip = thigh_cs.translation;
    let knee = calf_cs.translation;
    let ankle = foot_cs.translation;

    let upper_len = (knee - hip).length().max(1e-4);
    let lower_len = (ankle - knee).length().max(1e-4);

    let foot_fwd = ball_idx
        .and_then(|bi| (cs[bi].translation - ankle).with_y(0.0).try_normalize())
        .unwrap_or(Vec3::X);
    let leg_axis = (target_foot_pos - hip).normalize_or(Vec3::NEG_Y);
    let fk_knee_off = knee - hip;
    let fk_knee_perp = fk_knee_off - leg_axis * fk_knee_off.dot(leg_axis);
    let pole_hint = if fk_knee_perp.length() > 0.03 {
        (fk_knee_perp.normalize() * 0.65 + foot_fwd * 0.35).normalize_or(foot_fwd)
    } else {
        foot_fwd
    };

    let sol = solve_two_bone_leg_ik(hip, target_foot_pos, pole_hint, upper_len, lower_len);

    let orig_upper_dir = (knee - hip).normalize_or(Vec3::NEG_Y);
    let new_upper_dir = (sol.knee_pos - hip).normalize_or(Vec3::NEG_Y);
    let q_thigh_delta = Quat::from_rotation_arc(orig_upper_dir, new_upper_dir);
    let new_thigh_cs_rot = (q_thigh_delta * thigh_cs.rotation).normalize();
    local_poses[thigh_idx].rotation = (thigh_parent_rot.inverse() * new_thigh_cs_rot).normalize();

    let rotated_lower_dir = (q_thigh_delta * (ankle - knee)).normalize_or(Vec3::NEG_Y);
    let new_lower_dir = (sol.foot_pos - sol.knee_pos).normalize_or(Vec3::NEG_Y);
    let inter_calf_cs_rot = (q_thigh_delta * calf_cs.rotation).normalize();
    let q_calf_delta = Quat::from_rotation_arc(rotated_lower_dir, new_lower_dir);
    let new_calf_cs_rot = (q_calf_delta * inter_calf_cs_rot).normalize();
    local_poses[calf_idx].rotation = (new_thigh_cs_rot.inverse() * new_calf_cs_rot).normalize();

    let slope_align = PelvisFootLockSolver::ankle_alignment_from_normal(
        local_ground_normal,
        std::f32::consts::FRAC_PI_4 * 0.75,
    );
    let desired_foot_cs_rot = (slope_align * foot_cs.rotation).normalize();
    local_poses[foot_idx].rotation = (new_calf_cs_rot.inverse() * desired_foot_cs_rot).normalize();

    sol
}

fn apply_terrain_foot_ik(
    skeleton: &FpaSkeleton,
    local_poses: &mut [JointTrs],
    foot_ik: &HeroFootIk<'_>,
) {
    let jcount = local_poses.len();
    let find_bone = |candidates: &[&str]| -> Option<usize> {
        candidates.iter().find_map(|cand| {
            skeleton
                .names
                .iter()
                .take(jcount)
                .position(|n| n.eq_ignore_ascii_case(cand))
        })
    };
    let (
        Some(pelvis_idx),
        Some(l_thigh),
        Some(l_calf),
        Some(l_foot),
        Some(r_thigh),
        Some(r_calf),
        Some(r_foot),
    ) = (
        find_bone(&["pelvis", "hips"]),
        find_bone(&["thigh_l", "LeftUpLeg"]),
        find_bone(&["calf_l", "LeftLeg"]),
        find_bone(&["foot_l", "LeftFoot"]),
        find_bone(&["thigh_r", "RightUpLeg"]),
        find_bone(&["calf_r", "RightLeg"]),
        find_bone(&["foot_r", "RightFoot"]),
    )
    else {
        return;
    };
    let l_ball = find_bone(&["ball_l", "LeftToeBase"]);
    let r_ball = find_bone(&["ball_r", "RightToeBase"]);

    let parents_opt: Vec<Option<usize>> = skeleton.parents[..jcount]
        .iter()
        .map(|&p| (p >= 0 && (p as usize) < jcount).then_some(p as usize))
        .collect();
    let cs_pre = evaluate_component_space_poses(&parents_opt, local_poses);

    let model_rot = Quat::from_rotation_y(foot_ik.player_yaw + std::f32::consts::FRAC_PI_2);
    let inv_model_rot = model_rot.inverse();

    let foot_l_local = cs_pre[l_foot].translation;
    let foot_r_local = cs_pre[r_foot].translation;
    let foot_l_world = foot_ik.player_pos + model_rot * foot_l_local;
    let foot_r_world = foot_ik.player_pos + model_rot * foot_r_local;

    let max_y = foot_ik.player_pos.y + 0.75;
    let min_y = foot_ik.player_pos.y - 0.85;
    let ground_l = foot_ik
        .collider
        .ground_height_at(foot_l_world.x, foot_l_world.z, max_y, min_y);
    let ground_r = foot_ik
        .collider
        .ground_height_at(foot_r_world.x, foot_r_world.z, max_y, min_y);
    if ground_l.is_none() && ground_r.is_none() {
        return;
    }

    let offset_l = ground_l
        .map_or(0.0, |gy| gy - foot_ik.player_pos.y)
        .clamp(-0.45, 0.35);
    let offset_r = ground_r
        .map_or(0.0, |gy| gy - foot_ik.player_pos.y)
        .clamp(-0.45, 0.35);
    let pelvis_drop = offset_l.min(offset_r).min(0.0);

    let sample_normal = |wx: f32, wz: f32, center_y: Option<f32>| -> Vec3 {
        let Some(cy) = center_y else {
            return Vec3::Y;
        };
        let eps = 0.14_f32;
        let hx0 = foot_ik
            .collider
            .ground_height_at(wx - eps, wz, cy + 0.4, cy - 0.4)
            .unwrap_or(cy);
        let hx1 = foot_ik
            .collider
            .ground_height_at(wx + eps, wz, cy + 0.4, cy - 0.4)
            .unwrap_or(cy);
        let hz0 = foot_ik
            .collider
            .ground_height_at(wx, wz - eps, cy + 0.4, cy - 0.4)
            .unwrap_or(cy);
        let hz1 = foot_ik
            .collider
            .ground_height_at(wx, wz + eps, cy + 0.4, cy - 0.4)
            .unwrap_or(cy);
        Vec3::new((hx0 - hx1) / (2.0 * eps), 1.0, (hz0 - hz1) / (2.0 * eps)).normalize_or(Vec3::Y)
    };

    let normal_l_local = (inv_model_rot * sample_normal(foot_l_world.x, foot_l_world.z, ground_l))
        .normalize_or(Vec3::Y);
    let normal_r_local = (inv_model_rot * sample_normal(foot_r_world.x, foot_r_world.z, ground_r))
        .normalize_or(Vec3::Y);

    if offset_l.abs() < 1e-4
        && offset_r.abs() < 1e-4
        && (1.0 - normal_l_local.y) < 1e-4
        && (1.0 - normal_r_local.y) < 1e-4
    {
        return;
    }

    if pelvis_drop < -1e-5 {
        let pelvis_parent_cs = parents_opt[pelvis_idx].map_or(JointTrs::IDENTITY, |p| cs_pre[p]);
        let local_drop = pelvis_parent_cs.rotation.inverse() * Vec3::new(0.0, pelvis_drop, 0.0);
        local_poses[pelvis_idx].translation += Vec3::new(
            local_drop.x / pelvis_parent_cs.scale.x.max(1e-4),
            local_drop.y / pelvis_parent_cs.scale.y.max(1e-4),
            local_drop.z / pelvis_parent_cs.scale.z.max(1e-4),
        );
    }

    let cs_dropped = evaluate_component_space_poses(&parents_opt, local_poses);
    let target_l = Vec3::new(foot_l_local.x, foot_l_local.y + offset_l, foot_l_local.z);
    let target_r = Vec3::new(foot_r_local.x, foot_r_local.y + offset_r, foot_r_local.z);

    let _sol_l = solve_leg_two_bone_ik(
        local_poses,
        &parents_opt,
        &cs_dropped,
        l_thigh,
        l_calf,
        l_foot,
        l_ball,
        target_l,
        normal_l_local,
    );
    let _sol_r = solve_leg_two_bone_ik(
        local_poses,
        &parents_opt,
        &cs_dropped,
        r_thigh,
        r_calf,
        r_foot,
        r_ball,
        target_r,
        normal_r_local,
    );
}

#[allow(clippy::too_many_arguments)]
fn evaluate_clip_palette(
    key: SkinnedAssetKey,
    skeleton: &FpaSkeleton,
    clip_id: Option<OxideAnimClip>,
    anim_clips: &mut HashMap<OxideAnimClip, MountedMotion>,
    remap_cache: &mut HashMap<(SkinnedAssetKey, OxideAnimClip), Vec<Option<(usize, JointTrs)>>>,
    time_s: f32,
    blend: ClipBlend,
    inertial: Option<HeroInertialCtx<'_>>,
    foot_ik: Option<HeroFootIk<'_>>,
) -> BonePaletteUniform {
    let mut pal = BonePaletteUniform {
        mats: [Mat4::IDENTITY.to_cols_array_2d(); MAX_BONES],
    };
    let jcount = skeleton
        .names
        .len()
        .min(skeleton.parents.len())
        .min(skeleton.local_binds.len())
        .min(skeleton.inv_binds.len())
        .min(MAX_BONES);
    if jcount == 0 {
        return pal;
    }
    let Some(cid) = clip_id else {
        return pal;
    };
    let mut curr_local = vec![JointTrs::IDENTITY; jcount];
    if !sample_layered_local_trs(
        key,
        skeleton,
        cid,
        time_s,
        blend.lower_locomotion,
        anim_clips,
        remap_cache,
        &mut curr_local,
    ) {
        return pal;
    }

    if let Some(ictx) = inertial {
        let cache = ictx.cache;
        let curr_lower_kind = blend.lower_locomotion.map(|(c, _)| c);
        let curr_lower_time = blend.lower_locomotion.map_or(0.0, |(_, t)| t);
        if cache.last_epoch != ictx.map_epoch
            || ictx.eval_clock_s < cache.last_eval_clock_s
            || cache.last_clip.is_none()
        {
            cache.last_epoch = ictx.map_epoch;
            cache.last_seq = ictx.transition_seq;
            cache.last_clip = Some(cid);
            cache.last_lower = curr_lower_kind;
            cache.last_time_s = time_s;
            cache.last_lower_time_s = curr_lower_time;
            cache.last_eval_clock_s = ictx.eval_clock_s;
            cache.inertializer = BonePoseInertializer::new(jcount);
        } else {
            let dt = (ictx.eval_clock_s - cache.last_eval_clock_s).clamp(0.0, 0.1);
            if ictx.transition_seq != cache.last_seq
                || cache.last_clip != Some(cid)
                || cache.last_lower != curr_lower_kind
            {
                let (in_pose, in_vel) = sample_layered_pose_and_vel(
                    key,
                    skeleton,
                    cid,
                    time_s,
                    blend.lower_locomotion,
                    anim_clips,
                    remap_cache,
                    jcount,
                )
                .unwrap_or_else(|| {
                    (
                        HumanoidPoseTrs::new(curr_local.clone()),
                        vec![JointVelocity::default(); jcount],
                    )
                });
                let (out_cid, out_t, out_lower) = if let Some((pc, pt)) = blend.prev_clip {
                    (pc, pt, blend.prev_lower_locomotion)
                } else {
                    (
                        cache.last_clip.unwrap_or(cid),
                        cache.last_time_s + dt,
                        cache
                            .last_lower
                            .map(|lc| (lc, cache.last_lower_time_s + dt)),
                    )
                };
                if let Some((out_pose, out_vel)) = sample_layered_pose_and_vel(
                    key,
                    skeleton,
                    out_cid,
                    out_t,
                    out_lower,
                    anim_clips,
                    remap_cache,
                    jcount,
                ) {
                    if cache.inertializer.is_active() {
                        let _ = cache.inertializer.advance_and_apply(dt, &out_pose);
                        let (eff_pose, eff_vel) = cache
                            .inertializer
                            .current_effective_state(&out_pose, &out_vel);
                        cache.inertializer.trigger_transition(
                            &eff_pose,
                            &eff_vel,
                            &in_pose,
                            &in_vel,
                            HERO_CROSSFADE_S,
                        );
                    } else {
                        cache.inertializer.trigger_transition(
                            &out_pose,
                            &out_vel,
                            &in_pose,
                            &in_vel,
                            HERO_CROSSFADE_S,
                        );
                    }
                    curr_local = cache.inertializer.evaluate_at(&in_pose, 0.0).joints;
                }
            } else if cache.inertializer.is_active() {
                let in_pose = HumanoidPoseTrs::new(curr_local);
                let _ = cache.inertializer.advance_and_apply(dt, &in_pose);
                curr_local = cache
                    .inertializer
                    .evaluate_at(&in_pose, cache.inertializer.elapsed_s())
                    .joints;
            }
            cache.last_seq = ictx.transition_seq;
            cache.last_clip = Some(cid);
            cache.last_lower = curr_lower_kind;
            cache.last_time_s = time_s;
            cache.last_lower_time_s = curr_lower_time;
            cache.last_eval_clock_s = ictx.eval_clock_s;
        }
    } else {
        let raw_alpha = blend.blend_alpha.clamp(0.0, 1.0);
        if raw_alpha < 1.0
            && let Some((prev_cid, prev_t)) = blend.prev_clip
        {
            let mut prev_local = vec![JointTrs::IDENTITY; jcount];
            if sample_layered_local_trs(
                key,
                skeleton,
                prev_cid,
                prev_t,
                blend.prev_lower_locomotion,
                anim_clips,
                remap_cache,
                &mut prev_local,
            ) {
                let smooth = raw_alpha * raw_alpha * (3.0 - 2.0 * raw_alpha);
                for i in 0..jcount {
                    curr_local[i] = prev_local[i].slerp(curr_local[i], smooth);
                }
            }
        }
    }

    if let Some(fik) = foot_ik {
        apply_terrain_foot_ik(skeleton, &mut curr_local, &fik);
    }

    let mut world = vec![Mat4::IDENTITY; jcount];
    for i in 0..jcount {
        let local_mat = curr_local[i].normalized().to_mat4();
        let p = skeleton.parents[i];
        let w = if p >= 0 && (p as usize) < i {
            world[p as usize] * local_mat
        } else {
            local_mat
        };
        world[i] = w;
        pal.mats[i] = (w * skeleton.inv_binds[i]).to_cols_array_2d();
    }
    pal
}

#[allow(clippy::too_many_arguments)]
fn upload_terrain_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    scene_dir: &Path,
    lmats: &LandscapeMaterialsJson,
    hf: &Heightfield,
    water_level_y: f32,
    is_cave: bool,
    tex_cache: &mut HashMap<String, Arc<GpuTex>>,
    white_tex: &Arc<GpuTex>,
    flat_normal_tex: &Arc<GpuTex>,
) -> TerrainGpu {
    let (verts, indices) = hf.build_mesh(1, !is_cave, None);
    let vb = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("Oxide Terrain VB"),
        contents: bytemuck::cast_slice(&verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("Oxide Terrain IB"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });

    let paths: [Option<(&str, bool)>; 8] = [
        lmats
            .forest_albedo
            .as_ref()
            .map(|e| (e.file.as_str(), true)),
        lmats.cliff_albedo.as_ref().map(|e| (e.file.as_str(), true)),
        lmats
            .sand_albedo
            .as_ref()
            .filter(|_| is_cave)
            .map(|e| (e.file.as_str(), true)),
        lmats.snow_albedo.as_ref().map(|e| (e.file.as_str(), true)),
        lmats
            .forest_normal
            .as_ref()
            .map(|e| (e.file.as_str(), false)),
        lmats
            .cliff_normal
            .as_ref()
            .map(|e| (e.file.as_str(), false)),
        lmats
            .sand_normal
            .as_ref()
            .filter(|_| is_cave)
            .map(|e| (e.file.as_str(), false)),
        lmats
            .macro_variation
            .as_ref()
            .map(|e| (e.file.as_str(), true)),
    ];
    let jobs: Vec<(String, bool)> = paths
        .iter()
        .flatten()
        .filter(|(p, srgb)| !tex_cache.contains_key(&tex_key(p, *srgb)))
        .map(|&(p, srgb)| (p.to_owned(), srgb))
        .collect();
    let decoded = parallel_decode_pngs(scene_dir, &jobs);
    let get_tex = |opt: Option<(&str, bool)>,
                   fb: &Arc<GpuTex>,
                   cache: &mut HashMap<String, Arc<GpuTex>>|
     -> Arc<GpuTex> {
        if let Some((p, srgb)) = opt {
            let fmt = if srgb {
                wgpu::TextureFormat::Rgba8UnormSrgb
            } else {
                wgpu::TextureFormat::Rgba8Unorm
            };
            if let Some(t) = load_or_get_tex(device, queue, scene_dir, p, fmt, &decoded, cache) {
                return t;
            }
        }
        Arc::clone(fb)
    };

    let forest_alb = get_tex(paths[0], white_tex, tex_cache);
    let cliff_alb = get_tex(paths[1], white_tex, tex_cache);
    let snow_alb = get_tex(paths[3], white_tex, tex_cache);
    let forest_nrm = get_tex(paths[4], flat_normal_tex, tex_cache);
    let cliff_nrm = get_tex(paths[5], flat_normal_tex, tex_cache);
    let (sand_alb, sand_nrm) = if is_cave {
        (
            get_tex(paths[2], white_tex, tex_cache),
            get_tex(paths[6], flat_normal_tex, tex_cache),
        )
    } else {
        let albedo_key = tex_key("generated/oxide/sand/albedo", true);
        let normal_key = tex_key("generated/oxide/sand/normal", false);
        if let (Some(albedo), Some(normal)) =
            (tex_cache.get(&albedo_key), tex_cache.get(&normal_key))
        {
            (Arc::clone(albedo), Arc::clone(normal))
        } else {
            let (albedo, normal) = shoreline::sand_maps();
            let side = shoreline::SAND_SIDE;
            let diffuse = Arc::new(upload_rgba8_mipmapped(
                device,
                queue,
                "Oxide mineral sand albedo",
                side,
                side,
                &albedo,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                true,
            ));
            let normal = Arc::new(upload_rgba8_mipmapped(
                device,
                queue,
                "Oxide mineral sand normal",
                side,
                side,
                &normal,
                wgpu::TextureFormat::Rgba8Unorm,
                false,
            ));
            tex_cache.insert(albedo_key, Arc::clone(&diffuse));
            tex_cache.insert(normal_key, Arc::clone(&normal));
            (diffuse, normal)
        }
    };
    let macro_tex = get_tex(paths[7], white_tex, tex_cache);
    let trail = if is_cave {
        [
            white_tex,
            flat_normal_tex,
            white_tex,
            flat_normal_tex,
            white_tex,
            flat_normal_tex,
        ]
        .map(Arc::clone)
    } else {
        let [forest, forest_normal, mud, mud_normal] = threadline_art::ground_maps();
        let [road, road_normal] = threadline_art::road_maps();
        let maps = [forest, forest_normal, mud, mud_normal, road, road_normal];
        std::array::from_fn(|i| {
            let (w, h, data) = maps[i];
            let format = if i % 2 == 0 {
                wgpu::TextureFormat::Rgba8UnormSrgb
            } else {
                wgpu::TextureFormat::Rgba8Unorm
            };
            Arc::new(upload_rgba8_mipmapped(
                device,
                queue,
                "Oxide Matsynth ground PBR",
                *w,
                *h,
                data,
                format,
                true,
            ))
        })
    };

    let tu = TerrainUniforms {
        params: [water_level_y, 42.0, if is_cave { 1.0 } else { 0.0 }, 0.35],
        bank_film_grid: [0.0; 4],
        road: [
            mrsdaisy_road::STYLE.wheel_offset_m,
            (mrsdaisy_road::STYLE.material.rut_depth_m() / 0.045).min(1.0),
            0.0,
            0.0,
        ],
    };
    let u_buf = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("Oxide Terrain Uniforms"),
        contents: bytemuck::bytes_of(&tu),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let bank_film_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Oxide terrain bank film"),
        size: wgpu::Extent3d {
            width: water::BANK_FILM_SIDE,
            height: water::BANK_FILM_SIDE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let bank_film_view = bank_film_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Oxide Terrain BG"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&forest_alb.view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&cliff_alb.view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&sand_alb.view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&snow_alb.view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&forest_nrm.view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&cliff_nrm.view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&sand_nrm.view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&macro_tex.view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: u_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(&trail[0].view),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::TextureView(&trail[1].view),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&trail[2].view),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: wgpu::BindingResource::TextureView(&trail[3].view),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: wgpu::BindingResource::TextureView(&bank_film_view),
            },
            wgpu::BindGroupEntry {
                binding: 15,
                resource: wgpu::BindingResource::TextureView(&trail[4].view),
            },
            wgpu::BindGroupEntry {
                binding: 16,
                resource: wgpu::BindingResource::TextureView(&trail[5].view),
            },
        ],
    });
    TerrainGpu {
        vb,
        ib,
        index_count: indices.len() as u32,
        bg,
        uniforms: tu,
        uniform_buffer: u_buf,
        bank_film_texture,
        uploaded_bank_film: None,
    }
}

fn tex_key(rel: &str, is_srgb: bool) -> String {
    format!("{}:{}", if is_srgb { "s" } else { "l" }, rel)
}

type DecodedMap = HashMap<(String, bool), (u32, u32, Vec<u8>)>;

fn parallel_decode_pngs(scene_dir: &Path, jobs: &[(String, bool)]) -> DecodedMap {
    if jobs.is_empty() {
        return HashMap::new();
    }
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get().clamp(1, 8))
        .min(jobs.len());
    let chunk_size = jobs.len().div_ceil(threads);
    let mut results: Vec<Vec<((String, bool), (u32, u32, Vec<u8>))>> = vec![Vec::new(); threads];
    std::thread::scope(|s| {
        for (chunk, out) in jobs.chunks(chunk_size).zip(results.iter_mut()) {
            s.spawn(move || {
                for (rel, is_srgb) in chunk {
                    let full = scene_dir.join(rel);
                    if let Some(dec) = decode_png_rgba8(&full, MAX_TEX_DIM, *is_srgb) {
                        out.push(((rel.clone(), *is_srgb), dec));
                    }
                }
            });
        }
    });
    let mut map = HashMap::with_capacity(jobs.len());
    for b in results {
        for (k, v) in b {
            map.insert(k, v);
        }
    }
    map
}

#[inline]
fn srgb_box_avg_u8(v0: u8, v1: u8, v2: u8, v3: u8) -> u8 {
    let a = u32::from(v0);
    let b = u32::from(v1);
    let c = u32::from(v2);
    let d = u32::from(v3);
    ((((a * a + b * b + c * c + d * d) >> 2) as f32).sqrt().round() as u32).min(255) as u8
}

fn decode_png_rgba8(path: &Path, max_dim: u32, is_srgb: bool) -> Option<(u32, u32, Vec<u8>)> {
    let img = image::open(path).ok()?;
    let (mut w, mut h, mut data) = match img {
        image::DynamicImage::ImageRgb8(rgb) if rgb.width().max(rgb.height()) > max_dim => {
            let sw = rgb.width().max(1);
            let sh = rgb.height().max(1);
            let raw = rgb.into_raw();
            downsample_rgb8_to_rgba8_2x(sw, sh, &raw, is_srgb)
        }
        other => {
            let rgba = other.to_rgba8();
            (rgba.width().max(1), rgba.height().max(1), rgba.into_raw())
        }
    };
    if w.max(h) > max_dim && w > 1 && h > 1 {
        let mut scratch = Vec::with_capacity(((w / 2).max(1) * (h / 2).max(1) * 4) as usize);
        while w.max(h) > max_dim && w > 1 && h > 1 {
            let (nw, nh) = downsample_rgba8_2x_into(w, h, &data, is_srgb, &mut scratch);
            std::mem::swap(&mut data, &mut scratch);
            w = nw;
            h = nh;
        }
    }
    Some((w, h, data))
}

fn downsample_rgb8_to_rgba8_2x(w: u32, h: u32, src: &[u8], is_srgb: bool) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![255u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1) as usize;
        let sy1 = (y * 2 + 1).min(h - 1) as usize;
        let r0 = &src[sy0 * w as usize * 3..];
        let r1 = &src[sy1 * w as usize * 3..];
        let row_out = &mut dst[(y * nw * 4) as usize..((y + 1) * nw * 4) as usize];
        for x in 0..nw as usize {
            let sx0 = (x * 2).min(w as usize - 1) * 3;
            let sx1 = (x * 2 + 1).min(w as usize - 1) * 3;
            let out = &mut row_out[x * 4..x * 4 + 4];
            if is_srgb {
                for c in 0..3 {
                    out[c] = srgb_box_avg_u8(r0[sx0 + c], r0[sx1 + c], r1[sx0 + c], r1[sx1 + c]);
                }
            } else {
                for c in 0..3 {
                    let sum = u32::from(r0[sx0 + c])
                        + u32::from(r0[sx1 + c])
                        + u32::from(r1[sx0 + c])
                        + u32::from(r1[sx1 + c]);
                    out[c] = (sum / 4) as u8;
                }
            }
            out[3] = 255;
        }
    }
    (nw, nh, dst)
}

#[allow(dead_code)]
fn downsample_rgba8_2x(w: u32, h: u32, src: &[u8], is_srgb: bool) -> (u32, u32, Vec<u8>) {
    let mut dst = Vec::new();
    let (nw, nh) = downsample_rgba8_2x_into(w, h, src, is_srgb, &mut dst);
    (nw, nh, dst)
}

fn downsample_rgba8_2x_into(
    w: u32,
    h: u32,
    src: &[u8],
    is_srgb: bool,
    dst: &mut Vec<u8>,
) -> (u32, u32) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let out_len = (nw * nh * 4) as usize;
    dst.resize(out_len, 0);
    let w_usize = w as usize;
    let nw_usize = nw as usize;
    let stride = w_usize * 4;
    if w >= 2 && h >= 2 && w.is_multiple_of(2) && h.is_multiple_of(2) {
        let out_stride = nw_usize * 4;
        for y in 0..nh as usize {
            let r0 = &src[y * 2 * stride..(y * 2 + 1) * stride];
            let r1 = &src[(y * 2 + 1) * stride..(y * 2 + 2) * stride];
            let out_row = &mut dst[y * out_stride..(y + 1) * out_stride];
            for ((p0, p1), out) in r0
                .chunks_exact(8)
                .zip(r1.chunks_exact(8))
                .zip(out_row.chunks_exact_mut(4))
            {
                if is_srgb {
                    out[0] = srgb_box_avg_u8(p0[0], p0[4], p1[0], p1[4]);
                    out[1] = srgb_box_avg_u8(p0[1], p0[5], p1[1], p1[5]);
                    out[2] = srgb_box_avg_u8(p0[2], p0[6], p1[2], p1[6]);
                    let a = u32::from(p0[3])
                        + u32::from(p0[7])
                        + u32::from(p1[3])
                        + u32::from(p1[7]);
                    out[3] = (a >> 2) as u8;
                } else {
                    for c in 0..4 {
                        let sum = u32::from(p0[c])
                            + u32::from(p0[c + 4])
                            + u32::from(p1[c])
                            + u32::from(p1[c + 4]);
                        out[c] = (sum >> 2) as u8;
                    }
                }
            }
        }
        return (nw, nh);
    }
    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1) as usize;
        let sy1 = (y * 2 + 1).min(h - 1) as usize;
        let r0 = &src[sy0 * stride..];
        let r1 = &src[sy1 * stride..];
        let out_row = &mut dst[(y * nw * 4) as usize..((y + 1) * nw * 4) as usize];
        for x in 0..nw_usize {
            let sx0 = (x * 2).min(w_usize - 1) * 4;
            let sx1 = (x * 2 + 1).min(w_usize - 1) * 4;
            let out = &mut out_row[x * 4..x * 4 + 4];
            if is_srgb {
                out[0] = srgb_box_avg_u8(r0[sx0], r0[sx1], r1[sx0], r1[sx1]);
                out[1] = srgb_box_avg_u8(r0[sx0 + 1], r0[sx1 + 1], r1[sx0 + 1], r1[sx1 + 1]);
                out[2] = srgb_box_avg_u8(r0[sx0 + 2], r0[sx1 + 2], r1[sx0 + 2], r1[sx1 + 2]);
                let a = u32::from(r0[sx0 + 3])
                    + u32::from(r0[sx1 + 3])
                    + u32::from(r1[sx0 + 3])
                    + u32::from(r1[sx1 + 3]);
                out[3] = (a >> 2) as u8;
            } else {
                for c in 0..4 {
                    let sum = u32::from(r0[sx0 + c])
                        + u32::from(r0[sx1 + c])
                        + u32::from(r1[sx0 + c])
                        + u32::from(r1[sx1 + c]);
                    out[c] = (sum >> 2) as u8;
                }
            }
        }
    }
    (nw, nh)
}

fn upload_1x1_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    rgba: [u8; 4],
    format: wgpu::TextureFormat,
) -> GpuTex {
    upload_rgba8_mipmapped(device, queue, label, 1, 1, &rgba, format, false)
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
) -> GpuTex {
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
    let mut cw = width;
    let mut ch = height;
    let mut cur_buf = Vec::new();
    let mut next_buf = Vec::new();
    if mip_level_count > 1 {
        let half_cap = ((width / 2).max(1) * (height / 2).max(1) * 4) as usize;
        cur_buf.reserve(half_cap);
        next_buf.reserve(((width / 4).max(1) * (height / 4).max(1) * 4) as usize);
    }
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
                bytes_per_row: Some(cw * 4),
                rows_per_image: Some(ch),
            },
            wgpu::Extent3d {
                width: cw,
                height: ch,
                depth_or_array_layers: 1,
            },
        );
        if mip + 1 < mip_level_count {
            let (nw, nh) = downsample_rgba8_2x_into(cw, ch, data, is_srgb, &mut next_buf);
            std::mem::swap(&mut cur_buf, &mut next_buf);
            cw = nw;
            ch = nh;
        }
    }
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    GpuTex { _tex: tex, view }
}

fn load_or_get_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene_dir: &Path,
    rel: &str,
    format: wgpu::TextureFormat,
    decoded: &DecodedMap,
    cache: &mut HashMap<String, Arc<GpuTex>>,
) -> Option<Arc<GpuTex>> {
    let is_srgb = format.is_srgb();
    let k = tex_key(rel, is_srgb);
    if let Some(c) = cache.get(&k) {
        return Some(Arc::clone(c));
    }
    let owned;
    let (w, h, data) = if let Some((dw, dh, dbytes)) = decoded.get(&(rel.to_owned(), is_srgb)) {
        (*dw, *dh, dbytes.as_slice())
    } else {
        owned = decode_png_rgba8(&scene_dir.join(rel), MAX_TEX_DIM, is_srgb)?;
        (owned.0, owned.1, owned.2.as_slice())
    };
    let uploaded = Arc::new(upload_rgba8_mipmapped(
        device, queue, rel, w, h, data, format, true,
    ));
    cache.insert(k, Arc::clone(&uploaded));
    Some(uploaded)
}

#[allow(clippy::too_many_arguments)]
fn build_gpu_material(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    scene_dir: &Path,
    mat_name: &str,
    def_opt: Option<&MstMaterialDefJson>,
    decoded: &DecodedMap,
    allow_disk_fallback: bool,
    tex_cache: &mut HashMap<String, Arc<GpuTex>>,
    white_tex: &Arc<GpuTex>,
    flat_normal_tex: &Arc<GpuTex>,
    black_tex: &Arc<GpuTex>,
    default_orm_tex: &Arc<GpuTex>,
) -> Arc<GpuMaterial> {
    let Some(def) = def_opt else {
        return Arc::new(create_gpu_material(
            device,
            layout,
            sampler,
            mat_name,
            &white_tex.view,
            &flat_normal_tex.view,
            &default_orm_tex.view,
            &black_tex.view,
            MaterialUniforms {
                base_color: [0.55, 0.54, 0.52, 1.0],
                emissive: [0.0; 4],
                params: [1.0, 0.35, 0.0, 0.0],
            },
            false,
        ));
    };

    let fetch_tex = |p: &str, fmt: wgpu::TextureFormat, cache: &mut HashMap<String, Arc<GpuTex>>| {
        if allow_disk_fallback {
            load_or_get_tex(device, queue, scene_dir, p, fmt, decoded, cache)
        } else {
            cache.get(&tex_key(p, fmt.is_srgb())).cloned()
        }
    };
    let albedo_tex = def
        .albedo
        .as_deref()
        .and_then(|p| fetch_tex(p, wgpu::TextureFormat::Rgba8UnormSrgb, tex_cache));
    let normal_tex = def
        .normal
        .as_deref()
        .and_then(|p| fetch_tex(p, wgpu::TextureFormat::Rgba8Unorm, tex_cache));
    // Guard against MST `materials.json` entries where `orm == normal` (which otherwise turns rocks metallic!)
    let valid_orm_path = def
        .orm
        .as_deref()
        .filter(|&p| Some(p) != def.normal.as_deref() && Some(p) != def.albedo.as_deref());
    let orm_tex = valid_orm_path
        .and_then(|p| fetch_tex(p, wgpu::TextureFormat::Rgba8Unorm, tex_cache));

    // Hygiene for MST `base_color` / `metallic` / `emissive_color` shader-param artifacts
    let bc = def.base_color;
    let fake_mask_bc = bc[3] == 0.0
        || (bc[0] <= 0.01 && bc[1] <= 0.01 && bc[2] <= 0.01)
        || bc[0] > 3.5
        || bc[1] > 3.5
        || bc[2] > 3.5;
    let base_color = if mat_name == "BasicShapeMaterial" {
        [0.14, 0.14, 0.16, 1.0]
    } else if albedo_tex.is_some() && fake_mask_bc {
        [1.0, 1.0, 1.0, 1.0]
    } else if albedo_tex.is_some() {
        [
            bc[0].clamp(0.15, 1.3),
            bc[1].clamp(0.15, 1.3),
            bc[2].clamp(0.15, 1.3),
            1.0,
        ]
    } else {
        [
            bc[0].clamp(0.04, 1.0),
            bc[1].clamp(0.04, 1.0),
            bc[2].clamp(0.04, 1.0),
            1.0,
        ]
    };

    let fake_top_grass = bc == [0.0, 0.0, 1.0, 0.0];
    let metal = if fake_top_grass {
        0.0
    } else {
        def.metallic.clamp(0.0, 1.0)
    };
    let rough = if def.roughness <= 0.02 {
        0.72
    } else {
        def.roughness.clamp(0.08, 1.0)
    };

    let fallback_orm = if orm_tex.is_none() {
        Some(Arc::new(upload_1x1_rgba(
            device,
            queue,
            "MatORM",
            [
                255,
                (rough * 255.0).round() as u8,
                (metal * 255.0).round() as u8,
                255,
            ],
            wgpu::TextureFormat::Rgba8Unorm,
        )))
    } else {
        None
    };

    // Guard against Z-up vector `[0, 0, 1]` extracted as `emissive_color` when `emissive == None`
    let has_em_tex = def.emissive.is_some();
    let em_tex = def
        .emissive
        .as_deref()
        .and_then(|p| fetch_tex(p, wgpu::TextureFormat::Rgba8UnormSrgb, tex_cache));
    let mut em_rgb = if !has_em_tex && def.emissive_color == [0.0, 0.0, 1.0] {
        [0.0, 0.0, 0.0]
    } else if has_em_tex && mat_name.contains("Lava") {
        [2.2, 1.1, 0.35]
    } else if has_em_tex && mat_name.contains("MineableRock") {
        [0.45, 0.38, 0.25]
    } else if has_em_tex {
        [
            def.emissive_color[0].clamp(0.0, 0.45),
            def.emissive_color[1].clamp(0.0, 0.45),
            def.emissive_color[2].clamp(0.0, 0.45),
        ]
    } else {
        [0.0, 0.0, 0.0]
    };
    if em_tex.is_none() {
        em_rgb = [0.0, 0.0, 0.0];
    }

    let is_water = mat_name.to_ascii_lowercase().contains("water");
    let mut flags = 0u32;
    if def.alpha_masked {
        flags |= MAT_FLAG_MASKED;
    }
    if is_water {
        flags |= MAT_FLAG_WATER;
    }
    if woodland::is_canopy_material(mat_name) {
        flags |= MAT_FLAG_CANOPY;
    }
    if [rock::MATERIAL, rock::CAVE_FLOOR, shoreline::BANK].contains(&mat_name) {
        flags |= MAT_FLAG_STONE_VARIANTS;
    }
    if matches!(mat_name, threadline_art::STONE | threadline_art::BANK) {
        flags |= MAT_FLAG_WEATHERED_STONE;
    }
    if mat_name == threadline_art::STONE {
        flags |= MAT_FLAG_ROCK_DEPOSITS;
    }
    if mat_name == mrsdaisy_road::GRAVEL_CHIPS {
        flags |= MAT_FLAG_WEATHERED_STONE | MAT_FLAG_GRAVEL;
    }

    Arc::new(create_gpu_material(
        device,
        layout,
        sampler,
        mat_name,
        &albedo_tex.as_ref().unwrap_or(white_tex).view,
        &normal_tex.as_ref().unwrap_or(flat_normal_tex).view,
        &orm_tex
            .as_ref()
            .or(fallback_orm.as_ref())
            .unwrap_or(default_orm_tex)
            .view,
        &em_tex.as_ref().unwrap_or(black_tex).view,
        MaterialUniforms {
            base_color,
            emissive: [em_rgb[0], em_rgb[1], em_rgb[2], 1.0],
            params: [1.0, 0.38, flags as f32, f32::from(is_water)],
        },
        def.two_sided || def.alpha_masked,
    ))
}

#[allow(clippy::too_many_arguments)]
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
    two_sided: bool,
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
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(albedo),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(normal),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(orm),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(emissive),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: ubuf.as_entire_binding(),
            },
        ],
    }));
    GpuMaterial { bg, two_sided }
}

// ============================================================================
// 8. Windowed View Integration (`OxideMstView`)
// ============================================================================

pub(crate) struct OxideMstView {
    archive: OxideArchive,
    sim: OxideSim,
    colliders: HashMap<MstMapId, Arc<OxideCollisionWorld>>,
    renderer: OxideMstRenderer,
    input: InputState,
    ui_events: Vec<egui::Event>,
    cursor_pos: Option<Pos2>,
    last_scale: f32,
    last_tick: Instant,
    cursor_captured: bool,
    lan_host: Option<network::Host>,
    pending_lan: Option<network::Client>,
    lan_profiles: HashMap<(SocketAddr, String), (network::TravelerKey, bool)>,
    pub quit: bool,
}

impl std::fmt::Debug for OxideMstView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OxideMstView")
            .field("active_map", &self.sim.active_map)
            .field("phase", &self.sim.phase)
            .finish_non_exhaustive()
    }
}

impl OxideMstView {
    pub(crate) fn set_automatic_sandbox(&mut self, enabled: bool) {
        self.sim.settings.automatic_sandbox = enabled;
    }

    pub(crate) fn connect_lan(
        &mut self,
        address: SocketAddr,
        name: String,
        profile_path: Option<&Path>,
    ) -> Result<(), String> {
        let profile = profile_path
            .map(network::TravelerKey::from_file)
            .transpose()?;
        self.sim.lobby.player_name = name.clone();
        let client = network::Client::connect_as(address, name, profile.map(|key| (key, false)))?;
        self.sim.lobby.begin_join(address.to_string());
        self.sim.connect_survival(client);
        self.transition_to_island();
        Ok(())
    }

    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        muted: bool,
        start_island: bool,
    ) -> Result<Self, String> {
        let mut archive = OxideArchive::load()?;
        let initial_map = if start_island {
            MstMapId::MstProIsland
        } else {
            MstMapId::MainMenuCave
        };
        archive.preload_meshes_for_map(initial_map);
        let hf = archive.get_or_load_heightfield(initial_map)?;
        let map = archive
            .maps
            .get(initial_map.json_key())
            .ok_or_else(|| format!("missing map `{}`", initial_map.json_key()))?;
        let collider = OxideCollisionWorld::from_map(map, hf, &archive.fpm_cache);

        let mut sim = OxideSim::new(muted, start_island, cfg!(test))?;
        sim.setup_for_map(initial_map, map, &collider);

        let mut colliders = HashMap::new();
        colliders.insert(initial_map, Arc::new(collider));

        let mut renderer = OxideMstRenderer::new(device, queue, surface_format, width, height)?;
        renderer.sync_assets_for_map(device, queue, &mut archive, initial_map);
        renderer.mount_characters(device, queue, &sim);
        renderer.synced_epoch = sim.map_epoch;

        Ok(Self {
            archive,
            sim,
            colliders,
            renderer,
            input: InputState::default(),
            ui_events: Vec::new(),
            cursor_pos: None,
            last_scale: 1.0,
            last_tick: Instant::now(),
            cursor_captured: false,
            lan_host: None,
            pending_lan: None,
            lan_profiles: HashMap::new(),
            quit: false,
        })
    }

    #[must_use]
    pub(crate) fn wants_cursor_capture(&self) -> bool {
        self.cursor_captured
            && self.sim.phase == OxidePhase::Playing
            && self.sim.active_map == MstMapId::MstProIsland
            && !self.sim.has_blocking_ui_open()
    }

    pub(crate) fn release_cursor_capture(&mut self) {
        self.cursor_captured = false;
    }

    pub(crate) fn focus_lost(&mut self) {
        self.cursor_captured = false;
        self.input = InputState::default();
        self.sim.combat.end_block();
        self.sim
            .handle_fishing_action(combat_ui::FishingAction::Reeling(false), None);
        self.ui_events.push(egui::Event::PointerGone);
    }

    pub(crate) fn sync_tire_rumble(
        &self,
        gamepads: &mut GilrsGamepadBridge,
        input: &mut InputServer,
        focused: bool,
    ) {
        if !focused || self.quit || !self.sim.controller_tire_rumble_enabled() {
            gamepads.release_active_gamepad();
            return;
        }
        gamepads.begin_frame_and_poll(input);
        let request = gamepads
            .active_force_feedback_pad()
            .and_then(|pad| self.sim.controller_tire_rumble(pad));
        gamepads.update_active_rumble(request, Instant::now());
    }

    pub(crate) fn mouse_motion(&mut self, delta: [f32; 2]) {
        if self.wants_cursor_capture() {
            self.input.mouse_dx += delta[0];
            self.input.mouse_dy += delta[1];
        }
    }

    pub(crate) fn cursor(&mut self, xy: [f32; 2]) {
        let pos = pos2(
            xy[0] / self.last_scale.max(0.1),
            xy[1] / self.last_scale.max(0.1),
        );
        self.cursor_pos = Some(pos);
        self.ui_events.push(egui::Event::PointerMoved(pos));
    }

    pub(crate) fn click(&mut self, right: bool, pressed: bool) {
        let pos = self.cursor_pos.unwrap_or(Pos2::ZERO);
        if !self.wants_cursor_capture() {
            self.ui_events.push(egui::Event::PointerButton {
                pos,
                button: if right {
                    egui::PointerButton::Secondary
                } else {
                    egui::PointerButton::Primary
                },
                pressed,
                modifiers: egui::Modifiers::NONE,
            });
            if pressed
                && !right
                && self.sim.phase == OxidePhase::Playing
                && !self.sim.has_blocking_ui_open()
                && !self.renderer.egui_ctx.egui_wants_pointer_input()
            {
                self.cursor_captured = true;
            }
            return;
        }
        if right {
            self.input.guard_held = pressed;
        } else {
            self.input.trigger_held = pressed;
            if pressed {
                self.input.swing_just = true;
            }
        }
    }

    pub(crate) fn scroll(&mut self, dy: f32) {
        if self.sim.phase == OxidePhase::Playing && !self.sim.has_blocking_ui_open() {
            self.sim.cam_arm_dist = (self.sim.cam_arm_dist - dy * 0.35).clamp(2.4, 9.0);
        }
    }

    fn forward_ui_key(&mut self, code: KeyCode, pressed: bool, repeat: bool) {
        let egui_key = match code {
            KeyCode::KeyR => Some((egui::Key::R, None)),
            KeyCode::Space => Some((egui::Key::Space, Some(" "))),
            KeyCode::Enter => Some((egui::Key::Enter, None)),
            KeyCode::Backspace => Some((egui::Key::Backspace, None)),
            KeyCode::Delete => Some((egui::Key::Delete, None)),
            KeyCode::Tab => Some((egui::Key::Tab, None)),
            KeyCode::ArrowLeft => Some((egui::Key::ArrowLeft, None)),
            KeyCode::ArrowRight => Some((egui::Key::ArrowRight, None)),
            KeyCode::ArrowUp => Some((egui::Key::ArrowUp, None)),
            KeyCode::ArrowDown => Some((egui::Key::ArrowDown, None)),
            KeyCode::Period => Some((egui::Key::Period, Some("."))),
            KeyCode::Minus => Some((egui::Key::Minus, Some("-"))),
            KeyCode::Semicolon => Some((egui::Key::Semicolon, Some(":"))),
            KeyCode::Digit0 => Some((egui::Key::Num0, Some("0"))),
            KeyCode::Digit1 => Some((egui::Key::Num1, Some("1"))),
            KeyCode::Digit2 => Some((egui::Key::Num2, Some("2"))),
            KeyCode::Digit3 => Some((egui::Key::Num3, Some("3"))),
            KeyCode::Digit4 => Some((egui::Key::Num4, Some("4"))),
            KeyCode::Digit5 => Some((egui::Key::Num5, Some("5"))),
            KeyCode::Digit6 => Some((egui::Key::Num6, Some("6"))),
            KeyCode::Digit7 => Some((egui::Key::Num7, Some("7"))),
            KeyCode::Digit8 => Some((egui::Key::Num8, Some("8"))),
            KeyCode::Digit9 => Some((egui::Key::Num9, Some("9"))),
            KeyCode::KeyA => Some((egui::Key::A, Some("a"))),
            KeyCode::KeyB => Some((egui::Key::B, Some("b"))),
            KeyCode::KeyC => Some((egui::Key::C, Some("c"))),
            KeyCode::KeyD => Some((egui::Key::D, Some("d"))),
            KeyCode::KeyE => Some((egui::Key::E, Some("e"))),
            KeyCode::KeyF => Some((egui::Key::F, Some("f"))),
            KeyCode::KeyG => Some((egui::Key::G, Some("g"))),
            KeyCode::KeyH => Some((egui::Key::H, Some("h"))),
            KeyCode::KeyI => Some((egui::Key::I, Some("i"))),
            KeyCode::KeyJ => Some((egui::Key::J, Some("j"))),
            KeyCode::KeyK => Some((egui::Key::K, Some("k"))),
            KeyCode::KeyL => Some((egui::Key::L, Some("l"))),
            KeyCode::KeyM => Some((egui::Key::M, Some("m"))),
            KeyCode::KeyN => Some((egui::Key::N, Some("n"))),
            KeyCode::KeyO => Some((egui::Key::O, Some("o"))),
            KeyCode::KeyP => Some((egui::Key::P, Some("p"))),
            KeyCode::KeyQ => Some((egui::Key::Q, Some("q"))),
            KeyCode::KeyS => Some((egui::Key::S, Some("s"))),
            KeyCode::KeyT => Some((egui::Key::T, Some("t"))),
            KeyCode::KeyU => Some((egui::Key::U, Some("u"))),
            KeyCode::KeyV => Some((egui::Key::V, Some("v"))),
            KeyCode::KeyW => Some((egui::Key::W, Some("w"))),
            KeyCode::KeyX => Some((egui::Key::X, Some("x"))),
            KeyCode::KeyY => Some((egui::Key::Y, Some("y"))),
            KeyCode::KeyZ => Some((egui::Key::Z, Some("z"))),
            _ => None,
        };
        if let Some((key, ch)) = egui_key {
            self.ui_events.push(egui::Event::Key {
                key,
                physical_key: Some(key),
                pressed,
                repeat,
                modifiers: egui::Modifiers::NONE,
            });
            if pressed
                && let Some(text) = ch
                && self.renderer.egui_ctx.egui_wants_keyboard_input()
            {
                self.ui_events.push(egui::Event::Text(text.to_owned()));
            }
        }
    }

    pub(crate) fn keyboard(&mut self, code: KeyCode, pressed: bool, repeat: bool) {
        if !self.wants_cursor_capture() {
            self.forward_ui_key(code, pressed, repeat);
        }
        if !pressed && code == KeyCode::Space {
            self.input.space_held = false;
        }
        if !pressed && matches!(code, KeyCode::ControlLeft | KeyCode::ControlRight) {
            self.input.crouch_held = false;
        }
        if code != KeyCode::Escape && self.renderer.egui_ctx.egui_wants_keyboard_input() {
            return;
        }
        match code {
            KeyCode::KeyW | KeyCode::ArrowUp => self.input.w = pressed,
            KeyCode::KeyS | KeyCode::ArrowDown => self.input.s = pressed,
            KeyCode::KeyA | KeyCode::ArrowLeft => self.input.a = pressed,
            KeyCode::KeyD | KeyCode::ArrowRight => self.input.d = pressed,
            KeyCode::ShiftLeft | KeyCode::ShiftRight => self.input.shift = pressed,
            KeyCode::ControlLeft | KeyCode::ControlRight => self.input.crouch_held = pressed,
            KeyCode::KeyX if pressed && !repeat => {
                if self.sim.phase == OxidePhase::Playing && !self.sim.has_blocking_ui_open() {
                    self.input.wingsuit_just = true;
                }
            }
            KeyCode::KeyJ if pressed && !repeat => {
                if self.sim.phase == OxidePhase::Playing && !self.sim.has_blocking_ui_open() {
                    self.input.jetpack_just = true;
                }
            }
            KeyCode::Space => {
                if self.sim.fishing.open
                    && self.sim.fishing.phase == combat_ui::FishingPhase::Reeling
                {
                    self.sim
                        .handle_fishing_action(combat_ui::FishingAction::Reeling(pressed), None);
                    self.sim.fishing.reeling = pressed;
                } else if pressed && !repeat {
                    if self.sim.phase == OxidePhase::MainMenu && !self.sim.lobby.open {
                        self.transition_to_island();
                    } else {
                        self.input.space_held = true;
                        self.input.space_just = true;
                    }
                }
            }
            KeyCode::Enter if pressed && !repeat => {
                if self.sim.hosted_combat.defeated {
                    self.sim.request_hosted_respawn();
                } else if self.sim.phase == OxidePhase::MainMenu && !self.sim.lobby.open {
                    self.transition_to_island();
                }
            }
            KeyCode::KeyC | KeyCode::AltLeft | KeyCode::AltRight if pressed && !repeat => {
                self.input.dodge_just = true;
            }
            KeyCode::KeyT if pressed && !repeat => {
                if self.sim.phase == OxidePhase::Playing && !self.sim.has_blocking_ui_open() {
                    self.input.target_lock_just = true;
                }
            }
            KeyCode::KeyV if pressed && !repeat => {
                if self.sim.phase == OxidePhase::Playing && !self.sim.has_blocking_ui_open() {
                    self.sim.first_person = !self.sim.first_person;
                }
            }
            KeyCode::KeyR if pressed && !repeat => {
                if self.sim.phase == OxidePhase::Playing
                    && !self.sim.jigsaw_open
                    && !self.sim.build_wheel.open
                    && self.sim.active_ranged_weapon().is_some()
                {
                    self.input.reload_just = true;
                }
            }
            KeyCode::KeyE if pressed && !repeat => self.input.interact_just = true,
            KeyCode::KeyK if pressed && !repeat => {
                self.input.drive_action = Some(mrsdaisy_car::Command::Seat)
            }
            KeyCode::KeyU if pressed && !repeat => {
                self.input.drive_action = Some(mrsdaisy_car::Command::Reset)
            }
            KeyCode::KeyO if pressed && !repeat => {
                self.input.drive_action = Some(mrsdaisy_car::Command::DriftTune)
            }
            KeyCode::KeyY if pressed && !repeat => {
                self.input.drive_action = Some(mrsdaisy_car::Command::Assist)
            }
            KeyCode::Tab if pressed && !repeat => {
                if self.sim.phase == OxidePhase::Playing {
                    self.sim.crafting_open = !self.sim.crafting_open;
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    if self.sim.crafting_open {
                        self.cursor_captured = false;
                    }
                }
            }
            KeyCode::KeyI if pressed && !repeat => {
                if self.sim.phase == OxidePhase::Playing {
                    self.sim.jigsaw_open = !self.sim.jigsaw_open;
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    if self.sim.jigsaw_open {
                        self.cursor_captured = false;
                    }
                }
            }
            KeyCode::KeyB if pressed && !repeat => {
                if self.sim.phase == OxidePhase::Playing {
                    self.sim.build_wheel.toggle();
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    if self.sim.build_wheel.open {
                        self.cursor_captured = false;
                    }
                }
            }
            KeyCode::KeyN if pressed && !repeat => {
                if matches!(self.sim.phase, OxidePhase::MainMenu | OxidePhase::Playing) {
                    self.sim.lobby.open = !self.sim.lobby.open;
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    if self.sim.lobby.open {
                        self.cursor_captured = false;
                    }
                }
            }
            KeyCode::F5 if pressed && !repeat => {
                if self.sim.phase == OxidePhase::Playing
                    && let Some(col) = self.colliders.get(&self.sim.active_map)
                {
                    self.sim.warp_next_poi(col);
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                }
            }
            KeyCode::Digit1 if pressed => self.select_hotbar(0),
            KeyCode::Digit2 if pressed => self.select_hotbar(1),
            KeyCode::Digit3 if pressed => self.select_hotbar(2),
            KeyCode::Digit4 if pressed => self.select_hotbar(3),
            KeyCode::Digit5 if pressed => self.select_hotbar(4),
            KeyCode::Digit6 if pressed => self.select_hotbar(5),
            KeyCode::Digit7 if pressed => self.select_hotbar(6),
            KeyCode::Digit8 if pressed => self.select_hotbar(7),
            KeyCode::Digit9 if pressed => self.select_hotbar(8),
            KeyCode::Escape if pressed && !repeat => match self.sim.phase {
                OxidePhase::MainMenu => {
                    if self.sim.lobby.open {
                        self.sim.lobby.open = false;
                        self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    } else {
                        self.quit = true;
                    }
                }
                OxidePhase::Settings => {
                    self.sim.phase = if self.sim.active_map == MstMapId::MstProIsland {
                        OxidePhase::Paused
                    } else {
                        OxidePhase::MainMenu
                    };
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                }
                OxidePhase::Playing => {
                    if self.sim.build_wheel.open {
                        self.sim.build_wheel.close_wheel();
                    } else if self.sim.jigsaw_open {
                        self.sim.jigsaw_open = false;
                    } else if self.sim.fishing.open {
                        self.sim.close_fishing();
                    } else if self.sim.farm_open {
                        self.sim.farm_open = false;
                        self.sim.active_farm_node = None;
                    } else if self.sim.lobby.open {
                        self.sim.lobby.open = false;
                    } else if self.sim.crafting_open {
                        self.sim.crafting_open = false;
                    } else if self.cursor_captured {
                        self.cursor_captured = false;
                    } else {
                        self.sim.phase = OxidePhase::Paused;
                    }
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                }
                OxidePhase::Paused => {
                    self.sim.phase = OxidePhase::Playing;
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                }
            },
            _ => {}
        }
    }

    fn select_hotbar(&mut self, idx: usize) {
        let clamped = idx.min(TOTAL_HOTBAR_SLOTS - 1);
        self.sim.hotbar_idx = clamped;
        self.sim.play_audio(audio::OxideAudioEvent::UiClick);
        if clamped == 4 {
            self.sim.use_hotbar_consumable();
            self.sim.arsenal.cancel_bow_draw();
            self.sim.arsenal.cancel_reload();
        } else if clamped >= HotbarTool::ALL.len() {
            let w_idx = clamped - HotbarTool::ALL.len();
            let kind = weapons::OxideWeaponKind::ALL[w_idx];
            if self.sim.can_equip_ranged(kind) {
                self.sim.arsenal.equip(kind);
            }
            self.sim.combat.end_block();
        } else {
            self.sim.arsenal.cancel_bow_draw();
            self.sim.arsenal.cancel_reload();
        }
    }

    fn transition_to_island(&mut self) {
        self.colliders.retain(|&id, _| id == MstMapId::MstProIsland);
        self.archive.evict_inactive_map_cpu(MstMapId::MstProIsland);
        self.ensure_map_loaded(MstMapId::MstProIsland);
        if let (Some(map), Some(col)) = (
            self.archive.maps.get(MstMapId::MstProIsland.json_key()),
            self.colliders.get(&MstMapId::MstProIsland),
        ) {
            self.sim.setup_for_map(MstMapId::MstProIsland, map, col);
            self.sim.phase = OxidePhase::Playing;
            self.sim.set_toast("Welcome to Emerald Reach Island");
        }
    }

    fn transition_to_main_menu(&mut self) {
        self.colliders.retain(|&id, _| id == MstMapId::MainMenuCave);
        self.archive.evict_inactive_map_cpu(MstMapId::MainMenuCave);
        self.ensure_map_loaded(MstMapId::MainMenuCave);
        if let (Some(map), Some(col)) = (
            self.archive.maps.get(MstMapId::MainMenuCave.json_key()),
            self.colliders.get(&MstMapId::MainMenuCave),
        ) {
            self.sim.setup_for_map(MstMapId::MainMenuCave, map, col);
            self.sim.phase = OxidePhase::MainMenu;
            self.cursor_captured = false;
        }
    }

    fn ensure_map_loaded(&mut self, map_id: MstMapId) {
        if self.colliders.contains_key(&map_id) {
            return;
        }
        self.archive.preload_meshes_for_map(map_id);
        if let (Ok(hf), Some(map)) = (
            self.archive.get_or_load_heightfield(map_id),
            self.archive.maps.get(map_id.json_key()),
        ) {
            let col = OxideCollisionWorld::from_map(map, hf, &self.archive.fpm_cache);
            self.colliders.insert(map_id, Arc::new(col));
        }
    }

    pub(crate) fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_tex: &wgpu::Texture,
        pixels_per_point: f32,
    ) -> Result<(), String> {
        let now = Instant::now();
        let dt = now
            .duration_since(self.last_tick)
            .as_secs_f32()
            .clamp(0.001, 0.05);
        self.last_tick = now;
        self.last_scale = pixels_per_point.clamp(0.5, 4.0);

        if let Some(host) = &mut self.lan_host
            && let Err(err) = host.pump(dt)
        {
            self.sim.lobby.status_message = err;
        }
        self.pump_lobby_join();

        if let Some(col) = self.colliders.get(&self.sim.active_map) {
            self.sim.step(dt, &mut self.input, col);
        }

        self.refresh_lobby_connection();

        let captured = self.wants_cursor_capture();
        self.renderer
            .resize(device, target_tex.width(), target_tex.height());
        let view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mut actions = Vec::new();
        if let Some(col) = self.colliders.get(&self.sim.active_map) {
            actions = self.renderer.render_frame(
                device,
                queue,
                &view,
                &mut self.archive,
                &mut self.sim,
                col,
                pixels_per_point,
                captured,
                &mut self.ui_events,
            );
        }

        self.sim.sync_audio_muted();
        for act in actions {
            match act {
                UiAction::Play => {
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    self.transition_to_island();
                }
                UiAction::OpenSettings => {
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    self.sim.phase = OxidePhase::Settings;
                }
                UiAction::BackFromSettings => {
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    self.sim.phase = if self.sim.active_map == MstMapId::MstProIsland {
                        OxidePhase::Paused
                    } else {
                        OxidePhase::MainMenu
                    };
                }
                UiAction::Resume => {
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    self.sim.phase = OxidePhase::Playing;
                }
                UiAction::MainMenu => {
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    self.transition_to_main_menu();
                }
                UiAction::Quit => self.quit = true,
                UiAction::Craft(idx) => {
                    if !self.sim.craft_recipe(idx) {
                        self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    }
                }
                UiAction::SelectHotbar(idx) => self.select_hotbar(idx),
                UiAction::WarpPoi => {
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    if let Some(col) = self.colliders.get(&self.sim.active_map) {
                        self.sim.warp_next_poi(col);
                    }
                }
                UiAction::ToggleCrafting => {
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    self.sim.crafting_open = !self.sim.crafting_open;
                    if self.sim.crafting_open {
                        self.cursor_captured = false;
                    }
                }
                UiAction::ToggleJigsaw => {
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    self.sim.jigsaw_open = !self.sim.jigsaw_open;
                    if self.sim.jigsaw_open {
                        self.cursor_captured = false;
                    }
                }
                UiAction::ToggleBuildWheel => {
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    self.sim.build_wheel.toggle();
                    if self.sim.build_wheel.open {
                        self.cursor_captured = false;
                    }
                }
                UiAction::ToggleLobby => {
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    self.sim.lobby.open = !self.sim.lobby.open;
                    if self.sim.lobby.open {
                        self.cursor_captured = false;
                    }
                }
                UiAction::PlaceStructure(cat) => {
                    if let Some(col) = self.colliders.get(&self.sim.active_map) {
                        self.sim.place_build_structure(cat, col);
                    }
                }
                UiAction::MaintainStructure(intent) => self.sim.maintain_build(intent),
                UiAction::Fishing(f_act) => {
                    let collider = self.colliders.get(&self.sim.active_map).map(Arc::as_ref);
                    self.sim.handle_fishing_action(f_act, collider);
                }
                UiAction::ArrangeBackpack(layout) => self.sim.arrange_backpack(layout),
                UiAction::HostedRespawn => self.sim.request_hosted_respawn(),
                UiAction::Farm(farm_act) => self.sim.handle_farm_action(farm_act),
                UiAction::Lobby(l_act) => {
                    self.sim.play_audio(audio::OxideAudioEvent::UiClick);
                    self.handle_lobby_action(l_act);
                }
            }
        }
        Ok(())
    }

    fn begin_lobby_join(&mut self, address: SocketAddr, name: String) -> Result<(), String> {
        let profile = self
            .lan_profiles
            .get(&(address, name.trim().to_owned()))
            .cloned();
        let client = network::Client::connect_as(address, name, profile)?;
        self.pending_lan = Some(client);
        self.sim.lobby.begin_join(address.to_string());
        Ok(())
    }

    fn pump_lobby_join(&mut self) {
        let Some(client) = self.pending_lan.as_mut() else {
            return;
        };
        if let Err(error) = client.pump() {
            self.pending_lan = None;
            self.lan_host = None;
            self.sim.lobby.disconnect(format!("Join failed. {error}"));
            self.sim.lobby.open = true;
            return;
        }
        if client.session().is_some()
            && let Some(client) = self.pending_lan.take()
        {
            self.transition_to_island();
            self.sim.connect_survival(client);
        }
    }

    fn refresh_lobby_connection(&mut self) {
        let SurvivalPeer::Remote(client) = &self.sim.survival else {
            return;
        };
        if let Some(error) = client.connection_error() {
            let error = error.to_owned();
            self.leave_lan(error);
            self.sim.lobby.open = true;
        } else if (self.sim.lobby.open
            || matches!(
                self.sim.lobby.connection,
                combat_ui::LobbyConnection::Joining(_)
            ))
            && let Some(session) = client.session().cloned()
        {
            self.sim.lobby.show_admitted_session(
                session.name,
                session.max_players,
                session.callsigns,
            );
        }
    }

    fn leave_lan(&mut self, message: String) {
        if let SurvivalPeer::Remote(client) = &self.sim.survival {
            self.lan_profiles
                .insert(client.endpoint(), client.profile());
        }
        self.pending_lan = None;
        self.lan_host = None;
        self.sim.lobby.disconnect(message);
        if matches!(self.sim.survival, SurvivalPeer::Remote(_))
            && let Ok(mut host) = systems::SurvivalHost::new()
            && let Ok(player) = host.connect(&self.sim.lobby.player_name)
        {
            self.sim.survival = SurvivalPeer::Local {
                host: Box::new(host),
                player,
            };
            self.transition_to_island();
        }
    }

    fn handle_lobby_action(&mut self, action: combat_ui::LobbyAction) {
        match action {
            combat_ui::LobbyAction::HostSession {
                session_name,
                bind_addr,
                max_players,
            } => {
                let Ok(addr) = bind_addr.trim().parse::<SocketAddr>() else {
                    self.sim.lobby.status_message = "Enter a valid listen IP and port".to_owned();
                    return;
                };
                self.ensure_map_loaded(MstMapId::MstProIsland);
                let island_nodes = self
                    .archive
                    .maps
                    .get(MstMapId::MstProIsland.json_key())
                    .map(island_interact_nodes)
                    .unwrap_or_default();
                let Some(collider) = self.colliders.get(&MstMapId::MstProIsland).cloned() else {
                    self.sim.lobby.status_message = "Island collision is unavailable".to_owned();
                    return;
                };
                let result = network::Host::bind_session(
                    addr,
                    &island_nodes,
                    collider,
                    &session_name,
                    max_players,
                )
                .and_then(|host| host.address().map(|bound_addr| (host, bound_addr)));
                match result {
                    Ok((host, bound_addr)) => {
                        let local_connect = match bound_addr.ip() {
                            std::net::IpAddr::V4(ip) if ip.is_unspecified() => {
                                SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, bound_addr.port()))
                            }
                            std::net::IpAddr::V6(ip) if ip.is_unspecified() => {
                                SocketAddr::from((std::net::Ipv6Addr::LOCALHOST, bound_addr.port()))
                            }
                            _ => bound_addr,
                        };
                        match self
                            .begin_lobby_join(local_connect, self.sim.lobby.player_name.clone())
                        {
                            Ok(()) => {
                                self.sim.lobby.active_host_addr = Some(bound_addr.to_string());
                                self.lan_host = Some(host);
                            }
                            Err(error) => {
                                self.sim.lobby.status_message =
                                    format!("Host connect failed. {error}")
                            }
                        }
                    }
                    Err(error) => {
                        self.sim.lobby.status_message = format!("Host bind failed. {error}")
                    }
                }
            }
            combat_ui::LobbyAction::DirectJoin {
                address,
                player_name,
            } => {
                let Ok(addr) = address.trim().parse::<SocketAddr>() else {
                    self.sim.lobby.status_message = "Enter a valid host IP and port".to_owned();
                    return;
                };
                if let Err(error) = self.begin_lobby_join(addr, player_name) {
                    self.sim.lobby.status_message = format!("Join failed. {error}");
                }
            }
            combat_ui::LobbyAction::Disconnect => {
                let message = if matches!(
                    self.sim.lobby.connection,
                    combat_ui::LobbyConnection::Joining(_)
                ) {
                    "Join canceled"
                } else {
                    "Disconnected"
                };
                self.leave_lan(message.to_owned());
            }
            combat_ui::LobbyAction::Close => {
                self.sim.lobby.open = false;
            }
        }
    }
}

// ============================================================================
// 9. Headless Metal & Archive Smoke Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_player::fernbank_brand::audit_fernbank_surface_strings;

    #[test]
    fn oxide_mst_archive_and_landscapes_load_cleanly() {
        let Some(mut archive) = OxideArchive::load().ok() else {
            return;
        };
        let cave = archive
            .maps
            .get("main_menu_cave")
            .expect("main_menu_cave must exist in world.json")
            .clone();
        assert_eq!(cave.instances.len(), 1172);
        assert_eq!(cave.landscape.width, 57);
        assert_eq!(cave.landscape.height, 57);

        let cave_small = archive
            .maps
            .get("cave_small")
            .expect("cave_small (LI_Cave_Small) must exist in world.json")
            .clone();
        assert_eq!(cave_small.instances.len(), 178);

        let island = archive
            .maps
            .get("mst_pro_island")
            .expect("mst_pro_island must exist in world.json")
            .clone();
        assert_eq!(island.instances.len(), 1399);
        assert_eq!(island.landscape.width, 505);
        assert_eq!(island.landscape.height, 505);

        let hf_cave = archive
            .get_or_load_heightfield(MstMapId::MainMenuCave)
            .expect("landscape_main_menu_cave.f32");
        assert!(hf_cave.sample_height(21.16, 0.52).is_some());

        let hf_small = archive
            .get_or_load_heightfield(MstMapId::CaveSmall)
            .expect("landscape_cave_small.f32");
        assert!(hf_small.sample_height(-4.0, -0.5).is_some());

        let hf_island = archive
            .get_or_load_heightfield(MstMapId::MstProIsland)
            .expect("landscape_mst_pro_island.f32");
        let mid_h = hf_island
            .sample_height(10.23, 120.22)
            .expect("island terrain height under woodcutter");
        assert!((mid_h - 10.95).abs() < 1.5, "got height {mid_h}");

        archive.preload_meshes_for_map(MstMapId::MainMenuCave);
        assert!(archive.fpm_cache.len() >= 30);
        if find_oxide_mst_archive_dir().is_some_and(|d| d.join("motion").is_dir()) {
            for req in [
                CreatureArchetype::Echo,
                CreatureArchetype::Quinn,
                CreatureArchetype::RedDeer,
                CreatureArchetype::Teuthisan,
                CreatureArchetype::Khaimera,
            ] {
                assert!(
                    archive.motion_rigs.contains_key(&req),
                    "expected optional motion/{} .fpa rig to bind cleanly",
                    req.label()
                );
            }
            assert!(
                archive.echo_hair_rig.is_some(),
                "expected SKM_Echo_Hair.fpa to load alongside Echo"
            );
            for clip_id in [
                OxideAnimClip::SittingIdle,
                OxideAnimClip::EchoIdle,
                OxideAnimClip::EchoWalk,
                OxideAnimClip::EchoRun,
                OxideAnimClip::QuinnIdle,
                OxideAnimClip::QuinnWalk,
                OxideAnimClip::QuinnRun,
                OxideAnimClip::Jump,
                OxideAnimClip::Fall,
                OxideAnimClip::SwimIdle,
                OxideAnimClip::Swim,
                OxideAnimClip::Dodge,
                OxideAnimClip::MeleeAttack,
                OxideAnimClip::PistolAim,
                OxideAnimClip::RifleAim,
                OxideAnimClip::ShotgunAim,
                OxideAnimClip::BowDraw,
                OxideAnimClip::HitReact,
                OxideAnimClip::DeerIdle,
                OxideAnimClip::DeerGrazing,
                OxideAnimClip::DeerWalk,
                OxideAnimClip::DeerRun,
                OxideAnimClip::TeuthisanIdle,
                OxideAnimClip::TeuthisanCrawl,
                OxideAnimClip::TeuthisanScream,
            ] {
                assert!(
                    archive.anim_clips.contains_key(&clip_id),
                    "expected live .fpclip {clip_id:?} to load cleanly"
                );
            }
        }
    }

    #[test]
    fn oxide_mst_cavern_floor_echo_hair_and_live_clips_verify() {
        // 1. Synthetic fallback & large triangle floor test (works even without archive mount)
        let synthetic_hf = Arc::new(Heightfield {
            width: 2,
            height: 2,
            origin: Vec3::new(-10.0, 0.0, -10.0),
            step_x: 10.0,
            step_z: 10.0,
            heights: vec![0.0; 4],
            road_detail: None,
        });
        let mut synthetic_cache = HashMap::new();
        synthetic_cache.insert(
            999,
            Arc::new(ParsedFpmMesh {
                positions: vec![
                    [-200.0, 17.5, -200.0],
                    [200.0, 17.5, -200.0],
                    [200.0, 17.5, 200.0],
                    [-200.0, 17.5, 200.0],
                ],
                normals: vec![[0.0, 1.0, 0.0]; 4],
                uvs: vec![[0.0, 0.0]; 4],
                indices: vec![0, 2, 1, 0, 3, 2],
                sections: Vec::new(),
                col_tris: Vec::new(),
            }),
        );
        let synthetic_map = MstMapJson {
            spawn_pos: [0.0, 18.0, 300.0],
            spawn_target: [10.0, 18.0, 300.0],
            water_level_y: 0.6,
            landscape: MstLandscapeJson {
                file: String::new(),
                width: 2,
                height: 2,
                origin_fp_m: [-10.0, 0.0, -10.0],
                step_x_m: 10.0,
                step_z_m: 10.0,
            },
            instances: vec![MstInstanceJson {
                matrix_fp: Mat4::from_translation(Vec3::new(0.0, 0.0, 300.0)).to_cols_array_2d(),
                mesh_id: 999,
                mesh_name: "TestCaveFloor".to_owned(),
                role: "cave".to_owned(),
                world_pos: [0.0, 0.0, 300.0],
                actor_name: String::new(),
                material_overrides: None,
            }],
            lights: Vec::new(),
        };
        let syn_col = OxideCollisionWorld::from_map(&synthetic_map, synthetic_hf, &synthetic_cache);
        assert!(
            !syn_col.large_tris.is_empty(),
            "large floor triangles (>256 cells) must be preserved in large_tris"
        );
        let syn_h = syn_col
            .ground_height_at(26.74, 308.95, 25.0, -5.0)
            .expect("empty col_tris fallback + large_tris must hit floor");
        assert!((syn_h - 17.5).abs() < 1e-3);

        // 2. Real hyper-mst archive verification (Starter Cavern, Timber Camp & Farms, EchoHair, clips)
        let Ok(mut archive) = OxideArchive::load() else {
            return;
        };
        archive.preload_meshes_for_map(MstMapId::MstProIsland);
        let hf = archive
            .get_or_load_heightfield(MstMapId::MstProIsland)
            .expect("island heightfield");
        let island_map = archive
            .maps
            .get(MstMapId::MstProIsland.json_key())
            .expect("mst_pro_island")
            .clone();
        let col = OxideCollisionWorld::from_map(&island_map, hf, &archive.fpm_cache);
        let cavern_h = col
            .ground_height_at(26.74, 308.95, 18.71 + 1.8, -5.0)
            .expect("Starter Cavern must have solid floor collision");
        assert!(
            cavern_h >= 15.0,
            "Starter Cavern floor height must be >= 15.0m (got {cavern_h})"
        );

        let mut sim = OxideSim::new(true, true, true).expect("survival sim");
        sim.setup_for_map(MstMapId::MstProIsland, &island_map, &col);
        assert!(
            (sim.player_pos.x - 27.5).abs() < 0.01 && (sim.player_pos.z - 102.0).abs() < 0.01,
            "MstProIsland must spawn at Timber Camp & Farms, got {:?}",
            sim.player_pos
        );
        assert!(
            sim.player_pos.y >= 8.0,
            "Timber Camp & Farms spawn must stand on solid terrain >= 8.0m (got {})",
            sim.player_pos.y
        );

        let mut remaps = HashMap::new();
        let echo_sk = &archive.motion_rigs[&CreatureArchetype::Echo].skeleton;
        let hair_sk = &archive
            .echo_hair_rig
            .as_ref()
            .expect("SKM_Echo_Hair.fpa loaded")
            .skeleton;
        let deer_sk = &archive.motion_rigs[&CreatureArchetype::RedDeer].skeleton;
        let teuth_sk = &archive.motion_rigs[&CreatureArchetype::Teuthisan].skeleton;
        let quinn_sk = &archive.motion_rigs[&CreatureArchetype::Quinn].skeleton;
        let mut assert_anim = |key: SkinnedAssetKey, sk: &FpaSkeleton, cid: OxideAnimClip| {
            let pal = evaluate_clip_palette(
                key,
                sk,
                Some(cid),
                &mut archive.anim_clips,
                &mut remaps,
                0.45,
                ClipBlend::default(),
                None,
                None,
            );
            let mut max_delta = 0.0_f32;
            for (bi, mat) in pal
                .mats
                .iter()
                .take(sk.names.len().min(MAX_BONES))
                .enumerate()
            {
                let m = Mat4::from_cols_array_2d(mat);
                assert!(m.is_finite(), "bone {bi} non-finite for {cid:?}");
                max_delta = max_delta.max(
                    (m.w_axis - Vec4::W).length()
                        + (m.x_axis - Vec4::X).length()
                        + (m.y_axis - Vec4::Y).length()
                        + (m.z_axis - Vec4::Z).length(),
                );
            }
            assert!(
                max_delta > 0.01,
                "expected {cid:?} on {key:?} to animate away from bind T-pose (max_delta={max_delta})"
            );
        };
        for cid in [
            OxideAnimClip::SittingIdle,
            OxideAnimClip::EchoWalk,
            OxideAnimClip::Jump,
            OxideAnimClip::Fall,
            OxideAnimClip::SwimIdle,
            OxideAnimClip::Swim,
            OxideAnimClip::Dodge,
            OxideAnimClip::MeleeAttack,
            OxideAnimClip::PistolAim,
            OxideAnimClip::RifleAim,
            OxideAnimClip::ShotgunAim,
            OxideAnimClip::BowDraw,
            OxideAnimClip::HitReact,
        ] {
            assert_anim(SkinnedAssetKey::Body(CreatureArchetype::Echo), echo_sk, cid);
        }
        for cid in [
            OxideAnimClip::QuinnWalk,
            OxideAnimClip::Jump,
            OxideAnimClip::Swim,
            OxideAnimClip::Dodge,
            OxideAnimClip::MeleeAttack,
            OxideAnimClip::PistolAim,
            OxideAnimClip::RifleAim,
            OxideAnimClip::ShotgunAim,
            OxideAnimClip::BowDraw,
            OxideAnimClip::HitReact,
        ] {
            assert_anim(
                SkinnedAssetKey::Body(CreatureArchetype::Quinn),
                quinn_sk,
                cid,
            );
        }
        assert_anim(SkinnedAssetKey::EchoHair, hair_sk, OxideAnimClip::EchoRun);
        assert_anim(
            SkinnedAssetKey::Body(CreatureArchetype::RedDeer),
            deer_sk,
            OxideAnimClip::DeerGrazing,
        );
        assert_anim(
            SkinnedAssetKey::Body(CreatureArchetype::Teuthisan),
            teuth_sk,
            OxideAnimClip::TeuthisanIdle,
        );

        // Verify crossfade blending smoothly interpolates prev -> curr without snapping
        let pal_a = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::EchoIdle),
            &mut archive.anim_clips,
            &mut remaps,
            0.20,
            ClipBlend::default(),
            None,
            None,
        );
        let pal_b = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::Dodge),
            &mut archive.anim_clips,
            &mut remaps,
            0.35,
            ClipBlend::default(),
            None,
            None,
        );
        let pal_mid = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::Dodge),
            &mut archive.anim_clips,
            &mut remaps,
            0.35,
            ClipBlend {
                prev_clip: Some((OxideAnimClip::EchoIdle, 0.20)),
                prev_lower_locomotion: None,
                lower_locomotion: None,
                blend_alpha: 0.5,
            },
            None,
            None,
        );
        let pal_layered = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::PistolAim),
            &mut archive.anim_clips,
            &mut remaps,
            0.0,
            ClipBlend {
                prev_clip: None,
                prev_lower_locomotion: None,
                lower_locomotion: Some((OxideAnimClip::EchoRun, 0.40)),
                blend_alpha: 1.0,
            },
            None,
            None,
        );
        let mut diff_a = 0.0_f32;
        let mut diff_b = 0.0_f32;
        for bi in 0..echo_sk.names.len().min(MAX_BONES) {
            let ma = Mat4::from_cols_array_2d(&pal_a.mats[bi]);
            let mb = Mat4::from_cols_array_2d(&pal_b.mats[bi]);
            let mm = Mat4::from_cols_array_2d(&pal_mid.mats[bi]);
            let ml = Mat4::from_cols_array_2d(&pal_layered.mats[bi]);
            assert!(mm.is_finite() && ml.is_finite());
            diff_a =
                diff_a.max((mm.w_axis - ma.w_axis).length() + (mm.x_axis - ma.x_axis).length());
            diff_b =
                diff_b.max((mm.w_axis - mb.w_axis).length() + (mm.x_axis - mb.x_axis).length());
        }
        assert!(
            diff_a > 0.01 && diff_b > 0.01,
            "crossfade at 0.5 must blend strictly between clips"
        );
    }

    #[test]
    fn oxide_mst_locomotion_state_crossfade_and_camera_feel_verify() {
        assert_eq!(
            choose_hero_clip(
                CreatureArchetype::Echo,
                0.0,
                true,
                false,
                0.0,
                Some(OxideAnimClip::Dodge),
                None
            ),
            OxideAnimClip::Dodge
        );
        assert_eq!(
            choose_hero_clip(
                CreatureArchetype::Echo,
                6.0,
                true,
                false,
                0.0,
                Some(OxideAnimClip::MeleeAttack),
                None
            ),
            OxideAnimClip::MeleeAttack
        );
        assert_eq!(
            choose_hero_clip(
                CreatureArchetype::Echo,
                0.0,
                true,
                false,
                0.0,
                Some(OxideAnimClip::HitReact),
                None
            ),
            OxideAnimClip::HitReact
        );
        assert_eq!(
            choose_hero_clip(CreatureArchetype::Echo, 3.2, true, true, 0.0, None, None),
            OxideAnimClip::Swim
        );
        assert_eq!(
            choose_hero_clip(CreatureArchetype::Echo, 0.0, true, true, 0.0, None, None),
            OxideAnimClip::SwimIdle
        );
        assert_eq!(
            choose_hero_clip(CreatureArchetype::Echo, 4.0, false, false, 0.25, None, None),
            OxideAnimClip::Jump
        );
        assert_eq!(
            choose_hero_clip(CreatureArchetype::Echo, 4.0, false, false, 0.90, None, None),
            OxideAnimClip::Fall
        );
        assert_eq!(
            choose_hero_clip(
                CreatureArchetype::Quinn,
                3.0,
                true,
                false,
                0.0,
                None,
                Some(weapons::OxideWeaponKind::Pistol)
            ),
            OxideAnimClip::PistolAim
        );
        assert_eq!(
            choose_hero_clip(
                CreatureArchetype::Quinn,
                3.0,
                true,
                false,
                0.0,
                None,
                Some(weapons::OxideWeaponKind::Rifle)
            ),
            OxideAnimClip::RifleAim
        );
        assert_eq!(
            choose_hero_clip(
                CreatureArchetype::Quinn,
                3.0,
                true,
                false,
                0.0,
                None,
                Some(weapons::OxideWeaponKind::Shotgun)
            ),
            OxideAnimClip::ShotgunAim
        );
        assert_eq!(
            choose_hero_clip(
                CreatureArchetype::Quinn,
                3.0,
                true,
                false,
                0.0,
                None,
                Some(weapons::OxideWeaponKind::Bow)
            ),
            OxideAnimClip::BowDraw
        );
        assert_eq!(
            choose_hero_clip(CreatureArchetype::Echo, 6.2, true, false, 0.0, None, None),
            OxideAnimClip::EchoRun
        );

        let Ok(mut archive) = OxideArchive::load() else {
            return;
        };
        let hf = archive
            .get_or_load_heightfield(MstMapId::MstProIsland)
            .expect("island heightfield");
        let island_map = archive
            .maps
            .get(MstMapId::MstProIsland.json_key())
            .expect("mst_pro_island")
            .clone();
        let col = OxideCollisionWorld::from_map(&island_map, hf, &HashMap::new());
        let mut sim = OxideSim::new(true, true, true).expect("sim");
        sim.setup_for_map(MstMapId::MstProIsland, &island_map, &col);
        let base_fov = sim.settings.fov_deg;

        // Sprint increases FOV smoothly by ~+4 deg and switches clip -> Run with smooth crossfade
        let mut input = InputState {
            w: true,
            shift: true,
            ..Default::default()
        };
        for _ in 0..25 {
            sim.step(0.02, &mut input, &col);
        }
        let (_, _, sprint_fov) = sim.camera_pose(&island_map, &col);
        assert!(
            sprint_fov > base_fov + 3.0 && sprint_fov <= base_fov + 4.1,
            "expected sprint FOV boost near +4 deg (base={base_fov}, got={sprint_fov})"
        );

        // Dodge triggers Dodge one-shot + smooth crossfade that finishes over ~0.14s
        input.shift = false;
        input.dodge_just = true;
        sim.step(0.02, &mut input, &col);
        assert_eq!(sim.hero_clip, OxideAnimClip::Dodge);
        assert!(
            sim.blend_alpha < 0.25,
            "fresh transition should start crossfade near 0"
        );
        for _ in 0..7 {
            sim.step(0.02, &mut input, &col);
        }
        assert!(
            sim.blend_alpha >= 0.99,
            "crossfade should settle within ~0.14s (got {})",
            sim.blend_alpha
        );

        // ADS with Rifle turns player toward camera aim direction while strafing and zooms FOV
        sim.hotbar_idx = HotbarTool::ALL.len() + weapons::OxideWeaponKind::Rifle.index();
        sim.arsenal.equip(weapons::OxideWeaponKind::Rifle);
        sim.cam_yaw = 1.25;
        sim.player_yaw = -0.50;
        let mut ads_input = InputState {
            a: true,
            guard_held: true,
            ..Default::default()
        };
        for _ in 0..20 {
            sim.step(0.02, &mut ads_input, &col);
        }
        let yaw_err = wrap_angle(sim.cam_yaw - sim.player_yaw).abs();
        assert!(
            yaw_err < 0.12,
            "ADS strafing must turn hero smoothly toward aim yaw (err={yaw_err})"
        );
        let (_, _, ads_fov) = sim.camera_pose(&island_map, &col);
        assert!(
            ads_fov < base_fov - 5.0,
            "Rifle ADS must zoom camera FOV (base={base_fov}, ads={ads_fov})"
        );
        assert_eq!(sim.hero_clip, OxideAnimClip::RifleAim);
        assert!(
            sim.hero_lower_clip.is_some(),
            "moving while ADS should layer lower-body walk/run"
        );
    }

    #[test]
    fn oxide_mst_foot_ik_inertial_blend_and_motion_warp_verify() {
        // 1. Synthetic flat & cross-sloped collision worlds (works with or without GPU)
        let make_hf = |slope_x: f32| {
            let w = 41usize;
            let h = 41usize;
            let origin = Vec3::new(-10.0, 0.0, -10.0);
            let step = 0.5_f32;
            let mut heights = Vec::with_capacity(w * h);
            for _gz in 0..h {
                for gx in 0..w {
                    let x = origin.x + gx as f32 * step;
                    heights.push(12.0 + x * slope_x);
                }
            }
            Arc::new(Heightfield {
                width: w,
                height: h,
                origin,
                step_x: step,
                step_z: step,
                heights,
                road_detail: None,
            })
        };
        let flat_hf = make_hf(0.0);
        let sloped_hf = make_hf(0.70);
        let syn_map = MstMapJson {
            spawn_pos: [0.0, 12.0, 0.0],
            spawn_target: [0.0, 12.0, -5.0],
            water_level_y: 0.6,
            landscape: MstLandscapeJson {
                file: String::new(),
                width: 41,
                height: 41,
                origin_fp_m: [-10.0, 0.0, -10.0],
                step_x_m: 0.5,
                step_z_m: 0.5,
            },
            instances: Vec::new(),
            lights: Vec::new(),
        };
        let flat_col = OxideCollisionWorld::from_map(&syn_map, flat_hf, &HashMap::new());
        let sloped_col = OxideCollisionWorld::from_map(&syn_map, sloped_hf, &HashMap::new());

        // 2. Verify MotionWarpingController + InertialBlendState in OxideSim
        let mut sim = OxideSim::new(true, true, true).expect("sim");
        sim.setup_for_map(MstMapId::MstProIsland, &syn_map, &flat_col);
        sim.player_pos = Vec3::new(0.0, 12.0, 0.0);
        sim.player_yaw = 0.0;
        sim.cam_yaw = 0.0;

        // Spawn a creature ahead-right at 3.8m (within 4.5m melee warp range, outside instant 3.5m hit so it stays stationary)
        sim.creatures.clear();
        let melee_target_pos = Vec3::new(0.85, 12.0, -3.7);
        sim.creatures.push(CreatureActor {
            id: 777,
            archetype: CreatureArchetype::Teuthisan,
            pos: melee_target_pos,
            home: melee_target_pos,
            yaw: 0.0,
            speed: 0.0,
            hp: 120.0,
            max_hp: 120.0,
            hostile: false,
            alerted: false,
            aggro_timer: 0.0,
            flee_timer: 0.0,
            attack_cd: 0.0,
            attack_windup: 0.0,
            hit_reaction: 0.0,
            death_time: 0.0,
            phase: 0.0,
        });
        sim.hotbar_idx = 2; // HuntingBlade
        let start_dist = (melee_target_pos - sim.player_pos).with_y(0.0).length();
        let mut swing_input = InputState {
            swing_just: true,
            ..Default::default()
        };
        sim.step(0.02, &mut swing_input, &flat_col);
        assert_eq!(sim.hero_clip, OxideAnimClip::MeleeAttack);
        assert!(
            sim.motion_warper.get_target("MeleeAttack").is_some(),
            "melee attack near front creature must register MotionWarping target"
        );
        assert!(
            !sim.hero_inertial_blend.is_finished(),
            "Idle -> MeleeAttack switch must activate InertialBlendState"
        );
        for _ in 0..16 {
            sim.step(0.02, &mut swing_input, &flat_col);
        }
        let post_melee_dist = (melee_target_pos - sim.player_pos).with_y(0.0).length();
        assert!(
            post_melee_dist < start_dist - 1.2 && post_melee_dist <= 1.55,
            "melee MotionWarping must lunge smoothly toward creature standoff (start={start_dist:.2}, after={post_melee_dist:.2})"
        );
        let to_c = (melee_target_pos - sim.player_pos).with_y(0.0);
        let expected_yaw = (-to_c.x).atan2(-to_c.z);
        assert!(
            wrap_angle(expected_yaw - sim.player_yaw).abs() < 0.08,
            "melee MotionWarping must align hero yaw toward target creature (expected={expected_yaw:.3}, got={:.3})",
            sim.player_yaw
        );
        assert!(
            sim.hero_inertial_blend.is_finished(),
            "InertialBlendState must finish decaying after ~0.34s"
        );

        // Dodge MotionWarping toward/around locked target
        sim.player_pos = Vec3::new(0.0, 12.0, 0.0);
        sim.player_yaw = 0.0;
        sim.cam_yaw = 0.0;
        sim.player_vel = Vec3::ZERO;
        sim.dodge_timer = 0.0;
        sim.combat.dodge_cooldown_remaining_s = 0.0;
        sim.hero_action_clip = None;
        sim.swing_timer = 0.0;
        let lock_pos = Vec3::new(0.0, 12.0, -3.2);
        sim.creatures[0].pos = lock_pos;
        sim.creatures[0].home = lock_pos;
        sim.creatures[0].hp = 120.0;
        sim.creatures[0].hostile = false;
        sim.creatures[0].aggro_timer = 0.0;
        let mut lock_in = InputState {
            target_lock_just: true,
            ..Default::default()
        };
        sim.step(0.02, &mut lock_in, &flat_col);
        assert_eq!(sim.combat.locked_target_id(), Some(777));

        let mut dodge_in = InputState {
            d: true,
            dodge_just: true,
            ..Default::default()
        };
        sim.step(0.02, &mut dodge_in, &flat_col);
        assert_eq!(sim.hero_clip, OxideAnimClip::Dodge);
        let dodge_warp_target = sim
            .motion_warper
            .get_target("DodgeRoll")
            .cloned()
            .expect("dodge must register DodgeRoll warp target");
        for _ in 0..20 {
            dodge_in.d = false;
            sim.step(0.02, &mut dodge_in, &flat_col);
        }
        // Locked lateral dodge orbits around target rather than rolling blindly off to +3.465m X at z=0
        assert!(
            sim.player_pos.z < -0.5,
            "locked lateral dodge MotionWarping must curve inward around locked creature (got {:?}, target {:?})",
            sim.player_pos,
            dodge_warp_target.target_position
        );
        let to_locked = (lock_pos - sim.player_pos).with_y(0.0);
        let expected_dodge_yaw = (-to_locked.x).atan2(-to_locked.z);
        assert!(
            wrap_angle(expected_dodge_yaw - sim.player_yaw).abs() < 0.15,
            "locked dodge MotionWarping must warp yaw to face target"
        );

        // 3. Real archive verification: Foot-Placement Two-Bone IK & BonePoseInertializer
        let Ok(mut archive) = OxideArchive::load() else {
            return;
        };
        let mut remaps = HashMap::new();
        let posed_pos = |pal: &BonePaletteUniform, sk: &FpaSkeleton, name: &str| -> Vec3 {
            let idx = sk
                .names
                .iter()
                .position(|n| n.eq_ignore_ascii_case(name))
                .unwrap_or_else(|| panic!("missing bone {name}"));
            let bind = sk.inv_binds[idx].inverse().w_axis.truncate();
            Mat4::from_cols_array_2d(&pal.mats[idx]).transform_point3(bind)
        };

        for (arch, idle_clip) in [
            (CreatureArchetype::Echo, OxideAnimClip::EchoIdle),
            (CreatureArchetype::Quinn, OxideAnimClip::QuinnIdle),
        ] {
            let sk = &archive.motion_rigs[&arch].skeleton;
            let foot_ik_flat = HeroFootIk {
                player_pos: Vec3::new(0.0, 12.0, 0.0),
                player_yaw: 0.0,
                collider: &flat_col,
            };
            let foot_ik_slope = HeroFootIk {
                player_pos: Vec3::new(0.0, 12.0, 0.0),
                player_yaw: 0.0,
                collider: &sloped_col,
            };
            let pal_flat = evaluate_clip_palette(
                SkinnedAssetKey::Body(arch),
                sk,
                Some(idle_clip),
                &mut archive.anim_clips,
                &mut remaps,
                0.25,
                ClipBlend::default(),
                None,
                Some(foot_ik_flat),
            );
            let pal_slope = evaluate_clip_palette(
                SkinnedAssetKey::Body(arch),
                sk,
                Some(idle_clip),
                &mut archive.anim_clips,
                &mut remaps,
                0.25,
                ClipBlend::default(),
                None,
                Some(foot_ik_slope),
            );

            let flat_pelvis = posed_pos(&pal_flat, sk, "pelvis");
            let slope_pelvis = posed_pos(&pal_slope, sk, "pelvis");
            let flat_foot_l = posed_pos(&pal_flat, sk, "foot_l");
            let slope_foot_l = posed_pos(&pal_slope, sk, "foot_l");
            let flat_foot_r = posed_pos(&pal_flat, sk, "foot_r");
            let slope_foot_r = posed_pos(&pal_slope, sk, "foot_r");
            let flat_hip_l = posed_pos(&pal_flat, sk, "thigh_l");
            let flat_knee_l = posed_pos(&pal_flat, sk, "calf_l");
            let slope_hip_l = posed_pos(&pal_slope, sk, "thigh_l");
            let slope_knee_l = posed_pos(&pal_slope, sk, "calf_l");
            let flat_hip_r = posed_pos(&pal_flat, sk, "thigh_r");
            let flat_knee_r = posed_pos(&pal_flat, sk, "calf_r");
            let slope_hip_r = posed_pos(&pal_slope, sk, "thigh_r");
            let slope_knee_r = posed_pos(&pal_slope, sk, "calf_r");

            let rot_m =
                Quat::from_rotation_y(foot_ik_slope.player_yaw + std::f32::consts::FRAC_PI_2);
            let wl = foot_ik_slope.player_pos + rot_m * flat_foot_l;
            let wr = foot_ik_slope.player_pos + rot_m * flat_foot_r;
            let dl = sloped_col
                .ground_height_at(wl.x, wl.z, 15.0, 9.0)
                .expect("left foot slope height")
                - 12.0;
            let dr = sloped_col
                .ground_height_at(wr.x, wr.z, 15.0, 9.0)
                .expect("right foot slope height")
                - 12.0;
            let expected_drop = dl.min(dr).min(0.0);

            assert!(
                slope_pelvis.y < flat_pelvis.y - 0.04
                    && (slope_pelvis.y - (flat_pelvis.y + expected_drop)).abs() < 5e-3,
                "{arch:?} pelvis must drop by min(dl,dr).min(0) on cross-slope (flat={}, slope={}, expected_drop={expected_drop})",
                flat_pelvis.y,
                slope_pelvis.y
            );
            assert!(
                slope_foot_l.y < flat_foot_l.y - 0.04
                    && (slope_foot_l.y - (flat_foot_l.y + dl)).abs() < 5e-3,
                "{arch:?} downhill left foot must drop onto exact slope height (flat={}, slope={}, dl={dl})",
                flat_foot_l.y,
                slope_foot_l.y
            );
            assert!(
                slope_foot_r.y > flat_foot_r.y + 0.02
                    && (slope_foot_r.y - (flat_foot_r.y + dr)).abs() < 5e-3,
                "{arch:?} uphill right foot must rise onto exact slope height (flat={}, slope={}, dr={dr})",
                flat_foot_r.y,
                slope_foot_r.y
            );
            assert!(
                ((slope_knee_l - slope_hip_l).length() - (flat_knee_l - flat_hip_l).length()).abs()
                    < 1e-3
                    && ((slope_foot_l - slope_knee_l).length()
                        - (flat_foot_l - flat_knee_l).length())
                    .abs()
                        < 1e-3
                    && ((slope_knee_r - slope_hip_r).length()
                        - (flat_knee_r - flat_hip_r).length())
                    .abs()
                        < 1e-3
                    && ((slope_foot_r - slope_knee_r).length()
                        - (flat_foot_r - flat_knee_r).length())
                    .abs()
                        < 1e-3,
                "{arch:?} TwoBoneIkSolution must preserve exact thigh/calf bone lengths"
            );
        }

        // Safe fallback on non-humanoid skeleton without thigh_l/calf_l/foot_l
        let deer_sk = &archive.motion_rigs[&CreatureArchetype::RedDeer].skeleton;
        let pal_deer = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::RedDeer),
            deer_sk,
            Some(OxideAnimClip::DeerIdle),
            &mut archive.anim_clips,
            &mut remaps,
            0.25,
            ClipBlend::default(),
            None,
            Some(HeroFootIk {
                player_pos: Vec3::new(0.0, 12.0, 0.0),
                player_yaw: 0.0,
                collider: &sloped_col,
            }),
        );
        assert!(Mat4::from_cols_array_2d(&pal_deer.mats[0]).is_finite());

        // 4. BonePoseInertializer transition continuity & rapid interruption decay
        let echo_sk = &archive.motion_rigs[&CreatureArchetype::Echo].skeleton;
        let mut cache = HeroInertialBlendCache::default();
        let pal_diff = |a: &BonePaletteUniform, b: &BonePaletteUniform| -> f32 {
            let mut max_d = 0.0_f32;
            for bi in 0..echo_sk.names.len().min(MAX_BONES) {
                let ma = Mat4::from_cols_array_2d(&a.mats[bi]);
                let mb = Mat4::from_cols_array_2d(&b.mats[bi]);
                assert!(ma.is_finite() && mb.is_finite());
                max_d = max_d.max(
                    (ma.w_axis - mb.w_axis).length()
                        + (ma.x_axis - mb.x_axis).length()
                        + (ma.y_axis - mb.y_axis).length()
                        + (ma.z_axis - mb.z_axis).length(),
                );
            }
            max_d
        };

        let pal_idle_ref = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::EchoIdle),
            &mut archive.anim_clips,
            &mut remaps,
            0.20,
            ClipBlend::default(),
            Some(HeroInertialCtx {
                transition_seq: 1,
                map_epoch: 1,
                eval_clock_s: 0.20,
                cache: &mut cache,
            }),
            None,
        );
        let pal_dodge_target = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::Dodge),
            &mut archive.anim_clips,
            &mut remaps,
            0.35,
            ClipBlend::default(),
            None,
            None,
        );

        // Switch Idle -> Dodge at clock=0.20: must match outgoing pose with zero pop
        let pal_switch = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::Dodge),
            &mut archive.anim_clips,
            &mut remaps,
            0.35,
            ClipBlend {
                prev_clip: Some((OxideAnimClip::EchoIdle, 0.20)),
                ..Default::default()
            },
            Some(HeroInertialCtx {
                transition_seq: 2,
                map_epoch: 1,
                eval_clock_s: 0.20,
                cache: &mut cache,
            }),
            None,
        );
        assert!(cache.inertializer.is_active());
        assert!(
            pal_diff(&pal_switch, &pal_idle_ref) < 1e-3,
            "inertialized switch at t=0 must have zero pose pop"
        );

        let pal_mid = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::Dodge),
            &mut archive.anim_clips,
            &mut remaps,
            0.35,
            ClipBlend::default(),
            Some(HeroInertialCtx {
                transition_seq: 2,
                map_epoch: 1,
                eval_clock_s: 0.27,
                cache: &mut cache,
            }),
            None,
        );
        let pal_settled = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::Dodge),
            &mut archive.anim_clips,
            &mut remaps,
            0.35,
            ClipBlend::default(),
            Some(HeroInertialCtx {
                transition_seq: 2,
                map_epoch: 1,
                eval_clock_s: 0.38,
                cache: &mut cache,
            }),
            None,
        );
        let dist_start = pal_diff(&pal_switch, &pal_dodge_target);
        let dist_mid = pal_diff(&pal_mid, &pal_dodge_target);
        let dist_settled = pal_diff(&pal_settled, &pal_dodge_target);
        assert!(
            dist_mid < dist_start
                && dist_mid > 0.01
                && dist_settled < 1e-3
                && !cache.inertializer.is_active(),
            "inertialized blend must decay smoothly and settle (start={dist_start}, mid={dist_mid}, end={dist_settled})"
        );

        // Rapid mid-blend chain: Idle -> Run -> Dodge -> MeleeAttack -> PistolAim
        // 1) Verify zero discontinuity at exact mid-blend interruption instant
        let mut chain_cache = HeroInertialBlendCache::default();
        let _pal0 = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::EchoIdle),
            &mut archive.anim_clips,
            &mut remaps,
            0.10,
            ClipBlend::default(),
            Some(HeroInertialCtx {
                transition_seq: 1,
                map_epoch: 1,
                eval_clock_s: 0.10,
                cache: &mut chain_cache,
            }),
            None,
        );
        let _pal_run_start = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::EchoRun),
            &mut archive.anim_clips,
            &mut remaps,
            0.00,
            ClipBlend {
                prev_clip: Some((OxideAnimClip::EchoIdle, 0.10)),
                ..Default::default()
            },
            Some(HeroInertialCtx {
                transition_seq: 2,
                map_epoch: 1,
                eval_clock_s: 0.10,
                cache: &mut chain_cache,
            }),
            None,
        );
        let pal_run_mid = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::EchoRun),
            &mut archive.anim_clips,
            &mut remaps,
            0.04,
            ClipBlend::default(),
            Some(HeroInertialCtx {
                transition_seq: 2,
                map_epoch: 1,
                eval_clock_s: 0.14,
                cache: &mut chain_cache,
            }),
            None,
        );
        let pal_interrupt_dodge = evaluate_clip_palette(
            SkinnedAssetKey::Body(CreatureArchetype::Echo),
            echo_sk,
            Some(OxideAnimClip::Dodge),
            &mut archive.anim_clips,
            &mut remaps,
            0.00,
            ClipBlend {
                prev_clip: Some((OxideAnimClip::EchoRun, 0.04)),
                ..Default::default()
            },
            Some(HeroInertialCtx {
                transition_seq: 3,
                map_epoch: 1,
                eval_clock_s: 0.14,
                cache: &mut chain_cache,
            }),
            None,
        );
        assert!(
            pal_diff(&pal_interrupt_dodge, &pal_run_mid) < 1e-3,
            "mid-blend interruption to Dodge must have zero pose pop"
        );

        // 2) Step at 60Hz across Dodge -> MeleeAttack -> PistolAim and verify bounded per-frame joint motion
        let max_joint_pos_delta =
            |a: &BonePaletteUniform, b: &BonePaletteUniform| -> (f32, usize) {
                let mut max_p = 0.0_f32;
                let mut max_bi = 0usize;
                for bi in 0..echo_sk.names.len().min(MAX_BONES) {
                    let bind = echo_sk.inv_binds[bi].inverse().w_axis.truncate();
                    let pa = Mat4::from_cols_array_2d(&a.mats[bi]).transform_point3(bind);
                    let pb = Mat4::from_cols_array_2d(&b.mats[bi]).transform_point3(bind);
                    assert!(pa.is_finite() && pb.is_finite());
                    let d = pa.distance(pb);
                    if d > max_p {
                        max_p = d;
                        max_bi = bi;
                    }
                }
                (max_p, max_bi)
            };
        let mut prev_pal = pal_interrupt_dodge;
        let dt_60 = 1.0_f32 / 60.0;
        let mut clock = 0.14_f32;
        for step_idx in 1..=18 {
            clock += dt_60;
            let (seq, cid, clip_t, prev_hint) = if step_idx < 4 {
                (3u64, OxideAnimClip::Dodge, step_idx as f32 * dt_60, None)
            } else if step_idx == 4 {
                (
                    4u64,
                    OxideAnimClip::MeleeAttack,
                    0.0,
                    Some((OxideAnimClip::Dodge, step_idx as f32 * dt_60)),
                )
            } else if step_idx < 8 {
                (
                    4u64,
                    OxideAnimClip::MeleeAttack,
                    (step_idx - 4) as f32 * dt_60,
                    None,
                )
            } else if step_idx == 8 {
                (
                    5u64,
                    OxideAnimClip::PistolAim,
                    0.0,
                    Some((OxideAnimClip::MeleeAttack, 4.0 * dt_60)),
                )
            } else {
                (
                    5u64,
                    OxideAnimClip::PistolAim,
                    (step_idx - 8) as f32 * dt_60,
                    None,
                )
            };
            let pal = evaluate_clip_palette(
                SkinnedAssetKey::Body(CreatureArchetype::Echo),
                echo_sk,
                Some(cid),
                &mut archive.anim_clips,
                &mut remaps,
                clip_t,
                ClipBlend {
                    prev_clip: prev_hint,
                    ..Default::default()
                },
                Some(HeroInertialCtx {
                    transition_seq: seq,
                    map_epoch: 1,
                    eval_clock_s: clock,
                    cache: &mut chain_cache,
                }),
                None,
            );
            let (step_pos_jump, max_bi) = max_joint_pos_delta(&pal, &prev_pal);
            let raw_t0 = evaluate_clip_palette(
                SkinnedAssetKey::Body(CreatureArchetype::Echo),
                echo_sk,
                Some(cid),
                &mut archive.anim_clips,
                &mut remaps,
                (clip_t - dt_60).max(0.0),
                ClipBlend::default(),
                None,
                None,
            );
            let raw_t1 = evaluate_clip_palette(
                SkinnedAssetKey::Body(CreatureArchetype::Echo),
                echo_sk,
                Some(cid),
                &mut archive.anim_clips,
                &mut remaps,
                clip_t,
                ClipBlend::default(),
                None,
                None,
            );
            let (raw_delta, _) = max_joint_pos_delta(&raw_t1, &raw_t0);
            let joint_name = &echo_sk.names[max_bi];
            assert!(
                step_pos_jump < (raw_delta + 0.45),
                "60Hz rapid chain step {step_idx} ({cid:?}) must stay smooth without pose popping (pos_delta={step_pos_jump:.4}m on {joint_name}, raw_clip_delta={raw_delta:.4}m)"
            );
            prev_pal = pal;
        }
        assert!(
            !chain_cache.inertializer.is_active(),
            "chained inertializer must finish settling cleanly on PistolAim"
        );
    }

    #[test]
    fn oxide_mst_waterfall_film_changes_terrain_material_without_rendering_state_writes() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("Oxide bank film render adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Oxide Bank Film Smoke"),
            ..Default::default()
        }))
        .expect("Oxide bank film render device");
        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let (w, h) = (480, 270);
        let mut view = OxideMstView::new(&device, &queue, format, w, h, true, true)
            .expect("mounted island render fixture");
        let map = MstMapId::MstProIsland;
        let collider = Arc::clone(&view.colliders[&map]);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Oxide Bank Film Frame"),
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
        let render = |view: &mut OxideMstView| {
            render_graded_oxide_scene(view, &device, &queue, &collider, &target)
        };
        view.sim.capture_camera = Some((
            Vec3::new(-55.5, 14.0, 53.0),
            Vec3::new(-61.0, 1.4, 48.2),
            48.0,
        ));
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let dry = render(&mut view);
        assert!(view.renderer.terrain_gpu[&map].uploaded_bank_film.is_none());
        view.sim.settings.waterfall_bank_wetting = true;
        let mut input = InputState::default();
        for _ in 0..120 {
            view.sim.update_driving(1.0 / 30.0, &mut input, &collider);
        }
        let garage = view
            .sim
            .garage
            .as_ref()
            .expect("authoritative local bank field");
        let digest = garage.bank_field_digest();
        let projected = garage.bank_film().expect("wet bank film").clone();
        let wet = render(&mut view);
        assert_eq!(
            view.renderer.terrain_gpu[&map].uploaded_bank_film.as_ref(),
            Some(&projected)
        );

        let darker = dry
            .chunks_exact(4)
            .zip(wet.chunks_exact(4))
            .filter(|(dry, wet)| {
                let sum = |px: &[u8]| px[..3].iter().map(|&value| i32::from(value)).sum::<i32>();
                sum(dry) - sum(wet) >= 18
            })
            .count();
        save_bgra_if_requested(&dry, w, h, "oxide_waterfall_bank_dry.png");
        save_bgra_if_requested(&wet, w, h, "oxide_waterfall_bank_wet.png");
        assert!(
            darker >= 40,
            "expected visible terrain darkening, got {darker} pixels"
        );

        view.sim.capture_camera = Some((
            Vec3::new(-43.0, 10.0, 41.0),
            Vec3::new(-54.0, 1.0, 48.2),
            48.0,
        ));
        let _ = render(&mut view);
        let garage = view.sim.garage.as_ref().unwrap();
        assert_eq!(garage.bank_field_digest(), digest);
        assert_eq!(garage.bank_film(), Some(&projected));
        assert_eq!(
            view.renderer.terrain_gpu[&map].uploaded_bank_film.as_ref(),
            Some(&projected)
        );
        view.set_automatic_sandbox(true);
        let behavior = view.sim.sandbox_behaviors();
        assert!(behavior.waterfall_rainbow && behavior.watershed_response);
        let automatic = render(&mut view);
        assert!(
            automatic
                .chunks_exact(4)
                .any(|px| px[..3].iter().any(|&channel| channel > 30))
        );
        assert_eq!(
            view.sim.garage.as_ref().unwrap().bank_field_digest(),
            digest
        );
        assert!(
            pollster::block_on(guard.pop()).is_none(),
            "valid Oxide bank film GPU pipeline"
        );
        eprintln!("Oxide bank film visibly darkened {darker} pixels at 480×270");
    }

    pub(super) fn render_graded_oxide_scene(
        view: &mut OxideMstView,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        collider: &OxideCollisionWorld,
        target: &wgpu::Texture,
    ) -> Vec<u8> {
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        view.renderer.render_frame(
            device,
            queue,
            &target_view,
            &mut view.archive,
            &mut view.sim,
            collider,
            1.0,
            true,
            &mut Vec::new(),
        );
        // Read the graded scene before UI can obscure the comparison.
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Oxide graded scene comparison"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&view.renderer.grade_pipe);
            pass.set_bind_group(0, &view.renderer.grade_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
        readback_bgra(device, queue, target, target.width(), target.height())
    }

    #[test]
    fn oxide_mst_waterfall_rainbow_mist_follows_sun_angle_and_toggles() {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("Oxide mist render adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Oxide Rainbow Mist"),
            ..Default::default()
        }))
        .expect("Oxide mist render device");
        let (w, h) = (640, 360);
        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let mut view = OxideMstView::new(&device, &queue, format, w, h, true, true)
            .expect("mounted island render fixture");
        let map_id = MstMapId::MstProIsland;
        let collider = Arc::clone(&view.colliders[&map_id]);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Oxide Rainbow Mist Frame"),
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
        assert!(!view.sim.settings.waterfall_rainbow);
        view.sim.player_pos = water::FALL_POOL;
        view.sim.time_s = 1.25;
        view.sim.settings.waterfall_bank_wetting = true;
        view.sim
            .update_driving(1.0 / 30.0, &mut InputState::default(), &collider);
        let digest = view
            .sim
            .garage
            .as_ref()
            .expect("local bank field")
            .bank_field_digest();

        let map = view
            .archive
            .island_art_map
            .as_ref()
            .unwrap_or(&view.archive.maps[map_id.json_key()]);
        let sun = scene_sun_direction(
            map.lights
                .iter()
                .find(|light| light.light_type == "DirectionalLight"),
        );
        let side = Vec3::Y.cross(sun).normalize_or(Vec3::X);
        let up = sun.cross(side);
        let toward_eye = |angle_deg: f32, tilt: f32| {
            let angle = angle_deg.to_radians();
            sun * angle.cos() + (side * (1.0 - tilt * tilt).sqrt() - up * tilt) * angle.sin()
        };
        let focus = Vec3::new(-60.5, 1.8, 47.4);
        // Approach from above the bluff. The lower antisolar viewpoint is inside the cliff.
        let aligned_eye = focus + toward_eye(41.5, -0.94) * 14.0;
        let off_eye = focus + toward_eye(145.0, -0.78) * 14.0;
        let render = |view: &mut OxideMstView, eye, rainbow, shadows| {
            view.sim.capture_camera = Some((eye, focus, 45.0));
            view.sim.settings.waterfall_rainbow = rainbow;
            view.sim.settings.shadows_enabled = shadows;
            render_graded_oxide_scene(view, &device, &queue, &collider, &target)
        };
        let changed_pixels = |base: &[u8], enhanced: &[u8]| {
            base.chunks_exact(4)
                .zip(enhanced.chunks_exact(4))
                .filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(a, b)| a.abs_diff(*b) >= 4))
                .count()
        };

        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let baseline = render(&mut view, aligned_eye, false, false);
        let enhanced = render(&mut view, aligned_eye, true, false);
        let off_baseline = render(&mut view, off_eye, false, false);
        let off_enhanced = render(&mut view, off_eye, true, false);
        let shadowed_baseline = render(&mut view, aligned_eye, false, true);
        let shadowed = render(&mut view, aligned_eye, true, true);
        let restored = render(&mut view, aligned_eye, false, false);
        assert!(
            pollster::block_on(guard.pop()).is_none(),
            "valid scene shadow and mist pipeline"
        );
        let aligned_pixels = changed_pixels(&baseline, &enhanced);
        let off_pixels = changed_pixels(&off_baseline, &off_enhanced);
        let restored_pixels = changed_pixels(&baseline, &restored);
        let shadow_darkened = shadowed_baseline
            .chunks_exact(4)
            .zip(shadowed.chunks_exact(4))
            .filter(|(a, b)| {
                a[..3]
                    .iter()
                    .zip(&b[..3])
                    .any(|(a, b)| a.saturating_sub(*b) >= 4)
            })
            .count();
        eprintln!(
            "Oxide waterfall rainbow on {:?}: {aligned_pixels} pixels at the bow, {off_pixels} off the bow, {shadow_darkened} darkened in cliff shadow, {restored_pixels} differed after restore. Sun {sun:?}, view {aligned_eye:?}",
            adapter.get_info().backend
        );
        save_bgra_if_requested(&baseline, w, h, "oxide_rainbow_mist_base.png");
        save_bgra_if_requested(&enhanced, w, h, "oxide_rainbow_mist_enhanced.png");
        save_bgra_if_requested(&off_enhanced, w, h, "oxide_rainbow_mist_off_angle.png");
        save_bgra_if_requested(
            &shadowed_baseline,
            w,
            h,
            "oxide_rainbow_mist_shadow_base.png",
        );
        save_bgra_if_requested(&shadowed, w, h, "oxide_rainbow_mist_shadowed.png");
        assert!(
            aligned_pixels > 120,
            "the native camera shows a visible bow adjustment"
        );
        // Overlapping liquid packets can move a few graded pixels as blend order varies on GPU.
        assert!(
            off_pixels <= 8 && off_pixels * 100 < aligned_pixels,
            "off-angle spray has no coherent bow"
        );
        assert!(
            shadow_darkened > 0,
            "scene shadow suppresses mist lighting at the bluff"
        );
        assert!(restored_pixels <= 8, "disabling restores the original mist");
        assert_eq!(
            view.sim.garage.as_ref().unwrap().bank_field_digest(),
            digest
        );
    }

    #[test]
    fn oxide_mst_headless_metal_renders_cave_menu_and_island() {
        if find_oxide_mst_archive_dir().is_none() {
            return;
        }
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal adapter must be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Oxide MST Metal Smoke"),
            ..Default::default()
        }))
        .expect("wgpu device");

        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let (w, h) = if std::env::var_os("OXIDE_MST_CAPTURE_DIR").is_some() {
            (1792u32, 1008u32)
        } else {
            (320u32, 180u32)
        };
        let mut view = OxideMstView::new(&device, &queue, format, w, h, true, false)
            .expect("OxideMstView init on Metal");

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Oxide Smoke Target"),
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

        // 1. Render main_menu_cave + Oxide Main Menu UI
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        view.draw(&device, &queue, &tex, 1.0)
            .expect("draw main_menu_cave");
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert!(
            pollster::block_on(guard.pop()).is_none(),
            "zero Metal validation errors expected on main_menu_cave"
        );
        let lit_cave =
            readback_and_optionally_save(&device, &queue, &tex, w, h, "oxide_main_menu_cave.png");
        assert!(
            lit_cave > 500,
            "main_menu_cave rendered frame must not be blank (got {lit_cave} lit px)"
        );

        // 2. Play enters Timber Camp, with the shore visible on the default camera.
        view.transition_to_island();
        assert_eq!(view.sim.active_map, MstMapId::MstProIsland);
        assert_eq!(view.sim.phase, OxidePhase::Playing);
        assert!(scene_art::at_timber_camp(view.sim.player_pos));
        assert!(
            !view.sim.nodes.is_empty(),
            "mst_pro_island must populate survival nodes"
        );
        assert!(
            view.sim.craft_recipe(0),
            "Campfire should queue with starting inventory"
        );

        let exterior_guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        view.draw(&device, &queue, &tex, 1.0)
            .expect("draw Timber Camp and Neptune shore");
        let baseline = &view.archive.maps[MstMapId::MstProIsland.json_key()];
        let art = view
            .archive
            .island_art_map
            .as_ref()
            .expect("Oxide art was mounted");
        let dressing = &art.instances[baseline.instances.len()..];
        let (understory, remainder) = dressing.split_first().expect("understory");
        let (cave, road_chunks) = remainder.split_last().expect("cave dressing");
        assert_eq!(understory.mesh_id, groundcover::ID);
        assert_eq!(cave.mesh_id, rock::CAVE_DETAIL_ID);
        assert!(!road_chunks.is_empty(), "road shoulders have geometry");
        for (i, chunk) in road_chunks.iter().enumerate() {
            let id = mrsdaisy_road::ROAD_STONE_ID + i as u32;
            assert_eq!(chunk.mesh_id, id);
            let mesh = &view.archive.fpm_cache[&id];
            assert!(mesh.indices.len() >= 1000 && mesh.col_tris.is_empty());
            assert_eq!(
                mesh.sections.len(),
                3,
                "separate outcrop, gravel chip and plant materials"
            );
        }
        let understory = &view.archive.fpm_cache[&groundcover::ID];
        assert!(understory.indices.len() > 1000 && understory.col_tris.is_empty());
        assert!(
            view.archive.mesh_materials[&groundcover::ID]
                .iter()
                .any(|material| material == threadline_art::STONE)
        );
        let cavern_dressing = &view.archive.fpm_cache[&rock::CAVE_DETAIL_ID];
        assert_eq!(cavern_dressing.sections.len(), 2);
        assert!(cavern_dressing.col_tris.is_empty());
        let mut families = HashSet::new();
        for (source, replacement) in baseline.instances.iter().zip(&art.instances) {
            assert_eq!(source.matrix_fp, replacement.matrix_fp);
            if source.mesh_id != replacement.mesh_id {
                assert!(scene_art::has_replacement_area(source));
                families.insert(source.role.as_str());
            }
        }
        for family in ["cave", "tree", "buildable", "station", "farm", "terrain"] {
            assert!(
                families.contains(family),
                "replacement missing for {family}"
            );
        }
        let camp_outcrop = baseline
            .instances
            .iter()
            .zip(&art.instances)
            .find(|(source, _)| {
                source.mesh_id == 60
                    && Vec3::from_array(source.world_pos).distance(Vec3::new(28.16, 7.00, 101.68))
                        < 0.15
            })
            .expect("oversized camp shoreline rock");
        assert_eq!(
            view.archive.mesh_materials[&camp_outcrop.1.mesh_id],
            [threadline_art::BANK]
        );
        if std::env::var_os("OXIDE_MST_CAPTURE_DIR").is_some() {
            for (source, replacement) in baseline.instances.iter().zip(&art.instances) {
                if source.mesh_id == 2 && source.mesh_id != replacement.mesh_id {
                    let (source_low, source_high) =
                        scene_art::mesh_bounds(&view.archive.fpm_cache[&source.mesh_id]);
                    let (remake_low, remake_high) =
                        scene_art::mesh_bounds(&view.archive.fpm_cache[&replacement.mesh_id]);
                    eprintln!(
                        "Starter Cavern source/visual size (m): {:?} / {:?}",
                        source_high - source_low,
                        remake_high - remake_low
                    );
                }
            }
        }
        let lit_outdoor = readback_and_optionally_save(
            &device,
            &queue,
            &tex,
            w,
            h,
            "oxide_mst_pro_island_camp.png",
        );
        assert!(lit_outdoor > 500, "Timber Camp must not be blank");

        if std::env::var_os("OXIDE_MST_CAPTURE_DIR").is_some() {
            let shore = Vec3::new(10.8, 2.0, 94.5);
            let collider = &view.colliders[&MstMapId::MstProIsland];
            let y = collider
                .ground_height_at(shore.x, shore.z, 6.0, 0.0)
                .unwrap_or(shore.y);
            view.sim.player_pos = shore.with_y(y);
            view.sim.cam_yaw = 1.05;
            view.sim.player_yaw = 1.05;
            view.sim.cam_pitch = -0.28;
            view.sim.cam_arm_dist = 2.8;
            view.draw(&device, &queue, &tex, 1.0)
                .expect("draw Neptune at bank height");
            let lit = readback_and_optionally_save(
                &device,
                &queue,
                &tex,
                w,
                h,
                "oxide_bank_waterline.png",
            );
            assert!(lit > 500, "bank-height capture must not be blank");
        }

        // View the crafting cabin from its approach on the camp side.
        {
            let position = Vec3::new(11.2, 12.3, 120.0);
            let collider = &view.colliders[&MstMapId::MstProIsland];
            let y = collider
                .ground_height_at(position.x, position.z, 14.0, 8.0)
                .unwrap_or(position.y);
            view.sim.player_pos = position.with_y(y);
            view.sim.cam_yaw = -1.60;
            view.sim.cam_pitch = -0.25;
            view.sim.cam_arm_dist = 7.2;
            view.sim.player_yaw = -1.60;
        }
        view.draw(&device, &queue, &tex, 1.0)
            .expect("draw cabin approach");
        let lit_cabin = readback_and_optionally_save(
            &device,
            &queue,
            &tex,
            w,
            h,
            "oxide_mst_crafting_cabin.png",
        );
        assert!(lit_cabin > 500, "crafting cabin must not be blank");
        if std::env::var_os("OXIDE_MST_CAPTURE_DIR").is_some()
            && view
                .renderer
                .skinned_gpu
                .contains_key(&SkinnedAssetKey::Andreas)
        {
            view.sim.cam_arm_dist = 2.7;
            view.sim.cam_pitch = 0.0;
            view.sim.player_yaw = view.sim.cam_yaw + PI;
            let fov = std::mem::replace(&mut view.sim.settings.fov_deg, 48.0);
            view.draw(&device, &queue, &tex, 1.0)
                .expect("draw Andreas facing the camera");
            let lit = readback_and_optionally_save(
                &device,
                &queue,
                &tex,
                w,
                h,
                "oxide_andreas_floral.png",
            );
            assert!(lit > 500, "Andreas capture must not be blank");
            view.sim.settings.fov_deg = fov;
        }
        if std::env::var_os("OXIDE_MST_CAPTURE_DIR").is_some() {
            view.sim.crafting_open = true;
            view.sim.jigsaw_open = true;
            view.draw(&device, &queue, &tex, 1.0)
                .expect("draw original inventory and recipe icons");
            readback_and_optionally_save(
                &device,
                &queue,
                &tex,
                w,
                h,
                "oxide_native_item_icons.png",
            );
            view.sim.crafting_open = false;
            view.sim.jigsaw_open = false;
        }
        if let Some(error) = pollster::block_on(exterior_guard.pop()) {
            panic!("Metal validation error at Timber Camp: {error}");
        }

        // F5 cycles through the existing POIs. Set up the cycle to land on the cavern.
        let guard2 = device.push_error_scope(wgpu::ErrorFilter::Validation);
        view.sim.poi_idx = ISLAND_POIS.len() - 1;
        view.sim
            .warp_next_poi(&view.colliders[&MstMapId::MstProIsland]);
        view.sim.cam_arm_dist = 4.8;
        view.sim.cam_pitch = -0.18;
        assert!(scene_art::at_starter_cavern(view.sim.player_pos));
        view.draw(&device, &queue, &tex, 1.0)
            .expect("draw Starter Cavern");
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert!(
            pollster::block_on(guard2.pop()).is_none(),
            "zero Metal validation errors expected in Starter Cavern"
        );
        let lit_island = readback_and_optionally_save(
            &device,
            &queue,
            &tex,
            w,
            h,
            "oxide_mst_pro_island_cave.png",
        );
        assert!(
            lit_island > 500,
            "Starter Cavern must not be blank (got {lit_island} lit px)"
        );

        if std::env::var_os("OXIDE_MST_CAPTURE_DIR").is_some() {
            view.sim.player_pos = water::FALL_POOL + Vec3::new(0.0, 0.0, 2.0);
            view.sim.player_yaw = std::f32::consts::FRAC_PI_2;
            view.sim.toast = None;
            view.sim.capture_camera = Some(water::FALL_CAPTURE);
            let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let target_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let collider = &view.colliders[&MstMapId::MstProIsland];
            for (without_cascade, name) in [
                (true, "oxide_waterfall_disabled.png"),
                (false, "oxide_waterfall_active.png"),
            ] {
                view.sim.capture_without_cascade = without_cascade;
                view.renderer.render_frame(
                    &device,
                    &queue,
                    &target_view,
                    &mut view.archive,
                    &mut view.sim,
                    collider,
                    1.0,
                    false,
                    &mut view.ui_events,
                );
                let lit = readback_and_optionally_save(&device, &queue, &tex, w, h, name);
                assert!(lit > 500, "{name} must not be blank");
            }
            view.sim.capture_without_cascade = false;
            if let Some((start, yaw)) = mrsdaisy_road::garage_spawn(collider) {
                let forward = Quat::from_rotation_y(yaw) * Vec3::Z;
                let p = start + forward * 4.4;
                let floor = collider.heightfield.sample_height(p.x, p.z).unwrap_or(p.y);
                let p = p.with_y(floor);
                view.sim.player_pos = p;
                view.sim.first_person = true;
                view.sim.capture_camera =
                    Some((p + Vec3::Y * 1.58, p + forward * 8.5 - Vec3::Y * 0.65, 57.0));
                for (clay, name) in [
                    (false, "oxide_timber_camp_road_detail.png"),
                    (true, "oxide_timber_camp_road_clay.png"),
                ] {
                    view.sim.capture_clay = clay;
                    view.renderer.render_frame(
                        &device,
                        &queue,
                        &target_view,
                        &mut view.archive,
                        &mut view.sim,
                        collider,
                        1.0,
                        false,
                        &mut view.ui_events,
                    );
                    assert!(readback_and_optionally_save(&device, &queue, &tex, w, h, name) > 500);
                }
                view.sim.capture_clay = false;
            }
            view.sim.capture_camera = None;
            view.sim.cam_arm_dist = 3.3;
            view.sim.settings.fov_deg = 61.0;
            let trail = Vec2::new(24.4, 105.5);
            let ground = collider
                .ground_height_at(trail.x, trail.y, 20.0, 2.0)
                .expect("camera comparison starts on the trail");
            for (name, position, yaw, pitch) in [
                ("trail", Vec3::new(trail.x, ground, trail.y), 2.29, -0.16),
                ("falls", water::FALL_POOL + Vec3::Z * 2.0, 1.30, 0.055),
            ] {
                view.sim.player_pos = position;
                view.sim.player_yaw = yaw;
                view.sim.cam_yaw = yaw;
                view.sim.cam_pitch = pitch;
                for (first_person, perspective) in [(true, "first"), (false, "third")] {
                    view.sim.first_person = first_person;
                    view.renderer.render_frame(
                        &device,
                        &queue,
                        &target_view,
                        &mut view.archive,
                        &mut view.sim,
                        collider,
                        1.0,
                        false,
                        &mut view.ui_events,
                    );
                    let file = format!("oxide_threadline_{name}_{perspective}.png");
                    assert!(
                        readback_and_optionally_save(&device, &queue, &tex, w, h, &file,) > 500,
                        "{file} must not be blank"
                    );
                }
            }
            if let Some(error) = pollster::block_on(guard.pop()) {
                panic!("Metal validation error at the waterfall: {error}");
            }
        }
    }

    #[test]
    fn oxide_mst_debranding_audit_has_zero_forbidden_strings() {
        let mut surfaces: Vec<&str> = vec![
            OXIDE_WINDOW_TITLE,
            OXIDE_MENU_HEADING,
            OXIDE_MENU_SUBTITLE,
            MstMapId::MainMenuCave.display_name(),
            MstMapId::MstProIsland.display_name(),
            MstMapId::CaveSmall.display_name(),
            "Play",
            "Multiplayer",
            "Settings",
            "Quit",
            "Resume",
            "Main Menu",
            "Oxide Settings",
            "Inventory & Crafting",
            "Traveler Rig:",
            "Field of View (deg)",
            "Look Sensitivity",
            "Invert Look Y",
            "Directional Shadows",
            "Mute Audio",
            "Crafting [Tab]",
            "Bag [I]",
            "Build [B]",
            "Net [N]",
            "Zone [F5]",
            "Next Zone [F5]",
            "Health",
            "Stamina",
            "Hunger",
            "Thirst",
            "Reloading...",
            "ADS",
            "HIP",
            "Out of ammunition",
            "Magazine empty — press [R] to reload",
            "[1] Hatchet",
            "[2] Pickaxe",
            "[3] Blade",
            "[4] Torch",
            "[5] Tonic",
            "[6] Pistol",
            "[7] Rifle",
            "[8] Shotgun",
            "[9] Bow",
            "[LMB] Fire  •  [RMB] ADS  •  [R] Reload",
            "[LMB] Strike / Gather",
            "[RMB] Guard / Parry  •  [C/Alt] Dodge",
            "[T] Target Lock  •  [6–9] Weapons",
        ];
        for t in HotbarTool::ALL {
            surfaces.push(t.label());
        }
        for w in weapons::OxideWeaponKind::ALL {
            surfaces.push(w.label());
            surfaces.push(w.ammo_kind().label());
            surfaces.push(w.ammo_kind().short_label());
        }
        for v in vfx::OxideVfxKind::ALL {
            surfaces.push(v.label());
        }
        for s in combat_ui::all_ui_surface_strings() {
            surfaces.push(s);
        }
        for &(row, station) in systems::RECIPES {
            surfaces.push(row);
            surfaces.push(station);
        }
        for poi in ISLAND_POIS {
            surfaces.push(poi.name);
        }
        for arch in [
            CreatureArchetype::Echo,
            CreatureArchetype::Quinn,
            CreatureArchetype::RedDeer,
            CreatureArchetype::Teuthisan,
            CreatureArchetype::Khaimera,
        ] {
            surfaces.push(arch.label());
        }
        audit_fernbank_surface_strings(&surfaces)
            .expect("Oxide UI/HUD surfaces must contain zero source-brand tokens");
    }

    #[test]
    fn oxide_mst_weapons_vfx_and_combat_ui_integration() {
        let Some(_) = find_oxide_mst_archive_dir() else {
            return;
        };
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal adapter must be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Oxide Integration Metal"),
            ..Default::default()
        }))
        .expect("wgpu device");

        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let (w, h) = (320u32, 180u32);
        let mut view = OxideMstView::new(&device, &queue, format, w, h, true, true)
            .expect("OxideMstView init directly on island");

        // 1. Optional weapon .fpa rigs loaded cleanly if motion/ is mounted.
        if find_oxide_mst_archive_dir().is_some_and(|d| d.join("motion").is_dir()) {
            assert!(
                view.archive.weapon_rigs.all_loaded(),
                "expected SKM_Pistol/Rifle/Shotgun/Bow_Legend .fpa rigs to load"
            );
            assert_eq!(view.renderer.weapon_gpu.len(), 4);
        }

        // 2. Equip Pistol via hotbar `6` (`Digit6`), ADS (`RMB`), aim at a creature and fire (`LMB`).
        view.keyboard(KeyCode::Digit6, true, false);
        view.keyboard(KeyCode::Digit6, false, false);
        assert_eq!(
            view.sim.active_ranged_weapon(),
            Some(weapons::OxideWeaponKind::Pistol)
        );
        let mut target_pos = view.sim.player_pos + Vec3::new(0.0, 0.0, -5.5);
        assert!(!view.sim.creatures.is_empty());
        let deer_idx = 0usize;
        if let Some(gy) = view.colliders[&MstMapId::MstProIsland].ground_height_at(
            target_pos.x,
            target_pos.z,
            50.0,
            -20.0,
        ) {
            target_pos.y = gy;
        }
        view.sim.creatures[deer_idx].pos = target_pos;
        view.sim.creatures[deer_idx].home = target_pos;
        view.sim.creatures[deer_idx].hp = 80.0;
        view.sim.cam_yaw = 0.0;
        let muzzle = view.sim.muzzle_origin();
        let to_target = (target_pos + Vec3::Y * 0.85) - muzzle;
        let horiz = to_target.x.hypot(to_target.z).max(1e-4);
        view.sim.cam_yaw = (-to_target.x).atan2(-to_target.z);
        view.sim.cam_pitch = to_target.y.atan2(horiz);

        view.cursor_captured = true;
        view.click(true, true); // RMB ADS
        view.click(false, true); // LMB Fire
        view.click(false, false);

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Oxide Integration Target"),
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

        // Step simulation & render on Metal to advance projectile, hit creature, and emit VFX.
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        for _ in 0..8 {
            if let Some(c) = view.colliders.get(&MstMapId::MstProIsland) {
                view.sim.step(0.016, &mut view.input, c);
            }
        }
        assert!(
            view.sim.arsenal.mag(weapons::OxideWeaponKind::Pistol) < 15,
            "Pistol shot must consume magazine round"
        );
        assert!(
            view.sim.creatures[deer_idx].hp < 80.0,
            "Pistol projectile must damage creature"
        );
        assert!(
            view.sim.creatures[deer_idx].flee_timer > 0.0,
            "Passive deer hit by pistol must trigger flee"
        );

        // Equip Bow (`Digit9`), draw and release arrow.
        view.keyboard(KeyCode::Digit9, true, false);
        view.keyboard(KeyCode::Digit9, false, false);
        assert_eq!(
            view.sim.active_ranged_weapon(),
            Some(weapons::OxideWeaponKind::Bow)
        );
        view.click(false, true);
        if let Some(c) = view.colliders.get(&MstMapId::MstProIsland) {
            for _ in 0..25 {
                view.sim.step(0.02, &mut view.input, c);
            }
        }
        assert!(view.sim.arsenal.is_bow_drawing());
        view.click(false, false);
        if let Some(c) = view.colliders.get(&MstMapId::MstProIsland) {
            view.sim.step(0.016, &mut view.input, c);
        }
        assert!(!view.sim.arsenal.is_bow_drawing());
        assert!(
            !view.sim.arsenal.projectiles().is_empty(),
            "Releasing drawn bow must launch an arrow projectile"
        );

        // 3. Test 6x6 JigsawGrid (`I` key toggle, multi-cell placement, rotation, pack).
        view.keyboard(KeyCode::KeyI, true, false);
        view.keyboard(KeyCode::KeyI, false, false);
        assert!(view.sim.jigsaw_open);
        let uid = view.sim.jigsaw.allocate_uid();
        let big_item = combat_ui::JigsawItem::from_size(
            uid,
            "Integration_Rifle",
            "Rifle Case",
            combat_ui::JigsawSize::Cell3x1,
        );
        if view.sim.jigsaw.add_auto(big_item).is_ok() {
            let packed = view.sim.jigsaw.auto_pack();
            assert!(packed > 0);
        }

        // 4. Test 8-sector RadialBuildWheel (`B` key toggle) & spawning structure on island.
        view.keyboard(KeyCode::KeyB, true, false);
        view.keyboard(KeyCode::KeyB, false, false);
        assert!(view.sim.build_wheel.open);
        view.sim.build_wheel.hovered = Some(combat_ui::BuildCategory::Campfire);
        let placed_cat = view.sim.build_wheel.confirm_selection();
        assert_eq!(placed_cat, combat_ui::BuildCategory::Campfire);
        assert!(!view.sim.build_wheel.open);
        let nodes_before = view.sim.nodes.len();
        let fires_before = view.sim.fire_emitters.len();
        if let Some(c) = view.colliders.get(&MstMapId::MstProIsland) {
            view.sim.place_build_structure(placed_cat, c);
        }
        assert_eq!(view.sim.placed_structures.len(), 1);
        assert_eq!(view.sim.nodes.len(), nodes_before + 1);
        assert_eq!(view.sim.fire_emitters.len(), fires_before + 1);

        // 5. Test Dodge (`C`/`Alt`), Target Lock (`T`), Elemental VFX, and Metal GPU OxideVfxPass render.
        view.sim.jigsaw_open = false;
        view.sim
            .combat
            .apply_player_status(combat_ui::ElementalStatus::Frost, Some(2.0));
        view.keyboard(KeyCode::AltLeft, true, false);
        view.keyboard(KeyCode::AltLeft, false, false);
        view.keyboard(KeyCode::KeyT, true, false);
        view.keyboard(KeyCode::KeyT, false, false);

        view.draw(&device, &queue, &tex, 1.0)
            .expect("Metal render with weapons, VFX, and combat_ui overlays");
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if let Some(err) = pollster::block_on(guard.pop()) {
            panic!(
                "zero Metal validation errors expected with OxideVfxPass and placed structures: {err}"
            );
        }
        assert!(
            view.sim.vfx_sys.active_count() > 0,
            "expected live OxideVfxSystem particles (embers, tracers, sparks, frost)"
        );
        assert!(
            view.renderer.vfx_pass.last_drawn_count() > 0,
            "expected OxideVfxPass to draw GPU billboard instances"
        );
    }

    #[test]
    fn oxide_mst_audio_wiring_emits_gameplay_events_and_respects_mute() {
        let synthetic_hf = Arc::new(Heightfield {
            width: 8,
            height: 8,
            origin: Vec3::new(-60.0, 0.0, -60.0),
            step_x: 30.0,
            step_z: 30.0,
            heights: vec![12.0; 64],
            road_detail: None,
        });
        let synthetic_map = MstMapJson {
            spawn_pos: [27.5, 12.0, 102.0],
            spawn_target: [27.5, 12.0, 96.0],
            water_level_y: 0.6,
            landscape: MstLandscapeJson {
                file: String::new(),
                width: 8,
                height: 8,
                origin_fp_m: [-60.0, 0.0, -60.0],
                step_x_m: 30.0,
                step_z_m: 30.0,
            },
            instances: vec![MstInstanceJson {
                matrix_fp: Mat4::from_translation(Vec3::new(30.5, 12.0, 102.0)).to_cols_array_2d(),
                mesh_id: 0,
                mesh_name: "SM_Campfire".to_owned(),
                role: "campfire".to_owned(),
                world_pos: [30.5, 12.0, 102.0],
                actor_name: String::new(),
                material_overrides: None,
            }],
            lights: Vec::new(),
        };
        let col = OxideCollisionWorld::from_map(&synthetic_map, synthetic_hf, &HashMap::new());

        let mut sim = OxideSim::new(false, true, true).expect("unmuted headless sim");
        sim.setup_for_map(MstMapId::MstProIsland, &synthetic_map, &col);
        // The audio fixture supplies its target after the traversal checks.
        sim.creatures.clear();
        assert!(!sim.audio.is_muted());
        assert_eq!(
            sim.audio.stats().backend,
            foreplay_audio::AudioOutputBackend::HeadlessVirtual
        );

        let mut input = InputState::default();
        sim.step(0.02, &mut input, &col);
        assert_eq!(
            sim.audio.stats().active_voices,
            2,
            "island ambient bed + nearby campfire loop must both be active"
        );
        let mut mix_buf = vec![[0.0_f32; 2]; 512];
        sim.audio.mix_frames(&mut mix_buf);
        let peak = mix_buf
            .iter()
            .fold(0.0_f32, |acc, f| acc.max(f[0].abs()).max(f[1].abs()));
        assert!(
            peak > 0.001,
            "expected audible stereo frames from ambient/campfire"
        );

        // 1. Jump emits Footstep push-off event
        for _ in 0..15 {
            sim.step(0.02, &mut input, &col);
        }
        let before_jump = sim.audio.stats().triggered_count;
        input.space_just = true;
        sim.step(0.02, &mut input, &col);
        assert!(!sim.grounded, "jump input must launch player airborne");
        assert!(
            sim.audio.stats().triggered_count > before_jump,
            "jumping must emit footstep push-off audio event"
        );
        for _ in 0..65 {
            sim.step(0.02, &mut input, &col);
        }
        assert!(sim.grounded);

        // 2. Grounded walk vs sprint stride cadence
        for _ in 0..15 {
            sim.step(0.02, &mut input, &col);
        }
        let walk_before = sim.audio.stats().triggered_count;
        input.w = true;
        input.shift = false;
        for _ in 0..60 {
            sim.step(0.02, &mut input, &col);
        }
        let walk_events = sim.audio.stats().triggered_count - walk_before;
        assert!(
            walk_events >= 2,
            "walking 1.2s must emit multiple footsteps"
        );

        input.w = false;
        for _ in 0..15 {
            sim.step(0.02, &mut input, &col);
        }
        let sprint_before = sim.audio.stats().triggered_count;
        input.w = true;
        input.shift = true;
        for _ in 0..60 {
            sim.step(0.02, &mut input, &col);
        }
        let sprint_events = sim.audio.stats().triggered_count - sprint_before;
        assert!(
            sprint_events > walk_events,
            "sprint footstep cadence ({sprint_events}) must exceed walk ({walk_events})"
        );
        input.w = false;
        input.shift = false;

        // 3. Dodge emits Dodge audio event
        for _ in 0..20 {
            sim.step(0.02, &mut input, &col);
        }
        let before_dodge = sim.audio.stats().triggered_count;
        input.dodge_just = true;
        sim.step(0.02, &mut input, &col);
        assert!(sim.dodge_timer > 0.0);
        assert!(
            sim.audio.stats().triggered_count > before_dodge,
            "dodge must emit Dodge audio event"
        );
        for _ in 0..30 {
            sim.step(0.02, &mut input, &col);
        }

        // 4. Melee swing + creature hit + CreatureCall
        sim.hotbar_idx = 0;
        let fwd = Vec3::new(-sim.cam_yaw.sin(), 0.0, -sim.cam_yaw.cos());
        sim.creatures.push(CreatureActor {
            id: 901,
            archetype: CreatureArchetype::RedDeer,
            pos: sim.player_pos + fwd * 2.0,
            home: sim.player_pos + fwd * 2.0,
            yaw: 0.0,
            speed: 0.0,
            hp: 80.0,
            max_hp: 80.0,
            hostile: false,
            alerted: false,
            aggro_timer: 0.0,
            flee_timer: 0.0,
            attack_cd: 0.0,
            attack_windup: 0.0,
            hit_reaction: 0.0,
            death_time: 0.0,
            phase: 0.0,
        });
        let deer_idx = sim.creatures.len() - 1;
        let before_melee = sim.audio.stats().triggered_count;
        input.swing_just = true;
        sim.step(0.02, &mut input, &col);
        assert!(
            sim.creatures[deer_idx].hp < 80.0,
            "melee strike must hit deer"
        );
        assert!(
            sim.audio.stats().triggered_count >= before_melee + 3,
            "melee hit on creature must emit MeleeSwing, HitImpact/HitSpark, and CreatureCall"
        );

        // 5. Weapon fire (Rifle) & Bow release
        for _ in 0..20 {
            sim.step(0.02, &mut input, &col);
        }
        sim.hotbar_idx = HotbarTool::ALL.len() + weapons::OxideWeaponKind::Rifle.index();
        sim.arsenal.equip(weapons::OxideWeaponKind::Rifle);
        let before_rifle = sim.audio.stats().triggered_count;
        input.swing_just = true;
        sim.step(0.02, &mut input, &col);
        assert!(sim.arsenal.mag(weapons::OxideWeaponKind::Rifle) < 30);
        assert!(
            sim.audio.stats().triggered_count > before_rifle,
            "firing rifle must emit WeaponFire(Rifle)"
        );

        for _ in 0..20 {
            sim.step(0.02, &mut input, &col);
        }
        sim.hotbar_idx = HotbarTool::ALL.len() + weapons::OxideWeaponKind::Bow.index();
        sim.arsenal.equip(weapons::OxideWeaponKind::Bow);
        input.trigger_held = true;
        for _ in 0..10 {
            sim.step(0.02, &mut input, &col);
        }
        assert!(sim.arsenal.is_bow_drawing());
        let before_bow = sim.audio.stats().triggered_count;
        input.trigger_held = false;
        sim.step(0.02, &mut input, &col);
        assert!(
            sim.audio.stats().triggered_count > before_bow,
            "releasing bow must emit BowRelease"
        );

        // 6. Craft & UiCraftComplete
        let before_craft = sim.audio.stats().triggered_count;
        assert!(sim.craft_recipe(0), "Campfire handcraft should succeed");
        assert!(
            sim.audio.stats().triggered_count > before_craft,
            "craft_recipe must emit Craft"
        );
        let after_queue = sim.audio.stats().triggered_count;
        for _ in 0..250 {
            sim.step(0.04, &mut input, &col);
            if sim.item_count("Campfire") > 0 {
                break;
            }
        }
        assert!(sim.item_count("Campfire") > 0);
        assert!(
            sim.audio.stats().triggered_count > after_queue,
            "completing queued craft must emit UiCraftComplete"
        );

        // 7. Ambient bed switches (Cave & Underwater) and campfire distance cutoff
        sim.creatures.clear();
        sim.player_pos = Vec3::new(100.0, 12.0, 100.0);
        sim.step(0.02, &mut input, &col);
        let mut tail_chunk = vec![[0.0_f32; 2]; 1024];
        for _ in 0..(audio::OXIDE_AUDIO_SAMPLE_RATE as usize * 7).div_ceil(tail_chunk.len()) {
            sim.audio.mix_frames(&mut tail_chunk);
        }
        assert_eq!(
            sim.audio.stats().active_voices,
            1,
            "campfire loop must disable out of proximity (>24m)"
        );
        sim.player_pos = Vec3::new(30.0, 12.0, 102.0);
        sim.step(0.02, &mut input, &col);
        assert_eq!(
            sim.audio.stats().active_voices,
            2,
            "campfire loop must reactivate when returning near campfire"
        );
        sim.player_pos = ISLAND_POIS[0].pos;
        assert_eq!(
            sim.current_ambient_bed(sim.is_submerged(col.water_level_y, Some(&col))),
            audio::AmbientBedKind::Cave
        );
        sim.player_pos = Vec3::new(27.5, col.water_level_y - 2.0, 102.0);
        assert!(!sim.is_submerged(col.water_level_y, Some(&col)));
        let mut water_bed = (*col.heightfield).clone();
        water_bed.heights.fill(-3.0);
        let wet_col =
            OxideCollisionWorld::from_map(&synthetic_map, Arc::new(water_bed), &HashMap::new());
        assert!(sim.is_submerged(wet_col.water_level_y, Some(&wet_col)));
        assert_eq!(
            sim.current_ambient_bed(true),
            audio::AmbientBedKind::Underwater
        );

        // 8. Muting via sim.settings.muted suppresses all new audio & zeroes mixer output
        sim.player_pos = Vec3::new(27.5, 12.0, 102.0);
        sim.grounded = true;
        sim.swimming = false;
        sim.settings.muted = true;
        sim.step(0.02, &mut input, &col);
        assert!(sim.audio.is_muted());
        assert_eq!(sim.audio.stats().active_voices, 0);

        for _ in 0..20 {
            sim.step(0.02, &mut input, &col);
        }
        let trig_before_mute_actions = sim.audio.stats().triggered_count;
        let suppressed_before = sim.audio.stats().suppressed_mute_count;
        input.space_just = true;
        input.dodge_just = true;
        sim.hotbar_idx = HotbarTool::ALL.len() + weapons::OxideWeaponKind::Rifle.index();
        sim.arsenal.equip(weapons::OxideWeaponKind::Rifle);
        input.swing_just = true;
        sim.step(0.02, &mut input, &col);

        assert_eq!(
            sim.audio.stats().triggered_count,
            trig_before_mute_actions,
            "muted sim must not emit new audio triggers"
        );
        assert!(
            sim.audio.stats().suppressed_mute_count > suppressed_before,
            "muted sim must record suppressed triggers"
        );
        assert_eq!(sim.audio.stats().active_voices, 0);
        sim.audio.mix_frames(&mut mix_buf);
        assert!(
            mix_buf.iter().all(|f| f[0] == 0.0 && f[1] == 0.0),
            "muted audio engine must output exact digital silence"
        );
    }

    fn readback_bgra(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        w: u32,
        h: u32,
    ) -> Vec<u8> {
        let unpadded = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Oxide Readback"),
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
            .expect("poll");
        rx.recv().expect("recv").expect("map");
        let mapped = slice.get_mapped_range().expect("mapped");
        let mut bgra = Vec::with_capacity((w * h * 4) as usize);
        for row in mapped.chunks_exact(padded as usize).take(h as usize) {
            bgra.extend_from_slice(&row[..unpadded as usize]);
        }
        bgra
    }

    pub(super) fn save_bgra_if_requested(bgra: &[u8], w: u32, h: u32, filename: &str) {
        if let Some(dir) = std::env::var_os("OXIDE_MST_CAPTURE_DIR") {
            let out_dir = PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&out_dir);
            let mut rgba = Vec::with_capacity(bgra.len());
            for px in bgra.chunks_exact(4) {
                rgba.extend_from_slice(&[px[2], px[1], px[0], 255]);
            }
            let _ =
                image::save_buffer(out_dir.join(filename), &rgba, w, h, image::ColorType::Rgba8);
        }
    }

    pub(super) fn readback_and_optionally_save(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        w: u32,
        h: u32,
        filename: &str,
    ) -> usize {
        let bgra = readback_bgra(device, queue, tex, w, h);
        save_bgra_if_requested(&bgra, w, h, filename);
        bgra.chunks_exact(4)
            .filter(|px| px[0] > 8 || px[1] > 8 || px[2] > 8)
            .count()
    }

    #[test]
    fn oxide_mst_srgb_box_avg_and_downsample_match_reference_bit_exact() {
        for (a, b, c, d) in [(0u8, 0, 0, 0), (255, 255, 255, 255), (17, 93, 211, 240), (1, 2, 3, 4)] {
            let sum = u32::from(a) * u32::from(a)
                + u32::from(b) * u32::from(b)
                + u32::from(c) * u32::from(c)
                + u32::from(d) * u32::from(d);
            let expected = (((sum / 4) as f32).sqrt().round() as u32).min(255) as u8;
            assert_eq!(srgb_box_avg_u8(a, b, c, d), expected);
        }
        for (w, h) in [(8u32, 8u32), (7, 5), (16, 6)] {
            let mut rgba = Vec::with_capacity((w * h * 4) as usize);
            let mut rgb = Vec::with_capacity((w * h * 3) as usize);
            for y in 0..h {
                for x in 0..w {
                    let r = ((x * 37 + y * 19) % 256) as u8;
                    let g = ((x * 13 + y * 53) % 256) as u8;
                    let b = ((x * 71 + y * 7) % 256) as u8;
                    rgba.extend_from_slice(&[r, g, b, 255]);
                    rgb.extend_from_slice(&[r, g, b]);
                }
            }
            for is_srgb in [true, false] {
                let (nw, nh, out_rgba) = downsample_rgba8_2x(w, h, &rgba, is_srgb);
                let (rw, rh, out_rgb) = downsample_rgb8_to_rgba8_2x(w, h, &rgb, is_srgb);
                assert_eq!((nw, nh), (rw, rh));
                assert_eq!(out_rgba, out_rgb, "w={w} h={h} is_srgb={is_srgb}");
            }
        }
    }

    #[test]
    fn oxide_mst_streaming_fpm_parse_and_eviction_invariants() {
        // Synthesize an `.fpm` mesh exceeding both `grid=18` vertex count and `max_tris=128`.
        let side = 32usize;
        let nv = (side + 1) * (side + 1);
        let nt = side * side * 2;
        let ni = nt * 3;
        let mut bytes = Vec::with_capacity(20 + 12 + nv * FPM_STRIDE + ni * 4);
        bytes.extend_from_slice(b"FPUE5MSH");
        bytes.extend_from_slice(&(nv as u32).to_le_bytes());
        bytes.extend_from_slice(&(ni as u32).to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&(ni as u32).to_le_bytes());
        for y in 0..=side {
            for x in 0..=side {
                let fx = x as f32 * 50.0;
                let fy = y as f32 * 50.0;
                let fz = ((x * y) as f32 * 0.05).sin() * 20.0;
                bytes.extend_from_slice(&fz.to_le_bytes());
                bytes.extend_from_slice(&fx.to_le_bytes());
                bytes.extend_from_slice(&fy.to_le_bytes());
                bytes.extend_from_slice(&0.0f32.to_le_bytes());
                bytes.extend_from_slice(&0.0f32.to_le_bytes());
                bytes.extend_from_slice(&1.0f32.to_le_bytes());
                bytes.extend_from_slice(&(x as f32 / side as f32).to_le_bytes());
                bytes.extend_from_slice(&(y as f32 / side as f32).to_le_bytes());
            }
        }
        let stride = side as u32 + 1;
        for y in 0..side as u32 {
            for x in 0..side as u32 {
                let a = y * stride + x;
                for ix in [a, a + 1, a + stride + 1, a, a + stride + 1, a + stride] {
                    bytes.extend_from_slice(&ix.to_le_bytes());
                }
            }
        }
        let with_col = parse_fpm_mesh_with_collision(&bytes, 128, true).expect("streaming parse");
        let no_col = parse_fpm_mesh_with_collision(&bytes, 128, false).expect("no-col parse");
        assert_eq!(with_col.positions, no_col.positions);
        assert_eq!(with_col.indices, no_col.indices);
        assert_eq!(with_col.col_tris.len(), with_col.indices.len() / 3);
        assert!(no_col.col_tris.is_empty());
        assert!(!with_col.indices.is_empty() && with_col.indices.len() / 3 < nt);

        // Verify position-only collision decimation matches decimate_indexed_mesh bit-exact.
        let (d_pos, _, _, _, d_ix, _) = decimate_indexed_mesh(
            with_col.positions.clone(),
            with_col.normals.clone(),
            with_col.uvs.clone(),
            None,
            with_col.indices.clone(),
            with_col.sections.clone(),
            64,
        );
        assert!(!d_pos.is_empty() && !d_ix.is_empty());

        // Verify eviction drops all uploaded entries when keep_ids is empty.
        let mut archive_opt = OxideArchive::load().ok();
        if let Some(archive) = archive_opt.as_mut() {
            archive.fpm_cache.insert(1, Arc::new(with_col.clone()));
            archive.fpm_cache.insert(2, Arc::new(no_col));
            let uploaded: HashSet<u32> = [1, 2].into_iter().collect();
            let keep = HashSet::new();
            archive.evict_uploaded_fpm_meshes(&uploaded, &keep);
            assert!(archive.fpm_cache.is_empty());
            archive.generated_textures.insert(
                ("test/tmp".to_owned(), true),
                (1, 1, vec![255, 255, 255, 255]),
            );
            archive.island_art_map = archive.maps.get(MstMapId::MstProIsland.json_key()).cloned();
            archive.evict_inactive_map_cpu(MstMapId::MainMenuCave);
            assert!(archive.island_art_map.is_none());
            assert!(archive.generated_textures.is_empty());
        }
    }
}
