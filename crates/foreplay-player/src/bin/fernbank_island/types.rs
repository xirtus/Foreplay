// SPDX-License-Identifier: MPL-2.0
//! Shared types, constants, vertex formats, and zone contracts for Fernbank Island.

#![allow(dead_code)]

use bevy_math::{Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};

pub const ISLAND_SEED: u64 = 0x4645_524E_4241_4E4B; // "FERNBANK"
pub const ISLAND_RADIUS_M: f32 = 240.0;
pub const WORLD_RADIUS_M: f32 = 420.0;
pub const SEA_LEVEL_M: f32 = 0.0;
pub const PLATEAU_HEIGHT_M: f32 = 40.0;
pub const TUNNEL_RING_RADIUS_M: f32 = 272.0;
pub const TUNNEL_RING_Y_M: f32 = -7.5;
pub const TUNNEL_RADIUS_M: f32 = 4.2;

// Key landmark coordinates (Foreplay Y-up meters; +Z = North Highlands, -Z = South Coast, +X = East, -X = West)
pub const ALPINE_LAKE_POS: Vec3 = Vec3::new(0.0, 39.2, 58.0);
pub const WATERFALL_LIP_POS: Vec3 = Vec3::new(0.0, 39.0, 8.0);
pub const PLUNGE_POOL_POS: Vec3 = Vec3::new(0.0, 1.0, -32.0);
pub const SURF_COVE_POS: Vec3 = Vec3::new(-118.0, 0.0, -148.0);
pub const HARBOR_VILLAGE_POS: Vec3 = Vec3::new(96.0, 2.5, -112.0);
pub const OLD_TOWN_POS: Vec3 = Vec3::new(-96.0, 41.0, 62.0);
pub const LOOKOUT_SPIRE_POS: Vec3 = Vec3::new(108.0, 44.0, 74.0);
pub const BUNKER_DOOR_POS: Vec3 = Vec3::new(38.0, 3.5, -14.0);
pub const DARK_OPS_CORE_POS: Vec3 = Vec3::new(18.0, 4.0, 26.0);
pub const SDF_CAVE_POS: Vec3 = Vec3::new(-32.0, 3.0, 28.0);
pub const OBS_DOME_SW_POS: Vec3 = Vec3::new(-192.0, TUNNEL_RING_Y_M, -192.0);
pub const OBS_DOME_SE_POS: Vec3 = Vec3::new(192.0, TUNNEL_RING_Y_M, -192.0);

/// Material IDs decoded in the procedural world-space PBR WGSL shader.
pub const MAT_SAND: u32 = 0;
pub const MAT_GRASS_MOSS: u32 = 1;
pub const MAT_BASALT_CLIFF: u32 = 2;
pub const MAT_ASPHALT_ROAD: u32 = 3;
pub const MAT_LIMESTONE_WALL: u32 = 4;
pub const MAT_TERRACOTTA_ROOF: u32 = 5;
pub const MAT_TIMBER_DOCK: u32 = 6;
pub const MAT_DARK_GUNMETAL: u32 = 7;
pub const MAT_EMISSIVE_CYAN: u32 = 8;
pub const MAT_EMISSIVE_AMBER: u32 = 9;
pub const MAT_EMISSIVE_CRIMSON: u32 = 10;
pub const MAT_FOLIAGE_PALM: u32 = 11;
pub const MAT_FOLIAGE_PINE: u32 = 12;
pub const MAT_COBBLESTONE: u32 = 13;
pub const MAT_VEHICLE_PAINT: u32 = 14;
pub const MAT_CHARACTER_SKIN: u32 = 15;
pub const MAT_SPIDER_CHITIN: u32 = 16;
pub const MAT_WEATHERED_ROCK: u32 = 17;
pub const MAT_CAUSEWAY_PAVEMENT: u32 = 18;
pub const MAT_MOUNTED_VEHICLE: u32 = 19;
pub const MAT_WILDFLOWER: u32 = 27;
pub const MAT_TRAIL_EARTH: u32 = 28;

/// Unified PBR vertex for all static/dynamic solid meshes (52 bytes).
///
/// `wetness` carries the persistent pore/moisture layer. `film` is the fast
/// surface-film layer used by the Surf Cove sand material (`MAT_SWASH_BEACH`);
/// every other material leaves it at the default 0 and keeps its old shading.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct IslandVertex {
    pub position: [f32; 3],
    pub material_id: u32,
    pub normal: [f32; 3],
    pub wetness: f32,
    pub uv: [f32; 2],
    pub ao: f32,
    pub tint_pack: u32, // RGBA8 packed vertex tint (0xFFFF_FFFF = white)
    pub film: f32,
}

impl IslandVertex {
    pub fn new(
        pos: Vec3,
        normal: Vec3,
        material_id: u32,
        uv: Vec2,
        wetness: f32,
        ao: f32,
        rgba: [u8; 4],
    ) -> Self {
        let tint_pack = u32::from_le_bytes(rgba);
        Self {
            position: pos.to_array(),
            material_id,
            normal: normal.normalize_or_zero().to_array(),
            wetness,
            uv: uv.to_array(),
            ao,
            tint_pack,
            film: 0.0,
        }
    }

    /// Set the fast surface-film layer without touching the pore wetness.
    pub fn with_film(mut self, film: f32) -> Self {
        self.film = film;
        self
    }
}

/// Water / translucent glass vertex (40 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TranslucentVertex {
    pub position: [f32; 3],
    pub kind: u32, // 0 = ocean/lagoon, 1 = river/lake, 2 = waterfall curtain, 3 = underwater glass tunnel, 4 = barrel wave
    pub normal: [f32; 3],
    pub foam: f32,
    pub uv: [f32; 2],
}

/// Per-instance transform + tint for dynamic entities (cars, boats, NPCs, spiders, sharks, surfboards).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct DynamicInstance {
    pub model_col0: [f32; 4],
    pub model_col1: [f32; 4],
    pub model_col2: [f32; 4],
    pub model_col3: [f32; 4],
    pub color: [f32; 4],
    pub material_id: u32,
    pub _pad: [u32; 3],
}

/// Internal `_pad[1]` tag marking `_pad[0]` as an explicit renderer prop slot.
pub(super) const INSTANCE_SLOT_TAG_EXPLICIT: u32 = 1;
/// Internal `_pad[1]` tag marking an instance produced by `IslandState::build_dynamic_instances()`.
pub(super) const INSTANCE_SLOT_TAG_BUILTIN: u32 = 2;

impl DynamicInstance {
    /// Tag this instance to render using custom prop slot `custom_slot` (matching
    /// `IslandState::upload_custom_prop`).
    #[must_use]
    pub const fn with_custom_slot(mut self, custom_slot: usize) -> Self {
        self._pad = [
            (super::CUSTOM_PROP_SLOT_BASE + custom_slot) as u32,
            INSTANCE_SLOT_TAG_EXPLICIT,
            0,
        ];
        self
    }

    /// Tag this instance to render using an explicit renderer prop slot index.
    #[must_use]
    pub const fn with_prop_slot(mut self, slot: usize) -> Self {
        self._pad = [slot as u32, INSTANCE_SLOT_TAG_EXPLICIT, 0];
        self
    }
}

/// Unified fluid query result shared by ocean, barrel surf, river, plunge pool, and alpine lake.
#[derive(Clone, Copy, Debug)]
pub struct FluidSample {
    pub height: f32,
    pub normal: Vec3,
    pub flow_velocity: Vec3,
    pub foam_density: f32,
    pub depth: f32,
    pub in_dry_tunnel: bool,
}

/// Active player locomotion / gameplay mode (seamless live hot-swap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayMode {
    OnFoot3P,
    VoyagerFPS1P,
    Surfing,
    Driving,
    Boating,
    Wingsuit,
}

impl PlayMode {
    pub fn label(self) -> &'static str {
        match self {
            PlayMode::OnFoot3P => "EXPLORE 3P",
            PlayMode::VoyagerFPS1P => "TACTICAL 1P",
            PlayMode::Surfing => "SURFING",
            PlayMode::Driving => "DRIVING",
            PlayMode::Boating => "BOATING",
            PlayMode::Wingsuit => "WINGSUIT",
        }
    }
}

/// Active weather state driven from the NE Weather Spire or shortcut key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeatherPreset {
    CoastalSun,
    GoldenHour,
    TropicalStorm,
}

impl WeatherPreset {
    pub fn label(self) -> &'static str {
        match self {
            WeatherPreset::CoastalSun => "Coastal Sun",
            WeatherPreset::GoldenHour => "Golden Hour",
            WeatherPreset::TropicalStorm => "Tropical Storm",
        }
    }

    pub fn next(self) -> Self {
        match self {
            WeatherPreset::CoastalSun => WeatherPreset::GoldenHour,
            WeatherPreset::GoldenHour => WeatherPreset::TropicalStorm,
            WeatherPreset::TropicalStorm => WeatherPreset::CoastalSun,
        }
    }
}

/// Camera frame passed from gameplay/capture to the wgpu renderer.
#[derive(Clone, Copy, Debug)]
pub struct CameraFrame {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_deg: f32,
    pub near: f32,
    pub far: f32,
    pub underwater: bool,
    pub inside_tunnel: bool,
    pub inside_bunker: bool,
}

/// Compact HUD snapshot rendered cleanly with Fernbank identity.
#[derive(Clone, Debug)]
pub struct HudSnapshot {
    pub mode: PlayMode,
    pub weather: WeatherPreset,
    pub zone_name: String,
    pub speed_mps: f32,
    pub altitude_m: f32,
    pub health: f32,
    pub stamina: f32,
    pub surf_score: u32,
    pub surf_combo: u32,
    pub surf_in_tube: bool,
    pub surf_balance: f32,
    pub surface_kind: String,
    pub active_npc_name: Option<String>,
    pub active_npc_line: Option<String>,
    pub interaction_prompt: Option<String>,
    pub power_restored: bool,
    pub spiders_cleared: u32,
    pub weapon_name: String,
    pub ammo_mag: u16,
    pub ammo_reserve: u32,
    pub player_xz: Vec2,
    pub player_yaw: f32,
}

/// Pack RGBA bytes into a `Vec4` color.
pub fn rgba_u8(r: u8, g: u8, b: u8, a: u8) -> [u8; 4] {
    [r, g, b, a]
}

/// Pack a `Vec4` into `[f32; 4]`.
pub fn vec4_arr(v: Vec4) -> [f32; 4] {
    v.to_array()
}
