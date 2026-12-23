// SPDX-License-Identifier: MPL-2.0
//! Shared data types and contracts for the Athenaion Aegean Open World (`6 km × 6 km`).

#![allow(dead_code)]

use bytemuck::{Pod, Zeroable};

/// Total world extent in meters: 6,000 m × 6,000 m (36 km², GTA-scale open world).
pub const WORLD_SIZE_M: f32 = 6000.0;
pub const WORLD_HALF_M: f32 = WORLD_SIZE_M * 0.5;

/// Spatial chunk size for streaming & frustum culling (meters).
pub const CHUNK_SIZE_M: f32 = 250.0;

/// Material IDs interpreted by `world.wgsl` analytical world-space PBR shader.
pub const MAT_TERRAIN: u32 = 0;
pub const MAT_LIMESTONE: u32 = 1;
pub const MAT_PLASTER: u32 = 2;
pub const MAT_TERRACOTTA: u32 = 3;
pub const MAT_COBBLE: u32 = 4;
pub const MAT_ASPHALT: u32 = 5;
pub const MAT_MARBLE: u32 = 6;
pub const MAT_GOLD: u32 = 7;
pub const MAT_WOOD: u32 = 8;
pub const MAT_FOLIAGE_OLIVE: u32 = 9;
pub const MAT_FOLIAGE_CYPRESS: u32 = 10;
pub const MAT_WATER_SEA: u32 = 11;
pub const MAT_WATER_FOUNTAIN: u32 = 12;
pub const MAT_CAR_PAINT: u32 = 13;
pub const MAT_CAR_GLASS: u32 = 14;
pub const MAT_CAR_METAL: u32 = 15;
pub const MAT_CAR_TIRE: u32 = 16;
pub const MAT_SKIN_CLOTH: u32 = 17;
pub const MAT_WINDOW_INTERIOR: u32 = 18;

/// Dynamic mesh IDs in `VehicleMeshBank::meshes()`.
pub const MESH_ID_SEDAN: u32 = 0;
pub const MESH_ID_COUPE: u32 = 1;
pub const MESH_ID_CLASSIC: u32 = 2;
pub const MESH_ID_AVATAR: u32 = 3;
pub const MESH_ID_WHEEL: u32 = 4;
pub const MESH_ID_PEDESTRIAN: u32 = 5;
pub const MESH_ID_YACHT: u32 = 6;
pub const MESH_ID_BOAT: u32 = 7;
pub const MESH_ID_TREE_A: u32 = 8;
pub const MESH_ID_TREE_B: u32 = 9;
pub const MESH_ID_SHRUB: u32 = 10;

/// Compact GPU vertex (48 bytes, 16-byte aligned) shared by procedural world & GLB vehicles.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct WorldVertex {
    pub pos: [f32; 3],
    pub ao: f32,
    pub normal: [f32; 3],
    pub seed: f32,
    /// RGB linear tint + material_id packed as float in `.w` (rounded in shader).
    pub color_mat: [f32; 4],
}

impl WorldVertex {
    #[inline]
    pub fn new(
        pos: [f32; 3],
        normal: [f32; 3],
        rgb: [f32; 3],
        mat_id: u32,
        ao: f32,
        seed: f32,
    ) -> Self {
        Self {
            pos,
            ao,
            normal,
            seed,
            color_mat: [rgb[0], rgb[1], rgb[2], mat_id as f32],
        }
    }
}

/// CPU mesh chunk ready for GPU upload.
#[derive(Debug, Clone, Default)]
pub struct MeshChunk {
    pub key: (i32, i32),
    pub center: [f32; 3],
    pub radius: f32,
    pub lod: u8,
    pub vertices: Vec<WorldVertex>,
    pub indices: Vec<u32>,
}

impl MeshChunk {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

/// Biome classification across the 6 km × 6 km Aegean map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Biome {
    AegeanSea,
    LagoonAndBeach,
    HarborPromenade,
    OldTownAlleys,
    AcropolisMassif,
    CoastalHighway,
    OliveCountryside,
    SnowyMountains,
}

impl Biome {
    pub fn label(self) -> &'static str {
        match self {
            Biome::AegeanSea => "Aegean Sea",
            Biome::LagoonAndBeach => "Turquoise Lagoon & Beach",
            Biome::HarborPromenade => "Athenaion Harbor",
            Biome::OldTownAlleys => "Athenaion Old Town",
            Biome::AcropolisMassif => "Acropolis Citadel",
            Biome::CoastalHighway => "Aegean Coastal Highway",
            Biome::OliveCountryside => "Attica Olive Countryside",
            Biome::SnowyMountains => "Mount Parnassus Ridge",
        }
    }
}

/// Oriented building lot emitted by the Tensor-Field + Jobard–Lefer city planner.
#[derive(Debug, Clone, Copy)]
pub struct BuildingLot {
    pub x: f32,
    pub z: f32,
    pub y_base: f32,
    pub width: f32,
    pub depth: f32,
    pub height: f32,
    pub rot_y: f32,
    pub floors: u8,
    pub style_seed: u32,
    pub is_palazzo: bool,
    pub has_courtyard: bool,
    pub district: u8, // 0 = old town, 1 = harbor, 2 = hillside villa, 3 = countryside farm
}

/// Fountain plaza descriptor in Old Town & Harbor squares.
#[derive(Debug, Clone, Copy)]
pub struct FountainPlaza {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub radius: f32,
    pub tiers: u8,
    pub seed: u32,
    pub name: &'static str,
}

/// Street polyline (either a contour street, downhill stepped alley, or coastal highway).
#[derive(Debug, Clone)]
pub struct StreetPolyline {
    pub points: Vec<[f32; 3]>,
    pub half_width: f32,
    pub kind: StreetKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreetKind {
    CoastalHighway,
    ContourStreet,
    SteppedAlley,
    CountryRoad,
}

/// Tree / flora placement descriptor.
#[derive(Debug, Clone, Copy)]
pub struct TreeInstance {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub scale: f32,
    pub rot_y: f32,
    pub kind: TreeKind,
    pub seed: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeKind {
    Cypress,
    Olive,
    Pine,
}

/// Boat placement descriptor in the harbor & Aegean bay.
#[derive(Debug, Clone, Copy)]
pub struct BoatPlacement {
    pub x: f32,
    pub z: f32,
    pub rot_y: f32,
    pub scale: f32,
    pub seed: f32,
}

/// Vehicle archetype (mapped to raingame GLBs with procedural fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VehicleKind {
    Sedan,
    Coupe,
    ClassicCar,
}

/// Vehicle spawn point.
#[derive(Debug, Clone, Copy)]
pub struct VehicleSpawn {
    pub pos: [f32; 3],
    pub yaw: f32,
    pub kind: VehicleKind,
    pub color: [f32; 3],
    pub is_traffic: bool,
    pub route_phase: f32,
}

/// Camera perspective mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMode {
    FirstPerson,
    ThirdPerson,
    DrivingChase,
    DrivingCockpit,
    DrivingHood,
}

impl CameraMode {
    pub fn label(self) -> &'static str {
        match self {
            CameraMode::FirstPerson => "1P On Foot",
            CameraMode::ThirdPerson => "3P On Foot",
            CameraMode::DrivingChase => "Driving (3P Chase)",
            CameraMode::DrivingCockpit => "Driving (1P Cockpit)",
            CameraMode::DrivingHood => "Driving (Hood Cam)",
        }
    }
}

/// Frame camera & environment uniform inputs passed to the renderer.
#[derive(Debug, Clone, Copy)]
pub struct CameraFrame {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub fov_y_rad: f32,
    pub near: f32,
    pub far: f32,
    pub time_sec: f32,
    pub sun_dir: [f32; 3],
    pub first_person: bool,
}

/// Dynamic rigid-body draw instance (cars, wheels, player avatar, boats).
#[derive(Debug, Clone, Copy)]
pub struct DynamicMeshDraw {
    pub mesh_id: u32,
    pub model_mat: [[f32; 4]; 4],
    pub tint: [f32; 4],
}

/// World-level statistics displayed in HUD and `--verify`.
#[derive(Debug, Clone, Default)]
pub struct WorldStats {
    pub world_size_m: f32,
    pub total_lots: usize,
    pub total_streets: usize,
    pub total_fountains: usize,
    pub total_trees: usize,
    pub total_vehicles: usize,
    pub total_chunks: usize,
    pub total_triangles: usize,
    pub fpck_v2_seed_bytes: usize,
}
