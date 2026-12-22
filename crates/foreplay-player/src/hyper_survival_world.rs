// SPDX-License-Identifier: MPL-2.0
//! Pure-`std` runtime parser and embedded fallback anchors for the Hyper
//! survival/save showcase worlds inside `scene/world.json`.
//!
//! Extracts exact actor placements, navigation anchors, pickups, structures,
//! child-level (`LevelInstance`) compositions, and partition bounds for:
//! - `Map_Save_WorldPartition` (`id = 8873`, `3,723` actors)
//! - `Map_Save_Cave_Blockout` (`id = 8872`, `39` actors)
//! - `LI_HyperVillage_Example` (`id = 1904`, `18` actors) & `LI_HyperVillage_02_Example` (`id = 1903`, `18` actors)
//! - `Map_GDS-C_Showcase` (`id = 9446`, `326` actors) + `LI_Level_Instance_Manager` (`id = 1907`, `63` actors)
//!
//! ## Coordinate System Convention (`UE cm Z-up` -> `Foreplay m Y-up`)
//! Matches `crates/foreplay-player/src/hyper.rs`:
//! - Foreplay position in meters: `[UE.Y * 0.01, UE.Z * 0.01, -UE.X * 0.01]`
//! - Foreplay scale components: `[UE.ScaleY, UE.ScaleZ, UE.ScaleX]`
//! - Foreplay forward yaw in radians: `atan2(fp_forward.x, -fp_forward.z)`
//!   (`0.0` faces `-Z` / UE `+X`; `+PI / 2` faces `+X` / UE `+Y`).

use std::{collections::BTreeMap, error::Error, fmt, fs::File, io::Read, path::Path};

/// Default repository-relative path to the mounted Hyper `world.json` archive.
pub const DEFAULT_WORLD_JSON_PATH: &str =
    "port_mounts/port-archives/hyper-gamedev-suite/scene/world.json";

/// Expected schema identifier for `world.json`.
pub const WORLD_SCHEMA: &str = "foreplay.mounted_world/1";

/// Map ID for `LI_HyperVillage_02_Example` (`18` actors).
pub const MAP_ID_VILLAGE_02: u32 = 1903;
/// Map ID for `LI_HyperVillage_Example` (`18` actors).
pub const MAP_ID_VILLAGE_01: u32 = 1904;
/// Map ID for `LI_Level_Instance_Manager` (`63` actors), which places `LI_HyperVillage_Example`.
pub const MAP_ID_LEVEL_INSTANCE_MANAGER: u32 = 1907;
/// Map ID for `Map_Save_Cave_Blockout` (`39` actors).
pub const MAP_ID_CAVE_BLOCKOUT: u32 = 8872;
/// Map ID for `Map_Save_WorldPartition` (`3,723` actors).
pub const MAP_ID_WORLD_PARTITION: u32 = 8873;
/// Map ID for `LI_Save` (`105` actors).
pub const MAP_ID_LI_SAVE: u32 = 8875;
/// Map ID for `Map_GDS-C_Showcase` (`326` actors).
pub const MAP_ID_SHOWCASE: u32 = 9446;

/// Expected actor count in `Map_Save_WorldPartition`.
pub const EXPECTED_WORLD_PARTITION_ACTORS: usize = 3723;
/// Expected actor count in `Map_Save_Cave_Blockout`.
pub const EXPECTED_CAVE_BLOCKOUT_ACTORS: usize = 39;
/// Expected actor count in `LI_HyperVillage_Example` and `LI_HyperVillage_02_Example`.
pub const EXPECTED_VILLAGE_EXAMPLE_ACTORS: usize = 18;
/// Expected actor count in `Map_GDS-C_Showcase`.
pub const EXPECTED_SHOWCASE_ACTORS: usize = 326;

/// Engine primitive cube mesh ID (`/engine/basicshapes/cube`, centered `[-50..50]` cm).
pub const MESH_ID_BASIC_CUBE: u32 = 1_000_001;
/// Level prototyping cube mesh ID (`sm_cube`, corner-origined `[0..100]` cm).
pub const MESH_ID_PROTOTYPE_CUBE: u32 = 7172;

const MAX_WORLD_JSON_BYTES: usize = 128 << 20;
const MAX_JSON_DEPTH: usize = 128;
const MAX_CHAIN_DEPTH: usize = 128;

// ============================================================================
// Public Coordinate & Transform Types
// ============================================================================

/// Convert Unreal Engine centimeter Z-up coordinates to Foreplay meter Y-up coordinates.
#[inline]
#[must_use]
pub const fn ue_cm_to_foreplay_m(ue_cm: [f32; 3]) -> [f32; 3] {
    [ue_cm[1] * 0.01, ue_cm[2] * 0.01, -ue_cm[0] * 0.01]
}

/// Convert Foreplay meter Y-up coordinates back to Unreal Engine centimeter Z-up coordinates.
#[inline]
#[must_use]
pub const fn foreplay_m_to_ue_cm(fp_m: [f32; 3]) -> [f32; 3] {
    [-fp_m[2] * 100.0, fp_m[0] * 100.0, fp_m[1] * 100.0]
}

/// Permute Unreal Engine `[sx, sy, sz]` local scale components into Foreplay `[X, Y, Z]` order.
#[inline]
#[must_use]
pub const fn ue_scale_to_foreplay(ue_scale: [f32; 3]) -> [f32; 3] {
    [ue_scale[1], ue_scale[2], ue_scale[0]]
}

/// Evaluated world-space transform converted into Foreplay Y-up meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldTransformMeters {
    /// World position `[x, y, z]` in Foreplay meters (Y-up).
    pub position_m: [f32; 3],
    /// Heading yaw around Foreplay `+Y` in radians (`0.0` = `-Z` / UE `+X`, `+PI/2` = `+X` / UE `+Y`).
    pub yaw_rad: f32,
    /// Pitch angle in radians (`asin(fp_forward.y)`).
    pub pitch_rad: f32,
    /// Forward unit vector in Foreplay Y-up space.
    pub forward_fp: [f32; 3],
    /// Up unit vector in Foreplay Y-up space.
    pub up_fp: [f32; 3],
    /// Scale mapped to Foreplay axes `[UE.ScaleY, UE.ScaleZ, UE.ScaleX]`.
    pub scale_fp: [f32; 3],
    /// Raw UE position `[x, y, z]` in centimeters for provenance/debugging.
    pub ue_position_cm: [f32; 3],
    /// Raw UE scale `[sx, sy, sz]`.
    pub ue_scale: [f32; 3],
}

impl WorldTransformMeters {
    /// Identity transform at the origin in Foreplay meters.
    pub const IDENTITY: Self = Self {
        position_m: [0.0, 0.0, 0.0],
        yaw_rad: 0.0,
        pitch_rad: 0.0,
        forward_fp: [0.0, 0.0, -1.0],
        up_fp: [0.0, 1.0, 0.0],
        scale_fp: [1.0, 1.0, 1.0],
        ue_position_cm: [0.0, 0.0, 0.0],
        ue_scale: [1.0, 1.0, 1.0],
    };

    /// Construct from an exact UE position (cm), UE rotation `[pitch, yaw, roll]` (deg), and UE scale.
    #[must_use]
    pub fn from_ue_trs(ue_pos_cm: [f32; 3], ue_rot_deg: [f32; 3], ue_scale: [f32; 3]) -> Self {
        let link = ChainStepCm {
            pos_cm: ue_pos_cm,
            rot_deg: ue_rot_deg,
            scale: ue_scale,
            absolute: 0,
        };
        FrameCm::IDENTITY
            .follow(&[link])
            .unwrap_or(FrameCm::IDENTITY)
            .to_foreplay_meters()
    }

    /// Return `true` if all components of this transform are finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.position_m.iter().all(|v| v.is_finite())
            && self.yaw_rad.is_finite()
            && self.pitch_rad.is_finite()
            && self.forward_fp.iter().all(|v| v.is_finite())
            && self.up_fp.iter().all(|v| v.is_finite())
            && self.scale_fp.iter().all(|v| v.is_finite())
            && self.ue_position_cm.iter().all(|v| v.is_finite())
            && self.ue_scale.iter().all(|v| v.is_finite())
    }
}

/// Axis-aligned 3D bounding box in Foreplay Y-up meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldBoundsMeters {
    /// Minimum corner `[x, y, z]` in meters.
    pub min_m: [f32; 3],
    /// Maximum corner `[x, y, z]` in meters.
    pub max_m: [f32; 3],
}

impl WorldBoundsMeters {
    /// Sentinel empty bounds (`+inf` min, `-inf` max) for accumulation.
    pub const EMPTY: Self = Self {
        min_m: [f32::INFINITY; 3],
        max_m: [f32::NEG_INFINITY; 3],
    };

    /// Zero-size bounds centered at the world origin.
    pub const ZERO: Self = Self {
        min_m: [0.0; 3],
        max_m: [0.0; 3],
    };

    /// Construct bounds directly from `min_m` and `max_m`.
    #[must_use]
    pub const fn new(min_m: [f32; 3], max_m: [f32; 3]) -> Self {
        Self { min_m, max_m }
    }

    /// Expand bounds in-place to include `point_m` if finite.
    pub fn expand_point(&mut self, point_m: [f32; 3]) {
        if !point_m.iter().all(|v| v.is_finite()) {
            return;
        }
        for i in 0..3 {
            if point_m[i] < self.min_m[i] {
                self.min_m[i] = point_m[i];
            }
            if point_m[i] > self.max_m[i] {
                self.max_m[i] = point_m[i];
            }
        }
    }

    /// Finalize accumulated bounds, replacing an untouched `EMPTY` accumulator with `ZERO`.
    #[must_use]
    pub fn finish(self) -> Self {
        if self.is_valid() { self } else { Self::ZERO }
    }

    /// Return `true` when bounds are finite and `min_m <= max_m` on all axes.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.min_m.iter().all(|v| v.is_finite())
            && self.max_m.iter().all(|v| v.is_finite())
            && self.min_m[0] <= self.max_m[0]
            && self.min_m[1] <= self.max_m[1]
            && self.min_m[2] <= self.max_m[2]
    }

    /// Center `[x, y, z]` in Foreplay meters.
    #[must_use]
    pub fn center_m(&self) -> [f32; 3] {
        [
            0.5 * (self.min_m[0] + self.max_m[0]),
            0.5 * (self.min_m[1] + self.max_m[1]),
            0.5 * (self.min_m[2] + self.max_m[2]),
        ]
    }

    /// Full span `[dx, dy, dz]` in Foreplay meters.
    #[must_use]
    pub fn size_m(&self) -> [f32; 3] {
        [
            (self.max_m[0] - self.min_m[0]).max(0.0),
            (self.max_m[1] - self.min_m[1]).max(0.0),
            (self.max_m[2] - self.min_m[2]).max(0.0),
        ]
    }

    /// Return `true` if `pos_m` lies inside the horizontal XZ footprint.
    #[must_use]
    pub fn contains_xz(&self, pos_m: [f32; 3]) -> bool {
        pos_m[0] >= self.min_m[0]
            && pos_m[0] <= self.max_m[0]
            && pos_m[2] >= self.min_m[2]
            && pos_m[2] <= self.max_m[2]
    }
}

// ============================================================================
// Public Domain Types
// ============================================================================

/// Error returned when loading or parsing `world.json` fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HyperWorldLoadError {
    /// Filesystem I/O failure.
    Io(String),
    /// Input exceeded the 128 MiB safety limit.
    Oversized(String),
    /// Malformed JSON syntax or unexpected type.
    Json(String),
    /// Schema/provenance mismatch or missing required map.
    InvalidWorld(String),
}

impl fmt::Display for HyperWorldLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "I/O error reading world.json: {msg}"),
            Self::Oversized(msg) => write!(f, "world.json exceeds size budget: {msg}"),
            Self::Json(msg) => write!(f, "JSON parse error in world.json: {msg}"),
            Self::InvalidWorld(msg) => write!(f, "Invalid world.json structure: {msg}"),
        }
    }
}

impl Error for HyperWorldLoadError {}

/// Indicates whether [`HyperSurvivalWorldData`] came from disk or the compiled-in fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorldDataSource {
    /// Parsed directly from `scene/world.json`.
    MountedWorldJson,
    /// Deterministic embedded snapshot used when `world.json` is not mounted.
    EmbeddedFallback,
}

/// Semantic category for navigable spawn/portal/info anchors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NavigationAnchorKind {
    /// Standard `PlayerStart` actor.
    PlayerStart,
    /// `BP_PlayerStart_TransferPlayerToLevel_C` tagged arrival pad.
    TransferArrival,
    /// `BP_TransferPlayerToLevel_Base_C` interactive transfer portal/gate.
    TransferGate,
    /// `BP_Teleport_Location_C` showcase teleport pad.
    TeleportLocation,
    /// `BP_FastTravel_Preset_C` discoverable fast-travel beacon.
    FastTravelPreset,
    /// `BP_InformationPoint_C` kiosk / exhibit signpost.
    InformationPoint,
    /// `BP_Respawn_Location_OpenWorld_C` respawn pad.
    RespawnLocation,
}

/// Navigable arrival, transfer gate, fast-travel beacon, or information point.
#[derive(Debug, Clone, PartialEq)]
pub struct NavigationAnchor {
    /// Authored actor name.
    pub name: String,
    /// Unreal Blueprint/native class name.
    pub class_name: String,
    /// 32-hex actor GUID.
    pub guid: String,
    /// File-local export id.
    pub actor_id: u32,
    /// Owning package id.
    pub owner_id: u32,
    /// Map id where this anchor lives.
    pub map_id: u32,
    /// Anchor role.
    pub kind: NavigationAnchorKind,
    /// Spawn/arrival tag from `actor.start`, `fields["Spawn Tag"]`, or `fields["PlayerStartTag"]`.
    pub start_tag: Option<String>,
    /// Optional interaction prompt text extracted from `fields["Interact Text"]`.
    pub interact_text: Option<String>,
    /// Unreal actor tags.
    pub tags: Vec<String>,
    /// Converted transform in Foreplay Y-up meters.
    pub transform: WorldTransformMeters,
}

/// Item pickup placement extracted from `BP_Pickup_Base_C` (or `actor.pickup`).
#[derive(Debug, Clone, PartialEq)]
pub struct WorldPickupAnchor {
    /// Authored actor name.
    pub name: String,
    /// Unreal class name.
    pub class_name: String,
    /// Actor GUID.
    pub guid: String,
    /// File-local export id.
    pub actor_id: u32,
    /// Owning package id.
    pub owner_id: u32,
    /// 24-hex item identifier.
    pub item_id: String,
    /// DataTable row name (e.g. `"Wooden_Log"`).
    pub row_name: String,
    /// Stack quantity.
    pub quantity: u32,
    /// Static mesh id on the first visible part (`0` if none).
    pub mesh_id: u32,
    /// Static mesh asset path.
    pub mesh_source: String,
    /// Actor tags.
    pub tags: Vec<String>,
    /// Converted world transform in Foreplay meters.
    pub transform: WorldTransformMeters,
}

/// Semantic category for non-navigation structural/prop actors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StructureCategory {
    /// Room floor, walls, or structural blockout geometry.
    Architecture,
    /// Exhibit plinth, panel, cornice, accent bar, or village display geometry.
    ExhibitDisplay,
    /// Interactive `BP_ChangeColor_Box_C` cube.
    InteractiveColorBox,
    /// Portal frame / gate doors / gateway arch.
    PortalFrame,
    /// General prop or environment volume.
    EnvironmentProp,
    /// Landscape, PCG volume, or minimap region actor.
    LandscapeOrVolume,
    /// Showcase bus shelter or regional gateway.
    ShowcaseGateway,
    /// `LevelInstance` reference pointing to a child map.
    LevelInstanceRef,
}

/// Renderable mesh component attachment (`actor.parts[]`) in Foreplay meters.
#[derive(Debug, Clone, PartialEq)]
pub struct WorldPartPlacement {
    /// Part component export id.
    pub part_id: u32,
    /// Mounted mesh id (`0` if unresolved engine primitive).
    pub mesh_id: u32,
    /// Source asset path (lowercased).
    pub source: String,
    /// Mounted material slot ids.
    pub materials: Vec<u32>,
    /// Whether collision is enabled on this part.
    pub collision: bool,
    /// Whether the part is hidden in game.
    pub hidden: bool,
    /// Instance count (`1` for non-instanced parts, or `instances.len()` when instanced).
    pub instance_count: usize,
    /// Evaluated world transform of this part in Foreplay meters.
    pub transform: WorldTransformMeters,
}

/// Placed structure, architectural block, or prop in Foreplay meters.
#[derive(Debug, Clone, PartialEq)]
pub struct WorldStructureAnchor {
    /// Authored actor name.
    pub name: String,
    /// Unreal class name.
    pub class_name: String,
    /// Actor GUID.
    pub guid: String,
    /// File-local export id.
    pub actor_id: u32,
    /// Owning package id.
    pub owner_id: u32,
    /// Structural classification.
    pub category: StructureCategory,
    /// Actor tags.
    pub tags: Vec<String>,
    /// Actor `hidden` flag.
    pub hidden: bool,
    /// Child level id (`0` when not a `LevelInstance`).
    pub child_map_id: u32,
    /// Actor world transform in Foreplay meters.
    pub transform: WorldTransformMeters,
    /// Attached mesh parts.
    pub parts: Vec<WorldPartPlacement>,
}

impl WorldStructureAnchor {
    /// If the primary part is a centered `BasicShapes/Cube` (`mesh_id == 1_000_001`),
    /// returns `(center_m, half_extents_m, yaw_rad)` ready for `push_box` / `ArenaPropBox`.
    #[must_use]
    pub fn unit_cube_box_m(&self) -> Option<([f32; 3], [f32; 3], f32)> {
        let part = self.parts.first()?;
        if part.mesh_id != MESH_ID_BASIC_CUBE && !part.source.ends_with("/basicshapes/cube") {
            return None;
        }
        let s = part.transform.scale_fp;
        Some((
            part.transform.position_m,
            [s[0].abs() * 0.5, s[1].abs() * 0.5, s[2].abs() * 0.5],
            part.transform.yaw_rad,
        ))
    }

    /// Returns `(center_m, half_extents_m, yaw_rad)` for either centered `BasicShapes/Cube`
    /// (`mesh_id == 1_000_001`, bounds `[-0.5..0.5]`) or `LevelPrototyping/Meshes/SM_Cube`
    /// (`mesh_id == 7172`, bounds `[0..1]`).
    #[must_use]
    pub fn render_box_m(&self) -> Option<([f32; 3], [f32; 3], f32)> {
        if let Some(cube) = self.unit_cube_box_m() {
            return Some(cube);
        }
        let part = self.parts.first()?;
        if part.mesh_id != MESH_ID_PROTOTYPE_CUBE
            && !part.source.ends_with("/levelprototyping/meshes/sm_cube")
        {
            return None;
        }
        let t = &part.transform;
        let half = [
            t.scale_fp[0].abs() * 0.5,
            t.scale_fp[1].abs() * 0.5,
            t.scale_fp[2].abs() * 0.5,
        ];
        // SM_Cube local origin is at [0, 0, 0]..[1, 1, 1] m in UE (+X,+Y,+Z).
        // In Foreplay (+X = UE +Y, +Y = UE +Z, -Z = UE +X), its center shifts by half-extent along local axes.
        let (sy, cy) = t.yaw_rad.sin_cos();
        let right_x = cy;
        let right_z = sy;
        let fwd_x = sy;
        let fwd_z = -cy;
        let dx = t.scale_fp[0] * 0.5;
        let dy = t.scale_fp[1] * 0.5;
        let dz = t.scale_fp[2] * 0.5;
        let center = [
            t.position_m[0] + right_x * dx + fwd_x * dz,
            t.position_m[1] + dy,
            t.position_m[2] + right_z * dx + fwd_z * dz,
        ];
        Some((center, half, t.yaw_rad))
    }
}

/// Compact placement entry for each `BP_ChangeColor_Box_C` actor (`3,580` in `Map_Save_WorldPartition`).
#[derive(Debug, Clone, PartialEq)]
pub struct ColorBoxPlacement {
    /// Authored actor name.
    pub name: String,
    /// Actor GUID.
    pub guid: String,
    /// File-local export id.
    pub actor_id: u32,
    /// Owning package id.
    pub owner_id: u32,
    /// `true` when tagged `"PCG Generated Actor"`.
    pub pcg_generated: bool,
    /// Material ids from the primary cube part.
    pub material_ids: Vec<u32>,
    /// Converted world transform in Foreplay meters.
    pub transform: WorldTransformMeters,
}

/// Metadata for a `LandscapeStreamingProxy` tile in `Map_Save_WorldPartition` (`64` tiles).
#[derive(Debug, Clone, PartialEq)]
pub struct LandscapeProxyAnchor {
    /// Proxy actor name (e.g. `"LandscapeStreamingProxy_6_5_0"`).
    pub name: String,
    /// Actor GUID.
    pub guid: String,
    /// File-local export id.
    pub actor_id: u32,
    /// Owning package id.
    pub owner_id: u32,
    /// `SectionBase` quad coordinates when present in `fields`.
    pub section_base: Option<[i32; 2]>,
    /// `GridSize` in quads (`252` in `Map_Save_WorldPartition`).
    pub grid_size: u32,
    /// Proxy corner transform in Foreplay meters.
    pub transform: WorldTransformMeters,
}

/// Metadata for a `WorldPartitionHLOD` cell in `Map_Save_WorldPartition` (`64` cells).
#[derive(Debug, Clone, PartialEq)]
pub struct HlodCellMeta {
    /// HLOD cell name.
    pub name: String,
    /// Actor GUID.
    pub guid: String,
    /// File-local export id.
    pub actor_id: u32,
    /// Owning package id.
    pub owner_id: u32,
    /// Runtime grid name (e.g. `"MainGrid:PersistentLevel"`).
    pub runtime_grid: String,
    /// Minimum visible distance converted from UE cm to meters.
    pub min_visible_distance_m: f32,
    /// Number of source actors collapsed into this HLOD cell.
    pub source_actors: u32,
    /// Source cell GUID string from `fields["SourceCellGuid"]`.
    pub source_cell_guid: String,
}

/// Spatial bounds and partition summary for `Map_Save_WorldPartition` (`id = 8873`).
#[derive(Debug, Clone, PartialEq)]
pub struct WorldPartitionBounds {
    /// `WorldPartitionMiniMap.MiniMapWorldBounds` converted to Foreplay meters (`[-1024, -128, -1024]..[1024, 256, 1024]`).
    pub minimap_bounds_m: WorldBoundsMeters,
    /// `WorldSettings.DefaultWorldPartitionSettings.LoadedEditorRegions[0]` converted to Foreplay meters.
    pub editor_region_bounds_m: Option<WorldBoundsMeters>,
    /// Landscape root origin in Foreplay meters (`[-1008.0, 1.0, 1008.0]`).
    pub landscape_origin_m: [f32; 3],
    /// Derived landscape horizontal & elevation bounds in Foreplay meters (`[-1008, 1, -1008]..[1008, 1, 1008]`).
    pub landscape_bounds_m: WorldBoundsMeters,
    /// Bounds across all 64 `LandscapeStreamingProxy` origin transforms.
    pub proxy_origins_bounds_m: WorldBoundsMeters,
    /// Bounds across the `3,260` PCG-generated `BP_ChangeColor_Box_C` actors (`y = 0.0` m).
    pub pcg_box_bounds_m: WorldBoundsMeters,
    /// Bounds across the `320` manually placed untagged `BP_ChangeColor_Box_C` actors (`y ≈ 5.57` m).
    pub manual_box_bounds_m: WorldBoundsMeters,
    /// Combined bounds across all `3,580` `BP_ChangeColor_Box_C` actors.
    pub all_box_bounds_m: WorldBoundsMeters,
    /// Landscape proxy grid size in quads (`252`).
    pub grid_size_quads: u32,
    /// Landscape component size in quads (`126`).
    pub component_size_quads: u32,
    /// Landscape subsection size in quads (`63`).
    pub subsection_size_quads: u32,
    /// Number of subsections per component (`2`).
    pub num_subsections: u32,
    /// Number of `LandscapeStreamingProxy` actors (`64`).
    pub proxy_count: usize,
    /// Number of `WorldPartitionHLOD` actors (`64`).
    pub hlod_count: usize,
    /// Count of PCG-tagged `BP_ChangeColor_Box_C` actors (`3,260`).
    pub pcg_color_box_count: usize,
    /// Count of untagged `BP_ChangeColor_Box_C` actors (`320`).
    pub manual_color_box_count: usize,
    /// Total count of `BP_ChangeColor_Box_C` actors (`3,580`).
    pub total_color_box_count: usize,
}

/// Complete extracted dataset for `Map_Save_WorldPartition` (`id = 8873`, `3,723` actors).
#[derive(Debug, Clone, PartialEq)]
pub struct SurvivalPartitionData {
    /// Map id (`8873`).
    pub map_id: u32,
    /// Map name (`"Map_Save_WorldPartition"`).
    pub map_name: String,
    /// Source asset path.
    pub source_asset: String,
    /// GameMode class (`"GM_Save_Game_C"`).
    pub mode: String,
    /// GameMode class export id (`8871`).
    pub mode_id: u32,
    /// Exact total actor count (`3,723`).
    pub actor_count: usize,
    /// Spawn/arrival anchors (`BP_PlayerStart_TransferPlayerToLevel_C` tagged `"WorldPartition"`).
    pub starts: Vec<NavigationAnchor>,
    /// Return transfer gate(s) (`BP_TransferPlayerToLevel_Base_Basic`).
    pub transfer_gates: Vec<NavigationAnchor>,
    /// World pickups (`0` in the base partition snapshot).
    pub pickups: Vec<WorldPickupAnchor>,
    /// Non-box structures, volumes, and landmarks.
    pub structures: Vec<WorldStructureAnchor>,
    /// PCG generation volumes (`PCG_RandomExample`).
    pub pcg_volumes: Vec<WorldStructureAnchor>,
    /// All `3,580` `BP_ChangeColor_Box_C` placements (`3,260` PCG + `320` plateau).
    pub color_boxes: Vec<ColorBoxPlacement>,
    /// All `64` `LandscapeStreamingProxy` tiles.
    pub landscape_proxies: Vec<LandscapeProxyAnchor>,
    /// All `64` `WorldPartitionHLOD` cells.
    pub hlod_cells: Vec<HlodCellMeta>,
}

/// Complete extracted dataset for `Map_Save_Cave_Blockout` (`id = 8872`, `39` actors).
#[derive(Debug, Clone, PartialEq)]
pub struct CaveBlockoutAnchors {
    /// Map id (`8872`).
    pub map_id: u32,
    /// Map name (`"Map_Save_Cave_Blockout"`).
    pub map_name: String,
    /// Source asset path.
    pub source_asset: String,
    /// GameMode class (`"GM_Save_Game_C"`).
    pub mode: String,
    /// GameMode class export id (`8871`).
    pub mode_id: u32,
    /// Exact total actor count (`39`).
    pub actor_count: usize,
    /// Playable room + prop bounding box in Foreplay meters (`[-26.2, 0.0, -7.8]..[0.0, 6.7, 12.4]`).
    pub playable_bounds_m: WorldBoundsMeters,
    /// `PlayerStart_0` and `BP_PlayerStart_TransferPlayerToLevel` spawn points.
    pub starts: Vec<NavigationAnchor>,
    /// Return gate (`BP_TransferPlayerToLevel_Base_Basic`).
    pub transfer_gates: Vec<NavigationAnchor>,
    /// `4` `Wooden_Log` pickups on the pickups plinth.
    pub pickups: Vec<WorldPickupAnchor>,
    /// `3` `BP_InformationPoint_C` stations (`Cave colour blocks`, `Cave pickups`, `Cave return gate`).
    pub info_points: Vec<NavigationAnchor>,
    /// `3` `BP_ChangeColor_Box_C` interactive saveable cubes.
    pub color_boxes: Vec<ColorBoxPlacement>,
    /// Cave room walls, floor, plinths, panels, cornices, accents, and gate structure.
    pub structures: Vec<WorldStructureAnchor>,
}

impl CaveBlockoutAnchors {
    /// Primary `PlayerStart_0` spawn inside the cave (`[-9.5, 1.0, 0.0]` m, facing `+X`).
    #[must_use]
    pub fn primary_spawn(&self) -> Option<&NavigationAnchor> {
        self.starts
            .iter()
            .find(|a| a.kind == NavigationAnchorKind::PlayerStart)
            .or_else(|| self.starts.first())
    }

    /// Tagged `TransferLevel` arrival pad (`[-15.8, 2.6206, -6.3]` m).
    #[must_use]
    pub fn return_arrival(&self) -> Option<&NavigationAnchor> {
        self.starts
            .iter()
            .find(|a| a.kind == NavigationAnchorKind::TransferArrival)
    }

    /// Interactive return portal gate (`[-15.9, 1.7, -7.1]` m).
    #[must_use]
    pub fn return_gate(&self) -> Option<&NavigationAnchor> {
        self.transfer_gates.first()
    }
}

/// Child `LevelInstance` reference connecting a parent map to a nested sub-map.
#[derive(Debug, Clone, PartialEq)]
pub struct ChildLevelRef {
    /// Parent `LevelInstance` actor name.
    pub actor_name: String,
    /// Class name (`"LevelInstance"`).
    pub class_name: String,
    /// Actor GUID.
    pub guid: String,
    /// File-local export id.
    pub actor_id: u32,
    /// Owning package id.
    pub owner_id: u32,
    /// Referenced child map id.
    pub child_map_id: u32,
    /// Resolved child map name (if present in `world.json`).
    pub child_map_name: String,
    /// Raw `WorldAsset` path from `fields["WorldAsset"]`.
    pub world_asset: Option<String>,
    /// Actor tags.
    pub tags: Vec<String>,
    /// Parent actor transform in Foreplay meters.
    pub transform: WorldTransformMeters,
}

/// Extracted anchors for one HyperVillage `LevelInstance` variant (`1904` or `1903`).
#[derive(Debug, Clone, PartialEq)]
pub struct VillageVariantAnchors {
    /// Map id (`1904` for intact `LI_HyperVillage_Example`, `1903` for rotated `LI_HyperVillage_02_Example`).
    pub map_id: u32,
    /// Map name.
    pub map_name: String,
    /// Source asset path.
    pub source_asset: String,
    /// Exact actor count (`18`).
    pub actor_count: usize,
    /// Local-space bounds of the 16 village prototype meshes in Foreplay meters.
    pub local_bounds_m: WorldBoundsMeters,
    /// Origin of this village instance when mounted in `Map_GDS-C_Showcase` (`[-46.8325, 4.72, 135.1387]` m).
    pub showcase_origin_m: [f32; 3],
    /// Heading yaw when mounted in `Map_GDS-C_Showcase` in radians.
    pub showcase_yaw_rad: f32,
    /// All `16` structural `StaticMeshActor` placements in local village space (Foreplay meters).
    pub structures: Vec<WorldStructureAnchor>,
    /// Same `16` placements transformed into `Map_GDS-C_Showcase` world coordinates (Foreplay meters).
    pub showcase_structures: Vec<WorldStructureAnchor>,
}

/// Combined HyperVillage anchors from `LI_HyperVillage_Example` (`1904`) and `LI_HyperVillage_02_Example` (`1903`).
#[derive(Debug, Clone, PartialEq)]
pub struct VillageAnchors {
    /// `LI_Level_Instance_Manager` map id (`1907`).
    pub level_instance_manager_map_id: u32,
    /// `LI_Level_Instance_Manager` actor count (`63`).
    pub level_instance_manager_actor_count: usize,
    /// `LI_Level_Instance_Manager` world origin in `Map_GDS-C_Showcase` (`[-51.3387, 5.12, 136.6201]` m).
    pub level_instance_manager_showcase_origin_m: [f32; 3],
    /// Primary intact variant (`LI_HyperVillage_Example`, `1904`, `18` actors).
    pub primary_variant: VillageVariantAnchors,
    /// Alternate rotated/damaged variant (`LI_HyperVillage_02_Example`, `1903`, `18` actors).
    pub alternate_variant: VillageVariantAnchors,
}

/// Key navigation, fast-travel, gateway, and `LevelInstance` anchors from `Map_GDS-C_Showcase` (`9446`).
#[derive(Debug, Clone, PartialEq)]
pub struct ShowcaseAnchors {
    /// Map id (`9446`).
    pub map_id: u32,
    /// Map name (`"Map_GDS-C_Showcase"`).
    pub map_name: String,
    /// Source asset path.
    pub source_asset: String,
    /// GameMode class (`"GM_GDS-C_C"`).
    pub mode: String,
    /// GameMode class export id (`9440`).
    pub mode_id: u32,
    /// Exact total actor count (`326`).
    pub actor_count: usize,
    /// Bounding box across all Showcase actor origins in Foreplay meters.
    pub world_bounds_m: WorldBoundsMeters,
    /// `Core Islands Landscape` origin in Foreplay meters (`[-361.6, 0.0, 697.6]`).
    pub landscape_origin_m: [f32; 3],
    /// `PlayerStart` anchors (`Central station arrival`, `start = "CoreCentralStation"`).
    pub starts: Vec<NavigationAnchor>,
    /// `13` `BP_FastTravel_Preset_C` anchors.
    pub fast_travel_presets: Vec<NavigationAnchor>,
    /// `13` `BP_Teleport_Location_C` anchors.
    pub teleport_locations: Vec<NavigationAnchor>,
    /// `BP_Respawn_Location_OpenWorld_C` anchors.
    pub respawn_locations: Vec<NavigationAnchor>,
    /// All `46` `LevelInstance` child map references.
    pub child_level_refs: Vec<ChildLevelRef>,
    /// Regional gateways & visitor shelters (`sm_gds_regionalgateway`, `sm_gds_islandbusshelter`).
    pub gateways_and_shelters: Vec<WorldStructureAnchor>,
}

/// Lightweight map catalog entry scanned from `world.json["maps"]`.
#[derive(Debug, Clone, PartialEq)]
pub struct MapCatalogEntry {
    /// Mounted map export id.
    pub id: u32,
    /// Map name.
    pub name: String,
    /// Asset path.
    pub source: String,
    /// GameMode class name.
    pub mode: String,
    /// GameMode class export id.
    pub mode_id: u32,
    /// Sublevel pivot converted to Foreplay meters.
    pub pivot_m: [f32; 3],
}

/// Unified extracted world anchors for survival world partition, cave blockout, village, and showcase.
#[derive(Debug, Clone, PartialEq)]
pub struct HyperSurvivalWorldData {
    /// Origin of this dataset (`MountedWorldJson` vs `EmbeddedFallback`).
    pub source_kind: WorldDataSource,
    /// Schema string (`"foreplay.mounted_world/1"`).
    pub schema: String,
    /// 64-hex property provenance digest from `world.json` (or `"embedded-fallback"` when unmounted).
    pub property_sha256: String,
    /// Total maps listed in `world.json` (`71`).
    pub total_map_count: usize,
    /// Catalog of maps discovered in `world.json`.
    pub map_catalog: Vec<MapCatalogEntry>,
    /// Spatial bounds and tile/box counts for `Map_Save_WorldPartition`.
    pub survival_partition_bounds: WorldPartitionBounds,
    /// Extracted anchors, boxes, proxies, and HLOD metadata for `Map_Save_WorldPartition`.
    pub survival_partition: SurvivalPartitionData,
    /// Extracted anchors, pickups, info points, and geometry for `Map_Save_Cave_Blockout`.
    pub cave_anchors: CaveBlockoutAnchors,
    /// Extracted village anchors for `LI_HyperVillage_Example` & `LI_HyperVillage_02_Example`.
    pub village_anchors: VillageAnchors,
    /// Extracted showcase landmarks, fast-travel anchors, and child level refs for `Map_GDS-C_Showcase`.
    pub showcase_anchors: ShowcaseAnchors,
}

impl HyperSurvivalWorldData {
    /// Load and extract survival world anchors directly from `world.json` at `path`.
    pub fn load_from_world_json(path: impl AsRef<Path>) -> Result<Self, HyperWorldLoadError> {
        let path = path.as_ref();
        let file = File::open(path)
            .map_err(|e| HyperWorldLoadError::Io(format!("{}: {e}", path.display())))?;
        let mut bytes = Vec::new();
        file.take(MAX_WORLD_JSON_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| HyperWorldLoadError::Io(format!("{}: {e}", path.display())))?;
        if bytes.len() > MAX_WORLD_JSON_BYTES {
            return Err(HyperWorldLoadError::Oversized(format!(
                "{} exceeds {} bytes",
                path.display(),
                MAX_WORLD_JSON_BYTES
            )));
        }
        Self::from_world_json_bytes(&bytes)
    }

    /// Parse `world.json` from an in-memory UTF-8 byte slice.
    pub fn from_world_json_bytes(bytes: &[u8]) -> Result<Self, HyperWorldLoadError> {
        parse_world_json_bytes(bytes)
    }

    /// Load `world.json` if readable and valid; otherwise return [`Self::embedded_fallback`].
    #[must_use]
    pub fn load_or_embedded(path: impl AsRef<Path>) -> Self {
        Self::load_from_world_json(path).unwrap_or_else(|_| Self::embedded_fallback())
    }

    /// Return `true` when operating on the compiled-in fallback dataset rather than `world.json`.
    #[must_use]
    pub const fn is_fallback(&self) -> bool {
        matches!(self.source_kind, WorldDataSource::EmbeddedFallback)
    }

    /// Collect all navigable anchors across Showcase, WorldPartition, and CaveBlockout.
    #[must_use]
    pub fn all_navigation_anchors(&self) -> Vec<&NavigationAnchor> {
        let mut out = Vec::new();
        out.extend(self.showcase_anchors.starts.iter());
        out.extend(self.showcase_anchors.fast_travel_presets.iter());
        out.extend(self.showcase_anchors.teleport_locations.iter());
        out.extend(self.showcase_anchors.respawn_locations.iter());
        out.extend(self.survival_partition.starts.iter());
        out.extend(self.survival_partition.transfer_gates.iter());
        out.extend(self.cave_anchors.starts.iter());
        out.extend(self.cave_anchors.transfer_gates.iter());
        out.extend(self.cave_anchors.info_points.iter());
        out
    }

    /// Find the first navigation anchor whose `name` or `start_tag` matches `query` (case-insensitive).
    #[must_use]
    pub fn find_navigation_anchor(&self, query: &str) -> Option<&NavigationAnchor> {
        self.all_navigation_anchors().into_iter().find(|a| {
            a.name.eq_ignore_ascii_case(query)
                || a.start_tag
                    .as_deref()
                    .is_some_and(|tag| tag.eq_ignore_ascii_case(query))
        })
    }

    /// Deterministic embedded fallback summary matching the verified `world.json` snapshot.
    #[must_use]
    pub fn embedded_fallback() -> Self {
        build_embedded_fallback()
    }
}

// ============================================================================
// Internal UE Frame & Quaternion Math (matches crates/foreplay-player/src/hyper.rs)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct ChainStepCm {
    pos_cm: [f32; 3],
    rot_deg: [f32; 3],
    scale: [f32; 3],
    absolute: u8,
}

#[derive(Debug, Clone, Copy)]
struct Quat {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

impl Quat {
    const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    #[inline]
    fn from_rotation_x(angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self {
            x: s,
            y: 0.0,
            z: 0.0,
            w: c,
        }
    }

    #[inline]
    fn from_rotation_y(angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self {
            x: 0.0,
            y: s,
            z: 0.0,
            w: c,
        }
    }

    #[inline]
    fn from_rotation_z(angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self {
            x: 0.0,
            y: 0.0,
            z: s,
            w: c,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        }
    }

    #[inline]
    fn normalize(self) -> Self {
        let len_sq = self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w;
        if len_sq > 1e-24 && len_sq.is_finite() {
            let inv = len_sq.sqrt().recip();
            Self {
                x: self.x * inv,
                y: self.y * inv,
                z: self.z * inv,
                w: self.w * inv,
            }
        } else {
            Self::IDENTITY
        }
    }

    #[inline]
    fn mul_vec3(self, v: [f32; 3]) -> [f32; 3] {
        let tx = 2.0 * (self.y * v[2] - self.z * v[1]);
        let ty = 2.0 * (self.z * v[0] - self.x * v[2]);
        let tz = 2.0 * (self.x * v[1] - self.y * v[0]);
        [
            v[0] + self.w * tx + (self.y * tz - self.z * ty),
            v[1] + self.w * ty + (self.z * tx - self.x * tz),
            v[2] + self.w * tz + (self.x * ty - self.y * tx),
        ]
    }
}

#[derive(Debug, Clone, Copy)]
struct FrameCm {
    p: [f32; 3],
    q: Quat,
    s: [f32; 3],
}

impl FrameCm {
    const IDENTITY: Self = Self {
        p: [0.0, 0.0, 0.0],
        q: Quat::IDENTITY,
        s: [1.0, 1.0, 1.0],
    };

    #[inline]
    fn child(self, r: Self) -> Self {
        let scaled = [self.s[0] * r.p[0], self.s[1] * r.p[1], self.s[2] * r.p[2]];
        let rot = self.q.mul_vec3(scaled);
        Self {
            p: [self.p[0] + rot[0], self.p[1] + rot[1], self.p[2] + rot[2]],
            q: self.q.mul(r.q).normalize(),
            s: [self.s[0] * r.s[0], self.s[1] * r.s[1], self.s[2] * r.s[2]],
        }
    }

    fn follow(self, links: &[ChainStepCm]) -> Result<Self, HyperWorldLoadError> {
        if links.len() > MAX_CHAIN_DEPTH {
            return Err(HyperWorldLoadError::InvalidWorld(
                "Transform chain exceeds depth limit".into(),
            ));
        }
        let mut parent = Self::IDENTITY;
        for step in links {
            let pitch = step.rot_deg[0].to_radians();
            let yaw = step.rot_deg[1].to_radians();
            let roll = step.rot_deg[2].to_radians();
            let local = Self {
                p: step.pos_cm,
                s: step.scale,
                q: Quat::from_rotation_z(yaw)
                    .mul(Quat::from_rotation_y(-pitch))
                    .mul(Quat::from_rotation_x(-roll)),
            };
            parent = parent.child(local);
            if step.absolute & 1 != 0 {
                parent.p = local.p;
            }
            if step.absolute & 2 != 0 {
                parent.q = local.q;
            }
            if step.absolute & 4 != 0 {
                parent.s = local.s;
            }
            if step.absolute > 7 {
                return Err(HyperWorldLoadError::InvalidWorld(
                    "Invalid absolute transform flag".into(),
                ));
            }
        }
        let placed = self.child(parent);
        if !placed.p.iter().all(|v| v.is_finite())
            || !placed.s.iter().all(|v| v.is_finite())
            || placed.p.iter().map(|v| v.abs()).fold(0.0_f32, f32::max) > 1.0e10
        {
            return Err(HyperWorldLoadError::InvalidWorld(
                "Non-finite or out-of-world transform".into(),
            ));
        }
        Ok(placed)
    }

    fn to_foreplay_meters(self) -> WorldTransformMeters {
        let fwd_ue = self.q.mul_vec3([1.0, 0.0, 0.0]);
        let up_ue = self.q.mul_vec3([0.0, 0.0, 1.0]);
        let forward_fp = [fwd_ue[1], fwd_ue[2], -fwd_ue[0]];
        let up_fp = [up_ue[1], up_ue[2], -up_ue[0]];
        WorldTransformMeters {
            position_m: ue_cm_to_foreplay_m(self.p),
            yaw_rad: forward_fp[0].atan2(-forward_fp[2]),
            pitch_rad: forward_fp[1].clamp(-1.0, 1.0).asin(),
            forward_fp,
            up_fp,
            scale_fp: ue_scale_to_foreplay(self.s),
            ue_position_cm: self.p,
            ue_scale: self.s,
        }
    }
}

// ============================================================================
// Pure-std JSON Cursor & Selective Value Tree
// ============================================================================

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        let n = self.as_f64()?;
        if n >= 0.0 && n <= f64::from(u32::MAX) && n.fract() == 0.0 {
            Some(n as u32)
        } else {
            None
        }
    }

    fn as_i32(&self) -> Option<i32> {
        let n = self.as_f64()?;
        if n >= f64::from(i32::MIN) && n <= f64::from(i32::MAX) && n.fract() == 0.0 {
            Some(n as i32)
        } else {
            None
        }
    }

    fn as_arr(&self) -> Option<&[Self]> {
        match self {
            Self::Arr(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    fn as_vec3_f32(&self) -> Option<[f32; 3]> {
        let items = self.as_arr()?;
        if items.len() != 3 {
            return None;
        }
        Some([
            items[0].as_f64()? as f32,
            items[1].as_f64()? as f32,
            items[2].as_f64()? as f32,
        ])
    }
}

struct JsonCursor<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }

    fn err(&self, msg: impl Into<String>) -> HyperWorldLoadError {
        HyperWorldLoadError::Json(format!("at byte {}: {}", self.pos, msg.into()))
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() {
            match self.src[self.pos] {
                b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), HyperWorldLoadError> {
        self.skip_ws();
        match self.src.get(self.pos) {
            Some(&b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(&b) => Err(self.err(format!(
                "expected '{}', found '{}'",
                expected as char, b as char
            ))),
            None => Err(self.err(format!("expected '{}', found EOF", expected as char))),
        }
    }

    fn skip_string(&mut self) -> Result<(), HyperWorldLoadError> {
        self.expect_byte(b'"')?;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(());
            }
            if b == b'\\' {
                if self.pos >= self.src.len() {
                    return Err(self.err("unterminated escape in string"));
                }
                let esc = self.src[self.pos];
                self.pos += 1;
                if esc == b'u' {
                    if self.pos + 4 > self.src.len() {
                        return Err(self.err("truncated \\u escape"));
                    }
                    self.pos += 4;
                }
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_hex4(&mut self) -> Result<u16, HyperWorldLoadError> {
        if self.pos + 4 > self.src.len() {
            return Err(self.err("truncated \\uXXXX escape"));
        }
        let s = std::str::from_utf8(&self.src[self.pos..self.pos + 4])
            .map_err(|_| self.err("invalid UTF-8 in \\u escape"))?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| self.err("invalid hex in \\u escape"))
    }

    fn parse_string(&mut self) -> Result<String, HyperWorldLoadError> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        let mut has_escape = false;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                let end = self.pos;
                self.pos += 1;
                if !has_escape {
                    let s = std::str::from_utf8(&self.src[start..end])
                        .map_err(|_| self.err("invalid UTF-8 string"))?;
                    return Ok(s.to_owned());
                }
                break;
            }
            if b == b'\\' {
                has_escape = true;
                break;
            }
            if b < 0x20 {
                return Err(self.err("unescaped control character in string"));
            }
            self.pos += 1;
        }
        if !has_escape {
            return Err(self.err("unterminated string"));
        }
        self.pos = start;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.src.len() {
                    return Err(self.err("unterminated escape"));
                }
                let esc = self.src[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u) {
                            if self.pos + 2 <= self.src.len()
                                && self.src[self.pos] == b'\\'
                                && self.src[self.pos + 1] == b'u'
                            {
                                self.pos += 2;
                                let lo = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&lo) {
                                    let cp = 0x10000
                                        + ((u32::from(u) - 0xD800) << 10)
                                        + (u32::from(lo) - 0xDC00);
                                    let ch = char::from_u32(cp)
                                        .ok_or_else(|| self.err("invalid surrogate codepoint"))?;
                                    out.push(ch);
                                } else {
                                    return Err(self.err("invalid low surrogate"));
                                }
                            } else {
                                return Err(self.err("unpaired high surrogate"));
                            }
                        } else {
                            let ch = char::from_u32(u32::from(u))
                                .ok_or_else(|| self.err("invalid unicode codepoint"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err("unknown escape sequence")),
                }
            } else {
                let rest = std::str::from_utf8(&self.src[self.pos..])
                    .map_err(|_| self.err("invalid UTF-8"))?;
                let ch = rest
                    .chars()
                    .next()
                    .ok_or_else(|| self.err("EOF in string"))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_number_f64(&mut self) -> Result<f64, HyperWorldLoadError> {
        self.skip_ws();
        let start = self.pos;
        if self.src.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == digits_start {
            return Err(self.err("expected number"));
        }
        if self.src.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(self.err("expected fractional digits"));
            }
        }
        if matches!(self.src.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.src.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(self.err("expected exponent digits"));
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| self.err("invalid number bytes"))?;
        let n: f64 = s.parse().map_err(|_| self.err("invalid f64 literal"))?;
        if !n.is_finite() {
            return Err(self.err("non-finite JSON number"));
        }
        Ok(n)
    }

    #[inline]
    fn parse_f32(&mut self) -> Result<f32, HyperWorldLoadError> {
        Ok(self.parse_number_f64()? as f32)
    }

    fn parse_u32(&mut self) -> Result<u32, HyperWorldLoadError> {
        let n = self.parse_number_f64()?;
        if n >= 0.0 && n <= f64::from(u32::MAX) && n.fract() == 0.0 {
            Ok(n as u32)
        } else {
            Err(self.err(format!("expected u32, got {n}")))
        }
    }

    fn parse_bool(&mut self) -> Result<bool, HyperWorldLoadError> {
        self.skip_ws();
        if self.src[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.src[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(self.err("expected boolean"))
        }
    }

    fn try_consume_null(&mut self) -> bool {
        self.skip_ws();
        if self.src[self.pos..].starts_with(b"null") {
            self.pos += 4;
            true
        } else {
            false
        }
    }

    fn skip_primitive_number(&mut self) -> Result<(), HyperWorldLoadError> {
        let _ = self.parse_number_f64()?;
        Ok(())
    }

    /// Iterative zero-allocation JSON skipper with explicit container-stack limit.
    fn skip_value(&mut self) -> Result<(), HyperWorldLoadError> {
        let mut stack: Vec<u8> = Vec::with_capacity(16);
        loop {
            match self.peek() {
                Some(b'"') => self.skip_string()?,
                Some(b'{') => {
                    self.pos += 1;
                    if stack.len() >= MAX_JSON_DEPTH {
                        return Err(self.err("JSON nesting depth exceeded"));
                    }
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                    } else {
                        self.skip_string()?;
                        self.expect_byte(b':')?;
                        stack.push(b'}');
                        continue;
                    }
                }
                Some(b'[') => {
                    self.pos += 1;
                    if stack.len() >= MAX_JSON_DEPTH {
                        return Err(self.err("JSON nesting depth exceeded"));
                    }
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                    } else {
                        stack.push(b']');
                        continue;
                    }
                }
                Some(b't') if self.src[self.pos..].starts_with(b"true") => self.pos += 4,
                Some(b'f') if self.src[self.pos..].starts_with(b"false") => self.pos += 5,
                Some(b'n') if self.src[self.pos..].starts_with(b"null") => self.pos += 4,
                Some(b'-' | b'0'..=b'9') => self.skip_primitive_number()?,
                Some(other) => {
                    return Err(self.err(format!("unexpected byte '{}'", other as char)));
                }
                None => return Err(self.err("unexpected EOF")),
            }

            loop {
                let Some(&closing) = stack.last() else {
                    return Ok(());
                };
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                        if closing == b'}' {
                            self.skip_string()?;
                            self.expect_byte(b':')?;
                        }
                        break;
                    }
                    Some(b) if b == closing => {
                        self.pos += 1;
                        stack.pop();
                    }
                    _ => {
                        return Err(self.err("expected ',' or closing container delimiter"));
                    }
                }
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonVal, HyperWorldLoadError> {
        if depth >= MAX_JSON_DEPTH {
            return Err(self.err("JSON nesting depth exceeded"));
        }
        match self.peek() {
            Some(b'n') => {
                if self.try_consume_null() {
                    Ok(JsonVal::Null)
                } else {
                    Err(self.err("invalid literal"))
                }
            }
            Some(b't' | b'f') => Ok(JsonVal::Bool(self.parse_bool()?)),
            Some(b'-' | b'0'..=b'9') => Ok(JsonVal::Num(self.parse_number_f64()?)),
            Some(b'"') => Ok(JsonVal::Str(self.parse_string()?)),
            Some(b'[') => {
                self.pos += 1;
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                loop {
                    items.push(self.parse_value(depth + 1)?);
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(JsonVal::Arr(items));
                        }
                        _ => return Err(self.err("expected ',' or ']'")),
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                let mut entries = Vec::new();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                loop {
                    let key = self.parse_string()?;
                    self.expect_byte(b':')?;
                    let val = self.parse_value(depth + 1)?;
                    entries.push((key, val));
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(JsonVal::Obj(entries));
                        }
                        _ => return Err(self.err("expected ',' or '}'")),
                    }
                }
            }
            _ => Err(self.err("unexpected token")),
        }
    }

    fn parse_vec3_f32(&mut self) -> Result<[f32; 3], HyperWorldLoadError> {
        self.expect_byte(b'[')?;
        let x = self.parse_f32()?;
        self.expect_byte(b',')?;
        let y = self.parse_f32()?;
        self.expect_byte(b',')?;
        let z = self.parse_f32()?;
        self.expect_byte(b']')?;
        Ok([x, y, z])
    }

    fn parse_string_vec(&mut self) -> Result<Vec<String>, HyperWorldLoadError> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_string()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err(self.err("expected ',' or ']' in string array")),
            }
        }
    }

    fn parse_u32_vec(&mut self) -> Result<Vec<u32>, HyperWorldLoadError> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_u32()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err(self.err("expected ',' or ']' in u32 array")),
            }
        }
    }
}

// ============================================================================
// Raw Parsed Map & Actor Records
// ============================================================================

#[derive(Debug)]
struct MapScanRecord {
    meta: MapCatalogEntry,
    byte_start: usize,
    byte_end: usize,
}

#[derive(Debug)]
struct RawPickup {
    id: String,
    row: String,
    quantity: u32,
}

#[derive(Debug)]
struct RawPart {
    id: u32,
    mesh: u32,
    source: String,
    materials: Vec<u32>,
    chain: Vec<ChainStepCm>,
    collision: bool,
    hidden: bool,
    instance_count: usize,
}

#[derive(Debug)]
struct RawActor {
    owner: u32,
    id: u32,
    kind: String,
    name: String,
    guid: String,
    start: Option<String>,
    tags: Vec<String>,
    child: u32,
    hidden: bool,
    pickup: Option<RawPickup>,
    chain: Vec<ChainStepCm>,
    parts: Vec<RawPart>,
    fields: Option<JsonVal>,
}

#[derive(Debug)]
struct RawMap {
    meta: MapCatalogEntry,
    pivot_cm: [f32; 3],
    actors: Vec<RawActor>,
}

fn parse_chain(c: &mut JsonCursor<'_>) -> Result<Vec<ChainStepCm>, HyperWorldLoadError> {
    c.expect_byte(b'[')?;
    let mut out = Vec::new();
    if c.peek() == Some(b']') {
        c.pos += 1;
        return Ok(out);
    }
    loop {
        c.expect_byte(b'{')?;
        let mut pos_cm = [0.0; 3];
        let mut rot_deg = [0.0; 3];
        let mut scale = [1.0; 3];
        let mut absolute = 0u8;
        if c.peek() != Some(b'}') {
            loop {
                let k = c.parse_string()?;
                c.expect_byte(b':')?;
                match k.as_str() {
                    "trs" => {
                        c.expect_byte(b'[')?;
                        pos_cm = c.parse_vec3_f32()?;
                        c.expect_byte(b',')?;
                        rot_deg = c.parse_vec3_f32()?;
                        c.expect_byte(b',')?;
                        scale = c.parse_vec3_f32()?;
                        c.expect_byte(b']')?;
                    }
                    "absolute" => {
                        let v = c.parse_u32()?;
                        absolute = u8::try_from(v)
                            .map_err(|_| c.err("absolute transform flags out of u8 range"))?;
                    }
                    _ => c.skip_value()?,
                }
                match c.peek() {
                    Some(b',') => c.pos += 1,
                    Some(b'}') => break,
                    _ => return Err(c.err("expected ',' or '}' in chain step")),
                }
            }
        }
        c.expect_byte(b'}')?;
        out.push(ChainStepCm {
            pos_cm,
            rot_deg,
            scale,
            absolute,
        });
        match c.peek() {
            Some(b',') => c.pos += 1,
            Some(b']') => {
                c.pos += 1;
                return Ok(out);
            }
            _ => return Err(c.err("expected ',' or ']' in chain")),
        }
    }
}

fn parse_pickup(c: &mut JsonCursor<'_>) -> Result<Option<RawPickup>, HyperWorldLoadError> {
    if c.try_consume_null() {
        return Ok(None);
    }
    c.expect_byte(b'{')?;
    let mut id = String::new();
    let mut row = String::new();
    let mut quantity = 0u32;
    if c.peek() != Some(b'}') {
        loop {
            let k = c.parse_string()?;
            c.expect_byte(b':')?;
            match k.as_str() {
                "id" => id = c.parse_string()?,
                "row" => row = c.parse_string()?,
                "quantity" => quantity = c.parse_u32()?,
                _ => c.skip_value()?,
            }
            match c.peek() {
                Some(b',') => c.pos += 1,
                Some(b'}') => break,
                _ => return Err(c.err("expected ',' or '}' in pickup")),
            }
        }
    }
    c.expect_byte(b'}')?;
    Ok(Some(RawPickup { id, row, quantity }))
}

fn count_array_elements_skipping(c: &mut JsonCursor<'_>) -> Result<usize, HyperWorldLoadError> {
    c.expect_byte(b'[')?;
    if c.peek() == Some(b']') {
        c.pos += 1;
        return Ok(0);
    }
    let mut count = 0usize;
    loop {
        c.skip_value()?;
        count += 1;
        match c.peek() {
            Some(b',') => c.pos += 1,
            Some(b']') => {
                c.pos += 1;
                return Ok(count);
            }
            _ => return Err(c.err("expected ',' or ']' in instances")),
        }
    }
}

fn parse_parts(c: &mut JsonCursor<'_>) -> Result<Vec<RawPart>, HyperWorldLoadError> {
    c.expect_byte(b'[')?;
    let mut parts = Vec::new();
    if c.peek() == Some(b']') {
        c.pos += 1;
        return Ok(parts);
    }
    loop {
        c.expect_byte(b'{')?;
        let mut id = 0;
        let mut mesh = 0;
        let mut source = String::new();
        let mut materials = Vec::new();
        let mut chain = Vec::new();
        let mut collision = false;
        let mut hidden = false;
        let mut instance_count = 1usize;
        if c.peek() != Some(b'}') {
            loop {
                let k = c.parse_string()?;
                c.expect_byte(b':')?;
                match k.as_str() {
                    "id" => id = c.parse_u32()?,
                    "mesh" => mesh = c.parse_u32()?,
                    "source" => source = c.parse_string()?,
                    "materials" => materials = c.parse_u32_vec()?,
                    "chain" => chain = parse_chain(c)?,
                    "collision" => collision = c.parse_bool()?,
                    "hidden" => hidden = c.parse_bool()?,
                    "instances" => {
                        if !c.try_consume_null() {
                            instance_count = count_array_elements_skipping(c)?;
                        }
                    }
                    _ => c.skip_value()?,
                }
                match c.peek() {
                    Some(b',') => c.pos += 1,
                    Some(b'}') => break,
                    _ => return Err(c.err("expected ',' or '}' in part")),
                }
            }
        }
        c.expect_byte(b'}')?;
        parts.push(RawPart {
            id,
            mesh,
            source,
            materials,
            chain,
            collision,
            hidden,
            instance_count,
        });
        match c.peek() {
            Some(b',') => c.pos += 1,
            Some(b']') => {
                c.pos += 1;
                return Ok(parts);
            }
            _ => return Err(c.err("expected ',' or ']' in parts")),
        }
    }
}

fn should_parse_fields(class_name: &str) -> bool {
    matches!(
        class_name,
        "WorldSettings"
            | "WorldPartitionMiniMap"
            | "Landscape"
            | "LandscapeStreamingProxy"
            | "WorldPartitionHLOD"
            | "PlayerStart"
            | "BP_PlayerStart_TransferPlayerToLevel_C"
            | "BP_TransferPlayerToLevel_Base_C"
            | "LevelInstance"
            | "BP_GDS_DeveloperWorldMap_C"
    )
}

fn parse_actor(c: &mut JsonCursor<'_>) -> Result<RawActor, HyperWorldLoadError> {
    c.expect_byte(b'{')?;
    let mut owner = 0;
    let mut id = 0;
    let mut kind = String::new();
    let mut name = String::new();
    let mut guid = String::new();
    let mut start = None;
    let mut tags = Vec::new();
    let mut child = 0;
    let mut hidden = false;
    let mut pickup = None;
    let mut chain = Vec::new();
    let mut parts = Vec::new();
    let mut fields = None;

    if c.peek() != Some(b'}') {
        loop {
            let k = c.parse_string()?;
            c.expect_byte(b':')?;
            match k.as_str() {
                "owner" => owner = c.parse_u32()?,
                "id" => id = c.parse_u32()?,
                "class" => kind = c.parse_string()?,
                "name" => name = c.parse_string()?,
                "guid" => guid = c.parse_string()?,
                "start" => {
                    if !c.try_consume_null() {
                        start = Some(c.parse_string()?);
                    }
                }
                "tags" => tags = c.parse_string_vec()?,
                "child" => child = c.parse_u32()?,
                "hidden" => hidden = c.parse_bool()?,
                "pickup" => pickup = parse_pickup(c)?,
                "chain" => chain = parse_chain(c)?,
                "parts" => parts = parse_parts(c)?,
                // Note: `"class"` sorts alphabetically before `"fields"` in `world.json`; if `"fields"`
                // arrives first in hand-authored JSON (`kind` still empty), parse it safely.
                "fields" => {
                    if kind.is_empty() || should_parse_fields(&kind) {
                        fields = Some(c.parse_value(0)?);
                    } else {
                        c.skip_value()?;
                    }
                }
                _ => c.skip_value()?,
            }
            match c.peek() {
                Some(b',') => c.pos += 1,
                Some(b'}') => break,
                _ => return Err(c.err("expected ',' or '}' in actor")),
            }
        }
    }
    c.expect_byte(b'}')?;
    Ok(RawActor {
        owner,
        id,
        kind,
        name,
        guid,
        start,
        tags,
        child,
        hidden,
        pickup,
        chain,
        parts,
        fields,
    })
}

fn parse_map_slice(slice: &[u8]) -> Result<RawMap, HyperWorldLoadError> {
    let mut c = JsonCursor::new(slice);
    c.expect_byte(b'{')?;
    let mut id = 0;
    let mut name = String::new();
    let mut source = String::new();
    let mut pivot_cm = [0.0; 3];
    let mut mode = String::new();
    let mut mode_id = 0;
    let mut actors = Vec::new();
    if c.peek() != Some(b'}') {
        loop {
            let k = c.parse_string()?;
            c.expect_byte(b':')?;
            match k.as_str() {
                "id" => id = c.parse_u32()?,
                "name" => name = c.parse_string()?,
                "source" => source = c.parse_string()?,
                "pivot" => pivot_cm = c.parse_vec3_f32()?,
                "mode" => mode = c.parse_string()?,
                "mode_id" => mode_id = c.parse_u32()?,
                "actors" => {
                    c.expect_byte(b'[')?;
                    if c.peek() != Some(b']') {
                        loop {
                            actors.push(parse_actor(&mut c)?);
                            match c.peek() {
                                Some(b',') => c.pos += 1,
                                Some(b']') => break,
                                _ => return Err(c.err("expected ',' or ']' in actors")),
                            }
                        }
                    }
                    c.expect_byte(b']')?;
                }
                _ => c.skip_value()?,
            }
            match c.peek() {
                Some(b',') => c.pos += 1,
                Some(b'}') => break,
                _ => return Err(c.err("expected ',' or '}' in map")),
            }
        }
    }
    c.expect_byte(b'}')?;
    Ok(RawMap {
        meta: MapCatalogEntry {
            id,
            name,
            source,
            mode,
            mode_id,
            pivot_m: ue_cm_to_foreplay_m(pivot_cm),
        },
        pivot_cm,
        actors,
    })
}

fn scan_maps_catalog(c: &mut JsonCursor<'_>) -> Result<Vec<MapScanRecord>, HyperWorldLoadError> {
    c.expect_byte(b'[')?;
    let mut records = Vec::new();
    if c.peek() == Some(b']') {
        c.pos += 1;
        return Ok(records);
    }
    loop {
        c.skip_ws();
        let byte_start = c.pos;
        c.expect_byte(b'{')?;
        let mut id = 0;
        let mut name = String::new();
        let mut source = String::new();
        let mut pivot_cm = [0.0; 3];
        let mut mode = String::new();
        let mut mode_id = 0;
        if c.peek() != Some(b'}') {
            loop {
                let k = c.parse_string()?;
                c.expect_byte(b':')?;
                match k.as_str() {
                    "id" => id = c.parse_u32()?,
                    "name" => name = c.parse_string()?,
                    "source" => source = c.parse_string()?,
                    "pivot" => pivot_cm = c.parse_vec3_f32()?,
                    "mode" => mode = c.parse_string()?,
                    "mode_id" => mode_id = c.parse_u32()?,
                    _ => c.skip_value()?,
                }
                match c.peek() {
                    Some(b',') => c.pos += 1,
                    Some(b'}') => break,
                    _ => return Err(c.err("expected ',' or '}' scanning map")),
                }
            }
        }
        c.expect_byte(b'}')?;
        let byte_end = c.pos;
        records.push(MapScanRecord {
            meta: MapCatalogEntry {
                id,
                name,
                source,
                mode,
                mode_id,
                pivot_m: ue_cm_to_foreplay_m(pivot_cm),
            },
            byte_start,
            byte_end,
        });
        match c.peek() {
            Some(b',') => c.pos += 1,
            Some(b']') => {
                c.pos += 1;
                return Ok(records);
            }
            _ => return Err(c.err("expected ',' or ']' scanning maps array")),
        }
    }
}

// ============================================================================
// Domain Extraction Helpers
// ============================================================================

fn extract_bounds_from_obj(val: &JsonVal) -> Option<WorldBoundsMeters> {
    if val.get("valid").and_then(JsonVal::as_bool) == Some(false) {
        return None;
    }
    let min_cm = val.get("min")?.as_vec3_f32()?;
    let max_cm = val.get("max")?.as_vec3_f32()?;
    let a = ue_cm_to_foreplay_m(min_cm);
    let b = ue_cm_to_foreplay_m(max_cm);
    let mut bounds = WorldBoundsMeters::EMPTY;
    bounds.expand_point(a);
    bounds.expand_point(b);
    Some(bounds.finish())
}

fn extract_spawn_tag(actor: &RawActor) -> Option<String> {
    if let Some(tag) = actor.start.as_ref().filter(|s| !s.is_empty()) {
        return Some(tag.clone());
    }
    let fields = actor.fields.as_ref()?;
    fields
        .get("Spawn Tag")
        .or_else(|| fields.get("PlayerStartTag"))
        .and_then(JsonVal::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| actor.start.clone())
}

fn extract_interact_text(actor: &RawActor) -> Option<String> {
    let items = actor.fields.as_ref()?.get("Interact Text")?.as_arr()?;
    items.last().and_then(JsonVal::as_str).map(str::to_owned)
}

fn evaluate_actor_and_parts(
    actor: &RawActor,
    parent_frame: FrameCm,
) -> Result<(WorldTransformMeters, Vec<WorldPartPlacement>), HyperWorldLoadError> {
    let frame = parent_frame.follow(&actor.chain)?;
    let transform = frame.to_foreplay_meters();
    let mut parts = Vec::with_capacity(actor.parts.len());
    for part in &actor.parts {
        let p_frame = if part.chain.is_empty() {
            frame
        } else {
            parent_frame.follow(&part.chain)?
        };
        parts.push(WorldPartPlacement {
            part_id: part.id,
            mesh_id: part.mesh,
            source: part.source.clone(),
            materials: part.materials.clone(),
            collision: part.collision,
            hidden: part.hidden,
            instance_count: part.instance_count,
            transform: p_frame.to_foreplay_meters(),
        });
    }
    Ok((transform, parts))
}

fn build_nav_anchor(
    map_id: u32,
    actor: &RawActor,
    kind: NavigationAnchorKind,
    transform: WorldTransformMeters,
) -> NavigationAnchor {
    NavigationAnchor {
        name: actor.name.clone(),
        class_name: actor.kind.clone(),
        guid: actor.guid.clone(),
        actor_id: actor.id,
        owner_id: actor.owner,
        map_id,
        kind,
        start_tag: extract_spawn_tag(actor),
        interact_text: extract_interact_text(actor),
        tags: actor.tags.clone(),
        transform,
    }
}

fn build_pickup_anchor(
    actor: &RawActor,
    transform: WorldTransformMeters,
    parts: &[WorldPartPlacement],
) -> Option<WorldPickupAnchor> {
    let p = actor.pickup.as_ref()?;
    let (mesh_id, mesh_source) = parts.first().map_or((0, String::new()), |part| {
        (part.mesh_id, part.source.clone())
    });
    Some(WorldPickupAnchor {
        name: actor.name.clone(),
        class_name: actor.kind.clone(),
        guid: actor.guid.clone(),
        actor_id: actor.id,
        owner_id: actor.owner,
        item_id: p.id.clone(),
        row_name: p.row.clone(),
        quantity: p.quantity,
        mesh_id,
        mesh_source,
        tags: actor.tags.clone(),
        transform,
    })
}

fn build_structure_anchor(
    actor: &RawActor,
    category: StructureCategory,
    transform: WorldTransformMeters,
    parts: Vec<WorldPartPlacement>,
) -> WorldStructureAnchor {
    WorldStructureAnchor {
        name: actor.name.clone(),
        class_name: actor.kind.clone(),
        guid: actor.guid.clone(),
        actor_id: actor.id,
        owner_id: actor.owner,
        category,
        tags: actor.tags.clone(),
        hidden: actor.hidden,
        child_map_id: actor.child,
        transform,
        parts,
    }
}

fn build_color_box(
    actor: &RawActor,
    transform: WorldTransformMeters,
    parts: &[WorldPartPlacement],
) -> ColorBoxPlacement {
    let pcg_generated = actor.tags.iter().any(|t| t == "PCG Generated Actor");
    let material_ids = parts
        .first()
        .map_or_else(Vec::new, |part| part.materials.clone());
    ColorBoxPlacement {
        name: actor.name.clone(),
        guid: actor.guid.clone(),
        actor_id: actor.id,
        owner_id: actor.owner,
        pcg_generated,
        material_ids,
        transform,
    }
}

fn classify_navigation_kind(actor: &RawActor) -> Option<NavigationAnchorKind> {
    match actor.kind.as_str() {
        "PlayerStart" => Some(NavigationAnchorKind::PlayerStart),
        "BP_PlayerStart_TransferPlayerToLevel_C" => Some(NavigationAnchorKind::TransferArrival),
        "BP_TransferPlayerToLevel_Base_C" => Some(NavigationAnchorKind::TransferGate),
        "BP_Teleport_Location_C" => Some(NavigationAnchorKind::TeleportLocation),
        "BP_FastTravel_Preset_C" => Some(NavigationAnchorKind::FastTravelPreset),
        "BP_InformationPoint_C" => Some(NavigationAnchorKind::InformationPoint),
        "BP_Respawn_Location_OpenWorld_C" => Some(NavigationAnchorKind::RespawnLocation),
        _ => None,
    }
}

fn extract_world_partition(
    map: &RawMap,
) -> Result<(WorldPartitionBounds, SurvivalPartitionData), HyperWorldLoadError> {
    let mut minimap_bounds_m = None;
    let mut editor_region_bounds_m = None;
    let mut landscape_origin_m = [0.0; 3];
    let mut grid_size_quads = 252;
    let mut component_size_quads = 126;
    let mut subsection_size_quads = 63;
    let mut num_subsections = 2;

    let mut starts = Vec::new();
    let mut transfer_gates = Vec::new();
    let mut pickups = Vec::new();
    let mut structures = Vec::new();
    let mut pcg_volumes = Vec::new();
    let mut color_boxes = Vec::with_capacity(3600);
    let mut landscape_proxies = Vec::with_capacity(64);
    let mut hlod_cells = Vec::with_capacity(64);

    let mut proxy_bounds = WorldBoundsMeters::EMPTY;
    let mut pcg_box_bounds = WorldBoundsMeters::EMPTY;
    let mut manual_box_bounds = WorldBoundsMeters::EMPTY;
    let mut all_box_bounds = WorldBoundsMeters::EMPTY;

    for actor in &map.actors {
        let (transform, parts) = evaluate_actor_and_parts(actor, FrameCm::IDENTITY)?;

        match actor.kind.as_str() {
            "BP_ChangeColor_Box_C" => {
                let cbox = build_color_box(actor, transform, &parts);
                all_box_bounds.expand_point(cbox.transform.position_m);
                if cbox.pcg_generated {
                    pcg_box_bounds.expand_point(cbox.transform.position_m);
                } else {
                    manual_box_bounds.expand_point(cbox.transform.position_m);
                }
                color_boxes.push(cbox);
                continue;
            }
            "LandscapeStreamingProxy" => {
                proxy_bounds.expand_point(transform.position_m);
                let fields = actor.fields.as_ref();
                let section_base = fields
                    .and_then(|f| f.get("SectionBase"))
                    .and_then(JsonVal::as_arr)
                    .filter(|a| a.len() == 2)
                    .and_then(|a| Some([a[0].as_i32()?, a[1].as_i32()?]));
                let grid_size = fields
                    .and_then(|f| f.get("GridSize"))
                    .and_then(JsonVal::as_u32)
                    .unwrap_or(grid_size_quads);
                landscape_proxies.push(LandscapeProxyAnchor {
                    name: actor.name.clone(),
                    guid: actor.guid.clone(),
                    actor_id: actor.id,
                    owner_id: actor.owner,
                    section_base,
                    grid_size,
                    transform,
                });
                continue;
            }
            "WorldPartitionHLOD" => {
                let fields = actor.fields.as_ref();
                let runtime_grid = fields
                    .and_then(|f| f.get("RuntimeGrid"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let min_visible_distance_m = fields
                    .and_then(|f| f.get("MinVisibleDistance"))
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(0.0) as f32
                    * 0.01;
                let source_actors = fields
                    .and_then(|f| f.get("SourceActors"))
                    .and_then(JsonVal::as_u32)
                    .unwrap_or(0);
                let source_cell_guid = fields
                    .and_then(|f| f.get("SourceCellGuid"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or_default()
                    .to_owned();
                hlod_cells.push(HlodCellMeta {
                    name: actor.name.clone(),
                    guid: actor.guid.clone(),
                    actor_id: actor.id,
                    owner_id: actor.owner,
                    runtime_grid,
                    min_visible_distance_m,
                    source_actors,
                    source_cell_guid,
                });
                continue;
            }
            "WorldSettings" => {
                if let Some(regions) = actor
                    .fields
                    .as_ref()
                    .and_then(|f| f.get("DefaultWorldPartitionSettings"))
                    .and_then(|w| w.get("LoadedEditorRegions"))
                    .and_then(JsonVal::as_arr)
                    && let Some(first) = regions.first()
                {
                    editor_region_bounds_m = extract_bounds_from_obj(first);
                }
            }
            "WorldPartitionMiniMap" => {
                if let Some(b) = actor
                    .fields
                    .as_ref()
                    .and_then(|f| f.get("MiniMapWorldBounds"))
                    .and_then(extract_bounds_from_obj)
                {
                    minimap_bounds_m = Some(b);
                }
            }
            "Landscape" => {
                landscape_origin_m = transform.position_m;
                if let Some(f) = actor.fields.as_ref() {
                    grid_size_quads = f
                        .get("GridSize")
                        .and_then(JsonVal::as_u32)
                        .unwrap_or(grid_size_quads);
                    component_size_quads = f
                        .get("ComponentSizeQuads")
                        .and_then(JsonVal::as_u32)
                        .unwrap_or(component_size_quads);
                    subsection_size_quads = f
                        .get("SubsectionSizeQuads")
                        .and_then(JsonVal::as_u32)
                        .unwrap_or(subsection_size_quads);
                    num_subsections = f
                        .get("NumSubsections")
                        .and_then(JsonVal::as_u32)
                        .unwrap_or(num_subsections);
                }
                structures.push(build_structure_anchor(
                    actor,
                    StructureCategory::LandscapeOrVolume,
                    transform,
                    parts,
                ));
                continue;
            }
            "PCGVolume" => {
                pcg_volumes.push(build_structure_anchor(
                    actor,
                    StructureCategory::LandscapeOrVolume,
                    transform,
                    parts,
                ));
                continue;
            }
            _ => {}
        }

        if let Some(nav_kind) = classify_navigation_kind(actor) {
            let nav = build_nav_anchor(map.meta.id, actor, nav_kind, transform);
            match nav_kind {
                NavigationAnchorKind::PlayerStart | NavigationAnchorKind::TransferArrival => {
                    starts.push(nav);
                }
                NavigationAnchorKind::TransferGate => {
                    transfer_gates.push(nav);
                    if !parts.is_empty() {
                        structures.push(build_structure_anchor(
                            actor,
                            StructureCategory::PortalFrame,
                            transform,
                            parts,
                        ));
                    }
                }
                _ => {}
            }
            continue;
        }

        if let Some(pickup) = build_pickup_anchor(actor, transform, &parts) {
            pickups.push(pickup);
            continue;
        }

        if !parts.is_empty()
            || matches!(
                actor.kind.as_str(),
                "StaticMeshActor"
                    | "DirectionalLight"
                    | "SkyAtmosphere"
                    | "SkyLight"
                    | "VolumetricCloud"
            )
        {
            structures.push(build_structure_anchor(
                actor,
                StructureCategory::EnvironmentProp,
                transform,
                parts,
            ));
        }
    }

    let landscape_span_m = f32::from(u16::try_from(grid_size_quads).unwrap_or(252)) * 8.0; // 8 proxies per axis -> 2016m
    let landscape_bounds_m = WorldBoundsMeters::new(
        [
            landscape_origin_m[0],
            landscape_origin_m[1],
            landscape_origin_m[2] - landscape_span_m,
        ],
        [
            landscape_origin_m[0] + landscape_span_m,
            landscape_origin_m[1],
            landscape_origin_m[2],
        ],
    );

    let pcg_color_box_count = color_boxes.iter().filter(|b| b.pcg_generated).count();
    let total_color_box_count = color_boxes.len();
    let manual_color_box_count = total_color_box_count - pcg_color_box_count;

    let bounds = WorldPartitionBounds {
        minimap_bounds_m: minimap_bounds_m.unwrap_or(landscape_bounds_m),
        editor_region_bounds_m,
        landscape_origin_m,
        landscape_bounds_m,
        proxy_origins_bounds_m: proxy_bounds.finish(),
        pcg_box_bounds_m: pcg_box_bounds.finish(),
        manual_box_bounds_m: manual_box_bounds.finish(),
        all_box_bounds_m: all_box_bounds.finish(),
        grid_size_quads,
        component_size_quads,
        subsection_size_quads,
        num_subsections,
        proxy_count: landscape_proxies.len(),
        hlod_count: hlod_cells.len(),
        pcg_color_box_count,
        manual_color_box_count,
        total_color_box_count,
    };

    let data = SurvivalPartitionData {
        map_id: map.meta.id,
        map_name: map.meta.name.clone(),
        source_asset: map.meta.source.clone(),
        mode: map.meta.mode.clone(),
        mode_id: map.meta.mode_id,
        actor_count: map.actors.len(),
        starts,
        transfer_gates,
        pickups,
        structures,
        pcg_volumes,
        color_boxes,
        landscape_proxies,
        hlod_cells,
    };

    Ok((bounds, data))
}

fn classify_cave_structure(name: &str, class_name: &str) -> StructureCategory {
    if name.contains("wall") || name.contains("floor") {
        StructureCategory::Architecture
    } else if name.contains("plinth")
        || name.contains("panel")
        || name.contains("cornice")
        || name.contains("accent")
    {
        StructureCategory::ExhibitDisplay
    } else if class_name == "BP_TransferPlayerToLevel_Base_C" {
        StructureCategory::PortalFrame
    } else {
        StructureCategory::EnvironmentProp
    }
}

fn extract_cave_blockout(map: &RawMap) -> Result<CaveBlockoutAnchors, HyperWorldLoadError> {
    let mut playable_bounds = WorldBoundsMeters::EMPTY;
    let mut starts = Vec::new();
    let mut transfer_gates = Vec::new();
    let mut pickups = Vec::new();
    let mut info_points = Vec::new();
    let mut color_boxes = Vec::new();
    let mut structures = Vec::new();

    for actor in &map.actors {
        let (transform, parts) = evaluate_actor_and_parts(actor, FrameCm::IDENTITY)?;

        let in_playable_room = !actor.chain.is_empty()
            && !matches!(
                actor.kind.as_str(),
                "DirectionalLight"
                    | "SkyAtmosphere"
                    | "SkyLight"
                    | "VolumetricCloud"
                    | "ExponentialHeightFog"
            )
            && actor.name != "SM_SkySphere";
        if in_playable_room {
            playable_bounds.expand_point(transform.position_m);
        }

        if actor.kind == "BP_ChangeColor_Box_C" {
            color_boxes.push(build_color_box(actor, transform, &parts));
            continue;
        }

        if let Some(pickup) = build_pickup_anchor(actor, transform, &parts) {
            pickups.push(pickup);
            continue;
        }

        if let Some(nav_kind) = classify_navigation_kind(actor) {
            let nav = build_nav_anchor(map.meta.id, actor, nav_kind, transform);
            match nav_kind {
                NavigationAnchorKind::PlayerStart | NavigationAnchorKind::TransferArrival => {
                    starts.push(nav);
                }
                NavigationAnchorKind::TransferGate => {
                    transfer_gates.push(nav);
                    if !parts.is_empty() {
                        structures.push(build_structure_anchor(
                            actor,
                            StructureCategory::PortalFrame,
                            transform,
                            parts,
                        ));
                    }
                }
                NavigationAnchorKind::InformationPoint => {
                    info_points.push(nav);
                    if !parts.is_empty() {
                        structures.push(build_structure_anchor(
                            actor,
                            StructureCategory::ExhibitDisplay,
                            transform,
                            parts,
                        ));
                    }
                }
                _ => {}
            }
            continue;
        }

        if !parts.is_empty() {
            let category = classify_cave_structure(&actor.name, &actor.kind);
            structures.push(build_structure_anchor(actor, category, transform, parts));
        }
    }

    Ok(CaveBlockoutAnchors {
        map_id: map.meta.id,
        map_name: map.meta.name.clone(),
        source_asset: map.meta.source.clone(),
        mode: map.meta.mode.clone(),
        mode_id: map.meta.mode_id,
        actor_count: map.actors.len(),
        playable_bounds_m: playable_bounds.finish(),
        starts,
        transfer_gates,
        pickups,
        info_points,
        color_boxes,
        structures,
    })
}

fn extract_village_variant(
    map: &RawMap,
    parent_world_frame: FrameCm,
) -> Result<VillageVariantAnchors, HyperWorldLoadError> {
    let mut local_bounds = WorldBoundsMeters::EMPTY;
    let mut structures = Vec::with_capacity(16);
    let mut showcase_structures = Vec::with_capacity(16);

    let instance_root = parent_world_frame.child(FrameCm {
        p: map.pivot_cm,
        ..FrameCm::IDENTITY
    });
    let instance_fp = instance_root.to_foreplay_meters();

    for actor in &map.actors {
        if actor.kind != "StaticMeshActor" && actor.parts.is_empty() {
            continue;
        }
        let (local_tf, local_parts) = evaluate_actor_and_parts(actor, FrameCm::IDENTITY)?;
        local_bounds.expand_point(local_tf.position_m);
        structures.push(build_structure_anchor(
            actor,
            StructureCategory::ExhibitDisplay,
            local_tf,
            local_parts,
        ));

        let (world_tf, world_parts) = evaluate_actor_and_parts(actor, instance_root)?;
        showcase_structures.push(build_structure_anchor(
            actor,
            StructureCategory::ExhibitDisplay,
            world_tf,
            world_parts,
        ));
    }

    Ok(VillageVariantAnchors {
        map_id: map.meta.id,
        map_name: map.meta.name.clone(),
        source_asset: map.meta.source.clone(),
        actor_count: map.actors.len(),
        local_bounds_m: local_bounds.finish(),
        showcase_origin_m: instance_fp.position_m,
        showcase_yaw_rad: instance_fp.yaw_rad,
        structures,
        showcase_structures,
    })
}

fn extract_showcase_and_village_frame(
    showcase_map: &RawMap,
    lim_map: Option<&RawMap>,
    catalog_by_id: &BTreeMap<u32, &MapCatalogEntry>,
) -> Result<(ShowcaseAnchors, FrameCm, FrameCm), HyperWorldLoadError> {
    let mut world_bounds = WorldBoundsMeters::EMPTY;
    let mut landscape_origin_m = [0.0; 3];
    let mut starts = Vec::new();
    let mut fast_travel_presets = Vec::new();
    let mut teleport_locations = Vec::new();
    let mut respawn_locations = Vec::new();
    let mut child_level_refs = Vec::new();
    let mut gateways_and_shelters = Vec::new();

    let mut lim_showcase_frame = FrameCm::IDENTITY;

    for actor in &showcase_map.actors {
        let (transform, parts) = evaluate_actor_and_parts(actor, FrameCm::IDENTITY)?;
        if !actor.chain.is_empty() {
            world_bounds.expand_point(transform.position_m);
        }

        if actor.kind == "Landscape" {
            landscape_origin_m = transform.position_m;
        }

        if actor.child != 0 {
            let child_map_name = catalog_by_id
                .get(&actor.child)
                .map(|m| m.name.clone())
                .unwrap_or_default();
            let world_asset = actor
                .fields
                .as_ref()
                .and_then(|f| f.get("WorldAsset"))
                .and_then(JsonVal::as_arr)
                .and_then(|a| a.first())
                .and_then(JsonVal::as_str)
                .map(str::to_owned);
            child_level_refs.push(ChildLevelRef {
                actor_name: actor.name.clone(),
                class_name: actor.kind.clone(),
                guid: actor.guid.clone(),
                actor_id: actor.id,
                owner_id: actor.owner,
                child_map_id: actor.child,
                child_map_name,
                world_asset,
                tags: actor.tags.clone(),
                transform,
            });
            if actor.child == MAP_ID_LEVEL_INSTANCE_MANAGER {
                lim_showcase_frame = FrameCm::IDENTITY.follow(&actor.chain)?;
            }
            continue;
        }

        if let Some(nav_kind) = classify_navigation_kind(actor) {
            let nav = build_nav_anchor(showcase_map.meta.id, actor, nav_kind, transform);
            match nav_kind {
                NavigationAnchorKind::PlayerStart => starts.push(nav),
                NavigationAnchorKind::FastTravelPreset => fast_travel_presets.push(nav),
                NavigationAnchorKind::TeleportLocation => teleport_locations.push(nav),
                NavigationAnchorKind::RespawnLocation => respawn_locations.push(nav),
                _ => {}
            }
            continue;
        }

        if parts
            .iter()
            .any(|p| p.source.contains("regionalgateway") || p.source.contains("islandbusshelter"))
        {
            gateways_and_shelters.push(build_structure_anchor(
                actor,
                StructureCategory::ShowcaseGateway,
                transform,
                parts,
            ));
        }
    }

    // Compose Showcase -> LI_Level_Instance_Manager (pivot [0, 1815, 0]) -> LI_HyperVillage_Example
    let mut village_parent_frame = lim_showcase_frame;
    if let Some(lim) = lim_map {
        let lim_with_pivot = lim_showcase_frame.child(FrameCm {
            p: lim.pivot_cm,
            ..FrameCm::IDENTITY
        });
        lim_showcase_frame = lim_with_pivot;
        if let Some(village_actor) = lim.actors.iter().find(|a| a.child == MAP_ID_VILLAGE_01) {
            village_parent_frame = lim_with_pivot.follow(&village_actor.chain)?;
        } else {
            village_parent_frame = lim_with_pivot;
        }
    }

    let showcase = ShowcaseAnchors {
        map_id: showcase_map.meta.id,
        map_name: showcase_map.meta.name.clone(),
        source_asset: showcase_map.meta.source.clone(),
        mode: showcase_map.meta.mode.clone(),
        mode_id: showcase_map.meta.mode_id,
        actor_count: showcase_map.actors.len(),
        world_bounds_m: world_bounds.finish(),
        landscape_origin_m,
        starts,
        fast_travel_presets,
        teleport_locations,
        respawn_locations,
        child_level_refs,
        gateways_and_shelters,
    };

    Ok((showcase, lim_showcase_frame, village_parent_frame))
}

fn parse_world_json_bytes(bytes: &[u8]) -> Result<HyperSurvivalWorldData, HyperWorldLoadError> {
    let mut c = JsonCursor::new(bytes);
    c.expect_byte(b'{')?;
    let mut schema = String::new();
    let mut property_sha256 = String::new();
    let mut scanned_maps = Vec::new();

    if c.peek() != Some(b'}') {
        loop {
            let k = c.parse_string()?;
            c.expect_byte(b':')?;
            match k.as_str() {
                "schema" => schema = c.parse_string()?,
                "property_sha256" => property_sha256 = c.parse_string()?,
                "maps" => scanned_maps = scan_maps_catalog(&mut c)?,
                _ => c.skip_value()?,
            }
            match c.peek() {
                Some(b',') => c.pos += 1,
                Some(b'}') => break,
                _ => return Err(c.err("expected ',' or '}' at top level")),
            }
        }
    }
    c.expect_byte(b'}')?;
    c.skip_ws();
    if c.pos != bytes.len() {
        return Err(c.err("trailing data after world.json root object"));
    }

    if schema != WORLD_SCHEMA {
        return Err(HyperWorldLoadError::InvalidWorld(format!(
            "Unsupported schema '{schema}', expected '{WORLD_SCHEMA}'"
        )));
    }
    if property_sha256.len() != 64 || !property_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(HyperWorldLoadError::InvalidWorld(
            "Invalid or missing 64-hex property_sha256".into(),
        ));
    }

    let find_slice = |target_name: &str, target_id: u32| -> Option<&[u8]> {
        scanned_maps
            .iter()
            .find(|r| r.meta.name == target_name || r.meta.id == target_id)
            .map(|r| &bytes[r.byte_start..r.byte_end])
    };

    let wp_slice =
        find_slice("Map_Save_WorldPartition", MAP_ID_WORLD_PARTITION).ok_or_else(|| {
            HyperWorldLoadError::InvalidWorld("Missing Map_Save_WorldPartition".into())
        })?;
    let cave_slice =
        find_slice("Map_Save_Cave_Blockout", MAP_ID_CAVE_BLOCKOUT).ok_or_else(|| {
            HyperWorldLoadError::InvalidWorld("Missing Map_Save_Cave_Blockout".into())
        })?;
    let village_01_slice =
        find_slice("LI_HyperVillage_Example", MAP_ID_VILLAGE_01).ok_or_else(|| {
            HyperWorldLoadError::InvalidWorld("Missing LI_HyperVillage_Example".into())
        })?;
    let village_02_slice =
        find_slice("LI_HyperVillage_02_Example", MAP_ID_VILLAGE_02).ok_or_else(|| {
            HyperWorldLoadError::InvalidWorld("Missing LI_HyperVillage_02_Example".into())
        })?;
    let showcase_slice = find_slice("Map_GDS-C_Showcase", MAP_ID_SHOWCASE)
        .ok_or_else(|| HyperWorldLoadError::InvalidWorld("Missing Map_GDS-C_Showcase".into()))?;

    let wp_raw = parse_map_slice(wp_slice)?;
    let cave_raw = parse_map_slice(cave_slice)?;
    let village_01_raw = parse_map_slice(village_01_slice)?;
    let village_02_raw = parse_map_slice(village_02_slice)?;
    let showcase_raw = parse_map_slice(showcase_slice)?;
    let lim_raw = find_slice("LI_Level_Instance_Manager", MAP_ID_LEVEL_INSTANCE_MANAGER)
        .map(parse_map_slice)
        .transpose()?;

    let mut catalog_by_id = BTreeMap::new();
    let mut map_catalog = Vec::with_capacity(scanned_maps.len());
    for rec in &scanned_maps {
        map_catalog.push(rec.meta.clone());
    }
    for entry in &map_catalog {
        catalog_by_id.insert(entry.id, entry);
    }

    let (survival_partition_bounds, survival_partition) = extract_world_partition(&wp_raw)?;
    let cave_anchors = extract_cave_blockout(&cave_raw)?;
    let (showcase_anchors, lim_frame, village_parent_frame) =
        extract_showcase_and_village_frame(&showcase_raw, lim_raw.as_ref(), &catalog_by_id)?;
    let primary_variant = extract_village_variant(&village_01_raw, village_parent_frame)?;
    let alternate_variant = extract_village_variant(&village_02_raw, village_parent_frame)?;

    let village_anchors = VillageAnchors {
        level_instance_manager_map_id: lim_raw
            .as_ref()
            .map_or(MAP_ID_LEVEL_INSTANCE_MANAGER, |m| m.meta.id),
        level_instance_manager_actor_count: lim_raw.as_ref().map_or(0, |m| m.actors.len()),
        level_instance_manager_showcase_origin_m: lim_frame.to_foreplay_meters().position_m,
        primary_variant,
        alternate_variant,
    };

    Ok(HyperSurvivalWorldData {
        source_kind: WorldDataSource::MountedWorldJson,
        schema,
        property_sha256,
        total_map_count: map_catalog.len(),
        map_catalog,
        survival_partition_bounds,
        survival_partition,
        cave_anchors,
        village_anchors,
        showcase_anchors,
    })
}

// ============================================================================
// Deterministic Embedded Fallback Snapshot (verified from scene/world.json)
// ============================================================================

fn fallback_cube_part(
    part_id: u32,
    material_id: u32,
    tf: WorldTransformMeters,
) -> WorldPartPlacement {
    WorldPartPlacement {
        part_id,
        mesh_id: MESH_ID_BASIC_CUBE,
        source: "/engine/basicshapes/cube".into(),
        materials: vec![material_id],
        collision: true,
        hidden: false,
        instance_count: 1,
        transform: tf,
    }
}

fn fallback_nav(
    map_id: u32,
    actor_id: u32,
    owner_id: u32,
    name: &str,
    class_name: &str,
    guid: &str,
    kind: NavigationAnchorKind,
    start_tag: Option<&str>,
    interact_text: Option<&str>,
    tags: &[&str],
    ue_pos_cm: [f32; 3],
    ue_rot_deg: [f32; 3],
) -> NavigationAnchor {
    NavigationAnchor {
        name: name.into(),
        class_name: class_name.into(),
        guid: guid.into(),
        actor_id,
        owner_id,
        map_id,
        kind,
        start_tag: start_tag.map(str::to_owned),
        interact_text: interact_text.map(str::to_owned),
        tags: tags.iter().map(|s| (*s).to_owned()).collect(),
        transform: WorldTransformMeters::from_ue_trs(ue_pos_cm, ue_rot_deg, [1.0, 1.0, 1.0]),
    }
}

fn build_embedded_fallback() -> HyperSurvivalWorldData {
    let cave_structures_spec: &[(u32, &str, &str, u32, [f32; 3], [f32; 3], StructureCategory)] = &[
        (
            86,
            "Cave floor",
            "297B7DEC4CB438D83B406DA7C0E81B2A",
            7118,
            [-230.0, -1610.0, 145.0],
            [20.4, 20.4, 0.5],
            StructureCategory::Architecture,
        ),
        (
            93,
            "West wall",
            "C2743446454F1E5AF8B4B9A6A888A3F6",
            7109,
            [-1240.0, -1610.0, 670.0],
            [0.2, 20.4, 10.0],
            StructureCategory::Architecture,
        ),
        (
            94,
            "East wall",
            "7D4AE48C414DB67F732F938D62756866",
            7109,
            [780.0, -1610.0, 670.0],
            [0.2, 20.4, 10.0],
            StructureCategory::Architecture,
        ),
        (
            95,
            "South wall",
            "66907A0946F41CD9E6D98F8EB8C58BC4",
            7111,
            [-230.0, -2620.0, 670.0],
            [20.0, 0.2, 10.0],
            StructureCategory::Architecture,
        ),
        (
            96,
            "North wall",
            "DF87B51C4495489239A795811F4ECF95",
            7111,
            [-230.0, -600.0, 670.0],
            [20.0, 0.2, 10.0],
            StructureCategory::Architecture,
        ),
        (
            97,
            "Colour blocks plinth",
            "040E9EEE40A179C9C2FB5096706FAB6B",
            7111,
            [-666.20715, -910.0, 174.0],
            [8.0, 4.0, 0.1],
            StructureCategory::ExhibitDisplay,
        ),
        (
            98,
            "Colour blocks panel",
            "1EC304464FE67EEB3609A6AD09B05FF1",
            7124,
            [-666.20715, -706.0, 419.0],
            [8.0, 0.32, 5.0],
            StructureCategory::ExhibitDisplay,
        ),
        (
            99,
            "Colour blocks cornice",
            "E0536E1447AC8387B86F16A37EEC502C",
            7103,
            [-666.20715, -707.0, 664.0],
            [8.08, 0.4, 0.1],
            StructureCategory::ExhibitDisplay,
        ),
        (
            88,
            "Colour blocks accent",
            "3EB9484E453385091D50159044ED6100",
            7119,
            [-666.20715, -1109.0, 174.0],
            [8.0, 0.04, 0.08],
            StructureCategory::ExhibitDisplay,
        ),
        (
            89,
            "Pickups plinth",
            "A64982D248B012A8DEA29F88A132ADA0",
            7111,
            [286.02075, -910.0, 174.0],
            [8.0, 4.0, 0.1],
            StructureCategory::ExhibitDisplay,
        ),
        (
            90,
            "Pickups panel",
            "3ACF8BAA46F214CC4BD8F291DD88DA2E",
            7124,
            [286.02075, -706.0, 419.0],
            [8.0, 0.32, 5.0],
            StructureCategory::ExhibitDisplay,
        ),
        (
            91,
            "Pickups cornice",
            "0D6F453A43DC2A83F12F5AAE442AD8EE",
            7103,
            [286.02075, -707.0, 664.0],
            [8.08, 0.4, 0.1],
            StructureCategory::ExhibitDisplay,
        ),
        (
            92,
            "Pickups accent",
            "F1FCF450428C713F86843DBA57193D0C",
            7119,
            [286.02075, -1109.0, 174.0],
            [8.0, 0.04, 0.08],
            StructureCategory::ExhibitDisplay,
        ),
    ];

    let cave_structures: Vec<WorldStructureAnchor> = cave_structures_spec
        .iter()
        .map(|&(id, name, guid, mat, pos_cm, scale_ue, cat)| {
            let tf = WorldTransformMeters::from_ue_trs(pos_cm, [0.0, 0.0, 0.0], scale_ue);
            WorldStructureAnchor {
                name: name.into(),
                class_name: "StaticMeshActor".into(),
                guid: guid.into(),
                actor_id: id,
                owner_id: MAP_ID_CAVE_BLOCKOUT,
                category: cat,
                tags: Vec::new(),
                hidden: false,
                child_map_id: 0,
                transform: tf,
                parts: vec![fallback_cube_part(id, mat, tf)],
            }
        })
        .collect();

    let cave_pickups_spec: &[(u32, &str, &str, [f32; 3])] = &[
        (
            32,
            "BP_Pickup_Master4",
            "9A518A53B6DF3AB3A6FCE6C28D576141",
            [593.2847, -890.0598, 178.15886],
        ),
        (
            33,
            "BP_Pickup_Master5",
            "54A28E1F97E73992A3EEC7A4F84D7327",
            [335.1645, -890.0598, 179.0],
        ),
        (
            34,
            "BP_Pickup_Master6",
            "ADFC90FD882831B1B7DC6D1AE7BC5A3E",
            [224.58813, -890.0598, 179.0],
        ),
        (
            35,
            "BP_Pickup_Master7",
            "4AE1CC37780D3EC3967231FCB1D0994A",
            [-12.598878, -890.0598, 179.0],
        ),
    ];

    let cave_pickups: Vec<WorldPickupAnchor> = cave_pickups_spec
        .iter()
        .map(|&(id, name, guid, pos_cm)| WorldPickupAnchor {
            name: name.into(),
            class_name: "BP_Pickup_Base_C".into(),
            guid: guid.into(),
            actor_id: id,
            owner_id: MAP_ID_CAVE_BLOCKOUT,
            item_id: "3e5ea7de3260cd0c8d85550f".into(),
            row_name: "Wooden_Log".into(),
            quantity: 1,
            mesh_id: 7218,
            mesh_source:
                "/game/hyper/resourcepack/lowpoly/environments/trees/hilltree_tall_02/splitted/sm_hilltree_tall_02_log"
                    .into(),
            tags: Vec::new(),
            transform: WorldTransformMeters::from_ue_trs(pos_cm, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        })
        .collect();

    let cave_color_boxes_spec: &[(u32, &str, &str, [f32; 3])] = &[
        (
            25,
            "BP_ChangeColor_Box",
            "1CB92B1A9C3C38758B9FEA0FE24A30EE",
            [-475.0917, -920.6104, 229.04973],
        ),
        (
            26,
            "BP_ChangeColor_Box2",
            "BE65D6E3CF5C3C3889423C24F3ABA4A2",
            [-650.7968, -920.6104, 229.04973],
        ),
        (
            27,
            "BP_ChangeColor_Box3",
            "2243FA175FCD3B0382679768CDACC456",
            [-826.15125, -920.6104, 229.04973],
        ),
    ];

    let cave_color_boxes: Vec<ColorBoxPlacement> = cave_color_boxes_spec
        .iter()
        .map(|&(id, name, guid, pos_cm)| ColorBoxPlacement {
            name: name.into(),
            guid: guid.into(),
            actor_id: id,
            owner_id: MAP_ID_CAVE_BLOCKOUT,
            pcg_generated: false,
            material_ids: vec![8096],
            transform: WorldTransformMeters::from_ue_trs(pos_cm, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        })
        .collect();

    let cave_anchors = CaveBlockoutAnchors {
        map_id: MAP_ID_CAVE_BLOCKOUT,
        map_name: "Map_Save_Cave_Blockout".into(),
        source_asset: "/game/hyper/save/map/game_maps/map_save_cave_blockout".into(),
        mode: "GM_Save_Game_C".into(),
        mode_id: 8871,
        actor_count: EXPECTED_CAVE_BLOCKOUT_ACTORS,
        playable_bounds_m: WorldBoundsMeters::new([-26.2, 0.0, -7.8], [0.0, 6.7, 12.4]),
        starts: vec![
            fallback_nav(
                MAP_ID_CAVE_BLOCKOUT,
                61,
                MAP_ID_CAVE_BLOCKOUT,
                "PlayerStart_0",
                "PlayerStart",
                "5F2EA59B49CF59BCBAEB2C9FA4132858",
                NavigationAnchorKind::PlayerStart,
                None,
                None,
                &[],
                [0.0, -950.0, 100.0],
                [0.0, 90.0, 0.0],
            ),
            fallback_nav(
                MAP_ID_CAVE_BLOCKOUT,
                36,
                MAP_ID_CAVE_BLOCKOUT,
                "BP_PlayerStart_TransferPlayerToLevel",
                "BP_PlayerStart_TransferPlayerToLevel_C",
                "234652D530F038BE847E44384577E3D7",
                NavigationAnchorKind::TransferArrival,
                Some("TransferLevel"),
                None,
                &["TransferLevel"],
                [630.0, -1580.0, 262.0626],
                [0.0, -180.0, 0.0],
            ),
        ],
        transfer_gates: vec![fallback_nav(
            MAP_ID_CAVE_BLOCKOUT,
            37,
            MAP_ID_CAVE_BLOCKOUT,
            "BP_TransferPlayerToLevel_Base_Basic",
            "BP_TransferPlayerToLevel_Base_C",
            "1C2ECDEACA6131EEBA83978C245224B5",
            NavigationAnchorKind::TransferGate,
            None,
            None,
            &[],
            [710.0, -1590.0, 170.0],
            [0.0, 90.0, 0.0],
        )],
        pickups: cave_pickups,
        info_points: vec![
            fallback_nav(
                MAP_ID_CAVE_BLOCKOUT,
                29,
                MAP_ID_CAVE_BLOCKOUT,
                "Cave colour blocks",
                "BP_InformationPoint_C",
                "2B446A784EE67637C6E25883C4A0DD3B",
                NavigationAnchorKind::InformationPoint,
                None,
                None,
                &[],
                [-1060.0, -1185.0, 170.0],
                [0.0, 0.0, 0.0],
            ),
            fallback_nav(
                MAP_ID_CAVE_BLOCKOUT,
                30,
                MAP_ID_CAVE_BLOCKOUT,
                "Cave pickups",
                "BP_InformationPoint_C",
                "BE0BBCC6452B8CAEF840918E2C3AD5B4",
                NavigationAnchorKind::InformationPoint,
                None,
                None,
                &[],
                [480.0, -1190.0, 170.0],
                [0.0, 0.0, 0.0],
            ),
            fallback_nav(
                MAP_ID_CAVE_BLOCKOUT,
                31,
                MAP_ID_CAVE_BLOCKOUT,
                "Cave return gate",
                "BP_InformationPoint_C",
                "7362664C4AE76BB625B5D99FA4AF4648",
                NavigationAnchorKind::InformationPoint,
                None,
                None,
                &[],
                [610.0, -1910.0, 170.0],
                [0.0, 0.0, 0.0],
            ),
        ],
        color_boxes: cave_color_boxes,
        structures: cave_structures,
    };

    let survival_partition_bounds = WorldPartitionBounds {
        minimap_bounds_m: WorldBoundsMeters::new(
            [-1024.0, -128.0, -1024.0],
            [1024.0, 256.0, 1024.0],
        ),
        editor_region_bounds_m: Some(WorldBoundsMeters::new(
            [-1025.3619, -20971.52, -1024.9119],
            [1022.7685, 20971.52, 1024.8087],
        )),
        landscape_origin_m: [-1008.0, 1.0, 1008.0],
        landscape_bounds_m: WorldBoundsMeters::new([-1008.0, 1.0, -1008.0], [1008.0, 1.0, 1008.0]),
        proxy_origins_bounds_m: WorldBoundsMeters::new(
            [-1008.0, 1.0, -756.0],
            [756.0, 1.0, 1008.0],
        ),
        pcg_box_bounds_m: WorldBoundsMeters::new(
            [-98.692024, 0.0, -101.3911],
            [100.96501, 0.0, 98.28206],
        ),
        manual_box_bounds_m: WorldBoundsMeters::new(
            [-21.2743, 5.5667, -23.1336],
            [24.2946, 5.566701, 18.8544],
        ),
        all_box_bounds_m: WorldBoundsMeters::new(
            [-98.692024, 0.0, -101.3911],
            [100.96501, 5.566701, 98.28206],
        ),
        grid_size_quads: 252,
        component_size_quads: 126,
        subsection_size_quads: 63,
        num_subsections: 2,
        proxy_count: 64,
        hlod_count: 64,
        pcg_color_box_count: 3260,
        manual_color_box_count: 320,
        total_color_box_count: 3580,
    };

    let survival_partition = SurvivalPartitionData {
        map_id: MAP_ID_WORLD_PARTITION,
        map_name: "Map_Save_WorldPartition".into(),
        source_asset: "/game/hyper/save/map/game_maps/map_save_worldpartition".into(),
        mode: "GM_Save_Game_C".into(),
        mode_id: 8871,
        actor_count: EXPECTED_WORLD_PARTITION_ACTORS,
        starts: vec![fallback_nav(
            MAP_ID_WORLD_PARTITION,
            4,
            11760,
            "BP_PlayerStart_TransferPlayerToLevel",
            "BP_PlayerStart_TransferPlayerToLevel_C",
            "71427E7140B67F745EB43E8D785B8A48",
            NavigationAnchorKind::TransferArrival,
            Some("WorldPartition"),
            None,
            &[],
            [122.213776, 129.77632, 92.0],
            [0.0, 0.0, 0.0],
        )],
        transfer_gates: vec![fallback_nav(
            MAP_ID_WORLD_PARTITION,
            2,
            12049,
            "BP_TransferPlayerToLevel_Base_Basic",
            "BP_TransferPlayerToLevel_Base_C",
            "8FAE03BF4476B69B5E1587A749E5A158",
            NavigationAnchorKind::TransferGate,
            None,
            Some("Travel back to combined map"),
            &[],
            [83.1801, 381.12027, 49.184574],
            [0.0, 0.0, 0.0],
        )],
        pickups: Vec::new(),
        structures: Vec::new(),
        pcg_volumes: vec![WorldStructureAnchor {
            name: "PCG_RandomExample".into(),
            class_name: "PCGVolume".into(),
            guid: "9D76B9BE4B6502F166232C989BF9CF81".into(),
            actor_id: 11,
            owner_id: 10869,
            category: StructureCategory::LandscapeOrVolume,
            tags: Vec::new(),
            hidden: false,
            child_map_id: 0,
            transform: WorldTransformMeters::from_ue_trs(
                [141.78181, 119.87049, 128.0],
                [0.0, 0.0, 0.0],
                [100.0, 100.0, 10.0],
            ),
            parts: Vec::new(),
        }],
        color_boxes: Vec::new(),
        landscape_proxies: Vec::new(),
        hlod_cells: Vec::new(),
    };

    let village_primary_origin = [-46.832542, 4.72, 135.13867];
    let village_local_bounds =
        WorldBoundsMeters::new([-6.8834305, 0.0, -5.40625], [6.7165694, 3.7, 5.89375]);
    let village_anchors = VillageAnchors {
        level_instance_manager_map_id: MAP_ID_LEVEL_INSTANCE_MANAGER,
        level_instance_manager_actor_count: 63,
        level_instance_manager_showcase_origin_m: [-51.338684, 5.12, 136.62012],
        primary_variant: VillageVariantAnchors {
            map_id: MAP_ID_VILLAGE_01,
            map_name: "LI_HyperVillage_Example".into(),
            source_asset: "/game/hyper/levelinstancemanager/maps/example/li_hypervillage_example"
                .into(),
            actor_count: EXPECTED_VILLAGE_EXAMPLE_ACTORS,
            local_bounds_m: village_local_bounds,
            showcase_origin_m: village_primary_origin,
            showcase_yaw_rad: -1.5666773,
            structures: Vec::new(),
            showcase_structures: Vec::new(),
        },
        alternate_variant: VillageVariantAnchors {
            map_id: MAP_ID_VILLAGE_02,
            map_name: "LI_HyperVillage_02_Example".into(),
            source_asset:
                "/game/hyper/levelinstancemanager/maps/example/li_hypervillage_02_example".into(),
            actor_count: EXPECTED_VILLAGE_EXAMPLE_ACTORS,
            local_bounds_m: village_local_bounds,
            showcase_origin_m: village_primary_origin,
            showcase_yaw_rad: -1.5666773,
            structures: Vec::new(),
            showcase_structures: Vec::new(),
        },
    };

    let showcase_anchors = ShowcaseAnchors {
        map_id: MAP_ID_SHOWCASE,
        map_name: "Map_GDS-C_Showcase".into(),
        source_asset: "/game/hyper/_templates/gamedevelopmentsuite/core/maps/map_gds-c_showcase"
            .into(),
        mode: "GM_GDS-C_C".into(),
        mode_id: 9440,
        actor_count: EXPECTED_SHOWCASE_ACTORS,
        world_bounds_m: WorldBoundsMeters::new([-475.0, -10.43, -713.0], [925.0, 110.0, 697.6]),
        landscape_origin_m: [-361.6, 0.0, 697.6],
        starts: vec![fallback_nav(
            MAP_ID_SHOWCASE,
            3,
            MAP_ID_SHOWCASE,
            "Central station arrival",
            "PlayerStart",
            "",
            NavigationAnchorKind::PlayerStart,
            Some("CoreCentralStation"),
            None,
            &["CompleteCentralStation"],
            [19860.63, 8443.44, 617.5],
            [0.0, 36.574677, 0.0],
        )],
        fast_travel_presets: Vec::new(),
        teleport_locations: Vec::new(),
        respawn_locations: vec![fallback_nav(
            MAP_ID_SHOWCASE,
            0,
            MAP_ID_SHOWCASE,
            "Central station public respawn",
            "BP_Respawn_Location_OpenWorld_C",
            "",
            NavigationAnchorKind::RespawnLocation,
            None,
            None,
            &[],
            [19977.42, 8286.037, 617.5],
            [0.0, 36.574677, 0.0],
        )],
        child_level_refs: Vec::new(),
        gateways_and_shelters: Vec::new(),
    };

    let map_catalog = vec![
        MapCatalogEntry {
            id: MAP_ID_VILLAGE_02,
            name: "LI_HyperVillage_02_Example".into(),
            source: "/game/hyper/levelinstancemanager/maps/example/li_hypervillage_02_example"
                .into(),
            mode: String::new(),
            mode_id: 0,
            pivot_m: [0.0; 3],
        },
        MapCatalogEntry {
            id: MAP_ID_VILLAGE_01,
            name: "LI_HyperVillage_Example".into(),
            source: "/game/hyper/levelinstancemanager/maps/example/li_hypervillage_example".into(),
            mode: String::new(),
            mode_id: 0,
            pivot_m: [0.0; 3],
        },
        MapCatalogEntry {
            id: MAP_ID_LEVEL_INSTANCE_MANAGER,
            name: "LI_Level_Instance_Manager".into(),
            source: "/game/hyper/levelinstancemanager/maps/li_level_instance_manager".into(),
            mode: String::new(),
            mode_id: 0,
            pivot_m: [18.15, 0.0, 0.0],
        },
        MapCatalogEntry {
            id: MAP_ID_CAVE_BLOCKOUT,
            name: "Map_Save_Cave_Blockout".into(),
            source: "/game/hyper/save/map/game_maps/map_save_cave_blockout".into(),
            mode: "GM_Save_Game_C".into(),
            mode_id: 8871,
            pivot_m: [0.0; 3],
        },
        MapCatalogEntry {
            id: MAP_ID_WORLD_PARTITION,
            name: "Map_Save_WorldPartition".into(),
            source: "/game/hyper/save/map/game_maps/map_save_worldpartition".into(),
            mode: "GM_Save_Game_C".into(),
            mode_id: 8871,
            pivot_m: [0.0; 3],
        },
        MapCatalogEntry {
            id: MAP_ID_SHOWCASE,
            name: "Map_GDS-C_Showcase".into(),
            source: "/game/hyper/_templates/gamedevelopmentsuite/core/maps/map_gds-c_showcase"
                .into(),
            mode: "GM_GDS-C_C".into(),
            mode_id: 9440,
            pivot_m: [0.0; 3],
        },
    ];

    HyperSurvivalWorldData {
        source_kind: WorldDataSource::EmbeddedFallback,
        schema: WORLD_SCHEMA.into(),
        property_sha256: "0".repeat(64),
        total_map_count: 71,
        map_catalog,
        survival_partition_bounds,
        survival_partition,
        cave_anchors,
        village_anchors,
        showcase_anchors,
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
        (a[0] - b[0]).abs() <= eps && (a[1] - b[1]).abs() <= eps && (a[2] - b[2]).abs() <= eps
    }

    #[test]
    fn ue_to_foreplay_coordinate_and_chain_transforms() {
        assert_eq!(ue_cm_to_foreplay_m([100.0, 200.0, 300.0]), [2.0, 3.0, -1.0]);
        assert_eq!(foreplay_m_to_ue_cm([2.0, 3.0, -1.0]), [100.0, 200.0, 300.0]);
        assert_eq!(ue_scale_to_foreplay([0.2, 20.4, 10.0]), [20.4, 10.0, 0.2]);

        let central = WorldTransformMeters::from_ue_trs(
            [19860.62983004214, 8443.440610312686, 617.4999694824219],
            [0.0, 36.57467651367188, 0.0],
            [1.0, 1.0, 1.0],
        );
        assert!(approx_eq(
            central.position_m,
            [84.4344, 6.175, -198.6063],
            1e-4
        ));
        assert!((central.yaw_rad.to_degrees() - 36.57468).abs() < 1e-4);

        let a = ChainStepCm {
            pos_cm: [100.0, 0.0, 0.0],
            rot_deg: [0.0, 90.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            absolute: 0,
        };
        let mut b = a;
        let f = FrameCm::IDENTITY.follow(&[a, b]).unwrap();
        assert!(approx_eq(f.p, [100.0, 100.0, 0.0], 1e-3));
        b.absolute = 1;
        let f_abs = FrameCm::IDENTITY.follow(&[a, b]).unwrap();
        assert!(approx_eq(f_abs.p, [100.0, 0.0, 0.0], 1e-3));
    }

    #[test]
    fn synthetic_world_json_roundtrip_extracts_cave_partition_and_village() {
        let json = r#"{
            "classes": {},
            "maps": [
                {
                    "actors": [
                        {
                            "chain": [{"absolute": 0, "trs": [[-100800.0, -100800.0, 100.0], [0.0, 0.0, 0.0], [100.0, 100.0, 100.0]]}],
                            "child": 0, "class": "Landscape", "class_id": 0,
                            "fields": {"ComponentSizeQuads": 126, "GridSize": 252, "NumSubsections": 2, "SubsectionSizeQuads": 63},
                            "guid": "LAND01", "hidden": false, "id": 1, "name": "Landscape", "owner": 9931, "parts": [], "pickup": null, "start": null, "tags": []
                        },
                        {
                            "chain": [], "child": 0, "class": "WorldPartitionMiniMap", "class_id": 0,
                            "fields": {"MiniMapWorldBounds": {"max": [102400.0, 102400.0, 25600.0], "min": [-102400.0, -102400.0, -12800.0], "valid": true}},
                            "guid": "MM01", "hidden": false, "id": 3, "name": "WorldPartitionMiniMap", "owner": 9642, "parts": [], "pickup": null, "start": null, "tags": []
                        },
                        {
                            "chain": [{"absolute": 0, "trs": [[122.21, 129.78, 92.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]}],
                            "child": 0, "class": "BP_PlayerStart_TransferPlayerToLevel_C", "class_id": 0,
                            "fields": {"Spawn Tag": "WorldPartition"},
                            "guid": "PS01", "hidden": false, "id": 4, "name": "BP_PlayerStart_TransferPlayerToLevel", "owner": 11760, "parts": [], "pickup": null, "start": null, "tags": []
                        },
                        {
                            "chain": [{"absolute": 0, "trs": [[-500.0, 400.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]}],
                            "child": 0, "class": "BP_ChangeColor_Box_C", "class_id": 8863,
                            "fields": {"Tags": ["PCG Generated Actor"]},
                            "guid": "BOX01", "hidden": false, "id": 10, "name": "BP_ChangeColor_Box", "owner": 9555,
                            "parts": [{"chain": [{"absolute": 0, "trs": [[-500.0, 400.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]}], "collision": true, "hidden": false, "id": 3, "instances": null, "materials": [8096], "mesh": 1000001, "source": "/engine/basicshapes/cube"}],
                            "pickup": null, "start": null, "tags": ["PCG Generated Actor"]
                        }
                    ],
                    "id": 8873, "mode": "GM_Save_Game_C", "mode_id": 8871, "name": "Map_Save_WorldPartition", "pivot": [0.0, 0.0, 0.0], "source": "/game/wp"
                },
                {
                    "actors": [
                        {
                            "chain": [{"absolute": 0, "trs": [[-230.0, -1610.0, 145.0], [0.0, 0.0, 0.0], [20.4, 20.4, 0.5]]}],
                            "child": 0, "class": "StaticMeshActor", "class_id": 0, "fields": {},
                            "guid": "FLOOR1", "hidden": false, "id": 86, "name": "Cave floor", "owner": 8872,
                            "parts": [{"chain": [], "collision": true, "hidden": false, "id": 113, "instances": null, "materials": [7118], "mesh": 1000001, "source": "/engine/basicshapes/cube"}],
                            "pickup": null, "start": null, "tags": []
                        },
                        {
                            "chain": [{"absolute": 0, "trs": [[593.28, -890.06, 178.16], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]}],
                            "child": 0, "class": "BP_Pickup_Base_C", "class_id": 0, "fields": {},
                            "guid": "PICK1", "hidden": false, "id": 32, "name": "BP_Pickup_Master4", "owner": 8872,
                            "parts": [{"chain": [], "collision": true, "hidden": false, "id": 106, "instances": null, "materials": [], "mesh": 7218, "source": "/game/log"}],
                            "pickup": {"id": "3e5ea7de3260cd0c8d85550f", "quantity": 1, "row": "Wooden_Log"}, "start": null, "tags": []
                        },
                        {
                            "chain": [{"absolute": 0, "trs": [[0.0, -950.0, 100.0], [0.0, 90.0, 0.0], [1.0, 1.0, 1.0]]}],
                            "child": 0, "class": "PlayerStart", "class_id": 0, "fields": {},
                            "guid": "START1", "hidden": false, "id": 61, "name": "PlayerStart_0", "owner": 8872, "parts": [], "pickup": null, "start": "", "tags": []
                        }
                    ],
                    "id": 8872, "mode": "GM_Save_Game_C", "mode_id": 8871, "name": "Map_Save_Cave_Blockout", "pivot": [0.0, 0.0, 0.0], "source": "/game/cave"
                },
                {
                    "actors": [
                        {
                            "chain": [{"absolute": 0, "trs": [[400.0, 170.0, 40.0], [0.0, 0.0, 0.0], [1.0, 1.0, 3.75]]}],
                            "child": 0, "class": "StaticMeshActor", "class_id": 0, "fields": {},
                            "guid": "VCUBE1", "hidden": false, "id": 9, "name": "SM_Cube", "owner": 1904,
                            "parts": [{"chain": [], "collision": true, "hidden": false, "id": 25, "instances": null, "materials": [], "mesh": 7172, "source": "/game/hyper/resourcepack/levelprototyping/meshes/sm_cube"}],
                            "pickup": null, "start": null, "tags": []
                        }
                    ],
                    "id": 1904, "mode": "", "mode_id": 0, "name": "LI_HyperVillage_Example", "pivot": [0.0, 0.0, 0.0], "source": "/game/v1"
                },
                {
                    "actors": [
                        {
                            "chain": [{"absolute": 0, "trs": [[400.0, 170.0, 40.0], [0.0, 0.0, -60.0], [1.0, 1.0, 3.75]]}],
                            "child": 0, "class": "StaticMeshActor", "class_id": 0, "fields": {},
                            "guid": "VCUBE2", "hidden": false, "id": 9, "name": "SM_Cube", "owner": 1903,
                            "parts": [{"chain": [], "collision": true, "hidden": false, "id": 25, "instances": null, "materials": [7166], "mesh": 7172, "source": "/game/hyper/resourcepack/levelprototyping/meshes/sm_cube"}],
                            "pickup": null, "start": null, "tags": []
                        }
                    ],
                    "id": 1903, "mode": "", "mode_id": 0, "name": "LI_HyperVillage_02_Example", "pivot": [0.0, 0.0, 0.0], "source": "/game/v2"
                },
                {
                    "actors": [
                        {
                            "chain": [{"absolute": 0, "trs": [[-450.0, 150.0, -40.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]}],
                            "child": 1904, "class": "LevelInstance", "class_id": 0, "fields": {"WorldAsset": ["/Game/V1", "V1", ""]},
                            "guid": "VLREF", "hidden": false, "id": 103, "name": "LI_HyperVillage_Example", "owner": 1907, "parts": [], "pickup": null, "start": null, "tags": []
                        }
                    ],
                    "id": 1907, "mode": "", "mode_id": 0, "name": "LI_Level_Instance_Manager", "pivot": [0.0, 1815.0, 0.0], "source": "/game/lim"
                },
                {
                    "actors": [
                        {
                            "chain": [{"absolute": 0, "trs": [[-15000.0, -5000.0, 512.0], [0.0, -90.0, 0.0], [1.0, 1.0, 1.0]]}],
                            "child": 1907, "class": "LevelInstance", "class_id": 0, "fields": {},
                            "guid": "LIMREF", "hidden": false, "id": 10, "name": "Level Instance Manager", "owner": 9446, "parts": [], "pickup": null, "start": null, "tags": []
                        },
                        {
                            "chain": [{"absolute": 0, "trs": [[19860.63, 8443.44, 617.5], [0.0, 36.574677, 0.0], [1.0, 1.0, 1.0]]}],
                            "child": 0, "class": "PlayerStart", "class_id": 0, "fields": {},
                            "guid": "CS01", "hidden": false, "id": 3, "name": "Central station arrival", "owner": 9446, "parts": [], "pickup": null, "start": "CoreCentralStation", "tags": ["CompleteCentralStation"]
                        }
                    ],
                    "id": 9446, "mode": "GM_GDS-C_C", "mode_id": 9440, "name": "Map_GDS-C_Showcase", "pivot": [0.0, 0.0, 0.0], "source": "/game/showcase"
                }
            ],
            "property_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "schema": "foreplay.mounted_world/1",
            "startup": {"GameDefaultMap": 9446, "ServerDefaultMap": 9446}
        }"#;

        let parsed = HyperSurvivalWorldData::from_world_json_bytes(json.as_bytes()).unwrap();
        assert_eq!(parsed.source_kind, WorldDataSource::MountedWorldJson);
        assert_eq!(parsed.total_map_count, 6);
        assert_eq!(parsed.survival_partition.actor_count, 4);
        assert_eq!(parsed.survival_partition_bounds.pcg_color_box_count, 1);
        assert!(approx_eq(
            parsed.survival_partition.color_boxes[0]
                .transform
                .position_m,
            [4.0, 0.0, 5.0],
            1e-4
        ));
        assert_eq!(parsed.cave_anchors.actor_count, 3);
        assert_eq!(parsed.cave_anchors.pickups[0].row_name, "Wooden_Log");
        let (center, half, _) = parsed.cave_anchors.structures[0].unit_cube_box_m().unwrap();
        assert!(approx_eq(center, [-16.1, 1.45, 2.3], 1e-4));
        assert!(approx_eq(half, [10.2, 0.25, 10.2], 1e-4));
        let (vcenter, vhalf, _) = parsed.village_anchors.primary_variant.structures[0]
            .render_box_m()
            .unwrap();
        assert!(approx_eq(vcenter, [2.2, 2.275, -4.5], 1e-4));
        assert!(approx_eq(vhalf, [0.5, 1.875, 0.5], 1e-4));
        assert_eq!(parsed.showcase_anchors.child_level_refs.len(), 1);
        assert!(
            parsed
                .find_navigation_anchor("CoreCentralStation")
                .is_some()
        );
    }

    #[test]
    fn rejects_invalid_or_missing_world_json_gracefully() {
        let missing = HyperSurvivalWorldData::load_from_world_json("nonexistent/path/world.json");
        assert!(matches!(missing, Err(HyperWorldLoadError::Io(_))));

        let bad_schema = br#"{"schema":"wrong/0","property_sha256":"0000"}"#;
        assert!(matches!(
            HyperSurvivalWorldData::from_world_json_bytes(bad_schema),
            Err(HyperWorldLoadError::InvalidWorld(_))
        ));

        let truncated = br#"{"schema":"foreplay.mounted_world/1","maps":[{"#;
        assert!(matches!(
            HyperSurvivalWorldData::from_world_json_bytes(truncated),
            Err(HyperWorldLoadError::Json(_))
        ));

        let fallback = HyperSurvivalWorldData::load_or_embedded("nonexistent/path/world.json");
        assert!(fallback.is_fallback());
    }

    #[test]
    fn embedded_fallback_has_complete_finite_anchors() {
        let fb = HyperSurvivalWorldData::embedded_fallback();
        assert!(fb.is_fallback());
        assert_eq!(fb.total_map_count, 71);
        assert_eq!(fb.map_catalog.len(), 6);
        assert_eq!(
            fb.survival_partition.actor_count,
            EXPECTED_WORLD_PARTITION_ACTORS
        );
        assert_eq!(fb.cave_anchors.actor_count, EXPECTED_CAVE_BLOCKOUT_ACTORS);
        assert_eq!(
            fb.village_anchors.primary_variant.actor_count,
            EXPECTED_VILLAGE_EXAMPLE_ACTORS
        );
        assert_eq!(
            fb.village_anchors.alternate_variant.actor_count,
            EXPECTED_VILLAGE_EXAMPLE_ACTORS
        );
        assert_eq!(fb.showcase_anchors.actor_count, EXPECTED_SHOWCASE_ACTORS);
        assert_eq!(fb.cave_anchors.pickups.len(), 4);
        assert_eq!(fb.cave_anchors.info_points.len(), 3);
        assert_eq!(fb.cave_anchors.color_boxes.len(), 3);
        assert_eq!(fb.cave_anchors.structures.len(), 13);
        assert!(fb.cave_anchors.primary_spawn().is_some());
        assert!(fb.cave_anchors.return_arrival().is_some());
        assert!(fb.cave_anchors.return_gate().is_some());
        assert!(fb.survival_partition_bounds.minimap_bounds_m.is_valid());
        assert!(
            fb.survival_partition_bounds
                .minimap_bounds_m
                .contains_xz([0.0, 0.0, 0.0])
        );
        assert!(approx_eq(
            fb.survival_partition_bounds.minimap_bounds_m.size_m(),
            [2048.0, 384.0, 2048.0],
            1e-3
        ));
        assert!(approx_eq(
            fb.survival_partition_bounds.landscape_bounds_m.center_m(),
            [0.0, 1.0, 0.0],
            1e-3
        ));
        assert!(fb.find_navigation_anchor("WorldPartition").is_some());
        assert!(fb.find_navigation_anchor("TransferLevel").is_some());
        assert!(fb.find_navigation_anchor("CoreCentralStation").is_some());
        for nav in fb.all_navigation_anchors() {
            assert!(nav.transform.is_finite());
        }
        for s in &fb.cave_anchors.structures {
            let (c, h, _) = s.unit_cube_box_m().unwrap();
            assert!(c.iter().all(|v| v.is_finite()) && h.iter().all(|v| *v > 0.0));
        }
    }

    #[test]
    fn mounted_world_json_exact_counts_bounds_and_anchors() {
        let candidates = [
            DEFAULT_WORLD_JSON_PATH,
            "../../port_mounts/port-archives/hyper-gamedev-suite/scene/world.json",
        ];
        let Some(path) = candidates.iter().map(Path::new).find(|p| p.exists()) else {
            return;
        };

        let world = HyperSurvivalWorldData::load_from_world_json(path)
            .expect("mounted world.json must parse cleanly");
        assert!(!world.is_fallback());
        assert_eq!(world.schema, WORLD_SCHEMA);
        assert_eq!(world.total_map_count, 71);

        // 1. Map_Save_WorldPartition (id = 8873, 3723 actors)
        assert_eq!(world.survival_partition.map_id, MAP_ID_WORLD_PARTITION);
        assert_eq!(
            world.survival_partition.actor_count,
            EXPECTED_WORLD_PARTITION_ACTORS
        );
        assert_eq!(world.survival_partition_bounds.proxy_count, 64);
        assert_eq!(world.survival_partition_bounds.hlod_count, 64);
        assert_eq!(world.survival_partition_bounds.pcg_color_box_count, 3260);
        assert_eq!(world.survival_partition_bounds.manual_color_box_count, 320);
        assert_eq!(world.survival_partition_bounds.total_color_box_count, 3580);
        assert_eq!(world.survival_partition.color_boxes.len(), 3580);
        assert_eq!(world.survival_partition.landscape_proxies.len(), 64);
        assert_eq!(world.survival_partition.hlod_cells.len(), 64);
        assert!(approx_eq(
            world.survival_partition_bounds.minimap_bounds_m.min_m,
            [-1024.0, -128.0, -1024.0],
            1e-3
        ));
        assert!(approx_eq(
            world.survival_partition_bounds.minimap_bounds_m.max_m,
            [1024.0, 256.0, 1024.0],
            1e-3
        ));
        assert!(
            world
                .survival_partition
                .color_boxes
                .iter()
                .all(|b| b.transform.is_finite())
        );

        // 2. Map_Save_Cave_Blockout (id = 8872, 39 actors)
        assert_eq!(world.cave_anchors.map_id, MAP_ID_CAVE_BLOCKOUT);
        assert_eq!(
            world.cave_anchors.actor_count,
            EXPECTED_CAVE_BLOCKOUT_ACTORS
        );
        assert_eq!(world.cave_anchors.starts.len(), 2);
        assert_eq!(world.cave_anchors.transfer_gates.len(), 1);
        assert_eq!(world.cave_anchors.pickups.len(), 4);
        assert_eq!(world.cave_anchors.info_points.len(), 3);
        assert_eq!(world.cave_anchors.color_boxes.len(), 3);
        assert!(world.cave_anchors.playable_bounds_m.is_valid());
        assert!(approx_eq(
            world
                .cave_anchors
                .primary_spawn()
                .unwrap()
                .transform
                .position_m,
            [-9.5, 1.0, 0.0],
            1e-4
        ));
        assert!(
            world
                .cave_anchors
                .pickups
                .iter()
                .all(|p| p.row_name == "Wooden_Log" && p.transform.is_finite())
        );

        // 3. LI_HyperVillage_Example & LI_HyperVillage_02_Example (18 actors each)
        assert_eq!(
            world.village_anchors.primary_variant.map_id,
            MAP_ID_VILLAGE_01
        );
        assert_eq!(
            world.village_anchors.primary_variant.actor_count,
            EXPECTED_VILLAGE_EXAMPLE_ACTORS
        );
        assert_eq!(world.village_anchors.primary_variant.structures.len(), 16);
        assert_eq!(
            world.village_anchors.alternate_variant.map_id,
            MAP_ID_VILLAGE_02
        );
        assert_eq!(
            world.village_anchors.alternate_variant.actor_count,
            EXPECTED_VILLAGE_EXAMPLE_ACTORS
        );
        assert_eq!(world.village_anchors.alternate_variant.structures.len(), 16);
        assert!(approx_eq(
            world.village_anchors.primary_variant.showcase_origin_m,
            [-46.832542, 4.72, 135.13867],
            1e-3
        ));
        assert!(
            world
                .village_anchors
                .primary_variant
                .showcase_structures
                .iter()
                .all(|s| s.transform.is_finite())
        );

        // 4. Map_GDS-C_Showcase (id = 9446, 326 actors)
        assert_eq!(world.showcase_anchors.map_id, MAP_ID_SHOWCASE);
        assert_eq!(world.showcase_anchors.actor_count, EXPECTED_SHOWCASE_ACTORS);
        assert_eq!(world.showcase_anchors.child_level_refs.len(), 46);
        assert_eq!(world.showcase_anchors.fast_travel_presets.len(), 13);
        assert_eq!(world.showcase_anchors.teleport_locations.len(), 13);
        let station = world
            .find_navigation_anchor("CoreCentralStation")
            .expect("CoreCentralStation must exist in Showcase");
        assert!(approx_eq(
            station.transform.position_m,
            [84.4344, 6.175, -198.6063],
            1e-4
        ));
        assert!((station.transform.yaw_rad.to_degrees() - 36.57468).abs() < 1e-3);

        // Embedded fallback parity check against mounted anchors
        let fb = HyperSurvivalWorldData::embedded_fallback();
        assert!(approx_eq(
            fb.cave_anchors
                .primary_spawn()
                .unwrap()
                .transform
                .position_m,
            world
                .cave_anchors
                .primary_spawn()
                .unwrap()
                .transform
                .position_m,
            1e-4
        ));
        assert!(approx_eq(
            fb.survival_partition.starts[0].transform.position_m,
            world.survival_partition.starts[0].transform.position_m,
            1e-4
        ));
        assert!(approx_eq(
            fb.village_anchors.primary_variant.showcase_origin_m,
            world.village_anchors.primary_variant.showcase_origin_m,
            1e-3
        ));
    }
}
