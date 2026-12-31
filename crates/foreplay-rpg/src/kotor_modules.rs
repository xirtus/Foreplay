// SPDX-License-Identifier: MPL-2.0
//! KOTOR I/II Modular Area Packages, Dual-Axis Influence, Workbench Breakdown,
//! Passive Party Skill Resolution, Rename-Safe Display Names & Dual Combat Mode
//! (`foreplay-rpg::kotor_modules`).
//!
//! Clean-room **`MPL-2.0`** runtime extensions complementing [`crate::kotor_immersive`]:
//! - **E1 ([`FmodAreaPackage`]):** Odyssey `.mod`/`.lyt`/`.vis`/`.wok`/`.git`-equivalent
//!   modular level package with room visibility BFS, surface-tagged walkmesh queries,
//!   structural validation, and canonical [`foreplay_ir::IrScene`] export.
//! - **E3 ([`DualAxisAlignment`], [`CompanionInfluenceMatrix`]):** Independent Light/Dark
//!   (`harmony_ego`) and Grounded/Out-of-Touch (`grounded_spectacle`) axes plus per-companion
//!   influence drift, prestige/training unlocks, and [`crate::SaveLedger`] round-trip.
//! - **E4 ([`WorkbenchBreakdownTable`], [`ModdedGearInstance`], [`PartySkillResolver`]):**
//!   KOTOR 2 component/circuit breakdown, 5-slot instrument/armor/robot mod sockets, and
//!   automatic highest-party-member passive skill resolution.
//! - **E6 ([`DualCombatController`]):** Seamless mode toggle across classic 3s RTwP d20
//!   ([`crate::kotor_immersive::D20CombatRoundQueue`]), real-time Action Duel
//!   ([`foreplay_abilities::duel`]), and beat-quantized Encore Showdown scoring.
//! - **[`DisplayNameTable`]:** Rename-safe `dialog.tlk`-style string table separating
//!   immutable internal IDs from working codenames vs. public IP display names.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroU32;

use bevy_ecs::prelude::Resource;
use foreplay_abilities::duel::{AtbGauge, CombatStance};
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::kotor_immersive::{
    D20CombatRoundQueue, D20RoundTickReport, KotorSkill, TwoDaTable,
};
use crate::{Inventory, ItemCatalog, RpgError, SaveLedger};

/// Errors returned by [`kotor_modules`](crate::kotor_modules) operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum KotorModuleError {
    #[error("module `{module_id}` validation failed: {issues:?}")]
    InvalidModule {
        module_id: String,
        issues: Vec<String>,
    },
    #[error("unknown room `{0}` in area module")]
    UnknownRoom(String),
    #[error("unknown workbench breakdown recipe for item `{0}`")]
    UnknownBreakdownItem(String),
    #[error("mod `{mod_id}` targets slot {expected:?}, not {actual:?}")]
    ModSlotMismatch {
        mod_id: String,
        expected: GearModSlotKind,
        actual: GearModSlotKind,
    },
    #[error("unknown companion `{0}` in influence matrix")]
    UnknownCompanion(String),
    #[error(transparent)]
    Rpg(#[from] RpgError),
}

// ============================================================================
// 0. Rename-Safe DisplayNameTable (dialog.tlk equivalent)
// ============================================================================

/// Selects which display column [`DisplayNameTable`] resolves at runtime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DisplayNameMode {
    /// Familiar internal dev codenames (e.g. `Jem`, `Rio`, `Mutan`).
    #[default]
    Codename,
    /// Public/original IP aliases (e.g. `Star Light`, `Quest Cosmonaut`).
    PublicAlias,
}

/// Rename-safe string table mapping immutable IDs to swappable display names.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayNameTable {
    pub mode: DisplayNameMode,
    pub codenames: BTreeMap<String, String>,
    pub public_aliases: BTreeMap<String, String>,
}

impl DisplayNameTable {
    /// Builds a [`DisplayNameTable`] from a parsed [`TwoDaTable`] with columns
    /// `id`, `codename`, and `public_alias`.
    #[must_use]
    pub fn from_twoda(table: &TwoDaTable, mode: DisplayNameMode) -> Self {
        let mut out = Self {
            mode,
            codenames: BTreeMap::new(),
            public_aliases: BTreeMap::new(),
        };
        for row in 0..table.row_count() {
            let Some(id) = table.get_str(row, "id") else {
                continue;
            };
            if let Some(code) = table.get_str(row, "codename") {
                out.codenames.insert(id.to_string(), code.to_string());
            }
            if let Some(alias) = table.get_str(row, "public_alias") {
                out.public_aliases
                    .insert(id.to_string(), alias.to_string());
            }
        }
        out
    }

    /// Resolves `id` according to the active [`DisplayNameMode`], falling back to the
    /// alternate name or raw `id`.
    #[must_use]
    pub fn resolve<'a>(&'a self, id: &'a str) -> &'a str {
        match self.mode {
            DisplayNameMode::Codename => self
                .codenames
                .get(id)
                .or_else(|| self.public_aliases.get(id))
                .map(String::as_str)
                .unwrap_or(id),
            DisplayNameMode::PublicAlias => self
                .public_aliases
                .get(id)
                .or_else(|| self.codenames.get(id))
                .map(String::as_str)
                .unwrap_or(id),
        }
    }
}

// ============================================================================
// 1. E1 — Modular Area Package (.fmod = .lyt + .vis + .wok + .git)
// ============================================================================

/// Surface classification on walkmesh polygons (Odyssey `.wok` surface materials).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WalkmeshSurfaceKind {
    #[default]
    Walk,
    NonWalk,
    Metal,
    NeonGlass,
    Wood,
    Carpet,
    Water,
    Hazard,
    Trigger,
}

impl WalkmeshSurfaceKind {
    #[must_use]
    pub const fn is_walkable(self) -> bool {
        !matches!(self, Self::NonWalk | Self::Hazard)
    }
}

/// 2D/3D axis-aligned or convex walkmesh zone for fast deterministic ground & surface checks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WalkmeshTriangle {
    pub room_id: String,
    pub vertices: [[f32; 3]; 3],
    pub surface: WalkmeshSurfaceKind,
}

impl WalkmeshTriangle {
    /// Checks whether world XZ point `(x, z)` lies inside this triangle (2D barycentric test).
    #[must_use]
    pub fn contains_xz(&self, x: f32, z: f32) -> bool {
        let [a, b, c] = self.vertices;
        let v0x = c[0] - a[0];
        let v0z = c[2] - a[2];
        let v1x = b[0] - a[0];
        let v1z = b[2] - a[2];
        let v2x = x - a[0];
        let v2z = z - a[2];

        let dot00 = v0x * v0x + v0z * v0z;
        let dot01 = v0x * v1x + v0z * v1z;
        let dot02 = v0x * v2x + v0z * v2z;
        let dot11 = v1x * v1x + v1z * v1z;
        let dot12 = v1x * v2x + v1z * v2z;

        let denom = dot00 * dot11 - dot01 * dot01;
        if denom.abs() < 1e-6 {
            return false;
        }
        let inv = 1.0 / denom;
        let u = (dot11 * dot02 - dot01 * dot12) * inv;
        let v = (dot00 * dot12 - dot01 * dot02) * inv;
        u >= -1e-4 && v >= -1e-4 && (u + v) <= 1.0001
    }

    /// Interpolates approximate Y elevation at `(x, z)` (mean vertex Y fallback for degenerate tris).
    #[must_use]
    pub fn sample_y(&self, x: f32, z: f32) -> f32 {
        let [a, b, c] = self.vertices;
        let det = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
        if det.abs() < 1e-6 {
            return (a[1] + b[1] + c[1]) / 3.0;
        }
        let l1 = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / det;
        let l2 = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / det;
        let l3 = 1.0 - l1 - l2;
        l1 * a[1] + l2 * b[1] + l3 * c[1]
    }
}

/// Static room piece placement in an area module (Odyssey `.lyt` entry).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoomLayoutEntry {
    pub room_id: String,
    pub kit_asset: String,
    pub position: [f32; 3],
    pub rotation_yaw_deg: f32,
    pub bounds_half_extents: [f32; 3],
    #[serde(default)]
    pub planar_reflection: bool,
}

/// Dynamic placement instance kind (Odyssey `.git` object categories).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AreaPlacementKind {
    Npc,
    CuteBot,
    Door,
    Trigger,
    Placeable,
    Workbench,
    IceTerminal,
    LootContainer,
    Waypoint,
    CameraAnchor,
    ModuleTransition,
}

/// Dynamic entity/object placed inside an area module (Odyssey `.git` instance).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AreaPlacement {
    pub id: String,
    pub room_id: String,
    pub kind: AreaPlacementKind,
    pub display_name_id: String,
    #[serde(default)]
    pub asset_res_path: Option<String>,
    pub position: [f32; 3],
    pub rotation_yaw_deg: f32,
    #[serde(default)]
    pub script_hooks: BTreeMap<String, String>,
    #[serde(default)]
    pub dialogue_ref: Option<String>,
    #[serde(default)]
    pub target_module: Option<String>,
    #[serde(default)]
    pub target_waypoint: Option<String>,
    #[serde(default)]
    pub locked: bool,
    #[serde(default)]
    pub security_dc: i32,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Self-contained KOTOR-style modular area package (`.fmod` = `.lyt` + `.vis` + `.wok` + `.git`).
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FmodAreaPackage {
    pub module_id: String,
    pub display_name_id: String,
    pub sky_preset: String,
    pub music_stem_manifest: String,
    pub default_spawn_waypoint: String,
    pub combat_allowed: bool,
    pub rooms: Vec<RoomLayoutEntry>,
    /// Room-to-room adjacency visibility graph (`.vis` equivalent).
    pub visibility: BTreeMap<String, Vec<String>>,
    /// Surface-tagged walkmesh triangles (`.wok` equivalent).
    pub walkmesh: Vec<WalkmeshTriangle>,
    /// Dynamic placed objects (`.git` equivalent).
    pub placements: Vec<AreaPlacement>,
}

impl FmodAreaPackage {
    /// Returns the set of rooms visible within `max_hops` portal steps of `current_room`.
    pub fn visible_rooms(
        &self,
        current_room: &str,
        max_hops: usize,
    ) -> Result<BTreeSet<String>, KotorModuleError> {
        if !self.rooms.iter().any(|r| r.room_id == current_room) {
            return Err(KotorModuleError::UnknownRoom(current_room.to_string()));
        }
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        visited.insert(current_room.to_string());
        queue.push_back((current_room.to_string(), 0usize));
        while let Some((room, depth)) = queue.pop_front() {
            if depth >= max_hops {
                continue;
            }
            if let Some(neighbors) = self.visibility.get(&room) {
                for next in neighbors {
                    if visited.insert(next.clone()) {
                        queue.push_back((next.clone(), depth + 1));
                    }
                }
            }
        }
        Ok(visited)
    }

    /// Queries the walkmesh at world `(x, z)`, returning `(surface, ground_y, room_id)` if valid.
    #[must_use]
    pub fn query_walkmesh(&self, x: f32, z: f32) -> Option<(WalkmeshSurfaceKind, f32, &str)> {
        for tri in &self.walkmesh {
            if tri.contains_xz(x, z) {
                return Some((tri.surface, tri.sample_y(x, z), tri.room_id.as_str()));
            }
        }
        None
    }

    /// Finds a placement by stable ID.
    #[must_use]
    pub fn find_placement(&self, id: &str) -> Option<&AreaPlacement> {
        self.placements.iter().find(|p| p.id == id)
    }

    /// Validates referential integrity across layout rooms, visibility graph, walkmesh, and placements.
    pub fn validate(&self) -> Result<(), KotorModuleError> {
        let mut issues = Vec::new();
        let mut room_ids = BTreeSet::new();
        for room in &self.rooms {
            if !room_ids.insert(room.room_id.clone()) {
                issues.push(format!("duplicate room_id `{}`", room.room_id));
            }
        }
        if room_ids.is_empty() {
            issues.push("module has zero rooms".to_string());
        }
        for (src, dsts) in &self.visibility {
            if !room_ids.contains(src) {
                issues.push(format!("visibility references unknown room `{src}`"));
            }
            for dst in dsts {
                if !room_ids.contains(dst) {
                    issues.push(format!(
                        "visibility from `{src}` references unknown room `{dst}`"
                    ));
                }
            }
        }
        for (idx, tri) in self.walkmesh.iter().enumerate() {
            if !room_ids.contains(&tri.room_id) {
                issues.push(format!(
                    "walkmesh triangle {idx} references unknown room `{}`",
                    tri.room_id
                ));
            }
        }
        let mut placement_ids = BTreeSet::new();
        let mut has_default_spawn = false;
        for pl in &self.placements {
            if !placement_ids.insert(pl.id.clone()) {
                issues.push(format!("duplicate placement id `{}`", pl.id));
            }
            if !room_ids.contains(&pl.room_id) {
                issues.push(format!(
                    "placement `{}` references unknown room `{}`",
                    pl.id, pl.room_id
                ));
            }
            if pl.id == self.default_spawn_waypoint {
                has_default_spawn = true;
            }
        }
        if !has_default_spawn {
            issues.push(format!(
                "default_spawn_waypoint `{}` not found in placements",
                self.default_spawn_waypoint
            ));
        }

        if issues.is_empty() {
            Ok(())
        } else {
            Err(KotorModuleError::InvalidModule {
                module_id: self.module_id.clone(),
                issues,
            })
        }
    }

    /// Exports this area package into a canonical [`IrScene`] so Foreplay Studio and
    /// `foreplay-player` share one single source of truth.
    ///
    /// Losslessly serializes room layout entries, `.vis` room adjacency (`visibility_json`),
    /// `.wok` walkmesh triangles (`NavigationRegion3D` child `"kotor_walkmesh"`), and per-placement
    /// `script_hooks` (`script_hooks_json` + individual `hook_<event>` properties).
    #[must_use]
    pub fn to_ir_scene(&self) -> IrScene {
        let node_id = |index: u32| NodeId {
            index,
            generation: NonZeroU32::MIN,
        };

        let mut scene = IrScene::new(self.module_id.clone());
        let root_id = node_id(1);
        let mut root_props = BTreeMap::new();
        root_props.insert("module_id".into(), IrValue::String(self.module_id.clone()));
        root_props.insert(
            "display_name_id".into(),
            IrValue::String(self.display_name_id.clone()),
        );
        root_props.insert(
            "sky_preset".into(),
            IrValue::String(self.sky_preset.clone()),
        );
        root_props.insert(
            "music_stem_manifest".into(),
            IrValue::String(self.music_stem_manifest.clone()),
        );
        root_props.insert(
            "default_spawn_waypoint".into(),
            IrValue::String(self.default_spawn_waypoint.clone()),
        );
        root_props.insert("combat_allowed".into(), IrValue::Bool(self.combat_allowed));
        let visibility_json =
            serde_json::to_string(&self.visibility).unwrap_or_else(|_| "{}".into());
        root_props.insert(
            "visibility_json".into(),
            IrValue::String(visibility_json),
        );
        scene.nodes.insert(
            root_id,
            IrNode {
                id: root_id,
                name: self.module_id.clone(),
                class_name: "Node3D".into(),
                parent: None,
                instance_scene: None,
                properties: root_props,
                groups: vec!["kotor_module_root".into()],
            },
        );

        let mut next_idx: u32 = 2;

        // Serialize walkmesh triangles losslessly as a child NavigationRegion3D node.
        let walkmesh_nid = node_id(next_idx);
        next_idx = next_idx.saturating_add(1);
        let walkmesh_json = serde_json::to_string(&self.walkmesh).unwrap_or_else(|_| "[]".into());
        let mut walkmesh_props = BTreeMap::new();
        walkmesh_props.insert("walkmesh_json".into(), IrValue::String(walkmesh_json));
        walkmesh_props.insert(
            "triangle_count".into(),
            IrValue::I64(self.walkmesh.len() as i64),
        );
        scene.nodes.insert(
            walkmesh_nid,
            IrNode {
                id: walkmesh_nid,
                name: "kotor_walkmesh".into(),
                class_name: "NavigationRegion3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: walkmesh_props,
                groups: vec!["kotor_walkmesh".into()],
            },
        );

        let mut room_node_ids = BTreeMap::new();

        for room in &self.rooms {
            let nid = node_id(next_idx);
            next_idx = next_idx.saturating_add(1);
            let mut props = BTreeMap::new();
            props.insert("position".into(), IrValue::Vec3(room.position));
            props.insert(
                "rotation_yaw_deg".into(),
                IrValue::F64(f64::from(room.rotation_yaw_deg)),
            );
            props.insert("kit_asset".into(), IrValue::ResourcePath(room.kit_asset.clone()));
            props.insert(
                "bounds_half_extents".into(),
                IrValue::Vec3(room.bounds_half_extents),
            );
            props.insert(
                "planar_reflection".into(),
                IrValue::Bool(room.planar_reflection),
            );
            scene.nodes.insert(
                nid,
                IrNode {
                    id: nid,
                    name: room.room_id.clone(),
                    class_name: "Node3D".into(),
                    parent: Some(root_id),
                    instance_scene: None,
                    properties: props,
                    groups: vec!["kotor_room".into()],
                },
            );
            room_node_ids.insert(room.room_id.clone(), nid);
        }

        for pl in &self.placements {
            let nid = node_id(next_idx);
            next_idx = next_idx.saturating_add(1);
            let parent = room_node_ids.get(&pl.room_id).copied().unwrap_or(root_id);
            let mut props = BTreeMap::new();
            props.insert("placement_id".into(), IrValue::String(pl.id.clone()));
            props.insert("room_id".into(), IrValue::String(pl.room_id.clone()));
            props.insert(
                "placement_kind".into(),
                IrValue::String(format!("{:?}", pl.kind)),
            );
            props.insert(
                "display_name_id".into(),
                IrValue::String(pl.display_name_id.clone()),
            );
            props.insert("position".into(), IrValue::Vec3(pl.position));
            props.insert(
                "rotation_yaw_deg".into(),
                IrValue::F64(f64::from(pl.rotation_yaw_deg)),
            );
            props.insert("locked".into(), IrValue::Bool(pl.locked));
            props.insert("security_dc".into(), IrValue::I64(i64::from(pl.security_dc)));
            if let Some(asset) = &pl.asset_res_path {
                props.insert("asset_path".into(), IrValue::ResourcePath(asset.clone()));
            }
            if let Some(dlg) = &pl.dialogue_ref {
                props.insert("dialogue_ref".into(), IrValue::ResourcePath(dlg.clone()));
            }
            if let Some(target_mod) = &pl.target_module {
                props.insert("target_module".into(), IrValue::String(target_mod.clone()));
            }
            if let Some(target_wp) = &pl.target_waypoint {
                props.insert(
                    "target_waypoint".into(),
                    IrValue::String(target_wp.clone()),
                );
            }
            if !pl.script_hooks.is_empty() {
                let hooks_json =
                    serde_json::to_string(&pl.script_hooks).unwrap_or_else(|_| "{}".into());
                props.insert("script_hooks_json".into(), IrValue::String(hooks_json));
                for (hook_event, script_ref) in &pl.script_hooks {
                    props.insert(
                        format!("hook_{hook_event}"),
                        IrValue::String(script_ref.clone()),
                    );
                }
            }
            let class_name = match pl.kind {
                AreaPlacementKind::Npc | AreaPlacementKind::CuteBot => "CharacterBody3D",
                AreaPlacementKind::Trigger | AreaPlacementKind::ModuleTransition => "Area3D",
                AreaPlacementKind::CameraAnchor => "Camera3D",
                _ => "StaticBody3D",
            };
            let mut groups = pl.tags.clone();
            groups.push(format!("kotor_{:?}", pl.kind).to_lowercase());
            scene.nodes.insert(
                nid,
                IrNode {
                    id: nid,
                    name: pl.id.clone(),
                    class_name: class_name.into(),
                    parent: Some(parent),
                    instance_scene: None,
                    properties: props,
                    groups,
                },
            );
        }

        scene
    }

    /// Reads lossless `.wok` [`WalkmeshTriangle`] data back from an [`IrScene`] exported
    /// by [`Self::to_ir_scene`].
    #[must_use]
    pub fn walkmesh_from_ir_scene(scene: &IrScene) -> Vec<WalkmeshTriangle> {
        let Some(node) = scene.nodes.values().find(|n| {
            n.name == "kotor_walkmesh"
                || n.groups.iter().any(|g| g == "kotor_walkmesh")
                || (n.class_name == "NavigationRegion3D"
                    && n.properties.contains_key("walkmesh_json"))
        }) else {
            return Vec::new();
        };
        let Some(IrValue::String(raw_json)) = node.properties.get("walkmesh_json") else {
            return Vec::new();
        };
        serde_json::from_str::<Vec<WalkmeshTriangle>>(raw_json).unwrap_or_default()
    }

    /// Reads lossless `.vis` room adjacency map back from an [`IrScene`] exported
    /// by [`Self::to_ir_scene`].
    #[must_use]
    pub fn visibility_from_ir_scene(scene: &IrScene) -> BTreeMap<String, Vec<String>> {
        let Some(node) = scene.nodes.values().find(|n| {
            n.properties.contains_key("visibility_json")
                || n.name == "kotor_visibility"
                || n.groups.iter().any(|g| g == "kotor_module_root")
        }) else {
            return BTreeMap::new();
        };
        let Some(IrValue::String(raw_json)) = node.properties.get("visibility_json") else {
            return BTreeMap::new();
        };
        serde_json::from_str::<BTreeMap<String, Vec<String>>>(raw_json).unwrap_or_default()
    }

    /// Reads per-placement `script_hooks` from an [`IrNode`] (supporting both
    /// `script_hooks_json` and individual `hook_<event>` string properties).
    #[must_use]
    pub fn script_hooks_from_node(node: &IrNode) -> BTreeMap<String, String> {
        let mut hooks = match node.properties.get("script_hooks_json") {
            Some(IrValue::String(raw)) => {
                serde_json::from_str::<BTreeMap<String, String>>(raw).unwrap_or_default()
            }
            _ => BTreeMap::new(),
        };
        for (key, value) in &node.properties {
            if let Some(event_name) = key.strip_prefix("hook_")
                && !event_name.is_empty()
                && let IrValue::String(script_ref) = value
            {
                hooks.insert(event_name.to_string(), script_ref.clone());
            }
        }
        hooks
    }
}

/// Hydrated room entry reconstructed from an [`IrScene`] node in group `"kotor_room"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HydratedKotorRoom {
    pub room_id: String,
    pub kit_asset: String,
    pub position: [f32; 3],
    pub rotation_yaw_deg: f32,
    pub bounds_half_extents: [f32; 3],
    pub planar_reflection: bool,
}

/// Hydrated placement entry reconstructed from an [`IrScene`] KOTOR placement node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HydratedKotorPlacement {
    pub id: String,
    pub room_id: String,
    pub kind_label: String,
    pub display_name_id: String,
    pub asset_path: Option<String>,
    pub dialogue_ref: Option<String>,
    pub target_module: Option<String>,
    pub target_waypoint: Option<String>,
    pub position: [f32; 3],
    pub rotation_yaw_deg: f32,
    pub locked: bool,
    pub security_dc: i32,
    pub script_hooks: BTreeMap<String, String>,
    pub tags: Vec<String>,
}

/// Runtime-hydrated KOTOR modular area extracted cleanly from a canonical [`IrScene`] / `.fscn`.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HydratedKotorArea {
    pub module_id: String,
    pub display_name_id: String,
    pub sky_preset: String,
    pub music_stem_manifest: String,
    pub default_spawn_waypoint: String,
    pub combat_allowed: bool,
    pub rooms: Vec<HydratedKotorRoom>,
    pub placements: Vec<HydratedKotorPlacement>,
    pub walkmesh: Vec<WalkmeshTriangle>,
    pub visibility: BTreeMap<String, Vec<String>>,
}

impl HydratedKotorArea {
    /// Hydrates a [`HydratedKotorArea`] from `scene` when any KOTOR module markers
    /// (`kotor_module_root`, `kotor_room`, `kotor_walkmesh`, `visibility_json`) are present.
    #[must_use]
    pub fn from_ir_scene(scene: &IrScene) -> Option<Self> {
        let root_node = scene
            .nodes
            .values()
            .find(|n| n.groups.iter().any(|g| g == "kotor_module_root"));
        let has_kotor_rooms = scene
            .nodes
            .values()
            .any(|n| n.groups.iter().any(|g| g == "kotor_room"));
        let has_walkmesh = scene.nodes.values().any(|n| {
            n.name == "kotor_walkmesh"
                || n.groups.iter().any(|g| g == "kotor_walkmesh")
                || n.properties.contains_key("walkmesh_json")
        });
        if root_node.is_none() && !has_kotor_rooms && !has_walkmesh {
            return None;
        }

        let str_prop = |node: &IrNode, key: &str| -> Option<String> {
            match node.properties.get(key) {
                Some(IrValue::String(s) | IrValue::ResourcePath(s) | IrValue::NodePath(s)) => {
                    Some(s.clone())
                }
                _ => None,
            }
        };
        let f32_prop = |node: &IrNode, key: &str| -> Option<f32> {
            match node.properties.get(key) {
                Some(IrValue::F64(v)) if v.is_finite() => Some(*v as f32),
                Some(IrValue::I64(v)) => Some(*v as f32),
                _ => None,
            }
        };
        let bool_prop = |node: &IrNode, key: &str| -> Option<bool> {
            match node.properties.get(key) {
                Some(IrValue::Bool(b)) => Some(*b),
                _ => None,
            }
        };
        let vec3_prop = |node: &IrNode, key: &str| -> Option<[f32; 3]> {
            match node.properties.get(key) {
                Some(IrValue::Vec3(v)) if v.iter().all(|c| c.is_finite()) => Some(*v),
                _ => None,
            }
        };

        let module_id = root_node
            .and_then(|n| str_prop(n, "module_id"))
            .unwrap_or_else(|| scene.name.clone());
        let display_name_id = root_node
            .and_then(|n| str_prop(n, "display_name_id"))
            .unwrap_or_else(|| module_id.clone());
        let sky_preset = root_node
            .and_then(|n| str_prop(n, "sky_preset"))
            .unwrap_or_default();
        let music_stem_manifest = root_node
            .and_then(|n| str_prop(n, "music_stem_manifest"))
            .unwrap_or_default();
        let default_spawn_waypoint = root_node
            .and_then(|n| str_prop(n, "default_spawn_waypoint"))
            .unwrap_or_default();
        let combat_allowed = root_node
            .and_then(|n| bool_prop(n, "combat_allowed"))
            .unwrap_or(false);

        let mut room_id_by_node: BTreeMap<NodeId, String> = BTreeMap::new();
        let mut rooms = Vec::new();
        for (&nid, node) in &scene.nodes {
            if !node.groups.iter().any(|g| g == "kotor_room") {
                continue;
            }
            let room_id = node.name.clone();
            room_id_by_node.insert(nid, room_id.clone());
            rooms.push(HydratedKotorRoom {
                room_id,
                kit_asset: str_prop(node, "kit_asset").unwrap_or_default(),
                position: vec3_prop(node, "position").unwrap_or([0.0, 0.0, 0.0]),
                rotation_yaw_deg: f32_prop(node, "rotation_yaw_deg").unwrap_or(0.0),
                bounds_half_extents: vec3_prop(node, "bounds_half_extents")
                    .unwrap_or([4.0, 2.0, 4.0]),
                planar_reflection: bool_prop(node, "planar_reflection").unwrap_or(false),
            });
        }

        let mut placements = Vec::new();
        for node in scene.nodes.values() {
            let is_placement = node.properties.contains_key("placement_id")
                || node.properties.contains_key("dialogue_ref")
                || node.properties.contains_key("script_hooks_json")
                || node.groups.iter().any(|g| {
                    g.starts_with("kotor_")
                        && g != "kotor_module_root"
                        && g != "kotor_room"
                        && g != "kotor_walkmesh"
                        && g != "kotor_visibility"
                });
            if !is_placement {
                continue;
            }
            let id = str_prop(node, "placement_id").unwrap_or_else(|| node.name.clone());
            let room_id = str_prop(node, "room_id")
                .or_else(|| {
                    node.parent
                        .and_then(|pid| room_id_by_node.get(&pid).cloned())
                })
                .unwrap_or_default();
            let kind_label = str_prop(node, "placement_kind")
                .or_else(|| {
                    node.groups
                        .iter()
                        .find(|g| g.starts_with("kotor_"))
                        .cloned()
                })
                .unwrap_or_else(|| node.class_name.clone());
            let security_dc = match node.properties.get("security_dc") {
                Some(IrValue::I64(v)) => (*v).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
                Some(IrValue::F64(v)) if v.is_finite() => *v as i32,
                _ => 0,
            };
            placements.push(HydratedKotorPlacement {
                id,
                room_id,
                kind_label,
                display_name_id: str_prop(node, "display_name_id")
                    .unwrap_or_else(|| node.name.clone()),
                asset_path: str_prop(node, "asset_path"),
                dialogue_ref: str_prop(node, "dialogue_ref"),
                target_module: str_prop(node, "target_module"),
                target_waypoint: str_prop(node, "target_waypoint"),
                position: vec3_prop(node, "position").unwrap_or([0.0, 0.0, 0.0]),
                rotation_yaw_deg: f32_prop(node, "rotation_yaw_deg").unwrap_or(0.0),
                locked: bool_prop(node, "locked").unwrap_or(false),
                security_dc,
                script_hooks: FmodAreaPackage::script_hooks_from_node(node),
                tags: node.groups.clone(),
            });
        }

        let walkmesh = FmodAreaPackage::walkmesh_from_ir_scene(scene);
        let visibility = FmodAreaPackage::visibility_from_ir_scene(scene);

        Some(Self {
            module_id,
            display_name_id,
            sky_preset,
            music_stem_manifest,
            default_spawn_waypoint,
            combat_allowed,
            rooms,
            placements,
            walkmesh,
            visibility,
        })
    }

    /// Queries the hydrated walkmesh at world `(x, z)`, returning `(surface, ground_y, room_id)`.
    #[must_use]
    pub fn query_walkmesh(&self, x: f32, z: f32) -> Option<(WalkmeshSurfaceKind, f32, &str)> {
        for tri in &self.walkmesh {
            if tri.contains_xz(x, z) {
                return Some((tri.surface, tri.sample_y(x, z), tri.room_id.as_str()));
            }
        }
        None
    }

    /// Returns the set of rooms visible within `max_hops` portal steps of `current_room`.
    pub fn visible_rooms(
        &self,
        current_room: &str,
        max_hops: usize,
    ) -> Result<BTreeSet<String>, KotorModuleError> {
        if !self.rooms.iter().any(|r| r.room_id == current_room) {
            return Err(KotorModuleError::UnknownRoom(current_room.to_string()));
        }
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        visited.insert(current_room.to_string());
        queue.push_back((current_room.to_string(), 0usize));
        while let Some((room, depth)) = queue.pop_front() {
            if depth >= max_hops {
                continue;
            }
            if let Some(neighbors) = self.visibility.get(&room) {
                for next in neighbors {
                    if visited.insert(next.clone()) {
                        queue.push_back((next.clone(), depth + 1));
                    }
                }
            }
        }
        Ok(visited)
    }

    /// Looks up hydrated `script_hooks` for a placement by ID.
    #[must_use]
    pub fn script_hooks_for(&self, placement_id: &str) -> Option<&BTreeMap<String, String>> {
        self.placements
            .iter()
            .find(|p| p.id == placement_id)
            .map(|p| &p.script_hooks)
    }
}

// ============================================================================
// 2. E3 — Dual-Axis Psychology & KOTOR 2 Companion Influence Matrix
// ============================================================================

/// Dual-axis character alignment & psychology meter (`-100..=100` each).
///
/// - `harmony_ego`: `+100` = Starlight Harmony (Light), `-100` = Rival Ego (Dark).
/// - `grounded_spectacle`: `+100` = Grounded Reality, `-100` = Hologram Spectacle / Out of Touch.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualAxisAlignment {
    pub harmony_ego: i32,
    pub grounded_spectacle: i32,
}

impl DualAxisAlignment {
    pub const MIN: i32 = -100;
    pub const MAX: i32 = 100;

    pub fn shift(&mut self, harmony_delta: i32, grounded_delta: i32) {
        self.harmony_ego = self
            .harmony_ego
            .saturating_add(harmony_delta)
            .clamp(Self::MIN, Self::MAX);
        self.grounded_spectacle = self
            .grounded_spectacle
            .saturating_add(grounded_delta)
            .clamp(Self::MIN, Self::MAX);
    }

    #[must_use]
    pub fn is_high_harmony(self) -> bool {
        self.harmony_ego >= 50
    }

    #[must_use]
    pub fn is_high_ego(self) -> bool {
        self.harmony_ego <= -50
    }

    #[must_use]
    pub fn is_grounded(self) -> bool {
        self.grounded_spectacle >= 40
    }

    #[must_use]
    pub fn is_spectacle_detached(self) -> bool {
        self.grounded_spectacle <= -40
    }
}

/// Companion influence & KOTOR 2-style mirrored alignment drift state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompanionInfluenceRecord {
    pub companion_id: String,
    /// Influence in `-100..=100` (`0` = neutral, `>= 60` or `<= -60` unlocks deep training/secrets).
    pub influence: i32,
    /// Companion's own alignment on the Harmony/Ego axis (`-100..=100`).
    pub harmony_ego: i32,
    /// Companion's own Grounded/Spectacle stance (`-100..=100`).
    pub grounded_spectacle: i32,
    /// Whether the player has unlocked this companion's prestige/harmonic training.
    pub harmonic_training_unlocked: bool,
}

impl CompanionInfluenceRecord {
    #[must_use]
    pub fn new(companion_id: impl Into<String>, base_harmony: i32, base_grounded: i32) -> Self {
        Self {
            companion_id: companion_id.into(),
            influence: 0,
            harmony_ego: base_harmony.clamp(-100, 100),
            grounded_spectacle: base_grounded.clamp(-100, 100),
            harmonic_training_unlocked: false,
        }
    }

    /// KOTOR 2 rule: extreme positive OR extreme negative influence (`|inf| >= 60`) unlocks
    /// companion training/confession branches.
    #[must_use]
    pub fn meets_training_threshold(&self) -> bool {
        self.influence.abs() >= 60
    }
}

/// Party-wide influence & dual-axis alignment manager with deterministic [`SaveLedger`] persistence.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompanionInfluenceMatrix {
    pub player_alignment: DualAxisAlignment,
    pub companions: BTreeMap<String, CompanionInfluenceRecord>,
}

impl CompanionInfluenceMatrix {
    pub fn register_companion(&mut self, record: CompanionInfluenceRecord) {
        self.companions.insert(record.companion_id.clone(), record);
    }

    /// Applies an influence delta to `companion_id` and drifts the companion's own
    /// alignment toward the player (when influence > 0) or opposite the player (when influence < 0),
    /// matching *KOTOR II: The Sith Lords*.
    pub fn apply_influence(
        &mut self,
        companion_id: &str,
        delta: i32,
    ) -> Result<&CompanionInfluenceRecord, KotorModuleError> {
        let pc = self.player_alignment;
        let rec = self
            .companions
            .get_mut(companion_id)
            .ok_or_else(|| KotorModuleError::UnknownCompanion(companion_id.to_string()))?;
        rec.influence = rec.influence.saturating_add(delta).clamp(-100, 100);

        // KOTOR 2 alignment pull: positive influence pulls companion toward PC, negative pushes away.
        let target_harmony = if rec.influence >= 0 {
            pc.harmony_ego
        } else {
            -pc.harmony_ego
        };
        let target_grounded = if rec.influence >= 0 {
            pc.grounded_spectacle
        } else {
            -pc.grounded_spectacle
        };
        let step = delta.abs().clamp(1, 20);
        if rec.harmony_ego < target_harmony {
            rec.harmony_ego = (rec.harmony_ego + step).min(target_harmony);
        } else if rec.harmony_ego > target_harmony {
            rec.harmony_ego = (rec.harmony_ego - step).max(target_harmony);
        }
        if rec.grounded_spectacle < target_grounded {
            rec.grounded_spectacle = (rec.grounded_spectacle + step).min(target_grounded);
        } else if rec.grounded_spectacle > target_grounded {
            rec.grounded_spectacle = (rec.grounded_spectacle - step).max(target_grounded);
        }
        if rec.meets_training_threshold() {
            rec.harmonic_training_unlocked = true;
        }
        Ok(rec)
    }

    /// Persists dual-axis alignment and all companion influence values into [`SaveLedger::flags`].
    pub fn save_to_ledger(&self, ledger: &mut SaveLedger) {
        ledger.set_flag(
            "align:harmony_ego",
            self.player_alignment.harmony_ego.to_string(),
        );
        ledger.set_flag(
            "align:grounded_spectacle",
            self.player_alignment.grounded_spectacle.to_string(),
        );
        for (id, rec) in &self.companions {
            ledger.set_flag(format!("inf:{id}:value"), rec.influence.to_string());
            ledger.set_flag(format!("inf:{id}:harmony"), rec.harmony_ego.to_string());
            ledger.set_flag(
                format!("inf:{id}:grounded"),
                rec.grounded_spectacle.to_string(),
            );
            ledger.set_flag(
                format!("inf:{id}:trained"),
                if rec.harmonic_training_unlocked { "1" } else { "0" },
            );
        }
    }

    /// Restores dual-axis alignment and companion influence values from [`SaveLedger::flags`].
    pub fn restore_from_ledger(&mut self, ledger: &SaveLedger) {
        if let Some(v) = ledger.flag("align:harmony_ego").and_then(|s| s.parse().ok()) {
            self.player_alignment.harmony_ego = v;
        }
        if let Some(v) = ledger
            .flag("align:grounded_spectacle")
            .and_then(|s| s.parse().ok())
        {
            self.player_alignment.grounded_spectacle = v;
        }
        for (id, rec) in &mut self.companions {
            if let Some(v) = ledger
                .flag(&format!("inf:{id}:value"))
                .and_then(|s| s.parse().ok())
            {
                rec.influence = v;
            }
            if let Some(v) = ledger
                .flag(&format!("inf:{id}:harmony"))
                .and_then(|s| s.parse().ok())
            {
                rec.harmony_ego = v;
            }
            if let Some(v) = ledger
                .flag(&format!("inf:{id}:grounded"))
                .and_then(|s| s.parse().ok())
            {
                rec.grounded_spectacle = v;
            }
            if let Some(v) = ledger.flag(&format!("inf:{id}:trained")) {
                rec.harmonic_training_unlocked = v == "1" || v == "true";
            }
        }
    }
}

// ============================================================================
// 3. E4 — KOTOR 2 Workbench Breakdown, 5-Slot Modding & Passive Party Skills
// ============================================================================

/// 5 KOTOR 2-style upgrade slots shared by instruments, stage armor, and cute-bot chassis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GearModSlotKind {
    /// Guitar pickup / saber emitter / bot actuator.
    #[default]
    EmitterOrPickup,
    /// Fret crystal / focusing lens / holo optic.
    LensOrCrystal,
    /// Synth energy cell / battery core.
    CoreOrCell,
    /// Protective inner weave / insulation.
    Underlay,
    /// Outer stage plating / chassis shell.
    Overlay,
}

/// Stat deltas contributed by one installed upgrade mod.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GearModSpec {
    pub mod_id: String,
    pub display_name_id: String,
    pub slot: GearModSlotKind,
    pub attack_bonus: i32,
    pub damage_bonus: i32,
    pub defense_ac_bonus: i32,
    pub crit_threat_shift: u8,
    #[serde(default)]
    pub skill_bonuses: BTreeMap<KotorSkill, i32>,
}

/// Equippable weapon/instrument/armor/bot chassis holding up to 5 slotted mods.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModdedGearInstance {
    pub item_id: String,
    pub slots: BTreeMap<GearModSlotKind, GearModSpec>,
}

/// Aggregated stat delta from all mods installed on a [`ModdedGearInstance`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModdedGearTotals {
    pub attack_bonus: i32,
    pub damage_bonus: i32,
    pub defense_ac_bonus: i32,
    pub crit_threat_shift: u8,
    pub skill_bonuses: BTreeMap<KotorSkill, i32>,
}

impl ModdedGearInstance {
    #[must_use]
    pub fn new(item_id: impl Into<String>) -> Self {
        Self {
            item_id: item_id.into(),
            slots: BTreeMap::new(),
        }
    }

    pub fn install_mod(
        &mut self,
        slot: GearModSlotKind,
        spec: GearModSpec,
    ) -> Result<Option<GearModSpec>, KotorModuleError> {
        if spec.slot != slot {
            return Err(KotorModuleError::ModSlotMismatch {
                mod_id: spec.mod_id,
                expected: spec.slot,
                actual: slot,
            });
        }
        Ok(self.slots.insert(slot, spec))
    }

    pub fn remove_mod(&mut self, slot: GearModSlotKind) -> Option<GearModSpec> {
        self.slots.remove(&slot)
    }

    #[must_use]
    pub fn totals(&self) -> ModdedGearTotals {
        let mut out = ModdedGearTotals::default();
        for m in self.slots.values() {
            out.attack_bonus += m.attack_bonus;
            out.damage_bonus += m.damage_bonus;
            out.defense_ac_bonus += m.defense_ac_bonus;
            out.crit_threat_shift = out.crit_threat_shift.saturating_add(m.crit_threat_shift);
            for (&skill, &bonus) in &m.skill_bonuses {
                *out.skill_bonuses.entry(skill).or_insert(0) += bonus;
            }
        }
        out
    }
}

/// Breakdown yield rule turning one loot item into `components` and `synth_circuits`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkbenchBreakdownSpec {
    pub item_id: String,
    pub base_components: u32,
    pub base_synth_circuits: u32,
}

/// KOTOR 2-style workbench/lab breakdown registry scaled by party `Repair` rank.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkbenchBreakdownTable {
    pub specs: BTreeMap<String, WorkbenchBreakdownSpec>,
    pub components_item_id: String,
    pub circuits_item_id: String,
}

impl WorkbenchBreakdownTable {
    #[must_use]
    pub fn new(
        components_item_id: impl Into<String>,
        circuits_item_id: impl Into<String>,
    ) -> Self {
        Self {
            specs: BTreeMap::new(),
            components_item_id: components_item_id.into(),
            circuits_item_id: circuits_item_id.into(),
        }
    }

    pub fn register(&mut self, spec: WorkbenchBreakdownSpec) {
        self.specs.insert(spec.item_id.clone(), spec);
    }

    /// Computes KOTOR 2 breakdown efficiency (`25%` at Repair 0 up to `100%` at Repair 15+).
    #[must_use]
    pub fn efficiency_pct(repair_rank: i32) -> u32 {
        (25 + repair_rank.max(0) as u32 * 5).min(100)
    }

    /// Breaks down 1 unit of `item_id` from `inventory`, adding yielded Components & Synth Circuits.
    pub fn breakdown_item(
        &self,
        item_id: &str,
        repair_rank: i32,
        inventory: &mut Inventory,
        catalog: &ItemCatalog,
    ) -> Result<(u32, u32), KotorModuleError> {
        let spec = self
            .specs
            .get(item_id)
            .ok_or_else(|| KotorModuleError::UnknownBreakdownItem(item_id.to_string()))?;
        inventory.remove_item(item_id, 1)?;
        let eff = Self::efficiency_pct(repair_rank);
        let comps = if spec.base_components > 0 {
            ((spec.base_components * eff) / 100).max(1)
        } else {
            0
        };
        let circuits = if spec.base_synth_circuits > 0 {
            ((spec.base_synth_circuits * eff) / 100).max(1)
        } else {
            0
        };
        if comps > 0 {
            inventory.add_item(&self.components_item_id, comps, catalog)?;
        }
        if circuits > 0 {
            inventory.add_item(&self.circuits_item_id, circuits, catalog)?;
        }
        Ok((comps, circuits))
    }
}

/// Passive party skill resolution result (KOTOR 2 party-wide check).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartySkillOutcome {
    pub skill: KotorSkill,
    pub best_actor_id: String,
    pub best_rank: i32,
}

/// Resolves passive/workbench/dialogue skill checks across the active party.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartySkillResolver {
    pub member_skills: BTreeMap<String, BTreeMap<KotorSkill, i32>>,
}

impl PartySkillResolver {
    pub fn set_member_skills(
        &mut self,
        actor_id: impl Into<String>,
        skills: BTreeMap<KotorSkill, i32>,
    ) {
        self.member_skills.insert(actor_id.into(), skills);
    }

    /// Returns the party member with the highest rank in `skill` (deterministic ID tie-break).
    #[must_use]
    pub fn best_for_skill(&self, skill: KotorSkill) -> Option<PartySkillOutcome> {
        let mut best: Option<PartySkillOutcome> = None;
        for (actor_id, map) in &self.member_skills {
            let rank = map.get(&skill).copied().unwrap_or(0);
            let replace = match &best {
                None => true,
                Some(cur) => rank > cur.best_rank,
            };
            if replace {
                best = Some(PartySkillOutcome {
                    skill,
                    best_actor_id: actor_id.clone(),
                    best_rank: rank,
                });
            }
        }
        best
    }

    /// Builds a composite skill map taking the maximum rank across all active party members.
    #[must_use]
    pub fn composite_party_ranks(&self) -> BTreeMap<KotorSkill, i32> {
        let mut out = BTreeMap::new();
        for map in self.member_skills.values() {
            for (&skill, &rank) in map {
                out.entry(skill)
                    .and_modify(|cur: &mut i32| *cur = (*cur).max(rank))
                    .or_insert(rank);
            }
        }
        out
    }
}

// ============================================================================
// 4. E6 — Dual Combat Mode (RTwP d20 <-> Action Duel <-> Encore Showdown)
// ============================================================================

/// Active combat/showdown mode toggled seamlessly by the player.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CombatPlayMode {
    /// Classic KOTOR 3-second RTwP d20 round queue with tactical pause.
    #[default]
    RtwpD20,
    /// Real-time 3rd-person action/duel mode backed by `foreplay-abilities::duel`.
    ActionDuel,
    /// Beat-quantized band concert / harmonic battle showdown synced to `Moan` stems.
    EncoreShowdown,
}

/// Summary emitted when registering a beat hit during [`CombatPlayMode::EncoreShowdown`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EncoreBeatReport {
    pub timing_error_ms: f32,
    pub perfect: bool,
    pub combo: u32,
    pub hype_score: u64,
    pub crowd_hype_pct: f32,
}

/// Unified combat mode controller bridging `D20CombatRoundQueue`, `foreplay-abilities::duel`,
/// and `EncoreShowdown` concert scoring.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DualCombatController {
    pub mode: CombatPlayMode,
    pub rtwp: D20CombatRoundQueue,
    pub action_stance: CombatStance,
    pub action_atb: AtbGauge,
    pub encore_combo: u32,
    pub encore_hype_score: u64,
    pub encore_crowd_hype: f32,
}

impl DualCombatController {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            mode: CombatPlayMode::RtwpD20,
            rtwp: D20CombatRoundQueue::new(seed),
            action_stance: CombatStance::Operator,
            action_atb: AtbGauge::default(),
            encore_combo: 0,
            encore_hype_score: 0,
            encore_crowd_hype: 0.25,
        }
    }

    /// Switches cleanly between RTwP d20, Action Duel, and Encore Showdown.
    pub fn switch_mode(&mut self, next: CombatPlayMode) {
        if self.mode == next {
            return;
        }
        // Automatically pause RTwP clock when leaving RTwP so queued actions never fire silently.
        if next != CombatPlayMode::RtwpD20 {
            self.rtwp.set_paused(true);
        }
        self.mode = next;
    }

    /// Steps the active mode by `dt_secs`.
    pub fn tick(&mut self, dt_secs: f32) -> D20RoundTickReport {
        match self.mode {
            CombatPlayMode::RtwpD20 => self.rtwp.tick(dt_secs),
            CombatPlayMode::ActionDuel => {
                let gain = self.action_atb.passive_gain_per_tick * f64::from(dt_secs.max(0.0)) * 60.0;
                self.action_atb.current =
                    (self.action_atb.current + gain).min(self.action_atb.max_points());
                D20RoundTickReport {
                    paused: true,
                    ..D20RoundTickReport::default()
                }
            }
            CombatPlayMode::EncoreShowdown => D20RoundTickReport {
                paused: true,
                ..D20RoundTickReport::default()
            },
        }
    }

    /// Evaluates a rhythm/chord input against the current `Moan` beat grid during an Encore Showdown.
    pub fn register_encore_beat(&mut self, timing_error_ms: f32) -> EncoreBeatReport {
        let abs_err = timing_error_ms.abs();
        let perfect = abs_err <= 45.0;
        let hit = abs_err <= 110.0;
        if hit {
            self.encore_combo = self.encore_combo.saturating_add(1);
            let base = if perfect { 250u64 } else { 120u64 };
            let mult = u64::from(1 + (self.encore_combo / 5).min(4));
            self.encore_hype_score = self.encore_hype_score.saturating_add(base * mult);
            self.encore_crowd_hype =
                (self.encore_crowd_hype + if perfect { 0.08 } else { 0.04 }).clamp(0.0, 1.0);
        } else {
            self.encore_combo = 0;
            self.encore_crowd_hype = (self.encore_crowd_hype - 0.06).clamp(0.0, 1.0);
        }
        EncoreBeatReport {
            timing_error_ms,
            perfect,
            combo: self.encore_combo,
            hype_score: self.encore_hype_score,
            crowd_hype_pct: self.encore_crowd_hype,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kotor_immersive::{
        D20CombatantStats, QueuedCombatAction, QueuedCombatActionKind, SavingThrowBonuses,
    };
    use crate::{ItemCategory, ItemDef, ItemRarity};

    #[test]
    fn display_name_table_swaps_codenames_and_public_aliases_in_one_flip() {
        let raw = "id\tcodename\tpublic_alias\nhero_stage\tJem\tStar Light\nhero_civ\tJerrica\tJennifer\ncosmo_knight\tTekkaman\tQuest Cosmonaut\n";
        let t = TwoDaTable::from_tsv("display_names", raw).unwrap();
        let mut names = DisplayNameTable::from_twoda(&t, DisplayNameMode::Codename);
        assert_eq!(names.resolve("hero_stage"), "Jem");
        assert_eq!(names.resolve("cosmo_knight"), "Tekkaman");
        names.mode = DisplayNameMode::PublicAlias;
        assert_eq!(names.resolve("hero_stage"), "Star Light");
        assert_eq!(names.resolve("hero_civ"), "Jennifer");
        assert_eq!(names.resolve("cosmo_knight"), "Quest Cosmonaut");
    }

    #[test]
    fn fmod_area_package_validates_visibility_walkmesh_and_ir_export() {
        let mut pkg = FmodAreaPackage {
            module_id: "synergy_one_cruiser".into(),
            display_name_id: "mod_synergy_one".into(),
            sky_preset: "orbital_nebula".into(),
            music_stem_manifest: "res://audio/cruiser_stems.moan.json".into(),
            default_spawn_waypoint: "wp_boarding_ramp".into(),
            combat_allowed: false,
            rooms: vec![
                RoomLayoutEntry {
                    room_id: "bridge".into(),
                    kit_asset: "res://kits/cruiser_bridge.poly".into(),
                    position: [0.0, 0.0, 0.0],
                    rotation_yaw_deg: 0.0,
                    bounds_half_extents: [8.0, 3.5, 8.0],
                    planar_reflection: false,
                },
                RoomLayoutEntry {
                    room_id: "rehearsal_lounge".into(),
                    kit_asset: "res://kits/cruiser_lounge.poly".into(),
                    position: [0.0, 0.0, 14.0],
                    rotation_yaw_deg: 0.0,
                    bounds_half_extents: [7.0, 3.5, 6.0],
                    planar_reflection: false,
                },
                RoomLayoutEntry {
                    room_id: "bot_hangar".into(),
                    kit_asset: "res://kits/cruiser_hangar.poly".into(),
                    position: [0.0, 0.0, 28.0],
                    rotation_yaw_deg: 0.0,
                    bounds_half_extents: [9.0, 4.5, 8.0],
                    planar_reflection: true,
                },
            ],
            visibility: BTreeMap::from([
                ("bridge".into(), vec!["rehearsal_lounge".into()]),
                (
                    "rehearsal_lounge".into(),
                    vec!["bridge".into(), "bot_hangar".into()],
                ),
                ("bot_hangar".into(), vec!["rehearsal_lounge".into()]),
            ]),
            walkmesh: vec![WalkmeshTriangle {
                room_id: "bridge".into(),
                vertices: [[-5.0, 0.0, -5.0], [5.0, 0.0, -5.0], [0.0, 0.0, 5.0]],
                surface: WalkmeshSurfaceKind::Metal,
            }],
            placements: vec![AreaPlacement {
                id: "wp_boarding_ramp".into(),
                room_id: "bot_hangar".into(),
                kind: AreaPlacementKind::Waypoint,
                display_name_id: "wp_boarding_ramp".into(),
                asset_res_path: None,
                position: [0.0, 0.0, 26.0],
                rotation_yaw_deg: 180.0,
                script_hooks: BTreeMap::new(),
                dialogue_ref: None,
                target_module: None,
                target_waypoint: None,
                locked: false,
                security_dc: 0,
                tags: vec!["spawn".into()],
            }],
        };

        pkg.validate().unwrap();
        let vis_1 = pkg.visible_rooms("bridge", 1).unwrap();
        assert!(vis_1.contains("bridge"));
        assert!(vis_1.contains("rehearsal_lounge"));
        assert!(!vis_1.contains("bot_hangar"));

        let (surf, y, room) = pkg.query_walkmesh(0.0, 0.0).unwrap();
        assert_eq!(surf, WalkmeshSurfaceKind::Metal);
        assert!((y - 0.0).abs() < 1e-4);
        assert_eq!(room, "bridge");

        let scene = pkg.to_ir_scene();
        assert_eq!(scene.nodes.len(), 6); // root + walkmesh + 3 rooms + 1 waypoint

        // Breaking spawn reference fails validation deterministically.
        pkg.default_spawn_waypoint = "missing_wp".into();
        assert!(pkg.validate().is_err());
    }

    #[test]
    fn fmod_area_package_ir_and_fscn_roundtrip_preserves_walkmesh_visibility_and_script_hooks() {
        let pkg = FmodAreaPackage {
            module_id: "starlight_orbital_stage".into(),
            display_name_id: "mod_starlight_stage".into(),
            sky_preset: "synthwave_eclipse".into(),
            music_stem_manifest: "res://audio/starlight_encore.moan.json".into(),
            default_spawn_waypoint: "wp_stage_entry".into(),
            combat_allowed: true,
            rooms: vec![
                RoomLayoutEntry {
                    room_id: "main_stage".into(),
                    kit_asset: "res://kits/orbital_stage.poly".into(),
                    position: [0.0, 0.0, 0.0],
                    rotation_yaw_deg: 0.0,
                    bounds_half_extents: [12.0, 6.0, 12.0],
                    planar_reflection: true,
                },
                RoomLayoutEntry {
                    room_id: "backstage_lab".into(),
                    kit_asset: "res://kits/backstage_lab.poly".into(),
                    position: [0.0, 0.0, 20.0],
                    rotation_yaw_deg: 90.0,
                    bounds_half_extents: [8.0, 4.0, 8.0],
                    planar_reflection: false,
                },
            ],
            visibility: BTreeMap::from([
                ("main_stage".into(), vec!["backstage_lab".into()]),
                ("backstage_lab".into(), vec!["main_stage".into()]),
            ]),
            walkmesh: vec![
                WalkmeshTriangle {
                    room_id: "main_stage".into(),
                    vertices: [[-8.0, 0.0, -8.0], [8.0, 0.0, -8.0], [0.0, 0.5, 8.0]],
                    surface: WalkmeshSurfaceKind::NeonGlass,
                },
                WalkmeshTriangle {
                    room_id: "backstage_lab".into(),
                    vertices: [[-4.0, 0.0, 16.0], [4.0, 0.0, 16.0], [0.0, 0.0, 24.0]],
                    surface: WalkmeshSurfaceKind::Metal,
                },
            ],
            placements: vec![
                AreaPlacement {
                    id: "wp_stage_entry".into(),
                    room_id: "main_stage".into(),
                    kind: AreaPlacementKind::Waypoint,
                    display_name_id: "wp_stage_entry".into(),
                    asset_res_path: None,
                    position: [0.0, 0.1, -2.0],
                    rotation_yaw_deg: 0.0,
                    script_hooks: BTreeMap::from([
                        ("on_enter".into(), "res://scripts/stage_intro.gd".into()),
                    ]),
                    dialogue_ref: None,
                    target_module: None,
                    target_waypoint: None,
                    locked: false,
                    security_dc: 0,
                    tags: vec!["spawn".into()],
                },
                AreaPlacement {
                    id: "npc_synergy_hologram".into(),
                    room_id: "backstage_lab".into(),
                    kind: AreaPlacementKind::Npc,
                    display_name_id: "npc_synergy".into(),
                    asset_res_path: Some("res://actors/synergy.glb".into()),
                    position: [1.5, 0.0, 19.0],
                    rotation_yaw_deg: 180.0,
                    script_hooks: BTreeMap::from([
                        ("on_use".into(), "res://scripts/synergy_use.gd".into()),
                        ("on_trigger".into(), "res://scripts/synergy_trigger.gd".into()),
                    ]),
                    dialogue_ref: Some("res://dialogue/synergy_briefing.dlg.json".into()),
                    target_module: None,
                    target_waypoint: None,
                    locked: false,
                    security_dc: 0,
                    tags: vec!["companion".into()],
                },
            ],
        };
        pkg.validate().expect("package must validate");

        // FmodAreaPackage -> IrScene -> .fscn -> IrScene round-trip
        let exported = pkg.to_ir_scene();
        let walkmesh_node = exported
            .nodes
            .values()
            .find(|n| n.name == "kotor_walkmesh")
            .expect("kotor_walkmesh node must exist");
        assert_eq!(walkmesh_node.class_name, "NavigationRegion3D");
        assert!(walkmesh_node.groups.iter().any(|g| g == "kotor_walkmesh"));
        assert_eq!(
            walkmesh_node.properties.get("triangle_count"),
            Some(&IrValue::I64(2))
        );

        let fscn_text = exported.to_fscn_string();
        let reparsed = IrScene::from_fscn_str(&fscn_text).expect(".fscn must parse losslessly");

        let recovered_walkmesh = FmodAreaPackage::walkmesh_from_ir_scene(&reparsed);
        assert_eq!(recovered_walkmesh, pkg.walkmesh);

        let recovered_vis = FmodAreaPackage::visibility_from_ir_scene(&reparsed);
        assert_eq!(recovered_vis, pkg.visibility);

        let hydrated =
            HydratedKotorArea::from_ir_scene(&reparsed).expect("HydratedKotorArea must hydrate");
        assert_eq!(hydrated.module_id, pkg.module_id);
        assert_eq!(hydrated.default_spawn_waypoint, pkg.default_spawn_waypoint);
        assert!(hydrated.combat_allowed);
        assert_eq!(hydrated.rooms.len(), 2);
        assert_eq!(hydrated.walkmesh, pkg.walkmesh);
        assert_eq!(hydrated.visibility, pkg.visibility);

        let (surface, y, room) = hydrated
            .query_walkmesh(0.0, 0.0)
            .expect("walkmesh query must hit NeonGlass stage");
        assert_eq!(surface, WalkmeshSurfaceKind::NeonGlass);
        assert_eq!(room, "main_stage");
        assert!((y - 0.25).abs() < 1e-4);

        let vis = hydrated
            .visible_rooms("main_stage", 1)
            .expect("visibility query must succeed");
        assert!(vis.contains("backstage_lab"));

        let hooks = hydrated
            .script_hooks_for("npc_synergy_hologram")
            .expect("placement hooks must round-trip");
        assert_eq!(
            hooks.get("on_use").map(String::as_str),
            Some("res://scripts/synergy_use.gd")
        );
        assert_eq!(
            hooks.get("on_trigger").map(String::as_str),
            Some("res://scripts/synergy_trigger.gd")
        );
        let entry_hooks = hydrated
            .script_hooks_for("wp_stage_entry")
            .expect("waypoint hooks must round-trip");
        assert_eq!(
            entry_hooks.get("on_enter").map(String::as_str),
            Some("res://scripts/stage_intro.gd")
        );
        let npc = hydrated
            .placements
            .iter()
            .find(|p| p.id == "npc_synergy_hologram")
            .expect("npc placement exists");
        assert_eq!(npc.asset_path.as_deref(), Some("res://actors/synergy.glb"));
        assert_eq!(
            npc.dialogue_ref.as_deref(),
            Some("res://dialogue/synergy_briefing.dlg.json")
        );
    }

    #[test]
    fn dual_axis_influence_drifts_companions_and_persists_in_save_ledger() {
        let mut matrix = CompanionInfluenceMatrix::default();
        matrix.player_alignment.shift(65, 50); // High Harmony + Grounded
        matrix.register_companion(CompanionInfluenceRecord::new("bandmate_guitar", 10, 20));
        matrix.register_companion(CompanionInfluenceRecord::new("rival_keytar", -40, -30));

        // Positive influence pulls Aja toward PC and unlocks training at >= 60.
        matrix.apply_influence("bandmate_guitar", 35).unwrap();
        let aja = matrix.apply_influence("bandmate_guitar", 30).unwrap();
        assert_eq!(aja.influence, 65);
        assert!(aja.harmonic_training_unlocked);
        assert!(aja.harmony_ego > 10);

        // Save and restore roundtrip via SaveLedger.
        let mut ledger = SaveLedger::new();
        matrix.save_to_ledger(&mut ledger);
        let mut restored = CompanionInfluenceMatrix::default();
        restored.register_companion(CompanionInfluenceRecord::new("bandmate_guitar", 0, 0));
        restored.register_companion(CompanionInfluenceRecord::new("rival_keytar", 0, 0));
        restored.restore_from_ledger(&ledger);
        assert_eq!(restored, matrix);
    }

    #[test]
    fn workbench_breakdown_mod_slots_and_passive_party_skills_work() {
        let mut catalog = ItemCatalog::new();
        for id in ["scrap_amp", "workbench_components", "synth_circuits"] {
            catalog.register(ItemDef {
                id: id.into(),
                name: id.into(),
                category: ItemCategory::Material,
                rarity: ItemRarity::Common,
                max_stack: 99,
                weight: 0.2,
                equip_slot: None,
                equip_effects: vec![],
                granted_ability: None,
            });
        }
        let mut inv = Inventory::new(16, 100.0);
        inv.add_item("scrap_amp", 2, &catalog).unwrap();

        let mut wb = WorkbenchBreakdownTable::new("workbench_components", "synth_circuits");
        wb.register(WorkbenchBreakdownSpec {
            item_id: "scrap_amp".into(),
            base_components: 20,
            base_synth_circuits: 10,
        });

        let mut party = PartySkillResolver::default();
        party.set_member_skills("hero_stage", BTreeMap::from([(KotorSkill::Persuade, 12)]));
        party.set_member_skills(
            "bandmate_guitar",
            BTreeMap::from([(KotorSkill::Repair, 15), (KotorSkill::ComputerUse, 9)]),
        );
        let best_repair = party.best_for_skill(KotorSkill::Repair).unwrap();
        assert_eq!(best_repair.best_actor_id, "bandmate_guitar");
        assert_eq!(best_repair.best_rank, 15);

        let (comps, circuits) = wb
            .breakdown_item("scrap_amp", best_repair.best_rank, &mut inv, &catalog)
            .unwrap();
        assert_eq!((comps, circuits), (20, 10)); // Repair 15 = 100% yield!
        assert_eq!(inv.count("workbench_components"), 20);
        assert_eq!(inv.count("synth_circuits"), 10);

        let mut guitar = ModdedGearInstance::new("inst_guitar_aja");
        guitar
            .install_mod(
                GearModSlotKind::EmitterOrPickup,
                GearModSpec {
                    mod_id: "mod_prism_humbucker".into(),
                    display_name_id: "mod_prism_humbucker".into(),
                    slot: GearModSlotKind::EmitterOrPickup,
                    attack_bonus: 2,
                    damage_bonus: 4,
                    defense_ac_bonus: 0,
                    crit_threat_shift: 1,
                    skill_bonuses: BTreeMap::from([(KotorSkill::Persuade, 2)]),
                },
            )
            .unwrap();
        let totals = guitar.totals();
        assert_eq!(totals.attack_bonus, 2);
        assert_eq!(totals.damage_bonus, 4);
        assert_eq!(totals.crit_threat_shift, 1);
        assert_eq!(totals.skill_bonuses.get(&KotorSkill::Persuade), Some(&2));
    }

    #[test]
    fn dual_combat_controller_toggles_rtwp_action_and_encore_modes() {
        let mut ctrl = DualCombatController::new(42);
        ctrl.rtwp.register_combatant(D20CombatantStats {
            id: "hero_stage".into(),
            hp: 40,
            max_hp: 40,
            defense_ac: 14,
            attack_bonus: 8,
            crit_threat_min: 19,
            crit_multiplier: 2,
            damage_dice_count: 1,
            damage_die_sides: 8,
            damage_bonus: 3,
            saves: SavingThrowBonuses {
                fortitude: 4,
                reflex: 6,
                will: 5,
            },
        });
        ctrl.rtwp.register_combatant(D20CombatantStats {
            id: "armada_trooper_1".into(),
            hp: 20,
            max_hp: 20,
            defense_ac: 12,
            attack_bonus: 4,
            crit_threat_min: 20,
            crit_multiplier: 2,
            damage_dice_count: 1,
            damage_die_sides: 6,
            damage_bonus: 1,
            saves: SavingThrowBonuses::default(),
        });
        ctrl.rtwp
            .enqueue_action(QueuedCombatAction {
                actor_id: "hero_stage".into(),
                kind: QueuedCombatActionKind::BasicAttack {
                    target_id: "armada_trooper_1".into(),
                },
                is_user_action: true,
            })
            .unwrap();

        let rep = ctrl.tick(3.0);
        assert_eq!(rep.rounds_executed, 1);
        assert_eq!(rep.attacks.len(), 1);

        // Switching to Action Duel auto-pauses RTwP and builds ATB.
        ctrl.switch_mode(CombatPlayMode::ActionDuel);
        assert!(ctrl.rtwp.is_paused());
        ctrl.tick(0.5);
        assert!(ctrl.action_atb.current > 0.0);

        // Switching to Encore Showdown tracks beat combo & crowd hype.
        ctrl.switch_mode(CombatPlayMode::EncoreShowdown);
        let beat = ctrl.register_encore_beat(18.0);
        assert!(beat.perfect);
        assert_eq!(beat.combo, 1);
        assert!(beat.hype_score >= 250);
    }
}
