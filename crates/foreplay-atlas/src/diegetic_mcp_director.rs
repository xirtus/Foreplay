// SPDX-License-Identifier: GPL-3.0-only
//! Diegetic Liquid-Glass Studio Recommender & Inside-Out AI MCP Director (`foreplay-atlas`).
//!
//! Eliminates traditional 1,400+ menu chrome by surfacing at most `max_visible_pills` (default 5)
//! contextual tools matched to what the creator aims at in the live 3D world, paired with
//! smart surface-normal/up-biased placement, Poisson-disk brush scatter, Pilot-Any-Actor
//! camera bookmarking, non-destructive `DataLayer` world-variant switching, RDP-compressed
//! `TakeRecorder` live gameplay capture, and atomic 1-click-undoable AI MCP transactions over
//! `foreplay_ir::{EditorCommand, IrNode, IrScene, IrValue, NodeId}`.

use foreplay_ir::{EditorCommand, IrError, IrNode, IrScene, IrValue, NodeId, SignalConnection};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// World vertical axis in Foreplay's right-handed Y-up meter coordinate space.
const WORLD_UP: [f32; 3] = [0.0, 1.0, 0.0];

/// Errors produced by diegetic placement, piloting, recording, or AI MCP intent planning.
#[derive(Clone, PartialEq, Eq, Debug, Error)]
pub enum DiegeticDirectorError {
    #[error("target node not found in scene: {0:?}")]
    NodeNotFound(NodeId),
    #[error("invalid diegetic parameter: {0}")]
    InvalidParameter(String),
    #[error("cannot bake empty take recording")]
    EmptyTakeRecording,
    #[error("failed to apply IR command: {0}")]
    IrApplyFailed(String),
}

impl From<IrError> for DiegeticDirectorError {
    fn from(err: IrError) -> Self {
        Self::IrApplyFailed(err.to_string())
    }
}

// -----------------------------------------------------------------------------
// 1. Progressive-Disclosure Diegetic Tool Recommender
// -----------------------------------------------------------------------------

/// Spatial target the creator is currently aiming at or selecting in the live 3D viewport.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum SpatialSelectionContext {
    EmptyGround,
    TerrainSlope,
    WaterBody,
    CharacterMannequin,
    LightOrSky,
    SplineOrRail,
    DestructibleProp,
    CombatTrigger,
    CameraOrCutscene,
}

/// Progressive disclosure tier separating core diegetic pills from deep expert drawers.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum ToolDisclosureDepth {
    PrimaryPill,
    SecondaryDrawer,
    ExpertInspector,
}

/// Single Liquid-Glass tool recommendation surfaced to the creator.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct DiegeticToolPill {
    pub id: String,
    pub label: String,
    pub category: String,
    pub depth: ToolDisclosureDepth,
    pub chord_hint: String,
    pub micro_coach_tip: String,
    pub relevance_score: u32,
}

/// Internal catalog entry defining UE5-parity capabilities and context affinity.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct DiegeticCatalogEntry {
    pub id: String,
    pub label: String,
    pub category: String,
    pub default_depth: ToolDisclosureDepth,
    pub chord_hint: String,
    pub micro_coach_tip: String,
    pub primary_contexts: Vec<SpatialSelectionContext>,
    pub secondary_contexts: Vec<SpatialSelectionContext>,
    pub base_priority: u32,
}

/// Complete progressive-disclosure shelf returned to the diegetic HUD layer.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct DiegeticToolShelf {
    pub context: SpatialSelectionContext,
    pub unlocked_depth: ToolDisclosureDepth,
    pub primary_pills: Vec<DiegeticToolPill>,
    pub secondary_drawer: Vec<DiegeticToolPill>,
    pub expert_inspector: Vec<DiegeticToolPill>,
    pub total_catalog_tools: usize,
}

/// Context-aware recommender compressing 40+ UE5-parity studio tools down to `<= max_visible_pills`.
#[derive(Clone, Debug)]
pub struct ProgressiveToolRevealer {
    pub max_visible_pills: usize,
    pub max_secondary_tools: usize,
    catalog: Vec<DiegeticCatalogEntry>,
}

impl Default for ProgressiveToolRevealer {
    fn default() -> Self {
        Self::new(5)
    }
}

impl ProgressiveToolRevealer {
    /// Creates a recommender with a hard cap on top-level visible pills (canonical default: `5`).
    pub fn new(max_visible_pills: usize) -> Self {
        Self {
            max_visible_pills,
            max_secondary_tools: 6,
            catalog: build_ue5_parity_tool_catalog(),
        }
    }

    /// Number of UE5-parity tools registered in the hidden catalog.
    pub fn catalog_len(&self) -> usize {
        self.catalog.len()
    }

    /// Read-only view of the full tool catalog.
    pub fn catalog(&self) -> &[DiegeticCatalogEntry] {
        &self.catalog
    }

    /// Recommends at most `self.max_visible_pills` `PrimaryPill` micro-tools for `context`.
    pub fn recommend_primary(&self, context: SpatialSelectionContext) -> Vec<DiegeticToolPill> {
        let mut scored: Vec<(u32, &DiegeticCatalogEntry)> = self
            .catalog
            .iter()
            .filter_map(|entry| {
                let score = Self::score_entry(entry, context);
                if score > 0 {
                    Some((score, entry))
                } else {
                    None
                }
            })
            .collect();

        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));

        scored
            .into_iter()
            .take(self.max_visible_pills)
            .map(|(score, entry)| DiegeticToolPill {
                id: entry.id.clone(),
                label: entry.label.clone(),
                category: entry.category.clone(),
                depth: ToolDisclosureDepth::PrimaryPill,
                chord_hint: entry.chord_hint.clone(),
                micro_coach_tip: entry.micro_coach_tip.clone(),
                relevance_score: score,
            })
            .collect()
    }

    /// Builds a progressively disclosed shelf for `context` up to `unlocked_depth`.
    pub fn reveal_progressive(
        &self,
        context: SpatialSelectionContext,
        unlocked_depth: ToolDisclosureDepth,
    ) -> DiegeticToolShelf {
        let primary_pills = self.recommend_primary(context);
        let primary_ids: BTreeSet<&str> = primary_pills.iter().map(|p| p.id.as_str()).collect();

        let mut remaining: Vec<(u32, &DiegeticCatalogEntry)> = self
            .catalog
            .iter()
            .filter(|e| !primary_ids.contains(e.id.as_str()))
            .map(|e| (Self::score_entry_unfiltered(e, context), e))
            .collect();

        remaining.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));

        let mut secondary_drawer = Vec::new();
        let mut expert_inspector = Vec::new();

        if unlocked_depth >= ToolDisclosureDepth::SecondaryDrawer {
            for (score, entry) in remaining
                .iter()
                .filter(|(_, e)| e.default_depth != ToolDisclosureDepth::ExpertInspector)
                .take(self.max_secondary_tools)
            {
                secondary_drawer.push(DiegeticToolPill {
                    id: entry.id.clone(),
                    label: entry.label.clone(),
                    category: entry.category.clone(),
                    depth: ToolDisclosureDepth::SecondaryDrawer,
                    chord_hint: entry.chord_hint.clone(),
                    micro_coach_tip: entry.micro_coach_tip.clone(),
                    relevance_score: *score,
                });
            }
        }

        if unlocked_depth >= ToolDisclosureDepth::ExpertInspector {
            let secondary_ids: BTreeSet<&str> =
                secondary_drawer.iter().map(|p| p.id.as_str()).collect();
            for (score, entry) in remaining
                .into_iter()
                .filter(|(_, e)| !secondary_ids.contains(e.id.as_str()))
            {
                expert_inspector.push(DiegeticToolPill {
                    id: entry.id.clone(),
                    label: entry.label.clone(),
                    category: entry.category.clone(),
                    depth: ToolDisclosureDepth::ExpertInspector,
                    chord_hint: entry.chord_hint.clone(),
                    micro_coach_tip: entry.micro_coach_tip.clone(),
                    relevance_score: score,
                });
            }
        }

        DiegeticToolShelf {
            context,
            unlocked_depth,
            primary_pills,
            secondary_drawer,
            expert_inspector,
            total_catalog_tools: self.catalog.len(),
        }
    }

    fn score_entry(entry: &DiegeticCatalogEntry, context: SpatialSelectionContext) -> u32 {
        if entry.default_depth == ToolDisclosureDepth::ExpertInspector
            && !entry.primary_contexts.contains(&context)
        {
            return 0;
        }
        if entry.primary_contexts.contains(&context) {
            1000 + entry.base_priority
        } else if entry.secondary_contexts.contains(&context) {
            400 + entry.base_priority
        } else {
            0
        }
    }

    fn score_entry_unfiltered(
        entry: &DiegeticCatalogEntry,
        context: SpatialSelectionContext,
    ) -> u32 {
        if entry.primary_contexts.contains(&context) {
            1000 + entry.base_priority
        } else if entry.secondary_contexts.contains(&context) {
            400 + entry.base_priority
        } else {
            entry.base_priority
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn catalog_entry(
    id: &str,
    label: &str,
    category: &str,
    default_depth: ToolDisclosureDepth,
    chord_hint: &str,
    micro_coach_tip: &str,
    primary_contexts: &[SpatialSelectionContext],
    secondary_contexts: &[SpatialSelectionContext],
    base_priority: u32,
) -> DiegeticCatalogEntry {
    DiegeticCatalogEntry {
        id: id.into(),
        label: label.into(),
        category: category.into(),
        default_depth,
        chord_hint: chord_hint.into(),
        micro_coach_tip: micro_coach_tip.into(),
        primary_contexts: primary_contexts.to_vec(),
        secondary_contexts: secondary_contexts.to_vec(),
        base_priority,
    }
}

fn build_ue5_parity_tool_catalog() -> Vec<DiegeticCatalogEntry> {
    use SpatialSelectionContext::*;
    use ToolDisclosureDepth::*;

    vec![
        // --- Placement, Physics Drop & Level Context ---
        catalog_entry(
            "place_smart_surface",
            "Smart Drop",
            "Placement",
            PrimaryPill,
            "G",
            "Snap to surface normal with adjustable Up-Bias so trees stay upright while rocks hug cliffs.",
            &[EmptyGround, TerrainSlope],
            &[DestructibleProp, SplineOrRail],
            95,
        ),
        catalog_entry(
            "scatter_poisson_brush",
            "Poisson Brush",
            "Placement",
            PrimaryPill,
            "B",
            "Paint non-overlapping prop clusters at minimum spacing; steep slopes auto-filter out.",
            &[EmptyGround, TerrainSlope],
            &[WaterBody],
            92,
        ),
        catalog_entry(
            "physical_drop_settle",
            "Physics Settle",
            "Physics",
            PrimaryPill,
            "K",
            "Drop selected props with live physics handles and bake settled transforms in one undoable batch.",
            &[DestructibleProp, EmptyGround],
            &[TerrainSlope, CombatTrigger],
            90,
        ),
        catalog_entry(
            "pilot_actor_eyes",
            "Step Inside",
            "Viewport",
            PrimaryPill,
            "Shift+P",
            "Pilot this actor from its own eyes to aim lights, cameras, or turrets; exits cleanly to prior view.",
            &[LightOrSky, CameraOrCutscene, CharacterMannequin],
            &[CombatTrigger],
            96,
        ),
        catalog_entry(
            "toggle_data_layer",
            "World Variant",
            "WorldLayers",
            PrimaryPill,
            "Alt+L",
            "Toggle non-destructive DataLayers (Daylight, NoirRainNight, PostDestruction, QuestAct2).",
            &[EmptyGround, LightOrSky, CombatTrigger],
            &[CameraOrCutscene, DestructibleProp],
            88,
        ),
        catalog_entry(
            "subselect_level_instance",
            "Prefab Sub-Select",
            "Hierarchy",
            SecondaryDrawer,
            "Shift+Scroll",
            "Drill directly into nested LevelInstance sub-actors without breaking prefab packaging.",
            &[],
            &[EmptyGround, DestructibleProp, LightOrSky],
            70,
        ),
        catalog_entry(
            "vertex_snap_align",
            "Vertex Snap",
            "Placement",
            SecondaryDrawer,
            "V",
            "Snap pivot or corner vertex cleanly onto adjacent mesh vertices.",
            &[],
            &[EmptyGround, SplineOrRail, DestructibleProp],
            68,
        ),
        // --- Lighting, Atmosphere & Pixel Inspection ---
        catalog_entry(
            "env_light_mixer_bubble",
            "Sky & Sun Mixer",
            "Lighting",
            PrimaryPill,
            "L",
            "Unified Sun, SkyLight, Volumetric Cloud, and Fog mixer—auto-spawns missing atmosphere nodes.",
            &[LightOrSky],
            &[EmptyGround, WaterBody],
            98,
        ),
        catalog_entry(
            "pixel_inspector_loupe",
            "Glass Loupe",
            "Diagnostics",
            PrimaryPill,
            "Shift+I",
            "Inspect surface BaseColor, Roughness, Metallic, Normal, and pre-exposure luminance under cursor.",
            &[LightOrSky, WaterBody],
            &[DestructibleProp, CharacterMannequin],
            89,
        ),
        catalog_entry(
            "color_correct_region",
            "Grade Volume",
            "Lighting",
            PrimaryPill,
            "Alt+G",
            "Drop a spatial Sphere/Box color-grading region with inner/outer falloff and stencil masks.",
            &[LightOrSky, CameraOrCutscene],
            &[WaterBody],
            86,
        ),
        catalog_entry(
            "spotlight_cone_handles",
            "Beam & Cone",
            "Lighting",
            PrimaryPill,
            "R",
            "Drag live spot inner/outer cone angles and attenuation sphere directly in the 3D world.",
            &[LightOrSky],
            &[CameraOrCutscene],
            91,
        ),
        // --- Take Recorder, Cinematics & Camera ---
        catalog_entry(
            "take_recorder_live",
            "Record Take",
            "Cinematics",
            PrimaryPill,
            "Ctrl+R",
            "Capture live gameplay movement into an RDP-compressed AnimationPlayer cutscene track.",
            &[CameraOrCutscene, CharacterMannequin],
            &[CombatTrigger],
            94,
        ),
        catalog_entry(
            "camera_lens_rig",
            "Lens & Shake",
            "Cinematics",
            PrimaryPill,
            "F",
            "Tune focal length, depth of field, and trauma shake with live viewport preview.",
            &[CameraOrCutscene],
            &[LightOrSky],
            92,
        ),
        catalog_entry(
            "sequencer_keyframe_drop",
            "Drop Keyframe",
            "Cinematics",
            PrimaryPill,
            "Enter",
            "Stamp transform and lens state onto the active cutscene track at playhead time.",
            &[CameraOrCutscene],
            &[CharacterMannequin, LightOrSky],
            89,
        ),
        catalog_entry(
            "lookat_aim_constraint",
            "Look-At Target",
            "Cinematics",
            PrimaryPill,
            "T",
            "Pin camera or turret aim onto any target actor with damped tracking lag.",
            &[CameraOrCutscene],
            &[CharacterMannequin, CombatTrigger],
            85,
        ),
        // --- Time-Travel Debugging & Profiling ---
        catalog_entry(
            "rewind_time_travel",
            "Time-Travel Scrub",
            "Debugging",
            PrimaryPill,
            "Backtick",
            "Scrub the last 600 frames of causal SignalPulses, FeelSpec edits, and physics state hashes.",
            &[CombatTrigger, DestructibleProp],
            &[CharacterMannequin, CameraOrCutscene],
            87,
        ),
        catalog_entry(
            "chaos_vd_collision_inspect",
            "Physics Solver Trace",
            "Debugging",
            ExpertInspector,
            "Shift+C",
            "Inspect contact manifolds, impulse normals, and solver stages per frame (ChaosVD parity).",
            &[],
            &[DestructibleProp, CombatTrigger, WaterBody],
            64,
        ),
        catalog_entry(
            "rdg_frame_profile",
            "GPU Pass Budget",
            "Debugging",
            ExpertInspector,
            "Shift+R",
            "View render graph pass timings, transient textures, and shadow/GI budget breakdown.",
            &[],
            &[LightOrSky, WaterBody, CameraOrCutscene],
            62,
        ),
        // --- Splines, Rails & Paths ---
        catalog_entry(
            "carve_spline_path",
            "Carve Spline",
            "Spline",
            PrimaryPill,
            "P",
            "Click along terrain to extend smooth cubic path/rail points with auto-tangents.",
            &[SplineOrRail, TerrainSlope],
            &[EmptyGround, WaterBody],
            96,
        ),
        catalog_entry(
            "spline_tangent_handles",
            "Tangent Handles",
            "Spline",
            PrimaryPill,
            "E",
            "Drag arrive/leave tangents and bank roll directly on the selected spline knot.",
            &[SplineOrRail],
            &[],
            94,
        ),
        catalog_entry(
            "grind_rail_snap",
            "Grind Rail Tag",
            "Spline",
            PrimaryPill,
            "Shift+G",
            "Mark spline as a grindable rail with lock-in radius and directional sparks.",
            &[SplineOrRail],
            &[],
            91,
        ),
        catalog_entry(
            "spline_mesh_extrude",
            "Extrude Along Path",
            "Spline",
            PrimaryPill,
            "X",
            "Deform curbs, fences, cables, or pipes seamlessly along the selected spline.",
            &[SplineOrRail],
            &[TerrainSlope],
            88,
        ),
        // --- Terrain & Slope Sculpting ---
        catalog_entry(
            "sculpt_terrain_raise",
            "Sculpt Height",
            "Terrain",
            PrimaryPill,
            "1",
            "Raise, lower, or smooth terrain elevation with soft radial falloff.",
            &[TerrainSlope],
            &[EmptyGround],
            93,
        ),
        catalog_entry(
            "slope_road_flatten",
            "Grade Ramp",
            "Terrain",
            PrimaryPill,
            "2",
            "Interpolate a clean navigable ramp grade between start and end terrain anchors.",
            &[TerrainSlope],
            &[SplineOrRail],
            90,
        ),
        catalog_entry(
            "foliage_upright_paint",
            "Upright Foliage",
            "Terrain",
            PrimaryPill,
            "3",
            "Scatter trees and grass with Up-Bias 0.85 so trunks grow skyward on steep hills.",
            &[TerrainSlope],
            &[EmptyGround],
            89,
        ),
        catalog_entry(
            "cliff_rock_align",
            "Cliff Rock Align",
            "Terrain",
            SecondaryDrawer,
            "4",
            "Embed boulders with zero Up-Bias so strata follow cliff face orientation.",
            &[],
            &[TerrainSlope, EmptyGround],
            75,
        ),
        // --- Water & Fluid Flux ---
        catalog_entry(
            "water_shoreline_foam",
            "Shoreline Foam",
            "Water",
            PrimaryPill,
            "1",
            "Tune shoreline depth fade, crest foam, and wetness darkening along contact edges.",
            &[WaterBody],
            &[TerrainSlope],
            95,
        ),
        catalog_entry(
            "water_buoyancy_probe",
            "Buoyancy Probes",
            "Water",
            PrimaryPill,
            "2",
            "Visualize fluid drag, wave sample pontoons, and float equilibrium on water props.",
            &[WaterBody],
            &[DestructibleProp],
            93,
        ),
        catalog_entry(
            "water_caustics_refract",
            "Caustics & Fog",
            "Water",
            PrimaryPill,
            "3",
            "Adjust Beer-Lambert depth absorption, IOR refraction, and animated seabed caustics.",
            &[WaterBody],
            &[LightOrSky],
            90,
        ),
        catalog_entry(
            "water_river_flow_spline",
            "Flow Vector Spline",
            "Water",
            PrimaryPill,
            "4",
            "Steer river current velocity and whitewater direction via spline tangents.",
            &[WaterBody, SplineOrRail],
            &[],
            88,
        ),
        // --- Character, Rigging & Locomotion ---
        catalog_entry(
            "mannequin_pose_gizmo",
            "Pose & IK Pin",
            "Character",
            PrimaryPill,
            "Space",
            "Grab hands/feet/hips with full-body IK pinning right in the live viewport.",
            &[CharacterMannequin],
            &[],
            95,
        ),
        catalog_entry(
            "locomotion_feel_tuner",
            "FeelSpec Tuner",
            "Character",
            PrimaryPill,
            "Tab",
            "Adjust jump impulse, coyote time, air accel, and camera lag with instant live feedback.",
            &[CharacterMannequin],
            &[CombatTrigger, EmptyGround],
            93,
        ),
        catalog_entry(
            "cloth_sim_wind_test",
            "Cloth Wind Gust",
            "Character",
            PrimaryPill,
            "W",
            "Preview directional wind gusts and collision capsules on capes, hair, and cloth.",
            &[CharacterMannequin],
            &[LightOrSky],
            87,
        ),
        catalog_entry(
            "socket_prop_attach",
            "Socket Attach",
            "Character",
            SecondaryDrawer,
            "Alt+S",
            "Snap weapons, boards, or accessories onto skeleton bone sockets with exact offset.",
            &[],
            &[CharacterMannequin, DestructibleProp],
            76,
        ),
        // --- Destructibles & In-World Mesh Modeling ---
        catalog_entry(
            "fracture_geometry_cut",
            "Fracture & Stress",
            "Destruction",
            PrimaryPill,
            "Shift+F",
            "Voronoi-fracture meshes into dynamic chunks with break strain and debris lifetime.",
            &[DestructibleProp],
            &[],
            96,
        ),
        catalog_entry(
            "physics_mass_restitution",
            "Mass & Bounce",
            "Physics",
            PrimaryPill,
            "M",
            "Tune rigidbody mass, friction, restitution, and linear damping directly on the prop.",
            &[DestructibleProp],
            &[CharacterMannequin],
            93,
        ),
        catalog_entry(
            "debris_sleep_cleanup",
            "Debris Budget",
            "Destruction",
            PrimaryPill,
            "D",
            "Configure sleep velocity threshold and fade-out culling distance for shattered chunks.",
            &[DestructibleProp],
            &[],
            88,
        ),
        catalog_entry(
            "modeling_extrude_face",
            "Push / Pull Face",
            "Modeling",
            SecondaryDrawer,
            "Shift+E",
            "Extrude or inset selected mesh polygons without leaving the live game viewport.",
            &[],
            &[DestructibleProp, EmptyGround],
            74,
        ),
        catalog_entry(
            "modeling_bevel_edge",
            "Bevel Edges",
            "Modeling",
            ExpertInspector,
            "Shift+B",
            "Chamfer hard edges on graybox blocks and props with smooth normal weighting.",
            &[],
            &[DestructibleProp, SplineOrRail],
            65,
        ),
        catalog_entry(
            "modeling_boolean_carve",
            "Boolean Carve",
            "Modeling",
            ExpertInspector,
            "Alt+B",
            "Cut doorways, tunnels, or craters nondestructively using CSG/mesh booleans.",
            &[],
            &[TerrainSlope, DestructibleProp],
            63,
        ),
        // --- Combat Triggers, Encounters & Signal Wiring ---
        catalog_entry(
            "spawn_encounter_squad",
            "Spawn Encounter",
            "Gameplay",
            PrimaryPill,
            "N",
            "Generate an encounter volume, enemy formation, and signal triggers around cursor.",
            &[CombatTrigger, EmptyGround],
            &[TerrainSlope],
            91,
        ),
        catalog_entry(
            "trigger_signal_wire",
            "Wire Signal",
            "Gameplay",
            PrimaryPill,
            "C",
            "Drag a causal signal wire from trigger `body_entered` directly to target action.",
            &[CombatTrigger],
            &[CharacterMannequin, LightOrSky],
            95,
        ),
        catalog_entry(
            "navmesh_cover_probe",
            "Nav & Cover Check",
            "Gameplay",
            PrimaryPill,
            "Shift+N",
            "Verify agent reachability, jump links, and cover sightlines from this trigger.",
            &[CombatTrigger],
            &[CharacterMannequin, EmptyGround],
            89,
        ),
        // --- Universal Inside-Out AI MCP Bubble ---
        catalog_entry(
            "ai_bubble_prompt",
            "AI MCP Bubble",
            "Assistant",
            PrimaryPill,
            "/",
            "Speak or type a spatial edit (`scatter pines`, `noir rain`, `spawn squad`) with 1-click undo.",
            &[
                EmptyGround,
                TerrainSlope,
                WaterBody,
                CharacterMannequin,
                LightOrSky,
                SplineOrRail,
                DestructibleProp,
                CombatTrigger,
                CameraOrCutscene,
            ],
            &[],
            84,
        ),
    ]
}

// -----------------------------------------------------------------------------
// 2. Smart Surface-Normal, Socket & Physics-Settle Placement Solver
// -----------------------------------------------------------------------------

/// Surface alignment policy combining UE `ActorPositioning` with continuous `up_bias`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum PlacementSnapMode {
    /// Align fully to surface normal (`up_bias = 0.0`). Ideal for rocks, decals, wall mounts.
    SurfaceNormal,
    /// Interpolate between surface normal (`0.0`) and world `+Y` up (`1.0`). Ideal for trees on hills.
    UpBiasedNormal { up_bias: f32 },
    /// Remain vertical `+Y` and settle onto surface minus optional sink allowance.
    GravitySettle { sink_offset_m: f32 },
    /// Attach relative to a parent socket offset without slope tilt.
    SocketSnap { socket_offset: [f32; 3] },
}

/// Raycast hit sample from the live viewport cursor onto scene geometry.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SurfaceHitSample {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub slope_degrees: f32,
    pub hit_node: Option<NodeId>,
}

impl SurfaceHitSample {
    /// Constructs a normalized hit sample and derives slope angle from world `+Y`.
    pub fn new(position: [f32; 3], normal: [f32; 3], hit_node: Option<NodeId>) -> Self {
        let unit = normalize3(normal);
        let cos_theta = unit[1].clamp(-1.0, 1.0);
        let slope_degrees = cos_theta.acos().to_degrees();
        Self {
            position,
            normal: unit,
            slope_degrees,
            hit_node,
        }
    }
}

/// Input specification for placing a single diegetic node into `IrScene`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct PlacementRequest {
    pub name: String,
    pub class_name: String,
    pub parent: Option<NodeId>,
    pub instance_scene: Option<String>,
    pub hit: SurfaceHitSample,
    pub snap_mode: PlacementSnapMode,
    pub half_extents: [f32; 3],
    pub yaw_radians: f32,
    pub scale: [f32; 3],
    pub groups: Vec<String>,
}

/// Resolved transform and atomic `EditorCommand` sequence for a single placement.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct PlacementSolution {
    pub node_id: NodeId,
    pub world_position: [f32; 3],
    pub rotation_quat: [f32; 4],
    pub resolved_up: [f32; 3],
    pub commands: Vec<EditorCommand>,
}

/// Configuration for deterministic Poisson-disk prop brush scatter.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct PoissonScatterConfig {
    pub base_name: String,
    pub class_name: String,
    pub parent: Option<NodeId>,
    pub instance_scene: Option<String>,
    pub center: SurfaceHitSample,
    pub radius_m: f32,
    pub min_distance_m: f32,
    pub max_instances: usize,
    pub max_slope_degrees: f32,
    pub snap_mode: PlacementSnapMode,
    pub half_extents: [f32; 3],
    pub scale_range: [f32; 2],
    pub groups: Vec<String>,
    pub seed: u64,
}

/// Solves surface-normal / up-biased / socket / gravity placement into atomic `InsertNode` + `SetProperty` commands.
pub fn compute_smart_diegetic_placement(
    scene: &IrScene,
    req: &PlacementRequest,
) -> PlacementSolution {
    let mut reserved = BTreeSet::new();
    compute_smart_diegetic_placement_with_reserved(scene, req, &mut reserved)
}

fn compute_smart_diegetic_placement_with_reserved(
    scene: &IrScene,
    req: &PlacementRequest,
    reserved: &mut BTreeSet<NodeId>,
) -> PlacementSolution {
    let node_id = allocate_next_node_id(scene, reserved);
    reserved.insert(node_id);

    let hit_norm = normalize3(req.hit.normal);
    let (resolved_up, world_position) = match req.snap_mode {
        PlacementSnapMode::SurfaceNormal => {
            let up = hit_norm;
            let push = box_push_out(up, req.half_extents);
            let pos = add3(req.hit.position, mul3(up, push));
            (up, pos)
        }
        PlacementSnapMode::UpBiasedNormal { up_bias } => {
            let t = up_bias.clamp(0.0, 1.0);
            let blended = [
                hit_norm[0] * (1.0 - t) + WORLD_UP[0] * t,
                hit_norm[1] * (1.0 - t) + WORLD_UP[1] * t,
                hit_norm[2] * (1.0 - t) + WORLD_UP[2] * t,
            ];
            let up = normalize3(blended);
            let push = box_push_out(up, req.half_extents);
            let pos = add3(req.hit.position, mul3(up, push));
            (up, pos)
        }
        PlacementSnapMode::GravitySettle { sink_offset_m } => {
            let up = WORLD_UP;
            let offset_y = (req.half_extents[1].abs() - sink_offset_m).max(0.0);
            let pos = [
                req.hit.position[0],
                req.hit.position[1] + offset_y,
                req.hit.position[2],
            ];
            (up, pos)
        }
        PlacementSnapMode::SocketSnap { socket_offset } => {
            (WORLD_UP, add3(req.hit.position, socket_offset))
        }
    };

    let align_q = quat_from_two_unit_vecs(WORLD_UP, resolved_up);
    let yaw_q = quat_from_axis_angle(resolved_up, req.yaw_radians);
    let rotation_quat = normalize_quat(quat_mul(yaw_q, align_q));

    let node = IrNode {
        id: node_id,
        name: req.name.clone(),
        class_name: req.class_name.clone(),
        parent: req.parent,
        instance_scene: req.instance_scene.clone(),
        properties: BTreeMap::new(),
        groups: req.groups.clone(),
    };

    let commands = vec![
        EditorCommand::InsertNode { node },
        EditorCommand::SetProperty {
            node_id,
            key: "position".into(),
            old_value: None,
            new_value: Some(IrValue::Vec3(world_position)),
        },
        EditorCommand::SetProperty {
            node_id,
            key: "rotation".into(),
            old_value: None,
            new_value: Some(IrValue::Quat(rotation_quat)),
        },
        EditorCommand::SetProperty {
            node_id,
            key: "scale".into(),
            old_value: None,
            new_value: Some(IrValue::Vec3(req.scale)),
        },
    ];

    PlacementSolution {
        node_id,
        world_position,
        rotation_quat,
        resolved_up,
        commands,
    }
}

/// Deterministic Bridson-style Poisson-disk scatter brush yielding one atomic undoable batch.
pub fn scatter_props_poisson_disk<F>(
    scene: &IrScene,
    config: &PoissonScatterConfig,
    sample_surface: F,
) -> Result<(Vec<PlacementSolution>, McpBubbleTransactionBatch), DiegeticDirectorError>
where
    F: Fn(f32, f32) -> Option<SurfaceHitSample>,
{
    if !config.min_distance_m.is_finite() || config.min_distance_m <= 0.0 {
        return Err(DiegeticDirectorError::InvalidParameter(
            "min_distance_m must be finite and > 0".into(),
        ));
    }
    if !config.radius_m.is_finite() || config.radius_m < 0.0 {
        return Err(DiegeticDirectorError::InvalidParameter(
            "radius_m must be finite and >= 0".into(),
        ));
    }
    if config.max_instances == 0 {
        return Ok((
            Vec::new(),
            McpBubbleTransactionBatch::from_commands(
                format!("Scatter {}", config.base_name),
                Vec::new(),
                "0 instances requested; no scene changes.",
            ),
        ));
    }

    let mut rng = SplitMix64::new(config.seed);
    let mut accepted_hits: Vec<SurfaceHitSample> = Vec::new();
    let mut active_indices: Vec<usize> = Vec::new();

    if config.center.slope_degrees <= config.max_slope_degrees {
        accepted_hits.push(config.center);
        active_indices.push(0);
    }

    let r = config.min_distance_m;
    let r_sq = r * r;
    let radius_sq = config.radius_m * config.radius_m;
    let k_attempts = 24usize;

    // Seed an initial valid point if center exceeded max_slope_degrees.
    if accepted_hits.is_empty() && config.radius_m > 0.0 {
        for _ in 0..k_attempts {
            let angle = rng.next_f32() * std::f32::consts::TAU;
            let dist = config.radius_m * rng.next_f32().sqrt();
            let wx = config.center.position[0] + dist * angle.cos();
            let wz = config.center.position[2] + dist * angle.sin();
            if let Some(hit) = sample_surface(wx, wz)
                && hit.slope_degrees <= config.max_slope_degrees
            {
                accepted_hits.push(hit);
                active_indices.push(0);
                break;
            }
        }
    }

    while !active_indices.is_empty() && accepted_hits.len() < config.max_instances {
        let pick = (rng.next_u64() as usize) % active_indices.len();
        let origin = accepted_hits[active_indices[pick]].position;
        let mut found = false;

        for _ in 0..k_attempts {
            if accepted_hits.len() >= config.max_instances {
                break;
            }
            let angle = rng.next_f32() * std::f32::consts::TAU;
            let dist = r * (1.0 + rng.next_f32());
            let wx = origin[0] + dist * angle.cos();
            let wz = origin[2] + dist * angle.sin();

            let dx_center = wx - config.center.position[0];
            let dz_center = wz - config.center.position[2];
            if dx_center * dx_center + dz_center * dz_center > radius_sq {
                continue;
            }

            let Some(candidate_hit) = sample_surface(wx, wz) else {
                continue;
            };
            if candidate_hit.slope_degrees > config.max_slope_degrees {
                continue;
            }

            let too_close = accepted_hits.iter().any(|existing| {
                let dx = candidate_hit.position[0] - existing.position[0];
                let dy = candidate_hit.position[1] - existing.position[1];
                let dz = candidate_hit.position[2] - existing.position[2];
                dx * dx + dy * dy + dz * dz < r_sq - 1e-5
            });

            if !too_close {
                let idx = accepted_hits.len();
                accepted_hits.push(candidate_hit);
                active_indices.push(idx);
                found = true;
                break;
            }
        }

        if !found {
            active_indices.swap_remove(pick);
        }
    }

    let mut reserved = BTreeSet::new();
    let mut solutions = Vec::with_capacity(accepted_hits.len());
    let mut all_commands = Vec::with_capacity(accepted_hits.len() * 4);

    let s_min = config.scale_range[0].min(config.scale_range[1]).max(0.05);
    let s_max = config.scale_range[0].max(config.scale_range[1]).max(s_min);

    for (idx, hit) in accepted_hits.into_iter().enumerate() {
        let yaw = rng.next_f32() * std::f32::consts::TAU;
        let s = s_min + (s_max - s_min) * rng.next_f32();
        let req = PlacementRequest {
            name: format!("{}_{:02}", config.base_name, idx + 1),
            class_name: config.class_name.clone(),
            parent: config.parent,
            instance_scene: config.instance_scene.clone(),
            hit,
            snap_mode: config.snap_mode,
            half_extents: config.half_extents,
            yaw_radians: yaw,
            scale: [s, s, s],
            groups: config.groups.clone(),
        };
        let sol = compute_smart_diegetic_placement_with_reserved(scene, &req, &mut reserved);
        all_commands.extend(sol.commands.clone());
        solutions.push(sol);
    }

    let summary = format!(
        "Scattered {} '{}' instances (min spacing {:.2} m, max slope {:.1} deg)",
        solutions.len(),
        config.base_name,
        config.min_distance_m,
        config.max_slope_degrees
    );
    let batch = McpBubbleTransactionBatch::from_commands(
        format!("PoissonScatter:{}", config.base_name),
        all_commands,
        summary,
    );

    Ok((solutions, batch))
}

// -----------------------------------------------------------------------------
// 3. Pilot-Any-Actor Viewport Bookmark & DataLayer World-Variant Switcher
// -----------------------------------------------------------------------------

/// Saved viewport camera bookmark restored when ejecting from a piloted actor.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CameraBookmark {
    pub position: [f32; 3],
    pub rotation_quat: [f32; 4],
    pub fov_degrees: f32,
}

/// Active Pilot-Any-Actor session mirroring UE `FLevelViewportActorLock` + `CachedPrePilotCameraTransform`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct PilotActorSession {
    pub target_node_id: NodeId,
    pub target_name: String,
    pub pre_pilot_camera: CameraBookmark,
    pub initial_actor_position: [f32; 3],
    pub initial_actor_rotation: [f32; 4],
    pub current_aim_position: [f32; 3],
    pub current_aim_rotation: [f32; 4],
    pub lock_camera_view: bool,
    pub is_active: bool,
}

impl PilotActorSession {
    /// Steps inside `target_node_id` while caching `current_viewport_camera` for clean restoration.
    pub fn enter(
        scene: &IrScene,
        target_node_id: NodeId,
        current_viewport_camera: CameraBookmark,
    ) -> Result<Self, DiegeticDirectorError> {
        let node = scene
            .nodes
            .get(&target_node_id)
            .ok_or(DiegeticDirectorError::NodeNotFound(target_node_id))?;

        let initial_actor_position = match node.properties.get("position") {
            Some(IrValue::Vec3(p)) => *p,
            _ => [0.0, 0.0, 0.0],
        };
        let initial_actor_rotation = match node.properties.get("rotation") {
            Some(IrValue::Quat(q)) => normalize_quat(*q),
            _ => [0.0, 0.0, 0.0, 1.0],
        };

        Ok(Self {
            target_node_id,
            target_name: node.name.clone(),
            pre_pilot_camera: current_viewport_camera,
            initial_actor_position,
            initial_actor_rotation,
            current_aim_position: initial_actor_position,
            current_aim_rotation: initial_actor_rotation,
            lock_camera_view: true,
            is_active: true,
        })
    }

    /// Updates live aim pose as the creator flies/looks around through the piloted actor's eyes.
    pub fn aim_look(&mut self, position: [f32; 3], rotation_quat: [f32; 4]) {
        if self.is_active {
            self.current_aim_position = position;
            self.current_aim_rotation = normalize_quat(rotation_quat);
        }
    }

    /// Exits piloting, emits a single invertible command batch, and returns the pre-pilot bookmark.
    pub fn commit_and_exit(
        &mut self,
        scene: &IrScene,
    ) -> Result<(McpBubbleTransactionBatch, CameraBookmark), DiegeticDirectorError> {
        let node = scene
            .nodes
            .get(&self.target_node_id)
            .ok_or(DiegeticDirectorError::NodeNotFound(self.target_node_id))?;

        self.is_active = false;
        let old_pos = node.properties.get("position").cloned();
        let old_rot = node.properties.get("rotation").cloned();

        let commands = vec![
            EditorCommand::SetProperty {
                node_id: self.target_node_id,
                key: "position".into(),
                old_value: old_pos,
                new_value: Some(IrValue::Vec3(self.current_aim_position)),
            },
            EditorCommand::SetProperty {
                node_id: self.target_node_id,
                key: "rotation".into(),
                old_value: old_rot,
                new_value: Some(IrValue::Quat(self.current_aim_rotation)),
            },
        ];

        let batch = McpBubbleTransactionBatch::from_commands(
            format!("PilotActor:{}", self.target_name),
            commands,
            format!(
                "Committed piloted aim for '{}' and restored pre-pilot viewport bookmark",
                self.target_name
            ),
        );

        Ok((batch, self.pre_pilot_camera.clone()))
    }

    /// Ejects without mutating `IrScene`, restoring the cached pre-pilot camera bookmark.
    pub fn cancel_and_eject(&mut self) -> CameraBookmark {
        self.is_active = false;
        self.current_aim_position = self.initial_actor_position;
        self.current_aim_rotation = self.initial_actor_rotation;
        self.pre_pilot_camera.clone()
    }
}

/// Non-destructive world variant layer matching UE `UDataLayerEditorSubsystem`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum WorldDataLayerVariant {
    Daylight,
    NoirRainNight,
    PostDestruction,
    QuestAct2,
    Custom(String),
}

impl WorldDataLayerVariant {
    /// Canonical `IrNode.groups` tag identifying members of this world variant.
    pub fn group_tag(&self) -> String {
        match self {
            Self::Daylight => "data_layer:daylight".into(),
            Self::NoirRainNight => "data_layer:noir_rain_night".into(),
            Self::PostDestruction => "data_layer:post_destruction".into(),
            Self::QuestAct2 => "data_layer:quest_act2".into(),
            Self::Custom(name) => format!("data_layer:custom:{}", name.trim()),
        }
    }
}

/// Manages active visibility states across non-destructive `WorldDataLayerVariant`s.
#[derive(Clone, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct WorldDataLayerSet {
    pub visibility: BTreeMap<WorldDataLayerVariant, bool>,
}

impl WorldDataLayerSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_visible(&self, layer: &WorldDataLayerVariant) -> bool {
        self.visibility.get(layer).copied().unwrap_or(true)
    }

    /// Produces an invertible command assigning `node_id` to `layer`'s group tag.
    pub fn assign_node_to_layer(
        scene: &IrScene,
        node_id: NodeId,
        layer: &WorldDataLayerVariant,
    ) -> Result<EditorCommand, DiegeticDirectorError> {
        let node = scene
            .nodes
            .get(&node_id)
            .ok_or(DiegeticDirectorError::NodeNotFound(node_id))?;
        let tag = layer.group_tag();
        let mut new_groups = node.groups.clone();
        if !new_groups.contains(&tag) {
            new_groups.push(tag);
        }
        Ok(EditorCommand::SetGroups {
            node_id,
            old_groups: node.groups.clone(),
            new_groups,
        })
    }

    /// Toggles visibility of all nodes tagged with `layer` via invertible `SetProperty("visible")`.
    pub fn set_layer_visible(
        &mut self,
        scene: &IrScene,
        layer: &WorldDataLayerVariant,
        visible: bool,
    ) -> McpBubbleTransactionBatch {
        self.visibility.insert(layer.clone(), visible);
        let commands = collect_layer_visibility_commands(scene, layer, visible);
        let summary = format!(
            "Set DataLayer '{}' visibility = {} ({} nodes)",
            layer.group_tag(),
            visible,
            commands.len()
        );
        McpBubbleTransactionBatch::from_commands(
            format!("DataLayer:{}", layer.group_tag()),
            commands,
            summary,
        )
    }

    /// Switches exclusively to `active_layer`, hiding all other layers in `variants` in one batch.
    pub fn switch_exclusive_variant(
        &mut self,
        scene: &IrScene,
        active_layer: &WorldDataLayerVariant,
        variants: &[WorldDataLayerVariant],
    ) -> McpBubbleTransactionBatch {
        let mut commands = Vec::new();
        for variant in variants {
            let visible = variant == active_layer;
            self.visibility.insert(variant.clone(), visible);
            commands.extend(collect_layer_visibility_commands(scene, variant, visible));
        }
        if !variants.contains(active_layer) {
            self.visibility.insert(active_layer.clone(), true);
            commands.extend(collect_layer_visibility_commands(scene, active_layer, true));
        }
        let summary = format!(
            "Activated exclusive DataLayer '{}' across {} variants",
            active_layer.group_tag(),
            variants.len().max(1)
        );
        McpBubbleTransactionBatch::from_commands(
            format!("SwitchDataLayer:{}", active_layer.group_tag()),
            commands,
            summary,
        )
    }
}

fn collect_layer_visibility_commands(
    scene: &IrScene,
    layer: &WorldDataLayerVariant,
    visible: bool,
) -> Vec<EditorCommand> {
    let tag = layer.group_tag();
    let mut commands = Vec::new();
    for (&node_id, node) in &scene.nodes {
        let matches_group = node.groups.iter().any(|g| g == &tag);
        let matches_prop = matches!(
            node.properties.get("data_layer"),
            Some(IrValue::String(s)) if s == &tag
        );
        if matches_group || matches_prop {
            commands.push(EditorCommand::SetProperty {
                node_id,
                key: "visible".into(),
                old_value: node.properties.get("visible").cloned(),
                new_value: Some(IrValue::Bool(visible)),
            });
        }
    }
    commands
}

// -----------------------------------------------------------------------------
// 4. TakeRecorder Live Gameplay-to-Cutscene Clip Recorder
// -----------------------------------------------------------------------------

/// Single sampled transform keyframe captured during live Play-in-Editor gameplay.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LiveTakeSample {
    pub time_secs: f64,
    pub position: [f32; 3],
    pub rotation_quat: [f32; 4],
}

/// Live Take Recorder simplifying trajectories via 3D Ramer-Douglas-Peucker into `AnimationPlayer` clips.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct DiegeticTakeRecorder {
    pub slate_name: String,
    pub take_number: u32,
    pub target_node_id: Option<NodeId>,
    pub is_recording: bool,
    pub samples: Vec<LiveTakeSample>,
}

impl DiegeticTakeRecorder {
    pub fn new(slate_name: impl Into<String>, take_number: u32) -> Self {
        Self {
            slate_name: slate_name.into(),
            take_number,
            target_node_id: None,
            is_recording: false,
            samples: Vec::new(),
        }
    }

    pub fn start_recording(&mut self, target_node_id: Option<NodeId>) {
        self.target_node_id = target_node_id;
        self.samples.clear();
        self.is_recording = true;
    }

    pub fn record_sample(&mut self, sample: LiveTakeSample) {
        if self.is_recording {
            self.samples.push(sample);
        }
    }

    pub fn stop_recording(&mut self) -> usize {
        self.is_recording = false;
        self.samples.len()
    }

    /// Compresses recorded trajectory samples using 3D Ramer-Douglas-Peucker simplification.
    pub fn compress_rdp(
        samples: &[LiveTakeSample],
        position_epsilon_m: f32,
    ) -> Vec<LiveTakeSample> {
        if samples.len() <= 2 {
            return samples.to_vec();
        }
        let eps = position_epsilon_m.max(0.0);
        let mut keep = vec![false; samples.len()];
        keep[0] = true;
        keep[samples.len() - 1] = true;
        rdp_mark_recursive(samples, 0, samples.len() - 1, eps, &mut keep);

        samples
            .iter()
            .zip(keep.iter())
            .filter_map(|(s, &k)| if k { Some(*s) } else { None })
            .collect()
    }

    /// Compresses the recorded take and bakes an `AnimationPlayer` clip node into `IrScene`.
    pub fn bake_to_scene(
        &self,
        scene: &IrScene,
        clip_name: impl Into<String>,
        position_epsilon_m: f32,
    ) -> Result<McpBubbleTransactionBatch, DiegeticDirectorError> {
        if self.samples.is_empty() {
            return Err(DiegeticDirectorError::EmptyTakeRecording);
        }
        if !position_epsilon_m.is_finite() || position_epsilon_m < 0.0 {
            return Err(DiegeticDirectorError::InvalidParameter(
                "position_epsilon_m must be finite and >= 0".into(),
            ));
        }

        let compressed = Self::compress_rdp(&self.samples, position_epsilon_m);
        let clip_title = clip_name.into();
        let node_id = allocate_next_node_id(scene, &BTreeSet::new());

        let duration = compressed
            .last()
            .zip(compressed.first())
            .map(|(end, start)| (end.time_secs - start.time_secs).max(0.0))
            .unwrap_or(0.0);

        let keyframe_values: Vec<IrValue> = compressed
            .iter()
            .map(|s| {
                let mut m = BTreeMap::new();
                m.insert("time".into(), IrValue::F64(s.time_secs));
                m.insert("position".into(), IrValue::Vec3(s.position));
                m.insert("rotation".into(), IrValue::Quat(normalize_quat(s.rotation_quat)));
                IrValue::Map(m)
            })
            .collect();

        let node = IrNode {
            id: node_id,
            name: clip_title.clone(),
            class_name: "AnimationPlayer".into(),
            parent: self.target_node_id,
            instance_scene: None,
            properties: BTreeMap::new(),
            groups: vec!["take_recorder".into()],
        };

        let mut commands = vec![
            EditorCommand::InsertNode { node },
            EditorCommand::SetProperty {
                node_id,
                key: "slate_name".into(),
                old_value: None,
                new_value: Some(IrValue::String(self.slate_name.clone())),
            },
            EditorCommand::SetProperty {
                node_id,
                key: "take_number".into(),
                old_value: None,
                new_value: Some(IrValue::I64(i64::from(self.take_number))),
            },
            EditorCommand::SetProperty {
                node_id,
                key: "duration_secs".into(),
                old_value: None,
                new_value: Some(IrValue::F64(duration)),
            },
            EditorCommand::SetProperty {
                node_id,
                key: "raw_sample_count".into(),
                old_value: None,
                new_value: Some(IrValue::I64(self.samples.len() as i64)),
            },
            EditorCommand::SetProperty {
                node_id,
                key: "compressed_keyframe_count".into(),
                old_value: None,
                new_value: Some(IrValue::I64(compressed.len() as i64)),
            },
            EditorCommand::SetProperty {
                node_id,
                key: "keyframes".into(),
                old_value: None,
                new_value: Some(IrValue::Array(keyframe_values)),
            },
        ];

        if let Some(target_id) = self.target_node_id {
            commands.push(EditorCommand::SetProperty {
                node_id,
                key: "target_node".into(),
                old_value: None,
                new_value: Some(IrValue::NodePath(format!(
                    "{}:{}",
                    target_id.index, target_id.generation
                ))),
            });
        }

        let summary = format!(
            "Baked TakeRecorder clip '{}' ({} -> {} RDP keyframes, {:.2}s)",
            clip_title,
            self.samples.len(),
            compressed.len(),
            duration
        );

        Ok(McpBubbleTransactionBatch::from_commands(
            format!("BakeTake:{clip_title}"),
            commands,
            summary,
        ))
    }
}

fn rdp_mark_recursive(
    samples: &[LiveTakeSample],
    start: usize,
    end: usize,
    epsilon: f32,
    keep: &mut [bool],
) {
    if end <= start + 1 {
        return;
    }

    let a = samples[start].position;
    let b = samples[end].position;
    let mut max_dist = -1.0_f32;
    let mut max_idx = start;

    for (idx, sample) in samples.iter().enumerate().take(end).skip(start + 1) {
        let d = point_to_segment_distance_3d(sample.position, a, b);
        if d > max_dist {
            max_dist = d;
            max_idx = idx;
        }
    }

    if max_dist > epsilon && max_idx > start && max_idx < end {
        keep[max_idx] = true;
        rdp_mark_recursive(samples, start, max_idx, epsilon, keep);
        rdp_mark_recursive(samples, max_idx, end, epsilon, keep);
    }
}

fn point_to_segment_distance_3d(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let ab = sub3(b, a);
    let len_sq = dot3(ab, ab);
    if len_sq <= 1e-12 {
        return length3(sub3(p, a));
    }
    let t = (dot3(sub3(p, a), ab) / len_sq).clamp(0.0, 1.0);
    let proj = add3(a, mul3(ab, t));
    length3(sub3(p, proj))
}

// -----------------------------------------------------------------------------
// 5. Inside-Out AI MCP Bubble Transaction Planner
// -----------------------------------------------------------------------------

/// Structured natural-language intent parsed from the Inside-Out AI MCP Bubble.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum InsideOutBubbleIntent {
    ScatterProps {
        center: SurfaceHitSample,
        radius_m: f32,
        min_distance_m: f32,
        max_count: usize,
        max_slope_degrees: f32,
        up_bias: f32,
        prop_name: String,
        prop_class: String,
        instance_scene: Option<String>,
        seed: u64,
    },
    RestyleAtmosphere {
        preset_name: String,
        sun_pitch_degrees: f32,
        sun_yaw_degrees: f32,
        sun_color: [f32; 4],
        sun_energy: f64,
        fog_density: f64,
        sky_horizon_color: [f32; 4],
        exposure: f64,
    },
    SpawnEncounter {
        center: SurfaceHitSample,
        squad_name: String,
        enemy_count: usize,
        formation_radius_m: f32,
        trigger_radius_m: f32,
        archetype_class: String,
    },
    CarveSplinePath {
        path_name: String,
        control_points: Vec<[f32; 3]>,
        width_m: f32,
        closed: bool,
        rail_grindable: bool,
    },
    TuneGameFeel {
        label: String,
        feel_knobs: Vec<(String, f64)>,
    },
    CaptureGameplayTake {
        slate_name: String,
        take_number: u32,
        target_node: Option<NodeId>,
        samples: Vec<LiveTakeSample>,
        rdp_epsilon_m: f32,
    },
    ToggleDataLayer {
        active_layer: WorldDataLayerVariant,
        all_layers: Vec<WorldDataLayerVariant>,
    },
}

/// Atomic, validated, 1-click-undoable scene mutation transaction generated by the AI MCP Bubble.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct McpBubbleTransactionBatch {
    pub label: String,
    pub commands: Vec<EditorCommand>,
    pub inverse_undo_commands: Vec<EditorCommand>,
    pub blast_radius_node_ids: Vec<NodeId>,
    pub human_summary: String,
}

impl McpBubbleTransactionBatch {
    /// Builds a transaction batch while automatically deriving exact inverse undo commands and blast radius.
    pub fn from_commands(
        label: impl Into<String>,
        commands: Vec<EditorCommand>,
        human_summary: impl Into<String>,
    ) -> Self {
        let inverse_undo_commands: Vec<EditorCommand> =
            commands.iter().rev().map(EditorCommand::inverse).collect();
        let mut touched = BTreeSet::new();
        for cmd in &commands {
            collect_command_node_ids(cmd, &mut touched);
        }
        Self {
            label: label.into(),
            commands,
            inverse_undo_commands,
            blast_radius_node_ids: touched.into_iter().collect(),
            human_summary: human_summary.into(),
        }
    }

    /// Atomically applies every command onto `scene`; rolls back cleanly if any command errors.
    pub fn apply_all(&self, scene: &mut IrScene) -> Result<(), IrError> {
        let mut staged = scene.clone();
        for cmd in &self.commands {
            cmd.apply(&mut staged)?;
        }
        *scene = staged;
        Ok(())
    }

    /// Atomically replays `inverse_undo_commands` onto `scene`; restores bit-exact prior state.
    pub fn undo_all(&self, scene: &mut IrScene) -> Result<(), IrError> {
        let mut staged = scene.clone();
        for cmd in &self.inverse_undo_commands {
            cmd.apply(&mut staged)?;
        }
        *scene = staged;
        Ok(())
    }

    /// Wraps forward commands as a single `EditorCommand::Batch`.
    pub fn as_editor_batch(&self) -> EditorCommand {
        EditorCommand::Batch {
            label: self.label.clone(),
            commands: self.commands.clone(),
        }
    }
}

/// Compiles a structured creator/AI bubble intent into a validated `McpBubbleTransactionBatch`.
pub fn plan_inside_out_mcp_intent(
    scene: &IrScene,
    intent: &InsideOutBubbleIntent,
) -> Result<McpBubbleTransactionBatch, DiegeticDirectorError> {
    match intent {
        InsideOutBubbleIntent::ScatterProps {
            center,
            radius_m,
            min_distance_m,
            max_count,
            max_slope_degrees,
            up_bias,
            prop_name,
            prop_class,
            instance_scene,
            seed,
        } => {
            let config = PoissonScatterConfig {
                base_name: prop_name.clone(),
                class_name: prop_class.clone(),
                parent: center.hit_node,
                instance_scene: instance_scene.clone(),
                center: *center,
                radius_m: *radius_m,
                min_distance_m: *min_distance_m,
                max_instances: *max_count,
                max_slope_degrees: *max_slope_degrees,
                snap_mode: PlacementSnapMode::UpBiasedNormal { up_bias: *up_bias },
                half_extents: [0.5, 0.5, 0.5],
                scale_range: [0.85, 1.15],
                groups: vec!["ai_scatter".into()],
                seed: *seed,
            };
            let (_, batch) = scatter_props_poisson_disk(scene, &config, |wx, wz| {
                Some(SurfaceHitSample::new(
                    [wx, center.position[1], wz],
                    center.normal,
                    center.hit_node,
                ))
            })?;
            Ok(batch)
        }
        InsideOutBubbleIntent::RestyleAtmosphere {
            preset_name,
            sun_pitch_degrees,
            sun_yaw_degrees,
            sun_color,
            sun_energy,
            fog_density,
            sky_horizon_color,
            exposure,
        } => plan_restyle_atmosphere(
            scene,
            preset_name,
            *sun_pitch_degrees,
            *sun_yaw_degrees,
            *sun_color,
            *sun_energy,
            *fog_density,
            *sky_horizon_color,
            *exposure,
        ),
        InsideOutBubbleIntent::SpawnEncounter {
            center,
            squad_name,
            enemy_count,
            formation_radius_m,
            trigger_radius_m,
            archetype_class,
        } => plan_spawn_encounter(
            scene,
            *center,
            squad_name,
            *enemy_count,
            *formation_radius_m,
            *trigger_radius_m,
            archetype_class,
        ),
        InsideOutBubbleIntent::CarveSplinePath {
            path_name,
            control_points,
            width_m,
            closed,
            rail_grindable,
        } => plan_carve_spline_path(
            scene,
            path_name,
            control_points,
            *width_m,
            *closed,
            *rail_grindable,
        ),
        InsideOutBubbleIntent::TuneGameFeel { label, feel_knobs } => {
            if feel_knobs.is_empty() {
                return Err(DiegeticDirectorError::InvalidParameter(
                    "feel_knobs cannot be empty".into(),
                ));
            }
            let mut commands = Vec::with_capacity(feel_knobs.len());
            for (key, value) in feel_knobs {
                if !value.is_finite() {
                    return Err(DiegeticDirectorError::InvalidParameter(format!(
                        "feel knob '{key}' must be finite"
                    )));
                }
                commands.push(EditorCommand::TuneFeelSpec {
                    key: key.clone(),
                    old_value: scene.feel_overrides.get(key).copied(),
                    new_value: Some(*value),
                });
            }
            Ok(McpBubbleTransactionBatch::from_commands(
                format!("TuneFeel:{label}"),
                commands,
                format!("Tuned {} FeelSpec knobs for '{label}'", feel_knobs.len()),
            ))
        }
        InsideOutBubbleIntent::CaptureGameplayTake {
            slate_name,
            take_number,
            target_node,
            samples,
            rdp_epsilon_m,
        } => {
            let mut recorder = DiegeticTakeRecorder::new(slate_name, *take_number);
            recorder.start_recording(*target_node);
            for sample in samples {
                recorder.record_sample(*sample);
            }
            recorder.stop_recording();
            recorder.bake_to_scene(scene, format!("{slate_name}_Take{take_number}"), *rdp_epsilon_m)
        }
        InsideOutBubbleIntent::ToggleDataLayer {
            active_layer,
            all_layers,
        } => {
            let mut set = WorldDataLayerSet::new();
            Ok(set.switch_exclusive_variant(scene, active_layer, all_layers))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_restyle_atmosphere(
    scene: &IrScene,
    preset_name: &str,
    sun_pitch_degrees: f32,
    sun_yaw_degrees: f32,
    sun_color: [f32; 4],
    sun_energy: f64,
    fog_density: f64,
    sky_horizon_color: [f32; 4],
    exposure: f64,
) -> Result<McpBubbleTransactionBatch, DiegeticDirectorError> {
    if !sun_energy.is_finite() || !fog_density.is_finite() || !exposure.is_finite() {
        return Err(DiegeticDirectorError::InvalidParameter(
            "atmosphere scalar parameters must be finite".into(),
        ));
    }

    let mut reserved = BTreeSet::new();
    let mut commands = Vec::new();

    // Update or auto-spawn DirectionalLight3D (mirrors UE EnvironmentLightingViewer).
    let existing_sun = scene
        .nodes
        .values()
        .find(|n| n.class_name == "DirectionalLight3D")
        .map(|n| n.id);

    let sun_id = match existing_sun {
        Some(id) => id,
        None => {
            let id = allocate_next_node_id(scene, &reserved);
            reserved.insert(id);
            commands.push(EditorCommand::InsertNode {
                node: IrNode {
                    id,
                    name: "SunDirectionalLight".into(),
                    class_name: "DirectionalLight3D".into(),
                    parent: None,
                    instance_scene: None,
                    properties: BTreeMap::new(),
                    groups: vec!["atmosphere".into()],
                },
            });
            id
        }
    };

    let sun_rot = quat_from_euler_yxz(
        sun_yaw_degrees.to_radians(),
        sun_pitch_degrees.to_radians(),
        0.0,
    );
    let old_sun_prop = |key: &str| {
        existing_sun
            .and_then(|id| scene.nodes.get(&id))
            .and_then(|n| n.properties.get(key))
            .cloned()
    };

    commands.push(EditorCommand::SetProperty {
        node_id: sun_id,
        key: "rotation".into(),
        old_value: old_sun_prop("rotation"),
        new_value: Some(IrValue::Quat(sun_rot)),
    });
    commands.push(EditorCommand::SetProperty {
        node_id: sun_id,
        key: "light_color".into(),
        old_value: old_sun_prop("light_color"),
        new_value: Some(IrValue::Color(sun_color)),
    });
    commands.push(EditorCommand::SetProperty {
        node_id: sun_id,
        key: "light_energy".into(),
        old_value: old_sun_prop("light_energy"),
        new_value: Some(IrValue::F64(sun_energy)),
    });

    // Update or auto-spawn WorldEnvironment.
    let existing_env = scene
        .nodes
        .values()
        .find(|n| n.class_name == "WorldEnvironment")
        .map(|n| n.id);

    let env_id = match existing_env {
        Some(id) => id,
        None => {
            let id = allocate_next_node_id(scene, &reserved);
            reserved.insert(id);
            commands.push(EditorCommand::InsertNode {
                node: IrNode {
                    id,
                    name: "WorldAtmosphere".into(),
                    class_name: "WorldEnvironment".into(),
                    parent: None,
                    instance_scene: None,
                    properties: BTreeMap::new(),
                    groups: vec!["atmosphere".into()],
                },
            });
            id
        }
    };

    let old_env_prop = |key: &str| {
        existing_env
            .and_then(|id| scene.nodes.get(&id))
            .and_then(|n| n.properties.get(key))
            .cloned()
    };

    commands.push(EditorCommand::SetProperty {
        node_id: env_id,
        key: "atmosphere_preset".into(),
        old_value: old_env_prop("atmosphere_preset"),
        new_value: Some(IrValue::String(preset_name.into())),
    });
    commands.push(EditorCommand::SetProperty {
        node_id: env_id,
        key: "fog_density".into(),
        old_value: old_env_prop("fog_density"),
        new_value: Some(IrValue::F64(fog_density)),
    });
    commands.push(EditorCommand::SetProperty {
        node_id: env_id,
        key: "sky_horizon_color".into(),
        old_value: old_env_prop("sky_horizon_color"),
        new_value: Some(IrValue::Color(sky_horizon_color)),
    });
    commands.push(EditorCommand::TuneFeelSpec {
        key: "atmosphere_exposure".into(),
        old_value: scene.feel_overrides.get("atmosphere_exposure").copied(),
        new_value: Some(exposure),
    });

    Ok(McpBubbleTransactionBatch::from_commands(
        format!("RestyleAtmosphere:{preset_name}"),
        commands,
        format!(
            "Applied atmosphere preset '{preset_name}' (sun energy {sun_energy:.2}, fog {fog_density:.3}, exposure {exposure:.2})"
        ),
    ))
}

fn plan_spawn_encounter(
    scene: &IrScene,
    center: SurfaceHitSample,
    squad_name: &str,
    enemy_count: usize,
    formation_radius_m: f32,
    trigger_radius_m: f32,
    archetype_class: &str,
) -> Result<McpBubbleTransactionBatch, DiegeticDirectorError> {
    if enemy_count == 0 {
        return Err(DiegeticDirectorError::InvalidParameter(
            "enemy_count must be >= 1".into(),
        ));
    }
    if !formation_radius_m.is_finite()
        || formation_radius_m < 0.0
        || !trigger_radius_m.is_finite()
        || trigger_radius_m <= 0.0
    {
        return Err(DiegeticDirectorError::InvalidParameter(
            "encounter radii must be finite and positive".into(),
        ));
    }

    let mut reserved = BTreeSet::new();
    let mut commands = Vec::new();

    let trigger_id = allocate_next_node_id(scene, &reserved);
    reserved.insert(trigger_id);
    commands.push(EditorCommand::InsertNode {
        node: IrNode {
            id: trigger_id,
            name: format!("{squad_name}_Trigger"),
            class_name: "Area3D".into(),
            parent: center.hit_node,
            instance_scene: None,
            properties: BTreeMap::new(),
            groups: vec!["encounter".into(), "combat_trigger".into()],
        },
    });
    commands.push(EditorCommand::SetProperty {
        node_id: trigger_id,
        key: "position".into(),
        old_value: None,
        new_value: Some(IrValue::Vec3(center.position)),
    });

    let shape_id = allocate_next_node_id(scene, &reserved);
    reserved.insert(shape_id);
    commands.push(EditorCommand::InsertNode {
        node: IrNode {
            id: shape_id,
            name: format!("{squad_name}_TriggerShape"),
            class_name: "CollisionShape3D".into(),
            parent: Some(trigger_id),
            instance_scene: None,
            properties: BTreeMap::new(),
            groups: vec!["encounter".into()],
        },
    });
    commands.push(EditorCommand::SetProperty {
        node_id: shape_id,
        key: "radius".into(),
        old_value: None,
        new_value: Some(IrValue::F64(f64::from(trigger_radius_m))),
    });

    for idx in 0..enemy_count {
        let angle = (idx as f32 / enemy_count as f32) * std::f32::consts::TAU;
        let pos = [
            center.position[0] + formation_radius_m * angle.cos(),
            center.position[1],
            center.position[2] + formation_radius_m * angle.sin(),
        ];
        let hit = SurfaceHitSample::new(pos, WORLD_UP, Some(trigger_id));
        let req = PlacementRequest {
            name: format!("{squad_name}_Unit_{:02}", idx + 1),
            class_name: archetype_class.into(),
            parent: Some(trigger_id),
            instance_scene: None,
            hit,
            snap_mode: PlacementSnapMode::GravitySettle { sink_offset_m: 0.0 },
            half_extents: [0.4, 0.9, 0.4],
            yaw_radians: angle + std::f32::consts::PI,
            scale: [1.0, 1.0, 1.0],
            groups: vec!["encounter".into(), "enemies".into()],
        };
        let sol = compute_smart_diegetic_placement_with_reserved(scene, &req, &mut reserved);
        commands.extend(sol.commands);
        commands.push(EditorCommand::ConnectSignal {
            connection: SignalConnection {
                from_node: trigger_id,
                signal_name: "body_entered".into(),
                to_node: sol.node_id,
                method_name: "_on_encounter_triggered".into(),
            },
        });
    }

    Ok(McpBubbleTransactionBatch::from_commands(
        format!("SpawnEncounter:{squad_name}"),
        commands,
        format!(
            "Spawned encounter '{squad_name}' ({enemy_count} '{archetype_class}' units wired to trigger radius {trigger_radius_m:.1}m)"
        ),
    ))
}

fn plan_carve_spline_path(
    scene: &IrScene,
    path_name: &str,
    control_points: &[[f32; 3]],
    width_m: f32,
    closed: bool,
    rail_grindable: bool,
) -> Result<McpBubbleTransactionBatch, DiegeticDirectorError> {
    if control_points.len() < 2 {
        return Err(DiegeticDirectorError::InvalidParameter(
            "control_points must contain at least 2 points".into(),
        ));
    }
    if !width_m.is_finite() || width_m <= 0.0 {
        return Err(DiegeticDirectorError::InvalidParameter(
            "width_m must be finite and > 0".into(),
        ));
    }

    let node_id = allocate_next_node_id(scene, &BTreeSet::new());
    let mut groups = vec!["spline_path".into()];
    if rail_grindable {
        groups.push("grind_rail".into());
    }

    let points_ir: Vec<IrValue> = control_points.iter().copied().map(IrValue::Vec3).collect();

    let commands = vec![
        EditorCommand::InsertNode {
            node: IrNode {
                id: node_id,
                name: path_name.into(),
                class_name: "Node3D".into(),
                parent: None,
                instance_scene: None,
                properties: BTreeMap::new(),
                groups,
            },
        },
        EditorCommand::SetProperty {
            node_id,
            key: "position".into(),
            old_value: None,
            new_value: Some(IrValue::Vec3(control_points[0])),
        },
        EditorCommand::SetProperty {
            node_id,
            key: "spline_points".into(),
            old_value: None,
            new_value: Some(IrValue::Array(points_ir)),
        },
        EditorCommand::SetProperty {
            node_id,
            key: "spline_width_m".into(),
            old_value: None,
            new_value: Some(IrValue::F64(f64::from(width_m))),
        },
        EditorCommand::SetProperty {
            node_id,
            key: "spline_closed".into(),
            old_value: None,
            new_value: Some(IrValue::Bool(closed)),
        },
        EditorCommand::SetProperty {
            node_id,
            key: "rail_grindable".into(),
            old_value: None,
            new_value: Some(IrValue::Bool(rail_grindable)),
        },
    ];

    Ok(McpBubbleTransactionBatch::from_commands(
        format!("CarveSpline:{path_name}"),
        commands,
        format!(
            "Carved spline '{path_name}' ({} control points, width {width_m:.2}m, grindable={rail_grindable})",
            control_points.len()
        ),
    ))
}

// -----------------------------------------------------------------------------
// Deterministic Helpers (NodeId Allocation, Math, PRNG, Command Inspection)
// -----------------------------------------------------------------------------

fn allocate_next_node_id(scene: &IrScene, reserved: &BTreeSet<NodeId>) -> NodeId {
    let max_scene_idx = scene.nodes.keys().map(|id| id.index).max().unwrap_or(0);
    let max_res_idx = reserved.iter().map(|id| id.index).max().unwrap_or(0);
    let mut candidate_idx = max_scene_idx.max(max_res_idx).saturating_add(1).max(1);

    loop {
        if let Some(id) = NodeId::new(candidate_idx, 1)
            && !scene.nodes.contains_key(&id)
            && !reserved.contains(&id)
        {
            return id;
        }
        candidate_idx = candidate_idx.wrapping_add(1).max(1);
    }
}

fn collect_command_node_ids(cmd: &EditorCommand, out: &mut BTreeSet<NodeId>) {
    match cmd {
        EditorCommand::InsertNode { node } | EditorCommand::RemoveNode { node } => {
            out.insert(node.id);
        }
        EditorCommand::SetProperty { node_id, .. }
        | EditorCommand::RenameNode { node_id, .. }
        | EditorCommand::ReparentNode { node_id, .. }
        | EditorCommand::SetGroups { node_id, .. } => {
            out.insert(*node_id);
        }
        EditorCommand::ConnectSignal { connection }
        | EditorCommand::DisconnectSignal { connection } => {
            out.insert(connection.from_node);
            out.insert(connection.to_node);
        }
        EditorCommand::TuneFeelSpec { .. } => {}
        EditorCommand::Batch { commands, .. } => {
            for sub in commands {
                collect_command_node_ids(sub, out);
            }
        }
    }
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn mul3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = length3(v);
    if !len.is_finite() || len <= 1e-6 {
        WORLD_UP
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

fn box_push_out(normal: [f32; 3], half_extents: [f32; 3]) -> f32 {
    normal[0].abs() * half_extents[0].abs()
        + normal[1].abs() * half_extents[1].abs()
        + normal[2].abs() * half_extents[2].abs()
}

fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !len.is_finite() || len <= 1e-6 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    }
}

fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

fn quat_from_axis_angle(axis: [f32; 3], angle_rad: f32) -> [f32; 4] {
    let u = normalize3(axis);
    let half = angle_rad * 0.5;
    let (s, c) = half.sin_cos();
    [u[0] * s, u[1] * s, u[2] * s, c]
}

fn quat_from_two_unit_vecs(from: [f32; 3], to: [f32; 3]) -> [f32; 4] {
    let a = normalize3(from);
    let b = normalize3(to);
    let d = dot3(a, b);
    if d >= 0.999_99 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    if d <= -0.999_99 {
        let mut ortho = cross3([1.0, 0.0, 0.0], a);
        if length3(ortho) <= 1e-4 {
            ortho = cross3([0.0, 0.0, 1.0], a);
        }
        let axis = normalize3(ortho);
        return [axis[0], axis[1], axis[2], 0.0];
    }
    let c = cross3(a, b);
    let s = ((1.0 + d) * 2.0).sqrt();
    let inv_s = 1.0 / s;
    normalize_quat([c[0] * inv_s, c[1] * inv_s, c[2] * inv_s, s * 0.5])
}

fn quat_from_euler_yxz(yaw: f32, pitch: f32, roll: f32) -> [f32; 4] {
    let qy = quat_from_axis_angle([0.0, 1.0, 0.0], yaw);
    let qx = quat_from_axis_angle([1.0, 0.0, 0.0], pitch);
    let qz = quat_from_axis_angle([0.0, 0.0, 1.0], roll);
    normalize_quat(quat_mul(qy, quat_mul(qx, qz)))
}

#[cfg(test)]
fn quat_rotate_vec(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let u = [q[0], q[1], q[2]];
    let s = q[3];
    let uv = cross3(u, v);
    let uuv = cross3(u, uv);
    add3(v, add3(mul3(uv, 2.0 * s), mul3(uuv, 2.0)))
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        let top = (self.next_u64() >> 40) as u32;
        (top as f32) / ((1u32 << 24) as f32)
    }
}

// -----------------------------------------------------------------------------
// Unit Tests (>= 12 required)
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_scene_with_light_and_layers() -> (IrScene, NodeId, NodeId, NodeId) {
        let mut scene = IrScene::new("DiegeticStudioWorld");
        let light_id = NodeId::new(1, 1).unwrap();
        let day_prop = NodeId::new(2, 1).unwrap();
        let noir_lamp = NodeId::new(3, 1).unwrap();

        let mut light_props = BTreeMap::new();
        light_props.insert("position".into(), IrValue::Vec3([2.0, 5.0, -3.0]));
        light_props.insert("rotation".into(), IrValue::Quat([0.0, 0.0, 0.0, 1.0]));
        scene.nodes.insert(
            light_id,
            IrNode {
                id: light_id,
                name: "KeySpot".into(),
                class_name: "SpotLight3D".into(),
                parent: None,
                instance_scene: None,
                properties: light_props,
                groups: vec!["lights".into()],
            },
        );

        let mut day_props = BTreeMap::new();
        day_props.insert("visible".into(), IrValue::Bool(true));
        scene.nodes.insert(
            day_prop,
            IrNode {
                id: day_prop,
                name: "MarketUmbrella".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: day_props,
                groups: vec![WorldDataLayerVariant::Daylight.group_tag()],
            },
        );

        let mut noir_props = BTreeMap::new();
        noir_props.insert("visible".into(), IrValue::Bool(false));
        scene.nodes.insert(
            noir_lamp,
            IrNode {
                id: noir_lamp,
                name: "NeonRainSign".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: noir_props,
                groups: vec![WorldDataLayerVariant::NoirRainNight.group_tag()],
            },
        );

        (scene, light_id, day_prop, noir_lamp)
    }

    #[test]
    fn progressive_revealer_caps_primary_pills_to_max_five_for_all_contexts() {
        let revealer = ProgressiveToolRevealer::default();
        assert!(
            revealer.catalog_len() >= 40,
            "catalog must cover 40+ UE5-parity tools, got {}",
            revealer.catalog_len()
        );

        let contexts = [
            SpatialSelectionContext::EmptyGround,
            SpatialSelectionContext::TerrainSlope,
            SpatialSelectionContext::WaterBody,
            SpatialSelectionContext::CharacterMannequin,
            SpatialSelectionContext::LightOrSky,
            SpatialSelectionContext::SplineOrRail,
            SpatialSelectionContext::DestructibleProp,
            SpatialSelectionContext::CombatTrigger,
            SpatialSelectionContext::CameraOrCutscene,
        ];

        for ctx in contexts {
            let pills = revealer.recommend_primary(ctx);
            assert!(
                !pills.is_empty() && pills.len() <= 5,
                "context {ctx:?} returned {} pills (expected 1..=5)",
                pills.len()
            );
            for pill in &pills {
                assert_eq!(pill.depth, ToolDisclosureDepth::PrimaryPill);
                assert!(!pill.chord_hint.is_empty());
                assert!(!pill.micro_coach_tip.is_empty());
            }
        }

        // LightOrSky must prioritize lighting/pilot tools over water or splines.
        let light_pills = revealer.recommend_primary(SpatialSelectionContext::LightOrSky);
        let light_ids: Vec<&str> = light_pills.iter().map(|p| p.id.as_str()).collect();
        assert!(light_ids.contains(&"env_light_mixer_bubble"));
        assert!(light_ids.contains(&"pilot_actor_eyes"));
    }

    #[test]
    fn progressive_revealer_respects_disclosure_depth_tiers() {
        let revealer = ProgressiveToolRevealer::new(5);

        let primary_only = revealer.reveal_progressive(
            SpatialSelectionContext::DestructibleProp,
            ToolDisclosureDepth::PrimaryPill,
        );
        assert!(primary_only.primary_pills.len() <= 5);
        assert!(primary_only.secondary_drawer.is_empty());
        assert!(primary_only.expert_inspector.is_empty());

        let with_secondary = revealer.reveal_progressive(
            SpatialSelectionContext::DestructibleProp,
            ToolDisclosureDepth::SecondaryDrawer,
        );
        assert!(!with_secondary.secondary_drawer.is_empty());
        assert!(with_secondary.expert_inspector.is_empty());

        let with_expert = revealer.reveal_progressive(
            SpatialSelectionContext::DestructibleProp,
            ToolDisclosureDepth::ExpertInspector,
        );
        assert!(!with_expert.secondary_drawer.is_empty());
        assert!(!with_expert.expert_inspector.is_empty());
    }

    #[test]
    fn smart_placement_surface_normal_vs_upright_tree_bias() {
        let scene = IrScene::new("SlopeTest");
        // 45-degree cliff facing +X/+Y.
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        let cliff_hit = SurfaceHitSample::new([10.0, 4.0, 0.0], [inv_sqrt2, inv_sqrt2, 0.0], None);
        assert!((cliff_hit.slope_degrees - 45.0).abs() < 0.1);

        // Rock hugs surface normal completely (`up_bias = 0.0`).
        let rock_sol = compute_smart_diegetic_placement(
            &scene,
            &PlacementRequest {
                name: "CliffBoulder".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                hit: cliff_hit,
                snap_mode: PlacementSnapMode::SurfaceNormal,
                half_extents: [0.5, 0.5, 0.5],
                yaw_radians: 0.4,
                scale: [1.0, 1.0, 1.0],
                groups: vec!["rocks".into()],
            },
        );
        let rock_up = quat_rotate_vec(rock_sol.rotation_quat, WORLD_UP);
        assert!((rock_up[0] - inv_sqrt2).abs() < 1e-4);
        assert!((rock_up[1] - inv_sqrt2).abs() < 1e-4);

        // Pine tree biases strongly toward world +Y (`up_bias = 0.85`).
        let tree_sol = compute_smart_diegetic_placement(
            &scene,
            &PlacementRequest {
                name: "SlopePine".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                hit: cliff_hit,
                snap_mode: PlacementSnapMode::UpBiasedNormal { up_bias: 0.85 },
                half_extents: [0.4, 2.0, 0.4],
                yaw_radians: 1.2,
                scale: [1.0, 1.0, 1.0],
                groups: vec!["trees".into()],
            },
        );
        let tree_up = quat_rotate_vec(tree_sol.rotation_quat, WORLD_UP);
        assert!(
            tree_up[1] > 0.98 && tree_up[1] > rock_up[1],
            "up-biased tree should stand near-vertical (got y={})",
            tree_up[1]
        );

        // Gravity settle stays strictly upright +Y and elevates by half-extent minus sink.
        let crate_sol = compute_smart_diegetic_placement(
            &scene,
            &PlacementRequest {
                name: "Crate".into(),
                class_name: "RigidBody3D".into(),
                parent: None,
                instance_scene: None,
                hit: cliff_hit,
                snap_mode: PlacementSnapMode::GravitySettle { sink_offset_m: 0.1 },
                half_extents: [0.5, 0.5, 0.5],
                yaw_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                groups: vec![],
            },
        );
        assert!((crate_sol.resolved_up[1] - 1.0).abs() < 1e-5);
        assert!((crate_sol.world_position[1] - 4.4).abs() < 1e-5);
    }

    #[test]
    fn smart_placement_socket_snap_and_undo_roundtrip() {
        let mut scene = IrScene::new("SocketRoundtrip");
        let initial = scene.clone();

        let sol = compute_smart_diegetic_placement(
            &scene,
            &PlacementRequest {
                name: "TurretBarrel".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                hit: SurfaceHitSample::new([1.0, 2.0, 3.0], WORLD_UP, None),
                snap_mode: PlacementSnapMode::SocketSnap {
                    socket_offset: [0.0, 0.75, 1.25],
                },
                half_extents: [0.2, 0.2, 0.8],
                yaw_radians: 0.0,
                scale: [1.0, 1.0, 1.0],
                groups: vec!["weapons".into()],
            },
        );
        assert_eq!(sol.world_position, [1.0, 2.75, 4.25]);

        let batch = McpBubbleTransactionBatch::from_commands(
            "AttachBarrel",
            sol.commands,
            "Snapped turret barrel to socket",
        );
        batch.apply_all(&mut scene).unwrap();
        assert_eq!(scene.nodes.len(), 1);
        batch.undo_all(&mut scene).unwrap();
        assert_eq!(scene, initial);
    }

    #[test]
    fn poisson_disk_scatter_enforces_minimum_distance_and_slope_filter() {
        let mut scene = IrScene::new("ForestScatter");
        let initial = scene.clone();

        let config = PoissonScatterConfig {
            base_name: "AlpinePine".into(),
            class_name: "MeshInstance3D".into(),
            parent: None,
            instance_scene: Some("res://props/pine.fscn".into()),
            center: SurfaceHitSample::new([0.0, 0.0, 0.0], WORLD_UP, None),
            radius_m: 12.0,
            min_distance_m: 2.5,
            max_instances: 24,
            max_slope_degrees: 30.0,
            snap_mode: PlacementSnapMode::UpBiasedNormal { up_bias: 0.9 },
            half_extents: [0.4, 2.0, 0.4],
            scale_range: [0.9, 1.2],
            groups: vec!["foliage".into()],
            seed: 42,
        };

        // Half-plane x > 4.0 has an unplantable 55-degree cliff; x <= 4.0 is flat ground.
        let sampler = |wx: f32, wz: f32| {
            let normal = if wx > 4.0 {
                let rad = 55.0_f32.to_radians();
                [rad.sin(), rad.cos(), 0.0]
            } else {
                WORLD_UP
            };
            Some(SurfaceHitSample::new([wx, 0.0, wz], normal, None))
        };

        let (solutions, batch) = scatter_props_poisson_disk(&scene, &config, sampler).unwrap();
        assert!(solutions.len() >= 8, "expected >= 8 trees, got {}", solutions.len());

        // Every placed instance must obey max_slope_degrees and min_distance_m pairwise.
        for (i, a) in solutions.iter().enumerate() {
            assert!(
                a.world_position[0] <= 4.5,
                "cliff region x > 4.0 must be filtered out"
            );
            for b in solutions.iter().skip(i + 1) {
                let dx = a.world_position[0] - b.world_position[0];
                let dz = a.world_position[2] - b.world_position[2];
                let dist = (dx * dx + dz * dz).sqrt();
                assert!(
                    dist >= config.min_distance_m - 1e-3,
                    "Poisson spacing violated: {dist} < {}",
                    config.min_distance_m
                );
            }
        }

        // Deterministic replay check.
        let (solutions_repeat, _) = scatter_props_poisson_disk(&scene, &config, sampler).unwrap();
        assert_eq!(solutions, solutions_repeat);

        batch.apply_all(&mut scene).unwrap();
        assert_eq!(scene.nodes.len(), solutions.len());
        batch.undo_all(&mut scene).unwrap();
        assert_eq!(scene, initial);
    }

    #[test]
    fn poisson_disk_scatter_rejects_invalid_spacing() {
        let scene = IrScene::new("BadPoisson");
        let config = PoissonScatterConfig {
            base_name: "Rock".into(),
            class_name: "MeshInstance3D".into(),
            parent: None,
            instance_scene: None,
            center: SurfaceHitSample::new([0.0, 0.0, 0.0], WORLD_UP, None),
            radius_m: 5.0,
            min_distance_m: 0.0,
            max_instances: 5,
            max_slope_degrees: 45.0,
            snap_mode: PlacementSnapMode::SurfaceNormal,
            half_extents: [0.5, 0.5, 0.5],
            scale_range: [1.0, 1.0],
            groups: vec![],
            seed: 1,
        };
        let err = scatter_props_poisson_disk(&scene, &config, |_, _| None).unwrap_err();
        assert!(matches!(err, DiegeticDirectorError::InvalidParameter(_)));
    }

    #[test]
    fn pilot_actor_session_enter_aim_commit_and_undo_restores_exact_scene() {
        let (mut scene, light_id, _, _) = sample_scene_with_light_and_layers();
        let initial = scene.clone();

        let original_cam = CameraBookmark {
            position: [12.0, 8.0, 15.0],
            rotation_quat: [0.1, 0.2, 0.0, 0.97],
            fov_degrees: 70.0,
        };

        let mut pilot = PilotActorSession::enter(&scene, light_id, original_cam.clone()).unwrap();
        assert!(pilot.is_active);
        assert_eq!(pilot.initial_actor_position, [2.0, 5.0, -3.0]);

        let half = std::f32::consts::FRAC_1_SQRT_2;
        pilot.aim_look([4.5, 6.0, -1.0], [0.0, half, 0.0, half]);
        let (batch, restored_cam) = pilot.commit_and_exit(&scene).unwrap();
        assert!(!pilot.is_active);
        assert_eq!(restored_cam, original_cam);

        batch.apply_all(&mut scene).unwrap();
        assert_eq!(
            scene.nodes[&light_id].properties.get("position"),
            Some(&IrValue::Vec3([4.5, 6.0, -1.0]))
        );

        batch.undo_all(&mut scene).unwrap();
        assert_eq!(scene, initial);
    }

    #[test]
    fn pilot_actor_cancel_ejects_cleanly_with_zero_scene_mutation() {
        let (scene, light_id, _, _) = sample_scene_with_light_and_layers();
        let cam = CameraBookmark {
            position: [0.0, 3.0, 9.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            fov_degrees: 65.0,
        };
        let mut pilot = PilotActorSession::enter(&scene, light_id, cam.clone()).unwrap();
        pilot.aim_look([99.0, 99.0, 99.0], [0.0, 1.0, 0.0, 0.0]);
        let restored = pilot.cancel_and_eject();
        assert!(!pilot.is_active);
        assert_eq!(restored, cam);
        assert_eq!(pilot.current_aim_position, [2.0, 5.0, -3.0]);
    }

    #[test]
    fn data_layer_switcher_toggles_variants_non_destructively() {
        let (mut scene, _, day_prop, noir_lamp) = sample_scene_with_light_and_layers();
        let initial = scene.clone();

        let mut layers = WorldDataLayerSet::new();
        let batch = layers.switch_exclusive_variant(
            &scene,
            &WorldDataLayerVariant::NoirRainNight,
            &[
                WorldDataLayerVariant::Daylight,
                WorldDataLayerVariant::NoirRainNight,
            ],
        );

        assert!(!layers.is_visible(&WorldDataLayerVariant::Daylight));
        assert!(layers.is_visible(&WorldDataLayerVariant::NoirRainNight));

        batch.apply_all(&mut scene).unwrap();
        assert_eq!(
            scene.nodes[&day_prop].properties.get("visible"),
            Some(&IrValue::Bool(false))
        );
        assert_eq!(
            scene.nodes[&noir_lamp].properties.get("visible"),
            Some(&IrValue::Bool(true))
        );

        batch.undo_all(&mut scene).unwrap();
        assert_eq!(scene, initial);

        // Also verify assigning a node to a DataLayer is invertible.
        let assign_cmd = WorldDataLayerSet::assign_node_to_layer(
            &scene,
            day_prop,
            &WorldDataLayerVariant::QuestAct2,
        )
        .unwrap();
        assign_cmd.apply(&mut scene).unwrap();
        assert!(
            scene.nodes[&day_prop]
                .groups
                .contains(&WorldDataLayerVariant::QuestAct2.group_tag())
        );
        assign_cmd.inverse().apply(&mut scene).unwrap();
        assert_eq!(scene, initial);
    }

    #[test]
    fn take_recorder_rdp_simplifies_collinear_frames_preserving_corners() {
        let mut recorder = DiegeticTakeRecorder::new("RooftopChase", 1);
        recorder.start_recording(None);

        // 11 collinear points along +X from (0,0,0) -> (10,0,0) with <2mm jitter.
        for i in 0..=10 {
            let jitter = if i % 2 == 0 { 0.001 } else { -0.001 };
            recorder.record_sample(LiveTakeSample {
                time_secs: i as f64 * 0.1,
                position: [i as f32, jitter, 0.0],
                rotation_quat: [0.0, 0.0, 0.0, 1.0],
            });
        }
        // Sharp 90-degree turn along +Z from (10,0,0) -> (10,0,10).
        for i in 1..=10 {
            let half = std::f32::consts::FRAC_1_SQRT_2;
            recorder.record_sample(LiveTakeSample {
                time_secs: (10 + i) as f64 * 0.1,
                position: [10.0, 0.0, i as f32],
                rotation_quat: [0.0, half, 0.0, half],
            });
        }

        let raw_count = recorder.stop_recording();
        assert_eq!(raw_count, 21);

        let compressed = DiegeticTakeRecorder::compress_rdp(&recorder.samples, 0.05);
        assert_eq!(compressed.len(), 3, "expected start, corner, and end keyframes");
        assert_eq!(compressed[0].position, [0.0, 0.001, 0.0]);
        assert_eq!(compressed[1].position, [10.0, 0.001, 0.0]);
        assert_eq!(compressed[2].position, [10.0, 0.0, 10.0]);
    }

    #[test]
    fn take_recorder_bakes_animation_player_into_ir_scene_and_undoes() {
        let (mut scene, light_id, _, _) = sample_scene_with_light_and_layers();
        let initial = scene.clone();

        let mut recorder = DiegeticTakeRecorder::new("SpotSweep", 3);
        recorder.start_recording(Some(light_id));
        recorder.record_sample(LiveTakeSample {
            time_secs: 0.0,
            position: [0.0, 5.0, 0.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
        });
        recorder.record_sample(LiveTakeSample {
            time_secs: 0.5,
            position: [2.0, 5.0, 0.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
        });
        recorder.record_sample(LiveTakeSample {
            time_secs: 1.0,
            position: [4.0, 5.0, 0.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
        });
        recorder.stop_recording();

        let batch = recorder
            .bake_to_scene(&scene, "SpotSweepTake3", 0.02)
            .unwrap();
        batch.apply_all(&mut scene).unwrap();

        let anim_node = scene
            .nodes
            .values()
            .find(|n| n.class_name == "AnimationPlayer")
            .expect("AnimationPlayer node must exist");
        assert_eq!(
            anim_node.properties.get("raw_sample_count"),
            Some(&IrValue::I64(3))
        );
        assert_eq!(
            anim_node.properties.get("compressed_keyframe_count"),
            Some(&IrValue::I64(2))
        );

        batch.undo_all(&mut scene).unwrap();
        assert_eq!(scene, initial);
    }

    #[test]
    fn inside_out_mcp_restyle_atmosphere_creates_and_updates_invertibly() {
        let mut scene = IrScene::new("AtmosphereScene");
        let initial_empty = scene.clone();

        let noir_intent = InsideOutBubbleIntent::RestyleAtmosphere {
            preset_name: "NoirRain".into(),
            sun_pitch_degrees: -18.0,
            sun_yaw_degrees: 130.0,
            sun_color: [0.55, 0.72, 1.0, 1.0],
            sun_energy: 0.65,
            fog_density: 0.045,
            sky_horizon_color: [0.12, 0.16, 0.25, 1.0],
            exposure: -0.4,
        };

        let batch1 = plan_inside_out_mcp_intent(&scene, &noir_intent).unwrap();
        batch1.apply_all(&mut scene).unwrap();
        assert!(scene.nodes.values().any(|n| n.class_name == "DirectionalLight3D"));
        assert!(scene.nodes.values().any(|n| n.class_name == "WorldEnvironment"));
        assert_eq!(scene.feel_overrides.get("atmosphere_exposure"), Some(&-0.4));

        // Second atmosphere pass updates existing nodes cleanly and undoes back to NoirRain!
        let after_noir = scene.clone();
        let sunset_intent = InsideOutBubbleIntent::RestyleAtmosphere {
            preset_name: "GoldenSunset".into(),
            sun_pitch_degrees: -6.0,
            sun_yaw_degrees: -45.0,
            sun_color: [1.0, 0.62, 0.3, 1.0],
            sun_energy: 2.2,
            fog_density: 0.012,
            sky_horizon_color: [0.95, 0.55, 0.28, 1.0],
            exposure: 0.15,
        };
        let batch2 = plan_inside_out_mcp_intent(&scene, &sunset_intent).unwrap();
        batch2.apply_all(&mut scene).unwrap();
        assert_eq!(scene.feel_overrides.get("atmosphere_exposure"), Some(&0.15));
        batch2.undo_all(&mut scene).unwrap();
        assert_eq!(scene, after_noir);

        batch1.undo_all(&mut scene).unwrap();
        assert_eq!(scene, initial_empty);
    }

    #[test]
    fn inside_out_mcp_spawn_encounter_wires_signals_and_computes_blast_radius() {
        let mut scene = IrScene::new("EncounterArena");
        let initial = scene.clone();

        let intent = InsideOutBubbleIntent::SpawnEncounter {
            center: SurfaceHitSample::new([0.0, 0.0, 0.0], WORLD_UP, None),
            squad_name: "DockAmbush".into(),
            enemy_count: 4,
            formation_radius_m: 5.0,
            trigger_radius_m: 14.0,
            archetype_class: "CharacterBody3D".into(),
        };

        let batch = plan_inside_out_mcp_intent(&scene, &intent).unwrap();
        // 1 Area3D + 1 CollisionShape3D + 4 enemies = 6 nodes in blast radius.
        assert_eq!(batch.blast_radius_node_ids.len(), 6);

        batch.apply_all(&mut scene).unwrap();
        assert_eq!(scene.nodes.len(), 6);
        assert_eq!(scene.connections.len(), 4);
        assert!(
            scene
                .connections
                .iter()
                .all(|c| c.signal_name == "body_entered")
        );

        batch.undo_all(&mut scene).unwrap();
        assert_eq!(scene, initial);
    }

    #[test]
    fn inside_out_mcp_all_remaining_intents_apply_and_undo_bit_exact() {
        let (mut scene, light_id, _, _) = sample_scene_with_light_and_layers();
        scene.feel_overrides.insert("camera_lag".into(), 0.12);
        let initial = scene.clone();

        let intents = vec![
            InsideOutBubbleIntent::ScatterProps {
                center: SurfaceHitSample::new([0.0, 0.0, 0.0], WORLD_UP, None),
                radius_m: 8.0,
                min_distance_m: 2.0,
                max_count: 6,
                max_slope_degrees: 45.0,
                up_bias: 0.75,
                prop_name: "Bollard".into(),
                prop_class: "MeshInstance3D".into(),
                instance_scene: None,
                seed: 7,
            },
            InsideOutBubbleIntent::CarveSplinePath {
                path_name: "PlazaGrindRail".into(),
                control_points: vec![[0.0, 0.4, 0.0], [4.0, 0.6, 1.0], [8.0, 0.4, 0.0]],
                width_m: 0.25,
                closed: false,
                rail_grindable: true,
            },
            InsideOutBubbleIntent::TuneGameFeel {
                label: "SnappySkate".into(),
                feel_knobs: vec![
                    ("camera_lag".into(), 0.04),
                    ("ollie_pop_impulse".into(), 7.2),
                ],
            },
            InsideOutBubbleIntent::CaptureGameplayTake {
                slate_name: "Flythrough".into(),
                take_number: 2,
                target_node: Some(light_id),
                samples: vec![
                    LiveTakeSample {
                        time_secs: 0.0,
                        position: [0.0, 2.0, 0.0],
                        rotation_quat: [0.0, 0.0, 0.0, 1.0],
                    },
                    LiveTakeSample {
                        time_secs: 1.0,
                        position: [5.0, 3.0, 0.0],
                        rotation_quat: [0.0, 0.0, 0.0, 1.0],
                    },
                ],
                rdp_epsilon_m: 0.01,
            },
            InsideOutBubbleIntent::ToggleDataLayer {
                active_layer: WorldDataLayerVariant::NoirRainNight,
                all_layers: vec![
                    WorldDataLayerVariant::Daylight,
                    WorldDataLayerVariant::NoirRainNight,
                ],
            },
        ];

        for intent in intents {
            let before = scene.clone();
            let batch = plan_inside_out_mcp_intent(&scene, &intent).unwrap();
            batch.apply_all(&mut scene).unwrap();
            assert_ne!(scene, before, "intent {intent:?} should mutate scene");
            batch.undo_all(&mut scene).unwrap();
            assert_eq!(scene, before, "undo for intent {intent:?} must be bit-exact");
        }

        assert_eq!(scene, initial);
    }
}
