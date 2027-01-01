// SPDX-License-Identifier: GPL-3.0-only
//! Diegetic Liquid-Glass Studio Recommender & Inside-Out AI MCP Director (`foreplay-atlas`).
//!
//! Eliminates traditional 1,400+ menu chrome by surfacing at most `max_visible_pills` (default 5)
//! contextual tools matched to what the creator aims at in the live 3D world, paired with
//! smart surface-normal/up-biased placement, Poisson-disk brush scatter, Pilot-Any-Actor
//! camera bookmarking, non-destructive `DataLayer` world-variant switching, RDP-compressed
//! `TakeRecorder` live gameplay capture, and atomic 1-click-undoable AI MCP transactions over
//! `foreplay_ir::{EditorCommand, IrNode, IrScene, IrValue, NodeId}`.

use crate::cop_bridge::{
    CopBlendMode, CopCableKind, CopMerkleHash, CopNodeId, CopNodeKind, MixBlendConfig,
    PolyCopCache, PolyCopGpu, PolyCopGraph, SlopeBlurConfig, WorleyCellConfig, validate_wgsl_naga,
};
use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{
    LangSplatV2Dict, PhysTalkCommand, ResponseCardId, ResponseEnv, ResponsePalette,
    SemanticSparseCode12, WorldField,
};
use foreplay_core::tops::{TopAttrValue, TopCookStats, TopNodeKind, TopScheduler};
use foreplay_ir::{EditorCommand, IrError, IrNode, IrScene, IrValue, NodeId, SignalConnection};
use foreplay_polyamour::geo_detail::{AttrDomain, GeoDetail, SpreadsheetSlice, SpreadsheetTable};
use foreplay_polyamour::sop_dag::{
    FhdaAsset, FhdaParamDef, FhdaParamType, FhdaParamValue, MerkleHash as SopMerkleHash, SopCache,
    SopDag, SopNodeId, SopOp, SopPrimitiveKind,
};
use foreplay_polyamour::wrangle_vm::{CompiledWrangle, WrangleEvalContext, WrangleIr};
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
    FoliageOrArbor,
    ProceduralSopGraph,
    CopTextureGraph,
    CausalFieldVolume,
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
        // --- Arbor Foliage, Stand Ecology & Root Sculpting ---
        catalog_entry(
            "arbor_grow_graft",
            "Grow/Graft",
            "Arbor",
            PrimaryPill,
            "G",
            "Grow new branching limbs or graft botanical DNA modules directly onto selected stands.",
            &[FoliageOrArbor],
            &[TerrainSlope, EmptyGround],
            98,
        ),
        catalog_entry(
            "arbor_shyness_prune",
            "Shyness Prune",
            "Arbor",
            PrimaryPill,
            "P",
            "Solve crown shyness canopy gaps and prune competing shade branches cleanly.",
            &[FoliageOrArbor],
            &[TerrainSlope],
            96,
        ),
        catalog_entry(
            "arbor_sculpt_roots",
            "Sculpt Roots (poly://)",
            "Arbor",
            PrimaryPill,
            "R",
            "Deform buttress roots and surface flares via parametric poly:// spline curves.",
            &[FoliageOrArbor],
            &[TerrainSlope],
            94,
        ),
        catalog_entry(
            "arbor_paint_wind_moisture",
            "Paint Wind/Moisture",
            "Arbor",
            PrimaryPill,
            "W",
            "Brush Niagara LBM wind corridors and soil moisture gradients across forest sectors.",
            &[FoliageOrArbor],
            &[TerrainSlope, WaterBody],
            92,
        ),
        catalog_entry(
            "arbor_genesis_epoch",
            "Genesis Epoch",
            "Arbor",
            PrimaryPill,
            "T",
            "Scrub stand succession across decades and pin disturbance/old-growth epochs.",
            &[FoliageOrArbor],
            &[EmptyGround],
            90,
        ),
        catalog_entry(
            "arbor_photo_to_dna",
            "Photo to DNA",
            "Arbor",
            SecondaryDrawer,
            "Shift+D",
            "Extract botanical species genome from photo/viewport via SAM 2.1 + Depth Anything 3.",
            &[],
            &[FoliageOrArbor, EmptyGround],
            78,
        ),
        catalog_entry(
            "arbor_lbm_turbulence_probe",
            "LBM Wind Probe",
            "Arbor",
            ExpertInspector,
            "Alt+W",
            "Inspect VectorVM curl turbulence registers and 3D Lattice-Boltzmann wind grid cells.",
            &[],
            &[FoliageOrArbor, LightOrSky],
            66,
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
            &[FoliageOrArbor],
            84,
        ),
        // --- MandalaEffect Procedural SOP, WrangleVM & .fhda Authoring ---
        catalog_entry(
            "sop_graph_patch",
            "SOP Patch",
            "Procedural",
            PrimaryPill,
            "Tab",
            "Add, wire, bypass, or parameterize SopDag nodes with 256-bit Merkle cache & spreadsheet slice.",
            &[ProceduralSopGraph],
            &[DestructibleProp, TerrainSlope],
            97,
        ),
        catalog_entry(
            "wrangle_compile_run",
            "Wrangle VM",
            "Procedural",
            PrimaryPill,
            "W",
            "Compile VEX-style wrangle through EGraph M-003, validate WGSL with naga, and inspect IR diff.",
            &[ProceduralSopGraph],
            &[DestructibleProp],
            95,
        ),
        catalog_entry(
            "fhda_instantiate_tune",
            "FHDA Params",
            "Procedural",
            PrimaryPill,
            "H",
            "Instantiate or tune typed Proc3D-style .fhda asset schemas with instant undo.",
            &[ProceduralSopGraph],
            &[EmptyGround, TerrainSlope],
            93,
        ),
        catalog_entry(
            "fhda_invert_target",
            "Invert Target",
            "Procedural",
            PrimaryPill,
            "I",
            "Schedule TopScheduler parameter wedges to invert .fhda inputs from a target geometry spec.",
            &[ProceduralSopGraph],
            &[CameraOrCutscene],
            91,
        ),
        catalog_entry(
            "sop_spreadsheet_slice",
            "Geo Spreadsheet",
            "Diagnostics",
            PrimaryPill,
            "S",
            "Inspect live Point/Vertex/Primitive/Detail attribute columns and group masks.",
            &[ProceduralSopGraph],
            &[DestructibleProp],
            89,
        ),
        // --- PolyCopGpu Texture, Mask & Process-Trace Grounding ---
        catalog_entry(
            "cop_graph_patch",
            "COP Cable Edit",
            "Materials",
            PrimaryPill,
            "C",
            "Edit live PolyCopGpu mask, material, and heightfield cables with typed pin safety.",
            &[CopTextureGraph],
            &[TerrainSlope, WaterBody],
            97,
        ),
        catalog_entry(
            "cop_slapcomp_preview",
            "SlapComp AOV",
            "Materials",
            PrimaryPill,
            "V",
            "Composite live VisBuffer depth/normal/object_id AOVs directly inside the COP material graph.",
            &[CopTextureGraph],
            &[LightOrSky],
            94,
        ),
        catalog_entry(
            "cop_wgsl_validate",
            "Naga WGSL Check",
            "Materials",
            PrimaryPill,
            "N",
            "Validate custom COP/Wrangle WGSL compute kernels via naga at edit time.",
            &[CopTextureGraph],
            &[ProceduralSopGraph],
            92,
        ),
        catalog_entry(
            "process_trace_recipe",
            "Apprentice Recipe",
            "Assistant",
            PrimaryPill,
            "R",
            "Retrieve a grounded multi-step Material Apprentice / BlenderAlchemy procedural recipe.",
            &[CopTextureGraph, ProceduralSopGraph],
            &[TerrainSlope, WaterBody],
            90,
        ),
        catalog_entry(
            "visual_critique_loop",
            "VLM Critique Loop",
            "Assistant",
            PrimaryPill,
            "K",
            "Run VLM render + spreadsheet verification loop and auto-commit or rollback cleanly.",
            &[CopTextureGraph, CausalFieldVolume],
            &[LightOrSky],
            88,
        ),
        // --- CausalField PhysTalk Verbs & LangSplat V2 Open-Vocab Queries ---
        catalog_entry(
            "phystalk_heat_ignite",
            "Heat / Ignite",
            "CausalField",
            PrimaryPill,
            "F",
            "Apply bounded InjectHeat or IgniteStimulus causal verbs onto WorldField cells.",
            &[CausalFieldVolume],
            &[DestructibleProp],
            97,
        ),
        catalog_entry(
            "phystalk_moisture_rain",
            "Inject Moisture",
            "CausalField",
            PrimaryPill,
            "M",
            "Inject bounded moisture & standing water depth into WorldField hydrology.",
            &[CausalFieldVolume],
            &[WaterBody, TerrainSlope],
            95,
        ),
        catalog_entry(
            "phystalk_carve_impulse",
            "Carve / Impulse",
            "CausalField",
            PrimaryPill,
            "T",
            "Apply bounded CarveTrench or ApplyImpulse verbs to deform soil rutting and flow.",
            &[CausalFieldVolume],
            &[TerrainSlope],
            93,
        ),
        catalog_entry(
            "phystalk_response_card",
            "Paint Card",
            "CausalField",
            PrimaryPill,
            "P",
            "Assign curated constitutive ResponseCardGpu128 profiles across world-space radii.",
            &[CausalFieldVolume],
            &[EmptyGround],
            91,
        ),
        catalog_entry(
            "langsplat_spatial_query",
            "LangSplat Query",
            "CausalField",
            PrimaryPill,
            "Q",
            "Resolve open-vocab spatial queries ('dry pine needles downwind of campfire') via 256-atom K=4 codes.",
            &[CausalFieldVolume],
            &[EmptyGround, TerrainSlope],
            90,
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
        rdp_mark_iterative(samples, 0, samples.len() - 1, eps, &mut keep);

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
                m.insert(
                    "rotation".into(),
                    IrValue::Quat(normalize_quat(s.rotation_quat)),
                );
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

fn rdp_mark_iterative(
    samples: &[LiveTakeSample],
    start: usize,
    end: usize,
    epsilon: f32,
    keep: &mut [bool],
) {
    // Explicit stack prevents stack overflow on degenerate monotone trajectories.
    let mut stack = vec![(start, end)];
    while let Some((seg_start, seg_end)) = stack.pop() {
        if seg_end <= seg_start + 1 {
            continue;
        }

        let a = samples[seg_start].position;
        let b = samples[seg_end].position;
        let mut max_dist = -1.0_f32;
        let mut max_idx = seg_start;

        for (idx, sample) in samples.iter().enumerate().take(seg_end).skip(seg_start + 1) {
            let d = point_to_segment_distance_3d(sample.position, a, b);
            if d > max_dist {
                max_dist = d;
                max_idx = idx;
            }
        }

        if max_dist > epsilon && max_idx > seg_start && max_idx < seg_end {
            keep[max_idx] = true;
            stack.push((max_idx, seg_end));
            stack.push((seg_start, max_idx));
        }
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

/// Reference to either an existing node in a `SopDag` or one added earlier in the same patch.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum SopPatchNodeRef {
    Existing(SopNodeId),
    Added(String),
}

/// Atomic procedural graph edit operation for `InsideOutBubbleIntent::SopGraphPatch`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum SopPatchAction {
    AddNode {
        temp_key: String,
        name: String,
        op: SopOp,
    },
    Connect {
        from_node: SopPatchNodeRef,
        from_port: usize,
        to_node: SopPatchNodeRef,
        to_port: usize,
    },
    SetFlags {
        target: SopPatchNodeRef,
        display: Option<bool>,
        template: Option<bool>,
        bypass: Option<bool>,
        lock: Option<bool>,
    },
    UpdateOp {
        target: SopPatchNodeRef,
        new_op: SopOp,
    },
    RemoveNode {
        target: SopPatchNodeRef,
    },
}

/// Reference to either an existing node in a `PolyCopGraph` or one added earlier in the patch.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum CopPatchNodeRef {
    Existing(CopNodeId),
    Added(String),
}

/// Atomic live cable/operator edit for `InsideOutBubbleIntent::CopGraphPatch`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum CopPatchAction {
    AddNode {
        temp_key: String,
        name: String,
        kind: CopNodeKind,
    },
    SetNodeKind {
        target: CopPatchNodeRef,
        kind: CopNodeKind,
    },
    Connect {
        from: CopPatchNodeRef,
        to: CopPatchNodeRef,
        port: usize,
    },
    RemoveNode {
        target: CopPatchNodeRef,
    },
}

/// Mode for `InsideOutBubbleIntent::FhdaInstantiateOrTune`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum FhdaOperationMode {
    Instantiate,
    Tune,
}

/// Target geometry/material specification inverted via `TopScheduler` wedges.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct InverseTargetSpec {
    pub target_point_count: Option<usize>,
    pub target_prim_count: Option<usize>,
    pub target_bounds_size: Option<[f32; 3]>,
    pub target_material_hint: Option<String>,
    pub wedge_param_key: String,
    pub candidate_values: Vec<FhdaParamValue>,
}

/// Open-vocabulary `LangSplat V2` spatial query with optional downwind directional cone filter.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SemanticSpatialQuery {
    pub query_text: String,
    pub downwind_of: Option<[f32; 3]>,
    pub wind_dir_xz: [f32; 2],
    pub max_distance_m: f32,
    pub top_k: usize,
}

/// World-space 3D Gaussian / cluster entry indexed by `LangSplat V2` `K=4` sparse code.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SemanticSplatCluster {
    pub cluster_id: u32,
    pub position: [f32; 3],
    pub code: SemanticSparseCode12,
    pub card_id: ResponseCardId,
    pub label: String,
}

/// Ranked spatial target resolved by `LangSplat V2` open-vocabulary matching.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ResolvedCausalTarget {
    pub cluster_id: u32,
    pub position: [f32; 3],
    pub score: f32,
    pub card_id: ResponseCardId,
    pub label: String,
}

/// Parameter delta emitted by `foreplay/wrangle_compile_and_run`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct WrangleParamDiff {
    pub key: String,
    pub old_value: Option<f32>,
    pub new_value: f32,
    pub delta: f32,
}

/// Summary of `wgpu::naga` WGSL parse + validation pass on compiled `WrangleVM` shaders.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct WrangleWgslValidation {
    pub valid: bool,
    pub entry_point: String,
    pub function_count: usize,
    pub global_variable_count: usize,
}

/// Structured natural-language intent parsed from the Inside-Out AI MCP Bubble.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[allow(clippy::large_enum_variant)]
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
    /// `foreplay/sop_graph_patch`: add/rewire/parameterize `SopDag` nodes, toggle Display/Template/Bypass,
    /// and inspect `SpreadsheetSlice` + 256-bit `MerkleHash` cache hit ratio.
    SopGraphPatch {
        target_scene_node: Option<NodeId>,
        graph_name: String,
        initial_dag: Option<SopDag>,
        actions: Vec<SopPatchAction>,
        spreadsheet_slice: Option<SpreadsheetSlice>,
    },
    /// `foreplay/wrangle_compile_and_run`: parse + `EGraph` `M-003` simplify + compile `WrangleVM`
    /// + validate WGSL with `naga` (when enabled), emitting clean IR & parameter diff.
    WrangleCompileAndRun {
        target_scene_node: Option<NodeId>,
        wrangle_name: String,
        domain: AttrDomain,
        source_code: String,
        params: BTreeMap<String, f32>,
        previous_params: BTreeMap<String, f32>,
        time: f32,
        seed: i32,
        validate_wgsl_with_naga: bool,
        preview_geo: Option<GeoDetail>,
    },
    /// `foreplay/cop_graph_patch`: `PolyCopGpu` live mask/material/heightfield cable edits.
    CopGraphPatch {
        target_scene_node: Option<NodeId>,
        graph_name: String,
        width: u32,
        height: u32,
        initial_graph: Option<PolyCopGraph>,
        target_output_node: Option<CopPatchNodeRef>,
        actions: Vec<CopPatchAction>,
    },
    /// `foreplay/fhda_instantiate` / `foreplay/fhda_tune`: typed `Proc3D`-style parameter schemas.
    FhdaInstantiateOrTune {
        target_scene_node: Option<NodeId>,
        mode: FhdaOperationMode,
        asset: FhdaAsset,
        param_overrides: BTreeMap<String, FhdaParamValue>,
        world_position: Option<[f32; 3]>,
    },
    /// `foreplay/fhda_invert_from_target`: schedule `TopScheduler` wedges / inverse compiler target.
    FhdaInvertFromTarget {
        target_scene_node: Option<NodeId>,
        asset: FhdaAsset,
        target_spec: InverseTargetSpec,
        max_workers: usize,
    },
    /// Bounded `PhysTalkCommand` causal verbs over `WorldField` + optional `LangSplat V2` semantic query.
    PhysTalkCausalIntervention {
        target_scene_node: Option<NodeId>,
        label: String,
        semantic_query: Option<SemanticSpatialQuery>,
        commands: Vec<PhysTalkCommand>,
        step_after_apply_s: Option<f32>,
    },
}

impl InsideOutBubbleIntent {
    /// Returns the canonical MCP tool name for this bubble intent.
    #[must_use]
    pub const fn mcp_tool_name(&self) -> &'static str {
        match self {
            Self::ScatterProps { .. } => "foreplay/scatter_props",
            Self::RestyleAtmosphere { .. } => "foreplay/restyle_atmosphere",
            Self::SpawnEncounter { .. } => "foreplay/spawn_encounter",
            Self::CarveSplinePath { .. } => "foreplay/carve_spline_path",
            Self::TuneGameFeel { .. } => "foreplay/tune_game_feel",
            Self::CaptureGameplayTake { .. } => "foreplay/capture_gameplay_take",
            Self::ToggleDataLayer { .. } => "foreplay/toggle_data_layer",
            Self::SopGraphPatch { .. } => "foreplay/sop_graph_patch",
            Self::WrangleCompileAndRun { .. } => "foreplay/wrangle_compile_and_run",
            Self::CopGraphPatch { .. } => "foreplay/cop_graph_patch",
            Self::FhdaInstantiateOrTune {
                mode: FhdaOperationMode::Instantiate,
                ..
            } => "foreplay/fhda_instantiate",
            Self::FhdaInstantiateOrTune {
                mode: FhdaOperationMode::Tune,
                ..
            } => "foreplay/fhda_tune",
            Self::FhdaInvertFromTarget { .. } => "foreplay/fhda_invert_from_target",
            Self::PhysTalkCausalIntervention { .. } => "foreplay/phystalk_causal_intervention",
        }
    }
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
            recorder.bake_to_scene(
                scene,
                format!("{slate_name}_Take{take_number}"),
                *rdp_epsilon_m,
            )
        }
        InsideOutBubbleIntent::ToggleDataLayer {
            active_layer,
            all_layers,
        } => {
            let mut set = WorldDataLayerSet::new();
            Ok(set.switch_exclusive_variant(scene, active_layer, all_layers))
        }
        InsideOutBubbleIntent::SopGraphPatch {
            target_scene_node,
            graph_name,
            initial_dag,
            actions,
            spreadsheet_slice,
        } => {
            let mut cache = SopCache::new();
            let receipt = plan_and_exec_sop_graph_patch(
                scene,
                *target_scene_node,
                graph_name,
                initial_dag.as_ref(),
                actions,
                spreadsheet_slice.as_ref(),
                &mut cache,
            )?;
            Ok(receipt.batch)
        }
        InsideOutBubbleIntent::WrangleCompileAndRun {
            target_scene_node,
            wrangle_name,
            domain,
            source_code,
            params,
            previous_params,
            time,
            seed,
            validate_wgsl_with_naga,
            preview_geo,
        } => {
            let receipt = plan_and_exec_wrangle_compile_and_run(
                scene,
                *target_scene_node,
                wrangle_name,
                *domain,
                source_code,
                params,
                previous_params,
                *time,
                *seed,
                *validate_wgsl_with_naga,
                preview_geo.as_ref(),
            )?;
            Ok(receipt.batch)
        }
        InsideOutBubbleIntent::CopGraphPatch {
            target_scene_node,
            graph_name,
            width,
            height,
            initial_graph,
            target_output_node,
            actions,
        } => {
            let mut cache = PolyCopCache::new();
            let receipt = plan_and_exec_cop_graph_patch(
                scene,
                *target_scene_node,
                graph_name,
                *width,
                *height,
                initial_graph.as_ref(),
                target_output_node.as_ref(),
                actions,
                &mut cache,
            )?;
            Ok(receipt.batch)
        }
        InsideOutBubbleIntent::FhdaInstantiateOrTune {
            target_scene_node,
            mode,
            asset,
            param_overrides,
            world_position,
        } => {
            let mut cache = SopCache::new();
            let receipt = plan_and_exec_fhda_instantiate_or_tune(
                scene,
                *target_scene_node,
                *mode,
                asset,
                param_overrides,
                *world_position,
                &mut cache,
            )?;
            Ok(receipt.batch)
        }
        InsideOutBubbleIntent::FhdaInvertFromTarget {
            target_scene_node,
            asset,
            target_spec,
            max_workers,
        } => {
            let mut cache = SopCache::new();
            let receipt = plan_and_exec_fhda_invert_from_target(
                scene,
                *target_scene_node,
                asset,
                target_spec,
                *max_workers,
                &mut cache,
            )?;
            Ok(receipt.batch)
        }
        InsideOutBubbleIntent::PhysTalkCausalIntervention {
            target_scene_node,
            label,
            semantic_query,
            commands,
            step_after_apply_s,
        } => {
            let (dict, clusters) = build_default_causal_semantic_dict();
            let mut temp_field = WorldField::new(1.0);
            let receipt = plan_and_exec_phystalk_intervention(
                scene,
                &mut temp_field,
                &dict,
                &clusters,
                *target_scene_node,
                label,
                semantic_query.as_ref(),
                commands,
                *step_after_apply_s,
            )?;
            Ok(receipt.batch)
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
// 6. Glass-Box Procedural & Causal Planners (MandalaEffect + CausalField)
// -----------------------------------------------------------------------------

/// Receipt returned by Glass-Box procedural & causal transactions with full telemetry.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GlassBoxBubbleReceipt {
    pub mcp_tool_name: String,
    pub batch: McpBubbleTransactionBatch,
    pub sop_dag_snapshot: Option<SopDag>,
    pub sop_spreadsheet: Option<SpreadsheetTable>,
    pub sop_cache_hit_ratio: Option<f32>,
    pub sop_output_merkle_hash: Option<SopMerkleHash>,
    pub wrangle_ir: Option<WrangleIr>,
    pub wrangle_wgsl: Option<String>,
    pub wrangle_validation: Option<WrangleWgslValidation>,
    pub wrangle_param_diff: Vec<WrangleParamDiff>,
    pub cop_graph_snapshot: Option<PolyCopGraph>,
    pub cop_output_kind: Option<CopCableKind>,
    pub cop_merkle_hash: Option<CopMerkleHash>,
    pub cop_cache_hit_ratio: Option<f32>,
    pub fhda_cooked_points: Option<usize>,
    pub fhda_cooked_prims: Option<usize>,
    pub fhda_output_hash: Option<SopMerkleHash>,
    pub top_cook_stats: Option<TopCookStats>,
    pub inverted_best_param: Option<(String, FhdaParamValue)>,
    pub resolved_causal_targets: Vec<ResolvedCausalTarget>,
    pub world_field_digest_before: Option<u64>,
    pub world_field_digest_after: Option<u64>,
}

impl GlassBoxBubbleReceipt {
    fn new(mcp_tool_name: impl Into<String>, batch: McpBubbleTransactionBatch) -> Self {
        Self {
            mcp_tool_name: mcp_tool_name.into(),
            batch,
            sop_dag_snapshot: None,
            sop_spreadsheet: None,
            sop_cache_hit_ratio: None,
            sop_output_merkle_hash: None,
            wrangle_ir: None,
            wrangle_wgsl: None,
            wrangle_validation: None,
            wrangle_param_diff: Vec::new(),
            cop_graph_snapshot: None,
            cop_output_kind: None,
            cop_merkle_hash: None,
            cop_cache_hit_ratio: None,
            fhda_cooked_points: None,
            fhda_cooked_prims: None,
            fhda_output_hash: None,
            top_cook_stats: None,
            inverted_best_param: None,
            resolved_causal_targets: Vec::new(),
            world_field_digest_before: None,
            world_field_digest_after: None,
        }
    }
}

/// Validates a compiled `WrangleVM` WGSL shader using `foreplay_terrain::gpu_pool::validate_wgsl_naga`.
pub fn validate_wrangle_wgsl_naga(
    wgsl: &str,
) -> Result<WrangleWgslValidation, DiegeticDirectorError> {
    let summary = validate_wgsl_naga("wrangle_vm", wgsl)
        .map_err(|err| DiegeticDirectorError::InvalidParameter(err.to_string()))?;
    let entry_point = summary
        .entry_points
        .first()
        .cloned()
        .unwrap_or_else(|| "cs_wrangle".into());
    let function_count = wgsl.matches("fn ").count().max(1);
    let global_variable_count = wgsl.matches("@group(").count();

    Ok(WrangleWgslValidation {
        valid: true,
        entry_point,
        function_count,
        global_variable_count,
    })
}

fn ensure_or_update_procedural_node(
    scene: &IrScene,
    target_scene_node: Option<NodeId>,
    default_name: &str,
    class_name: &str,
    group_tag: &str,
    props: Vec<(String, IrValue)>,
) -> Result<(NodeId, Vec<EditorCommand>), DiegeticDirectorError> {
    let mut commands = Vec::new();
    let node_id = match target_scene_node {
        Some(existing_id) => {
            if !scene.nodes.contains_key(&existing_id) {
                return Err(DiegeticDirectorError::NodeNotFound(existing_id));
            }
            existing_id
        }
        None => {
            let new_id = allocate_next_node_id(scene, &BTreeSet::new());
            commands.push(EditorCommand::InsertNode {
                node: IrNode {
                    id: new_id,
                    name: default_name.into(),
                    class_name: class_name.into(),
                    parent: None,
                    instance_scene: None,
                    properties: BTreeMap::new(),
                    groups: vec![group_tag.into()],
                },
            });
            new_id
        }
    };

    let existing_node = scene.nodes.get(&node_id);
    for (key, new_val) in props {
        let old_value = existing_node.and_then(|n| n.properties.get(&key)).cloned();
        commands.push(EditorCommand::SetProperty {
            node_id,
            key,
            old_value,
            new_value: Some(new_val),
        });
    }

    Ok((node_id, commands))
}

fn resolve_sop_ref(
    ref_spec: &SopPatchNodeRef,
    added: &BTreeMap<String, SopNodeId>,
) -> Result<SopNodeId, DiegeticDirectorError> {
    match ref_spec {
        SopPatchNodeRef::Existing(id) => Ok(*id),
        SopPatchNodeRef::Added(key) => added.get(key).copied().ok_or_else(|| {
            DiegeticDirectorError::InvalidParameter(format!(
                "unknown added SOP node reference '{key}'"
            ))
        }),
    }
}

fn resolve_cop_ref(
    ref_spec: &CopPatchNodeRef,
    added: &BTreeMap<String, CopNodeId>,
) -> Result<CopNodeId, DiegeticDirectorError> {
    match ref_spec {
        CopPatchNodeRef::Existing(id) => Ok(*id),
        CopPatchNodeRef::Added(key) => added.get(key).copied().ok_or_else(|| {
            DiegeticDirectorError::InvalidParameter(format!(
                "unknown added COP node reference '{key}'"
            ))
        }),
    }
}

fn plan_and_exec_sop_graph_patch(
    scene: &IrScene,
    target_scene_node: Option<NodeId>,
    graph_name: &str,
    initial_dag: Option<&SopDag>,
    actions: &[SopPatchAction],
    spreadsheet_slice: Option<&SpreadsheetSlice>,
    cache: &mut SopCache,
) -> Result<GlassBoxBubbleReceipt, DiegeticDirectorError> {
    if actions.is_empty() && initial_dag.is_none() {
        return Err(DiegeticDirectorError::InvalidParameter(
            "SopGraphPatch requires at least one action or initial_dag".into(),
        ));
    }

    let mut dag = initial_dag.cloned().unwrap_or_default();
    let mut added: BTreeMap<String, SopNodeId> = BTreeMap::new();
    let mut last_touched: Option<SopNodeId> = None;

    for action in actions {
        match action {
            SopPatchAction::AddNode { temp_key, name, op } => {
                let sid = dag.add_node(name, op.clone());
                added.insert(temp_key.clone(), sid);
                last_touched = Some(sid);
            }
            SopPatchAction::Connect {
                from_node,
                from_port,
                to_node,
                to_port,
            } => {
                let from_sid = resolve_sop_ref(from_node, &added)?;
                let to_sid = resolve_sop_ref(to_node, &added)?;
                dag.connect(from_sid, *from_port, to_sid, *to_port)
                    .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
                last_touched = Some(to_sid);
            }
            SopPatchAction::SetFlags {
                target,
                display,
                template,
                bypass,
                lock,
            } => {
                let sid = resolve_sop_ref(target, &added)?;
                if *display == Some(true) {
                    dag.set_display_node(sid)
                        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
                } else if *display == Some(false)
                    && let Some(node) = dag.get_node_mut(sid)
                {
                    node.flags.display = false;
                }
                if let Some(bypass_val) = bypass {
                    dag.set_bypass(sid, *bypass_val)
                        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
                }
                if let Some(lock_val) = lock {
                    dag.set_lock(sid, *lock_val, None)
                        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
                }
                if let Some(tpl_val) = template
                    && let Some(node) = dag.get_node_mut(sid)
                {
                    node.flags.template = *tpl_val;
                }
                last_touched = Some(sid);
            }
            SopPatchAction::UpdateOp { target, new_op } => {
                let sid = resolve_sop_ref(target, &added)?;
                let node = dag.get_node_mut(sid).ok_or_else(|| {
                    DiegeticDirectorError::InvalidParameter(format!("SOP node {sid:?} not found"))
                })?;
                node.op = new_op.clone();
                last_touched = Some(sid);
            }
            SopPatchAction::RemoveNode { target } => {
                let sid = resolve_sop_ref(target, &added)?;
                dag.remove_node(sid)
                    .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
            }
        }
    }

    if dag.display_node().is_none()
        && let Some(fallback_id) = last_touched
        && dag.get_node(fallback_id).is_some()
    {
        dag.set_display_node(fallback_id)
            .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
    }

    let ctx = WrangleEvalContext::default();
    let hits_before = cache.hits;
    let misses_before = cache.misses;
    let target_id = dag.display_node().ok_or_else(|| {
        DiegeticDirectorError::InvalidParameter("SOP DAG has no display node".into())
    })?;
    let (geo, cook_report) = dag
        .cook_node_with_report(target_id, cache, &[], &ctx)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;

    let delta_hits = (cache.hits - hits_before) as f32;
    let delta_misses = (cache.misses - misses_before) as f32;
    let hit_ratio = if delta_hits + delta_misses > 0.0 {
        delta_hits / (delta_hits + delta_misses)
    } else {
        0.0
    };

    let slice = spreadsheet_slice.cloned().unwrap_or(SpreadsheetSlice {
        domain: AttrDomain::Point,
        row_range: 0..16,
        columns: Vec::new(),
        group_filters: Vec::new(),
    });
    let table = geo.inspect_spreadsheet(&slice);
    let dag_json = serde_json::to_string(&dag)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
    let hash_hex = cook_report
        .output_hash
        .map(|h| {
            format!(
                "{:016x}{:016x}{:016x}{:016x}",
                h.0[0], h.0[1], h.0[2], h.0[3]
            )
        })
        .unwrap_or_default();

    let props = vec![
        (
            "mcp_tool".into(),
            IrValue::String("foreplay/sop_graph_patch".into()),
        ),
        ("sop_graph_name".into(), IrValue::String(graph_name.into())),
        ("sop_dag_json".into(), IrValue::String(dag_json)),
        ("sop_output_merkle_hash".into(), IrValue::String(hash_hex)),
        (
            "sop_cache_hit_ratio".into(),
            IrValue::F64(f64::from(hit_ratio)),
        ),
        (
            "sop_point_count".into(),
            IrValue::I64(geo.point_count as i64),
        ),
        ("sop_prim_count".into(), IrValue::I64(geo.prim_count as i64)),
        (
            "sop_spreadsheet_rows".into(),
            IrValue::I64(table.rows.len() as i64),
        ),
    ];

    let (_, commands) = ensure_or_update_procedural_node(
        scene,
        target_scene_node,
        graph_name,
        "SopProceduralMesh3D",
        "mandala_sop",
        props,
    )?;

    let batch = McpBubbleTransactionBatch::from_commands(
        format!("SopGraphPatch:{graph_name}"),
        commands,
        format!(
            "Patched SOP DAG '{graph_name}' ({} nodes, {} pts, {} prims, cache hit {:.0}%)",
            dag.node_count(),
            geo.point_count,
            geo.prim_count,
            hit_ratio * 100.0
        ),
    );

    let mut receipt = GlassBoxBubbleReceipt::new("foreplay/sop_graph_patch", batch);
    receipt.sop_dag_snapshot = Some(dag);
    receipt.sop_spreadsheet = Some(table);
    receipt.sop_cache_hit_ratio = Some(hit_ratio);
    receipt.sop_output_merkle_hash = cook_report.output_hash;
    Ok(receipt)
}

#[allow(clippy::too_many_arguments)]
fn plan_and_exec_wrangle_compile_and_run(
    scene: &IrScene,
    target_scene_node: Option<NodeId>,
    wrangle_name: &str,
    domain: AttrDomain,
    source_code: &str,
    params: &BTreeMap<String, f32>,
    previous_params: &BTreeMap<String, f32>,
    time: f32,
    seed: i32,
    validate_wgsl_with_naga: bool,
    preview_geo: Option<&GeoDetail>,
) -> Result<GlassBoxBubbleReceipt, DiegeticDirectorError> {
    if source_code.trim().is_empty() {
        return Err(DiegeticDirectorError::InvalidParameter(
            "wrangle source_code cannot be empty".into(),
        ));
    }

    let compiled = CompiledWrangle::compile(source_code, domain)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
    let wgsl = compiled.to_wgsl();
    let validation = if validate_wgsl_with_naga {
        Some(validate_wrangle_wgsl_naga(&wgsl)?)
    } else {
        None
    };

    let mut geo = match preview_geo {
        Some(g) => g.clone(),
        None => {
            let mut tmp = SopDag::new();
            let c = tmp.add_node(
                "preview_cube",
                SopOp::PrimitiveGen {
                    kind: SopPrimitiveKind::Cube,
                    size: [2.0, 2.0, 2.0],
                    segments: 2,
                    rings: 2,
                },
            );
            tmp.set_display_node(c)
                .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
            let mut sc = SopCache::new();
            let out = tmp
                .cook(&mut sc, &[], &WrangleEvalContext::default())
                .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
            (*out).clone()
        }
    };

    let eval_ctx = WrangleEvalContext {
        time,
        params: params.clone(),
        seed,
    };
    compiled
        .execute(&mut geo, &eval_ctx)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;

    let table = geo.inspect_spreadsheet(&SpreadsheetSlice {
        domain,
        row_range: 0..16,
        columns: Vec::new(),
        group_filters: Vec::new(),
    });

    let mut param_diff = Vec::new();
    for (k, &new_v) in params {
        let old_v = previous_params.get(k).copied();
        let delta = new_v - old_v.unwrap_or(0.0);
        if old_v.is_none_or(|ov| (ov - new_v).abs() > 1e-6) {
            param_diff.push(WrangleParamDiff {
                key: k.clone(),
                old_value: old_v,
                new_value: new_v,
                delta,
            });
        }
    }

    let ir_json = serde_json::to_string(&compiled.ir)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
    let diff_json = serde_json::to_string(&param_diff)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;

    let props = vec![
        (
            "mcp_tool".into(),
            IrValue::String("foreplay/wrangle_compile_and_run".into()),
        ),
        ("wrangle_name".into(), IrValue::String(wrangle_name.into())),
        (
            "wrangle_domain".into(),
            IrValue::String(format!("{domain:?}")),
        ),
        ("wrangle_source".into(), IrValue::String(source_code.into())),
        ("wrangle_ir_json".into(), IrValue::String(ir_json)),
        ("wrangle_wgsl".into(), IrValue::String(wgsl.clone())),
        (
            "wrangle_naga_valid".into(),
            IrValue::Bool(validation.as_ref().is_some_and(|v| v.valid)),
        ),
        (
            "wrangle_egraph_unions".into(),
            IrValue::I64(compiled.ir.egraph_unions as i64),
        ),
        ("wrangle_param_diff".into(), IrValue::String(diff_json)),
    ];

    let (_, commands) = ensure_or_update_procedural_node(
        scene,
        target_scene_node,
        wrangle_name,
        "WrangleProceduralNode",
        "mandala_wrangle",
        props,
    )?;

    let batch = McpBubbleTransactionBatch::from_commands(
        format!("WrangleCompileAndRun:{wrangle_name}"),
        commands,
        format!(
            "Compiled WrangleVM '{wrangle_name}' ({} SSA instrs, {} EGraph unions, naga_valid={}, {} param diffs)",
            compiled.ir.instrs.len(),
            compiled.ir.egraph_unions,
            validation.as_ref().is_some_and(|v| v.valid),
            param_diff.len()
        ),
    );

    let mut receipt = GlassBoxBubbleReceipt::new("foreplay/wrangle_compile_and_run", batch);
    receipt.sop_spreadsheet = Some(table);
    receipt.wrangle_ir = Some(compiled.ir);
    receipt.wrangle_wgsl = Some(wgsl);
    receipt.wrangle_validation = validation;
    receipt.wrangle_param_diff = param_diff;
    Ok(receipt)
}

#[allow(clippy::too_many_arguments)]
fn plan_and_exec_cop_graph_patch(
    scene: &IrScene,
    target_scene_node: Option<NodeId>,
    graph_name: &str,
    width: u32,
    height: u32,
    initial_graph: Option<&PolyCopGraph>,
    target_output_node: Option<&CopPatchNodeRef>,
    actions: &[CopPatchAction],
    cache: &mut PolyCopCache,
) -> Result<GlassBoxBubbleReceipt, DiegeticDirectorError> {
    let w = width.clamp(1, 2048);
    let h = height.clamp(1, 2048);
    let mut cop_graph = initial_graph
        .cloned()
        .unwrap_or_else(|| PolyCopGraph::new(w, h, Vec2::ZERO, 1.0));
    let mut added: BTreeMap<String, CopNodeId> = BTreeMap::new();
    let mut last_touched: Option<CopNodeId> = None;

    for action in actions {
        match action {
            CopPatchAction::AddNode {
                temp_key,
                name,
                kind,
            } => {
                let cid = cop_graph
                    .add_node(name, kind.clone())
                    .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
                added.insert(temp_key.clone(), cid);
                last_touched = Some(cid);
            }
            CopPatchAction::SetNodeKind { target, kind } => {
                let cid = resolve_cop_ref(target, &added)?;
                cop_graph
                    .set_node_kind(cid, kind.clone())
                    .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
                last_touched = Some(cid);
            }
            CopPatchAction::Connect { from, to, port } => {
                let from_cid = resolve_cop_ref(from, &added)?;
                let to_cid = resolve_cop_ref(to, &added)?;
                cop_graph
                    .connect(from_cid, to_cid, *port)
                    .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
                last_touched = Some(to_cid);
            }
            CopPatchAction::RemoveNode { target } => {
                let cid = resolve_cop_ref(target, &added)?;
                cop_graph
                    .remove_node(cid)
                    .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
            }
        }
    }

    let eval_target = match target_output_node {
        Some(t) => resolve_cop_ref(t, &added)?,
        None => last_touched.ok_or_else(|| {
            DiegeticDirectorError::InvalidParameter(
                "CopGraphPatch requires a target_output_node or at least one added node".into(),
            )
        })?,
    };

    let mut gpu = PolyCopGpu::new_offline(cop_graph.width, cop_graph.height)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
    let report = gpu
        .evaluate(&cop_graph, eval_target, cache)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;

    let total_lookups = (report.cache_hits + report.cache_misses) as f32;
    let cop_hit_ratio = if total_lookups > 0.0 {
        report.cache_hits as f32 / total_lookups
    } else {
        0.0
    };
    let out_kind = report.output.kind();
    let cop_json = serde_json::to_string(&cop_graph)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;

    let hash_hex = report.target_hash.to_hex();
    let props = vec![
        (
            "mcp_tool".into(),
            IrValue::String("foreplay/cop_graph_patch".into()),
        ),
        ("cop_graph_name".into(), IrValue::String(graph_name.into())),
        ("cop_graph_json".into(), IrValue::String(cop_json)),
        (
            "cop_output_kind".into(),
            IrValue::String(format!("{out_kind:?}")),
        ),
        ("cop_merkle_hash".into(), IrValue::String(hash_hex.clone())),
        (
            "cop_cache_hit_ratio".into(),
            IrValue::F64(f64::from(cop_hit_ratio)),
        ),
    ];

    let (_, commands) = ensure_or_update_procedural_node(
        scene,
        target_scene_node,
        graph_name,
        "PolyCopTextureNode",
        "mandala_cop",
        props,
    )?;

    let batch = McpBubbleTransactionBatch::from_commands(
        format!("CopGraphPatch:{graph_name}"),
        commands,
        format!(
            "Patched PolyCopGraph '{graph_name}' ({}x{}, output={out_kind:?}, hash={})",
            cop_graph.width,
            cop_graph.height,
            &hash_hex[..12]
        ),
    );

    let mut receipt = GlassBoxBubbleReceipt::new("foreplay/cop_graph_patch", batch);
    receipt.cop_graph_snapshot = Some(cop_graph);
    receipt.cop_output_kind = Some(out_kind);
    receipt.cop_merkle_hash = Some(report.target_hash);
    receipt.cop_cache_hit_ratio = Some(cop_hit_ratio);
    Ok(receipt)
}

fn validate_fhda_overrides(
    asset: &FhdaAsset,
    overrides: &BTreeMap<String, FhdaParamValue>,
) -> Result<(), DiegeticDirectorError> {
    let schema: BTreeMap<&str, &FhdaParamDef> =
        asset.params.iter().map(|p| (p.key.as_str(), p)).collect();
    for (key, val) in overrides {
        let Some(pdef) = schema.get(key.as_str()) else {
            return Err(DiegeticDirectorError::InvalidParameter(format!(
                "unknown .fhda parameter '{key}' on asset '{}'",
                asset.name
            )));
        };
        match (pdef.kind, val) {
            (FhdaParamType::Float, FhdaParamValue::Float(v)) => {
                if !v.is_finite() {
                    return Err(DiegeticDirectorError::InvalidParameter(format!(
                        ".fhda float parameter '{key}' must be finite"
                    )));
                }
            }
            (FhdaParamType::Int, FhdaParamValue::Int(_))
            | (FhdaParamType::Bool, FhdaParamValue::Bool(_))
            | (FhdaParamType::String, FhdaParamValue::String(_))
            | (FhdaParamType::Vec3, FhdaParamValue::Vec3(_)) => {}
            _ => {
                return Err(DiegeticDirectorError::InvalidParameter(format!(
                    ".fhda parameter '{key}' type mismatch (expected {:?})",
                    pdef.kind
                )));
            }
        }
    }
    Ok(())
}

fn plan_and_exec_fhda_instantiate_or_tune(
    scene: &IrScene,
    target_scene_node: Option<NodeId>,
    mode: FhdaOperationMode,
    asset: &FhdaAsset,
    param_overrides: &BTreeMap<String, FhdaParamValue>,
    world_position: Option<[f32; 3]>,
    cache: &mut SopCache,
) -> Result<GlassBoxBubbleReceipt, DiegeticDirectorError> {
    validate_fhda_overrides(asset, param_overrides)?;
    let effective_target = match mode {
        FhdaOperationMode::Instantiate => None,
        FhdaOperationMode::Tune => target_scene_node,
    };

    let (geo, cook_report) = asset
        .cook(&[], param_overrides, cache)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;

    let mcp_tool = match mode {
        FhdaOperationMode::Instantiate => "foreplay/fhda_instantiate",
        FhdaOperationMode::Tune => "foreplay/fhda_tune",
    };

    let schema_json = serde_json::to_string(&asset.params)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
    let overrides_json = serde_json::to_string(param_overrides)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
    let asset_json = asset
        .to_json()
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
    let hash_hex = cook_report
        .output_hash
        .map(|h| {
            format!(
                "{:016x}{:016x}{:016x}{:016x}",
                h.0[0], h.0[1], h.0[2], h.0[3]
            )
        })
        .unwrap_or_default();

    let mut props = vec![
        ("mcp_tool".into(), IrValue::String(mcp_tool.into())),
        (
            "fhda_asset_name".into(),
            IrValue::String(asset.name.clone()),
        ),
        (
            "fhda_format_version".into(),
            IrValue::I64(i64::from(asset.format_version)),
        ),
        ("fhda_params_schema".into(), IrValue::String(schema_json)),
        ("fhda_param_values".into(), IrValue::String(overrides_json)),
        ("fhda_asset_json".into(), IrValue::String(asset_json)),
        (
            "fhda_cooked_points".into(),
            IrValue::I64(geo.point_count as i64),
        ),
        (
            "fhda_cooked_prims".into(),
            IrValue::I64(geo.prim_count as i64),
        ),
        ("fhda_output_hash".into(), IrValue::String(hash_hex)),
    ];
    if let Some(pos) = world_position {
        props.push(("position".into(), IrValue::Vec3(pos)));
    }

    let (_, commands) = ensure_or_update_procedural_node(
        scene,
        effective_target,
        &asset.name,
        "FhdaProceduralInstance3D",
        "mandala_fhda",
        props,
    )?;

    let batch = McpBubbleTransactionBatch::from_commands(
        format!("Fhda{mode:?}:{}", asset.name),
        commands,
        format!(
            "{mode:?} .fhda '{}' ({} overrides -> {} pts, {} prims)",
            asset.name,
            param_overrides.len(),
            geo.point_count,
            geo.prim_count
        ),
    );

    let mut receipt = GlassBoxBubbleReceipt::new(mcp_tool, batch);
    receipt.sop_dag_snapshot = Some(asset.dag.clone());
    receipt.fhda_cooked_points = Some(geo.point_count);
    receipt.fhda_cooked_prims = Some(geo.prim_count);
    receipt.fhda_output_hash = cook_report.output_hash;
    Ok(receipt)
}

fn fhda_value_to_top_attr(val: &FhdaParamValue) -> TopAttrValue {
    match val {
        FhdaParamValue::Float(v) => TopAttrValue::Float(*v),
        FhdaParamValue::Int(v) => TopAttrValue::Int(i64::from(*v)),
        FhdaParamValue::Bool(v) => TopAttrValue::Bool(*v),
        FhdaParamValue::String(s) => TopAttrValue::Str(s.clone()),
        FhdaParamValue::Vec3(v) => TopAttrValue::Vec3(*v),
    }
}

fn geo_bounds_size(geo: &GeoDetail) -> [f32; 3] {
    if geo.point_count == 0 {
        return [0.0, 0.0, 0.0];
    }
    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    for i in 0..geo.point_count {
        let p = geo.point_position(i);
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    (max_p - min_p).to_array()
}

fn plan_and_exec_fhda_invert_from_target(
    scene: &IrScene,
    target_scene_node: Option<NodeId>,
    asset: &FhdaAsset,
    target_spec: &InverseTargetSpec,
    max_workers: usize,
    cache: &mut SopCache,
) -> Result<GlassBoxBubbleReceipt, DiegeticDirectorError> {
    if target_spec.candidate_values.is_empty() {
        return Err(DiegeticDirectorError::InvalidParameter(
            "InverseTargetSpec::candidate_values cannot be empty".into(),
        ));
    }

    // 1. Schedule TopScheduler PDG graph: Wedge -> SopCook -> MlDistill
    let mut sched = TopScheduler::new();
    let top_values: Vec<TopAttrValue> = target_spec
        .candidate_values
        .iter()
        .map(fhda_value_to_top_attr)
        .collect();
    let n_wedge = sched.add_node(
        "inverse_wedge",
        TopNodeKind::Wedge {
            attribute: target_spec.wedge_param_key.clone(),
            values: top_values,
        },
    );
    let mut cook_params = BTreeMap::new();
    if let Some(ref hint) = target_spec.target_material_hint {
        cook_params.insert("material_hint".into(), TopAttrValue::Str(hint.clone()));
    }
    let n_cook = sched.add_node(
        "sop_eval_candidates",
        TopNodeKind::SopCook {
            op_name: asset.name.clone(),
            params: cook_params,
        },
    );
    let n_distill = sched.add_node(
        "inverse_distill",
        TopNodeKind::MlDistill {
            model_tag: format!("fhda_invert:{}", asset.name),
            target_error: 0.05,
        },
    );
    sched
        .add_edge(n_wedge, n_cook)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
    sched
        .add_edge(n_cook, n_distill)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
    let top_stats = sched
        .cook_all(max_workers.clamp(1, 8))
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;

    // 2. Evaluate candidate parameter overrides against InverseTargetSpec
    let mut best_idx = 0usize;
    let mut best_err = f32::INFINITY;
    let mut best_pts = 0usize;
    let mut best_prims = 0usize;
    let mut best_hash = None;

    for (idx, cand) in target_spec.candidate_values.iter().enumerate() {
        let mut ov = BTreeMap::new();
        ov.insert(target_spec.wedge_param_key.clone(), cand.clone());
        validate_fhda_overrides(asset, &ov)?;
        let (geo, rep) = asset
            .cook(&[], &ov, cache)
            .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;

        let mut err = 0.0_f32;
        if let Some(tp) = target_spec.target_point_count {
            err += ((geo.point_count as f32) - (tp as f32)).abs() / (tp.max(1) as f32);
        }
        if let Some(tpr) = target_spec.target_prim_count {
            err += ((geo.prim_count as f32) - (tpr as f32)).abs() / (tpr.max(1) as f32);
        }
        if let Some(tb) = target_spec.target_bounds_size {
            let b = geo_bounds_size(&geo);
            err += (b[0] - tb[0]).abs() + (b[1] - tb[1]).abs() + (b[2] - tb[2]).abs();
        }
        if err < best_err {
            best_err = err;
            best_idx = idx;
            best_pts = geo.point_count;
            best_prims = geo.prim_count;
            best_hash = rep.output_hash;
        }
    }

    let best_val = target_spec.candidate_values[best_idx].clone();
    let best_json = serde_json::to_string(&best_val)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;

    let props = vec![
        (
            "mcp_tool".into(),
            IrValue::String("foreplay/fhda_invert_from_target".into()),
        ),
        (
            "fhda_asset_name".into(),
            IrValue::String(asset.name.clone()),
        ),
        (
            "fhda_inverted_param_key".into(),
            IrValue::String(target_spec.wedge_param_key.clone()),
        ),
        (
            "fhda_inverted_param_value".into(),
            IrValue::String(best_json),
        ),
        (
            "fhda_invert_error".into(),
            IrValue::F64(f64::from(best_err)),
        ),
        (
            "top_items_cooked".into(),
            IrValue::I64(top_stats.items_cooked as i64),
        ),
        ("fhda_cooked_points".into(), IrValue::I64(best_pts as i64)),
        ("fhda_cooked_prims".into(), IrValue::I64(best_prims as i64)),
    ];

    let (_, commands) = ensure_or_update_procedural_node(
        scene,
        target_scene_node,
        &format!("{}_Inverted", asset.name),
        "FhdaProceduralInstance3D",
        "mandala_fhda",
        props,
    )?;

    let batch = McpBubbleTransactionBatch::from_commands(
        format!("FhdaInvert:{}", asset.name),
        commands,
        format!(
            "Inverted .fhda '{}' parameter '{}'={best_val:?} (err={best_err:.4}, {} TOP items)",
            asset.name, target_spec.wedge_param_key, top_stats.items_cooked
        ),
    );

    let mut receipt = GlassBoxBubbleReceipt::new("foreplay/fhda_invert_from_target", batch);
    receipt.fhda_cooked_points = Some(best_pts);
    receipt.fhda_cooked_prims = Some(best_prims);
    receipt.fhda_output_hash = best_hash;
    receipt.top_cook_stats = Some(top_stats);
    receipt.inverted_best_param = Some((target_spec.wedge_param_key.clone(), best_val));
    Ok(receipt)
}

/// Builds a curated `LangSplat V2` `256`-atom semantic dictionary + sample clusters for causal queries.
pub fn build_default_causal_semantic_dict() -> (LangSplatV2Dict, Vec<SemanticSplatCluster>) {
    let dim = 32usize;
    let mut dict = LangSplatV2Dict::new_deterministic(dim, 0xCA05_A1F1).expect("valid 32D dict");

    let canonical_labels: &[(u8, &str, ResponseCardId, [f32; 3])] = &[
        (
            0,
            "granite cliff rock",
            ResponseCardId::Granite,
            [-4.0, 1.0, -3.0],
        ),
        (
            1,
            "wet basalt shoreline clearcoat",
            ResponseCardId::WetBasalt,
            [0.0, 0.0, 5.0],
        ),
        (
            2,
            "dry pine needles forest floor",
            ResponseCardId::DryPineNeedles,
            [6.0, 0.0, 2.0],
        ),
        (
            3,
            "powder snow drift",
            ResponseCardId::PowderSnow,
            [-8.0, 2.0, 4.0],
        ),
        (
            4,
            "wet slush thaw",
            ResponseCardId::WetSlush,
            [-2.0, 0.5, 4.0],
        ),
        (
            5,
            "muddy loam shore",
            ResponseCardId::MuddyLoam,
            [2.0, 0.0, 6.0],
        ),
        (
            6,
            "dry timber campfire firewood",
            ResponseCardId::DryTimber,
            [0.0, 0.0, 0.0],
        ),
        (
            7,
            "charred wood burned clearing",
            ResponseCardId::CharredWood,
            [3.5, 0.0, 1.0],
        ),
        (
            8,
            "sea foam water shoreline",
            ResponseCardId::SeaFoamWater,
            [0.0, 0.0, 10.0],
        ),
    ];

    let mut clusters = Vec::with_capacity(canonical_labels.len());
    for &(atom_idx, label, card_id, pos) in canonical_labels {
        let mut emb = vec![0.0_f32; dim];
        emb[usize::from(atom_idx) * 3 % dim] = 1.0;
        emb[(usize::from(atom_idx) * 3 + 1) % dim] = 0.7;
        emb[(usize::from(atom_idx) * 3 + 2) % dim] = 0.4;
        dict.set_atom(atom_idx, &emb, label);
        let code = dict.encode_dense(&emb);
        clusters.push(SemanticSplatCluster {
            cluster_id: u32::from(atom_idx) + 1,
            position: pos,
            code,
            card_id,
            label: label.to_string(),
        });
    }

    (dict, clusters)
}

/// Projects an open-vocabulary query string onto `LangSplatV2Dict` atom basis vectors.
pub fn encode_open_vocab_query(dict: &LangSplatV2Dict, query_text: &str) -> Vec<f32> {
    let lower = query_text.to_ascii_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 2)
        .collect();

    let mut accum = vec![0.0_f32; dict.dim];
    let mut matched = false;
    for (atom_idx, atom_label) in dict.atom_labels.iter().enumerate() {
        let atom_lower = atom_label.to_ascii_lowercase();
        let mut overlap = 0.0_f32;
        for tok in &tokens {
            if atom_lower.contains(tok) {
                overlap += 1.0;
            }
        }
        if overlap > 0.0 {
            matched = true;
            let mut one_hot = [0u8; 4];
            one_hot[0] = atom_idx as u8;
            let code = SemanticSparseCode12::from_pairs([
                (one_hot[0], overlap),
                (0, 0.0),
                (0, 0.0),
                (0, 0.0),
            ]);
            let decoded = dict.decode_dense(&code);
            for (dst, src) in accum.iter_mut().zip(decoded.iter()) {
                *dst += *src;
            }
        }
    }

    if !matched {
        // Deterministic trigram projection fallback when query uses unseen vocabulary.
        for (i, b) in lower.as_bytes().iter().enumerate() {
            let slot = (usize::from(*b).wrapping_mul(31) + i) % dict.dim;
            accum[slot] += 1.0;
        }
    }

    let norm_sq: f32 = accum.iter().map(|v| v * v).sum();
    if norm_sq > 1e-8 {
        let inv = 1.0 / norm_sq.sqrt();
        for v in &mut accum {
            *v *= inv;
        }
    }
    accum
}

/// Resolves an open-vocabulary `LangSplat V2` spatial query (e.g. `"dry pine needles downwind of campfire"`)
/// against 3D cluster `SemanticSparseCode12` entries, applying optional downwind & distance filters.
pub fn resolve_langsplat_spatial_query(
    dict: &LangSplatV2Dict,
    explicit_query_embedding: Option<&[f32]>,
    query: &SemanticSpatialQuery,
    clusters: &[SemanticSplatCluster],
) -> Vec<ResolvedCausalTarget> {
    if clusters.is_empty() || query.top_k == 0 {
        return Vec::new();
    }
    let query_vec = match explicit_query_embedding {
        Some(emb) => emb.to_vec(),
        None => encode_open_vocab_query(dict, &query.query_text),
    };
    let codes: Vec<SemanticSparseCode12> = clusters.iter().map(|c| c.code).collect();
    let ranked = dict.query_top_k(&query_vec, &codes, clusters.len());

    let wind_len = (query.wind_dir_xz[0] * query.wind_dir_xz[0]
        + query.wind_dir_xz[1] * query.wind_dir_xz[1])
        .sqrt();
    let wind_unit = if wind_len > 1e-6 {
        [
            query.wind_dir_xz[0] / wind_len,
            query.wind_dir_xz[1] / wind_len,
        ]
    } else {
        [1.0, 0.0]
    };

    let mut out = Vec::new();
    for (idx, score) in ranked {
        let cl = &clusters[idx];
        if let Some(origin) = query.downwind_of {
            let dx = cl.position[0] - origin[0];
            let dy = cl.position[1] - origin[1];
            let dz = cl.position[2] - origin[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if query.max_distance_m > 0.0 && dist > query.max_distance_m {
                continue;
            }
            let downwind_proj = dx * wind_unit[0] + dz * wind_unit[1];
            if downwind_proj <= 0.0 {
                continue;
            }
        }
        out.push(ResolvedCausalTarget {
            cluster_id: cl.cluster_id,
            position: cl.position,
            score,
            card_id: cl.card_id,
            label: cl.label.clone(),
        });
        if out.len() >= query.top_k {
            break;
        }
    }
    out
}

fn validate_phystalk_command(cmd: &PhysTalkCommand) -> Result<(), DiegeticDirectorError> {
    let valid = match *cmd {
        PhysTalkCommand::InjectHeat {
            center,
            radius_m,
            delta_temp_c,
            max_temp_c,
        } => {
            center.is_finite()
                && radius_m.is_finite()
                && radius_m > 0.0
                && delta_temp_c.is_finite()
                && max_temp_c.is_finite()
        }
        PhysTalkCommand::InjectMoisture {
            center,
            radius_m,
            delta_moisture,
            delta_water_depth_m,
        } => {
            center.is_finite()
                && radius_m.is_finite()
                && radius_m > 0.0
                && delta_moisture.is_finite()
                && delta_water_depth_m.is_finite()
        }
        PhysTalkCommand::ApplyImpulse {
            center,
            radius_m,
            impulse_dir,
            magnitude,
            rut_depth_m,
        } => {
            center.is_finite()
                && radius_m.is_finite()
                && radius_m > 0.0
                && impulse_dir.is_finite()
                && magnitude.is_finite()
                && rut_depth_m.is_finite()
        }
        PhysTalkCommand::PaintResponseCard {
            center, radius_m, ..
        } => center.is_finite() && radius_m.is_finite() && radius_m > 0.0,
        PhysTalkCommand::IgniteStimulus {
            center,
            radius_m,
            temperature_c,
            fuel_boost,
        } => {
            center.is_finite()
                && radius_m.is_finite()
                && radius_m > 0.0
                && temperature_c.is_finite()
                && fuel_boost.is_finite()
        }
        PhysTalkCommand::CarveTrench {
            start,
            end,
            half_width_m,
            depth_m,
            looseness_boost,
        } => {
            start.is_finite()
                && end.is_finite()
                && half_width_m.is_finite()
                && half_width_m > 0.0
                && depth_m.is_finite()
                && looseness_boost.is_finite()
        }
    };
    if !valid {
        return Err(DiegeticDirectorError::InvalidParameter(
            "PhysTalkCommand contains non-finite numbers or non-positive radius".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn plan_and_exec_phystalk_intervention(
    scene: &IrScene,
    world_field: &mut WorldField,
    lang_dict: &LangSplatV2Dict,
    clusters: &[SemanticSplatCluster],
    target_scene_node: Option<NodeId>,
    label: &str,
    semantic_query: Option<&SemanticSpatialQuery>,
    commands_in: &[PhysTalkCommand],
    step_after_apply_s: Option<f32>,
) -> Result<GlassBoxBubbleReceipt, DiegeticDirectorError> {
    if commands_in.is_empty() && semantic_query.is_none() {
        return Err(DiegeticDirectorError::InvalidParameter(
            "PhysTalkCausalIntervention requires at least one command or semantic_query".into(),
        ));
    }
    for cmd in commands_in {
        validate_phystalk_command(cmd)?;
    }

    let resolved_targets = match semantic_query {
        Some(q) => resolve_langsplat_spatial_query(lang_dict, None, q, clusters),
        None => Vec::new(),
    };

    let digest_before = world_field.digest_fnv1a();
    for cmd in commands_in {
        world_field.apply_command(cmd);
    }
    if let Some(dt_s) = step_after_apply_s
        && dt_s.is_finite()
        && dt_s > 0.0
    {
        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv::default();
        world_field.step(dt_s, &palette, &env);
    }
    let digest_after = world_field.digest_fnv1a();

    let cmds_json = serde_json::to_string(commands_in)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;
    let targets_json = serde_json::to_string(&resolved_targets)
        .map_err(|e| DiegeticDirectorError::InvalidParameter(e.to_string()))?;

    let props = vec![
        (
            "mcp_tool".into(),
            IrValue::String("foreplay/phystalk_causal_intervention".into()),
        ),
        ("phystalk_label".into(), IrValue::String(label.into())),
        ("phystalk_commands".into(), IrValue::String(cmds_json)),
        ("langsplat_targets".into(), IrValue::String(targets_json)),
        (
            "world_field_digest_before".into(),
            IrValue::I64(digest_before as i64),
        ),
        (
            "world_field_digest_after".into(),
            IrValue::I64(digest_after as i64),
        ),
    ];

    let (_, ir_commands) = ensure_or_update_procedural_node(
        scene,
        target_scene_node,
        label,
        "CausalFieldVolume",
        "causal_field",
        props,
    )?;

    let batch = McpBubbleTransactionBatch::from_commands(
        format!("PhysTalk:{label}"),
        ir_commands,
        format!(
            "Applied {} PhysTalk verbs for '{label}' (resolved {} LangSplat targets, digest {:016x} -> {:016x})",
            commands_in.len(),
            resolved_targets.len(),
            digest_before,
            digest_after
        ),
    );

    let mut receipt = GlassBoxBubbleReceipt::new("foreplay/phystalk_causal_intervention", batch);
    receipt.resolved_causal_targets = resolved_targets;
    receipt.world_field_digest_before = Some(digest_before);
    receipt.world_field_digest_after = Some(digest_after);
    Ok(receipt)
}

// -----------------------------------------------------------------------------
// 7. Glass-Box Transactional Workspace & 1-Click Rollback Engine
// -----------------------------------------------------------------------------

/// Combined procedural (`SopDag`, `PolyCopGraph`, `FhdaAsset`) and causal (`WorldField`, `LangSplatV2Dict`)
/// workspace mutated atomically by [`GlassBoxTransactionEngine`].
#[derive(Clone, Debug)]
pub struct GlassBoxWorkspaceState {
    pub world_field: WorldField,
    pub lang_dict: LangSplatV2Dict,
    pub semantic_clusters: Vec<SemanticSplatCluster>,
    pub sop_dags: BTreeMap<String, SopDag>,
    pub cop_graphs: BTreeMap<String, PolyCopGraph>,
    pub sop_cache: SopCache,
    pub cop_cache: PolyCopCache,
}

impl Default for GlassBoxWorkspaceState {
    fn default() -> Self {
        let (lang_dict, semantic_clusters) = build_default_causal_semantic_dict();
        Self {
            world_field: WorldField::new(1.0),
            lang_dict,
            semantic_clusters,
            sop_dags: BTreeMap::new(),
            cop_graphs: BTreeMap::new(),
            sop_cache: SopCache::new(),
            cop_cache: PolyCopCache::new(),
        }
    }
}

/// Snapshot enabling 1-click atomic rollback of both `IrScene` and live procedural/causal substrates.
#[derive(Clone, Debug)]
pub struct GlassBoxRollbackRecord {
    pub receipt: GlassBoxBubbleReceipt,
    pub prior_world_field: WorldField,
    pub prior_sop_dags: BTreeMap<String, SopDag>,
    pub prior_cop_graphs: BTreeMap<String, PolyCopGraph>,
}

/// Transactional Glass-Box AI Vibe-Coding Engine executing [`InsideOutBubbleIntent`]s
/// with full `SopCache`, `PolyCopCache`, `naga` validation, `TopScheduler`, `WorldField`,
/// and 1-click rollback across both scene IR and live procedural/causal state.
#[derive(Clone, Debug, Default)]
pub struct GlassBoxTransactionEngine {
    pub history: Vec<GlassBoxRollbackRecord>,
}

impl GlassBoxTransactionEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Executes `intent` atomically against `scene` and `workspace`, pushing a 1-click rollback record.
    pub fn execute_intent(
        &mut self,
        scene: &mut IrScene,
        workspace: &mut GlassBoxWorkspaceState,
        intent: &InsideOutBubbleIntent,
    ) -> Result<GlassBoxBubbleReceipt, DiegeticDirectorError> {
        let prior_world_field = workspace.world_field.clone();
        let prior_sop_dags = workspace.sop_dags.clone();
        let prior_cop_graphs = workspace.cop_graphs.clone();

        let receipt = match intent {
            InsideOutBubbleIntent::SopGraphPatch {
                target_scene_node,
                graph_name,
                initial_dag,
                actions,
                spreadsheet_slice,
            } => {
                let base_dag = initial_dag
                    .as_ref()
                    .or_else(|| workspace.sop_dags.get(graph_name));
                let r = plan_and_exec_sop_graph_patch(
                    scene,
                    *target_scene_node,
                    graph_name,
                    base_dag,
                    actions,
                    spreadsheet_slice.as_ref(),
                    &mut workspace.sop_cache,
                )?;
                if let Some(ref snap) = r.sop_dag_snapshot {
                    workspace.sop_dags.insert(graph_name.clone(), snap.clone());
                }
                r
            }
            InsideOutBubbleIntent::WrangleCompileAndRun {
                target_scene_node,
                wrangle_name,
                domain,
                source_code,
                params,
                previous_params,
                time,
                seed,
                validate_wgsl_with_naga,
                preview_geo,
            } => plan_and_exec_wrangle_compile_and_run(
                scene,
                *target_scene_node,
                wrangle_name,
                *domain,
                source_code,
                params,
                previous_params,
                *time,
                *seed,
                *validate_wgsl_with_naga,
                preview_geo.as_ref(),
            )?,
            InsideOutBubbleIntent::CopGraphPatch {
                target_scene_node,
                graph_name,
                width,
                height,
                initial_graph,
                target_output_node,
                actions,
            } => {
                let base_graph = initial_graph
                    .as_ref()
                    .or_else(|| workspace.cop_graphs.get(graph_name));
                let r = plan_and_exec_cop_graph_patch(
                    scene,
                    *target_scene_node,
                    graph_name,
                    *width,
                    *height,
                    base_graph,
                    target_output_node.as_ref(),
                    actions,
                    &mut workspace.cop_cache,
                )?;
                if let Some(ref snap) = r.cop_graph_snapshot {
                    workspace
                        .cop_graphs
                        .insert(graph_name.clone(), snap.clone());
                }
                r
            }
            InsideOutBubbleIntent::FhdaInstantiateOrTune {
                target_scene_node,
                mode,
                asset,
                param_overrides,
                world_position,
            } => {
                let r = plan_and_exec_fhda_instantiate_or_tune(
                    scene,
                    *target_scene_node,
                    *mode,
                    asset,
                    param_overrides,
                    *world_position,
                    &mut workspace.sop_cache,
                )?;
                if let Some(ref snap) = r.sop_dag_snapshot {
                    workspace.sop_dags.insert(asset.name.clone(), snap.clone());
                }
                r
            }
            InsideOutBubbleIntent::FhdaInvertFromTarget {
                target_scene_node,
                asset,
                target_spec,
                max_workers,
            } => plan_and_exec_fhda_invert_from_target(
                scene,
                *target_scene_node,
                asset,
                target_spec,
                *max_workers,
                &mut workspace.sop_cache,
            )?,
            InsideOutBubbleIntent::PhysTalkCausalIntervention {
                target_scene_node,
                label,
                semantic_query,
                commands,
                step_after_apply_s,
            } => plan_and_exec_phystalk_intervention(
                scene,
                &mut workspace.world_field,
                &workspace.lang_dict,
                &workspace.semantic_clusters,
                *target_scene_node,
                label,
                semantic_query.as_ref(),
                commands,
                *step_after_apply_s,
            )?,
            other => {
                let batch = plan_inside_out_mcp_intent(scene, other)?;
                GlassBoxBubbleReceipt::new(other.mcp_tool_name(), batch)
            }
        };

        if let Err(err) = receipt.batch.apply_all(scene) {
            workspace.world_field = prior_world_field;
            workspace.sop_dags = prior_sop_dags;
            workspace.cop_graphs = prior_cop_graphs;
            return Err(err.into());
        }

        self.history.push(GlassBoxRollbackRecord {
            receipt: receipt.clone(),
            prior_world_field,
            prior_sop_dags,
            prior_cop_graphs,
        });

        Ok(receipt)
    }

    /// Pops the latest transaction and atomically restores both `IrScene` and `GlassBoxWorkspaceState`.
    pub fn rollback_last(
        &mut self,
        scene: &mut IrScene,
        workspace: &mut GlassBoxWorkspaceState,
    ) -> Result<Option<GlassBoxBubbleReceipt>, DiegeticDirectorError> {
        let Some(rec) = self.history.pop() else {
            return Ok(None);
        };
        rec.receipt.batch.undo_all(scene)?;
        workspace.world_field = rec.prior_world_field;
        workspace.sop_dags = rec.prior_sop_dags;
        workspace.cop_graphs = rec.prior_cop_graphs;
        Ok(Some(rec.receipt))
    }
}

// -----------------------------------------------------------------------------
// 8. Process-Trace Grounding (Material Apprentice + BlenderAlchemy Loop)
// -----------------------------------------------------------------------------

/// Single grounded step in a procedural/causal recipe (`Material Apprentice` `arXiv:2607.13318`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ProcessTraceStep {
    pub step_index: usize,
    pub title: String,
    pub mcp_tool: String,
    pub rationale: String,
    pub intent_template: InsideOutBubbleIntent,
    pub expected_spreadsheet_assertions: Vec<String>,
}

/// Complete step-by-step procedural & causal recipe retrieved by AI co-pilots.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ProcessTraceRecipe {
    pub id: String,
    pub title: String,
    pub source_inspiration: String,
    pub contexts: Vec<SpatialSelectionContext>,
    pub tags: Vec<String>,
    pub steps: Vec<ProcessTraceStep>,
}

/// Curated library of grounded process-trace idioms indexed by [`SpatialSelectionContext`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProcessTraceLibrary {
    pub recipes: Vec<ProcessTraceRecipe>,
}

impl ProcessTraceLibrary {
    /// Builds the curated library (`VoronoiStrataBoulder`, `WetShoreBoulderMoss`,
    /// `RainWetBasaltClearcoat`, `BurnedPineClearing`, `ColumnarBasaltInvert`).
    #[must_use]
    pub fn with_curated_recipes() -> Self {
        use foreplay_core::rock_forge::RockArchetype;

        let recipes = vec![
            ProcessTraceRecipe {
                id: "VoronoiStrataBoulder".into(),
                title: "Voronoi Strata Boulder".into(),
                source_inspiration: "Material Apprentice (arXiv:2607.13318) + RockForge SOP".into(),
                contexts: vec![
                    SpatialSelectionContext::ProceduralSopGraph,
                    SpatialSelectionContext::TerrainSlope,
                    SpatialSelectionContext::DestructibleProp,
                ],
                tags: vec!["boulder".into(), "voronoi".into(), "strata".into(), "rock".into()],
                steps: vec![
                    ProcessTraceStep {
                        step_index: 0,
                        title: "Generate sedimentary boulder + Voronoi shatter + AutoUV".into(),
                        mcp_tool: "foreplay/sop_graph_patch".into(),
                        rationale: "Start from RockForge geological attributes (@mineral, @crevice_ao) before fracturing.".into(),
                        intent_template: InsideOutBubbleIntent::SopGraphPatch {
                            target_scene_node: None,
                            graph_name: "VoronoiStrataBoulder".into(),
                            initial_dag: None,
                            actions: vec![
                                SopPatchAction::AddNode {
                                    temp_key: "rock".into(),
                                    name: "SedimentaryBoulder".into(),
                                    op: SopOp::RockForgeSop {
                                        archetype: RockArchetype::LayeredSandstone,
                                        radius_m: 1.8,
                                        height_m: 1.4,
                                        subdivisions: 6,
                                        seed: 101,
                                        fractured: false,
                                    },
                                },
                                SopPatchAction::AddNode {
                                    temp_key: "frac".into(),
                                    name: "VoronoiStrataSplit".into(),
                                    op: SopOp::VoronoiFracture {
                                        cell_count: 5,
                                        seed: 202,
                                        interior_material_id: 3,
                                        explode_offset: 0.08,
                                    },
                                },
                                SopPatchAction::AddNode {
                                    temp_key: "uv".into(),
                                    name: "PackUvAtlas".into(),
                                    op: SopOp::AutoUv {
                                        scale: 1.0,
                                        padding: 0.04,
                                        mode: Default::default(),
                                    },
                                },
                                SopPatchAction::Connect {
                                    from_node: SopPatchNodeRef::Added("rock".into()),
                                    from_port: 0,
                                    to_node: SopPatchNodeRef::Added("frac".into()),
                                    to_port: 0,
                                },
                                SopPatchAction::Connect {
                                    from_node: SopPatchNodeRef::Added("frac".into()),
                                    from_port: 0,
                                    to_node: SopPatchNodeRef::Added("uv".into()),
                                    to_port: 0,
                                },
                                SopPatchAction::SetFlags {
                                    target: SopPatchNodeRef::Added("uv".into()),
                                    display: Some(true),
                                    template: None,
                                    bypass: None,
                                    lock: None,
                                },
                            ],
                            spreadsheet_slice: Some(SpreadsheetSlice {
                                domain: AttrDomain::Point,
                                row_range: 0..16,
                                columns: vec!["P".into(), "mineral".into(), "moisture".into()],
                                group_filters: Vec::new(),
                            }),
                        },
                        expected_spreadsheet_assertions: vec![
                            "point_count > 0".into(),
                            "prim.fracture_piece_id populated".into(),
                        ],
                    },
                    ProcessTraceStep {
                        step_index: 1,
                        title: "Weathered crevice moisture wrangle".into(),
                        mcp_tool: "foreplay/wrangle_compile_and_run".into(),
                        rationale: "Drive wetness into strata crevices via @crevice_ao and $moss_bias.".into(),
                        intent_template: InsideOutBubbleIntent::WrangleCompileAndRun {
                            target_scene_node: None,
                            wrangle_name: "BoulderCreviceWeathering".into(),
                            domain: AttrDomain::Point,
                            source_code: "@moisture = clamp(@crevice_ao * $moss_bias + 0.15, 0.0, 1.0);".into(),
                            params: BTreeMap::from([("moss_bias".into(), 0.85)]),
                            previous_params: BTreeMap::from([("moss_bias".into(), 0.5)]),
                            time: 0.0,
                            seed: 1,
                            validate_wgsl_with_naga: true,
                            preview_geo: None,
                        },
                        expected_spreadsheet_assertions: vec!["point.moisture in [0.0, 1.0]".into()],
                    },
                ],
            },
            ProcessTraceRecipe {
                id: "WetShoreBoulderMoss".into(),
                title: "Wet Shore Boulder Moss".into(),
                source_inspiration: "Material Apprentice + CausalField Shoreline Coupling".into(),
                contexts: vec![
                    SpatialSelectionContext::CopTextureGraph,
                    SpatialSelectionContext::WaterBody,
                    SpatialSelectionContext::ProceduralSopGraph,
                ],
                tags: vec!["shore".into(), "moss".into(), "boulder".into(), "wet".into()],
                steps: vec![
                    ProcessTraceStep {
                        step_index: 0,
                        title: "Synthesize shoreline moss mask via Worley + SlopeBlur".into(),
                        mcp_tool: "foreplay/cop_graph_patch".into(),
                        rationale: "Use Worley cell noise blurred by slope angle to accumulate damp moss.".into(),
                        intent_template: InsideOutBubbleIntent::CopGraphPatch {
                            target_scene_node: None,
                            graph_name: "WetShoreMossMask".into(),
                            width: 32,
                            height: 32,
                            initial_graph: None,
                            target_output_node: Some(CopPatchNodeRef::Added("blur".into())),
                            actions: vec![
                                CopPatchAction::AddNode {
                                    temp_key: "cells".into(),
                                    name: "MossColonies".into(),
                                    kind: CopNodeKind::WorleyCell(WorleyCellConfig::default()),
                                },
                                CopPatchAction::AddNode {
                                    temp_key: "blur".into(),
                                    name: "SlopeDampSpread".into(),
                                    kind: CopNodeKind::SlopeBlur(SlopeBlurConfig::default()),
                                },
                                CopPatchAction::Connect {
                                    from: CopPatchNodeRef::Added("cells".into()),
                                    to: CopPatchNodeRef::Added("blur".into()),
                                    port: 0,
                                },
                                CopPatchAction::Connect {
                                    from: CopPatchNodeRef::Added("cells".into()),
                                    to: CopPatchNodeRef::Added("blur".into()),
                                    port: 1,
                                },
                            ],
                        },
                        expected_spreadsheet_assertions: vec!["cop_output_kind == Rgba".into()],
                    },
                    ProcessTraceStep {
                        step_index: 1,
                        title: "Paint WetBasalt response card and inject shoreline moisture".into(),
                        mcp_tool: "foreplay/phystalk_causal_intervention".into(),
                        rationale: "Synchronize shoreline porosity darkening and moss_affinity in WorldField.".into(),
                        intent_template: InsideOutBubbleIntent::PhysTalkCausalIntervention {
                            target_scene_node: None,
                            label: "WetShoreMossField".into(),
                            semantic_query: Some(SemanticSpatialQuery {
                                query_text: "wet basalt shoreline".into(),
                                downwind_of: None,
                                wind_dir_xz: [1.0, 0.0],
                                max_distance_m: 20.0,
                                top_k: 2,
                            }),
                            commands: vec![
                                PhysTalkCommand::PaintResponseCard {
                                    center: Vec3::new(0.0, 0.0, 5.0),
                                    radius_m: 3.0,
                                    card_id: ResponseCardId::WetBasalt.as_u16(),
                                    semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
                                },
                                PhysTalkCommand::InjectMoisture {
                                    center: Vec3::new(0.0, 0.0, 5.0),
                                    radius_m: 3.0,
                                    delta_moisture: 0.45,
                                    delta_water_depth_m: 0.05,
                                },
                            ],
                            step_after_apply_s: Some(0.1),
                        },
                        expected_spreadsheet_assertions: vec!["world_field moisture > 0.7".into()],
                    },
                ],
            },
            ProcessTraceRecipe {
                id: "RainWetBasaltClearcoat".into(),
                title: "Rain-Wet Basalt Clearcoat".into(),
                source_inspiration: "BlenderAlchemy (arXiv:2404.17672) OpenPBR Clearcoat Trace".into(),
                contexts: vec![
                    SpatialSelectionContext::CopTextureGraph,
                    SpatialSelectionContext::LightOrSky,
                    SpatialSelectionContext::CausalFieldVolume,
                ],
                tags: vec!["rain".into(), "basalt".into(), "clearcoat".into(), "wet".into()],
                steps: vec![ProcessTraceStep {
                    step_index: 0,
                    title: "Blend rain puddle Worley mask into OpenPBR coat channel".into(),
                    mcp_tool: "foreplay/cop_graph_patch".into(),
                    rationale: "Combine cellular puddle ripples to drive low-roughness clearcoat film.".into(),
                    intent_template: InsideOutBubbleIntent::CopGraphPatch {
                        target_scene_node: None,
                        graph_name: "RainWetBasaltClearcoat".into(),
                        width: 32,
                        height: 32,
                        initial_graph: None,
                        target_output_node: Some(CopPatchNodeRef::Added("mix".into())),
                        actions: vec![
                            CopPatchAction::AddNode {
                                temp_key: "base".into(),
                                name: "BasaltGrain".into(),
                                kind: CopNodeKind::WorleyCell(WorleyCellConfig::default()),
                            },
                            CopPatchAction::AddNode {
                                temp_key: "puddles".into(),
                                name: "RainPuddleMask".into(),
                                kind: CopNodeKind::WorleyCell(WorleyCellConfig {
                                    seed: 77,
                                    frequency: 2.5,
                                    ..WorleyCellConfig::default()
                                }),
                            },
                            CopPatchAction::AddNode {
                                temp_key: "mix".into(),
                                name: "ClearcoatFilmMix".into(),
                                kind: CopNodeKind::MixBlend(MixBlendConfig {
                                    mode: CopBlendMode::Overlay,
                                    opacity: 0.75,
                                    height_contrast: 1.4,
                                }),
                            },
                            CopPatchAction::Connect {
                                from: CopPatchNodeRef::Added("base".into()),
                                to: CopPatchNodeRef::Added("mix".into()),
                                port: 0,
                            },
                            CopPatchAction::Connect {
                                from: CopPatchNodeRef::Added("puddles".into()),
                                to: CopPatchNodeRef::Added("mix".into()),
                                port: 1,
                            },
                        ],
                    },
                    expected_spreadsheet_assertions: vec!["cop_merkle_hash deterministic".into()],
                }],
            },
            ProcessTraceRecipe {
                id: "BurnedPineClearing".into(),
                title: "Burned Pine Clearing".into(),
                source_inspiration: "PhysTalk + LangSplat V2 Causal Combustion Trace".into(),
                contexts: vec![
                    SpatialSelectionContext::CausalFieldVolume,
                    SpatialSelectionContext::TerrainSlope,
                ],
                tags: vec!["fire".into(), "pine".into(), "burned".into(), "clearing".into()],
                steps: vec![ProcessTraceStep {
                    step_index: 0,
                    title: "Ignite dry pine needles downwind of campfire & carve firebreak".into(),
                    mcp_tool: "foreplay/phystalk_causal_intervention".into(),
                    rationale: "Resolve downwind fuel cells via LangSplat V2 before bounded ignition + trenching.".into(),
                    intent_template: InsideOutBubbleIntent::PhysTalkCausalIntervention {
                        target_scene_node: None,
                        label: "BurnedPineClearing".into(),
                        semantic_query: Some(SemanticSpatialQuery {
                            query_text: "dry pine needles downwind of campfire".into(),
                            downwind_of: Some([0.0, 0.0, 0.0]),
                            wind_dir_xz: [1.0, 0.25],
                            max_distance_m: 15.0,
                            top_k: 3,
                        }),
                        commands: vec![
                            PhysTalkCommand::PaintResponseCard {
                                center: Vec3::new(6.0, 0.0, 2.0),
                                radius_m: 3.0,
                                card_id: ResponseCardId::DryPineNeedles.as_u16(),
                                semantic_dict_id: ResponseCardId::DryPineNeedles.as_u16(),
                            },
                            PhysTalkCommand::IgniteStimulus {
                                center: Vec3::new(6.0, 0.0, 2.0),
                                radius_m: 2.5,
                                temperature_c: 640.0,
                                fuel_boost: 0.4,
                            },
                            PhysTalkCommand::CarveTrench {
                                start: Vec3::new(9.5, 0.0, -2.0),
                                end: Vec3::new(9.5, 0.0, 6.0),
                                half_width_m: 1.0,
                                depth_m: 0.35,
                                looseness_boost: 0.5,
                            },
                        ],
                        step_after_apply_s: Some(0.15),
                    },
                    expected_spreadsheet_assertions: vec![
                        "carbonization > 0.0".into(),
                        "trench rut_depth_m > 0.0".into(),
                    ],
                }],
            },
            ProcessTraceRecipe {
                id: "ColumnarBasaltInvert".into(),
                title: "Columnar Basalt Inverse Fit".into(),
                source_inspiration: "Proc3D + TOPs Wedge Inverse Fitting".into(),
                contexts: vec![
                    SpatialSelectionContext::ProceduralSopGraph,
                    SpatialSelectionContext::EmptyGround,
                ],
                tags: vec!["fhda".into(), "basalt".into(), "invert".into(), "top".into()],
                steps: vec![ProcessTraceStep {
                    step_index: 0,
                    title: "Invert boulder radius from target bounds via TopScheduler wedges".into(),
                    mcp_tool: "foreplay/fhda_invert_from_target".into(),
                    rationale: "Run bounded TopScheduler parameter sweeps rather than blind trial-and-error.".into(),
                    intent_template: {
                        let mut dag = SopDag::new();
                        let rock = dag.add_node(
                            "basalt",
                            SopOp::RockForgeSop {
                                archetype: RockArchetype::ColumnarBasalt,
                                radius_m: 1.0,
                                height_m: 2.0,
                                subdivisions: 6,
                                seed: 42,
                                fractured: false,
                            },
                        );
                        let _ = dag.set_display_node(rock);
                        let mut asset = FhdaAsset::new("ColumnarBasaltAsset", dag);
                        asset.params.push(FhdaParamDef {
                            key: "radius_m".into(),
                            label: "Column Radius".into(),
                            kind: FhdaParamType::Float,
                            default: FhdaParamValue::Float(1.0),
                            min: 0.5,
                            max: 5.0,
                            step: 0.25,
                            semantic_hint: "Horizontal radius of basalt formation".into(),
                            target_node: rock,
                            target_field: "radius_m".into(),
                        });
                        InsideOutBubbleIntent::FhdaInvertFromTarget {
                            target_scene_node: None,
                            asset,
                            target_spec: InverseTargetSpec {
                                target_point_count: None,
                                target_prim_count: None,
                                target_bounds_size: Some([4.0, 2.0, 4.0]),
                                target_material_hint: Some("WetBasalt".into()),
                                wedge_param_key: "radius_m".into(),
                                candidate_values: vec![
                                    FhdaParamValue::Float(1.0),
                                    FhdaParamValue::Float(2.0),
                                    FhdaParamValue::Float(3.5),
                                ],
                            },
                            max_workers: 2,
                        }
                    },
                    expected_spreadsheet_assertions: vec!["inverted radius_m matches target bounds".into()],
                }],
            },
        ];

        Self { recipes }
    }

    /// Retrieves all recipes matching `context`.
    #[must_use]
    pub fn retrieve_for_context(
        &self,
        context: SpatialSelectionContext,
    ) -> Vec<&ProcessTraceRecipe> {
        self.recipes
            .iter()
            .filter(|r| r.contexts.contains(&context))
            .collect()
    }

    /// Searches recipes by optional `context` and case-insensitive substring query across id, title, and tags.
    #[must_use]
    pub fn search(
        &self,
        context: Option<SpatialSelectionContext>,
        query: &str,
    ) -> Vec<&ProcessTraceRecipe> {
        let q = query.trim().to_ascii_lowercase();
        self.recipes
            .iter()
            .filter(|r| {
                let ctx_ok = context.is_none_or(|c| r.contexts.contains(&c));
                let q_ok = q.is_empty()
                    || r.id.to_ascii_lowercase().contains(&q)
                    || r.title.to_ascii_lowercase().contains(&q)
                    || r.tags.iter().any(|t| t.to_ascii_lowercase().contains(&q));
                ctx_ok && q_ok
            })
            .collect()
    }

    /// Executes every step in `recipe_id` through [`GlassBoxTransactionEngine`].
    pub fn execute_recipe(
        &self,
        recipe_id: &str,
        engine: &mut GlassBoxTransactionEngine,
        scene: &mut IrScene,
        workspace: &mut GlassBoxWorkspaceState,
    ) -> Result<Vec<GlassBoxBubbleReceipt>, DiegeticDirectorError> {
        let recipe = self
            .recipes
            .iter()
            .find(|r| r.id == recipe_id)
            .ok_or_else(|| {
                DiegeticDirectorError::InvalidParameter(format!(
                    "unknown ProcessTraceRecipe '{recipe_id}'"
                ))
            })?;
        let mut receipts = Vec::with_capacity(recipe.steps.len());
        for step in &recipe.steps {
            let r = engine.execute_intent(scene, workspace, &step.intent_template)?;
            receipts.push(r);
        }
        Ok(receipts)
    }
}

/// State machine modeling `BlenderAlchemy`-style VLM render + spreadsheet critique -> commit or rollback.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum VisualCritiqueLoopState {
    Idle,
    Proposed {
        iteration: u32,
        max_iterations: u32,
        recipe_id: Option<String>,
        batch: McpBubbleTransactionBatch,
        spreadsheet_summary: Option<String>,
    },
    Critiquing {
        iteration: u32,
        max_iterations: u32,
        vlm_critique: String,
        visual_score: f32,
        target_score: f32,
        spreadsheet_passed: bool,
        batch: McpBubbleTransactionBatch,
    },
    Committed {
        iteration: u32,
        final_score: f32,
        batch_label: String,
    },
    RolledBack {
        iteration: u32,
        reason: String,
        last_score: f32,
    },
}

/// Controller driving [`VisualCritiqueLoopState`] transitions with automatic rollback on budget exhaustion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualCritiqueLoop {
    pub state: VisualCritiqueLoopState,
    pub target_score: f32,
    pub max_iterations: u32,
    pub critique_history: Vec<(u32, f32, bool, String)>,
}

impl Default for VisualCritiqueLoop {
    fn default() -> Self {
        Self::new(0.85, 3)
    }
}

impl VisualCritiqueLoop {
    pub fn new(target_score: f32, max_iterations: u32) -> Self {
        Self {
            state: VisualCritiqueLoopState::Idle,
            target_score: target_score.clamp(0.0, 1.0),
            max_iterations: max_iterations.max(1),
            critique_history: Vec::new(),
        }
    }

    /// Proposes an atomic `McpBubbleTransactionBatch` (applying it onto `scene` for VLM inspection).
    pub fn propose(
        &mut self,
        scene: &mut IrScene,
        batch: McpBubbleTransactionBatch,
        recipe_id: Option<String>,
        spreadsheet_summary: Option<String>,
    ) -> Result<(), DiegeticDirectorError> {
        let next_iter = match &self.state {
            VisualCritiqueLoopState::Idle
            | VisualCritiqueLoopState::Committed { .. }
            | VisualCritiqueLoopState::RolledBack { .. } => 1,
            VisualCritiqueLoopState::Proposed { iteration, .. }
            | VisualCritiqueLoopState::Critiquing { iteration, .. } => iteration + 1,
        };
        batch.apply_all(scene)?;
        self.state = VisualCritiqueLoopState::Proposed {
            iteration: next_iter,
            max_iterations: self.max_iterations,
            recipe_id,
            batch,
            spreadsheet_summary,
        };
        Ok(())
    }

    /// Submits VLM render critique + spreadsheet pass flag; auto-commits if target met,
    /// enters `Critiquing` if revisions remain, or auto-rolls back `scene` if budget exhausted.
    pub fn submit_critique(
        &mut self,
        scene: &mut IrScene,
        vlm_critique: impl Into<String>,
        visual_score: f32,
        spreadsheet_passed: bool,
    ) -> Result<&VisualCritiqueLoopState, DiegeticDirectorError> {
        let critique_text = vlm_critique.into();
        let score = visual_score.clamp(0.0, 1.0);
        let (iteration, max_iterations, batch) = match &self.state {
            VisualCritiqueLoopState::Proposed {
                iteration,
                max_iterations,
                batch,
                ..
            }
            | VisualCritiqueLoopState::Critiquing {
                iteration,
                max_iterations,
                batch,
                ..
            } => (*iteration, *max_iterations, batch.clone()),
            _ => {
                return Err(DiegeticDirectorError::InvalidParameter(
                    "VisualCritiqueLoop requires Proposed or Critiquing state before submit_critique"
                        .into(),
                ));
            }
        };

        self.critique_history
            .push((iteration, score, spreadsheet_passed, critique_text.clone()));

        if score >= self.target_score && spreadsheet_passed {
            self.state = VisualCritiqueLoopState::Committed {
                iteration,
                final_score: score,
                batch_label: batch.label,
            };
        } else if iteration >= max_iterations {
            batch.undo_all(scene)?;
            self.state = VisualCritiqueLoopState::RolledBack {
                iteration,
                reason: format!(
                    "Exhausted {max_iterations} critique iterations (score={score:.2} < {:.2}, spreadsheet={spreadsheet_passed}): {critique_text}",
                    self.target_score
                ),
                last_score: score,
            };
        } else {
            self.state = VisualCritiqueLoopState::Critiquing {
                iteration,
                max_iterations,
                vlm_critique: critique_text,
                visual_score: score,
                target_score: self.target_score,
                spreadsheet_passed,
                batch,
            };
        }

        Ok(&self.state)
    }

    /// Explicitly rolls back the currently staged batch onto `scene`.
    pub fn rollback_now(
        &mut self,
        scene: &mut IrScene,
        reason: impl Into<String>,
    ) -> Result<(), DiegeticDirectorError> {
        let (iteration, last_score, batch) = match &self.state {
            VisualCritiqueLoopState::Proposed {
                iteration, batch, ..
            } => (*iteration, 0.0, batch.clone()),
            VisualCritiqueLoopState::Critiquing {
                iteration,
                visual_score,
                batch,
                ..
            } => (*iteration, *visual_score, batch.clone()),
            _ => {
                return Err(DiegeticDirectorError::InvalidParameter(
                    "no active proposal to roll back".into(),
                ));
            }
        };
        batch.undo_all(scene)?;
        self.state = VisualCritiqueLoopState::RolledBack {
            iteration,
            reason: reason.into(),
            last_score,
        };
        Ok(())
    }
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
    let mut stack = vec![cmd];
    while let Some(cur) = stack.pop() {
        match cur {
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
                for sub in commands.iter().rev() {
                    stack.push(sub);
                }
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
            SpatialSelectionContext::FoliageOrArbor,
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
    fn foliage_or_arbor_surfaces_exact_five_primary_pills() {
        let revealer = ProgressiveToolRevealer::default();
        let pills = revealer.recommend_primary(SpatialSelectionContext::FoliageOrArbor);
        assert_eq!(pills.len(), 5);
        let labels: Vec<&str> = pills.iter().map(|p| p.label.as_str()).collect();
        assert_eq!(
            labels,
            vec![
                "Grow/Graft",
                "Shyness Prune",
                "Sculpt Roots (poly://)",
                "Paint Wind/Moisture",
                "Genesis Epoch",
            ]
        );

        let shelf = revealer.reveal_progressive(
            SpatialSelectionContext::FoliageOrArbor,
            ToolDisclosureDepth::ExpertInspector,
        );
        assert_eq!(shelf.primary_pills.len(), 5);
        assert!(!shelf.secondary_drawer.is_empty());
        assert!(!shelf.expert_inspector.is_empty());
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
        assert!(
            solutions.len() >= 8,
            "expected >= 8 trees, got {}",
            solutions.len()
        );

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
        assert_eq!(
            compressed.len(),
            3,
            "expected start, corner, and end keyframes"
        );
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
        assert!(
            scene
                .nodes
                .values()
                .any(|n| n.class_name == "DirectionalLight3D")
        );
        assert!(
            scene
                .nodes
                .values()
                .any(|n| n.class_name == "WorldEnvironment")
        );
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
            assert_eq!(
                scene, before,
                "undo for intent {intent:?} must be bit-exact"
            );
        }

        assert_eq!(scene, initial);
    }

    #[test]
    fn progressive_revealer_surfaces_procedural_cop_and_causal_contexts_within_five_pills() {
        let revealer = ProgressiveToolRevealer::default();
        for ctx in [
            SpatialSelectionContext::ProceduralSopGraph,
            SpatialSelectionContext::CopTextureGraph,
            SpatialSelectionContext::CausalFieldVolume,
        ] {
            let pills = revealer.recommend_primary(ctx);
            assert_eq!(
                pills.len(),
                5,
                "context {ctx:?} should surface exact 5 primary pills"
            );
            for pill in &pills {
                assert_eq!(pill.depth, ToolDisclosureDepth::PrimaryPill);
            }
        }
    }

    #[test]
    fn sop_graph_patch_exposes_spreadsheet_merkle_cache_hit_ratio_and_bit_exact_undo() {
        let mut scene = IrScene::new("SopPatchScene");
        let initial_scene = scene.clone();
        let mut workspace = GlassBoxWorkspaceState::default();
        let mut engine = GlassBoxTransactionEngine::new();

        let intent1 = InsideOutBubbleIntent::SopGraphPatch {
            target_scene_node: None,
            graph_name: "CliffBoulderDag".into(),
            initial_dag: None,
            actions: vec![
                SopPatchAction::AddNode {
                    temp_key: "cube".into(),
                    name: "BaseCube".into(),
                    op: SopOp::PrimitiveGen {
                        kind: SopPrimitiveKind::Cube,
                        size: [2.0, 2.0, 2.0],
                        segments: 2,
                        rings: 2,
                    },
                },
                SopPatchAction::AddNode {
                    temp_key: "wrangle".into(),
                    name: "ElevateAndWet".into(),
                    op: SopOp::AttrWrangle {
                        domain: AttrDomain::Point,
                        code: "@P.y = @P.y + 1.0; @moisture = 0.8;".into(),
                    },
                },
                SopPatchAction::Connect {
                    from_node: SopPatchNodeRef::Added("cube".into()),
                    from_port: 0,
                    to_node: SopPatchNodeRef::Added("wrangle".into()),
                    to_port: 0,
                },
                SopPatchAction::SetFlags {
                    target: SopPatchNodeRef::Added("wrangle".into()),
                    display: Some(true),
                    template: Some(true),
                    bypass: Some(false),
                    lock: None,
                },
            ],
            spreadsheet_slice: Some(SpreadsheetSlice {
                domain: AttrDomain::Point,
                row_range: 0..8,
                columns: vec!["P".into(), "moisture".into()],
                group_filters: Vec::new(),
            }),
        };

        let receipt1 = engine
            .execute_intent(&mut scene, &mut workspace, &intent1)
            .unwrap();
        assert_eq!(receipt1.mcp_tool_name, "foreplay/sop_graph_patch");
        assert!(receipt1.sop_output_merkle_hash.is_some());
        let table = receipt1.sop_spreadsheet.as_ref().unwrap();
        assert_eq!(table.total_rows, 8);
        assert!(table.column_names.contains(&"moisture".to_string()));

        // Re-running with identical upstream graph + bypass toggle hits 256-bit Merkle cache!
        let existing_dag = workspace.sop_dags.get("CliffBoulderDag").unwrap().clone();
        let existing_disp = existing_dag.display_node().unwrap();
        let intent2 = InsideOutBubbleIntent::SopGraphPatch {
            target_scene_node: Some(receipt1.batch.blast_radius_node_ids[0]),
            graph_name: "CliffBoulderDag".into(),
            initial_dag: None,
            actions: vec![SopPatchAction::SetFlags {
                target: SopPatchNodeRef::Existing(existing_disp),
                display: Some(true),
                template: Some(true),
                bypass: Some(false),
                lock: None,
            }],
            spreadsheet_slice: None,
        };
        let receipt2 = engine
            .execute_intent(&mut scene, &mut workspace, &intent2)
            .unwrap();
        assert!(
            receipt2.sop_cache_hit_ratio.unwrap_or(0.0) > 0.0,
            "second cook on identical MerkleHash must record cache hit ratio > 0"
        );
        assert_eq!(
            receipt1.sop_output_merkle_hash,
            receipt2.sop_output_merkle_hash
        );

        engine.rollback_last(&mut scene, &mut workspace).unwrap();
        engine.rollback_last(&mut scene, &mut workspace).unwrap();
        assert_eq!(scene, initial_scene);
        assert!(workspace.sop_dags.is_empty());
    }

    #[test]
    fn wrangle_compile_and_run_simplifies_via_egraph_validates_naga_and_emits_param_diff() {
        let mut scene = IrScene::new("WrangleScene");
        let initial = scene.clone();
        let mut workspace = GlassBoxWorkspaceState::default();
        let mut engine = GlassBoxTransactionEngine::new();

        let intent = InsideOutBubbleIntent::WrangleCompileAndRun {
            target_scene_node: None,
            wrangle_name: "RippleHeight".into(),
            domain: AttrDomain::Point,
            source_code: r#"
                float zero_term = @P.x * 0.0;
                @P.y = (@P.y * $scale + $bias) + zero_term;
                @moisture = clamp(@P.y * 0.25 + 0.5, 0.0, 1.0);
            "#
            .into(),
            params: BTreeMap::from([("scale".into(), 1.5), ("bias".into(), 0.4)]),
            previous_params: BTreeMap::from([("scale".into(), 1.0), ("bias".into(), 0.4)]),
            time: 0.25,
            seed: 9,
            validate_wgsl_with_naga: true,
            preview_geo: None,
        };

        let receipt = engine
            .execute_intent(&mut scene, &mut workspace, &intent)
            .unwrap();
        assert_eq!(receipt.mcp_tool_name, "foreplay/wrangle_compile_and_run");
        assert!(receipt.wrangle_validation.as_ref().is_some_and(|v| v.valid));
        assert!(
            receipt
                .wrangle_wgsl
                .as_ref()
                .is_some_and(|w| w.contains("cs_wrangle"))
        );
        assert!(
            receipt
                .wrangle_ir
                .as_ref()
                .is_some_and(|ir| ir.egraph_unions > 0)
        );
        assert_eq!(receipt.wrangle_param_diff.len(), 1);
        assert_eq!(receipt.wrangle_param_diff[0].key, "scale");
        assert!((receipt.wrangle_param_diff[0].delta - 0.5).abs() < 1e-5);

        // Invalid syntax must return clean error without mutating scene
        let bad_intent = InsideOutBubbleIntent::WrangleCompileAndRun {
            target_scene_node: None,
            wrangle_name: "BrokenWrangle".into(),
            domain: AttrDomain::Point,
            source_code: "@P.y = ;;;".into(),
            params: BTreeMap::new(),
            previous_params: BTreeMap::new(),
            time: 0.0,
            seed: 0,
            validate_wgsl_with_naga: true,
            preview_geo: None,
        };
        assert!(matches!(
            plan_inside_out_mcp_intent(&scene, &bad_intent),
            Err(DiegeticDirectorError::InvalidParameter(_))
        ));

        engine.rollback_last(&mut scene, &mut workspace).unwrap();
        assert_eq!(scene, initial);
    }

    #[test]
    fn cop_graph_patch_fhda_tune_and_top_scheduler_invert_roundtrip() {
        use foreplay_core::rock_forge::RockArchetype;

        let mut scene = IrScene::new("CopFhdaScene");
        let initial = scene.clone();
        let mut workspace = GlassBoxWorkspaceState::default();
        let mut engine = GlassBoxTransactionEngine::new();

        // 1. CopGraphPatch
        let cop_intent = InsideOutBubbleIntent::CopGraphPatch {
            target_scene_node: None,
            graph_name: "BasaltWetMask".into(),
            width: 16,
            height: 16,
            initial_graph: None,
            target_output_node: Some(CopPatchNodeRef::Added("blur".into())),
            actions: vec![
                CopPatchAction::AddNode {
                    temp_key: "cells".into(),
                    name: "PuddleCells".into(),
                    kind: CopNodeKind::WorleyCell(WorleyCellConfig::default()),
                },
                CopPatchAction::AddNode {
                    temp_key: "blur".into(),
                    name: "SlopeSpread".into(),
                    kind: CopNodeKind::SlopeBlur(SlopeBlurConfig::default()),
                },
                CopPatchAction::Connect {
                    from: CopPatchNodeRef::Added("cells".into()),
                    to: CopPatchNodeRef::Added("blur".into()),
                    port: 0,
                },
                CopPatchAction::Connect {
                    from: CopPatchNodeRef::Added("cells".into()),
                    to: CopPatchNodeRef::Added("blur".into()),
                    port: 1,
                },
            ],
        };
        let cop_rec = engine
            .execute_intent(&mut scene, &mut workspace, &cop_intent)
            .unwrap();
        assert_eq!(cop_rec.mcp_tool_name, "foreplay/cop_graph_patch");
        assert_eq!(cop_rec.cop_output_kind, Some(CopCableKind::Rgba));
        assert!(cop_rec.cop_merkle_hash.is_some());

        // 2. FhdaInstantiateOrTune + FhdaInvertFromTarget
        let mut dag = SopDag::new();
        let rock = dag.add_node(
            "basalt_rock",
            SopOp::RockForgeSop {
                archetype: RockArchetype::ColumnarBasalt,
                radius_m: 1.0,
                height_m: 2.0,
                subdivisions: 6,
                seed: 17,
                fractured: false,
            },
        );
        dag.set_display_node(rock).unwrap();
        let mut asset = FhdaAsset::new("BasaltBoulder", dag);
        asset.params.push(FhdaParamDef {
            key: "radius_m".into(),
            label: "Radius".into(),
            kind: FhdaParamType::Float,
            default: FhdaParamValue::Float(1.0),
            min: 0.5,
            max: 5.0,
            step: 0.5,
            semantic_hint: "Boulder horizontal radius".into(),
            target_node: rock,
            target_field: "radius_m".into(),
        });

        let fhda_inst = InsideOutBubbleIntent::FhdaInstantiateOrTune {
            target_scene_node: None,
            mode: FhdaOperationMode::Instantiate,
            asset: asset.clone(),
            param_overrides: BTreeMap::from([("radius_m".into(), FhdaParamValue::Float(1.5))]),
            world_position: Some([2.0, 0.0, -3.0]),
        };
        let inst_rec = engine
            .execute_intent(&mut scene, &mut workspace, &fhda_inst)
            .unwrap();
        assert_eq!(inst_rec.mcp_tool_name, "foreplay/fhda_instantiate");
        assert!(inst_rec.fhda_cooked_points.unwrap_or(0) > 0);

        let inv_intent = InsideOutBubbleIntent::FhdaInvertFromTarget {
            target_scene_node: Some(inst_rec.batch.blast_radius_node_ids[0]),
            asset,
            target_spec: InverseTargetSpec {
                target_point_count: None,
                target_prim_count: None,
                target_bounds_size: Some([4.0, 2.0, 4.0]),
                target_material_hint: Some("WetBasalt".into()),
                wedge_param_key: "radius_m".into(),
                candidate_values: vec![
                    FhdaParamValue::Float(1.0),
                    FhdaParamValue::Float(2.0),
                    FhdaParamValue::Float(3.5),
                ],
            },
            max_workers: 2,
        };
        let inv_rec = engine
            .execute_intent(&mut scene, &mut workspace, &inv_intent)
            .unwrap();
        assert_eq!(inv_rec.mcp_tool_name, "foreplay/fhda_invert_from_target");
        assert!(
            inv_rec
                .top_cook_stats
                .as_ref()
                .is_some_and(|s| s.items_cooked >= 3)
        );
        assert_eq!(
            inv_rec.inverted_best_param,
            Some(("radius_m".into(), FhdaParamValue::Float(2.0)))
        );

        while engine
            .rollback_last(&mut scene, &mut workspace)
            .unwrap()
            .is_some()
        {}
        assert_eq!(scene, initial);
    }

    #[test]
    fn phystalk_and_langsplat_v2_resolve_downwind_pine_needles_and_rollback_world_field() {
        let mut scene = IrScene::new("CausalWorldScene");
        let initial_scene = scene.clone();
        let mut workspace = GlassBoxWorkspaceState::default();
        let initial_digest = workspace.world_field.digest_fnv1a();
        let mut engine = GlassBoxTransactionEngine::new();

        let intent = InsideOutBubbleIntent::PhysTalkCausalIntervention {
            target_scene_node: None,
            label: "IgniteDownwindPineNeedles".into(),
            semantic_query: Some(SemanticSpatialQuery {
                query_text: "dry pine needles downwind of campfire".into(),
                downwind_of: Some([0.0, 0.0, 0.0]),
                wind_dir_xz: [1.0, 0.2],
                max_distance_m: 15.0,
                top_k: 2,
            }),
            commands: vec![
                PhysTalkCommand::PaintResponseCard {
                    center: Vec3::new(6.0, 0.0, 2.0),
                    radius_m: 2.0,
                    card_id: ResponseCardId::DryPineNeedles.as_u16(),
                    semantic_dict_id: ResponseCardId::DryPineNeedles.as_u16(),
                },
                PhysTalkCommand::IgniteStimulus {
                    center: Vec3::new(6.0, 0.0, 2.0),
                    radius_m: 2.0,
                    temperature_c: 620.0,
                    fuel_boost: 0.3,
                },
                PhysTalkCommand::InjectHeat {
                    center: Vec3::new(6.0, 0.0, 2.0),
                    radius_m: 2.0,
                    delta_temp_c: 80.0,
                    max_temp_c: 900.0,
                },
            ],
            step_after_apply_s: Some(0.1),
        };

        let rec = engine
            .execute_intent(&mut scene, &mut workspace, &intent)
            .unwrap();
        assert_eq!(rec.mcp_tool_name, "foreplay/phystalk_causal_intervention");
        assert!(
            !rec.resolved_causal_targets.is_empty(),
            "LangSplat V2 must resolve downwind targets"
        );
        assert_eq!(
            rec.resolved_causal_targets[0].card_id,
            ResponseCardId::DryPineNeedles
        );
        assert_ne!(workspace.world_field.digest_fnv1a(), initial_digest);

        engine.rollback_last(&mut scene, &mut workspace).unwrap();
        assert_eq!(scene, initial_scene);
        assert_eq!(workspace.world_field.digest_fnv1a(), initial_digest);
    }

    #[test]
    fn process_trace_library_and_visual_critique_loop_commit_and_auto_rollback() {
        let lib = ProcessTraceLibrary::with_curated_recipes();
        assert!(lib.recipes.len() >= 5);
        let sop_recipes = lib.retrieve_for_context(SpatialSelectionContext::ProceduralSopGraph);
        assert!(sop_recipes.iter().any(|r| r.id == "VoronoiStrataBoulder"));
        assert!(!lib.search(None, "Clearcoat").is_empty());

        let mut scene = IrScene::new("ProcessTraceScene");
        let mut workspace = GlassBoxWorkspaceState::default();
        let mut engine = GlassBoxTransactionEngine::new();
        let receipts = lib
            .execute_recipe(
                "VoronoiStrataBoulder",
                &mut engine,
                &mut scene,
                &mut workspace,
            )
            .unwrap();
        assert_eq!(receipts.len(), 2);

        // VisualCritiqueLoop: test commit on passing score & spreadsheet
        let mut critique_loop = VisualCritiqueLoop::new(0.85, 2);
        let prop_intent = InsideOutBubbleIntent::TuneGameFeel {
            label: "MossWetness".into(),
            feel_knobs: vec![("moss_roughness".into(), 0.35)],
        };
        let batch_ok = plan_inside_out_mcp_intent(&scene, &prop_intent).unwrap();
        critique_loop
            .propose(
                &mut scene,
                batch_ok,
                Some("VoronoiStrataBoulder".into()),
                Some("point.moisture in [0.15, 1.0]".into()),
            )
            .unwrap();
        let st1 = critique_loop
            .submit_critique(
                &mut scene,
                "Needs slightly stronger clearcoat contrast",
                0.72,
                true,
            )
            .unwrap()
            .clone();
        assert!(matches!(st1, VisualCritiqueLoopState::Critiquing { .. }));

        // Second iteration exceeds threshold -> Committed
        let batch_v2 = plan_inside_out_mcp_intent(&scene, &prop_intent).unwrap();
        critique_loop
            .propose(
                &mut scene,
                batch_v2,
                Some("VoronoiStrataBoulder".into()),
                None,
            )
            .unwrap();
        let st2 = critique_loop
            .submit_critique(
                &mut scene,
                "Matches WetShoreBoulderMoss reference",
                0.91,
                true,
            )
            .unwrap()
            .clone();
        assert!(matches!(st2, VisualCritiqueLoopState::Committed { .. }));

        // Exhausting budget auto-rolls back scene bit-exact!
        let mut fail_loop = VisualCritiqueLoop::new(0.9, 1);
        let before_fail = scene.clone();
        let bad_feel = InsideOutBubbleIntent::TuneGameFeel {
            label: "OverblownSpec".into(),
            feel_knobs: vec![("spec_boost".into(), 99.0)],
        };
        let bad_batch = plan_inside_out_mcp_intent(&scene, &bad_feel).unwrap();
        fail_loop
            .propose(&mut scene, bad_batch, None, None)
            .unwrap();
        assert_ne!(scene, before_fail);
        let st_fail = fail_loop
            .submit_critique(&mut scene, "Specular blown out", 0.35, false)
            .unwrap()
            .clone();
        assert!(matches!(
            st_fail,
            VisualCritiqueLoopState::RolledBack { .. }
        ));
        assert_eq!(scene, before_fail);
    }

    #[test]
    fn rdp_degenerate_monotone_trajectory_no_stack_overflow() {
        // Exponentially curving points force max_idx near an endpoint at each split (O(N) depth if recursive).
        let n = 2_000usize;
        let samples: Vec<LiveTakeSample> = (0..n)
            .map(|i| {
                let t = i as f32 / (n as f32);
                LiveTakeSample {
                    time_secs: f64::from(t),
                    position: [t * 100.0, t * t * 100.0, 0.0],
                    rotation_quat: [0.0, 0.0, 0.0, 1.0],
                }
            })
            .collect();
        let compressed = DiegeticTakeRecorder::compress_rdp(&samples, 1e-6);
        assert!(compressed.len() >= 2);
        assert_eq!(compressed.first().unwrap().position, samples[0].position);
        assert_eq!(
            compressed.last().unwrap().position,
            samples[n - 1].position
        );
    }
}
