//! Visual `+ Add` Inventory & Kitbash Drawer (`foreplay-editor` Worldcraft HUD).
//!
//! Curated multi-genre asset & gameplay-building-block catalog covering:
//! - Skate & Fun, Architecture & Sims, Characters & AI, Nature, Vehicles,
//!   Subnautica, GTA City, Spider-Man, Civilization 4X, and Lighting & Cameras.
//!
//! Single Source of Truth: every spawn dispatches an invertible `EditorCommand::Batch`
//! (`InsertNode` + `SetProperty` for active swatch + `SetGroups`) through
//! `ForeplayEditorApp::execute_command` so Undo/Redo and MCP parity stay 100% intact.

use std::collections::BTreeMap;

use egui::{
    Color32, CornerRadius, Frame, Margin, RichText, ScrollArea, Sense, Stroke, TextEdit, Ui, Vec2,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};

use super::{icon, studio_tray};
use crate::ForeplayEditorApp;
use crate::tabs::console::LogLevel;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM, SEXOS_GLASS_CARD,
    SEXOS_GLASS_HOVER, STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::worldcraft::state::{AssetGenreCategory, SURFACE_SWATCHES};

/// Static property literal attached to a `CatalogItemSpec`.
#[derive(Clone, Copy, Debug)]
pub enum CatalogPropValue {
    Bool(bool),
    F64(f64),
    I64(i64),
    Str(&'static str),
}

impl CatalogPropValue {
    fn to_ir_value(self) -> IrValue {
        match self {
            Self::Bool(v) => IrValue::Bool(v),
            Self::F64(v) => IrValue::F64(v),
            Self::I64(v) => IrValue::I64(v),
            Self::Str(v) => IrValue::String(v.to_string()),
        }
    }
}

/// Specification for one spawnable kitbash / gameplay item in the `+ Add` drawer.
#[derive(Clone, Copy, Debug)]
pub struct CatalogItemSpec {
    pub id: &'static str,
    pub title: &'static str,
    /// Lucide name resolved by the embedded Worldcraft symbol font.
    pub icon: &'static str,
    pub class_name: &'static str,
    pub category: AssetGenreCategory,
    pub secondary_category: Option<AssetGenreCategory>,
    pub capability_tag: &'static str,
    pub accent: Color32,
    pub default_scale: [f32; 3],
    pub default_y: f32,
    pub default_groups: &'static [&'static str],
    pub extra_props: &'static [(&'static str, CatalogPropValue)],
}

impl CatalogItemSpec {
    fn matches_category(&self, category: AssetGenreCategory) -> bool {
        category == AssetGenreCategory::All
            || self.category == category
            || self.secondary_category == Some(category)
    }

    fn matches_query(&self, query_lower: &str) -> bool {
        if query_lower.is_empty() {
            return true;
        }
        self.title.to_lowercase().contains(query_lower)
            || self.capability_tag.to_lowercase().contains(query_lower)
            || self.class_name.to_lowercase().contains(query_lower)
            || self.category.label().to_lowercase().contains(query_lower)
            || self
                .default_groups
                .iter()
                .any(|g| g.to_lowercase().contains(query_lower))
    }
}

/// Curated multi-genre Worldcraft catalog (35 items spanning all 12 `AssetGenreCategory` filters).
pub const CATALOG_ITEMS: &[CatalogItemSpec] = &[
    // --- Skate & Fun ---
    CatalogItemSpec {
        id: "quarter_pipe",
        title: "Quarter Pipe",
        icon: "triangle-right",
        class_name: "StaticBody3D",
        category: AssetGenreCategory::SkateAndFun,
        secondary_category: Some(AssetGenreCategory::Mechanics),
        capability_tag: "Grindable",
        accent: CHROMA_CORAL_3D,
        default_scale: [4.0, 2.2, 3.0],
        default_y: 1.1,
        default_groups: &["geometry", "skate", "grindable"],
        extra_props: &[
            ("grindable", CatalogPropValue::Bool(true)),
            ("coping_lip_height", CatalogPropValue::F64(2.2)),
            ("friction", CatalogPropValue::F64(0.18)),
        ],
    },
    CatalogItemSpec {
        id: "curved_grind_rail",
        title: "Curved Grind Rail",
        icon: "spline",
        class_name: "Path3D",
        category: AssetGenreCategory::SkateAndFun,
        secondary_category: Some(AssetGenreCategory::Mechanics),
        capability_tag: "Spline + Grindable",
        accent: CHROMA_CYAN_2D,
        default_scale: [1.0, 1.0, 6.0],
        default_y: 0.75,
        default_groups: &["spline", "skate", "grindable"],
        extra_props: &[
            ("grindable", CatalogPropValue::Bool(true)),
            ("rail_radius", CatalogPropValue::F64(0.06)),
            ("snap_magnetism", CatalogPropValue::F64(0.85)),
        ],
    },
    CatalogItemSpec {
        id: "half_pipe_bowl",
        title: "Half-Pipe Bowl",
        icon: "circle-dot",
        class_name: "StaticBody3D",
        category: AssetGenreCategory::SkateAndFun,
        secondary_category: Some(AssetGenreCategory::Architecture),
        capability_tag: "Vert Ramp",
        accent: CHROMA_CORAL_3D,
        default_scale: [8.0, 3.2, 6.0],
        default_y: 1.6,
        default_groups: &["geometry", "skate", "vert", "grindable"],
        extra_props: &[
            ("grindable", CatalogPropValue::Bool(true)),
            ("transition_radius", CatalogPropValue::F64(2.8)),
        ],
    },
    CatalogItemSpec {
        id: "bounce_pad",
        title: "Bounce Pad",
        icon: "arrow-up-from-line",
        class_name: "Area3D",
        category: AssetGenreCategory::SkateAndFun,
        secondary_category: Some(AssetGenreCategory::Mechanics),
        capability_tag: "Launch Pad",
        accent: CHROMA_MINT_UI,
        default_scale: [2.0, 0.35, 2.0],
        default_y: 0.18,
        default_groups: &["mechanics", "skate", "bounce_pad"],
        extra_props: &[
            ("launch_impulse", CatalogPropValue::F64(18.5)),
            ("cooldown_sec", CatalogPropValue::F64(0.25)),
        ],
    },
    // --- Architecture & Sims ---
    CatalogItemSpec {
        id: "cafe_pergola",
        title: "Café Pergola",
        icon: "house",
        class_name: "Node3D",
        category: AssetGenreCategory::Architecture,
        secondary_category: None,
        capability_tag: "Modular Kit",
        accent: CHROMA_GOLD_POLYAMOUR,
        default_scale: [4.5, 3.0, 4.5],
        default_y: 0.0,
        default_groups: &["architecture", "sims", "modular"],
        extra_props: &[
            ("shelter_radius", CatalogPropValue::F64(4.5)),
            ("ambient_coziness", CatalogPropValue::F64(0.9)),
        ],
    },
    CatalogItemSpec {
        id: "cozy_park_bench",
        title: "Cozy Park Bench",
        icon: "armchair",
        class_name: "StaticBody3D",
        category: AssetGenreCategory::Architecture,
        secondary_category: Some(AssetGenreCategory::Mechanics),
        capability_tag: "SmartObject: Rest",
        accent: CHROMA_MINT_UI,
        default_scale: [2.2, 0.9, 0.8],
        default_y: 0.45,
        default_groups: &["architecture", "sims", "smart_object"],
        extra_props: &[
            ("smart_object_action", CatalogPropValue::Str("Rest")),
            ("seat_slots", CatalogPropValue::I64(2)),
            ("energy_restore_rate", CatalogPropValue::F64(12.0)),
        ],
    },
    CatalogItemSpec {
        id: "modular_wall",
        title: "Modular Wall",
        icon: "brick-wall",
        class_name: "StaticBody3D",
        category: AssetGenreCategory::Architecture,
        secondary_category: None,
        capability_tag: "Snap Kit",
        accent: CHROMA_GOLD_POLYAMOUR,
        default_scale: [4.0, 3.0, 0.35],
        default_y: 1.5,
        default_groups: &["architecture", "geometry", "snap_kit"],
        extra_props: &[("grid_snap_meters", CatalogPropValue::F64(1.0))],
    },
    CatalogItemSpec {
        id: "street_lamp",
        title: "Street Lamp",
        icon: "lamp-floor",
        class_name: "OmniLight3D",
        category: AssetGenreCategory::Architecture,
        secondary_category: Some(AssetGenreCategory::Lighting),
        capability_tag: "Dynamic Light",
        accent: CHROMA_AMBER_AUDIO,
        default_scale: [0.5, 4.2, 0.5],
        default_y: 2.1,
        default_groups: &["architecture", "lighting"],
        extra_props: &[
            ("light_energy", CatalogPropValue::F64(2.4)),
            ("omni_range", CatalogPropValue::F64(14.0)),
            ("auto_dusk_toggle", CatalogPropValue::Bool(true)),
        ],
    },
    // --- Characters & AI ---
    CatalogItemSpec {
        id: "hero_character",
        title: "Hero Character",
        icon: "person-standing",
        class_name: "CharacterBody3D",
        category: AssetGenreCategory::Characters,
        secondary_category: None,
        capability_tag: "CharacterBody3D",
        accent: CHROMA_CORAL_3D,
        default_scale: [0.8, 1.8, 0.8],
        default_y: 0.9,
        default_groups: &["players", "characters"],
        extra_props: &[
            ("move_speed", CatalogPropValue::F64(7.5)),
            ("jump_velocity", CatalogPropValue::F64(8.2)),
            ("is_playable", CatalogPropValue::Bool(true)),
        ],
    },
    CatalogItemSpec {
        id: "friendly_barista_npc",
        title: "Friendly Barista NPC",
        icon: "coffee",
        class_name: "CharacterBody3D",
        category: AssetGenreCategory::Characters,
        secondary_category: Some(AssetGenreCategory::Mechanics),
        capability_tag: "SmartObject + Dialogue",
        accent: CHROMA_MINT_UI,
        default_scale: [0.8, 1.75, 0.8],
        default_y: 0.88,
        default_groups: &["npcs", "smart_object", "dialogue"],
        extra_props: &[
            (
                "smart_object_action",
                CatalogPropValue::Str("ServeEspresso"),
            ),
            (
                "dialogue_tree",
                CatalogPropValue::Str("res://dialogue/barista_intro.dlg"),
            ),
        ],
    },
    CatalogItemSpec {
        id: "street_crew_squad",
        title: "Street Crew Squad",
        icon: "users",
        class_name: "Node3D",
        category: AssetGenreCategory::Characters,
        secondary_category: Some(AssetGenreCategory::GtaCity),
        capability_tag: "Crowd + Pursuit",
        accent: CHROMA_MAGENTA_AI,
        default_scale: [3.0, 1.8, 3.0],
        default_y: 0.0,
        default_groups: &["npcs", "crowd", "pursuit"],
        extra_props: &[
            ("squad_size", CatalogPropValue::I64(4)),
            ("pursuit_aggro_radius", CatalogPropValue::F64(18.0)),
        ],
    },
    // --- Nature ---
    CatalogItemSpec {
        id: "wind_sway_pine_grove",
        title: "Wind-Sway Pine Grove",
        icon: "tree-pine",
        class_name: "MultiMeshInstance3D",
        category: AssetGenreCategory::Nature,
        secondary_category: None,
        capability_tag: "Foliage Scatter",
        accent: CHROMA_EMERALD_THREEJS,
        default_scale: [6.0, 5.5, 6.0],
        default_y: 0.0,
        default_groups: &["nature", "foliage"],
        extra_props: &[
            ("instance_count", CatalogPropValue::I64(24)),
            ("wind_sway_strength", CatalogPropValue::F64(0.42)),
        ],
    },
    CatalogItemSpec {
        id: "stylized_boulder_cluster",
        title: "Stylized Boulder Cluster",
        icon: "mountain",
        class_name: "StaticBody3D",
        category: AssetGenreCategory::Nature,
        secondary_category: None,
        capability_tag: "Terrain Prop",
        accent: CHROMA_EMERALD_THREEJS,
        default_scale: [2.8, 1.6, 2.4],
        default_y: 0.7,
        default_groups: &["nature", "geometry"],
        extra_props: &[("moss_coverage", CatalogPropValue::F64(0.35))],
    },
    // --- Subnautica ---
    CatalogItemSpec {
        id: "moonpool_habitat_dome",
        title: "Moonpool Habitat Dome",
        icon: "warehouse",
        class_name: "Node3D",
        category: AssetGenreCategory::Subnautica,
        secondary_category: Some(AssetGenreCategory::Architecture),
        capability_tag: "Underwater Base",
        accent: CHROMA_CYAN_2D,
        default_scale: [9.0, 4.5, 9.0],
        default_y: 0.0,
        default_groups: &["subnautica", "habitat", "architecture"],
        extra_props: &[
            ("hull_integrity", CatalogPropValue::F64(100.0)),
            ("oxygen_generator", CatalogPropValue::Bool(true)),
            ("dock_bay_open", CatalogPropValue::Bool(true)),
        ],
    },
    CatalogItemSpec {
        id: "bioluminescent_kelp_cluster",
        title: "Bioluminescent Kelp Cluster",
        icon: "leaf",
        class_name: "MultiMeshInstance3D",
        category: AssetGenreCategory::Subnautica,
        secondary_category: Some(AssetGenreCategory::Nature),
        capability_tag: "Emissive Flora",
        accent: CHROMA_EMERALD_THREEJS,
        default_scale: [3.0, 7.5, 3.0],
        default_y: 0.0,
        default_groups: &["subnautica", "nature", "bioluminescent"],
        extra_props: &[
            ("emissive_intensity", CatalogPropValue::F64(3.2)),
            ("current_sway", CatalogPropValue::F64(0.65)),
        ],
    },
    CatalogItemSpec {
        id: "thermal_vent",
        title: "Thermal Vent",
        icon: "flame",
        class_name: "Area3D",
        category: AssetGenreCategory::Subnautica,
        secondary_category: Some(AssetGenreCategory::Mechanics),
        capability_tag: "Hazard + Power",
        accent: CHROMA_CORAL_3D,
        default_scale: [2.5, 1.8, 2.5],
        default_y: 0.9,
        default_groups: &["subnautica", "mechanics", "thermal"],
        extra_props: &[
            ("temperature_c", CatalogPropValue::F64(82.0)),
            ("thermal_power_kw", CatalogPropValue::F64(45.0)),
        ],
    },
    CatalogItemSpec {
        id: "patrolling_leviathan",
        title: "Patrolling Leviathan",
        icon: "fish",
        class_name: "CharacterBody3D",
        category: AssetGenreCategory::Subnautica,
        secondary_category: Some(AssetGenreCategory::Characters),
        capability_tag: "Apex AI",
        accent: CHROMA_MAGENTA_AI,
        default_scale: [3.5, 3.5, 16.0],
        default_y: 6.0,
        default_groups: &["subnautica", "npcs", "leviathan"],
        extra_props: &[
            ("patrol_radius", CatalogPropValue::F64(45.0)),
            ("roar_audibility_m", CatalogPropValue::F64(120.0)),
        ],
    },
    // --- GTA City & Vehicles ---
    CatalogItemSpec {
        id: "sports_car",
        title: "Sports Car",
        icon: "car-front",
        class_name: "VehicleBody3D",
        category: AssetGenreCategory::Vehicles,
        secondary_category: Some(AssetGenreCategory::GtaCity),
        capability_tag: "Vehicle + Drift",
        accent: CHROMA_CORAL_3D,
        default_scale: [2.0, 1.25, 4.4],
        default_y: 0.65,
        default_groups: &["vehicles", "gta", "drift"],
        extra_props: &[
            ("max_engine_force", CatalogPropValue::F64(4200.0)),
            ("drift_grip_bias", CatalogPropValue::F64(0.62)),
            ("enterable", CatalogPropValue::Bool(true)),
        ],
    },
    CatalogItemSpec {
        id: "traffic_flow_lane",
        title: "Traffic Flow Lane",
        icon: "route",
        class_name: "Path3D",
        category: AssetGenreCategory::GtaCity,
        secondary_category: Some(AssetGenreCategory::Mechanics),
        capability_tag: "FlowLane",
        accent: CHROMA_CYAN_2D,
        default_scale: [1.0, 1.0, 20.0],
        default_y: 0.05,
        default_groups: &["gta", "flow_lane", "spline"],
        extra_props: &[
            ("lane_speed_mps", CatalogPropValue::F64(16.0)),
            ("lane_count", CatalogPropValue::I64(2)),
            ("spawn_density", CatalogPropValue::F64(0.45)),
        ],
    },
    CatalogItemSpec {
        id: "neon_corner_kiosk",
        title: "Neon Corner Kiosk",
        icon: "store",
        class_name: "StaticBody3D",
        category: AssetGenreCategory::GtaCity,
        secondary_category: Some(AssetGenreCategory::Architecture),
        capability_tag: "Emissive Prop",
        accent: CHROMA_MAGENTA_AI,
        default_scale: [3.2, 2.8, 2.4],
        default_y: 1.4,
        default_groups: &["gta", "architecture", "neon"],
        extra_props: &[
            ("neon_glow_strength", CatalogPropValue::F64(2.8)),
            ("vendor_enabled", CatalogPropValue::Bool(true)),
        ],
    },
    // --- Spider-Man ---
    CatalogItemSpec {
        id: "web_swing_anchor_point",
        title: "Web-Swing Anchor Point",
        icon: "anchor",
        class_name: "Marker3D",
        category: AssetGenreCategory::SpiderMan,
        secondary_category: Some(AssetGenreCategory::Mechanics),
        capability_tag: "Swing Anchor",
        accent: CHROMA_CYAN_2D,
        default_scale: [0.6, 0.6, 0.6],
        default_y: 12.0,
        default_groups: &["spiderman", "swing_anchor", "mechanics"],
        extra_props: &[
            ("attach_radius", CatalogPropValue::F64(22.0)),
            ("pendulum_boost", CatalogPropValue::F64(1.25)),
        ],
    },
    CatalogItemSpec {
        id: "rooftop_combat_encounter",
        title: "Rooftop Combat Encounter",
        icon: "zap",
        class_name: "Area3D",
        category: AssetGenreCategory::SpiderMan,
        secondary_category: Some(AssetGenreCategory::Characters),
        capability_tag: "Encounter Zone",
        accent: CHROMA_CORAL_3D,
        default_scale: [12.0, 4.0, 12.0],
        default_y: 8.0,
        default_groups: &["spiderman", "encounter", "combat"],
        extra_props: &[
            ("wave_count", CatalogPropValue::I64(2)),
            ("stealth_entry_allowed", CatalogPropValue::Bool(true)),
        ],
    },
    // --- Civ 4X ---
    CatalogItemSpec {
        id: "coastal_city_hex",
        title: "Coastal City Hex",
        icon: "hexagon",
        class_name: "Node3D",
        category: AssetGenreCategory::Civ4X,
        secondary_category: Some(AssetGenreCategory::Architecture),
        capability_tag: "4X Settlement",
        accent: CHROMA_GOLD_POLYAMOUR,
        default_scale: [5.0, 1.2, 5.0],
        default_y: 0.0,
        default_groups: &["civ4x", "hex_tile", "settlement"],
        extra_props: &[
            ("hex_q", CatalogPropValue::I64(0)),
            ("hex_r", CatalogPropValue::I64(0)),
            ("population", CatalogPropValue::I64(4)),
            ("has_harbor", CatalogPropValue::Bool(true)),
        ],
    },
    CatalogItemSpec {
        id: "great_library_wonder",
        title: "Great Library Wonder",
        icon: "landmark",
        class_name: "StaticBody3D",
        category: AssetGenreCategory::Civ4X,
        secondary_category: Some(AssetGenreCategory::Architecture),
        capability_tag: "Wonder",
        accent: CHROMA_GOLD_POLYAMOUR,
        default_scale: [6.0, 4.2, 6.0],
        default_y: 2.1,
        default_groups: &["civ4x", "wonder", "architecture"],
        extra_props: &[
            ("science_per_turn", CatalogPropValue::I64(6)),
            ("great_work_slots", CatalogPropValue::I64(2)),
            ("is_wonder", CatalogPropValue::Bool(true)),
        ],
    },
    CatalogItemSpec {
        id: "trireme_fleet",
        title: "Trireme Fleet",
        icon: "sailboat",
        class_name: "Node3D",
        category: AssetGenreCategory::Civ4X,
        secondary_category: Some(AssetGenreCategory::Vehicles),
        capability_tag: "Naval Unit",
        accent: CHROMA_CYAN_2D,
        default_scale: [1.6, 1.4, 3.8],
        default_y: 0.2,
        default_groups: &["civ4x", "unit", "naval"],
        extra_props: &[
            ("movement_points", CatalogPropValue::I64(4)),
            ("combat_strength", CatalogPropValue::I64(25)),
        ],
    },
    // --- Lighting & Cameras ---
    CatalogItemSpec {
        id: "directional_sun",
        title: "Directional Sun",
        icon: "sun",
        class_name: "DirectionalLight3D",
        category: AssetGenreCategory::Lighting,
        secondary_category: None,
        capability_tag: "Sky & GI",
        accent: CHROMA_AMBER_AUDIO,
        default_scale: [1.0, 1.0, 1.0],
        default_y: 12.0,
        default_groups: &["lighting", "sun"],
        extra_props: &[
            ("light_energy", CatalogPropValue::F64(1.45)),
            ("shadow_enabled", CatalogPropValue::Bool(true)),
            ("volumetric_fog_energy", CatalogPropValue::F64(1.0)),
        ],
    },
    CatalogItemSpec {
        id: "cinematic_camera_rig",
        title: "Cinematic Camera Rig",
        icon: "video",
        class_name: "Camera3D",
        category: AssetGenreCategory::Lighting,
        secondary_category: Some(AssetGenreCategory::Mechanics),
        capability_tag: "Camera Rail",
        accent: CHROMA_VIOLET_ANIM,
        default_scale: [1.0, 1.0, 1.0],
        default_y: 2.5,
        default_groups: &["cameras", "cinematic"],
        extra_props: &[
            ("fov", CatalogPropValue::F64(50.0)),
            ("dof_blur_far", CatalogPropValue::Bool(true)),
            ("current", CatalogPropValue::Bool(false)),
        ],
    },
    CatalogItemSpec {
        id: "spatial_audio_zone",
        title: "Spatial Audio Zone",
        icon: "volume-2",
        class_name: "AudioStreamPlayer3D",
        category: AssetGenreCategory::Lighting,
        secondary_category: Some(AssetGenreCategory::Mechanics),
        capability_tag: "Reverb Bus",
        accent: CHROMA_AMBER_AUDIO,
        default_scale: [6.0, 4.0, 6.0],
        default_y: 2.0,
        default_groups: &["audio", "spatial_zone"],
        extra_props: &[
            ("max_distance", CatalogPropValue::F64(28.0)),
            ("reverb_bus", CatalogPropValue::Str("Ambience")),
            ("autoplay", CatalogPropValue::Bool(true)),
        ],
    },
    // --- UE5 Blockout, VFX & Gameplay Primitives ---
    CatalogItemSpec {
        id: "linear_stair",
        title: "Linear Stair",
        icon: "move-up-right",
        class_name: "StaticBody3D",
        category: AssetGenreCategory::Architecture,
        secondary_category: Some(AssetGenreCategory::SkateAndFun),
        capability_tag: "Polyamour Blockout",
        accent: CHROMA_GOLD_POLYAMOUR,
        default_scale: [2.4, 2.8, 4.2],
        default_y: 1.4,
        default_groups: &["polyamour", "blockout", "stairs", "architecture"],
        extra_props: &[
            ("step_count", CatalogPropValue::I64(12)),
            ("step_height", CatalogPropValue::F64(0.22)),
            ("step_depth", CatalogPropValue::F64(0.32)),
            ("csg_procedural", CatalogPropValue::Bool(true)),
        ],
    },
    CatalogItemSpec {
        id: "spiral_stair",
        title: "Spiral Stair",
        icon: "tornado",
        class_name: "StaticBody3D",
        category: AssetGenreCategory::Architecture,
        secondary_category: None,
        capability_tag: "Polyamour Blockout",
        accent: CHROMA_GOLD_POLYAMOUR,
        default_scale: [3.2, 4.0, 3.2],
        default_y: 2.0,
        default_groups: &["polyamour", "blockout", "stairs", "architecture"],
        extra_props: &[
            ("step_count", CatalogPropValue::I64(18)),
            ("turn_degrees", CatalogPropValue::F64(360.0)),
            ("inner_radius", CatalogPropValue::F64(0.45)),
            ("csg_procedural", CatalogPropValue::Bool(true)),
        ],
    },
    CatalogItemSpec {
        id: "archway_boolean_cut",
        title: "Archway Boolean Cut",
        icon: "door-open",
        class_name: "CSGCombiner3D",
        category: AssetGenreCategory::Architecture,
        secondary_category: Some(AssetGenreCategory::Mechanics),
        capability_tag: "Polyamour CSG",
        accent: CHROMA_GOLD_POLYAMOUR,
        default_scale: [3.0, 3.6, 0.8],
        default_y: 1.8,
        default_groups: &["polyamour", "csg", "blockout", "architecture"],
        extra_props: &[
            ("csg_operation", CatalogPropValue::Str("Subtract")),
            ("arch_segments", CatalogPropValue::I64(16)),
            ("arch_radius", CatalogPropValue::F64(1.35)),
        ],
    },
    CatalogItemSpec {
        id: "niagara_particle_burst",
        title: "Niagara Particle Burst",
        icon: "sparkles",
        class_name: "GPUParticles3D",
        category: AssetGenreCategory::Nature,
        secondary_category: Some(AssetGenreCategory::Lighting),
        capability_tag: "GPU VFX Emitter",
        accent: CHROMA_EMERALD_THREEJS,
        default_scale: [1.5, 1.5, 1.5],
        default_y: 1.5,
        default_groups: &["vfx", "particles", "gpu_vfx"],
        extra_props: &[
            ("particle_count", CatalogPropValue::I64(2048)),
            ("lifetime_sec", CatalogPropValue::F64(1.8)),
            ("burst_velocity", CatalogPropValue::F64(6.5)),
            ("one_shot", CatalogPropValue::Bool(false)),
        ],
    },
    CatalogItemSpec {
        id: "destructible_fracture_wall",
        title: "Destructible Fracture Wall",
        icon: "blocks",
        class_name: "RigidBody3D",
        category: AssetGenreCategory::Mechanics,
        secondary_category: Some(AssetGenreCategory::Architecture),
        capability_tag: "Chaos Destructible",
        accent: CHROMA_MAGENTA_AI,
        default_scale: [4.0, 3.0, 0.45],
        default_y: 1.5,
        default_groups: &["mechanics", "destructible", "fracture", "physics"],
        extra_props: &[
            ("voronoi_cells", CatalogPropValue::I64(32)),
            ("fracture_threshold_n", CatalogPropValue::F64(650.0)),
            ("debris_lifetime_sec", CatalogPropValue::F64(12.0)),
        ],
    },
    CatalogItemSpec {
        id: "trigger_volume",
        title: "Trigger Volume",
        icon: "target",
        class_name: "Area3D",
        category: AssetGenreCategory::Mechanics,
        secondary_category: None,
        capability_tag: "Area3D Trigger",
        accent: CHROMA_MAGENTA_AI,
        default_scale: [4.0, 3.0, 4.0],
        default_y: 1.5,
        default_groups: &["mechanics", "trigger", "volume"],
        extra_props: &[
            ("trigger_once", CatalogPropValue::Bool(false)),
            ("signal_name", CatalogPropValue::Str("body_entered")),
            ("filter_group", CatalogPropValue::Str("players")),
        ],
    },
    CatalogItemSpec {
        id: "player_start",
        title: "Player Start",
        icon: "flag",
        class_name: "Marker3D",
        category: AssetGenreCategory::Mechanics,
        secondary_category: Some(AssetGenreCategory::Characters),
        capability_tag: "Spawn Anchor",
        accent: CHROMA_MAGENTA_AI,
        default_scale: [0.9, 1.8, 0.9],
        default_y: 0.9,
        default_groups: &["mechanics", "spawn", "player_start"],
        extra_props: &[
            ("spawn_priority", CatalogPropValue::I64(0)),
            ("auto_possess_pawn", CatalogPropValue::Bool(true)),
            ("facing_yaw_deg", CatalogPropValue::F64(0.0)),
        ],
    },
];

/// Spawns a curated catalog item into the active `IrScene` strictly through `EditorCommand`s
/// so Undo/Redo and MCP parity remain 100% intact.
pub fn spawn_catalog_item(app: &mut ForeplayEditorApp, item: &CatalogItemSpec) -> Option<NodeId> {
    let next_index = app
        .session
        .tree
        .active_scene
        .nodes
        .keys()
        .map(|k| k.index)
        .max()
        .unwrap_or(0)
        + 1;
    let node_id = NodeId::new(next_index, 1)?;

    // Clean staggered world placement so repeated clicks fan out without overlapping.
    let spawn_idx = app.worldcraft.spawn_counter;
    app.worldcraft.spawn_counter = spawn_idx.wrapping_add(1);
    let col = (spawn_idx % 5) as f32 - 2.0;
    let row = ((spawn_idx / 5) % 5) as f32;
    let position = [col * 3.5, item.default_y, row * 3.5 - 2.0];

    let mut properties = BTreeMap::new();
    properties.insert("position".into(), IrValue::Vec3(position));
    properties.insert("scale".into(), IrValue::Vec3(item.default_scale));
    properties.insert("rotation".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
    properties.insert("catalog_id".into(), IrValue::String(item.id.to_string()));
    properties.insert(
        "capability".into(),
        IrValue::String(item.capability_tag.to_string()),
    );
    for (k, v) in item.extra_props {
        properties.insert((*k).to_string(), v.to_ir_value());
    }

    let safe_name = format!("{}_{}", item.title.replace(' ', ""), spawn_idx);
    let new_node = IrNode {
        id: node_id,
        name: safe_name.clone(),
        class_name: item.class_name.to_string(),
        parent: None,
        instance_scene: None,
        properties,
        groups: Vec::new(),
    };

    let swatch_idx = app.worldcraft.active_swatch_idx % SURFACE_SWATCHES.len();
    let (swatch_name, swatch_hex, swatch_color) = SURFACE_SWATCHES[swatch_idx];
    let albedo = [
        f32::from(swatch_color.r()) / 255.0,
        f32::from(swatch_color.g()) / 255.0,
        f32::from(swatch_color.b()) / 255.0,
        1.0,
    ];

    let groups: Vec<String> = item
        .default_groups
        .iter()
        .map(|g| (*g).to_string())
        .collect();

    let batch = EditorCommand::Batch {
        label: format!("Spawn {}", item.title),
        commands: vec![
            EditorCommand::InsertNode { node: new_node },
            EditorCommand::SetProperty {
                node_id,
                key: "surface_swatch".into(),
                old_value: None,
                new_value: Some(IrValue::String(swatch_hex.to_string())),
            },
            EditorCommand::SetProperty {
                node_id,
                key: "albedo_color".into(),
                old_value: None,
                new_value: Some(IrValue::Color(albedo)),
            },
            EditorCommand::SetGroups {
                node_id,
                old_groups: Vec::new(),
                new_groups: groups,
            },
        ],
    };

    app.execute_command(batch);

    if app.session.tree.active_scene.nodes.contains_key(&node_id) {
        app.selected_node = Some(node_id);
        app.log(
            LogLevel::Info,
            format!(
                "+ Spawned '{}' ({}) at [{:.1}, {:.1}, {:.1}] [swatch: {}]",
                safe_name, item.class_name, position[0], position[1], position[2], swatch_name
            ),
        );
        Some(node_id)
    } else {
        None
    }
}

fn category_glyph(category: AssetGenreCategory) -> &'static str {
    match category {
        AssetGenreCategory::All => icon("layout-grid"),
        AssetGenreCategory::Architecture => icon("house"),
        AssetGenreCategory::SkateAndFun => icon("move-up-right"),
        AssetGenreCategory::Characters => icon("users"),
        AssetGenreCategory::Nature => icon("trees"),
        AssetGenreCategory::Vehicles => icon("car"),
        AssetGenreCategory::Lighting => icon("lightbulb"),
        AssetGenreCategory::Mechanics => icon("cog"),
        AssetGenreCategory::Subnautica => icon("waves"),
        AssetGenreCategory::GtaCity => icon("building-2"),
        AssetGenreCategory::SpiderMan => icon("orbit"),
        AssetGenreCategory::Civ4X => icon("hexagon"),
    }
}

/// Keep source, search and surface controls fixed. Only the categories scroll.
fn catalog_toolbar(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let symbolic = app.worldcraft.symbolic;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for (label, glyph, files) in [
            ("Catalog", icon("library"), false),
            ("Files", icon("folder-open"), true),
        ] {
            let active = app.worldcraft.catalog_show_files == files;
            if studio_tray::action(ui, glyph, label, symbolic, active, CHROMA_MINT_UI)
                .on_hover_text(if files {
                    "Browse project files and import settings"
                } else {
                    "Browse the kitbash catalog"
                })
                .clicked()
            {
                app.worldcraft.catalog_show_files = files;
            }
        }
        if app.worldcraft.catalog_show_files {
            if !symbolic {
                ui.add(
                    egui::Label::new(
                        RichText::new("Project files and imports · res:// · user:// · port://")
                            .size(11.0)
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    )
                    .truncate(),
                );
            }
            return;
        }

        let swatch_width = 22.0;
        let search_width = (ui.available_width() * 0.22).clamp(110.0, 180.0);
        let active_category = app.worldcraft.catalog_category;
        // A mouse or controller user can reach categories outside the strip
        // without a horizontal scroll gesture. The popup also decodes each icon.
        let filters_menu = studio_tray::action(
            ui,
            icon("list-filter"),
            "Categories",
            true,
            active_category != AssetGenreCategory::All,
            CHROMA_MINT_UI,
        )
        .on_hover_text(format!("All categories · {}", active_category.label()));
        egui::Popup::menu(&filters_menu).show(|ui| {
            for category in AssetGenreCategory::ALL {
                let name = format!("{}  {}", category_glyph(category), category.label());
                if ui
                    .selectable_label(active_category == category, name)
                    .clicked()
                {
                    app.worldcraft.catalog_category = category;
                    ui.close();
                }
            }
        });
        let filters_width = (ui.available_width()
            - search_width
            - swatch_width * SURFACE_SWATCHES.len() as f32
            - 12.0)
            .max(75.0);
        // Stop at a complete button instead of clipping half of the next glyph.
        let gap = 3.0;
        let mut strip_width = 0.0;
        for category in AssetGenreCategory::ALL {
            let (width, _) = studio_tray::action_layout(ui, category.label(), symbolic);
            let next = strip_width + width + if strip_width > 0.0 { gap } else { 0.0 };
            if next > filters_width {
                break;
            }
            strip_width = next;
        }
        // A floating scrollbar on a single row consumes clicks in the middle
        // of the buttons. Keep wheel/trackpad scrolling and the explicit menu.
        ui.allocate_ui_with_layout(
            Vec2::new(filters_width.max(75.0), 30.0),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.set_width(filters_width);
                ScrollArea::horizontal()
                    .id_salt("worldcraft_add_cat_pills")
                    .max_width(strip_width)
                    .min_scrolled_width(32.0)
                    .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for category in AssetGenreCategory::ALL {
                                let response = studio_tray::action(
                                    ui,
                                    category_glyph(category),
                                    category.label(),
                                    symbolic,
                                    app.worldcraft.catalog_category == category,
                                    STUDIO_OBSIDIAN_TEXT_NORMAL,
                                )
                                .on_hover_text(format!("Filter by {}", category.label()));
                                if active_category != app.worldcraft.catalog_category
                                    && app.worldcraft.catalog_category == category
                                {
                                    response.scroll_to_me(Some(egui::Align::Center));
                                }
                                if response.clicked() {
                                    app.worldcraft.catalog_category = category;
                                }
                            }
                        });
                    })
            },
        );

        Frame::NONE
            .fill(SEXOS_GLASS_CARD)
            .corner_radius(8)
            .inner_margin(Margin::symmetric(6, 4))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(
                        RichText::new(icon("search"))
                            .size(14.0)
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                    let edit = TextEdit::singleline(&mut app.worldcraft.catalog_search)
                        .id(egui::Id::new("worldcraft_catalog_search"))
                        .desired_width(search_width - 32.0)
                        .frame(Frame::NONE)
                        .hint_text(if symbolic { "" } else { "Search catalog" });
                    ui.add(edit)
                        .on_hover_text("Search assets, classes, tags and groups");
                });
            });

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            for (idx, (name, hex, color)) in SURFACE_SWATCHES.iter().enumerate() {
                let active = app.worldcraft.active_swatch_idx == idx;
                let (rect, response) =
                    ui.allocate_exact_size(Vec2::new(swatch_width, 26.0), Sense::click());
                response.widget_info(|| {
                    egui::WidgetInfo::selected(
                        egui::WidgetType::Button,
                        ui.is_enabled(),
                        active,
                        *name,
                    )
                });
                if active || response.has_focus() {
                    ui.painter().circle_stroke(
                        rect.center(),
                        8.0,
                        Stroke::new(1.5, Color32::WHITE),
                    );
                }
                ui.painter().circle_filled(
                    rect.center(),
                    if response.hovered() { 6.5 } else { 5.5 },
                    *color,
                );
                if response
                    .on_hover_text(format!("Surface for new assets · {name} ({hex})"))
                    .clicked()
                {
                    app.worldcraft.active_swatch_idx = idx;
                }
            }
        });
    });
}

/// Renders the visual asset catalog without changing what a click spawns in either mode.
pub fn render_add_catalog(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    catalog_toolbar(app, ui);
    if !app.worldcraft.catalog_show_files && ui.button("Add rock").clicked() {
        crate::tabs::rock_forge::insert_rock(app);
    }
    ui.add_space(6.0);

    // --- `Files` Sub-Tab: Raw Disk FileSystem Parity Inside Borderless Dark-Glass Drawer ---
    if app.worldcraft.catalog_show_files {
        let avail = ui.available_size();
        Frame::NONE
            .fill(SEXOS_GLASS_CARD)
            .corner_radius(CornerRadius::same(10))
            .stroke(Stroke::NONE)
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                ui.set_min_size(Vec2::new(
                    (avail.x - 16.0).max(120.0),
                    (avail.y - 16.0).max(60.0),
                ));
                crate::tabs::filesystem::show(app, ui);
            });
        return;
    }

    // --- Filtered Catalog Items ---
    let query_lower = app.worldcraft.catalog_search.trim().to_lowercase();
    let active_cat = app.worldcraft.catalog_category;
    let filtered: Vec<&CatalogItemSpec> = CATALOG_ITEMS
        .iter()
        .filter(|item| item.matches_category(active_cat) && item.matches_query(&query_lower))
        .collect();

    if filtered.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.label(
                RichText::new("No matching Worldcraft assets — clear search or choose 'All'.")
                    .size(12.0)
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        });
        return;
    }

    // --- Responsive Multi-Column Dark-Glass Card Grid ---
    let mut spawn_request: Option<&CatalogItemSpec> = None;

    ScrollArea::vertical()
        .id_salt("worldcraft_add_catalog_grid")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let symbolic = app.worldcraft.symbolic;
            let avail_w = ui.available_width().max(130.0);
            let spacing = 8.0;
            let min_card_width = if symbolic { 166.0 } else { 192.0 };
            let cols = ((avail_w + spacing) / (min_card_width + spacing))
                .floor()
                .clamp(1.0, 8.0) as usize;
            let card_w = (avail_w - spacing * (cols as f32 - 1.0)) / cols as f32;
            let card_h = if symbolic { 52.0 } else { 74.0 };

            for row_items in filtered.chunks(cols) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::splat(spacing);
                    for item in row_items {
                        if render_catalog_card(ui, item, Vec2::new(card_w, card_h), symbolic) {
                            spawn_request = Some(*item);
                        }
                    }
                });
                ui.add_space(spacing);
            }
        });

    if let Some(item) = spawn_request {
        spawn_catalog_item(app, item);
    }
}

/// Resolves the UE5-style semantic asset-type strip color painted along the bottom 3px of each card:
/// - Gold (`CHROMA_GOLD_POLYAMOUR`) = Procedural Blockout / Stairs / CSG
/// - Amber (`CHROMA_AMBER_AUDIO`) = Lights / Audio / Cameras
/// - Violet (`CHROMA_VIOLET_ANIM`) = Characters / NPCs
/// - Emerald (`CHROMA_EMERALD_THREEJS`) = Nature / VFX / Materials
/// - Magenta (`CHROMA_MAGENTA_AI`) = AI / Mechanics / Triggers
/// - Cyan (`CHROMA_CYAN_2D`) = Meshes / Architecture / Props
fn asset_type_strip_color(item: &CatalogItemSpec) -> Color32 {
    if item
        .default_groups
        .iter()
        .any(|g| matches!(*g, "polyamour" | "blockout" | "csg" | "stairs"))
    {
        return CHROMA_GOLD_POLYAMOUR;
    }

    if item.category == AssetGenreCategory::Lighting
        || item.class_name.contains("Light")
        || item.class_name.contains("Camera")
        || item.class_name.contains("Audio")
    {
        return CHROMA_AMBER_AUDIO;
    }

    if item.category == AssetGenreCategory::Characters
        || item.class_name == "CharacterBody3D"
        || item
            .default_groups
            .iter()
            .any(|g| matches!(*g, "npcs" | "characters" | "players"))
    {
        return CHROMA_VIOLET_ANIM;
    }

    if item.category == AssetGenreCategory::Nature
        || item.default_groups.iter().any(|g| {
            matches!(
                *g,
                "vfx" | "particles" | "gpu_vfx" | "foliage" | "nature" | "bioluminescent"
            )
        })
    {
        return CHROMA_EMERALD_THREEJS;
    }

    if item.category == AssetGenreCategory::Mechanics
        || item.class_name == "Area3D"
        || item.class_name == "Marker3D"
        || item.default_groups.iter().any(|g| {
            matches!(
                *g,
                "trigger" | "spawn" | "mechanics" | "encounter" | "flow_lane" | "pursuit"
            )
        })
    {
        return CHROMA_MAGENTA_AI;
    }

    CHROMA_CYAN_2D
}

/// Renders one sleek borderless SexOS Dark Glass catalog card; returns `true` when clicked to spawn.
fn render_catalog_card(ui: &mut Ui, item: &CatalogItemSpec, size: Vec2, symbolic: bool) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    resp.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), item.title)
    });
    let hovered = resp.hovered() || resp.has_focus();

    let bg = if hovered {
        SEXOS_GLASS_HOVER
    } else {
        SEXOS_GLASS_CARD
    };

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(12), bg);

    if hovered {
        let accent_glow =
            Color32::from_rgba_unmultiplied(item.accent.r(), item.accent.g(), item.accent.b(), 28);
        painter.rect_filled(rect, CornerRadius::same(12), accent_glow);
    }

    // Color-coded icon badge on the left
    let badge_rect = egui::Rect::from_min_size(
        egui::pos2(
            rect.min.x + 10.0,
            rect.min.y + if symbolic { 8.0 } else { 10.0 },
        ),
        Vec2::new(34.0, 34.0),
    );
    let badge_bg =
        Color32::from_rgba_unmultiplied(item.accent.r(), item.accent.g(), item.accent.b(), 38);
    painter.rect_filled(badge_rect, CornerRadius::same(9), badge_bg);
    painter.text(
        badge_rect.center(),
        egui::Align2::CENTER_CENTER,
        icon(item.icon),
        egui::FontId::proportional(17.0),
        Color32::WHITE,
    );

    // Asset names are data, not chrome. Keep names and hover details in both modes.
    let text_left = badge_rect.max.x + 9.0;
    let text_max_w = (rect.max.x - text_left - if symbolic { 22.0 } else { 10.0 }).max(24.0);
    let mut title = egui::text::LayoutJob::simple(
        item.title.to_owned(),
        egui::FontId::proportional(12.0),
        if hovered {
            Color32::WHITE
        } else {
            STUDIO_OBSIDIAN_TEXT_NORMAL
        },
        text_max_w,
    );
    title.wrap.max_rows = if symbolic { 2 } else { 1 };
    title.wrap.break_anywhere = !symbolic;
    let title = painter.layout_job(title);
    let top = if symbolic {
        badge_rect.center().y - title.size().y / 2.0
    } else {
        rect.top() + 10.0
    };
    painter.galley(egui::pos2(text_left, top), title, Color32::WHITE);
    if !symbolic {
        let single_line = |text: &str, width: f32, color: Color32| {
            let mut job = egui::text::LayoutJob::simple_singleline(
                text.to_owned(),
                egui::FontId::proportional(10.0),
                color,
            );
            job.wrap = egui::text::TextWrapping::truncate_at_width(width);
            painter.layout_job(job)
        };
        let class = single_line(item.class_name, text_max_w, STUDIO_OBSIDIAN_TEXT_MUTED);
        painter.galley(
            egui::pos2(text_left, rect.top() + 28.0),
            class,
            Color32::WHITE,
        );
        let tag = single_line(item.capability_tag, rect.width() - 48.0, item.accent);
        let pill_rect = egui::Rect::from_min_size(
            egui::pos2(rect.left() + 10.0, rect.bottom() - 25.0),
            Vec2::new(tag.size().x + 12.0, 16.0),
        );
        painter.rect_filled(pill_rect, 8, item.accent.gamma_multiply(0.12));
        painter.galley(
            egui::pos2(
                pill_rect.left() + 6.0,
                pill_rect.center().y - tag.size().y * 0.5,
            ),
            tag,
            item.accent,
        );
    }
    if hovered {
        let y = if symbolic {
            badge_rect.center().y
        } else {
            rect.bottom() - 17.0
        };
        painter.text(
            egui::pos2(rect.right() - 6.0, y),
            egui::Align2::RIGHT_CENTER,
            icon("plus"),
            egui::FontId::proportional(14.0),
            item.accent,
        );
    }

    // UE5 Semantic Asset-Type Color Strip along bottom 3px edge
    let strip_color = asset_type_strip_color(item);
    let strip_rect = egui::Rect::from_min_max(
        egui::pos2(rect.min.x + 6.0, rect.max.y - 3.0),
        egui::pos2(rect.max.x - 6.0, rect.max.y),
    );
    painter.rect_filled(strip_rect, CornerRadius::same(2), strip_color);

    resp.on_hover_text(format!(
        "Click to spawn '{}' ({})\nCapability: {} | Category: {}",
        item.title,
        item.class_name,
        item.capability_tag,
        item.category.label()
    ))
    .clicked()
}
