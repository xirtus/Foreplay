//! Shared state contracts for Foreplay "Worldcraft" — SexOS Dark Borderless Glass Pro Symbolic HUD.
//!
//! Every mutation triggered by Worldcraft widgets MUST flow through `foreplay_ir::EditorCommand`
//! on `ForeplayEditorApp::session` so Undo/Redo invertibility and MCP parity remain 100% intact.

use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM,
};
use egui::{Color32, Pos2};

/// Active top-level editor shell (`Tab` toggles seamlessly with zero state loss).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum WorkspaceShell {
    /// Full-bleed 100% viewport with 5-Zone SexOS Dark Borderless Glass Symbolic Pro HUD.
    #[default]
    Worldcraft,
    /// Classic `egui_dock` Studio Obsidian Pro IDE (8 workspaces + 7 bottom docks).
    StudioObsidian,
}

/// 7-Glyph Left Symbolic Mode Rail (maps 1:1 to UE 5.x modes + Godot 4 + Foreplay subsystems).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum WorldcraftMode {
    #[default]
    SelectTransform,
    SculptPolyamour,
    SplinesPaths,
    MaterialsShaders,
    AssignLogic,
    SequencerAudio,
    AiAtlas,
}

impl WorldcraftMode {
    pub const ALL: [Self; 7] = [
        Self::SelectTransform,
        Self::SculptPolyamour,
        Self::SplinesPaths,
        Self::MaterialsShaders,
        Self::AssignLogic,
        Self::SequencerAudio,
        Self::AiAtlas,
    ];

    pub fn glyph(self) -> &'static str {
        match self {
            Self::SelectTransform => super::icon("mouse-pointer-2"),
            Self::SculptPolyamour => super::icon("brush"),
            Self::SplinesPaths => super::icon("spline"),
            Self::MaterialsShaders => super::icon("blend"),
            Self::AssignLogic => super::icon("workflow"),
            Self::SequencerAudio => super::icon("clapperboard"),
            Self::AiAtlas => super::icon("sparkles"),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SelectTransform => "Select",
            Self::SculptPolyamour => "Sculpt",
            Self::SplinesPaths => "Splines",
            Self::MaterialsShaders => "Shader",
            Self::AssignLogic => "Assign",
            Self::SequencerAudio => "Sequence",
            Self::AiAtlas => "AI & Atlas",
        }
    }

    pub fn accent(self) -> Color32 {
        match self {
            Self::SelectTransform => CHROMA_CORAL_3D,
            Self::SculptPolyamour => CHROMA_GOLD_POLYAMOUR,
            Self::SplinesPaths => CHROMA_CYAN_2D,
            Self::MaterialsShaders => CHROMA_EMERALD_THREEJS,
            Self::AssignLogic => CHROMA_MINT_UI,
            Self::SequencerAudio => CHROMA_VIOLET_ANIM,
            Self::AiAtlas => CHROMA_MAGENTA_AI,
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::SelectTransform => "Select & Transform (1) — Move, Rotate, Scale, Pivot & Snap",
            Self::SculptPolyamour => {
                "Sculpt & Polyamour (2) — Sub-Object Mesh, Landscape & Foliage Brushes"
            }
            Self::SplinesPaths => {
                "Splines & Paths (3) — Grind Rails, Traffic Flow Lanes, Swing Arcs, PCG & TileMap"
            }
            Self::MaterialsShaders => {
                "Materials & Shaders (4) — Surface Swatch Painter & WGSL Node Graph"
            }
            Self::AssignLogic => {
                "Assign & Logic (5) — Capability Chips, SmartObjects, Signals & FeelSpec"
            }
            Self::SequencerAudio => {
                "Sequencer & Audio (6) — Keyframe Cinematics, Camera Rails & Audio Buses"
            }
            Self::AiAtlas => {
                "AI & Atlas (7) — Spatial MCP Agent, Semantic Atlas, Port Diff & Three.js"
            }
        }
    }
}

/// Symbolic Viewport Lenses (UE5 Lit/Nanite/Collision/Nav + Cities: Skylines Info Lenses).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ViewportLensFlags {
    pub lit_path_trace: bool,
    pub wire_meshlets: bool,
    pub colliders: bool,
    pub nav_flow_lanes: bool,
    pub audio_radii: bool,
    pub world_partition_grid: bool,
    /// Visualize Arbor LOD0 / LOD1 / LOD2 / 3DGS canopy splat transitions.
    pub foliage_lods: bool,
    /// Visualize 3-tier LBM wind velocity curls and Koopman flora sway vectors.
    pub wind_vectors: bool,
    /// Visualize Software-OMM 64-microtriangle & quad overdraw heat.
    pub overdraw: bool,
}

impl Default for ViewportLensFlags {
    fn default() -> Self {
        Self {
            lit_path_trace: true,
            wire_meshlets: false,
            colliders: false,
            nav_flow_lanes: true,
            audio_radii: false,
            world_partition_grid: false,
            foliage_lods: false,
            wind_vectors: false,
            overdraw: false,
        }
    }
}

/// 3-Depth Progressive Inspector tabs (Zone 4).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum InspectorDepth {
    /// Capability Chips, Material Swatches, and horizontal FeelSpec scrub bars.
    #[default]
    Quick,
    /// Full UE5 Details / Godot Inspector parity (scrubbable XYZ, physics, LOD, lighting, toolkit).
    Pro,
    /// Godot Signals & Groups, 3D bezier links, Script & Atlas shortcuts.
    Wiring,
}

/// Bottom Expandable Symbolic Studio Tray tabs (Zone 5).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum StudioTrayTab {
    AddCatalog,
    Animation,
    Shader,
    Audio,
    Script,
    Debug,
    AiAgent,
}

impl StudioTrayTab {
    pub const ALL: [Self; 7] = [
        Self::AddCatalog,
        Self::Animation,
        Self::Shader,
        Self::Audio,
        Self::Script,
        Self::Debug,
        Self::AiAgent,
    ];

    pub fn accent(self) -> Color32 {
        match self {
            Self::AddCatalog => CHROMA_MINT_UI,
            Self::Animation => CHROMA_VIOLET_ANIM,
            Self::Shader => CHROMA_EMERALD_THREEJS,
            Self::Audio => CHROMA_AMBER_AUDIO,
            Self::Script => CHROMA_CYAN_2D,
            Self::Debug => CHROMA_CORAL_3D,
            Self::AiAgent => CHROMA_MAGENTA_AI,
        }
    }
}

/// Visual `+ Add` catalog genre & discipline filter categories.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum AssetGenreCategory {
    #[default]
    All,
    Architecture,
    SkateAndFun,
    Characters,
    Nature,
    Vehicles,
    Lighting,
    Mechanics,
    Subnautica,
    GtaCity,
    SpiderMan,
    Civ4X,
}

impl AssetGenreCategory {
    pub const ALL: [Self; 12] = [
        Self::All,
        Self::Architecture,
        Self::SkateAndFun,
        Self::Characters,
        Self::Nature,
        Self::Vehicles,
        Self::Lighting,
        Self::Mechanics,
        Self::Subnautica,
        Self::GtaCity,
        Self::SpiderMan,
        Self::Civ4X,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Architecture => "Architecture",
            Self::SkateAndFun => "Skate & Fun",
            Self::Characters => "Characters",
            Self::Nature => "Nature",
            Self::Vehicles => "Vehicles",
            Self::Lighting => "Lighting",
            Self::Mechanics => "Mechanics",
            Self::Subnautica => "Subnautica",
            Self::GtaCity => "GTA City",
            Self::SpiderMan => "Spider-Man",
            Self::Civ4X => "Civ 4X",
        }
    }
}

/// Active sub-tool inside `WorldcraftMode::SplinesPaths`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum SplineToolKind {
    #[default]
    GrindRail,
    TrafficFlowLane,
    WebSwingArc,
    PcgScatterPath,
    TileMapBrush,
}

impl SplineToolKind {
    pub const ALL: [Self; 5] = [
        Self::GrindRail,
        Self::TrafficFlowLane,
        Self::WebSwingArc,
        Self::PcgScatterPath,
        Self::TileMapBrush,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::GrindRail => "Grind Rail",
            Self::TrafficFlowLane => "Traffic Flow Lane",
            Self::WebSwingArc => "Web-Swing Arc",
            Self::PcgScatterPath => "PCG Scatter",
            Self::TileMapBrush => "TileMap Brush",
        }
    }
}

/// Live execution status chip returned by the Right-Click Spatial MCP Agent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentStepChip {
    pub label: String,
    pub completed: bool,
}

/// State for the Right-Click Spatial MCP Agent (`spatial_agent.rs`).
#[derive(Clone, Debug)]
pub struct SpatialAgentState {
    pub open: bool,
    pub screen_anchor: Pos2,
    pub world_anchor: [f32; 3],
    pub prompt: String,
    pub status_chips: Vec<AgentStepChip>,
    /// Number of `EditorCommand`s pushed by the most recent spatial preview batch so 1-click Undo reverts it cleanly.
    pub pending_undo_steps: usize,
    pub last_summary: Option<String>,
}

impl Default for SpatialAgentState {
    fn default() -> Self {
        Self {
            open: false,
            screen_anchor: Pos2::new(640.0, 360.0),
            world_anchor: [0.0, 0.0, 0.0],
            prompt: String::new(),
            status_chips: Vec::new(),
            pending_undo_steps: 0,
            last_summary: None,
        }
    }
}

/// Actor Mobility mode matching UE5 (`Static | Stationary | Movable`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum ActorMobility {
    Static,
    Stationary,
    #[default]
    Movable,
}

impl ActorMobility {
    pub const ALL: [Self; 3] = [Self::Static, Self::Stationary, Self::Movable];

    pub fn label(self) -> &'static str {
        match self {
            Self::Static => "Static",
            Self::Stationary => "Stationary",
            Self::Movable => "Movable",
        }
    }
}

/// Details category filter pills inside the Pro Inspector tab.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum ProDetailsFilter {
    #[default]
    All,
    Transform,
    Physics,
    Rendering,
    AiLogic,
    Toolkit,
}

impl ProDetailsFilter {
    pub const ALL: [Self; 6] = [
        Self::All,
        Self::Transform,
        Self::Physics,
        Self::Rendering,
        Self::AiLogic,
        Self::Toolkit,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Transform => "Transform",
            Self::Physics => "Physics",
            Self::Rendering => "Rendering",
            Self::AiLogic => "AI",
            Self::Toolkit => "Toolkit",
        }
    }
}

/// Graphics scalability preset matching UE5 (`Low | Medium | High | Path-Trace`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum ScalabilityPreset {
    Low,
    Medium,
    High,
    #[default]
    PathTraced,
}

impl ScalabilityPreset {
    pub const ALL: [Self; 4] = [Self::Low, Self::Medium, Self::High, Self::PathTraced];

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Med",
            Self::High => "High",
            Self::PathTraced => "Path-Trace",
        }
    }
}

/// Target platform preview profile.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum TargetPlatformPreview {
    #[default]
    DesktopNative,
    SteamDeck,
    WebGpuThreeJs,
    SexOsSatin,
}

impl TargetPlatformPreview {
    pub const ALL: [Self; 4] = [
        Self::DesktopNative,
        Self::SteamDeck,
        Self::WebGpuThreeJs,
        Self::SexOsSatin,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::DesktopNative => "Native",
            Self::SteamDeck => "Deck",
            Self::WebGpuThreeJs => "WebGPU",
            Self::SexOsSatin => "SexOS",
        }
    }
}

/// 9-point UI Anchor preset matching UE5 UMG / LGUI.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum HudAnchorPreset {
    TopLeft,
    TopCenter,
    TopRight,
    MiddleLeft,
    #[default]
    Center,
    MiddleRight,
    BottomLeft,
    BottomCenter,
    BottomRight,
}

impl HudAnchorPreset {
    pub const ALL: [Self; 9] = [
        Self::TopLeft,
        Self::TopCenter,
        Self::TopRight,
        Self::MiddleLeft,
        Self::Center,
        Self::MiddleRight,
        Self::BottomLeft,
        Self::BottomCenter,
        Self::BottomRight,
    ];

    pub fn short_label(self) -> &'static str {
        match self {
            Self::TopLeft => "TL",
            Self::TopCenter => "TC",
            Self::TopRight => "TR",
            Self::MiddleLeft => "ML",
            Self::Center => "C",
            Self::MiddleRight => "MR",
            Self::BottomLeft => "BL",
            Self::BottomCenter => "BC",
            Self::BottomRight => "BR",
        }
    }

    pub fn normalized_pos(self) -> [f32; 2] {
        match self {
            Self::TopLeft => [0.06, 0.10],
            Self::TopCenter => [0.50, 0.10],
            Self::TopRight => [0.94, 0.10],
            Self::MiddleLeft => [0.06, 0.50],
            Self::Center => [0.50, 0.50],
            Self::MiddleRight => [0.94, 0.50],
            Self::BottomLeft => [0.06, 0.88],
            Self::BottomCenter => [0.50, 0.88],
            Self::BottomRight => [0.94, 0.88],
        }
    }
}

/// An authored in-game HUD / 3D diegetic UI widget (`hud_designer.rs`).
#[derive(Clone, Debug, PartialEq)]
pub struct HudWidgetItem {
    pub id: u32,
    pub name: String,
    pub kind: String,
    pub anchor: HudAnchorPreset,
    pub offset: [f32; 2],
    pub size: [f32; 2],
    pub pivot: [f32; 2],
    pub depth_z: i32,
    pub raycast_target: bool,
    pub is_3d_diegetic: bool,
    pub bound_stat: String,
    pub visible: bool,
}

/// A UE5-style Data Layer entry for toggling world states (`world_settings.rs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataLayerEntry {
    pub name: String,
    pub loaded: bool,
    pub visible: bool,
    pub accent_hex: &'static str,
}

/// Saved viewport camera bookmark (`Ctrl+1..9` / `1..9`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraBookmark {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: [f32; 3],
}

/// Root state for the Foreplay Worldcraft SexOS Dark Borderless Glass HUD.
#[derive(Clone, Debug)]
pub struct WorldcraftState {
    pub shell: WorkspaceShell,
    /// Presentation only. Never recorded in scene history or saved to a game file.
    pub symbolic: bool,
    pub viewport_stats: bool,
    pub all_object_labels: bool,
    pub origin_axes: bool,
    pub orientation_axes: bool,
    pub character_studio_lighting: bool,
    pub mode: WorldcraftMode,
    pub lenses: ViewportLensFlags,
    pub inspector_depth: InspectorDepth,
    pub pro_details_filter: ProDetailsFilter,
    pub scale_locked: bool,
    pub active_tray: Option<StudioTrayTab>,
    pub outliner_open: bool,
    pub outliner_pinned: bool,
    /// Explicitly show the outliner above a full auxiliary workspace until dismissed.
    pub outliner_peek: bool,
    pub outliner_filter: String,
    pub catalog_category: AssetGenreCategory,
    pub catalog_search: String,
    pub catalog_show_files: bool,
    pub active_swatch_idx: usize,
    pub spline_tool: SplineToolKind,
    pub sun_time_of_day: f32,
    pub camera_speed: f32,
    pub camera_fov_deg: f32,
    pub show_3d_wires: bool,
    /// Temporary reference pick. Selection stays on the signal sender.
    pub receiver_source: Option<foreplay_ir::NodeId>,
    pub spatial_agent: SpatialAgentState,
    pub spawn_counter: u32,

    // --- Phase 2 UE5 Pro Essentials ---
    pub quad_viewport: bool,
    pub pie_ejected: bool,
    pub pie_slomo: f32,
    pub pilot_actor: Option<foreplay_ir::NodeId>,
    pub camera_bookmarks: [Option<CameraBookmark>; 9],
    pub scalability: ScalabilityPreset,
    pub target_platform: TargetPlatformPreview,
    pub world_settings_open: bool,
    pub terrain_graph_open: bool,
    pub terrain_graph: crate::worldcraft::terrain_graph_panel::TerrainGraphPanelState,
    pub world_gravity: f32,
    pub world_kill_z: f32,
    pub world_game_mode: String,
    pub world_default_pawn: String,
    pub world_fog_density: f32,
    pub data_layers: Vec<DataLayerEntry>,
    pub hud_designer_open: bool,
    pub hud_widgets: Vec<HudWidgetItem>,
    pub selected_hud_widget: Option<u32>,
    pub cmd_bar_open: bool,
    pub cmd_input: String,
    pub cmd_history: Vec<String>,
    pub shader_preview_roughness: f32,
    pub shader_preview_metallic: f32,
    pub shader_preview_emissive: f32,
}

impl Default for WorldcraftState {
    fn default() -> Self {
        Self {
            shell: WorkspaceShell::Worldcraft,
            symbolic: true,
            viewport_stats: false,
            all_object_labels: false,
            origin_axes: true,
            orientation_axes: true,
            character_studio_lighting: false,
            mode: WorldcraftMode::SelectTransform,
            lenses: ViewportLensFlags::default(),
            inspector_depth: InspectorDepth::Quick,
            pro_details_filter: ProDetailsFilter::All,
            scale_locked: true,
            active_tray: None,
            outliner_open: true,
            outliner_pinned: false,
            outliner_peek: false,
            outliner_filter: String::new(),
            catalog_category: AssetGenreCategory::All,
            catalog_search: String::new(),
            catalog_show_files: false,
            active_swatch_idx: 0,
            spline_tool: SplineToolKind::GrindRail,
            sun_time_of_day: 16.5, // Golden hour
            camera_speed: 12.0,
            camera_fov_deg: 65.0,
            show_3d_wires: true,
            receiver_source: None,
            spatial_agent: SpatialAgentState::default(),
            spawn_counter: 1,

            quad_viewport: false,
            pie_ejected: false,
            pie_slomo: 1.0,
            pilot_actor: None,
            camera_bookmarks: [None; 9],
            scalability: ScalabilityPreset::PathTraced,
            target_platform: TargetPlatformPreview::DesktopNative,
            world_settings_open: false,
            terrain_graph_open: false,
            terrain_graph: crate::worldcraft::terrain_graph_panel::TerrainGraphPanelState::default(
            ),
            world_gravity: -9.81,
            world_kill_z: -100.0,
            world_game_mode: "OpenWorldSandbox".to_string(),
            world_default_pawn: "HeroCharacter".to_string(),
            world_fog_density: 0.015,
            data_layers: vec![
                DataLayerEntry {
                    name: "Base World".into(),
                    loaded: true,
                    visible: true,
                    accent_hex: "#38bdf8",
                },
                DataLayerEntry {
                    name: "Daytime Market".into(),
                    loaded: true,
                    visible: true,
                    accent_hex: "#f59e0b",
                },
                DataLayerEntry {
                    name: "Night Raid".into(),
                    loaded: false,
                    visible: false,
                    accent_hex: "#a855f7",
                },
                DataLayerEntry {
                    name: "Destruction State".into(),
                    loaded: false,
                    visible: false,
                    accent_hex: "#ff6b6b",
                },
            ],
            hud_designer_open: false,
            hud_widgets: vec![
                HudWidgetItem {
                    id: 1,
                    name: "Health & Stamina".into(),
                    kind: "HealthBar".into(),
                    anchor: HudAnchorPreset::BottomLeft,
                    offset: [24.0, -28.0],
                    size: [210.0, 26.0],
                    pivot: [0.0, 1.0],
                    depth_z: 10,
                    raycast_target: false,
                    is_3d_diegetic: false,
                    bound_stat: "player_health".into(),
                    visible: true,
                },
                HudWidgetItem {
                    id: 2,
                    name: "Tactical Minimap".into(),
                    kind: "Minimap".into(),
                    anchor: HudAnchorPreset::TopRight,
                    offset: [-24.0, 56.0],
                    size: [128.0, 128.0],
                    pivot: [1.0, 0.0],
                    depth_z: 12,
                    raycast_target: true,
                    is_3d_diegetic: false,
                    bound_stat: "world_radar".into(),
                    visible: true,
                },
                HudWidgetItem {
                    id: 3,
                    name: "Vehicle Prompt".into(),
                    kind: "DiegeticPrompt".into(),
                    anchor: HudAnchorPreset::Center,
                    offset: [64.0, 18.0],
                    size: [152.0, 34.0],
                    pivot: [0.5, 0.5],
                    depth_z: 5,
                    raycast_target: false,
                    is_3d_diegetic: true,
                    bound_stat: "DRIVE • FUEL 89%".into(),
                    visible: true,
                },
            ],
            selected_hud_widget: Some(1),
            cmd_bar_open: false,
            cmd_input: String::new(),
            cmd_history: Vec::new(),
            shader_preview_roughness: 0.35,
            shader_preview_metallic: 0.15,
            shader_preview_emissive: 0.0,
        }
    }
}

/// Curated SexOS surface material swatches (clickable in `+ Add` and `Quick` Inspector).
pub const SURFACE_SWATCHES: [(&str, &str, Color32); 8] = [
    ("Obsidian", "#151922", Color32::from_rgb(0x15, 0x19, 0x22)),
    ("Warm Wood", "#c98b52", Color32::from_rgb(0xc9, 0x8b, 0x52)),
    ("Concrete", "#9aa3ad", Color32::from_rgb(0x9a, 0xa3, 0xad)),
    ("Cobalt", "#5e81ff", Color32::from_rgb(0x5e, 0x81, 0xff)),
    ("Cyan Glow", "#38bdf8", Color32::from_rgb(0x38, 0xbd, 0xf8)),
    ("Emerald", "#34d399", Color32::from_rgb(0x34, 0xd3, 0x99)),
    ("Coral", "#ff6b6b", Color32::from_rgb(0xff, 0x6b, 0x6b)),
    ("Amber", "#f59e0b", Color32::from_rgb(0xf5, 0x9e, 0x0b)),
];
